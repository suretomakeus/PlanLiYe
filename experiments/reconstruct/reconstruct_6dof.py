"""
reconstruct_6dof.py — 6DoF 基线 · 全改进版
① 模型化重投影精化（去质心系统偏差）  ② 置信度加权（退化降权）
③ 时序平滑（位置卡尔曼 + 方向一阶）  ④ 条件化评估
数据: data/v4（平行双目、单盒子、50 帧）
"""
import numpy as np, json, os, glob
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares

base = os.path.expanduser("~/projects/PlanLiYe/data/v4")
OUT  = os.path.expanduser("~/projects/PlanLiYe/experiments/outputs")
meta = json.load(open(f"{base}/meta.json"))

f, B = meta["f"], meta["B"]
res_w, res_h = meta["res"]
cx, cy = res_w/2, res_h/2
R = np.array(meta["right"]); U = np.array(meta["up"]); F = np.array(meta["forward"])
camL = np.array(meta["camL_pos"]); camR = np.array(meta["camR_pos"])
THRESH = meta["thresh"]
L = 0.15          # 盒子长轴（与采集脚本一致）
ALPHA = 0.5       # 方向平滑系数
DT = 0.01         # 仿真单步时长（KF 用）
R_POS = 0.011**2  # 位置测量方差（实测 1.1cm）
Q_VEL = 1e-3

bgL = np.array(Image.open(f"{base}/bg_left.png").convert("RGB")).astype(np.int16)
bgR = np.array(Image.open(f"{base}/bg_right.png").convert("RGB")).astype(np.int16)

# ================= 测量 =================
def silhouette(img, bg, thresh):
    diff = np.abs(img - bg).sum(axis=2)
    mask = diff > thresh
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, labels, range(1, n+1))
    return labels == (np.argmax(sizes) + 1)

def measure_2d(mask):
    """轮廓的 2D 测量：PCA方向、质心、两端点、置信度"""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    c = pts.mean(0)
    p = pts - c
    w, V = np.linalg.eigh(p.T @ p)        # 升序
    d2 = V[:, 1]                          # 主轴 (a,b)，v 向下
    t = p @ d2
    conf = w[1] / max(w[0], 1e-6)         # 方向稳定度
    return dict(d2=d2, c=c,
                pmax=c + d2*t.max(), pmin=c + d2*t.min(), conf=conf)

def wt(m):
    return float(np.clip(m["conf"]/30.0, 0.2, 1.0))

# ================= 投影 / 平面 =================
def project_world(P, cam):
    d = P - cam
    z = d @ F
    if z <= 1e-6:
        return None
    return np.array([f*(d @ R)/z + cx, cy - f*(d @ U)/z])

def plane_normal(m):
    a, b = m["d2"]; u0, v0 = m["c"]
    n_cam = np.array([b*f, a*f, b*(cx-u0) - a*(cy-v0)])
    n = R*n_cam[0] + U*n_cam[1] + F*n_cam[2]
    return n/np.linalg.norm(n)

def first_order(mL, mR):
    """一阶估计（原方法）：视差→深度→C；两平面交线→d"""
    uL, vL = mL["c"]; uR, vR = mR["c"]
    d = uL - uR
    if abs(d) < 1:
        return None
    Z = f*B/d
    C = camL + R*((uL-cx)*Z/f) + U*((cy-vL)*Z/f) + F*Z
    ax = np.cross(plane_normal(mL), plane_normal(mR))
    if np.linalg.norm(ax) < 1e-8:
        return None
    return C, ax/np.linalg.norm(ax)

# ================= ① 模型化重投影精化 =================
def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def fold(a):
    """无向线角度折到 [-π/2, π/2]：PCA 主轴无头尾，d 与 -d 等价。"""
    return wrap(a + np.pi/2) - np.pi/2

def refine(C0, d0, mL, mR):
    def res(x):
        C = x[:3]; d = x[3:]
        dn = np.linalg.norm(d)
        if dn < 1e-9:
            return np.full(12, 1e3)
        d = d/dn
        out = []
        for m, cam in ((mL, camL), (mR, camR)):
            w = wt(m)
            p1 = project_world(C, cam)
            p2 = project_world(C + 0.2*d, cam)
            ep = project_world(C + L/2*d, cam)
            em = project_world(C - L/2*d, cam)
            if p1 is None or p2 is None or ep is None or em is None:
                out += [1e3]*6
                continue
            dirp = p2 - p1
            out.append(50.0 * w * fold(
                np.arctan2(dirp[1], dirp[0]) - np.arctan2(m["d2"][1], m["d2"][0])))
            n2 = np.array([dirp[1], -dirp[0]]); n2 /= np.linalg.norm(n2) + 1e-12
            out.append(w * abs((m["c"] - p1) @ n2))
            # 端点配对：d 与 -d 等价，取两种配对里残差更小的一组
            a1 = np.sum((ep - m["pmax"])**2) + np.sum((em - m["pmin"])**2)
            a2 = np.sum((ep - m["pmin"])**2) + np.sum((em - m["pmax"])**2)
            if a2 < a1:
                out += list(w * (em - m["pmax"])); out += list(w * (ep - m["pmin"]))
            else:
                out += list(w * (ep - m["pmax"])); out += list(w * (em - m["pmin"]))
        return np.array(out)

    sol = least_squares(res, np.concatenate([C0, d0]), method="trf", max_nfev=400)
    C, d = sol.x[:3], sol.x[3:]
    return C, d/np.linalg.norm(d)

# ================= ③ 时序平滑 =================
def kalman_pos(Cs):
    Cs = np.array(Cs, float)
    Fm = np.eye(6); Fm[:3, 3:] = np.eye(3)*DT
    H = np.hstack([np.eye(3), np.zeros((3,3))])
    s = np.concatenate([Cs[0], np.zeros(3)])
    P = np.eye(6)*1e-4; Q = np.eye(6)*Q_VEL; Rm = np.eye(3)*R_POS
    I6 = np.eye(6)
    Cs_s = Cs.copy()
    for t in range(1, len(Cs)):
        s = Fm @ s;  P = Fm @ P @ Fm.T + Q
        y = Cs[t] - H @ s
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + Rm)
        s = s + K @ y;  P = (I6 - K @ H) @ P
        Cs_s[t] = s[:3]
    return Cs_s

def align_signs(ds):
    ds = np.array(ds, float); out = ds.copy()
    for t in range(1, len(ds)):
        if out[t] @ out[t-1] < 0:
            out[t] = -out[t]
    return out

def smooth_dir(ds, alpha=ALPHA):
    ds = align_signs(ds); out = ds.copy()
    for t in range(1, len(ds)):
        out[t] = alpha*ds[t] + (1-alpha)*out[t-1]
        out[t] /= np.linalg.norm(out[t])
    return out

# ================= 主循环 =================
def quat_rotate(q, v):
    """Genesis 四元数顺序为 (w, x, y, z)，w 在首位（genesis/utils/geom.py:210）"""
    q = np.asarray(q, float)
    q = q/np.linalg.norm(q)
    w, qv = q[0], q[1:]
    return v + 2*w*np.cross(qv, v) + 2*np.cross(qv, np.cross(qv, v))

frames = sorted(glob.glob(f"{base}/left/frame_*.png"))
idxs, C_raw, d_raw, C_ref, d_ref, confs = [], [], [], [], [], []
skipped = 0
for fp in frames:
    i = int(os.path.basename(fp)[6:10])
    imgL = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
    imgR = np.array(Image.open(f"{base}/right/frame_{i:04d}.png").convert("RGB")).astype(np.int16)
    maskL = silhouette(imgL, bgL, THRESH)
    maskR = silhouette(imgR, bgR, THRESH)
    if maskL is None or maskR is None:
        skipped += 1
        continue
    fo = first_order(measure_2d(maskL), measure_2d(maskR))
    if fo is None:
        skipped += 1
        continue
    C0, d0 = fo
    C1, d1 = refine(C0, d0, measure_2d(maskL), measure_2d(maskR))
    idxs.append(i)
    C_raw.append(C0); d_raw.append(d0)
    C_ref.append(C1); d_ref.append(d1)
    confs.append(np.mean([measure_2d(maskL)["conf"], measure_2d(maskR)["conf"]]))

# 真值
true_C, true_d = [], []
for i in idxs:
    lab = json.load(open(f"{base}/frame_{i:04d}.json"))["instr1"]
    true_C.append(np.array(lab["pos"]))
    true_d.append(quat_rotate(lab["quat"], np.array([0., 0., 1.])))
true_C = np.array(true_C); true_d = np.array(true_d)

C_raw, d_raw = np.array(C_raw), np.array(d_raw)
C_ref, d_ref = np.array(C_ref), np.array(d_ref)
confs = np.array(confs)
C_kf = kalman_pos(C_ref)
d_sm = smooth_dir(d_ref)
stable = confs >= np.median(confs)   # 旧阈值 conf>=20 会命中全部帧（实测 conf∈[27.7,45.8]）

def ang_err(a, b):
    return np.degrees(np.arccos(np.clip(np.abs(a @ b), -1, 1)))

n = len(d_ref)
e_raw = np.array([ang_err(d_raw[t],  true_d[t]) for t in range(n)])
e_ref = np.array([ang_err(d_ref[t],  true_d[t]) for t in range(n)])
e_sm  = np.array([ang_err(d_sm[t],   true_d[t]) for t in range(n)])
p_raw = np.array([np.linalg.norm(C_raw[t] - true_C[t])*100 for t in range(n)])
p_ref = np.array([np.linalg.norm(C_ref[t] - true_C[t])*100 for t in range(n)])
p_kf  = np.array([np.linalg.norm(C_kf[t]  - true_C[t])*100 for t in range(n)])

print(f"== 6DoF 基线·全改进版（{n} 帧，跳过 {skipped}）==")
def line(name, e, p=None):
    s = (f"角度 全部 {e.mean():5.1f}° / 最大 {e.max():5.1f}° | "
         f"稳定帧(conf≥median={np.median(confs):.1f}, {int(stable.sum())}帧) {e[stable].mean():5.1f}°")
    if p is not None:
        s += f" | 位置 {p.mean():4.1f}cm"
    print(f"  {name:<8} {s}")
line("原始", e_raw, p_raw)
line("精化", e_ref, p_ref)
line("平滑", e_sm, p_kf)
print(f"  corr(角度误差, -ln conf) = {np.corrcoef(e_ref, -np.log(confs))[0,1]:+.2f}")

# ================= ④ 评估图 =================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
t = np.arange(n)
ax[0].plot(t, e_raw, ":",  c="gray",     label="raw (1st order)")
ax[0].plot(t, e_ref, "o-", c="tab:blue", ms=3, label="refined (model reprojection)")
ax[0].plot(t, e_sm,  "^-", c="tab:green", ms=3, label="smoothed (+temporal)")
ax[0].set_xlabel("frame"); ax[0].set_ylabel("axis angle error (deg)")
ax[0].set_title("orientation error per frame"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].scatter(confs, e_ref, c="tab:blue", alpha=.7)
ax[1].set_xscale("log"); ax[1].set_xlabel("PCA confidence (eig ratio, log)")
ax[1].set_ylabel("axis angle error (deg)")
ax[1].set_title("error vs pose condition"); ax[1].grid(alpha=.3)
fig.tight_layout()
fig.savefig(f"{OUT}/eval_6dof.png", dpi=120)
print(f"已保存 {OUT}/eval_6dof.png")