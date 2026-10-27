"""
轨迹恢复：读 v3 数据集 → 背景差分取轮廓 → 视差求深度 →
逐帧重建器械 3D 位置（世界系）→ 与 json 真值对比 + 3D 绘图
"""
import numpy as np, json, os, glob
from PIL import Image
from scipy import ndimage

base = os.path.expanduser("~/projects/PlanLiYe/data/v3")
OUT  = os.path.expanduser("~/projects/PlanLiYe/experiments/outputs")
meta = json.load(open(f"{base}/meta.json"))

f, B = meta["f"], meta["B"]
res_w, res_h = meta["res"]
cx, cy = res_w / 2, res_h / 2
RIGHT = np.array(meta["right"])
UP    = np.array(meta["up"])
FWD   = np.array(meta["forward"])
camL  = np.array(meta["camL_pos"])
THRESH = meta["thresh"]

bgL = np.array(Image.open(f"{base}/bg_left.png").convert("RGB")).astype(np.int16)
bgR = np.array(Image.open(f"{base}/bg_right.png").convert("RGB")).astype(np.int16)

def centroid_u_v(img, bg, thresh):
    diff = np.abs(img - bg).sum(axis=2)
    labels, n = ndimage.label(diff > thresh)
    if n == 0:
        return None
    sizes = ndimage.sum(diff > thresh, labels, range(1, n + 1))
    mask = labels == (np.argmax(sizes) + 1)
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean()

frames = sorted(glob.glob(f"{base}/left/frame_*.png"))
true_pts, est_pts = [], []
errors = []

for fp in frames:
    i = int(os.path.basename(fp)[6:10])
    imgL = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
    imgR = np.array(Image.open(f"{base}/right/frame_{i:04d}.png").convert("RGB")).astype(np.int16)

    cL, cR = centroid_u_v(imgL, bgL, THRESH), centroid_u_v(imgR, bgR, THRESH)
    if cL is None or cR is None:
        print(f"frame {i}: 未检测到，跳过")
        continue
    uL, vL = cL
    uR, vR = cR

    # 双目几何：视差 → 深度 → 相机系 3D
    d = uL - uR
    Z = f * B / d
    X = (uL - cx) * Z / f          # 光轴右侧为正
    Y = (cy - vL) * Z / f          # 图像 v 向下，取负
    P_world = camL + RIGHT * X + UP * Y + FWD * Z

    P_true = np.array(json.load(open(f"{base}/frame_{i:04d}.json"))["instr1"]["pos"])
    err = np.linalg.norm(P_world - P_true)
    true_pts.append(P_true)
    est_pts.append(P_world)
    errors.append(err)

    if i % 10 == 0:
        print(f"frame {i:02d}: Z={Z:.3f} m, err={err*100:.1f} cm")

errs = np.array(errors)
print(f"\n== 总结：{len(errs)} 帧 | 平均误差 {errs.mean()*100:.1f} cm | 最大 {errs.max()*100:.1f} cm ==")

# ---- 3D 轨迹对比图 ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = np.array(true_pts); E = np.array(est_pts)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.plot3D(*T.T, "g-", lw=1.5, label="true")
ax.plot3D(*E.T, "r--", lw=1.5, label="estimated")
ax.scatter(*T[0], c="g"); ax.scatter(*E[0], c="r")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
ax.legend()
fig.savefig(f"{OUT}/trajectory_3d.png", dpi=120)
print(f"已保存 {OUT}/trajectory_3d.png")