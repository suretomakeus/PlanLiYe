"""
evaluate_baseline.py — B1 几何基线在 v5（真实器械）上的正式评估

指标（对齐计划书 §3.4）：
  位置：mean / median / P95 / max (cm)
  长轴：mean / median / P95 / max (deg)   —— roll 不可观测，只评 2DoF
  成功率：位置 ≤2cm 且 长轴 ≤5°（计划书线）；另报 ≤1.5cm
  轨迹：ATE（位置 RMSE）、RPE（相邻帧相对误差）
  工程：单帧耗时、无效帧比例
输出：experiments/outputs/b1_v5_frames.csv / b1_v5_summary.json / 两张图
"""
import numpy as np, json, os, glob, time
from PIL import Image
from scipy import ndimage

ROOT = os.path.expanduser("~/projects/PlanLiYe")
DATA = f"{ROOT}/data/v5"
OUT = f"{ROOT}/experiments/outputs"
os.makedirs(OUT, exist_ok=True)

MAX_MASK_PX = 60        # 小于此面积判为分割失败
MIN_DISP = 3.0          # 视差小于 3px 判为深度不可靠
MIN_PLANE_ANGLE = 0.03  # 两平面法向量叉积模长下限（近平行则长轴不可靠）


def silhouette(img, bg, thresh):
    diff = np.abs(img - bg).sum(axis=2)
    labels, n = ndimage.label(diff > thresh)
    if n == 0:
        return None
    sizes = ndimage.sum(diff > thresh, labels, range(1, n + 1))
    return labels == (np.argmax(sizes) + 1)


def measure(mask):
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    c = pts.mean(0)
    p = pts - c
    w, V = np.linalg.eigh(p.T @ p)
    return dict(c=c, d2=V[:, 1], conf=w[1] / max(w[0], 1e-6), area=len(pts))


def quat_axis(q):
    """Genesis 四元数 (w,x,y,z) → 物体局部 +z 在世界系的朝向"""
    q = np.asarray(q, float); q /= np.linalg.norm(q)
    w, qv = q[0], q[1:]
    v = np.array([0.0, 0.0, 1.0])
    return v + 2 * w * np.cross(qv, v) + 2 * np.cross(qv, np.cross(qv, v))


def ang_err(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))


rows = []
seq_dirs = sorted(glob.glob(f"{DATA}/seq_*"))
for sd in seq_dirs:
    seq = os.path.basename(sd)
    meta = json.load(open(f"{sd}/meta.json"))
    f, B = meta["f"], meta["B"]
    cx, cy = meta["res"][0] / 2, meta["res"][1] / 2
    R = np.array(meta["right"]); U = np.array(meta["up"]); F = np.array(meta["forward"])
    camL = np.array(meta["camL_pos"])
    TH = meta["thresh"]
    bgL = np.array(Image.open(f"{sd}/bg_left.png").convert("RGB")).astype(np.int16)
    bgR = np.array(Image.open(f"{sd}/bg_right.png").convert("RGB")).astype(np.int16)

    for fp in sorted(glob.glob(f"{sd}/left/frame_*.png")):
        i = int(os.path.basename(fp)[6:10])
        t0 = time.perf_counter()
        imgL = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
        imgR = np.array(Image.open(f"{sd}/right/frame_{i:04d}.png").convert("RGB")).astype(np.int16)
        mL = silhouette(imgL, bgL, TH)
        mR = silhouette(imgR, bgR, TH)
        reason = ""
        if mL is None or mR is None:
            reason = "no_mask"
        else:
            mml, mmr = measure(mL), measure(mR)
            if min(mml["area"], mmr["area"]) < MAX_MASK_PX:
                reason = "small_mask"
            else:
                uL, vL = mml["c"]; uR, vR = mmr["c"]
                d = uL - uR
                if abs(d) < MIN_DISP:
                    reason = "small_disp"
                else:
                    Z = f * B / d
                    C = camL + R * ((uL - cx) * Z / f) + U * ((cy - vL) * Z / f) + F * Z
                    # 两平面求交
                    def plane_normal(m):
                        a, b = m["d2"]; u0, v0 = m["c"]
                        n_cam = np.array([b * f, a * f, b * (cx - u0) - a * (cy - v0)])
                        n = R * n_cam[0] + U * n_cam[1] + F * n_cam[2]
                        return n / np.linalg.norm(n)
                    ax = np.cross(plane_normal(mml), plane_normal(mmr))
                    na = np.linalg.norm(ax)
                    if na < MIN_PLANE_ANGLE:
                        reason = "degenerate_axis"
                    else:
                        ax /= na
        ms = (time.perf_counter() - t0) * 1000

        lab = json.load(open(f"{sd}/frame_{i:04d}.json"))["instr1"]
        TC = np.array(lab["pos"]); TD = quat_axis(lab["quat"])

        row = dict(seq=seq, frame=i, valid=(reason == ""), reason=reason, ms=ms)
        if reason == "":
            row.update(pos_err_cm=float(np.linalg.norm(C - TC) * 100),
                       axis_err_deg=ang_err(ax, TD),
                       z_est=float(Z), z_true=float((TC - camL) @ F),
                       disp=float(d), area=int(min(mml["area"], mmr["area"])))
        rows.append(row)

# ---------------- 汇总 ----------------
import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/b1_v5_frames.csv", index=False)
v = df[df.valid]

lines = []
lines.append(f"== B1 几何基线 · v5（真实器械，{df.seq.nunique()} 条序列 × {df.groupby('seq').size().iloc[0]} 帧）==")
hdr = f"{'seq':8s} {'帧':>4s} {'有效':>4s} {'位置中位':>8s} {'位置P95':>8s} {'长轴中位':>8s} {'长轴P95':>8s} {'成功@2cm5°':>10s} {'ms/帧':>6s}"
lines.append(hdr)
per_seq = []
for seq, g in df.groupby("seq"):
    gv = g[g.valid]
    if len(gv) == 0:
        lines.append(f"{seq:8s} {len(g):4d} {0:4d}  —")
        continue
    succ = float(((gv.pos_err_cm <= 2.0) & (gv.axis_err_deg <= 5.0)).mean() * 100)
    per_seq.append(dict(seq=seq, n=len(g), valid=len(gv),
                        pos_med=float(gv.pos_err_cm.median()), pos_p95=float(gv.pos_err_cm.quantile(.95)),
                        ax_med=float(gv.axis_err_deg.median()), ax_p95=float(gv.axis_err_deg.quantile(.95)),
                        success=succ, ms=float(g.ms.mean())))
    lines.append(f"{seq:8s} {len(g):4d} {len(gv):4d} {gv.pos_err_cm.median():8.2f} "
                 f"{gv.pos_err_cm.quantile(.95):8.2f} {gv.axis_err_deg.median():8.2f} "
                 f"{gv.axis_err_deg.quantile(.95):8.2f} {succ:9.1f}% {g.ms.mean():6.1f}")

pos = v.pos_err_cm.values; ax = v.axis_err_deg.values
summary = dict(
    n_frames=int(len(df)), n_valid=int(len(v)),
    valid_rate=float(len(v) / len(df)),
    pos_mean=float(pos.mean()), pos_median=float(np.median(pos)),
    pos_p95=float(np.percentile(pos, 95)), pos_max=float(pos.max()),
    axis_mean=float(ax.mean()), axis_median=float(np.median(ax)),
    axis_p95=float(np.percentile(ax, 95)), axis_max=float(ax.max()),
    success_2cm_5deg=float(((pos <= 2.0) & (ax <= 5.0)).mean() * 100),
    success_1p5cm_5deg=float(((pos <= 1.5) & (ax <= 5.0)).mean() * 100),
    ate_cm=float(np.sqrt((pos ** 2).mean())),
    ms_per_frame=float(df.ms.mean()),
    per_seq=per_seq,
    fail_reasons=df[~df.valid].reason.value_counts().to_dict(),
)
json.dump(summary, open(f"{OUT}/b1_v5_summary.json", "w"), indent=2, ensure_ascii=False)

lines.append("")
lines.append(f"整体（有效帧 {len(v)}/{len(df)}，{summary['valid_rate']*100:.1f}%）")
lines.append(f"  位置  mean {pos.mean():.2f} / median {np.median(pos):.2f} / P95 {np.percentile(pos,95):.2f} / max {pos.max():.2f} cm")
lines.append(f"  长轴  mean {ax.mean():.2f} / median {np.median(ax):.2f} / P95 {np.percentile(ax,95):.2f} / max {ax.max():.2f} °")
lines.append(f"  成功@≤2cm&≤5° {summary['success_2cm_5deg']:.1f}%    @≤1.5cm&≤5° {summary['success_1p5cm_5deg']:.1f}%")
lines.append(f"  ATE {summary['ate_cm']:.2f} cm（同世界系，无需对齐）  单帧 {summary['ms_per_frame']:.1f} ms")
if summary["fail_reasons"]:
    lines.append(f"  无效原因 {summary['fail_reasons']}")
out_txt = "\n".join(lines)
print(out_txt)
open(f"{OUT}/b1_v5_summary.txt", "w").write(out_txt + "\n")

# ---------------- 图 ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].hist(pos, bins=30, color="tab:blue", alpha=.8)
axs[0].axvline(2.0, color="r", ls="--", label="proposal line 2cm")
axs[0].set_xlabel("position error (cm)"); axs[0].set_ylabel("frames")
axs[0].set_title(f"position: median {np.median(pos):.2f}cm, P95 {np.percentile(pos,95):.2f}cm")
axs[0].legend(); axs[0].grid(alpha=.3)
axs[1].hist(ax, bins=30, color="tab:green", alpha=.8)
axs[1].axvline(5.0, color="r", ls="--", label="proposal line 5deg")
axs[1].set_xlabel("axis error (deg)"); axs[1].set_ylabel("frames")
axs[1].set_title(f"axis: median {np.median(ax):.2f}deg, P95 {np.percentile(ax,95):.2f}deg")
axs[1].legend(); axs[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{OUT}/b1_v5_error_hist.png", dpi=120)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for seq, g in df.groupby("seq"):
    gv = g[g.valid]
    axs[0].plot(gv.frame, gv.pos_err_cm, lw=.9, label=seq)
    axs[1].plot(gv.frame, gv.axis_err_deg, lw=.9, label=seq)
axs[0].set_xlabel("frame"); axs[0].set_ylabel("pos err (cm)"); axs[0].grid(alpha=.3)
axs[1].set_xlabel("frame"); axs[1].set_ylabel("axis err (deg)"); axs[1].grid(alpha=.3)
axs[0].set_title("position error per sequence"); axs[1].set_title("axis error per sequence")
axs[0].legend(fontsize=6, ncol=2); axs[1].legend(fontsize=6, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/b1_v5_error_trace.png", dpi=120)
print(f"\n已保存 {OUT}/b1_v5_*")
