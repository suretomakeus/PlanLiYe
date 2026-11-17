"""
degrade.py — W2 退化台架的零件箱（第 1 步）

本文件里 silhouette / measure / quat_axis / ang_err / reconstruct_frame
是从 evaluate_baseline.py 原样复制过来的（不凭记忆重写）。
evaluate_baseline.py 顶层会直接跑完整评估，import 它会触发 600 帧重算，
所以这里复制一份，保证退化实验和正式基线用的是同一套数学。

退化函数：
  add_noise        像素加噪声
  blur_image       盒式模糊
  downsample_image 缩小再放大回原尺寸（保持 f/cx/cy 不变）
  occlude_mask     把轮廓末端连续一段抹掉（简化版遮挡）

自检：
  python degrade.py --kind none            # 应复现 v5 原成绩（seq_00）
"""
import numpy as np
from PIL import Image
from scipy import ndimage

MIN_MASK_PX = 60
MIN_DISP = 3.0
MIN_PLANE_ANGLE = 0.03


# ==================== 以下复制自 evaluate_baseline.py ====================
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


def reconstruct_frame(imgL, imgR, bgL, bgR, meta, maskL=None, maskR=None,
                      f=None, cx=None, cy=None):
    """与 evaluate_baseline.py 完全相同的重建链路。
    返回 (C, ax, Z, d, mml, mmr, reason)。
    f/cx/cy 默认取 meta；传别的值即可模拟「内参算错」。
    """
    f = meta["f"] if f is None else f
    cx = meta["res"][0] / 2 if cx is None else cx
    cy = meta["res"][1] / 2 if cy is None else cy
    B = meta["B"]
    R = np.array(meta["right"]); U = np.array(meta["up"]); F = np.array(meta["forward"])
    camL = np.array(meta["camL_pos"])
    TH = meta["thresh"]

    if maskL is None:
        maskL = silhouette(imgL, bgL, TH)
    if maskR is None:
        maskR = silhouette(imgR, bgR, TH)

    if maskL is None or maskR is None:
        return None, None, None, None, None, None, "no_mask"
    mml, mmr = measure(maskL), measure(maskR)
    if min(mml["area"], mmr["area"]) < MIN_MASK_PX:
        return None, None, None, None, mml, mmr, "small_mask"

    uL, vL = mml["c"]; uR, vR = mmr["c"]
    d = uL - uR
    if abs(d) < MIN_DISP:
        return None, None, None, d, mml, mmr, "small_disp"
    Z = f * B / d
    C = camL + R * ((uL - cx) * Z / f) + U * ((cy - vL) * Z / f) + F * Z

    def plane_normal(m):
        a, b = m["d2"]; u0, v0 = m["c"]
        n_cam = np.array([b * f, a * f, b * (cx - u0) - a * (cy - v0)])
        n = R * n_cam[0] + U * n_cam[1] + F * n_cam[2]
        return n / np.linalg.norm(n)

    ax = np.cross(plane_normal(mml), plane_normal(mmr))
    na = np.linalg.norm(ax)
    if na < MIN_PLANE_ANGLE:
        return C, None, Z, d, mml, mmr, "degenerate_axis"
    return C, ax / na, Z, d, mml, mmr, ""


# ==================== 退化函数 ====================
def add_noise(img, sigma, seed=0):
    """给 RGB 图每个像素每个通道加高斯噪声，sigma 单位 0-255。"""
    rng = np.random.default_rng(seed)
    out = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(out, 0, 255).astype(np.int16)


def blur_image(img, k):
    """盒式模糊。k=1 表示不模糊。"""
    if k <= 1:
        return img.copy()
    out = np.stack([
        ndimage.uniform_filter(img[:, :, c].astype(np.float64), size=k, mode="nearest")
        for c in range(3)
    ], axis=2)
    return np.clip(out, 0, 255).astype(np.int16)


def downsample_image(img, factor):
    """缩小 factor 倍再放大回原尺寸。放大回原尺寸是为了 f/cx/cy 继续有效。"""
    if factor <= 1:
        return img.copy()
    h, w = img.shape[:2]
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    small = pil.resize((w // factor, h // factor), Image.Resampling.LANCZOS)
    big = small.resize((w, h), Image.Resampling.BILINEAR)
    return np.array(big).astype(np.int16)


def occlude_mask(mask, frac, orient=None):
    """把轮廓沿长轴的末端连续抹掉 frac 比例（简化版遮挡）。
    orient: 可选的 2D 方向 (dx,dy)；传入后用它固定「末端」是哪一头，
    避免 PCA 特征向量符号在帧间翻转造成假跳变。
    """
    if frac <= 0:
        return mask.copy()
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    c = pts.mean(0)
    p = pts - c
    _, V = np.linalg.eigh(p.T @ p)
    d2 = V[:, 1]
    if orient is not None and d2 @ np.asarray(orient, float) < 0:
        d2 = -d2
    t = p @ d2
    cut = np.quantile(t, 1.0 - frac)
    out = mask.copy()
    kill = t > cut
    out[ys[kill], xs[kill]] = False
    return out


# ==================== 自检主程序 ====================
def main():
    import argparse, os, json, glob, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="seq_00")
    ap.add_argument("--kind", default="none",
                    choices=["none", "noise", "blur", "downsample", "occlude"])
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--vis", action="store_true", help="只导出一张对比图后退出")
    args = ap.parse_args()

    sd = os.path.expanduser(f"~/projects/PlanLiYe/data/v5/{args.seq}")
    meta = json.load(open(f"{sd}/meta.json"))
    bgL = np.array(Image.open(f"{sd}/bg_left.png").convert("RGB")).astype(np.int16)
    bgR = np.array(Image.open(f"{sd}/bg_right.png").convert("RGB")).astype(np.int16)

    if args.vis:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        img0 = np.array(Image.open(f"{sd}/left/frame_0000.png").convert("RGB")).astype(np.int16)
        m0 = silhouette(img0, bgL, meta["thresh"])
        nz = add_noise(img0, 20, 0)
        bz = blur_image(img0, 5)
        panels = [
            ("clean", img0, m0),
            ("occlude 40%", img0, occlude_mask(m0, 0.4)),
            ("noise sigma=20", nz, silhouette(nz, bgL, meta["thresh"])),
            ("blur k=5", bz, silhouette(bz, bgL, meta["thresh"])),
        ]
        fig, axs = plt.subplots(1, 4, figsize=(14, 4))
        for axx, (name, img, mask) in zip(axs, panels):
            axx.imshow(np.clip(img, 0, 255).astype(np.uint8))
            if mask is not None:
                yy, xx = np.nonzero(mask)
                axx.scatter(xx, yy, s=1, c="red", alpha=0.35)
            axx.set_title(name)
            axx.axis("off")
        fig.tight_layout()
        out = os.path.expanduser("~/projects/PlanLiYe/experiments/outputs/w2_degrade_vis.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=120)
        print(f"已保存 {out}")
        return

    pos, ax, reasons, jumps = [], [], {}, 0
    prevC, prevA = None, None
    t0 = time.perf_counter()
    for fp in sorted(glob.glob(f"{sd}/left/frame_*.png")):
        i = int(os.path.basename(fp)[6:10])
        imgL = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
        imgR = np.array(Image.open(f"{sd}/right/frame_{i:04d}.png").convert("RGB")).astype(np.int16)
        seed = i  # 每帧独立但可复现

        maskL = maskR = None
        if args.kind == "noise":
            imgL = add_noise(imgL, args.level, seed)
            imgR = add_noise(imgR, args.level, seed)
        elif args.kind == "blur":
            imgL = blur_image(imgL, int(args.level))
            imgR = blur_image(imgR, int(args.level))
        elif args.kind == "downsample":
            imgL = downsample_image(imgL, int(args.level))
            imgR = downsample_image(imgR, int(args.level))

        C, A, Z, d, mml, mmr, reason = reconstruct_frame(imgL, imgR, bgL, bgR, meta)

        if args.kind == "occlude" and mml is not None and mmr is not None:
            mL2 = occlude_mask(silhouette(imgL, bgL, meta["thresh"]), args.level)
            mR2 = occlude_mask(silhouette(imgR, bgR, meta["thresh"]), args.level)
            C, A, Z, d, mml, mmr, reason = reconstruct_frame(
                imgL, imgR, bgL, bgR, meta, maskL=mL2, maskR=mR2)

        lab = json.load(open(f"{sd}/frame_{i:04d}.json"))["instr1"]
        TC = np.array(lab["pos"]); TD = quat_axis(lab["quat"])
        reason = reason or ""
        reasons[reason] = reasons.get(reason, 0) + 1
        if C is None or A is None:
            prevC, prevA = None, None
            continue
        pe = np.linalg.norm(C - TC) * 100
        ae = ang_err(A, TD)
        pos.append(pe); ax.append(ae)
        if prevC is not None:
            if np.linalg.norm(C - prevC) * 100 > 10 or ang_err(A, prevA) > 10:
                jumps += 1
        prevC, prevA = C, A

    pos = np.array(pos); ax = np.array(ax)
    print(f"== {args.seq} / {args.kind}={args.level} ==")
    print(f"  有效 {len(pos)}/100  原因 {reasons}")
    if len(pos):
        print(f"  位置 median {np.median(pos):.2f} cm / P95 {np.percentile(pos,95):.2f} cm")
        print(f"  长轴 median {np.median(ax):.2f} ° / P95 {np.percentile(ax,95):.2f} °")
        print(f"  成功@2cm5° {((pos<=2)&(ax<=5)).mean()*100:.1f}%   跳变 {jumps}")
    print(f"  耗时 {time.perf_counter()-t0:.1f} s")


if __name__ == "__main__":
    main()
