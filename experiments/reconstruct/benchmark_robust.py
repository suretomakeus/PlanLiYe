"""
benchmark_robust.py — W2 退化台架（第 3 步）

在 v5 全 600 帧上，把 5 类坏条件逐一加进去，看位置/长轴误差和跳变怎么变。
重建数学来自 degrade.py（复制自 evaluate_baseline.py），本文件只负责批量跑和画图。

输出：
  experiments/outputs/w2_robust_frames.csv
  experiments/outputs/w2_robust_summary.json
  experiments/outputs/w2_robust_curves.png
"""
import numpy as np
import json, os, glob, time
from PIL import Image

from degrade import (silhouette, measure, quat_axis, ang_err, reconstruct_frame,
                     add_noise, blur_image, downsample_image, occlude_mask)

ROOT = os.path.expanduser("~/projects/PlanLiYe")
DATA = f"{ROOT}/data/v5"
OUT = f"{ROOT}/experiments/outputs"
os.makedirs(OUT, exist_ok=True)

# (轴名, 强度, 传给退化函数的实际值)
CONFIGS = [
    ("clean",      0.0,   0.0),
    ("occlude",    0.2,   0.2),
    ("occlude",    0.4,   0.4),
    ("occlude",    0.6,   0.6),
    ("noise",      5.0,   5.0),
    ("noise",      10.0,  10.0),
    ("noise",      20.0,  20.0),
    ("blur",       3.0,   3.0),
    ("blur",       5.0,   5.0),
    ("downsample", 2.0,   2.0),
    ("downsample", 4.0,   4.0),
    ("f_error",   -0.2,  -0.2),
    ("f_error",   -0.1,  -0.1),
    ("f_error",    0.1,   0.1),
    ("f_error",    0.2,   0.2),
    ("cp_error", -10.0, -10.0),
    ("cp_error",  10.0,  10.0),
]


def main():
    import pandas as pd
    rows = []
    t0 = time.perf_counter()

    for sd in sorted(glob.glob(f"{DATA}/seq_*")):
        seq = os.path.basename(sd)
        meta = json.load(open(f"{sd}/meta.json"))
        bgL = np.array(Image.open(f"{sd}/bg_left.png").convert("RGB")).astype(np.int16)
        bgR = np.array(Image.open(f"{sd}/bg_right.png").convert("RGB")).astype(np.int16)

        # 每条序列的图片只读一次，所有退化配置共用
        imgs = []
        for fp in sorted(glob.glob(f"{sd}/left/frame_*.png")):
            i = int(os.path.basename(fp)[6:10])
            il = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
            ir = np.array(Image.open(f"{sd}/right/frame_{i:04d}.png").convert("RGB")).astype(np.int16)
            imgs.append((i, il, ir))

        clean_masks = [(silhouette(il, bgL, meta["thresh"]),
                        silhouette(ir, bgR, meta["thresh"])) for _, il, ir in imgs]

        for axis, level, val in CONFIGS:
            prevC = prevA = None
            for k, (i, il0, ir0) in enumerate(imgs):
                il, ir = il0, ir0
                ml = mr = None
                if axis == "noise":
                    il = add_noise(il, val, i)
                    ir = add_noise(ir, val, i)
                elif axis == "blur":
                    il = blur_image(il, int(val))
                    ir = blur_image(ir, int(val))
                elif axis == "downsample":
                    il = downsample_image(il, int(val))
                    ir = downsample_image(ir, int(val))
                elif axis == "occlude":
                    ml0, mr0 = clean_masks[k]
                    if ml0 is not None and mr0 is not None:
                        ml = occlude_mask(ml0, val)
                        mr = occlude_mask(mr0, val)

                f = cx = cy = None
                if axis == "f_error":
                    f = meta["f"] * (1.0 + val)
                elif axis == "cp_error":
                    cx = meta["res"][0] / 2 + val
                    cy = meta["res"][1] / 2 + val

                C, A, Z, d, m1, m2, reason = reconstruct_frame(
                    il, ir, bgL, bgR, meta, maskL=ml, maskR=mr, f=f, cx=cx, cy=cy)
                reason = reason or ""

                lab = json.load(open(f"{sd}/frame_{i:04d}.json"))["instr1"]
                TC = np.array(lab["pos"]); TD = quat_axis(lab["quat"])

                row = dict(axis=axis, level=level, seq=seq, frame=i,
                           valid=(C is not None and A is not None), reason=reason)
                if C is not None and A is not None:
                    pe = float(np.linalg.norm(C - TC) * 100)
                    ae = ang_err(A, TD)
                    jump = 0
                    if prevC is not None:
                        jump = int(np.linalg.norm(C - prevC) * 100 > 10 or ang_err(A, prevA) > 10)
                    prevC, prevA = C, A
                    row.update(pos_cm=pe, axis_deg=ae, jump=jump)
                else:
                    prevC = prevA = None
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/w2_robust_frames.csv", index=False)

    # ---------- 汇总 ----------
    summary = {}
    for (axis, level), g in df.groupby(["axis", "level"]):
        v = g[g.valid]
        d = dict(n_all=len(g), n_valid=len(v), valid_rate=float(len(v)/len(g)))
        if len(v):
            d.update(pos_med=float(v.pos_cm.median()), pos_p95=float(v.pos_cm.quantile(.95)),
                     axis_med=float(v.axis_deg.median()), axis_p95=float(v.axis_deg.quantile(.95)),
                     success=float(((v.pos_cm <= 2) & (v.axis_deg <= 5)).mean()*100),
                     jump_rate=float(v.jump.mean()*100),
                     fail_reasons=g[~g.valid].reason.value_counts().to_dict())
        else:
            d.update(fail_reasons=g.reason.value_counts().to_dict())
        summary[f"{axis}:{level:g}"] = d

    json.dump(summary, open(f"{OUT}/w2_robust_summary.json", "w"), indent=2, ensure_ascii=False)

    print(f"== W2 退化台架（{len(df)} 行，{time.perf_counter()-t0:.1f}s）==")
    print(f"{'轴':<11}{'强度':>7}{'有效':>8}{'位置中位':>9}{'位置P95':>9}{'长轴P95':>9}{'成功%':>8}{'跳变%':>8}")
    for axis, level, _ in CONFIGS:
        d = summary[f"{axis}:{level:g}"]
        if "pos_med" not in d:
            print(f"{axis:<11}{level:>7g}{d['n_valid']:>5}/{d['n_all']:<3}{'  分割全失效':>40}")
            continue
        print(f"{axis:<11}{level:>7g}{d['n_valid']:>5}/{d['n_all']:<3}"
              f"{d['pos_med']:>9.2f}{d['pos_p95']:>9.2f}{d['axis_p95']:>9.2f}"
              f"{d['success']:>8.1f}{d['jump_rate']:>8.1f}")

    # ---------- 画图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    axes = ["occlude", "noise", "blur", "downsample", "f_error", "cp_error"]
    fig, axs = plt.subplots(2, 3, figsize=(14, 8))
    for ax, axis in zip(axs.flat, axes):
        pts = []
        c0 = summary["clean:0"]
        pts.append((0.0, c0["pos_med"], c0["pos_p95"]))  # 每条轴都带上干净基准
        for name, x in sorted((float(kk.split(":")[1]), vv)
                              for kk, vv in summary.items()
                              if kk.startswith(axis + ":")):
            if "pos_med" in x:
                pts.append((abs(name), x["pos_med"], x["pos_p95"]))
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ax.plot(xs, [p[1] for p in pts], "o-", color="tab:blue", label="pos median")
        ax.plot(xs, [p[2] for p in pts], "^--", color="tab:orange", label="pos P95")
        ax.axhline(2.0, color="r", ls=":", label="2cm limit")
        ax.set_title(axis)
        ax.set_xlabel("severity")
        ax.set_ylabel("position error (cm)")
        if axis == "noise":
            ax.annotate("sigma=20: segmentation fails (0/600)",
                        xy=(10, 0.4), xycoords="data", fontsize=7, color="tab:red")
        ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout()
    png = f"{OUT}/w2_robust_curves.png"
    fig.savefig(png, dpi=120)
    print(f"已保存 {png}")


if __name__ == "__main__":
    main()
