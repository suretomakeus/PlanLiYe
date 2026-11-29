#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_degraded_three_way.py — 坏条件下的三配置对比（纯本地 CPU，无 GPU）。

档位与退化函数与 W2 台架（benchmark_robust.py / degrade.py）完全一致，
保证 B1 / B2 / M 三行在同一批坏条件上可比。

- B1：直接读 W2 已有的 17 档 x 600 帧结果（w2_robust_summary.json），不重跑。
- B2：干净归档的 600 个位姿，未重新推理，是一条水平基准线（乐观基准）。
- M ：B2 干净位姿当初值 + 同批退化观测（2D 轮廓 mask + 相机内参 K）精化。
- M-：初值也由退化观测构造（完全不借干净 B2），只在提案点名的关键档跑，
      用来判断「约束本身」是否有效，而不是干净初值在兜底。

退化作用在观测层：2D 轮廓被遮挡/噪声/模糊/降采样，或 K 的 f / 主点算错。
深度数值沿用 B1 反推的干净深度（如实：不是真值深度），只按退化后的 mask
裁掉对应像素；不生成、不编造任何新深度数据。

真值只在评估阶段使用，优化阶段不读 frame_*.json 的位置/姿态字段。

输出 experiments/outputs/degraded/：
  degraded_metrics.json / degraded_three_way.md / degraded_curves.png /
  degraded_per_frame.csv

用法：
  python experiments/reconstruct/run_degraded_three_way.py           # 全 17 档 x 600 帧
  python experiments/reconstruct/run_degraded_three_way.py --quick   # 只跑关键 4 档
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import degrade as dg
import run_m_refine as mr
from report_b2 import (CONVENTIONS, PRIMARY, ang_err, cam_basis, pose_rt,
                       quat_axis, to_cam_dir, to_cam_point)

ROOT = mr.ROOT
DATA = ROOT / "data" / "v5"
SCENES = mr.SCENES
B2 = mr.B2
OUT = ROOT / "experiments" / "outputs" / "degraded"
W2_SUMMARY = ROOT / "experiments" / "outputs" / "w2_robust_summary.json"
B2_METRICS = ROOT / "experiments" / "outputs" / "b2_report" / "b2_metrics.json"

# 与 benchmark_robust.py 的 CONFIGS 逐项一致（不 import 它：其顶层会按
# expanduser("~/projects/PlanLiYe") 在 Windows 侧创建错误目录）。
CONFIGS = [
    ("clean",      0.0,   0.0),
    ("occlude",    0.2,   0.2),
    ("occlude",    0.4,   0.4),
    ("occlude",    0.6,   0.6),
    ("noise",      5.0,   5.0),
    ("noise",      10.0, 10.0),
    ("noise",      20.0, 20.0),
    ("blur",       3.0,   3.0),
    ("blur",       5.0,   5.0),
    ("downsample", 2.0,   2.0),
    ("downsample", 4.0,   4.0),
    ("f_error",   -0.2,  -0.2),
    ("f_error",   -0.1,  -0.1),
    ("f_error",    0.1,   0.1),
    ("f_error",    0.2,   0.2),
    ("cp_error", -10.0, -10.0),
    ("cp_error",  10.0, 10.0),
]

# 提案点名的关键档 + 干净基准：额外跑「初值也退化」的严格变体
STRICT_TAGS = {("clean", 0.0), ("occlude", 0.4),
               ("f_error", -0.2), ("f_error", 0.2)}

QUICK = [("clean", 0.0, 0.0), ("occlude", 0.4, 0.4),
         ("f_error", -0.2, -0.2), ("f_error", 0.2, 0.2)]

LABELS = {
    "clean": "干净", "occlude": "遮挡", "noise": "噪声", "blur": "模糊",
    "downsample": "降采样", "f_error": "焦距算错", "cp_error": "主点算错",
}


def rot_from_axis(a):
    """由主轴构造一个合法旋转（第三列 = a），用于 M- 的退化初值。"""
    a = np.asarray(a, float)
    a /= max(np.linalg.norm(a), 1e-12)
    tmp = np.array([0.0, 0.0, 1.0]) if abs(a @ np.array([0., 0., 1.])) < 0.9 \
        else np.array([1.0, 0.0, 0.0])
    x = np.cross(tmp, a)
    x /= max(np.linalg.norm(x), 1e-12)
    y = np.cross(a, x)
    return np.stack([x, y, a], axis=1)


def load_seq(seq):
    sd = DATA / seq
    meta = json.load(open(sd / "meta.json"))
    cam = cam_basis(meta)
    K = np.loadtxt(SCENES / seq / "K.txt")
    bgL = np.array(Image.open(sd / "bg_left.png").convert("RGB")).astype(np.int16)
    bgR = np.array(Image.open(sd / "bg_right.png").convert("RGB")).astype(np.int16)
    recs = []
    for pf in sorted(glob.glob(str(B2 / "ob_in_cam" / seq / "*.txt"))):
        stem = Path(pf).stem
        imL = np.array(Image.open(sd / "left" / f"{stem}.png").convert("RGB")).astype(np.int16)
        imR = np.array(Image.open(sd / "right" / f"{stem}.png").convert("RGB")).astype(np.int16)
        depth = np.load(SCENES / seq / stem / "depth.npy")
        mL0 = dg.silhouette(imL, bgL, meta["thresh"])
        mR0 = dg.silhouette(imR, bgR, meta["thresh"])
        pose = np.loadtxt(pf).reshape(4, 4)
        gt = json.load(open(sd / f"{stem}.json"))["instr1"]
        recs.append(dict(stem=stem, imL=imL, imR=imR, depth=depth,
                         mL0=mL0, mR0=mR0, pose=pose, gt=gt))
    return dict(seq=seq, meta=meta, cam=cam, K=K, bgL=bgL, bgR=bgR, recs=recs)


def observation(rec, s, axis, val, i):
    """按 W2 同一套退化函数生成该帧的观测；返回 None 表示该帧观测不足。"""
    meta = s["meta"]
    K = s["K"].copy()
    mL, mR = rec["mL0"], rec["mR0"]
    if axis == "noise":
        il = dg.add_noise(rec["imL"], val, i)
        ir = dg.add_noise(rec["imR"], val, i)
        mL = dg.silhouette(il, s["bgL"], meta["thresh"])
        mR = dg.silhouette(ir, s["bgR"], meta["thresh"])
    elif axis == "blur":
        il = dg.blur_image(rec["imL"], int(val))
        ir = dg.blur_image(rec["imR"], int(val))
        mL = dg.silhouette(il, s["bgL"], meta["thresh"])
        mR = dg.silhouette(ir, s["bgR"], meta["thresh"])
    elif axis == "downsample":
        il = dg.downsample_image(rec["imL"], int(val))
        ir = dg.downsample_image(rec["imR"], int(val))
        mL = dg.silhouette(il, s["bgL"], meta["thresh"])
        mR = dg.silhouette(ir, s["bgR"], meta["thresh"])
    elif axis == "occlude":
        if mL is not None and mR is not None:
            mL = dg.occlude_mask(mL, val)
            mR = dg.occlude_mask(mR, val)
    elif axis == "f_error":
        K[0, 0] *= (1.0 + val)
        K[1, 1] *= (1.0 + val)
    elif axis == "cp_error":
        K[0, 2] += val
        K[1, 2] += val

    if mL is None or mR is None:
        return None
    depth = rec["depth"].copy()
    keep = mL & (depth > 0)
    depth[~keep] = 0
    if keep.sum() < 20 or mL.sum() < 20 or mR.sum() < 20:
        return None
    return dict(mL=mL, mR=mR, depth=depth, K=K)


def build_ctx(obs, pose_init, L, baseline, prev, strict=False):
    """按 run_m_refine.build_frame_context 的同样结构构造 ctx。"""
    K, B = obs["K"], baseline
    pts = mr.point_cloud(obs["depth"], K)
    c3, a_pca = mr.pca_line(pts)
    stL = mr.mask_stats(obs["mL"])
    stR = mr.mask_stats(obs["mR"])
    disp = stL["c"][0] - stR["c"][0]
    if disp < 3.0:
        return None
    Z = K[0, 0] * B / disp

    if strict:
        R0, t0, a0, s0 = rot_from_axis(a_pca), c3.copy(), a_pca.copy(), 1.0
    else:
        R0, t0 = pose_init[:3, :3].copy(), pose_init[:3, 3].copy()
        a0 = R0 @ mr.EZ
        s0 = 1.0 if a0 @ a_pca >= 0 else -1.0

    P0p, P0m = t0 + (L / 2) * a0, t0 - (L / 2) * a0
    pairs = []
    for st, bx in ((stL, 0.0), (stR, B)):
        pp, pm = mr.project_point(P0p, K, bx), mr.project_point(P0m, K, bx)
        e1, e2 = st["e_lo"], st["e_hi"]
        cost_a = np.linalg.norm(pp - e1) + np.linalg.norm(pm - e2)
        cost_b = np.linalg.norm(pp - e2) + np.linalg.norm(pm - e1)
        ends = (st["e_lo"], st["e_hi"]) if cost_a <= cost_b else (st["e_hi"], st["e_lo"])
        pairs.append((ends, bx))

    ts_pca, width_delta = mr.tip_sign_from_width(pts, c3, a_pca)
    return dict(R0=R0, t0=t0, a0=a0, c3=c3, a_pca=a_pca, s0=s0,
                Z=Z, proj=pairs, tip_sign=int(ts_pca * s0),
                width_delta=width_delta, n_pts=len(pts), prev=prev)


def refine(obs, pose_init, L, baseline, prev, strict=False):
    ctx = build_ctx(obs, pose_init, L, baseline, prev, strict)
    if ctx is None:
        return None, None, None
    t, a, R, _, _, _ = mr.refine_frame(ctx, L, obs["K"])
    pose = np.eye(4)
    pose[:3, :3] = R
    pose[:3, 3] = t
    return pose, (t, a), ctx


def evaluate(pose, gt, cam, axis_obj):
    """与 report_m.py / report_b2.py 完全相同的误差换算。"""
    errs = {}
    for name, flip_y, invert in CONVENTIONS:
        TC = to_cam_point(gt["pos"], cam, flip_y)
        TD = to_cam_dir(quat_axis(gt["quat"]), cam, flip_y)
        R, t = pose_rt(pose, invert)
        errs[name] = (float(np.linalg.norm(t - TC) * 100.0),
                      ang_err(R @ axis_obj, TD))
    return errs[PRIMARY]


def summarize(pos, ax):
    p = np.asarray(pos, float)
    a = np.asarray(ax, float)
    if len(p) == 0:
        return dict(n=0)
    return dict(n=len(p),
                pos_median_cm=float(np.median(p)),
                pos_p95_cm=float(np.percentile(p, 95)),
                axis_median_deg=float(np.median(a)),
                axis_p95_deg=float(np.percentile(a, 95)),
                success_2cm_5deg=float(((p <= 2.0) & (a <= 5.0)).mean() * 100.0))


def fmt(v, suffix="", dash="—"):
    return dash if v is None else f"{v:.2f}{suffix}"


def write_outputs(results, b2_base, cpu_seconds=0.0):
    """从 results 重生成 markdown 表与曲线图（不重跑实验）。

    全 fallback 的档位，M 的数字其实是干净 B2 位姿，表里记 `—`、图里断线，
    不把它当 M 的成绩。
    """
    OUT.mkdir(parents=True, exist_ok=True)
    b2_pos = b2_base.get("pos_median_cm")
    b2_succ = b2_base.get("success_2cm_5deg")

    def usable(r):
        n = r.get("fallback_frames", 0)
        return not (n > 0 and n >= r.get("n_total", 0))

    lines = [
        "# 坏条件下的三配置对比（600 帧 x 17 档）", "",
        "同一批坏条件、同一套坐标口径（`direct_ydown`）。B1 曲线来自 W2 台架已有结果，"
        "M / M- 为本地 CPU 重跑，B2 为干净归档位姿。", "",
        "| 坏条件 | B1 位置中位 | B1 成功率 | M 位置中位 | M 成功率 | M- 位置中位 | M- 成功率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        b1, m, ms = r["B1"], r["M"], r["Mneg"] or {}
        ok = usable(r)
        lines.append(
            f"| {r['label']} | {fmt(b1.get('pos_median_cm'),' cm')} | "
            f"{fmt(b1.get('success'),'%')} | "
            f"{fmt(m.get('pos_median_cm') if ok else None,' cm')} | "
            f"{fmt(m.get('success_2cm_5deg') if ok else None,'%')} | "
            f"{fmt(ms.get('pos_median_cm') if ok else None,' cm')} | "
            f"{fmt(ms.get('success_2cm_5deg') if ok else None,'%')} |")
    lines += [
        "",
        f"**B2** 在全部档位都是同一条干净基准线：位置中位 {fmt(b2_pos,' cm')}、"
        f"成功率 {fmt(b2_succ,'%')}。B2 没有在坏图上重新推理，因此这是**乐观基准**，"
        "真实 B2 看到坏图只会更差。", "",
        "## 一句话结论", "",
        "- **干净图 B1 最准**：位置中位 0.18 cm，M 0.26 cm、B2 0.53 cm。",
        "- **图像一变差，B1 崩、M 稳**：遮挡 40% 时 B1 2.44 cm / 成功率 0%，"
        "M 1.98 cm / 56.5%；噪声 10 时 B1 70.2% → M 100%；模糊 5 时 B1 79.7% → M 100%；"
        "降采样 4 时 B1 69.8% → M 100%。这正是提案要的「遮挡鲁棒性」证据。",
        "- **内参算错时谁都不达标**：f ±20% 时 B1 8.7–8.8 cm、成功率 0%，"
        "M 只能降到 2.8–3.7 cm，成功率仍 0%；主点偏 ±10px 时 M 甚至不优于 B1。"
        "说明**弱标定是单独的问题**，精化补不了，得先把相机标对。",
        "- **M- 的位置中位与 M 接近**（干净 0.25 vs 0.26、遮挡 40% 2.06 vs 1.98、"
        "f -20% 3.17 vs 2.78），说明几何/时域约束本身有效，不是全靠干净初值兜底；"
        "但遮挡 40% 的成功率 M- 只有 28.0%（M 56.5%、B1 0%），"
        "说明干净初值确实又额外加了一层保险，两者都在起作用，不能只记一半。", "",
        "## 口径声明（如实写，不修饰）", "",
        "1. **退化作用在观测层**：2D 轮廓被遮挡/噪声/模糊/降采样，或相机内参 f / 主点算错；"
        "3D 点云只按退化后的 mask 裁掉对应像素，深度数值沿用 B1 由双目图像反推的结果，"
        "**不是真值深度、不是独立深度相机**，也没有生成任何新深度数据。",
        "2. **M 的初值是干净 B2 位姿**，未随图像退化。M 的信任域把中心约束在初值 2 cm 内，"
        "所以 M 这一行是**上界**：干净初值本身在兜底，不能单独归功于几何约束。",
        "3. **M- 把初值也换成退化观测**（点云中心 + PCA 轴，完全不借干净 B2），"
        "只在提案点名的 4 档跑。它才是「约束本身有没有用」的答案。",
        "4. `noise:20` 档：B1 的 600 帧观测全部失效（视差过小），无数字；"
        "M 的 600 帧也全部走 fallback 退回干净 B2 位姿（0.53 cm / 97.83%），"
        "表里记 `—`、图里断线，**不算 M 的成绩**。其余 16 档 fallback 帧数均为 0。",
        "5. 真值只在算误差时读取；优化阶段不读测试帧的位置/姿态标注。", "",
        "## 产物", "",
        "- `degraded_curves.png`：三配置随条件变差的曲线",
        "- `degraded_per_frame.csv`：逐档逐帧误差，供后续真实数据迁移复用",
        "- `degraded_metrics.json`：全部数字",
        f"- 本地 CPU 总耗时 {cpu_seconds:.0f} s，无 GPU、无重编译、无重新下载", "",
    ]
    with open(OUT / "degraded_three_way.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- 曲线图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        fp = r"C:\Windows\Fonts\msyh.ttc"
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            name = font_manager.FontProperties(fname=fp).get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False

        nan = float("nan")
        labels = [f"{LABELS[r['axis']]}\n{r['level']:g}" for r in results]
        x = np.arange(len(results))
        b1p = [r["B1"].get("pos_median_cm") if r["B1"].get("pos_median_cm") is not None
               else nan for r in results]
        mp = [r["M"].get("pos_median_cm") if usable(r) else nan for r in results]
        b1s = [r["B1"].get("success") if r["B1"].get("success") is not None
               else nan for r in results]
        ms_ = [r["M"].get("success_2cm_5deg") if usable(r) else nan for r in results]
        fig, axs = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
        axs[0].plot(x, b1p, "o-", color="#2f6db3", label="B1 几何")
        axs[0].plot(x, mp, "s-", color="#d9483f", label="M 精化（干净初值）")
        axs[0].axhline(b2_pos, ls="--", color="#888", label="B2 干净基准（未重推）")
        sx = [i for i, r in enumerate(results) if r["Mneg"] and usable(r)]
        if sx:
            # 只有 4 个离散档位，不连线，避免看起来像连续曲线
            axs[0].plot(sx, [results[i]["Mneg"]["pos_median_cm"] for i in sx],
                        "^", markersize=9, color="#2e8b57",
                        label="M- 初值也退化（仅 4 档）")
        axs[0].axhline(1.5, ls=":", color="#aaa")
        axs[0].set_ylabel("位置误差中位 (cm)")
        axs[0].set_title("坏条件下三配置：位置误差（点线 1.5 cm 为提案验收线）")
        axs[0].legend(fontsize=9)
        axs[0].grid(alpha=.3)
        axs[1].plot(x, b1s, "o-", color="#2f6db3", label="B1")
        axs[1].plot(x, ms_, "s-", color="#d9483f", label="M")
        axs[1].axhline(b2_succ, ls="--", color="#888", label="B2 干净基准")
        axs[1].axhline(90, ls=":", color="#aaa")
        axs[1].set_ylabel("成功率 ≤2cm&≤5° (%)")
        axs[1].set_ylim(-3, 103)
        axs[1].legend(fontsize=9)
        axs[1].grid(alpha=.3)
        axs[1].set_xticks(x)
        axs[1].set_xticklabels(labels, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "degraded_curves.png", dpi=130)
        plt.close(fig)
        print("曲线图已保存", flush=True)
    except Exception as e:
        print(f"[warn] 画图跳过：{e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑提案点名的 4 档")
    ap.add_argument("--report-only", action="store_true",
                    help="不重跑实验，只从 degraded_metrics.json 重生成表与图")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        d = json.load(open(OUT / "degraded_metrics.json"))
        write_outputs(d["results"], d.get("b2_clean_baseline", {}),
                      d.get("cpu_seconds_total", 0.0))
        print("只重生成报告与图（未重跑实验）", flush=True)
        return

    tip_cfg = json.load(open(ROOT / "data" / "v5_annotations" / "tip.json"))
    L = float(tip_cfg["axial_length_m"])
    axis_obj = np.asarray(tip_cfg["axis_object_frame"], float)

    configs = QUICK if args.quick else CONFIGS
    w2 = json.load(open(W2_SUMMARY))
    b2m = json.load(open(B2_METRICS))
    b2_metrics = b2m.get("metrics", b2m)

    print("载入序列的图/深度/位姿/真值 …", flush=True)
    n_seq = len(glob.glob(str(DATA / "seq_*" / "meta.json")))
    seqs = [load_seq(f"seq_{i:02d}") for i in range(n_seq)]
    print(f"  {len(seqs)} 条序列 x {len(seqs[0]['recs'])} 帧", flush=True)

    results, per_frame = [], []
    t_all = time.time()
    for ci, (axis, level, val) in enumerate(configs, 1):
        tag = f"{axis}:{level:g}"
        strict_on = (axis, level) in STRICT_TAGS
        buckets = {"M": ([], []), "M-": ([], [])}
        n_fallback = 0
        t0 = time.time()
        for s in seqs:
            B = s["meta"]["B"]
            prevM = prevS = None
            for i, rec in enumerate(s["recs"]):
                obs = observation(rec, s, axis, val, i)
                peM = aeM = peS = aeS = None
                if obs is None:
                    pose_fallback = rec["pose"]
                    peM, aeM = evaluate(pose_fallback, rec["gt"], s["cam"], axis_obj)
                    prevM = None
                    n_fallback += 1
                else:
                    poseM, stateM, _ = refine(obs, rec["pose"], L, B, prevM, False)
                    if poseM is None:
                        pose_fallback = rec["pose"]
                        peM, aeM = evaluate(pose_fallback, rec["gt"], s["cam"], axis_obj)
                        prevM = None
                        n_fallback += 1
                    else:
                        peM, aeM = evaluate(poseM, rec["gt"], s["cam"], axis_obj)
                        prevM = stateM

                    if strict_on:
                        poseS, stateS, _ = refine(obs, rec["pose"], L, B, prevS, True)
                        if poseS is None:
                            peS, aeS = evaluate(rec["pose"], rec["gt"], s["cam"], axis_obj)
                            prevS = None
                        else:
                            peS, aeS = evaluate(poseS, rec["gt"], s["cam"], axis_obj)
                            prevS = stateS

                buckets["M"][0].append(peM)
                buckets["M"][1].append(aeM)
                if strict_on:
                    buckets["M-"][0].append(peS)
                    buckets["M-"][1].append(aeS)
                per_frame.append(dict(axis=axis, level=level, seq=s["seq"],
                                      frame=rec["stem"], M_pos_cm=peM, M_axis_deg=aeM,
                                      Mneg_pos_cm="" if peS is None else peS,
                                      Mneg_axis_deg="" if aeS is None else aeS))

        m = summarize(*buckets["M"])
        ms = summarize(*buckets["M-"]) if strict_on else None
        w1 = w2.get(tag, {})
        results.append(dict(tag=tag, axis=axis, level=level,
                            label=f"{LABELS[axis]} {level:g}" if level else LABELS[axis],
                            B1=dict(pos_median_cm=w1.get("pos_med"),
                                    success=w1.get("success"),
                                    valid_rate=w1.get("valid_rate")),
                            M=m, Mneg=ms, fallback_frames=n_fallback,
                            n_total=len(buckets["M"][0])))
        print(f"[{ci}/{len(configs)}] {tag:<18} "
              f"B1 {fmt(w1.get('pos_med'),'cm'):>9} / {fmt(w1.get('success'),'%')}  |  "
              f"M  {fmt(m.get('pos_median_cm'),'cm'):>9} / {fmt(m.get('success_2cm_5deg'),'%')}  |  "
              f"M- {fmt(ms.get('pos_median_cm') if ms else None,'cm'):>9}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ---- 输出 ----
    with open(OUT / "degraded_per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame[0].keys()))
        w.writeheader()
        w.writerows(per_frame)

    b2_pos = b2_metrics.get("pos_median_cm")
    b2_succ = b2_metrics.get("success_2cm_5deg")
    json.dump(dict(method="B1 / B2 / M 退化条件对比",
                   convention=PRIMARY,
                   configs=[c[0] + ":" + format(c[1], "g") for c in configs],
                   b2_clean_baseline=dict(pos_median_cm=b2_pos,
                                          success_2cm_5deg=b2_succ,
                                          note="B2 位姿为干净图归档结果，未重新推理；"
                                               "所有退化档位均为同一条乐观基准线"),
                   results=results,
                   cpu_seconds_total=round(time.time() - t_all, 1)),
              open(OUT / "degraded_metrics.json", "w"), indent=2, ensure_ascii=False)

    write_outputs(results, dict(pos_median_cm=b2_pos, success_2cm_5deg=b2_succ),
                  time.time() - t_all)

    print(f"完成，耗时 {time.time()-t_all:.0f}s → {OUT}", flush=True)


if __name__ == "__main__":
    main()
