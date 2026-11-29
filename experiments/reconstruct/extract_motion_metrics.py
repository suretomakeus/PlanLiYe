#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_motion_metrics.py — 提案 §3「轨迹量化指标」（纯本地 CPU 后处理）

只改这一个脚本；只读 m_trajectory.json 的预测结果，只重写 m_report 下 3 个产物：
  motion_descriptors.md / motion_descriptors.json / m_trajectory_3d.png
不碰 GPU、不重跑 B2/M、不写回 m_poses/、m_trajectory.json、m_per_frame.csv。

流程严格分两段，真值只在第二段出现：
  A. 纯预测段（严禁任何真值）：只读 axis_cam / tip_cam_m
     1) 逐帧连续锁定 180° 翻转 + 与原始 axis 的多数票全局定向
     2) savgol_filter(window_length=11, polyorder=2, axis=0) 平滑尖端轨迹
     3) 算「原始值 / 去翻转+滤波后」两套描述子
  B. 对照段（最后一步）：读 data/v5/seq_XX 真值，算真值描述子、
     处理后相对真值的尖端误差中位/P95，并画 3D 图

常数 tip_z_m = 0.0646698 m 是器械自身的物体系尖端偏移（几何参数，不是真值轨迹），
杆总长 L = 2 * tip_z_m。本脚本不读 tip.json、不读 m_per_frame.csv、不读 tip_err_cm。

用法：
  python experiments/reconstruct/extract_motion_metrics.py
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_b2 import cam_basis, quat_axis, to_cam_dir, to_cam_point  # noqa: E402

DEFAULT_OUT = ROOT / "experiments" / "outputs" / "m_report"
DEFAULT_DATA = ROOT / "data" / "v5"

# 器械几何常数：尖端在物体系的 z 偏移；杆总长 = 2 * tip_z
TIP_Z_M = 0.0646698
L_M = 2.0 * TIP_Z_M
# 平滑参数写死，不调参、不暴露成命令行选项
SG_WINDOW = 11
SG_POLY = 2


def gt_tip_trajectory(seq_dir, tip_z_m=TIP_Z_M):
    """【只在阶段 B 调用】真值尖端轨迹（相机系 cm）+ 真值伸长方向，口径同 report_m.py。"""
    meta = json.load(open(seq_dir / "meta.json", encoding="utf-8"))
    cam = cam_basis(meta)
    tips, dirs = [], []
    for jf in sorted(seq_dir.glob("frame_*.json")):
        gt = json.load(open(jf, encoding="utf-8"))["instr1"]
        TC = to_cam_point(gt["pos"], cam, True)
        TD = to_cam_dir(quat_axis(gt["quat"]), cam, True)
        tips.append(TC + TD * tip_z_m)
        dirs.append(TD / max(np.linalg.norm(TD), 1e-12))
    return np.asarray(tips, float) * 100.0, np.asarray(dirs, float)


def describe(P, dt):
    """序列级运动描述子。P: (n,3) 尖端轨迹，单位 cm。"""
    P = np.asarray(P, float)
    n = len(P)
    step = np.linalg.norm(np.diff(P, axis=0), axis=1) if n > 1 else np.zeros(0)
    speed = step / dt

    v = np.diff(P, axis=0) / dt
    a = np.diff(v, axis=0) / dt if len(v) > 1 else np.zeros((0, 3))
    j = np.diff(a, axis=0) / dt if len(a) > 1 else np.zeros((0, 3))
    jerk_rms = float(np.sqrt(np.mean(np.sum(j ** 2, axis=1)))) if len(j) else 0.0

    if len(a):
        vv = v[:len(a)]
        denom = np.maximum(np.linalg.norm(vv, axis=1) ** 3, 1e-9)
        kappa = np.linalg.norm(np.cross(vv, a), axis=1) / denom
    else:
        kappa = np.zeros(0)

    turns = np.zeros(0)
    if len(v) > 1:
        u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        turns = np.degrees(np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1, 1)))

    span = np.ptp(P, axis=0)
    m = dict(
        n_frames=int(n),
        path_length_cm=float(step.sum()),
        duration_s=float((n - 1) * dt),
        speed_mean_cm_s=float(speed.mean()) if len(speed) else 0.0,
        speed_max_cm_s=float(speed.max()) if len(speed) else 0.0,
        jerk_rms_cm_s3=jerk_rms,
        curvature_median_1_per_cm=float(np.median(kappa)) if len(kappa) else 0.0,
        curvature_p95_1_per_cm=float(np.percentile(kappa, 95)) if len(kappa) else 0.0,
        turn_mean_deg=float(np.mean(turns)) if len(turns) else 0.0,
        turn_p95_deg=float(np.percentile(turns, 95)) if len(turns) else 0.0,
        span_x_cm=float(span[0]), span_y_cm=float(span[1]), span_z_cm=float(span[2]),
        bbox_volume_cm3=float(np.prod(span)),
    )
    return m, step


def lock_180_flips(axis, tip_m):
    """阶段 A-1：逐帧连续锁定 180° 翻转 + 多数票全局定向。

    输入只有预测的 axis_cam / tip_cam_m，绝不接触真值。
    翻转公式（用户指定）：axis_new = -axis_old；tip_new = tip_old - L * axis_old，L = 2*tip_z_m。
    """
    A_raw = np.asarray(axis, float).copy()
    A_raw /= np.maximum(np.linalg.norm(A_raw, axis=1, keepdims=True), 1e-12)
    A = A_raw.copy()
    P = np.asarray(tip_m, float).copy()          # 单位 m
    n = len(A)

    def flip(i):
        a_old = A[i].copy()
        A[i] = -a_old
        P[i] = P[i] - L_M * a_old

    frame_flips = []
    # 逐帧连续锁定：比较的是「上一帧已修正后」的轴，连续翻转段才不会来回翻
    for t in range(1, n):
        if float(np.dot(A[t], A[t - 1])) < 0.0:
            flip(t)
            frame_flips.append(t)

    # 全局定向：统计与原始 axis_cam 同向的帧数，不到一半就把整条序列统一再翻一次
    same = int(np.count_nonzero(np.sum(A * A_raw, axis=1) > 0.0))
    global_flip = bool(same * 2 < n)
    if global_flip:
        for i in range(n):
            flip(i)

    neg_dots = int(np.count_nonzero(np.sum(A[1:] * A[:-1], axis=1) < 0.0))
    info = dict(
        n_frames=n,
        flipped_frames=frame_flips,
        n_frame_flips=len(frame_flips),
        same_as_raw=same,
        global_flip=global_flip,
        remaining_negative_axis_dots=neg_dots,
    )
    return A, P, info


def smooth_tip(P_cm):
    """阶段 A-2：对去翻转后的 (100,3) 尖端坐标做固定参数 Savitzky-Golay 平滑。"""
    from scipy.signal import savgol_filter
    return np.asarray(
        savgol_filter(P_cm, window_length=SG_WINDOW, polyorder=SG_POLY, axis=0), float)


def plot_3d(seq, r, out_png, arrow_every):
    """seq_00：真值（蓝虚线）/ 原始抖动（浅红细线）/ 去翻转+滤波后（深红粗线）+ 伸长方向箭头。"""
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

    raw, clean, gt = r["tip_raw_cm"], r["tip_clean_cm"], r["gt_cm"]
    fig = plt.figure(figsize=(10.4, 8.2))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], "--", color="#2f6db3", lw=2.0,
            alpha=.9, label="真值（蓝虚线）")
    ax.plot(raw[:, 0], raw[:, 1], raw[:, 2], "-", color="#f0a49c", lw=1.0,
            alpha=.85, label="原始抖动（浅红细线）")
    ax.plot(clean[:, 0], clean[:, 1], clean[:, 2], "-", color="#8c2d24", lw=2.8,
            alpha=.98, label="去翻转 + 滤波后（深红粗线）")
    ax.scatter(*clean[0], color="#8c2d24", s=42, marker="o")
    ax.scatter(*clean[-1], color="#8c2d24", s=52, marker="s")

    allp = np.vstack([clean, gt, raw])
    span = np.maximum(np.ptp(allp, axis=0), 1e-6)
    alen = 0.24 * float(span.min())
    idx = list(range(0, len(clean), max(1, arrow_every)))
    ax.quiver(clean[idx, 0], clean[idx, 1], clean[idx, 2],
              r["axis_clean"][idx, 0], r["axis_clean"][idx, 1], r["axis_clean"][idx, 2],
              length=alen, normalize=True, color="#f08c24",
              arrow_length_ratio=.35, linewidth=1.6, label="去翻转后的器械伸长方向")

    ax.set_box_aspect(tuple(span))
    ax.set_xlabel("X (cm)"), ax.set_ylabel("Y (cm)"), ax.set_zlabel("Z (cm)")
    ax.set_title(f"{seq} · 尖端三维轨迹（相机系）\n"
                 f"路径 原始 {r['M_raw']['path_length_cm']:.1f} / 处理后 "
                 f"{r['M_clean']['path_length_cm']:.1f} / 真值 {r['GT']['path_length_cm']:.1f} cm"
                 f" ｜ 处理后误差中位 {r['tip_err_clean_median_cm']:.2f} cm", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=.3)
    try:
        ax.view_init(elev=22, azim=-58)
    except Exception:
        pass
    fig.suptitle("去 180° 翻转 + 全局平滑 · 原始 / 处理后 / 真值对照", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_markdown(records, cfg, out_md):
    def f(v, nd=2):
        return f"{v:.{nd}f}"

    metrics = [
        ("路径总长 cm", "path_length_cm", 2),
        ("平均速度 cm/s", "speed_mean_cm_s", 2),
        ("最大速度 cm/s", "speed_max_cm_s", 2),
        ("平均转角 °", "turn_mean_deg", 2),
        ("转角 P95 °", "turn_p95_deg", 2),
        ("jerk RMS cm/s³", "jerk_rms_cm_s3", 1),
    ]
    L = [
        "# M 尖端轨迹 · 运动描述子（去 180° 翻转 + 全局平滑）", "",
        "纯本地 CPU 后处理：只读 `m_trajectory.json`，不碰模型、不碰 GPU、不重跑 M。",
        "6 条序列各 100 帧，名义 30 fps（`collect_data_v5.py` 注明「30fps 等效」），dt = 1/30 s。", "",
        "**处理两步，全程严禁真值**：① 逐帧连续锁定 180° 翻转 + 与原始 axis 的多数票全局定向；"
        "② 对去翻转后的 100×3 尖端坐标做 `savgol_filter(11, 2, axis=0)`。"
        "真值只在最后一步用来算对照误差与画图。", "",
        "## 1. 主表：原始值 / 去翻转+滤波后 / 真值（三列并排，不藏数据）", "",
        "| 序列 | 指标 | 原始值 | 去翻转+滤波后 | 真值 |",
        "|---|---|---|---|---|",
    ]
    for s, r in records.items():
        for label, key, nd in metrics:
            L.append(f"| {s} | {label} | {f(r['M_raw'][key], nd)} | "
                     f"{f(r['M_clean'][key], nd)} | {f(r['GT'][key], nd)} |")

    L += ["", "## 2. 工作空间（同样三列并排）", "",
          "| 序列 | 指标 | 原始值 | 去翻转+滤波后 | 真值 |",
          "|---|---|---|---|---|"]
    for s, r in records.items():
        for label, key, nd in [("X 跨度 cm", "span_x_cm", 2),
                               ("Y 跨度 cm", "span_y_cm", 2),
                               ("Z 跨度 cm", "span_z_cm", 2),
                               ("包围盒体积 cm³", "bbox_volume_cm3", 2)]:
            L.append(f"| {s} | {label} | {f(r['M_raw'][key], nd)} | "
                     f"{f(r['M_clean'][key], nd)} | {f(r['GT'][key], nd)} |")

    L += ["", "## 3. 去翻转统计 + 滤波有没有把轨迹抹歪", "",
          "| 序列 | 逐帧锁定翻转帧数 | 全局整体再翻 | 残余 dot<0 | 原始最大步长 cm | "
          "去翻转后最大步长 cm | 滤波后最大步长 cm | 原始误差 中位/P95 cm | 处理后误差 中位/P95 cm |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, r in records.items():
        v = r["flip"]
        L.append(f"| {s} | {v['n_frame_flips']} | {'是' if v['global_flip'] else '否'} | "
                 f"{v['remaining_negative_axis_dots']} | {f(r['max_step_raw_cm'])} | "
                 f"{f(r['max_step_locked_cm'])} | {f(r['max_step_clean_cm'])} | "
                 f"{f(r['tip_err_raw_median_cm'])} / {f(r['tip_err_raw_p95_cm'])} | "
                 f"{f(r['tip_err_clean_median_cm'])} / {f(r['tip_err_clean_p95_cm'])} |")

    all_clean = [r["M_clean"]["path_length_cm"] for r in records.values()]
    all_gt = [r["GT"]["path_length_cm"] for r in records.values()]
    all_turn = [r["M_clean"]["turn_mean_deg"] for r in records.values()]
    all_step = [r["max_step_clean_cm"] for r in records.values()]
    L += ["", "## 一句话结论", "",
          f"去翻转 + 固定 savgol 平滑后，6 条序列路径总长 {min(all_clean):.2f}–{max(all_clean):.2f} cm"
          f"（真值 {min(all_gt):.2f}–{max(all_gt):.2f} cm），"
          f"平均转角 {min(all_turn):.1f}–{max(all_turn):.1f}°；"
          f"处理后最大帧间步长 {max(all_step):.2f} cm，已无 13 cm 级的 180° 翻转跳变。", "",
          "对照表第 3 节同时给出「处理后相对真值的尖端误差中位/P95」与原始误差，"
          "用来确认滤波没有把轨迹抹歪；原始 / 处理后 / 真值三项都保留，不藏数据。", "",
          "## 口径说明（如实写）", "",
          f"1. **去翻转公式**（用户指定，单位 m）：`axis_new = -axis_old`，"
          f"`tip_new = tip_old - L * axis_old`，`L = 2 * {TIP_Z_M} m`。"
          "逐帧比较用的是上一帧**已修正**的轴，所以连续 5 帧整段翻转能连着修回来。",
          "2. **全局定向**：连续锁定后，统计与原始 `axis_cam` 同向（dot>0）的帧数；"
          "不到一半就把整条序列统一再翻一次。这是纯预测的多数票，完全不看真值。",
          "3. **平滑**：`scipy.signal.savgol_filter(window_length=11, polyorder=2, axis=0)`，"
          "固定一组参数跑完，不调参。",
          "4. **真值边界**：阶段 A（去翻转、滤波、原始/处理后描述子）只读 `m_trajectory.json`；"
          "不读 `m_per_frame.csv`、不读 `tip_err_cm`、不读 `data/v5` 真值、不读 `tip.json`。"
          "真值只在阶段 B 出现，用于真值描述子、对照误差和 3D 图。",
          "5. **原始产物未改**：`m_poses/`、`m_trajectory.json`、`m_per_frame.csv` 只读；"
          "本脚本只重写本目录的 `motion_descriptors.md`、`motion_descriptors.json`、`m_trajectory_3d.png`。",
          "6. 指标定义：路径总长 = 相邻帧尖端欧氏距离累加；速度 = 逐帧位移/dt；"
          "jerk RMS = 三阶差分/dt³ 的均方根；转角 = 相邻位移方向夹角。"
          "30 fps 是采集脚本的等效帧率，非实测时间戳。",
          "7. 逐帧原始 / 去翻转 / 处理后坐标与处理后 axis 全部存在 `motion_descriptors.json` 里，可复核。", "",
          "## 产物", "",
          "- `motion_descriptors.md`：本文件（三列并排主表 + 去翻转统计 + 误差核对）",
          "- `motion_descriptors.json`：全部数字 + 6 条序列逐帧坐标与 axis",
          f"- `m_trajectory_3d.png`：`{cfg['plotted_sequence']}` 真值 / 原始抖动 / 去翻转+滤波后 + 伸长方向箭头", ""]
    out_md.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default=str(DEFAULT_OUT / "m_trajectory.json"))
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seq", default="seq_00", help="画图的序列，默认 seq_00")
    ap.add_argument("--arrow-every", type=int, default=10)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    dt = 1.0 / args.fps
    traj = json.load(open(args.traj, encoding="utf-8"))["sequences"]

    cfg = dict(method="predict-only flip lock + fixed savgol smoothing",
               fps=args.fps, dt_s=dt, tip_z_m=TIP_Z_M, rod_length_m=L_M,
               savgol_window=SG_WINDOW, savgol_polyorder=SG_POLY,
               arrow_every=args.arrow_every, plotted_sequence=args.seq,
               truth_usage="阶段 B 仅用于对照误差 / 真值描述子 / 画图，不参与去翻转与滤波",
               inputs=dict(trajectory=str(args.traj), data=str(data)))

    # ===== 阶段 A：纯预测，严禁真值 =====
    records = {}
    for seq in sorted(traj.keys()):
        frames = traj[seq]["frames"]
        tip_m = np.asarray([x["tip_cam_m"] for x in frames], float)
        axis = np.asarray([x["axis_cam"] for x in frames], float)
        if len(tip_m) < SG_WINDOW:
            raise RuntimeError(f"{seq}: 帧数少于 savgol 窗口，拒绝继续")

        axis_lock, tip_lock_m, flipinfo = lock_180_flips(axis, tip_m)
        raw_cm = tip_m * 100.0
        locked_cm = tip_lock_m * 100.0
        clean_cm = smooth_tip(locked_cm)

        m_raw, step_raw = describe(raw_cm, dt)
        m_locked, step_locked = describe(locked_cm, dt)
        m_clean, step_clean = describe(clean_cm, dt)
        records[seq] = dict(
            M_raw=m_raw, M_locked=m_locked, M_clean=m_clean, flip=flipinfo,
            max_step_raw_cm=float(step_raw.max()),
            max_step_locked_cm=float(step_locked.max()),
            max_step_clean_cm=float(step_clean.max()),
            tip_raw_cm=raw_cm, tip_locked_cm=locked_cm, tip_clean_cm=clean_cm,
            axis_clean=axis_lock,
        )
        print(f"  {seq}: 逐帧翻转 {flipinfo['n_frame_flips']} 帧 | 全局再翻 "
              f"{'是' if flipinfo['global_flip'] else '否'} | 残余 dot<0 "
              f"{flipinfo['remaining_negative_axis_dots']} | 路径 原始 "
              f"{m_raw['path_length_cm']:.2f} -> 处理后 {m_clean['path_length_cm']:.2f} cm | "
              f"最大步长 {records[seq]['max_step_clean_cm']:.2f} cm", flush=True)

    # ===== 阶段 B：真值只在这里出现，做对照误差 =====
    for seq in sorted(records):
        r = records[seq]
        gt_cm, axis_gt = gt_tip_trajectory(data / seq)
        if len(gt_cm) != len(r["tip_clean_cm"]):
            raise RuntimeError(f"{seq}: 真值 {len(gt_cm)} 帧 vs 轨迹 "
                               f"{len(r['tip_clean_cm'])} 帧，拒绝继续")
        g, _ = describe(gt_cm, dt)
        e_clean = np.linalg.norm(r["tip_clean_cm"] - gt_cm, axis=1)
        e_raw = np.linalg.norm(r["tip_raw_cm"] - gt_cm, axis=1)
        r["GT"] = g
        r["gt_cm"] = gt_cm
        r["axis_gt"] = axis_gt
        r["tip_err_clean_median_cm"] = float(np.median(e_clean))
        r["tip_err_clean_p95_cm"] = float(np.percentile(e_clean, 95))
        r["tip_err_raw_median_cm"] = float(np.median(e_raw))
        r["tip_err_raw_p95_cm"] = float(np.percentile(e_raw, 95))

    # ---- JSON：三套描述子 + 逐帧坐标，全部可复核 ----
    slim = {}
    for s, r in records.items():
        slim[s] = {k: r[k] for k in (
            "M_raw", "M_locked", "M_clean", "GT", "flip",
            "max_step_raw_cm", "max_step_locked_cm", "max_step_clean_cm",
            "tip_err_clean_median_cm", "tip_err_clean_p95_cm",
            "tip_err_raw_median_cm", "tip_err_raw_p95_cm")}
        for key in ("tip_raw_cm", "tip_locked_cm", "tip_clean_cm", "axis_clean"):
            slim[s][key] = np.round(np.asarray(r[key], float), 5).tolist()
    json.dump(dict(method=cfg["method"], config=cfg, sequences=slim),
              open(out / "motion_descriptors.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    build_markdown(records, cfg, out / "motion_descriptors.md")

    if args.seq not in records:
        raise RuntimeError(f"画图序列不存在：{args.seq}")
    plot_3d(args.seq, records[args.seq], out / "m_trajectory_3d.png", args.arrow_every)

    print(f"\n已输出：{out / 'motion_descriptors.md'}", flush=True)
    print(f"        {out / 'motion_descriptors.json'}", flush=True)
    print(f"        {out / 'm_trajectory_3d.png'}（{args.seq}）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
