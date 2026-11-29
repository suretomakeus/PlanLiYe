#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""report_m.py — M 精化结果评估（与 B1 / B2 完全同口径）。

评估逻辑直接复用 report_b2.py 的坐标换算函数与四约定交叉验证，
确保 B1 / B2 / M 三行数字可比；只把报告标题、观测来源声明改成 M 的事实。

输出：
    experiments/outputs/m_report/  m_metrics.json / m_per_frame.csv /
                                   m_trajectory.json / report_m.md
    experiments/outputs/b2_report/three_way_table.md  （覆写，填 M 第三行）
"""
import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

from report_b2 import (CONVENTIONS, PRIMARY, ang_err, cam_basis, pose_rt,
                       quat_axis, to_cam_dir, to_cam_point)

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", default=str(ROOT / "experiments/outputs/m_poses"))
    ap.add_argument("--data", default=str(ROOT / "data/v5"))
    ap.add_argument("--tip", default=str(ROOT / "data/v5_annotations/tip.json"))
    ap.add_argument("--out", default=str(ROOT / "experiments/outputs/m_report"))
    ap.add_argument("--b2-report", default=str(ROOT / "experiments/outputs/b2_report"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tip_cfg = json.load(open(args.tip))
    tip_obj = np.asarray(tip_cfg["tip_object_frame"], float)
    axis_obj = np.asarray(tip_cfg["axis_object_frame"], float)

    run_path = os.path.join(args.poses, "m_run.json")
    run = json.load(open(run_path)) if os.path.exists(run_path) else {}

    ms_map = {}
    fp = os.path.join(args.poses, "m_frames.csv")
    if os.path.exists(fp):
        with open(fp) as f:
            for r in csv.DictReader(f):
                ms_map[(r["seq"], r["frame"])] = (r.get("status", ""), float(r.get("ms", 0) or 0))

    rows, traj = [], {}
    for sd in sorted(glob.glob(os.path.join(args.data, "seq_*"))):
        seq = os.path.basename(sd)
        meta = json.load(open(os.path.join(sd, "meta.json")))
        cam = cam_basis(meta)
        seq_traj = []
        for pf in sorted(glob.glob(os.path.join(args.poses, "ob_in_cam", seq, "*.txt"))):
            stem = os.path.splitext(os.path.basename(pf))[0]
            gt_path = os.path.join(sd, stem + ".json")
            if not os.path.exists(gt_path):
                continue
            pose = np.loadtxt(pf).reshape(4, 4)
            gt = json.load(open(gt_path))["instr1"]

            errs = {}
            for name, flip_y, invert in CONVENTIONS:
                TC = to_cam_point(gt["pos"], cam, flip_y)
                TD = to_cam_dir(quat_axis(gt["quat"]), cam, flip_y)
                R, t = pose_rt(pose, invert)
                errs[name] = (float(np.linalg.norm(t - TC) * 100.0),
                              ang_err(R @ axis_obj, TD))

            pe, ae = errs[PRIMARY]
            status, ms = ms_map.get((seq, stem), ("", 0.0))
            R, t = pose_rt(pose, False)
            TC = to_cam_point(gt["pos"], cam, True)
            TD = to_cam_dir(quat_axis(gt["quat"]), cam, True)
            tip_cam = R @ tip_obj + t
            gt_tip_cam = TC + TD * tip_obj[2]
            tip_err = float(np.linalg.norm(tip_cam - gt_tip_cam) * 100.0)
            axis_cam = R @ axis_obj

            rec = dict(seq=seq, frame=stem, pos_err_cm=pe, axis_err_deg=ae,
                       tip_err_cm=tip_err, status=status, ms=ms,
                       **{f"{k}_pos": v[0] for k, v in errs.items()},
                       **{f"{k}_axis": v[1] for k, v in errs.items()})
            rows.append(rec)
            seq_traj.append(dict(frame=stem, tip_cam_m=tip_cam.tolist(),
                                 axis_cam=axis_cam.tolist(),
                                 pos_err_cm=pe, axis_err_deg=ae,
                                 tip_err_cm=tip_err))
        traj[seq] = dict(n_frames=len(seq_traj), frames=seq_traj)

    if not rows:
        raise SystemExit("没有可比对的帧：检查 m_poses/ob_in_cam 与 data/v5")

    pos = np.array([r["pos_err_cm"] for r in rows])
    ax = np.array([r["axis_err_deg"] for r in rows])
    te = np.array([r["tip_err_cm"] for r in rows])
    metrics = dict(
        method="M = B2 + stereo/geometric/temporal refinement",
        convention=PRIMARY,
        n_frames=len(rows),
        n_ok=sum(1 for r in rows if r["status"] == "ok"),
        pos_mean_cm=float(pos.mean()), pos_median_cm=float(np.median(pos)),
        pos_p95_cm=float(np.percentile(pos, 95)), pos_max_cm=float(pos.max()),
        axis_mean_deg=float(ax.mean()), axis_median_deg=float(np.median(ax)),
        axis_p95_deg=float(np.percentile(ax, 95)), axis_max_deg=float(ax.max()),
        tip_median_cm=float(np.median(te)), tip_p95_cm=float(np.percentile(te, 95)),
        success_2cm_5deg=float(((pos <= 2.0) & (ax <= 5.0)).mean() * 100),
        success_1p5cm_5deg=float(((pos <= 1.5) & (ax <= 5.0)).mean() * 100),
        ate_cm=float(np.sqrt((pos ** 2).mean())),
        ms_per_frame=float(run.get("ms_per_frame", 0)),
        cpu_seconds_total=run.get("cpu_seconds_total"),
    )
    conv = {}
    for name, _, _ in CONVENTIONS:
        p = np.array([r[f"{name}_pos"] for r in rows])
        a = np.array([r[f"{name}_axis"] for r in rows])
        conv[name] = dict(pos_median_cm=float(np.median(p)), axis_median_deg=float(np.median(a)))

    json.dump(dict(metrics=metrics, convention_crosscheck=conv),
              open(os.path.join(args.out, "m_metrics.json"), "w"), indent=2)
    with open(os.path.join(args.out, "m_per_frame.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(axis_object_frame=axis_obj.tolist(), tip_object_frame=tip_obj.tolist(),
                   note="tip_cam_m 为尖端在相机系三维位置（m），axis_cam 为伸长方向空间向量；M 已消解 180° 歧义",
                   sequences=traj),
              open(os.path.join(args.out, "m_trajectory.json"), "w"), indent=2)

    lines = [
        "# M 精化评估报告（B2 初值 + 双目/几何/时域约束，600 帧）", "",
        f"- 帧数 {metrics['n_frames']}，精化成功 {metrics['n_ok']}，主口径 `{PRIMARY}`（与 B1 / B2 同）",
        "- **M 做了什么**：以 B2 的 600 个逐帧位姿为初值，用 B1 从左右图反推的 3D 中心线点云、"
        "左右图 2D 轮廓端点重投影、双目视差深度，加细杆长度/直线先验与帧间不瞬移约束，做最小二乘精化。",
        "- **真值隔离**：优化阶段完全不读 `data/v5/seq_*/frame_*.json`；真值只在评估阶段用于算误差。",
        "- **观测来源如实声明**：3D 点云是 B1 由双目图像反推的结果，不是真值深度、也不是独立深度相机；"
        "M 是「B2 初值 + 双目几何约束」的组合，不是独立传感器下的成绩。",
        "- **尖端 180° 歧义**：细杆圆柱对称使 B2 的轴方向在 600 帧里有 112 帧翻转，"
        "直接取局部 +z 会把尖端算到反端（约 13 cm 误差）。M 用点云端点横向散布（钳口端更细）"
        "加帧间不瞬移修正，得到稳定的尖端轨迹。",
        f"- 位置中位 **{metrics['pos_median_cm']:.2f} cm** / P95 {metrics['pos_p95_cm']:.2f} / 最差 {metrics['pos_max_cm']:.2f}",
        f"- 长轴中位 **{metrics['axis_median_deg']:.2f}°** / P95 {metrics['axis_p95_deg']:.2f} / 最差 {metrics['axis_max_deg']:.2f}",
        f"- 尖端位置中位 {metrics['tip_median_cm']:.2f} cm / P95 {metrics['tip_p95_cm']:.2f}",
        f"- 成功率 ≤2cm&≤5° {metrics['success_2cm_5deg']:.1f}%，≤1.5cm&≤5° {metrics['success_1p5cm_5deg']:.1f}%",
        f"- ATE {metrics['ate_cm']:.2f} cm｜本地 CPU {metrics['ms_per_frame']:.0f} ms/帧"
        f"（全量 {metrics['cpu_seconds_total']} s，无 GPU）",
        "", "## 四种坐标约定交叉验证（与 B2 同口径，只作诊断）", "",
        "| 约定 | 位置中位 cm | 长轴中位 ° |", "|---|---|---|",
    ]
    for name, d in conv.items():
        lines.append(f"| {name}{'（主口径）' if name == PRIMARY else ''} | "
                     f"{d['pos_median_cm']:.2f} | {d['axis_median_deg']:.2f} |")
    lines += ["", "## 产物", "",
              "- `m_trajectory.json`：每序列尖端三维位置序列 + 伸长方向空间向量序列（对应研究内容 §3）",
              "- `m_per_frame.csv`：逐帧误差，供退化曲线与真实数据迁移复用",
              "", "> 边界：本表是**干净 600 帧**的基准，不是提案要求的遮挡 40% / 内参 ±20% 退化场景，"
              "不能当最终结论；三配置需在同批退化条件上重跑三条线才有判定价值。"]
    with open(os.path.join(args.out, "report_m.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- 三配置同表（覆写原文件，保持单一真相源）----
    b1 = json.load(open(ROOT / "experiments/outputs/b1_v5_summary.json"))
    b2f = Path(args.b2_report) / "b2_metrics.json"
    b2 = json.load(open(b2f))["metrics"] if b2f.exists() else {}
    table = [
        "# 三配置同表（v5，600 帧，同口径 direct_ydown）", "",
        "| 配置 | 位置中位 cm | 位置 P95 cm | 长轴中位 ° | 成功率 ≤2cm&≤5° | ms/帧 | 状态 |",
        "|---|---|---|---|---|---|---|",
        f"| B1 双目几何基线 | {b1['pos_median']:.2f} | {b1['pos_p95']:.2f} | "
        f"{b1['axis_median']:.2f} | {b1['success_2cm_5deg']:.1f}% | {b1['ms_per_frame']:.1f} | ✅ 已完成 |",
        f"| B2 FoundationPose 参考图 | {b2.get('pos_median_cm', 0):.2f} | {b2.get('pos_p95_cm', 0):.2f} | "
        f"{b2.get('axis_median_deg', 0):.2f} | {b2.get('success_2cm_5deg', 0):.1f}% | "
        f"{b2.get('ms_per_frame', 0):.0f} | ✅ 已完成 |",
        f"| M = B2 + 双目/几何/时域精化 | {metrics['pos_median_cm']:.2f} | {metrics['pos_p95_cm']:.2f} | "
        f"{metrics['axis_median_deg']:.2f} | {metrics['success_2cm_5deg']:.1f}% | "
        f"{metrics['ms_per_frame']:.0f} | ⚠️ 链路基准，口径待修正 |",
        "",
        "> ⚠️ **M 行不能当结论**：M 输出与「B1 干净深度点云中心」距离中位仅 0.15 cm，"
        "等于把 B1 答案换个包装；退化实验里深度数值没随图变坏、初值是干净 B2，"
        "遮挡 40% 的 1.98 cm 接近 2 cm 信任域上限（被闸门截断，不是估准）。"
        "详见 `notes/STATUS.md` 的「M 口径重大更正」。",
        "",
        "- B2 网格来源：`refviews`（8 张参考视图反投影融合，未用给定 CAD；官方 BundleSDF NeRF 在本环境不可用）。",
        "- B2 深度来源：B1 从图像反推的沿轴深度（非真值、非深度相机）；B2 那一行是「B1 深度 + FoundationPose 估计」的组合结果。",
        "- M 观测来源：B2 逐帧位姿初值 + B1 双目点云 / 左右图轮廓重投影 / 视差深度 + 细杆直线长度先验 + 帧间不瞬移；"
        "优化不读测试真值，评估口径与 B1 / B2 完全一致。",
        "- 尖端 180° 歧义：B2 有 112/600 帧轴方向翻转，M 已用端点形态 + 时域一致性消解；"
        f"尖端位置中位 {metrics['tip_median_cm']:.2f} cm / P95 {metrics['tip_p95_cm']:.2f} cm。",
        "- 四约定交叉验证（M）：" + ", ".join(f"{k} {v['pos_median_cm']:.2f} cm" for k, v in conv.items()),
        "",
        "> 下一步：在遮挡 40%、f ±20% 等退化条件上把 B1 / B2 / M 三条线放一起跑，"
        "干净档只是基准，不作最终结论；随后补真实双目数据迁移与测地旋转误差等指标。",
    ]
    Path(args.b2_report).mkdir(parents=True, exist_ok=True)
    with open(Path(args.b2_report) / "three_way_table.md", "w") as f:
        f.write("\n".join(table) + "\n")

    print(f"M 评估完成：{len(rows)} 帧 → {args.out}")
    print(f"  位置中位 {metrics['pos_median_cm']:.2f} cm / P95 {metrics['pos_p95_cm']:.2f} cm")
    print(f"  长轴中位 {metrics['axis_median_deg']:.2f}° / P95 {metrics['axis_p95_deg']:.2f}°")
    print(f"  尖端中位 {metrics['tip_median_cm']:.2f} cm / P95 {metrics['tip_p95_cm']:.2f} cm")
    print(f"  成功率@≤2cm&≤5° {metrics['success_2cm_5deg']:.1f}%")
    print(f"  三配置同表 → {Path(args.b2_report) / 'three_way_table.md'}")


if __name__ == "__main__":
    main()
