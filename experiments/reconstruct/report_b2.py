"""
report_b2.py — B2 结果评估（纯本地 CPU，不依赖 GPU / FoundationPose / WSL）

输入：Kaggle 回传的 ob_in_cam/*.txt（4x4，物体→相机）+ data/v5 真值帧。
输出：
    b2_metrics.json      汇总指标（与 B1 / W3 同口径）
    b2_per_frame.csv     逐帧误差 + 耗时 + 有效性
    b2_trajectory.json   每序列的尖端三维位置序列 + 伸长方向空间向量序列
                         （对应 PlanLiYe.docx 研究内容 §3 要的「三维轨迹」）
    report_b2.md         人读报告（含四种坐标约定的交叉验证，防止口径猜错）

坐标约定：主口径沿用 W3 已验证的 direct_ydown（OpenCV y 向下、不取逆）。
另外三种约定只作诊断列出，不用来挑好看的数字。

用法：python experiments/reconstruct/report_b2.py
"""
import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def quat_axis(q):
    """Genesis 四元数 (w,x,y,z) → 器械局部 +z 的世界朝向"""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    w, qv = q[0], q[1:]
    v = np.array([0.0, 0.0, 1.0])
    return v + 2 * w * np.cross(qv, v) + 2 * np.cross(qv, np.cross(qv, v))


def ang_err(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))


def cam_basis(meta):
    return (np.array(meta["camL_pos"], float), np.array(meta["right"], float),
            np.array(meta["up"], float), np.array(meta["forward"], float))


def to_cam_dir(v, cam, flip_y):
    _, R, U, F = cam
    out = np.array([v @ R, v @ U, v @ F])
    if flip_y:
        out[1] = -out[1]
    return out


def to_cam_point(p, cam, flip_y):
    return to_cam_dir(np.asarray(p, float) - cam[0], cam, flip_y)


# (名字, y 轴翻转, 是否取逆) — 主口径 direct_ydown
CONVENTIONS = [
    ("direct_yup", False, False),
    ("direct_ydown", True, False),
    ("inverse_yup", False, True),
    ("inverse_ydown", True, True),
]
PRIMARY = "direct_ydown"


def pose_rt(pose, invert):
    R0 = np.asarray(pose, float)[:3, :3]
    t0 = np.asarray(pose, float)[:3, 3]
    if invert:
        return R0.T, -R0.T @ t0
    return R0, t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2", default=str(ROOT / "experiments/outputs/b2_kaggle"))
    ap.add_argument("--data", default=str(ROOT / "data/v5"))
    ap.add_argument("--tip", default=str(ROOT / "data/v5_annotations/tip.json"))
    ap.add_argument("--out", default=str(ROOT / "experiments/outputs/b2_report"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tip_cfg = json.load(open(args.tip))
    tip_obj = np.asarray(tip_cfg["tip_object_frame"], float)
    axis_obj = np.asarray(tip_cfg["axis_object_frame"], float)

    run = json.load(open(os.path.join(args.b2, "b2_run.json"))) \
        if os.path.exists(os.path.join(args.b2, "b2_run.json")) else {}

    ms_map = {}
    fp = os.path.join(args.b2, "b2_frames.csv")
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
        for pf in sorted(glob.glob(os.path.join(args.b2, "ob_in_cam", seq, "*.txt"))):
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
            flip = True
            TC = to_cam_point(gt["pos"], cam, flip)
            TD = to_cam_dir(quat_axis(gt["quat"]), cam, flip)
            tip_cam = R @ tip_obj + t
            gt_tip_cam = TC + TD * tip_obj[2]
            tip_err = float(np.linalg.norm(tip_cam - gt_tip_cam) * 100.0)
            axis_cam = R @ axis_obj

            rec = dict(seq=seq, frame=stem,
                       pos_err_cm=pe, axis_err_deg=ae, tip_err_cm=tip_err,
                       status=status, ms=ms,
                       **{f"{k}_pos": v[0] for k, v in errs.items()},
                       **{f"{k}_axis": v[1] for k, v in errs.items()})
            rows.append(rec)
            seq_traj.append(dict(frame=stem,
                                 tip_cam_m=tip_cam.tolist(),
                                 axis_cam=axis_cam.tolist(),
                                 pos_err_cm=pe, axis_err_deg=ae,
                                 tip_err_cm=tip_err))
        traj[seq] = dict(n_frames=len(seq_traj), frames=seq_traj)

    if not rows:
        raise SystemExit("没有可比对的帧：检查 ob_in_cam 与 data/v5 的路径/命名")

    pos = np.array([r["pos_err_cm"] for r in rows])
    ax = np.array([r["axis_err_deg"] for r in rows])
    te = np.array([r["tip_err_cm"] for r in rows])
    ms_list = [r["ms"] for r in rows if r["ms"] > 0]
    ms = np.array(ms_list) if ms_list else np.array([0.0])
    n_ok = sum(1 for r in rows if r["status"] == "ok")

    metrics = dict(
        method=run.get("method", "FoundationPose ref-view (model-free)"),
        mesh_mode=run.get("mesh_mode", ""),
        convention=PRIMARY,
        n_frames=len(rows), n_ok=n_ok,
        pos_mean_cm=float(pos.mean()), pos_median_cm=float(np.median(pos)),
        pos_p95_cm=float(np.percentile(pos, 95)), pos_max_cm=float(pos.max()),
        axis_mean_deg=float(ax.mean()), axis_median_deg=float(np.median(ax)),
        axis_p95_deg=float(np.percentile(ax, 95)), axis_max_deg=float(ax.max()),
        tip_median_cm=float(np.median(te)), tip_p95_cm=float(np.percentile(te, 95)),
        success_2cm_5deg=float(((pos <= 2.0) & (ax <= 5.0)).mean() * 100),
        success_1p5cm_5deg=float(((pos <= 1.5) & (ax <= 5.0)).mean() * 100),
        ate_cm=float(np.sqrt((pos ** 2).mean())),
        ms_per_frame=float(ms.mean()),
        peak_vram_GiB=run.get("peak_vram_GiB"),
        est_refine_iter=run.get("est_refine_iter"),
    )

    conv_summary = {}
    for name, _, _ in CONVENTIONS:
        p = np.array([r[f"{name}_pos"] for r in rows])
        a = np.array([r[f"{name}_axis"] for r in rows])
        conv_summary[name] = dict(pos_median_cm=float(np.median(p)),
                                  axis_median_deg=float(np.median(a)))

    # 系统性偏差闸门：四种约定里最好的那个仍远大于验收线（1.5 cm）时，
    # 几乎一定是网格原点 / 坐标约定 / 深度尺度 / mask 对齐出了系统性问题，
    # 而不是「方法不行」。v3 就是 22 cm 还差点被当成结论写进报告。
    # 这里只告警、不自动挑好看的约定（避免按结果挑口径）。
    best_name = min(conv_summary, key=lambda n: conv_summary[n]["pos_median_cm"])
    best_cm = conv_summary[best_name]["pos_median_cm"]
    suspect = bool(best_cm > 5.0)
    metrics["systematic_suspect"] = suspect
    metrics["best_convention"] = best_name
    metrics["best_convention_pos_cm"] = float(best_cm)
    if suspect:
        print(f"[WARN] 四种约定里最好的 {best_name} 仍有 {best_cm:.2f} cm，"
              "远超 1.5 cm 验收线 → 判定系统性偏差，不要把这份误差当成方法结论。",
              flush=True)
        print("[WARN] 优先排查：网格原点 vs 真值物体系原点、ob_in_cam 的 y 方向、"
              "深度尺度、mask 对齐。", flush=True)

    with open(os.path.join(args.out, "b2_metrics.json"), "w") as f:
        json.dump(dict(metrics=metrics, convention_crosscheck=conv_summary), f, indent=2)
    with open(os.path.join(args.out, "b2_per_frame.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "b2_trajectory.json"), "w") as f:
        json.dump(dict(axis_object_frame=axis_obj.tolist(),
                       tip_object_frame=tip_obj.tolist(),
                       note="tip_cam_m 为尖端在相机系三维位置（m），axis_cam 为器械伸长方向空间向量（单位向量）",
                       sequences=traj), f, indent=2)

    lines = [
        "# B2 评估报告（FoundationPose 参考图模式，600 帧）", "",
        f"- 帧数 {metrics['n_frames']}，成功 {metrics['n_ok']}，主口径 `{PRIMARY}`",
        f"- 网格来源：`{metrics['mesh_mode']}`（8 张参考视图反投影融合，未使用给定 CAD；官方 NeRF 在本环境不可用）",
        "- 深度来源：测试帧深度由 B1 从双目图像反推的 3D 中心线逐像素生成，既非真值深度、也非真实深度相机；"
        "故本行数字是「B1 深度 + FoundationPose 估计」的组合结果，不是 FoundationPose 独立从传感器深度出发的成绩。",
        f"- 位置中位 **{metrics['pos_median_cm']:.2f} cm** / P95 {metrics['pos_p95_cm']:.2f} / 最差 {metrics['pos_max_cm']:.2f}",
        f"- 长轴中位 **{metrics['axis_median_deg']:.2f}°** / P95 {metrics['axis_p95_deg']:.2f} / 最差 {metrics['axis_max_deg']:.2f}",
        f"- 尖端位置中位 {metrics['tip_median_cm']:.2f} cm / P95 {metrics['tip_p95_cm']:.2f}",
        f"- 成功率 ≤2cm&≤5° {metrics['success_2cm_5deg']:.1f}%，≤1.5cm&≤5° {metrics['success_1p5cm_5deg']:.1f}%",
        f"- ATE {metrics['ate_cm']:.2f} cm｜{metrics['ms_per_frame']:.0f} ms/帧｜峰值显存 {metrics['peak_vram_GiB']} GiB",
        "", "## 四种坐标约定交叉验证（只作诊断，不挑数字）", "",
        "| 约定 | 位置中位 cm | 长轴中位 ° |", "|---|---|---|",
    ]
    if suspect:
        lines[2:2] = [
            f"> ⚠️ **系统性偏差告警**：四种坐标约定里最好的 `{best_name}` 仍有 "
            f"**{best_cm:.2f} cm**，远超 1.5 cm 验收线。这几乎一定是网格原点 / "
            "坐标约定 / 深度尺度 / mask 对齐的系统性问题，**不能当成「方法不行」的结论，"
            "也不要写进三配置同表**。",
            "> 排查顺序：网格原点是否与真值物体系原点一致 → ob_in_cam 的 y 方向 → "
            "深度尺度 → mask 对齐。", "",
        ]
    for name, d in conv_summary.items():
        lines.append(f"| {name}{'（主口径）' if name == PRIMARY else ''} | "
                     f"{d['pos_median_cm']:.2f} | {d['axis_median_deg']:.2f} |")
    lines += ["", "## 与 B1 对照（同 v5 600 帧）", "",
              "| 配置 | 位置中位 cm | 长轴中位 ° | ms/帧 |",
              "|---|---|---|---|",
              f"| B1 双目几何基线 | 0.18 | 0.79 | 26.8 |",
              f"| B2 FoundationPose 参考图 | {metrics['pos_median_cm']:.2f} | {metrics['axis_median_deg']:.2f} | {metrics['ms_per_frame']:.0f} |",
              "", "## 产物", "",
              "- `b2_trajectory.json`：每序列尖端三维位置序列 + 伸长方向空间向量序列（对应研究内容 §3）",
              "- `b2_per_frame.csv`：逐帧误差，供 M 精化做初值与退化曲线",
              "", "> 声明：网格由参考视图 RGB-D 反投影融合得到，是对官方 BundleSDF NeRF 的工程替代，报告/论文中须如实标注。",
              ]
    with open(os.path.join(args.out, "report_b2.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"评估完成：{len(rows)} 帧 → {args.out}")
    print(f"  位置中位 {metrics['pos_median_cm']:.2f} cm / P95 {metrics['pos_p95_cm']:.2f} cm")
    print(f"  长轴中位 {metrics['axis_median_deg']:.2f}° / P95 {metrics['axis_p95_deg']:.2f}°")
    print(f"  成功率@≤2cm&≤5° {metrics['success_2cm_5deg']:.1f}%")
    print("  四约定交叉验证：", {k: round(v['pos_median_cm'], 2) for k, v in conv_summary.items()})


if __name__ == "__main__":
    main()
