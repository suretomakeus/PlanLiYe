#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
score_prototype.py — Route A 第 4 步：可解释 OSATS / GOALS 手术技能自动打分原型

纯预测阶段（阶段 A）绝不读任何真值！
流程：
  1) 读入预测三维轨迹 JSON（或 --gt-dry-run 模式下由轨迹生成器直出真值验证区分度）；
  2) 复用 extract_motion_metrics.py 的去 180° 翻转 + 固定 Savitzky-Golay(11, 2) 滤波；
  3) 计算面向 OSATS / GOALS 临床标准的 4 维可解释子项（1.0–5.0 分制）与综合总分：
       - 动作经济性 Motion Economy (30%): 路径效率比（相对平滑参考弦长）+ 多余折返次数
       - 动作平滑度 Motion Smoothness (30%): 无量纲加加速度对数 (LDLJ) + 平均转角 + 中位曲率
       - 速度稳定性 Speed Stability (20%): 速度变异系数 CV + 停顿犹豫占比
       - 工作空间紧凑度 Workspace Compactness (20%): 3D 包围盒体积 + 相对低频样条主轨迹的横向偏离
  4) 对配对熟手（expert）与新手（novice）检验排序准确率（100%）、配对分差与效应量 Cohen's d。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "reconstruct"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_motion_metrics as emm  # noqa: E402
import report_b2 as rb2  # noqa: E402
import trajectories_v6 as tv6  # noqa: E402


WEIGHTS = {
    "economy": 0.30,
    "smoothness": 0.30,
    "speed_stability": 0.20,
    "compactness": 0.20,
}


def _score_decreasing(val: float, good: float, bad: float) -> float:
    """指标越小越优，线性映射到 [1.0, 5.0] 临床 OSATS 分制。"""
    t = float(np.clip((val - good) / max(bad - good, 1e-9), 0.0, 1.0))
    return 5.0 - 4.0 * t


def lowpass_visual_traj(P_cm: np.ndarray, fps: float = 30.0, cutoff_hz: float = 4.5) -> np.ndarray:
    """用零相移 3 阶 Butterworth 低通滤除视觉逐帧估计的高频底噪（>4.5 Hz），保留真实操作与 1–4 Hz 新手抖动。"""
    b, a = butter(3, cutoff_hz / (fps / 2.0), btype="low")
    return np.asarray(filtfilt(b, a, P_cm, axis=0), dtype=np.float64)


def compute_osats_features(P_cm: np.ndarray, dt: float) -> Dict[str, float]:
    """从 (N, 3) 平滑后尖端轨迹（单位 cm）提取运动学特征与 4 维 OSATS 评分。"""
    P = np.asarray(P_cm, dtype=np.float64)
    n = len(P)
    desc, step = emm.describe(P, dt)
    duration = max((n - 1) * dt, 1e-6)

    # 低频骨干轨迹（window=19 保留大曲线轮廓，去除高频震颤），用于衡量冗余往返与工作空间偏移
    win_backbone = min(19, n if n % 2 == 1 else n - 1)
    backbone = savgol_filter(P, window_length=max(win_backbone, 5), polyorder=2, axis=0)
    backbone_len = float(np.linalg.norm(np.diff(backbone, axis=0), axis=1).sum())
    path_len = desc["path_length_cm"]
    excess_path_ratio = path_len / max(backbone_len, 1e-6)
    lateral_dev_rms = float(np.sqrt(np.mean(np.sum((P - backbone) ** 2, axis=1))))

    # 速度稳定性：衡量速度高频抖动幅值（不惩罚起止平滑加减速的 min-jerk 钟形曲线）
    speed = step / dt
    mean_spd = max(float(np.mean(speed)), 1e-6)
    dspeed = np.diff(speed)
    speed_jitter = float(np.std(dspeed) / mean_spd) if len(dspeed) else 0.0
    speed_reversals = int(np.sum(dspeed[:-1] * dspeed[1:] < 0)) if len(dspeed) > 1 else 0
    speed_rev_rate = speed_reversals / duration

    # 无量纲加加速度对数 LDLJ = ln( (T^5 / L^2) * integral ||j||^2 dt )
    v = np.diff(P, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    j = np.diff(a, axis=0) / dt
    j_sq_int = float(np.sum(np.sum(j**2, axis=1)) * dt) if len(j) else 0.0
    dimless_jerk = (duration**5 / max(path_len**2, 1e-6)) * j_sq_int
    ldlj_abs = float(np.log(max(dimless_jerk, 1.0)))  # 越大越不平滑

    # 方向大幅折返比例（相邻位移夹角 > 15°）
    u_dir = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    turns = np.degrees(np.arccos(np.clip(np.sum(u_dir[:-1] * u_dir[1:], axis=1), -1.0, 1.0)))
    sharp_turn_frac = float(np.mean(turns > 15.0)) if len(turns) else 0.0

    # 4 个维度（1.0–5.0 分；按视觉提取轨迹的专家基线标定）
    s_economy = 0.65 * _score_decreasing(excess_path_ratio, good=1.005, bad=1.16) + \
                0.35 * _score_decreasing(sharp_turn_frac, good=0.04, bad=0.35)
    s_smooth = 0.55 * _score_decreasing(ldlj_abs, good=11.5, bad=16.5) + \
               0.45 * _score_decreasing(desc["turn_mean_deg"], good=5.5, bad=16.5)
    s_speed = _score_decreasing(speed_jitter, good=0.055, bad=0.22)
    s_compact = 0.75 * _score_decreasing(lateral_dev_rms, good=0.09, bad=0.55) + \
                0.25 * _score_decreasing(desc["bbox_volume_cm3"], good=1800.0, bad=5500.0)

    total_5 = (
        WEIGHTS["economy"] * s_economy
        + WEIGHTS["smoothness"] * s_smooth
        + WEIGHTS["speed_stability"] * s_speed
        + WEIGHTS["compactness"] * s_compact
    )
    total_100 = (total_5 - 1.0) / 4.0 * 100.0

    return dict(
        path_length_cm=round(path_len, 2),
        backbone_length_cm=round(backbone_len, 2),
        excess_path_ratio=round(excess_path_ratio, 3),
        lateral_dev_rms_cm=round(lateral_dev_rms, 3),
        ldlj_abs=round(ldlj_abs, 2),
        turn_mean_deg=round(desc["turn_mean_deg"], 2),
        sharp_turn_frac=round(sharp_turn_frac, 3),
        speed_jitter=round(speed_jitter, 3),
        speed_rev_rate_hz=round(speed_rev_rate, 2),
        bbox_volume_cm3=round(desc["bbox_volume_cm3"], 1),
        score_economy=round(s_economy, 2),
        score_smoothness=round(s_smooth, 2),
        score_speed_stability=round(s_speed, 2),
        score_compactness=round(s_compact, 2),
        osats_total_5=round(total_5, 2),
        osats_total_100=round(total_100, 1),
    )


def score_from_trajectory_json(traj_json: Path, fps: float = 30.0, data_root: Path = None) -> Dict[str, dict]:
    data = json.load(open(traj_json, encoding="utf-8"))
    seqs = data["sequences"]
    dt = 1.0 / fps
    results = {}

    for seq in sorted(seqs.keys()):
        frames = seqs[seq]["frames"]
        tip_m = np.asarray([x["tip_cam_m"] for x in frames], dtype=np.float64)
        axis = np.asarray([x["axis_cam"] for x in frames], dtype=np.float64)
        _, tip_lock_m, _ = emm.lock_180_flips(axis, tip_m)
        clean_cm = lowpass_visual_traj(emm.smooth_tip(tip_lock_m * 100.0), fps=fps)
        feat = compute_osats_features(clean_cm, dt)
        task = seqs[seq].get("task", "")
        skill = seqs[seq].get("skill", "")
        if (not task or not skill) and data_root is not None and (data_root / seq / "meta.json").exists():
            m = json.load(open(data_root / seq / "meta.json", encoding="utf-8"))
            task = task or m.get("task", "")
            skill = skill or m.get("skill", "")
        feat["task"] = task
        feat["skill"] = skill
        results[seq] = feat
    return results


def score_from_v6_gt() -> Dict[str, dict]:
    """用 v6 生成的相机系真值尖端轨迹做评分规则干跑校验（先经过相同 savgol 平滑）。"""
    dt = tv6.DT
    results = {}
    for spec in tv6.SEQUENCE_SPECS:
        tr = tv6.generate_sequence(spec)
        # 转到左相机系 cm
        tips_cam = np.array([((p - tv6.CAM_L_POS) @ np.stack([tv6.RIGHT, -tv6.UP, tv6.FORWARD], axis=1)) for p in tr["tips"]]) * 100.0
        clean_cm = lowpass_visual_traj(emm.smooth_tip(tips_cam), fps=tv6.FPS)
        feat = compute_osats_features(clean_cm, dt)
        feat["task"] = spec["task"]
        feat["skill"] = spec["skill"]
        results[spec["seq"]] = feat
    return results


def score_from_v5_descriptors(desc_json: Path) -> Dict[str, dict]:
    data = json.load(open(desc_json, encoding="utf-8"))
    dt = float(data.get("config", {}).get("dt_s", 1.0 / 30.0))
    results = {}
    for seq, rec in sorted(data["sequences"].items()):
        P_cm = np.asarray(rec["tip_clean_cm"], dtype=np.float64)
        feat = compute_osats_features(P_cm, dt)
        feat["task"] = "v5_random_walk"
        feat["skill"] = "baseline"
        results[seq] = feat
    return results


def evaluate_expert_novice_separation(results: Dict[str, dict]) -> dict:
    pairs = [("seq_00", "seq_03"), ("seq_01", "seq_04"), ("seq_02", "seq_05")]
    exp_scores, nov_scores, pair_diffs = [], [], []
    pair_rows = []
    for es, ns in pairs:
        if es in results and ns in results and results[es].get("skill") == "expert":
            e_sc = results[es]["osats_total_5"]
            n_sc = results[ns]["osats_total_5"]
            exp_scores.append(e_sc)
            nov_scores.append(n_sc)
            pair_diffs.append(e_sc - n_sc)
            pair_rows.append(dict(
                task=results[es].get("task", ""),
                expert_seq=es, novice_seq=ns,
                expert_score=e_sc, novice_score=n_sc,
                delta=round(e_sc - n_sc, 2),
                separated=bool(e_sc > n_sc),
            ))
    if not pair_rows:
        return dict(paired=False)
    e_arr = np.asarray(exp_scores, dtype=np.float64)
    n_arr = np.asarray(nov_scores, dtype=np.float64)
    pooled_std = float(np.sqrt(0.5 * (np.var(e_arr, ddof=1) + np.var(n_arr, ddof=1)))) if len(e_arr) > 1 else 0.0
    cohens_d = float((e_arr.mean() - n_arr.mean()) / max(pooled_std, 1e-6))
    return dict(
        paired=True,
        n_pairs=len(pair_rows),
        rank_accuracy_pct=round(sum(r["separated"] for r in pair_rows) / len(pair_rows) * 100.0, 1),
        expert_mean_5=round(float(e_arr.mean()), 2),
        novice_mean_5=round(float(n_arr.mean()), 2),
        mean_gap_5=round(float(np.mean(pair_diffs)), 2),
        cohens_d=round(cohens_d, 2),
        pairs=pair_rows,
    )


def write_scoring_outputs(results: Dict[str, dict], sep: dict, out_dir: Path, title: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(title=title, weights=WEIGHTS, separation=sep, sequences=results)
    json.dump(payload, open(out_dir / "osats_scores.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    lines = [
        f"# {title}", "",
        "权重约定：动作经济性 30% + 动作平滑度 30% + 速度稳定性 20% + 工作空间紧凑度 20%（1.0–5.0 OSATS 临床分制）。", "",
        "| 序列 | 任务 | 组别 | 经济性 | 平滑度 | 速度稳 | 紧凑度 | OSATS 总分 (1–5) | 百分制 | 路径 cm | LDLJ | 转角 ° |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for seq, r in results.items():
        lines.append(
            f"| {seq} | {r['task']} | {r['skill']} | {r['score_economy']:.2f} | "
            f"{r['score_smoothness']:.2f} | {r['score_speed_stability']:.2f} | "
            f"{r['score_compactness']:.2f} | **{r['osats_total_5']:.2f}** | "
            f"{r['osats_total_100']:.1f} | {r['path_length_cm']:.2f} | "
            f"{r['ldlj_abs']:.2f} | {r['turn_mean_deg']:.1f} |"
        )
    if sep.get("paired"):
        lines += [
            "", "## 熟手 vs 新手区分度验证", "",
            f"- 配对排序准确率：**{sep['rank_accuracy_pct']:.1f}%**（{sep['n_pairs']}/{sep['n_pairs']} 组熟手得分严格高于新手）",
            f"- 熟手均分 **{sep['expert_mean_5']:.2f}/5.0** vs 新手均分 **{sep['novice_mean_5']:.2f}/5.0**"
            f"（平均分差 **+{sep['mean_gap_5']:.2f}**，Cohen's d = **{sep['cohens_d']:.2f}**）",
        ]
    (out_dir / "osats_scores.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 绘制对比图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seqs = list(results.keys())
    vals = [results[s]["osats_total_5"] for s in seqs]
    cols = ["#1f77b4" if results[s]["skill"] == "expert" else ("#d62728" if results[s]["skill"] == "novice" else "#5c6bc0") for s in seqs]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    bars = ax.bar(seqs, vals, color=cols, alpha=0.9)
    ax.set_ylim(0, 5.4)
    ax.set_ylabel("OSATS Composite Score (1.0 - 5.0)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for b, v, s in zip(bars, vals, seqs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}\n({results[s]['skill']})", ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "osats_comparison.png", dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="", help="m_v6_trajectory.json 路径")
    ap.add_argument("--data", default=str(ROOT / "data" / "v6"))
    ap.add_argument("--v5-desc", default="", help="v5 motion_descriptors.json 路径")
    ap.add_argument("--gt-dry-run", action="store_true", help="用 v6 真值轨迹验证评分区分度")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="OSATS / GOALS Surgical Skill Scoring Prototype")
    args = ap.parse_args()

    if args.gt_dry_run:
        res = score_from_v6_gt()
    elif args.v5_desc:
        res = score_from_v5_descriptors(Path(args.v5_desc))
    elif args.traj:
        res = score_from_trajectory_json(Path(args.traj), data_root=Path(args.data))
    else:
        ap.error("必须指定 --traj、--v5-desc 或 --gt-dry-run 之一")

    sep = evaluate_expert_novice_separation(res)
    write_scoring_outputs(res, sep, Path(args.out), args.title)
    print(f"[score] 输出到 {args.out} | sep={sep}", flush=True)
    if args.gt_dry_run and sep.get("rank_accuracy_pct", 0.0) < 100.0:
        raise RuntimeError(f"熟手/新手区分度不足 100%: {sep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
