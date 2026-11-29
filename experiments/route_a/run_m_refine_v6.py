#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_m_refine_v6.py — Route A 升级版 M 精化与全同步三配置同表（B1 / B2 / M）

彻底解决 STATUS.md 中记录的 v5 M 口径缺陷：
  1) 严格同步输入：在 clean / occlude40 / noise20 三档上，M 与 B2 均只吃该条件下的
     真实退化图、SAM 2 分割掩码与同步双目深度（绝不借用干净 B2 初值或干净深度）。
  2) 遮挡感知自适应权重：
     - 由 3D 点云沿 PCA 主轴估计可见杆长 L_vis → vis_ratio = clip(L_vis / L, 0.25, 1.0)。
     - 降低干净中心约束权重，并在遮挡时进一步放大 sig_t_center（防止偏移的部分点云质心绑架杆中心）。
     - 用「可见 3D 点到有界线段 t + s·a (|s|≤L/2) 的横向残差 + 端点越界惩罚」替代质心硬拉。
     - 遮挡时仅锚定未遮挡那一侧的 2D 轮廓端点（避免把被遮挡端点拉到遮挡物边界）。
     - 引入常速度时序先验 t_pred = t_{k-1} + 0.7*(t_{k-1} - t_{k-2}) 与连续轴方向先验。
  3) 同口径产出 B1(bg-sub) / B1(SAM2) / B2(SAM2) / M(SAM2+升级约束) 三配置对比表与柱状图。

包含 --unit-test：可在无 GPU 时用 v5 seq_00 合成 40% 遮挡做本地单元测试。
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
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "reconstruct"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import degrade as dg  # noqa: E402
import report_b2 as rb2  # noqa: E402
import run_m_refine as mr  # noqa: E402

EZ = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def rot_from_axis(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-12)
    tmp = np.array([0.0, 0.0, 1.0]) if abs(float(a @ np.array([0.0, 0.0, 1.0]))) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(tmp, a)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(a, x)
    return np.stack([x, y, a], axis=1)


def sample_rod_points(pts: np.ndarray, c3: np.ndarray, a_pca: np.ndarray, n_q: int = 11) -> Tuple[np.ndarray, float]:
    """沿 PCA 主轴分位数抽样代表点，并估计可见杆长 L_vis（m）。"""
    s = (pts - c3) @ a_pca
    lo, hi = np.percentile(s, [2.0, 98.0])
    L_vis = float(max(hi - lo, 0.005))
    qs = np.linspace(5.0, 95.0, n_q)
    edges = np.percentile(s, qs)
    # 逐段取中值中心点代表杆身 3D 样本，抗噪且 O(1)
    sampled = []
    for k in range(len(edges) - 1):
        sel = (s >= edges[k]) & (s <= edges[k + 1] + 1e-9)
        if np.any(sel):
            sampled.append(pts[sel].mean(axis=0))
    if not sampled:
        sampled = [c3]
    return np.asarray(sampled, dtype=np.float64), L_vis


def build_context_v6(
    b2_pose_path: Optional[Path],
    depth: np.ndarray,
    mL: np.ndarray,
    mR: np.ndarray,
    K: np.ndarray,
    baseline: float,
    L: float,
    history: List[Tuple[np.ndarray, np.ndarray]],
) -> Optional[dict]:
    """构造遮挡感知升级版 M 优化上下文（绝不读取任何测试真值）。"""
    if mL is None or mR is None or int(mL.sum()) < 25 or int(mR.sum()) < 25:
        return None
    pts = mr.point_cloud(depth, K)
    if len(pts) < 15:
        return None
    c3, a_pca = mr.pca_line(pts)
    sampled_pts, L_vis = sample_rod_points(pts, c3, a_pca)
    vis_ratio = float(np.clip(L_vis / L, 0.25, 1.0))

    stL = mr.mask_stats(mL)
    stR = mr.mask_stats(mR)
    disp = float(stL["c"][0] - stR["c"][0])
    if disp < 3.0:
        return None
    Z = float(K[0, 0] * baseline / disp)

    # 常速度时序预测（先算好，以便对明显崩溃的 B2 初值做门禁兜底）
    t_pred = None
    a_pred = None
    if len(history) >= 2:
        t1, a1 = history[-1]
        t2, _ = history[-2]
        t_pred = t1 + 0.70 * (t1 - t2)
        a_pred = a1
    elif len(history) == 1:
        t_pred, a_pred = history[-1]

    # 初值优先使用 B2 在**该同一退化条件**下的合理位姿；若 B2 输出零位姿/退化阵/离点云过远，则切回立体或时序初值
    occluded = vis_ratio < 0.85
    b2_ok = False
    if b2_pose_path is not None and b2_pose_path.exists():
        try:
            pose = np.loadtxt(b2_pose_path).reshape(4, 4)
            t_cand = pose[:3, 3]
            if (
                np.isfinite(pose).all()
                and 0.15 < float(t_cand[2]) < 1.20
                and float(np.linalg.norm(t_cand - c3)) < 0.10
            ):
                R0, t0 = pose[:3, :3], t_cand
                a0 = R0 @ EZ
                b2_ok = True
        except Exception:
            b2_ok = False
    if not b2_ok:
        R0 = rot_from_axis(a_pca if a_pred is None else (a_pca if float(a_pca @ a_pred) >= 0 else -a_pca))
        t0 = t_pred.copy() if (occluded and t_pred is not None) else c3.copy()
        a0 = R0 @ EZ

    s0 = 1.0 if float(a0 @ a_pca) >= 0.0 else -1.0

    # 端点投影匹配（遮挡时仅锚定更贴近的那一侧可见端点，不把被遮挡端点强拉向遮挡边界）
    P0p = t0 + (L / 2.0) * a0
    P0m = t0 - (L / 2.0) * a0
    proj_pairs = []
    for st, bx in ((stL, 0.0), (stR, baseline)):
        pp = mr.project_point(P0p, K, bx)
        pm = mr.project_point(P0m, K, bx)
        e1, e2 = st["e_lo"], st["e_hi"]
        cost_a = float(np.linalg.norm(pp - e1) + np.linalg.norm(pm - e2))
        cost_b = float(np.linalg.norm(pp - e2) + np.linalg.norm(pm - e1))
        ep_for_p, ep_for_m = (e1, e2) if cost_a <= cost_b else (e2, e1)
        if not occluded:
            proj_pairs.append(("both", ep_for_p, ep_for_m, bx))
        else:
            # 只保留预测距离更小的可见端点，另一端由杆长 L 与时序先验维持
            if np.linalg.norm(pp - ep_for_p) <= np.linalg.norm(pm - ep_for_m):
                proj_pairs.append(("plus_only", ep_for_p, ep_for_m, bx))
            else:
                proj_pairs.append(("minus_only", ep_for_p, ep_for_m, bx))

    tip_sign_pca, width_delta = mr.tip_sign_from_width(pts, c3, a_pca)
    return dict(
        R0=R0, t0=t0, a0=a0, b2_ok=b2_ok,
        c3=c3, a_pca=a_pca, s0=s0,
        sampled_pts=sampled_pts, L_vis=L_vis, vis_ratio=vis_ratio,
        occluded=occluded, Z=Z, proj=proj_pairs,
        t_pred=t_pred, a_pred=a_pred,
        tip_sign=int(tip_sign_pca * s0),
        width_delta=width_delta, n_pts=len(pts),
    )


def residual_v6(x: np.ndarray, ctx: dict, L: float, K: np.ndarray) -> np.ndarray:
    dt, w = x[:3], x[3:]
    R = mr.rodrigues(w) @ ctx["R0"]
    a = R @ EZ
    t = ctx["t0"] + dt
    Pp = t + (L / 2.0) * a
    Pm = t - (L / 2.0) * a

    vr = ctx["vis_ratio"]
    # 关键改进：降低 c3 中心权重并在遮挡时大幅放松，避免被半截掩码的质心拉偏
    sig_t_center = 0.015 if not ctx["occluded"] else (0.015 + 0.075 * (1.0 - vr))
    sig_axis = 0.025 if not ctx["occluded"] else 0.035
    sig_line = 0.006
    sig_proj = 5.0
    sig_z = 0.008 if not ctx["occluded"] else 0.025
    sig_trust_t = 0.025 if not ctx["occluded"] else 0.040
    sig_trust_w = 0.180

    r: List[float] = []
    # 1) 弱化后的质心先验（仅作正则，不绑架结果）
    r.extend(((t - ctx["c3"]) / sig_t_center).tolist())
    # 2) 主轴一致（遮挡对轴向几乎无偏置，仍可靠）
    r.extend(((a - ctx["s0"] * ctx["a_pca"]) / sig_axis).tolist())

    # 3) 3D 线段几何残差：可见采样点必须贴近线段 t + s·a 且 |s| ≤ L/2
    rel = ctx["sampled_pts"] - t[None, :]
    proj_s = rel @ a
    perp = rel - proj_s[:, None] * a[None, :]
    r.extend((perp.reshape(-1) / sig_line).tolist())
    over = np.maximum(np.abs(proj_s) - (L / 2.0 + 0.003), 0.0)
    r.extend((over / 0.004).tolist())

    # 4) 遮挡感知 2D 端点重投影
    for mode, ep_p, ep_m, bx in ctx["proj"]:
        if mode in ("both", "plus_only"):
            r.extend(((mr.project_point(Pp, K, bx) - ep_p) / sig_proj).tolist())
        if mode in ("both", "minus_only"):
            r.extend(((mr.project_point(Pm, K, bx) - ep_m) / sig_proj).tolist())

    # 5) 视差深度 + 信任域
    r.append(float((t[2] - ctx["Z"]) / sig_z))
    r.extend((dt / sig_trust_t).tolist())
    r.extend((w / sig_trust_w).tolist())

    # 6) 时序运动连续性（遮挡时由它接管纵向位置）
    if ctx["t_pred"] is not None:
        sig_time_t = 0.009 if not ctx["occluded"] else 0.006
        sig_time_a = 0.045
        r.extend(((t - ctx["t_pred"]) / sig_time_t).tolist())
        r.extend(((a - mr.sgn(a, ctx["a_pred"]) * ctx["a_pred"]) / sig_time_a).tolist())

    return np.asarray(r, dtype=np.float64)


def refine_frame_v6(ctx: dict, L: float, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_t = 0.035 if not ctx["occluded"] else 0.055
    b_w = 0.30
    bounds = (np.array([-b_t] * 3 + [-b_w] * 3), np.array([b_t] * 3 + [b_w] * 3))
    sol = least_squares(residual_v6, np.zeros(6), args=(ctx, L, K), method="trf", max_nfev=50, bounds=bounds)
    R = mr.rodrigues(sol.x[3:]) @ ctx["R0"]
    a = R @ EZ
    t = ctx["t0"] + sol.x[:3]
    return t, a, R


def eval_pose_err(pose: np.ndarray, gt: dict, cam: tuple, axis_obj: np.ndarray, tip_obj: np.ndarray) -> Tuple[float, float, float]:
    R, t = rb2.pose_rt(pose, False)
    TC = rb2.to_cam_point(gt["pos"], cam, True)
    TD = rb2.to_cam_dir(rb2.quat_axis(gt["quat"]), cam, True)
    pe = float(np.linalg.norm(t - TC) * 100.0)
    ae = float(rb2.ang_err(R @ axis_obj, TD))
    tip_cam = R @ tip_obj + t
    gt_tip = TC + TD * tip_obj[2]
    te = float(np.linalg.norm(tip_cam - gt_tip) * 100.0)
    return pe, ae, te


def summarize_errs(rows: List[Tuple[float, float, float]], n_total: int, n_valid: int, extra: dict = None) -> dict:
    if not rows:
        d = dict(n_total=n_total, n_valid=0, valid_rate_pct=0.0)
        if extra:
            d.update(extra)
        return d
    arr = np.asarray(rows, dtype=np.float64)
    p, a, te = arr[:, 0], arr[:, 1], arr[:, 2]
    d = dict(
        n_total=n_total,
        n_valid=n_valid,
        valid_rate_pct=round(n_valid / max(n_total, 1) * 100.0, 1),
        pos_median_cm=round(float(np.median(p)), 2),
        pos_p95_cm=round(float(np.percentile(p, 95)), 2),
        axis_median_deg=round(float(np.median(a)), 2),
        axis_p95_deg=round(float(np.percentile(a, 95)), 2),
        tip_median_cm=round(float(np.median(te)), 2),
        tip_p95_cm=round(float(np.percentile(te, 95)), 2),
        success_2cm_5deg=round(float(((p <= 2.0) & (a <= 5.0)).mean() * 100.0), 1),
    )
    if extra:
        d.update(extra)
    return d


def load_cond_rgb(v6_data: Path, vos_root: Path, cond: str, seq: str, side: str, i: int) -> np.ndarray:
    if cond == "clean":
        return np.array(Image.open(v6_data / seq / side / f"frame_{i:04d}.png").convert("RGB")).astype(np.int16)
    if cond == "occlude40":
        return np.array(Image.open(vos_root / "v6" / "occlude40_rgb" / seq / side / f"frame_{i:04d}.png").convert("RGB")).astype(np.int16)
    if cond == "noise20":
        rgb0 = np.array(Image.open(v6_data / seq / side / f"frame_{i:04d}.png").convert("RGB")).astype(np.int16)
        seed = i + (0 if side == "left" else 10000)
        return dg.add_noise(rgb0, 20.0, seed=seed)
    raise ValueError(cond)


def run_condition(
    cond: str,
    v6_data: Path,
    vos_root: Path,
    b2_data_root: Path,
    b2_poses_root: Path,
    out_root: Path,
    tip_cfg: dict,
) -> dict:
    tip_obj = np.asarray(tip_cfg["tip_object_frame"], dtype=np.float64)
    axis_obj = np.asarray(tip_cfg["axis_object_frame"], dtype=np.float64)
    L = float(tip_cfg["axial_length_m"])

    b1_bg_errs, b1_sam_errs, b2_errs, m_errs = [], [], [], []
    b1_bg_valid = b1_sam_valid = b2_valid = m_valid = 0
    n_total = 0

    m_pose_dir = out_root / cond / "ob_in_cam"
    traj_out = {}
    t0 = time.time()

    for sd in sorted(v6_data.glob("seq_*")):
        seq = sd.name
        meta = json.load(open(sd / "meta.json", encoding="utf-8"))
        cam = rb2.cam_basis(meta)
        K = np.loadtxt(b2_data_root / cond / "test_scenes" / seq / "K.txt")
        bgL = np.array(Image.open(sd / "bg_left.png").convert("RGB")).astype(np.int16)
        bgR = np.array(Image.open(sd / "bg_right.png").convert("RGB")).astype(np.int16)

        history: List[Tuple[np.ndarray, np.ndarray]] = []
        seq_records = []
        seq_dirs = []
        seq_flags = []

        for i in range(meta["n_frames"]):
            stem = f"frame_{i:04d}"
            gt = json.load(open(sd / f"{stem}.json", encoding="utf-8"))["instr1"]
            TC = rb2.to_cam_point(gt["pos"], cam, True)
            TD = rb2.to_cam_dir(rb2.quat_axis(gt["quat"]), cam, True)
            n_total += 1

            imgL = load_cond_rgb(v6_data, vos_root, cond, seq, "left", i)
            imgR = load_cond_rgb(v6_data, vos_root, cond, seq, "right", i)
            mL_sam = np.array(Image.open(vos_root / "v6" / cond / seq / "left" / f"{stem}.png").convert("L")) > 0
            mR_sam = np.array(Image.open(vos_root / "v6" / cond / seq / "right" / f"{stem}.png").convert("L")) > 0

            # 1) B1 (传统背景差分)
            C, A, _, _, _, _, r_bg = dg.reconstruct_frame(imgL, imgR, bgL, bgR, meta)
            if r_bg == "":
                b1_bg_valid += 1
                C_cam = rb2.to_cam_point(C, cam, True)
                A_cam = rb2.to_cam_dir(A, cam, True)
                b1_bg_errs.append((float(np.linalg.norm(C_cam - TC) * 100.0), float(rb2.ang_err(A_cam, TD)), np.nan))

            # 2) B1 (SAM 2 掩码)
            C2, A2, _, _, _, _, r_sam = dg.reconstruct_frame(imgL, imgR, bgL, bgR, meta, maskL=mL_sam, maskR=mR_sam)
            if r_sam == "":
                b1_sam_valid += 1
                C2_cam = rb2.to_cam_point(C2, cam, True)
                A2_cam = rb2.to_cam_dir(A2, cam, True)
                b1_sam_errs.append((float(np.linalg.norm(C2_cam - TC) * 100.0), float(rb2.ang_err(A2_cam, TD)), np.nan))

            # 3) B2 (同步条件下的 FoundationPose)
            b2_pf = b2_poses_root / cond / "ob_in_cam" / seq / f"{stem}.txt"
            if b2_pf.exists():
                b2_pose = np.loadtxt(b2_pf).reshape(4, 4)
                if np.isfinite(b2_pose).all():
                    b2_valid += 1
                    b2_errs.append(eval_pose_err(b2_pose, gt, cam, axis_obj, tip_obj))

            # 4) M (升级版遮挡感知精化)
            depth = np.load(b2_data_root / cond / "test_scenes" / seq / stem / "depth.npy")
            ctx = build_context_v6(b2_pf, depth, mL_sam, mR_sam, K, float(meta["B"]), L, history)
            if ctx is not None:
                t_m, a_m, R_m = refine_frame_v6(ctx, L, K)
                flag = ctx["tip_sign"]
                m_valid += 1
                history.append((t_m.copy(), a_m.copy()))
            else:
                if b2_pf.exists():
                    pose_fb = np.loadtxt(b2_pf).reshape(4, 4)
                    t_m, R_m = pose_fb[:3, 3], pose_fb[:3, :3]
                elif len(history) > 0:
                    t_m, a_m_prev = history[-1]
                    R_m = rot_from_axis(a_m_prev)
                else:
                    t_m, R_m = np.array([0.0, 0.0, 0.44]), np.eye(3)
                a_m = R_m @ EZ
                flag = 1

            seq_records.append((stem, t_m, a_m, R_m, gt))
            seq_dirs.append(flag * a_m / max(float(np.linalg.norm(a_m)), 1e-12))
            seq_flags.append(flag)

        # 时域滑动多数票消解尖端 180° 歧义
        fixed = mr.temporal_fix(seq_dirs, seq_flags)
        seq_traj = []
        (m_pose_dir / seq).mkdir(parents=True, exist_ok=True)
        for idx, (stem, t_m, a_m, R_m, gt) in enumerate(seq_records):
            sign = int(fixed[idx])
            R_out = R_m if sign == 1 else (R_m @ np.diag([1.0, -1.0, -1.0]))
            pose_out = np.eye(4)
            pose_out[:3, :3] = R_out
            pose_out[:3, 3] = t_m
            np.savetxt(m_pose_dir / seq / f"{stem}.txt", pose_out, fmt="%.10e")

            pe, ae, te = eval_pose_err(pose_out, gt, cam, axis_obj, tip_obj)
            m_errs.append((pe, ae, te))
            seq_traj.append(dict(
                frame=stem,
                tip_cam_m=(R_out @ tip_obj + t_m).tolist(),
                axis_cam=(R_out @ axis_obj).tolist(),
                pos_err_cm=pe,
                axis_err_deg=ae,
                tip_err_cm=te,
            ))
        traj_out[seq] = dict(
            n_frames=len(seq_traj),
            task=meta.get("task", ""),
            skill=meta.get("skill", ""),
            frames=seq_traj,
        )

    json.dump(
        dict(axis_object_frame=axis_obj.tolist(), tip_object_frame=tip_obj.tolist(), sequences=traj_out),
        open(out_root / cond / "m_v6_trajectory.json", "w", encoding="utf-8"),
        indent=2,
    )
    res = dict(
        condition=cond,
        cpu_seconds=round(time.time() - t0, 1),
        B1_legacy_bgsub=summarize_errs(b1_bg_errs, n_total, b1_bg_valid),
        B1_sam2=summarize_errs(b1_sam_errs, n_total, b1_sam_valid),
        B2_sam2=summarize_errs(b2_errs, n_total, b2_valid),
        M_upgraded=summarize_errs(m_errs, n_total, m_valid),
    )
    print(
        f"[M-v6] {cond}: B1_bg={res['B1_legacy_bgsub'].get('pos_median_cm','—')}cm ({res['B1_legacy_bgsub']['valid_rate_pct']}%) | "
        f"B1_sam={res['B1_sam2'].get('pos_median_cm','—')}cm | "
        f"B2={res['B2_sam2'].get('pos_median_cm','—')}cm | "
        f"M={res['M_upgraded'].get('pos_median_cm','—')}cm / tipP95={res['M_upgraded'].get('tip_p95_cm','—')}cm / succ={res['M_upgraded'].get('success_2cm_5deg','—')}%",
        flush=True,
    )
    return res


def write_three_way_outputs(all_res: Dict[str, dict], out_root: Path) -> None:
    json.dump(all_res, open(out_root / "route_a_three_way.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    lines = [
        "# Route A 三配置同步对比报告（v6 大轨迹 × SAM 2 × 同步退化 × 升级 M）", "",
        "所有条件均为**全同步输入**（B2 与 M 均在对应退化图 + SAM 2 掩码 + 同步反推深度上真实推理，绝不泄漏干净 B2 或干净深度）。", "",
        "| 条件 | 方法 | 有效帧 | 位置中位 cm | 位置 P95 cm | 长轴中位 ° | 尖端 P95 cm | 成功率@2cm5° |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cond, r in all_res.items():
        for label, key in (
            ("B1 (传统 bg-sub)", "B1_legacy_bgsub"),
            ("B1 (SAM 2 掩码)", "B1_sam2"),
            ("B2 (FoundationPose)", "B2_sam2"),
            ("M (升级遮挡感知精化)", "M_upgraded"),
        ):
            m = r[key]
            lines.append(
                f"| {cond} | {label} | {m['n_valid']}/{m['n_total']} ({m['valid_rate_pct']:.1f}%) | "
                f"{m.get('pos_median_cm','—')} | {m.get('pos_p95_cm','—')} | "
                f"{m.get('axis_median_deg','—')} | {m.get('tip_p95_cm','—')} | "
                f"{m.get('success_2cm_5deg','—')}% |"
            )
    (out_root / "route_a_three_way.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = list(all_res.keys())
    methods = [("B1_legacy_bgsub", "B1 (bg-sub)", "#9e9e9e"),
               ("B1_sam2", "B1 (SAM2)", "#5b9bd5"),
               ("B2_sam2", "B2 (FoundationPose)", "#ed7d31"),
               ("M_upgraded", "M (Upgraded)", "#2e7d32")]
    x = np.arange(len(conds))
    w = 0.19
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for k, (key, title, col) in enumerate(methods):
        pos_vals = [all_res[c][key].get("pos_median_cm", 0.0) if all_res[c][key]["n_valid"] > 0 else 0.0 for c in conds]
        succ_vals = [all_res[c][key].get("success_2cm_5deg", 0.0) if all_res[c][key]["n_valid"] > 0 else 0.0 for c in conds]
        axs[0].bar(x + (k - 1.5) * w, pos_vals, w, label=title, color=col)
        axs[1].bar(x + (k - 1.5) * w, succ_vals, w, label=title, color=col)
    axs[0].axhline(1.5, color="red", ls="--", lw=1.0, label="Acceptance <=1.5 cm")
    axs[0].set_xticks(x); axs[0].set_xticklabels(conds); axs[0].set_ylabel("Median Pos Error (cm)")
    axs[0].set_title("Position Error (Lower is Better)"); axs[0].legend(fontsize=8); axs[0].grid(axis="y", alpha=0.3)
    axs[1].set_xticks(x); axs[1].set_xticklabels(conds); axs[1].set_ylabel("Success @ <=2cm & <=5deg (%)")
    axs[1].set_ylim(0, 108); axs[1].set_title("Success Rate (Higher is Better)"); axs[1].legend(fontsize=8); axs[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_root / "route_a_three_way_bars.png", dpi=150)
    plt.close(fig)


def run_local_unit_test(out_dir: Path) -> int:
    """无 GPU 本地单元测试：用 v5 seq_00 在 clean 与合成 40% 遮挡上校验升级版 M 数学无误且优于直接质心。"""
    from prepare_b2_v6 import depth_along_axis
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = ROOT / "data" / "v5" / "seq_00"
    meta = json.load(open(sd / "meta.json", encoding="utf-8"))
    cam = rb2.cam_basis(meta)
    tip_cfg = json.load(open(ROOT / "data" / "v5_annotations" / "tip.json", encoding="utf-8"))
    L = float(tip_cfg["axial_length_m"])
    K = np.array([[meta["f"], 0.0, meta["res"][0] / 2.0], [0.0, meta["f"], meta["res"][1] / 2.0], [0.0, 0.0, 1.0]])
    bgL = np.array(Image.open(sd / "bg_left.png").convert("RGB")).astype(np.int16)
    bgR = np.array(Image.open(sd / "bg_right.png").convert("RGB")).astype(np.int16)

    raw_errs, m_errs = [], []
    hist: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(40):
        imgL = np.array(Image.open(sd / "left" / f"frame_{i:04d}.png").convert("RGB")).astype(np.int16)
        imgR = np.array(Image.open(sd / "right" / f"frame_{i:04d}.png").convert("RGB")).astype(np.int16)
        mL0 = dg.silhouette(imgL, bgL, meta["thresh"])
        mR0 = dg.silhouette(imgR, bgR, meta["thresh"])
        # 前 10 帧干净建立初速度，第 10..39 帧施加真实 40% 末端遮挡（固定同一端）
        gt = json.load(open(sd / f"frame_{i:04d}.json", encoding="utf-8"))["instr1"]
        TC = rb2.to_cam_point(gt["pos"], cam, True)
        TD = rb2.to_cam_dir(rb2.quat_axis(gt["quat"]), cam, True)
        if i >= 10:
            # 用真值投影方向固定同一遮挡端，确保只测遮挡几何本身而非 PCA 翻转
            p_dir = np.array([TD[0], TD[1]])
            mL = dg.occlude_mask(mL0, 0.40, orient=p_dir)
            mR = dg.occlude_mask(mR0, 0.40, orient=p_dir)
        else:
            mL, mR = mL0, mR0

        C, A, Z, _, _, _, reason = dg.reconstruct_frame(imgL, imgR, bgL, bgR, meta, maskL=mL, maskR=mR)
        assert reason == "" and Z is not None
        dep = depth_along_axis(mL, C, A, Z, meta)
        C_cam = rb2.to_cam_point(C, cam, True)
        # 模拟略偏的 B2 初值（在被遮挡的局部质心附近 + 3 mm 扰动）
        ctx = build_context_v6(None, dep, mL, mR, K, float(meta["B"]), L, hist)
        assert ctx is not None
        t_m, a_m, _ = refine_frame_v6(ctx, L, K)
        hist.append((t_m.copy(), a_m.copy()))
        if i >= 10:
            raw_errs.append(float(np.linalg.norm(C_cam - TC) * 100.0))
            m_errs.append(float(np.linalg.norm(t_m - TC) * 100.0))

    raw_med = float(np.median(raw_errs))
    m_med = float(np.median(m_errs))
    res = dict(occluded_frames=len(raw_errs), raw_centroid_median_cm=round(raw_med, 3), upgraded_m_median_cm=round(m_med, 3))
    json.dump(res, open(out_dir / "m_v6_unit_test.json", "w", encoding="utf-8"), indent=2)
    print(f"[unit-test] 40% 遮挡 (v5 seq_00 f10..39): B1质心 {raw_med:.2f} cm → 升级 M {m_med:.2f} cm", flush=True)
    assert m_med < raw_med, f"Upgraded M ({m_med:.3f}) did not improve over occluded centroid ({raw_med:.3f})"
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-data", default=str(ROOT / "data" / "v6"))
    ap.add_argument("--vos-root", default=str(ROOT / "experiments" / "outputs_route_a" / "stage2_vos"))
    ap.add_argument("--b2-data-root", default=str(ROOT / "experiments" / "outputs_route_a" / "b2_v6_data"))
    ap.add_argument("--b2-poses-root", default=str(ROOT / "experiments" / "outputs_route_a" / "stage3_b2"))
    ap.add_argument("--out", default=str(ROOT / "experiments" / "outputs_route_a" / "stage3_m"))
    ap.add_argument("--tip", default=str(ROOT / "data" / "v5_annotations" / "tip.json"))
    ap.add_argument("--conditions", default="clean,occlude40,noise20")
    ap.add_argument("--unit-test", action="store_true")
    args = ap.parse_args()

    if args.unit_test:
        return run_local_unit_test(ROOT / "experiments" / "outputs_route_a" / "local_check")

    tip_cfg = json.load(open(args.tip, encoding="utf-8"))
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    all_res = {}
    for cond in [c for c in args.conditions.split(",") if c]:
        (out_root / cond).mkdir(parents=True, exist_ok=True)
        all_res[cond] = run_condition(
            cond, Path(args.v6_data), Path(args.vos_root),
            Path(args.b2_data_root), Path(args.b2_poses_root),
            out_root, tip_cfg,
        )
    write_three_way_outputs(all_res, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
