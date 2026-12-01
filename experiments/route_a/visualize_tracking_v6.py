#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize_tracking_v6.py — v6 轨迹跟踪与多维对比可视化套件（纯本地 CPU 后处理）

只读读取 data/v6 与 experiments/outputs_route_a/stage2..stage4 结果，不修改任何现有数据，
仅输出 3 个核心可视化文件到 experiments/outputs_route_a/stage5_visuals/：
  1) track_overlay_clean_vs_occ40.gif  — seq_01 (fig8) clean vs occlude40 双屏实时跟踪叠加对比
  2) traj_3d_compare.png               — clean / occlude40 下 GT vs B2 vs M 与熟手/新手 3D 轨迹对比图
  3) interactive_3d_compare.html       — 离线纯 HTML5 Canvas 可拖拽旋转/回放的 3D 轨迹浏览器
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "reconstruct"))
import extract_motion_metrics as emm  # noqa: E402
import report_b2 as rb2  # noqa: E402

DATA_V6 = ROOT / "data" / "v6"
DEPTH_V6 = ROOT / "data" / "v6_depth"
VOS_V6 = ROOT / "experiments" / "outputs_route_a" / "stage2_vos" / "v6"
B2_ROOT = ROOT / "experiments" / "outputs_route_a" / "stage3_b2"
M_ROOT = ROOT / "experiments" / "outputs_route_a" / "stage3_m"
SCORE_ROOT = ROOT / "experiments" / "outputs_route_a" / "stage4_scoring"
OUT_DIR = ROOT / "experiments" / "outputs_route_a" / "stage5_visuals"

CONDITIONS = ("clean", "occlude40", "noise20")
SEQS = ("seq_00", "seq_01", "seq_02", "seq_03", "seq_04", "seq_05")


def load_font(size: int) -> ImageFont.ImageFont:
    """加载矢量字体，失败时回退到 Pillow 内置字体。"""
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def project_uv(P_cam_m: np.ndarray, f: float, cx: float, cy: float) -> Tuple[float, float]:
    """OpenCV 针孔投影（direct_ydown 口径）：返回浮点像素坐标 (u, v)。"""
    X, Y, Z = float(P_cam_m[0]), float(P_cam_m[1]), float(P_cam_m[2])
    Z_safe = max(Z, 1e-4)
    return (f * X / Z_safe + cx, f * Y / Z_safe + cy)


def align_180_to_gt(
    axis: np.ndarray,
    tip_m: np.ndarray,
    gt_axis: np.ndarray,
    L_m: float,
    valid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """对连续去翻转后的轴与尖端序列做单次全局符号对齐（仅用于评估/画图口径统一）。"""
    A = axis.copy()
    P = tip_m.copy()
    mask = np.ones(len(A), dtype=bool) if valid is None else valid
    if not np.any(mask):
        return A, P, 0
    idx = np.where(mask)[0]
    A_lock, P_lock, info = emm.lock_180_flips(A[idx], P[idx])
    dots = np.sum(A_lock * gt_axis[idx], axis=1)
    if float(np.mean(dots)) < 0.0:
        P_lock = P_lock - L_m * A_lock
        A_lock = -A_lock
    A[idx] = A_lock
    P[idx] = P_lock
    return A, P, int(info["n_frame_flips"])


def load_osats_scores() -> Dict[str, dict]:
    """读取 clean 与 occlude40 下的 OSATS 评分汇总。"""
    scores: Dict[str, dict] = {}
    for cond, folder in (("clean", "v6_clean"), ("occlude40", "v6_occlude40")):
        p = SCORE_ROOT / folder / "osats_scores.json"
        if p.exists():
            scores[cond] = json.load(open(p, encoding="utf-8"))
    return scores


def load_all_sequences(tip_cfg: dict) -> dict:
    """加载全部 6 条序列在 3 种条件下的 GT、B2、M 位姿与尖端轨迹。"""
    tip_obj = np.asarray(tip_cfg["tip_object_frame"], dtype=np.float64)
    axis_obj = np.asarray(tip_cfg["axis_object_frame"], dtype=np.float64)
    half_L = float(tip_obj[2])
    L_m = float(tip_cfg["axial_length_m"])

    dataset: Dict[str, dict] = {}
    for seq in SEQS:
        sd = DATA_V6 / seq
        meta = json.load(open(sd / "meta.json", encoding="utf-8"))
        cam = rb2.cam_basis(meta)
        n_frames = int(meta["n_frames"])

        gt_tip = np.zeros((n_frames, 3), dtype=np.float64)
        gt_tail = np.zeros((n_frames, 3), dtype=np.float64)
        gt_center = np.zeros((n_frames, 3), dtype=np.float64)
        gt_axis = np.zeros((n_frames, 3), dtype=np.float64)
        for i in range(n_frames):
            gt = json.load(open(sd / f"frame_{i:04d}.json", encoding="utf-8"))["instr1"]
            TC = rb2.to_cam_point(gt["pos"], cam, True)
            TD = rb2.to_cam_dir(rb2.quat_axis(gt["quat"]), cam, True)
            TD = TD / max(float(np.linalg.norm(TD)), 1e-12)
            gt_center[i] = TC
            gt_axis[i] = TD
            gt_tip[i] = TC + TD * half_L
            gt_tail[i] = TC - TD * half_L

        cond_data: Dict[str, dict] = {}
        for cond in CONDITIONS:
            b2_tip_raw = np.zeros((n_frames, 3), dtype=np.float64)
            b2_tail_raw = np.zeros((n_frames, 3), dtype=np.float64)
            b2_axis_raw = np.zeros((n_frames, 3), dtype=np.float64)
            b2_valid = np.zeros(n_frames, dtype=bool)
            b2_pos_err = np.full(n_frames, np.nan, dtype=np.float64)
            b2_ang_err = np.full(n_frames, np.nan, dtype=np.float64)

            m_tip_raw = np.zeros((n_frames, 3), dtype=np.float64)
            m_axis_raw = np.zeros((n_frames, 3), dtype=np.float64)
            m_pos_err = np.zeros(n_frames, dtype=np.float64)
            m_ang_err = np.zeros(n_frames, dtype=np.float64)
            m_tip_err = np.zeros(n_frames, dtype=np.float64)

            for i in range(n_frames):
                stem = f"frame_{i:04d}.txt"
                b2_p = B2_ROOT / cond / "ob_in_cam" / seq / stem
                if b2_p.exists():
                    pose = np.loadtxt(b2_p).reshape(4, 4)
                    R, t = rb2.pose_rt(pose, False)
                    if np.isfinite(pose).all() and 0.05 < float(t[2]) < 2.0:
                        ax = R @ axis_obj
                        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
                        b2_valid[i] = True
                        b2_axis_raw[i] = ax
                        b2_tip_raw[i] = R @ tip_obj + t
                        b2_tail_raw[i] = t - ax * half_L
                        b2_pos_err[i] = float(np.linalg.norm(t - gt_center[i]) * 100.0)
                        b2_ang_err[i] = float(rb2.ang_err(ax, gt_axis[i]))

                m_p = M_ROOT / cond / "ob_in_cam" / seq / stem
                pose_m = np.loadtxt(m_p).reshape(4, 4)
                Rm, tm = rb2.pose_rt(pose_m, False)
                axm = Rm @ axis_obj
                axm = axm / max(float(np.linalg.norm(axm)), 1e-12)
                m_axis_raw[i] = axm
                m_tip_raw[i] = Rm @ tip_obj + tm
                m_pos_err[i] = float(np.linalg.norm(tm - gt_center[i]) * 100.0)
                m_ang_err[i] = float(rb2.ang_err(axm, gt_axis[i]))

            b2_axis_lock, b2_tip_lock, b2_n_flips = align_180_to_gt(b2_axis_raw, b2_tip_raw, gt_axis, L_m, b2_valid)
            b2_tail_lock = b2_tip_lock - L_m * b2_axis_lock

            m_axis_lock, m_tip_lock, m_n_flips = align_180_to_gt(m_axis_raw, m_tip_raw, gt_axis, L_m)
            m_tail_lock = m_tip_lock - L_m * m_axis_lock
            m_tip_err = np.linalg.norm(m_tip_lock - gt_tip, axis=1) * 100.0

            b2_val_pos = b2_pos_err[b2_valid]
            cond_data[cond] = dict(
                b2_tip_raw=b2_tip_raw,
                b2_tail_raw=b2_tail_raw,
                b2_tip=b2_tip_lock,
                b2_tail=b2_tail_lock,
                b2_valid=b2_valid,
                b2_pos_err=b2_pos_err,
                b2_ang_err=b2_ang_err,
                b2_n_invalid=int((~b2_valid).sum()),
                b2_n_flips=b2_n_flips,
                b2_pos_med=round(float(np.median(b2_val_pos)), 2) if len(b2_val_pos) else float("nan"),
                b2_ang_med=round(float(np.median(b2_ang_err[b2_valid])), 2) if len(b2_val_pos) else float("nan"),
                m_tip=m_tip_lock,
                m_tail=m_tail_lock,
                m_pos_err=m_pos_err,
                m_ang_err=m_ang_err,
                m_tip_err=m_tip_err,
                m_n_flips=m_n_flips,
                m_pos_med=round(float(np.median(m_pos_err)), 2),
                m_ang_med=round(float(np.median(m_ang_err)), 2),
                m_tip_p95=round(float(np.percentile(m_tip_err, 95)), 2),
            )

        dataset[seq] = dict(
            meta=meta,
            task=meta.get("task", ""),
            skill=meta.get("skill", ""),
            n_frames=n_frames,
            gt_center=gt_center,
            gt_tip=gt_tip,
            gt_tail=gt_tail,
            conditions=cond_data,
        )
    return dataset


def verify_gt_projection(dataset: dict) -> None:
    """自检：核对 seq_01 首/中帧 GT 中心投影点紧贴真实渲染掩码，确保零坐标错位。"""
    seq_rec = dataset["seq_01"]
    meta = seq_rec["meta"]
    f = float(meta["f"])
    cx, cy = meta["res"][0] / 2.0, meta["res"][1] / 2.0
    for fi in (0, 50):
        u, v = project_uv(seq_rec["gt_center"][fi], f, cx, cy)
        seg = np.load(DEPTH_V6 / "seq_01" / "seg_left" / f"frame_{fi:04d}.npz")["mask"] > 0
        ys, xs = np.nonzero(seg)
        dist = float(np.sqrt((xs - u) ** 2 + (ys - v) ** 2).min())
        if dist > 3.0:
            raise RuntimeError(f"GT 投影自检失败：seq_01 frame_{fi:04d} 投影距掩码 {dist:.2f} px > 3 px")
    print("[check] GT projection alignment verified (<= 3.0 px from rendered mask).", flush=True)


def draw_dashed_line(draw: ImageDraw.ImageDraw, p0: Tuple[float, float], p1: Tuple[float, float], fill, width: int = 2, dash: int = 6) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = float(np.hypot(x1 - x0, y1 - y0))
    if dist < 1e-3:
        return
    steps = max(int(dist / dash), 1)
    for k in range(0, steps, 2):
        t0 = k / steps
        t1 = min((k + 1) / steps, 1.0)
        draw.line(
            [(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0), (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)],
            fill=fill,
            width=width,
        )


def draw_circle(draw: ImageDraw.ImageDraw, pt: Tuple[float, float], r: int, outline=None, fill=None, width: int = 2) -> None:
    x, y = pt
    draw.ellipse([x - r, y - r, x + r, y + r], outline=outline, fill=fill, width=width)


def render_gif_clean_vs_occ40(dataset: dict, out_path: Path) -> None:
    """交付物 1：seq_01 (fig8) clean vs occlude40 双屏同步跟踪对比 GIF。"""
    seq = "seq_01"
    rec = dataset[seq]
    meta = rec["meta"]
    w0, h0 = meta["res"]
    scale = 1.5
    pw, ph = int(w0 * scale), int(h0 * scale)  # 480 x 360
    hud_h, foot_h = 38, 28
    canvas_w, canvas_h = pw * 2, hud_h + ph + foot_h  # 960 x 426
    f = float(meta["f"])
    cx, cy = w0 / 2.0, h0 / 2.0

    font_title = load_font(13)
    font_sub = load_font(12)

    def proj_scaled(P_m: np.ndarray) -> Tuple[float, float]:
        u, v = project_uv(P_m, f, cx, cy)
        return (u * scale, v * scale + hud_h)

    frames: List[Image.Image] = []
    for i in range(0, rec["n_frames"], 2):
        canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 30))
        draw = ImageDraw.Draw(canvas)

        for col, cond in enumerate(("clean", "occlude40")):
            x_off = col * pw
            if cond == "clean":
                rgb_path = DATA_V6 / seq / "left" / f"frame_{i:04d}.png"
            else:
                rgb_path = VOS_V6 / "occlude40_rgb" / seq / "left" / f"frame_{i:04d}.png"
            mask_path = VOS_V6 / cond / seq / "left" / f"frame_{i:04d}.png"

            rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.float32)
            mask = np.array(Image.open(mask_path).convert("L")) > 0
            rgb[mask] = 0.78 * rgb[mask] + 0.22 * np.array([50.0, 235.0, 120.0], dtype=np.float32)
            panel = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((pw, ph), Image.Resampling.BILINEAR)
            canvas.paste(panel, (x_off, hud_h))

            def shift(pt: Tuple[float, float]) -> Tuple[float, float]:
                return (pt[0] + x_off, pt[1])

            cd = rec["conditions"][cond]

            # 1) M 历史 2D 尖端渐隐轨迹拖尾（最近 25 帧）
            start_k = max(0, i - 25)
            for k in range(start_k, i):
                p0 = shift(proj_scaled(cd["m_tip"][k]))
                p1 = shift(proj_scaled(cd["m_tip"][k + 1]))
                frac = (k - start_k + 1) / max(i - start_k, 1)
                col_trail = (0, int(110 + 130 * frac), int(160 + 95 * frac))
                draw.line([p0, p1], fill=col_trail, width=2)

            # 2) GT 灰色虚线杆身 + 空心圆尖端
            gt_p0 = shift(proj_scaled(rec["gt_tail"][i]))
            gt_p1 = shift(proj_scaled(rec["gt_tip"][i]))
            draw_dashed_line(draw, gt_p0, gt_p1, fill=(225, 225, 225), width=2, dash=7)
            draw_circle(draw, gt_p1, r=5, outline=(245, 245, 245), width=2)

            # 3) B2 原始预测橙线（忠实反映偶发翻转与遮挡漂移）
            if cd["b2_valid"][i]:
                b2_p0 = shift(proj_scaled(cd["b2_tail_raw"][i]))
                b2_p1 = shift(proj_scaled(cd["b2_tip_raw"][i]))
                draw.line([b2_p0, b2_p1], fill=(255, 145, 20), width=2)
                draw_circle(draw, b2_p1, r=4, fill=(255, 145, 20))
                b2_txt = f"B2:{cd['b2_pos_err'][i]:.2f}cm/{cd['b2_ang_err'][i]:.1f}deg"
            else:
                b2_txt = "B2:INVALID"

            # 4) M 精化预测亮青线 + 尖端实心圆
            m_p0 = shift(proj_scaled(cd["m_tail"][i]))
            m_p1 = shift(proj_scaled(cd["m_tip"][i]))
            draw.line([m_p0, m_p1], fill=(0, 215, 255), width=3)
            draw_circle(draw, m_p1, r=4, fill=(0, 240, 255), outline=(10, 40, 70), width=1)

            # HUD 文字
            title_lbl = "CLEAN" if cond == "clean" else "OCCLUDE 40%"
            m_txt = f"M:{cd['m_pos_err'][i]:.2f}cm/{cd['m_ang_err'][i]:.1f}deg"
            draw.text((x_off + 10, 6), f"{title_lbl} | seq_01 (fig8) f={i:02d}/99", fill=(240, 245, 255), font=font_title)
            draw.text((x_off + 10, 22), f"{b2_txt}  |  {m_txt}", fill=(165, 230, 255), font=font_sub)

        draw.line([(pw, 0), (pw, hud_h + ph)], fill=(60, 70, 88), width=2)
        legend = "Legend:  [Green Tint] SAM2 Mask   [-- o] GT Truth   [Orange] B2 (FoundationPose Raw)   [Cyan + Trail] M (Refined)"
        draw.text((14, hud_h + ph + 7), legend, fill=(215, 224, 238), font=font_sub)
        frames.append(canvas)

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
    )
    print(f"[GIF] saved {out_path} ({len(frames)} frames)", flush=True)


def _to_plot_coords_cm(pts_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将相机坐标 (X右, Y下, Z前) m 转成直观绘图坐标 (X右, Z深, -Y高) cm。"""
    p = pts_m * 100.0
    return p[:, 0], p[:, 2], -p[:, 1]


def render_static_3d_png(dataset: dict, osats: dict, out_path: Path) -> None:
    """交付物 2：clean / occlude40 下 GT vs B2 vs M 与熟手/新手 3D 轨迹对比图（2x3）。"""
    fig = plt.figure(figsize=(16.5, 9.6), dpi=240, constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")

    def plot_gt_b2_m(ax, seq: str, cond: str, title: str) -> None:
        rec = dataset[seq]
        cd = rec["conditions"][cond]
        gx, gy, gz = _to_plot_coords_cm(rec["gt_tip"])
        ax.plot(gx, gy, gz, color="#1f2937", ls="--", lw=1.8, label="GT")

        vmask = cd["b2_valid"]
        if np.any(vmask):
            bx, by, bz = _to_plot_coords_cm(cd["b2_tip"][vmask])
            ax.plot(bx, by, bz, color="#f97316", ls=":", lw=1.35, alpha=0.88, label="B2 (locked)")

        mx, my, mz = _to_plot_coords_cm(cd["m_tip"])
        ax.plot(mx, my, mz, color="#0284c7", ls="-", lw=2.1, label="M (refined)")
        ax.scatter([gx[0]], [gy[0]], [gz[0]], color="#16a34a", s=26, zorder=5, label="Start")

        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
        ax.set_xlabel("X (cm)", fontsize=8, labelpad=2)
        ax.set_ylabel("Depth Z (cm)", fontsize=8, labelpad=2)
        ax.set_zlabel("Height -Y (cm)", fontsize=8, labelpad=2)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=22, azim=-56)
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.88)

        note = (
            f"B2 med: {cd['b2_pos_med']:.2f} cm (inv:{cd['b2_n_invalid']}, flips:{cd['b2_n_flips']})\n"
            f"M  med: {cd['m_pos_med']:.2f} cm | tip P95: {cd['m_tip_p95']:.2f} cm"
        )
        ax.text2D(0.02, 0.95, note, transform=ax.transAxes, fontsize=7.5, va="top",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9))

    def plot_exp_vs_nov(ax, exp_seq: str, nov_seq: str, cond: str, title: str) -> None:
        exp_m = dataset[exp_seq]["conditions"][cond]["m_tip"]
        nov_m = dataset[nov_seq]["conditions"][cond]["m_tip"]
        ex, ey, ez = _to_plot_coords_cm(exp_m)
        nx, ny, nz = _to_plot_coords_cm(nov_m)

        sc_map = osats.get(cond, {}).get("sequences", {})
        e_sc = sc_map.get(exp_seq, {}).get("osats_total_5", float("nan"))
        n_sc = sc_map.get(nov_seq, {}).get("osats_total_5", float("nan"))

        ax.plot(ex, ey, ez, color="#0284c7", lw=2.1, label=f"Expert {exp_seq} (OSATS {e_sc:.2f})")
        ax.plot(nx, ny, nz, color="#dc2626", lw=1.6, alpha=0.88, label=f"Novice {nov_seq} (OSATS {n_sc:.2f})")
        ax.scatter([ex[0]], [ey[0]], [ez[0]], color="#16a34a", s=24, zorder=5)

        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
        ax.set_xlabel("X (cm)", fontsize=8, labelpad=2)
        ax.set_ylabel("Depth Z (cm)", fontsize=8, labelpad=2)
        ax.set_zlabel("Height -Y (cm)", fontsize=8, labelpad=2)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=22, azim=-56)
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.88)

        e_len = sc_map.get(exp_seq, {}).get("path_length_cm", 0.0)
        n_len = sc_map.get(nov_seq, {}).get("path_length_cm", 0.0)
        e_dev = sc_map.get(exp_seq, {}).get("lateral_dev_rms_cm", 0.0)
        n_dev = sc_map.get(nov_seq, {}).get("lateral_dev_rms_cm", 0.0)
        note = f"Path: Exp {e_len:.1f} vs Nov {n_len:.1f} cm\nLat Dev: {e_dev:.3f} vs {n_dev:.3f} cm"
        ax.text2D(0.02, 0.95, note, transform=ax.transAxes, fontsize=7.5, va="top",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffbeb", edgecolor="#fcd34d", alpha=0.9))

    panels = [
        (1, lambda ax: plot_gt_b2_m(ax, "seq_00", "clean", "Clean: seq_00 (arc) — GT vs B2 vs M")),
        (2, lambda ax: plot_gt_b2_m(ax, "seq_01", "clean", "Clean: seq_01 (fig8) — GT vs B2 vs M")),
        (3, lambda ax: plot_exp_vs_nov(ax, "seq_00", "seq_03", "clean", "Clean M Pred: Expert vs Novice (arc)")),
        (4, lambda ax: plot_gt_b2_m(ax, "seq_00", "occlude40", "Occlude 40%: seq_00 (arc) — GT vs B2 vs M")),
        (5, lambda ax: plot_gt_b2_m(ax, "seq_01", "occlude40", "Occlude 40%: seq_01 (fig8) — GT vs B2 vs M")),
        (6, lambda ax: plot_exp_vs_nov(ax, "seq_01", "seq_04", "occlude40", "Occlude 40% M Pred: Expert vs Novice (fig8)")),
    ]
    for slot, fn in panels:
        ax = fig.add_subplot(2, 3, slot, projection="3d")
        fn(ax)

    fig.suptitle(
        "Route A v6 — 3D Tip Trajectory Comparison: Ground Truth vs B2 (FoundationPose) vs M (Occl-Aware Refined)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"[PNG] saved {out_path}", flush=True)


def _round_pts(arr_m: np.ndarray) -> list:
    """将 (N, 3) 米坐标转为直观 (X, -Y, Z) cm 并保留 3 位小数，压缩 HTML 体积。"""
    cm = np.column_stack([arr_m[:, 0], -arr_m[:, 1], arr_m[:, 2]]) * 100.0
    return np.round(cm, 3).tolist()


def render_interactive_html(dataset: dict, osats: dict, out_path: Path) -> None:
    """交付物 3：零外部依赖的纯 HTML5 Canvas 3D 交互对比网页。"""
    payload: Dict[str, dict] = {"sequences": {}, "osats": {}}
    for cond, doc in osats.items():
        payload["osats"][cond] = doc.get("sequences", {})

    for seq in SEQS:
        rec = dataset[seq]
        seq_obj = {
            "task": rec["task"],
            "skill": rec["skill"],
            "n_frames": rec["n_frames"],
            "gt_tip": _round_pts(rec["gt_tip"]),
            "gt_tail": _round_pts(rec["gt_tail"]),
            "conditions": {},
        }
        for cond in CONDITIONS:
            cd = rec["conditions"][cond]
            seq_obj["conditions"][cond] = {
                "b2_tip": _round_pts(cd["b2_tip"]),
                "b2_tail": _round_pts(cd["b2_tail"]),
                "b2_valid": [int(x) for x in cd["b2_valid"]],
                "b2_pos_err": [None if np.isnan(x) else round(float(x), 2) for x in cd["b2_pos_err"]],
                "b2_ang_err": [None if np.isnan(x) else round(float(x), 2) for x in cd["b2_ang_err"]],
                "m_tip": _round_pts(cd["m_tip"]),
                "m_tail": _round_pts(cd["m_tail"]),
                "m_pos_err": [round(float(x), 2) for x in cd["m_pos_err"]],
                "m_ang_err": [round(float(x), 2) for x in cd["m_ang_err"]],
                "m_tip_err": [round(float(x), 2) for x in cd["m_tip_err"]],
                "summary": {
                    "b2_pos_med": cd["b2_pos_med"],
                    "b2_ang_med": cd["b2_ang_med"],
                    "b2_invalid": cd["b2_n_invalid"],
                    "b2_flips": cd["b2_n_flips"],
                    "m_pos_med": cd["m_pos_med"],
                    "m_ang_med": cd["m_ang_med"],
                    "m_tip_p95": cd["m_tip_p95"],
                },
            }
        payload["sequences"][seq] = seq_obj

    data_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)

    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>v6 器械 3D 轨迹跟踪对比（GT vs B2 vs M）</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex; height: 100vh; overflow: hidden;
  }
  #sidebar {
    width: 330px; min-width: 290px; background: var(--panel);
    border-right: 1px solid var(--border); padding: 16px;
    display: flex; flex-direction: column; gap: 12px; overflow-y: auto;
  }
  h1 { font-size: 16px; margin: 0 0 4px 0; color: #f8fafc; }
  .sub { font-size: 12px; color: var(--muted); line-height: 1.45; }
  .card {
    background: #0f172a88; border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px;
  }
  .card h2 { font-size: 12px; color: var(--accent); margin: 0 0 8px 0; text-transform: uppercase; letter-spacing: .5px; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  select, input[type=range] { width: 100%; }
  select {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 8px; font-size: 13px; margin-bottom: 8px;
  }
  .checks { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .checks label { display: flex; align-items: center; gap: 6px; color: var(--text); cursor: pointer; margin: 0; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .btn-row { display: flex; gap: 8px; margin-top: 6px; }
  button {
    flex: 1; background: #1d4ed8; color: #fff; border: none; border-radius: 6px;
    padding: 7px 10px; font-size: 12px; cursor: pointer; font-weight: 600;
  }
  button.sec { background: #334155; }
  button:hover { filter: brightness(1.12); }
  .stat-row { display: flex; justify-content: space-between; font-size: 12px; padding: 3px 0; border-bottom: 1px dashed #33415566; }
  .stat-row:last-child { border-bottom: none; }
  .val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: #f8fafc; }
  #viewport { flex: 1; position: relative; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  #hint {
    position: absolute; left: 16px; bottom: 14px; font-size: 12px; color: var(--muted);
    background: #0f172acc; border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px;
    pointer-events: none;
  }
</style>
</head>
<body>
<div id="sidebar">
  <div>
    <h1>v6 手术器械 3D 轨迹对比浏览器</h1>
    <div class="sub">鼠标左键拖拽 360° 旋转，滚轮缩放。单位：相机坐标系 cm。</div>
  </div>

  <div class="card">
    <h2>序列与条件</h2>
    <label>测试序列（熟手 vs 新手）</label>
    <select id="selSeq"></select>
    <label>成像退化条件</label>
    <select id="selCond">
      <option value="clean">clean（干净无退化）</option>
      <option value="occlude40" selected>occlude40（40% 真实遮挡）</option>
      <option value="noise20">noise20（高斯噪声 σ=20）</option>
    </select>
  </div>

  <div class="card">
    <h2>显示图层</h2>
    <div class="checks">
      <label><input type="checkbox" id="chkGT" checked /><span class="dot" style="background:#e2e8f0"></span>GT 真值</label>
      <label><input type="checkbox" id="chkB2" checked /><span class="dot" style="background:#f97316"></span>B2 位姿</label>
      <label><input type="checkbox" id="chkM" checked /><span class="dot" style="background:#38bdf8"></span>M 精化</label>
      <label><input type="checkbox" id="chkRod" checked /><span class="dot" style="background:#22c55e"></span>3D 杆身</label>
    </div>
  </div>

  <div class="card">
    <h2>时间轴回放</h2>
    <label>当前帧：<span id="lblFrame" class="val">0 / 99</span></label>
    <input type="range" id="rngFrame" min="0" max="99" value="0" />
    <div class="btn-row">
      <button id="btnPlay">播放 / 暂停</button>
      <button id="btnReset" class="sec">重置视角</button>
    </div>
  </div>

  <div class="card">
    <h2>实时指标与评分</h2>
    <div id="statsBox"></div>
  </div>
</div>

<div id="viewport">
  <canvas id="c"></canvas>
  <div id="hint">左键拖拽旋转 · 滚轮缩放 · 实心圆=器械尖端 · 虚线=GT · 橙线=B2 · 亮蓝=M</div>
</div>

<script id="traj-data" type="application/json">__DATA_JSON__</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById("traj-data").textContent);
  const canvas = document.getElementById("c");
  const ctx = canvas.getContext("2d");

  const selSeq = document.getElementById("selSeq");
  const selCond = document.getElementById("selCond");
  const chkGT = document.getElementById("chkGT");
  const chkB2 = document.getElementById("chkB2");
  const chkM = document.getElementById("chkM");
  const chkRod = document.getElementById("chkRod");
  const rngFrame = document.getElementById("rngFrame");
  const lblFrame = document.getElementById("lblFrame");
  const btnPlay = document.getElementById("btnPlay");
  const btnReset = document.getElementById("btnReset");
  const statsBox = document.getElementById("statsBox");

  Object.keys(DATA.sequences).forEach(s => {
    const info = DATA.sequences[s];
    const opt = document.createElement("option");
    opt.value = s;
    opt.textContent = `${s} — ${info.task} (${info.skill})`;
    selSeq.appendChild(opt);
  });
  selSeq.value = "seq_01";

  let yaw = -0.75, pitch = 0.35, zoom = 1.0, playing = false, timer = null;
  let dragging = false, lastX = 0, lastY = 0;

  function resize() {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }
  window.addEventListener("resize", resize);

  canvas.addEventListener("mousedown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener("mouseup", () => { dragging = false; });
  window.addEventListener("mousemove", e => {
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX; lastY = e.clientY;
    draw();
  });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    zoom = Math.max(0.35, Math.min(4.0, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    draw();
  }, { passive: false });

  [selSeq, selCond, chkGT, chkB2, chkM, chkRod].forEach(el => el.addEventListener("change", draw));
  rngFrame.addEventListener("input", () => { draw(); });
  btnReset.addEventListener("click", () => { yaw = -0.75; pitch = 0.35; zoom = 1.0; draw(); });
  btnPlay.addEventListener("click", () => {
    playing = !playing;
    if (playing) {
      timer = setInterval(() => {
        rngFrame.value = String((Number(rngFrame.value) + 1) % 100);
        draw();
      }, 65);
    } else {
      clearInterval(timer);
    }
  });

  function projFactory(center) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = Math.min(w, h) * 0.0155 * zoom;
    return p => {
      const dx = p[0] - center[0];
      const dy = p[1] - center[1];
      const dz = p[2] - center[2];
      // 先绕 Y（竖直高度轴）旋转，再绕 X 俯仰
      const x1 = cy * dx - sy * dz;
      const z1 = sy * dx + cy * dz;
      const y2 = cp * dy - sp * z1;
      const z2 = sp * dy + cp * z1;
      const persp = 120.0 / Math.max(120.0 + z2, 20.0);
      return [w * 0.5 + x1 * scale * persp, h * 0.52 - y2 * scale * persp, z2];
    };
  }

  function drawPoly(pts, color, width, dashed = false, valid = null) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([6, 5]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < pts.length; i++) {
      if (valid && !valid[i]) { started = false; continue; }
      const [u, v] = pts[i];
      if (!started) { ctx.moveTo(u, v); started = true; } else { ctx.lineTo(u, v); }
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawRod(tail2, tip2, color, width, label) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(tail2[0], tail2[1]);
    ctx.lineTo(tip2[0], tip2[1]);
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(tip2[0], tip2[1], width + 2.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = "11px sans-serif";
    ctx.fillText(label, tip2[0] + 6, tip2[1] - 4);
    ctx.restore();
  }

  function updateStats(seq, cond, fi, rec, cd) {
    const os = (DATA.osats[cond] && DATA.osats[cond][seq]) ? DATA.osats[cond][seq] : null;
    const s = cd.summary;
    const b2p = cd.b2_valid[fi] ? `${cd.b2_pos_err[fi]} cm` : "无效";
    const b2a = cd.b2_valid[fi] ? `${cd.b2_ang_err[fi]}°` : "—";
    statsBox.innerHTML = `
      <div class="stat-row"><span>当前帧 B2 中心/轴误差</span><span class="val">${b2p} / ${b2a}</span></div>
      <div class="stat-row"><span>当前帧 M 中心/轴误差</span><span class="val">${cd.m_pos_err[fi]} cm / ${cd.m_ang_err[fi]}°</span></div>
      <div class="stat-row"><span>当前帧 M 尖端误差</span><span class="val">${cd.m_tip_err[fi]} cm</span></div>
      <div class="stat-row"><span>全序列 B2 中位误差</span><span class="val">${s.b2_pos_med} cm / ${s.b2_ang_med}°</span></div>
      <div class="stat-row"><span>全序列 M 中位 / 尖端P95</span><span class="val">${s.m_pos_med} cm / ${s.m_tip_p95} cm</span></div>
      <div class="stat-row"><span>B2 崩溃帧 / 180°翻转次数</span><span class="val">${s.b2_invalid} / ${s.b2_flips}</span></div>
      <div class="stat-row"><span>M 预测 OSATS 总分</span><span class="val">${os ? os.osats_total_5 + " / 5.0" : "—"}</span></div>
    `;
  }

  function draw() {
    const seq = selSeq.value;
    const cond = selCond.value;
    const fi = Number(rngFrame.value);
    lblFrame.textContent = `${fi} / 99`;

    const rec = DATA.sequences[seq];
    const cd = rec.conditions[cond];
    const w = canvas.clientWidth, h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);

    // 算轨迹中心点
    let cx = 0, cy = 0, cz = 0;
    rec.gt_tip.forEach(p => { cx += p[0]; cy += p[1]; cz += p[2]; });
    const n = rec.gt_tip.length;
    const center = [cx / n, cy / n, cz / n];
    const proj = projFactory(center);

    // 底面参考网格 (y = min_y - 2)
    let minY = Infinity;
    rec.gt_tip.forEach(p => { if (p[1] < minY) minY = p[1]; });
    const gy = minY - 3.0;
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    for (let gx = -20; gx <= 20; gx += 5) {
      const a = proj([center[0] + gx, gy, center[2] - 20]);
      const b = proj([center[0] + gx, gy, center[2] + 20]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    for (let gz = -20; gz <= 20; gz += 5) {
      const a = proj([center[0] - 20, gy, center[2] + gz]);
      const b = proj([center[0] + 20, gy, center[2] + gz]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }

    if (chkGT.checked) drawPoly(rec.gt_tip.map(proj), "#e2e8f0", 1.8, true);
    if (chkB2.checked) drawPoly(cd.b2_tip.map(proj), "#f97316", 1.5, false, cd.b2_valid);
    if (chkM.checked) drawPoly(cd.m_tip.map(proj), "#38bdf8", 2.4, false);

    if (chkRod.checked) {
      if (chkGT.checked) drawRod(proj(rec.gt_tail[fi]), proj(rec.gt_tip[fi]), "#e2e8f0", 2.0, "GT");
      if (chkB2.checked && cd.b2_valid[fi]) drawRod(proj(cd.b2_tail[fi]), proj(cd.b2_tip[fi]), "#f97316", 2.2, "B2");
      if (chkM.checked) drawRod(proj(cd.m_tail[fi]), proj(cd.m_tip[fi]), "#22c55e", 3.2, "M");
    }
    updateStats(seq, cond, fi, rec, cd);
  }

  resize();
})();
</script>
</body>
</html>
"""
    html = html.replace("__DATA_JSON__", data_json)
    out_path.write_text(html, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[HTML] saved {out_path} ({size_kb:.1f} KB)", flush=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tip_cfg = json.load(open(ROOT / "data" / "v5_annotations" / "tip.json", encoding="utf-8"))
    dataset = load_all_sequences(tip_cfg)
    verify_gt_projection(dataset)
    osats = load_osats_scores()

    render_gif_clean_vs_occ40(dataset, OUT_DIR / "track_overlay_clean_vs_occ40.gif")
    render_static_3d_png(dataset, osats, OUT_DIR / "traj_3d_compare.png")
    render_interactive_html(dataset, osats, OUT_DIR / "interactive_3d_compare.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
