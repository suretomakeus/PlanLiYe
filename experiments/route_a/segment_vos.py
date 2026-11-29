#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
segment_vos.py — Route A 第 2 步：SAM 2 视频目标分割 vs 固定阈值背景差分

对比协议：
  - 传统基线（legacy bg-sub）：复用 degrade.silhouette(img, bg, thresh=30)
  - 视频目标分割（SAM 2.1）：仅在第 0 帧给出带 4 px 外扩的边界框提示（来自首帧参考掩码），
    后续第 1–99 帧完全由 SAM2VideoPredictor 自动传播跟踪（左右目分别独立追踪）。
  - 测试档位：
      * v6: clean, noise20 (Gaussian σ=20), blur5 (box k=5), occlude40 (图像空间真实 40% 遮挡)
      * v5: noise20 (直接对比 v5 固定阈值 0/600 全军覆没的痛点)

图像空间遮挡 occlude40 说明：
  在 RGB 图像上沿器械 2D 轴近端（-z 底座端）真实绘制一块不透明手部/组织色遮挡条，
  同时作用在左右目 RGB 上，并更新有效可见真值掩码，确保 SAM 2 与后续 B2/M
  看到的都是真实被遮挡后的图像（无任何干净图/真值泄漏）。

断点续跑：按 (dataset, condition, seq, side) 写 _DONE.json，重跑自动跳过已完成部分。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "reconstruct"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import degrade as dg  # noqa: E402
import report_b2 as rb2  # noqa: E402


def project_point_side(P_cam: np.ndarray, K: np.ndarray, baseline_x: float) -> np.ndarray:
    z = max(float(P_cam[2]), 1e-6)
    return np.array([
        K[0, 2] + K[0, 0] * (P_cam[0] - baseline_x) / z,
        K[1, 2] + K[1, 1] * P_cam[1] / z,
    ], dtype=np.float64)


def make_image_occluder_mask(
    gt_json: Path,
    meta: Dict,
    side: str,
    gt_mask: np.ndarray,
    frac: float = 0.40,
) -> np.ndarray:
    """在图像空间沿器械 -z 底座端构造真实 40% 不透明遮挡区域（左右目空间一致）。"""
    h, w = gt_mask.shape
    gt = json.load(open(gt_json, encoding="utf-8"))["instr1"]
    cam = rb2.cam_basis(meta)
    TC = rb2.to_cam_point(gt["pos"], cam, True)
    TD = rb2.to_cam_dir(rb2.quat_axis(gt["quat"]), cam, True)
    TD /= max(float(np.linalg.norm(TD)), 1e-12)
    L = float(meta["instrument"]["length_m"])
    p_tip = TC + (L / 2.0) * TD
    p_base = TC - (L / 2.0) * TD

    f = float(meta["f"])
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    bx = 0.0 if side == "left" else float(meta["B"])
    u_tip = project_point_side(p_tip, K, bx)
    u_base = project_point_side(p_base, K, bx)

    # 从 base 端覆盖至 base + frac*(tip - base) 的区域（带足够宽度遮住器械 + 背景）
    ys, xs = np.nonzero(gt_mask)
    if len(xs) < 10:
        return np.zeros_like(gt_mask, dtype=bool)
    axis2d = u_tip - u_base
    alen = float(np.linalg.norm(axis2d))
    if alen < 1e-3:
        return np.zeros_like(gt_mask, dtype=bool)
    d = axis2d / alen
    n = np.array([-d[1], d[0]], dtype=np.float64)

    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    s_proj = (pts - u_base) @ d
    s_lo, s_hi = float(s_proj.min()), float(s_proj.max())
    s_cut = s_lo + frac * (s_hi - s_lo)

    p0 = u_base + (s_lo - 10.0) * d
    p1 = u_base + s_cut * d
    half_w = 24.0
    poly = [
        tuple((p0 - half_w * n).tolist()),
        tuple((p1 - half_w * n).tolist()),
        tuple((p1 + half_w * n).tolist()),
        tuple((p0 + half_w * n).tolist()),
    ]
    canvas = Image.new("L", (w, h), 0)
    ImageDraw.Draw(canvas).polygon(poly, fill=255)
    return np.array(canvas) > 0


def apply_condition_to_frame(
    rgb: np.ndarray,
    gt_mask: np.ndarray,
    condition: str,
    frame_idx: int,
    gt_json: Path,
    meta: Dict,
    side: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (退化后的 uint8 RGB, 该条件下真实的可见前景掩码)。"""
    img = rgb.astype(np.int16)
    vis_mask = gt_mask.copy()
    if condition == "clean":
        out = img
    elif condition == "noise20":
        seed = frame_idx + (0 if side == "left" else 10000)
        out = dg.add_noise(img, 20.0, seed=seed)
    elif condition == "blur5":
        out = dg.blur_image(img, 5)
    elif condition == "occlude40":
        occ = make_image_occluder_mask(gt_json, meta, side, gt_mask, frac=0.40)
        out = img.copy()
        # 涂上接近手套/软组织的真实遮挡色块（略带微弱纹理）
        rng = np.random.default_rng(7000 + frame_idx)
        tex = rng.normal(0.0, 4.0, size=out.shape)
        glove_color = np.array([196.0, 168.0, 148.0])
        occ_rgb = np.clip(glove_color[None, None, :] + tex, 0, 255).astype(np.int16)
        out[occ] = occ_rgb[occ]
        vis_mask = gt_mask & (~occ)
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return np.clip(out, 0, 255).astype(np.uint8), vis_mask


def mask_metrics(pred: Optional[np.ndarray], gt: np.ndarray) -> Tuple[float, float, int]:
    if pred is None:
        return 0.0, 0.0, 0
    p = pred.astype(bool)
    g = gt.astype(bool)
    px = int(p.sum())
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    iou = inter / max(union, 1) if (union > 0) else 1.0
    dice = (2.0 * inter) / max(int(p.sum() + g.sum()), 1) if (p.sum() + g.sum() > 0) else 1.0
    return float(iou), float(dice), px


def load_sam2_predictor(model_size: str, ckpt_dir: Path, device: str = "cuda"):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    cfgs = {
        "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt",
                  "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"),
        "tiny":  ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt",
                  "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"),
    }
    cfg_name, fname, url = cfgs[model_size]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / fname
    if not ckpt_path.exists() or ckpt_path.stat().st_size < 50_000_000:
        import urllib.request
        print(f"[sam2] 下载权重 {url} → {ckpt_path}", flush=True)
        tmp = ckpt_path.with_suffix(".tmp")
        urllib.request.urlretrieve(url, str(tmp))
        os.replace(tmp, ckpt_path)
    predictor = build_sam2_video_predictor(cfg_name, str(ckpt_path), device=device)
    return predictor


def bbox_from_mask(mask: np.ndarray, pad: int = 4) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise RuntimeError("Frame 0 mask is empty, cannot initialize SAM 2 box prompt")
    h, w = mask.shape
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w - 1, int(xs.max()) + pad)
    y1 = min(h - 1, int(ys.max()) + pad)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def run_sam2_sequence(
    predictor,
    frames_rgb: List[np.ndarray],
    frame0_mask: np.ndarray,
) -> List[np.ndarray]:
    import torch

    tmp_dir = Path(tempfile.mkdtemp(prefix="sam2_seq_"))
    try:
        for idx, arr in enumerate(frames_rgb):
            # SAM 2 VideoPredictor 读取 JPEG 帧序列（文件名按数字排序）
            Image.fromarray(arr).save(tmp_dir / f"{idx:05d}.jpg", quality=98)

        box = bbox_from_mask(frame0_mask, pad=4)
        pred_masks = [np.zeros(frame0_mask.shape, dtype=bool) for _ in frames_rgb]
        amp_dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
            else torch.float16
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype):
            state = predictor.init_state(video_path=str(tmp_dir))
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                box=box,
            )
            for out_idx, _, out_logits in predictor.propagate_in_video(state):
                m = (out_logits[0, 0] > 0.0).detach().cpu().numpy().astype(bool)
                pred_masks[out_idx] = m
        return pred_masks
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_dataset_benchmark(
    dataset_name: str,
    data_root: Path,
    depth_root: Path,
    out_root: Path,
    conditions: List[str],
    predictor,
) -> Dict:
    summary = {}
    for cond in conditions:
        cond_dir = out_root / dataset_name / cond
        cond_dir.mkdir(parents=True, exist_ok=True)
        rgb_occ_dir = out_root / dataset_name / "occlude40_rgb"

        legacy_ious, legacy_dices, legacy_valid = [], [], 0
        sam_ious, sam_dices, sam_valid = [], [], 0
        total_frames = 0
        t0 = time.time()

        seqs = sorted([p.name for p in data_root.glob("seq_*") if p.is_dir()])
        for seq in seqs:
            sd = data_root / seq
            dd = depth_root / seq
            meta = json.load(open(sd / "meta.json", encoding="utf-8"))

            for side in ("left", "right"):
                done_file = cond_dir / seq / f"_DONE_{side}.json"
                mask_dir = cond_dir / seq / side
                mask_dir.mkdir(parents=True, exist_ok=True)

                frame_files = sorted((sd / side).glob("frame_*.png"))
                n_f = len(frame_files)
                degraded_rgbs: List[np.ndarray] = []
                vis_masks: List[np.ndarray] = []

                bg_arr = np.array(Image.open(sd / f"bg_{side}.png").convert("RGB")).astype(np.int16)

                for i, fp in enumerate(frame_files):
                    rgb0 = np.array(Image.open(fp).convert("RGB"))
                    gt_m = np.load(dd / f"seg_{side}" / f"frame_{i:04d}.npz")["mask"] > 0
                    gt_json = sd / f"frame_{i:04d}.json"
                    deg_rgb, vis_m = apply_condition_to_frame(rgb0, gt_m, cond, i, gt_json, meta, side)
                    degraded_rgbs.append(deg_rgb)
                    vis_masks.append(vis_m)
                    if cond == "occlude40":
                        odir = rgb_occ_dir / seq / side
                        odir.mkdir(parents=True, exist_ok=True)
                        op = odir / f"frame_{i:04d}.png"
                        if not op.exists():
                            Image.fromarray(deg_rgb).save(op)

                # 读取或运行 SAM 2 掩码（仅第 0 帧框提示）
                if done_file.exists() and len(list(mask_dir.glob("frame_*.png"))) == n_f:
                    sam_masks = [
                        np.array(Image.open(mask_dir / f"frame_{i:04d}.png").convert("L")) > 0
                        for i in range(n_f)
                    ]
                else:
                    sam_masks = run_sam2_sequence(predictor, degraded_rgbs, vis_masks[0])
                    for i, m in enumerate(sam_masks):
                        Image.fromarray(m.astype(np.uint8) * 255).save(mask_dir / f"frame_{i:04d}.png")
                    json.dump(dict(seq=seq, side=side, condition=cond, n_frames=n_f),
                              open(done_file, "w", encoding="utf-8"))

                # 统计 SAM 2 vs 传统固定阈值背景差分
                for i in range(n_f):
                    vis_m = vis_masks[i]
                    leg_m = dg.silhouette(degraded_rgbs[i].astype(np.int16), bg_arr, meta["thresh"])
                    liou, ldice, lpx = mask_metrics(leg_m, vis_m)
                    siou, sdice, spx = mask_metrics(sam_masks[i], vis_m)
                    legacy_ious.append(liou); legacy_dices.append(ldice)
                    sam_ious.append(siou); sam_dices.append(sdice)
                    if lpx >= 60 and liou >= 0.10:
                        legacy_valid += 1
                    if spx >= 60 and siou >= 0.10:
                        sam_valid += 1
                    total_frames += 1

        elapsed = time.time() - t0
        rec = {
            "dataset": dataset_name,
            "condition": cond,
            "n_views_total": total_frames,
            "legacy_bgsub": {
                "mean_iou": round(float(np.mean(legacy_ious)), 4),
                "mean_dice": round(float(np.mean(legacy_dices)), 4),
                "valid_frames": int(legacy_valid),
                "valid_rate_pct": round(legacy_valid / max(total_frames, 1) * 100.0, 1),
            },
            "sam2_vos": {
                "mean_iou": round(float(np.mean(sam_ious)), 4),
                "mean_dice": round(float(np.mean(sam_dices)), 4),
                "valid_frames": int(sam_valid),
                "valid_rate_pct": round(sam_valid / max(total_frames, 1) * 100.0, 1),
            },
            "seconds": round(elapsed, 1),
        }
        summary[cond] = rec
        print(
            f"[vos] {dataset_name}/{cond}: "
            f"bg-sub IoU={rec['legacy_bgsub']['mean_iou']:.3f} valid={rec['legacy_bgsub']['valid_rate_pct']}% | "
            f"SAM2 IoU={rec['sam2_vos']['mean_iou']:.3f} valid={rec['sam2_vos']['valid_rate_pct']}% ({elapsed:.1f}s)",
            flush=True,
        )
    return summary


def write_vos_report(all_results: Dict, out_root: Path) -> None:
    bench_json = out_root / "vos_benchmark.json"
    merged: Dict = {}
    if bench_json.exists():
        try:
            merged = json.load(open(bench_json, encoding="utf-8"))
        except Exception:
            merged = {}
    for ds_name, conds in all_results.items():
        merged.setdefault(ds_name, {}).update(conds)
    all_results = merged
    json.dump(all_results, open(bench_json, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    lines = [
        "# Route A 第 2 步：SAM 2 视频分割 vs 传统固定阈值背景差分", "",
        "协议：SAM 2.1（`sam2.1_hiera_small`）仅在第 0 帧接收边界框提示，第 1–99 帧全自动传播跟踪；",
        "左右目分别评估（每档 6 序列 × 100 帧 × 2 视角 = 1200 个视图帧），有效帧判据为预测面积 ≥ 60 px 且 IoU ≥ 0.10。", "",
        "| 数据集 | 条件 | 传统 bg-sub IoU | 传统有效率 | SAM 2 IoU | SAM 2 Dice | SAM 2 有效率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for ds_name, conds in all_results.items():
        for cond, r in conds.items():
            lb, sm = r["legacy_bgsub"], r["sam2_vos"]
            lines.append(
                f"| {ds_name} | {cond} | {lb['mean_iou']:.3f} | {lb['valid_rate_pct']:.1f}% | "
                f"**{sm['mean_iou']:.3f}** | {sm['mean_dice']:.3f} | **{sm['valid_rate_pct']:.1f}%** |"
            )
    (out_root / "vos_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 绘制对比柱状图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels, v_leg, v_sam = [], [], []
    for ds_name, conds in all_results.items():
        for cond, r in conds.items():
            labels.append(f"{ds_name}\n{cond}")
            v_leg.append(r["legacy_bgsub"]["mean_iou"])
            v_sam.append(r["sam2_vos"]["mean_iou"])
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.bar(x - w / 2, v_leg, w, label="Legacy bg-sub (thresh=30)", color="#b0b0b0")
    ax.bar(x + w / 2, v_sam, w, label="SAM 2.1 (frame-0 box only)", color="#2f6db3")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean IoU vs Visible GT")
    ax.set_title("Segmentation Benchmark: SAM 2.1 Video Tracking vs Fixed-Threshold BgSub")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (a, b) in enumerate(zip(v_leg, v_sam)):
        ax.text(i - w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_root / "vos_comparison.png", dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-data", default=str(ROOT / "data" / "v6"))
    ap.add_argument("--v6-depth", default=str(ROOT / "data" / "v6_depth"))
    ap.add_argument("--v5-data", default=str(ROOT / "data" / "v5"))
    ap.add_argument("--v5-depth", default=str(ROOT / "data" / "v5_depth"))
    ap.add_argument("--out", default=str(ROOT / "experiments" / "outputs_route_a" / "stage2_vos"))
    ap.add_argument("--ckpt-dir", default="/tmp/sam2_ckpts")
    ap.add_argument("--model-size", default="small", choices=("small", "tiny"))
    ap.add_argument("--v6-conditions", default="clean,noise20,blur5,occlude40")
    ap.add_argument("--compare-v5-noise20", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    predictor = load_sam2_predictor(args.model_size, Path(args.ckpt_dir), device=args.device)

    all_results = {}
    v6_conds = [c for c in args.v6_conditions.split(",") if c]
    if v6_conds:
        all_results["v6"] = run_dataset_benchmark(
            "v6", Path(args.v6_data), Path(args.v6_depth), out_root, v6_conds, predictor
        )
    if args.compare_v5_noise20:
        all_results["v5"] = run_dataset_benchmark(
            "v5", Path(args.v5_data), Path(args.v5_depth), out_root, ["noise20"], predictor
        )

    write_vos_report(all_results, out_root)
    print(f"[vos] 完成，报告输出到 {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
