#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_b2_v6.py — 为 Route A 生成同步退化的 FoundationPose 输入数据（严禁干净深度泄漏）

对于每个条件（clean / occlude40 / noise20）：
  1) 参考视图：复用 data/v5_ref_views（8 张无 CAD 参考图，同款 dVRK Large Needle Driver）。
  2) 测试 RGB：
       - clean     → data/v6/seq_XX/left/frame_XXXX.png
       - occlude40 → stage2_vos/v6/occlude40_rgb/seq_XX/left/frame_XXXX.png（真实图像遮挡）
       - noise20   → 由 data/v6 按固定 seed 动态加 Gaussian σ=20 噪声
  3) 测试 mask：严格使用 Stage 2 SAM 2 在**该同一条件**下预测出的左/右图 mask。
  4) 同步双目深度：严格由该同一条件的左右 SAM 2 mask 做 B1 双目中心线三角化 + depth_along_axis，
     绝不借用 clean 深度或真值深度！

包含 --check 预检：校验参考视图点云跨度 0.05 < L < 0.25 m，避免白烧 GPU。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "reconstruct"))
import degrade as dg  # noqa: E402


def depth_along_axis(mask: np.ndarray, C: np.ndarray, A: np.ndarray, Z: float, meta: dict) -> np.ndarray:
    """复用 prepare_wapr_data.py 的沿轴深度三角化公式（只用图像/mask 反推）。"""
    f = float(meta["f"])
    cx, cy = meta["res"][0] / 2.0, meta["res"][1] / 2.0
    camL = np.array(meta["camL_pos"], dtype=np.float64)
    R = np.array(meta["right"], dtype=np.float64)
    U = np.array(meta["up"], dtype=np.float64)
    F = np.array(meta["forward"], dtype=np.float64)
    d0 = C - camL
    z0 = float(d0 @ F); x0 = float(d0 @ R); y0 = float(d0 @ U)
    az = float(A @ F); ax = float(A @ R); ay = float(A @ U)

    depth = np.zeros(mask.shape, dtype=np.float32)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return depth
    u = xs.astype(np.float64)
    v = ys.astype(np.float64)
    cu = (u - cx) * az - f * ax
    ru = f * x0 - (u - cx) * z0
    cv = (cy - v) * az - f * ay
    rv = f * y0 - (cy - v) * z0
    denom = cu**2 + cv**2
    t = np.where(denom > 1e-12, (cu * ru + cv * rv) / np.maximum(denom, 1e-12), 0.0)
    z = z0 + t * az
    ok = (z > 0.2) & (z < 1.0) & np.isfinite(z)
    depth[ys, xs] = np.where(ok, z, Z).astype(np.float32)
    return depth


def build_ref_views(out_dir: Path, ref_src: Path, n_views: int = 8) -> int:
    ob = out_dir / "ref_views" / "ob_0000001"
    for sub in ("rgb", "depth_enhanced", "mask", "cam_in_ob"):
        (ob / sub).mkdir(parents=True, exist_ok=True)
    for i in range(n_views):
        src = ref_src / f"view_{i:02d}"
        pose = json.load(open(src / "pose.json", encoding="utf-8"))
        shutil.copyfile(src / "rgb.png", ob / "rgb" / f"{i:07d}.png")
        shutil.copyfile(src / "mask.png", ob / "mask" / f"{i:07d}.png")
        depth_m = np.load(src / "depth.npz")["depth"].astype(np.float64)
        depth_mm = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)
        Image.fromarray(depth_mm).save(ob / "depth_enhanced" / f"{i:07d}.png")
        cam_in_ob = np.linalg.inv(np.array(pose["pose_cv"], dtype=np.float64))
        np.savetxt(ob / "cam_in_ob" / f"{i:07d}.txt", cam_in_ob, fmt="%.10e")
        if i == 0:
            f, cx, cy = pose["f"], pose["cx"], pose["cy"]
            K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
            np.savetxt(ob / "K.txt", K, fmt="%.10e")
    (ob / "select_frames.yml").write_text("# placeholder\nframes: []\n", encoding="utf-8")
    return n_views


def load_condition_rgb(data_root: Path, vos_root: Path, cond: str, seq: str, side: str, i: int) -> np.ndarray:
    if cond == "clean":
        return np.array(Image.open(data_root / seq / side / f"frame_{i:04d}.png").convert("RGB"))
    if cond == "occlude40":
        p = vos_root / "v6" / "occlude40_rgb" / seq / side / f"frame_{i:04d}.png"
        return np.array(Image.open(p).convert("RGB"))
    if cond == "noise20":
        rgb0 = np.array(Image.open(data_root / seq / side / f"frame_{i:04d}.png").convert("RGB")).astype(np.int16)
        seed = i + (0 if side == "left" else 10000)
        return np.clip(dg.add_noise(rgb0, 20.0, seed=seed), 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported condition: {cond}")


def build_condition(data_root: Path, vos_root: Path, ref_src: Path, out_dir: Path, cond: str) -> dict:
    done_flag = out_dir / "_PREP_DONE.json"
    if done_flag.exists():
        info = json.load(open(done_flag, encoding="utf-8"))
        if info.get("n_frames") == 600:
            print(f"[skip] b2_data/{cond} 已准备好（600 帧）", flush=True)
            return info

    build_ref_views(out_dir, ref_src)
    seqs = sorted(data_root.glob("seq_*"))
    if not seqs:
        raise RuntimeError(f"No seq_* directories found under {data_root}")
    n_total = 0
    n_valid_depth = 0
    for sd in seqs:
        seq = sd.name
        meta = json.load(open(sd / "meta.json", encoding="utf-8"))
        K = np.array([
            [meta["f"], 0.0, meta["res"][0] / 2.0],
            [0.0, meta["f"], meta["res"][1] / 2.0],
            [0.0, 0.0, 1.0],
        ])
        seq_out = out_dir / "test_scenes" / seq
        seq_out.mkdir(parents=True, exist_ok=True)
        np.savetxt(seq_out / "K.txt", K, fmt="%.10e")

        bgL = np.array(Image.open(sd / "bg_left.png").convert("RGB")).astype(np.int16)
        bgR = np.array(Image.open(sd / "bg_right.png").convert("RGB")).astype(np.int16)

        for i in range(meta["n_frames"]):
            rgbL = load_condition_rgb(data_root, vos_root, cond, seq, "left", i)
            rgbR = load_condition_rgb(data_root, vos_root, cond, seq, "right", i)
            mL = np.array(Image.open(vos_root / "v6" / cond / seq / "left" / f"frame_{i:04d}.png").convert("L")) > 0
            mR = np.array(Image.open(vos_root / "v6" / cond / seq / "right" / f"frame_{i:04d}.png").convert("L")) > 0

            # 用 SAM 2 左右掩码做同步双目中心线三角化 + 沿轴深度
            C, A, Z, _, _, _, reason = dg.reconstruct_frame(
                rgbL.astype(np.int16), rgbR.astype(np.int16), bgL, bgR, meta, maskL=mL, maskR=mR
            )
            if reason == "" and Z is not None:
                depth = depth_along_axis(mL, C, A, Z, meta)
                n_valid_depth += 1
            else:
                # 若极少数帧视差不足，给出有效占位零深度，保留观测缺失信号
                depth = np.zeros(mL.shape, dtype=np.float32)

            fdir = seq_out / f"frame_{i:04d}"
            fdir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgbL).save(fdir / "rgb.png")
            Image.fromarray((mL.astype(np.uint8)) * 255).save(fdir / "mask.png")
            np.save(fdir / "depth.npy", depth)
            shutil.copyfile(sd / f"frame_{i:04d}.json", fdir / "gt.json")
            n_total += 1

    info = dict(condition=cond, n_frames=n_total, n_valid_stereo_depth=n_valid_depth)
    json.dump(info, open(done_flag, "w", encoding="utf-8"), indent=2)
    print(f"[prep] {cond}: {n_total} 帧（有效同步双目深度 {n_valid_depth}/{n_total}）→ {out_dir}", flush=True)
    return info


def check_ref_geometry(b2_dir: Path) -> bool:
    ob = b2_dir / "ref_views" / "ob_0000001"
    K = np.loadtxt(ob / "K.txt")
    pts = []
    for p in sorted((ob / "rgb").glob("*.png")):
        stem = p.stem
        dep = np.array(Image.open(ob / "depth_enhanced" / f"{stem}.png"), dtype=np.float64) / 1000.0
        m = np.array(Image.open(ob / "mask" / f"{stem}.png")) > 0
        cam_in_ob = np.loadtxt(ob / "cam_in_ob" / f"{stem}.txt").reshape(4, 4)
        vs, us = np.nonzero(m & (dep > 0.05) & (dep < 1.0))
        zz = dep[vs, us]
        keep = np.abs(zz - np.median(zz)) < 0.10
        vs, us, zz = vs[keep], us[keep], zz[keep]
        pc = np.stack([(us - K[0, 2]) * zz / K[0, 0], (vs - K[1, 2]) * zz / K[1, 1], zz], axis=1)
        pts.append(pc @ cam_in_ob[:3, :3].T + cam_in_ob[:3, 3])
    all_pts = np.concatenate(pts, axis=0)
    span = np.ptp(all_pts, axis=0)
    L = float(np.max(span))
    frames = list((b2_dir / "test_scenes").glob("seq_*/frame_*"))
    print(f"[check] {b2_dir.name}: ref_span={span.round(4)} m (L={L:.4f} m), frames={len(frames)}", flush=True)
    return (0.05 < L < 0.25) and (len(frames) == 600)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-data", default=str(ROOT / "data" / "v6"))
    ap.add_argument("--vos-root", default=str(ROOT / "experiments" / "outputs_route_a" / "stage2_vos"))
    ap.add_argument("--ref-src", default=str(ROOT / "data" / "v5_ref_views"))
    ap.add_argument("--out-root", default=str(ROOT / "experiments" / "outputs_route_a" / "b2_v6_data"))
    ap.add_argument("--conditions", default="clean,occlude40,noise20")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    conds = [c for c in args.conditions.split(",") if c]
    for cond in conds:
        cdir = out_root / cond
        if not args.check:
            build_condition(Path(args.v6_data), Path(args.vos_root), Path(args.ref_src), cdir, cond)
        if not check_ref_geometry(cdir):
            raise SystemExit(f"[check] {cond} 预检未通过！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
