#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_b2_resumable.py — Route A 断点续跑版 FoundationPose 推理脚本（不改动 v5 锁定脚本）

特性：
  1) 复用已验证的 refviews 网格重建逻辑（深度中位数 ±0.10 m 离群剔除 + 0.05<ext<0.25 m 自检）。
  2) 逐帧原子落盘：每帧写 .tmp 后 os.replace 到 ob_in_cam/{seq}/frame_XXXX.txt。
     断线重启后自动跳过所有已存在且包含 16 个有限浮点数的位姿文件。
  3) 每 10 帧写一次 heartbeat.json，方便远程监控进度、ETA 与峰值显存。
  4) 支持 --smoke-gate：仅跑 3 帧并校验 |t| ∈ [0.20, 1.00] m，失败立即报错退出。
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def prepare_work_dir(data_dir: str, work_dir: str):
    src = os.path.join(data_dir, "ref_views", "ob_0000001")
    dst = os.path.join(work_dir, "ref_views", "ob_0000001")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    return dst, os.path.join(dst, "model", "model.obj")


def build_mesh_from_ref_views(ob_dir: str, mesh_out: str) -> str:
    """8 参考视图 RGB-D 反投影融合 → 网格（与锁定版 run_b2_foundationpose.py 同口径）。"""
    import imageio.v2 as imageio
    import open3d as o3d
    import trimesh

    K = np.loadtxt(os.path.join(ob_dir, "K.txt"))
    pts, cols = [], []
    for rgb_p in sorted(glob.glob(os.path.join(ob_dir, "rgb", "*.png"))):
        stem = os.path.splitext(os.path.basename(rgb_p))[0]
        depth_mm = imageio.imread(os.path.join(ob_dir, "depth_enhanced", stem + ".png"))
        mask = imageio.imread(os.path.join(ob_dir, "mask", stem + ".png")) > 0
        cam_in_ob = np.loadtxt(os.path.join(ob_dir, "cam_in_ob", stem + ".txt")).reshape(4, 4)
        rgb = imageio.imread(rgb_p)[..., :3]
        z = depth_mm.astype(np.float64) / 1000.0
        vs, us = np.nonzero(mask & (z > 0.05) & (z < 1.0))
        if len(us) == 0:
            continue
        zz = z[vs, us]
        zmed = float(np.median(zz))
        keep = np.abs(zz - zmed) < 0.10
        vs, us, zz = vs[keep], us[keep], zz[keep]
        if len(us) == 0:
            continue
        x = (us - K[0, 2]) * zz / K[0, 0]
        y = (vs - K[1, 2]) * zz / K[1, 1]
        pc = np.stack([x, y, zz], axis=1)
        po = pc @ cam_in_ob[:3, :3].T + cam_in_ob[:3, 3]
        pts.append(po)
        cols.append(rgb[vs, us] / 255.0)
    points = np.concatenate(pts, axis=0)
    colors = np.concatenate(cols, axis=0)
    print(f"[refmesh] 反投影得到 {len(points)} 个点，跨度 {np.ptp(points, axis=0).round(4)} m", flush=True)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    pcd = pcd.voxel_down_sample(0.001)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))

    mesh = None
    try:
        omesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=8, linear_fit=False)
        omesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.05))
        lo, hi = np.asarray(pcd.points).min(0) - 0.004, np.asarray(pcd.points).max(0) + 0.004
        omesh = omesh.crop(o3d.geometry.AxisAlignedBoundingBox(lo, hi))
        if len(omesh.vertices) > 100 and len(omesh.triangles) > 100:
            tm = trimesh.Trimesh(vertices=np.asarray(omesh.vertices),
                                 faces=np.asarray(omesh.triangles))
            _ = tm.vertex_normals
            mesh = tm
            print(f"[refmesh] Poisson 网格：{len(tm.vertices)} 顶点 / {len(tm.faces)} 面", flush=True)
    except Exception as e:
        print(f"[refmesh] Poisson 失败（{e}），改用 PCA 圆柱", flush=True)

    if mesh is None:
        ctr = points.mean(0)
        q = points - ctr
        axis = np.linalg.eigh(q.T @ q)[1][:, -1]
        t = q @ axis
        L = float(t.max() - t.min())
        radial = np.linalg.norm(q - t[:, None] * axis, axis=1)
        r = float(np.clip(np.median(radial), 0.001, 0.01))
        mesh = trimesh.creation.cylinder(radius=r, height=L, sections=24)
        R = trimesh.geometry.align_vectors(np.array([0, 0, 1.0]), axis)
        mesh.apply_transform(R)
        mesh.apply_translation(t.mean() * axis + ctr)
        print(f"[refmesh] 圆柱兜底：L={L:.4f} m  r={r:.4f} m", flush=True)

    ext = float(np.max(mesh.extents))
    print(f"[refmesh] 网格尺寸 extents={np.asarray(mesh.extents).round(4)} m", flush=True)
    if not (0.05 < ext < 0.25):
        raise RuntimeError(f"重建网格最大边 {ext:.3f} m 异常（器械应约 0.129 m）")
    os.makedirs(os.path.dirname(mesh_out), exist_ok=True)
    mesh.export(mesh_out)
    return mesh_out


def is_valid_pose_file(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    try:
        arr = np.loadtxt(path).reshape(4, 4)
        return bool(np.isfinite(arr).all() and abs(arr[3, 3] - 1.0) < 1e-2)
    except Exception:
        return False


def atomic_write_pose(path: str, pose: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    np.savetxt(tmp, np.asarray(pose, dtype=np.float64).reshape(4, 4), fmt="%.10e")
    os.replace(tmp, path)


def infer_resumable(
    data_dir: str,
    mesh_file: str,
    out_dir: str,
    seqs: list[str],
    limit: int,
    est_refine_iter: int = 5,
) -> dict:
    import imageio.v2 as imageio
    import torch
    import trimesh
    from estimater import (ScorePredictor, PoseRefinePredictor,
                           FoundationPose, set_logging_format, set_seed, dr)

    set_logging_format()
    set_seed(0)
    mesh = trimesh.load(mesh_file)
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    debug_dir = os.path.join(out_dir, "debug")
    os.makedirs(debug_dir, exist_ok=True)
    est = FoundationPose(
        model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
        mesh=mesh, scorer=scorer, refiner=refiner,
        debug_dir=debug_dir, debug=0, glctx=glctx,
    )

    rows = []
    skipped = 0
    ran = 0
    t_run_start = time.time()

    # 先统计总待跑帧数
    work_items = []
    for seq in seqs:
        seq_dir = os.path.join(data_dir, "test_scenes", seq)
        frames = sorted(glob.glob(os.path.join(seq_dir, "frame_*")))
        if limit:
            frames = frames[:limit]
        for fd in frames:
            work_items.append((seq, os.path.basename(fd), fd, os.path.join(seq_dir, "K.txt")))

    total = len(work_items)
    for idx, (seq, name, fd, k_path) in enumerate(work_items, 1):
        out_txt = os.path.join(out_dir, "ob_in_cam", seq, f"{name}.txt")
        if is_valid_pose_file(out_txt):
            skipped += 1
            rows.append((seq, name, "ok_cached", "0.0"))
            continue

        t0 = time.time()
        try:
            K = np.loadtxt(k_path)
            rgb = imageio.imread(os.path.join(fd, "rgb.png"))[..., :3]
            depth = np.load(os.path.join(fd, "depth.npy")).astype(np.float64)
            mask = imageio.imread(os.path.join(fd, "mask.png")) > 0
            if int(mask.sum()) < 10 or int((depth > 0).sum()) < 10:
                raise RuntimeError(f"empty_obs(mask={int(mask.sum())},depth={int((depth>0).sum())})")

            pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=est_refine_iter)
            atomic_write_pose(out_txt, pose)
            ms = (time.time() - t0) * 1000.0
            rows.append((seq, name, "ok", f"{ms:.1f}"))
            ran += 1
            if ran % 10 == 0 or idx == total:
                dt = time.time() - t_run_start
                avg_s = dt / max(ran, 1)
                eta_s = avg_s * (total - idx)
                hb = dict(
                    done=idx, total=total, skipped=skipped, ran=ran,
                    last=f"{seq}/{name}", avg_s_per_frame=round(avg_s, 2),
                    eta_min=round(eta_s / 60.0, 1),
                    peak_vram_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
                )
                json.dump(hb, open(os.path.join(out_dir, "heartbeat.json"), "w"), indent=2)
                print(f"[hb] {idx}/{total} (skip={skipped}, ran={ran}) {seq}/{name} {ms:.0f}ms ETA={hb['eta_min']}m", flush=True)
        except Exception as e:
            ms = (time.time() - t0) * 1000.0
            rows.append((seq, name, f"fail:{type(e).__name__}:{e}", f"{ms:.1f}"))
            print(f"[infer] {seq}/{name} FAIL {e}", flush=True)

    with open(os.path.join(out_dir, "b2_frames.csv"), "w") as fp:
        fp.write("seq,frame,status,ms\n")
        for r in rows:
            fp.write(",".join(r) + "\n")
    vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    summary = {
        "method": "FoundationPose ref-view-derived mesh, per-frame register (resumable)",
        "mesh_mode": "refviews",
        "mesh_file": mesh_file,
        "n_frames": len(rows),
        "n_ok": sum(1 for r in rows if r[2].startswith("ok")),
        "n_cached": skipped,
        "n_fresh": ran,
        "peak_vram_GiB": round(vram, 2),
        "est_refine_iter": est_refine_iter,
    }
    json.dump(summary, open(os.path.join(out_dir, "b2_run.json"), "w"), indent=2)
    print(f"[infer] 完成：{summary}", flush=True)
    return summary


def smoke_pose_check(out_dir: str) -> None:
    files = sorted(glob.glob(os.path.join(out_dir, "ob_in_cam", "**", "*.txt"), recursive=True))
    if not files:
        raise SystemExit("[gate] 冒烟未产出任何位姿文件")
    dists = []
    for f in files[:5]:
        T = np.loadtxt(f).reshape(4, 4)
        d = float(np.linalg.norm(T[:3, 3]))
        dists.append(d)
        print(f"[gate] {os.path.basename(f)} |t|={d:.3f} m", flush=True)
    if not all(0.20 < d < 1.00 for d in dists):
        raise SystemExit(f"[gate] 位姿平移异常：{dists}")
    print("[gate] 冒烟位姿合理性闸门通过", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--repo", default=os.getcwd())
    ap.add_argument("--seqs", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--est-refine-iter", type=int, default=5)
    ap.add_argument("--smoke-gate", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)

    ob_dir, mesh_file = prepare_work_dir(args.data, args.work)
    if not os.path.exists(mesh_file):
        mesh_file = build_mesh_from_ref_views(ob_dir, mesh_file)
    else:
        print(f"[refmesh] 复用已建网格：{mesh_file}", flush=True)

    if args.seqs == "all":
        seqs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.data, "test_scenes", "seq_*")))
    else:
        seqs = [s for s in args.seqs.split(",") if s]

    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    infer_resumable(args.data, mesh_file, args.out, seqs, args.limit, args.est_refine_iter)
    if args.smoke_gate:
        smoke_pose_check(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
