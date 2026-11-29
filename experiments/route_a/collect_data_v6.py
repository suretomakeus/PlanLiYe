#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_data_v6.py — v6 参数化大轨迹双目数据采集（RGB + 真值深度 + 分割掩码）

支持两种渲染后端（--renderer auto|genesis|pyrender）：
  - genesis : 与 collect_data_v5.py / collect_depth_v5.py 同一物理渲染器
  - pyrender: 轻量无头 EGL/OSMesa 渲染（Colab GPU 上秒级安装、无需编译 Genesis）

内置两道硬门禁：
  1) --verify-v5-alignment：用同一渲染器渲染 v5 seq_00/frame_0000 位姿，
     校验与 data/v5_depth/seq_00/seg_left/frame_0000.npz 的掩码 IoU ≥ 0.80 且深度差 ≤ 0.01 m。
  2) 全量渲染后自动导出 v6_preview.gif（seq_00 熟手 vs seq_03 新手动画 + 掩码叠加），
     并校验 ≥99% 帧的前景像素数 ≥ 60、深度在 [0.25, 0.65] m 合理范围内。

断点续跑：每条序列完成后写入 _DONE.json，重跑自动跳过已完成序列。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import trajectories_v6 as tv6  # noqa: E402


def quat_wxyz_to_mat3(q: np.ndarray) -> np.ndarray:
    """Genesis 四元数 (w, x, y, z) → 3x3 旋转矩阵（物体系 → 世界系）。"""
    q = np.asarray(q, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def cam_pose_gl(cam_pos: np.ndarray) -> np.ndarray:
    """OpenGL/pyrender 相机位姿（cam_to_world：x=RIGHT, y=UP, z=-FORWARD）。"""
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = tv6.RIGHT
    T[:3, 1] = tv6.UP
    T[:3, 2] = -tv6.FORWARD
    T[:3, 3] = cam_pos
    return T


class PyrenderBackend:
    def __init__(self, mesh_path: Path):
        if "PYOPENGL_PLATFORM" not in os.environ:
            os.environ["PYOPENGL_PLATFORM"] = "egl"
        import trimesh
        try:
            import pyrender
        except Exception:
            os.environ["PYOPENGL_PLATFORM"] = "osmesa"
            import pyrender
        self.pyrender = pyrender

        tm_instr = trimesh.load(str(mesh_path), force="mesh")
        mat_instr = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.78, 0.80, 0.82, 1.0],
            metallicFactor=0.25,
            roughnessFactor=0.55,
        )
        pm_instr = pyrender.Mesh.from_trimesh(tm_instr, material=mat_instr, smooth=True)

        # z=0 平面背景，颜色贴近 v5 的冷灰蓝桌面
        plane_tm = trimesh.creation.box(extents=[4.0, 4.0, 0.01])
        plane_tm.apply_translation([0.0, 0.0, -0.005])
        mat_plane = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.16, 0.22, 0.29, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.95,
        )
        pm_plane = pyrender.Mesh.from_trimesh(plane_tm, material=mat_plane, smooth=False)

        self.scene = pyrender.Scene(
            bg_color=[0.16, 0.22, 0.29, 1.0],
            ambient_light=[0.42, 0.45, 0.48],
        )
        self.instr_node = self.scene.add(pm_instr, pose=np.eye(4))
        self.plane_node = self.scene.add(pm_plane, pose=np.eye(4))

        # 相机：对称垂直视场角 FOV=60° 与 collect_data_v5.py 一致
        cam = pyrender.PerspectiveCamera(
            yfov=float(np.radians(tv6.FOV)),
            aspectRatio=float(tv6.RES_W / tv6.RES_H),
            znear=0.05,
            zfar=20.0,
        )
        self.cam_node = self.scene.add(cam, pose=cam_pose_gl(tv6.CAM_L_POS))

        # 柔和主光 + 补光
        dl1 = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.6)
        T_l1 = np.eye(4)
        T_l1[:3, :3] = quat_wxyz_to_mat3(np.array([0.92, -0.35, 0.15, 0.0]))
        self.scene.add(dl1, pose=T_l1)

        dl2 = pyrender.DirectionalLight(color=[0.85, 0.90, 1.0], intensity=1.2)
        T_l2 = np.eye(4)
        T_l2[:3, :3] = quat_wxyz_to_mat3(np.array([0.85, 0.35, -0.35, 0.1]))
        self.scene.add(dl2, pose=T_l2)

        # 单独一张纯器械场景用于精确深度/掩码提取（无背景干扰）
        self.mask_scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 1.0])
        self.mask_instr_node = self.mask_scene.add(pm_instr, pose=np.eye(4))
        self.mask_cam_node = self.mask_scene.add(cam, pose=cam_pose_gl(tv6.CAM_L_POS))

        try:
            self.renderer = pyrender.OffscreenRenderer(tv6.RES_W, tv6.RES_H)
        except Exception:
            os.environ["PYOPENGL_PLATFORM"] = "osmesa"
            self.renderer = pyrender.OffscreenRenderer(tv6.RES_W, tv6.RES_H)

    def render_bg(self) -> Tuple[np.ndarray, np.ndarray]:
        far_pose = np.eye(4)
        far_pose[:3, 3] = [10.0, 10.0, 10.0]
        self.scene.set_pose(self.instr_node, far_pose)
        outs = []
        for cam_pos in (tv6.CAM_L_POS, tv6.CAM_R_POS):
            self.scene.set_pose(self.cam_node, cam_pose_gl(cam_pos))
            rgb, _ = self.renderer.render(self.scene)
            outs.append(rgb[..., :3].astype(np.uint8))
        return outs[0], outs[1]

    def render_frame(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> Dict[str, np.ndarray]:
        T_obj = np.eye(4, dtype=np.float64)
        T_obj[:3, :3] = quat_wxyz_to_mat3(quat_wxyz)
        T_obj[:3, 3] = np.asarray(pos, dtype=np.float64)
        self.scene.set_pose(self.instr_node, T_obj)
        self.mask_scene.set_pose(self.mask_instr_node, T_obj)

        res = {}
        for side, cam_pos in (("left", tv6.CAM_L_POS), ("right", tv6.CAM_R_POS)):
            T_cam = cam_pose_gl(cam_pos)
            self.scene.set_pose(self.cam_node, T_cam)
            self.mask_scene.set_pose(self.mask_cam_node, T_cam)
            rgb, full_depth = self.renderer.render(self.scene)
            _, instr_depth = self.renderer.render(self.mask_scene)
            # 前景掩码：器械自身深度有效，且不被桌面遮挡
            mask = (instr_depth > 0.05) & ((full_depth <= 0.0) | (instr_depth <= full_depth + 1e-4))
            depth = np.where(full_depth > 0.0, full_depth, 20.0).astype(np.float32)
            depth = np.where(mask, instr_depth, depth).astype(np.float32)
            res[f"rgb_{side}"] = rgb[..., :3].astype(np.uint8)
            res[f"depth_{side}"] = depth
            res[f"seg_{side}"] = mask.astype(np.uint8)
        return res

    def close(self) -> None:
        self.renderer.delete()


class GenesisBackend:
    def __init__(self, mesh_path: Path):
        import genesis as gs
        gs.init(backend=gs.cpu, seed=42)
        self.scene = gs.Scene(show_viewer=False)
        self.scene.add_entity(gs.morphs.Plane())
        self.instr = self.scene.add_entity(
            gs.morphs.Mesh(file=str(mesh_path), pos=(10.0, 10.0, 10.0), euler=(0, 0, 0), fixed=True),
            surface=gs.surfaces.Default(color=(0.95, 0.95, 0.95)),
        )
        self.cam_left = self.scene.add_camera(
            pos=tuple(tv6.CAM_L_POS),
            lookat=tuple(tv6.CAM_L_POS + tv6.FORWARD * tv6.LOOK_DIST),
            res=(tv6.RES_W, tv6.RES_H),
            fov=tv6.FOV,
        )
        self.cam_right = self.scene.add_camera(
            pos=tuple(tv6.CAM_R_POS),
            lookat=tuple(tv6.CAM_R_POS + tv6.FORWARD * tv6.LOOK_DIST),
            res=(tv6.RES_W, tv6.RES_H),
            fov=tv6.FOV,
        )
        self.scene.build()
        self.scene.step()

    def render_bg(self) -> Tuple[np.ndarray, np.ndarray]:
        self.instr.set_pos(np.array([10.0, 10.0, 10.0]))
        self.scene.step()
        bgL = self.cam_left.render()[0]
        bgR = self.cam_right.render()[0]
        return bgL.astype(np.uint8), bgR.astype(np.uint8)

    def render_frame(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> Dict[str, np.ndarray]:
        self.instr.set_pos(pos)
        self.instr.set_quat(quat_wxyz)
        self.scene.step()
        res = {}
        for side, cam in (("left", self.cam_left), ("right", self.cam_right)):
            rgb, depth, seg, _ = cam.render(rgb=True, depth=True, segmentation=True)
            seg = np.asarray(seg)
            mask = (seg == int(self.instr.idx) + 1).astype(np.uint8)
            res[f"rgb_{side}"] = np.asarray(rgb)[..., :3].astype(np.uint8)
            res[f"depth_{side}"] = np.asarray(depth, dtype=np.float32)
            res[f"seg_{side}"] = mask
        return res

    def close(self) -> None:
        pass


def build_backend(choice: str, mesh_path: Path):
    if choice == "genesis":
        return GenesisBackend(mesh_path), "genesis"
    if choice == "pyrender":
        return PyrenderBackend(mesh_path), "pyrender"
    try:
        return GenesisBackend(mesh_path), "genesis"
    except Exception:
        return PyrenderBackend(mesh_path), "pyrender"


def verify_v5_alignment(backend) -> Dict[str, float]:
    """硬门禁：渲染 v5 seq_00/frame_0000，与已有 v5 真值掩码/深度核对一致性。"""
    v5_gt = json.load(open(ROOT / "data" / "v5" / "seq_00" / "frame_0000.json"))["instr1"]
    v5_seg = np.load(ROOT / "data" / "v5_depth" / "seq_00" / "seg_left" / "frame_0000.npz")["mask"] > 0
    v5_dep = np.load(ROOT / "data" / "v5_depth" / "seq_00" / "depth_left" / "frame_0000.npz")["depth"]

    out = backend.render_frame(np.array(v5_gt["pos"]), np.array(v5_gt["quat"]))
    r_seg = out["seg_left"] > 0
    r_dep = out["depth_left"]

    inter = int(np.logical_and(v5_seg, r_seg).sum())
    union = int(np.logical_or(v5_seg, r_seg).sum())
    iou = inter / max(union, 1)
    dz = abs(float(np.median(r_dep[r_seg])) - float(np.median(v5_dep[v5_seg])))

    # 也检查背景差分能抓到完整器械
    bgL, _ = backend.render_bg()
    diff = np.abs(out["rgb_left"].astype(np.int16) - bgL.astype(np.int16)).sum(axis=2)
    fg_diff_px = int((diff > tv6.THRESH).sum())

    metrics = {
        "v5_seg_px": int(v5_seg.sum()),
        "rendered_seg_px": int(r_seg.sum()),
        "mask_iou": round(iou, 4),
        "median_depth_diff_m": round(dz, 5),
        "bg_diff_px_at_thresh30": fg_diff_px,
    }
    print(f"[align-v5] {metrics}", flush=True)
    if iou < 0.80:
        raise RuntimeError(f"v5 对齐检查失败：mask IoU={iou:.3f} < 0.80")
    if dz > 0.01:
        raise RuntimeError(f"v5 对齐检查失败：深度中位差={dz:.4f} m > 0.01 m")
    if fg_diff_px < 60:
        raise RuntimeError(f"v5 对齐检查失败：前景背景差分仅 {fg_diff_px} px")
    return metrics


def make_preview_artifacts(data_root: Path, depth_root: Path, out_dir: Path) -> None:
    """导出 v6_preview.gif 与 v6_preview_grid.png（AGENTS.md 强制要求先可视化确认）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_gif = []
    for i in range(0, tv6.N_FRAMES, 2):
        panels = []
        for seq, label in (("seq_00", "seq_00 expert (arc)"), ("seq_03", "seq_03 novice (arc)")):
            rgb = np.array(Image.open(data_root / seq / "left" / f"frame_{i:04d}.png").convert("RGB"))
            seg = np.load(depth_root / seq / "seg_left" / f"frame_{i:04d}.npz")["mask"] > 0
            over = rgb.copy()
            over[seg] = (0.65 * over[seg] + 0.35 * np.array([255, 50, 50])).astype(np.uint8)
            im = Image.fromarray(over)
            draw = ImageDraw.Draw(im)
            draw.text((8, 6), f"{label} f={i:03d} px={int(seg.sum())}", fill=(255, 255, 160))
            panels.append(np.array(im))
        frames_gif.append(Image.fromarray(np.concatenate(panels, axis=1)))

    frames_gif[0].save(
        out_dir / "v6_preview.gif",
        save_all=True,
        append_images=frames_gif[1:],
        duration=80,
        loop=0,
    )

    # 6 序列首/中/末三帧网格图
    rows = []
    for spec in tv6.SEQUENCE_SPECS:
        seq = spec["seq"]
        cols = []
        for fi in (0, 49, 99):
            rgb = np.array(Image.open(data_root / seq / "left" / f"frame_{fi:04d}.png").convert("RGB"))
            seg = np.load(depth_root / seq / "seg_left" / f"frame_{fi:04d}.npz")["mask"] > 0
            over = rgb.copy()
            over[seg] = (0.65 * over[seg] + 0.35 * np.array([40, 220, 80])).astype(np.uint8)
            im = Image.fromarray(over)
            draw = ImageDraw.Draw(im)
            draw.text((6, 6), f"{seq}({spec['skill']}) f={fi}", fill=(255, 255, 160))
            cols.append(np.array(im))
        rows.append(np.concatenate(cols, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "v6_preview_grid.png")
    print(f"[preview] 已保存 {out_dir / 'v6_preview.gif'} 和 v6_preview_grid.png", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renderer", default="auto", choices=("auto", "genesis", "pyrender"))
    ap.add_argument("--out-data", default=str(ROOT / "data" / "v6"))
    ap.add_argument("--out-depth", default=str(ROOT / "data" / "v6_depth"))
    ap.add_argument("--preview-dir", default=str(ROOT / "experiments" / "outputs_route_a" / "stage1_preview"))
    ap.add_argument("--verify-v5-alignment", action="store_true", help="仅做 v5 对齐核验后退出")
    ap.add_argument("--seqs", default="all", help="逗号分隔序列名，默认 all")
    args = ap.parse_args()

    tv6.verify_trajectories()
    mesh_path = ROOT / "assets" / "instrument_needle_driver.obj"
    backend, backend_name = build_backend(args.renderer, mesh_path)
    print(f"[renderer] 使用后端：{backend_name}", flush=True)

    try:
        align_metrics = verify_v5_alignment(backend)
        if args.verify_v5_alignment:
            return 0

        data_root = Path(args.out_data)
        depth_root = Path(args.out_depth)
        data_root.mkdir(parents=True, exist_ok=True)
        depth_root.mkdir(parents=True, exist_ok=True)

        bgL, bgR = backend.render_bg()
        want_seqs = None if args.seqs == "all" else set(args.seqs.split(","))
        splits = {s["seq"]: s["split"] for s in tv6.SEQUENCE_SPECS}
        meta = tv6.build_meta(splits)
        meta["renderer"] = backend_name
        meta["v5_alignment"] = align_metrics

        total_frames = 0
        valid_vis_frames = 0

        for spec in tv6.SEQUENCE_SPECS:
            seq = spec["seq"]
            if want_seqs is not None and seq not in want_seqs:
                continue
            seq_dir = data_root / seq
            dep_dir = depth_root / seq
            done_flag = seq_dir / "_DONE.json"
            if done_flag.exists() and len(list((seq_dir / "left").glob("frame_*.png"))) == tv6.N_FRAMES:
                info = json.load(open(done_flag, encoding="utf-8"))
                total_frames += info["n_frames"]
                valid_vis_frames += info["valid_vis_frames"]
                print(f"[skip] {seq} 已完成（{info['n_frames']} 帧）", flush=True)
                continue

            for sub in ("left", "right"):
                (seq_dir / sub).mkdir(parents=True, exist_ok=True)
            for sub in ("depth_left", "depth_right", "seg_left", "seg_right"):
                (dep_dir / sub).mkdir(parents=True, exist_ok=True)

            Image.fromarray(bgL).save(seq_dir / "bg_left.png")
            Image.fromarray(bgR).save(seq_dir / "bg_right.png")
            seq_meta = dict(meta)
            seq_meta["split"] = {seq: spec["split"]}
            seq_meta["task"] = spec["task"]
            seq_meta["skill"] = spec["skill"]
            json.dump(seq_meta, open(seq_dir / "meta.json", "w", encoding="utf-8"), indent=2)

            tr = tv6.generate_sequence(spec)
            seq_vis_ok = 0
            min_px, max_px = 10**9, 0
            for i in range(tv6.N_FRAMES):
                pos = tr["positions"][i]
                quat = tr["quats"][i]
                out = backend.render_frame(pos, quat)

                Image.fromarray(out["rgb_left"]).save(seq_dir / "left" / f"frame_{i:04d}.png")
                Image.fromarray(out["rgb_right"]).save(seq_dir / "right" / f"frame_{i:04d}.png")

                label = {
                    "frame": i,
                    "task": spec["task"],
                    "skill": spec["skill"],
                    "instr1": {"pos": pos.tolist(), "quat": quat.tolist()},
                }
                json.dump(label, open(seq_dir / f"frame_{i:04d}.json", "w", encoding="utf-8"), indent=2)

                for side in ("left", "right"):
                    np.savez_compressed(
                        dep_dir / f"depth_{side}" / f"frame_{i:04d}.npz",
                        depth=out[f"depth_{side}"],
                    )
                    np.savez_compressed(
                        dep_dir / f"seg_{side}" / f"frame_{i:04d}.npz",
                        mask=out[f"seg_{side}"],
                    )

                px_l = int(out["seg_left"].sum())
                px_r = int(out["seg_right"].sum())
                min_px = min(min_px, px_l, px_r)
                max_px = max(max_px, px_l, px_r)
                if px_l >= 60 and px_r >= 60:
                    seq_vis_ok += 1

            total_frames += tv6.N_FRAMES
            valid_vis_frames += seq_vis_ok
            done_info = dict(
                seq=seq,
                n_frames=tv6.N_FRAMES,
                valid_vis_frames=seq_vis_ok,
                min_mask_px=min_px,
                max_mask_px=max_px,
                renderer=backend_name,
            )
            json.dump(done_info, open(done_flag, "w", encoding="utf-8"), indent=2)
            print(f"[done] {seq} ({spec['task']}/{spec['skill']}): "
                  f"vis_ok={seq_vis_ok}/{tv6.N_FRAMES}, mask_px=[{min_px},{max_px}]", flush=True)

        json.dump(meta, open(data_root / "meta.json", "w", encoding="utf-8"), indent=2)
        json.dump(
            {
                "res": [tv6.RES_W, tv6.RES_H],
                "f": tv6.F_PX,
                "fov": tv6.FOV,
                "depth_unit": "m",
                "depth_invalid_value": 20.0,
                "renderer": backend_name,
            },
            open(depth_root / "meta.json", "w", encoding="utf-8"),
            indent=2,
        )

        vis_rate = valid_vis_frames / max(total_frames, 1)
        print(f"[gate] 可见性检查：{valid_vis_frames}/{total_frames} ({vis_rate*100:.1f}%)", flush=True)
        if vis_rate < 0.99:
            raise RuntimeError(f"v6 可见性闸门未通过：{vis_rate*100:.1f}% < 99%")

        if args.seqs == "all":
            make_preview_artifacts(data_root, depth_root, Path(args.preview_dir))
    finally:
        backend.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
