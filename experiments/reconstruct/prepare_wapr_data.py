"""
prepare_wapr_data.py — 把 v5 的图转成 WAPR 要的四文件格式

WAPR（ECCV 2026）每个场景目录需要：
  rgb.png / depth.npy / camera.json / objects.json + models/*.ply

深度图：沿着 B1 从图像反推的 3D 中心线（C + 长轴 ax），给每个 mask 像素算一个
不同的深度，反映斜杆两端约几厘米的深度差。C 和 ax 都来自图像，不是真值。
真值 gt.json 只用于事后核对趋势，绝不参与深度生成。
CAD 网格不参与生成深度图——它只在 WAPR 推理时用于位姿精化。

用法：
  python prepare_wapr_data.py --seq seq_00          # 先转 100 帧试
  python prepare_wapr_data.py --all                 # 全 600 帧（沿轴深度）
  python prepare_wapr_data.py --all --const         # 全 600 帧（常量深度，消融对照）

除 WAPR 要的文件外，每帧还会写 world.json（相机外参），
因为真值在 Genesis 世界系、WAPR 输出在相机系，评估时必须换算。
"""
import numpy as np
import json, os, glob, shutil, argparse
from PIL import Image
import trimesh

from degrade import silhouette, reconstruct_frame

ROOT = os.path.expanduser("~/projects/PlanLiYe")
DATA = f"{ROOT}/data/v5"
OUT_AXIS = f"{ROOT}/experiments/outputs/wapr_scenes"
OUT_CONST = f"{ROOT}/experiments/outputs/wapr_scenes_const"
MESH_SRC = f"{ROOT}/assets/instrument_needle_driver.obj"


def depth_along_axis(mask, C, A, Z, meta):
    """沿 3D 中心线算逐像素深度；中心线是图像反推的，不是真值。
    对像素 (u,v)，在直线 P(t)=C+t*A 上找投影落在 (u,v) 的点，取它的 Z。
    解不出来或深度超出 [0.2, 1.0] m 时退回质心深度 Z。
    """
    f = meta["f"]
    cx, cy = meta["res"][0] / 2, meta["res"][1] / 2
    camL = np.array(meta["camL_pos"])
    R = np.array(meta["right"]); U = np.array(meta["up"]); F = np.array(meta["forward"])
    d0 = C - camL
    z0 = d0 @ F; x0 = d0 @ R; y0 = d0 @ U
    az = A @ F; ax = A @ R; ay = A @ U

    depth = np.zeros(mask.shape, dtype=np.float32)
    ys, xs = np.nonzero(mask)
    u = xs.astype(float); v = ys.astype(float)
    cu = (u - cx) * az - f * ax
    ru = f * x0 - (u - cx) * z0
    cv = (cy - v) * az - f * ay
    rv = f * y0 - (cy - v) * z0
    denom = cu ** 2 + cv ** 2
    t = np.where(denom > 1e-12, (cu * ru + cv * rv) / np.maximum(denom, 1e-12), 0.0)
    z = z0 + t * az
    ok = (z > 0.2) & (z < 1.0) & np.isfinite(z)
    depth[ys, xs] = np.where(ok, z, Z).astype(np.float32)
    return depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="seq_00")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--const", action="store_true",
                    help="生成常量深度版本（消融对照），输出到 wapr_scenes_const")
    args = ap.parse_args()

    OUT = OUT_CONST if args.const else OUT_AXIS
    os.makedirs(OUT, exist_ok=True)
    model_dir = f"{OUT}/models"
    os.makedirs(model_dir, exist_ok=True)
    ply = f"{model_dir}/instrument.ply"
    if not os.path.exists(ply):
        mesh = trimesh.load(MESH_SRC, force="mesh")
        ext = float(np.max(mesh.extents))
        print(f"网格尺寸: extents={mesh.extents}, 最大边={ext:.4f}")
        if ext > 1.0:  # 看起来是毫米
            mesh.apply_scale(0.001)
            ext *= 0.001
        mesh.export(ply)
        print(f"已导出 {ply}，最大边 {ext:.4f} m")
    else:
        mesh = trimesh.load(ply, force="mesh")
        ext = float(np.max(mesh.extents))

    seqs = sorted(glob.glob(f"{DATA}/seq_*")) if args.all else [f"{DATA}/{args.seq}"]
    count = 0
    for sd in seqs:
        seq = os.path.basename(sd)
        meta = json.load(open(f"{sd}/meta.json"))
        bgL = np.array(Image.open(f"{sd}/bg_left.png").convert("RGB")).astype(np.int16)
        bgR = np.array(Image.open(f"{sd}/bg_right.png").convert("RGB")).astype(np.int16)
        cam = {"fx": meta["f"], "fy": meta["f"],
               "cx": meta["res"][0]/2, "cy": meta["res"][1]/2,
               "depth_scale": 1.0}
        # 相机外参：把 Genesis 世界系和相机系互相换算（真值在物体系/世界系，
        # WAPR 输出在相机系，评估时必须有这组数）。
        world = {"camL_pos": meta["camL_pos"], "right": meta["right"],
                 "up": meta["up"], "forward": meta["forward"],
                 "res": meta["res"]}
        objects = {"mesh_unit": "m", "objects": [{
            "id": 1, "name": "instrument", "file": "../../models/instrument.ply",
            "diameter_mm": ext * 1000.0}]}

        for fp in sorted(glob.glob(f"{sd}/left/frame_*.png")):
            i = int(os.path.basename(fp)[6:10])
            imgL = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
            imgR = np.array(Image.open(f"{sd}/right/frame_{i:04d}.png").convert("RGB")).astype(np.int16)
            C, A, Z, d, m1, m2, reason = reconstruct_frame(imgL, imgR, bgL, bgR, meta)
            if reason != "" or Z is None:
                continue  # 跳过这一帧，371 帧全有效时不会发生
            mask = silhouette(imgL, bgL, meta["thresh"])
            if args.const:
                depth = np.zeros(mask.shape, dtype=np.float32)
                depth[mask] = np.float32(Z)
            else:
                depth = depth_along_axis(mask, C, A, Z, meta)

            scene = f"{OUT}/{seq}/frame_{i:04d}"
            os.makedirs(scene, exist_ok=True)
            Image.fromarray(np.clip(imgL, 0, 255).astype(np.uint8)).save(f"{scene}/rgb.png")
            np.save(f"{scene}/depth.npy", depth)
            with open(f"{scene}/camera.json", "w") as f:
                json.dump(cam, f, indent=2)
            with open(f"{scene}/world.json", "w") as f:
                json.dump(world, f, indent=2)
            with open(f"{scene}/objects.json", "w") as f:
                json.dump(objects, f, indent=2)
            # 真值也放进场景目录，Kaggle 上只需要上传一个文件夹
            shutil.copyfile(f"{sd}/frame_{i:04d}.json", f"{scene}/gt.json")
            count += 1
    print(f"已生成 {count} 个场景目录，位置 {OUT}")


if __name__ == "__main__":
    main()
