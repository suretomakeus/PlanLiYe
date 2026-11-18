"""
prepare_wapr_data.py — 把 v5 的图转成 WAPR 要的四文件格式

WAPR（ECCV 2026）每个场景目录需要：
  rgb.png / depth.npy / camera.json / objects.json + models/*.ply

我们的深度图是简化的：把质心视差算出的深度 Z 填到器械 mask 上，背景填 0。
这是因为我们原来的方法只算一个标量深度；WAPR 拿它当初始深度，再用 CAD 网格精化。
这个简化要在报告里写明。

用法：
  python prepare_wapr_data.py --seq seq_00     # 先转 100 帧试
  python prepare_wapr_data.py --all            # 全 600 帧
"""
import numpy as np
import json, os, glob, shutil, argparse
from PIL import Image
import trimesh

from degrade import silhouette, reconstruct_frame

ROOT = os.path.expanduser("~/projects/PlanLiYe")
DATA = f"{ROOT}/data/v5"
OUT = f"{ROOT}/experiments/outputs/wapr_scenes"
MESH_SRC = f"{ROOT}/assets/instrument_needle_driver.obj"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="seq_00")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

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
            depth = np.zeros(mask.shape, dtype=np.float32)
            depth[mask] = np.float32(Z)

            scene = f"{OUT}/{seq}/frame_{i:04d}"
            os.makedirs(scene, exist_ok=True)
            Image.fromarray(np.clip(imgL, 0, 255).astype(np.uint8)).save(f"{scene}/rgb.png")
            np.save(f"{scene}/depth.npy", depth)
            with open(f"{scene}/camera.json", "w") as f:
                json.dump(cam, f, indent=2)
            with open(f"{scene}/objects.json", "w") as f:
                json.dump(objects, f, indent=2)
            # 真值也放进场景目录，Kaggle 上只需要上传一个文件夹
            shutil.copyfile(f"{sd}/frame_{i:04d}.json", f"{scene}/gt.json")
            count += 1
    print(f"已生成 {count} 个场景目录，位置 {OUT}")


if __name__ == "__main__":
    main()
