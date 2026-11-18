"""
run_wapr_kaggle.py — W3: 在 Kaggle 免费 T4 上跑 WAPR，作为 B2 对照

输入：prepare_wapr_data.py 生成的 wapr_scenes/ 目录（每个 frame_XXXX 一帧，
含 rgb.png / depth.npy / camera.json / objects.json / gt.json）。
我们直接喂分割好的 mask（depth>0 的像素），不走自动检测——细杆只有 200 多像素，
自动检测容易漏。这样只需要 WAPR 的位姿模型，不需要目标检测器。

Kaggle 上的准备（只需一次）：
    !pip install -q wapr
    !python -m wapr.bootstrap --feature core dinov2
    # 若报缺组件，再补：det2d sam2
    # 把本地的 wapr_scenes 传成 Kaggle Dataset，挂到 /kaggle/input

运行：
    python run_wapr_kaggle.py --scenes /kaggle/input/wapr-scenes/wapr_scenes
    python run_wapr_kaggle.py --scenes experiments/outputs/wapr_scenes --limit 5   # 本地冒烟测试

注意：本脚本需要 CUDA 显卡。本地 MX450（2GB）跑不动，正常结果是报显存不足。
输出：experiments/outputs/w3_wapr_frames.csv / w3_wapr_summary.json
"""
import argparse
import json
import os
import glob
import time
import numpy as np


def quat_axis(q):
    """Genesis 四元数 (w,x,y,z) → 器械局部 +z 的世界朝向"""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    w, qv = q[0], q[1:]
    v = np.array([0.0, 0.0, 1.0])
    return v + 2 * w * np.cross(qv, v) + 2 * np.cross(qv, np.cross(qv, v))


def ang_err(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="/kaggle/input/wapr-scenes/wapr_scenes")
    ap.add_argument("--out", default=os.path.expanduser("~/projects/PlanLiYe/experiments/outputs"))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧，冒烟测试用")
    args = ap.parse_args()

    try:
        import cv2
        import trimesh
        import torch
        from wapr import WAPREstimator, recipe
    except ImportError as e:
        raise SystemExit(f"缺少依赖：{e}。请在 Kaggle 上先执行 pip install wapr 和 wapr.bootstrap")

    device = "cuda:0"
    if not torch.cuda.is_available():
        raise SystemExit("没有可用的 CUDA 显卡——WAPR 跑不了，请到 Kaggle 免费 T4 上运行")

    scene_dirs = []
    for sd in sorted(glob.glob(f"{args.scenes}/seq_*/frame_*")):
        scene_dirs.append(sd)
    if args.limit:
        scene_dirs = scene_dirs[:args.limit]
    if not scene_dirs:
        raise SystemExit(f"在 {args.scenes} 下没找到场景目录")

    # 网格只读一次，模板库只建一次（后面 600 帧共用）
    first = scene_dirs[0]
    obj = json.load(open(f"{first}/objects.json"))
    rel = obj["objects"][0]["file"]
    ply_path = os.path.normpath(os.path.join(first, rel))
    mesh = trimesh.load(ply_path, force="mesh", process=False)
    diameter_m = obj["objects"][0]["diameter_mm"] / 1000.0
    mesh.metadata["name"] = "instrument"

    recipe.visualize = False
    est = WAPREstimator(device=device)
    pose_mesh = est.prepare_meshes([mesh])[0]
    print(f"WAPR 就绪：{len(scene_dirs)} 帧，网格 {ply_path}，直径 {diameter_m:.4f} m", flush=True)

    rows = []
    t0 = time.perf_counter()
    for k, sd in enumerate(scene_dirs):
        rgb = cv2.cvtColor(cv2.imread(f"{sd}/rgb.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        depth = np.load(f"{sd}/depth.npy").astype(np.float32)
        mask = (depth > 0).astype(np.uint8) * 255
        cam = json.load(open(f"{sd}/camera.json"))
        K = np.array([[cam["fx"], 0, cam["cx"]],
                      [0, cam["fy"], cam["cy"]],
                      [0, 0, 1]], dtype=np.float32)

        out = est.estimate_one_category_one_instance(
            rgb, depth, K, pose_mesh, diameter_m,
            bbox_xywh=None, mask=mask)
        pose = np.asarray(out["pose_4x4"], float)
        R, t = pose[:3, :3], pose[:3, 3]
        axis = R @ np.array([0.0, 0.0, 1.0])
        axis = axis / np.linalg.norm(axis)

        gt = json.load(open(f"{sd}/gt.json"))["instr1"]
        TC = np.array(gt["pos"]); TD = quat_axis(gt["quat"])
        pe = float(np.linalg.norm(t - TC) * 100)
        ae = ang_err(axis, TD)
        rows.append(dict(seq=os.path.basename(os.path.dirname(sd)),
                         frame=int(os.path.basename(sd)[6:10]),
                         pos_cm=pe, axis_deg=ae,
                         score_6d=float(out["score_6d"])))
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(scene_dirs)} 帧，位置中位 {np.median([r['pos_cm'] for r in rows]):.2f} cm", flush=True)

    import pandas as pd
    os.makedirs(args.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{args.out}/w3_wapr_frames.csv", index=False)
    summary = dict(n=len(df),
                   pos_med=float(df.pos_cm.median()), pos_p95=float(df.pos_cm.quantile(.95)),
                   axis_med=float(df.axis_deg.median()), axis_p95=float(df.axis_deg.quantile(.95)),
                   success=float(((df.pos_cm <= 2) & (df.axis_deg <= 5)).mean() * 100),
                   sec_per_frame=(time.perf_counter() - t0) / len(df))
    json.dump(summary, open(f"{args.out}/w3_wapr_summary.json", "w"), indent=2, ensure_ascii=False)
    print("\n== W3 B2 对照：WAPR ==")
    for k, v in summary.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
