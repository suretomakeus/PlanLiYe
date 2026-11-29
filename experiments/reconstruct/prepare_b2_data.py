"""
prepare_b2_data.py — 把 B2（FoundationPose 参考图模式）要的数据整理成官方格式

依据官方源码核实（2026-11-19，不凭记忆）：
  - bundlesdf/run_nerf.py 的 run_one_ob() 读取 ref_view_dir/ob_XXXXXXX/ 下：
      rgb/*.png                参考视图 RGB
      depth_enhanced/*.png     16-bit PNG，单位毫米（源码里 /1e3 换回米）
      mask/*.png               掩码（非零即有效）
      cam_in_ob/*.txt          4x4，相机在物体坐标系里的位姿 = inv(我们的 pose_cv)
      K.txt                    3x3 内参
      select_frames.yml        源码只读不用内容，写个占位即可
    文件名与 rgb 一致（如 0000000.png / 0000000.txt）。
  - run_demo.py 的 YcbineoatReader 每帧要 rgb / depth(米) / mask(bool) / K。

我们的数据来源：
  - 参考视图：data/v5_ref_views/view_00..07（rgb/mask/depth.npz/pose.json，已验证）。
    pose_cv 是"物体→相机"，官方要"相机→物体"，所以取逆。
  - 测试序列：直接复用 W3 已生成的 wapr_scenes（B1 沿轴深度，不是真值深度）。
    depth.npy 只在 mask 像素上非零 → mask 直接由 depth>0 得到，不用重算分割。
    真值 gt.json 只用于事后评估，绝不参与推理输入。

产出：experiments/outputs/b2_data/
  ref_views/ob_0000001/...        （NeRF 建模用）
  test_scenes/seq_00..05/frame_XXXX/{rgb.png,depth.npy,mask.png,world.json,gt.json}
  test_scenes/seq_XX/K.txt

前置：wapr_scenes 已生成（没有就先跑 prepare_wapr_data.py --all）。
用法：python prepare_b2_data.py            # 全部 600 帧 + 8 参考视图
      python prepare_b2_data.py --check   # 只检查产物完整性，不重建
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
from PIL import Image

# 默认 WSL 路径；Windows 侧直接跑时用 PLANLIYE_ROOT 环境变量指到 UNC 路径
ROOT = os.environ.get("PLANLIYE_ROOT") or os.path.expanduser("~/projects/PlanLiYe")
REF_SRC = f"{ROOT}/data/v5_ref_views"
OUT = f"{ROOT}/experiments/outputs/b2_data"
# wapr_scenes 后来移到了 scratch/；两个位置都找，找到哪个用哪个
SCENE_CANDIDATES = [
    f"{ROOT}/experiments/scratch/wapr_scenes",
    f"{ROOT}/experiments/outputs/wapr_scenes",
]
N_VIEWS = 8


def find_scenes():
    for p in SCENE_CANDIDATES:
        if os.path.isdir(os.path.join(p, "seq_00")):
            return p
    raise SystemExit(
        "找不到 wapr_scenes（B1 沿轴深度）。先跑：\n"
        "  cd experiments/reconstruct && python prepare_wapr_data.py --all"
    )


def build_ref_views():
    """v5_ref_views → 官方 ob_0000001 格式。返回写出的视图数。"""
    ob = f"{OUT}/ref_views/ob_0000001"
    for sub in ("rgb", "depth_enhanced", "mask", "cam_in_ob"):
        os.makedirs(f"{ob}/{sub}", exist_ok=True)
    for i in range(N_VIEWS):
        src = f"{REF_SRC}/view_{i:02d}"
        pose = json.load(open(f"{src}/pose.json"))
        shutil.copyfile(f"{src}/rgb.png", f"{ob}/rgb/{i:07d}.png")
        shutil.copyfile(f"{src}/mask.png", f"{ob}/mask/{i:07d}.png")
        # 深度：米 → 16-bit 毫米 PNG（官方 depth_enhanced 约定）
        depth_m = np.load(f"{src}/depth.npz")["depth"].astype(np.float64)
        depth_mm = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)
        Image.fromarray(depth_mm).save(f"{ob}/depth_enhanced/{i:07d}.png")
        # pose_cv 是物体→相机；官方 cam_in_ob 是相机→物体 → 取逆
        cam_in_ob = np.linalg.inv(np.array(pose["pose_cv"], dtype=np.float64))
        np.savetxt(f"{ob}/cam_in_ob/{i:07d}.txt", cam_in_ob, fmt="%.10e")
        if i == 0:
            f, cx, cy = pose["f"], pose["cx"], pose["cy"]
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
            np.savetxt(f"{ob}/K.txt", K, fmt="%.10e")
    with open(f"{ob}/select_frames.yml", "w") as fp:
        fp.write("# 官方 run_one_ob 只读不用内容，占位\nframes: []\n")
    return N_VIEWS


def build_test_scenes():
    """wapr_scenes → test_scenes（纯复制 + mask 派生 + K.txt）。返回帧数。"""
    scenes = find_scenes()
    count = 0
    for sd in sorted(glob.glob(f"{scenes}/seq_*")):
        seq = os.path.basename(sd)
        first = json.load(open(f"{sd}/frame_0000/camera.json"))
        K = np.array([[first["fx"], 0, first["cx"]],
                      [0, first["fy"], first["cy"]], [0, 0, 1.0]])
        os.makedirs(f"{OUT}/test_scenes/{seq}", exist_ok=True)
        np.savetxt(f"{OUT}/test_scenes/{seq}/K.txt", K, fmt="%.10e")
        for frame_dir in sorted(glob.glob(f"{sd}/frame_*")):
            name = os.path.basename(frame_dir)
            dst = f"{OUT}/test_scenes/{seq}/{name}"
            os.makedirs(dst, exist_ok=True)
            for fn in ("rgb.png", "depth.npy", "world.json", "gt.json"):
                shutil.copyfile(f"{frame_dir}/{fn}", f"{dst}/{fn}")
            depth = np.load(f"{frame_dir}/depth.npy")
            mask = (depth > 0).astype(np.uint8) * 255
            Image.fromarray(mask).save(f"{dst}/mask.png")
            count += 1
    return count


def check():
    ob = f"{OUT}/ref_views/ob_0000001"
    n_rgb = len(glob.glob(f"{ob}/rgb/*.png"))
    n_depth = len(glob.glob(f"{ob}/depth_enhanced/*.png"))
    n_pose = len(glob.glob(f"{ob}/cam_in_ob/*.txt"))
    frames = glob.glob(f"{OUT}/test_scenes/seq_*/frame_*")
    bad = [d for d in frames if not all(
        os.path.exists(f"{d}/{fn}")
        for fn in ("rgb.png", "depth.npy", "mask.png", "world.json", "gt.json"))]
    print(f"[check] 参考视图 rgb/depth/pose = {n_rgb}/{n_depth}/{n_pose}（应各 {N_VIEWS}）")
    print(f"[check] 测试帧 = {len(frames)}（应 600），缺文件帧 = {len(bad)}")
    for d in bad[:5]:
        print(f"  缺文件：{d}")
    # 抽一帧核对数值范围
    if frames:
        d = sorted(frames)[0]
        depth = np.load(f"{d}/depth.npy")
        print(f"[check] 抽样 {d}：深度 {depth[depth>0].min():.3f}–{depth.max():.3f} m，"
              f"mask 像素 {(depth>0).sum()}")
    ok = (n_rgb == N_VIEWS and n_depth == N_VIEWS and n_pose == N_VIEWS
          and len(frames) == 600 and not bad)
    print("[check] " + ("通过" if ok else "不通过，看上面"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查产物")
    args = ap.parse_args()
    if args.check:
        raise SystemExit(0 if check() else 1)
    nv = build_ref_views()
    print(f"[ref_views] 转换 {nv} 张参考视图 → {OUT}/ref_views/ob_0000001")
    nf = build_test_scenes()
    print(f"[test_scenes] 整理 {nf} 帧 → {OUT}/test_scenes")
    check()


if __name__ == "__main__":
    main()
