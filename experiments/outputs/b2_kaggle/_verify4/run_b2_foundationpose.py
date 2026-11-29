"""
run_b2_foundationpose.py — B2 主实验：FoundationPose 少样本参考视图模式（部署无 CAD）

在 Kaggle 上、FoundationPose 仓库目录里运行（由 kaggle_kernel/run_b2.py 调起）。

两条建模路径（由内核预检自动选，--mesh-mode 可强制）：
  - official：官方 model-free 路径，8 参考视图 → BundleSDF NeRF → model.obj。
    需要 kaolin + bundlesdf/mycuda（Kaggle 镜像 py3.13/torch2.11 大概率装不上）。
  - refviews：环境兜底，直接从 8 张参考视图的 RGB-D + 相机位姿反投影融合出网格
    （点云 → Poisson，失败则 PCA 拟合圆柱）。**网格只来自参考视图，不使用给定 CAD**，
    部署口径与提案一致。这是对官方 NeRF 的工程替代，报告里必须如实声明。

无论哪条路径，参考视图都先复制到可写目录（/kaggle/working/b2_work）：
/kaggle/input 是只读的，官方 run_one_ob 会在参考视图目录下写 nerf/ 和 model/。

推理：600 帧 × register()（每帧独立估计，与 B1 口径一致，不用跟踪），
输出 ob_in_cam（4x4，物体→相机，OpenCV 约定）。只输出原始位姿 + 耗时，
世界系换算与误差评估回本地做（复用 run_wapr_kaggle.py 的 direct_ydown 约定）。

用法：
  python run_b2_foundationpose.py --data /path/to/b2_data --out /kaggle/working \
      --work /kaggle/working/b2_work --mesh-mode official|refviews \
      [--seqs seq_00] [--limit 3] [--skip-nerf] [--track]
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np


def prepare_work_dir(data_dir, work_dir):
    """把参考视图复制到可写目录。返回 (ob_dir, mesh_file)。"""
    src = os.path.join(data_dir, "ref_views", "ob_0000001")
    dst = os.path.join(work_dir, "ref_views", "ob_0000001")
    # dirs_exist_ok：冒烟已经把 model.obj 建在 dst/model/ 下，全量重跑时不能删掉它
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"[work] 参考视图复制到可写目录：{dst}", flush=True)
    return dst, os.path.join(dst, "model", "model.obj")


def train_nerf(ob_dir, mesh_out, repo_dir):
    """官方 model-free：NeRF 建模 → model.obj。"""
    if os.path.exists(mesh_out):
        print(f"[nerf] 已存在，跳过：{mesh_out}", flush=True)
        return mesh_out
    bsdf = os.path.join(repo_dir, "bundlesdf")
    sys.path.insert(0, bsdf)
    sys.path.insert(0, repo_dir)
    os.chdir(bsdf)
    import yaml  # noqa: E402
    from run_nerf import run_one_ob  # noqa: E402  官方函数，原样调用

    with open(os.path.join(bsdf, "config_ycbv.yml")) as ff:
        cfg = yaml.safe_load(ff)
    print(f"[nerf] 开始训练（8 视图，BundleSDF）。ob_dir={ob_dir}", flush=True)
    t0 = time.time()
    mesh = run_one_ob(base_dir=ob_dir, cfg=cfg)
    os.makedirs(os.path.dirname(mesh_out), exist_ok=True)
    mesh.export(mesh_out)
    print(f"[nerf] 完成，耗时 {time.time()-t0:.0f}s → {mesh_out}", flush=True)
    return mesh_out


def build_mesh_from_ref_views(ob_dir, mesh_out):
    """兜底：8 参考视图 RGB-D 反投影融合 → 网格（不使用给定 CAD）。"""
    import imageio.v2 as imageio  # noqa: E402
    import open3d as o3d  # noqa: E402
    import trimesh  # noqa: E402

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
        # v3 bug：mask 边缘/背景像素的深度会跳到 0.9–1.0 m（器械实际约 0.45 m），
        # 不剔除会把点云沿视线拉出 0.8 m 假尾巴，最终重建出 0.59 m 的假圆柱。
        # 器械轴向长度约 0.129 m，按该视图深度中位数 ±0.10 m 截断即可。
        zmed = float(np.median(zz))
        keep = np.abs(zz - zmed) < 0.10
        vs, us, zz = vs[keep], us[keep], zz[keep]
        if len(us) == 0:
            continue
        x = (us - K[0, 2]) * zz / K[0, 0]
        y = (vs - K[1, 2]) * zz / K[1, 1]
        pc = np.stack([x, y, zz], axis=1)              # 相机系
        po = pc @ cam_in_ob[:3, :3].T + cam_in_ob[:3, 3]        # 物体系（网格局部坐标）
        pts.append(po)
        cols.append(rgb[vs, us] / 255.0)
    points = np.concatenate(pts, axis=0)
    colors = np.concatenate(cols, axis=0)
    print(f"[refmesh] 反投影得到 {len(points)} 个点，"
          f"跨度 {np.ptp(points, axis=0).round(4)} m", flush=True)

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
            # trimesh 的 vertex_normals 是自动计算的属性，没有 compute_vertex_normals()
            # 方法（v3 曾在此抛 AttributeError，误触发 PCA 圆柱兜底）。
            _ = tm.vertex_normals
            mesh = tm
            print(f"[refmesh] Poisson 网格：{len(tm.vertices)} 顶点 / {len(tm.faces)} 面", flush=True)
    except Exception as e:
        print(f"[refmesh] Poisson 失败（{e}），改用 PCA 圆柱", flush=True)

    if mesh is None:
        # 细杆兜底：PCA 主轴拟合圆柱，尺寸全部由参考视图点云得出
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
        raise RuntimeError(
            f"重建网格最大边 {ext:.3f} m 异常（器械应约 0.129 m）；"
            "拒绝用错误网格跑 600 帧，避免白烧 GPU 额度")
    os.makedirs(os.path.dirname(mesh_out), exist_ok=True)
    mesh.export(mesh_out)
    print(f"[refmesh] 写出：{mesh_out}", flush=True)
    return mesh_out


def infer_all(data_dir, mesh_file, out_dir, seqs, limit, track, mesh_mode,
              est_refine_iter=5, track_refine_iter=2):
    """逐帧 register/track，写 ob_in_cam + 计时 CSV。"""
    import imageio.v2 as imageio  # noqa: E402
    import torch  # noqa: E402
    import trimesh  # noqa: E402
    from estimater import (ScorePredictor, PoseRefinePredictor,  # noqa: E402
                           FoundationPose, set_logging_format, set_seed, dr)

    set_logging_format()
    set_seed(0)
    mesh = trimesh.load(mesh_file)
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    debug_dir = os.path.join(out_dir, "debug")
    os.makedirs(debug_dir, exist_ok=True)
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                         mesh=mesh, scorer=scorer, refiner=refiner,
                         debug_dir=debug_dir, debug=0, glctx=glctx)
    print("[infer] estimator 初始化完成", flush=True)

    rows = []
    for seq in seqs:
        seq_dir = os.path.join(data_dir, "test_scenes", seq)
        K = np.loadtxt(os.path.join(seq_dir, "K.txt"))
        frames = sorted(glob.glob(os.path.join(seq_dir, "frame_*")))
        if limit:
            frames = frames[:limit]
        for fd in frames:
            name = os.path.basename(fd)
            t0 = time.time()
            try:
                rgb = imageio.imread(os.path.join(fd, "rgb.png"))[..., :3]
                depth = np.load(os.path.join(fd, "depth.npy")).astype(np.float64)
                mask = imageio.imread(os.path.join(fd, "mask.png")) > 0
                if track and rows and rows[-1][0] == seq:
                    pose = est.track_one(rgb=rgb, depth=depth, K=K,
                                         iteration=track_refine_iter)
                else:
                    pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask,
                                        iteration=est_refine_iter)
                od = os.path.join(out_dir, "ob_in_cam", seq)
                os.makedirs(od, exist_ok=True)
                np.savetxt(os.path.join(od, f"{name}.txt"),
                           np.asarray(pose).reshape(4, 4), fmt="%.10e")
                ms = (time.time() - t0) * 1000
                rows.append((seq, name, "ok", f"{ms:.1f}"))
                print(f"[infer] {seq}/{name} ok {ms:.0f}ms", flush=True)
            except Exception as e:  # 逐帧容错，一帧挂不拖垮全量（W3 同款策略）
                ms = (time.time() - t0) * 1000
                rows.append((seq, name, f"fail:{type(e).__name__}:{e}", f"{ms:.1f}"))
                print(f"[infer] {seq}/{name} FAIL {e}", flush=True)

    with open(os.path.join(out_dir, "b2_frames.csv"), "w") as fp:
        fp.write("seq,frame,status,ms\n")
        for r in rows:
            fp.write(",".join(r) + "\n")
    vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    summary = {
        "method": "FoundationPose ref-view-derived mesh, per-frame register"
                  + (" (track)" if track else ""),
        "mesh_mode": mesh_mode,
        "mesh_file": mesh_file,
        "n_frames": len(rows),
        "n_ok": sum(1 for r in rows if r[2] == "ok"),
        "peak_vram_GiB": round(vram, 2),
        "est_refine_iter": est_refine_iter,
    }
    with open(os.path.join(out_dir, "b2_run.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"[infer] 完成：{summary}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="b2_data 目录（含 ref_views/ test_scenes/）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "b2_work"),
                    help="可写工作目录（默认 /kaggle/working/b2_work）")
    ap.add_argument("--repo", default=os.getcwd(), help="FoundationPose 仓库目录")
    ap.add_argument("--mesh-mode", default="refviews", choices=("official", "refviews"),
                    help="official=官方 NeRF（需 kaolin+mycuda）；refviews=参考视图反投影融合网格")
    ap.add_argument("--seqs", default="all")
    ap.add_argument("--limit", type=int, default=0, help="每条序列只跑前 N 帧（冒烟用）")
    ap.add_argument("--skip-nerf", action="store_true", help="已有 model.obj 时跳过建模")
    ap.add_argument("--track", action="store_true", help="首帧 register 后跟踪（默认逐帧独立）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)

    ob_dir, mesh_file = prepare_work_dir(args.data, args.work)
    if not args.skip_nerf or not os.path.exists(mesh_file):
        if args.mesh_mode == "official":
            mesh_file = train_nerf(ob_dir, mesh_file, args.repo)
        else:
            mesh_file = build_mesh_from_ref_views(ob_dir, mesh_file)
    if not os.path.exists(mesh_file):
        raise SystemExit(f"网格不存在：{mesh_file}")

    if args.seqs == "all":
        seqs = sorted(os.path.basename(p)
                      for p in glob.glob(os.path.join(args.data, "test_scenes", "seq_*")))
    else:
        seqs = args.seqs.split(",")
    print(f"[main] 序列：{seqs}  limit={args.limit or '全量'}", flush=True)
    os.chdir(args.repo)  # estimater 等 import 以仓库根为基准
    sys.path.insert(0, args.repo)
    infer_all(args.data, mesh_file, args.out, seqs, args.limit, args.track, args.mesh_mode)
    print("B2_RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()
