"""
run_wapr_kaggle.py — W3：用 WAPR 估 v5 器械位姿（B2 对照）

输入：prepare_wapr_data.py 生成的场景目录（rgb.png / depth.npy / camera.json /
objects.json / gt.json）。两个变体：
    wapr_scenes        沿轴变化的深度（新版，主实验）
    wapr_scenes_const  常量深度（旧版，消融对照）

只喂「已有分割」：mask = depth>0。器械只有约 216 像素，自动检测不可靠。

坐标约定：WAPR 输出的是相机系位姿，真值在 Genesis 世界系。两者之间可能存在
「y 轴朝上/朝下」和「物体→相机 / 相机→物体」两种差异。脚本把 4 种组合全算出来，
最后按位置误差挑最好的那组写进 summary —— 而不是在代码里赌一种写法。

用法（Kaggle）：
    python run_wapr_kaggle.py --scenes /kaggle/temp/w3/scenes/wapr_scenes --tag new
    python run_wapr_kaggle.py --scenes /kaggle/temp/w3/scenes/wapr_scenes --limit 3 --tag smoke
本地（无 GPU，会直接报错退出，用来检查依赖）：
    python run_wapr_kaggle.py --scenes experiments/outputs/wapr_scenes --limit 3

输出（--out，默认在 Kaggle 上写 /kaggle/working）：
    w3_frames_<tag>.csv
    w3_summary_<tag>.json
"""
import argparse
import glob
import json
import os
import time
import traceback

import numpy as np


# ==================== 几何小工具 ====================
def quat_axis(q):
    """Genesis 四元数 (w,x,y,z) → 器械局部 +z 的世界朝向"""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    w, qv = q[0], q[1:]
    v = np.array([0.0, 0.0, 1.0])
    return v + 2 * w * np.cross(qv, v) + 2 * np.cross(qv, np.cross(qv, v))


def ang_err(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))


def to_np(x):
    """WAPR 可能返回 GPU 上的 torch 张量，直接 np.asarray 会报错，先搬回 CPU"""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def default_out():
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working"
    return os.path.expanduser("~/projects/PlanLiYe/experiments/outputs")


# (名字, y 轴是否翻转, 是否把位姿取逆) —— 四种候选约定，让数据自己挑
CONVENTIONS = [
    ("direct_yup", False, False),
    ("direct_ydown", True, False),
    ("inverse_yup", False, True),
    ("inverse_ydown", True, True),
]


def cam_basis(meta):
    return (np.array(meta["camL_pos"]), np.array(meta["right"]),
            np.array(meta["up"]), np.array(meta["forward"]))


def to_cam_dir(v, cam, flip_y):
    """世界系方向 → 相机系方向（x 右 / y 上或下 / z 前）"""
    _, R, U, F = cam
    v = np.asarray(v, float)
    out = np.array([v @ R, v @ U, v @ F])
    if flip_y:
        out[1] = -out[1]
    return out


def to_cam_point(p, cam, flip_y):
    """世界系点 → 相机系点"""
    return to_cam_dir(np.asarray(p, float) - cam[0], cam, flip_y)


def evaluate(pose, gt, meta, flip_y, invert):
    """返回 (位置误差 cm, 长轴误差 度)"""
    cam = cam_basis(meta)
    TC = to_cam_point(gt["pos"], cam, flip_y)
    TD = to_cam_dir(quat_axis(gt["quat"]), cam, flip_y)

    R0 = np.asarray(pose, float)[:3, :3]
    t0 = np.asarray(pose, float)[:3, 3]
    if invert:                      # 相机→物体 换成 物体→相机
        R = R0.T
        t = -R0.T @ t0
    else:
        R, t = R0, t0

    axis = R @ np.array([0.0, 0.0, 1.0])
    return float(np.linalg.norm(t - TC) * 100.0), ang_err(axis, TD)


# ==================== 主流程 ====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="/kaggle/temp/w3/scenes/wapr_scenes")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="run", help="输出文件名后缀，消融两组靠它区分")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧，冒烟测试用")
    args = ap.parse_args()

    out = args.out or default_out()
    os.makedirs(out, exist_ok=True)

    try:
        import cv2
        import trimesh
        import torch
        import pandas as pd
        from wapr import WAPREstimator
    except ImportError as e:
        raise SystemExit(f"缺少依赖：{e}（先在 Kaggle 上 pip install wapr 并 bootstrap）")

    if not torch.cuda.is_available():
        raise SystemExit("没有可用的 CUDA 显卡，WAPR 跑不了")
    print(f"GPU: {torch.cuda.get_device_name(0)}  torch {torch.__version__}", flush=True)

    scene_dirs = sorted(glob.glob(f"{args.scenes}/seq_*/frame_*"))
    if args.limit:
        scene_dirs = scene_dirs[:args.limit]
    if not scene_dirs:
        raise SystemExit(f"在 {args.scenes} 下没找到场景目录")

    # 网格只读一次
    first = scene_dirs[0]
    obj = json.load(open(f"{first}/objects.json"))
    ply_path = os.path.normpath(os.path.join(first, obj["objects"][0]["file"]))
    diameter_m = obj["objects"][0]["diameter_mm"] / 1000.0
    mesh = trimesh.load(ply_path, force="mesh", process=False)
    mesh.metadata["name"] = "instrument"

    est = WAPREstimator(device="cuda:0")
    pose_mesh = est.prepare_meshes([mesh])[0]
    print(f"WAPR 就绪：{len(scene_dirs)} 帧，网格 {ply_path}，直径 {diameter_m:.4f} m", flush=True)

    rows = []
    fails = {}
    t0 = time.perf_counter()

    def flush_csv():
        if rows:
            pd.DataFrame(rows).to_csv(f"{out}/w3_frames_{args.tag}.csv", index=False)

    for k, sd in enumerate(scene_dirs):
        rel = os.path.relpath(sd, args.scenes)
        row = dict(scene=rel, ok=False, reason="")
        try:
            rgb = cv2.cvtColor(cv2.imread(f"{sd}/rgb.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            depth = np.load(f"{sd}/depth.npy").astype(np.float32)
            mask = (depth > 0).astype(np.uint8) * 255
            cam = json.load(open(f"{sd}/camera.json"))
            K = np.array([[cam["fx"], 0, cam["cx"]],
                          [0, cam["fy"], cam["cy"]],
                          [0, 0, 1]], dtype=np.float32)

            res = est.estimate_one_category_one_instance(
                rgb, depth, K, pose_mesh, diameter_m,
                bbox_xywh=None, mask=mask)

            pose = to_np(res["pose_4x4"])
            gt = json.load(open(f"{sd}/gt.json"))["instr1"]
            meta = json.load(open(f"{sd}/world.json"))
            for name, flip_y, invert in CONVENTIONS:
                pe, ae = evaluate(pose, gt, meta, flip_y, invert)
                row[f"{name}_pos"] = pe
                row[f"{name}_axis"] = ae
            row["ok"] = True
            try:
                row["score_6d"] = float(res["score_6d"])
            except Exception:
                pass

            if k < 3:  # 前几帧打详细日志，方便判断约定对不对
                print(f"  [debug] {rel} pose_t={np.round(pose[:3, 3], 4).tolist()} "
                      f"pos_err={ {n: round(row[f'{n}_pos'], 2) for n, _, _ in CONVENTIONS} }", flush=True)
        except Exception as e:
            row["reason"] = f"{type(e).__name__}: {e}"
            fails[row["reason"]] = fails.get(row["reason"], 0) + 1
            if fails[row["reason"]] <= 2:
                print(f"  [fail] {rel} -> {row['reason']}", flush=True)
                traceback.print_exc()

        rows.append(row)
        if (k + 1) % 25 == 0:
            flush_csv()
            ok = [r for r in rows if r["ok"]]
            msg = f"  {k+1}/{len(scene_dirs)}"
            if ok:
                msg += f"  pos_med={np.median([r['direct_yup_pos'] for r in ok]):.2f}cm"
            print(msg, flush=True)

    flush_csv()
    pd.DataFrame(rows).to_csv(f"{out}/w3_frames_{args.tag}.csv", index=False)

    # ---------- 汇总：四种约定各算一遍，挑位置误差最小的 ----------
    df = pd.DataFrame(rows)
    all_stats = {}
    for name, _, _ in CONVENTIONS:
        v = df[df["ok"]]
        if not len(v):
            continue
        pos = v[f"{name}_pos"].to_numpy()
        ax = v[f"{name}_axis"].to_numpy()
        all_stats[name] = dict(
            pos_med=float(np.median(pos)), pos_p95=float(np.percentile(pos, 95)),
            axis_med=float(np.median(ax)), axis_p95=float(np.percentile(ax, 95)),
            success=float(((pos <= 2) & (ax <= 5)).mean() * 100),
        )

    summary = dict(tag=args.tag, scenes=args.scenes,
                   n_total=len(df), n_ok=int(df["ok"].sum()),
                   fail_reasons=fails,
                   sec_per_frame=(time.perf_counter() - t0) / max(len(df), 1),
                   all_conventions=all_stats)
    if all_stats:
        best = min(all_stats, key=lambda n: all_stats[n]["pos_med"])
        summary["chosen"] = best
        summary["chosen_stats"] = all_stats[best]

    json.dump(summary, open(f"{out}/w3_summary_{args.tag}.json", "w"),
              indent=2, ensure_ascii=False)

    print(f"\n== W3 / {args.tag} ==", flush=True)
    print(f"  有效 {summary['n_ok']}/{summary['n_total']}  失败原因 {fails}", flush=True)
    for name, s in all_stats.items():
        print(f"  {name:<13} pos {s['pos_med']:6.2f}cm p95 {s['pos_p95']:6.2f} "
              f"axis {s['axis_med']:5.2f}° p95 {s['axis_p95']:5.2f}° 成功 {s['success']:5.1f}%", flush=True)
    if all_stats:
        print(f"  采用约定：{summary['chosen']}", flush=True)


if __name__ == "__main__":
    main()
