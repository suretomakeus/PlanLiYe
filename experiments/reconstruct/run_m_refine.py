#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_m_refine.py — M 配置：B2 位姿 + 双目/几何/时域约束精化（纯本地 CPU）。

M = B2 的 600 个逐帧位姿当初值，加三类约束做最小二乘精化：
  1) 双目/几何观测：B1 从左右图反推的 3D 中心线点云（depth.npy + K 反投影）
     + 左右图 2D 轮廓端点重投影 + 左右视差给出的深度 Z。
  2) 器械形态先验：细杆是长度固定 L 的直线（圆柱对称，roll 不可观测），
     端点 P± = t ± (L/2)·a；钳口端比杆身细，用点云两端横向散布消解轴 180° 歧义。
  3) 时域约束：相邻帧中心/方向不瞬移；尖端符号做时序一致性修正。

**真值只在评估阶段使用（report_b2.py），优化阶段完全不碰 data/v5/seq_*/frame_*.json。**
本脚本只读图像、mask、深度、B2 位姿、tip.json 里的杆长/轴向常数。

输出 experiments/outputs/m_poses/（与 B2 同格式 4x4，可直接喂 report_b2.py）
     experiments/outputs/m_refine_diagnostics.json（每帧位移、残差、符号判据）

用法：
  python experiments/reconstruct/run_m_refine.py                 # 全 600 帧
  python experiments/reconstruct/run_m_refine.py --limit 100    # 小样本预检
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "v5"
SCENES = ROOT / "experiments" / "outputs" / "b2_data" / "test_scenes"
B2 = ROOT / "experiments" / "outputs" / "b2_kaggle_v5_locked"
OUT = ROOT / "experiments" / "outputs" / "m_poses"
EZ = np.array([0.0, 0.0, 1.0])

# 约束尺度（米 / 弧度 / 像素）。数值越小该项权重越大。
SIG = dict(
    t_center=0.005,      # 与 B1 点云中心一致（0.5 cm）
    axis=0.020,          # 与 B1 主轴一致（约 1.1°）
    proj=5.0,            # 2D 端点重投影（5 px）
    z_disp=0.005,        # 视差深度（0.5 cm）
    trust_t=0.020,       # 信任域：中心最多偏离 B2 2 cm
    trust_w=0.150,       # 信任域：旋转最多约 8.6°
    time_t=0.008,        # 帧间中心不瞬移
    time_a=0.050,        # 帧间方向不瞬移
)


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rodrigues(w):
    """旋转向量 → 旋转矩阵（小角度稳定）。"""
    th = float(np.linalg.norm(w))
    if th < 1e-10:
        return np.eye(3) + skew(w)
    k = w / th
    K = skew(k)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def silhouette(img, bg, thresh):
    diff = np.abs(img - bg).sum(axis=2)
    labels, n = ndimage.label(diff > thresh)
    if n == 0:
        return None
    sizes = ndimage.sum(diff > thresh, labels, range(1, n + 1))
    return labels == (np.argmax(sizes) + 1)


def mask_stats(mask):
    """2D 轮廓：质心、PCA 主轴、两端点、像素数。"""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    c = pts.mean(0)
    w, V = np.linalg.eigh((pts - c).T @ (pts - c))
    d = V[:, 1]
    s = (pts - c) @ d
    return dict(c=c, d=d, e_lo=c + s.min() * d, e_hi=c + s.max() * d,
                n=len(pts))


def point_cloud(depth, K):
    """B1 深度图 → 相机系点云（y 向下，与 B2 的 direct_ydown 一致）。"""
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    ys, xs = np.nonzero(depth > 0)
    z = depth[ys, xs].astype(float)
    return np.stack([(xs - cx) * z / f, (ys - cy) * z / f, z], 1)


def pca_line(pts):
    c = pts.mean(0)
    _, V = np.linalg.eigh((pts - c).T @ (pts - c))
    return c, V[:, 2] / np.linalg.norm(V[:, 2])


def tip_sign_from_width(pts, c, a):
    """细杆 180° 歧义消解：钳口端（尖端）横向散布更小。

    在 v5 上实测「窄端 = 尖端」逐帧 95% 正确（更宽端只有 5%），
    剩余孤立翻转由下面的时域一致性修正处理。
    返回 +1 表示尖端在 +a 端，-1 表示在 -a 端。
    """
    s = (pts - c) @ a
    r = np.linalg.norm((pts - c) - s[:, None] * a, axis=1)
    lo, hi = np.percentile(s, [25, 75])
    w_hi, w_lo = r[s > hi].mean(), r[s < lo].mean()
    return 1 if w_hi < w_lo else -1, float(w_hi - w_lo)


def project_point(P, K, baseline_x):
    """3D 相机系点 → 像素。左相机 baseline_x=0，右相机 = B（相机右移 B）。"""
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    z = max(P[2], 1e-6)
    return np.array([cx + f * (P[0] - baseline_x) / z,
                     cy + f * P[1] / z])


def build_frame_context(seq, stem, meta, K, bgR, L, prev):
    """收集一帧的全部观测。不读任何测试真值 json。"""
    sd = DATA / seq
    sdir = SCENES / seq / stem

    # B2 初值
    pose = np.loadtxt(B2 / "ob_in_cam" / seq / f"{stem}.txt").reshape(4, 4)
    R0, t0 = pose[:3, :3], pose[:3, 3]
    a0 = R0 @ EZ

    # 左图 mask：B1 已把左图 mask 编码进 depth.npy / mask.png，直接复用不重读左图
    depth = np.load(sdir / "depth.npy")
    pts = point_cloud(depth, K)
    c3, a_pca = pca_line(pts)

    # 左图 2D 轮廓（用 b2_data 里的 mask.png，与 depth 非零像素一致）
    mL = np.array(Image.open(sdir / "mask.png").convert("L")) > 0
    stL = mask_stats(mL)

    # 右图 2D 轮廓（独立图像观测）
    imgR = np.array(Image.open(sd / "right" / f"{stem}.png").convert("RGB")).astype(np.int16)
    mR = silhouette(imgR, bgR, meta["thresh"])
    if mR is None:
        return None
    stR = mask_stats(mR)

    # 双目视差 → 深度（B1 同公式 Z = f*B/disp）
    disp = stL["c"][0] - stR["c"][0]
    if disp < 3.0:
        return None
    Z = K[0, 0] * meta["B"] / disp

    # 主轴符号：a 在优化中从 a0 连续变化，固定一个符号避免残差跳变
    s0 = 1.0 if a0 @ a_pca >= 0 else -1.0

    # 2D 端点对应关系由初值投影决定，优化过程中保持不变
    P0p, P0m = t0 + (L / 2) * a0, t0 - (L / 2) * a0
    pairs = []
    for st, bx in ((stL, 0.0), (stR, meta["B"])):
        pp, pm = project_point(P0p, K, bx), project_point(P0m, K, bx)
        e1, e2 = st["e_lo"], st["e_hi"]
        cost_a = np.linalg.norm(pp - e1) + np.linalg.norm(pm - e2)
        cost_b = np.linalg.norm(pp - e2) + np.linalg.norm(pm - e1)
        pairs.append((st["e_lo"], st["e_hi"]) if cost_a <= cost_b
                     else (st["e_hi"], st["e_lo"]))
        pairs[-1] = (pairs[-1], bx)

    # 宽度判据给的是「相对 a_pca」的符号；a_pca 与 a0 的符号逐帧都可能翻转，
    # 必须先换算到「相对 a0 / 优化后 a」的符号，再乘回 a 得到物理尖端方向。
    tip_sign_pca, width_delta = tip_sign_from_width(pts, c3, a_pca)
    tip_sign_rel = int(tip_sign_pca * s0)

    return dict(R0=R0, t0=t0, a0=a0, c3=c3, a_pca=a_pca, s0=s0,
                Z=Z, proj=pairs, tip_sign=tip_sign_rel,
                tip_sign_pca=tip_sign_pca,
                width_delta=width_delta, n_pts=len(pts), prev=prev)


def residual(x, ctx, L, K):
    dt, w = x[:3], x[3:]
    R = rodrigues(w) @ ctx["R0"]
    a = R @ EZ
    t = ctx["t0"] + dt
    Pp, Pm = t + (L / 2) * a, t - (L / 2) * a

    r = []
    r.extend((t - ctx["c3"]) / SIG["t_center"])
    r.extend((a - ctx["s0"] * ctx["a_pca"]) / SIG["axis"])

    # 左右图 2D 端点重投影
    for (ends, bx) in ctx["proj"]:
        e1, e2 = ends
        r.extend((project_point(Pp, K, bx) - e1) / SIG["proj"])
        r.extend((project_point(Pm, K, bx) - e2) / SIG["proj"])

    r.append((t[2] - ctx["Z"]) / SIG["z_disp"])
    r.extend(dt / SIG["trust_t"])
    r.extend(w / SIG["trust_w"])

    if ctx["prev"] is not None:
        tp, ap = ctx["prev"]
        r.extend((t - tp) / SIG["time_t"])
        r.extend((a - sgn(a, ap) * ap) / SIG["time_a"])
    return np.asarray(r, float)


def sgn(a, b):
    return 1.0 if a @ b >= 0 else -1.0


def refine_frame(ctx, L, K):
    r0 = residual(np.zeros(6), ctx, L, K)
    sol = least_squares(residual, np.zeros(6), args=(ctx, L, K),
                        method="trf", max_nfev=45,
                        bounds=(np.array([-0.03] * 3 + [-0.25] * 3),
                                np.array([0.03] * 3 + [0.25] * 3)))
    r1 = residual(sol.x, ctx, L, K)
    R = rodrigues(sol.x[3:]) @ ctx["R0"]
    a = R @ EZ
    t = ctx["t0"] + sol.x[:3]
    return t, a, R, float(np.linalg.norm(r0)), float(np.linalg.norm(r1)), sol.x


def temporal_fix(dirs, signs, window=7):
    """尖端方向的时域一致性修正。

    dirs[i] = sign_rel[i] * a[i] 是与轴符号无关的物理尖端方向。B1 点云 PCA
    与 B2 register 的轴符号都会逐帧翻转，直接在符号序列上投票是错的；
    这里先把所有帧对齐到序列主方向，再用滑动窗口多数票修掉孤立翻转帧
    （对应提案「连续帧间运动不会发生瞬移」）。返回修正后的相对符号。
    """
    dirs = np.asarray(dirs, float)
    signs = np.asarray(signs, int).copy()
    n = len(dirs)
    ref = dirs[0] / max(np.linalg.norm(dirs[0]), 1e-12)
    aligned = np.array([d if d @ ref >= 0 else -d for d in dirs])
    main = aligned.mean(0)
    main /= max(np.linalg.norm(main), 1e-12)
    votes = np.where(dirs @ main >= 0, 1, -1)
    for i in range(n):
        lo, hi = max(0, i - window // 2), min(n, i + window // 2 + 1)
        v = 1 if (votes[lo:hi] > 0).sum() >= (votes[lo:hi] < 0).sum() else -1
        if votes[i] != v:
            signs[i] = -signs[i]
    return signs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧做预检（0=全量）")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    tip_cfg = json.load(open(ROOT / "data" / "v5_annotations" / "tip.json"))
    L = float(tip_cfg["axial_length_m"])
    out_root = Path(args.out)
    (out_root / "ob_in_cam").mkdir(parents=True, exist_ok=True)

    ms_rows, diag = [], []
    n_done = 0
    t_start = time.time()
    for sd in sorted(glob.glob(str(DATA / "seq_*"))):
        seq = os.path.basename(sd)
        meta = json.load(open(os.path.join(sd, "meta.json")))
        K = np.loadtxt(SCENES / seq / "K.txt")
        bgR = np.array(Image.open(os.path.join(sd, "bg_right.png")).convert("RGB")).astype(np.int16)

        prev = None
        seq_flags, seq_records, seq_dirs = [], [], []
        for pf in sorted(glob.glob(str(B2 / "ob_in_cam" / seq / "*.txt"))):
            if args.limit and n_done >= args.limit:
                break
            stem = Path(pf).stem
            ctx = build_frame_context(seq, stem, meta, K, bgR, L, prev)
            if ctx is None:
                # 观测不足时保留 B2 原值（不假装精化成功）
                pose = np.loadtxt(pf).reshape(4, 4)
                t, a, R = pose[:3, 3], pose[:3, :3] @ EZ, pose[:3, :3]
                r0 = r1 = 0.0
                flag = 1
                status = "fallback"
                diag.append(dict(seq=seq, frame=stem, status=status,
                                 shift_cm=0.0, rot_deg=0.0,
                                 resid_before=0.0, resid_after=0.0,
                                 width_delta_m=0.0, tip_sign_raw=1, n_pts=0))
            else:
                t, a, R, r0, r1, dx = refine_frame(ctx, L, K)
                flag = ctx["tip_sign"]
                status = "ok"
                diag.append(dict(seq=seq, frame=stem, status=status,
                                 shift_cm=float(np.linalg.norm(dx[:3]) * 100),
                                 rot_deg=float(np.degrees(np.linalg.norm(dx[3:]))),
                                 resid_before=round(r0, 3), resid_after=round(r1, 3),
                                 width_delta_m=round(ctx["width_delta"], 6),
                                 tip_sign_raw=int(flag), n_pts=ctx["n_pts"]))
            seq_flags.append(flag)
            seq_records.append((seq, stem, t, a, R, status))
            seq_dirs.append(flag * a / max(np.linalg.norm(a), 1e-12))
            prev = (t, a)
            n_done += 1

        # 在物理尖端方向上做时域一致性修正，再写 4x4
        fixed = temporal_fix(seq_dirs, seq_flags)
        for i, (seq_i, stem, t, a, R, status) in enumerate(seq_records):
            sign = int(fixed[i])
            # 让 R 的第三列指向尖端：R@tip_obj 才是钳口端。
            # 绕 x 轴 180° 保持 det=+1，第三列取反。
            R_out = R if sign == 1 else R @ np.diag([1.0, -1.0, -1.0])
            pose_out = np.eye(4)
            pose_out[:3, :3] = R_out
            pose_out[:3, 3] = t
            dst = out_root / "ob_in_cam" / seq_i
            dst.mkdir(parents=True, exist_ok=True)
            np.savetxt(dst / f"{stem}.txt", pose_out, fmt="%.10e")
            ms_rows.append(dict(seq=seq_i, frame=stem, status=status, ms=0.0))
            for d in diag:
                if d["seq"] == seq_i and d["frame"] == stem:
                    d["tip_sign_final"] = sign
                    d["tip_sign_changed"] = bool(sign != d["tip_sign_raw"])
        print(f"  {seq}: {len(seq_records)} 帧，尖端符号修正 "
              f"{int((fixed != np.asarray(seq_flags)).sum())} 帧", flush=True)
        if args.limit and n_done >= args.limit:
            break

    # 两份同名兼容文件：让 report_b2.py 可以直接对 M 产物跑一遍做口径交叉验证
    for name in ("m_frames.csv", "b2_frames.csv"):
        with open(out_root / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["seq", "frame", "status", "ms"])
            w.writeheader()
            w.writerows(ms_rows)
    elapsed = time.time() - t_start
    meta = dict(method="M = B2 + stereo/geometric/temporal refinement",
                mesh_mode="refviews (B2 init) + B1 stereo point cloud",
                n_frames=n_done,
                n_ok=sum(1 for r in ms_rows if r["status"] == "ok"),
                cpu_seconds_total=round(elapsed, 1),
                ms_per_frame=round(elapsed * 1000 / max(n_done, 1), 1),
                constraint_scales=SIG,
                note="优化不读测试真值；尖端 180° 歧义由点云端点宽度 + 时域一致性消解")
    for name in ("m_run.json", "b2_run.json"):
        json.dump(meta, open(out_root / name, "w"), indent=2, ensure_ascii=False)
    json.dump(diag, open(ROOT / "experiments" / "outputs" / "m_refine_diagnostics.json", "w"),
              indent=2, ensure_ascii=False)
    print(f"M 精化完成：{n_done} 帧，耗时 {time.time() - t_start:.1f}s → {out_root}", flush=True)


if __name__ == "__main__":
    main()
