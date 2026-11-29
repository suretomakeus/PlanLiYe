"""
check_b2_preflight.py — 推送 Kaggle GPU 之前的本地强制预检

为什么存在：
  v1/v2 是环境没配好，v3 更糟——把 0.59 m 的假圆柱当成 0.129 m 的器械送进
  FoundationPose，600 帧跑完（45 分钟）才发现位置误差 22 cm 全是数据 bug。
  教训：**所有能在本地用 numpy/PIL 查出来的东西，绝不留给 GPU 去试错。**

只依赖 numpy + PIL，Windows / WSL 都能跑，不需要 trimesh / open3d / torch / GPU。
复现 run_b2_foundationpose.py 里「反投影 → 离群剔除 → PCA 主轴」的全部数值逻辑，
把网格尺寸、数据完整性、三份代码是否同步、监控闸门是否到位一次性查完。

用法：python experiments/kaggle_kernel/check_b2_preflight.py
全部 PASS 才返回 0；任何一项 FAIL 返回 1 —— 此时禁止推送内核。
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("PLANLIYE_ROOT") or Path(__file__).resolve().parents[2])
EXP = ROOT / "experiments"
OB = EXP / "outputs" / "b2_data" / "ref_views" / "ob_0000001"
TEST = EXP / "outputs" / "b2_data" / "test_scenes"

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""),
          flush=True)
    return bool(ok)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def fingerprints(p):
    t = Path(p).read_text(encoding="utf-8", errors="replace")
    return {m: (m in t) for m in ("--mesh-mode", "--work", "zmed", "0.05 < ext < 0.25")}


def main():
    print(f"项目根：{ROOT}\n", flush=True)

    # ---- 1. 参考视图结构 -------------------------------------------------
    rgbs = sorted((OB / "rgb").glob("*.png")) if (OB / "rgb").is_dir() else []
    ok_ref = len(rgbs) == 8
    missing = []
    if (OB / "K.txt").exists():
        K = np.loadtxt(OB / "K.txt")
        ok_ref &= K.shape == (3, 3) and K[0, 0] > 100 and K[1, 1] > 100
    else:
        K = None
        missing.append("K.txt")
        ok_ref = False
    for p in rgbs:
        stem = p.stem
        for sub, ext in (("depth_enhanced", ".png"), ("mask", ".png"),
                         ("cam_in_ob", ".txt")):
            if not (OB / sub / (stem + ext)).exists():
                missing.append(f"{sub}/{stem}{ext}")
                ok_ref = False
    check("参考视图结构（8 张 × rgb/depth/mask/pose + K.txt）", ok_ref,
          f"rgb={len(rgbs)}，缺失={missing[:4]}" if missing else
          f"rgb={len(rgbs)}，K fx={K[0,0]:.0f}")

    # ---- 2. 复现网格重建数值（v3 翻车点）--------------------------------
    pts = []
    for p in rgbs:
        stem = p.stem
        z = np.array(Image.open(OB / "depth_enhanced" / (stem + ".png"))).astype(float) / 1000.0
        mask = np.array(Image.open(OB / "mask" / (stem + ".png"))) > 0
        c2o = np.loadtxt(OB / "cam_in_ob" / (stem + ".txt")).reshape(4, 4)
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
        pts.append(pc @ c2o[:3, :3].T + c2o[:3, 3])
    if not pts:
        check("网格重建数值（反投影点云）", False, "没有有效像素")
    else:
        points = np.concatenate(pts, 0)
        span = np.ptp(points, 0)
        ctr = points.mean(0)
        q = points - ctr
        axis = np.linalg.eigh(q.T @ q)[1][:, -1]
        t = q @ axis
        L = float(t.max() - t.min())
        radial = np.linalg.norm(q - t[:, None] * axis, axis=1)
        r = float(np.clip(np.median(radial), 0.001, 0.01))
        ok_mesh = (0.05 < L < 0.25) and abs(L - 0.1293) < 0.03 and r < 0.02
        check("网格重建数值（PCA 主轴长度 ≈ 真器械 0.129 m）", ok_mesh,
              f"点数={len(points)} 跨度={span.round(4).tolist()} L={L:.4f} m r={r:.4f} m")
        check("离群深度剔除生效（无 0.8 m 假尾巴）", float(span.max()) < 0.25,
              f"最大跨度={span.max():.4f} m（v3 曾是 0.84 m）")

    # ---- 3. 测试帧 -------------------------------------------------------
    frames = sorted(TEST.glob("*/frame_*")) if TEST.is_dir() else []
    bad = []
    for d in frames:
        for f in ("rgb.png", "depth.npy", "mask.png"):
            if not (d / f).exists():
                bad.append(str(d / f))
                break
    ok_frames = len(frames) == 600 and not bad
    zs = []
    for d in frames[::60]:
        try:
            z = np.load(d / "depth.npy")
            zs.append(float(np.median(z[z > 0])))
        except Exception:
            pass
    ok_depth = bool(zs) and all(0.25 < v < 0.75 for v in zs)
    check("测试帧完整性（600 帧 × rgb/depth/mask）", ok_frames,
          f"帧数={len(frames)}，缺失示例={bad[:2]}")
    check("测试帧深度量级合理（≈0.45 m）", ok_depth,
          f"抽样中位数={[round(v,3) for v in zs]}")

    # ---- 4. 三份 runner 完全一致且含全部修复指纹 -------------------------
    trio = {
        "reconstruct": EXP / "reconstruct" / "run_b2_foundationpose.py",
        "dataset_upload": EXP / "kaggle_upload" / "run_b2_foundationpose.py",
        "kernel_push": EXP / "kaggle_kernel_push" / "run_b2_foundationpose.py",
    }
    hashes = {k: (md5(p) if p.exists() else "MISSING") for k, p in trio.items()}
    ok_sync = len(set(hashes.values())) == 1 and "MISSING" not in hashes.values()
    fp = fingerprints(trio["reconstruct"]) if trio["reconstruct"].exists() else {}
    ok_fp = all(fp.values()) and len(fp) == 4
    check("三份 runner 完全一致（本地/数据集/推送目录）", ok_sync,
          "md5=" + ",".join(f"{k}:{v[:8]}" for k, v in hashes.items()))
    check("runner 含全部修复指纹（zmed + 尺寸自检）", ok_fp, str(fp))

    # ---- 5. 内核入口的新闸门 ---------------------------------------------
    entry = EXP / "kaggle_kernel" / "run_b2.py"
    entry_push = EXP / "kaggle_kernel_push" / "run_b2.py"
    t_entry = entry.read_text(encoding="utf-8", errors="replace") if entry.exists() else ""
    ok_gate = ("smoke_pose_check" in t_entry and "zmed" in t_entry
               and "0.05 < ext < 0.25" in t_entry)
    ok_entry_sync = (entry_push.exists() and entry.exists()
                     and md5(entry_push) == md5(entry))
    check("内核入口含「3 帧位姿闸门」+「v4 指纹校验」", ok_gate)
    check("内核入口已同步到推送目录", ok_entry_sync)

    # ---- 6. 监控的产物完整性校验 -----------------------------------------
    watch = EXP / "kaggle_kernel" / "watch_b2.py"
    t_watch = watch.read_text(encoding="utf-8", errors="replace") if watch.exists() else ""
    check("监控含产物完整性校验（防「只下到 13 帧」假成功）",
          "pose_files" in t_watch and "incomplete_output" in t_watch)

    # ---- 汇总 ------------------------------------------------------------
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n预检结果：{len(RESULTS) - n_fail}/{len(RESULTS)} 通过", flush=True)
    if n_fail:
        print("→ 有 FAIL，禁止推送内核。先在本地修好再推，别让 GPU 当调试器。",
              flush=True)
        return 1
    print("→ 本地能查的已全部查完，可以推送。", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
