#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""prepare_b2_degraded_data.py — 生成退化条件下的 B2 (FoundationPose) 测试集

与干净版 b2_data/ 同构，但 test_scenes 按不同退化档位生成真实退化数据：
  - rgb.png : 按对应档位加模糊 / 遮挡背景涂抹
  - mask.png: 从退化图像重新提取轮廓（遮挡档再按 occlude_mask 抹掉 40%）
  - depth.npy: 从退化后的左右图用 B1 同一套沿轴深度公式重新反推（绝不复用干净深度）
  - K.txt   : 焦距偏差档修改 fx/fy（±20%）

关键档位（提案点名）：
  occlude_0.4  : 遮挡 40%（图像对应像素涂背景色 + mask 抹掉 40% + 重算深度）
  blur_5       : 盒式模糊 k=5（左右图模糊 + 重算 mask + 重算深度）
  f_error_-0.2 : 焦距 -20%（K.txt 改 fx/fy + 用错误焦距重算深度）
  f_error_0.2  : 焦距 +20%（K.txt 改 fx/fy + 用错误焦距重算深度）
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import degrade as dg
from prepare_wapr_data import depth_along_axis

ROOT = Path(os.environ.get("PLANLIYE_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "data" / "v5"
REF_SRC = ROOT / "experiments" / "outputs" / "b2_data" / "ref_views"
CLEAN_SCENES = ROOT / "experiments" / "outputs" / "b2_data" / "test_scenes"
OUT = ROOT / "experiments" / "outputs" / "b2_degraded_data"

CONDITIONS = [
    ("occlude_0.4",  "occlude",  0.4),
    ("blur_5",       "blur",     5.0),
    ("f_error_-0.2", "f_error", -0.2),
    ("f_error_0.2",  "f_error",  0.2),
]


def build_ref_views():
    dst = OUT / "ref_views"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(REF_SRC, dst)
    print(f"[ref_views] 已复制参考视图 -> {dst}")


def build_condition(cond_name, axis, val):
    print(f"\n[build] 开始生成退化档：{cond_name} ({axis}={val})", flush=True)
    n_ok, n_fallback = 0, 0
    for sd in sorted(DATA.glob("seq_*")):
        seq = sd.name
        meta = json.load(open(sd / "meta.json"))
        bgL = np.array(Image.open(sd / "bg_left.png").convert("RGB")).astype(np.int16)
        bgR = np.array(Image.open(sd / "bg_right.png").convert("RGB")).astype(np.int16)

        K = np.loadtxt(CLEAN_SCENES / seq / "K.txt")
        f_used = meta["f"]
        if axis == "f_error":
            f_used = meta["f"] * (1.0 + val)
            K[0, 0] = f_used
            K[1, 1] = f_used

        seq_tag = f"{cond_name}__{seq}"
        out_seq = OUT / "test_scenes" / seq_tag
        out_seq.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_seq / "K.txt", K, fmt="%.10e")

        for fp in sorted((sd / "left").glob("frame_*.png")):
            stem = fp.stem
            imL = np.array(Image.open(fp).convert("RGB")).astype(np.int16)
            imR = np.array(Image.open(sd / "right" / f"{stem}.png").convert("RGB")).astype(np.int16)

            mL = dg.silhouette(imL, bgL, meta["thresh"])
            mR = dg.silhouette(imR, bgR, meta["thresh"])

            if axis == "blur":
                imL = dg.blur_image(imL, int(val))
                imR = dg.blur_image(imR, int(val))
                mL = dg.silhouette(imL, bgL, meta["thresh"])
                mR = dg.silhouette(imR, bgR, meta["thresh"])
            elif axis == "occlude":
                if mL is not None:
                    mL_occ = dg.occlude_mask(mL, val)
                    killL = mL & (~mL_occ)
                    imL[killL] = bgL[killL]
                    mL = mL_occ
                if mR is not None:
                    mR_occ = dg.occlude_mask(mR, val)
                    killR = mR & (~mR_occ)
                    imR[killR] = bgR[killR]
                    mR = mR_occ

            C, ax, Z, _, _, _, reason = dg.reconstruct_frame(
                imL, imR, bgL, bgR, meta, maskL=mL, maskR=mR, f=f_used
            )

            dst_f = out_seq / stem
            dst_f.mkdir(parents=True, exist_ok=True)

            Image.fromarray(np.clip(imL, 0, 255).astype(np.uint8)).save(dst_f / "rgb.png")
            if mL is not None:
                Image.fromarray((mL.astype(np.uint8) * 255)).save(dst_f / "mask.png")
            else:
                Image.fromarray(np.zeros(imL.shape[:2], dtype=np.uint8)).save(dst_f / "mask.png")

            if C is not None and ax is not None and mL is not None:
                meta_f = dict(meta)
                meta_f["f"] = f_used
                depth = depth_along_axis(mL, C, ax, Z, meta_f)
                n_ok += 1
            else:
                depth = np.zeros(imL.shape[:2], dtype=np.float32)
                if mL is not None and Z is not None and np.isfinite(Z):
                    depth[mL] = float(Z)
                n_fallback += 1
            np.save(dst_f / "depth.npy", depth)

            clean_f = CLEAN_SCENES / seq / stem
            for fn in ("world.json", "gt.json"):
                shutil.copyfile(clean_f / fn, dst_f / fn)

    print(f"[build] {cond_name} 完成：正常深度 {n_ok} 帧，退化兜底 {n_fallback} 帧", flush=True)


def check():
    seqs = sorted((OUT / "test_scenes").glob("*__seq_*"))
    expected = len(CONDITIONS) * 6
    ok = (OUT / "ref_views" / "ob_0000001" / "K.txt").exists() and len(seqs) == expected
    total_frames = sum(len(list(s.glob("frame_*"))) for s in seqs)
    print(f"[check] ref_views={(OUT / 'ref_views' / 'ob_0000001').exists()}, seqs={len(seqs)}/{expected}, frames={total_frames}/2400")
    if not ok or total_frames != 2400:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    build_ref_views()
    for name, axis, val in CONDITIONS:
        build_condition(name, axis, val)
    check()


if __name__ == "__main__":
    main()