#!/usr/bin/env python
"""B2 位姿产物下载器（替代 kaggle kernels output 的逐文件串行下载）。

背景：kernel 把 /kaggle/working 整个目录暴露成 output（637 个文件），
CLI 逐个流式下载 + 断点续传，在 600 个小 txt 上会卡住数小时并留下
大量 *.kaggle-partial。本脚本只取 ob_in_cam/seq_*/frame_*.txt，
用已签名的直链并发下载，校验 4x4 矩阵，几秒到几十秒完成。

用法：
  python download_b2_poses.py --out <目录> [--workers 16]
  python download_b2_poses.py --out <目录> --replace   # 校验通过后覆盖主目录 ob_in_cam
"""
import argparse
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402
import importlib  # noqa: E402

_MOD = importlib.import_module("kaggle.api.kaggle_api_extended")
Req = _MOD.ApiListKernelSessionOutputRequest

KERNEL = "yeleewe/b2-foundationpose-ref-view-mode-on-v5-instrument"
POSE_RE = re.compile(r"^ob_in_cam/seq_\d+/frame_\d+\.txt$")
META_FILES = {"b2_frames.csv", "b2_run.json"}


def list_outputs():
    api = KaggleApi()
    api.authenticate()
    owner, slug = KERNEL.split("/")
    token, items, page = None, [], 0
    while True:
        req = Req()
        req.user_name, req.kernel_slug = owner, slug
        api._set_paging(req, 200, token)
        with api.build_kaggle_client() as k:
            r = k.kernels.kernels_api_client.list_kernel_session_output(req)
        items += [(f.file_name, f.url) for f in (r.files or [])]
        page += 1
        token = r.next_page_token
        if not token or page > 40:
            break
    return items


def fetch_one(item, out_root, retries=3):
    name, url = item
    dst = out_root / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            if name.endswith(".txt"):
                txt = r.content.decode("utf-8")
                arr = np.loadtxt(txt.splitlines())
                if arr.shape != (4, 4) or not np.isfinite(arr).all():
                    raise ValueError(f"位姿不是合法 4x4: shape={arr.shape}")
                dst.write_text(txt, encoding="utf-8")
            else:
                dst.write_bytes(r.content)
            return name, None
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(0.4 * (attempt + 1))
    return name, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="下载根目录（其下写 ob_in_cam/...）")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--replace", action="store_true",
                    help="校验通过后把下载结果覆盖到同级主目录 ob_in_cam")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    items = [(n, u) for n, u in list_outputs() if POSE_RE.match(n) or n in META_FILES]
    n_poses = sum(1 for n, _ in items if n.endswith(".txt"))
    print(f"远端必需产物 {len(items)} 个（位姿 {n_poses} + 元数据），并发下载（{args.workers} 线程）",
          flush=True)
    if n_poses != 600:
        print(f"⚠️ 期望 600 个位姿，实际 {n_poses} 个", flush=True)

    fails = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, it, out_root) for it in items]
        for i, f in enumerate(as_completed(futs), 1):
            name, err = f.result()
            if err:
                fails.append((name, err))
            if i % 100 == 0:
                print(f"  进度 {i}/{len(items)}，失败 {len(fails)}", flush=True)

    got = sorted((out_root / "ob_in_cam").glob("seq_*/*.txt"))
    print(f"下载完成：本地 {len(got)} 个，耗时 {time.time() - t0:.1f}s，失败 {len(fails)}", flush=True)
    for n, e in fails[:10]:
        print(f"  失败 {n}: {e}", flush=True)

    if fails or len(got) != 600:
        print("❌ 不完整，未替换主目录", flush=True)
        return 1

    if args.replace:
        main_dir = out_root.parent / "ob_in_cam"
        if main_dir.exists():
            stamp = time.strftime("%m%d-%H%M%S")
            backup = out_root.parent / f"ob_in_cam_backup_{stamp}"
            main_dir.rename(backup)
            print(f"旧目录已备份 → {backup.name}", flush=True)
        (out_root / "ob_in_cam").rename(main_dir)
        for meta in META_FILES:
            f = out_root / meta
            if f.exists():
                shutil.copy2(f, out_root.parent / meta)
        print(f"✅ 主目录已替换为 {len(list(main_dir.glob('seq_*/*.txt')))} 帧 → {main_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
