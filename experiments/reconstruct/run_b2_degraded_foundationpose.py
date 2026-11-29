#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_b2_degraded_foundationpose.py — 退化条件下的 B2 推理（基于 run_b2_foundationpose.py）

与干净版唯一的区别：test_scenes 下目录名形如 <cond>__seq_XX（例如 occlude_0.4__seq_00），
所以 glob 模式为 "*"，而不是只匹配 "seq_*"。
"""
import argparse
import glob
import os
import sys

# 确保能导入同目录的 run_b2_foundationpose
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_b2_foundationpose import (
    prepare_work_dir,
    train_nerf,
    build_mesh_from_ref_views,
    infer_all,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="b2_degraded_data 目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "b2_work"))
    ap.add_argument("--repo", default=os.getcwd(), help="FoundationPose 仓库目录")
    ap.add_argument("--mesh-mode", default="refviews", choices=("official", "refviews"))
    ap.add_argument("--seqs", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-nerf", action="store_true")
    ap.add_argument("--track", action="store_true")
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
                      for p in glob.glob(os.path.join(args.data, "test_scenes", "*"))
                      if os.path.isdir(p))
    else:
        seqs = args.seqs.split(",")
    print(f"[main] 序列数：{len(seqs)}  首尾={seqs[0]}..{seqs[-1]}  limit={args.limit or '全量'}", flush=True)
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    infer_all(args.data, mesh_file, args.out, seqs, args.limit, args.track, args.mesh_mode)
    print("B2_DEGRADED_RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()