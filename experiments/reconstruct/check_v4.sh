#!/usr/bin/env bash
# v4 回归检查：每次改完重建代码先跑这个。
# 期望输出（2026-10-27 基线）：原始 角度 1.0° / 最大 4.9° | 位置 0.8cm
# 数字变了先查是 bug 还是数据，再继续。
set -e
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate genesis
python reconstruct_6dof.py
