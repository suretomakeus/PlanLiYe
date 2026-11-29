#!/usr/bin/env bash
# W3 全自动：打包数据 → 上传数据集 → 推送内核(T4) → 等跑完 → 下载结果
# 前置：~/.kaggle/access_token 已存在（已验证过）
set -euo pipefail

ROOT="$HOME/projects/PlanLiYe"
KDIR="$ROOT/experiments/kaggle_kernel"
UP="$ROOT/experiments/kaggle_upload"
PUSH="$ROOT/experiments/kaggle_kernel_push"
DOWN="$ROOT/experiments/outputs/w3_kaggle"

USER_NAME="yeleewe"
DS="$USER_NAME/wapr-scenes"
KN="$USER_NAME/w3-wapr-baseline-on-v5-instrument"

echo "== 1/6 打包数据（tar.gz，一个文件，避免上千小文件传得慢）=="
rm -rf "$UP" "$PUSH"
mkdir -p "$UP" "$PUSH"
tar -czf "$UP/wapr_scenes.tar.gz" -C "$ROOT/experiments/outputs" wapr_scenes wapr_scenes_const
cp "$ROOT/experiments/reconstruct/run_wapr_kaggle.py" "$UP/"
cp "$KDIR/dataset-metadata.json" "$UP/"
du -sh "$UP/wapr_scenes.tar.gz"

echo "== 2/6 上传数据集 =="
if kaggle datasets files "$DS" >/dev/null 2>&1; then
  echo "数据集已存在，创建新版本"
  kaggle datasets version -p "$UP" -m "w3 update $(date +%m%d-%H%M)"
else
  echo "新建数据集"
  kaggle datasets create -p "$UP"
fi

echo "== 3/6 推送内核（T4 显卡 + 联网）=="
cp "$KDIR/run_w3.py" "$KDIR/kernel-metadata.json" "$PUSH/"
kaggle kernels push -p "$PUSH" --accelerator NvidiaTeslaT4

echo "== 4/6 等待运行（最多 4 小时）=="
STATUS=""
for i in $(seq 1 240); do
  STATUS=$(kaggle kernels status "$KN" 2>&1 || true)
  echo "[$i] $STATUS"
  case "$STATUS" in
    *complete*|*error*|*failed*|*cancel*) break ;;
  esac
  sleep 60
done

echo "== 5/6 日志尾部 =="
kaggle kernels logs "$KN" 2>&1 | tail -60 || true

echo "== 6/6 下载产物 =="
mkdir -p "$DOWN"
kaggle kernels output "$KN" -p "$DOWN" -o || echo "（没有可下载的产物）"
ls -la "$DOWN" || true

echo "完成。状态：$STATUS"
