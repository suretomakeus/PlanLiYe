#!/usr/bin/env bash
# W3 全自动：上传数据 → 推送内核 → 等跑完 → 下载结果
# 前置条件：已经执行过一次 `kaggle auth login`（浏览器登录，只需一次）
set -euo pipefail

ROOT="$HOME/projects/PlanLiYe"
KDIR="$ROOT/experiments/kaggle_kernel"
UPLOAD="$ROOT/experiments/kaggle_upload"
PUSH="$ROOT/experiments/kaggle_kernel_push"

# 1. 用户名
USER=$(/bin/sh -c 'kaggle config view' 2>/dev/null | grep -i username | awk '{print $2}' | head -1 || true)
if [ -z "$USER" ]; then
  read -rp "请输入 Kaggle 用户名: " USER
fi
echo "Kaggle 用户: $USER"

# 2. 准备数据集目录（硬链接，不重复占 400MB）
rm -rf "$UPLOAD" "$PUSH"
mkdir -p "$UPLOAD" "$PUSH"
cp -al "$ROOT/experiments/outputs/wapr_scenes" "$UPLOAD/wapr_scenes"
cp -al "$ROOT/experiments/outputs/wapr_scenes_const" "$UPLOAD/wapr_scenes_const"
cp "$ROOT/experiments/reconstruct/run_wapr_kaggle.py" "$UPLOAD/run_wapr_kaggle.py"
sed "s/USERNAME/$USER/g" "$KDIR/dataset-metadata.json" > "$UPLOAD/dataset-metadata.json"

cp "$KDIR/run_w3.py" "$PUSH/run_w3.py"
cp "$KDIR/run_wapr_kaggle.py" "$PUSH/run_wapr_kaggle.py"
sed "s/USERNAME/$USER/g" "$KDIR/kernel-metadata.json" > "$PUSH/kernel-metadata.json"

# 3. 上传数据集（已存在则更新版本）
echo "上传数据集..."
if ! /bin/sh -c "kaggle datasets status $USER/wapr-scenes" >/dev/null 2>&1; then
  /bin/sh -c "kaggle datasets create -p '$UPLOAD' --dir-mode zip"
else
  /bin/sh -c "kaggle datasets version -p '$UPLOAD' --dir-mode zip -m 'w3 update'"
fi

# 4. 推送内核（自动触发运行）
echo "推送内核..."
/bin/sh -c "kaggle kernels push -p '$PUSH'"

# 5. 等待完成
SLUG="$USER/w3-wapr"
for i in $(seq 1 90); do
  STATUS=$(/bin/sh -c "kaggle kernels status $SLUG" 2>/dev/null || true)
  echo "[$i] $STATUS"
  case "$STATUS" in
    *completed*|*failed*|*error*) break ;;
  esac
  sleep 60
done

# 6. 下载结果
echo "下载结果..."
mkdir -p "$ROOT/experiments/outputs/w3_kaggle"
/bin/sh -c "kaggle kernels output $SLUG -p '$ROOT/experiments/outputs/w3_kaggle' -w"
echo "完成。结果在 $ROOT/experiments/outputs/w3_kaggle"
