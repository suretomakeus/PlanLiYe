#!/usr/bin/env bash
# B2 全自动：配置锁 →(按需)打包数据/上传 → 推送内核(T4) → 自愈监控
# 前置 1：~/.kaggle/access_token 已存在（W3 已验证过）
# 前置 2：已生成 B1 深度（experiments/reconstruct/prepare_wapr_data.py --all，W3 跑过就有）
# 用法：bash experiments/kaggle_kernel/run_all_b2.sh
#       bash experiments/kaggle_kernel/run_all_b2.sh --rebuild-data   # 强制重建并上传数据集
# 配置锁 experiments/kaggle_kernel/b2_config.lock.json：
#   本地数据齐 + 两份入口脚本 md5 与锁一致 + 远端数据集存在 → 跳过数据重建/打包/上传，
#   不重复下、不重复传。改了任一入口脚本（指纹变了）会自动走完整重建，避免 v2 旧 runner 事故。
set -euo pipefail

ROOT="$HOME/projects/PlanLiYe"
KDIR="$ROOT/experiments/kaggle_kernel"
UP="$ROOT/experiments/kaggle_upload"
PUSH="$ROOT/experiments/kaggle_kernel_push"
DOWN="$ROOT/experiments/outputs/b2_kaggle"
LOCK="$KDIR/b2_config.lock.json"

USER_NAME="yeleewe"
DS="$USER_NAME/b2-foundationpose-data"
KN="$USER_NAME/b2-foundationpose-ref-view-mode-on-v5-instrument"

REBUILD=0
for a in "$@"; do
  if [ "$a" = "--rebuild-data" ]; then REBUILD=1; fi
done

REUSE=0
if [ "$REBUILD" = 0 ] && [ -f "$LOCK" ]; then
  if python "$ROOT/experiments/reconstruct/prepare_b2_data.py" --check >/dev/null 2>&1 \
     && python -c '
import hashlib, json, os, sys
root, lock = sys.argv[1], sys.argv[2]
fp = json.load(open(lock, encoding="utf-8"))["fingerprints"]
for rel, key in (("experiments/reconstruct/run_b2_foundationpose.py", "run_b2_foundationpose.py_md5"),
                 ("experiments/kaggle_kernel/run_b2.py", "run_b2.py_md5")):
    p = os.path.join(root, rel)
    if not os.path.isfile(p) or hashlib.md5(open(p, "rb").read()).hexdigest() != fp[key]:
        sys.exit(1)
' "$ROOT" "$LOCK" >/dev/null 2>&1 \
     && kaggle datasets files "$DS" >/dev/null 2>&1; then
    REUSE=1
  fi
fi

if [ "$REUSE" = 1 ]; then
  echo "== 1-3/6 配置未变：跳过数据重建/打包/上传（要强制重建加 --rebuild-data）=="
else
  echo "== 1/6 生成 B2 数据（参考视图转官方格式 + 测试帧整理）=="
  cd "$ROOT/experiments/reconstruct"
  python prepare_b2_data.py
  cd "$ROOT"

  echo "== 2/6 打包（tar.gz 一个文件，避免上千小文件传得慢）=="
  rm -rf "$UP" "$PUSH"
  mkdir -p "$UP" "$PUSH"
  tar -czf "$UP/b2_data.tar.gz" -C "$ROOT/experiments/outputs" b2_data
  cp "$ROOT/experiments/reconstruct/run_b2_foundationpose.py" "$UP/"
  cp "$KDIR/dataset-metadata-b2.json" "$UP/dataset-metadata.json"
  du -sh "$UP/b2_data.tar.gz"

  echo "== 3/6 上传数据集 =="
  if kaggle datasets files "$DS" >/dev/null 2>&1; then
    echo "数据集已存在，创建新版本"
    kaggle datasets version -p "$UP" -m "b2 update $(date +%m%d-%H%M)"
  else
    echo "新建数据集"
    kaggle datasets create -p "$UP"
  fi
fi

mkdir -p "$PUSH"

echo "== 4/6 本地强制预检（v3 教训：不通过就不推，别让 GPU 当调试器）=="
python "$KDIR/check_b2_preflight.py"

echo "== 5/6 推送内核（T4 + 联网；runner 随内核代码一起上传）=="
cp "$KDIR/run_b2.py" "$PUSH/"
cp "$ROOT/experiments/reconstruct/run_b2_foundationpose.py" "$PUSH/"
cp "$KDIR/kernel-metadata-b2.json" "$PUSH/kernel-metadata.json"
kaggle kernels push -p "$PUSH" --accelerator NvidiaTeslaT4

echo "== 6/6 自愈监控（终态自动拉日志/产物 → 诊断 → 瞬时错误自动重推）=="
echo "日志与状态：$DOWN/watch.log、diagnosis.md、STATUS.json"
exec python "$KDIR/watch_b2.py" --kernel "$KN" --out "$DOWN" --max-hours 6
