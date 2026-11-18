"""Kaggle 内核主脚本：安装 WAPR → 跑新版深度 → 跑旧版深度（消融）→ 保存结果。"""
import os
import shutil
import subprocess
import sys

DATA_ROOT = "/kaggle/input"
OUT = "/kaggle/working"

# 1. 安装 WAPR 与所需组件（只需一次）
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wapr"], check=True)
subprocess.run([sys.executable, "-m", "wapr.bootstrap", "--feature", "core", "dinov2"], check=True)

# 2. 把运行脚本放到工作目录（从数据集里复制，数据集里带了一份）
src = f"{DATA_ROOT}/wapr-scenes/run_wapr_kaggle.py"
shutil.copyfile(src, f"{OUT}/run_wapr_kaggle.py")

# 3. 先跑 5 帧冒烟
subprocess.run([sys.executable, f"{OUT}/run_wapr_kaggle.py",
                "--scenes", f"{DATA_ROOT}/wapr-scenes/wapr_scenes", "--limit", "5"], check=True)

# 4. 全量新版
subprocess.run([sys.executable, f"{OUT}/run_wapr_kaggle.py",
                "--scenes", f"{DATA_ROOT}/wapr-scenes/wapr_scenes",
                "--out", f"{OUT}/new"], check=True)

# 5. 全量旧版（消融）
subprocess.run([sys.executable, f"{OUT}/run_wapr_kaggle.py",
                "--scenes", f"{DATA_ROOT}/wapr-scenes/wapr_scenes_const",
                "--out", f"{OUT}/const"], check=True)

print("W3_DONE")
