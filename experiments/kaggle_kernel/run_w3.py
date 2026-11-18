"""Kaggle 内核入口：装 WAPR → 解压场景 → 3 帧冒烟 → 全量两版深度 → 结果写到 /kaggle/working

设计要点（都是踩过的坑）：
  - 场景解压到 /kaggle/temp，不放 /kaggle/working —— 否则 400MB 原始数据会被当成产物下载
  - WAPR_CACHE_DIR 指到 /kaggle/temp —— 权重几个 G，混进产物会拖死下载
  - 先 3 帧冒烟，成功才跑全量；任一步失败都打印完整 traceback，不静默退出
  - 两版深度用 --tag 分开写文件，消融结果不会互相覆盖
"""
import os
import subprocess
import sys
import tarfile
import time
import traceback

DATA = "/kaggle/input/wapr-scenes"
TAR = f"{DATA}/wapr_scenes.tar.gz"
RUNNER = f"{DATA}/run_wapr_kaggle.py"
WORK = "/kaggle/temp/w3"
OUT = "/kaggle/working"
SCENES = f"{WORK}/scenes"

ENV = dict(os.environ)
ENV["WAPR_CACHE_DIR"] = "/kaggle/temp/wapr_cache"
ENV["PYTHONUNBUFFERED"] = "1"


def step(title, cmd, timeout=None):
    print("\n" + "=" * 70, flush=True)
    print(f"[step] {title}", flush=True)
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        rc = subprocess.run(cmd, env=ENV, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        print(f"[step] {title} -> 超时（>{timeout}s）", flush=True)
        return 124
    print(f"[step] {title} -> rc={rc}  {time.time() - t0:.0f}s", flush=True)
    return rc


def main():
    print(f"[env] python {sys.version.split()[0]}", flush=True)
    print(f"[env] cwd {os.getcwd()}", flush=True)
    for d in (WORK, OUT):
        os.makedirs(d, exist_ok=True)

    subprocess.run(["nvidia-smi"], env=ENV)  # 显卡信息进日志，方便事后核对

    # 1. 解压场景
    print(f"[data] {TAR} 存在？{os.path.exists(TAR)}", flush=True)
    if not os.path.isdir(f"{SCENES}/wapr_scenes"):
        print("[data] 解压中...", flush=True)
        t0 = time.time()
        with tarfile.open(TAR, "r:gz") as tf:
            tf.extractall(SCENES)
        print(f"[data] 解压完成 {time.time() - t0:.0f}s", flush=True)
    for v in ("wapr_scenes", "wapr_scenes_const"):
        n = len([p for p in os.listdir(f"{SCENES}/{v}") if p.startswith("seq_")])
        print(f"[data] {v}: {n} 条序列", flush=True)

    os.chdir(WORK)

    # 2. 装 WAPR
    if step("pip install wapr", [sys.executable, "-m", "pip", "install", "-q", "-U", "wapr"]) != 0:
        raise SystemExit("pip install wapr 失败")

    # 3. 预置模型权重（这一步会下几个 G 并编译 TensorRT，最慢也最容易出问题）
    rc = step("bootstrap core dinov2",
              [sys.executable, "-m", "wapr.bootstrap", "--feature", "core", "dinov2"])
    if rc != 0:
        print("[warn] 第一次 bootstrap 失败，改用完整组件再试一次", flush=True)
        rc = step("bootstrap 完整组件",
                  [sys.executable, "-m", "wapr.bootstrap",
                   "--feature", "core", "dinov2", "det2d", "sam2"])
        if rc != 0:
            raise SystemExit("bootstrap 失败，看上面的日志")

    # 4. 冒烟：3 帧
    rc = step("冒烟 3 帧", [sys.executable, RUNNER,
                          "--scenes", f"{SCENES}/wapr_scenes",
                          "--limit", "3", "--tag", "smoke", "--out", OUT])
    if rc != 0:
        raise SystemExit("冒烟失败，不跑全量（省 GPU 额度）")

    # 5. 全量：新版深度
    if step("全量 新版深度", [sys.executable, RUNNER,
                          "--scenes", f"{SCENES}/wapr_scenes",
                          "--tag", "new", "--out", OUT]) != 0:
        raise SystemExit("新版深度全量跑失败")

    # 6. 全量：常量深度（消融）
    if step("全量 常量深度", [sys.executable, RUNNER,
                          "--scenes", f"{SCENES}/wapr_scenes_const",
                          "--tag", "const", "--out", OUT]) != 0:
        raise SystemExit("常量深度全量跑失败")

    print("\n[kernel] 产物：", flush=True)
    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        print(f"  {f}  {os.path.getsize(p) / 1024:.1f} KB", flush=True)
    print("\nW3_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        print(f"\n[kernel] 中止：{e}", flush=True)
        raise
    except Exception:
        traceback.print_exc()
        print("\n[kernel] 未捕获异常，见上面 traceback", flush=True)
        raise
