"""Kaggle 内核入口 B2：装 FoundationPose → 找数据 → NeRF+3 帧冒烟 → 全量 600 帧

沿用 W3（run_w3.py）踩坑后的骨架：数据路径自动搜、先冒烟后全量、逐步打印 rc 和耗时。

与 W3 不同的硬点（都是官方 README + 源码核实过的）：
  - mycpp 是硬依赖（estimater.cluster_poses）；官方 build_all.sh 会 cd /kaolin（Kaggle 没有）
    且没 set -e，CMake 失败也返回 0 —— 必须显式 cmake+make 并验证可导入。
  - 官方 model-free NeRF 还要 kaolin + mycuda；Kaggle 镜像 py3.13/torch2.11 大概率装不上，
    预检失败就走兜底：从 8 张参考视图 RGB-D 反投影融合出网格（不用给定 CAD）。
  - /kaggle/input 只读：参考视图先复制到 /kaggle/working/b2_work 再建模。
  - T4 是 sm_75，设 TORCH_CUDA_ARCH_LIST=7.5 省掉无关架构的编译时间。
  - 权重在 Google Drive（refiner 2023-10-28-18-33-37 / scorer 2024-01-11-20-02-45），
    用 gdown 整目录拉到 weights/。
  - pytorch3d / nvdiffrast 源码编译，必须 --no-build-isolation 才能看到已装 torch。
  - 若 NeRF 阶段 import kaolin 失败：按官方 README 它是 model-free 专用可选依赖，
    版本必须匹配 torch/CUDA，冒烟日志会直接暴露，届时再补对应版本。

实跑记录：v1（只读目录 + mycpp 未编译）→ v2（数据集里是旧版 runner，冒烟
argparse rc=2）→ v3：数据集与推送目录同步新版 runner + find_runner 版本校验。
失败就看日志改，不要盲跑全量。
"""
import os
import subprocess
import sys
import time
import traceback

DATA = "/kaggle/input"
WORK = "/kaggle/temp/b2"
OUT = "/kaggle/working"
REPO = "/kaggle/temp/FoundationPose"
HERE = os.path.dirname(os.path.abspath(__file__))

ENV = dict(os.environ)
ENV["PYTHONUNBUFFERED"] = "1"
ENV["HF_HOME"] = "/kaggle/temp/hf"
ENV["TORCH_CUDA_ARCH_LIST"] = "7.5"          # T4 = sm_75，只编这个架构
ENV["DEBIAN_FRONTEND"] = "noninteractive"


def _ls(d, n=20):
    try:
        return sorted(os.listdir(d))[:n]
    except Exception as e:
        return f"<{e}>"


def step(title, cmd, timeout=None, cwd=None):
    print("\n" + "=" * 70, flush=True)
    print(f"[step] {title}", flush=True)
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    try:
        rc = subprocess.run(cmd, env=ENV, timeout=timeout, cwd=cwd).returncode
    except subprocess.TimeoutExpired:
        print(f"[step] {title} -> 超时（>{timeout}s）", flush=True)
        return 124
    print(f"[step] {title} -> rc={rc}  {time.time()-t0:.0f}s", flush=True)
    return rc


def find_data():
    """在 /kaggle/input 下找含 ref_views/ob_0000001 的 b2_data 目录（tar 解开后层数不固定）。"""
    for base, dirs, _ in os.walk(DATA):
        if base[len(DATA):].count(os.sep) > 6:
            dirs[:] = []
            continue
        if os.path.isdir(os.path.join(base, "ref_views", "ob_0000001")) \
                and os.path.isdir(os.path.join(base, "test_scenes")):
            return base
    for base, dirs, _ in os.walk(DATA):
        if base[len(DATA):].count(os.sep) <= 3:
            print(f"[data] tree {base}: {sorted(dirs)[:8]}", flush=True)
    raise SystemExit("没找到 b2_data（应含 ref_views/ob_0000001 和 test_scenes/），看目录树")


def find_runner():
    """只接受 v4 修复版 runner（含全部四个指纹）。

    踩过的坑：
    - v2 ERROR：Kaggle script kernel 只保证 code_file 上传，find_runner 退而取
      数据集里那份**旧版**（无 --work/--mesh-mode），冒烟直接 argparse rc=2。
    - v3 白跑：v3 那版虽有 --work/--mesh-mode，却没有网格修复，造出 0.59 m
      假圆柱，跑完 600 帧才发现位置误差 22 cm。
    所以版本校验必须认到「修复版独有的指纹」，不能只认参数名。
    """
    markers = ("--mesh-mode", "--work", "zmed", "0.05 < ext < 0.25")
    candidates = []
    for p in (os.path.join(HERE, "run_b2_foundationpose.py"),
              os.path.join(os.getcwd(), "run_b2_foundationpose.py"),
              os.path.join(OUT, "run_b2_foundationpose.py")):
        if os.path.exists(p):
            candidates.append(p)
    for root in (HERE, OUT, DATA):
        if not os.path.isdir(root):
            continue
        for base, _, files in os.walk(root):
            if "run_b2_foundationpose.py" in files:
                p = os.path.join(base, "run_b2_foundationpose.py")
                if p not in candidates:
                    candidates.append(p)
    for p in candidates:
        try:
            with open(p, encoding="utf-8", errors="replace") as ff:
                txt = ff.read()
            missing = [m for m in markers if m not in txt]
        except OSError:
            missing = list(markers)
        ok = not missing
        print(f"[runner] 候选 {p} -> {'合格（v4 修复版）' if ok else f'缺 {missing}，跳过'}",
              flush=True)
        if ok:
            return p
    raise SystemExit("找不到 v4 修复版 run_b2_foundationpose.py（需含 zmed 与尺寸自检）。"
                     "请把 experiments/reconstruct/run_b2_foundationpose.py 同步进数据集"
                     "与内核推送目录后重新推送。")


def smoke_pose_check(out_dir):
    """冒烟 3 帧的位姿合理性闸门。

    v3 教训：网格尺寸错了，位姿平移整体偏到 22 cm，却一路跑完 600 帧才发现。
    器械距相机约 0.45 m，这里只拦「整体离谱」的情况；3 帧不通过就立刻停，
    不再白烧 45 分钟推理。"""
    import glob
    rows = []
    for f in sorted(glob.glob(os.path.join(out_dir, "ob_in_cam", "**", "*.txt"),
                              recursive=True)):
        try:
            nums = [float(x) for x in open(f, encoding="utf-8").read().split()]
            if len(nums) != 16:
                continue
            T = [nums[i * 4:(i + 1) * 4] for i in range(4)]
            d = sum(v * v for v in (T[0][3], T[1][3], T[2][3])) ** 0.5
            rows.append((os.path.basename(f), d))
            print(f"[gate] {os.path.basename(f)} |t|={d:.3f} m", flush=True)
        except (OSError, ValueError):
            continue
    if not rows:
        print("[gate] 冒烟没有产出位姿文件，判定失败", flush=True)
        return False
    good = all(0.20 < d < 1.00 for _, d in rows)
    print(f"[gate] 距离范围 {min(d for _, d in rows):.3f}–{max(d for _, d in rows):.3f} m "
          f"（器械应约 0.45 m）→ {'通过' if good else '异常，拒绝跑全量'}", flush=True)
    return good


def main():
    print(f"[env] python {sys.version.split()[0]}", flush=True)
    os.makedirs(WORK, exist_ok=True)
    subprocess.run(["nvidia-smi"], env=ENV)
    data = find_data()
    runner = find_runner()
    print(f"[data] b2_data = {data}", flush=True)
    print(f"[data] runner = {runner}", flush=True)

    # 1. 克隆官方仓库
    if not os.path.isdir(REPO):
        if step("git clone FoundationPose", [
                "git", "clone", "--depth", "1",
                "https://github.com/NVlabs/FoundationPose", REPO], timeout=900) != 0:
            raise SystemExit("clone 失败")

    # 2. 系统依赖：cmake 编译 mycpp/mycuda 用
    step("apt update", ["apt-get", "update", "-qq"], timeout=900)
    step("apt install build deps", [
        "apt-get", "install", "-y", "-qq", "--no-install-recommends",
        "build-essential", "cmake", "git", "pybind11-dev",
        "libboost-system-dev", "libboost-program-options-dev", "libeigen3-dev",
        "libglvnd-dev", "libglx-dev", "libopengl-dev",
        "libgl1-mesa-dev", "libglu1-mesa-dev", "libegl1-mesa-dev",
        "libgl1-mesa-dri",
    ], timeout=1800)
    # CUDA_HOME：Kaggle 镜像一般自带 /usr/local/cuda
    for cand in ("/usr/local/cuda", "/usr/local/cuda-12.4", "/usr/local/cuda-12.1"):
        if os.path.isdir(cand):
            ENV["CUDA_HOME"] = cand
            break
    ENV["PATH"] = ENV.get("CUDA_HOME", "/usr/local/cuda") + "/bin:" + ENV["PATH"]
    print(f"[env] CUDA_HOME={ENV.get('CUDA_HOME')}", flush=True)

    # 3. Python 依赖（保护 Kaggle 自带 torch：装完立刻验证 cuda 还在）
    if step("pip install requirements", [
            sys.executable, "-m", "pip", "install", "-q", "-r",
            os.path.join(REPO, "requirements.txt")], timeout=3600) != 0:
        raise SystemExit("requirements 安装失败")
    step("pip install gdown", [sys.executable, "-m", "pip", "install", "-q", "gdown"])
    rc = step("验证 torch+cuda", [sys.executable, "-c",
                                "import torch;print(torch.__version__, torch.cuda.is_available())"])
    if rc != 0:
        raise SystemExit("torch 被装坏了，看上面日志")

    # 4. 源码编译 pytorch3d / nvdiffrast（慢，各约 10–20 分钟）
    for name, url in (("pytorch3d", "git+https://github.com/facebookresearch/pytorch3d.git"),
                      ("nvdiffrast", "git+https://github.com/NVlabs/nvdiffrast.git")):
        if step(f"pip install {name}", [
                sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
                url], timeout=3600) != 0:
            raise SystemExit(f"{name} 编译失败（CUDA_HOME / arch 设置看上面）")

    # 5. 编译 mycpp（estimater.py 的 cluster_poses 必须用它，缺了推理直接崩）
    #    build_all.sh 不能直接用：① 它 cd /kaolin（硬编码路径，Kaggle 没有）
    #    ② 它没 set -e，CMake 失败也返回 0（上一轮就是这样被掩盖的）
    step("pip install pybind11", [sys.executable, "-m", "pip", "install", "-q", "pybind11"])
    mycpp_build = os.path.join(REPO, "mycpp", "build")
    if step("cmake+make mycpp", ["bash", "-c",
            f"cd {REPO}/mycpp && rm -rf build && mkdir -p build && cd build && "
            f"cmake .. -DCMAKE_BUILD_TYPE=Release "
            f"-DPYTHON_EXECUTABLE=$(which {sys.executable}) "
            f"-Dpybind11_DIR=$({sys.executable} -m pybind11 --cmakedir) && "
            f"make -j$(nproc)"], timeout=2400) != 0:
        raise SystemExit("mycpp 编译失败（看上面 CMake/make 报错）")
    if step("验证 mycpp 可导入", [sys.executable, "-c",
            f"import sys;sys.path.insert(0,'{mycpp_build}');import mycpp;"
            "print('mycpp ok', hasattr(mycpp,'cluster_poses'))"]) != 0:
        raise SystemExit("mycpp 编译产物不可用")
    # 把 build 目录加到后续所有子进程都能看见的位置
    ENV["PYTHONPATH"] = mycpp_build + os.pathsep + ENV.get("PYTHONPATH", "")

    # 5.5 官方 model-free 的额外依赖（kaolin + mycuda）。
    #  Kaggle 镜像是 py3.13 / torch 2.11+cu130，kaolin 大概率装不上；
    #  装不上就走兜底（从参考视图反投影重建网格），不阻塞 B2 出数字。
    step("kaolin 源码安装（best-effort）", ["bash", "-c",
         "cd /kaggle/temp && (git clone --depth 1 https://github.com/NVIDIAGameWorks/kaolin || true) "
         "&& cd kaolin && " + sys.executable + " -m pip install -q --no-build-isolation -e ."],
         timeout=1800)
    step("mycuda 编译（best-effort）", ["bash", "-c",
         f"cd {REPO}/bundlesdf/mycuda && {sys.executable} -m pip install -q --no-build-isolation -e ."],
         timeout=1800)
    deps_ok = step("预检 model-free 依赖", [sys.executable, "-c",
                   f"import sys;sys.path.insert(0,'{REPO}');"
                   "import kaolin;from bundlesdf.mycuda import common;"
                   "print('MODEL_FREE_DEPS_OK')"], timeout=300) == 0
    MESH_MODE = "official" if deps_ok else "refviews"
    print(f"[mesh] 建模路径 = {MESH_MODE}"
          + ("（官方 NeRF）" if deps_ok else "（参考视图反投影融合，kaolin/mycuda 不可用）"), flush=True)

    # 6. 权重（Google Drive 整目录 → weights/）
    if not os.path.isdir(os.path.join(REPO, "weights", "2023-10-28-18-33-37")):
        rc = step("gdown 权重", [
            sys.executable, "-m", "gdown", "--folder",
            "https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i",
            "-O", os.path.join(REPO, "weights")], timeout=3600)
        if rc != 0:
            raise SystemExit("权重下载失败（Drive 限流就手动传成 Kaggle 数据集再挂载）")

    WORK_B2 = os.path.join(OUT, "b2_work")
    common = [sys.executable, runner, "--data", data, "--out", OUT,
              "--work", WORK_B2, "--repo", REPO, "--mesh-mode", MESH_MODE]

    # 7. 冒烟：建模 + seq_00 前 3 帧
    if step("冒烟：建模 + 3 帧",
            common + ["--seqs", "seq_00", "--limit", "3"],
            timeout=7200, cwd=REPO) != 0:
        raise SystemExit("冒烟失败，不跑全量（省 GPU 额度）。看上面 traceback")

    # 7.5 位姿合理性闸门：3 帧就判断有没有系统性偏移，不等跑完 600 帧
    if not smoke_pose_check(OUT):
        raise SystemExit("冒烟位姿不合理（见 [gate] 输出），拒绝跑 600 帧，避免白烧 GPU")

    # 8. 全量 600 帧（网格已在 work 目录建好，--skip-nerf 复用）
    if step("全量 600 帧",
            common + ["--seqs", "all", "--skip-nerf"], timeout=20000, cwd=REPO) != 0:
        raise SystemExit("全量跑失败")

    print("\n[kernel] 产物：", flush=True)
    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        if os.path.isfile(p):
            print(f"  {f}  {os.path.getsize(p)/1024:.1f} KB", flush=True)
    print("\nB2_DONE", flush=True)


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
