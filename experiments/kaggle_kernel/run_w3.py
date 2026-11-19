"""Kaggle 内核入口：装 WAPR → 找数据 → 3 帧冒烟 → 全量两版深度 → 结果写到 /kaggle/working

都是踩过的坑，逐条对应：
  - 数据集里的 tar.gz 会被 Kaggle 自动解开且多套一层，路径不固定 → 自动搜，不写死
  - 权重几个 G 会落进 WAPR_CACHE_DIR → 指到 /kaggle/temp，不进产物
  - 默认后端是 TensorRT，缺引擎直接报错 → 强制 WAPR_BACKEND=torch（纯 PyTorch，不用编译）
  - 先 3 帧冒烟，通了才跑全量；否则停手，不白烧 GPU 额度
  - 两版深度用 --tag 分开写文件，消融不会互相覆盖
  - 每步打印返回码和耗时，失败打完整 traceback
"""
import os
import subprocess
import sys
import time
import traceback

DATA = "/kaggle/input"
WORK = "/kaggle/temp/w3"
OUT = "/kaggle/working"
HERE = os.path.dirname(os.path.abspath(__file__))

ENV = dict(os.environ)
ENV["WAPR_CACHE_DIR"] = "/kaggle/temp/wapr_cache"
ENV["WAPR_BACKEND"] = "torch"       # 不用 TensorRT，省掉编译引擎这一步
ENV["PYTHONUNBUFFERED"] = "1"
ENV["HF_HOME"] = "/kaggle/temp/hf"

SCENE_NAMES = ("wapr_scenes", "wapr_scenes_const")


def discover_scenes():
    """在 /kaggle/input 下找形如 <...>/wapr_scenes/seq_00 的目录。"""
    hits = {}
    if not os.path.isdir(DATA):
        return hits
    root_len = len(DATA)
    for base, dirs, _ in os.walk(DATA, topdown=True):
        if base[root_len:].count(os.sep) > 5:
            dirs[:] = []
            continue
        for name in list(dirs):
            if name in SCENE_NAMES and name not in hits:
                cand = os.path.join(base, name)
                if os.path.isdir(os.path.join(cand, "seq_00")):
                    hits[name] = cand
    return hits


def find_runner():
    """找 run_wapr_kaggle.py：跟内核脚本一起上传的优先，数据集里的只做兜底。"""
    tries = [os.path.join(HERE, "run_wapr_kaggle.py"),
             os.path.join(os.getcwd(), "run_wapr_kaggle.py"),
             os.path.join(OUT, "run_wapr_kaggle.py")]
    for p in tries:
        if os.path.exists(p):
            return p
    for root in (HERE, OUT, DATA):
        if not os.path.isdir(root):
            continue
        for base, _, files in os.walk(root):
            if "run_wapr_kaggle.py" in files:
                return os.path.join(base, "run_wapr_kaggle.py")
    print(f"[data] 找 runner 失败。HERE={HERE} cwd={os.getcwd()} OUT 里：{_ls(OUT)}", flush=True)
    raise SystemExit("找不到 run_wapr_kaggle.py（应随内核一起上传）")


def _ls(d, n=20):
    try:
        return sorted(os.listdir(d))[:n]
    except Exception as e:
        return f"<{e}>"


def step(title, cmd, timeout=None, extra_env=None):
    print("\n" + "=" * 70, flush=True)
    print(f"[step] {title}", flush=True)
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    env = dict(ENV)
    if extra_env:
        env.update(extra_env)
        print(f"[step] 环境覆盖：{extra_env}", flush=True)
    t0 = time.time()
    try:
        rc = subprocess.run(cmd, env=env, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        print(f"[step] {title} -> 超时（>{timeout}s）", flush=True)
        return 124
    print(f"[step] {title} -> rc={rc}  {time.time() - t0:.0f}s", flush=True)
    return rc


def main():
    print(f"[env] python {sys.version.split()[0]}", flush=True)
    print(f"[env] HERE={HERE}  cwd={os.getcwd()}", flush=True)
    print(f"[env] WAPR_BACKEND={ENV['WAPR_BACKEND']}  WAPR_CACHE_DIR={ENV['WAPR_CACHE_DIR']}", flush=True)
    for d in (WORK, OUT, ENV["WAPR_CACHE_DIR"], ENV["HF_HOME"]):
        os.makedirs(d, exist_ok=True)

    subprocess.run(["nvidia-smi"], env=ENV)

    # 1. 找数据
    print(f"[data] {DATA} 下有：{_ls(DATA)}", flush=True)
    scenes = discover_scenes()
    print(f"[data] 找到场景目录：{scenes}", flush=True)
    for v in SCENE_NAMES:
        if v not in scenes:
            for base, dirs, _ in os.walk(DATA):
                if base[len(DATA):].count(os.sep) <= 3:
                    print(f"[data] tree {base}: {sorted(dirs)[:8]}", flush=True)
            raise SystemExit(f"数据集没挂上或缺 {v}，看上面的目录树")
        n = len([p for p in os.listdir(scenes[v]) if p.startswith("seq_")])
        print(f"[data] {v}: {n} 条序列  {scenes[v]}", flush=True)

    runner = find_runner()
    print(f"[data] runner = {runner}", flush=True)
    os.chdir(WORK)

    # 2. 装 WAPR（依赖很轻，不会替换 Kaggle 自带 torch）
    if step("pip install wapr", [sys.executable, "-m", "pip", "install", "-q", "-U", "wapr"]) != 0:
        raise SystemExit("pip install wapr 失败")

    rc = step("确认 wapr 可导入", [sys.executable, "-c",
                               "import wapr, torch;print('wapr ok, torch', torch.__version__, "
                               "torch.cuda.is_available())"])
    if rc != 0:
        raise SystemExit("wapr 导入失败，看上面 traceback")

    # 3. 预下载位姿权重（约几 G；失败要单独看见，别混在推理里）
    if step("下载权重 wapr_sapr_wbps", [sys.executable, "-c",
                                   "from wapr.download_assets import check_and_fetch_pack;"
                                   "check_and_fetch_pack('wapr_sapr_wbps');print('weights ok')"],
            timeout=2400) != 0:
        raise SystemExit("权重下载失败")

    # 3.5 补 OpenGL 开发库：WAPR 第一次运行要用 CMake 现场编译渲染模块，
    # Kaggle 镜像里没有 GL 头文件，会报 Could NOT find OpenGL 直接失败。
    step("apt update", ["apt-get", "update", "-qq"], timeout=900, extra_env={"DEBIAN_FRONTEND": "noninteractive"})
    rc = step("apt install OpenGL 开发库", [
        "apt-get", "install", "-y", "-qq", "--no-install-recommends",
        "libglvnd-dev", "libglx-dev", "libopengl-dev",
        "libgl1-mesa-dev", "libglu1-mesa-dev", "libegl1-mesa-dev",
        "libgl1-mesa-dri",
    ], timeout=1800, extra_env={"DEBIAN_FRONTEND": "noninteractive"})
    if rc != 0:
        print("[warn] 装 OpenGL 开发库失败，后面渲染大概率还是编不过（继续往下试）", flush=True)

    # 3.6 打印 EGL 家底：编译过了但 eglGetDisplay 失败，通常是容器里没有 NVIDIA 的
    # EGL 入口文件（10_nvidia.json），glvnd 找不到任何厂商库。
    for probe in (
        ["sh", "-c", "ls -l /usr/share/glvnd/egl_vendor.d/ 2>&1"],
        ["sh", "-c", "ls -l /usr/lib/x86_64-linux-gnu/libEGL* 2>&1 | head -20"],
        ["sh", "-c", "cat /proc/driver/nvidia/version 2>&1 | head -3"],
    ):
        step("探测 " + " ".join(probe[2:]), probe)

    smoke = [sys.executable, runner, "--scenes", scenes["wapr_scenes"],
             "--limit", "3", "--tag", "smoke", "--out", OUT]

    def try_smoke(label, env_over, timeout=1800):
        return step(f"冒烟 3 帧 {label}", smoke, timeout=timeout, extra_env=env_over)

    # 4. 冒烟：几条路依次试，第一条通了就用它跑全量
    renderer_env = {}
    ok = False

    nv_json = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
    nv_lib = "/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"

    # 路线 A：装上显卡厂商自己的 GL/EGL 用户态库。
    # Kaggle 镜像只挂了内核模块，/usr/lib 下只有 Mesa 的软件实现，
    # 软件实现最高 GLSL 4.50，而 WAPR 要 4.60（实测报错），所以必须走真显卡。
    if not os.path.exists(nv_lib):
        for pkg in ("libnvidia-gl-580", "libnvidia-gl-580-server",
                    "libnvidia-gl-570", "libnvidia-gl-570-server", "libnvidia-gl-550"):
            rc = step(f"apt install {pkg}", [
                "apt-get", "install", "-y", "-qq", "--no-install-recommends", pkg,
            ], timeout=1800, extra_env={"DEBIAN_FRONTEND": "noninteractive"})
            if os.path.exists(nv_lib):
                print(f"[egl] {pkg} 装后出现了 {nv_lib}", flush=True)
                break
            print(f"[egl] {pkg} 没带来 libEGL_nvidia（rc={rc}），换下一个", flush=True)

    if os.path.exists(nv_lib):
        if os.path.exists(nv_json):
            if try_smoke("(ogl + 显卡 EGL)", {}) == 0:
                renderer_env = {}
                ok = True
        else:
            own = "/kaggle/temp/egl/10_nvidia.json"
            os.makedirs(os.path.dirname(own), exist_ok=True)
            with open(own, "w") as f:
                f.write('{"file_format_version":"1.0.0","ICD":{"library_path":"%s"}}' % nv_lib)
            print(f"[egl] 自己写了一份 {own} 指向 {nv_lib}", flush=True)
            if try_smoke("(ogl + 自造 nvidia EGL 入口)",
                         {"__EGL_VENDOR_LIBRARY_FILENAMES": own}) == 0:
                renderer_env = {"__EGL_VENDOR_LIBRARY_FILENAMES": own}
                ok = True
    else:
        print("[egl] 镜像里始终没有 libEGL_nvidia，跳过真显卡渲染", flush=True)

    # 路线 C：nvdiffrast，RasterizeCudaContext 是纯 CUDA 光栅化，完全不需要 OpenGL。
    # 上次失败是 pip 的构建隔离里看不到 torch，加 --no-build-isolation 即可。
    if not ok:
        print("[warn] 真显卡 GL 走不通，改用 nvdiffrast（纯 CUDA 光栅化）", flush=True)
        rc = step("pip install nvdiffrast (git, no build isolation)",
                  [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
                   "git+https://github.com/NVlabs/nvdiffrast"], timeout=2400)
        if rc == 0:
            env_c = {"WAPR_RENDERER": "nvdiffrast"}
            if try_smoke("(nvdiffrast)", env_c) == 0:
                renderer_env = env_c
                ok = True

    if not ok:
        raise SystemExit("渲染方案都冒烟失败，看上面 traceback（不跑全量，省 GPU 额度）")
    print(f"[renderer] 采用：{renderer_env or '默认 ogl + 显卡 EGL'}", flush=True)
    ENV.update(renderer_env)  # 后面全量沿用冒烟里跑通的那条路

    # 5. 全量：沿轴深度（主实验）
    if step("全量 沿轴深度", [sys.executable, runner,
                          "--scenes", scenes["wapr_scenes"],
                          "--tag", "new", "--out", OUT], timeout=20000) != 0:
        raise SystemExit("沿轴深度全量跑失败")

    # 6. 全量：常量深度（消融）
    if step("全量 常量深度", [sys.executable, runner,
                          "--scenes", scenes["wapr_scenes_const"],
                          "--tag", "const", "--out", OUT], timeout=20000) != 0:
        raise SystemExit("常量深度全量跑失败")

    print("\n[kernel] 产物：", flush=True)
    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        if os.path.isfile(p):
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
