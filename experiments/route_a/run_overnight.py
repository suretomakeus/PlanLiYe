#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_overnight.py — 服务器端常驻 Colab Pro 自动化总控（断点续跑 + 断线自动重连 + 跑完自动停卡）

设计原则：
  1) 本脚本运行在 Linux 控制机上，完全不消耗 AI 额度，支持随时 Ctrl-C/重启后断点续跑。
  2) 任何一步（Stage 1 渲染 / Stage 2 SAM 2 / Stage 3A FoundationPose 编译与推理）
     都按序列或条件落盘到服务器，Colab 断线后自动重建会话、恢复缓存并继续未完成部分。
  3) 无论成功还是失败，finally 中强制执行 `colab stop -s routea`，绝不白烧 compute units。
  4) GPU 阶段结束后，在服务器本地 CPU 自动完成 Stage 3B (升级 M) + Stage 4 (OSATS 打分) + 最终报告。
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENV_PY = Path("/root/workspace/capstone/.venv_route_a/bin/python")
COLAB_BIN = Path("/root/workspace/capstone/.venv_route_a/bin/colab")
CACHE_DIR = Path("/root/workspace/capstone/.colab_cache")
OUT_ROOT = ROOT / "experiments" / "outputs_route_a"
LOG_FILE = OUT_ROOT / "overnight.log"
STATUS_FILE = OUT_ROOT / "overnight_status.json"
SESSION = "routea"

ALL_SEQS = ["seq_00", "seq_01", "seq_02", "seq_03", "seq_04", "seq_05"]
B2_CONDS = ["clean", "occlude40", "noise20"]


def log(msg: str) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_status(stage: str, detail: str, extra: dict = None) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    data = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": stage,
        "detail": detail,
    }
    if extra:
        data.update(extra)
    STATUS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_local(cmd: list[str], env: dict = None, check: bool = True, timeout: int = 3600) -> subprocess.CompletedProcess:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    p = subprocess.run(cmd, env=merged_env, text=True, capture_output=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"Local cmd failed (rc={p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    return p


def colab_sessions_text() -> str:
    p = run_local([str(COLAB_BIN), "sessions"], check=False, timeout=60)
    return (p.stdout or "") + (p.stderr or "")


def stop_colab_session() -> None:
    try:
        txt = colab_sessions_text()
        if f"[{SESSION}]" in txt:
            log(f"Stopping Colab session '{SESSION}' to preserve compute units...")
            run_local([str(COLAB_BIN), "stop", "-s", SESSION], check=False, timeout=90)
    except Exception as e:
        log(f"Warning during colab stop: {e}")


def check_ssh_alive() -> bool:
    try:
        p = run_local([str(COLAB_BIN), "ssh", "-s", SESSION, "--", "echo COLAB_ALIVE"], check=False, timeout=45)
        return p.returncode == 0 and "COLAB_ALIVE" in (p.stdout or "")
    except Exception:
        return False


_SESSION_SYNCED = False


def ensure_colab_session(preferred_gpus=("T4", "L4", "A100", "G4")) -> str:
    """确保 routea 会话可用；若断线或失效则自动重建并同步代码与缓存。"""
    global _SESSION_SYNCED
    txt = colab_sessions_text()
    if f"[{SESSION}]" in txt and check_ssh_alive():
        if not _SESSION_SYNCED:
            sync_repo_to_colab()
            _SESSION_SYNCED = True
        return txt

    _SESSION_SYNCED = False
    if f"[{SESSION}]" in txt:
        log("Existing Colab session unresponsive, stopping and recreating...")
        stop_colab_session()
        time.sleep(3)

    env = {"COLAB_CLI_RETRY_BACKOFF": "2"}
    last_err = ""
    for round_idx in range(6):
        for gpu in preferred_gpus:
            log(f"Requesting Colab session '{SESSION}' with --gpu {gpu} (attempt {round_idx + 1})...")
            p = run_local([str(COLAB_BIN), "new", "-s", SESSION, "--gpu", gpu], env=env, check=False, timeout=180)
            if p.returncode == 0 and check_ssh_alive():
                st = colab_sessions_text()
                log(f"Colab session READY: {st.strip()}")
                sync_repo_to_colab()
                _SESSION_SYNCED = True
                return st
            last_err = (p.stderr or p.stdout or "")[-600:]
            log(f"Failed --gpu {gpu}: {last_err}")
            stop_colab_session()
        time.sleep(20)
    raise RuntimeError(f"Unable to allocate Colab GPU after retries. Last error:\n{last_err}")


def colab_ssh(remote_cmd: str, timeout: int = 3600, stream_tag: str = "") -> str:
    """通过 SSH 在 Colab 上执行命令，掉线或 429 占用自动重连/重试。"""
    for attempt in range(4):
        ensure_colab_session()
        wrapped = f"bash -lc {shlex.quote('set -e; ' + remote_cmd)}"
        log(f"[remote:{stream_tag or 'cmd'}] {remote_cmd[:180]}{'...' if len(remote_cmd) > 180 else ''}")
        proc = subprocess.Popen(
            [str(COLAB_BIN), "ssh", "-s", SESSION, "--", wrapped],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines = []
        t0 = time.time()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                s = line.rstrip("\n")
                lines.append(s)
                if len(lines) <= 40 or any(k in s for k in ("[hb]", "[vos]", "[done]", "[align-v5]", "[gate]", "[refmesh]", "[prep]", "[infer]", "ERROR", "FAIL", "Traceback")):
                    log(f"  | {s}")
                if time.time() - t0 > timeout:
                    proc.kill()
                    raise TimeoutError(f"Remote command timed out after {timeout}s")
            rc = proc.wait(timeout=60)
        except Exception:
            proc.kill()
            raise

        out_text = "\n".join(lines)
        if rc == 0:
            return out_text
        if "Already-active SSH session" in out_text or "HTTP 429" in out_text:
            log("SSH HTTP 429 (previous SSH session still closing), waiting 6s on same VM...")
            time.sleep(6)
            continue
        if rc == 255 or not check_ssh_alive():
            log(f"SSH connection dropped (rc={rc}), reconnecting and retrying...")
            stop_colab_session()
            time.sleep(3)
            continue
        raise RuntimeError(f"Remote cmd failed (rc={rc}):\n{out_text[-2500:]}")
    raise RuntimeError("Remote command failed after retries")


def colab_upload(local_path: Path, remote_path: str) -> None:
    size = local_path.stat().st_size
    chunk_bytes = 15 * 1024 * 1024
    if size > chunk_bytes:
        tmp_dir = Path(f"/tmp/upload_chunks_{os.getpid()}")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        part_names = []
        try:
            with open(local_path, "rb") as src:
                idx = 0
                while True:
                    buf = src.read(chunk_bytes)
                    if not buf:
                        break
                    part_local = tmp_dir / f"part_{idx:03d}"
                    part_local.write_bytes(buf)
                    part_remote = f"{remote_path}.part_{idx:03d}"
                    colab_upload(part_local, part_remote)
                    part_names.append(part_remote)
                    idx += 1
            colab_ssh(
                f"cat {' '.join(shlex.quote(p) for p in part_names)} > {shlex.quote(remote_path)} && "
                f"rm -f {' '.join(shlex.quote(p) for p in part_names)}",
                timeout=300, stream_tag="merge-upload",
            )
            return
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)

    for attempt in range(3):
        ensure_colab_session()
        p = run_local([str(COLAB_BIN), "upload", "-s", SESSION, str(local_path), remote_path], check=False, timeout=600)
        if p.returncode == 0:
            return
        log(f"Upload failed ({p.stderr[-300:]}), retrying after session check...")
        if not check_ssh_alive():
            stop_colab_session()
        time.sleep(3)
    raise RuntimeError(f"Failed to upload {local_path} -> {remote_path}")


def colab_download(remote_path: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        ensure_colab_session()
        p = run_local([str(COLAB_BIN), "download", "-s", SESSION, remote_path, str(local_path)], check=False, timeout=900)
        if p.returncode == 0 and local_path.exists() and local_path.stat().st_size > 0:
            return
        log(f"Download failed ({p.stderr[-300:]}), retrying...")
        if not check_ssh_alive():
            stop_colab_session()
    raise RuntimeError(f"Failed to download {remote_path} -> {local_path}")


def sync_repo_to_colab() -> None:
    """在 Colab /content/PlanLiYe 准备仓库并同步服务器最新 experiments/route_a/*.py。"""
    tar_path = Path("/tmp/route_a_code.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        for pyf in sorted((ROOT / "experiments" / "route_a").glob("*.py")):
            tf.add(pyf, arcname=f"experiments/route_a/{pyf.name}")

    # 直接用 ssh 确保 clone 完成，然后 upload route_a 脚本压缩包
    wrapped = (
        "bash -lc 'set -e; "
        "if [ ! -d /content/PlanLiYe/.git ]; then "
        "git clone --depth 1 https://github.com/suretomakeus/PlanLiYe.git /content/PlanLiYe; "
        "fi; mkdir -p /content/PlanLiYe/experiments/route_a'"
    )
    run_local([str(COLAB_BIN), "ssh", "-s", SESSION, "--", wrapped], timeout=600)
    run_local([str(COLAB_BIN), "upload", "-s", SESSION, str(tar_path), "/content/route_a_code.tar.gz"], timeout=300)
    run_local([str(COLAB_BIN), "ssh", "-s", SESSION, "--", "tar xzf /content/route_a_code.tar.gz -C /content/PlanLiYe"], timeout=120)
    time.sleep(2)
    log("Synced PlanLiYe + experiments/route_a/*.py to Colab VM")


def push_stage1_to_colab_if_missing() -> None:
    chk = run_local([str(COLAB_BIN), "ssh", "-s", SESSION, "--",
                     "bash -lc 'test -f /content/PlanLiYe/data/v6/seq_05/_DONE.json && echo PRESENT || echo MISSING'"],
                    check=False, timeout=60)
    if "PRESENT" in (chk.stdout or ""):
        return
    tar_s1 = Path("/tmp/stage1_out.tar.gz")
    if not tar_s1.exists():
        with tarfile.open(tar_s1, "w:gz") as tf:
            tf.add(ROOT / "data" / "v6", arcname="data/v6")
            tf.add(ROOT / "data" / "v6_depth", arcname="data/v6_depth")
    log("Uploading cached Stage 1 v6 dataset to fresh Colab VM...")
    colab_upload(tar_s1, "/content/stage1_out.tar.gz")
    colab_ssh("tar xzf /content/stage1_out.tar.gz -C /content/PlanLiYe", timeout=300, stream_tag="restore-s1")


def push_stage2_to_colab_if_missing() -> None:
    chk = run_local([str(COLAB_BIN), "ssh", "-s", SESSION, "--",
                     "bash -lc 'test -f /content/PlanLiYe/experiments/outputs_route_a/stage2_vos/vos_benchmark.json && echo PRESENT || echo MISSING'"],
                    check=False, timeout=60)
    if "PRESENT" in (chk.stdout or ""):
        return
    tar_s2 = Path("/tmp/stage2_out.tar.gz")
    if not tar_s2.exists():
        with tarfile.open(tar_s2, "w:gz") as tf:
            tf.add(OUT_ROOT / "stage2_vos", arcname="experiments/outputs_route_a/stage2_vos")
    log("Uploading cached Stage 2 SAM 2 masks to fresh Colab VM...")
    colab_upload(tar_s2, "/content/stage2_out.tar.gz")
    colab_ssh("tar xzf /content/stage2_out.tar.gz -C /content/PlanLiYe", timeout=300, stream_tag="restore-s2")


def stage1_collect_v6() -> None:
    done_flag = ROOT / "data" / "v6" / "_STAGE1_DONE.json"
    if done_flag.exists():
        log("Stage 1 already complete on server, skipping.")
        return
    save_status("stage1", "Rendering v6 parameterized trajectories on Colab GPU")
    colab_ssh(
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libosmesa6 >/dev/null && "
        "pip install -q trimesh pyrender PyOpenGL imageio imageio-ffmpeg && "
        "cd /content/PlanLiYe && "
        "python3 experiments/route_a/collect_data_v6.py --renderer pyrender --verify-v5-alignment && "
        "python3 experiments/route_a/collect_data_v6.py --renderer pyrender && "
        "tar czf /content/stage1_out.tar.gz data/v6 data/v6_depth experiments/outputs_route_a/stage1_preview",
        timeout=1800,
        stream_tag="stage1",
    )
    tar_local = Path("/tmp/stage1_out.tar.gz")
    colab_download( "/content/stage1_out.tar.gz", tar_local)
    with tarfile.open(tar_local, "r:gz") as tf:
        tf.extractall(ROOT)
    done_flag.write_text(json.dumps({"done": True, "at": datetime.now().isoformat()}), encoding="utf-8")
    log("Stage 1 downloaded and verified on server!")


def stage2_sam2_vos() -> None:
    done_flag = OUT_ROOT / "stage2_vos" / "_STAGE2_DONE.json"
    if done_flag.exists():
        log("Stage 2 already complete on server, skipping.")
        return
    save_status("stage2", "Running SAM 2.1 video segmentation benchmark on Colab GPU (per-condition)")
    push_stage1_to_colab_if_missing()
    colab_ssh(
        "python3 -c 'import sam2' 2>/dev/null || "
        "pip install -q git+https://github.com/facebookresearch/sam2.git hydra-core iopath",
        timeout=900, stream_tag="stage2-deps",
    )

    jobs = [
        ("v6", "clean"),
        ("v6", "noise20"),
        ("v6", "blur5"),
        ("v6", "occlude40"),
        ("v5", "noise20"),
    ]
    for ds, cond in jobs:
        cond_sync = OUT_ROOT / "stage2_vos" / ds / cond / "_COND_SYNCED.json"
        if cond_sync.exists():
            log(f"[skip] Stage 2 {ds}/{cond} already synced on server.")
            continue
        save_status("stage2", f"Running SAM 2.1 on {ds}/{cond}")
        push_stage1_to_colab_if_missing()
        if ds == "v6":
            cmd_arg = f"--v6-conditions {cond}"
        else:
            cmd_arg = "--v6-conditions '' --compare-v5-noise20"
        extra_tar = f"experiments/outputs_route_a/stage2_vos/{ds}/occlude40_rgb" if cond == "occlude40" else ""
        colab_ssh(
            "python3 -c 'import sam2' 2>/dev/null || "
            "pip install -q git+https://github.com/facebookresearch/sam2.git hydra-core iopath && "
            f"cd /content/PlanLiYe && "
            f"python3 experiments/route_a/segment_vos.py {cmd_arg} --model-size small --ckpt-dir /content/sam2_ckpts && "
            f"tar czf /content/stage2_{ds}_{cond}.tar.gz "
            f"experiments/outputs_route_a/stage2_vos/{ds}/{cond} {extra_tar} "
            f"experiments/outputs_route_a/stage2_vos/vos_benchmark.json "
            f"experiments/outputs_route_a/stage2_vos/vos_benchmark.md "
            f"experiments/outputs_route_a/stage2_vos/vos_comparison.png",
            timeout=1800,
            stream_tag=f"stage2-{ds}-{cond}",
        )
        tar_local = Path(f"/tmp/stage2_{ds}_{cond}.tar.gz")
        colab_download(f"/content/stage2_{ds}_{cond}.tar.gz", tar_local)
        with tarfile.open(tar_local, "r:gz") as tf:
            tf.extractall(ROOT)
        cond_sync.parent.mkdir(parents=True, exist_ok=True)
        cond_sync.write_text(json.dumps({"ds": ds, "cond": cond, "at": datetime.now().isoformat()}), encoding="utf-8")
        log(f"[sync] Stage 2 {ds}/{cond} synced to server!")

    done_flag.write_text(json.dumps({"done": True, "at": datetime.now().isoformat()}), encoding="utf-8")
    log("Stage 2 SAM 2 masks & benchmark downloaded to server!")


def ensure_foundationpose_on_colab() -> None:
    """编译安装 FoundationPose + pytorch3d + nvdiffrast + mycpp + 权重（支持服务器缓存恢复）。"""
    chk = run_local([str(COLAB_BIN), "ssh", "-s", SESSION, "--",
                     "bash -lc 'test -f /content/FP_READY && echo FP_OK || echo FP_NEED'"],
                    check=False, timeout=60)
    if "FP_OK" in (chk.stdout or ""):
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # 探测远端 Python + CUDA 架构标签
    probe = colab_ssh(
        "python3 -c \"import sys,torch; c=torch.cuda.get_device_capability(0); "
        "print(f'py{sys.version_info.major}{sys.version_info.minor}_torch{torch.__version__.split(\\\"+\\\")[0]}_sm{c[0]}{c[1]}')\"",
        timeout=120, stream_tag="fp-probe",
    )
    env_key = probe.strip().splitlines()[-1].strip()
    cache_tar = CACHE_DIR / f"fp_slim_{env_key}.tar.gz"

    push_stage1_to_colab_if_missing()
    push_stage2_to_colab_if_missing()

    if cache_tar.exists():
        log(f"Found server FoundationPose build cache {cache_tar.name}, restoring to Colab...")
        colab_upload(cache_tar, "/content/fp_slim.tar.gz")
        colab_ssh(
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "
            "libboost-system-dev libboost-program-options-dev libeigen3-dev libglvnd-dev libgl1-mesa-dev libegl1-mesa-dev >/dev/null && "
            "if [ ! -d /content/FoundationPose/.git ]; then git clone --depth 1 https://github.com/NVlabs/FoundationPose /content/FoundationPose; fi && "
            "tar xzf /content/fp_slim.tar.gz -C /content && "
            "grep -viE '^(torch|torchvision|torchaudio|nvidia-)' /content/FoundationPose/requirements.txt > /tmp/fp_reqs.txt || true && "
            "pip install -q -r /tmp/fp_reqs.txt && "
            "pip install -q gdown pybind11 open3d trimesh imageio scipy PyYAML scikit-learn && "
            "pip install -q --no-deps --force-reinstall /content/fp_wheels/*.whl && "
            "if [ ! -d /content/FoundationPose/weights/2023-10-28-18-33-37 ]; then "
            "gdown --folder 'https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i' -O /content/FoundationPose/weights; fi && "
            "PYTHONPATH=/content/FoundationPose/mycpp/build:/content/FoundationPose python3 -c "
            "\"import open3d, trimesh, pytorch3d, nvdiffrast.torch as dr, mycpp, estimater; print('FP_RESTORE_OK')\" && "
            "touch /content/FP_READY",
            timeout=1200, stream_tag="fp-restore",
        )
        return

    save_status("stage3a_build", f"Building FoundationPose on Colab ({env_key})")
    build_script = r"""
set -e
export DEBIAN_FRONTEND=noninteractive
export MAX_JOBS=$(nproc)
for cand in /usr/local/cuda /usr/local/cuda-13.0 /usr/local/cuda-12.4 /usr/local/cuda-12.1; do
  if [ -d "$cand" ]; then export CUDA_HOME="$cand"; break; fi
done
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export FORCE_CUDA=1
ARCH=$(python3 -c "import torch; c=torch.cuda.get_device_capability(0); print(f'{c[0]}.{c[1]}')")
export TORCH_CUDA_ARCH_LIST="$ARCH"
echo "[fp-build] CUDA_HOME=$CUDA_HOME nvcc=$(which nvcc || echo missing) TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST MAX_JOBS=$MAX_JOBS"

apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  build-essential cmake git ninja-build pybind11-dev \
  libboost-system-dev libboost-program-options-dev libeigen3-dev \
  libglvnd-dev libglx-dev libopengl-dev libgl1-mesa-dev libglu1-mesa-dev libegl1-mesa-dev >/dev/null

if [ ! -d /content/FoundationPose/.git ]; then
  git clone --depth 1 https://github.com/NVlabs/FoundationPose /content/FoundationPose
fi

# 过滤 requirements.txt 防止覆盖 Colab 自带 torch/cuda
grep -viE '^(torch|torchvision|torchaudio|nvidia-)' /content/FoundationPose/requirements.txt > /tmp/fp_reqs.txt || true
pip install -q -r /tmp/fp_reqs.txt
pip install -q gdown pybind11 open3d trimesh imageio scipy PyYAML scikit-learn ninja wheel setuptools fvcore iopath

# 验证 torch+cuda 正常
python3 -c "import torch; assert torch.cuda.is_available(); print('torch ok:', torch.__version__)"

mkdir -p /content/fp_wheels
# PyTorch 2.14 要求 C++20；FoundationPose 全部 GPU 光栅化走 nvdiffrast，pytorch3d 仅用于 transforms/结构导入。
rm -rf /tmp/pytorch3d && git clone --depth 1 https://github.com/facebookresearch/pytorch3d.git /tmp/pytorch3d
sed -i 's/c++17/c++20/g; s/c++14/c++20/g' /tmp/pytorch3d/setup.py
if ! CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 pip wheel --no-build-isolation --no-deps -v -w /content/fp_wheels /tmp/pytorch3d >/tmp/p3d.log 2>&1; then
  echo "[fp-build] pytorch3d C++20 CPU build failed, errors:"
  grep -iE "error:|fatal" /tmp/p3d.log | head -n 30 || true
  echo "[fp-build] falling back to pure-Python pytorch3d (nvdiffrast handles all CUDA rendering)"
  python3 -c '
p = "/tmp/pytorch3d/setup.py"
txt = open(p).read().replace("ext_modules=get_extensions()", "ext_modules=[]")
open(p, "w").write(txt)
'
  touch /tmp/pytorch3d/pytorch3d/_C.py
  pip wheel --no-build-isolation --no-deps -w /content/fp_wheels /tmp/pytorch3d
fi

if ! pip wheel --no-build-isolation --no-deps -v -w /content/fp_wheels "git+https://github.com/NVlabs/nvdiffrast.git" >/tmp/nvdr.log 2>&1; then
  grep -iE "error:|fatal" /tmp/nvdr.log | head -n 40 || tail -n 80 /tmp/nvdr.log
  exit 1
fi
pip install -q --no-deps /content/fp_wheels/pytorch3d*.whl /content/fp_wheels/nvdiffrast*.whl
python3 -c "import torch, pytorch3d, pytorch3d.transforms, pytorch3d.renderer, nvdiffrast.torch as dr; ctx = dr.RasterizeCudaContext(); print('p3d & nvdr cuda ok')"

# 编译 mycpp
cd /content/FoundationPose/mycpp
rm -rf build && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DPYTHON_EXECUTABLE=$(which python3) \
  -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)
make -j$(nproc)
PYTHONPATH=/content/FoundationPose/mycpp/build python3 -c "import mycpp; assert hasattr(mycpp, 'cluster_poses'); print('mycpp ok')"

# 下载 FoundationPose 权重
if [ ! -d /content/FoundationPose/weights/2023-10-28-18-33-37 ]; then
  gdown --folder "https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i" -O /content/FoundationPose/weights
fi

cd /content
tar czf /content/fp_slim.tar.gz fp_wheels FoundationPose/mycpp/build/*.so
touch /content/FP_READY
echo "FP_BUILD_COMPLETE"
"""
    colab_ssh(build_script, timeout=3600, stream_tag="fp-build")
    try:
        colab_download("/content/fp_slim.tar.gz", cache_tar)
        log(f"Saved FoundationPose slim cache → {cache_tar}")
    except Exception as e:
        log(f"Warning: failed to download fp_slim (non-fatal): {e}")


def stage3a_foundationpose() -> None:
    ensure_foundationpose_on_colab()
    push_stage1_to_colab_if_missing()
    push_stage2_to_colab_if_missing()

    # 在 Colab 上准备三档同步测试输入（clean / occlude40 / noise20）
    save_status("stage3a_prep", "Preparing synchronized B2 inputs (clean, occlude40, noise20)")
    colab_ssh(
        "cd /content/PlanLiYe && python3 experiments/route_a/prepare_b2_v6.py --conditions clean,occlude40,noise20",
        timeout=1200, stream_tag="b2-prep",
    )

    # 先跑 3 帧冒烟 + 位姿合理性门禁
    smoke_done = OUT_ROOT / "stage3_b2" / "_SMOKE_OK.json"
    if not smoke_done.exists():
        save_status("stage3a_smoke", "Running 3-frame FoundationPose smoke gate on clean/seq_00")
        colab_ssh(
            "cd /content/PlanLiYe && PYTHONPATH=/content/FoundationPose/mycpp/build:/content/FoundationPose "
            "python3 experiments/route_a/run_b2_resumable.py "
            "--data /content/PlanLiYe/experiments/outputs_route_a/b2_v6_data/clean "
            "--out /content/PlanLiYe/experiments/outputs_route_a/stage3_b2_smoke "
            "--work /content/b2_work --repo /content/FoundationPose "
            "--seqs seq_00 --limit 3 --smoke-gate",
            timeout=900, stream_tag="b2-smoke",
        )
        smoke_done.parent.mkdir(parents=True, exist_ok=True)
        smoke_done.write_text(json.dumps({"ok": True}), encoding="utf-8")

    # 按 (condition, seq) 逐条跑并立刻同步回服务器，最多丢失 1 条序列
    for cond in B2_CONDS:
        cond_local = OUT_ROOT / "stage3_b2" / cond
        cond_local.mkdir(parents=True, exist_ok=True)
        for seq in ALL_SEQS:
            seq_done = cond_local / f"_DONE_{seq}.json"
            pose_dir_local = cond_local / "ob_in_cam" / seq
            if seq_done.exists() and len(list(pose_dir_local.glob("frame_*.txt"))) == 100:
                log(f"[skip] Stage 3A {cond}/{seq} already cached on server (100/100)")
                continue

            save_status("stage3a_infer", f"Running FoundationPose {cond}/{seq} (resumable)")
            ensure_foundationpose_on_colab()
            push_stage1_to_colab_if_missing()
            push_stage2_to_colab_if_missing()
            colab_ssh(
                f"cd /content/PlanLiYe && "
                f"if [ ! -f /content/PlanLiYe/experiments/outputs_route_a/b2_v6_data/{cond}/_PREP_DONE.json ]; then "
                f"python3 experiments/route_a/prepare_b2_v6.py --conditions {cond}; fi && "
                f"PYTHONPATH=/content/FoundationPose/mycpp/build:/content/FoundationPose "
                f"python3 experiments/route_a/run_b2_resumable.py "
                f"--data /content/PlanLiYe/experiments/outputs_route_a/b2_v6_data/{cond} "
                f"--out /content/PlanLiYe/experiments/outputs_route_a/stage3_b2/{cond} "
                f"--work /content/b2_work --repo /content/FoundationPose "
                f"--seqs {seq} && "
                f"cd /content/PlanLiYe/experiments/outputs_route_a/stage3_b2/{cond} && "
                f"tar czf /content/b2_{cond}_{seq}.tar.gz ob_in_cam/{seq} b2_frames.csv b2_run.json",
                timeout=2400,
                stream_tag=f"b2-{cond}-{seq}",
            )
            tar_local = Path(f"/tmp/b2_{cond}_{seq}.tar.gz")
            colab_download(f"/content/b2_{cond}_{seq}.tar.gz", tar_local)
            with tarfile.open(tar_local, "r:gz") as tf:
                tf.extractall(cond_local)
            n_got = len(list(pose_dir_local.glob("frame_*.txt")))
            seq_done.write_text(json.dumps({"cond": cond, "seq": seq, "n_poses": n_got}), encoding="utf-8")
            log(f"[sync] Stage 3A {cond}/{seq} synced to server ({n_got} poses)")


def stage3b_and_stage4_cpu() -> None:
    save_status("stage3b_m", "Running upgraded occlusion-aware M refinement on server CPU")
    run_local([
        str(VENV_PY),
        str(ROOT / "experiments" / "route_a" / "run_m_refine_v6.py"),
        "--conditions", "clean,occlude40,noise20",
    ], timeout=1800)

    save_status("stage4_score", "Running OSATS/GOALS scoring prototype on predicted M trajectories")
    for cond in ("clean", "occlude40"):
        run_local([
            str(VENV_PY),
            str(ROOT / "experiments" / "route_a" / "score_prototype.py"),
            "--traj", str(OUT_ROOT / "stage3_m" / cond / "m_v6_trajectory.json"),
            "--data", str(ROOT / "data" / "v6"),
            "--out", str(OUT_ROOT / "stage4_scoring" / f"v6_{cond}"),
            "--title", f"OSATS Scoring on Predicted M Trajectory (v6 {cond})",
        ], timeout=300)

    generate_final_report()


def generate_final_report() -> None:
    vos = json.load(open(OUT_ROOT / "stage2_vos" / "vos_benchmark.json", encoding="utf-8"))
    three = json.load(open(OUT_ROOT / "stage3_m" / "route_a_three_way.json", encoding="utf-8"))
    sc_clean = json.load(open(OUT_ROOT / "stage4_scoring" / "v6_clean" / "osats_scores.json", encoding="utf-8"))
    sc_occ = json.load(open(OUT_ROOT / "stage4_scoring" / "v6_occlude40" / "osats_scores.json", encoding="utf-8"))
    traj_sum = json.load(open(OUT_ROOT / "stage1_preview" / "v6_trajectories_summary.json", encoding="utf-8"))
    usage_p = run_local([str(COLAB_BIN), "usage"], check=False, timeout=60)

    lines = [
        "# Route A 完整实验报告（v6 大轨迹 × SAM 2 × 同步退化 B2/M × OSATS 打分）",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. 第 1 步：v6 参数化大轨迹数据集（6 序列 × 100 帧）",
        "",
        "替代 v5 随机游走（原总路径仅 2.77–4.17 cm、跨度 ~1 cm），构造 3 组「熟手 vs 新手」配对（弧线缝合 / 8 字操作 / 深度进退），全部通过 600 帧双目视场与离地高度校验：",
        "",
        "| 序列 | 任务 | 组别 | 路径总长 cm | 3D 跨度 cm | jerk RMS | 平均转角 ° | 深度 Z 范围 m |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for seq, r in traj_sum.items():
        sp = r["spec"]
        lines.append(
            f"| {seq} | {sp['task']} | {sp['skill']} | {r['path_length_cm']:.2f} | "
            f"{r['span_3d_cm']:.2f} | {r['jerk_rms_cm_s3']:.1f} | {r['turn_mean_deg']:.1f} | {r['z_cam_range_m']} |"
        )

    lines += [
        "", "## 2. 第 2 步：SAM 2.1 视频分割 vs 传统固定阈值背景差分", "",
        "SAM 2.1 仅在第 0 帧给出框提示，第 1–99 帧自动追踪；`occlude40` 为真实图像空间不透明遮挡。", "",
        "| 数据集 | 条件 | 传统 bg-sub IoU (有效率) | SAM 2.1 IoU (有效率) |",
        "|---|---|---|---|",
    ]
    for ds, conds in vos.items():
        for cond, r in conds.items():
            lb, sm = r["legacy_bgsub"], r["sam2_vos"]
            lines.append(
                f"| {ds} | {cond} | {lb['mean_iou']:.3f} ({lb['valid_rate_pct']:.1f}%) | "
                f"**{sm['mean_iou']:.3f} ({sm['valid_rate_pct']:.1f}%)** |"
            )

    lines += [
        "", "## 3. 第 3 步：全同步三配置对比（无干净初值 / 无干净深度泄漏）", "",
        "| 条件 | 方法 | 有效帧 | 位置中位 cm | 位置 P95 cm | 长轴中位 ° | 尖端 P95 cm | 成功率@2cm5° |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cond, r in three.items():
        for label, key in (
            ("B1 (传统 bg-sub)", "B1_legacy_bgsub"),
            ("B1 (SAM 2 掩码)", "B1_sam2"),
            ("B2 (FoundationPose)", "B2_sam2"),
            ("M (升级遮挡感知精化)", "M_upgraded"),
        ):
            m = r[key]
            lines.append(
                f"| {cond} | {label} | {m['n_valid']}/{m['n_total']} ({m['valid_rate_pct']:.1f}%) | "
                f"{m.get('pos_median_cm','—')} | {m.get('pos_p95_cm','—')} | "
                f"{m.get('axis_median_deg','—')} | {m.get('tip_p95_cm','—')} | "
                f"{m.get('success_2cm_5deg','—')}% |"
            )

    sc_c_sep = sc_clean["separation"]
    sc_o_sep = sc_occ["separation"]
    lines += [
        "", "## 4. 第 4 步：基于预测 M 轨迹的 OSATS / GOALS 自动打分原型", "",
        f"- **v6_clean（纯预测 M 轨迹）**：配对区分准确率 **{sc_c_sep['rank_accuracy_pct']:.1f}%**，"
        f"熟手均分 **{sc_c_sep['expert_mean_5']:.2f}/5.0** vs 新手 **{sc_c_sep['novice_mean_5']:.2f}/5.0**"
        f"（分差 +{sc_c_sep['mean_gap_5']:.2f}，Cohen's d = {sc_c_sep['cohens_d']:.2f}）",
        f"- **v6_occlude40（40% 遮挡预测 M 轨迹）**：配对区分准确率 **{sc_o_sep['rank_accuracy_pct']:.1f}%**，"
        f"熟手均分 **{sc_o_sep['expert_mean_5']:.2f}/5.0** vs 新手 **{sc_o_sep['novice_mean_5']:.2f}/5.0**"
        f"（分差 +{sc_o_sep['mean_gap_5']:.2f}，Cohen's d = {sc_o_sep['cohens_d']:.2f}）",
        "",
        "## 5. Colab 算力余额快照",
        "",
        "```text",
        (usage_p.stdout or "").strip(),
        "```",
    ]
    report_path = OUT_ROOT / "ROUTE_A_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_status("completed", f"All 4 Route A stages completed! Report at {report_path}")
    log(f"Final report written → {report_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gpu", action="store_true", help="跳过 Colab GPU 步骤，只重跑本地 3B/4")
    args = ap.parse_args()

    log("=== Route A Overnight Orchestrator Started ===")
    try:
        if not args.skip_gpu:
            stage1_collect_v6()
            stage2_sam2_vos()
            stage3a_foundationpose()
    finally:
        if not args.skip_gpu:
            stop_colab_session()

    stage3b_and_stage4_cpu()
    log("=== Route A Overnight Orchestrator Finished Successfully ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
