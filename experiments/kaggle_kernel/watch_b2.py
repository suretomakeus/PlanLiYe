#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""watch_b2.py — B2 Kaggle 内核的自愈式常驻监控（全程无需人工盯）。

职责：
  1) 每 60s 查状态，只认 KernelWorkerStatus.* 的精确终态；502/429/超时一律视为
     网络抖动忽略继续，绝不误退出（旧版被代理抖动打断过两次）。
  2) 到达终态：自动拉完整日志 + 下载全部产物到 outputs/b2_kaggle/。
  3) 自动诊断：解析 [step] / traceback / 错误关键字 → diagnosis.md + STATUS.json。
  4) 自动继续处理：
     - 成功且产物齐全 → needs_action=evaluate（AI 被唤醒后自动写 report_b2.py 评估）
     - 瞬时错误（限流/网络/超时，且无代码 traceback）→ 自动重推内核（最多 2 次），
       并继续监控新版本，不用人介入
     - 代码错误 → needs_action=fix_code，不白烧 GPU 额度，落盘完整诊断等 AI 修
  5) 全程写 watch.log 心跳；退出时打印 WATCH_RESULT 一行。后台任务完成通知会
     唤醒 AI 自动接着干（evaluate / fix_code），不需要用户再发消息。

用法（Windows 或 WSL，需 kaggle CLI 已认证）：
  python experiments/kaggle_kernel/watch_b2.py
  python experiments/kaggle_kernel/watch_b2.py --kernel <slug> --out <dir> \
      --max-hours 6 --interval 60 --max-retries 2
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KERNEL = "yeleewe/b2-foundationpose-ref-view-mode-on-v5-instrument"
TERMINAL = {"COMPLETE", "ERROR", "FAILED", "CANCELLED", "CANCEL"}

OUT: Path | None = None


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    try:
        with (OUT / "watch.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except (OSError, TypeError):
        pass


def kaggle(*args, timeout: int = 180, retries: int = 3) -> str:
    """调 kaggle CLI；失败自动重试，返回合并输出（不抛异常，监控永不因 API 抖动退出）。"""
    cmd = [sys.executable, "-m", "kaggle", *map(str, args)]
    out = ""
    for attempt in range(retries):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace")
            out = (r.stdout or "") + (r.stderr or "")
            if r.returncode == 0:
                return out
        except subprocess.TimeoutExpired:
            out = "TIMEOUT"
        except OSError as e:
            out = f"OSERROR {e}"
        if attempt + 1 < retries:
            time.sleep(5)
    return out


def parse_status(text: str) -> str | None:
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", text or "")
    return m.group(1) if m else None


def read_log_lines(path: Path) -> list[tuple[float, str]]:
    """Kaggle 日志是 JSON lines（每行可能带前导逗号）。返回 [(time, data)]。"""
    rows: list[tuple[float, str]] = []
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows
    for ln in raw.splitlines():
        s = ln.lstrip(", ").strip()
        if not s:
            continue
        try:
            d = json.loads(s)
            rows.append((float(d.get("time", 0) or 0), str(d.get("data", ""))))
        except (ValueError, TypeError, AttributeError):
            rows.append((0.0, s))
    return rows


def summarize_outputs(out_dir: Path) -> dict:
    info: dict = {"files": [], "frames": None, "run_json": None,
                  "pose_files": 0, "partial_files": 0, "complete": False}
    try:
        info["files"] = sorted(p.name for p in out_dir.iterdir())
    except OSError:
        return info
    fcsv = out_dir / "b2_frames.csv"
    if fcsv.exists():
        try:
            with fcsv.open(newline="", encoding="utf-8", errors="replace") as f:
                rd = list(csv.reader(f))
            info["frames"] = {"rows": max(0, len(rd) - 1), "columns": rd[0] if rd else []}
            if len(rd) > 1:
                head = rd[0]
                for key in ("time_s", "elapsed", "sec", "duration", "t_s"):
                    if key in head:
                        i = head.index(key)
                        vals = []
                        for r in rd[1:]:
                            try:
                                vals.append(float(r[i]))
                            except (ValueError, IndexError):
                                pass
                        if vals:
                            info["frames"]["time_s_mean"] = round(sum(vals) / len(vals), 3)
                            info["frames"]["time_s_total"] = round(sum(vals), 1)
                        break
        except OSError:
            pass
    fjson = out_dir / "b2_run.json"
    if fjson.exists():
        try:
            info["run_json"] = json.loads(fjson.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            pass
    # 完整性校验：600 个 txt 是逐个小文件下载，极易被网络截断（v3 曾只拿到 13 帧），
    # 只看顶层文件数会误判成 success，必须核对 csv 行数与位姿文件数。
    pose_dir = out_dir / "ob_in_cam"
    if pose_dir.is_dir():
        info["pose_files"] = sum(1 for _ in pose_dir.glob("seq_*/*.txt"))
    info["partial_files"] = sum(1 for _ in out_dir.rglob("*.kaggle-partial"))
    n_rows = (info.get("frames") or {}).get("rows", 0)
    info["complete"] = bool(n_rows > 0 and info["pose_files"] >= n_rows)
    return info


CODE_MARKERS = (
    "traceback", "oserror", "modulenotfounderror", "importerror", "cmake error",
    "read-only file system", "killed", "out of memory", "segmentation fault",
    "assertionerror", "attributeerror", "typeerror", "filenotfounderror",
    "no such file", "syntaxerror", "runtimeerror", "cuda error", "compile error",
    "编译失败", "扩展编译失败", "冒烟失败", "全量跑失败", "raise systemexit",
    "permission denied", "no module named", "undefined symbol", "cannot open",
)
TRANSIENT_MARKERS = (
    "429", "quota", "rate limit", "too many requests", "timed out",
    "connection reset", "502 bad gateway", "temporarily unavailable",
    "try again later", "proxyerror", "could not resolve host", "sslerror",
    "urlopen error", "connection aborted",
)


def classify(status: str, rows, out_info: dict) -> tuple[str, str]:
    data = "\n".join(d for _, d in rows).lower()
    files = [f.lower() for f in out_info.get("files", [])]
    has_result = ("b2_frames.csv" in files) or ("b2_run.json" in files)
    if status == "COMPLETE":
        if not has_result:
            return "empty_success", "fix_code"
        if out_info.get("complete") is False:
            return "incomplete_output", "redownload"
        return "success", "evaluate"
    if any(m in data for m in CODE_MARKERS):
        return "code_error", "fix_code"
    if any(m in data for m in TRANSIENT_MARKERS):
        return "transient", "auto_retry"
    return "unknown_error", "fix_code"  # 保守：不自动重推，不白烧 GPU 额度


def auto_push(args) -> tuple[bool, str]:
    """把仓库里最新代码同步到 push 目录并重推同一内核（覆盖新版本，触发重跑）。"""
    push = ROOT / "experiments" / "kaggle_kernel_push"
    try:
        push.mkdir(parents=True, exist_ok=True)
        pairs = (
            (ROOT / "experiments" / "kaggle_kernel" / "run_b2.py", push / "run_b2.py"),
            (ROOT / "experiments" / "reconstruct" / "run_b2_foundationpose.py",
             push / "run_b2_foundationpose.py"),
            (ROOT / "experiments" / "kaggle_kernel" / "kernel-metadata-b2.json",
             push / "kernel-metadata.json"),
        )
        for src, dst in pairs:
            shutil.copy2(src, dst)
        out = kaggle("kernels", "push", "-p", str(push),
                     "--accelerator", "NvidiaTeslaT4", timeout=300, retries=2)
        ok = ("successfully" in out.lower() or "has been pushed" in out.lower()
              or "kernel version" in out.lower()) and "error" not in out.lower()
        return ok, out.strip()[:400]
    except OSError as e:
        return False, f"OSERROR {e}"


def write_json(path: Path, obj: dict) -> None:
    try:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as e:
        log(f"写 {path.name} 失败：{e}")


def handle_terminal(args, status: str, start: float, retries: int) -> str:
    """终态收尾：拉日志 → 下载产物 → 诊断 → 自动动作 → 落盘信标。返回 retry/done。"""
    ts = datetime.now()
    slug = args.kernel.split("/")[-1]
    log(f"⛳ 到达终态 {status}，开始自动收尾")

    log_path = OUT / f"{slug}.log"
    if log_path.exists():
        bak = OUT / f"{slug}.prev-{ts:%m%d-%H%M%S}.log"
        try:
            shutil.copy2(log_path, bak)
            log(f"旧日志已备份 → {bak.name}")
        except OSError:
            pass
    logs = kaggle("kernels", "logs", args.kernel, timeout=300, retries=4)
    try:
        log_path.write_text(logs, encoding="utf-8")
        log(f"完整日志已保存 → {log_path.name}（{len(logs)} 字符）")
    except OSError as e:
        log(f"写日志失败：{e}")

    # 产物下载：v5 事故后改为并发直取。
    # Kaggle output 共 637 个文件，CLI 逐个串行下载曾卡 45 min 且只拿到 13 帧，
    # 留下 641 个 *.kaggle-partial。download_b2_poses.py 只取 600 位姿 + 2 元数据，
    # 用已签名单链并发下载并逐个校验 4x4，约 30 s 完成。
    downloader = Path(__file__).with_name("download_b2_poses.py")
    dl_dir = OUT / "_poses_dl"

    def pull_poses() -> str:
        try:
            r = subprocess.run(
                [sys.executable, str(downloader), "--out", str(dl_dir),
                 "--workers", "16", "--replace"],
                capture_output=True, text=True, timeout=600,
                encoding="utf-8", errors="replace")
            txt = ((r.stdout or "") + (r.stderr or "")).strip()
            return txt[-400:] or f"(rc={r.returncode})"
        except Exception as e:  # noqa: BLE001
            return f"DOWNLOADER_ERROR {type(e).__name__}: {e}"

    log(f"产物下载：{pull_poses()[-200:]}")

    # 完整性校验 + 补齐：下载器自带 600 帧与 4x4 双重校验，不齐就整批重取。
    for attempt in range(1, 4):
        chk = summarize_outputs(OUT)
        n_rows = (chk.get("frames") or {}).get("rows", 0)
        log(f"产物完整性：位姿 {chk['pose_files']}/{n_rows} 帧｜"
            f"partial 残留 {chk['partial_files']} 个")
        if chk["complete"]:
            for p in OUT.rglob("*.kaggle-partial"):
                try:
                    p.unlink()
                except OSError:
                    pass
            break
        log(f"产物不全，整批重取（第 {attempt}/3 次）")
        pull_poses()

    rows = read_log_lines(log_path)
    out_info = summarize_outputs(OUT)
    category, action = classify(status, rows, out_info)
    log(f"自动诊断：category={category} needs_action={action}")

    # 瞬时错误：自动重推 + 继续监控
    if action == "auto_retry" and retries < args.max_retries:
        ok, push_out = auto_push(args)
        log(f"自动重推：{'成功' if ok else '失败'} {push_out}")
        if ok:
            write_json(OUT / "STATUS.json", {
                "kernel": args.kernel, "status": "RECOVERING",
                "finished_at": ts.isoformat(timespec="seconds"),
                "category": category, "needs_action": "auto_retry",
                "auto_retries": retries + 1, "max_retries": args.max_retries,
                "note": "瞬时错误，已自动重推并继续监控新版本，无需人工介入",
            })
            log(f"✅ 自动重推完成（第 {retries + 1}/{args.max_retries} 次），继续监控")
            return "retry"
        action = "manual_push"

    steps = [d.strip() for _, d in rows if "[step]" in d or "[kernel]" in d]
    error_lines = [d.strip() for _, d in rows
                   if any(m in d.lower() for m in CODE_MARKERS + TRANSIENT_MARKERS)]
    tail = [d.strip() for _, d in rows[-40:] if d.strip()]

    state = {
        "kernel": args.kernel,
        "status": status,
        "finished_at": ts.isoformat(timespec="seconds"),
        "elapsed_min": round((time.time() - start) / 60, 1),
        "category": category,
        "needs_action": action,
        "auto_retries": retries,
        "outputs": out_info,
        "steps": steps[-25:],
        "error_lines": error_lines[-15:],
        "log_file": log_path.name,
        "diagnosis_file": "diagnosis.md",
        "ai_next_step": {
            "evaluate": "自动写 report_b2.py：ob_in_cam 换算回世界系（direct_ydown 约定）→ 误差评估 → 更新 STATUS.md → 汇报 B2 第一行数字",
            "fix_code": "读 diagnosis.md 与本日志 → 修 run_b2.py / run_b2_foundationpose.py → 重新推送 → 重新挂 watch_b2.py",
            "manual_push": "检查 kaggle push 失败原因（认证/配额/slug），修复后重推并重新挂监控",
            "redownload": "产物下载被截断：用 kaggle kernels output 增量补齐（不带 -o），校验 ob_in_cam 下 txt 数 == b2_frames.csv 行数，齐了再跑 report_b2.py",
        }.get(action, "人工检查"),
    }
    write_json(OUT / "STATUS.json", state)

    md = [
        f"# B2 内核自动诊断（{ts:%Y-%m-%d %H:%M:%S}）", "",
        f"- 内核：`{args.kernel}`",
        f"- 终态：**{status}**｜运行 {state['elapsed_min']} 分钟｜自动重推 {retries} 次",
        f"- 分类：**{category}**｜待办动作：**{action}**", "",
        "## 步骤结果（最后 25 条）", "",
    ]
    md += [f"- {s[:200]}" for s in steps[-25:]] or ["- （日志中无 [step] 标记）"]
    md += ["", "## 错误摘录（最后 15 条）", ""]
    md += [f"- {s[:200]}" for s in error_lines[-15:]] or ["- （未匹配到明确错误关键字）"]
    md += ["", "## 日志尾部（最后 40 行）", "", "```"]
    md += [s[:250] for s in tail]
    md += ["```", "", "## 产物", "", f"- 文件：{', '.join(out_info['files']) or '（空）'}"]
    if out_info.get("frames"):
        md.append(f"- b2_frames.csv：{out_info['frames']}")
    if out_info.get("run_json"):
        md.append(f"- b2_run.json：{json.dumps(out_info['run_json'], ensure_ascii=False)[:400]}")
    md += ["", "## AI 下一步（自动执行，无需用户发消息）", "",
           state["ai_next_step"], "",
           f"完整日志：`{log_path.name}`｜结构化状态：`STATUS.json`｜心跳：`watch.log`", ""]
    try:
        (OUT / "diagnosis.md").write_text("\n".join(md), encoding="utf-8")
    except OSError as e:
        log(f"写 diagnosis.md 失败：{e}")

    log("—— 诊断摘要 ——")
    for s in (steps[-8:] + error_lines[-8:] + tail[-12:]):
        log("  | " + s[:180])
    log(f"WATCH_RESULT status={status} category={category} "
        f"needs_action={action} outputs={len(out_info['files'])} 个顶层条目 "
        f"pose={out_info.get('pose_files', 0)}/{(out_info.get('frames') or {}).get('rows', 0)}")
    return "done"


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser(description="B2 Kaggle 内核自愈监控")
    ap.add_argument("--kernel", default=DEFAULT_KERNEL)
    ap.add_argument("--out", default=str(ROOT / "experiments" / "outputs" / "b2_kaggle"))
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--max-retries", type=int, default=2)
    args = ap.parse_args()

    OUT = Path(args.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    deadline = start + args.max_hours * 3600
    api_fail = 0
    retries = 0
    ignore_until = 0.0
    n = 0

    log(f"WATCH_START kernel={args.kernel} max_hours={args.max_hours} "
        f"interval={args.interval}s max_retries={args.max_retries} out={OUT}")
    write_json(OUT / "STATUS.json", {
        "kernel": args.kernel, "status": "WATCHING",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "needs_action": "none", "note": "监控运行中，终态会自动落盘 diagnosis.md / STATUS.json",
    })

    while time.time() < deadline:
        n += 1
        text = kaggle("kernels", "status", args.kernel, timeout=120, retries=3)
        st = parse_status(text)
        if st is None:
            api_fail += 1
            log(f"API 未返回状态（第 {api_fail} 次，网络抖动，忽略继续；监控不退出）")
            if api_fail % 15 == 0:
                log("⚠ 连续 15 次 API 异常，请检查代理/认证；监控仍在运行")
        elif st in TERMINAL and time.time() < ignore_until:
            log(f"忽略重推后 2 分钟内的旧状态缓存（{st}）")
        elif st in TERMINAL:
            api_fail = 0
            action = handle_terminal(args, st, start, retries)
            if action == "retry":
                retries += 1
                ignore_until = time.time() + 120
                time.sleep(90)
                continue
            return 0
        else:
            api_fail = 0
            if n % 5 == 1:
                log(f"状态 {st or 'UNKNOWN'}｜已运行 {(time.time() - start) / 60:.1f} 分钟"
                    f"｜累计自动重推 {retries} 次")
        time.sleep(args.interval)

    log("⏰ 达到监控时限，退出（内核可能仍在跑，STATUS.json 保留最后状态）")
    write_json(OUT / "STATUS.json", {
        "kernel": args.kernel, "status": "WATCH_TIMEOUT",
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "needs_action": "check_status", "auto_retries": retries,
        "note": "监控时限内未到终态，请检查内核是否卡住",
    })
    log("WATCH_RESULT status=WATCH_TIMEOUT needs_action=check_status")
    return 0


if __name__ == "__main__":
    sys.exit(main())
