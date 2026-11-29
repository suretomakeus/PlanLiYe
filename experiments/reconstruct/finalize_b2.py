"""
finalize_b2.py — B2 产物一落地，一条命令出全部结论（纯本地 CPU，秒级）

做三件事：
  1. 先数清楚产物有没有下全（v3 曾只下到 13 帧却报成功）；
  2. 跑 report_b2.py 出逐帧误差、轨迹、四约定交叉验证；
  3. 生成三配置同表 three_way_table.md（B1 读已有汇总、B2 读本轮、M 标注未开工）。

若 report_b2.py 判定「系统性偏差」（四种坐标约定最好的仍 >5 cm），
表格里会明确标注本轮数字不可用于对比，避免把坏结果当成方法结论（v3 教训）。

用法：python experiments/reconstruct/finalize_b2.py
      python experiments/reconstruct/finalize_b2.py --b2 <产物目录> --out <报告目录>
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "experiments" / "outputs"


def check_outputs(b2: Path):
    fcsv = b2 / "b2_frames.csv"
    rows = 0
    if fcsv.exists():
        with fcsv.open(newline="", encoding="utf-8", errors="replace") as f:
            rows = max(0, sum(1 for _ in csv.reader(f)) - 1)
    poses = len(list((b2 / "ob_in_cam").glob("seq_*/*.txt"))) \
        if (b2 / "ob_in_cam").is_dir() else 0
    partial = (len(list(b2.glob("*.kaggle-partial")))
               + len(list((b2 / "ob_in_cam").rglob("*.kaggle-partial")))
               if (b2 / "ob_in_cam").is_dir() else 0)
    # 以「位姿文件数 ≥ csv 行数」为准（与 watch_b2.py 的 complete 判定一致）。
    # .kaggle-partial 是 Kaggle CLI 下载后留下的临时残渣：v3 补齐 600 帧后仍残留
    # 602 个，若把它当失败条件会永远判不完整。这里只提示、不阻断。
    ok = rows > 0 and poses >= rows
    print(f"[产物] csv {rows} 行 / 位姿 {poses} 个 / 半成品残渣 {partial} 个 → "
          f"{'齐全' if ok else '不完整，先补下载再评估'}", flush=True)
    if partial:
        print(f"[产物] 提示：{partial} 个 .kaggle-partial 是下载残渣（不影响结果），"
              "需要时可清理。", flush=True)
    return ok, rows, poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2", default=str(OUT_ROOT / "b2_kaggle"))
    ap.add_argument("--out", default=str(OUT_ROOT / "b2_report"))
    args = ap.parse_args()
    b2, out = Path(args.b2), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ok, n_rows, n_poses = check_outputs(b2)
    if not ok:
        print("中止：产物不完整。用 `kaggle kernels output <kernel> -p <目录>` 增量补拉"
              "（不要带 -o，避免重新覆盖已下好的帧）。", flush=True)
        return 2

    rc = subprocess.run([sys.executable, str(ROOT / "experiments" / "reconstruct" /
                                             "report_b2.py"),
                         "--b2", str(b2), "--out", str(out)],
                        cwd=str(ROOT)).returncode
    if rc != 0:
        print("report_b2.py 失败，见上面报错", flush=True)
        return rc

    m = json.load(open(out / "b2_metrics.json", encoding="utf-8"))["metrics"]
    b1 = json.load(open(OUT_ROOT / "b1_v5_summary.json", encoding="utf-8"))
    suspect = bool(m.get("systematic_suspect"))
    flag = " ⚠️ 疑似系统性偏差，暂不可用于对比" if suspect else ""
    # M 已完成后，收尾重跑不能把第三行覆盖回「未开工」。
    mm_path = OUT_ROOT / "m_report" / "m_metrics.json"
    mm = json.load(open(mm_path, encoding="utf-8"))["metrics"] if mm_path.exists() else None
    if mm:
        m_row = (f"| M = B2 + 双目/几何/时域精化 | {mm['pos_median_cm']:.2f} | "
                 f"{mm['pos_p95_cm']:.2f} | {mm['axis_median_deg']:.2f} | "
                 f"{mm['success_2cm_5deg']:.1f}% | {mm['ms_per_frame']:.0f} | "
                 "✅ 已完成（见 m_report/report_m.md） |")
        next_line = ("> 下一步：在遮挡 40%、f ±20% 等退化条件上把 B1 / B2 / M 三条线放一起跑；"
                     "干净档只是基准，不作最终结论。")
    else:
        m_row = "| M = B2 + 双目约束精化 | — | — | — | — | — | ⬜ 未开工（提案 §2 的核心） |"
        next_line = ("> 下一步：M 精化（B2 位姿当初值 + 双目重投影/极线/视差/时域约束），"
                     "然后补遮挡 40%、f ±20% 两条退化曲线与测地旋转误差等指标。")

    lines = [
        "# 三配置同表（v5，600 帧，同口径 direct_ydown）", "",
        "| 配置 | 位置中位 cm | 位置 P95 cm | 长轴中位 ° | 成功率 ≤2cm&≤5° | ms/帧 | 状态 |",
        "|---|---|---|---|---|---|---|",
        f"| B1 双目几何基线 | {b1['pos_median']:.2f} | {b1['pos_p95']:.2f} | "
        f"{b1['axis_median']:.2f} | {b1['success_2cm_5deg']:.1f}% | "
        f"{b1['ms_per_frame']:.1f} | ✅ 已完成 |",
        f"| B2 FoundationPose 参考图 | {m['pos_median_cm']:.2f} | {m['pos_p95_cm']:.2f} | "
        f"{m['axis_median_deg']:.2f} | {m['success_2cm_5deg']:.1f}% | "
        f"{m['ms_per_frame']:.0f} | {'⚠️ 本轮待核' if suspect else '✅ 本轮'}{flag} |",
        m_row,
        "",
        f"- B2 网格来源：`{m.get('mesh_mode','')}`（8 张参考视图反投影融合，未用给定 CAD；"
        "是对官方 BundleSDF NeRF 的工程替代，报告须如实声明）",
        "- B2 深度来源：B1 从图像反推的沿轴深度（非真值、非深度相机）；B2 那一行含 B1 深度的贡献，"
        "解读为「B1 深度 + FoundationPose 估计」，不是独立传感器输入下的成绩。",
        f"- B2 四约定交叉验证最优：`{m.get('best_convention','')}` "
        f"{m.get('best_convention_pos_cm', 0):.2f} cm（只作诊断，不按结果挑口径）",
        "",
        next_line,
    ]
    (out / "three_way_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n[收尾完成] {n_rows} 帧 → {out}")
    print(f"  B2 位置中位 {m['pos_median_cm']:.2f} cm / 长轴 {m['axis_median_deg']:.2f}° / "
          f"成功率 {m['success_2cm_5deg']:.1f}%")
    print(f"  三配置同表：{out / 'three_way_table.md'}")
    if suspect:
        print("  ⚠️ 系统性偏差告警：别把这份数字当结论，先按 report_b2.md 顶部顺序排查。",
              flush=True)

    # 产物归档：防止下次 `kaggle kernels output -o` 覆盖本轮 600 帧位姿。
    # 只拷位姿与元信息，不拷日志；此后 M 精化 / 退化曲线 / 打分都从归档读，不再上 GPU。
    locked = OUT_ROOT / "b2_kaggle_v5_locked"
    try:
        locked.mkdir(parents=True, exist_ok=True)
        src_pose = b2 / "ob_in_cam"
        if src_pose.is_dir():
            shutil.copytree(src_pose, locked / "ob_in_cam", dirs_exist_ok=True)
        for fn in ("b2_frames.csv", "b2_run.json"):
            p = b2 / fn
            if p.exists():
                shutil.copy2(p, locked / fn)
        n_arch = len(list((locked / "ob_in_cam").glob("seq_*/*.txt")))
        print(f"  产物已归档 → {locked}（{n_arch} 帧，后续实验从这里读，不用重跑）",
              flush=True)
    except OSError as e:
        print(f"  [警告] 归档失败（不影响本轮结论）：{e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
