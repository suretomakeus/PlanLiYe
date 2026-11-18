"""
report_w3.py — 把 W3 的结果和 B1 基线拼成一张对照表

读：
  experiments/outputs/w3_kaggle/w3_summary_new.json     WAPR + 沿轴深度（主实验）
  experiments/outputs/w3_kaggle/w3_summary_const.json   WAPR + 常量深度（消融）
  experiments/outputs/b1_v5_summary.json                B1 几何基线

打印：位置中位 / 位置 P95 / 长轴中位 / 长轴 P95 / 成功率 / 单帧耗时
保存：experiments/outputs/w3_compare.json

用法：python report_w3.py
"""
import json
import os

ROOT = os.path.expanduser("~/projects/PlanLiYe")
DOWN = f"{ROOT}/experiments/outputs/w3_kaggle"


def load(name):
    p = f"{DOWN}/{name}"
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def main():
    b1 = json.load(open(f"{ROOT}/experiments/outputs/b1_v5_summary.json"))
    rows = [("B1 几何基线", dict(
        pos_med=b1["pos_median"], pos_p95=b1["pos_p95"],
        axis_med=b1["axis_median"], axis_p95=b1["axis_p95"],
        success=b1["success_2cm_5deg"],
        ms=b1["ms_per_frame"], note="已知 CAD + 双目视差，解析几何"))]

    for tag, label in [("new", "WAPR + 沿轴深度"), ("const", "WAPR + 常量深度")]:
        s = load(f"w3_summary_{tag}.json")
        if not s:
            print(f"（缺 {tag} 的结果，跳过）")
            continue
        st = s.get("chosen_stats")
        if not st:
            print(f"（{tag}：没有有效帧）")
            continue
        rows.append((label, dict(
            pos_med=st["pos_med"], pos_p95=st["pos_p95"],
            axis_med=st["axis_med"], axis_p95=st["axis_p95"],
            success=st["success"],
            ms=s["sec_per_frame"] * 1000,
            note=f"约定 {s['chosen']}，有效 {s['n_ok']}/{s['n_total']}")))

    print(f"{'方法':<18}{'位置中位':>9}{'位置P95':>9}{'长轴中位':>9}{'长轴P95':>9}"
          f"{'成功%':>8}{'ms/帧':>9}  说明")
    out = {}
    for name, d in rows:
        print(f"{name:<18}{d['pos_med']:>9.2f}{d['pos_p95']:>9.2f}{d['axis_med']:>9.2f}"
              f"{d['axis_p95']:>9.2f}{d['success']:>8.1f}{d['ms']:>9.1f}  {d['note']}")
        out[name] = d

    json.dump(out, open(f"{ROOT}/experiments/outputs/w3_compare.json", "w"),
              indent=2, ensure_ascii=False)
    print(f"\n已保存 {ROOT}/experiments/outputs/w3_compare.json")


if __name__ == "__main__":
    main()
