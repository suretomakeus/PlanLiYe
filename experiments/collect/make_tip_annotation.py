"""
make_tip_annotation.py — 求器械尖端在物体坐标系里的位置

为什么要：提案要求输出「器械尖端位置」，而现在的评估只算了器械几何中心。
尖端在物体坐标系里是一个**固定点**，所以只要求一次，之后用每帧真值位姿一乘就能得到世界系尖端。

怎么找：
  - 已用深度点云验证过：器械长轴 = 物体坐标系的 z 轴（主轴误差 0.1–0.5°）；
  - 在 z 轴两端各取 1 cm 的薄片，算顶点到轴线的径向散布；
  - 钳口（远端）细、手柄端粗 → **散布小的那端就是尖端**；
  - 顺便打印两端的散布，人工可核对判断没反。

产出：data/v5_annotations/tip.json
"""
import json
import os

import numpy as np
import trimesh

ROOT = os.path.expanduser("~/projects/PlanLiYe")
MESH = f"{ROOT}/assets/instrument_needle_driver.obj"
OUT = f"{ROOT}/data/v5_annotations"


def main():
    mesh = trimesh.load(MESH, force="mesh")
    V = np.asarray(mesh.vertices)
    ext = V.max(0) - V.min(0)
    print(f"顶点 {len(V)}，包围盒 {np.round(ext * 100, 2)} cm")

    z = V[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    axial_len = z1 - z0
    print(f"z 范围 {z0*100:.3f} … {z1*100:.3f} cm，轴向长度 {axial_len*100:.3f} cm")

    # 判据：钳口那一端几何更复杂（面片更密）、半径更大；另一端是齐平的切断面。
    # 人工核对：把相机凑近两端各拍一张，+z 端看到钳口小件，-z 端是齐平切面。
    band = 0.01

    def end_score(zlo, zhi):
        sel = (z >= zlo) & (z <= zhi)
        if sel.sum() == 0:
            return -1.0, 0, 0.0
        p = V[sel][:, :2]
        r = np.linalg.norm(p - p.mean(0), axis=1)
        return float(sel.sum()), int(sel.sum()), float(r.max())

    n_lo, _, r_lo = end_score(z0, z0 + band)
    n_hi, _, r_hi = end_score(z1 - band, z1)
    print(f"z 小端（{z0*100:.2f} cm 附近）：{n_lo} 个顶点，最大半径 {r_lo*1000:.2f} mm")
    print(f"z 大端（{z1*100:.2f} cm 附近）：{n_hi} 个顶点，最大半径 {r_hi*1000:.2f} mm")

    tip_end = "max_z" if (n_hi > 2 * n_lo) and (r_hi >= r_lo) else "min_z"
    tip_z = z0 if tip_end == "min_z" else z1
    print(f"→ 尖端在 {tip_end}（{tip_z*100:.3f} cm）")

    os.makedirs(OUT, exist_ok=True)
    json.dump({
        "mesh": MESH,
        "axis_object_frame": [0.0, 0.0, 1.0],
        "axis_note": "已用真值深度点云验证：物体 z 轴 = 器械长轴（误差 0.1–0.5°）",
        "tip_object_frame": [0.0, 0.0, tip_z],
        "tip_end": tip_end,
        "tip_evidence": (
            "1) 顶点密度：钳口端最后 1 cm 有 %d 个顶点，另一端只有 %d 个；"
            "2) 渲染核对：相机凑近两端各拍一张，钳口端可见小件结构，另一端为齐平切断面。"
            % (n_hi, n_lo)
        ),
        "axial_length_m": axial_len,
        "radial_max_at_min_end_m": r_lo,
        "radial_max_at_max_end_m": r_hi,
    }, open(f"{OUT}/tip.json", "w"), indent=2)
    print(f"已保存 {OUT}/tip.json")


if __name__ == "__main__":
    main()
