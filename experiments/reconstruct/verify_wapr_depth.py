"""
verify_wapr_depth.py — 核对 W3 深度图的质量

真值只用于核对，绝不参与深度图生成。
对比三样东西在器械两端的深度：
  1. 旧版常量深度（wapr_scenes_const）
  2. 新版沿轴深度（wapr_scenes）
  3. 真值 3D 中心线算出的深度（仅作参考）
"""
import numpy as np
import json, os
from degrade import quat_axis

ROOT = os.path.expanduser("~/projects/PlanLiYe")
SCENES = f"{ROOT}/experiments/outputs/wapr_scenes"
CONST = f"{ROOT}/experiments/outputs/wapr_scenes_const"


def gt_depth_at_pixel(u, v, TC, TD, meta):
    """真值中心线上投影到 (u,v) 的点的深度；只用于核对"""
    f = meta["f"]; cx, cy = meta["res"][0]/2, meta["res"][1]/2
    camL = np.array(meta["camL_pos"])
    R = np.array(meta["right"]); U = np.array(meta["up"]); F = np.array(meta["forward"])
    d0 = TC - camL
    z0 = d0 @ F; x0 = d0 @ R; y0 = d0 @ U
    az = TD @ F; ax = TD @ R; ay = TD @ U
    cu = (u-cx)*az - f*ax; ru = f*x0 - (u-cx)*z0
    cv = (cy-v)*az - f*ay; rv = f*y0 - (cy-v)*z0
    den = cu**2 + cv**2
    t = (cu*ru + cv*rv)/den if den > 1e-12 else 0.0
    return z0 + t*az


def main():
    meta = json.load(open(f"{ROOT}/data/v5/seq_00/meta.json"))
    print("帧     常量深度两端差   沿轴深度两端差   真值深度两端差   新版深度范围 (m)")
    for i in [0, 10, 20, 30, 40]:
        name = f"frame_{i:04d}"
        d_new = np.load(f"{SCENES}/seq_00/{name}/depth.npy")
        d_old = np.load(f"{CONST}/seq_00/{name}/depth.npy")
        ys, xs = np.nonzero(d_new > 0)
        pts = np.stack([xs, ys], 1).astype(float)
        c = pts.mean(0)
        _, V = np.linalg.eigh((pts-c).T @ (pts-c))
        d2 = V[:, 1]
        t = (pts-c) @ d2
        lo, hi = int(np.argmin(t)), int(np.argmax(t))
        u1, v1 = xs[lo], ys[lo]
        u2, v2 = xs[hi], ys[hi]

        gt = json.load(open(f"{SCENES}/seq_00/{name}/gt.json"))["instr1"]
        TC = np.array(gt["pos"]); TD = quat_axis(gt["quat"])
        g1 = gt_depth_at_pixel(u1, v1, TC, TD, meta)
        g2 = gt_depth_at_pixel(u2, v2, TC, TD, meta)
        print(f"{i:>4}   {abs(d_old[v1,u1]-d_old[v2,u2]):>12.4f}   "
              f"{abs(d_new[v1,u1]-d_new[v2,u2]):>12.4f}   "
              f"{abs(g1-g2):>12.4f}   "
              f"[{d_new[d_new>0].min():.3f}, {d_new[d_new>0].max():.3f}]")


if __name__ == "__main__":
    main()
