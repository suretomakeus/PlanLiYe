"""
collect_ref_views_v5.py — 生成 few-shot 参考视图（提案要求的 4–8 张带 mask 的器械图）

为什么需要：提案的输入是「双目序列 + 近似相机模型 + 4–8 张带 mask 的参考视图」。
FoundationPose / Gen6D 这类 few-shot 方法都靠这组图认识器械，没有它就跑不了。

做法：
  - 器械固定在一个真实工作位姿（取 v5 seq_00 第 0 帧的真值）；
  - 相机绕着它转 8 个方位（每 45°），距离、俯仰角、视场角、分辨率都和采集时一致，
    这样参考图的外观分布不会和实际画面差太远；
  - 每张图存 rgb / mask / depth 和一份外参 json。

坐标约定（写清楚，避免以后再猜）：
  - forward = normalize(lookat - cam_pos)
  - right   = normalize(cross(forward, 世界 z))
  - up      = cross(right, forward)           ← 世界系里的"相机上方"
  - pose_cv = 物体→相机，OpenCV 约定（x 右 / y 下 / z 前）
  - pose_gl = 物体→相机，y 向上的版本

产出：data/v5_ref_views/view_00..07/{rgb.png, mask.png, depth.npz, pose.json}
      data/v5_ref_views/meta.json

用法：python collect_ref_views_v5.py
"""
import json
import os

import genesis as gs
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/projects/PlanLiYe")
MESH = f"{ROOT}/assets/instrument_needle_driver.obj"
DATA = f"{ROOT}/data/v5"
OUT = f"{ROOT}/data/v5_ref_views"

RES_W, RES_H, FOV = 320, 240, 60
f = (RES_H / 2) / np.tan(np.radians(FOV / 2))
LOOK_DIST = 0.8
CAM_CENTER = np.array([0.0, -0.6, 0.35])
FORWARD = np.array([0.0, 0.7, -0.5]); FORWARD /= np.linalg.norm(FORWARD)
RIGHT = np.cross(FORWARD, np.array([0.0, 0.0, 1.0])); RIGHT /= np.linalg.norm(RIGHT)
camL_pos = CAM_CENTER - RIGHT * 0.06 / 2

N_VIEWS = 8


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


def basis_from_lookat(cam_pos, lookat):
    fwd = lookat - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return fwd, right, up


def main():
    gt = json.load(open(f"{DATA}/seq_00/frame_0000.json"))["instr1"]
    P = np.array(gt["pos"], float)
    q = np.array(gt["quat"], float)

    gs.init(backend=gs.cpu, seed=42)
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    instr = scene.add_entity(
        gs.morphs.Mesh(file=MESH, pos=tuple(P), euler=(0, 0, 0), fixed=True),
        surface=gs.surfaces.Default(color=(0.95, 0.95, 0.95)),
    )
    cam = scene.add_camera(pos=tuple(camL_pos), lookat=tuple(camL_pos + FORWARD * LOOK_DIST),
                           res=(RES_W, RES_H), fov=FOV)
    scene.build()
    scene.step()

    instr.set_pos(P)
    instr.set_quat(q)
    scene.step()

    # 绕着器械转：相机相对物体的初始向量，绕世界 z 轴旋转
    v0 = camL_pos - P
    radius = float(np.linalg.norm(v0))
    elev = float(np.arcsin(v0[2] / radius))
    print(f"绕行半径 {radius:.4f} m，仰角 {np.degrees(elev):.1f}°")

    os.makedirs(OUT, exist_ok=True)
    meta = {
        "res": [RES_W, RES_H], "f": float(f), "fov": FOV,
        "n_views": N_VIEWS, "mesh": MESH,
        "object_pose": {"pos": P.tolist(), "quat_wxyz": q.tolist()},
        "note": "器械固定在工作位姿，相机绕行 8 个方位；外观/距离/分辨率与 v5 采集一致",
    }

    R_obj = quat_to_R(q)
    for k in range(N_VIEWS):
        theta = 2 * np.pi * k / N_VIEWS
        c, s = np.cos(theta), np.sin(theta)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        cam_pos = P + Rz @ v0
        cam.set_pose(pos=tuple(cam_pos), lookat=tuple(P), up=(0.0, 0.0, 1.0))
        scene.step()

        rgb, depth, seg, _ = cam.render(rgb=True, depth=True, segmentation=True)
        seg = np.asarray(seg)
        vals, cnts = np.unique(seg[seg > 0], return_counts=True)
        # 器械是画面里最小的一团（平面占满其余）
        order = np.argsort(cnts)
        mask = None
        for v in vals[order]:
            m = seg == v
            if 50 < int(m.sum()) < 0.1 * RES_W * RES_H:
                mask = m
                break
        if mask is None:
            raise RuntimeError(f"视图 {k} 找不到器械掩码，seg 统计 "
                               f"{dict(zip(vals.tolist(), cnts.tolist()))}")

        d = f"{OUT}/view_{k:02d}"
        os.makedirs(d, exist_ok=True)
        Image.fromarray(rgb).save(f"{d}/rgb.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(f"{d}/mask.png")
        np.savez_compressed(f"{d}/depth.npz", depth=np.asarray(depth, dtype=np.float32))

        fwd, right, up = basis_from_lookat(cam_pos, P)
        # OpenCV：x 右 / y 下 / z 前
        R_cv = np.stack([right, -up, fwd], axis=0) @ R_obj
        t_cv = np.array([right @ (P - cam_pos), -up @ (P - cam_pos), fwd @ (P - cam_pos)])
        T_cv = np.eye(4)
        T_cv[:3, :3] = R_cv
        T_cv[:3, 3] = t_cv
        # y 向上版本
        R_gl = np.stack([right, up, fwd], axis=0) @ R_obj
        t_gl = np.array([right @ (P - cam_pos), up @ (P - cam_pos), fwd @ (P - cam_pos)])
        T_gl = np.eye(4)
        T_gl[:3, :3] = R_gl
        T_gl[:3, 3] = t_gl

        json.dump({
            "view": k, "azimuth_deg": 360.0 * k / N_VIEWS,
            "cam_pos": cam_pos.tolist(), "lookat": P.tolist(),
            "f": float(f), "cx": RES_W / 2, "cy": RES_H / 2,
            "right": right.tolist(), "up": up.tolist(), "forward": fwd.tolist(),
            "obj_pos": P.tolist(), "obj_quat_wxyz": q.tolist(),
            "pose_cv": T_cv.tolist(), "pose_gl": T_gl.tolist(),
            "mask_pixels": int(mask.sum()),
        }, open(f"{d}/pose.json", "w"), indent=2)
        print(f"[{k+1}/{N_VIEWS}] 方位 {360*k//N_VIEWS:3d}°  掩码 {int(mask.sum())} px  "
              f"深度 {float(np.asarray(depth)[mask].mean()):.3f} m", flush=True)

    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=2)
    print(f"\n完成：{OUT}")


if __name__ == "__main__":
    main()
