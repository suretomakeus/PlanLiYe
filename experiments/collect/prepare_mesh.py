"""
prepare_mesh.py — 把 dVRK Large Needle Driver (420006) 的分离连杆装配成一把可渲染的器械。

来源：https://github.com/jhu-dvrk/instrument-cad （low_res/*.OBJ）
做法：取轴杆远端 0.12 m（相机实际能看到的那一段）+ 两个真实钳口，拼成一个刚体网格。
      完整 URDF 装配留作后续（见 notes/STATUS.md 的 P1b）。

输出：assets/instrument_needle_driver.obj
      物体坐标系：原点=可见段中心，+z=长轴朝向钳口，单位=米
"""
import numpy as np
import trimesh
import os, json

SRC = "/tmp/instrument-cad/Large_Needle_Driver_420006/low_res"
OUT_DIR = os.path.expanduser("~/projects/PlanLiYe/assets")
OUT = f"{OUT_DIR}/instrument_needle_driver.obj"
SEG_LEN = 0.12      # 可见轴杆长度
FACES_MAX = 20000

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 1. 轴杆：取远端 SEG_LEN ----------
shaft = trimesh.load(f"{SRC}/tool_roll_link.OBJ", force="mesh")
z_tip = shaft.bounds[1][2]                       # +z 端为远端（顶点密度最高）
z_cut = z_tip - SEG_LEN
shaft = shaft.slice_plane([0, 0, z_cut], [0, 0, 1], cap=True)   # 切掉近端
print(f"shaft: z {shaft.bounds[0][2]:+.3f} .. {shaft.bounds[1][2]:+.3f}  faces={len(shaft.faces)}")

# 平移到"可见段中心在原点"
shaft.apply_translation([0, 0, -(z_cut + z_tip) / 2])

# ---------- 2. 钳口 ----------
def load_gripper(name, sign):
    g = trimesh.load(f"{SRC}/{name}.OBJ", force="mesh")
    g.apply_translation(-g.centroid)             # 居中
    # 钳口原始沿 +y 伸展 12mm → 转到 +z
    R = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    g.apply_transform(R)
    # 张开 ±12°
    R2 = trimesh.transformations.rotation_matrix(sign * np.deg2rad(12), [0, 1, 0])
    g.apply_transform(R2)
    # 放到轴杆远端，沿 x 偏 ±2.5mm
    g.apply_translation([sign * 0.0025, 0, SEG_LEN / 2 + 0.004])
    return g

gl = load_gripper("gripper_left", +1)
gr = load_gripper("gripper_right", -1)

# ---------- 3. 合并 / 减面 ----------
full = trimesh.util.concatenate([shaft, gl, gr])
print(f"assembled: faces={len(full.faces)} watertight={full.is_watertight}")

if len(full.faces) > FACES_MAX:
    try:
        full = full.simplify_quadric_decimation(1.0 - FACES_MAX / len(full.faces))
        print(f"decimated -> faces={len(full.faces)}")
    except Exception as e:
        print(f"[warn] decimation unavailable ({e}), keep {len(full.faces)} faces")

full.apply_translation(-full.bounds.mean(axis=0))     # 居中
full.export(OUT)

info = {
    "file": OUT,
    "faces": int(len(full.faces)),
    "extent_m": [round(float(x), 4) for x in (full.bounds[1] - full.bounds[0])],
    "length_m": round(float(full.bounds[1][2] - full.bounds[0][2]), 4),
}
json.dump(info, open(f"{OUT_DIR}/instrument_needle_driver.json", "w"), indent=2)
print(json.dumps(info, indent=2))
