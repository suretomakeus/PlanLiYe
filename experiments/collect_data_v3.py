"""
v3 采集：平行光轴双目 + 单器械连续随机游走
产出：left/right 图像 + 每帧真值 json + 背景图 + meta.json（相机参数）
"""
import genesis as gs
import numpy as np
from PIL import Image
import json, os

gs.init(backend=gs.cpu, seed=42)

# ---- 参数（唯一来源，会存进 meta.json）----
RES_W, RES_H = 320, 240
FOV = 60
f = (RES_H / 2) / np.tan(np.radians(FOV / 2))
B = 0.06
THRESH = 30
LOOK_DIST = 0.8
N_FRAMES = 50

# ---- 相机几何：平行光轴，基线垂直于光轴 ----
CAM_CENTER = np.array([0.0, -0.6, 0.35])
FORWARD = np.array([0.0, 0.7, -0.5])
FORWARD = FORWARD / np.linalg.norm(FORWARD)
RIGHT = np.cross(FORWARD, np.array([0.0, 0.0, 1.0]))
RIGHT = RIGHT / np.linalg.norm(RIGHT)
UP = np.cross(RIGHT, FORWARD)

camL_pos = CAM_CENTER - RIGHT * B / 2
camR_pos = CAM_CENTER + RIGHT * B / 2

scene = gs.Scene(show_viewer=False)
plane = scene.add_entity(gs.morphs.Plane())
instr = scene.add_entity(
    gs.morphs.Box(size=(0.02, 0.02, 0.15), pos=(10, 10, 10), fixed=True)
)
cam_left = scene.add_camera(
    pos=tuple(camL_pos), lookat=tuple(camL_pos + FORWARD * LOOK_DIST),
    res=(RES_W, RES_H), fov=FOV,
)
cam_right = scene.add_camera(
    pos=tuple(camR_pos), lookat=tuple(camR_pos + FORWARD * LOOK_DIST),
    res=(RES_W, RES_H), fov=FOV,
)
scene.build()

out_dir = os.path.expanduser("~/projects/PlanLiYe/experiments/dataset_v3")
os.makedirs(f"{out_dir}/left", exist_ok=True)
os.makedirs(f"{out_dir}/right", exist_ok=True)

# ---- 背景（器械在远处时渲染一次）----
scene.step()
bgL = cam_left.render()[0]
bgR = cam_right.render()[0]
Image.fromarray(bgL).save(f"{out_dir}/bg_left.png")
Image.fromarray(bgR).save(f"{out_dir}/bg_right.png")

# ---- 保存相机参数 ----
meta = {
    "res": [RES_W, RES_H], "fov": FOV, "f": f, "B": B, "thresh": THRESH,
    "camL_pos": list(camL_pos), "camR_pos": list(camR_pos),
    "forward": list(FORWARD), "right": list(RIGHT), "up": list(UP),
}
with open(f"{out_dir}/meta.json", "w") as fp:
    json.dump(meta, fp, indent=2)

# ---- 连续随机游走采集 ----
rng = np.random.default_rng(42)
pos = np.array([0.0, -0.2, 0.15])
STEP = 0.005

for i in range(N_FRAMES):
    pos = pos + rng.uniform(-STEP, STEP, 3)
    instr.set_pos(pos)
    scene.step()

    rgbL = cam_left.render()[0]
    rgbR = cam_right.render()[0]
    Image.fromarray(rgbL).save(f"{out_dir}/left/frame_{i:04d}.png")
    Image.fromarray(rgbR).save(f"{out_dir}/right/frame_{i:04d}.png")

    label = {
        "frame": i,
        "instr1": {
            "pos": instr.get_pos().cpu().numpy().tolist(),
            "quat": [0.0, 0.0, 0.0, 1.0],
        },
    }
    with open(f"{out_dir}/frame_{i:04d}.json", "w") as fp:
        json.dump(label, fp, indent=2)
    print(f"[{i+1}/{N_FRAMES}] pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f})")

print(f"\n完成！数据在 {out_dir}")