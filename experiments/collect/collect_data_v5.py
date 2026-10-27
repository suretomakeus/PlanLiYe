"""
collect_data_v5.py — 真实器械（dVRK Large Needle Driver）双目数据采集

与 v4 的差别：
  1. 物体从 Box 换成 assets/instrument_needle_driver.obj（非对称，roll 可观测）
  2. 运动从"每帧独立抖动"改成接近手持的平滑轨迹（~1°/帧，30fps 等效）
  3. 6 条序列 × 100 帧，每条独立 seed，并带 split 标记（train/val）

产出：data/v5/seq_XX/{left,right}/frame_XXXX.png + frame_XXXX.json + meta.json + bg_*.png
"""
import genesis as gs
import numpy as np
from PIL import Image
import json, os

# ---------------- 相机参数（与 v4 完全一致，保证可比） ----------------
RES_W, RES_H, FOV = 320, 240, 60
f = (RES_H / 2) / np.tan(np.radians(FOV / 2))
B = 0.06
THRESH = 30
LOOK_DIST = 0.8

CAM_CENTER = np.array([0.0, -0.6, 0.35])
FORWARD = np.array([0.0, 0.7, -0.5]); FORWARD /= np.linalg.norm(FORWARD)
RIGHT = np.cross(FORWARD, np.array([0.0, 0.0, 1.0])); RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(RIGHT, FORWARD)
camL_pos = CAM_CENTER - RIGHT * B / 2
camR_pos = CAM_CENTER + RIGHT * B / 2

# ---------------- 序列参数 ----------------
N_SEQ = int(os.environ.get("N_SEQ", 6))
N_FRAMES = int(os.environ.get("N_FRAMES", 100))
MESH = os.path.expanduser("~/projects/PlanLiYe/assets/instrument_needle_driver.obj")
OUT_ROOT = os.path.expanduser("~/projects/PlanLiYe/data/v5")
SPLITS = ["val", "val", "train", "train", "train", "train"]   # 前两条留出

gs.init(backend=gs.cpu, seed=42)
scene = gs.Scene(show_viewer=False)
scene.add_entity(gs.morphs.Plane())
instr = scene.add_entity(
    gs.morphs.Mesh(file=MESH, pos=(10.0, 10.0, 10.0), euler=(0, 0, 0), fixed=True),
    surface=gs.surfaces.Default(color=(0.95, 0.95, 0.95)),
)
cam_left = scene.add_camera(pos=tuple(camL_pos), lookat=tuple(camL_pos + FORWARD * LOOK_DIST),
                            res=(RES_W, RES_H), fov=FOV)
cam_right = scene.add_camera(pos=tuple(camR_pos), lookat=tuple(camR_pos + FORWARD * LOOK_DIST),
                             res=(RES_W, RES_H), fov=FOV)
scene.build()

meta = {
    "res": [RES_W, RES_H], "fov": FOV, "f": f, "B": B, "thresh": THRESH,
    "camL_pos": list(camL_pos), "camR_pos": list(camR_pos),
    "forward": list(FORWARD), "right": list(RIGHT), "up": list(UP),
    "instrument": {"obj": MESH, "length_m": 0.1293, "type": "dVRK_Large_Needle_Driver_420006"},
    "n_frames": N_FRAMES, "split": {},
}

os.makedirs(OUT_ROOT, exist_ok=True)
scene.step()
bgL = cam_left.render()[0]
bgR = cam_right.render()[0]

quat0 = np.array([1.0, 0.0, 0.0, 0.0])       # (w,x,y,z)，Genesis 顺序
for s in range(N_SEQ):
    rng = np.random.default_rng(1000 + s)
    out_dir = f"{OUT_ROOT}/seq_{s:02d}"
    os.makedirs(f"{out_dir}/left", exist_ok=True)
    os.makedirs(f"{out_dir}/right", exist_ok=True)
    Image.fromarray(bgL).save(f"{out_dir}/bg_left.png")
    Image.fromarray(bgR).save(f"{out_dir}/bg_right.png")

    # 初始位姿：在视野中心附近随机一点，长轴接近竖直并带倾角
    pos = np.array([0.0, -0.20, 0.15]) + rng.uniform(-0.02, 0.02, 3)
    axis = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.15, 0.15), 1.0])
    axis /= np.linalg.norm(axis)
    # 由 +z 旋转到 axis（最小旋转）
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, axis); c = float(z @ axis); s_ = np.linalg.norm(v)
    if s_ < 1e-9:
        quat = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        v /= s_
        ang = np.arctan2(s_, c)
        quat = np.concatenate([[np.cos(ang / 2)], v * np.sin(ang / 2)])

    # 平滑运动：随机游走 + 缓慢漂移（约 1°/帧、0.3mm/帧）
    d_ang = np.array([0.0, 0.0, 0.0])
    vel = rng.uniform(-2e-4, 2e-4, 3)

    for i in range(N_FRAMES):
        d_ang = 0.85 * d_ang + rng.normal(0, 0.012, 3)      # 角速度平滑
        w = np.concatenate([[0.0], d_ang])                   # (w,x,y,z) 增量
        qd = quat + 0.5 * np.array([
            -w[1]*quat[1] - w[2]*quat[2] - w[3]*quat[3],
             w[0]*quat[1] + w[2]*quat[3] - w[3]*quat[2],
             w[0]*quat[2] - w[1]*quat[3] + w[3]*quat[1],
             w[0]*quat[3] + w[1]*quat[2] - w[2]*quat[1],
        ]) * 1.0
        quat = qd / np.linalg.norm(qd)

        vel = 0.9 * vel + rng.normal(0, 1e-4, 3)
        pos = pos + vel
        pos = np.clip(pos, [-0.03, -0.23, 0.12], [0.03, -0.17, 0.18])

        instr.set_pos(pos)
        instr.set_quat(quat)
        scene.step()

        rgbL = cam_left.render()[0]
        rgbR = cam_right.render()[0]
        Image.fromarray(rgbL).save(f"{out_dir}/left/frame_{i:04d}.png")
        Image.fromarray(rgbR).save(f"{out_dir}/right/frame_{i:04d}.png")

        label = {"frame": i, "instr1": {
            "pos": instr.get_pos().cpu().numpy().tolist(),
            "quat": instr.get_quat().cpu().numpy().tolist(),
        }}
        json.dump(label, open(f"{out_dir}/frame_{i:04d}.json", "w"), indent=2)

    meta["split"][f"seq_{s:02d}"] = SPLITS[s]
    json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=2)
    print(f"[{s+1}/{N_SEQ}] {out_dir}  split={SPLITS[s]}  pos={np.round(pos,3)}")

json.dump(meta, open(f"{OUT_ROOT}/meta.json", "w"), indent=2)
print(f"\n完成：{OUT_ROOT}")
