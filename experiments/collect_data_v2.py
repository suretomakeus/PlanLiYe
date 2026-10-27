import genesis as gs
import numpy as np
from PIL import Image
import json, os

gs.init(backend=gs.cpu, seed=42)

scene = gs.Scene(show_viewer=False)

plane = scene.add_entity(gs.morphs.Plane())

instr1 = scene.add_entity(
    gs.morphs.Box(size=(0.02, 0.02, 0.15), pos=(0, 0, 0.1))
)
instr2 = scene.add_entity(
    gs.morphs.Box(size=(0.02, 0.02, 0.15), pos=(0.2, 0, 0.1))
)

BASELINE = 0.06
cx, cy, cz = 1.0, -1.0, 1.0
cam_left = scene.add_camera(pos=(cx-BASELINE/2, cy, cz), lookat=(0.1, 0, 0.1), res=(320, 240), fov=60)
cam_right = scene.add_camera(pos=(cx+BASELINE/2, cy, cz), lookat=(0.1, 0, 0.1), res=(320, 240), fov=60)

scene.build()

out_dir = os.path.expanduser("~/projects/PlanLiYe/experiments/dataset_v2")
os.makedirs(f"{out_dir}/left", exist_ok=True)
os.makedirs(f"{out_dir}/right", exist_ok=True)

N_FRAMES = 50          # v2 采 50 帧——连续轨迹需要更长的序列才有意义
rng = np.random.default_rng(42)

# ===== v2 核心改动 1：状态在循环外初始化，循环内演化 =====
# 两个器械各自独立的运动状态（起始位姿）
pos1 = np.array([0.0, -0.05, 0.12])
quat1 = np.array([0.0, 0.0, 0.0, 1.0])    # (x,y,z,w)，单位四元数 = 无旋转

pos2 = np.array([0.2, 0.05, 0.12])
quat2 = np.array([0.0, 0.0, 0.0, 1.0])

# 每帧的最大变化量（模拟手持的平滑缓慢运动）
POS_STEP = 0.005     # 每帧位置最多变 5mm
ROT_STEP = 0.02      # 每帧四元数每个分量最多变 0.02

for i in range(N_FRAMES):
    # ===== v2 核心改动 2：位姿 = 上一帧 + 小扰动（连续，不瞬移）=====
    pos1 = pos1 + rng.uniform(-POS_STEP, POS_STEP, 3)
    pos2 = pos2 + rng.uniform(-POS_STEP, POS_STEP, 3)

    quat1 = quat1 + rng.uniform(-ROT_STEP, ROT_STEP, 4)
    quat1 = quat1 / np.linalg.norm(quat1)      # 归一化：保持单位四元数（合法旋转）
    quat2 = quat2 + rng.uniform(-ROT_STEP, ROT_STEP, 4)
    quat2 = quat2 / np.linalg.norm(quat2)

    # 应用到场景
    instr1.set_pos(pos1);  instr1.set_quat(quat1)
    instr2.set_pos(pos2);  instr2.set_quat(quat2)

    scene.step()

    rgb_l = cam_left.render()[0]
    rgb_r = cam_right.render()[0]

    Image.fromarray(rgb_l).save(f"{out_dir}/left/frame_{i:04d}.png")
    Image.fromarray(rgb_r).save(f"{out_dir}/right/frame_{i:04d}.png")

    label = {
        "frame": i,
        "instr1": {
            "pos": instr1.get_pos().cpu().numpy().tolist(),
            "quat": instr1.get_quat().cpu().numpy().tolist(),
        },
        "instr2": {
            "pos": instr2.get_pos().cpu().numpy().tolist(),
            "quat": instr2.get_quat().cpu().numpy().tolist(),
        },
    }
    with open(f"{out_dir}/frame_{i:04d}.json", "w") as f:
        json.dump(label, f, indent=2)

    print(f"[{i+1}/{N_FRAMES}] instr1 pos=({pos1[0]:.3f},{pos1[1]:.3f},{pos1[2]:.3f})")

print(f"\n完成！数据在 {out_dir}")