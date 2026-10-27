import genesis as gs
import numpy as np
from PIL import Image
import json, os

gs.init(backend=gs.cpu, seed=42)   # 固定随机种子，实验可复现

scene = gs.Scene(show_viewer=False)

plane = scene.add_entity(gs.morphs.Plane())

# 两个"器械"占位：细长盒子（以后换成 CAD 模型）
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

# ---- 输出目录结构 ----
out_dir = os.path.expanduser("~/projects/PlanLiYe/experiments/dataset")
os.makedirs(f"{out_dir}/left", exist_ok=True)
os.makedirs(f"{out_dir}/right", exist_ok=True)

N_FRAMES = 20   # 先采 20 组，验证流程
rng = np.random.default_rng(42)   # 可复现的随机数生成器

for i in range(N_FRAMES):
    # 器械随机位姿：位置在场景中央区域随机，姿态随机旋转
    for instr in [instr1, instr2]:
        x = rng.uniform(-0.2, 0.2)
        y = rng.uniform(-0.2, 0.2)
        z = rng.uniform(0.08, 0.15)
        instr.set_pos((x, y, z))
        # 随机朝向（简化：绕 z 轴随机转 + 随机倾斜）
        instr.set_quat(rng.uniform(-1, 1, 4) / np.linalg.norm(rng.uniform(-1, 1, 4)))

    scene.step()   # 让引擎更新一次状态

    rgb_l = cam_left.render()[0]
    rgb_r = cam_right.render()[0]

    Image.fromarray(rgb_l).save(f"{out_dir}/left/frame_{i:04d}.png")
    Image.fromarray(rgb_r).save(f"{out_dir}/right/frame_{i:04d}.png")

    # 真值标注
        # 真值标注（Tensor → numpy → Python 基本类型）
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
    print(f"[{i+1}/{N_FRAMES}] instr1 z={instr1.get_pos()[2]:.3f}")

print(f"\n完成！数据在 {out_dir}")