"""preview_mesh.py — 与 v4 相同相机配置下渲几帧，检查形状/亮度/单帧耗时。"""
import genesis as gs
import numpy as np
import os, time
from PIL import Image

OBJ = os.path.expanduser("~/projects/PlanLiYe/assets/instrument_needle_driver.obj")
OUTDIR = os.path.expanduser("~/projects/PlanLiYe/assets")

RES_W, RES_H, FOV = 320, 240, 60
CAM_CENTER = np.array([0.0, -0.6, 0.35])
FORWARD = np.array([0.0, 0.7, -0.5]); FORWARD /= np.linalg.norm(FORWARD)
RIGHT = np.cross(FORWARD, [0.0, 0.0, 1.0]); RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(RIGHT, FORWARD)

gs.init(backend=gs.cpu, seed=0)
scene = gs.Scene(show_viewer=False)
scene.add_entity(gs.morphs.Plane())
instr = scene.add_entity(
    gs.morphs.Mesh(file=OBJ, pos=(0.0, -0.2, 0.15), euler=(20, 0, 30), fixed=True),
    surface=gs.surfaces.Default(color=(0.95, 0.95, 0.95)),
)
cam = scene.add_camera(pos=tuple(CAM_CENTER), lookat=tuple(CAM_CENTER + FORWARD * 0.8),
                       res=(RES_W, RES_H), fov=FOV)
scene.build()
scene.step()

for i in range(5):
    instr.set_pos((0.0, -0.2 + 0.004 * i, 0.15))
    scene.step()
    t0 = time.time()
    img = cam.render()[0]
    dt = time.time() - t0
    Image.fromarray(img).save(f"{OUTDIR}/preview_{i}.png")
    print(f"frame {i}: {dt*1000:.0f} ms  max={img.max()} mean={img.mean():.1f}")

bg = cam.render()[0]
print("done")
