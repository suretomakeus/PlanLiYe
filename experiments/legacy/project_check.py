import genesis as gs
import numpy as np
from PIL import Image

gs.init(backend=gs.cpu, seed=42)

RES_W, RES_H = 320, 240
FOV = 60
CAM_POS = np.array([0.4, -0.3, 0.4])      # 唯一的相机参数来源
CAM_LOOKAT = np.array([0.0, 0.0, 0.1])

scene = gs.Scene(show_viewer=False)
plane = scene.add_entity(gs.morphs.Plane())
box = scene.add_entity(
    gs.morphs.Box(size=(0.02, 0.02, 0.15), pos=(0, 0, 0.12), fixed=True)
)
cam = scene.add_camera(
    pos=tuple(CAM_POS), lookat=tuple(CAM_LOOKAT), res=(RES_W, RES_H), fov=FOV
)
scene.build()

def predict_pixel(P, cam_pos, lookat, fov, res_w, res_h):
    """纯几何：世界点 → 像素 (u, v)，同时返回深度"""
    forward = lookat - cam_pos
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    d = P - cam_pos
    depth = np.dot(d, forward)
    x = np.dot(d, right)
    y = np.dot(d, up)

    f = (res_h / 2) / np.tan(np.radians(fov / 2))
    u = f * x / depth + res_w / 2
    v = -f * y / depth + res_h / 2   # 图像 v 向下
    return u, v, depth

def measure_pixel(rgb):
    """从渲染图量出器械的白色质心 (u, v)"""
    gray = np.array(Image.fromarray(rgb).convert("L")).astype(float)
    mask = gray > 128
    if mask.sum() == 0:
        return None
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean()

# 多个位置测试，覆盖 u 和 v 两个方向
test_points = [
    (0.00,  0.00, 0.12),
    (0.05,  0.00, 0.12),
    (-0.05, 0.03, 0.10),
    (0.03, -0.04, 0.16),
]

print(f"{'P_world':>26} | {'pred (u,v)':>16} | {'meas (u,v)':>16} | err_px")
for P in test_points:
    box.set_pos(P)
    scene.step()                          # 让场景状态更新
    rgb = cam.render()[0]

    u_p, v_p, depth = predict_pixel(np.array(P), CAM_POS, CAM_LOOKAT, FOV, RES_W, RES_H)
    m = measure_pixel(rgb)
    if m is None:
        print(P, "未检测到器械")
        continue
    u_m, v_m = m
    err = np.hypot(u_p - u_m, v_p - v_m)
    print(f"{str(P):>26} | ({u_p:6.1f},{v_p:6.1f}) | ({u_m:6.1f},{v_m:6.1f}) | {err:5.2f}")