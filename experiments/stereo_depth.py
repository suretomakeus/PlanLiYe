"""
双目测深（改进版）
1. 平行光轴，基线沿相机右方向（与光轴垂直）
2. 背景差分分割：渲染无器械背景，取器械完整轮廓
3. 同时输出几何理论视差和测量视差，区分几何误差与测量误差
"""
import genesis as gs
import numpy as np
from PIL import Image
from scipy import ndimage

gs.init(backend=gs.cpu, seed=42)

# ---- 参数（唯一来源）----
RES_W, RES_H = 320, 240
FOV = 60
f = (RES_H / 2) / np.tan(np.radians(FOV / 2))   # 焦距 ≈ 207.8 px
B = 0.06                                        # 基线 6 cm
CENTER = np.array([0.0, -0.4, 0.25])            # 双目中心
BOX_POS = np.array([0.0, 0.0, 0.12])            # 器械放置位置
LOOK_DIST = 0.8                                 # lookat 的构造距离，无物理含义
THRESH = 30                                     # 背景差分阈值

# ---- 场景 ----
scene = gs.Scene(show_viewer=False)
plane = scene.add_entity(gs.morphs.Plane())
box = scene.add_entity(
    gs.morphs.Box(size=(0.02, 0.02, 0.15), pos=tuple(BOX_POS), fixed=True)
)

# ---- 相机几何：光轴共享，基线 ⟂ 光轴 ----
forward = BOX_POS - CENTER
forward = forward / np.linalg.norm(forward)     # 两相机共用的光轴
right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
right = right / np.linalg.norm(right)           # 水平向右，即基线方向

camL_pos = CENTER - right * B / 2
camR_pos = CENTER + right * B / 2

cam_left = scene.add_camera(
    pos=tuple(camL_pos), lookat=tuple(camL_pos + forward * LOOK_DIST),
    res=(RES_W, RES_H), fov=FOV,
)
cam_right = scene.add_camera(
    pos=tuple(camR_pos), lookat=tuple(camR_pos + forward * LOOK_DIST),
    res=(RES_W, RES_H), fov=FOV,
)
scene.build()

# ---- 背景：把器械移走，渲染一对图 ----
box.set_pos((10.0, 10.0, 10.0))
scene.step()
bgL = cam_left.render()[0]
bgR = cam_right.render()[0]

# ---- 目标：器械放回原位，渲染一对图 ----
box.set_pos(tuple(BOX_POS))
scene.step()
imgL = cam_left.render()[0]
imgR = cam_right.render()[0]

Image.fromarray(imgL).save("stereo_L.png")
Image.fromarray(imgR).save("stereo_R.png")

# ---- 背景差分分割 ----
def silhouette(img, bg, thresh=THRESH):
    diff = np.abs(img.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
    mask = diff > thresh
    labels, n = ndimage.label(mask)            # 连通域：只保留最大的块
    if n == 0:
        raise RuntimeError("未检测到器械，请检查 THRESH 或器械位置")
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    return labels == (np.argmax(sizes) + 1)

def centroid(mask):
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean()

maskL = silhouette(imgL, bgL)
maskR = silhouette(imgR, bgR)
Image.fromarray((maskL * 255).astype(np.uint8)).save("mask_L.png")
Image.fromarray((maskR * 255).astype(np.uint8)).save("mask_R.png")

uL, vL = centroid(maskL)
uR, vR = centroid(maskR)
print(f"左轮廓面积 {maskL.sum()} px，右轮廓面积 {maskR.sum()} px")
print(f"uL = {uL:.2f}，uR = {uR:.2f}")

# ---- 测量视差 与 几何理论视差 ----
d_meas = uL - uR

P_true = box.get_pos().cpu().numpy()             # 真值位置
Z_true = np.dot(P_true - camL_pos, forward)      # 沿光轴的深度（不是直线距离）
d_pred = f * B / Z_true                          # 几何理论视差

print(f"理论视差 d_pred = {d_pred:.2f} px")
print(f"测量视差 d_meas = {d_meas:.2f} px，偏差 {d_meas - d_pred:+.2f} px")

Z_est = f * B / d_meas
print(f"真值深度 Z_true = {Z_true:.3f} m")
print(f"估计深度 Z_est = {Z_est:.3f} m，误差 {abs(Z_est - Z_true)*100:.1f} cm "
      f"({100*abs(Z_est - Z_true)/Z_true:.1f}%)")