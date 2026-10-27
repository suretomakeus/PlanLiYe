import genesis as gs
from PIL import Image

gs.init(backend=gs.cpu)

scene = gs.Scene(show_viewer=False)

plane = scene.add_entity(gs.morphs.Plane())
box = scene.add_entity(
    gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0, 0, 0.5))
)

# ---- 双目相机：两台除水平位置外完全一致 ----
BASELINE = 0.06   # 基线 6cm，接近人眼间距，也是常见双目相机规格
cx, cy, cz = 1.0, -1.0, 1.0   # 相机组的中心位置

cam_left = scene.add_camera(
    pos=(cx - BASELINE/2, cy, cz),
    lookat=(0, 0, 0.3),
    res=(320, 240),
    fov=60,
)
cam_right = scene.add_camera(
    pos=(cx + BASELINE/2, cy, cz),
    lookat=(0, 0, 0.3),
    res=(320, 240),
    fov=60,
)

scene.build()

# ---- 两台同时拍照 ----
rgb_l = cam_left.render()[0]    # [0] 只取 RGB，其他通道 OSMesa 下可能是 None
rgb_r = cam_right.render()[0]

print("左图形状:", rgb_l.shape)
print("右图形状:", rgb_r.shape)

Image.fromarray(rgb_l).save("stereo_left.png")
Image.fromarray(rgb_r).save("stereo_right.png")
print("已保存 stereo_left.png / stereo_right.png")

# ---- 物体真值（将来写进标注文件的就是这些）----
print("方块真值位置:", box.get_pos())