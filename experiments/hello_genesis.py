import genesis as gs

gs.init(backend=gs.cpu)

scene = gs.Scene(show_viewer=False)

plane = scene.add_entity(gs.morphs.Plane())
cube = scene.add_entity(
    gs.morphs.Box(
        size=(0.1, 0.1, 0.1),
        pos=(0, 0, 2.0),
    )
)

scene.build()

# ---- 新增：状态记录与事件检测 ----
dt = 0.01                    # 每步的物理时间（秒）
landed = False               # 是否已检测到落地
rest_started = None          # 开始静止的时刻
rest_count = 0               # 连续“几乎不动”的步数

for i in range(150):
    scene.step()

    pos = cube.get_pos()          # 当前位置 (x, y, z)
    z = float(pos[2])             # 高度

    # 每 10 步（0.1 秒）打印一次状态
    if i % 10 == 0:
        print(f"t={i*dt:5.2f}s  z={z:.4f} m  pos=({pos[0]:.3f}, {pos[1]:.3f}, {z:.3f})")

    # 事件 1：落地检测（首次 z 低于某个阈值）
    # 方块边长 0.1m，落地静止时中心高度应为 0.05m
    if not landed and z < 0.07:
        print(f">>> 落地！ t={i*dt:.2f}s, 中心高度 z={z:.4f} m")
        landed = True

    # 事件 2：静止检测（连续 20 步位置变化都极小）
    if landed:
        # 简单方法：看高度是否稳定在 0.05 附近
        if abs(z - 0.05) < 0.001:
            rest_count += 1
        else:
            rest_count = 0
        if rest_count == 20 and rest_started is None:
            print(f">>> 判定静止： t={i*dt:.2f}s（连续 0.2 秒高度稳定在 0.05m）")
            rest_started = i * dt

print("\n==== 总结 ====")
print(f"落地时刻: {landed}")
print(f"静止时刻: {rest_started}s" if rest_started else "100 步内未完全静止")