# STATUS —— 4.2 双目 6DoF 位姿重建

> 最后更新：2026-10-27 ｜ 本文件是唯一进度真相源，每轮 session 收尾更新
> 需求与误差预算见 `notes/requirements_4.2.md`（场景 / 指标 / 数据规格都从那里推）
> 环境搭建与逐日实现日志见 `notes/setup.md`

## 一句话状态

v4（50 帧，平行双目，单盒子 0.02×0.02×0.15 m）上：
**位置 0.78 cm / 长轴方向 0.97°（max 4.88°）**，已到测量噪声底。
下一阶段不是刷精度，而是**退化鲁棒性**（见「下一步」）。

## 已验证数字（`python reconstruct_6dof.py` 实跑输出）

| 环节 | 长轴（全部 50 帧） | 长轴（稳定帧 25） | 位置 |
|---|---|---|---|
| 原始（一阶法） | **0.97° / max 4.88°** | **0.72°** | **0.78 cm**（max 1.16） |
| 精化（端点重投影） | 4.39° / max 7.27° | 5.24° | 0.85 cm |
| 平滑（KF + α=0.5） | 4.58° / max 9.02° | 5.4° | 0.85 cm |
| 8 角点盒子矩匹配（离线，未入库） | **0.72° / max 3.69°** | — | **0.25 cm** |

- `corr(角度误差, -ln conf) = -0.54`（旧版 +0.89 是标签 bug 造出的假信号）
- 位置误差成分：**+7.6 mm 系统性 z 偏差**（std 仅 2.0 mm）——质心≠几何中心；模型拟合后降到 2.5 mm
- conf ∈ [27.7, 45.8]，中位数 38.2 → 旧阈值 `conf>=20` 命中全部帧
- 视差 d ≈ 29 px，深度 Z ≈ 0.42–0.45 m
- v3 位置基线：1.1 cm（含 1–2 cm 的 z 系统偏移，质心偏置）

> ⚠️ 旧数字 **17.8° / 48.8°** 已作废；「精化应降到 12–15°」的验收标准同样作废。

## 两个已定位的 bug（2026-10-27，均已修）

### 1. Genesis 四元数是 (w,x,y,z)，不是 (x,y,z,w) —— 造成虚假的 17.8°
- 证据：`genesis/utils/geom.py:210` → `w, x, y, z = quat`；`rigid_entity.py:305` 报错文案 `(w, x, y, z)`
- 实证：按 wxyz 解释，图像反推长轴 vs 真值 = **1.0° 平均**；按 xyzw 解释 = 17.8°
- 为什么长期没发现：盒子对长轴 180° 对称，w≈1 时两种解释只差 y 分量符号，前 20 帧几乎看不出来 → 误差随帧号单调涨到 49°，被误读成「姿态退化」
- 已修：`reconstruct_orientation.py:57`、`reconstruct_6dof.py:147`

### 2. refine() 的 ±π 跳变 —— 造成 1828 cm
- PCA 主轴 `d2` 符号任意 → `wrap(θp−θm)` 在 ±π 跳变；优化在真值处残差 −156.77（=−π×50），cost 33659，LM 被带出 1.4 m
- 端点 `pmax/pmin` 随符号对调，进一步放大
- 已修：角度折到 ±π/2（`fold`）、端点配对取最优、`least_squares(method="trf")`
- 附带修复：`reconstruct_6dof.py` 原先把 `p_ref` 贴到「原始」行，打印值并非原始值

## 已定方向（2026-10-27）

- 4.2 的「改进」主线 = **退化鲁棒性**（遮挡 / 噪声 / 模糊 / 内参扰动），不再在干净仿真上刷精度
- **允许使用完整器械网格**（原「不预设 CAD」放开）；「无标定」作为独立实验轴（f±20%），靠已知器械长度 L 做尺度自校准
- 精度计分：位置 cm、长轴 2DoF（度）；完整 6DoF 里的 roll 弱观测，报告需声明

## 下一步（按序）

- [x] **P0 修评估**：quat wxyz / `p_raw` 打印 / refine 不崩 / `stable` 用中位数
- [ ] **P0.5 需求冻结**：与老师确认场景与 5 mm/5°/30 fps（`notes/requirements_4.2.md` §7）——数据规格和方法都由它推
- [ ] **P1a 降级算子**：`experiments/degrade.py`（遮挡 / 噪声 / 模糊 / 降采样 / 内参扰动，作用在渲染图上）
- [ ] **P1b 网格化**：程序化器械网格（trimesh：轴杆 φ0.01×0.15 + 手柄）→ Genesis `morphs.Mesh`
- [ ] **P1c 网格拟合**：`experiments/pose_mesh.py`（距离变换 + Huber chamfer + 多 roll 初始化），目标 ≈0.2 cm / 0.7°
- [ ] **P1d 尺度自校准**：f 进优化变量，用已知长度 L 打破尺度简并 → f±20% 下位置不崩
- [ ] **P2 台架**：`experiments/benchmark_robust.py`，条件 × 方法 × 3 seed，出成功率/悬崖点曲线
- [ ] **P3 数据扩容**：500 帧 × 3 seed；v5 双器械 + 真实遮挡（场景内放遮挡物）
- [ ] **P4 开源对比**：FoundationPose / Gen6D（RGB + 双目三角化伪深度），方法对比表

## 文件地图

| 文件 | 作用 | 状态 |
|---|---|---|
| `data/v1 … v4/` | 数据集（v4 = 当前主力：50 帧位置+姿态；v3 = 位置） | ✅ |
| `experiments/collect/collect_data_v4.py` | 采集（位置+姿态游走，平行双目） | ✅ |
| `experiments/reconstruct/reconstruct_6dof.py` | 一阶法 + 精化 + 加权 + 平滑 + 评估 | ✅ P0 已修 |
| `experiments/reconstruct/reconstruct_orientation.py` | 朝向一阶法 | ✅ P0 已修 |
| `experiments/reconstruct/trajectory_reconstruct.py` | 位置一阶法（v3 验证 1.1 cm） | ✅ |
| `experiments/legacy/` | 早期验证脚本（hello_genesis / stereo_* / project_check） | 存档 |
| `experiments/outputs/` | 图件产物（eval_6dof.png、trajectory_3d.png 等） | — |
| `experiments/{collect,reconstruct}/` 下待建 | `pose_mesh.py` `degrade.py` `benchmark_robust.py` | ⬜ P1/P2 |

## 坑（踩过才有的）

1. WSL 内跑；PowerShell 里 conda 必炸
2. 移植已验证代码 = 复制粘贴，禁止凭记忆重写
3. 平行光轴：`lookat = 各自 pos + 同一方向`；相同 lookat = toe-in，Z=fB/d 不成立
4. **Genesis 四元数 (w,x,y,z)**（旧笔记写的 xyzw 是错的）
5. OSMesa 无深度/分割通道，只能用 RGB（P4 的伪深度靠双目三角化）
6. 朝向用 abs(dot) 比较（PCA 轴无头尾）；位置用 cm、朝向用度
7. 均匀方块的 roll 与头尾不可恢复，评估口径是「长轴」，报告必须声明
8. 增益只能来自独立新信息；同一批测量换个顺序再用是恒等变换，增益为零
