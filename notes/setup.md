## 2026-11-19 第一轮：提案对齐 + 输入数据补齐 ✅

### 为什么要对齐提案

读了 `PlanLiYe.docx`（研究目标）和正式计划书 `AIR5050_Project_Proposal_226040474_LiYe.docx`，发现：
- 早期内部文档（`requirements_4.2.md`）里的\"B2=WAPR、B3 当主线\"**已作废**；
- 正式提案的三配置是 **B1 几何 / B2 few-shot 神经估计 / M = B2+双目约束精化**；
- 提案 §1：**\"事前并不给定器械已有的 CAD 模型\"** → 部署时无 CAD，主线必须是 few-shot（B2+M），不能用 WAPR（需要 CAD）；
- 提案 §3.4：三配置用**相同的序列划分、参考视图、可见性判定**对比。

**决定**：
- B2 定为 **FoundationPose**（CVPR 2024 Highlight，NVlabs 官方代码，★3704）。提案点名的 Lu et al.《Few-Shot 6D Pose Estimation…》(Electronics 2026) 无公开代码，故用同路线、更强且官方维护的代表。
- WAPR 从\"主竞争方法\"降为\"选型证据\"（不进三配置主表），作用是证明：(1) 学习方法打不过几何基线，(2) 深度必须真实（常量深度崩）。
- 三处文档冲突的判定见 `notes/requirements_alignment.md`（新建）。

### 数据补齐

**为什么要补**：FoundationPose / 其他 few-shot 方法都需要 4-8 张参考图 + 深度约束。提案要求每帧输出\"尖端位置\"。v5 采集时没想到这些，现补上。

#### 1. 真值深度 + 掩码（2026-11-19 新建）

**脚本**：`experiments/collect/collect_depth_v5.py`（复制 v5 采集的运动生成，只加深度和分割）
- 核心：两相机各 100 帧、每帧存 `depth.npz` + `mask.npz`
- 校验：逐帧对比新渲的位姿和 v5 真值（偏差必须 ≤ 1e-5），确保运动完全一致
- 掩码自动判别：Genesis 的分割图里实体 idx + 1，掩码需要\"非零且占 50–10%之间\"，否则回退到\"找最小的非背景团\"

**实测验证**（`data/v5_depth`）：
- 深度单位：米（实测物体 ~0.44 m，背景 = far = 20 m）
- 掩码像素：中位 199–216（占画面 0.27–0.29%）
- **点云独立校验**：用深度反投影的 3D 点云
  - 跨度 12.4–12.8 cm ≈ CAD 最大边 12.93 cm ✅
  - **沿杆深度跨度 6.2–7.7 cm** ← 这是常量深度会崩的原因
  - 主轴与真值长轴夹角 **0.12–0.49°** ✅
  - 质心到真值中心 **0.32 cm** ✅
- 产物：`data/v5_depth/seq_XX/{depth_left,depth_right,seg_left,seg_right}/frame_XXXX.npz` × 1200

#### 2. 参考视图 × 8（2026-11-19 新建）

**脚本**：`experiments/collect/collect_ref_views_v5.py`
- 器械固定在 v5 seq_00 第 0 帧的真值位姿
- 相机绕器械 8 个方位（45° 间隔），距离 0.4525 m（与采集一致）
- 每张存 `rgb.png` / `mask.png` / `depth.npz` / `pose.json`（含 `pose_cv` 和 `pose_gl` 两种约定）

**关键发现**：
- 两张图两两平均像素差 7–22（0–255），但**器械本身只占 12 × 54 像素**
- 8 个方位下外观几乎不变 → few-shot 方法能拿到的物体线索很少 ❓

**产物**：`data/v5_ref_views/view_00..07/{rgb.png, mask.png, depth.npz, pose.json}` × 8

#### 3. 尖端标注（2026-11-19 新建）

**脚本**：`experiments/collect/make_tip_annotation.py`
- 需求：提案要求输出\"器械尖端位置\"
- 做法：求尖端在物体坐标系的固定坐标，用每帧真值位姿换算即得世界系尖端

**判据**（第一次判反了，已改正）：
- 几何判别：两端各取最后 1 cm
  - +z 端：14136 个顶点，最大半径 5.89 mm，**几何复杂**
  - −z 端：134 个顶点，半径 4.22 mm，**稀疏**
- 渲染核对：相机凑近两端各拍一张
  - +z 端：可见钳口小件结构 ✅
  - −z 端：齐平切断面 ✅
- **结论**：尖端在 **+z**，坐标 (0, 0, +6.467 cm) 物体系

**产物**：`data/v5_annotations/tip.json`

### 三处文档冲突的书面判定

详见新建的 `notes/requirements_alignment.md`（表格形式）：
- **部署时能不能用 CAD**：提案说\"事前并不给定\"→ 以提案为准，无 CAD
- **B2 是什么**：提案的是 few-shot 估计器（不要 CAD），WAPR 不符 → WAPR 降级
- **B3 存不存在**：提案的三配置里没有 B3 → B3 只是\"有 CAD 时的上界\"，不进主表

### 文档补充（2026-11-19）

- **新建 `notes/requirements_alignment.md`**：提案 vs 现状 vs 缺口，6 大类要求一一核对，冲突做判定（表格）
- **新建 `notes/concepts.md`**：小白版概念解释（CAD / 渲染 / B1/B2/M / WAPR / 四种深度源 / 常听的词）
- **改 `docs/explainer.html` §10**：B3 改成 M，去掉\"必须拿精确 CAD\"，加 WAPR 定位（选型证据）；§11 时间线维持 W8–14
- **改 `notes/STATUS.md` 头**：补了两份新文档的链接；列出三配置定案；标注 B2 待做
- **改 `notes/STATUS.md` 已验证表格**：加 v5_depth / v5_ref_views / tip.json 三行，逐个标注验证指标

### 回归测试

```bash
$ experiments/reconstruct/check_v4.sh
v4 数据上 B1：位置 0.78 cm / 长轴 0.97° ✅（与上次一致）
```

### 全貌检查

| 模块 | 现状 |
|---|---|
| B1 几何基线 | ✅ 0.18 cm / 0.79°，已验证 |
| v5 RGB 数据 | ✅ 600 帧×2 相机 |
| v5 真值深度+掩码 | ✅ 600 帧×2 相机，独立校验完成 |
| v5 参考视图 ×8 | ✅ 含 pose_cv / pose_gl 两套外参 |
| 尖端标注 | ✅ 几何+渲染双重核对 |
| **B2 (FoundationPose)** | ⬜ 待跑通 |
| M 双目约束精化 | ⬜ 待实现 |

### 已知坑与下一步

- **参考视图外观线索少**：8 张图的器械外观分别很小（0.27% 画面），没有纹理，两两差异 7–22 像素（0–255）。这对 few-shot 精度的影响待 B2 实测。
- **下一步**：Kaggle 装 FoundationPose（或 Gen6D）→ 先跑参考图模式（对齐\"部署无 CAD\"）→ 比较 B1/B2/M 三条线。
