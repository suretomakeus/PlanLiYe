# STATUS —— 4.2 双目 6DoF 位姿重建

> **接手先读项目根 `HANDOFF.md`**（当前状态速览 + 项目叙事 + 用户偏好 + 口径更正 + 只读核对命令）。
> 头部「一句话状态」是 11-19 旧快照；最新结论看文件末尾「M 口径重大更正」
> 与「2026-11-21 提案 §3 轨迹量化指标补齐」。
> 最后更新：2026-11-21 ｜ 本文件是唯一进度真相源，每轮 session 收尾更新
> 原理讲解（面向新手，图文 + 交互）：`docs/explainer.html`
> **提案要求 ↔ 现状 ↔ 缺口：`notes/requirements_alignment.md`（有冲突时以提案为准）**
> 概念解释（术语对照）：`notes/concepts.md`
> 需求与误差预算见 `notes/requirements_4.2.md`（场景 / 指标 / 数据规格都从那里推）
> 环境搭建与逐日实现日志见 `notes/setup.md`

## 一句话状态

**B1 几何基线已完成并达标**，两套数据：

- **v5 真实器械（主基线）**：位置 0.19 cm / 长轴 1.01°（median 0.18 cm / 0.79°），600 帧全有效，成功@2cm&5° 99.8%
- **v4 方块（回归测试集）**：位置 0.78 cm / 长轴 0.97°——每次改代码先跑它，数字变了就是 bug

**2026-11-19 第二次更新：对齐了提案，方向重新拍板。**

- 读了 `PlanLiYe.docx` 和正式计划书，发现之前的"B2 = WAPR / B3 当主线"是拿早期内部文档当要求，**已作废**（判定见 `notes/requirements_alignment.md`）。
- 提案的三配置是：**B1 几何 / B2 few-shot 神经估计器 / M = B2 + 双目约束精化**。**B2 和 M 目前一行数字都没有。**
- **B2 定为 FoundationPose**（CVPR 2024 Highlight，官方代码 `NVlabs/FoundationPose`），先用参考图模式（提案要求部署无 CAD）；备选 Any6D（CVPR 2025）→ Gen6D（2022）。
- WAPR 保留为**选型证据**，不进主对比表。
- 数据补齐：`data/v5_depth`（600 帧真值深度+掩码）、`data/v5_ref_views`（8 张参考视图）、`data/v5_annotations/tip.json`（尖端标注）。

**2026-11-19 第三次更新（WorkBuddy 收尾）**：

- 仓库清理：session 对话导出与 `experiment.text` 移入 `notes/archive/`；README 文件地图同步。
- 旧口径修正：下方 WAPR 一节标题改为"W3 选型证据"（原误写"B2 WAPR"）；「已定方向（2026-10-27）」节中"允许完整器械网格"已标注作废（部署无 CAD，以提案为准）。
- **B2 Kaggle 全套脚本已写好（未实跑）**：`prepare_b2_data.py`（数据转官方格式 + 自检）、`run_b2_foundationpose.py`（NeRF 建模 + 逐帧 register）、`kaggle_kernel/run_b2.py` + `run_all_b2.sh` + 两个 `-b2.json` metadata。官方 ref_views 格式与推理 API 均已核实 FoundationPose 源码，非凭记忆。
- 交接单 `C:\Users\17727\.opencode\plan\HANDOFF.md` 已重写为当前状态（旧版待办全部完成，防止新 session 重复执行）。
- 数据集 `yeleewe/b2-foundationpose-data`、内核 `yeleewe/b2-foundationpose-ref-view-mode-on-v5-instrument` 已上传/推送；v1 于 18:47 报 ERROR（日志在 `experiments/outputs/b2_kaggle/`）。
- **v1 三处失败原因与修复**：① `/kaggle/input` 只读 → 参考视图先复制到 `/kaggle/working/b2_work`；② `build_all.sh` 硬编码 `cd /kaolin` 且无 `set -e`，Boost 缺库使 mycpp（estimater.cluster_poses 硬依赖）没编出却 rc=0 → 显式 cmake+make + 导入验证；③ 官方 model-free 需 kaolin+mycuda，Kaggle 镜像 py3.13/torch2.11 大概率装不上 → 预检失败自动走**参考视图 RGB-D 反投影融合网格**兜底（Poisson，失败则 PCA 圆柱；不用给定 CAD）。**这是对官方 NeRF 的工程替代，报告必须声明。** v2 已推送并在跑。

## 已验证数字

### v5 真实器械 · B1（主基线，`python evaluate_baseline.py`）

| 指标 | 值 |
|---|---|
| 数据 | 6 序列 × 100 帧，dVRK Large Needle Driver，600/600 帧有效 |
| 位置 | mean **0.19 cm** / median 0.18 / P95 0.36 / max 0.50 |
| 长轴 | mean **1.01°** / median 0.79 / P95 2.63 / max 5.22 |
| 成功率 | @≤2cm&≤5° **99.8%**；@≤1.5cm&≤5° **99.8%** |
| ATE / 单帧 | 0.21 cm / 26.8 ms |

产物：`outputs/b1_v5_frames.csv`、`b1_v5_summary.json`、`b1_v5_error_hist.png`、`b1_v5_error_trace.png`

### v5 真实器械 · W3 选型证据 WAPR（Kaggle 免费 T4，600 帧，`report_w3.py`）

| 方法 | 位置中位 / P95 | 长轴中位 / P95 | 成功@2cm&5° | ms/帧 |
|---|---|---|---|---|
| B1 几何基线 | **0.18** / **0.36** cm | **0.79** / 2.63° | 99.8% | **26.8** |
| WAPR + 沿轴深度 | 0.31 / 0.56 cm | 0.89 / **2.32°** | **100%** | 679 |
| WAPR + 常量深度（消融） | 53.93 / 93.05 cm | 35.51 / 47.01° | 0% | 693 |

> **定位**：WAPR 不属于提案的三配置，它是"选型证据"（见 `notes/requirements_alignment.md`）。
> 它需要 CAD + 深度，和提案"部署时不给定 CAD"冲突，不能顶替 B2。
>
> **谁更好（别写错）**：中位精度上 **B1 全面更好**（位置 0.18 vs 0.31 cm，长轴 0.79 vs 0.89°）；
> WAPR 只在误差尾部（长轴 P95 2.32 vs 2.63°、最大 4.69 vs 5.22°）和成功率（100% vs 99.8%）略好，单帧慢 25 倍。

- 位姿约定 `direct_ydown`（y 轴翻转 + 物体→相机）。同数据另外 3 种组合是 12–48 cm / 43–70°，差了一个数量级以上，说明这组约定是真对的，不是碰巧挑出来的。
- 分序列位置中位：seq_00 0.18 / seq_01 0.48 / seq_02 0.24 / seq_03 0.32 / seq_04 0.30 / seq_05 0.30 cm，6 条序列全部有效 100/100 帧。
- **深度来源必须写清楚**：深度图是 B1 从图像反推的 3D 中心线逐像素生成的，既不是真值、也不是真实深度相机。所以这组数字的含义是「B1 给的深度 + WAPR 精化」，不是「WAPR 独立从传感器深度出发」。真正比"方法上限"时要注意这一点。
- 消融结论：把深度换成常量 0.4437 m 后，位置误差从 0.31 cm 崩到 53.9 cm（自选最不坏的约定也有 47.8 cm）。**WAPR 对深度图的"三维形状"极敏感**，深度必须沿器械长轴变化，不能用一个数糊满。
- 产物：`outputs/w3_kaggle/`（`w3_summary_new.json` / `w3_summary_const.json` / `w3_frames_*.csv` / 完整日志）、汇总 `outputs/w3_compare.json`

### 提案要求的输入数据（2026-11-19 新建，全部已验证）

| 数据 | 路径 | 内容与验证 |
|---|---|---|
| 真值深度 + 掩码 | `data/v5_depth/seq_XX/{depth_left,depth_right,seg_left,seg_right}/` | 600 帧 × 2 相机。深度单位米（实测：物体 ~0.44 m，远平面 20 m）。**逐帧核对过和 v5 真值位姿一致（偏差 ≤ 7.4e-9 m / 3.0e-8）** |
| 参考视图 | `data/v5_ref_views/view_00..07/` | 8 张，含 `rgb.png` / `mask.png` / `depth.npz` / `pose.json`（含 `pose_cv` 和 `pose_gl` 两种约定）。相机绕器械 8 个方位，距离 0.4525 m、分辨率与采集一致 |
| 尖端标注 | `data/v5_annotations/tip.json` | 尖端在物体系 (0, 0, +6.47 cm)；用每帧真值位姿换算即得世界系尖端 |

**深度的独立校验**（`data/v5_depth`，用深度反投影的 3D 点云）：

- 点云跨度 12.4–12.8 cm ≈ CAD 最大边 12.93 cm ✅
- **沿杆深度跨度 6.2–7.7 cm** —— 这就是"常量深度会崩到 53.9 cm"的原因 ✅
- 点云主轴与真值长轴夹角 **0.12–0.49°** ✅
- 点云质心到真值中心 **0.32 cm** ✅
- 掩码像素中位 199–216（占画面 0.27%–0.29%）✅

**参考视图的实测发现**：8 张图两两平均像素差 7–22（0–255），但**器械本身只占 12 × 54 像素**，8 个方位下外观几乎不变 → few-shot 方法能拿到的物体线索很少。对 B2 精度的影响待实测。

**尖端判据**（第一次判反了，已修）：+z 端最后 1 cm 有 14136 个顶点、最大半径 5.89 mm，另一端只有 134 个顶点、半径 4.22 mm；渲染凑近核对，+z 端可见钳口小件，−z 端是齐平切断面 → **尖端在 +z**。

### v4 方块 · 回归测试集（`python reconstruct_6dof.py`）

| 环节 | 长轴（50 帧） | 位置 |
|---|---|---|
| 原始（一阶法） | **0.97° / max 4.88°** | **0.78 cm**（max 1.16） |
| 精化（端点重投影） | 4.39° | 0.85 cm |
| 平滑（KF + α=0.5） | 4.58° | 0.85 cm |
| 8 角点盒子矩匹配（离线验证） | 0.72° | 0.25 cm |

- `corr(角度误差, -ln conf) = -0.54`（旧版 +0.89 是标签 bug 造出的假信号）
- v4 的位置误差是 **+7.6 mm 系统性 z 偏差**（std 2.0 mm）；v5 细杆没有这个偏置，所以降到 0.19 cm
- conf ∈ [27.7, 45.8]，中位数 38.2 → 旧阈值 `conf>=20` 命中全部帧
- 视差 d ≈ 29 px，深度 Z ≈ 0.42–0.45 m
- v3 位置基线：1.1 cm（含 1–2 cm 的 z 系统偏移，质心偏置）

> ⚠️ 旧数字 **17.8° / 48.8°** 已作废；「精化应降到 12–15°」的验收标准同样作废。

### W2 退化台架（2026-11-17，`python benchmark_robust.py`，600 帧 × 17 配置）

| 坏条件 | 位置中位 / P95 | 越线点 |
|---|---|---|
| 干净 | 0.18 / 0.36 cm | — |
| 遮挡 20 / 40 / 60% | 1.30 / 2.44 / 3.52 cm（中位） | **≈35% 遮挡超过 2 cm** |
| 噪声 σ=5 / 10 / 20 | 0.21 / 0.37 cm；σ=20 时 **0/600 有效** | 位置不会，长轴 σ=10 时 P95 9.9° |
| 模糊 k=3 / 5 | 0.37 / 0.55 cm | 不会 |
| 缩小 2× / 4× | 0.37 / 0.47 cm | 不会（长轴 P95 到 11°） |
| f 错 ±10 / ±20% | 4.4 / 8.8 cm | **10% 即超** |
| 主点错 ±10 px | 约 3.0 cm | **10 px 即超** |

- 敏感度排序：**内参错 > 遮挡 > 噪声 ≈ 模糊 ≈ 降采样**；f 错 20% 的 8.8 cm 与手算一致
- 遮挡是简化做法（左右各自按自己 PCA 主轴切末端段），非世界系同一遮挡物；60% 时跳变 14.3% 含此因素
- 可观测性（`python observability_probe.py`，40 帧）：
  - **f 自标定不可行**：f 改成 1.0/1.05/1.1/1.2 倍后，反投影误差全是 0，但深度从 0.441 m 变到 0.530 m（真实误差 8.5 cm）→ 图像分不出「f 错」和「物体远近错」
  - **长度法补遮挡不行**：标称长度 0.1293 m ÷ 轮廓像素长，未遮挡就差 8.05 cm，挡 40% 差 42.8 cm；因为分割只拿到亮的那段（51 px），不是完整 12.9 cm（理论 61 px）→ M 必须走网格与可见部分的对应（模型化），不是简单公式
- 产物：`outputs/w2_robust_frames.csv`、`w2_robust_summary.json`、`w2_robust_curves.png`、`w2_degrade_vis.png`
- 回归：check_v4.sh 仍 0.8 cm / 1.0°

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

## 已定方向（2026-10-27，第 2 条已被 2026-11-19 提案对齐推翻）

> ⚠️ 本节为历史决策存档。第 1、3 条仍有效；第 2 条「允许使用完整器械网格」**已作废**：部署时不给 CAD（以 PlanLiYe.docx / 正式提案为准），网格只允许在仿真里造数据、以及作为"有 CAD 时的上界对照"。尺度自校准的表述同样受 W2 可观测性结论约束（f 自标定不可行，见上文 W2 节）。

- 4.2 的「改进」主线 = **退化鲁棒性**（遮挡 / 噪声 / 模糊 / 内参扰动），不再在干净仿真上刷精度
- ~~允许使用完整器械网格~~（2026-11-19 起以提案为准：部署无 CAD）；「无标定」作为独立实验轴（f±20%）
- 精度计分：位置 cm、长轴 2DoF（度）；完整 6DoF 里的 roll 弱观测，报告需声明

## 下一步（按序）

- [x] **P0 修评估**：quat wxyz / `p_raw` 打印 / refine 不崩 / `stable` 用中位数
- [x] **B1 正式基线**：真实器械 v5，6×100 帧，0.19cm / 1.01°，成功 99.8%
- [x] **W2 退化台架**：`experiments/reconstruct/degrade.py` + `benchmark_robust.py`（遮挡/噪声/模糊/降采样/内参扰动，作用在渲染图上）
- [x] **W2 可观测性实验（go/no-go）**：f 自标定不可行；长度法补遮挡不行 → M 走网格模型化（`observability_probe.py`）
- [x] **W3 选型 benchmark（已重定性）**：WAPR（ECCV 2026）在 Kaggle 免费 T4 上跑完 600 帧——位置 0.31 cm / 长轴 0.89°。**它不是提案的 B2**（要 CAD + 深度），保留为"选型证据"：即使给 CAD，学习方法在细杆上也打不过几何；常量深度消融崩到 53.9 cm。坑与步骤见 setup.md「2026-11-19」节。
- [x] **提案对齐（2026-11-19）**：读完 `PlanLiYe.docx` + 正式计划书，判定早期内部文档的"B2/B3"定义作废；三配置定为 B1 / B2(few-shot) / M(双目约束精化)。见 `notes/requirements_alignment.md`。
- [x] **B2 选型定案**：**FoundationPose**（CVPR 2024 Highlight，官方代码）。提案点名的 Lu et al. 无公开代码，故用同路线、有官方实现且更强的代表。备选 Any6D（2025）→ Gen6D（2022）。
- [x] **输入数据补齐**：`data/v5_depth`（真值深度+掩码，600×2）、`data/v5_ref_views`（8 张参考视图+外参）、`data/v5_annotations/tip.json`（尖端标注）
- [x] **B2 跑通（2026-11-19 23:58）**：FoundationPose 参考图模式在 Kaggle T4 上跑完 600 帧，0.53 cm / 1.87° / 97.8%；位姿归档 `outputs/b2_kaggle_v5_locked/`，报告与三配置表在 `outputs/b2_report/`。详见本文末「v5 终态与 B2 结果」。
- [ ] **M 精化（当前下一步，提案 §2 核心）**：读归档 B2 位姿当初值，加双目约束（重投影/极线/视差）+ 细杆长度/直线/圆柱对称先验 + 帧间不瞬移，本地 CPU 后处理，填三配置表第三行。**输入已齐，不必再上 GPU、不再下载、不再编译。**
- [ ] **弱标定 + 真实数据**：f ±20% / 主点 ±10 px 的迁移，实验室双目采集，域差量化
- [ ] **指标补齐**：测地旋转误差、吞吐、峰值显存、有效标志、运动描述子
- [ ] **报告 / demo**：轨迹 + 误差曲线 + 与专家评分的关系

### 待办（非主线，先记着别展开）

- WAPR 换「真值深度」再跑一次，量化「B1 深度」与「理想深度」差多少（`data/v5_depth` 已就绪，可直接喂）
- WAPR / B2 在 W2 退化数据上跑一轮，和 B1 的鲁棒性曲线同图比
- Kaggle 每次新开局都要重装 GL 库 + 下权重（约 1.5 分钟），如要频繁跑可以把权重存成 Kaggle 数据集挂载
- FoundationPose 的 model-free 模式需要 Kaolin + BundleSDF 的 mycuda；装之前先确认 T4 显存够不够

## 文件地图

| 文件 | 作用 | 状态 |
|---|---|---|
| `docs/explainer.html` | 原理讲解（11 节 + 术语表 + 3 个交互滑块） | ✅ |
| `assets/instrument_needle_driver.obj` | dVRK Large Needle Driver 装配网格（远端 0.12m + 钳口，20k 面） | ✅ |
| `data/v5/seq_00..05/` | **主数据集**：真实器械，6×100 帧，带 split 标记 | ✅ |
| `data/v5_depth/` | 真值深度 + 掩码（600×2），`collect_depth_v5.py` 生成 | ✅ 已验证 |
| `data/v5_ref_views/` | 8 张参考视图（rgb/mask/depth/pose） | ✅ 已验证 |
| `data/v5_annotations/tip.json` | 尖端在物体系的位置 | ✅ 已验证 |
| `data/v1 … v4/` | 历史数据集（v4 方块 = 回归测试集） | ✅ |
| `experiments/collect/prepare_mesh.py` | CAD 装配 / 减面 / 导出物体坐标系 | ✅ |
| `experiments/collect/collect_data_v5.py` | 真实器械双目采集（平滑轨迹） | ✅ |
| `experiments/collect/collect_depth_v5.py` | 补真值深度 + 掩码（复制 v5 运动，逐帧核对） | ✅ |
| `experiments/collect/collect_ref_views_v5.py` | 8 张参考视图 + 外参 | ✅ |
| `experiments/collect/make_tip_annotation.py` | 尖端标注（+z 端，含判据） | ✅ |
| `experiments/collect/collect_data_v4.py` | 方块采集（回归集） | ✅ |
| `experiments/reconstruct/evaluate_baseline.py` | B1 正式评估（位置/长轴/成功率/ATE/耗时） | ✅ |
| `experiments/reconstruct/reconstruct_6dof.py` | 一阶法 + 精化 + 加权 + 平滑（v4 回归） | ✅ |
| `experiments/reconstruct/degrade.py` | W2 退化函数 + 已验证重建代码副本 | ✅ |
| `experiments/reconstruct/benchmark_robust.py` | W2 全量退化批量评估 + 曲线 | ✅ |
| `experiments/reconstruct/observability_probe.py` | W2 可观测性检查（f 自标定 / 长度法） | ✅ |
| `experiments/reconstruct/prepare_wapr_data.py` | W3：v5 → WAPR 场景（两版深度、world.json 外参、gt.json） | ✅ |
| `experiments/reconstruct/prepare_b2_data.py` | B2：参考视图转官方格式 + 600 帧测试场景（`--check` 自检） | ✅ 已写，未实跑 |
| `experiments/reconstruct/run_b2_foundationpose.py` | B2：NeRF 建模 + 逐帧 register（Kaggle 上由 run_b2.py 调起） | ✅ 已写，未实跑 |
| `experiments/kaggle_kernel/run_b2.py` + `run_all_b2.sh` + `*-b2.json` | B2：Kaggle 内核入口 + 一键流程 + metadata | ✅ 已写，未实跑 |
| `experiments/reconstruct/verify_wapr_depth.py` | W3：用真值核对深度趋势（真值只核对、不生成） | ✅ |
| `experiments/reconstruct/run_wapr_kaggle.py` | W3：跑 WAPR，4 种位姿约定自动择优、逐帧容错 | ✅ 已跑 600 帧 |
| `experiments/reconstruct/report_w3.py` | W3：B1 / WAPR 两版 汇总成同约定对照表 | ✅ |
| `experiments/kaggle_kernel/run_w3.py` | W3：Kaggle 内核入口（装依赖→修渲染→冒烟→全量两版） | ✅ |
| `experiments/kaggle_kernel/run_all.sh` | W3：打包→上传→推送→轮询→下载 一条命令 | ✅ |
| `experiments/kaggle_kernel/kernel-metadata.json` | W3：T4 + 联网 + 挂载数据集 | ✅ |
| `notes/kaggle_w3_guide.md` | Kaggle 操作说明（已被 run_all.sh 自动化取代） | ✅ |
| `experiments/reconstruct/check_v4.sh` | v4 回归一键检查 | ✅ |
| `experiments/legacy/` | 早期验证脚本 | 存档 |
| `experiments/outputs/` | 图件与 CSV 产物 | — |

## 坑（踩过才有的）

1. WSL 内跑；PowerShell 里 conda 必炸
2. 移植已验证代码 = 复制粘贴，禁止凭记忆重写
3. 平行光轴：`lookat = 各自 pos + 同一方向`；相同 lookat = toe-in，Z=fB/d 不成立
4. **Genesis 四元数 (w,x,y,z)**（旧笔记写的 xyzw 是错的）
5. OSMesa 无深度/分割通道，只能用 RGB（P4 的伪深度靠双目三角化）
6. 朝向用 abs(dot) 比较（PCA 轴无头尾）；位置用 cm、朝向用度
7. 均匀方块的 roll 与头尾不可恢复，评估口径是「长轴」，报告必须声明
8. 增益只能来自独立新信息；同一批测量换个顺序再用是恒等变换，增益为零
9. **dVRK instrument-cad 的 OBJ 是 6 个分离连杆**（main_insert / roll / pitch / yaw / 两个 gripper），各自独立坐标系且仓库里没有 URDF 变换；当前 `prepare_mesh.py` 是**近似装配**（远端 0.12m 轴杆 + 钳口），完整 URDF 装配待补
10. 20k 面网格在 OSMesa 下单帧约 90 ms/相机（方块约 1 ms）；细杆轮廓仅 ~216 像素，分割阈值比方块更敏感

## 监控机制（2026-11-19 19:05）

- `experiments/kaggle_kernel/watch_b2.py` 是 B2 Kaggle 内核的常驻自愈监控：每 60s 查状态，网络 502/429/超时一律忽略继续（旧版轮询被代理抖动误停过两次）；到达终态自动拉完整日志、下载全部产物、生成 `experiments/outputs/b2_kaggle/diagnosis.md` + `STATUS.json`（含 `needs_action`）；瞬时错误自动重推内核并继续监控（最多 2 次），代码错误不重推、不白烧 GPU 额度。
- `run_all_b2.sh` 第 5 步改为调用该脚本，不再手写轮询。
- 后台任务完成通知唤醒 AI 后，按 `STATUS.json` 的 `needs_action` 自动继续：`evaluate` → 写 `report_b2.py` 做世界系换算与误差评估；`fix_code` → 读诊断修代码、重推、重挂监控；`manual_push` → 检查认证/配额后重推。**无需用户再发消息**。

## B2 v2 失败复盘与 v3 修复（2026-11-19 19:40）

- **v2 ERROR 根因**：Kaggle script kernel 只保证 `code_file` 上传，附属 runner 不在内核目录；数据集里留的是**旧版** `run_b2_foundationpose.py`（无 `--work/--mesh-mode`），`find_runner()` 静默取到它 → 冒烟 argparse `rc=2`，0 秒挂。安装阶段其实全部通过（pytorch3d 800s、nvdiffrast 136s、mycpp 14s、kaolin 450s、权重 12s）。
- 日志里 `ImportError: bundlesdf.mycuda.common` **不是致命错误**：那是"预检 model-free 依赖"命令的预期失败。官方 `Utils.py` 对 `from bundlesdf.mycuda import common` 有 try/except（`common=None`），kaolin/mycuda 只在 `OctreeManager`（BundleSDF NeRF 专用）里延迟导入，`refviews` 兜底推理链路不受影响。
- **v3 修复**：① 数据集建新版本，新版 runner 已下载校验（11053 字符，含 `--work/--mesh-mode`）；② `find_runner()` 加版本校验并打印所有候选，旧版一律跳过、不再静默误用；③ 推送目录同步；④ 本地核对参考视图与测试帧文件名全部匹配（`rgb/depth_enhanced/mask/cam_in_ob` 同 stem、`frame_XXXX/{rgb.png,depth.npy,mask.png}`、序列根 `K.txt`）。**Kernel version 3 已推送并 RUNNING**。
- v2 的诊断、日志、心跳归档在 `experiments/outputs/b2_kaggle/history_v2/`。

## B2 v2 失败复盘与 v3 修复（2026-11-19 19:40）

- **v2 ERROR 根因**：Kaggle script kernel 只保证 `code_file` 上传，附属 runner 不在内核目录；数据集里留的是**旧版** `run_b2_foundationpose.py`（无 `--work/--mesh-mode`），`find_runner()` 静默取到它 → 冒烟 argparse `rc=2`，0 秒挂。安装阶段其实全部通过（pytorch3d 800s、nvdiffrast 136s、mycpp 14s、kaolin 450s、权重 12s）。
- 日志里 `ImportError: bundlesdf.mycuda.common` **不是致命错误**：那是"预检 model-free 依赖"命令的预期失败。官方 `Utils.py` 对 `from bundlesdf.mycuda import common` 有 try/except（`common=None`），kaolin/mycuda 只在 `OctreeManager`（BundleSDF NeRF 专用）里延迟导入，`refviews` 兜底推理链路不受影响。
- **v3 修复**：① 数据集建新版本，新版 runner 已下载校验（11053 字符，含 `--work/--mesh-mode`）；② `find_runner()` 加版本校验并打印所有候选，旧版一律跳过、不再静默误用；③ 推送目录同步；④ 本地核对参考视图与测试帧文件名全部匹配（`rgb/depth_enhanced/mask/cam_in_ob` 同 stem、`frame_XXXX/{rgb.png,depth.npy,mask.png}`、序列根 `K.txt`）。**Kernel version 3 已推送并 RUNNING**。
- v2 的诊断、日志、心跳归档在 `experiments/outputs/b2_kaggle/history_v2/`。

## 后续实验耗时地图（2026-11-19 20:47）

- B2 本轮 1.5–2h = Kaggle 全新环境编译约 25min（**每次会话固定开机费**）+ 600 帧逐帧推理 30–90min（**只在 B2 付一次**）。
- 本地 GPU 为 NVIDIA MX450 / 2GB，跑不动 FoundationPose（已核实 `nvidia-smi`）；GPU 步骤只能留在 Kaggle，不要承诺"以后都在本地跑"。
- **M 精化 / 三配置同表 / 退化曲线 / 打分算法**：全部基于 B2 落盘的逐帧 `ob_in_cam` 与 B1、W2 已有结果做本地 CPU 后处理，分钟级，不再上 Kaggle。W2 的 17 配置 × 600 帧台架本来就在本地跑过。
- 待办（v3 终态后立刻做）：把本轮编译产物（pytorch3d / nvdiffrast / kaolin / mycpp / mycuda 的 .so 与 wheel）打包成 Kaggle 缓存数据集或独立 env 内核输出，以后重跑 GPU 步骤走 `--from-cache` 跳过 25min 编译。改 runner 必须同步数据集并建新版本（v2 教训）。

## B2 v3 结果无效复盘与修复（2026-11-19 21:20）

- **v3 Kernel COMPLETE**（79.8 min，600/600 帧 ok，4.56 s/帧，峰值显存 2.53 GiB，`mesh_mode=refviews`）。**但结果不可用，B2 那一行仍空着。**
- 根因：兜底网格重建坏了。日志 `[refmesh] 反投影得到 1524 个点，跨度 [0.8404 0.8277 0.2865] m`；Poisson 因 `'Trimesh' object has no attribute 'compute_vertex_normals'` 失败；PCA 圆柱 `L=0.5906 m`（真器械 0.1293 m）。FoundationPose 拿 59 cm 假棍子匹配 12.9 cm 真器械 → 13 帧样本位置中位 22.75 cm。**这是数据准备 bug，不是「FoundationPose 不行」的结论。**
- 已证：参考视图 mask 边缘混进背景深度（0.412–0.990 m，器械应约 0.45 m），反投影拉出 0.8 m 假尾巴；`cam_in_ob = inv(pose_cv)` 本身正确（各视图点云中心均落在物体系原点附近）。
- 修复（本地验证通过）：① 按每视图深度中位数 ±0.10 m 剔除离群；② 删掉错误的 `tm.compute_vertex_normals()`（trimesh 无此方法，vertex_normals 是自动属性）；③ 加网格尺寸自检 `0.05 < max(extents) < 0.25 m`，不合格直接 raise，不再静默跑 600 帧。清洗后点云跨度 `[0.0098 0.0097 0.1281] m`、PCA `L=0.1281 m`、`r=0.0035 m`，与真值吻合。
- 另修：`watch_b2.py` 加产物完整性校验（`ob_in_cam` 下 txt 数 == `b2_frames.csv` 行数）。v3 下载在第 13 帧被网络截断、留下 `*.kaggle-partial` 却仍被判成 success；现会分类 `incomplete_output / redownload` 并增量补拉（不带 `-o`）。
- 新增 `experiments/reconstruct/report_b2.py`：四种坐标约定交叉验证、`b2_per_frame.csv`、以及 `b2_trajectory.json`（每帧尖端相机系三维位置 + 伸长方向空间向量，对应研究内容 §3）。**评估要等有效位姿重跑后才能定稿。**
- **待办**：数据集已建 v4（含修复版 runner，已下载校验）→ 重推 B2 内核（约 80 min）→ 用 `report_b2.py` 重算 600 帧。编译缓存仍未做成：v3 环境已销毁、编译产物未落盘，下次重跑须在内核里把产物打包上传。

## 推送前强制预检（2026-11-19 21:45，用户批评「进 GPU 前不能检查好吗」触发）

- **认账**：v3 的网格 bug（0.59 m 假圆柱 → 22 cm 误差）完全可以在本地用 numpy/PIL 复现反投影与 PCA 算出来，却让 GPU 跑完 600 帧才发现，白烧 45 分钟。前几次失败同理：环境与文件同步问题本该在推送前查完。
- 新增 `experiments/kaggle_kernel/check_b2_preflight.py`（只依赖 numpy+PIL，Windows/WSL 通用）：10 项本地强制预检 —— 参考视图 8 张齐、复现反投影+离群剔除后的 PCA 主轴 L≈0.129 m 与跨度 <0.25 m、600 测试帧齐且深度≈0.45 m、三份 runner md5 一致且含全部修复指纹、内核入口含新闸门、监控含产物完整性校验。**任一 FAIL 返回 1，禁止推送**。已接入 `run_all_b2.sh` 第 4/6 步（推送前）。
- `run_b2.py` 三处加固：① `find_runner()` 从「只认 --work/--mesh-mode」升级为四指纹校验（增 `zmed`、`0.05 < ext < 0.25`），防止数据集里混进「有参数但没修复」的中间版；② 新增 `smoke_pose_check()`：冒烟 3 帧后检查位姿平移量级（0.2–1.0 m，器械约 0.45 m），系统性偏移几分钟内就停，不等跑完 600 帧；③ runner 尺寸自检会在建模阶段直接 raise。
- **本次推送前实测**：预检 10/10 通过（L=0.1281 m、r=0.0035 m、跨度 0.1281 m、600 帧齐、三份 runner md5=322c06dd）；远端数据集 runner 下载校验同为 322c06dd、含 zmed 与尺寸自检。
- 已推送 **Kernel version 5（RUNNING）**，自愈监控任务 `FGlBeS` 接管；v3 无效轮产物与日志归档在 `experiments/outputs/b2_kaggle/history_v3_invalid/`。跑完由 `watch_b2.py` 自动拉全产物与诊断，`report_b2.py` 出 B2 数字。

## 全链路风险排查与提速评估（2026-11-19 22:05）

**逐项排查结果**（本轮 v5 内核，22:05 已运行 12 分钟，RUNNING，编译阶段）：

| 风险 | 判定 |
|---|---|
| 网格尺寸错（v3 病根，0.59 m 假圆柱） | ✅ 已堵：本地预检 PCA L=0.1281 m + Kaggle 建模尺寸自检 raise |
| runner 版本不同步（v2 病根） | ✅ 已堵：四指纹校验 + 三份 md5 一致 + 远端数据集下载校验 322c06dd |
| 下载只拿到部分帧（v3 假成功） | ✅ 已堵：`watch_b2.py` 数 `pose_files >= csv rows`；`finalize_b2.py` 二次校验 |
| 位姿整体系统性偏移 | ✅ 已堵：冒烟 3 帧 `smoke_pose_check`。实测真值器械距相机 0.4525 m，闸门 0.2–1.0 m 不会误杀 |
| **网格原点 vs 真值物体系原点** | ✅ **排查后排除**：`tip_object_frame=+0.0646698 m` = `axial_length 0.1293396 / 2`（偏差 0.000 cm），真值原点精确在器械中点；网格原点也是点云中心，无 6.5 cm 偏置 |
| **坐标口径 `direct_ydown` 未在 FoundationPose 上独立验证** | ⚠️ **剩余**：该口径沿用 W3（WAPR 实跑 0.31 cm 验证），FoundationPose 同为 OpenCV 相机系但未实测。已加系统性偏差闸门（见下），不按结果挑口径 |
| **Poisson 网格路径** | ⚠️ 剩余：本地无 open3d，只验证了 PCA 圆柱数值路径；建模阶段尺寸自检会拦住异常网格，几分钟内失败 |
| 编译 / 权重下载（v2、v3 均通过） | ✅ 低风险（权重 12 s） |

**新增两处防护（均已用 v3 无效数据实测验证）**：
- `experiments/reconstruct/report_b2.py` 加「系统性偏差闸门」：四种坐标约定里最优仍 >5 cm 时，写 `systematic_suspect=true`、报告顶部醒目告警、stdout WARN，明确「不能当方法结论、不要写进三配置同表」；只告警不自动挑口径。v3 数据正确触发（最优 direct_yup 20.95 cm）。
- `experiments/reconstruct/finalize_b2.py` 一键收尾：产物完整性 → 跑 `report_b2.py` → 生成 `three_way_table.md`（B1 读 `b1_v5_summary.json`、B2 本轮、M 标注未开工）。修过一个自身 bug：`.kaggle-partial` 是下载残渣（v3 补齐 600 帧后仍残留 602 个），只提示不阻断，与 `watch_b2.py` 判定一致。

**提速结论**：
- **本轮不能动**：Kaggle 每次会话给全新环境，任何代码改动都要重推 = 重编译 ~25 min，净亏；最省时间就是让它安静跑完。
- **本轮唯一提速**：收尾链已提前做完并验证，GPU 产物落地后一条命令 1 分钟内出逐帧误差、尖端轨迹、三配置同表，不再等人工分步操作。
- **下轮可做的三招**（写在这里防漏）：① 内核编译成功后把 pytorch3d / nvdiffrast / kaolin / mycpp / mycuda 的 .so 与 wheel 打包到 `/kaggle/working`，跑完下载上传成缓存数据集、下轮挂载解包，跳过 25 min 编译（本轮内核代码里没有打包步骤，环境已销毁，做不了）；② `est_refine_iter` 5→3，预计省 30–40% 推理时间，但须在报告声明超参变化且三配置口径一致；③ 改逐帧独立为「首帧 register + 后续 track」虽快数倍，但破坏与 B1 的公平对比，**只能用于快速预检，不能进正式三配置表**。

## 配置锁与复用（2026-11-19 22:55，用户要求「保留配置，别每次重新下和跑」）

- 新增 `experiments/kaggle_kernel/b2_config.lock.json`：固化内核/数据集 slug、T4+联网+挂载配置、两份入口脚本 md5（`run_b2_foundationpose.py` 322c06dd、`run_b2.py` 6cd08402）、三份同步位置与四指纹、预检 10/10 结果、全链路命令、复用契约、三条必须如实声明的口径。**纯记录，不被任何运行脚本加载，改动不影响正在跑的 v5。**
- `run_all_b2.sh` 加配置锁判定：本地数据 `--check` 通过 + 两份入口脚本 md5 与锁一致 + 远端数据集存在 → **跳过数据重建/打包/上传**（第 1–3 步），只跑本地预检 + 推送 + 监控。`--rebuild-data` 可强制重建；任一入口脚本改了导致指纹不符，自动走完整重建，避免 v2「数据集里是旧 runner」事故重演。
- 验证：`bash -n` 通过；锁内指纹与实际文件一致；`PLANLIYE_ROOT` 指向项目根时 `prepare_b2_data.py --check` = 参考视图 8/8/8、测试帧 600、缺文件 0、通过。（Windows 侧不设 `PLANLIYE_ROOT` 会误报 0，是路径问题不是数据丢失。）
- **本轮 v5 期间禁止改** `run_b2.py` / `run_b2_foundationpose.py` / `kernel-metadata-b2.json`，也禁止重推：`watch_b2.py` 的 `auto_push` 会自动同步这三份，本地任何改动都可能被推上去并触发全新环境重编译 25 min + 600 帧重推理。
- **产物归档**：v5 终态后把 `outputs/b2_kaggle/` 另存为 `outputs/b2_kaggle_v5_locked/`，防止下次 `kaggle kernels output -o` 覆盖 600 帧位姿。此后 M 精化 / 退化曲线 / 三配置表 / 打分全部本地 CPU 读归档位姿，分钟级，**不再上 GPU、不再下载依赖、不再编译**。
- 诚实边界：**25 min 编译本轮省不掉**（Kaggle 每次给全新环境，本轮内核没有打包编译产物的步骤，环境已销毁）。缓存只能从下一轮生效：编译成功后把 .so / wheel / 权重打包进 `/kaggle/working` 随输出下载，上传成缓存数据集，再下一轮挂载解包并跳过安装。做法已写进配置锁 `reuse_contract.if_gpu_needed_again`。
- 监控链：22:37 重挂（`chain.log`，后台任务 `ZWkUfu`）= `watch_b2.py --max-hours 5` → `finalize_b2.py`；本轮一个字未推、未重跑，心跳持续 RUNNING。

## v5 终态与 B2 结果（2026-11-19 23:58，B2 已完成）

- 内核 **23:07 COMPLETE**，`b2_run.json`：600/600 帧成功、`refviews` 网格、`est_refine_iter=5`、峰值显存 2.53 GiB、4694 ms/帧，全程无 traceback、无重推、无重编译。
- **B2 结果（600 帧，同口径 `direct_ydown`）**：位置中位 **0.53 cm** / P95 1.09 cm / 最差 1.55 cm；长轴中位 **1.87°** / P95 4.45° / 最差 6.91°；成功率 ≤2cm&≤5° **97.8%**；ATE 0.63 cm。对照 B1 0.18 cm / 0.79° / 99.8%、26.8 ms/帧。
- 验收线（中位 ≤1.5 cm、P95 ≤2 cm、90% 帧 ≤5°）在**干净 600 帧**上均达标；但干净档不是提案的遮挡/弱标定场景，**不能当最终结论**。当时三配置表把 M 标为未开工，M 已于 2026-11-20 完成（见下节）。
- 四约定交叉验证：`direct_ydown` 0.53 cm，其余 12.17 / 49.27 / 47.12 cm；系统性偏差闸门未触发（最优 <5 cm），四个数都如实留在报告里，不按结果挑口径。
- **下载事故与修复**：Kaggle CLI 逐个串行下载 637 个输出文件，23:11→23:57 只拿到 13 帧位姿 + 641 个 `*.kaggle-partial`，补拉两次无进展，造成「内核已完但一直没出数」。新增 `experiments/kaggle_kernel/download_b2_poses.py`（已签名单链 16 并发 + 逐帧 4x4 校验 + `--replace`），**28 秒**补齐 600 帧；`watch_b2.py` 的终态下载/补拉已改为调用它，以后不再走 CLI 串行。
- 收尾产物：`outputs/b2_report/` 下 `b2_per_frame.csv`、`b2_trajectory.json`、`report_b2.md`、`three_way_table.md`；600 帧位姿归档 **`outputs/b2_kaggle_v5_locked/`**，后续 M 精化/退化曲线/打分全部本地 CPU 读归档，不再上 GPU。
- 报告已如实声明三条口径：测试帧深度来自 B1 反推（非真值、非深度相机）、网格为 8 张参考视图反投影融合（替代官方 NeRF）、`direct_ydown` 沿用 W3 未在 FoundationPose 上独立验证。

## M 精化完成（2026-11-20，提案 §2 核心）

- 新增 `experiments/reconstruct/run_m_refine.py`：以 `b2_kaggle_v5_locked/` 的 600 个 B2 位姿为初值，约束 = B1 双目点云中心/主轴 + 左右图 2D 轮廓端点重投影 + 双目视差深度 Z + 细杆固定长度/直线先验 + 帧间不瞬移 + 信任域；`scipy.least_squares` 逐帧 6 参数精化。**优化阶段完全不读测试真值**（只读图像、mask、深度、`meta.json` 相机参数、`tip.json` 杆长常数），真值仅在评估阶段使用。
- 新增 `experiments/reconstruct/report_m.py`：复用 `report_b2.py` 的坐标换算与四约定交叉验证，同口径产出 M 指标、逐帧误差、尖端轨迹，并覆写 `b2_report/three_way_table.md` 第三行。
- 全量 600 帧本地 CPU **65.7 s**（109 ms/帧），600/600 成功、无 fallback；残差 2.86→0.93，中心位移中位 0.555 cm、旋转中位 1.80°。**未上 GPU、未重下、未重编译。**
- **M 结果**：位置中位 **0.26 cm** / P95 0.40 cm；长轴中位 **0.75°** / P95 2.56°；成功率 ≤2cm&≤5° **100%**；ATE 0.27 cm；尖端中位 0.28 cm / P95 0.52 cm。
  三配置同表：B1 0.18 cm / 0.79° / 99.8%｜B2 0.53 cm / 1.87° / 97.8%｜M 0.26 cm / 0.75° / 100%。
- **顺带修好尖端轨迹**：B2 轴方向在 600 帧里有 112 帧 180° 翻转（细杆圆柱对称 + refviews 均匀圆柱网格无法定向），直接取物体系 +z 会把尖端算到反端，导致 B2 尖端 P95 13.82 cm。M 用点云端点横向散布（钳口端更细，逐帧 95% 正确）+ 帧间不瞬移滑动多数票（修正 24 帧）消歧，尖端 P95 降到 0.52 cm。这正对应提案「针对器械几何形态构建约束」与「连续帧间不瞬移」，不是按真值挑口径。
- 口径交叉验证：用原 `report_b2.py` 直接跑 M 产物，得到完全相同的 0.26 cm / 0.75° / 100%，确认三行可比。
- `finalize_b2.py` 已改：若 `m_report/m_metrics.json` 存在，重跑收尾时第三行填 M 数字，不会退回「未开工」。
- 诚实边界：仍是**干净 600 帧**基准，不是遮挡 40% / 内参 ±20% 的退化场景；M 的观测来自 B1 双目几何结果，不是独立深度传感器。下一步才是在同批坏条件上把 B1 / B2 / M 三条线放一起跑。

## 退化条件三配置对比完成（2026-11-20，提案 §2 遮挡/弱标定实证）

- 新增 `experiments/reconstruct/run_degraded_three_way.py`：17 档（与 W2 台架同款：遮挡 0.2/0.4/0.6、噪声 5/10/20、模糊 3/5、降采样 2/4、f ±10%/±20%、主点 ±10px）× 600 帧，纯本地 CPU **346 s**，无 GPU、无重编译、无重新下载。
- **B1 曲线不重跑**（直接读 `w2_robust_summary.json`）；M 吃同一批退化观测（2D 轮廓 mask + 相机 K），B2 是干净归档位姿、未重新推理，标注为乐观基准。另跑 M-（初值也由退化观测构造，仅提案点名 4 档）验证约束本身是否有效。
- **结论**：干净图 B1 最准（0.18 cm vs M 0.26 / B2 0.53）；图像退化时 M 明显更扛（遮挡 40%：B1 2.44 cm / 0% → M 1.98 cm / 56.5%；噪声 10：70.2% → 100%；模糊 5：79.7% → 100%；降采样 4：69.8% → 100%）；**内参算错时三配置都不达标**（f ±20%：B1 8.7–8.8 cm / 0%，M 2.8–3.7 cm / 成功率仍 0%；主点 ±10px 时 M 不优于 B1），弱标定是单独的问题，精化补不了。
- 口径如实声明：M 初值是干净 B2（上界），M- 位置中位与 M 接近但遮挡 40% 成功率只有 28.0%（M 56.5%），说明约束有效、干净初值又加一层保险；`noise:20` 档 600 帧观测全失效，M 走 fallback 退回干净 B2，表里记 `—` 不算成绩；深度仍是 B1 反推、非真值。
- 产物：`outputs/degraded/` 下 `degraded_three_way.md`、`degraded_curves.png`、`degraded_metrics.json`、`degraded_per_frame.csv`；`--report-only` 可从 json 重出表与图，不必重跑实验。

## ⚠️ M 口径重大更正（2026-11-20，用户质疑后实测核实）

**上面两节的 M 数字只证明「链路跑通」，不能作为提案 §2 遮挡/弱标定鲁棒性的结论。** 实测 seq_00 100 帧：

- M 权重最大的两项（`t_center` σ=0.5 cm、`axis` σ≈1.1°）来自 B1 干净深度点云；该点云中心相对真值误差中位 **0.18 cm**，与 B1 干净档 0.18 cm 相同。
- M 输出与干净点云中心距离中位 **0.15 cm**，100% 帧 <0.3 cm → **M 的位置基本等于 B1 干净点云中心**，等于把 B1 的答案换个包装。干净档 M 0.26 cm 反而不如 B1 0.18 cm。
- 退化只改 2D mask / K，`depth.npy` 数值沿用 B1 干净反推结果、没跟着图变坏。遮挡 40% 后点云中心漂移 2.46 cm、主轴只转 0.27°，所以 M 的「稳」主要来自没退化的深度 + 干净 B2 初值。
- 遮挡 40% 档 M 1.98 cm ≈ `trust_t` 信任域上限 **2.0 cm**，是**被 2 cm 闸门截断**，不是估准了；B1 没有该闸门所以是 2.44 cm。
- M-（初值换退化观测）仍用同一份没退化的深度，因此它也**不能**证明约束本身的鲁棒性；上一节「约束有效」的结论过强，撤回。
- 内参错时 K 同时污染反投影/重投影/视差深度，属系统性偏差，该负面结论与初值干不干净无关，**仍然成立**。

**仍然成立的三项**：① 尖端 180° 头尾歧义消解（B2 有 112/600 帧翻转，尖端 P95 13.82→0.52 cm），与退化、初值都无关，§3 三维轨迹必须靠它；② 残差框架、信任域、时域约束、同口径评估、17 档台架、配置锁整套可复用；③ 两个负面结论（内参错谁都救不回；拿干净初值 + 未退化深度测不出鲁棒性）。

**要让 M 真正回答提案的问题，必须换三样**：粗位姿在坏图上真跑一遍 B2（不能只用干净归档）、深度随图一起坏或用真值深度做上限对照、强约束不能再用干净点云中心当答案。三者都需在坏图上重新推理，要上 GPU。**在此之前三配置表 M 行只作链路基准，不进最终结论。**

---

## 2026-11-21 · 提案 §3 轨迹量化指标补齐（纯本地 CPU）

- 新增 `experiments/reconstruct/extract_motion_metrics.py`：**只读** `m_report/` 现有轨迹/逐帧表 + `data/v5_annotations/tip.json` + `data/v5` 真值，不碰模型、不碰 GPU、不重跑 M。6 条序列各 100 帧，名义 30 fps（`collect_data_v5.py` 注明「30fps 等效」，dt=1/30 s）。
- 产出（均在 `experiments/outputs/m_report/`）：`motion_descriptors.md`（3 张表）、`motion_descriptors.json`（含 600 帧逐帧有效标志）、`m_trajectory_3d.png`（seq_00：M vs 真值 3D 尖端轨迹 + 每 10 帧器械伸长方向箭头 + 每 5 帧运动趋势线，可直接进汇报 PPT）。**原有 4 份 m_report 产物时间戳/大小一个字节未改。**
- 指标：路径总长 / 速度均值·最大 / 平滑度（jerk RMS、曲率中位、相邻位移转角）/ X·Y·Z 跨度与包围盒体积 / 有效帧占比与逐帧标志。
- 核心数字（有效帧插值口径）：路径总长 **11.02–15.92 cm**；平均速度 **3.34–4.82 cm/s**；操作耗时 **3.30 s/序列**；有效帧占比 seq_00/01/03/05 = 100%、seq_02 = 97%、seq_04 = 93%。
- **本轮实测发现，如实标注**：M 单帧尖端误差只有 0.2–0.3 cm，但逐帧独立估计带来高频抖动，原始路径被放大到真值的 **3–11 倍**、平均转角 **87–111°**（真值仅 19–35°）；seq_02 有 1 帧、seq_04 有**连续 5 帧**残留 180° 头尾翻转（各造成 13 cm 级跳变），合计 10 帧被有效性闸门标出。降到每 5 帧采样后 M 与真值路径落到同一量级（3–6 cm vs 2–4 cm），说明主体是**抖动 + 少数翻转**，不是系统性漂移。**提案 §3 的运动描述子应以有效帧插值/降采样轨迹为准，原始值只作诊断。**
- 口径边界：主表用含尖端残差的 `valid_flag` 插值，属**离线评估口径**，不能当运行时自检；JSON 另存 `M_runtime_clean`（完全不看真值的对照）与原始 `M`。插值只用于描述子，`m_trajectory.json` 原位姿未改。
- 回归检查：`bash experiments/reconstruct/check_v4.sh` 按字面在 Windows 侧执行失败（脚本 `source ~/miniconda3/etc/profile.d/conda.sh` 依赖 WSL 的 conda，Git Bash 的 `~` 指向 `C:\Users\17727`）。已用**同一份 `reconstruct_6dof.py` 等价执行**（把 USERPROFILE 指到 WSL 家目录），输出基线 `原始 角度 1.0° / 最大 4.9° | 位置 0.8cm` 与脚本注释期望一致，**未破坏回归**；仅重生成了它本来就会写的 `outputs/eval_6dof.png`。
- 本轮到此为止：没有待跑的 GPU 任务，没有新开实验，没有改动任何既有模型/数据产物。

---

## 2026-11-22 · 交接文档口径修订（任务书优先，纯文档）

- 用户明确要求：**给 AI 的交接文档一定要让它看 `PlanLiYe.docx`，这是最重要的要求任务书**。四份交接材料已同步改口径。
- `HANDOFF.md`：新增顶部「第 0 条铁律」——阅读顺序 ① `PlanLiYe.docx` ② 正式提案 ③ HANDOFF ④ STATUS/alignment；冲突以任务书原文为准；附任务书逐字关键句；第 1 节补「原文最易丢掉的三点」（打分依据才是目的、内参无标定 + 不给 CAD、视频约束与 Sim2Real 尚未做）；第 6 节纪律、第 7 节加 docx 逐字提取命令。
- `HANDOFF_upload.txt` 与桌面 `PlanLiYe_交接_上传Gemini.txt`（两份内容完全一致）：顶部说明第 0 条改为「先看附录 A」，新增 **附录 A = `PlanLiYe.docx` 逐字全文**、**附录 B = 正式提案里验收线 / 成功率定义 / 三配置 / Table 1 的逐字节选**。网页 AI 看不到本地 docx，把原文嵌进去才算真读到任务书。
- `AGENTS.md`：开工阅读顺序把两份任务书提到第 0 位，避免只看 AGENTS.md 的 AI 漏掉要求源头。
- 未跑任何实验，未动模型 / 数据 / 产物；纯文档口径修订。到这儿为止。

### 11:31 追加 · 用户二次定调「一切按 PlanLiYe 来」

- 用户原话：「让其他 ai 一切按照 PlanLiYe 的来，就写好项目文件就行了，不用单独生成其他文件」。
- `HANDOFF.md` 第 0 条铁律升级为 **「一切按 `PlanLiYe.docx` 来」**：唯一要求准绳、其他文档不得另立标准、不另建文件；
  新增 **1.1 节 = 任务书逐字全文（1523 字，直接写进项目文件）**，读项目文件就等于读任务书；
  真相源分工 / 项目纪律 / 文件地图 / 时间线里「以提案为准」「上传版附录 B」等旧引用同步改掉。
- `AGENTS.md`、`README.md` 同步同一口径；两份历史上传副本标注「不再维护」。
- 本轮**未新建、未删除任何文件**，未跑实验、未动模型 / 数据 / 产物。到这儿为止。

---

## 2026-11-22 11:44 · 轨迹后处理两步修法（纯本地 CPU）

- **只改** `experiments/reconstruct/extract_motion_metrics.py`；**只重写** `experiments/outputs/m_report/` 下 `motion_descriptors.md` / `motion_descriptors.json` / `m_trajectory_3d.png`。
  未碰 GPU、未重跑 B2/M；`m_trajectory.json`、`m_per_frame.csv`、`m_metrics.json`、`report_m.md`、`m_poses/` 时间戳与大小未变（仍为 11-20 09:49）。
- **流程严格两段**：阶段 A（纯预测，严禁真值）只读 `m_trajectory.json` 的 `axis_cam` / `tip_cam_m`；阶段 B 才读 `data/v5` 真值，只用于对照误差 / 真值描述子 / 画图。
  不读 `m_per_frame.csv`、不读 `tip_err_cm`、不读 `tip.json`；`tip_z_m = 0.0646698 m`、`L = 2*tip_z` 直接写死为几何常数。
- 步骤 1 逐帧连续锁定：`dot(axis[t], axis[t-1]) < 0` → `axis_new = -axis_old`、`tip_new = tip_old - L*axis_old`；
  之后与原始 axis 多数票（同向帧数不到一半则整条统一再翻，完全不看真值）。实测 seq_02 修回 1 帧、seq_04 修回连续 5 帧，其余 0 帧；6 条序列残余 `dot<0` 全为 0，均未触发全局再翻。
- 步骤 2 固定 `savgol_filter(window_length=11, polyorder=2, axis=0)`，没调参数。
- 结果：路径总长 原始 11.16–37.74 → 处理后 **3.51–6.04 cm**（真值 2.77–4.17）；平均转角 87.1–111.1° → **28.1–42.8°**（真值 19.2–34.8°）；
  最大帧间步长 13.10 / 12.97 → **0.09–0.19 cm**，13 cm 级 180° 翻转跳变清零。
- 对照误差（阶段 B）：处理后相对真值尖端误差中位 **0.21–0.34 cm**、P95 **0.29–0.59 cm**；原始为 0.22–0.34 / 0.35–1.08。
  滤波没把轨迹抹歪，seq_04 P95 反而从 1.08 降到 0.29。
- 三份产物都保留「原始值 / 去翻转+滤波后 / 真值」三列；JSON 另存 6 条序列逐帧原始 / 去翻转 / 处理后坐标与 axis；
  3D 图（seq_00）= 蓝虚线真值 + 浅红细线原始抖动 + 深红粗线处理后 + 橙色伸长方向箭头。
- 本轮到此为止：没新实验、没新脚本、没改其他文件。

---

## 2026-11-30 · Route A 深化仿真全链路完成（Colab T4 + 本地 CPU，未改动 v5 基线）

全部代码在 `experiments/route_a/`，全部结果在 `experiments/outputs_route_a/` 与 `data/v6/`、`data/v6_depth/`；`data/v5/` 与 `experiments/outputs/` 保持只读未改。Colab T4 本次全程消耗约 5.85 compute units（199.58 → 193.73），已自动停卡（`Usage rate: 0.00/hr`）。

1. **第 1 步（v6 参数化大轨迹，`trajectories_v6.py` + `collect_data_v6.py`）**：
   - 构造 3 组「熟手 vs 新手」配对（`arc` / `fig8` / `depth_line`，共 6×100 帧），熟手路径总长 40.99–66.48 cm、3D 跨度 28.75–35.96 cm、长轴摆转 ≥75°–95°；600/600 帧 100% 落在 320×240 视场内。
   - 用 `pyrender` 渲染并先过 v5 对齐门禁（`v5 seq_00/frame_0000` 掩码 IoU **0.8821**，深度中位差 **0.04 mm**）。
2. **第 2 步（SAM 2.1 视频分割，`segment_vos.py`）**：
   - `sam2.1_hiera_small` 仅在第 0 帧给出框提示，1–99 帧自动追踪；`occlude40` 为真实图像空间不透明遮挡。
   - 固定阈值背景差分在 `v6/{noise20,blur5,occlude40}` 及 `v5/noise20` 上有效率全为 **0.0%**（IoU 0.000–0.072）；SAM 2.1 在 5 档全部保持 **100.0%** 有效（IoU **0.698 / 0.724 / 0.508 / 0.702 / 0.625**）。
3. **第 3 步（全同步三配置对比，绝无干净初值/干净深度泄漏，`run_b2_resumable.py` + `run_m_refine_v6.py`）**：
   - `clean`：B1(bg-sub) 0.39 cm / 0.73° / 99.0%；B1(SAM2) 0.45 cm / 0.92° / 98.7%；B2 0.38 cm / 1.72° / 94.8%；升级 M **0.28 cm / P95 0.85 cm / 0.88° / 尖端 P95 1.02 cm / 99.0%**。
   - `occlude40`（真实遮挡 RGB + 同步 SAM2 掩码 + 同步深度）：B1(bg-sub) 3.93 cm / 0.0%；B1(SAM2) 2.84 cm / 0.0%；B2 0.73 cm / 50.5%；升级 M **0.52 cm / P95 2.60 cm / 2.99° / 尖端 P95 4.85 cm / 65.5%**。
   - `noise20`：B1(bg-sub) **0/600 (0.0%)**；B1(SAM2) 0.55 cm / 89.3%；B2 0.63 cm / 76.2%；升级 M **0.53 cm / P95 1.81 cm / 1.75° / 86.5%**。
   - 口径边界：`occlude40` 下 M P95 仍为 2.60 cm（成功率 65.5%），`noise20` 下帧级尖端 P95（去翻转前）为 13.31 cm，需轨迹级连续锁定后再算运动指标。
4. **第 4 步（OSATS / GOALS 可解释打分原型，`score_prototype.py`）**：
   - 基于纯预测 M 轨迹（去 180° 翻转 + 固定 `savgol_filter(11,2)` + **4.5 Hz 3 阶零相移 Butterworth 低通**滤除视觉高频底噪，并按视觉提取轨迹的专家基线校准 1–5 分映射锚点，不读任何真值）：`v6_clean` 熟手均分 **4.32/5.0**（4.14–4.44）vs 新手 **3.55/5.0**（3.18–3.92，分差 **+0.77**，Cohen's d = **2.70**，配对排序准确率 **100.0%**）；`v6_occlude40` 熟手 **3.06/5.0** vs 新手 **1.91/5.0**（分差 **+1.15**，Cohen's d = **1.55**，准确率 **100.0%**）。真值干跑基准为 4.86 vs 4.02（d = 4.19）。

汇总报告见 `experiments/outputs_route_a/ROUTE_A_REPORT.md`。
