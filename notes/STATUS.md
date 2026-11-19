# STATUS —— 4.2 双目 6DoF 位姿重建

> 最后更新：2026-11-19 ｜ 本文件是唯一进度真相源，每轮 session 收尾更新
> 原理讲解（面向新手，图文 + 交互）：`docs/explainer.html`
> 需求与误差预算见 `notes/requirements_4.2.md`（场景 / 指标 / 数据规格都从那里推）
> 环境搭建与逐日实现日志见 `notes/setup.md`

## 一句话状态

**B1 几何基线已完成并达标**，两套数据：

- **v5 真实器械（主基线）**：位置 0.19 cm / 长轴 1.01°（median 0.18 cm / 0.79°），600 帧全有效，成功@2cm&5° 99.8%
- **v4 方块（回归测试集）**：位置 0.78 cm / 长轴 0.97°——每次改代码先跑它，数字变了就是 bug

下一阶段：W3 已完成——B2 选 WAPR（ECCV 2026），已在 Kaggle 免费 T4 上跑完 600 帧：**位置 0.31 cm / 长轴 0.89°，成功率 100%**（B1 是 0.18 cm / 0.79°），详见下方 W3 小节。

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

### v5 真实器械 · B2 WAPR（Kaggle 免费 T4，600 帧，`report_w3.py`）

| 方法 | 位置中位 / P95 | 长轴中位 / P95 | 成功@2cm&5° | ms/帧 |
|---|---|---|---|---|
| B1 几何基线 | **0.18** / **0.36** cm | 0.79 / 2.63° | 99.8% | **26.8** |
| WAPR + 沿轴深度 | 0.31 / 0.56 cm | **0.89** / **2.32°** | **100%** | 679 |
| WAPR + 常量深度（消融） | 53.93 / 93.05 cm | 35.51 / 47.01° | 0% | 693 |

- 位姿约定 `direct_ydown`（y 轴翻转 + 物体→相机）。同数据另外 3 种组合是 12–48 cm / 43–70°，差了一个数量级以上，说明这组约定是真对的，不是碰巧挑出来的。
- 分序列位置中位：seq_00 0.18 / seq_01 0.48 / seq_02 0.24 / seq_03 0.32 / seq_04 0.30 / seq_05 0.30 cm，6 条序列全部有效 100/100 帧。
- **深度来源必须写清楚**：深度图是 B1 从图像反推的 3D 中心线逐像素生成的，既不是真值、也不是真实深度相机。所以这组数字的含义是「B1 给的深度 + WAPR 精化」，不是「WAPR 独立从传感器深度出发」。真正比"方法上限"时要注意这一点。
- 消融结论：把深度换成常量 0.4437 m 后，位置误差从 0.31 cm 崩到 53.9 cm（自选最不坏的约定也有 47.8 cm）。**WAPR 对深度图的"三维形状"极敏感**，深度必须沿器械长轴变化，不能用一个数糊满。
- 产物：`outputs/w3_kaggle/`（`w3_summary_new.json` / `w3_summary_const.json` / `w3_frames_*.csv` / 完整日志）、汇总 `outputs/w3_compare.json`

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

## 已定方向（2026-10-27）

- 4.2 的「改进」主线 = **退化鲁棒性**（遮挡 / 噪声 / 模糊 / 内参扰动），不再在干净仿真上刷精度
- **允许使用完整器械网格**（原「不预设 CAD」放开）；「无标定」作为独立实验轴（f±20%），靠已知器械长度 L 做尺度自校准
- 精度计分：位置 cm、长轴 2DoF（度）；完整 6DoF 里的 roll 弱观测，报告需声明

## 下一步（按序）

- [x] **P0 修评估**：quat wxyz / `p_raw` 打印 / refine 不崩 / `stable` 用中位数
- [x] **B1 正式基线**：真实器械 v5，6×100 帧，0.19cm / 1.01°，成功 99.8%
- [x] **W2 退化台架**：`experiments/reconstruct/degrade.py` + `benchmark_robust.py`（遮挡/噪声/模糊/降采样/内参扰动，作用在渲染图上）
- [x] **W2 可观测性实验（go/no-go）**：f 自标定不可行；长度法补遮挡不行 → M 走网格模型化（`observability_probe.py`）
- [x] **W3 B2 选型 benchmark**：**WAPR（ECCV 2026）已在 Kaggle 免费 T4 上跑完 600 帧**——位置 0.31 cm / 长轴 0.89°、成功率 100%（B1 是 0.18 cm / 0.79°）。结论：WAPR 比 B1 位置差约 1.7 倍、长轴略好、单帧慢 25 倍；**但它的深度图是从 B1 反推的，所以这只是"B1+WAPR 精化"，不是 WAPR 独立能力**。常量深度消融直接崩到 53.9 cm，证明深度必须沿轴变化。坑与步骤见 setup.md「2026-11-19」节。
- [ ] **W4–5 B2 集成**：8 视角参考图 + v5 推理 + Colab 微调
- [ ] **W6–7 M 精化 + 四方法对比**：B1/B2/M/B3 同表，含鲁棒性曲线
- [ ] **W8 真实数据**：实验室双目采集 + 近似标定 + 迁移 + 域差量化
- [ ] **W9 离线 demo**：双目视频 → 轨迹 + 误差曲线
- [ ] **W10 报告**

### 待办（非主线，先记着别展开）

- WAPR 换「真值深度」再跑一次，量化「B1 深度」与「理想深度」差多少（能说明 B2 的上限在哪）
- WAPR 在 W2 退化数据上跑一轮，和 B1 的鲁棒性曲线同图比
- Kaggle 每次新开局都要重装 GL 库 + 下权重（约 1.5 分钟），如要频繁跑可以把权重存成 Kaggle 数据集挂载

## 文件地图

| 文件 | 作用 | 状态 |
|---|---|---|
| `docs/explainer.html` | 原理讲解（11 节 + 术语表 + 3 个交互滑块） | ✅ |
| `assets/instrument_needle_driver.obj` | dVRK Large Needle Driver 装配网格（远端 0.12m + 钳口，20k 面） | ✅ |
| `data/v5/seq_00..05/` | **主数据集**：真实器械，6×100 帧，带 split 标记 | ✅ |
| `data/v1 … v4/` | 历史数据集（v4 方块 = 回归测试集） | ✅ |
| `experiments/collect/prepare_mesh.py` | CAD 装配 / 减面 / 导出物体坐标系 | ✅ |
| `experiments/collect/collect_data_v5.py` | 真实器械双目采集（平滑轨迹） | ✅ |
| `experiments/collect/collect_data_v4.py` | 方块采集（回归集） | ✅ |
| `experiments/reconstruct/evaluate_baseline.py` | B1 正式评估（位置/长轴/成功率/ATE/耗时） | ✅ |
| `experiments/reconstruct/reconstruct_6dof.py` | 一阶法 + 精化 + 加权 + 平滑（v4 回归） | ✅ |
| `experiments/reconstruct/degrade.py` | W2 退化函数 + 已验证重建代码副本 | ✅ |
| `experiments/reconstruct/benchmark_robust.py` | W2 全量退化批量评估 + 曲线 | ✅ |
| `experiments/reconstruct/observability_probe.py` | W2 可观测性检查（f 自标定 / 长度法） | ✅ |
| `experiments/reconstruct/prepare_wapr_data.py` | W3：v5 → WAPR 场景（两版深度、world.json 外参、gt.json） | ✅ |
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
