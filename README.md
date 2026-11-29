# PlanLiYe —— 项目总览

> 一句话：**从一段双目视频里，在器械可能被遮挡、相机标定不准的情况下，算出手术器械的三维位置和朝向，并进一步得到可量化的操作轨迹。**
>
> **⛔ 一切按 `PlanLiYe.docx` 来**：它是唯一的要求准绳，做什么 / 达标线 / 下一步都按它判定；
> 本文件和其他整理文档只是现状说明，**不得另立标准**。任务书逐字全文见 `HANDOFF.md` 1.1 节。
> 正式提案 `AIR5050_Project_Proposal_226040474_LiYe.docx` 补三配置与验收线；
> 要求与现状的对照见 `notes/requirements_alignment.md`。
> 当前进度看 `HANDOFF.md`（入口）与 `notes/STATUS.md`（过程记录）；交接不另生成文件。
> 注：下面的第 1 节进度表是 11-19 的过期快照，别当现状读。

---

## 1. 现在在做什么（三行说完）

| 代号 | 方法 | 状态 |
|---|---|---|
| **B1** | 双目几何基线：视差算深度、轮廓算长轴 | ✅ 位置 **0.18 cm** / 长轴 **0.79°**，成功率 99.8%，26.8 ms/帧 |
| **B2** | few-shot 神经位姿估计（FoundationPose 参考图模式，**不需要 CAD**） | ⬜ 数据已备好，即将开跑 |
| **M** | B2 + 双目几何约束精化（提案的核心贡献） | ⬜ 待做，必须等 B2 有数字 |

**WAPR（ECCV 2026）不是 B2**，它是"开源方法筛选"的证据：600 帧 0.31 cm / 0.89°，但深度来自 B1；常量深度消融崩到 53.9 cm。它证明了一件事——**深度必须来自真实双目几何，不能靠猜**。

**B3（网格拟合）已降级**：早期笔记里的叫法，需要 CAD，与提案"部署时不给 CAD"冲突，只作上界对照，不进主对比表。

---

## 2. 要求（来自提案，不可自行改写）

- **输入**：双目视频 + 近似相机模型 + **4–8 张带 mask 的参考视图**
- **输出**：每帧器械**尖端位置** + 杆方向 + 完整位姿（可观测时）+ 有效标志；序列级轨迹与运动描述子
- **验收线**：位置中位 ≤ 1.5 cm，95% 帧 ≤ 2 cm，90% 帧 ≤ 5°
- **鲁棒性**：遮挡 40% 仍要输出且不跳变；f ±20%、主点 ±10 px 的弱标定测试
- **部署指标**：延迟 / 吞吐 / 峰值显存

**B1 在干净数据上已大幅达标（0.18 cm，富余 8 倍）。** 剩下没解决的只有两条：**遮挡**和**内参偏差**——这就是后续工作的靶子。

---

## 3. 目录说明（每个文件是干什么的）

### 根目录

| 文件 | 作用 |
|---|---|
| `AGENTS.md` | 协作规则（Python 一律在 WSL 跑、移植代码靠复制、改文件前说计划） |
| `PlanLiYe.docx` | 中文任务说明：研究背景、目标、5 项研究内容 |
| `AIR5050_Project_Proposal_226040474_LiYe.docx` | 正式提案：输入、三配置、指标、14 周排期 |
| `README.md` | 本文件 |

### `notes/` —— 文档

| 文件 | 作用 |
|---|---|
| `STATUS.md` | **唯一进度真相源**：已验证数字、待办、文件地图 |
| `requirements_alignment.md` | 提案要求 ↔ 现状 ↔ 缺口；三处口径冲突的判定 |
| `concepts.md` | 术语的人话解释：CAD 网格、渲染/解析、分析-合成、WAPR、深度来源、可观测性 |
| `setup.md` | 环境搭建 + 逐日实现日志（历史记录） |
| `requirements_4.2.md` | 误差预算推导（保留原样） |
| `archive/` | 一次性操作手册、历史随手笔记（experiment.text）、session 对话导出 |

### `docs/`

| 文件 | 作用 |
|---|---|
| `explainer.html` | 图文 + 交互的原理讲解（11 节 + 术语表） |

### `assets/`

| 文件 | 作用 |
|---|---|
| `instrument_needle_driver.obj` | dVRK Large Needle Driver 的 CAD 网格（2 万面，长 12.9 cm） |
| `preview.png` | 器械渲染预览（`explainer.html` 引用，勿删） |

### `data/`

| 目录 | 作用 |
|---|---|
| `v1` / `v2` / `v3` | 早期方块数据，历史存档 |
| `v4` | 方块回归测试集。`check_v4.sh` 用它，数字必须恒为 0.8 cm / 1.0°，**不许改坏** |
| `v5` | **主数据集**：6 序列 × 100 帧，RGB + 真值位姿 json + 空背景图 |
| `v5_depth` | Genesis 真值深度 + 分割（米制）。补深度用 `collect_depth_v5.py` |
| `v5_ref_views` | few-shot 参考视图（4–8 张带 mask），B2 的输入 |
| `v5_annotations` | 器械尖端标注（提案要求输出尖端位置） |

### `experiments/collect/` —— 造数据

| 文件 | 作用 |
|---|---|
| `collect_data.py` / `_v2` / `_v3` / `_v4` | 旧版采集脚本，历史存档 |
| `collect_data_v5.py` | **主采集脚本**：真实器械 6×100 帧 |
| `collect_depth_v5.py` | 用同一套运动重渲，补真值深度和分割（逐帧比对 v5 真值防错位） |
| `collect_ref_views_v5.py` | 生成 few-shot 参考视图 |
| `make_tip_annotation.py` | 求器械尖端在物体坐标系里的位置 |
| `prepare_mesh.py` | 把分离连杆装配成可渲染的器械 |
| `preview_mesh.py` | 渲染几帧检查形状与亮度 |

### `experiments/reconstruct/` —— 重建与评估

| 文件 | 作用 |
|---|---|
| `evaluate_baseline.py` | **B1 正式评估**（v5，600 帧） |
| `reconstruct_6dof.py` | v4 方块的 6DoF 基线 |
| `reconstruct_orientation.py` | 朝向恢复 |
| `degrade.py` / `benchmark_robust.py` | W2 退化台架（遮挡/噪声/模糊/降采样/内参扰动） |
| `observability_probe.py` | 可观测性实验：哪些误差在图像里根本看不出来（f 自标定不可行） |
| `trajectory_reconstruct.py` | 轨迹恢复 |
| `check_v4.sh` | **回归测试**：每次改代码后跑，v4 必须仍是 0.8 cm / 1.0° |
| `prepare_wapr_data.py` | WAPR 数据格式转换（沿轴深度 / 常量深度） |
| `prepare_b2_data.py` | **B2 数据打包**：参考视图转 FoundationPose 官方格式 + 600 帧测试场景（含 `--check` 自检） |
| `run_b2_foundationpose.py` | **B2 主实验**：8 参考视图重建网格 + 逐帧 register 推理（Kaggle 上跑；含网格尺寸自检，异常直接拒绝跑 600 帧） |
| `report_b2.py` | **B2 评估**：逐帧误差 + 尖端轨迹 / 伸长方向向量 + 四种坐标约定交叉验证 + 系统性偏差闸门 |
| `finalize_b2.py` | **B2 一键收尾**：产物完整性 → 评估 → 三配置同表 `three_way_table.md` |
| `run_wapr_kaggle.py` | WAPR 推理（4 种位姿约定自动择优、逐帧容错），**唯一权威副本** |
| `report_w3.py` | B1 / WAPR 对照表 |
| `verify_wapr_depth.py` | 核对 WAPR 深度质量 |
| `make_explainer_figs.py` | 生成讲解文档用的示意图 |

### 其他目录

| 目录 | 作用 |
|---|---|
| `experiments/legacy/` | 早期验证脚本存档 |
| `experiments/kaggle_kernel/` | Kaggle 内核正式文件（W3：`run_w3.py` / `run_all.sh`；B2：`run_b2.py` / `run_all_b2.sh` / `watch_b2.py` 自愈监控 / **`check_b2_preflight.py` 推送前强制预检** + 各自 metadata） |
| `experiments/outputs/` | 结果产物（CSV / JSON / 图） |
| `experiments/scratch/` | 临时 / 可重生成 / 过期副本，**不入库** |

---

## 4. 常用命令（一律在 WSL 里跑）

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate genesis
cd ~/projects/PlanLiYe/experiments/reconstruct

python evaluate_baseline.py      # B1 评估
bash check_v4.sh                 # 回归：必须仍是 0.8 cm / 1.0°
python report_w3.py              # W3 对照表

cd ../collect
python collect_depth_v5.py --all # 补真值深度
```

注意：PowerShell 里 conda 会炸；带 `$`、反引号、括号的 WSL 命令要写成脚本文件再执行。

---

## 5. 执行顺序

1. **数据**：补完 `v5_depth`（seq_01–05）+ `v5_ref_views` + `v5_annotations`。
2. **B2**：Kaggle T4 上装 FoundationPose（官方权重、免训练），直接跑**参考图模式** 600 帧；装不上退 Any6D，再退 Gen6D。**不预先跑 CAD 模式**。一键脚本：`bash experiments/kaggle_kernel/run_all_b2.sh`（**推送内核前会强制跑 `check_b2_preflight.py` 本地预检，不通过就不推**；终态由 `watch_b2.py` 自动拉日志/产物、诊断、必要时自动重推，结果落在 `experiments/outputs/b2_kaggle/`）。
3. **M**：拿 B2 输出当初值，加双目几何约束（重投影 / 极线 / 视差 / 时域）精化。
4. **鲁棒性**：遮挡 40%、f ±20% 两条曲线，B1 / B2 / M 同图比较。
5. **真实数据 → 打分 → Sim2Real**（提案后两阶段）。
6. 每步收尾：`notes/setup.md` 追加当日节、`notes/STATUS.md` 更新数字、`git commit` + tag、跑 `check_v4.sh` 回归。
