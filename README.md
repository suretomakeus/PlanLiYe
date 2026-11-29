# PlanLiYe —— 项目总览 / AI 接手首页

> 一句话：**从一段双目视频里，在器械可能被遮挡、相机标定不准的情况下，算出手术器械的三维位置和朝向，并给出可量化的操作轨迹。**
>
> **⛔ 一切按 `PlanLiYe.docx` 来**：它是唯一的要求准绳，做什么 / 达标线 / 下一步都按它判定；
> 本文件和其他整理文档只是现状说明，**不得另立标准**。任务书逐字全文见 `HANDOFF.md` 1.1 节。
> 正式提案 `AIR5050_Project_Proposal_226040474_LiYe.docx` 补三配置与验收线。
>
> **给接手的 AI**：先读 `AGENTS.md`（协作规则）→ `HANDOFF.md`（现状 + 项目逻辑 + 用户偏好）
> → `PlanLiYe.docx` 原文（1.1 节有逐字全文）→ `notes/STATUS.md`（过程记录）。
> **再读** `ROADMAP.md`（后续改进方向 / 复盘痛点 / 决策闸门；用户 2026-11-29 指定新建，**导师未拍板前禁止开工**）。
> **不要为交接另建文件**，要求、结论一律写进项目已有文件。

---

## 1. 现在的状态（2026-11-29，全部跑完了）

| 配置 | 做法 | 干净档结果 | 状态 |
|---|---|---|---|
| **B1** | 双目几何基线：视差算深度、轮廓算长轴 | **0.18 cm / 0.79°**，99.8% | 已完成，这套仿真里的天花板 |
| **B2** | FoundationPose 参考图模式，8 张参考视图、**不给 CAD** | 0.53 cm / 1.87°，97.8% | 600 帧全跑通 |
| **M** | B2 + 双目 / 几何 / 时域约束精化 | 0.26 cm / 0.75°，100% | ⚠️ **链路基准，口径待修正**，不能写成「M 更鲁棒」 |

- 17 档退化对比也跑完了：噪声 / 模糊 / 降采样下 M 稳得住；遮挡 40% 是有限提升（1.98 cm 贴着 2 cm 闸门）；f ±20%、主点 ±10 px **谁都没辙**。
- 验收线（位置中位 ≤1.5 cm、P95 ≤2 cm、90% 帧 ≤5°）**只在干净档通过**。
- 三配置表和 M 口径更正详见 `HANDOFF.md` 第 2、3 节。**现在没有必须跑的实验**，不要主动重推 Kaggle / GPU。
- WAPR（ECCV 2026）不是 B2，只是开源方法选型证据；B3 需 CAD，已降级为上界对照，都不进主表。

---

## 2. 要求（来自提案，不可自行改写）

- **输入**：双目视频 + 近似相机模型 + **4–8 张带 mask 的参考视图**（部署时不给 CAD）
- **输出**：每帧尖端位置 + 杆方向 + 完整位姿 + 有效标志；序列级轨迹与运动描述子
- **验收线**：位置中位 ≤ 1.5 cm，P95 ≤ 2 cm，90% 帧 ≤ 5°
- **鲁棒性**：遮挡 40% 仍输出且不跳变；f ±20%、主点 ±10 px 弱标定测试
- **部署指标**：延迟 / 吞吐 / 峰值显存
- **任务书还要求**：给新手医生打分提供量化依据、轨迹量化指标、最终 Sim2Real（研究内容 4–5 **尚未开始**）

---

## 3. 目录说明

| 路径 | 作用 |
|---|---|
| `HANDOFF.md` | **接手主文档**：现状 / 项目逻辑 / 用户偏好 / 任务书全文 / 换机器接手 |
| `AGENTS.md` | 给 AI 的协作规则与 Git 工作节奏 |
| `notes/STATUS.md` | 逐轮过程记录（唯一进度真相源） |
| `notes/requirements_alignment.md` | 要求 ↔ 现状 ↔ 缺口 |
| `notes/concepts.md` / `docs/explainer.html` | 术语人话解释 / 图文讲解 |
| `data/v5` | **主数据集**：6 序列 × 100 帧，左目 RGB + 真值位姿 json + 空背景图 |
| `data/v4` | 方块回归测试集，数字不许改坏 |
| `data/v5_depth` / `v5_ref_views` / `v5_annotations` | 真值深度 / few-shot 参考视图 / 尖端标注 |
| `assets/` | 器械 CAD 网格与预览图 |
| `experiments/collect/` | 造数据（`collect_data_v5.py` 是主采集脚本） |
| `experiments/reconstruct/` | 重建与评估：`evaluate_baseline.py`（B1）、`reconstruct_6dof.py`（v4 回归）、`degrade.py`、`check_v4.sh` |
| 同上 · B2/M 全套 | `prepare_b2_data.py`、`run_b2_foundationpose.py`、`report_b2.py`、`finalize_b2.py`、`run_m_refine.py`、`report_m.py`、`run_degraded_three_way.py`、`extract_motion_metrics.py`、`make_demo_visuals.py` |
| `experiments/kaggle_kernel/` | Kaggle 正式文件：`run_b2.py`、`run_all_b2.sh`、`watch_b2.py`、`check_b2_preflight.py`、**`b2_config.lock.json` 配置锁** |
| `experiments/outputs/` | 全部结果：`b2_kaggle_v5_locked/`（600 帧 B2 位姿归档）、`m_poses/`、`b2_report/`、`m_report/`、`degraded/`、`b1_v5_frames.csv` |
| `experiments/scratch/`、`outputs/b2_data/`、`outputs/b2_degraded_data/` | 大体积可再生中间数据，**不进 Git**，重建入口见 `HANDOFF.md` 第 11 节 |

---

## 4. 怎么跑（包管理 / 启动 / 回归）

- **Python 依赖**（pip）：`numpy`、`scipy`、`Pillow`、`matplotlib`、`plotly`、`imageio-ffmpeg`、`kaggle`。
  WSL 侧历史环境是 `conda activate genesis`；Windows 侧是 Python 3.13 + pip。
- **本机（WSL Ubuntu-26.04）**：
  ```bash
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate genesis
  cd ~/projects/PlanLiYe/experiments/reconstruct
  bash check_v4.sh                 # 回归：v4 基线约 0.8 cm / 1.0°（精确值见 notes/STATUS.md）
  python report_b2.py --b2 <poses_dir> --out <out_dir>   # 同口径评估任意位姿目录
  ```
- **WorkBuddy / Windows 沙箱**：`wsl.exe` 被禁用，走 UNC 路径
  `//wsl.localhost/Ubuntu-26.04/home/ly17727/projects/PlanLiYe` + Windows Python。
  `check_v4.sh` 字面跑不了，等价用 Windows Python 跑 `reconstruct_6dof.py` 核对基线。
- **只重出表与图**（不重跑实验）：`python experiments/reconstruct/run_degraded_three_way.py --report-only`
- **绝对不要**：上 GPU 重推内核、改三份 runner 不同步、把 `noise:20` 的 fallback 当成绩、顺手换真值深度。

---

## 5. 换机器 / 换 AI 的接手流程（Git 节奏）

私有仓库 `https://github.com/suretomakeus/PlanLiYe.git`，分支 `main`。

```bash
git clone https://github.com/suretomakeus/PlanLiYe.git
cd PlanLiYe
git pull                      # 开工先拉最新
# ……干活……
git add -A && git commit -m "说明改了什么、为什么"   # 小步提交
git push                      # 收工推上去
```

- **开工 `git pull`，收工 `commit` + `push`**；每完成一个小功能 / 过一次回归就提交一次，别攒一大坨。
- 新 AI 接手先看 `git log -n 5` 和 `git diff`，就知道前任改了什么、改到哪一步。
- 改崩了用 `git restore .` 或 `git reset` 回到上一步，不用重跑实验。
- **大目录不入库**（见 `.gitignore`），换机器按 `HANDOFF.md` 第 11 节重建；B2 位姿已归档锁定，**不需要重新推理**。
- 敏感信息（`.env`、`*.pem`、API Key、`kaggle.json`）一律不进仓库，哪怕私有仓库也一样。

---

## 6. 最容易踩的坑

1. **口径 `direct_ydown`**：投影别改成 y 朝上，第 0 帧会偏 69 px。
2. **M 的口径已更正**：干净初值 + 未退化深度，不能当「鲁棒性提升」的证据（`HANDOFF.md` 第 3 节）。
3. **成功率定义**：逐帧同时满足位置 ≤2 cm 且轴 ≤5° 的比例，别和验收线混用。
4. **三份 runner 必须同 md5**（`reconstruct/`、`kaggle_kernel/`、`kaggle_kernel_push/`），改一处要同步三处。
5. 用户偏好大白话短句、别加任务、别反复重跑；发现漏洞直接认，不粉饰。
