# PlanLiYe

从双目视频恢复手术器械的三维位姿与尖端轨迹，为新手医生的操作打分提供量化依据。仓库里保存了全部代码、数据、位姿归档和结果，不需要重新跑 GPU 就能查看结论。

任务要求以仓库根的 `PlanLiYe.docx` 和 `AIR5050_Project_Proposal_226040474_LiYe.docx` 为准。本文档只记录现状与复现方法。早期说明放在 `docs/archive/`，其中 `HANDOFF.md` 含任务书逐字全文和历次讨论，`ROADMAP.md` 记录改进计划的来龙去脉。

## 1. 项目简介与任务要求

- 目标：在事前不给器械 CAD 模型的条件下，输入双目视频和 8 张带 mask 的参考图，估计 dVRK Large Needle Driver（杆长 12.93 cm）每帧的 6DoF 位姿、尖端位置和杆的朝向，再输出整段轨迹的运动指标。
- 验收指标：位置中位误差 ≤ 1.5 cm、P95 ≤ 2 cm；长轴方向误差 ≤ 5°（90% 的帧）。同时报告遮挡和相机内参偏差下的表现。
- 成功率的定义：逐帧同时满足位置 ≤ 2 cm 且长轴 ≤ 5° 的比例，不要与验收指标混用。
- v5 仿真数据：6 条序列 × 100 帧，30 fps 等效，320×240，FOV 60°，焦距 f ≈ 207.85，双目基线 0.06 m，8 视角参考图。
- 任务书的研究内容 4（医生打分）和 5（机器人复现）尚未开始。

## 2. 关键目录与脚本

- `data/v5/`：主数据集，6 序列 × 100 帧，左右目 RGB、真值位姿 json、空背景图、`meta.json`。
- `data/v5_ref_views/`：8 张带 mask 的参考视图（B2 用）。`data/v5_depth/`：真值深度（采集了，B2/M 未用）。`data/v5_annotations/`：尖端标注。
- `experiments/collect/collect_data_v5.py`：v5 采集脚本（Genesis 仿真 + 真值）。
- `experiments/reconstruct/`：核心代码。
  - B1：`evaluate_baseline.py`、`degrade.py`、`benchmark_robust.py`。
  - B2：`prepare_b2_data.py`、`run_b2_foundationpose.py`、`report_b2.py`、`finalize_b2.py`。
  - M：`run_m_refine.py`、`report_m.py`；退化对比：`run_degraded_three_way.py`。
  - 轨迹与可视化：`extract_motion_metrics.py`、`make_demo_visuals.py`。
  - 回归：`reconstruct_6dof.py`、`check_v4.sh`（v4 方块基线）。
- `experiments/kaggle_kernel/`：Kaggle 正式文件 `run_b2.py`、`run_all_b2.sh`、`watch_b2.py`、`check_b2_preflight.py`、`download_b2_poses.py`、`b2_config.lock.json`（三份 runner 的 md5 记录）。
- `experiments/outputs/`：结果目录。
  - `b2_kaggle_v5_locked/ob_in_cam/`：600 帧 B2 位姿归档（后续一律读这里）。
  - `m_poses/ob_in_cam/`：600 帧 M 精化位姿。
  - `b2_report/`、`m_report/`、`degraded/`：指标、逐帧误差、报告、曲线；`m_report/` 另含轨迹描述子与演示文件。
- `notes/`：逐轮记录 `STATUS.md`、要求对照 `requirements_alignment.md`、术语 `concepts.md`。`docs/explainer.html` 是图文讲解。

## 3. 当前阶段结果

### 3.1 干净档 600 帧对比

统一按 `direct_ydown` 方向约定计算；成功率见第 1 节定义。

| 配置 | 位置中位 cm | 位置 P95 cm | 长轴中位 ° | 尖端 P95 cm | 成功率 | ms/帧 |
|---|---|---|---|---|---|---|
| B1 双目几何基线 | 0.18 | 0.36 | 0.79 | — | 99.8% | 26.8 |
| B2 FoundationPose（8 视角、无 CAD） | 0.53 | 1.09 | 1.87 | 13.82（未消歧） | 97.8% | 4694 |
| M = B2 + 几何/时域精化 | 0.26 | 0.40 | 0.75 | 0.52 | 100% | 109 |

B1 在干净仿真里最准。B2 的意义是在不给 CAD 的条件下用 8 张参考图跑通 600 帧，不是赢过 B1。B2 峰值显存 2.53 GiB；WAPR（ECCV 2026）只是方法选型证据，B3 需要 CAD，两者都不进这张主表。

### 3.2 两个关键技术点

- B2 网格：官方 BundleSDF NeRF 在本环境不可用，改用 8 张参考视图反投影融合（Poisson；没有 open3d 时用 PCA 圆柱替代），并用深度中位数剔除背景。重建杆长 12.81 cm（真值 12.93 cm），尺寸检查范围 0.05–0.25 m。
- M 的尖端消歧：细杆圆柱有 180° 头尾歧义，B2 有 112/600 帧认反，尖端 P95 13.82 cm。M 用「钳口端更细」的端点宽度加帧间滑动多数票定住方向，P95 降到 0.52 cm。这一步与图像退化、初值是否干净无关。

### 3.3 退化测试边界

17 档 × 600 帧，完整数据在 `experiments/outputs/degraded/`。

- 画质退化：噪声 10 时 B1 0.37 cm / 70.2%、M 0.26 cm / 100%；模糊 5 时 B1 0.55 cm / 79.7%、M 0.31 cm / 100%；降采样 4 时 B1 0.47 cm / 69.8%、M 0.27 cm / 100%。
- 遮挡 40%：B1 2.44 cm / 0%，M 1.98 cm / 56.5%，去掉干净初值的 M- 2.06 cm / 28%。
- 内参误差：焦距 ±20% 时 M 为 2.78 / 3.65 cm、成功率 0%；主点 ±10 px 时 2.98 / 2.81 cm、0%。所有方法在这一档都不达标。
- 噪声 σ=20：B1 的 600 帧观测全部失效，M 的 600 帧退回干净 B2 位姿，表里记 `—`，不计入成绩。
- 结论要分层写：图像变糊时 M 确实稳；遮挡只是有限改善；内参错了谁都救不回。

### 3.4 轨迹后处理与可视化

- 去翻转：逐帧连续锁定，只改 6 帧（seq_02 1 帧、seq_04 连续 5 帧），残留翻转清零；最大帧间步长从 13.10 cm 降到 0.19 cm。
- 平滑：Savitzky-Golay，`window_length=11`、`polyorder=2`，固定参数不调。
- 效果：路径总长从 11–38 cm 降到 3.51–6.04 cm（真值 2.77–4.17 cm），平均转角 28.1–42.8°，相对真值的尖端误差中位 0.21–0.34 cm。
- 产物：`experiments/outputs/m_report/` 下的 `motion_descriptors.md/json`、`m_trajectory_3d.png`、`seq_00_visual.gif`、`seq_00_demo_3panel.mp4`（100 帧、20 fps、1500×500）、`seq_00_demo_3d.html`（离线可拖拽）。
- 投影统一用 `direct_ydown`：第 0 帧杆身 51 个采样点到器械 mask 的中位距离 0.4 px；换成 y 朝上会偏 69.4 px。

## 4. 已知问题与实验局限

- 仿真轨迹太保守。`collect_data_v5.py` 用 vel 噪声 1e-4（约 0.3 mm/帧）的随机游走，加 6 cm 的 `np.clip` 活动范围，真值 100 帧路径只有 2.77–4.17 cm、跨度约 1 cm。相对 12.93 cm 杆长和毫米级系统误差，信噪比偏低。相机距器械约 45 cm、视野约 69×52 cm，足以支持 10–15 cm 的运动。
- 分割方法脆弱。固定阈值背景差分在噪声 σ=20 时 0/600 有效，换到真实场景遇到光照变化、手和阴影也会失效。
- M 的遮挡结果只能当参考。`t_center` 权重偏高，输出与 B1 干净点云中心的中位距离只有 0.15 cm；退化时深度图沿用干净结果、未在退化图上重跑 B2；遮挡 40% 的 1.98 cm 贴近 2 cm 的信任域上限。不能写成「M 更鲁棒」。
- 弱标定未解决。焦距 f 无法只靠图像反投影自标定（反投影误差恒 0，f 不可观测），要作为独立问题处理。
- 其余边界：验收指标只在干净档通过；真值深度采好了但没用（直接替换会让 mask 变成整张图，需配合 `seg_left`）；任务书研究内容 4–5 未开始。

## 5. 后续改进计划

等导师确认走哪条路线再动手，目前没有必须跑的实验。

1. 重造轨迹数据集：用直线、圆弧、8 字等参数化曲线替代随机游走，跨度 10–15 cm，覆盖深度与大转角；设计平滑熟手与抖动新手的对照样本，同时供位姿压测和打分验证。
2. 替换分割：用视频目标分割（SAM 2 / Cutie 等首帧框选后自动追踪）替代固定阈值背景差分，解决强噪声和真实场景迁移。
3. 重跑 B2 并调整 M：轨迹更新后要在 GPU 上重新跑通 B2 粗位姿；在真实遮挡或同步退化的深度下调低 `t_center` 权重，让帧间连续性和固定杆长真正起作用。
4. 打分原型：基于已有的路径长、速度、转角、jerk、工作空间描述子，对接 OSATS / GOALS 的维度（动作经济性、平滑度、速度稳定性、工作空间紧凑度），先做可解释的加权评分，再验证熟手/新手区分度。

- 路线 A：按 1→2→3→4 深化仿真，先在仿真里跑通大幅度轨迹、新分割、重新调优的 M 和打分原型。
- 路线 B：不再重跑仿真和 GPU，直接用实验室双目相机录真实操作，聚焦 2（真实场景分割）和 4（打分原型）。

## 6. 新环境部署与复现

私有仓库：`https://github.com/suretomakeus/PlanLiYe.git`，分支 `main`。

```bash
git clone https://github.com/suretomakeus/PlanLiYe.git
cd PlanLiYe
```

安装依赖（pip）：`numpy scipy Pillow matplotlib plotly imageio-ffmpeg kaggle`。WSL 侧历史环境用 `conda activate genesis`；Windows 侧的 `wsl.exe` 在部分沙箱被禁用，可走 UNC 路径 `//wsl.localhost/Ubuntu-26.04/home/ly17727/projects/PlanLiYe` 加 Windows Python。

任务书是 docx，需要逐字读时用：

```bash
python - <<'PY'
import zipfile, xml.etree.ElementTree as ET
ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
for name in ("PlanLiYe.docx", "AIR5050_Project_Proposal_226040474_LiYe.docx"):
    root = ET.fromstring(zipfile.ZipFile(name).read("word/document.xml").decode("utf-8"))
    print("\n===", name, "===\n" + "\n".join("".join(t.text or "" for t in p.iter(ns + "t")) for p in root.iter(ns + "p")))
PY
```

有些大目录不进 Git，需要时按下面重建（只生成本地中间数据，不用重跑 GPU；600 帧 B2/M 位姿已在仓库里）：

```bash
# 脚本在 experiments/reconstruct/ 下，路径相对仓库根
cd experiments/reconstruct
python prepare_b2_data.py --check          # 检查 B2 数据是否齐
python prepare_b2_data.py                  # 生成 experiments/outputs/b2_data/（约 188 MB）
python prepare_b2_degraded_data.py --check
python prepare_b2_degraded_data.py         # 生成 experiments/outputs/b2_degraded_data/（约 752 MB）
python prepare_wapr_data.py --all          # 生成 experiments/outputs/wapr_scenes*（约 375 MB，W3 历史对照）
cd ../..
```

`experiments/kaggle_upload/*.tar.gz`（约 39 MB）只在重新推送 Kaggle 数据集时由 `run_all_b2.sh` 打包，复现结果用不到。`experiments/kaggle_upload/` 和 `kaggle_kernel_push/` 里的小脚本、metadata 在版本库里（三份 runner 需同 md5），被忽略的只有 tar.gz。

核对状态、重出表图：

```bash
find experiments/outputs/b2_kaggle_v5_locked -name "*.txt" | wc -l   # 应为 600
find experiments/outputs/m_poses/ob_in_cam -name "*.txt" | wc -l     # 应为 600
cat experiments/outputs/b2_kaggle/STATUS.json
python experiments/reconstruct/run_degraded_three_way.py --report-only   # 只重出表与图，不重跑实验
python experiments/reconstruct/report_b2.py --b2 <poses_dir> --out <out_dir>
bash experiments/reconstruct/check_v4.sh    # v4 回归：约 0.8 cm / 1.0°
```

日常同步：开工 `git pull`；完成一个小改动就 `git add -A && git commit -m "说明改了什么、为什么"`；收工 `git push`。`git log -n 5` 和 `git diff` 可以看最近改动；改坏了用 `git restore .` 或 `git reset` 回退，不用重跑实验。敏感信息（`.env`、`*.pem`、`kaggle.json`、API Key）不入库。
