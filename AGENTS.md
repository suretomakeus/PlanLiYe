# AGENTS.md

给接手本项目的 AI 助手。开工前按顺序读：

0. ⛔ **第 0 条铁律（用户 2026-11-22 定）：一切按 `PlanLiYe.docx` 来**。
   用户原话：「让其他 ai 一切按照 PlanLiYe 的来，就写好项目文件就行了，不用单独生成其他文件」。
   做什么、做到什么程度、怎么算达标、下一步做什么，**全部按任务书判定**；
   本文件、STATUS、alignment、README 都只是现状说明，**不得另立标准**；冲突时改整理文档，不改任务书。
   先完整读 `PlanLiYe.docx`（仓库根），**逐字全文已写在 `HANDOFF.md` 1.1 节**，读项目文件即可；
   再读 `AIR5050_Project_Proposal_226040474_LiYe.docx`（正式提案：三配置 / 验收线）。
   docx 是二进制，别猜内容，提取命令见 `HANDOFF.md` 第 7 节。只读本文件或 STATUS，**不算读过任务书**。
   **不要为交接另建文件**：要求、交接、结论一律写进项目已有文件。
1. `HANDOFF.md` —— 当前状态 / 项目逻辑 / 用户偏好（接手主文档）
2. `notes/STATUS.md` —— 进度过程记录（已验证数字 / 待办 / 坑）
3. `notes/requirements_4.2.md` —— 需求与误差预算（历史推导依据）
4. `notes/setup.md` —— 环境搭建 + 按日期的实现日志（历史，也是项目记录）

> 注：本文件 `AGENTS.md` 写于早期，进度信息已过期；进度看 `HANDOFF.md`，要求永远看两份任务书原文。

## 目录结构

```
data/v1 … v4/        数据集（v4 为主力）
experiments/collect/      采集脚本（Genesis 渲染 + 真值）
experiments/reconstruct/  重建 / 评估脚本
experiments/legacy/       早期验证脚本（存档）
experiments/outputs/      图件产物
notes/                    文档
```

## 硬规则

- Python 一律在 WSL 内跑，PowerShell 里 conda 会炸：
  `wsl -d Ubuntu-26.04 -- bash -lc "source ~/miniconda3/etc/profile.d/conda.sh && conda activate genesis && cd ~/projects/PlanLiYe/experiments/reconstruct && python xxx.py"`
- 移植已验证代码 = **复制粘贴**，禁止凭记忆重写（2026-10-27 的 bug 就是这么来的）
- 未实际运行验证的结论不得写成「成功」；一律标注 已验证 / 推测 / 待验证
- 改动 `experiments/dataset_*/` 或删除文件前，先说明风险并等确认
- 改代码前先说计划：改哪个文件、为什么、怎么验证

## 协作偏好

- 小步推进，每步交代：为什么 / 改了什么 / 怎么验证
- 用户容易陷入规划循环：非主线想法记进 STATUS.md 的「待办」，不展开
- 注意一定要用自然和小白都能理解的语言来解释，切忌用高深和太过简历的语言，术语表述。

## 里程碑收尾（四件套，少一件不算完成）

1. `notes/setup.md` 追加当日节：日期 + 实现 + 实测 + 结论 + 坑
2. `notes/STATUS.md` 更新：已验证数字 / 待办勾选 / 文件地图
3. `git add -A && git commit` + `git tag -a v0.x-<里程碑>`
4. 回归：跑 `experiments/reconstruct/check_v4.sh`，v4 数字必须仍是 0.78cm / 0.97°
