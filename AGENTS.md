# AGENTS.md

给 AI 工具的简短约定。项目背景、数据指标、已知问题和复现步骤都写在 `README.md`，开工前先读它。

- 要求以仓库根的 `PlanLiYe.docx` 和 `AIR5050_Project_Proposal_226040474_LiYe.docx` 为准；`README.md` 只是现状说明。历史材料在 `docs/archive/`，不用当主入口。
- `data/v5/`、`experiments/outputs/` 下已产出的基线文件保持只读，不要覆盖或重新生成。
- 如果生成新仿真数据，先导出几秒可视化，确认轨迹和视野没有异常，再执行耗时的 GPU 推理。
- 后续走路线 A（深化仿真）还是路线 B（直接实拍）尚未确定；动手改代码前先与用户确认目标。
- 日常同步按 `git pull` → 小步 `git commit`（写清改了什么、为什么）→ `git push`。
- 改 `experiments/kaggle_kernel/` 的 runner 时，同步 `experiments/reconstruct/` 与 `experiments/kaggle_kernel_push/`，保持三份 md5 一致。
- 轨迹去翻转和滤波只能读预测结果；真值仅在最后算对照误差和画图时使用。
- 没有实际运行过的结论，要标成推测或待验证，不要写成已完成。
- 不要把交接结论再写成新的说明文件；需要留记录时更新 `README.md` 或 `notes/` 下已有文件。
- 回答用大白话短句，优先给结论；不要一次抛多个选项，也不要反复重跑已完成的实验。
- 敏感信息（`.env`、`*.pem`、`kaggle.json`、API Key）不入库；改崩了用 `git restore .` 或 `git reset` 回退。
