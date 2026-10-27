# AGENTS.md

给接手本项目的 AI 助手。开工前按顺序读：

1. `notes/STATUS.md` —— 当前进度（唯一真相源：已验证数字 / 待办 / 坑）
2. `notes/setup.md` —— 环境搭建 + 按日期的实现日志（历史，也是项目记录）
3. `experiment.text` —— 项目计划/笔记（若为空说明还没写）

## 硬规则

- Python 一律在 WSL 内跑，PowerShell 里 conda 会炸：
  `wsl -d Ubuntu-26.04 -- bash -lc "source ~/miniconda3/etc/profile.d/conda.sh && conda activate genesis && cd ~/projects/PlanLiYe/experiments && python xxx.py"`
- 移植已验证代码 = **复制粘贴**，禁止凭记忆重写（2026-10-27 的 bug 就是这么来的）
- 未实际运行验证的结论不得写成「成功」；一律标注 已验证 / 推测 / 待验证
- 改动 `experiments/dataset_*/` 或删除文件前，先说明风险并等确认
- 改代码前先说计划：改哪个文件、为什么、怎么验证

## 协作偏好

- 小步推进，每步交代：为什么 / 改了什么 / 怎么验证
- 用户容易陷入规划循环：非主线想法记进 STATUS.md 的「待办」，不展开
- 每轮收尾：在 `notes/setup.md` 追加一节日志（日期 + 实现 + 实测 + 结论，照现有格式）→ 更新 `notes/STATUS.md` → `git add -A && git commit -m "..."`
