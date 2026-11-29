# B2 内核自动诊断（2026-11-19 19:30:23）

- 内核：`yeleewe/b2-foundationpose-ref-view-mode-on-v5-instrument`
- 终态：**ERROR**｜运行 20.7 分钟｜自动重推 0 次
- 分类：**code_error**｜待办动作：**fix_code**

## 步骤结果（最后 25 条）

- [step] pip install gdown
- [step] pip install gdown -> rc=0  2s
- [step] 验证 torch+cuda
- [step] 验证 torch+cuda -> rc=0  10s
- [step] pip install pytorch3d
- [step] pip install pytorch3d -> rc=0  800s
- [step] pip install nvdiffrast
- [step] pip install nvdiffrast -> rc=0  136s
- [step] pip install pybind11
- [step] pip install pybind11 -> rc=0  2s
- [step] cmake+make mycpp
- [step] cmake+make mycpp -> rc=0  14s
- [step] 验证 mycpp 可导入
- [step] 验证 mycpp 可导入 -> rc=0  0s
- [step] kaolin 源码安装（best-effort）
- [step] kaolin 源码安装（best-effort） -> rc=0  450s
- [step] mycuda 编译（best-effort）
- [step] mycuda 编译（best-effort） -> rc=1  43s
- [step] 预检 model-free 依赖
- [step] 预检 model-free 依赖 -> rc=1  18s
- [step] gdown 权重
- [step] gdown 权重 -> rc=0  12s
- [step] 冒烟：建模 + 3 帧
- [step] 冒烟：建模 + 3 帧 -> rc=2  0s
- [kernel] 中止：冒烟失败，不跑全量（省 GPU 额度）。看上面 traceback

## 错误摘录（最后 15 条）

- Traceback (most recent call last):
- ImportError: cannot import name 'common' from 'bundlesdf.mycuda' (/kaggle/temp/FoundationPose/bundlesdf/mycuda/__init__.py)
- [kernel] 中止：冒烟失败，不跑全量（省 GPU 额度）。看上面 traceback
- 冒烟失败，不跑全量（省 GPU 额度）。看上面 traceback

## 日志尾部（最后 40 行）

```
Processing file 1Zdjnkn4EHOI5_k08apofwRgTjWpai4E4 model_best.pth
Downloading...
From: https://drive.google.com/uc?id=1477-st1s1TxXN6oqfM5ZnsQwd8BCzVg1
To: /kaggle/temp/FoundationPose/weights/2023-10-28-18-33-37/config.yml
0%|          | 0.00/708 [00:00<?, ?B/s]100%|██████████| 708/708 [00:00<00:00, 2.46MB/s]
Downloading...
From (original): https://drive.google.com/uc?id=1E9FPB5WFIBMLrOJqZLpoVOK4Mjzrrxhv
From (redirected): https://drive.google.com/uc?id=1E9FPB5WFIBMLrOJqZLpoVOK4Mjzrrxhv&confirm=t&uuid=c869457d-f2bc-476f-b720-968de6d6059e
To: /kaggle/temp/FoundationPose/weights/2023-10-28-18-33-37/model_best.pth
0%|          | 0.00/68.2M [00:00<?, ?B/s] 22%|██▏       | 15.2M/68.2M [00:00<00:00, 149MB/s] 45%|████▍     | 30.4M/68.2M [00:00<00:00, 70.5MB/s] 78%|███████▊  | 53.0M/68.2M [00:00<00:00, 113MB/s] 100%|██████████| 68.2M/68.2M [00:00<00:00, 120MB/s
Downloading...
From: https://drive.google.com/uc?id=1kQkQG-q_VvLRozv30hyeLB7P_jiEEqiE
To: /kaggle/temp/FoundationPose/weights/2024-01-11-20-02-45/config.yml
0%|          | 0.00/778 [00:00<?, ?B/s]100%|██████████| 778/778 [00:00<00:00, 3.28MB/s]
Downloading...
From (original): https://drive.google.com/uc?id=1Zdjnkn4EHOI5_k08apofwRgTjWpai4E4
From (redirected): https://drive.google.com/uc?id=1Zdjnkn4EHOI5_k08apofwRgTjWpai4E4&confirm=t&uuid=e898c500-8ce1-4833-a981-8802cdee1817
To: /kaggle/temp/FoundationPose/weights/2024-01-11-20-02-45/model_best.pth
0%|          | 0.00/190M [00:00<?, ?B/s]  9%|▉         | 16.8M/190M [00:00<00:01, 166MB/s] 21%|██        | 39.8M/190M [00:00<00:00, 203MB/s] 32%|███▏      | 60.3M/190M [00:00<00:00, 166MB/s] 44%|████▎     | 82.8M/190M [00:00<00:00, 186MB/s] 55%|
Download completed
[step] gdown 权重 -> rc=0  12s
======================================================================
[step] 冒烟：建模 + 3 帧
+ /usr/bin/python3 /kaggle/input/datasets/yeleewe/b2-foundationpose-data/run_b2_foundationpose.py --data /kaggle/input/datasets/yeleewe/b2-foundationpose-data/b2_data/b2_data --out /kaggle/working --work /kaggle/working/b2_work --repo /kaggle/temp/Fo
usage: run_b2_foundationpose.py [-h] --data DATA --out OUT [--repo REPO]
[--seqs SEQS] [--limit LIMIT] [--skip-nerf]
[--track]
run_b2_foundationpose.py: error: unrecognized arguments: --work /kaggle/working/b2_work --mesh-mode refviews
[step] 冒烟：建模 + 3 帧 -> rc=2  0s
[kernel] 中止：冒烟失败，不跑全量（省 GPU 额度）。看上面 traceback
冒烟失败，不跑全量（省 GPU 额度）。看上面 traceback
/usr/local/lib/python3.13/dist-packages/mistune.py:435: SyntaxWarning: invalid escape sequence '\|'
cells[i][c] = re.sub('\\\\\|', '|', cell)
/usr/local/lib/python3.13/dist-packages/nbconvert/filters/filter_links.py:36: SyntaxWarning: invalid escape sequence '\_'
text = re.sub(r'_', '\_', text) # Escape underscores in display text
[NbConvertApp] Converting notebook __script__.ipynb to html
[NbConvertApp] Writing 315734 bytes to __results__.html
]
```

## 产物

- 文件：STATUS.json, b2-foundationpose-ref-view-mode-on-v5-instrument.log, b2-foundationpose-ref-view-mode-on-v5-instrument.prev-1119-193023.log, watch.log

## AI 下一步（自动执行，无需用户发消息）

读 diagnosis.md 与本日志 → 修 run_b2.py / run_b2_foundationpose.py → 重新推送 → 重新挂 watch_b2.py

完整日志：`b2-foundationpose-ref-view-mode-on-v5-instrument.log`｜结构化状态：`STATUS.json`｜心跳：`watch.log`
