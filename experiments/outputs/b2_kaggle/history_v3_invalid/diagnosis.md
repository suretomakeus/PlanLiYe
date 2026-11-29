# B2 内核自动诊断（2026-11-19 20:57:23）

- 内核：`yeleewe/b2-foundationpose-ref-view-mode-on-v5-instrument`
- 终态：**COMPLETE**｜运行 79.8 分钟｜自动重推 0 次
- 分类：**success**｜待办动作：**evaluate**

## 步骤结果（最后 25 条）

- [step] 验证 torch+cuda
- [step] 验证 torch+cuda -> rc=0  12s
- [step] pip install pytorch3d
- [step] pip install pytorch3d -> rc=0  836s
- [step] pip install nvdiffrast
- [step] pip install nvdiffrast -> rc=0  133s
- [step] pip install pybind11
- [step] pip install pybind11 -> rc=0  2s
- [step] cmake+make mycpp
- [step] cmake+make mycpp -> rc=0  14s
- [step] 验证 mycpp 可导入
- [step] 验证 mycpp 可导入 -> rc=0  0s
- [step] kaolin 源码安装（best-effort）
- [step] kaolin 源码安装（best-effort） -> rc=0  439s
- [step] mycuda 编译（best-effort）
- [step] mycuda 编译（best-effort） -> rc=1  40s
- [step] 预检 model-free 依赖
- [step] 预检 model-free 依赖 -> rc=1  17s
- [step] gdown 权重
- [step] gdown 权重 -> rc=0  11s
- [step] 冒烟：建模 + 3 帧
- [step] 冒烟：建模 + 3 帧 -> rc=0  43s
- [step] 全量 600 帧
- [step] 全量 600 帧 -> rc=0  2734s
- [kernel] 产物：

## 错误摘录（最后 15 条）

- Traceback (most recent call last):
- ImportError: cannot import name 'common' from 'bundlesdf.mycuda' (/kaggle/temp/FoundationPose/bundlesdf/mycuda/__init__.py)

## 日志尾部（最后 40 行）

```
124.3906, 124.3906, 124.3906, 124.3906, 124.3906, 124.3906, 124.3750,
124.3750, 124.3750, 124.3750, 124.3750, 124.3594, 124.3594, 124.3438,
124.3438, 124.3438, 124.3438, 124.3281, 124.3281, 124.3281, 124.3281,
124.3281, 124.3281, 124.3125, 124.3125, 124.3125, 124.3125, 124.3125,
124.2969, 124.2969, 124.2969, 124.2812, 124.2812, 124.2812, 124.2812,
124.2812, 124.2812, 124.2812, 124.2656, 124.2656, 124.2500, 124.2500,
124.2500, 124.2500, 124.2500, 124.2500, 124.2500, 124.2344, 124.2344,
124.2344, 124.2344, 124.2344, 124.2344, 124.2188, 124.2188, 124.2188,
124.2188, 124.2188, 124.2188, 124.2188, 124.2188, 124.2188, 124.2188,
124.2031, 124.2031, 124.1875, 124.1875, 124.1875, 124.1875, 124.1875,
124.1875, 124.1875, 124.1875, 124.1875, 124.1719, 124.1719, 124.1719,
124.1719, 124.1719, 124.1719, 124.1562, 124.1562, 124.1562, 124.1562,
124.1562, 124.1562, 124.1562, 124.1562, 124.1406, 124.1406, 124.1406,
124.1406, 124.1406, 124.1406, 124.1406, 124.1406, 124.1250, 124.1250,
124.1250, 124.1250, 124.1250, 124.1250, 124.1250, 124.1250, 124.1250,
124.1094, 124.1094, 124.1094, 124.0938, 124.0938, 124.0938, 124.0781,
124.0781, 124.0781, 124.0781, 124.0625, 124.0625, 124.0469, 124.0469,
124.0469, 124.0469, 124.0312, 124.0312, 124.0312, 124.0156, 124.0156,
124.0156, 124.0000, 124.0000, 123.9844, 123.9844, 123.9844, 123.9844,
123.9688, 123.9688, 123.9688, 123.9688, 123.9688, 123.9531, 123.9531,
123.9531, 123.9531, 123.9531, 123.9375, 123.9375, 123.9375, 123.9375,
123.9375, 123.9219, 123.8750, 123.8281, 123.8281, 123.7656, 123.7188,
123.6875, 123.6875, 123.6719, 123.6406, 123.6094, 123.5000, 123.4844])
[infer] seq_05/frame_0099 ok 4517ms
[infer] 完成：{'method': 'FoundationPose ref-view-derived mesh, per-frame register', 'mesh_mode': 'refviews', 'mesh_file': '/kaggle/working/b2_work/ref_views/ob_0000001/model/model.obj', 'n_frames': 600, 'n_ok': 600, 'peak_vram_GiB': 2.53, 'est_refine_i
B2_RUNNER_DONE
[step] 全量 600 帧 -> rc=0  2734s
[kernel] 产物：
b2_frames.csv  16.4 KB
b2_run.json  0.3 KB
B2_DONE
/usr/local/lib/python3.13/dist-packages/mistune.py:435: SyntaxWarning: invalid escape sequence '\|'
cells[i][c] = re.sub('\\\\\|', '|', cell)
/usr/local/lib/python3.13/dist-packages/nbconvert/filters/filter_links.py:36: SyntaxWarning: invalid escape sequence '\_'
text = re.sub(r'_', '\_', text) # Escape underscores in display text
[NbConvertApp] Converting notebook __script__.ipynb to html
[NbConvertApp] Writing 318949 bytes to __results__.html
]
```

## 产物

- 文件：STATUS.json, _live, _verify, b2-foundationpose-ref-view-mode-on-v5-instrument.log, b2-foundationpose-ref-view-mode-on-v5-instrument.prev-1119-193023.log, b2-foundationpose-ref-view-mode-on-v5-instrument.prev-1119-205723.log, b2_frames.csv, b2_frames.csv.kaggle-partial, b2_run.json, b2_work, diagnosis.md, history_v2, ob_in_cam, watch.log
- b2_frames.csv：{'rows': 600, 'columns': ['seq', 'frame', 'status', 'ms']}
- b2_run.json：{"method": "FoundationPose ref-view-derived mesh, per-frame register", "mesh_mode": "refviews", "mesh_file": "/kaggle/working/b2_work/ref_views/ob_0000001/model/model.obj", "n_frames": 600, "n_ok": 600, "peak_vram_GiB": 2.53, "est_refine_iter": 5}

## AI 下一步（自动执行，无需用户发消息）

自动写 report_b2.py：ob_in_cam 换算回世界系（direct_ydown 约定）→ 误差评估 → 更新 STATUS.md → 汇报 B2 第一行数字

完整日志：`b2-foundationpose-ref-view-mode-on-v5-instrument.log`｜结构化状态：`STATUS.json`｜心跳：`watch.log`
