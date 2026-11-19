# W3 · 在 Kaggle 免费显卡上跑 WAPR（操作步骤）

> 本地显卡是 MX450，只有 2 GB 显存，跑不动 WAPR。Kaggle 免费 T4 有 16 GB，够用。
> 全程零花费。每周免费额度 30 小时，这次任务大概用 1 小时。

## 第 1 步：把数据传到 Kaggle（只做一次）

1. 打开 Kaggle → 右上角 **Add Data** → **New Dataset**
2. 把本地这两个文件夹**都**上传（都放进同一个数据集）：
   - `experiments/outputs/wapr_scenes/`　新版：深度沿器械长轴变化（推荐）
   - `experiments/outputs/wapr_scenes_const/`　旧版：深度是常量（用来做对比）
   每个 600 帧、约 200 MB，合计 400 MB
3. 数据集名字填 `wapr-scenes`，创建
4. 新建 Notebook → 右上角 **Settings** → Accelerator 选 **GPU T4 x2 或 x1**（选 x1 省额度）
5. 左侧 **Add Data** → 把自己刚建的 `wapr-scenes` 加上

## 第 2 步：Notebook 里按顺序执行下面几格

**第 1 格：安装 WAPR**

```python
!pip install -q wapr
!python -m wapr.bootstrap --feature core dinov2
```

> 这一步会下载几个 G 的模型权重并编译 GPU 组件，大概 10–30 分钟，属正常。
> 如果报缺组件，改成 `--feature core dinov2 det2d sam2` 再跑一次。
> 如果提示磁盘满，加一行 `import os; os.environ["WAPR_CACHE_DIR"]="/kaggle/temp/wapr"` 再装。

**第 2 格：把本地脚本写进 Notebook**

把 `experiments/reconstruct/run_wapr_kaggle.py` 的内容原样复制到下面这格（注意顶部的 `%%writefile` 要保留）：

```python
%%writefile run_wapr_kaggle.py
（这里粘贴 run_wapr_kaggle.py 的全部内容）
```

**第 3 格：先跑 5 帧冒烟测试**

```python
!python run_wapr_kaggle.py --scenes /kaggle/input/wapr-scenes/wapr_scenes --limit 5
```

看到打印出「WAPR 就绪：5 帧」和位置误差，说明环境通了。

**第 4 格：跑全 600 帧**

```python
!python run_wapr_kaggle.py --scenes /kaggle/input/wapr-scenes/wapr_scenes
```

跑完会在 `/kaggle/working/` 下生成 `w3_wapr_frames.csv` 和 `w3_wapr_summary.json`，下载回来放进 `experiments/outputs/`。

**第 5 格（可选，消融）：用旧版常量深度再跑一次，看深度质量到底重不重要**

```python
!mkdir -p /kaggle/working/const
!python run_wapr_kaggle.py --scenes /kaggle/input/wapr-scenes/wapr_scenes_const --out /kaggle/working/const
```

> 这次结果写到 `/kaggle/working/const/`，不会覆盖新版。两组 summary 数字一对比，
> 就能回答"沿轴变化的深度到底有没有用"，这本身就是论文里可以写的一小格消融。

## 第 3 步：把结果告诉我

把 summary 里这几个数字发回来：

- `pos_med`、`pos_p95`（位置误差中位数、95 分位）
- `axis_med`、`axis_p95`（长轴角度误差）
- `success`（≤2cm 且 ≤5° 的成功率）
- `sec_per_frame`（单帧耗时）

拿到这些数字我就能把 W3 收尾，更新 STATUS 和四方法对照表。

## 出问题怎么办

| 现象 | 原因 / 处理 |
|---|---|
| `No module named wapr` | 第 1 格没跑成功，重跑 |
| `CUDA out of memory` | 数据集挂载路径写错了，或选到了 CPU；确认加速器是 T4 |
| 找不到场景目录 | 数据集名字不是 `wapr-scenes`，按实际名字改 `--scenes` 路径 |
| 位置误差大得离谱（几十 cm） | 位姿矩阵可能是「相机到物体」而不是「物体到相机」，需要把 R 转置、t 取负再比；告诉我数字我来改 |
| 跑得很慢 | 600 帧 × 若干候选，T4 上预计 10–30 分钟，属正常 |
