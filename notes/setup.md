# PlanLiYe 环境与实验笔记

## 环境搭建（2026-10-11）
# Miniconda 安装（清华镜像）
wget https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
~/miniconda3/bin/conda init bash
source ~/.bashrc
# conda 服务条款（新版必须）
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
# 创建项目环境
conda create -n genesis python=3.11 -y
conda activate genesis
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install genesis-world
pip install pillow
# OSMesa 软渲染（无 NVIDIA 驱动时的渲染方案）
sudo apt install libosmesa6 libosmesa6-dev
echo 'export PYOPENGL_PLATFORM=osmesa' >> ~/.bashrc
source ~/.bashrc

## 2026-10-12
- 完成：Genesis 1.4.3 CPU 环境跑通；单目/双目渲染验证；v1 采集脚本（静态随机位姿 × 20帧）
- 实测：单帧 ~0.1s（OSMesa, 320×240, 2器械）→ 2万帧约 33 分钟，可行
- 已验证：seed=42 数据可复现（两次运行 z 序列完全一致）；内核有缓存，二次运行快一倍
- 已知问题：深度/分割通道 OSMesa 下为 None（RGB 可用）；depth 验证可用几何投影替代
- 下一步：v2 连续轨迹采集（帧间小扰动，模拟手持运动）


## 2026-10-14
- 完成：project_check.py 针孔投影验证通过
  - 预测 u=160.0, v=113.8；实测器械像素中心 u=161.8, v=110.6；误差 3.7px（<20px 验收线）
  - 结论：手写针孔模型与 Genesis 渲染器遵循同一套几何，正向成像链路数学自洽
- 完成：stereo_depth.py 双目视差恢复深度（逆向，研究核心第一战）
  - 平行光轴 + 严格校正配置（基线⊥光轴）；uL=167.35, uR=151.50, disparity=15.85px
  - Z_est = f*B/disparity = 0.787m vs 真值 0.834m，误差 5.72%
  - 残差来源：器械有体积，像素质心≠几何中心（4.2 要处理的正问题）
- 教训：视差公式 Z=fB/d 仅对"基线⊥光轴"的校正几何成立；toe-in 配置不成立（首版光轴斜基线导致视差偏小、深度偏大 1.5 倍）
- 环境注意：OSMesa 下 seg/depth 通道为 None；器械定位用"去地板+黑底+亮度分割"最稳（Box 不支持 color，Rigid 材质无 color 字段）
- 下一步：v2 数据集全帧 3D 三角化 -> 重建器械 3D 轨迹 -> 与 json 真值轨迹对比（4.2 主线的直接落地）


## 2026-10-15 轨迹恢复闭环 ✅
- v3 数据集（平行光轴双目，50帧连续游走）
- reconstruct: 背景差分 → 视差 → Z=fB/d → 反投影 → 世界系
- 结果：平均误差 1.1 cm，最大 1.3 cm（Z≈0.43m 稳定）
- 残差归因：质心偏置 + 深度放大（测量侧，非几何侧）


## 2026-10-27 6DoF 基线（位置 + 长轴）✅
- `reconstruct_6dof.py`：一阶法（质心视差 → Z → 反投影 + 左右轮廓平面求交）→ 模型化重投影精化（least_squares，端点约束用盒子长度 L=0.15）→ 置信度加权（PCA 特征值比）→ 时序平滑（位置 KF + 方向一阶低通）→ 条件化评估
- `reconstruct_orientation.py`：双目轮廓 PCA 主轴 → 左右视锥平面求交 → 世界系长轴方向
- 排查 6dof 版「原始位置 1828cm」：打印串行（把精化值贴到了「原始」行）+ refine() 目标函数在 ±π 处跳变（PCA 主轴符号任意，端点 pmax/pmin 随符号对调），LM 被带出 1.4m；与 first_order 无关
- 修正：Genesis 四元数实为 (w,x,y,z)（genesis/utils/geom.py:210），旧脚本按 (x,y,z,w) 解真值 → 长轴误差虚高到 17.8°/48.8°（该读数作废）
- 结果（v4，50 帧，平行双目，0.02×0.02×0.15m 盒子）：位置 0.78cm（max 1.16cm），长轴 0.97°（max 4.88°）
- 对照（同数据）：端点式精化 4.39°/0.85cm、KF+α=0.5 平滑 4.58°/0.85cm，均劣于原始；8 角点盒子矩匹配 0.72°/0.25cm
- 结论：一阶法已到测量噪声底（视差 Δ≈1px、PCA 轴≈0.5°），干净仿真上继续调参没有空间；4.2 的改进转向退化鲁棒性（遮挡/噪声/内参扰动），并用完整器械网格做模型化
- 教训：① Genesis 四元数 (w,x,y,z)，w 在首位；② PCA 主轴无头尾，残差必须对 ±π 折叠，否则优化在断崖上跑；③ 移植已验证代码必须复制粘贴
- 工程整理：数据集迁到 `data/v1..v4`，脚本分到 `experiments/{collect,reconstruct,legacy}`，图件统一到 `experiments/outputs`；所有脚本内的路径已同步，三个重建脚本重跑数字不变


## 2026-10-27（续）B1 正式基线：真实器械 6 序列 ✅
- 器械：dVRK Large Needle Driver 420006（`jhu-dvrk/instrument-cad`）。CAD 是 6 个分离连杆且缺 URDF 变换 → `prepare_mesh.py` 取轴杆远端 0.12 m + 两个真实钳口**近似装配**，减面到 20k，导出 `assets/instrument_needle_driver.obj`（长 0.1293 m）
- 数据：`collect_data_v5.py`，6 序列 × 100 帧，平行双目（f=207.8、B=0.06、320×240），运动改成平滑随机游走（≈1°/帧，接近手持），前两条序列标 `val`
- 评估：`evaluate_baseline.py`（位置/长轴/成功率/ATE/单帧耗时/无效帧标记，口径对齐计划书 §3.4）
- 结果（600 帧全有效）：
  - 位置 mean 0.19 / median 0.18 / P95 0.36 / max 0.50 cm
  - 长轴 mean 1.01 / median 0.79 / P95 2.63 / max 5.22°
  - 成功 @≤2cm&≤5° **99.8%**，ATE 0.21 cm，单帧 26.8 ms
- 对照 v4 方块：位置从 0.78 cm 降到 0.19 cm —— 细杆的轮廓质心几乎没有系统偏置（方块那 +7.6 mm 的 z 偏差消失）
- 结论：B1 达到计划书验收线（median ≤1.5 cm、95% ≤2 cm、90% ≤5°），可作为 B2/M 的对照基线
- 坑：20k 面网格在 OSMesa 下单帧约 90 ms/相机（方块约 1 ms），600 帧采集约 15 分钟；细杆轮廓只有 ~216 像素（方块 730–860）


## 2026-11-17 W2 退化台架（第一部分：把坏条件加到图上）✅
- 改了什么：新建 `experiments/reconstruct/degrade.py`（从 evaluate_baseline.py 原样复制分割/质心/重建函数，再加噪声、模糊、缩小、抹轮廓四种退化）和 `experiments/reconstruct/benchmark_robust.py`（全量批量跑 + 画曲线）。已验证的老脚本一行没动。
- 为什么：要回答「条件变差时掉多少」，不用重新渲染和采集，直接在现有 v5 的 600 帧图上加坏条件即可。
- 怎么验证：① 强度=0 时必须复现 0.18 cm / P95 0.36 / 长轴 P95 2.63° / 成功 99.8%，与 evaluate_baseline.py 逐项一致 ② 全量 600 帧 × 17 种配置 = 10200 行 ③ 回归 check_v4.sh 仍是 0.8 cm / 1.0°。三项都过。
- 实测（600 帧，有效 600 帧，括号是位置中位/P95）：

| 坏条件 | 结果 | 什么时候超过 2 cm |
|---|---|---|
| 不动（干净） | 0.18 / 0.36 cm | — |
| 挡住 20% | 1.30 / 1.49 cm | — |
| 挡住 40% | 2.44 / 2.63 cm，成功率 0% | **约 30–35%** |
| 挡住 60% | 3.52 / 3.70 cm，跳变 14.3% | — |
| 噪声 σ=5 | 0.21 / 0.37 cm | — |
| 噪声 σ=10 | 0.37 / 0.92 cm，跳变 16.8% | 不会，但朝向先崩 |
| 噪声 σ=20 | **0/600 帧有效（分割全失效）** | — |
| 模糊 k=3 / k=5 | 0.37 / 0.55 cm | 不会 |
| 缩小 2× / 4× | 0.37 / 0.47 cm | 不会（但长轴 P95 到 11°） |
| f 错 ±10% / ±20% | 4.4 / 8.8 cm | **10% 就超** |
| 主点错 ±10 px | 约 3.0 cm | **10 px 就超** |

- 结论：位置误差对「标定错」最敏感（f 错 20% → 8.8 cm，与手算 0.44×20%=8.8 cm 一致），其次是遮挡（约 35% 越线），对噪声和模糊反而很稳。长轴比位置更早崩：噪声 σ=10 时位置还在 0.37 cm，长轴 P95 已经 9.9°。
- 坑：① 噪声 σ=20 时三通道噪声叠加超过背景差分阈值 30，整张图都被当成器械，这一档只能报「有效率 0」，不能报误差 ② 遮挡是简化做法——左右眼各自按自己的 PCA 主轴切掉末端一段，不是世界里同一个遮挡物；60% 时的跳变有一部分可能来自这个简化 ③ matplotlib 缺中文字体，图内标签用英文 ④ 缩小图必须先缩小再放大回 320×240，否则 f/cx/cy 全对不上
- 产物：`outputs/w2_robust_frames.csv`、`w2_robust_summary.json`、`w2_robust_curves.png`、`w2_degrade_vis.png`
- 插曲：验证时重跑了一次 evaluate_baseline.py，精度数字与 10-27 完全一致，但单帧耗时刷新成 8.9 ms（原记录 26.8 ms）——纯机器负载差异，不是改动，b1_v5_* 三个产物已还原到原版本

## 2026-11-17（续）W2 可观测性检查 ✅
- 新增 `experiments/reconstruct/observability_probe.py`，只打印结论，不改已有代码。想回答「哪些错误图像里根本看不出来，别浪费时间去做精化」。
- 实验 1（焦距自标定）：把 f 改成 1.0/1.05/1.1/1.2 倍重新反推位姿，反投回图像的误差全是 0，但算出的深度从 0.441 m 变到 0.530 m（真实深度误差 0.33 → 8.50 cm）。
  - 结论：**焦距错和外部尺度错在图像上完全一样，自标定不可行**。f 必须靠标定或外部信息，别指望重投影残差能发现它（重投影残差永远是 0，因为算法正好按那个 f 反解）。
- 实验 2（已知长度补遮挡）：用标称长度 0.1293 m 除以轮廓像素长度估深度。未遮挡时就差 8.05 cm，挡 20% 差 21.3 cm，挡 40% 差 42.8 cm（质心视差法始终 0.33 cm）。
  - 原因：分割只拿到器械亮的那一段（约 51 px），不是完整的 12.9 cm（理论约 61 px）。标称长度和可见像素对不上。
  - 结论：**直接拿标称长度除像素长度不行**。想靠已知长度补遮挡，必须先有「网格 ↔ 可见部分」的对应关系，也就是 W6 的模型化。所以 M 走模型化路线，不是简单几何公式。
- 对 B2 选型的影响：f 错这类问题学习模型也救不了（信息不在图像里），报告里要明说；遮挡这类问题有救，但要靠模型化而不是调参。


## 2026-11-18 W3 启动：B2 选 WAPR，数据已备好（等 Kaggle 跑数字）⏳
- 计划调整：原来定 FreeZeV2 当 B2，查证后发现**它只有论文、没有公开代码**（`andreacaraffa/freeze` 那个仓库只是官网）。换成 **WAPR（ECCV 2026）**：代码、权重、自定义 RGB-D + CAD 示例全公开（`pip install wapr` + HuggingFace 权重 + example 06），输入正好是「RGB-D + 内参 + 米制网格」，而且它本身就是精化模型，能同时当 B2 对照和后面 M 的候选。
- 算力账：本地有 NVIDIA MX450，但**只有 2 GB 显存**，跑不动；Kaggle 免费 T4 有 16 GB，够用，每周 30 小时额度本次约用 1 小时。**不租卡**。
- 改了什么：新建 `prepare_wapr_data.py`（v5 → WAPR 四文件场景格式）和 `run_wapr_kaggle.py`（Kaggle 上跑 WAPR 并出同口径误差表），另外写了 `notes/kaggle_w3_guide.md`（小白操作步骤）。
- 数据准备：网格导出为 `models/instrument.ply`（最大边 0.1293 m，单位米）；初版深度图把质心视差的 Z 填到全部 mask 像素上（常量深度），这份已保留为 `wapr_scenes_const`，后来升级为沿轴变化版，见下一节。真值 `gt.json` 也放进每个场景目录，Kaggle 只需上传一个文件夹。全 600 帧，每版约 200 MB。
- 怎么验证的：① 两个新脚本语法检查通过 ② 600 个场景目录、600 个 rgb.png、600 个 depth.npy、600 个 gt.json，数量对 ③ 抽查 frame_0000：深度 240×320、216 个有效像素、Z=0.4437 m，与 B1 的 0.44 m 一致。
- 还没做的：**WAPR 推理本身没跑过**。本地显卡不够，必须在 Kaggle 免费 T4 上跑，步骤见 `notes/kaggle_w3_guide.md`。拿到 pos_med / pos_p95 / axis_p95 / success / 单帧耗时才能收尾 W3。
- 坑：① FreeZeV2 无代码，选型要查「有没有可运行代码」而不只看论文 ② PowerShell 里 WSL 的嵌套引号会炸，跑 Python 简单检查时尽量用单引号或临时脚本文件。


## 2026-11-18（续）W3 深度图升级：从常量改成沿轴变化 ✅
- 为什么改：原来把质心的 0.44 m 填给全部 mask 像素，但器械长轴和光轴约成 56°，12.9 cm 的杆子两端本来差约 6–7 cm 深度。常量深度等于把这个信息抹掉了，WAPR 拿去做网格对齐可能学偏。
- 改了什么：`prepare_wapr_data.py` 新增 `depth_along_axis()`——用 B1 从**图像**反推的 3D 中心线 C + ax，对每个 mask 像素在中心线上找投影落在该像素的点，取它的 Z。解不出来或超出 [0.2, 1.0] m 就退回质心深度。**全程没用真值，也没用 CAD 网格**——CAD 只在 WAPR 推理时用于位姿精化，不参与造深度图。
- 怎么验证：新增 `verify_wapr_depth.py`，用真值**只做核对**（不参与生成）。抽查 5 帧，器械两端深度差：
  - 新版沿轴深度：0.0738 / 0.0715 / 0.0735 / 0.0718 / 0.0779 m
  - 真值中心线：0.0697 / 0.0703 / 0.0715 / 0.0723 / 0.0747 m
  - 旧版常量深度：全是 0
  - 结论：新版和真值差约 3 mm，趋势和量级都对；深度范围约 [0.40, 0.48] m，均值仍≈0.44 m，与 B1 一致。
- 数据：新版 `wapr_scenes/` 与旧版 `wapr_scenes_const/` 各 600 帧、200 MB，都加进 `.gitignore`。Kaggle 指南补了消融跑法：两组各跑一次，比较 WAPR 误差，就能回答"深度质量重不重要"。
- 回归：check_v4.sh 仍 0.8 cm / 1.0°。
- 还没做：WAPR 推理本身仍未跑（本地 MX450 2 GB 不够），等 Kaggle 免费 T4。


## 2026-11-18（续二）W3 上 Kaggle 跑批：认证打通 + 修掉 4 个会白跑的坑 ⏳
- 认证：新版 Kaggle API 令牌（`KGAT_` 开头）存进 `~/.kaggle/access_token`（权限 600），`kaggle config view` 显示 username `yeleewe`、auth_method `ACCESS_TOKEN`。
  - `kaggle auth login` 的默认方式在 WSL 下用不了：它在 WSL 内开 `127.0.0.1:8000–9000` 等回调，Windows 浏览器访问 localhost 到不了 WSL，报 `ERR_CONNECTION_REFUSED`。`--no-launch-browser` 能绕开（改成手动粘码），但最省事的是直接用令牌文件。
- 复核深度图（我自己重算，不看代码自述）：30 帧 6405 个 mask 像素，没有一个深度偏离质心深度超过 0.12 m，范围 0.405–0.484 m；把深度反投回 3D 后，每个点到重建中心线的距离**平均 2.2 mm、P95 4.3 mm**，与几毫米粗的杆子吻合 → 深度图在三维里确实是细杆，不是平板。这条比「两端差」更能说明问题。
- 修掉 4 个会直接白跑的问题（原来那份脚本）：
  1. `kernel-metadata.json` 用 `"gpu": "t4"` 指定显卡——**不是合法字段**，会被忽略。改用 `"machine_shape": "NvidiaTeslaT4"`，并在推送时再加 `--accelerator NvidiaTeslaT4`。（顺带查到 Kaggle 已把 P100 标记退役，会自动换成 T4。）
  2. 输出目录默认是本地路径 → 在 Kaggle 上写到 `/root/...`，而 `kaggle kernels output` 只收 `/kaggle/working`，等于跑完拿不到结果。改为默认 `/kaggle/working`。
  3. 消融两组写同一个文件名 → 跑完第二组把第一组覆盖。加 `--tag`，产物变成 `w3_*_new` / `w3_*_const`。
  4. 没有逐帧容错 → 一帧报错整轮全丢。改为 try/except + 每 25 帧落盘 + 失败原因计数。
- 另加一件重要的事：**位姿约定未知**。WAPR 给相机系位姿，真值在 Genesis 世界系，两者可能有「y 朝上/朝下」和「物体→相机 / 相机→物体」两种差异。脚本把 4 种组合全算出来，按位置误差自动选最好的那组并写进 summary，不靠猜。
- 因此场景目录要做两处补充：新增 `world.json`（相机外参 camL/right/up/forward）；`prepare_wapr_data.py` 增加 `--const` 以便一次重建两版深度。已重新生成两版各 600 帧，抽查：沿轴版 0.4096–0.4834 m，常量版精确 0.4437 m。
- 传输方式改了：400 MB 摊成 12000 个小文件太慢，打成 `tar.gz` 只剩 **26 MB**（深度图高度可压），上传 5 秒完成。Kaggle 上解压到 `/kaggle/temp`；`WAPR_CACHE_DIR` 也指到 `/kaggle/temp`——否则几个 G 的权重会被当成产物一起下载。
- 内核流程（`experiments/kaggle_kernel/run_w3.py`）：装 wapr → bootstrap → **3 帧冒烟，成功才跑全量** → 沿轴版 → 常量版；每步打印返回码和耗时，失败打印完整 traceback。
- 坑：内核 slug 由 `title` 决定。`id` 写的是 `w3-wapr`，但 title 生成的实际 slug 是 `w3-wapr-baseline-on-v5-instrument`，用错 slug 查状态会报无权限。已把 metadata 的 id 对齐到后者。
- 现状：数据集 `yeleewe/wapr-scenes` 已创建（ready），内核已推送，**在排队等 T4**。数字待补。


## 2026-11-19 W3 跑通：WAPR 在 Kaggle T4 上出数字 ✅

- 结果（600 帧全有效，位姿约定 `direct_ydown`）：
  - WAPR + 沿轴深度：位置中位 **0.31 cm** / P95 0.56 / 最大 1.03；长轴中位 **0.89°** / P95 2.32 / 最大 4.69；成功@2cm&5° **100%**；679 ms/帧
  - WAPR + 常量深度（消融）：位置中位 53.93 cm / P95 93.05；长轴 35.51°；成功 0%
  - 对照 B1：0.18 cm / 0.79°，26.8 ms/帧
  - 分序列位置中位：0.18 / 0.48 / 0.24 / 0.32 / 0.30 / 0.30 cm
- 怎么验证的：① Kaggle 内核跑完状态 COMPLETE，6 个产物下载回本地 ② 没有只信脚本写的 summary，另写脚本直接读 CSV 重算一遍，中位/P95/最大/成功率完全一致 ③ 位姿约定不是勉强择优：`direct_ydown` 是 0.31 cm，其余三种是 12.4 / 47.6 / 45.9 cm、长轴 43–70°，差一个数量级 ④ v4 回归 `check_v4.sh` 仍是 0.8 cm / 1.0°，没被改坏 ⑤ Kaggle 用量 0.34 h（30 h 额度里）
- 关键解读（写报告必须带上）：**深度图是 B1 从图像反推的中心线生成的，不是真值，也不是真实深度相机**。所以这组数字的含义是「B1 给的深度 + WAPR 精化」，不是「WAPR 独立从传感器深度出发」。这也解释了为什么位置只比 B1 差一点：WAPR 拿到的深度里已经含了 B1 的答案。
- 消融解读：常量深度把误差从 0.31 cm 打到 53.9 cm（连它自选最不坏的约定也有 47.8 cm）。说明 WAPR 吃的深度必须带「三维形状」，用一个质心深度糊满整个 mask 不行。反过来说，11-18 那次「沿轴深度升级」是必要的，不是锦上添花。
- 耗时账（内核里每步实测）：pip install wapr 7 s → 下权重 4 s → apt 装 OpenGL 开发库 40 s → apt 装 libnvidia-gl-580 25 s → 3 帧冒烟 53 s（含现场编译渲染模块）→ 沿轴版 600 帧 413 s → 常量版 600 帧 421 s。合计约 16 分钟 GPU。
- 5 个坑（每个都会让整轮白跑）：
  1. **数据集路径不能写死**。Kaggle 会把上传的 tar.gz 自动解开，而且多套一层，实际是 `/kaggle/input/wapr-scenes/wapr_scenes/wapr_scenes/seq_00`。改成在 `/kaggle/input` 下按「目录名 + 是否有 seq_00」自动搜。第一版写死路径，白等了一晚上排队——教训：**推之前先在本地把数据集下载下来看真实结构**。
  2. **镜像缺 OpenGL 开发库**。WAPR 第一次运行要用 CMake+nvcc 现场编译渲染模块，报 `Could NOT find OpenGL`。装 `libglvnd-dev libglx-dev libopengl-dev libgl1-mesa-dev libglu1-mesa-dev libegl1-mesa-dev` 后编译通过（14/14 目标全部链接成功）。
  3. **镜像里只有 Mesa 软件 GL，没有显卡的 EGL**。编译过了但运行报 `EGL error: eglGetDisplay`；改用软件渲染能建出上下文，但 llvmpipe 最高只支持 **GLSL 4.50**，WAPR 着色器要 **4.60**，直接顶死。真正解法是 `apt install libnvidia-gl-580`（匹配内核模块 580.x），装完 `libEGL_nvidia.so.0` 和 `10_nvidia.json` 都出现，GL 4.6 正常。
  4. **nvdiffrast 装不上**：`pip install git+...` 报 "Getting requirements to build wheel did not run successfully"，因为 pip 的构建隔离目录里看不到 torch。加 `--no-build-isolation` 才行（本次靠坑 3 的解法通关，没用上它，但已写成兜底）。
  5. **内核推送目录里的附加文件在 Kaggle 上看不到**。把 `run_wapr_kaggle.py` 和内核脚本放一起推，实际跑的却是数据集里那份旧副本（traceback 路径暴露了）。所以**改运行器必须同时更新数据集版本**。
- 顺带踩到但和结果无关：`kaggle kernels logs` 在内核运行期间返回空，只有跑完才推日志——"没日志"不等于"没在跑"；PowerShell 会吃掉 WSL 命令里的 `$` 和反引号，带循环/变量的命令要写成脚本文件再执行。
- 代码改动：`run_w3.py` 重写（自动找数据、渲染器逐级降级、逐步骤日志）；`run_wapr_kaggle.py` 加 `to_np`（WAPR 可能返回 GPU 张量，直接 `np.asarray` 会炸）；`report_w3.py` 改成两个变体用**同一个**约定比较（否则常量版会自动挑"最不坏"的约定，消融就不是同口径）。
- 产物：`experiments/outputs/w3_kaggle/`（两个 summary、三个 CSV、完整日志）、`experiments/outputs/w3_compare.json`
