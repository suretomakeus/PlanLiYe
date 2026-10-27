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


## 2026-10-27（文档）讲解文档 docs/explainer.html
- 面向"没做过这个方向"的读者：11 节 + 术语表，每个符号首次出现给定义，不做防御性表述
- 内容链路：问题定义 → 针孔投影 → 双目视差 → 平面求交 → 分割 → B1 流水线与结果 → 器械/数据 → 误差归因 → 四个坑 → B1/B2/B3 消融链 → 下一步
- 3 个交互滑块（纯 JS，无外部依赖）：视差→深度、f 误差→位置误差、遮挡→质心偏移
- 图：4 张手绘 SVG + 5 张实测/示意 PNG（mask 放大、器械渲染、误差直方图、逐序列曲线）
- 归档：tag `v0.3-explainer`
