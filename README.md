# 基于深度学习的鱼类检测与计数系统

面向水产养殖场景的鱼类检测、目标跟踪、数量统计与桌面原型系统。项目以 YOLOv8n 为检测模型，以 ByteTrack 完成多目标轨迹关联，通过稳定轨迹过滤减少重复计数，并使用 PySide6 提供本地批量处理界面。

项目代码与模型清单来自“人工智能基础课程设计”。仓库只保存核心源码、配置、测试和模型元数据，不包含数据集、测试视频、模型权重及本机运行产物。

## 系统流程

```text
图片 / 视频
    ↓
YOLOv8n 目标检测
    ↓
ByteTrack 两阶段轨迹关联
    ↓
稳定轨迹过滤（按持续帧数去重）
    ↓
数量统计、CSV/JSON/曲线导出
    ↓
PySide6 桌面原型展示
```

## 主要功能

- 使用 YOLOv8n 完成养殖鱼类目标检测，输出边界框、类别和检测置信度。
- 使用 ByteTrack 关联相邻帧中的检测框，为不同轨迹分配稳定 ID。
- 统计达到最小持续时长的稳定轨迹，减少同一鱼体跨帧重复计数和短时误检。
- 支持图片与视频处理，输出标注图片/视频、检测 JSON、计数 CSV、轨迹 CSV 和数量曲线。
- 支持一次选择 1—20 张图片或 1—5 份视频进行后台批量处理。
- 支持取消处理、自定义输出目录、最小窗口布局和深色系统主题兼容。
- 默认输出到相对原型目录的 `runs/gui`，避免依赖当前工作目录。
- 提供训练、评估、速度基准、标签校验、域诊断、域适应和计数评估脚本。

## 实验结果

### 1. 检测模型选择

在相同数据划分、640 输入、50 轮训练、随机种子 42 和相同增强策略下比较 YOLOv8n 与 YOLO11n：

| 指标 | YOLOv8n | YOLO11n |
| --- | ---: | ---: |
| 验证集 Recall | 0.8186 | 0.8154 |
| 验证集 mAP50-95 | 0.4646 | 0.4673 |
| 测试集 Recall | 0.8226 | 0.8054 |
| 测试集 mAP50-95 | 0.5089 | 0.5053 |
| 检测耗时（ms/张） | 5.27 | 5.29 |

两个模型在验证集和测试集上的 mAP50-95 差距均小于 0.5 个百分点，按预设规则转为比较 Recall。YOLOv8n 在两个划分上的 Recall 均更高，因此选作同域基线检测器。

### 2. 目标视频域适配

同域模型直接用于池塘和虹鳟视频时出现明显域偏移，目标域验证集 mAP50 仅为 0.0351。使用池塘、虹鳟视频域标注帧与 LILA 数据进行混合域适应后：

| 数据集 | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| 域适应前目标域验证集 | 0.1292 | 0.1159 | 0.0351 | 0.0091 |
| 域适应后目标域验证集 | 0.5378 | 0.4744 | 0.4793 | 0.1585 |
| 冻结后留出测试集（单次评估） | 0.4517 | 0.3348 | 0.2951 | 0.0796 |

模型参数、输入尺寸和跟踪阈值仅使用验证集选择。留出测试集在模型冻结后只评估一次，没有用于反向调参。

### 3. 计数误差

系统不会把单一视频输出直接解释为“全视频唯一鱼数”。当前 `summary.json`（schema version 2）同时记录：

- `counts.reported_metric` 与 `counts.reported_count`：默认报告指标为 `peak_stable_count`，即单帧内同时可见的稳定轨迹数峰值；
- `counts.last_stable_count`：末帧稳定数量；
- `counts.stable_unique_tracks`：全视频出现过的稳定轨迹总数；
- `counts.mean_stable_count`、`counts.median_stable_count` 及数量曲线；
- `track_fragmentation`：稳定轨迹数与峰值可见数量之比，用于提示鱼进出画面或轨迹 ID 分裂，但它不是 ID 切换次数本身。

上述指标含义不同：末帧数量对画面结束位置敏感，稳定轨迹总数可能因 ID 分裂而多计，峰值稳定数量也不能当作独立鱼体普查结果。评测时使用指定抽样时间点的稳定数量与人工计数对照，共 6 个抽样点：

| 场景 | MAE | RMSE | 平均相对误差 | 平均有符号误差 |
| --- | ---: | ---: | ---: | ---: |
| 池塘 | 3.33 | 3.56 | 45.83% | -3.33 |
| 虹鳟 | 1.67 | 1.91 | 13.12% | -1.00 |
| 全部样本 | 2.50 | 2.86 | 29.48% | -2.17 |

这组结果只描述当前 6 个抽样时间点，样本量较小，不能据此给出总体误差的精确结论或置信区间。结果说明系统在这些样本上总体存在少计倾向，池塘场景误差明显高于虹鳟，应将池塘结果理解为保守估计和有限适用结果。人工观看标注视频后记录的“明显 ID 切换”为池塘 6 次、虹鳟 9 次，该统计属于定性复核，不是逐帧轨迹真值，也不能替代 MOTA、MOTP 和 IDF1。

## 项目结构

```text
.
├── app.py                         # 桌面原型入口
├── app/
│   ├── engine.py                  # 检测、跟踪、统计与导出核心逻辑
│   └── gui.py                     # PySide6 界面
├── config/
│   └── bytetrack_fish.yaml        # ByteTrack 两阶段阈值配置
├── models/
│   ├── final_model.json           # 同域模型选择与冻结清单
│   └── final_video_model.json     # 视频域适配、参数和计数误差记录
├── scripts/
│   ├── train_yolo.py              # 训练入口
│   ├── evaluate_yolo.py           # 检测评估
│   ├── benchmark_yolo.py          # 统一速度基准
│   ├── track_count.py             # 视频跟踪与计数
│   ├── validate_yolo_labels.py    # YOLO 标签校验
│   ├── analyze_video_frames.py    # 视频域诊断
│   ├── extract_video_domain_frames.py
│   ├── prepare_video_domain_subset.py
│   └── evaluate_tiling.py         # 切片推理对比实验
├── tests/                         # 自动化测试
├── requirements.txt               # 当前实验环境依赖
├── requirements-lock.txt          # 完整版本锁定
├── check_environment.py           # 运行环境检查
├── python.cmd                     # Windows 环境快捷入口
├── activate_environment.ps1       # PowerShell 环境激活脚本
└── run_prototype.cmd              # 原型启动脚本
```

## 环境要求

项目开发和验证环境为：

- Windows 11
- Python 3.12
- NVIDIA GPU（可选；训练实验使用 RTX 4060 Laptop GPU，8 GB）
- CUDA 12.6 对应的 PyTorch 与 torchvision（GPU 训练推荐，CPU 环境可运行基础检查和有限推理）
- Ultralytics、OpenCV、PySide6、lap、NumPy、Pandas 等依赖

`requirements.txt` 固定了课程实验环境中的版本。不同显卡或 CPU 环境需要根据 PyTorch 官方安装说明调整 CUDA/CPU wheel。`check_environment.py` 在没有 CUDA、模型权重和数据集时会使用 CPU 完成基础检查，并将可选的推理测试标记为 `skipped`；只有传入 `--require-inference` 时才会把缺少资产视为失败。

## 安装

建议使用项目本地虚拟环境：

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
. .\activate_environment.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python .\check_environment.py
```

也可以不激活环境，直接使用 Windows 快捷入口：

```powershell
.\python.cmd .\check_environment.py
```

`activate_environment.ps1` 和 `python.cmd` 不包含任何本机用户路径，均以项目目录为基准。

## 模型权重与数据

为避免公开仓库体积过大并遵守数据来源要求，仓库不包含数据集、视频、模型权重和实验输出。

运行桌面原型前，需要将冻结的域适应权重放置为：

```text
models/best_video_adapted.pt
```

权重对应的 SHA-256、冻结参数和评估结果记录在 `models/final_video_model.json`：

```text
631ABCE877D7B1FB548C0174A766CB8CC18C36937D362E6B366B86699ECC57D6
```

同域基线权重预期路径为 `models/best.pt`，其冻结记录位于 `models/final_model.json`。普通预训练权重可通过 Ultralytics 获取，并分别保存为 `models/yolov8n.pt` 或 `models/yolo11n.pt`。

训练与评估脚本通过命令行 `--data` 接收本地 YAML 配置文件。数据集、视频及标注文件需要根据使用场景单独准备，不应提交到公开仓库。

## 启动桌面原型

Windows 下可直接双击或执行：

```powershell
.\run_prototype.cmd
```

或使用项目 Python 入口：

```powershell
.\python.cmd .\app.py
```

原型默认使用：

- 模型：`models/best_video_adapted.pt`
- 跟踪配置：`config/bytetrack_fish.yaml`
- 输入尺寸：640
- 高分阈值：0.25
- 低分关联阈值：0.10
- 最小稳定轨迹时长：1 秒

默认输出目录为原型目录下的相对路径 `runs/gui`，可在界面中修改或选择其他目录。

## 常用命令

### 环境检查

```powershell
.\python.cmd .\check_environment.py --data data\LILA_Community_Fish\dataset\data.yaml --model models\yolov8n.pt
```

`--data` 和 `--model` 均为可选项；不提供时仍会检查 Python 依赖、CPU/GPU 状态并执行矩阵计算。默认目录只使用项目内 `data/` 和 `models/`，不再读取仓库外的兄弟目录。

### 训练与评估

```powershell
.\python.cmd .\scripts\train_yolo.py --model models\yolov8n.pt --data path\to\data.yaml --name yolov8n_fish --epochs 50
.\python.cmd .\scripts\evaluate_yolo.py --model runs\train\yolov8n_fish\weights\best.pt --data path\to\data.yaml --name yolov8n_fish_test
```

### 视频跟踪与计数

```powershell
.\python.cmd .\scripts\track_count.py `
  --model models\best_video_adapted.pt `
  --source path\to\video.mp4 `
  --name demo_count `
  --imgsz 640 `
  --conf 0.25 `
  --iou 0.7 `
  --min-track-seconds 1.0
```

### 标签校验

```powershell
.\python.cmd .\scripts\validate_yolo_labels.py --dataset path\to\dataset --split train --split val
```

### 自动化测试

```powershell
.\python.cmd -m unittest discover -s tests -v
```

自动化测试使用模拟模型、临时视频和临时 YAML 数据运行，克隆仓库后不需要权重或外部数据集即可执行。需要本地冻结权重的完整性检查使用 `skipUnless`：缺少权重时会明确显示 skipped，而不是失败。当前共 82 项测试；在有冻结权重的环境中全部通过，在无权重环境中 81 项通过、1 项跳过。

## 设计说明

- **先检测、后跟踪**：逐帧统计会把同一鱼体重复计数，因此用 ByteTrack 维持跨帧 ID，再统计稳定轨迹。
- **统一视频处理核心**：命令行和 PySide6 原型都调用 `scripts.track_count.process_video_core`，共享检测、稳定过滤、标注渲染和 schema version 2 的 summary 生成逻辑。
- **两阶段高低分关联**：检测推理阈值降到 0.10，使低分框能够进入 ByteTrack 第二阶段；界面最终展示阈值保持为 0.25。
- **稳定轨迹过滤**：默认轨迹需要持续至少 1 秒，短时误检不计入最终数量。
- **区分多个计数语义**：界面主卡片展示峰值稳定数量，并单独显示末帧稳定、原始轨迹和稳定轨迹总数，避免把“末帧数量”隐式当成唯一鱼数。
- **留出测试只评估一次**：模型、输入尺寸、置信度和跟踪参数冻结后再评估留出测试集，避免测试集参与调参。
- **如实保留局限**：改进候选若只提升检测指标但恶化计数误差，不替换冻结模型；池塘场景在界面和结果中均提示为保守估计。

## 已知限制

- 池塘场景受反光、遮挡和鱼群重叠影响较大，检测召回率和计数准确率仍明显低于虹鳟场景。
- 模型输出的是稳定轨迹数，不等于人工确认的精确鱼数。
- 缺少逐帧轨迹真值，无法计算 MOTA、MOTP 和 IDF1。
- 视频域适配权重和训练数据未包含在本仓库中，克隆后需要单独准备权重与数据。
- 当前原型以 Windows 桌面环境为主，其他平台需要自行调整启动脚本和 Qt 平台配置。

## 数据来源说明

静态检测实验使用 LILA BC Community Fish Detection Dataset 中符合水产养殖主题的养殖鱼类数据，并清洗掉不符合主题的鲨鱼、鳐鱼、海星及非养殖类别。视频域实验只保留池塘和虹鳟场景，无法完成人工标注的高密度鲑鱼素材未进入训练和测试。

公开仓库不重新分发原始数据集、视频与人工标注文件，使用者应自行遵守原始数据集的许可和使用要求。
