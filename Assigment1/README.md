# IACV Assignment 1：特征匹配与 Panorama

本 README 中的命令均在 `Assigment1/` 文件夹中执行；从仓库根目录开始时，先运行 `cd Assigment1`。

`run_part1.py` 运行特征实验，`run_part2.py` 运行彩色 panorama 实验。已有正式结果保存在 `results/`；补画报告图表使用独立的 Python 程序，读取已有结果即可。

## 从现有结果生成报告图表

在项目根目录使用现有环境执行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tools/plot_part1_results.py
.\.venv\Scripts\python.exe -X utf8 -B tools/plot_part2_results.py
.\.venv\Scripts\python.exe -X utf8 -B tools/plot_part2_results.py --results-root results/part2-my-photos-v1
```

分别写入：

- `results/part1-17x40-v1/visualizations/`
- `results/part2-v1/visualizations/`
- `results/part2-my-photos-v1/visualizations/`

每个目录的 `figures/` 放 PNG，`tables/` 放 CSV。文件名按主题编号，例如 `06_homography_01.png`。CSV 保留完整数值、配置标识与缺失值，适合整理进最终报告。这些命令不需要 Jupyter，不运行特征提取、匹配或新的 RANSAC，也不重新拼接图片。

已有非空输出目录会拒绝覆盖。再次画图时指定新目录，例如：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tools/plot_part1_results.py --output results/part1-17x40-v1/visualizations-v2
```

Part 1 默认读取 `docs/part2_selection/` 中已保存的统计表和 provenance，校验其与原始 CSV 的身份一致。若需要重新计算完整 17×40 协议的统计表及五张概览图：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tools/analyze_part1_results.py
.\.venv\Scripts\python.exe -X utf8 -B tools/plot_part1_results.py --analysis-root results/part1-17x40-v1/analysis --output results/part1-17x40-v1/visualizations-recomputed
```

统计重算默认写到 `results/part1-17x40-v1/analysis/`，不会覆盖原有选型统计。只需要报告图时，执行最前面的三条画图命令即可。

## 文件用途

| 内容 | 位置 |
| --- | --- |
| 课题原文 | [Assignment PDF](Assignment_1_Python_Keypoints_Descriptors_Stitching.pdf) |
| 实验入口 | `run_part1.py`、`run_part2.py` |
| 算法、评价、实验调度和汇总 | `src/` |
| 固定源图和拼接场景 | `configs/` |
| 实验数据和 GT | `data/` |
| 本地模型、官方 SuperGlue 源码及许可证 | `models/` |
| 报告统计和画图入口 | [tools/README.md](tools/README.md) |
| 正式原始 CSV、统计表、匹配图、panorama、mask 和 crop | `results/` |
| 实现与指标说明 | [Part 1](docs/PART1_IMPLEMENTATION.md)、[Part 2](docs/PART2_IMPLEMENTATION.md) |
| Part 1 → Part 2 的选型依据 | [选型说明](docs/part2_selection/PART1_TO_PART2_SELECTION.md) |
| Part 2 正式结果解释 | [PART2_RESULTS.md](results/part2-v1/comparison/PART2_RESULTS.md) |
| 代码阅读顺序 | [PROJECT_MAP.md](docs/PROJECT_MAP.md) |
| 几何、指标、共享特征、输出保护等测试 | `tests/` |

Part 1 正式协议含 HPatches 9,860、Synthetic 5,440、GRAF 34 条主记录，以及 1,804 条兼容 RootSIFT 辅助记录；FAST/BRIEF 补充实验另列。默认 Part 2 有 432 条 panorama 记录，手机照片结果另存在 `part2-my-photos-v1`。失败记录也是结果，不能当作无效文件丢弃。

## 实验与汇总入口

检查现有 Part 1 结果，不重跑实验：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B src/experiments/build_report.py --validate-only
```

重新运行实验需指定全新目录：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B run_part1.py --results-root results/part1-new-run
.\.venv\Scripts\python.exe -X utf8 -B run_part2.py --output results/part2-new-run
```

Part 1 默认执行完整正式协议；单独挑选 HPatches 序列可使用 `src/main.py --sequences`，属于独立子集实验。已有正式结果和配置不随之改变。

Part 2 默认在实验后生成 `comparison/` 汇总表和 `visualizations/` 图表。`--only experiments` 跳过汇总；`--only report` 用于尚无 comparison 的完整新实验。已有正式 comparison 时，补画图请使用 `tools/plot_part2_results.py`。

自己的三张照片按左、中、右顺序传入：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B run_part2.py --images "D:\photos\left.jpg" "D:\photos\centre.jpg" "D:\photos\right.jpg" --scene-id phone_triplet --output results/part2-phone-v1
```

完整参数、评价边界与失败原因见两份实现说明。

## 环境和数据准备

Python 3.10；三个依赖文件分别是普通运行依赖、learned 方法依赖、原实验完整环境快照。`requirements-lock.txt` 保留原环境版本，其中也包含当时安装的开发工具，并非最小安装清单。

在其他机器重建环境时，可参考原实验记录的版本；PyTorch 的 CPU/CUDA wheel 必须适合目标机器：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install --no-deps -r requirements-learned.txt
```

OpenCV 使用 `opencv-contrib-python` 提供 BRIEF/FREAK。LightGlue 固定 commit `eb42fee2d71449efb0aa5c10549752b5d75384d8`；使用 `--no-deps` 安装该依赖文件，避免上游的 `opencv-python` 覆盖 contrib。无 CUDA 时运行实验需显式传 `--device cpu`。

数据布局：

```text
data/graf/img1.ppm img2.ppm img4.ppm H1to2p.txt H1to4p.txt
data/hpatches/i_*/1.ppm ... 6.ppm H_1_2 ... H_1_6
data/hpatches/v_*/1.ppm ... 6.ppm H_1_2 ... H_1_6
data/Panorama/keble_a.jpg keble_b.jpg keble_c.jpg
```

HPatches 使用完整图像序列，正式协议要求 57 个 illumination、59 个 viewpoint 序列。数据中的 attribution/readme 保留。手机照片需另行提供；已有手机实验 metadata 记录了当次实际输入路径。

## 本地模型准备

实验只从本地加载模型，缺失时报错。LightGlue/SuperPoint 使用官方 release：

```powershell
New-Item -ItemType Directory -Force models/checkpoints | Out-Null
$release = 'https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv'
$modelFiles = @(
  @('superpoint_v1.pth', 'superpoint_v1.pth'),
  @('superpoint_lightglue.pth', 'superpoint_lightglue_v0-1_arxiv.pth'),
  @('sift_lightglue.pth', 'sift_lightglue_v0-1_arxiv.pth')
)
foreach ($modelFile in $modelFiles) {
  $destination = Join-Path 'models/checkpoints' $modelFile[1]
  if (-not (Test-Path -LiteralPath $destination)) {
    Invoke-WebRequest -Uri "$release/$($modelFile[0])" -OutFile $destination
  }
}
```

SuperGlue 使用 [Magic Leap 官方实现](https://github.com/magicleap/SuperGluePretrainedNetwork)，固定 commit `ddcf11f42e7e0732a0c4607648f9448ea8d73590`，outdoor 权重，100 次 Sinkhorn、匹配阈值 0.2。保留其 [官方许可证](https://github.com/magicleap/SuperGluePretrainedNetwork/blob/ddcf11f42e7e0732a0c4607648f9448ea8d73590/LICENSE)。

```powershell
$sgCommit = 'ddcf11f42e7e0732a0c4607648f9448ea8d73590'
$sgBase = "https://raw.githubusercontent.com/magicleap/SuperGluePretrainedNetwork/$sgCommit"
$sgFiles = @('models/superglue.py', 'models/weights/superglue_outdoor.pth', 'LICENSE')
foreach ($sgFile in $sgFiles) {
  $sgDestination = Join-Path 'models/superglue_official' $sgFile
  if (-not (Test-Path -LiteralPath $sgDestination)) {
    New-Item -ItemType Directory -Force (Split-Path -Parent $sgDestination) | Out-Null
    Invoke-WebRequest -Uri "$sgBase/$sgFile" -OutFile $sgDestination
  }
}
```

适配器加载前检查固定官方文件的 Git blob SHA-1，并把实际 SHA-256 记入每次模型 manifest：

| 文件 | Git blob SHA-1 |
| --- | --- |
| models/superglue.py | 5a89b0348075bcb918eab123bc988c7102137a3d |
| models/weights/superglue_outdoor.pth | 5ca3392bd5349790d7bc1c246961fc041b88c1e8 |
| LICENSE | afc1ed1db5d14d18e546de546762dd45fc78ef1d |

## 验证与提交

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests -v
```

真实模型集成和图像 smoke 测试默认跳过，须显式启用；普通测试使用数组、已知几何或 mock。`.venv/` 与 `.git/` 保留在本机，不放进提交包。原题和课程 demo PDF 可供核对，最终报告仍需单独编写。模型、数据是否随作业上传应遵循课程提交要求；运行所需下载来源与路径如上。
