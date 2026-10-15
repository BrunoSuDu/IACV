# IACV Assignment 1：特征匹配与 Panorama

作业有两个主要入口：**`run_part1.py` 做特征实验，`run_part2.py` 做 panorama**。两部分正式实验和可视化已经完成，查看结果不需要重新运行实验。

## 先看这些文件

| 目的 | 文件 |
| --- | --- |
| 老师的原始要求 | [Assignment PDF](Assignment_1_Python_Keypoints_Descriptors_Stitching.pdf) |
| Part 1 结果与完整可视化 | [Notebook](notebooks/PART1_RESULTS_ANALYSIS.ipynb) · [HTML](notebooks/PART1_RESULTS_ANALYSIS.html) |
| Part 2 结果与完整可视化 | [Notebook](results/part2-v1/comparison/PART2_RESULTS_ANALYSIS.ipynb) · [HTML](results/part2-v1/comparison/PART2_RESULTS_ANALYSIS.html) |
| Part 2 的实际结论、局限与反例 | [PART2_RESULTS.md](results/part2-v1/comparison/PART2_RESULTS.md) |
| Part 1 实验与参数说明 | [PART1_IMPLEMENTATION.md](docs/PART1_IMPLEMENTATION.md) |
| Part 2 复现、手机照片和指标说明 | [PART2_IMPLEMENTATION.md](docs/PART2_IMPLEMENTATION.md) |
| 不熟悉代码时的阅读顺序 | [PROJECT_MAP.md](docs/PROJECT_MAP.md) |

## 目录怎么分

```text
Assigment1/
├── Assignment_1_...pdf  老师的作业要求
├── run_part1.py        Part 1 正式入口
├── run_part2.py        Part 2 正式入口
├── src/                算法、实验调度、结果汇总
├── configs/            固定实验图像与场景配置
├── data/               当前实验使用的 GRAF、HPatches、Keble 图像
├── models/             本地权重与固定版本的官方 SuperGlue 源码
├── results/
│   ├── part1-17x40-v1/ Part 1 正式 CSV、匹配图、统计表
│   └── part2-v1/       Part 2 正式 CSV、panorama、mask、分析报告
├── notebooks/          Part 1 的完整分析 Notebook 与 HTML
├── docs/               两部分实现说明、选型依据、课程参考材料
├── tools/              从已有结果生成分析文档的辅助脚本
├── tests/              算法与实验协议的回归测试
└── archive/            历史审计、临时测试、预览图、旧图及未使用的数据
```

Part 2 notebook 留在自己的 `results/part2-v1/comparison/`，与输入 CSV、PNG 保持配套。`docs/part2_selection/` 是 Part 1 结果导出的选型依据，Part 1 notebook 会读取其中的统计 CSV，因此保留在原路径。

`.venv/` 是现有 Python 环境；三个 requirements 文件分别记录普通依赖、learned 依赖和完整环境版本。它们都有用途。后续工具运行时可能重新生成 `tmp/` 和 `__pycache__/`，属于可再生的运行缓存。

## build_report 是干嘛的

`src/experiments/build_report.py` 是 **Part 1 的结果汇总器**，由 `run_part1.py` 调用：

1. 读取已经完成的实验 CSV、metadata 和模型身份记录。
2. 检查配置、记录数量、指标公式和共享特征是否符合实验协议。
3. 生成质量/时间/内存汇总表、变换曲线、配对比较与按序列或源图分组的统计区间。

它不提取特征、不运行匹配模型、不生成新的实验观测。这里的 build 是“生成汇总报告”，不是安装依赖或编译工程。

`src/experiments/report_part2.py` 做 **Part 2 的结果验证和分析报告**，还负责生成、执行 notebook 并导出 HTML。`src/experiments/reporting.py` 则是单次 Part 1 实验的基础汇总函数。三者的范围不同，均被现有入口使用。

## 常用命令

在项目根目录使用现有 `.venv`。下面的验证只读正式结果，不重新推理：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B src/experiments/build_report.py --validate-only
```

需要重新做实验时，指定全新目录；这些命令会运行真实实验：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B run_part1.py --results-root results/part1-new-run
.\.venv\Scripts\python.exe -X utf8 -B run_part2.py --output results/part2-new-run
```

手机三图是 Part 2 的可选扩展，按左、中、右顺序提供实际照片：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B run_part2.py --images "D:\photos\left.jpg" "D:\photos\centre.jpg" "D:\photos\right.jpg" --scene-id phone_triplet --output results/part2-phone-v1
```

已有正式输出拒绝覆盖。更多参数见两份 implementation 文档；辅助分析脚本见 [tools/README.md](tools/README.md)。

## 已完成的结果与整理记录

Part 1 正式主记录为 HPatches 9,860、Synthetic 5,440、GRAF 34，兼容 SIFT 辅助对照 1,804 条。Part 2 为 5 个主配置、4 个辅助对照，共 432 条 panorama 记录及 25 组完整请求计时。具体科学结论以 notebook 和结果说明为准。

本次整理保留实验算法、正式结果、输入图像、模型和 notebook 的当前内容与路径。旧 smoke 输出、检查脚本、预览图、历史审计和未使用的素材集中到 `archive/`，没有永久删除。移动清单与逐文件哈希验证见 [archive/README.md](archive/README.md)。原来的长 README 也保存在其中，环境与模型准备记录可追溯。
