# 代码阅读与文件用途

日常使用从项目根目录 README 进入；实验结论见 comparison 中的结果说明；报告图表使用 tools 中的普通 Python 程序生成。

## 先理解完整流程

Part 1：读图 → detector/descriptor → matcher → GT 评价与 RANSAC → 保存 CSV/匹配图 → 汇总报告。

Part 2：复用特征与 matcher → RANSAC → H 组合与画布 → 彩色 warp、有效 mask、融合 → 保存 panorama → 比较图像、质量和成本。

detector 找关键点，descriptor 描述局部外观，matcher 建立对应。SuperGlue、LightGlue 是 matcher；SuperPoint 同时产生关键点和描述子。

## 主入口与主要算法

| 文件 | 负责什么 | 何时需要读 |
| --- | --- | --- |
| `run_part1.py` | 调度 Part 1 的正式实验和汇总 | 理解 Part 1 如何整体运行 |
| `run_part2.py` | 调度现有数据或手机照片的 panorama 实验 | 理解 Part 2 的参数和入口 |
| `src/features.py` | 方法注册、特征数据结构、描述子统计 | 看有哪些方法、输出格式是什么 |
| `src/detectors.py`、`src/descriptors.py` | 创建经典检测器与描述子 | 查 SIFT、ORB、FAST、FREAK 等参数 |
| `src/classical_pipeline.py`、`src/matching.py` | 经典特征提取、BF Ratio/CC 匹配与计时 | 看经典方法如何实现 |
| `src/learned_features.py`、`src/superglue_adapter.py` | SuperPoint、LG、官方 SG 的加载与共享特征适配 | 看 learned 方法如何实现 |
| `src/evaluation.py` | GT 匹配正确性、repeatability、分母和一对一对应 | 理解 Part 1 的评价公式 |
| `src/homography.py` | raw matches 的 RANSAC 与 GT 四角误差 | 理解几何估计与准确率 |
| `src/part2_pipeline.py` | Part 2 特征缓存、受控实验、计时和结果保存 | 看 panorama 实验怎么组织 |
| `src/stitching.py` | H 组合、画布、warp、mask、平均与 feather 融合 | 看 panorama 的核心实现 |

## 实验和结果汇总

| 文件/目录 | 负责什么 |
| --- | --- |
| `src/experiments/runner.py` | 运行 Part 1 图像对实验，保存逐行结果和完成记录 |
| `src/experiments/run_synthetic.py` | 运行几何、光度变换实验 |
| `src/experiments/run_supplementary.py` | FAST 参数与教学 BRIEF 的补充实验 |
| `src/experiments/build_report.py` | 验证并汇总 Part 1 已有 CSV；生成统计表、曲线和配对比较 |
| `src/experiments/report_part2.py` | 验证 Part 2 已有 CSV/PNG；生成汇总表并调用 PNG/CSV 图表导出 |
| `src/experiments/reporting.py` | 单次 Part 1 运行的基础摘要表 |
| `src/experiments/protocol.py`、`inventory.py` | 固定参数、输出保护、身份和完整库存规则 |
| `src/experiments/uncertainty.py` | 按 sequence/source 分组的 bootstrap 与敏感性统计 |
| `src/experiments/plot_part2.py`、`plot_outputs.py` | Part 2 静态图表和两部分共用的 PNG/CSV 保存工具 |
| `tools/` | 从现有结果计算统计与生成报告图表的入口 |

`build_report.py` 被 Part 1 主入口和测试直接引用。删除或随意移动它会使报告命令失效；它属于完整实验交付的一部分。

## 其余支撑模块

| 文件/目录 | 用途 |
| --- | --- |
| `src/datasets/`、`configs/` | 数据集枚举、固定图像来源与 scene 配置 |
| `src/transformations.py`、`photometric.py` | 可控几何和光度变换 |
| `src/feature_masks.py` | 同步过滤特征、描述子和 native fields；计算身份哈希 |
| `src/brief.py` | 固定采样 pattern 的教学 BRIEF |
| `src/image_io.py` | 支持中文路径的读图 |
| `src/timing.py` | 预热、重复测量和 GPU 同步 |
| `src/visualization.py` | 关键点、匹配和变换示意图 |
| `src/main.py` | 单独运行 HPatches/GRAF 的底层 CLI，也是 smoke 验证入口 |
| `tests/` | 检验几何、指标分母、共享特征、库存和失败语义 |

## 报告素材与本地文件

`docs/part2_selection/` 保留 Part 1 选型统计、图表和指标说明，是 Part 1 画图程序的输入。说明中的“尚未实现 Part 2”描述当时的预选状态；当前 Part 2 结论见 `results/part2-v1/comparison/PART2_RESULTS.md`。

`results/` 保存受控实验的原始记录、匹配图、panorama、mask 和 crop。图表程序在各结果目录的 `visualizations/` 中保存新图和表；不能把失败记录或不同阈值/参考/融合的输出当作重复垃圾。

`.venv` 是本地运行环境，`.git` 是版本记录，提交时通常不打包。实际运行仍会产生可再生的 Python 或 Matplotlib 缓存。
