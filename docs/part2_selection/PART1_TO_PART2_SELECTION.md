# Part 1 结果分析与 Part 2 配置预选

日期：2026-10-08。最终建议 **5 个主配置、4 类特征**：SIFT+BF Cross-check、ORB+BF Cross-check、FAST+FREAK+BF Cross-check、SuperPoint+LightGlue、SuperPoint+SuperGlue。前三者提供完整 CPU baseline 与资源/几何取舍，LightGlue 为主要 learned 候选，SuperGlue 为同一 SuperPoint 特征上的鲁棒性对照。该结论是进入 Part 2 的预选，尚无实际 panorama 优劣结论。

选择依据是失败计入分母的 Homography accuracy、困难 viewpoint/独立几何变换、可靠对应数量、阶段成本与特征多样性。没有归一化加权总分，也没有把单个方法称为所有条件下的赢家。至少三种实质不同特征及 learned 方法的课程要求见 [Assignment_1_Python_Keypoints_Descriptors_Stitching.pdf](D:/桌面/IACV/Assigment1/Assignment_1_Python_Keypoints_Descriptors_Stitching.pdf) §3–5、§12（PDF pp.7–9,12–13）。

实现交接见 [PART2_RECOMMENDED_CONFIGS.md](D:/桌面/IACV/Assigment1/docs/part2_selection/PART2_RECOMMENDED_CONFIGS.md)；所有原始指标/分母/方向排名见 [CONFIGURATION_RANKING.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/CONFIGURATION_RANKING.csv)。

## 1. 数据身份、阅读范围与复现

正式实验：`part1-17x40-v1`，根目录 `D:/桌面/IACV/Assigment1/results/part1-17x40-v1`。原实验 Git HEAD `33a0cb01ef2dbf6f6a24419f89738dca6262a55b`；原 code/config SHA-256 `67084e64d568b688944f4bf628c86dcb71e06c72ffacf2eb0e220dae32c5dd5d`；审计后当前代码身份 `4f83841321629f0eb687ac1d50827856065721a62de015db33a4f93d3400c9e4`，差异只在两个后处理模块。分析未改变上述源码。

已阅读 Assignment Part 1 指标与 Part 2、[README.md](D:/桌面/IACV/Assigment1/README.md)、[docs/PART1_IMPLEMENTATION.md](D:/桌面/IACV/Assigment1/docs/PART1_IMPLEMENTATION.md)、[docs/FINAL_CODE_RESULTS_AUDIT.md](D:/桌面/IACV/Assigment1/docs/FINAL_CODE_RESULTS_AUDIT.md)、协议/匹配/评价/Homography/计时/mask 实现，以及正式 comparison 的质量、几何、运行时、paired、learned controls、cluster uncertainty 和 synthetic curves 表。只读重新聚合 **14 个正式 raw CSV**；原有 comparison 未覆盖。原 raw 文件列表、各文件 SHA-256、41 个已有 comparison CSV 身份与环境记录在 [analysis_provenance.json](D:/桌面/IACV/Assigment1/docs/part2_selection/analysis_provenance.json)。

| 数据集 | 每个 primary 配置 | Primary 总行数 | Auxiliary 行数 | 独立分组单位 |
| --- | --- | --- | --- | --- |
| HPatches | 580 pairs | 9,860 | 1,160 | 116 sequences：57 illumination/285 pairs，59 viewpoint/295 pairs |
| Synthetic geometry | 8×28 settings（含唯一 identity） | 3,808 | 448 | 固定 8 source images |
| Synthetic photometric | 8×12 settings | 1,632 | 192 | 同一固定 8 source images |
| GRAF | 2 pairs | 34 | 4 | 1 sequence，仅辅助例子 |

HPatches+Synthetic=15,300 primary；auxiliary 含 GRAF=1,804。RootSIFT controls 单独分组，未混入 17 配置。FAST/BRIEF supplementary 为 12 选定 pairs 的 84/24 行，不扩增主实验场景数。

只读核验：精确 primary/auxiliary 数量、每配置单位数、重复键、Inf、共享特征哈希与 extraction IDs；**612 项正式摘要数值**与重算相符，见 [official_summary_reconciliation.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/official_summary_reconciliation.csv)；既有 category cluster CI的**608个区间边界值**也一致，见 [confidence_interval_reconciliation.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/confidence_interval_reconciliation.csv)。3,591 个既有 results/data/models 文件的 SHA-256 与审计 baseline 一致；分析开始时 src/tests/configs/docs/README/入口文件的哈希也保持一致。未发现新的科学有效性阻断项。

在仓库根目录顺序运行下面两条命令即可重建本目录统计/图表和报告；脚本只写本分析目录，不导入实验 pipeline、不加载模型、不估计 H。

```powershell
./.venv/Scripts/python.exe -X utf8 docs/part2_selection/analyze_saved_results.py
./.venv/Scripts/python.exe -X utf8 docs/part2_selection/write_selection_reports.py
```

[analyze_saved_results.py](D:/桌面/IACV/Assigment1/docs/part2_selection/analyze_saved_results.py) 计算统计；[write_selection_reports.py](D:/桌面/IACV/Assigment1/docs/part2_selection/write_selection_reports.py) 将这些统计与显式选型判断生成报告；`pre_analysis_workspace_hashes.json` 保存既有工作区身份。CSV 使用 UTF-8 BOM，空单元格表示 NaN。

## 2. 指标语义与不确定性

`n_features` 为 descriptor-retained query 点中 GT 共可见的数量；`n_putative` 是该评价区域内一对一 matches，`n_correct` 是 GT transfer error≤3px 的 matches；PMR=`n_putative/n_features`，Precision=`n_correct/n_putative`，Matching score=`n_correct/n_features`，Recall=`n_correct/n_correspondences`，后者分母是 GT 几何允许的最大一对一特征对应。Detector repeatability 在 descriptor 边界过滤前测，feature repeatability 在保留特征上测。表中是每 pair 指标的算术均值，不是总计数之比。

RANSAC 使用 **raw putative matches**，不使用 GT 筛选；inlier ratio 分母也为 raw matches，因此不能拿评价区的 `n_putative` 反算 RANSAC ratio。`homography_success` 只说明返回有限非退化 H、至少4 inliers；不保证 H 正确。H error 是源图 **四个角点相对 GT 的平均 transfer error**，不是匹配点 residual。H accuracy≤3/5px 的分母为全部 pairs，失败/非有限 error 均为该阈值下不成功；H error 本身保持 NaN，没有填零。

所有误差均值/中位数与 precision 等同时列 valid_count。NaN timing 是结构性：classic 独立 detection/description，SuperPoint/RootSIFT 联合 extraction；未用零补齐。失败返回的 inliers=0 是原协议保存的真实结果；未擅自插补。`correct_lt4/10/50` 是 GT 正确对应不足的诊断率，阈值10/50并非经过校准的拼接成功标准；没有空间分布数据，点数不能替代非共线/覆盖检查。

Bootstrap：2,000 次、seed=0、95% percentile；HPatches 在 sequence 内保留五个 pairs，illumination/viewpoint 各自重采样；overall 分层保持 57/59 sequence 比例。Synthetic 在每个 type/level 或同一 type 的两端点组内重采样 **8 source clusters**，不把不同 levels 当独立图像。估计量是有效保存行均值，配对差仅用共同有效行，同时保存两侧 marginal/paired means、各自分母与 paired 分母。全 NaN 或少于2有效 clusters 不给 CI。GRAF 1 cluster 无可用 CI。

现有正式 category CI 使用同类 cluster 原理；本目录新增 overall 分层 CI、threshold-accuracy paired CI、136 个 primary 配对（每组3个 scope、16个指标），见 [pipeline_paired_differences.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/pipeline_paired_differences.csv)。这些是探索性、未作多重比较校正的区间，不能解读为经独立测试集确认的显著性；CI 含0表示数据不足以明确方向，而不是两方法等价。全成功的 `[100,100]` bootstrap 区间只反映这8来源的观测，不能证明总体100%可靠。

## 3. 全部17配置：HPatches matching quality

来源：[hpatches_metrics.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/hpatches_metrics.csv)，`scope=overall,is_primary=True`，每行 N=580 pairs/116 sequences；precision 的不同分母见后续误差/有效性说明。检测与描述子维度/设备来自 raw 行，映射见 ranking CSV。

| 配置 | Precision | Recall | PMR | Matching score | Correct /pair | Putative /pair |
| --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 0.545 | 0.445 | 0.376 | 0.244 | 441.6 | 677.1 |
| FAST+BRIEF Ratio | 0.677 | 0.347 | 0.229 | 0.193 | 351.0 | 414.8 |
| FAST+BRISK CC | 0.403 | 0.302 | 0.359 | 0.171 | 325.1 | 673.6 |
| FAST+BRISK Ratio | 0.638 | 0.219 | 0.154 | 0.127 | 242.2 | 291.7 |
| FAST+FREAK CC | 0.411 | 0.300 | 0.350 | 0.170 | 310.4 | 635.6 |
| FAST+FREAK Ratio | 0.596 | 0.218 | 0.163 | 0.126 | 231.6 | 298.4 |
| KAZE CC | 0.560 | 0.480 | 0.399 | 0.254 | 383.8 | 604.6 |
| KAZE Ratio | 0.753 | 0.379 | 0.242 | 0.207 | 310.3 | 364.6 |
| ORB CC | 0.485 | 0.364 | 0.374 | 0.209 | 406.2 | 718.1 |
| ORB Ratio | 0.686 | 0.256 | 0.180 | 0.152 | 295.7 | 349.8 |
| SIFT CC | 0.507 | 0.552 | 0.408 | 0.235 | 395.9 | 690.4 |
| SIFT Ratio | 0.732 | 0.469 | 0.241 | 0.204 | 344.1 | 407.3 |
| RootSIFT+LightGlue | 0.827 | 0.856 | 0.442 | 0.378 | 586.7 | 681.8 |
| SuperPoint CC | 0.634 | 0.681 | 0.548 | 0.378 | 664.8 | 962.4 |
| SuperPoint Ratio | 0.801 | 0.512 | 0.340 | 0.293 | 521.8 | 605.7 |
| SuperPoint+LightGlue | 0.819 | 0.911 | 0.570 | 0.478 | 837.9 | 1002.2 |
| SuperPoint+SuperGlue | 0.828 | 0.933 | 0.580 | 0.488 | 853.5 | 1018.5 |

### illumination matching / repeatability

来源：`hpatches_metrics.csv scope=illumination`；每配置 N=285/57 sequences。PMR、putative 数量与所有有效分母也保留在同表。

| 配置 | Precision | Prec. N | Recall | Score | Correct /pair | Detector rep. | Feature rep. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 0.643 | 285 | 0.538 | 0.301 | 544.6 | 0.507 | 0.506 |
| FAST+BRIEF Ratio | 0.772 | 285 | 0.447 | 0.255 | 461.0 | 0.507 | 0.506 |
| FAST+BRISK CC | 0.481 | 285 | 0.372 | 0.214 | 409.1 | 0.507 | 0.507 |
| FAST+BRISK Ratio | 0.735 | 285 | 0.292 | 0.172 | 328.8 | 0.507 | 0.507 |
| FAST+FREAK CC | 0.467 | 285 | 0.345 | 0.201 | 369.2 | 0.507 | 0.507 |
| FAST+FREAK Ratio | 0.663 | 285 | 0.272 | 0.162 | 297.0 | 0.507 | 0.507 |
| KAZE CC | 0.566 | 285 | 0.495 | 0.271 | 356.3 | 0.470 | 0.470 |
| KAZE Ratio | 0.767 | 285 | 0.403 | 0.228 | 297.0 | 0.470 | 0.470 |
| ORB CC | 0.467 | 285 | 0.353 | 0.210 | 405.2 | 0.496 | 0.496 |
| ORB Ratio | 0.687 | 285 | 0.257 | 0.159 | 307.3 | 0.496 | 0.496 |
| SIFT CC | 0.477 | 285 | 0.504 | 0.221 | 341.2 | 0.369 | 0.369 |
| SIFT Ratio | 0.719 | 285 | 0.426 | 0.192 | 295.2 | 0.369 | 0.369 |
| RootSIFT+LightGlue | 0.825 | 285 | 0.845 | 0.370 | 615.8 | 0.420 | 0.420 |
| SuperPoint CC | 0.660 | 285 | 0.703 | 0.402 | 677.5 | 0.533 | 0.533 |
| SuperPoint Ratio | 0.831 | 285 | 0.529 | 0.311 | 530.4 | 0.533 | 0.533 |
| SuperPoint+LightGlue | 0.831 | 285 | 0.918 | 0.500 | 840.9 | 0.533 | 0.533 |
| SuperPoint+SuperGlue | 0.825 | 285 | 0.936 | 0.510 | 857.0 | 0.533 | 0.533 |

### viewpoint matching / repeatability

来源：`hpatches_metrics.csv scope=viewpoint`；每配置 N=295/59 sequences。PMR、putative 数量与所有有效分母也保留在同表。

| 配置 | Precision | Prec. N | Recall | Score | Correct /pair | Detector rep. | Feature rep. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 0.451 | 295 | 0.355 | 0.188 | 342.0 | 0.491 | 0.483 |
| FAST+BRIEF Ratio | 0.585 | 295 | 0.249 | 0.134 | 244.8 | 0.491 | 0.483 |
| FAST+BRISK CC | 0.327 | 295 | 0.235 | 0.130 | 244.1 | 0.491 | 0.488 |
| FAST+BRISK Ratio | 0.543 | 293 | 0.149 | 0.084 | 158.6 | 0.491 | 0.488 |
| FAST+FREAK CC | 0.358 | 295 | 0.256 | 0.139 | 253.5 | 0.491 | 0.484 |
| FAST+FREAK Ratio | 0.532 | 295 | 0.166 | 0.092 | 168.4 | 0.491 | 0.484 |
| KAZE CC | 0.555 | 295 | 0.466 | 0.237 | 410.3 | 0.458 | 0.458 |
| KAZE Ratio | 0.740 | 295 | 0.355 | 0.187 | 323.2 | 0.458 | 0.458 |
| ORB CC | 0.501 | 295 | 0.374 | 0.209 | 407.1 | 0.509 | 0.509 |
| ORB Ratio | 0.685 | 295 | 0.255 | 0.145 | 284.5 | 0.509 | 0.509 |
| SIFT CC | 0.536 | 295 | 0.597 | 0.248 | 448.7 | 0.377 | 0.377 |
| SIFT Ratio | 0.745 | 295 | 0.510 | 0.215 | 391.3 | 0.377 | 0.377 |
| RootSIFT+LightGlue | 0.829 | 295 | 0.867 | 0.387 | 558.7 | 0.425 | 0.425 |
| SuperPoint CC | 0.609 | 295 | 0.660 | 0.354 | 652.6 | 0.489 | 0.489 |
| SuperPoint Ratio | 0.772 | 294 | 0.497 | 0.276 | 513.4 | 0.489 | 0.489 |
| SuperPoint+LightGlue | 0.807 | 292 | 0.905 | 0.457 | 835.0 | 0.489 | 0.489 |
| SuperPoint+SuperGlue | 0.831 | 294 | 0.930 | 0.466 | 850.1 | 0.489 | 0.489 |

SuperPoint+SuperGlue overall Correct=853.5/pair、score=.4879，LightGlue=837.9/.4783，均高于其 BF baselines；但 RootSIFT+LightGlue 与 baseline SIFT 提取器参数不同，这些完整 pipeline 的差异不能归因于 matcher 单一因素。相同特征的 matcher 替换不会改善该特征的 repeatability；不同 detector 的 recall 分母亦不同，跨特征不能将高 recall 直接等同于更多可用场景内容。

## 4. Homography 准确率、失败与尾部

来源：`hpatches_metrics.csv`；overall N580，I285，V295。V 区间来自59 sequence clusters；accuracy 为百分比，failure I/V 是计数。success rate=1−failure/N，完整3px分类、inliers/ratio/residual在同CSV。

| 配置 | Overall ≤3 | Overall ≤5 | I ≤5 | V ≤5 [95%CI] | 失败overall | 失败 I/V |
| --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 59.31% | 71.21% | 90.18% | 52.88 [45.76, 60.00] | 0/580 | 0/0 |
| FAST+BRIEF Ratio | 57.24% | 70.86% | 93.33% | 49.15 [42.03, 55.93] | 5/580 | 0/5 |
| FAST+BRISK CC | 61.55% | 70.52% | 89.82% | 51.86 [44.41, 58.98] | 2/580 | 0/2 |
| FAST+BRISK Ratio | 62.24% | 72.07% | 94.74% | 50.17 [42.70, 57.29] | 5/580 | 0/5 |
| FAST+FREAK CC | 63.97% | 73.10% | 88.77% | 57.97 [50.51, 64.75] | 5/580 | 2/3 |
| FAST+FREAK Ratio | 59.48% | 73.28% | 93.33% | 53.90 [46.78, 60.68] | 2/580 | 0/2 |
| KAZE CC | 65.52% | 78.62% | 88.77% | 68.81 [62.37, 75.25] | 4/580 | 4/0 |
| KAZE Ratio | 61.38% | 74.48% | 86.32% | 63.05 [55.93, 69.84] | 2/580 | 2/0 |
| ORB CC | 57.76% | 69.14% | 82.11% | 56.61 [49.83, 63.73] | 1/580 | 1/0 |
| ORB Ratio | 54.31% | 68.79% | 82.46% | 55.59 [48.47, 63.06] | 3/580 | 1/2 |
| SIFT CC | 72.93% | 82.93% | 89.82% | 76.27 [70.17, 82.37] | 1/580 | 0/1 |
| SIFT Ratio | 71.72% | 80.69% | 93.33% | 68.47 [60.68, 75.59] | 0/580 | 0/0 |
| RootSIFT+LightGlue | 73.79% | 84.31% | 94.74% | 74.24 [67.12, 81.36] | 1/580 | 0/1 |
| SuperPoint CC | 70.34% | 82.24% | 96.14% | 68.81 [61.69, 75.59] | 0/580 | 0/0 |
| SuperPoint Ratio | 67.07% | 78.97% | 95.79% | 62.71 [55.59, 69.49] | 8/580 | 0/8 |
| SuperPoint+LightGlue | 75.17% | 87.24% | 97.89% | 76.95 [70.85, 82.71] | 3/580 | 0/3 |
| SuperPoint+SuperGlue | 76.72% | 87.76% | 97.54% | 78.31 [71.19, 84.75] | 4/580 | 0/4 |

![HPatches accuracy with sequence CI](D:/桌面/IACV/Assigment1/docs/part2_selection/hpatches_accuracy.png)

Illumination 的最佳观测5px准确率为 LightGlue 97.89%、SuperGlue97.54%；viewpoint 为 SuperGlue78.31%、LightGlue76.95%、SIFT CC76.27%。差异需看配对区间：LightGlue−SIFT CC 为 +0.68 [-4.75, 5.77] 个百分点，不能宣布两者明确分出高下；SuperGlue−LightGlue 为 +1.36 [-3.74, 6.10]，同样不能。SIFT CC 的viewpoint≤3px为62.03%，LightGlue61.02%，阈值改变会改变观测排序。

SIFT Ratio、FAST+BRIEF CC、SuperPoint BF CC 可做到 HP success=100%，却只有overall≤5px 80.69%、71.21%、82.24%；“返回 H”不是可用 panorama 的充分条件。

### 条件误差分布（px）

来源：`hpatches_metrics.csv scope=overall`；H error 只统计有限结果；top1% 是有效 error 中最大的 `ceil(.01*Nvalid)`（各配置6个），不是删除的观测。

| 配置 | Error N | Mean | Median | P95 | Max | Top1%误差和占比 |
| --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 580 | 137.99 | 2.08 | 480.60 | 18844.9 | 59.2% |
| FAST+BRIEF Ratio | 575 | 75.73 | 2.27 | 415.27 | 5150.9 | 39.6% |
| FAST+BRISK CC | 578 | 325.65 | 1.63 | 615.17 | 126374.7 | 75.2% |
| FAST+BRISK Ratio | 575 | 156.66 | 1.63 | 529.79 | 10836.2 | 52.7% |
| FAST+FREAK CC | 575 | 99.57 | 1.56 | 570.52 | 4329.9 | 28.3% |
| FAST+FREAK Ratio | 578 | 106.67 | 1.84 | 577.10 | 7920.9 | 41.8% |
| KAZE CC | 576 | 78.38 | 1.76 | 74.02 | 25589.8 | 74.7% |
| KAZE Ratio | 578 | 198.55 | 1.87 | 188.24 | 63266.8 | 81.0% |
| ORB CC | 579 | 526.48 | 2.32 | 659.73 | 240463.4 | 86.5% |
| ORB Ratio | 577 | 81.41 | 2.37 | 410.70 | 4346.9 | 37.1% |
| SIFT CC | 579 | 81.54 | 1.13 | 147.46 | 17693.4 | 65.9% |
| SIFT Ratio | 580 | 64.40 | 1.35 | 58.34 | 13995.9 | 63.2% |
| RootSIFT+LightGlue | 579 | 22.48 | 1.33 | 12.66 | 7366.8 | 84.7% |
| SuperPoint CC | 580 | 22.96 | 1.59 | 18.63 | 2418.7 | 60.8% |
| SuperPoint Ratio | 572 | 19.57 | 1.70 | 23.22 | 1916.9 | 55.4% |
| SuperPoint+LightGlue | 577 | 13.32 | 1.51 | 11.11 | 1106.1 | 55.2% |
| SuperPoint+SuperGlue | 576 | 4.32 | 1.49 | 9.88 | 431.1 | 40.0% |

ORB CC mean526.48px、median2.32px、max240,463.39px，最坏6个误差占总和86.50%；仅用于诊断的“去掉最大一个”均值111.37px，**不作为重排指标**。SIFT CC mean81.54px低于ORB CC，却高于SIFT Ratio64.40px；median1.13px及viewpoint5px 76.27%反而更好。SuperPoint Ratio mean19.57px低于CC22.96px，然而失败8 vs0、overall5px78.97% vs82.24%。这些反例说明只按成功样本 mean 选型会得出不同甚至误导结论；保留全部极端有限值并结合准确率/失败。

HP primary precision valid=9,853/9,860（7缺失）；H error valid=9,814/9,860（46失败）。Synthetic primary precision=5,432/5,440、recall=5,438/5,440、H error=5,414/5,440（26失败）；不得将缺失填0。配对误差比较使用双方共同有限结果，不能按各自有效均值之差冒充 paired delta。

### Viewpoint 的 RANSAC 与可靠对应诊断

N295/59 sequences；residual 是 **inliers 上的 forward reprojection**，失败NaN；inliers均值保留失败0。来源：`hpatches_metrics.csv scope=viewpoint`。

| 配置 | Inliers /pair | Inlier ratio | Residual px | Residual N | Correct<4 | Correct<50 |
| --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 341.5 | 0.437 | 1.080 | 295 | 8.14% | 22.37% |
| FAST+BRIEF Ratio | 245.1 | 0.589 | 0.970 | 290 | 13.22% | 34.58% |
| FAST+BRISK CC | 242.3 | 0.312 | 0.915 | 293 | 6.78% | 28.47% |
| FAST+BRISK Ratio | 159.6 | 0.552 | 0.781 | 290 | 14.24% | 41.69% |
| FAST+FREAK CC | 252.4 | 0.342 | 0.926 | 292 | 5.76% | 23.73% |
| FAST+FREAK Ratio | 168.8 | 0.524 | 0.813 | 293 | 8.81% | 36.27% |
| KAZE CC | 407.5 | 0.540 | 1.154 | 295 | 1.02% | 10.17% |
| KAZE Ratio | 321.3 | 0.742 | 1.050 | 295 | 3.73% | 17.97% |
| ORB CC | 409.2 | 0.494 | 1.235 | 295 | 1.69% | 11.19% |
| ORB Ratio | 286.1 | 0.695 | 1.132 | 293 | 5.76% | 23.73% |
| SIFT CC | 447.0 | 0.520 | 0.848 | 294 | 2.03% | 8.47% |
| SIFT Ratio | 389.7 | 0.741 | 0.817 | 295 | 2.71% | 14.58% |
| RootSIFT+LightGlue | 553.7 | 0.828 | 0.981 | 294 | 1.69% | 2.71% |
| SuperPoint CC | 650.1 | 0.594 | 1.253 | 295 | 2.03% | 7.46% |
| SuperPoint Ratio | 511.4 | 0.779 | 1.168 | 287 | 6.78% | 13.56% |
| SuperPoint+LightGlue | 826.0 | 0.810 | 1.277 | 292 | 4.07% | 4.07% |
| SuperPoint+SuperGlue | 842.0 | 0.825 | 1.291 | 291 | 1.69% | 2.71% |

SIFT CC residual .848px 低于 LightGlue1.277px，但它的角点误差并未在5px准确率上明确胜过LightGlue；inlier residual由本方法估计并筛选，不能单独跨方法证明全图更准。后续需测覆盖、独立对应、边缘错位和实际panorama。

## 5. Ratio 与 Cross-check：七种特征逐一推荐

以下全部为 **Cross-check−Ratio** 的同pair差，N295/59 viewpoint sequence clusters，表中 `[low,high]` 为95% descriptive CI。Accuracy用百分点；Precision原始0–1差；时间为ms。共同有效precision：FAST+BRISK N293、SuperPoint N294，其余295；correct/accuracy/time全部295。来源 [bf_paired_differences.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/bf_paired_differences.csv)。

| 特征 | V5px Δpp [CI] | Correct Δ [CI] | Precision Δ [CI] | Match ms Δ [CI] | V失败 R→CC | 推荐 |
| --- | --- | --- | --- | --- | --- | --- |
| SIFT | +7.80 [3.72, 12.54] | +57.44 [50.72, 63.93] | -0.21 [-0.23, -0.18] | +23.72 [21.91, 25.33] | 0→1 | 两者均比较；主用Cross-check |
| ORB | +1.02 [-3.39, 5.42] | +122.60 [110.40, 135.61] | -0.18 [-0.21, -0.16] | +9.88 [9.49, 10.16] | 2→0 | 两者均比较；主用Cross-check |
| KAZE | +5.76 [0.34, 10.85] | +87.13 [77.40, 96.99] | -0.19 [-0.21, -0.17] | +6.66 [5.97, 7.27] | 0→0 | Cross-check |
| FAST+BRIEF | +3.73 [0.00, 7.46] | +97.20 [84.36, 110.16] | -0.13 [-0.15, -0.12] | +8.79 [8.51, 9.03] | 5→0 | Cross-check（严格延迟可Ratio） |
| FAST+BRISK | +1.69 [-3.05, 7.12] | +85.46 [73.41, 97.42] | -0.21 [-0.24, -0.19] | +10.04 [9.84, 10.20] | 5→2 | 两者均比较 |
| FAST+FREAK | +4.07 [0.68, 7.80] | +85.12 [73.99, 96.12] | -0.17 [-0.19, -0.16] | +9.64 [9.37, 9.87] | 2→3 | 两者均比较；主用Cross-check |
| SuperPoint | +6.10 [1.36, 11.19] | +139.15 [126.12, 152.20] | -0.16 [-0.18, -0.14] | +35.17 [33.33, 36.69] | 8→0 | Cross-check（若使用BF） |

![BF paired accuracy](D:/桌面/IACV/Assigment1/docs/part2_selection/bf_paired_accuracy.png)

所有七方法CC都增加正确点、Recall和Matching score，且降低Precision、增加BF时间。viewpoint Recall差依次为 SIFT+.0871、ORB+.1192、KAZE+.1108、BRIEF+.1059、BRISK+.0862、FREAK+.0894、SuperPoint+.1633（共同有效N295；详见CSV）。高Precision的Ratio不必然产生更稳定H。

SIFT：V5px +7.80pp [3.72,12.54]，但 I5px −3.51pp [−6.68,−0.70]（I N285/57clusters），overall+2.24pp [−0.52,4.83]。故主用CC并保留Ratio消融，而非称CC全面胜出。

ORB：V5px +1.02pp [−3.39,5.42]不足以明确提高；V3px +6.10pp [2.03,10.51]与额外122.6正确点支持CC作为几何质量主设置。Ratio V阶段39.36ms而CC49.23ms，精度/延迟可检验，不宣称CC为最快。

KAZE：V5px +5.76pp [.34,10.85]，CC匹配额外6.66ms，相对V提取1429.01ms很小；overall失败却4 vs2，仍须保留失败报告。

FAST+BRIEF：V5px +3.73pp [0,7.46]边界证据，V3px +6.10pp [2.37,10.17]；V失败5→0。选择CC重在对应数量与避免估计失败，不能说已证明全场景5px更好。速度特别严格时Ratio27.73ms更低。

FAST+BRISK：I5px −4.91pp [−8.07,−2.11]，V +1.69pp [−3.05,7.12]，correct虽增加但H证据不一致；两策略都保留分析价值，不过该特征未进入主Part2。

FAST+FREAK：V5px +4.07pp [.68,7.80]、V3px +8.47pp [4.75,12.88]；I5px −4.56pp [−7.37,−2.11]，且overall失败CC5 vsRatio2。选择CC作为viewpoint优先的主设置，并保留illumination Ratio受控比较。

SuperPoint BF：V5px +6.10pp [1.36,11.19]、失败8→0、正确点+139.2；BF分支用CC。其CPU BF匹配时间增加35.17ms，而提取仍在CUDA；不得将它描述为完整CPU配置。

## 6. Synthetic：逐物理类型的鲁棒性

来源 [synthetic_level_metrics.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/synthetic_level_metrics.csv)（19配置含2controls×40settings=760行）与 [synthetic_endpoint_metrics.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/synthetic_endpoint_metrics.csv)。每个level N8，端点组N16/8 source clusters；8来源是i_ajuntament/i_autannes/i_bologna/i_books/v_abstract/v_adam/v_apprentices/v_artisans的第一帧，按事先冻结字典序规则选取，不是额外独立测试集。端点在看表现前按协议极值定义，不按结果挑最坏level。

rotation 使用±degrees；scale中心缩放因子，severity可用abs(log s)且.5/2对称；translation为±fraction×W/H；shear为独立dimensionless参数；perspective为上下角向内/外移动±s(W−1)；brightness为像素加法；contrast为127.5中心乘法；gamma为`255*(x/255)^gamma`指数，0.6/1.6并非互为倒数。各类型不共用strength轴，不求跨类型平均排名。

端点 geometry 5px准确率（全部pairs计入）：

| 配置 | 旋转±90° | 尺度.5/2 | 平移X±.25W | 平移Y±.25H | 剪切±.25 | 透视±.12 |
| --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| FAST+BRIEF Ratio | 0.0% | 12.5% | 100.0% | 100.0% | 100.0% | 93.8% |
| FAST+BRISK CC | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| FAST+BRISK Ratio | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| FAST+FREAK CC | 100.0% | 6.2% | 100.0% | 100.0% | 100.0% | 100.0% |
| FAST+FREAK Ratio | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| KAZE CC | 100.0% | 56.2% | 100.0% | 100.0% | 100.0% | 100.0% |
| KAZE Ratio | 100.0% | 56.2% | 100.0% | 93.8% | 93.8% | 93.8% |
| ORB CC | 100.0% | 31.2% | 100.0% | 93.8% | 93.8% | 100.0% |
| ORB Ratio | 100.0% | 31.2% | 100.0% | 93.8% | 100.0% | 100.0% |
| SIFT CC | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| SIFT Ratio | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| RootSIFT+LightGlue | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| SuperPoint CC | 0.0% | 75.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| SuperPoint Ratio | 0.0% | 62.5% | 100.0% | 93.8% | 100.0% | 100.0% |
| SuperPoint+LightGlue | 6.2% | 68.8% | 100.0% | 100.0% | 100.0% | 100.0% |
| SuperPoint+SuperGlue | 31.2% | 93.8% | 100.0% | 100.0% | 100.0% | 100.0% |

![Synthetic endpoint heatmap](D:/桌面/IACV/Assigment1/docs/part2_selection/synthetic_endpoint_accuracy.png)

**Rotation：** SIFT两BF、RootSIFT+LG、KAZE、ORB、FAST+BRISK/FREAK均16/16端点≤5px；BRIEF两策略0/16且Correct=0；SuperPoint BF两策略0/16，LG1/16，SG5/16。LG端点15/16的正确matches少于4，SG10/16；matcher无法在所有旋转下补救不足特征。SIFT CC rotation endpoint score=.8123，FAST+FREAK CC=.7913、ORB CC=.5090，见endpoint CSV，不能只按H命中率忽略可靠对应数量。

**Scale：** SIFT两BF与RootSIFT+LG16/16≤5px，SP+SG15/16、SP BF CC12/16、SP+LG11/16、KAZE9/16、ORB5/16、FREAK CC1/16、BRISK两策略0/16。不是所有learned替换都提高H：LG的scale recall .9438高于SP BF CC .5723，Correct244.9高于162.6，然而H≤5px11/16低于12/16；SG的15/16才体现该组更强几何表现。SIFT CC Correct184.3比SP+LG少，却16/16≤5px。

**Translation/shear/perspective：** X端点17配置均16/16；Y为KAZE Ratio、ORB两策略、SP Ratio各15/16，其余16/16。shear为KAZE Ratio和ORB CC15/16，其余16/16；CC在ORB shear端点并非单调改善。Perspective仅BRIEF Ratio/KAZE Ratio15/16，其他16/16，因而这套±.12透视几何准确率缺乏区分度；SG/LG score=.7376/.7316、SP BF CC=.7077、SIFT CC=.5071、RootSIFT LG=.6052。所有16/16不代表真实viewpoint 100%可靠。

**Severity不是必然单调：** level CSV保留每个有符号参数。SP+LG旋转−30/+30均8/8，−60/+60为4/8、3/8，−90/+90为0/8、1/8；SG±60均8/8，±90为3/8、2/8。FAST+FREAK CC score±90约.788/.794，高于±60约.552/.555，90°栅格/重采样特性、裁剪与点保留都会同时改变，不能宣称普遍“越转越好”。SP+LG scale(.5,.75,1.25,1.5,2)≤5px分别8/8、7/8、8/8、6/8、3/8；SG为8/8、8/8、8/8、6/8、7/8，同样非单调。

### Photometric endpoints

每格N16/8sources；brightness±60、contrast.6/1.4、gamma.6/1.6分别汇总，两端差异另见level CSV。

| 配置 | 亮度Score | 对比度Score | Gamma Score | 亮度5px | 对比度5px | Gamma5px |
| --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 0.857 | 0.812 | 0.773 | 100.0% | 100.0% | 100.0% |
| FAST+BRIEF Ratio | 0.849 | 0.806 | 0.770 | 100.0% | 100.0% | 100.0% |
| FAST+BRISK CC | 0.829 | 0.800 | 0.749 | 100.0% | 100.0% | 100.0% |
| FAST+BRISK Ratio | 0.812 | 0.792 | 0.738 | 100.0% | 100.0% | 100.0% |
| FAST+FREAK CC | 0.828 | 0.787 | 0.737 | 100.0% | 100.0% | 100.0% |
| FAST+FREAK Ratio | 0.813 | 0.774 | 0.722 | 100.0% | 100.0% | 100.0% |
| KAZE CC | 0.748 | 0.625 | 0.627 | 93.8% | 93.8% | 100.0% |
| KAZE Ratio | 0.735 | 0.617 | 0.612 | 93.8% | 93.8% | 100.0% |
| ORB CC | 0.818 | 0.756 | 0.723 | 100.0% | 100.0% | 100.0% |
| ORB Ratio | 0.795 | 0.746 | 0.702 | 100.0% | 100.0% | 100.0% |
| SIFT CC | 0.771 | 0.678 | 0.620 | 100.0% | 100.0% | 100.0% |
| SIFT Ratio | 0.766 | 0.677 | 0.615 | 100.0% | 100.0% | 100.0% |
| RootSIFT+LightGlue | 0.783 | 0.852 | 0.720 | 100.0% | 100.0% | 100.0% |
| SuperPoint CC | 0.806 | 0.833 | 0.884 | 100.0% | 100.0% | 100.0% |
| SuperPoint Ratio | 0.769 | 0.781 | 0.871 | 100.0% | 100.0% | 100.0% |
| SuperPoint+LightGlue | 0.825 | 0.842 | 0.889 | 100.0% | 100.0% | 100.0% |
| SuperPoint+SuperGlue | 0.828 | 0.845 | 0.891 | 100.0% | 100.0% | 100.0% |

KAZE在亮度/对比度端点15/16准确，其余配置16/16；gamma全部16/16。强gamma下SP+LG/SG score=.8892/.8907高于SIFT CC .6201；brightness端点BRIEF CC .8566甚至高于SP+SG .8280。learned方法并非所有photometric指标最好，且H=I组准确率已接近饱和，更多matches不能直接证明更好panorama。亮度−60与+60亦不对称，例如BRIEF Ratio score=.7379/.9597；应按符号看clip/saturation而非假定同等严重度。

![Per-type curves; identity is reference only](D:/桌面/IACV/Assigment1/docs/part2_selection/synthetic_matching_curves.png)

每level置信区间、source endpoint means与leave-one-source-out范围均已保存；identity只画参考叉号，未加入任何端点排名或重复追加原始观测。

### Mask、overlap、retained features 与源图不确定性

Synthetic fixed canvas 有裁剪和插值；边界反射不算有效内容。mask在cap2048后过滤且不补点；支持边界要求distance>max(48px,3×kp.size)，有限support近似不能消除所有CNN/尺度空间影响。下面为SP+LG的8 source level均值；overlap/support与保留数同存于level CSV，其他feature需看本身保留率。

| Type | Level | Overlap | Support overlap | Target valid | Ref retained | Target retained |
| --- | --- | --- | --- | --- | --- | --- |
| identity | 0 | 1.000 | 0.751 | 0.995 | 0.799 | 0.799 |
| rotation | 90 | 0.685 | 0.486 | 0.681 | 0.799 | 0.547 |
| scale | 0.5 | 0.998 | 0.539 | 0.247 | 0.799 | 0.152 |
| scale | 2 | 0.250 | 0.188 | 0.995 | 0.799 | 0.790 |
| perspective | 0.12 | 0.962 | 0.663 | 0.934 | 0.799 | 0.746 |
| translation_x | 0.25 | 0.750 | 0.540 | 0.745 | 0.799 | 0.552 |

scale .5 overlap约.9977却SP target只保留原候选约15.16%，由于内容缩小及support margin；scale2 overlap约.2500，即使target保留约79.02%也只看到源图局部。Matching score分母只限评价区，不能把高score写成全图覆盖率。角点H误差还会把局部估计外推到不可见角落，解释“很多正确点但角点准确率下降”的可能机制，**不是已证明的因果解释**。

SIFT CC旋转/尺度endpoint均16/16，八图LOO也全100%；FREAK CC scale1/16的CI[0,18.75]%，LOO[0,7.14]%；ORB CC scale5/16 CI[12.50,56.25]%，LOO[21.43,35.71]%；SP+LG scale11/16 CI[56.25,87.50]%，SP+SG15/16 CI[81.25,100]%。因此八图可以定位风险，不能估计复杂场景分布。Synthetic源图取自HPatches；这不是独立外部泛化验证。

## 7. Learned matcher-only controls 与完整pipeline

共享验证同时要求两图feature hash和extraction ID相同；SuperPoint四分支、RootSIFT三分支全部配对通过。来源 [learned_matcher_controls.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/learned_matcher_controls.csv)，以下viewpoint N295/59sequences，raw means（error/precision用自身有效分母时不能直接相减）。SP features提取CUDA，BF matching CPU，LG/SG matching CUDA；RootSIFT extraction CPU、LG matching CUDA。

| 同特征配置 | Correct | Recall | Score | H success | H≤5px | Match ms |
| --- | --- | --- | --- | --- | --- | --- |
| SuperPoint Ratio | 513.4 | 0.497 | 0.276 | 97.29% | 62.71% | 38.51 |
| SuperPoint CC | 652.6 | 0.660 | 0.354 | 100.00% | 68.81% | 73.68 |
| SuperPoint+LightGlue | 835.0 | 0.905 | 0.457 | 98.98% | 76.95% | 21.63 |
| SuperPoint+SuperGlue | 850.1 | 0.930 | 0.466 | 98.64% | 78.31% | 141.35 |
| RootSIFT control Ratio | 330.1 | 0.469 | 0.222 | 99.66% | 70.85% | 10.26 |
| RootSIFT control CC | 377.1 | 0.548 | 0.255 | 99.32% | 74.58% | 19.96 |
| RootSIFT+LightGlue | 558.7 | 0.867 | 0.387 | 99.66% | 74.24% | 24.58 |

同特征替换的 paired differences（后者−前者，95%CI）：

| 比较 | Correct Δ | Recall Δ | 5px Δpp | Success Δpp |
| --- | --- | --- | --- | --- |
| SuperPoint CC → SuperPoint+LightGlue | +182.46 [156.43, 206.93] | +0.24 [0.21, 0.28] | +8.14 [3.05, 13.22] | -1.02 [-3.05, 0.00] |
| SuperPoint+LightGlue → SuperPoint+SuperGlue | +15.08 [5.95, 24.55] | +0.02 [0.01, 0.04] | +1.36 [-3.74, 6.10] | -0.34 [-3.39, 2.71] |
| RootSIFT control CC → RootSIFT+LightGlue | +181.61 [164.31, 199.03] | +0.32 [0.29, 0.35] | -0.34 [-5.42, 4.75] | +0.34 [0.00, 1.02] |

SP CC→LG：V Correct+182.46 [156.43,206.93]、score+.1028 [.0879,.1166]、5px+8.14pp [3.05,13.22]，但返回H成功率从100%降到98.98%（3失败）；改善不是“全部指标提高”。SP Ratio→LG 5px+14.24pp [9.49,18.98]，success差+1.69pp [−1.69,5.76]不明确。

LG→SG：V Correct+15.08 [5.95,24.55]，5px差+1.36pp [−3.74,6.10]，matching增加119.72ms [114.19,124.33]（同CUDA matcher设备、共享提取，仍含各模型不同计时边界）。Synthetic ±90与scale(.5,2)的5px配对差各+25pp：旋转CI[6.09,50]、尺度[6.25,43.75]，N16/8sources；但旋转SG返回H成功率反而−12.5pp [−37.5,12.5]、Correct差+44.5 CI[−4.63,110.38]。旋转±60 LG7/16、SG16/16也是更有辨识度的证据，均来自已保存level rows。SG作为专项对照有理由，但没有证据称其普遍超过LG。

RootSIFT CC→LG：V Correct+181.61 [164.31,199.03]、recall+.3186 [.2910,.3453]、score+.1311 [.1160,.1465]，然而5px−.34pp [−5.42,4.75]。LG并未证明改善这一组几何准确率；matching CUDA24.58ms vs CPU BF19.96ms，也没有本地matching成本优势。illumination controls Ratio/LG均94.74%5px、CC91.23%；失败各0。

完整SIFT CC→RootSIFT+LG：V Correct+109.93 [85.92,136.67]、5px−2.03pp [−6.78,2.71]，阶段成本707.98→315.04ms。提取器threshold、octaves、normalization及matching设备一起改变，不能说这个速度/点数差“由LG导致”。

## 8. 运行成本与内存：本地部署取舍

HPatches overall N580/116clusters；表为每pair stage均值，Detect/Describe/Joint均是两图之和。Pair stage total=extraction pair+matching；不是完整stitching时间。来源 [hpatches_metrics.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/hpatches_metrics.csv)，实际唯一测量见 [unique_extraction_measurements.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/unique_extraction_measurements.csv)。

| 配置 | Detect ms | Describe ms | Joint ms | Match ms | Pair stages ms | Dim/bytes每条 | Pair desc MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAST+BRIEF CC | 9.59 | 6.35 | NaN | 17.43 | 33.37 | 32/32 | 0.113 |
| FAST+BRIEF Ratio | 9.59 | 6.35 | NaN | 9.00 | 24.94 | 32/32 | 0.113 |
| FAST+BRISK CC | 9.54 | 21.38 | NaN | 19.93 | 50.84 | 64/64 | 0.238 |
| FAST+BRISK Ratio | 9.54 | 21.38 | NaN | 10.17 | 41.09 | 64/64 | 0.238 |
| FAST+FREAK CC | 9.61 | 16.44 | NaN | 18.85 | 44.90 | 64/64 | 0.230 |
| FAST+FREAK Ratio | 9.61 | 16.44 | NaN | 9.63 | 35.68 | 64/64 | 0.230 |
| KAZE CC | 716.57 | 574.25 | NaN | 11.87 | 1302.69 | 64/256 | 0.783 |
| KAZE Ratio | 716.57 | 574.25 | NaN | 6.22 | 1297.04 | 64/256 | 0.783 |
| ORB CC | 18.32 | 13.51 | NaN | 25.14 | 56.98 | 32/32 | 0.121 |
| ORB Ratio | 18.32 | 13.51 | NaN | 12.88 | 44.71 | 32/32 | 0.121 |
| SIFT CC | 315.48 | 265.42 | NaN | 42.22 | 623.12 | 128/512 | 1.725 |
| SIFT Ratio | 315.48 | 265.42 | NaN | 21.56 | 602.46 | 128/512 | 1.725 |
| RootSIFT+LightGlue | NaN | NaN | 266.10 | 26.11 | 292.21 | 128/512 | 1.588 |
| SuperPoint CC | NaN | NaN | 67.27 | 62.84 | 130.10 | 256/1024 | 3.587 |
| SuperPoint Ratio | NaN | NaN | 67.27 | 32.87 | 100.14 | 256/1024 | 3.587 |
| SuperPoint+LightGlue | NaN | NaN | 67.27 | 22.29 | 89.56 | 256/1024 | 3.587 |
| SuperPoint+SuperGlue | NaN | NaN | 67.27 | 128.47 | 195.74 | 256/1024 | 3.587 |

Cap2048；baseline SIFT128 float32=512bytes/descriptor，KAZE64 float32=256，SP256 float32=1024，ORB/BRIEF32 uint8=32，BRISK/FREAK64 uint8=64。此表仅descriptor数组payload：SP pair均3.587MiB、SIFT1.725MiB、ORB.121MiB、FREAK.230MiB；不含模型、native tensors、图像、attention、warp canvas或峰值VRAM。

计时2warmup/5repetitions、seed0、OpenCV4threads、full resolution；CUDA synchronize在边界。排除I/O、模型初始化、主要transfer/适配、mask/GT、RANSAC、warp/blending与绘图。BF matching含BFMatcher创建及输出整理，learned测forward，转换在外，边界不相同。reference在sequence内缓存且features跨matcher共享，不能把同ID重复CSV行当独立计时重复；pair stage之和是该pair阶段预算，并不意味着reference每次重提取。

用户资源目标为“RTX3070 8GB”；正式model manifest实际记录 **NVIDIA GeForce RTX3070 Ti Laptop GPU、CUDA12.6、cuda:0**，不能改写成已在桌面RTX3070实测。正式试验支持该记录环境/cap/full-resolution下完成推理，但峰值GPU allocated/reserved/总VRAM、真实end-to-end耗时尚未测。8GB可行性须Part2实测；顺序配置/两图匹配、缓存提取、一模型活跃，记录OOM，不能据descriptor MiB保证显存。

不能用CPU BF与CUDA learned时间推出同硬件纯算法速度；这只是本地异构部署成本。SP BF circle在成本图中指CPU matcher，**其extractor仍CUDA**；全CPU Pareto只包括extractor/matcher都CPU。

## 9. 排名与 Pareto：不构造任意总分

[CONFIGURATION_RANKING.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/CONFIGURATION_RANKING.csv) 每个 primary组合一行，共17行；overall/I/V原始mean/median/std、valid counts、failure rates、accuracy CI、error尾部、stage时长与descriptor payload全部保留。单指标rank=1为该指标方向最优，tie用`min`，不把不同rank相加。指标方向：accuracy/correct越大越好，failure/time/descriptor bytes越小越好；mean H error仅描述，不作单独总排名。单位、范围与方向详见 [METRIC_DEFINITIONS.md](D:/桌面/IACV/Assigment1/docs/part2_selection/METRIC_DEFINITIONS.md) 和 provenance JSON。

1. **本地quality-cost二维front**：最大化V5px，最小化V pair-stage ms，使用点估计；front为 FAST+BRIEF CC, FAST+BRIEF Ratio, FAST+FREAK CC, FAST+FREAK Ratio, ORB Ratio, SuperPoint+LightGlue, SuperPoint+SuperGlue。
2. **全CPU同设备front**：同两目标，限定extractor/matcher均CPU；front为 FAST+BRIEF CC, FAST+BRIEF Ratio, FAST+FREAK CC, FAST+FREAK Ratio, ORB Ratio, SIFT CC, SIFT Ratio。
3. **扩展geometry/reliability front**：在二维目标上增加overall failure率（低）、V correct（高）、±90旋转/scale(.5,2)准确率（高）；front保留12/17。高维front较宽，不能当成唯一选择规则。每个被支配组合及支配者均保存，全部是当前点估计关系，未作统计支配声明。

![Viewpoint accuracy / local stage cost Pareto](D:/桌面/IACV/Assigment1/docs/part2_selection/pareto_viewpoint_cost.png)

ORB CC在二维点front上被FREAK CC支配（49.23ms/56.61% vs47.99ms/57.97%），却在扩展front保留：scale端点5/16 vs1/16、V Correct407.1 vs253.5、descriptor32 vs64bytes。二者V5px paired ORB−FREAK=-1.36 [-8.47, 6.10]pp，无法明确谁几何更好；Correct差+153.59 [125.27, 184.94]，则更明确。选择两个速度候选是保留局部成本、覆盖/尺度/内存取舍，而不是制造冠军。

SIFT CC被SP+LG二维点支配，却是全CPUfront并有rotation/scale16/16；因此保留classical基线。RootSIFT+LG二维被SP+LG支配，却有rotation16/16而SP+LG1/16，不能称其全面差；仅因配置预算与角色重复转为明确后备。

改变合理优先级的敏感性：纯V5px点估计会挑SG，但其相对LG CI含0；优先CPU且rotation/scale会挑SIFT；只追求最低阶段成本会挑BRIEF Ratio（24.94ms overall）却在旋转端点0/16；需要低descriptor payload与更多V correct支持ORB，优先overall CPU时长/FAST旋转对照支持FREAK。故没有唯一稳定总排序；最终保留覆盖这些可解释取舍的5配置，而不是调整权重去固定预期答案。

## 10. 最终5主配置与逐配置风险

| 主配置 | 角色 | V5px [CI] % | V失败 | V Correct | V阶段ms | 尺度5px |
| --- | --- | --- | --- | --- | --- | --- |
| SIFT CC | 可靠classical/全CPU几何基线 | 76.27 [70.17, 82.37] | 1/295 | 448.7 | 707.98 | 16/16 |
| ORB CC | 低descriptor内存/更多对应的CPU候选 | 56.61 [49.83, 63.73] | 0/295 | 407.1 | 49.23 | 5/16 |
| FAST+FREAK CC | CPU较低overall成本/FAST二值旋转对照 | 57.97 [50.51, 64.75] | 3/295 | 253.5 | 47.99 | 1/16 |
| SuperPoint+LightGlue | 主要learned效率/准确率候选 | 76.95 [70.85, 82.71] | 3/295 | 835.0 | 77.35 | 11/16 |
| SuperPoint+SuperGlue | 同SP features的learned鲁棒性对照 | 78.31 [71.19, 84.75] | 4/295 | 850.1 | 197.07 | 15/16 |

**SIFT+BF Cross-check**：OpenCV SIFT detector / raw SIFT128 float32 descriptor / L2 mutual NN。V5px76.27%、median corner1.83px、1/295失败；±90/scale各16/16。比KAZE CC的68.81%与1442.99ms阶段更有竞争力，本配置707.98ms；CPU成本最高的入选配置，光照5px89.82%低于Ratio93.33%，mean被极端错误影响。目标：明显旋转/尺度差异时可能更稳；viewpoint CC优势能否转化为对齐质量？

**ORB+BF Cross-check**：ORB detector / ORB256bit uint8 / Hamming mutual NN。V5px56.61%、0/295失败、Correct407.1、49.23ms、32bytes/条；它不是最快方案。选入因为更多可靠点、小payload、rotation16/16、scale5/16，比FAST二值候选具尺度余量；但scale仅31.25%且overall error max240,463px，不能视为强尺度可靠方案。与FREAK的V5px差CI含0。目标：较低payload与较多对应能否抵偿FREAK的时间差，在小尺度变化场景保持可用？

**FAST+FREAK+BF Cross-check**：FAST detector / FREAK512bit / Hamming mutual NN。overall44.90ms比ORB56.98ms低，V47.99ms/57.97%，相对FREAK Ratio5px+4.07pp CI[.68,7.80]；rotation16/16、Correct793.9优于BRIEF的0。比FAST+BRISK CC（V53.92ms/51.86%）更适合本地质量/成本角色；不过FREAK V failure3/295、scale1/16、64bytes/条，风险比其名义scaleNormalized参数更大，不能凭参数名预测实际抗尺度。目标：在曝光/轻尺度变化/旋转场景能否更低总成本完成拼接；大尺度是否失效？

**SuperPoint+LightGlue**：官方共享SuperPoint detector/256 float32 descriptor，LG matcher defaults。V76.95%/3失败/Correct835.0/77.35ms，I97.89%；相对相同SP CC V5px+8.14pp [3.05,13.22]。本地quality-cost front，阶段耗时有优势而非跨设备算法加速证明；旋转端点1/16、scale11/16，显存峰值未知。目标：viewpoint matches/accuracy收益能否在实际seam/独立误差中复现；大旋转是否退化？

**SuperPoint+SuperGlue**：完全相同SP features，官方SG outdoor、100 Sinkhorn、threshold .2。V78.31%/4失败/850.1correct/197.07ms；V几何对LG差CI含0。scale15/16 vs11/16、±60rotation16/16 vs7/16、±90rotation5/16 vs1/16，足以支持专项matcher对照，但并未支持通用升级；旋转仍有10/16少于4正确点，8GB显存边界待测。目标：SG的强尺度与±60旋转收益是否足以补偿延迟/显存，并改善实际全图对齐？

5个主比较组合只有4类features，LG/SG不能计为两个detectors。若资源只允许3个主组合，优先SIFT CC、ORB CC、SP+LG（3类features）；FREAK与SG列为扩展研究，不通过事后挑场景替换已报告的失败。SIFT/FREAK Ratio与ORB Ratio用于下面规定的小范围matcher消融，属于额外受控实验行而非新增主features；必须明确主配置表与消融表的区别。

## 11. 未入选组合及接近的替代方案

| 未入主配置 | 证据与保留价值 |
| --- | --- |
| FAST+BRIEF CC | overall33.37ms和二维front；V5px52.88%且0失败，但±90/scale各0/16，不能覆盖旋转尺度。FREAK并未在V5px统计上明确超过它，退出主表主要依据特定几何失败。 |
| FAST+BRIEF Ratio | 全17最低overall阶段24.94ms；V5px49.15%、5失败、±90正确点0/16、scale2/16；极低延迟/无旋转尺度的后备，不能推广为通用拼接。 |
| FAST+BRISK CC | V5px51.86%/53.92ms，尺度0/16；FREAK CC57.97%/47.99ms、尺度1/16（点估计取舍，非宣称全分布统计支配）。BRISK旋转Correct854.4确优于FREAK793.9，但两者16/16H命中，收益未转化为主几何优点。 |
| FAST+BRISK Ratio | V5px50.17%/43.89ms/5失败，端点scale0/16；illumination94.74%有优势但主角色已由FREAK/ORB覆盖。 |
| FAST+FREAK Ratio | V5px53.90%低于CC57.97%（paired CI方向支持CC）；illumination93.33%优于CC88.77%且更快，必须保留illumination消融。 |
| KAZE CC | classic中较强：V5px68.81%、0失败、旋转16/16，但1442.99ms/scale9/16，相比SIFT76.27%/707.98ms/16尺度，资源预算下未进入主表；不是按precision剔除。 |
| KAZE Ratio | V5px63.05%/1436.33ms，scale9/16；CC68.81%且额外匹配成本小；不填补独特主角色。 |
| ORB Ratio | 较低V阶段39.36ms，二维front；V5px55.59%与CC56.61%难区分，但CC正确点多122.6、3px改善6.10pp且V失败2→0；保留严格延迟消融。 |
| SIFT Ratio | 不作主viewpoint基线；V5px68.47%低于CC76.27%，仍须保留illumination Ratio消融（93.33% vs89.82%）；原数据0失败且尺度/旋转16/16，不能称它差。 |
| RootSIFT+LightGlue | 强后备：V74.24%、Correct558.7、315.04ms、旋转/尺度各16/16；V差对SIFT CC CI含0，不能说不如SIFT。没进入5主配置因已有SIFT抗尺度与SP learned控制，优先SG独特困难matcher对照；若SP learned因旋转不可用，应追加预先登记的RootSIFT LG完整管线及compatible BF controls，而非宣称LG必胜。 |
| SuperPoint CC | V68.81%/0失败/Correct652.6/129.40ms；LG准确率更好且本地阶段更低，但估计失败更少是其独特优点，不能全面说LG优；保留LG/SG受控BF分支，主表节约一席。 |
| SuperPoint Ratio | V62.71%/8失败/94.23ms，LG76.95%/3失败/77.35ms且更多正确点；扩展geometry front被支配；只有共享特征control价值。 |

Auxiliary RootSIFT BF Ratio/CC是matcher controls，不是原SIFT，不能凭其overall5px82.59/82.76%混入17排名。完整pipelines的metadata/device必须一起说明。

GRAF N2/1sequence，全部primary成功返回H；SIFT CC/Ratio mean1.61/1.09px，LG RootSIFT .77px、SP LG1.32px、SP SG .66px，而BRIEF两策略mean约114–115px，ORB CC3.68px、SP BF CC2.36px。N太小，只作课程几何例子，不决定选型，见 [graf_metrics.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/graf_metrics.csv)。

FAST supplementary threshold10/noNMS keypoints1均9293、repeatability .4658；threshold10/NMS均3161.4/.4119，each N12，并未直接评价正式cap2048的H。教学BRIEF Gaussian vs uniform各N12，matching score .07453 vs .06758、precision .52769 vs .50611（正式comparison `brief_summary.csv` 多层表头）；它们不是正式OpenCV BRIEF descriptor。两小集不能支持重调主配置参数，也不新增场景独立性。

## 12. Part 2 实验衔接（规格，不实现）

详细参数与验收见 [PART2_RECOMMENDED_CONFIGS.md](D:/桌面/IACV/Assigment1/docs/part2_selection/PART2_RECOMMENDED_CONFIGS.md)。建议固定一个包含足够重叠的两图集合和三图序列集合，预先记录平面/近似纯旋转、曝光差、旋转、尺度、viewpoint、低纹理及重复纹理场景；对所有配置使用相同图像、分辨率、cap、seed、RANSAC和baseline blend，并保留所有失败。数据选择不能参照哪个算法拼得好。

两图：载入color/gray，独立提取/合理matcher，全部raw matches→RANSAC，记录总matches、inliers、ratio、mean/median/P95 residual，显示keypoints/raw/inlier matches，估计目标→reference的H，四角warp边界求canvas，显式有效mask，baseline overlap arithmetic averaging。

三图：至少比较中心图reference直连`1→2,3→2`与左图reference的相邻链`3→2→1`；图像处理/edge集合相同，并保持H方向明确。可用`H3→1 = H2→1 H3→2`；若只估计一次无向边，用逆矩阵复用必须记录源向/目标向及数值条件。对可直接匹配的1/3另报告direct vschain误差，不把链上的估计当独立GT。Reference会改变投影失真和canvas，而链会积累误差；需测独立对应、cycle closure/独立检查点、seam错位，不能只展示画布大小。

RANSAC threshold sensitivity固定1/2/3/5px，baseline3px，maxIters5000、confidence .995、seed0；每张相同saved feature/match input，threshold独立变化。记录原分辨率与缩放映射，不在大/小图间混用px阈值。不因inliers上升判定更好；一起看独立transfer、错位/ghosting、失败。允许后续选更多seed作稳定性研究，但不要把seeds当新场景。

Canvas：透视warp所有图四角，floor min/ceil max与平移T；warp color与valid mask（mask nearest），真实黑色像素仍可有效；记录canvas dimensions/面积、有效覆盖、异常大canvas/地平线穿越/非有限投影的失败原因。只做一轮从原图warp到最终canvas，避免链式二次图像重采样。阈值/画布资源限制须预先公布，各配置一致，不静默裁剪来隐藏坏H。

Blending：先全配置相同overlap averaging；optional feather在同H/同canvas上作受控比较，不能靠blend掩盖几何错位。多带/曝光补偿若扩展需独立归因，本次不承诺实现。

评价：GT存在时报告corner/独立点transfer与全部pair的3/5px成功；无GT时不能把estimated inliers称为正确点，也不能伪造corner GT error，使用盲选手工独立对应、forward/backward或cycle consistency、overlap几何错位、coverage、canvas效率和seam差异（曝光影响需说明），展示全图与固定crop对比、失败例子。图像相似度不单独当几何GT。记录真实end-to-end时间、阶段含RANSAC/warp/blend、冷启动/稳态、CPU/GPU设备、峰值GPU allocated/reserved、descriptor payload；按sequence/scene聚合配对结果，重复threshold/reference/seed不能冒充独立场景。

保留SIFT与FREAK的Ratio/CC场景消融、ORB的延迟消融，SP的BF CC/LG/SG完全同features matcher controls；这些用预先固定的小范围scene子集并独立标记，不扩大5主配置表的定义。若后备RootSIFT LG被启用，则必须同时保留compatible BF控制、baseline rawSIFT另列。

可推翻预期：若SIFT在真实尺度图也失败、ORB更多matches却空间聚集、LG大旋转性能恢复或SG耗时/VRAM收益不成立，应更新结论；不能只摘录成功panorama。禁止以`cv2.Stitcher`替代自建pipeline。

## 13. 仍未解决的限制与交付边界

没有独立Part2 panorama结果、端到端预算、显存峰值、matched点空间覆盖或独立验收数据；8synthetic来源视觉多样性、model训练集与测试场景重叠、跨机器重复仍未确认。合成包含单因素/fixed canvas，不能替代真实3D视差、动态目标、滚动快门、曝光/几何联合变化。HPatches是指定sequence内参考帧向目标帧的pair集合，不能代表任意相邻panorama视角。既有CI表同样是探索性估计。

因此当前可以把5主配置和明确消融交给后续实现，但不能预先宣布“某个方法在实际panoramas最好”。本次只生成新分析目录中的报告、统计与图表，未开始Part2编程、未运行Part1/模型推理、未改写正式结果、未commit/push。
