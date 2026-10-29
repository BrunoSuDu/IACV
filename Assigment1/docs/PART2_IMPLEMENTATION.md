# Part 2 实现、实验与复现

Part 2 使用现有 GRAF 与 Keble 图像完成两图、三图彩色 panorama。根据 Part 1 预选固定五个主配置，另设四个辅助 matcher 对照。新增代码与输出独立于 Part 1；不改写原有数据、GT、模型、Part 1 代码或结果。

## 1. 入口与默认实验

在项目根目录 `D:\桌面\IACV\Assigment1` 使用现有虚拟环境运行。首次正式输出为 `results/part2-v1`；已存在的非空输出会拒绝覆盖，复现实验应指定全新目录。

```powershell
.\.venv\Scripts\python.exe -X utf8 -B run_part2.py --output results/part2-reproduction-v1
```

默认顺序运行全部配置并生成 comparison 汇总表与 PNG/CSV 图表。CUDA 用于 learned 模型；经典方法在 CPU 上运行。没有 CUDA 时需显式传 `--device cpu`，其计时不能与本次 GPU 测量等同。

只运行实验或只从完整结果生成报告：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B run_part2.py --only experiments --output results/part2-new-v1
.\.venv\Scripts\python.exe -X utf8 -B run_part2.py --only report --output results/part2-new-v1
```

`--only report` 要求实验已有 `complete.json`，且尚无 `comparison` 目录；它验证 CSV、输入身份及输出图片，不重新推理。已有 comparison 时，使用 `tools/plot_part2_results.py --results-root results/part2-v1` 单独补画图。每次使用新的 `--output` 可保留不同版本图表。

## 2. 数据与库存

默认 manifest 为 `configs/part2_scenes.json`，在观察 Part 2 结果前确定：

| Scene | 输入顺序 | 估计边（源→目标） | 参考图下标 | GT |
| --- | --- | --- | --- | --- |
| graf_1_to_2 | img1, img2 | 0→1 | 1 | H1to2p |
| graf_1_to_4 | img1, img4 | 0→1 | 1 | H1to4p |
| keble_ab | a, b | 0→1 | 1 | 无 |
| keble_cb | c, b | 0→1 | 1 | 无 |
| keble_abc | a, b, c | 0→1, 2→1 | 1、0 | 无 |

Keble 三图另外估计未用于主图解的 2→0 边，检查主图组合的 c→a 是否与额外对应一致。该诊断受 matcher 和其内点选择影响，**不是 GT，也不是独立人工标注**。

五个主配置：SIFT+BF Cross-check、ORB+BF Cross-check、FAST+FREAK+BF Cross-check、SuperPoint+LightGlue、SuperPoint+SuperGlue。辅助配置：SIFT/ORB/FAST+FREAK 的 BF Ratio，以及 SuperPoint+BF Cross-check。选择依据保留在 `docs/part2_selection/PART2_RECOMMENDED_CONFIGS.md`，其中的“待实现”描述是实现前的历史交接状态。

默认每个配置有四个 RANSAC 阈值、六个 scene/reference 组合、两种融合：

- 主配置：5 × 4 × 6 × 2 = **240** 条 panorama 记录。
- 辅助配置：4 × 4 × 6 × 2 = **192** 条。
- 合计 **432** 条，失败同样进入库存。

这些是受控参数组合，不能当作 432 个独立场景。真实输入共六张图，来自一个 GRAF 序列与一个 Keble 场景。

## 3. 固定参数与共享特征

- 原始分辨率；response top cap 2048；seed 0；OpenCV CPU 线程 4。
- 复用 Part 1 的 detector/descriptor/matcher 参数和已固定版本的本地模型。SIFT 为原始 SIFT 描述子，ORB/FREAK 使用 Hamming；不额外叠加 Ratio 过滤到 CC 或 learned matcher 上。
- 每个特征家族、每张唯一图像保存一次正式提取结果。SIFT/ORB/FREAK 的 Ratio 与 CC 共用相同 features。LG、SG、SP+BF 共用完全相同的 SuperPoint keypoints/descriptors/scores/image_size，并校验内容 SHA-256 与 extraction ID。
- Ratio 严格阈值 0.8；RANSAC 阈值 1、2、3、5px，maxIters 5000、confidence 0.995；3px 为预先确定的比较基线。
- 计时默认 warmup 2、repetitions 5；重复描述测量波动，不扩充场景样本量。
- 画布在分配前统一限制 40,000,000 pixels、任意一边 12,000px。投影穿越无穷远线、退化 H、超大画布、缺少有效重叠等保留失败原因，不静默裁剪。
- learned 配置顺序运行，共享 SuperPoint extractor，但每阶段只保留一个 learned matcher。报告实际 PyTorch allocated/reserved 峰值，不将显存池预留量等同于张量占用。

用于阶段计时和参数扫描的 features/matches/H 可以缓存；完整请求时间单独用无此类缓存的执行路径测量。

## 4. 自建 stitching 流程

`src/stitching.py` 实现矩阵检查、参考图组合、画布、warp、有效 mask、平均/feather 融合。使用底层 `findHomography`、`warpPerspective`，不调用 `cv2.Stitcher`。

1. 原图读取彩色与灰度，灰度用于特征，彩色用于输出。
2. 完整 raw matches 输入 RANSAC；GT、人工点和额外诊断边不参与主图解。
3. 所有图像的 H 映射到参考坐标。中央参考和第一图参考使用**同一批边 H**，仅求逆/组合；每张原图直接 warp 一次，避免图像逐级重采样。
4. 投影四角确定 floor/ceil 边界和平移 T，保留完整有效内容。先检查 horizon、凸性与资源上限，再分配画布。
5. 颜色线性插值，独立有效 mask 最近邻变换，并排除没有完整插值支持的边缘。真实黑色像素仍可以有效。
6. average 对每个像素的有效贡献求平均；feather 根据有效 mask 到边界的距离加权。二者固定同一 H、画布和 masks。
7. 保存 panorama、union valid mask、原始 H 与最终 transforms。默认局部图来自原始中央输入的固定中心三分之一区域；通过保存的矩阵把 panorama 映射回该区域，所有配置展示同一物理位置。

参考图改变会改变画布、投影形状、重采样和接缝，但不代表获得了新的独立几何估计。额外 c→a 残差始终在固定 a 坐标计算，因此只切换参考时应保持一致。

## 5. 指标的适用范围

GRAF 具备 GT，保存 PMR、precision、recall、matching score、正确对应数、feature/detector repeatability，以及四角 GT transfer error 和 3/5px accuracy。匹配正确性阈值固定 3px，独立于所扫描的 RANSAC 阈值；RANSAC 使用原始 matches，不使用 GT 筛选。

Keble 没有 GT，因此不填写 GT precision/recall/score/H error。保存 raw matches、内点数/比例、内点残差、独立边残差、有效覆盖、画布效率、融合前 overlap RGB MAE 和融合边界跳变。内点不是 GT 正确对应；RGB 差异同时受曝光与几何影响。

`blend_boundary_rgb_jump` 测有效相邻像素在贡献图像集合变化处的平均颜色跳变，排除外部无效区域。它只适合固定 H/mask 的 average/feather 配对；天然图像边缘也会影响数值，下降不证明几何精度提高。

`homography_success` 与 `panorama_success` 分开保存。返回有限 H 不保证对齐正确；成功渲染不保证每条接缝都理想。失败误差保持 NaN，不填 0；无 GT 的未定义字段也保持 NaN。

只有一个 GRAF 序列与一个 Keble 场景，不计算总体显著性或总体置信区间。结论需同时看独立评价、失败分母与实际图像，不按内点数或任意加权总分排名。

## 6. 时间与资源口径

| 字段 | 含义 |
| --- | --- |
| first_request_ms | matcher 初始化后的第一次完整无特征缓存请求；extractor、进程或 OS 可能已 warm |
| warm_e2e_ms / std | fresh I/O→提取→匹配→RANSAC→画布→warp→平均融合的真实 wall-clock 均值/标准差；模型已初始化 |
| matcher_setup_ms / shared_extractor_setup_ms | 单独记录初始化成本，不能把共享 extractor 初始化重复加到每个 scene |
| estimated_uncached_stages_ms | 分阶段测量之和，**不是实测 end-to-end** |
| cached_request_wall_ms | 缓存 features/matches/H 后的 composition+canvas+warp+blend 成本 |

真实完整请求排除 GT、额外诊断、PNG/CSV 写盘。默认对五个主配置 × 五个 scene 的 3px、默认参考、平均融合各测一组，共 25 组；其他阈值/融合提供阶段计时，不冒充全部进行了完整请求测量。GPU 操作同步，CPU 与 GPU 设备如实标注。没有做进程或硬件冷启动实验。

模型版本、输入 SHA-256、代码身份、命令参数、Python/OpenCV/PyTorch/CUDA/GPU 信息写入 metadata；模型身份副本写入本次输出目录，不改写原有 model manifests。

## 7. 输出与分析

`results/part2-v1` 的核心文件：

| 文件/目录 | 内容 |
| --- | --- |
| metadata.json、complete.json | 协议、身份、硬件、参数、完成库存 |
| part2_features.csv、features/*.npz | 唯一提取记录与正式特征 |
| part2_edges.csv、edges/*.npz | 去重的边估计、matches/inliers/H/可得 GT |
| part2_runs.csv | 全部 panorama 组合与失败、画布、质量及阶段成本 |
| part2_latency.csv | 25 组主配置完整请求时间（默认协议） |
| shared_feature_validation.csv | matcher 对照共享特征校验 |
| keypoints/、matches/ | 关键点、raw/inlier/GT correct/incorrect 匹配图 |
| panoramas/ | 每配置/scene/reference/threshold 的 PNG、mask 与固定位置 crop |
| comparison/ | 汇总 CSV、融合配对、validation 与正式结论说明 |
| visualizations/ | 普通 Python 画图程序输出的 figures/PNG 和 tables/CSV |

`tools/plot_part2_results.py` 生成库存表、GT 几何、阈值曲线、所有主配置 panorama、同位置局部图、两种参考、独立边诊断、失败、融合、实际时间、显存和共享特征对照。报告会验证库存、GT 空值语义、特征身份和成功 PNG，不只检查文件存在。

正式运行后的结论说明见 `results/part2-v1/comparison/PART2_RESULTS.md`；其中保留额外 c→a 边在重复建筑纹理上的冲突反例。该只读后续分析由 `tools/analyze_part2_case_study.py` 生成 `unused_edge_diagnostics.csv`、匹配对比图及 provenance，不修改原 CSV。它使用同一主图解做一致性检查，未将其当作独立 GT。首次完成本次正式输出后，可运行一次：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tools/analyze_part2_case_study.py
```

此脚本针对本次 `results/part2-v1`，已有分析文件时拒绝覆盖。

## 8. 可选手机照片与额外数据

按左、中、右顺序提供有重叠的三张独立照片；手机的 panorama 模式输出不能代替待拼接的三张输入。照片不是本次主实验完成的前置条件。

```powershell
.\.venv\Scripts\python.exe -X utf8 -B run_part2.py --images "D:\photos\left.jpg" "D:\photos\centre.jpg" "D:\photos\right.jpg" --scene-id phone_triplet --output results/part2-phone-v1
```

默认仍运行同一组配置、阈值、两种参考和两种融合。需要统一缩小大图时，显式加 `--resize-long-edge 1600`；原图尺寸、缩放后尺寸、像素中心坐标映射都会记录。阈值单位是处理后图像 pixels，这应作为独立资源设置报告。手机输入默认没有 GT，不生成虚假的正确率。

HPatches 或其他已有图像可通过新 manifest 添加 scene，并传 `--manifest configs/my_part2_scenes.json`。manifest 使用相同 `protocol` 与 `scenes` 结构；路径相对项目根目录，图像下标从 0 开始。不要修改已运行实验所用的默认 manifest。

可选的独立人工对应通过 scene 的 `evaluation_points` 指向 JSON 接入，例如：

```json
[
  {
    "source": 0,
    "target": 1,
    "points_source": [[120.0, 180.0], [320.0, 220.0]],
    "points_target": [[80.0, 182.0], [279.0, 223.0]],
    "provenance": "independently annotated in the original input images"
  }
]
```

以上仅是格式示例，不能作为真实评价点使用。坐标必须来自原始输入的独立标注；评价时自动按记录的缩放映射，点不会用于 H 拟合。没有标注时 `manual_error_px=NaN`。

## 9. 验证

几何与协议测试覆盖已知平移、矩阵方向/组合、画布边界、投影异常、真实黑像素、平均/feather、无效外边界、共享特征配置、输出保护和缩放像素中心约定：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests -p "test_part2*.py" -v
```

图表导出测试使用 mock figure，不运行正式实验或生成报告图片。已有实验的 metadata、完成记录和模型 provenance 保留在对应结果目录。
