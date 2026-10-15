# Part 2 配置与实验交接规格

日期2026-10-08；此文是未来实现规格，当前任务未实现/运行Part2。预选来源为`part1-17x40-v1`；全部论证见 [PART1_TO_PART2_SELECTION.md](D:/桌面/IACV/Assigment1/docs/part2_selection/PART1_TO_PART2_SELECTION.md)，参数遵守已审计Part1，实现时复用现有feature/matcher契约，新增独立Part2模块与输出目录。

## 主配置（5组合/4特征家族）

| ID | Detector / descriptor | Matcher | Part1 V5px/失败/阶段时间 | 待验证角色 |
| --- | --- | --- | --- | --- |
| sift/bf_crosscheck | OpenCV SIFT / raw SIFT128 float32 | BF L2 mutual NN | 76.27%,1/295,707.98ms | 全CPU几何基线；旋转/尺度各16/16 |
| orb/bf_crosscheck | ORB / ORB256bit uint8 | BF Hamming mutual NN | 56.61%,0/295,49.23ms | 32bytes/descriptor、更多V正确点、低资源 |
| fast_freak/bf_crosscheck | FAST / FREAK512bit uint8 | BF Hamming mutual NN | 57.97%,3/295,47.99ms | 较低overall CPU成本、旋转对照；尺度1/16风险 |
| superpoint_lightglue/lightglue | 官方SuperPoint / 256 float32 | 官方LightGlue SP defaults | 76.95%,3/295,77.35ms | 主要learned质量/成本候选；旋转1/16风险 |
| superpoint_superglue/superglue | 完全同一SuperPoint features | 官方SuperGlue outdoor | 78.31%,4/295,197.07ms | matcher鲁棒性对照；scale15/16 vsLG11/16 |

证据均来自 [hpatches_metrics.csv](D:/桌面/IACV/Assigment1/docs/part2_selection/hpatches_metrics.csv) `scope=viewpoint,N295/59sequences`；阶段时间是extraction pair+matching，排除RANSAC/I/O/warp等。Synthetic是每endpoint16pairs/8sources，不能作独立16场景。SG−LG V5px差+1.36pp CI[−3.74,6.10]，尚不能称SG普遍更好。ORB−FREAK V5px差−1.36pp CI[−8.47,6.10]，二者同样难分；ORB正确matches多153.6/pair且scale5/16 vs1/16，FREAKoverall44.90ms vsORB56.98ms。主配置预算3个时选SIFT CC、ORB CC、SP+LG；SG/FREAK为扩展。

## 固定参数

- 所有features response top cap=2048；不进行结果驱动的二次threshold/top-k调参。完整原分辨率，保存W/H；后续若降低分辨率作为独立资源实验，各配置同规则、坐标/H/阈值正确映射。
- SIFT：contrastThreshold=.04、edgeThreshold=10、sigma=1.6、nOctaveLayers=3、原始128float32描述子（不自动RootSIFT）。detector/descriptor分别计时。
- ORB：nfeatures2048、scaleFactor1.2、nlevels8、WTA_K2、edgeThreshold31、patchSize31、fastThreshold20、HARRIS_SCORE；norm Hamming。
- FAST：threshold10、nonmaxSuppression=True、TYPE_9_16，response cap2048；FREAK orientationNormalized=True、scaleNormalized=True、patternScale22、nOctaves4（在FAST保留点compute；descriptor删点后对齐）。dim64 uint8、Hamming。参数名称不保证实测scale鲁棒性。
- Cross-check：真正双向mutual nearest neighbour、一对一；不叠加ratio。Ratio消融：kNN k=2、严格best<.8×second、按distance贪心一对一。ratio_threshold只属于BF Ratio，不应用到LG/SG。
- SuperPoint：固定LightGlue项目commit `eb42fee2d71449efb0aa5c10549752b5d75384d8`；官方SuperPoint checkpoint SHA256 `52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e`；detection_threshold .0005、nms_radius4、remove_borders4、cap2048、resize=None，keypoints像素坐标、scores/image_size保存，256float32。
- LightGlue：同pinned commit，features='superpoint'、input_dim256、n_layers9、num_heads4、flash=True、depth_confidence=.95、width_confidence=.99、filter_threshold=.1、mp=False（保持已安装默认），固定已有checkpoint/manifest。不要新增BF后过滤。
- SuperGlue：官方commit `ddcf11f42e7e0732a0c4607648f9448ea8d73590`，weights='outdoor'、sinkhorn_iterations100、match_threshold.2；完全同SP keypoints/descriptors/scores/image_size（包括内容hash）。adapter将BND描述子转BDN，像素坐标留给官方内部归一化；输出互相一致、一对一，无重新提取。固定本地manifest/checkpoint。
- 默认RANSAC：cv2.findHomography(...,cv2.RANSAC)、threshold3px、seed0、maxIters5000、confidence .995；输入全部raw matches，GT仅用于评价。不足4非共线对应/无H/退化/非有限/异常canvas必须保留失败行和原因。失败H error/residual=NaN；返回H成功与正确对齐分列。
- baseline comparison的feature/matcher/hardware固定。Synthetic support-mask是Part1合成有效区域协议，不在普通真实图像上引入GT共可见mask或固定裁剪margin作为作弊筛选。

若后备RootSIFT+LG启用：兼容SIFT detection_threshold=.0066667、num_octaves4、edge_threshold10、nms_radius0、rootsift=True、cap2048、resize=None；128float32与scales/oris/image_size；LG features='sift'启用scale/orientation；同时提供完全同features的compatible BF Ratio/CC。不得与rawSIFT之间的差异归因于matcher。

## 必须保留的受控比较与研究问题

1. 全5主配置相同图像、RANSAC3px、reference、baseline averaging；至少3实质不同features。固定scene manifest，记录平面/旋转/尺度/曝光/viewpoint条件；失败保留，不能按算法成功挑图。
2. SIFT Ratio/CC与FREAK Ratio/CC在同features的小范围曝光/viewpoint场景消融：Part1 SIFT V CC+7.80pp [3.72,12.54]而I−3.51pp [−6.68,−.70]；FREAK V+4.07pp [.68,7.80]而I−4.56pp [−7.37,−2.11]。ORB Ratio/CC核验额外正确点/3px质量是否抵偿9.88ms V成本。消融表独立标记，不计新增features。
3. SP BF Cross-check/LG/SG共享同一次提取和hash，严格matcher-only。Part1 SP CC→LG V5px+8.14pp [3.05,13.22]但失败0→3；SG→LG差异不能由多matches预判。若需要Ratio，作为同特征附加控制单列。
4. 两图与三图；三图至少中心reference直连和左reference邻接链。保存H方向与矩阵，组合H3→1=H2→1 H3→2，只从原图warp一次。比较独立对应/cycle与全图失真；不能将共享edge/seed/threshold当新独立scene。
5. RANSAC阈值1/2/3/5px独立变化，其他参数固定；matches/提取缓存相同，报告inliers、ratio、残差、独立误差及最终panorama。不能按inliers多就判优。
6. Baseline overlap averaging用于全部配置；optional feather必须同H/同canvas配对。曝光补偿/多带不是baseline的一部分，若做必须单列因素。

## 自建pipeline范围与输出

以可复用Python函数组织colour/gray loading、extract/match、RANSAC、canvas、perspective warp、valid-mask compositing、metrics和visualization；后续增加独立CLI及README命令。允许底层findHomography/warpPerspective，**禁止以cv2.Stitcher替代**。

Canvas从所有warp后的四角求floor/ceil边界与平移T，映射T×H；colour线性warp、binary valid mask nearest warp，真实黑像素可有效。overlap按有效mask的计数平均；非overlap直接有效像素。异常projective horizon、极大canvas、无overlap/OOM等记录failure，不静默裁剪。资源上限必须在实验前统一设置并写入metadata。输出uint8前保留floating合成值再clip/rint。

每运行保存config/scene/pair/reference/threshold/seed、输入hash/尺寸/feature cap、模型/代码/硬件身份、raw matches数、inliers/ratio、inlier forward residual mean/median/P95、成功/失败及原因、H/canvas/覆盖、descriptor payload。GT存在才报告n_correct/precision及GT H error/accuracy；无GT使用独立手工对应/闭环一致性、不能以inliers冒充GT correct。

保存keypoints、raw/inlier matches、所有主方法panorama、同位置seam/crop和失败例子。量化warp对齐、有效覆盖、overlap、投影失真/canvas效率及seam差异；说明曝光对像素差异的影响。threshold/reference/blend表配对，同sequence/scene cluster聚合，展示有效分母和CI；不要只输出点数表或漂亮个例。

## 8GB与计时验收

记录实际设备；旧实验manifest是RTX3070 Ti Laptop GPU/CUDA12.6，不假装已在用户所称桌面RTX3070上测得同速度。顺序执行learned配置、单matcher活跃、共享/缓存features；报告torch peak allocated/reserved、实际VRAM/OOM，不由3.587MiB SP描述子保证完整8GB推理。默认full resolution；如OOM，失败留行，另起所有配置一致resize/cap资源实验，不静默降级单算法。

阶段计时含同步、模型初始化/transfer/RANSAC/warp/blend分别记，报告冷启动与稳态end-to-end；可继承warmup2/reps5，但重复只描述测量噪声。CPU/GPU分列，比较本地部署budget，不宣称同硬件算法speedup。

## 验收要求与可推翻预期

- 至少3特征类型、有learned且资源失败可追溯；两图和三图、两种reference、四RANSAC阈值、baseline平均blend均有可复现结果。
- 同features matcher controls的hash/ID对齐；raw matches→RANSAC无GT泄漏；Homography方向、投影/平移canvas与valid mask用小型已知几何验证；失败/NaN/真实黑像素不误处理。
- all-pair成功率/GT准确率（如可得）和条件residual都有分母；独立对齐质量及盲选crop支持几何判断，不能只按inlier数/训练论文印象作结论。
- SIFT可能在rotation/scale更稳，ORB/FREAK存在低资源取舍，SG有困难尺度收益但成本更高；都只是待检验假设。实际panorama若反驳，报告反例并更新解释。
- 新Part2结果用全新输出目录，不覆盖Part1 results/data/GT/models；核心实验修改须另行记录版本。当前本交付不授权自动commit/push，也没有执行Part2。
