# Assignment 1 答辩：代码、理论对照与 homography 精度

根据已经答辩过的同学反馈，老师关心四件事：

1. **代码具体怎么做**：会指着某个函数问"这里在干什么"。
2. **结果和理论是否一致**。
3. **怎么估计 homography 的精度**。
4. **Part 2 结果讨论**：会问很细的"X 和 Y 有什么区别"。

这份笔记专门补这四块。所有数字沿用 [答辩讲义](Assignment1_答辩讲义.md) 和 [答辩准备](答辩准备.md) 里已经核对过的报告数字，这里不重复列总表。代码链接都指向**提交版** `Du_Pombo_Assign#1/Code`。

每个问题先用一句**英文**回答，再用中文补充代码细节和理由。现场先说英文那句，老师追问时再展开。

---

## 1. 跟着一对图把代码走一遍

答辩时最稳的讲法是"一对图从进来到出结果，经过哪些函数"。下面每一步都写了：**代码做了什么 → 为什么这样做 → 为什么没用别的做法**。

### 1.1 配置：17 个组合从哪里来

[features.py:17](Du_Pombo_Assign%231/Code/src/features.py#L17) 的 `CONFIGS` 定义每种方法的 detector、descriptor、距离（`NORM_L2` 或 `NORM_HAMMING`）和 matcher。

- 6 个经典方法加上 `superpoint`（SP 特征 + BF）共 7 个特征家族，每个跑 Ratio 和 CC 两种筛选，得到 14 个组合。
- 另外 3 个是学习型 matcher：`superpoint_lightglue`、`superpoint_superglue`、`sift_lightglue`。共 17 个。
- `sift_lightglue` 的 detector 写的是 `sift_compatible`，descriptor 是 `rootsift`（[features.py:28](Du_Pombo_Assign%231/Code/src/features.py#L28)），它和普通 `sift` 是两套不同的提取。
- `CONTROL_CONFIG`（[features.py:40](Du_Pombo_Assign%231/Code/src/features.py#L40)）是 RootSIFT + BF 的对照组，不算进 17 个。

> **Why is SIFT+LightGlue a different detector from plain SIFT?** LightGlue's SIFT weights were trained on RootSIFT from its own OpenCV wrapper. So we extract with that wrapper, and we added a RootSIFT+BF control on the *same* features to isolate the matcher.

### 1.2 检测和描述（经典方法）

[classical_pipeline.py:12](Du_Pombo_Assign%231/Code/src/classical_pipeline.py#L12) `extract_classical_features`：

1. 先 `detector.detect`，再按 `response` 从高到低排序，只保留前 **2048** 个（[第 22 行](Du_Pombo_Assign%231/Code/src/classical_pipeline.py#L22)）。
2. ORB 例外：ORB 默认只出 500 个点，所以创建时直接给 `nfeatures=2048`（[第 14 行](Du_Pombo_Assign%231/Code/src/classical_pipeline.py#L14)）。
3. 再 `descriptor.compute`。compute **可能删掉一些点**，比如离图像边缘太近、取不到完整 patch 的点。所以 `ImageFeatures` 里同时保存 `detected_keypoints` 和 `keypoints`（[features.py:54](Du_Pombo_Assign%231/Code/src/features.py#L54)）。前者用来算 *detector repeatability*，后者用来算匹配指标。
4. 计时用 [timing.py:7](Du_Pombo_Assign%231/Code/src/timing.py#L7) `measure`：先跑 2 次预热，再跑 5 次取平均和标准差。GPU 上每次计时前后都 `synchronize`，否则只量到"把任务交给 GPU"的时间。

**为什么每张图上限 2048？** 公平的资源预算。不同方法点数差很多（FAST 阈值 10 有 3000 多个，SIFT 700 多个），不设上限的话，点多的方法 matcher 更慢，偶然匹配也更多。2048 也是 LightGlue 示例里常用的 keypoint 上限。题目也写了"点多不代表好"。

**为什么按 response 取 top-k，而不是随机取？** response 越大，角点或极值越强、越可能重复出现。这也是 OpenCV 自带 `nfeatures` 参数的做法。

**FAST 用的是默认参数**：阈值 10，开 NMS，9/16 圆。FAST 点在 OpenCV 里的 `size` 固定为 7，没有方向（`angle=-1`）。这一点在 §3 解释旋转和尺度结果时很关键。

**OpenCV BRIEF 默认 32 字节，`use_orientation=False`**，所以不具备旋转不变性。

### 1.3 自己写的 BRIEF

[brief.py](Du_Pombo_Assign%231/Code/src/brief.py) 只有 44 行，老师很可能让你讲：

- `make_brief_pattern`（[第 10 行](Du_Pombo_Assign%231/Code/src/brief.py#L10)）生成 256 对采样坐标，形状是 `(256, 2, 2)`，即 256 对点，每对两个点，每个点一个 (x, y)。
  - `uniform`：在 31×31 patch 内均匀取整数坐标。
  - `gaussian`：用 σ = 31/5 的正态分布取点，四舍五入后截到 patch 边界内。这对应 Calonder 论文里的 G I 和 G II 两种策略。
  - 固定 `seed=0`，所以每次的 pattern 相同。
- `compute_brief`（[第 25 行](Du_Pombo_Assign%231/Code/src/brief.py#L25)）的步骤：
  1. 丢掉离边缘不到 `15+3` 像素的点。两种策略用同样的边界，所以有效点集相同。
  2. 先做 7×7、σ=√2 的高斯平滑（[第 37 行](Du_Pombo_Assign%231/Code/src/brief.py#L37)）。原因是单像素灰度比较对噪声很敏感，平滑后比较结果更稳定。原论文也这样做。
  3. 对每个点比较 `smooth[p1] < smooth[p2]`，得到 256 个 bool，再用 `np.packbits` 压成 32 字节（[第 43 行](Du_Pombo_Assign%231/Code/src/brief.py#L43)）。

注意坐标顺序：`pattern[:, 0, 1]` 是 y，`pattern[:, 0, 0]` 是 x，所以写成 `smooth[y + dy, x + dx]`。

> **Why does Gaussian sampling help?** Points near the centre are less affected by viewpoint change and by the patch border, so comparisons there are more stable. In our 12-pair study the matching score rose from 6.76% to 7.45%, but it fell on the illumination pairs (8.12% → 7.65%). With one fixed pattern per strategy we can't claim a general gain.

### 1.4 匹配：Ratio 和 Cross-check 怎么实现

[matching.py:32](Du_Pombo_Assign%231/Code/src/matching.py#L32) `match_descriptors`：

- **Ratio**：`knnMatch(k=2)` 为每个源点找最近和次近的两个目标点，只保留 `d1 < 0.8 * d2` 的（[第 86 行](Du_Pombo_Assign%231/Code/src/matching.py#L86)）。
- **Cross-check**：`BFMatcher(crossCheck=True)`（[第 60 行](Du_Pombo_Assign%231/Code/src/matching.py#L60)），只保留双向最近邻，也就是 A→B 的最近邻和 B→A 的最近邻互相指向对方。
- 两种方式最后都调用 `enforce_one_to_one`（[第 5 行](Du_Pombo_Assign%231/Code/src/matching.py#L5)）：按距离从小到大排序，**贪心**保留，源点和目标点都只能用一次。
  - Ratio 需要这一步，因为两个源点可能指向同一个目标点。
  - CC 本身已经是一对一，这一步对它没有影响。
  - 为什么必须一对一：题目要求 putative matches 是 one-to-one，而且 precision、recall 的分母都要求一个点只算一次。

**为什么 ratio 取 0.8？** 这是 Lowe（2004）的推荐值：能去掉约 90% 的错误匹配，只损失不到 5% 的正确匹配。题目给的参考协议也是 0.8。

**为什么距离不同**：浮点描述子用 L2；二进制描述子用 Hamming，也就是 XOR 之后数 1 的个数，CPU 有 popcount 指令，所以很快。对二进制向量算 L2 没有意义，因为每一位是一次比较的结果，不是连续量。

**没用 FLANN / ANN**：每张图最多 2048 个点，暴力匹配本来就快，而且结果确定、可复现。ANN 是近似最近邻，会多引入一个误差来源。点数到几万时才值得换 ANN。

### 1.5 学习型方法

[learned_features.py:120](Du_Pombo_Assign%231/Code/src/learned_features.py#L120) `LearnedPipeline`：

- 用固定 commit 的官方 LightGlue 仓库（`PINNED_COMMIT`，第 20 行），并逐个检查 checkpoint 的参数名和形状（[第 45 行](Du_Pombo_Assign%231/Code/src/learned_features.py#L45)）。原因是上游用 `strict=False` 加载，权重缺了也不会报错，可能"悄悄用随机权重"。
- SuperPoint 的 keypoint 转成 `cv2.KeyPoint(x, y, 1)`（[第 220 行](Du_Pombo_Assign%231/Code/src/learned_features.py#L220)）。size=1 只是占位，SP 没有尺度。
- LightGlue 输出的是匹配对和置信度 score。代码把距离写成 `1 - score`（[第 113 行](Du_Pombo_Assign%231/Code/src/learned_features.py#L113)），这样可以复用 OpenCV `DMatch` 的格式：距离越小越可信。学习型 matcher **不再加 ratio test**，因为它已经用自己的置信度阈值筛过。
- SuperGlue 用官方仓库加 outdoor 权重，设置是 Sinkhorn 100 次迭代、match_threshold 0.2（[superglue_adapter.py:22](Du_Pombo_Assign%231/Code/src/superglue_adapter.py#L22)）。`matcher_inputs`（[第 63 行](Du_Pombo_Assign%231/Code/src/superglue_adapter.py#L63)）只把描述子从 B×N×D 转置成 B×D×N，keypoint 和 score 完全复用 LightGlue 那边提取的 SuperPoint 结果。

**SP+BF、SP+LG、SP+SG 怎么保证用的是同一组特征？** [runner.py:164-187](Du_Pombo_Assign%231/Code/src/experiments/runner.py#L164) 的做法是：每张图只提取一次，然后对同一份特征依次跑所有 matcher。每次提取都计算一个 SHA-256 指纹（`feature_fingerprint`，[feature_masks.py:57](Du_Pombo_Assign%231/Code/src/feature_masks.py#L57)）写进结果表。Part 2 结束时还会检查同一张图在不同 matcher 下的指纹是否一致（[part2_pipeline.py:537-542](Du_Pombo_Assign%231/Code/src/part2_pipeline.py#L537)）。

> **How do you know the gain comes from LightGlue and not from the features?** Same SuperPoint keypoints and descriptors, verified by a hash. Only the matcher changes. On HPatches viewpoint, LightGlue vs BF cross-check gives +8.14 pp in H≤5 px, 95% CI [3.05, 13.22].

### 1.6 RANSAC 估计 H

[homography.py:15](Du_Pombo_Assign%231/Code/src/homography.py#L15) `estimate_homography`：

1. 少于 4 对匹配直接失败。4 对是最小样本：H 有 8 个自由度，每对点给 2 个方程。
2. `cv2.setRNGSeed(seed)` 固定随机种子（[第 29 行](Du_Pombo_Assign%231/Code/src/homography.py#L29)），让 RANSAC 的结果可以复现。
3. 调用 `cv2.findHomography(..., cv2.RANSAC, 3.0, maxIters=5000, confidence=0.995)`。
4. 检查结果：H 不能是 None、要全是有限值、秩要为 3，内点至少 4 个。
5. **自己算残差**（[第 42 行](Du_Pombo_Assign%231/Code/src/homography.py#L42)）：用最终的 H 投影所有源点，计算到匹配点的欧氏距离，再对 RANSAC 内点取平均。这就是题目要的 *average inlier reprojection error*。
6. inlier ratio = 内点数 / **全部** raw putative matches。

关键点：**RANSAC 只看到原始的 putative matches，完全不接触 GT**（文件第 1 行注释，以及 [runner.py:35](Du_Pombo_Assign%231/Code/src/experiments/runner.py#L35)）。GT 只在后面的评价阶段使用。

**题目要求不能把 findHomography 当黑盒，所以要会讲 OpenCV 内部做了什么：**

1. 随机抽 4 对点，用 DLT 解出一个 H。
2. 对每对点算 `‖H·p − p'‖`。只用正向转移误差，单位是目标图像素。小于阈值的点就是这个 H 的内点。
3. 记录内点最多的 H。每找到更好的模型，就用当前内点比例 w 更新所需的迭代次数：`N = log(1−p) / log(1−w⁴)`，最多不超过 maxIters。
4. 最后用全部内点做最小二乘，再用 Levenberg–Marquardt 精修 H。

数字例子：p=0.995 时，w=0.5 约需 83 轮，w=0.2 约需 3309 轮。OpenCV 默认上限是 2000 轮，所以我们提高到 5000，让低内点比例的图对也有机会找到正确模型。

**为什么阈值取 3 px？** 和 GT 正确性阈值（3 px）一致。特征定位本身有约 1 px 的噪声，3 px 给噪声留了余量，同时不会放进太多外点。题目要求研究阈值的影响，我们在 Part 2 扫了 1/2/3/5 px。

### 1.7 评价指标怎么算（老师最爱指着代码问）

[evaluation.py:204](Du_Pombo_Assign%231/Code/src/evaluation.py#L204) `evaluate_feature_matching`：

1. `covisible_pair_masks`（[第 126 行](Du_Pombo_Assign%231/Code/src/evaluation.py#L126)）：用 H_GT 把图 1 的点投到图 2，**只保留落在图 2 内部的点**，这些点的数量就是 `n_features`（F）。图 2 里看不到的点本来就不可能匹配上，算进分母不公平。投影到无穷远的点（齐次坐标第三分量接近 0）直接标 NaN（[第 71 行](Du_Pombo_Assign%231/Code/src/evaluation.py#L71)），否则 OpenCV 会把它算成 (0, 0)。
2. 只统计源点和目标点都在评价区域内的 putative matches，数量是 M（[第 297 行](Du_Pombo_Assign%231/Code/src/evaluation.py#L297)）。
3. 每个匹配算 `‖H_GT·p − q‖`，≤ 3 px 算正确，数量是 C。
4. **G（GT 下可能的对应数）**：[第 142 行](Du_Pombo_Assign%231/Code/src/evaluation.py#L142) `count_ground_truth_correspondences`。
   - 先用 KD 树找出每个投影点 3 px 半径内的所有图 2 关键点（[第 180 行](Du_Pombo_Assign%231/Code/src/evaluation.py#L180)），建一张稀疏二部图。
   - 再用 `scipy.sparse.csgraph.maximum_bipartite_matching` 求**最大一对一匹配**（[第 192 行](Du_Pombo_Assign%231/Code/src/evaluation.py#L192)）。
   - 为什么不直接数"3 px 内有邻居的点"：两个源点可能挤在同一个目标点旁边，但一个目标点只能配一个源点，直接数会高估。
   - 为什么用 KD 树：FAST 有几千个点时，完整的 N×M 距离矩阵太大，KD 树只查半径内的邻居。
5. 计算 PMR = M/F，Precision = C/M，Matching score = C/F，Recall = C/G，Repeatability = G/F。
6. `validate_metrics`（[第 440 行](Du_Pombo_Assign%231/Code/src/evaluation.py#L440)）检查所有计数关系，例如 C ≤ M ≤ F、C ≤ G ≤ F、`MS == PMR × Precision`。任何一项不一致就直接报错，不让错误数字进结果表。

**detector repeatability 和 feature repeatability**：[runner.py:29-34](Du_Pombo_Assign%231/Code/src/experiments/runner.py#L29) 用 `detected_keypoints`（描述前的点）再算一次 G/F，就是 detector repeatability。它只看检测器，与描述子无关。

### 1.8 Part 2：从边到全景

入口是 [run_part2.py](Du_Pombo_Assign%231/Code/run_part2.py)，主类是 [part2_pipeline.py](Du_Pombo_Assign%231/Code/src/part2_pipeline.py) 的 `Part2Experiment`。

1. **读图**：`read_colour_gray`（[第 176 行](Du_Pombo_Assign%231/Code/src/part2_pipeline.py#L176)）同时保留彩色图和灰度图，灰度图用来提特征，彩色图用来拼接。手机照片会缩到长边 1600，同时记下缩放矩阵 `S`，偏移量是 `(sx−1)/2`。这是"像素中心"约定：缩放后坐标 `x' = sx·(x+0.5) − 0.5`。
2. **边**：Keble 三图用两条边 `a→b`、`c→b`（[configs/part2_scenes.json](Du_Pombo_Assign%231/Code/configs/part2_scenes.json)），都指向中间图。`cached_edge`（[第 277 行](Du_Pombo_Assign%231/Code/src/part2_pipeline.py#L277)）对每条边、每个阈值只估计一次 H，后面换参考图、换融合方式都复用同一个 H。GRAF 有 GT 时，GT 也会按缩放矩阵变换：`S_t · H · S_s⁻¹`（[第 294 行](Du_Pombo_Assign%231/Code/src/part2_pipeline.py#L294)）。
3. **串联到参考图**：[stitching.py:43](Du_Pombo_Assign%231/Code/src/stitching.py#L43) `compose_to_reference`。
   - 把图像看成一张图，每条边 `(s, t)` 带一个 `H_s→t`。
   - 目标点 t 的邻居表里存 `(s, H)`，源点 s 的邻居表里存 `(t, H⁻¹)`（[第 53-54 行](Du_Pombo_Assign%231/Code/src/stitching.py#L53)）。
   - 从参考图开始做 BFS：`maps[s] = maps[t] @ H_s→t`（[第 61 行](Du_Pombo_Assign%231/Code/src/stitching.py#L61)）。矩阵乘法从右往左读：先从 s 到 t，再从 t 到参考图。
   - 参考 a 时，`H_c→a = H_b→a · H_c→b = H_a→b⁻¹ · H_c→b`。
   - 图不连通就报 `disconnected_homography_graph`。
4. **画布**：[stitching.py:77](Du_Pombo_Assign%231/Code/src/stitching.py#L77) `plan_canvas`。
   - **地平线检查**（[第 89-92 行](Du_Pombo_Assign%231/Code/src/stitching.py#L89)）：H 第三行乘四个角点得到分母，如果分母有正有负，说明这张图跨过了"无穷远直线"，投影会翻转或变成无限大，画不出来。
   - 投影后的四边形必须是凸的，面积不能为 0。
   - 取所有投影角点的包围盒，下界向下取整、上界向上取整，再用平移矩阵 T 把最小坐标移到 (0, 0)。最终每张图的变换是 `T · H_i→ref`（[第 108-109 行](Du_Pombo_Assign%231/Code/src/stitching.py#L108)）。
   - 画布上限是 4000 万像素、最长边 12000，防止接近退化的 H 把内存撑爆。
5. **Warp**：[stitching.py:113](Du_Pombo_Assign%231/Code/src/stitching.py#L113) 每张图做三次 warp：
   - 彩色图，双线性插值。
   - 全 1 掩膜，最近邻插值，得到有效区域。
   - 全 1 浮点图，双线性插值，得到 coverage。只保留 coverage ≈ 1 的像素（[第 125-127 行](Du_Pombo_Assign%231/Code/src/stitching.py#L125)），否则图像边缘的双线性插值会把黑色边界混进来，出现暗边。

   为什么不用"像素是不是黑色"判断有效区域：原图里本来就有黑色像素，会被误当成空白。为什么每张原图只 warp 一次（直接用 `T·H`）：先 warp 到中间结果再 warp 一次会插值两次，图像变模糊。
6. **融合**：[stitching.py:133](Du_Pombo_Assign%231/Code/src/stitching.py#L133) `composite`。每个像素 = Σ(权重 × 颜色) / Σ权重。
   - `average`：权重就是 0/1 掩膜，重叠区直接取平均。
   - `feather`：权重是像素到自己掩膜边界的距离，用 `cv2.distanceTransform` 计算（[第 148 行](Du_Pombo_Assign%231/Code/src/stitching.py#L148)）。越靠近图像边缘权重越小，所以颜色是渐变过去的。
   - 没有任何图覆盖的像素保持黑色。
7. **两个融合指标**：
   - `overlap_metrics`（[第 159 行](Du_Pombo_Assign%231/Code/src/stitching.py#L159)）：融合**之前**，两张 warp 后的图在重叠区的平均 RGB 差。它反映几何对齐和曝光差异，**和融合方式无关**。
   - `boundary_jump`（[第 178 行](Du_Pombo_Assign%231/Code/src/stitching.py#L178)）：先用位运算给每个像素记一个"由哪些图贡献"的编号，再看相邻像素中编号不同的那些位置，在**融合后**的全景上颜色跳了多少。它反映接缝明不明显。
8. **冲突边诊断**（[第 436-448 行](Du_Pombo_Assign%231/Code/src/part2_pipeline.py#L436)）：单独估计 `c→a` 这条边，拿它自己的内点，用主路径 `chain = T_a⁻¹ · T_c`（[第 441 行](Du_Pombo_Assign%231/Code/src/part2_pipeline.py#L441)，即 c→b→a）去投影，看和 a 里的匹配点差多少像素。这条边**不参与拼接**，只用来做一致性检查。

---

## 2. "这段代码在干什么"：快速问答

| 老师可能问 | 回答要点 |
|---|---|
| 为什么 `estimate_homography` 自己再算一遍残差？ | `findHomography` 只返回 H 和内点掩膜，不返回误差。题目要求报告平均内点重投影误差，所以用最终 H 重新投影再平均 |
| `homography_success` 是什么条件？ | 至少 4 个匹配，OpenCV 不报错，H 有限且秩为 3，至少 4 个内点 |
| 估计失败的图对怎么算？ | H 误差记 NaN，但 **H≤5 px 的分母仍然包含它**，按失败算。否则失败越多的方法反而看起来越准 |
| `checked_homography` 为什么要归一化？ | H 乘任意非零常数都表示同一个映射，先除以最大绝对值、再除以 `H[2,2]`，统一尺度，避免数值问题 |
| 为什么点投到无穷远要特殊处理？ | 齐次坐标第三分量 w≈0 时除法会爆掉。代码把这些点设成 NaN，不让它们变成 (0,0) 这种假坐标 |
| 合成数据的 GT 怎么来？ | [transformations.py:65](Du_Pombo_Assign%231/Code/src/transformations.py#L65) 先显式写出 H：旋转用 `getRotationMatrix2D`，缩放和剪切写成以图像中心为原点的矩阵，透视用 4 个角点列 8 个方程、用 `np.linalg.solve` 求解。然后用这个 H 去 warp 图像，所以 GT 是精确已知的 |
| 合成图 warp 出来的边缘怎么办？ | 用 `BORDER_REFLECT_101` 填充，避免硬黑边产生假角点。但填充区域在掩膜里一律标为无效，再加 48 px 或 3 倍关键点尺寸的支持区筛选（[feature_masks.py:11](Du_Pombo_Assign%231/Code/src/feature_masks.py#L11)），去掉 patch 会碰到填充区的点 |
| 光度变换的 GT 是什么？ | `H = I`，像素位置不变，只改灰度。亮度是 `x + offset`，对比度是 `127.5 + k(x − 127.5)`，gamma 是 `255·(x/255)^γ`，最后截断到 [0,255]（[photometric.py:29](Du_Pombo_Assign%231/Code/src/photometric.py#L29)） |
| 置信区间怎么算？ | [uncertainty.py:29](Du_Pombo_Assign%231/Code/src/experiments/uncertainty.py#L29) 用 cluster bootstrap：整个序列一起重采样 2000 次，取 2.5% 和 97.5% 分位数。同一序列的 5 对图共享参考图，彼此不独立；按单个图对重采样会让区间偏窄 |
| 比较两个 matcher 时怎么算差值？ | 在同一个图对上先算两者之差，再对差值做 bootstrap（配对比较），这样序列难度对两种方法的共同影响会相互抵消 |
| 为什么用 `cv2.setRNGSeed`？ | OpenCV 的 RANSAC 用自己的随机数生成器，不受 NumPy seed 影响 |
| 计时包含什么？ | 包含检测、描述、匹配本身。不包含读图、模型加载、画图。Part 2 另外测了一次完整请求，从读图到融合都算上，只排除评价和写文件 |

---

## 3. 结果和理论一致吗

老师问"Did the results match theory?"时，不要只说"yes"。按下面这张表逐条说：**理论预期 → 实测 → 是否一致 → 原因**。不一致的地方反而是加分项，说明你认真看了数据。

| 理论预期 | 实测（报告数字） | 一致？ | 解释 |
|---|---|---|---|
| SIFT 有尺度空间和主方向，所以对旋转和缩放不变 | ±90° 旋转 16/16，0.5×/2× 缩放 16/16 | ✅ | 正是 DoG 尺度选择和主方向归一化在起作用 |
| BRIEF 没有方向 | FAST+BRIEF 在 ±90° 旋转 0/16 | ✅ | OpenCV BRIEF 的 `use_orientation=False`，旋转 90° 后点对比较的方向全错了 |
| BRISK、FREAK 自带方向机制 | FAST+BRISK、FAST+FREAK 旋转都是 16/16 | ✅ | 描述子自己估计方向，即使 FAST 不提供方向也没关系 |
| FAST 没有尺度空间 | FAST+FREAK 在极端缩放只过 1/16 | ✅ | FAST 点的 size 固定为 7，描述子按固定尺度取 patch，图放大一倍后 patch 里的内容就不对应了 |
| ORB 有 8 层金字塔（1.2 倍），应该有一定尺度不变性 | 缩放端点只过 5/16，比 SIFT 差 | ⚠️ 部分一致 | ORB 的尺度是离散的 8 档，不像 SIFT 在尺度间插值；画布大小固定，缩放还会改变共视区域。我们没有单独隔离是哪个原因 |
| SuperPoint 没有显式方向归一化，训练时的单应增强旋转幅度有限 | SP+LG 在 ±90° 只过 1/16，SP+SG 5/16 | ✅ | 与训练分布相符。作为对照，RootSIFT+LG 在同样的旋转下 16/16，说明 LightGlue 本身不是问题，问题出在描述子 |
| 学习型特征在光照变化上更鲁棒（训练用了光度增强） | HPatches I：SP+LG 97.89%，SIFT+CC 89.82% | ✅ | |
| 学习型 matcher 利用上下文，应该比 BF 好 | 同一组 SP 特征：LG 比 BF+CC 高 +8.14 pp，CI 不含 0 | ✅ | |
| 视角变化下学习方法应该明显更好 | V 组 SP+LG 比 SIFT+CC 只高 +0.68 pp，CI [−4.75, +5.77] | ⚠️ 不能确定 | 区间包含 0，只能说**没有检测到差异**，不能说两者一样好 |
| Ratio test 去掉歧义匹配，所以 precision 更高 | SIFT V 组：Ratio 74.49%，CC 53.64% | ✅ | |
| 那 Ratio 的 H 也应该更好？ | V 组 CC 的 H≤5 反而高 +7.80 pp | ❌ 反直觉 | CC 正确匹配的**绝对数量**更多（448.7 对 391.3），RANSAC 能剔除外点，只要内点够多、分布够广，H 就更准。I 组方向又反过来（CC 低 3.51 pp）。结论：precision 不等于几何质量 |
| 可重复性高的检测器，匹配和几何应该更好 | V 组 ORB detector repeatability 50.86% > SIFT 37.75%，但 H≤5 是 56.61% < 76.27% | ❌ | 可重复只说明"位置找到了"。描述子能不能区分、点在图上分布是否均匀，同样决定 H 的质量 |
| KAZE 的非线性扩散保留边缘，原论文说比 SIFT 好 | V 组 KAZE+CC 68.81% < SIFT+CC 76.27%，而且慢一倍 | ❌ | 我们用的是 OpenCV 默认参数加 2048 上限，和原论文设置不同。可以说"在我们的设置下没有复现原论文的优势" |
| LightGlue 自适应计算，应该比 SuperGlue 快 | matcher 阶段 62.7 ms 对 210.9 ms，但完整三图请求 409 ms 对 410 ms | ✅ / ⚠️ | matcher 本身快，但在完整流程里其他阶段（读图、提取、warp、融合）占大头，所以差距被稀释了 |
| RANSAC 阈值越大，内点越多，但可能混入外点 | SP+LG 在 GRAF 上从 1 px 到 5 px，内点 195.5 → 442，GT 误差 0.899 → 1.158 px | ✅ | |
| 阈值太严，内点太少 | SIFT+CC 在 1 px 时 GT 误差 4.334 px，2 px 时 0.716 px | ✅ | 阈值严到连正确匹配都被当成外点，剩下的内点少且集中在一块区域，H 估计不稳定 |
| 单应只对平面场景或纯旋转成立，有视差就会重影 | 手机照片里的近景灯杆有重影 | ✅（定性） | 手持拍摄时相机有平移，近处和远处的物体位移不同，一个 H 无法同时对齐 |
| Feather 只改颜色过渡，不改几何 | 接缝跳变 8.79 → 3.39，重叠区 MAE 保持 7.42 不变 | ✅ | 几何没变，所以重影依然存在 |
| 中间图作参考，形变更小、链更短 | 参考中间图：画布 1502×671，有效 89.25%；参考第一张：1727×887，73.73% | ✅ | |

> **Short English answer:** Mostly yes. Invariance properties behaved as designed: SIFT and the oriented binary descriptors survived 90° rotation, BRIEF didn't, FAST-based features failed under scale, and SuperPoint failed under large rotation, consistent with its training. Two results went against naive expectations: higher precision (ratio test) did not give better homographies on viewpoint changes, and higher detector repeatability (ORB) did not give better geometry. Both show that what matters for H is the number and spatial spread of correct inliers, not one isolated metric.

---

## 4. 怎么估计 homography 的精度（必问）

分**有 GT** 和**没有 GT** 两种情况回答。

### 4.1 有 GT（HPatches、GRAF、合成数据）

**我们的做法：平均角点转移误差（mean corner error）**，代码在 [homography.py:56](Du_Pombo_Assign%231/Code/src/homography.py#L56)：

```
corners = 图 1 的四个角 (0,0), (w-1,0), (w-1,h-1), (0,h-1)
error   = mean_i ‖ H_est(corner_i) − H_GT(corner_i) ‖₂
```

再设阈值：误差 ≤ 5 px（也报告了 ≤ 3 px）算这对图"估计正确"，对所有图对算比例，就是 **H≤5 px accuracy**。**估计失败的图对也在分母里**，按失败计。这和 SuperPoint 论文、HPatches 的 homography estimation 协议一致。

**为什么用角点，而不是直接比较 H 的元素？**

- H 只定义到一个尺度因子，而且 9 个元素的单位不同：有的是像素平移，有的是无单位的旋转或缩放，还有透视项。直接算 `‖H_est − H_GT‖_F` 没有物理意义。
- 角点误差的单位是像素，直接反映"这张图被 warp 到哪里去"，而 warp 正是拼接要用的东西。
- 角点在图像最外侧，旋转、缩放、透视的误差在那里最明显，所以这是一个偏严格的检查。

**它的缺点（主动说）：**

- 角点可能在共视区域外面，误差是**外推**出来的。H 在中间对得很好，角点上也可能偏很远。ORB+CC 的中位误差是 2.32 px，平均却是 526 px，最大的六个图对占了误差总和的 86.5%。所以我们报告的是阈值通过率和中位数，没有只报平均值。
- 只用 4 个点，不反映图像内部的误差分布。

**其他可以用的方法，以及为什么没选：**

| 方法 | 做法 | 我们为什么没用 |
|---|---|---|
| 网格或共视区域重投影误差 | 在共视区域铺一个网格，比较 H_est 和 H_GT 的投影 | 更贴近"有内容的区域"，但不是 HPatches 和 SuperPoint 的标准协议，和文献结果不好对比 |
| 多阈值曲线下面积（AUC） | 把 1–10 px 每个阈值的通过率连成曲线，算面积（LightGlue 论文的做法） | 把阈值敏感性压缩成一个数，但不如固定阈值直观。我们报告了 3 px 和 5 px 两个点，可以作为扩展 |
| 用 GT 匹配点的平均转移误差 | 只在正确匹配的点上算 | 依赖于方法自己找到了哪些点，不同方法评价的点集不同，不公平 |

### 4.2 没有 GT（Keble、手机照片）

这种情况只能估计**自洽性**，不是真正的精度。要强调这一点，老师很看重这个区分。

1. **RANSAC 内点数、内点比例、平均内点重投影误差**（代码会输出）。缺点是这些都是模型对**自己选出的点**拟合得好不好，一个错误但内部一致的 H 也可以残差很低。
2. **多视图一致性检查**（我们做了）：单独估计 c→a，再用主路径 c→b→a 预测同样那批对应点的位置，比较差多少。
   - SIFT+CC：c→a 自己的残差 0.440 px，和主路径相差 0.662 px，174 个内点里 173 个仍在 3 px 内，两条路径基本一致。
   - SP+LG：c→a 有 304 个内点，自身残差 1.588 px，看起来很好；但和主路径相差 **647 px**，0/304 一致。说明残差低不代表 H 正确。
3. **交叉验证**：把匹配分成两份，一份估计 H，另一份检验误差。可以发现过拟合，但如果整批匹配都错在同一个方向（比如重复窗户导致整体错位），这种方法也发现不了。
4. **人工标注控制点**：在两张图上手工点出若干对应点，当作独立 GT。代码已经支持（`evaluation_points`，[part2_pipeline.py:426](Du_Pombo_Assign%231/Code/src/part2_pipeline.py#L426)），**但我们没有做标注**。这是承认的局限，也是首选的改进方向。
5. **视觉和光度检查**：重叠区 RGB 差异、接缝、重影。这些会混入曝光和视差的影响，只能当辅助证据。

> **English answer (≈30 s):** With ground truth, we project the four image corners with both the estimated and the true homography and average the distances. A pair counts as correct if the error is below 5 px (we also report 3 px), and failed estimations count as failures. Corners are used because H is scale-ambiguous and its entries have mixed units, while corner error is in pixels and reflects the whole warp. The downside is extrapolation, so we report pass rates and medians, not just means. Without ground truth, inlier count and reprojection residual only measure self-consistency. On Keble, an edge had 304 inliers and a 1.6 px residual but disagreed by 647 px with the path through the central image. The proper next step would be manually annotated control points.

---

## 5. "X 和 Y 有什么区别"：速答清单

同学被问的"DINO cosine 和 DINO class 有什么区别"就是这种题。A1 里对应的成对概念如下，**每对都要能用一句话讲清楚**。

| X vs Y | 一句话区别 |
|---|---|
| Ratio vs Cross-check | Ratio 检查**单向**的歧义：最近邻是否明显比次近邻好。CC 检查**双向**一致：A 的最近邻是 B，B 的最近邻也是 A。Ratio 的 precision 高，CC 留下的匹配更多 |
| Detector vs Descriptor vs Matcher | 检测器找**哪里**有点，描述子描述那个点**长什么样**，matcher 决定**谁和谁配对**。SuperGlue、LightGlue 只是 matcher |
| Detector repeatability vs Feature repeatability | 前者用描述**之前**的检测点，后者用描述**之后**保留下来的点（compute 可能删掉边缘点） |
| Precision vs Recall | Precision = 正确匹配 / 提出的匹配，衡量"说的对不对"。Recall = 正确匹配 / GT 下最多可能的匹配，衡量"找全了没有" |
| PMR vs Matching score | PMR 是有多少点**提出了**匹配，matching score 是有多少点**最终配对正确**。MS = PMR × Precision |
| Recall vs Repeatability | Repeatability = G/F，只看几何上**有没有可能**配对。Recall = C/G，看可能配对的点里**实际找回**了多少 |
| 正确性 3 px vs RANSAC 3 px vs H≤5 px | 第一个用 **GT** 判断单个匹配对不对。第二个用**估计的 H** 判断哪些点是内点，没有 GT 也能算。第三个用 **GT 比较四个角点**，判断整个 H 对不对 |
| RANSAC 残差 vs GT 角点误差 | 残差是 H 对**自己的内点**拟合得多好（自洽）。角点误差是 H 和**真实变换**差多少（正确性）。Keble c→a 就是残差低但几何错的例子 |
| SIFT vs RootSIFT | RootSIFT = 先 L1 归一化，再逐元素开方（代码里最后再 L2 归一化）。这样两个 RootSIFT 向量的欧氏距离相当于原 SIFT 直方图之间的 Hellinger 距离，大的梯度格子不会主导距离 |
| SIFT+BF vs RootSIFT+BF vs RootSIFT+LG | 第一个到第二个换了提取和归一化。第二个到第三个**只换了 matcher**（同一组特征）。所以 matcher 的贡献要拿第二个和第三个比：recall 54.82% → 86.68%，但 H≤5 74.58% → 74.24%，没有差异 |
| SP+BF vs SP+LG vs SP+SG | 同一组 SP 特征，只换 matcher。LG 比 BF 高 +8.14 pp；SG 比 LG 高 +1.36 pp，但 CI 含 0，不能说 SG 更好 |
| SuperGlue vs LightGlue | 两者都用自注意力和交叉注意力的 GNN。SuperGlue 层数固定，最后用 Sinkhorn 最优传输求分配，带一个"不匹配"选项（dustbin）。LightGlue 每层后可以**提前停止**（depth confidence），并**剪掉**确定没有匹配的点（width confidence），所以简单的图对更快 |
| SuperPoint vs SIFT | SP 用一个 CNN 一次性输出关键点热图和 256 维描述子，用 homographic adaptation 自监督训练。SIFT 是手工设计的：DoG 极值加梯度直方图。SP 没有尺度和方向归一化 |
| BRIEF vs BRISK vs FREAK | BRIEF：随机点对，没有方向。BRISK：同心圆采样，用长距离点对估方向、短距离点对生成二进制位。FREAK：仿视网膜采样，中心密外圈疏，有方向机制 |
| ORB vs FAST+BRIEF | ORB = 金字塔上的 FAST + Harris 排序 + 强度质心算方向 + 旋转后的 BRIEF（rBRIEF，点对是学过的）。所以 ORB 有方向和离散尺度，FAST+BRIEF 都没有 |
| FAST 开 NMS vs 不开 NMS | NMS 去掉相邻的较弱响应，点更稀疏、分布更均匀。不开 NMS 时点更密，repeatability 更高（41.85% 对 36.93%），但那是点挤在一起、更容易碰巧重合造成的 |
| Uniform vs Gaussian BRIEF 采样 | 均匀采样覆盖整个 patch。高斯采样集中在中心，中心附近受视角和边界的影响更小 |
| HPatches I vs V vs 合成数据 | I 是真实的光照变化（几何不变），V 是真实的视角变化，合成数据是**一次只改一个因素**（旋转、缩放、亮度……），用来找出到底是哪种变化导致失败 |
| Average vs Feather | 都是加权平均，区别只在权重：average 的权重是 0/1，feather 的权重是到掩膜边界的距离。H、画布、掩膜完全相同 |
| 重叠区 MAE vs 接缝跳变 | MAE 是融合**之前**各图在重叠区的差异，反映几何和曝光，不受融合影响。接缝跳变是融合**之后**贡献图集合变化处的颜色突变，反映融合效果 |
| ref0 vs ref1 | 同样两条边的 H，只是换了投影到哪个坐标系。ref1 是中间图 b，ref0 是第一张 a。用 a 时需要 `H_a→b⁻¹`，c 要经过两步才到 a |
| 相邻边 vs 直接边 c→a | 相邻边重叠面积大（约 22–24 万像素），用于拼接。c→a 的重叠只有约 5.6 万像素，只用于一致性诊断 |
| joint extraction vs detection+description | SP 和兼容 SIFT 是一次前向同时出点和描述子，所以只能整体计时。经典方法的检测和描述分开计时 |
| 平均融合请求时间 vs matcher 阶段时间 | 前者是完整三图请求，从读图到融合；后者只是 matcher 前向。两者是分开测的 |

---

## 6. Part 2 结果讨论：1 分钟英文稿

老师说"discuss the results you obtained"时，按这个顺序讲：**GRAF（有 GT）→ Keble（没有 GT 时的冲突边）→ 阈值和参考图 → 融合 → 手机照片**。

> On GRAF we have ground truth. The learned matchers had the highest match precision and recall, around 0.92–0.94 against 0.5 for the classical ones. But the most accurate homography was not always theirs: FAST+FREAK reached 0.77 px corner error, better than SP+LG at 1.32 px. ORB produced a panorama on 1→4 with 84 inliers, yet its true corner error was 6.7 px. So "it stitched" is not "it is correct".
>
> On Keble there is no ground truth, so we checked multi-view consistency. The direct c→a edge with SP+LG had 304 inliers and a 1.6 px residual, but it disagreed by 647 px with the path through the central image, probably because of the small overlap and the repeated windows. SIFT's direct edge agreed within 0.7 px.
>
> Raising the RANSAC threshold always increased inliers but not accuracy: for SP+LG, inliers went from 195 to 442 between 1 and 5 px while the corner error grew from 0.90 to 1.16 px. The central reference gave a smaller canvas with less empty area (89% vs 74% valid). Feathering reduced the seam colour jump from 8.8 to 3.4 with the geometry fixed, but it cannot remove ghosting. In our phone photos the near lamp posts are doubled because hand-held capture adds parallax, which a single homography cannot model.

**接下来老师可能追问的问题：**

- *"那你会选哪个方法做拼接？"* 看条件：大旋转或尺度变化用 SIFT+CC；光照变化或纹理弱用 SP+LG（需要 GPU）；实时、只有 CPU 用 ORB，但要加几何检查，因为 ORB 在 GRAF 1→4 上有 6.7 px 的误差。
- *"怎么去掉重影？"* 拍的时候让相机绕光心转（用三脚架或全景云台），后期可以用局部 warp（APAP）、接缝优化（graph cut）或多频段融合，多张图时用 bundle adjustment 联合优化所有 H。
- *"为什么不直接用 cv2.Stitcher？"* 题目要求自己实现流程，Stitcher 只能当定性参考。而且它内部有 bundle adjustment、曝光补偿、接缝查找，会把我们想比较的变量（特征、阈值、参考图、融合方式）混在一起。

---

## 7. 不会的问题怎么答

老师会帮你，所以不会时**不要沉默**，也**不要编**。按这个模板说：

> "We didn't measure that directly. I would expect … because … . To check it, we could … ."

例子：*"Why didn't you use multiband blending?"*

> "We implemented feathering as the improvement over averaging. Multiband blending blends low frequencies over a wide region and high frequencies over a narrow one, so it would handle exposure differences without blurring details. We expect it to reduce the seam metric further, and we could test it with the same fixed homographies, as we did for feathering."

**常被追问的局限（主动说是加分项）：**

- Keble 和手机照片没有独立标注点，代码支持标注但我们没有做。
- 合成数据只用了 8 张固定源图。
- FAST 参数和 BRIEF 采样的研究只用了 12 对图。
- 手机照片 v2 是看过结果后挑出来放进报告的，只能当示例。
- 计时结果依赖这台机器（i7-12700H CPU 和 RTX 3070 Ti Laptop GPU）。

---

## 8. 答辩前一晚的练习顺序

1. 不看笔记，对着 [stitching.py](Du_Pombo_Assign%231/Code/src/stitching.py) 从 `compose_to_reference` 讲到 `composite`，每个函数用 2 句话说清楚。
2. 对着 [evaluation.py:142-201](Du_Pombo_Assign%231/Code/src/evaluation.py#L142) 解释为什么要用最大二部匹配。
3. 背熟 §4 的 30 秒英文答案。
4. 第 3 节的表里，选 3 个 ✅ 和 2 个 ❌ 练习讲。
5. 第 5 节的成对概念，随机挑 5 对，每对 10 秒说清楚。
