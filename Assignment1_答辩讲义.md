# Assignment 1 答辩讲义

从报告图 2 讲**什么条件下谁更稳**，从图 3 讲**怎么隔离 matcher 的贡献**，从图 8 讲**为什么低残差也会和其他视图冲突**，最后用图 7 和图 9 解释**接缝与重影各由什么决定**。练习时，每张图用 20 秒说清楚「我们改了什么 → 测了什么 → 结果支持什么」。[正式报告](<D:/桌面/IACV/Du_Pombo_Assign%231/Report/Report.pdf>) · [老师的原题](<D:/桌面/IACV/Assigment1/Assignment_1_Python_Keypoints_Descriptors_Stitching.pdf>)

如果只有半小时，先过第 1 节开场、第 4 节指标、第 5 节的两张对照表，再打开第 8 节的图做第 9 节口试。

## 1. 开场怎么说

**中文思路**。我们先比较局部特征怎样影响两张图的匹配与几何估计，再拿五种配置去拼两张和三张图。光照变化下，SuperPoint 配合 LightGlue 或 SuperGlue 的单应估计成功率接近 98%。在合成的 ±90° 旋转上，SIFT+Cross-check 通过了全部 16 对，SuperPoint+LightGlue 通过了 1 对。拼接时，Keble 的一条边展示了 RANSAC 的局部共识怎样和多图几何冲突。Feather 则在固定几何的条件下减小了接缝处的颜色跳变。

**葡语口述**。

> Na primeira parte, comparámos 17 configurações de deteção, descrição e correspondência no HPatches, no GRAF e em transformações sintéticas. As configurações com SuperPoint e LightGlue ou SuperGlue destacaram-se nas mudanças de iluminação. O SIFT com cross-check foi mais robusto nas rotações sintéticas de 90 graus. Na segunda parte, usámos cinco configurações para construir panoramas. Em Keble, uma ligação teve muitos inliers e um resíduo baixo, mas entrou em conflito com o caminho através da imagem central. Também verificámos que o feathering suaviza a transição de cor com a mesma geometria.

**英语口述**。

> We evaluated 17 local-feature and matching configurations, then used five of them to build panoramas. SuperPoint with the learned matchers performed well under illumination changes, while SIFT with cross-check was more robust to large synthetic rotations. In Keble, a match set with a low RANSAC residual strongly disagreed with the geometry estimated through the central image. With the warps held fixed, feathering reduced the colour discontinuities at image boundaries.

## 2. 从两张图开始

假设两张照片都拍到了一个窗角。**Detector** 在各图里找位置，有些方法还给尺度、方向和响应值。**Descriptor** 把位置周围的外观编码成一串数。**Matcher** 给出哪两个点可能对应。重复的窗户会给出相似的编码，因此再用 **RANSAC** 从候选点对估计一张图到另一张图的单应矩阵 `H`。最后，把彩色图变换到同一画布，在重叠区融合。

```text
灰度图 → 关键点 → 描述子 → 候选点对 → RANSAC 估计 H
                                        ↓
原始彩色图 → 统一画布及有效像素掩膜 → warp → blend → 彩色全景
```

**Part 1 的问题**是检测、描述和匹配分别怎样影响几何质量，以及这些收益要花多少时间和内存。**Part 2 的问题**是同一套匹配和几何能怎样变成可用全景，以及参考图、阈值和融合各改变什么。

## 3. Part 1 的方法和实验设计

### 检测和描述

| 特征家族 | 核心机制与现场可解释的取舍 | 描述子数组 |
| --- | --- | --- |
| SIFT | 高斯尺度空间的 DoG 极值提供位置和尺度。分配主方向后统计局部梯度，典型结构为 `4×4×8`。尺度和方向归一化有助于应对缩放、旋转 | `128 × float32`，512 B |
| ORB | 图像金字塔上的 FAST 式检测，按响应排序。以强度质心定方向，转动 BRIEF 的采样模式。速度快，实测在极端缩放下弱于 SIFT | `32 × uint8`，32 B |
| KAZE | 在非线性扩散尺度空间检测，减少跨强边缘的平滑。浮点描述子。构建尺度空间在本实验中成本高 | `64 × float32`，256 B |
| FAST+BRIEF | FAST 看中心周围的 16 个圆周像素是否有一段连续显著更亮或更暗。BRIEF 用局部灰度点对比较编码，主实验的 BRIEF 关闭方向 | `32 × uint8`，32 B |
| FAST+BRISK | 检测仍由 FAST 完成。BRISK 描述子采用同心环采样，长点对估方向、短点对作二进制比较 | `64 × uint8`，64 B |
| FAST+FREAK | 检测仍由 FAST 完成。FREAK 模仿视网膜采样，中心密、外侧疏，带方向机制。完整配置仍受 FAST 缺少尺度搜索限制 | `64 × uint8`，64 B |
| SuperPoint（SP） | 共享 CNN 特征，分别输出关键点与局部描述子。预训练利用单应变换做自监督的检测适配，项目使用已有权重 | `256 × float32`，1024 B |

主实验以同样的 **2048 点/图上限**控制资源预算。检测结果和实际有描述子的点分别保留，因为描述可能删除靠近边缘、缺少完整邻域的点。主实验 FAST 阈值 10、开启 NMS。SuperPoint 检测阈值 0.0005、NMS 半径 4 px、边缘排除 4 px。题目把 SURF 列为可选，项目的经典浮点比较覆盖 SIFT 与 KAZE。[特征配置](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/features.py:18>) · [经典提取流程](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/classical_pipeline.py:11>)

### 匹配怎样得到 17 个主配置

- **BF** 对描述子做穷举最近邻。浮点向量用 L2。二进制数组用 Hamming，也就是 XOR 后数不同的位。ORB 的 32 字节是 256 bit。
- **Ratio** 对每个源点取最近和次近，要求 `d1 < 0.8 × d2`，再按距离从小到大贪心保留一对一候选。比如 `d1=20, d2=21` 会因歧义被丢弃，即使它们恰好互为最近邻。
- **Cross-check（CC）** 要求双向最近邻。两种筛选检查不同性质。在 HPatches 的 V 组，SIFT 换 CC 时匹配更多、平均 precision 下降，实际几何通过率上升。
- **SuperGlue（SG）** 用图网络中的自注意力和跨图注意力结合上下文，再通过 Sinkhorn 最优传输估计带拒配选项的分配。使用官方 outdoor 权重，阈值 0.2，100 次 Sinkhorn 迭代。
- **LightGlue（LG）** 也利用图内和图间上下文，按置信度提前停止或剔除部分点。记录的 `filter_threshold=0.1`、`depth_confidence=0.95`、`width_confidence=0.99`。LG/SG 用各自的置信度筛选。项目使用固定版本的预训练实现。

七个特征家族各跑 BF Ratio 和 BF CC，共 14 个。再加 SP+LG、SP+SG、**兼容 SIFT 提取器的 RootSIFT+LG**，共 17 个。RootSIFT 分支将描述向量做 L1 归一化后逐元素开平方，实现还做 L2 归一化。两个辅助配置在**同一份 RootSIFT 特征**上跑 BF Ratio 和 BF CC。SP 的 BF、LG、SG 也复用同一组点和描述子。这样，受控比较只换 matcher。普通 OpenCV SIFT 与 RootSIFT+LG 的比较涉及提取、归一化和 matcher，回答的是整条配置的效果。[BF 实现](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/matching.py:32>) · [共享提取与学习型匹配](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/learned_features.py:120>)

### 数据、控制变量和统计单位

| 实验 | 实际做了什么 | 它回答的问题 |
| --- | --- | --- |
| HPatches | 116 个序列，每个第一张与后五张分别配对，共 580 对。I 为光照 `57×5=285`，V 为视角 `59×5=295`。有已知 `H_GT` | 真实图像的 I 和 V 两类下，匹配与几何的表现各怎样 |
| 合成 | 按名称顺序取前 4 个 I 和前 4 个 V 序列的首图。8 张源图各做 40 个条件。几何 28 个含一个 identity，光度 12 个 | 分别施加旋转、尺度等单因素，判断是哪类变化导致性能下滑 |
| GRAF | 课程给的 `1→2`、`1→4` 两对，带真实单应 | 定性画正确和错误对应，也与 Part 2 的几何检查衔接 |
| FAST 参数、手写 BRIEF | GRAF 两对加 `i_ajuntament` 和 `v_adam` 各五对，共 12 对。小实验与主表分别计算 | 在更可控的条件下研究检测阈值、NMS、描述子采样 |

合成几何有旋转、中心缩放、水平和垂直平移、剪切、透视。端点分别为 ±90°、0.5×/2×、±0.25 图宽/高、±0.25、±0.12。目标画布固定为原图大小，因此旋转、缩放可能改变共视范围。代码用 warp 后的有效区域和支持掩膜排除反射填充及部分边缘区域。亮度偏移、以 127.5 为中心的对比度、gamma 是逐灰度值操作，像素坐标固定，`H_GT = I`。截断到 `[0,255]` 后，过曝、过暗会损失局部信息。[合成几何](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/transformations.py:20>) · [光度变换](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/photometric.py:6>)

主配置产生 HPatches `17×580=9860` 行、合成 `17×8×40=5440` 行、GRAF `17×2=34` 行，RootSIFT 辅助另有 1804 行。同序列的五对共享参考图。同一合成源图的两端点也相关。95% 区间用 2000 次 bootstrap，HPatches 以序列为单位、I/V 分组，合成以源图为单位。比 matcher 时对同一对图作差后再汇总。差值区间跨 0 表示这些数据仍容许两个方向。Part 2 的场景数量适合做案例和受控比较。

## 4. 四个匹配指标和三种几何数字

先设想 A 中一个已描述的点 `p`，B 中 matcher 提议的点是 `q`。用已知 `H_GT` 把 `p` 投到 B 上，算它距 `q` 的欧氏距离。距离 **≤3 px** 才计为正确候选。RANSAC 估计时使用全部 raw 候选，GT 在评价环节才参与。

| 记号 | 怎么数 |
| --- | --- |
| F | 源图中留下描述子的点，且 GT 投影落在目标有效区。合成数据额外考虑支持掩膜 |
| M | 评价区域中的一对一候选匹配数 |
| C | M 中通过 GT ≤3 px 的数量 |
| G | 在同样的有效点上，只按 GT 距离 ≤3 px 连边，取二部图最大一对一匹配的大小 |

| 指标 | 算式 | `F=100, M=40, C=30, G=50` 的结果 |
| --- | --- | --- |
| Putative Match Ratio（PMR） | `M/F` | 40% 的点提出候选 |
| Precision | `C/M` | 候选里 75% 正确 |
| Matching score | `C/F` | 原本有资格的点里 30% 找到正确匹配 |
| Recall | `C/G` | 找回了几何上可配对的 60% |
| Feature repeatability | `G/F` | 50% 有几何上可配的目标点 |

`G` 用最大一对一是因为两个源点可能都靠近同一个目标点，二者不能同时占用它。**Detector repeatability** 在描述子删点前重算 `G/F`，只反映检测点的几何重现。对同一图对，`PMR × Precision = Matching score`。表里的比率先按图对计算再取平均，平均值的乘积与逐对乘积的平均通常不同。分母为零时记为 NaN。[评价实现](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/evaluation.py:142>) · [全部 HPatches 统计](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/docs/part2_selection/hpatches_metrics.csv>)

| 老师问到的量 | 参考什么 | 含义 |
| --- | --- | --- |
| 匹配正确阈值 **3 px** | 单个对应点与 `H_GT` | 真值几何检查，有 GT 才能算 |
| RANSAC 主阈值 **3 px** | 候选点与从数据估计的 `H_est` | 决定是否支持当前模型。Inlier ratio 用全部 raw 候选作分母。残差对内点取平均 |
| **H≤5 px** | `H_est` 和 `H_GT` 各自投影源图四角 | 四个位置的平均距离 ≤5 px，记该对通过。分母包含所有图对，包括估计失败的图对。另有 H≤3 px 指标 |

四角可能在共视区域外，因此这种误差能放大外推偏差。ORB+CC 的 HPatches 中位角点误差 **2.32 px**、平均 **526.48 px**，最大约 24 万 px，最大的六例占有效误差总和 **86.5%**。讲结果时把阈值通过率、估计失败数和误差分布放在一起。RANSAC 返回有限且非退化的矩阵以及至少四个内点，是程序层面的 H 估计成功条件。[单应估计与角点评价](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/homography.py:15>)

## 5. Part 1 实际发现

### 检测器和 BRIEF 小实验

- FAST 用阈值 **10 / 20 / 40** 各跑 NMS 开与关，再和 SIFT 比。全实验 12 对、7 种设置；报告图 1b 展示其中 **10 对 HPatches，只有两张不同的参考图**，不设 2048 cap。FAST 阈值 10 且有 NMS 时平均 **3142.5 点、0.544 ms、36.93% repeatability**，阈值 40 时 **108 点、0.072 ms、33.17%**。SIFT 是 **741 点、26.916 ms、25.73%**。关闭 NMS 时点更密，阈值 10 的重复率为 41.85%。NMS 抑制相邻较弱响应，点密度本身就会影响邻近匹配机会。
- 主实验 V 组，ORB 检测重复率 **50.86%**，SIFT **37.75%**。但 H≤5 分别是 **56.61% 和 76.27%**（两者都用 CC）。找到可重复的位置以后，描述子区分能力、匹配和点的空间分布仍影响拟合。
- 教学版 BRIEF 是自写的。用同一批 FAST 点，取 **31×31** 邻域，灰度图先做 7×7、σ = √2 平滑，再比较 256 对坐标并 `packbits`。均匀采样覆盖 patch，高斯采样更集中在中心，σ = 31/5，坐标四舍五入并限制在边界内。固定种子、同一有效点集、Hamming+Ratio。两者都占 32 B/点。高斯整体匹配分数 **6.76% → 7.45%**，GRAF **0.63% → 1.41%**，V **7.85% → 9.68%**，I **8.12% → 7.65%**。这是每种策略一个固定 pattern 的 12 对小实验。17 个主配置中使用的是 OpenCV BRIEF。[手写 BRIEF](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/brief.py:10>) · [补充实验脚本](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/experiments/run_supplementary.py:26>)

### 按变换解释鲁棒性

| 最终选入拼接的配置 | HPatches I H≤5 | HPatches V H≤5 | ±90° 通过数 | 0.5×/2× 通过数 |
| --- | ---: | ---: | ---: | ---: |
| SIFT+CC | 89.82% | 76.27% | 16/16 | 16/16 |
| ORB+CC | 82.11% | 56.61% | 16/16 | 5/16 |
| FAST+FREAK+CC | 88.77% | 57.97% | 16/16 | 1/16 |
| SP+LG | 97.89% | 76.95% | 1/16 | 11/16 |
| SP+SG | 97.54% | 78.31% | 5/16 | 15/16 |

- **光照与视角**。两种 SP 学习管线在 I 组接近 98%。V 组 SP+LG 相对 SIFT+CC 的差是 **+0.68 个百分点，95% CI [−4.75, +5.77]**，排名方向不确定。
- **大旋转与尺度**。SIFT 的尺度和主方向归一化能解释它在这组数据上的稳定性。FAST+FREAK 的方向机制有助于通过旋转，极端尺度只过 1/16。SP 两个 matcher 的大旋转通过率都低，兼容 RootSIFT+LG 在相同旋转端点是 16/16。实验支持特征与 matcher 要一起选，SP 的架构与训练因素没有被分别操控。
- **平移、剪切、透视与光度**。在测试的平移、剪切、透视端点，大多数主配置 16/16，ORB 在垂直平移与剪切各 15/16。合成亮度、对比度、gamma 端点上，这五个配置的 H≤5 都是 16/16，但 matching score 仍有差别，例如 gamma 端点 SIFT+CC 约 62%，SP+LG 约 89%。这些条件下 H 指标较容易饱和，真实 HPatches V 仍能区分方法。每个端点组由同样 8 张源图的两个极值组成。[报告图 2](<D:/桌面/IACV/Assigment1/report_materials/figures/fig02_robustez.png>) · [全部合成端点](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/docs/part2_selection/synthetic_endpoint_metrics.csv>)

### 固定特征后，matcher 贡献了什么

| 对照 | HPatches V 的观察 | 可以说到哪里 |
| --- | --- | --- |
| SIFT Ratio → CC | 正确匹配 391.3 → 448.7/对，precision 74.49% → 53.64%，H≤5 `68.47% → 76.27%` | V 的几何差 +7.80 pp，95% CI `[+3.72,+12.54]`。在 I 组 CC 比 Ratio 低 3.51 pp |
| SP BF+CC → LG | H≤5 `68.81% → 76.95%` | 同一特征上的 matcher 增益 +8.14 pp，区间 `[+3.05,+13.22]` |
| SP LG → SG | H≤5 `76.95% → 78.31%`，SG 匹配分数更高 | 几何差 +1.36 pp，区间 `[−3.74,+6.10]`，方向不确定 |
| RootSIFT BF+CC → LG | recall `54.82% → 86.68%`，H≤5 `74.58% → 74.24%` | 大量多找回的正确点未带来可确认的几何增益，H 差区间 `[−5.42,+4.75]` |

如果老师问为什么匹配进步没有体现在 H，先说 **H 取决于几何支持**。正确点的定位误差、空间覆盖、是否近共线，都会影响全局估计。更多同一区域的点可能提供重复信息，且原先的正确点可能已足够。这里证实的是两项指标可以分离，覆盖等机制需要再单独测量。[报告图 3](<D:/桌面/IACV/Assigment1/report_materials/figures/fig03_correspondencia_custo.png>)

### 为什么 Part 2 选这五个

| 配置 | 担任的角色 | HPatches V 提取两图+匹配 |
| --- | --- | ---: |
| SIFT+CC | 经典几何基线，旋转和尺度稳 | 708 ms，CPU |
| ORB+CC | 低延迟、低内存基线 | 49 ms，CPU |
| FAST+FREAK+CC | 快速二进制配置，观察旋转优势与尺度局限 | 48 ms，CPU |
| SP+LG | 学习型候选，光照下强，GPU 上匹配快 | 77 ms，CUDA |
| SP+SG | 与 LG 共享 SP 特征，考察不同 matcher 在难例中的收益和代价 | 197 ms，CUDA |

KAZE+CC 在 V 组约 **1443 ms、68.81%**，SIFT+CC **708 ms、76.27%**。FAST+BRIEF+CC 更快（36.52 ms），极端旋转为 0/16。FAST+BRISK+CC 旋转也通过 16/16，V 组点估计为 **51.86%、54 ms**，FREAK 为 **57.97%、48 ms**。RootSIFT+LG 是旋转与尺度表现强的备选。主组合保留一个 SIFT 基线和两种共享 SP 的学习 matcher，以便看不同角色。五个主配置代表四类特征。

提取和匹配计时采用 2 次预热、5 次重复、OpenCV 4 线程；联合提取的分支记 joint extraction，经典方法分 detection/description。Part 1 时间边界是提取和匹配，包含两个输入，I/O、模型初始化、RANSAC 和拼接在边界之外。BF 计 matcher 创建和结果整理，学习 matcher 报告同步 forward。CPU 和 CUDA 数字描述这台机器上的实现。描述子存储按 `点数 × 每点字节`，2048 个 ORB 点约 **64 KiB/图**，SuperPoint 约 **2 MiB/图**，仅计描述子数组。

## 6. Part 2 怎样实现

### H 与 RANSAC

把源点写成齐次坐标 `[x,y,1]ᵀ`，乘 `H_a→b`，最后用第三个分量除前两个得到目标像素。H 是 `3×3` 且整体乘任意非零常数得到相同映射，有 8 个自由度。每对点提供两个约束，最小样本需 4 对一般位置的点，源、目标中都避免三点共线。针孔相机下，平面场景或绕同一光心的纯旋转满足全局单应。相机平移加不同深度会出现视差。

RANSAC 的答法是「随机取四对 → 估计 H → 用重投影阈值找支持它的点 → 重复找强共识 → 用内点改进估计」。本项目调用 `cv2.findHomography`，参数是 **3 px、最多 5000 次、confidence 0.995、seed 0**。阈值小会排掉有定位噪声的真匹配，阈值大更容易吸收外点。理想独立采样下，若内点比例为 `w`，一轮抽齐四个内点的概率是 `w⁴`，`N` 轮至少成功一次的概率为 `1−(1−w⁴)^N`。`w=0.5` 时约需 83 轮达到 0.995，`w=0.2` 时约需 3309 轮。这是关于采样的概率。

### 图、画布和融合

1. 彩色图保留给最终输出，灰度用于特征提取。相邻边估计 `H_a→b` 和 `H_c→b`。参考 b 时直接使用它们，`H_b→b = I`。参考 a 时，`H_b→a = inverse(H_a→b)`，`H_c→a = H_b→a × H_c→b`，右边先作用。代码从参考图用 BFS 传播变换，两种参考复用边估计。
2. 把每张图的四角投到参考坐标，取总包围盒，最小坐标向下、最大坐标向上取整。平移 `T` 将最小坐标移到画布原点，实际 warp 矩阵为 `T × H_i→ref`。每张原图直接 warp 一次，避免中间图重复插值。代码会检测退化投影、视界穿过图像、图不连通和画布过大等失败；画布限 4000 万像素、最长边 12000。
3. 彩色像素用双线性 warp，有效掩膜来自单独变换的全 1 图，再排除外缘双线性采样覆盖不完整的像素。原图真正的黑色仍可保留。每个位置用有效图像的加权和除以权重之和。Average 的有效权重为 1。Feather 用像素距各自 mask 边界的距离，越靠边权重越小。无贡献的画布像素留黑。

自己写的是实验协议、候选筛选/评估、特征复用、变换图、画布、mask、融合、诊断和教学 BRIEF。提取、BF、RANSAC 与 warp 调用 OpenCV 或固定版本的预训练组件。正式入口是 `run_part1.py` 和 `run_part2.py`，拼接逻辑可从 `part2_pipeline.py` 跟到 `stitching.py`。[Part 1 入口](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/run_part1.py:19>) · [Part 2 入口](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/run_part2.py:13>) · [拼接流程](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/part2_pipeline.py:387>) · [H 组合及画布](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/stitching.py:43>) · [融合](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/src/stitching.py:133>)

### 对照和运行数量

- GRAF `1→2`、`1→4`，Keble `a→b`、`c→b`，以及 `a/b/c`。前四个是两图任务，各一个参考。三图用中央和第一张两个参考，共 6 个场景-参考设置。主配置 5 个，辅助为 SIFT/ORB/FAST+FREAK 的 Ratio 和 SP+BF CC。`9 × 4 个阈值 × 2 种融合 × 6 = 432` 行，其中 240 主、192 辅助。阈值是 **1/2/3/5 px**，主比较固定 3 px。四种阈值用相同候选匹配，两个参考用相同边估计，两种融合用相同 H、画布和 masks。
- 自己拍的三组是 v2 十字路口、v3 街道、v4 货架。每组三图，同协议 `9×4×2×2=144` 行。原图 1702×1276，统一处理为 1600×1200，阈值单位是处理后像素。v2 是看过结果后选进报告的插图。三组共 432 行，独立新场景仍只有三个。
- GRAF 有 GT，可以算匹配 precision、recall 和角点真值误差。Keble 与手机图用运行成功、内点、拟合残差、参考图占用率、冲突边、同一区域对照和接缝衡量。GT 相关列留空。保存的 CSV 覆盖全部设置，发布包包含有代表性的图片。[场景清单](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/configs/part2_scenes.json>) · [结果库存](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/results/README.md>)

## 7. Part 2 实际发现及现场展示

### GRAF 有 GT，能输出与通过误差阈值是两项检查

| 配置 | 平均 precision | 平均 recall | 平均四角 GT 误差 | H≤5 |
| --- | ---: | ---: | ---: | ---: |
| SIFT+CC | 0.514 | 0.577 | 1.609 px | 2/2 |
| ORB+CC | 0.502 | 0.326 | 3.683 px | 1/2 |
| FAST+FREAK+CC | 0.506 | 0.366 | 0.771 px | 2/2 |
| SP+LG | 0.922 | 0.876 | 1.317 px | 2/2 |
| SP+SG | 0.939 | 0.881 | 0.660 px | 2/2 |

表是 GRAF 两对、RANSAC 3 px 的均值。LG/SG 在匹配指标更高，FREAK 的角点误差仍低于 LG。ORB 在 `1→4` 生成全景、得到 84 个内点，GT 四角误差却是 **6.664 px**。报告图 4 的绿/红线用 GT 分正确与错误，每组最多抽画 40 条，真实计数用全体。

**阈值实验**。LG 从 RANSAC 1 px 放宽到 5 px，GRAF 平均内点 **195.5 → 442**，GT 角点误差 **0.899 → 1.158 px**。SIFT+CC 四个阈值的误差分别为 **4.334、0.716、1.609、0.875 px**。这两对图上的最优点因方法而异，3 px 是统一基线。[GRAF GT 对照图](<D:/桌面/IACV/Assigment1/report_materials/figures/fig04_correspondencias_gt.png>) · [阈值和参考图](<D:/桌面/IACV/Assigment1/report_materials/figures/fig06_limiar_referencia.png>)

**辅助 matcher 对照**。在较难的 GRAF `1→4`、3 px，切换 CC → Ratio 后，SIFT 角点 GT 误差从 2.844 降到 1.691 px，ORB 从 6.664 升到 21.208 px，FREAK 从 1.047 升到 2.689 px。ORB Ratio 的内点自身残差只有 0.749 px。在同一组 SP 特征上，BF+CC、LG、SG 的角点 GT 误差分别是 3.117、2.124、0.789 px。这是具体图对上的证据。样本更大的 matcher 结论看 HPatches V 配对区间。[Part 2 边记录](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/results/part2-v1/part2_edges.csv>)

### Keble 的中心参考、接缝和冲突边

- **参考图**。用 SIFT+CC、3 px 和同样两条边。参考 b 的画布 **1502×671、89.25% 有效**，参考 a 为 **1727×887、73.73% 有效**。换坐标系会改变投影形状与留白。中间参考还缩短最远路径。在这组里有画布与外观证据，绝对误差需要独立对应点。
- **融合**。同一个 SIFT+CC 的中央参考，平均 → feather 的接缝 RGB 跳变 **8.793 → 3.389**，融合前重叠区 RGB MAE 两者均 **7.419**。前者测相邻有效像素在贡献图集合改变处的颜色差，后者测 warp 后各图在重叠处本身的差异。天然图像边缘和曝光也会影响 RGB。看草坪的同区域放大图。[报告图 7](<D:/桌面/IACV/Assigment1/report_materials/figures/fig07_fusao.png>)
- **冲突边**。主图用 `a→b` 和 `c→b`。另外单独估计直接 `c→a`，把它自己的内点用主路径 `c→b→a` 再投影，与匹配的 a 图位置比。SIFT+CC 有 **174** 个内点、自身残差 **0.440 px**、主路径偏差 **0.662 px**，**173/174** 仍在 3 px 内。SP+LG 有 **304** 个内点、自身残差 **1.588 px**、主路径偏差 **647.279 px**，**0/304** 兼容。SP+SG 对应 **280、1.567 px、631.520 px、0/280**。蓝线表示直接边的 RANSAC 共识，每面最多画 40 条。较小的 a/c 共视区域（主图估计约 5.6 万像素，连到 b 的约 22–24 万）和重复建筑纹理解释了可能出现的整组错位。**647 px 衡量两条路径的冲突**，Keble 的真值需要独立标注。[报告图 8](<D:/桌面/IACV/Assigment1/report_materials/figures/fig08_aresta_conflituosa.png>)

### 手机照片的重影和真实运行代价

v2 的远处建筑整体可辨，放大近处灯杆能看到重复轮廓。v3 街道的近灯柱和 v4 货架的包装边缘也有重影。v2 的相邻边平均内点数 SIFT 428、LG 608.5、SG 627.5，仍可见局部伪影。两种融合共享几何，feather 让五种方法的边界颜色跳变从约 **9.47–10.12** 降到 **4.51–5.15**。相机平移时，近处与远处的投影位移不同，一个全局 H 难以同时对齐。运动物体也可能造成重影。这些是现象的合理机制，实验未分别控制。演示时把 v2 中央原图和拼接图的同一裁剪并排，指着灯杆说。[v2 原图与全景](<D:/桌面/IACV/Assigment1/report_materials/figures/fig09_telemovel.png>) · [五种方法的灯杆细节](<D:/桌面/IACV/Assigment1/report_materials/figures/fig09b_telemovel_detalhes.png>) · [v3 街道](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/results/part2-my-photos-v3/panoramas/sift__bf_crosscheck/my_photos_v3/ref1/3px/feather.png>) · [v4 货架](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/results/part2-my-photos-v4/panoramas/sift__bf_crosscheck/my_photos_v4/ref1/3px/feather.png>)

| 完整三图请求，平均融合 | Keble | v2 十字路口 |
| --- | ---: | ---: |
| SIFT+CC | 769 ms | 1680 ms |
| ORB+CC | 372 ms | 777 ms |
| FAST+FREAK+CC | 403 ms | 790 ms |
| SP+LG | 409 ms | 877 ms |
| SP+SG | 410 ms | 1135 ms |

完整请求包含读图、提取、匹配、RANSAC、画布、warp、融合，每次重新算。模型已初始化，评价、额外诊断和写文件在计时外。Keble 单独测的 matcher 阶段 LG/SG 为 **62.7 / 210.9 ms**，完整请求为 **408.9 / 410.0 ms**。两组数字来自独立计时。要归因完整请求的差异，需在同一次请求内逐段计时。经典用 i7-12700H CPU，学习方法用 RTX 3070 Ti Laptop GPU。v2 的 GPU 峰值 allocated 约 1507 MiB，LG/SG reserved 约 1970/1952 MiB，包含常驻资源。速度结论适用于本机、本实现的离散拼接请求。

**老师问怎么改进**。先指出具体弱点，再给一个可验证改进。几何真值不足，就盲标独立共视点并增加场景。近景重影，就比较绕光心转动与平移拍摄，或在足够数据上测试局部 warp。多图链误差可用额外可靠重叠边和全局几何优化。曝光接缝可在固定 H 的对照下测试曝光补偿或多频段融合。对应的限制是 8 张固定合成源图、两序列的 detector 子集、少量真实全景、手机 v2 事后挑作插图，以及设备相关的计时。

## 8. 现场打开什么

| 展示 | 用鼠标指哪里 | 一句话结论 |
| --- | --- | --- |
| [图 2 鲁棒性](<D:/桌面/IACV/Assigment1/report_materials/figures/fig02_robustez.png>) | 左边 I/V 组，右边 rotation 和 scale 两列 | 方法排序跟变换类型有关 |
| [图 3 matcher 对照](<D:/桌面/IACV/Assigment1/report_materials/figures/fig03_correspondencia_custo.png>) | SP 的正向差值与 RootSIFT 跨 0 的区间 | 固定特征后，matcher 的几何收益因特征而异 |
| [图 5 Keble 五种全景](<D:/桌面/IACV/Assigment1/report_materials/figures/fig05_panoramas_keble.png>) | 同一块草坪、步道和立面 | 在同一参考物理区域观察各方法的接缝 |
| [图 8 Keble 冲突边](<D:/桌面/IACV/Assigment1/report_materials/figures/fig08_aresta_conflituosa.png>) | 304、1.588、647.279 三个数字和重复窗户 | 直接边拟合好，和主路径却严重冲突 |
| [图 9 手机近景](<D:/桌面/IACV/Assigment1/report_materials/figures/fig09_telemovel.png>) | 中央原图和全景中的灯杆 | 全图看起来连贯时，局部仍可能重影 |

**可直接展示的 CPU 演示结果**。我在本机用提交版代码跑了 Keble SIFT+CC 三图，约 16 秒，四张图全部生成。两种参考的尺寸和占用率、两种中央融合的接缝数字都复现了报告。[a→b 候选匹配](<D:/桌面/IACV/Assigment1/tmp/defense-demo-keble/matches/sift__bf_crosscheck/d298fdcf7c02__3px/raw.png>) · [a→b RANSAC 内点](<D:/桌面/IACV/Assigment1/tmp/defense-demo-keble/matches/sift__bf_crosscheck/d298fdcf7c02__3px/inliers.png>) · [中央参考 average](<D:/桌面/IACV/Assigment1/tmp/defense-demo-keble/panoramas/sift__bf_crosscheck/keble_abc/ref1/3px/average.png>) · [中央参考 feather](<D:/桌面/IACV/Assigment1/tmp/defense-demo-keble/panoramas/sift__bf_crosscheck/keble_abc/ref1/3px/feather.png>) · [第一张参考 average](<D:/桌面/IACV/Assigment1/tmp/defense-demo-keble/panoramas/sift__bf_crosscheck/keble_abc/ref0/3px/average.png>) · [本次 CSV](<D:/桌面/IACV/Assigment1/tmp/defense-demo-keble/part2_runs.csv>)

老师要现场重跑时，在 PowerShell 复制下段。每次生成新的目录，终端会打开输出文件夹，里面 `panoramas` 有结果，`keypoints` 和 `matches` 有中间图。`ref1` 对应第二张 b，`ref0` 对应第一张 a。

```powershell
Set-Location -LiteralPath 'D:\桌面\IACV\Du_Pombo_Assign#1\Code'
$demoOutput = Join-Path 'D:\桌面\IACV\Assigment1\tmp' ("defense-keble-" + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
& '..\..\Assigment1\.venv\Scripts\python.exe' -B run_part2.py --device cpu --scenes keble_abc --methods sift --no-controls --thresholds 3 --blends average feather --warmup 0 --repetitions 1 --skip-latency --only experiments --output $demoOutput
if ($LASTEXITCODE -eq 0) { Invoke-Item -LiteralPath $demoOutput }
```

完整复现需要 HPatches 全序列和四份预训练权重。提交包带课程图、手机原图、保存的数字与代表图片。README 有依赖和设备配置、模型准备及两个入口的命令。包验证器核对了实验记录数，只报告 PDF 的清单哈希不匹配。ZIP 里的报告和当前解压报告逐字节相同，讲义以这一版本为准。[复现说明](<D:/桌面/IACV/Du_Pombo_Assign%231/Code/README.md>)

## 9. 模拟单独口试

先关掉讲义，按顺序每题讲 20–30 秒。再核对答案里需要的证据。

1. **你们为什么做两个 Part？** 先用有 GT 的图对把局部特征、匹配和几何质量量化，再将选择的配置用于全景，考察阈值、参考与融合。
2. **如果 ORB 更 repeatable，为什么 SIFT 的几何更准？** 定义 repeatability，引用 V 组 `50.86/37.75` 和 `56.61/76.27`，补上描述子、匹配和空间覆盖的作用。
3. **怎么知道收益来自 LightGlue？** 复用 SP 特征比较 CC 和 LG，`+8.14 pp`。普通 SIFT 和 SIFT+LG 还改变提取和归一化，所以另设兼容 RootSIFT BF 对照。
4. **为什么 SIFT+CC 的 precision 下降却更适合你们的 V 组？** 正确匹配绝对数量从 391.3 到 448.7，RANSAC 可以利用额外的几何支持。给 H 的实测差 `+7.80 pp`，I 组方向反过来。
5. **如果 RANSAC 找到 304 个内点，为什么还怀疑它？** 304 是直接边共识。用另一条路径预测同一批对应的位置时平均偏 647 px，0/304 在 3 px 内。窗户重复加上共视面积小能解释冲突。这里的证据层级是多视图一致性。
6. **如果我把第一张当参考，第三张的 H 是什么？** `H_b→a × H_c→b`。同样两条边，变换直接作用在原图一次。报告中的证据是画布和有效占用率变化。
7. **Feather 为什么有效，灯杆为什么还重影？** 改变像素贡献权重，平滑颜色，H 维持原值。引用接缝 `8.79 → 3.39` 和固定的重叠 RGB `7.42`，再谈视差。
8. **如果目标是实时，你选哪个？** 当前 CPU 的 ORB 是完整请求最快，给 Keble 372 ms，同时说 GRAF `1→4` 的 6.664 px。目标设备需要实测完整请求，质量优先时按场景条件选择 SIFT 或学习配置。

**葡语追问句**。

> **Como é que isolaram o efeito do matcher?** Mantivemos os mesmos pontos e descritores e trocámos apenas o método de correspondência. Com SuperPoint, a troca de cross-check por LightGlue aumentou a taxa de homografias corretas em 8,14 pontos percentuais nas mudanças do ponto de vista.
>
> **O que medem os 647 píxeis?** Medem a discrepância média entre as correspondências da ligação direta e a transformação obtida através da imagem central. É um teste de consistência entre caminhos. A validação da geometria em Keble exigiria pontos de controlo independentes.
>
> **O que muda com o feathering?** Mantemos a mesma geometria e alteramos os pesos dos píxeis conforme a distância à fronteira da máscara. Assim, a transição de cor torna-se mais suave. Se os contornos estiverem desalinhados, podem continuar duplicados.

常用词。`pontos de interesse` 关键点 · `descritores locais` 局部描述子 · `correspondências candidatas` 候选匹配 · `mudança do ponto de vista` 视角变化 · `erro de reprojeção` 重投影误差 · `imagem de referência` 参考图 · `máscara de validade` 有效掩膜 · `paralaxe` 视差 · `contornos duplicados` 重影。
