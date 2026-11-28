# 方法说明

`results/` 下默认忽略中间产物与个人日志，仅保留去标识汇总结果用于核查，见 [实验结果汇总](results_summary.md)。

## 1. 人脸检测评估与选型（D0–D5，WIDER FACE val）

### 方法选择理由

- **SCRFD（10G / 0.5G）vs RetinaFace / YuNet**：作业第 4.1 节建议在 RetinaFace 或 SCRFD 间选择并对比轻量检测器。SCRFD 提供同一结构下不同计算预算的成员（10G 与 0.5G），并原生回归 5 个面部关键点，可直接服务后续 5 点对齐而无需额外关键点模型；相比 RetinaFace 更适合在笔记本上做精度–速度权衡。YuNet（OpenCV Zoo，MIT）体积很小，只在 CPU 上运行，作为轻量检测器的对照基线。D4 空闲重测后，CPU 上同等延迟下 SCRFD-0.5G 的 AP 更高，所以无独显时的回退检测器选 SCRFD-0.5G，而不是 YuNet（见下文“纯 CPU 回退”）。
- **输入尺度与工作点**：D1 统一用 640×640 letterbox、候选分数门槛 0.02、NMS 阈值 0.4（YuNet 保留 OpenCV 原生 NMS 且 `top_k=5000`）；应用与 D3/D4 工作点用 score 0.5，在控制误检与维持召回之间折中。

### 实验结果与复核

WIDER FACE 官方验证集（3,226 张图，Easy / Medium / Hard 有效正例分别为 7,211 / 13,319 / 31,958）用作公开检测开发基准，并参与应用检测候选筛选（报告中注明 WIDER val 参与选型）。D0 先在 20 张横竖及多尺度样图上验证本地 ONNX 前处理、解码与 `+1` 像素 NMS 与 InsightFace 上游 `scrfd.py` 的一致性：10G（14,001 个候选）与 0.5G（25,083 个候选）的框与五点最大绝对误差均为 `0.0 px`，最终框最小 IoU 均为 `1.0`（`results/D0/metrics.json`）。

D1 使用 `SCRFD-10G` 全量原始预测（848,099 个框）与上游 `widerface_ref.wider_evaluation` 复核，Easy / Medium / Hard 三个未舍入 AP 绝对差均为 `0.0`（`results/D1/metrics.json`）。与 InsightFace 公布的 PyTorch/mmdet 成绩（NMS 0.45）相比，`SCRFD-0.5G`（Easy 0.9064 / Medium 0.8810 / Hard 0.6821）差异在 0.30 pp 以内；`SCRFD-10G`（Easy 0.9485 / Medium 0.9346 / Hard 0.8128）在 Easy/Medium 低 0.31–0.41 pp、在 Hard 低 1.77 pp，主要源于 ONNX 部署链采用 NMS 0.40（`+1` 面积约定），对密集小脸重叠框抑制更强。

D2（320/480/640 × 三模型）联合 D4（200 张固定样图，score=0.5，预热 50 次、计时 500 次）给出精度–延迟权衡（`results/D2/selection.md`、`results/D2/metrics.json`、`results/D4/metrics.json`）：
- **GPU（RTX 3070 Ti Laptop，CUDA）**：`SCRFD-10G@640` 精度最高（Medium AP 0.9346，Hard AP 0.8128），中位延迟 10.38 ms（p95 11.17 ms）；`SCRFD-10G@480` 中位 6.53 ms（p95 7.15 ms），Medium AP 为 0.9187；`SCRFD-0.5G@640` 中位 6.69 ms（p95 7.44 ms），Medium AP 为 0.8810。按新延迟，`SCRFD-0.5G@640` 在 GPU 上比 `SCRFD-10G@480` 慢 0.16 ms，Medium AP 也更低，因此不在 GPU 帕累托前沿上。GPU 候选取前沿上 Medium AP 最高的 `SCRFD-10G@640` 和 `SCRFD-10G@480`，应用默认用 `SCRFD-10G@640`，在系统场景 4（两人，30 fps）的 GUI 回放中确认窗口 FPS ≥ 25，达不到时改用 `SCRFD-10G@480`；`SCRFD-0.5G@640` 改作 CPU 回退候选，在 CPU 模式下单独实测（`results/D2/selection.md`）。
- **纯 CPU 回退**：`SCRFD-10G@640` 在 CPU 上中位耗时 47.93 ms（20.9 FPS），单检测已低于 25 FPS；`SCRFD-0.5G@640` 为 8.97 ms（111.5 FPS，Medium AP 0.8810），`YuNet@640` 为 9.56 ms（104.6 FPS，Medium AP 0.8376）。两者速度相近，SCRFD-0.5G 的 AP 更高，而且输出与应用相同的五点关键点，因此是无独显时更合适的回退检测器。`SCRFD-10G@480` 的 CPU p95 为 164.93 ms，远高于其中位数 29.43 ms，说明计时中出现过个别长尾，中位数仍可参考。
- **计时条件**：D4 于 2026-11-25 在机器空闲、接通电源时重测，替换了此前在机器负载较高时测得的数字（`results/D4/metrics.json`）。

D3（score=0.5 工作点，39,123 个有效 GT，零有效脸图像数为 0，`results/D3/metrics.json`）显示三者召回率主要受限于极小人脸（`<16 px` 召回 0.0347–0.1170，`>=128 px` 达 0.9281–0.9583）、重度遮挡（0.1038–0.2041）与重度模糊（0.1726–0.2947）。此外，YuNet 在 score=0.5 下的误检较多（整体精确率 0.7799，低于 SCRFD-10G 的 0.9644 和 SCRFD-0.5G 的 0.9618）。

### D5 失败样例逐类图像观察

以下观察基于逐张查看 `results/D5/` 下 12 张可视化图片（`SCRFD-10G@640`，score≥0.5，绿框为有效 GT，红框为预测框，见 `results/D5/metrics.json`）：
- **极小人脸（`small_face_01.jpg`–`small_face_04.jpg`）**：
  - 漏检集中在远景人群或背景行人，原图脸高仅 8–18 px。`small_face_01.jpg`（车祸现场）中，车顶后方两名 8–10 px 的围观者眼鼻纹理几乎不可辨，同一排略大的围观者和救援人员被检出（0.6–0.71）；第三个漏检是戴红色头盔、脸部被头盔和侧转遮挡的救援人员。`small_face_03.jpg`（热气球节）中，画面上部是气球和天空，底部人群头部只有 10–15 px，且多为背向或侧向镜头，8 个标注中只有最前景 1 人被检出（0.72）。
  - 背景人物尺度小、又处于焦外时也会漏检：`small_face_04.jpg` 中前景戴面具的人被检出（0.54），但虚化背景里 11–18 px 的行人全部漏检。`small_face_02.jpg` 中前景五人均被检出，两个漏检是远处 10–11 px 的行人，其中一人紧贴充气人偶的手臂边缘。
- **大偏转与非常规姿态（`large_pose_01.jpg`–`large_pose_04.jpg`）**：
  - 平面内旋转和接近 90° 的侧脸会偏离正立训练样本。`large_pose_01.jpg`（家庭合影）整体是倒置的：被检出的幼儿脸也是倒置的（0.74），说明 SCRFD 对旋转有一定容忍度；漏检的 138 px 儿童脸约旋转 90°，并有运动模糊。另外两张小脸分别被头发和手臂遮挡。`large_pose_02.jpg` 的漏检是暗光派对背景中戴眼镜的男子侧脸，且被图像右边界截断。`large_pose_03.jpg` 是演唱会人群，漏检目标在舞台强光下背光，脸转向舞台，只露出侧面轮廓。
  - 框定义差异也会引起侧脸 IoU 不足：`large_pose_04.jpg` 右上角 84 px 的光头侧脸实际上产生了高分红框（0.72），但预测框仅紧贴眉眼至下颌，而 WIDER GT 绿框包住了整颗光头颅骨，导致 IoU < 0.5 计为漏检。
- **重度遮挡（`heavy_occlusion_01.jpg`–`heavy_occlusion_04.jpg`）**：
  - 当口鼻或双眼中大部特征被前景人体、发丝或帽檐遮挡时，检测置信度会跌破 0.5。例如 `heavy_occlusion_01.jpg`（集会）中 230 px 的后排人脸被前排人物抬起的白色衣袖遮去大半，只露出一只眼和部分额头；`heavy_occlusion_02.jpg`（游行）中 92 px 目标的双眼与鼻梁被密集脏辫覆盖；`heavy_occlusion_04.jpg`（家庭照）中 161 px 成年人背身戴黑色鸭舌帽，仅侧面下颌与耳廓可见。
  - 个别 WIDER 标注本身属于非自然场景：`heavy_occlusion_03.jpg` 是一张带光束叠层的海报拼贴，352 px 的漏检框只包含融入蓝色抽象背景的半透明眼部条带，缺少下半脸结构。图中三名网球运动员均被检出；另一个漏检是右下角插图里很小的背景人物。

---

## 2. 五点对齐与属性模型骨干选择

### 方法选择理由

- **5 点相似变换对齐 vs 不对齐框裁剪**：ArcFace 与自训 B2/E1 均采用基于双眼、鼻尖、双嘴角的最小二乘相似变换（Umeyama，无剪切与纵横比畸变），统一尺度与平面内滚转角。ArcFace 用 112×112（`margin=0`）以匹配其预训练模板；B2/E1 用 224×224（`margin=0.25`）保留额头、下颌及发际线上下文，对外观年龄和表情更有利。A1 消融（5 点对齐 vs 正方形框裁剪）待采集志愿者素材后在身份数据上实测量化；现阶段为设计取舍，依据是上游 ArcFace 预处理约定与已知变换恢复单测（误差 `<1e-4`）。
- **骨干选择（MobileNetV3-Large vs 更大 CNN / ViT）**：本项目是设计取舍，约束来自两点：① 实时性要求：在 RTX 3070 Ti Laptop 上需同帧运行检测、ArcFace、年龄性别和表情四个网络，多张脸同框时单模型推理预算紧，MobileNetV3-Large 参数量约 5.5M，支持动态 batch；在空闲同会话 6 张脸静图（1280×720）无窗口性能对比的变体 C 中（`results/perf_ab/metrics.json`，3 次重复中位数，B2 与 E1 共用一次 224×224 对齐裁剪且裁剪耗时计入年龄性别阶段），批量处理 6 张人脸的年龄性别与表情中位耗时分别为 7.29 ms 与 4.39 ms；② 数据规模：UTKFace 训练集 15,060 张、AffectNet 去重训练集 32,984 张，使用 torchvision ImageNet 预训练的轻量 CNN 可降低小数据集过拟合风险并缩短单轮训练时间（每轮约 24–60 s）。ConvNeXt-Tiny 等更大骨干列为补做项。

---

## 3. 外观年龄与数据集定义性别标签（P2，UTKFace）

### 方法选择理由

- **连续 L1 回归（`B2_regression`）vs 9 段分类（`B2_groups`）**：在相同主干、划分、增强与种子（`seed=42`）下，UTKFace 保留测试集（`results/P2_test/metrics.json`）实测表明，连续 L1 回归测试 MAE（4.75 岁）低于 9 段分类（5.57 岁），80% 不确定区间平均宽度更窄（14.90 vs 17.21 岁），且性别标签 Macro-F1 更高（0.9589 vs 0.9487）。9 段分类将连续年龄量化到各段训练中位数（`[1, 5, 16, 26, 34, 44, 54, 63, 79]`），在 40 岁以上宽区间内引入量化误差且第 4 轮即触发早停。因此选定 `B2_regression` 作为应用模型。

### 训练与测试结果

所有 UTKFace 样本均经同一离线检测链（`SCRFD-10G@640`，`score=0.5`，`NMS=0.4`）做 5 点相似变换对齐至 224×224（`margin=0.25`，黑边均值 4.7%），在去重后的分层划分上执行：训练集 15,060/15,999 匹配、验证集 3,210/3,430 匹配（93.6%）、测试集 3,243/3,426 匹配（94.7%）（`results/splits/utkface_metrics.json`、`results/P2_test/metrics.json`）。

- **`B2_regression`**（年龄 L1 权重 0.1 + 性别 BCE 权重 1.0）：第 27/30 轮达到最优验证缓存 MAE 4.86 岁（RMSE 7.01 岁），性别 Macro-F1 0.9514；导出动态 batch ONNX（`models/b2_regression.onnx`），PyTorch 与 ORT 在 `batch=1/2` 上最大绝对差 `<= 7.63e-6`（`results/B2_regression/val_metrics.json`）。
- **`B2_groups`**（9 段 CE 权重 1.0 + 性别 BCE 权重 1.0）：第 4/9 轮早停，验证缓存 MAE 5.67 岁（RMSE 8.33 岁），性别 Macro-F1 0.9395；ONNX 最大绝对差 `<= 7.03e-6`（`results/B2_groups/val_metrics.json`）。

冻结配置 `configs/frozen/p2_age_gender.toml` 在 UTKFace 保留测试集（3,243 张有效匹配脸）上的对比结果（`results/P2_test/metrics.json`）：

| 模型 | 验证 MAE / RMSE（岁） | 测试 MAE / RMSE（岁） | `q`（val，岁） / 测试覆盖率 / 平均宽度 | 测试性别 Acc / Macro-F1 | 选择性性别（`τ_g` / 接受率 / 接受准确率） |
| --- | ---: | ---: | --- | ---: | --- |
| `B0_genderage`（预训练） | 9.36 / 12.55 | 9.31 / 12.44 | 15.32 / 80.9% / 29.93 岁 | 0.9007 / 0.9006 | 0.9521 / 85.6% / 94.6% |
| `B2_regression`（自训，选用） | 4.83 / 6.97 | 4.75 / 6.78 | 7.75 / 81.8% / 14.90 岁 | 0.9590 / 0.9589 | 0.5049 / 100.0% / 95.9% |
| `B2_groups`（自训，9 段） | 5.62 / 8.29 | 5.57 / 8.23 | 9.00 / 82.1% / 17.21 岁 | 0.9488 / 0.9487 | 0.6453 / 96.7% / 96.0% |

### 两组验证阈值的来源差异与选择性拒识局限

- **离线测试表与应用配置 `app.toml` 的微小数值差异**：上表 `B2_regression` 的验证 `q=7.7485`、`τ_g=0.5049` 来自 `results/P2_test/metrics.json`（离线缓存流程，读取已存关键点并批量推理）；`configs/app.toml` 中绑定的 `q=7.7503`、`τ_g=0.5035` 来自 `results/v2/utkface_b2/metrics.json`（应用流程 `calibrate_v2.py`，直接读原图逐张检测对齐并推理）。两者均只在 UTKFace 验证集（3,210 张匹配样本）上拟合，因单张与批量浮点舍入存在约 0.002 以内的微小差异。
- **`B2_regression` 性别阈值退化至 0.5 附近的局限**：在 `results/v2/utkface_b2/metrics.json` 中，`B2_regression` 全量验证性别准确率为 `3,051/3,210 = 95.05%`（错误率 4.95% ≤ 5%）。按设计规则“取满足接受错误率 ≤ 5% 的最小阈值”时，`τ_g` 退化到验证集最低最大概率 `0.5035`，接受 3,210/3,210（测试集接受 3,242/3,243 = 99.97%）。因此按当前 5% 错误率口径，界面上的性别 `uncertain` 几乎不会触发，选择性拒识在该模型上基本不起作用。这是口径与模型精度交互产生的局限（本报告保留按规则拟合的原阈值不作事后修改）。`results/P2_test/gender_risk_coverage.png` 的测试集风险–覆盖曲线只用于描述错误率随覆盖率下降的趋势，不用于选阈值。为此在 UTKFace 验证集上比较了 1%–5% 的错误率目标（`experiments/threshold_sensitivity.py`，`results/threshold_sensitivity/metrics.json`）：每收紧 1 个百分点约少 35 个被接受错误，但多拒的人脸依次为 101、137、182、471 张。应用改用 ≤3% 目标（`τ_g = 0.9891`，验证集接受 2,972/3,210，被接受错误 89），写入 `configs/app.toml`。

### 分年龄段、人群差异与成像条件分析

1. **分年龄段表现**：`B0_genderage` 在儿童与青少年组误差较高（3–9 岁 MAE 18.76 岁，10–19 岁 15.79 岁），`B2_regression` 将 0–2 岁降至 0.85 岁、3–9 岁降至 2.74 岁；高龄段（70+）外观个体差异大，仍为最高误差组（8.38 岁）（`results/P2_test/metrics.json`）。
2. **人口分组差异（公平性分析）**：在数据集定义的性别标签上，三模型在 `Asian` 分组的测试准确率均低于其他族裔：`B0` 0.8357、`B2_regression` 0.9067、`B2_groups` 0.9148（其余族裔 `B2_regression` 为 0.9609–0.9731，`results/P2_test/metrics.json`）。按年龄组交叉统计，`B2_regression` 在 0–2 岁婴幼儿组的性别准确率仅为 0.7500（成年组 20–69 岁为 0.9643–0.9942）。直接统计 `results/splits/utkface.csv` 中 `split=test` 全部行各族裔（编码 0 White、1 Black、2 Asian、3 Indian、4 Others）里 `age <= 2` 的占比，结果为：`Asian` **21.9%**（115/524）、`Others` **17.9%**（42/235）、`Indian` **5.6%**（33/587）、`White` **4.5%**（65/1,451）、`Black` **0.8%**（5/629）。`Asian` 子集包含高比例婴幼儿，而婴幼儿外貌性别线索本身较弱且标注歧义高，是该组性别准确率偏低的重要结构原因。
3. **成像条件**：按验证集四分位分箱统计测试 MAE（`results/P2_test/metrics.json`），`B2_regression` 在人脸高度（4.50–5.03 岁）与五点偏航代理（4.63–4.87 岁）上波动较小，在暗光（亮度 `<89.62`：MAE 4.98 岁 vs 亮光 `>=138.80`：4.26 岁）与模糊图（Laplacian 方差 `<48.62`：MAE 5.09 岁 vs 其余分箱 4.57–4.71 岁）上误差略有上升。
4. **标注与任务边界**：输出仅为基于面部外观的**外观年龄（apparent age）**和**数据集定义的二分类性别标签（dataset-defined gender label）**，不代表真实生理年龄或个人性别认同；UTKFace 缺少身份标签，去重无法按人划分，且原图单脸检出规则会跳过多人合影。

---

## 4. 面部表情（P3，AffectNet & BTFER）

### 分区、去重与紧裁剪补边

本项目沿用 [AffectNet Aligned](https://www.kaggle.com/datasets/yakhyokhuja/affectnetaligned) 发布包的 train、val、test。筛选七类（排除 `contempt`）并按优先级 `AffectNet test → BTFER → AffectNet val → AffectNet train` 做 SHA1 与 pHash（汉明距离 ≤ 4）跨区去重后，保留样本为 AffectNet train 32,984、val 691、test 2,799、BTFER 2,100（`results/splits/expression_metrics.json`）。发布包为重新对齐的 AffectNet 子集，图片已改名，分区无法追溯到官方划分；库内分数只在相同划分与指标下比较。

因 AffectNet Aligned（112×112）与 BTFER 均为紧裁剪人脸图，先在去重后的 AffectNet val（691 张）上用 `SCRFD-10G@640`（score=0.5，NMS=0.4）对比四档每侧补黑边比例，要求仅检出一张脸且框中心落在原图内（`results/C_pad_select/metrics.json`）：

| 每侧补边 | 单脸匹配 | 匹配率 | 零脸 | 多脸 | 平均检测分数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25% | 141/691 | 20.4% | 549 | 1 | 0.6129 |
| 50% | 691/691 | 100.0% | 0 | 0 | 0.8058 |
| 75% | 690/691 | 99.9% | 0 | 1 | 0.8579 |
| 100% | 690/691 | 99.9% | 0 | 1 | 0.8263 |

按匹配率最高、并列取较小比例选定 50%（写入 [属性裁剪配置](../configs/attribute_crop.toml)），用于 AffectNet 与 BTFER 的离线缓存、测试和应用配置验证；原始场景图与摄像头帧直接检测不补边。

### 方法选择理由（验证集消融与补边方式对比）

在 AffectNet 训练集（`MobileNetV3-Large`，`seed=42`，10 轮，label smoothing 0.1）上仅在验证集缓存（691 张，每类 95–100 张）比较两项设计选择（`results/E1_weighted/val_metrics.json`、`results/E1_unweighted/val_metrics.json`、`results/E1_weighted_rep/val_metrics.json`）：
- **类别反频加权 vs 去权重**：训练集中样本最少的 `disgust`（3,624 张）权重 1.2855，其余六类（4,680–4,988 张）权重 0.9339–0.9954。`E1_weighted` 验证 Macro-F1 为 **0.6167**（BalAcc 0.6187，80% 覆盖接受错误率 31.1%），`E1_unweighted` 为 **0.6125**（BalAcc 0.6141，接受错误率 31.8%）。两者在 691 张验证集上差 0.42 pp（约 3 张图差异，宜视为观察值），其中加权版对 `fear`（召回 0.5474 vs 0.4842）与 `sad`（0.6700 vs 0.6200）表现略均衡，因此保留逆频加权。
- **常数零填充（`BORDER_CONSTANT=0`）vs 边缘复制填充（`BORDER_REPLICATE`）**：AffectNet 112×112 紧裁剪对齐到 224×224（`margin=0.25`）后画布边缘填充占比较高（均值 61.7%；真实摄像头画面人脸在内部不触发填充）。`BORDER_CONSTANT=0` 验证 Macro-F1 为 **0.6167**，高于 `BORDER_REPLICATE` 的 **0.6043**（后者第 6 轮即见顶过拟合且 `disgust` 召回跌至 0.4242）。因此保持常数零填充并与应用推理一致，导出 `models/e1_mobilenetv3.onnx`（ONNX 与 PyTorch 在 `batch=1/2` 上最大绝对差 `<= 5.72e-6`）。

### 正式库内与零微调跨库测试结果

`E0_ferplus` 在 FER+（48×48 灰度 FER2013）上训练，先在 AffectNet val 上做调参诊断：`τ_e=0.6195` 下接受 553/691，接受错误率 58.6%，423/691 被判为 `neutral`（`results/v2/affectnet_pad_selected/metrics.json`、`results/P3_test/metrics.json`）。冻结配置 `configs/frozen/p3_expression.toml` 直接从原始图像做检测对齐和 ONNX 推理（避免缓存 JPEG 二次压缩），在 AffectNet val 上标定 `E1` 阈值为 `τ_e=0.4812`（与应用配置验证 `results/v2/affectnet_e1/metrics.json` 的 `0.4812` 一致，接受 553/691 = 80.0%，接受错误率 32.9%）。正式测试结果（`results/P3_test/metrics.json`）：

| 评测集 | 模型 | 匹配 / 总数（回退） | Acc | Balanced Acc | Macro-F1 | `@τ_e` 接受率 / 接受错误率 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| AffectNet test（库内） | `E0_ferplus` | 2,799/2,799（0） | 0.3783 | 0.3783 | 0.3477 | 76.4% / 58.7% |
| AffectNet test（库内） | `E1_mobilenetv3` | 2,799/2,799（0） | 0.5884 | 0.5884 | 0.5870 | 78.7% / 35.2% |
| BTFER（跨库零微调） | `E0_ferplus` | 2,099/2,100（1） | 0.5533 | 0.5533 | 0.5068 | 75.7% / 37.3% |
| BTFER（跨库零微调） | `E1_mobilenetv3` | 2,099/2,100（1） | 0.6167 | 0.6167 | 0.6160 | 81.0% / 31.9% |

1. **类别平衡与 Accuracy ≈ Balanced Accuracy**：AffectNet test 每类 400 张（`surprise` 399 张，共 2,799 张），BTFER 七类各 300 张（共 2,100 张，`results/splits/expression_metrics.json`、`results/P3_test/metrics.json`）。因两个测试集按类均衡，Accuracy 与 Balanced Accuracy 数值几乎相同。
2. **缓解 `neutral` 偏置及相应代价**：在 AffectNet test 上，`E0_ferplus` 将 1,695/2,799（60.6%）的样本预测为 `neutral`，导致 `disgust` 召回仅 0.0800、`fear` 仅 0.1100；`E1_mobilenetv3` 将 `neutral` 预测占比降至 464/2,799（16.6%，接近真实占比 14.3%），Macro-F1 提高 0.2393，七类召回均在 0.4650–0.8500 之间；在零微调跨库测试 BTFER 上 Macro-F1 提高 0.1092（七类召回 0.4933–0.8300）。其代价是 `neutral` 召回率相应下降：AffectNet test 上 `E1` 的 `neutral` 召回为 **0.5675**（`E0` 为 0.9675），BTFER 上为 **0.5733**（`E0` 为 0.9433）（`results/P3_test/metrics.json`）。
3. **主要混淆与效度边界**：`E1` 在两套测试集上的高频错分均集中在面部动作单元重叠的类别对：`fear ↔ surprise`（AffectNet 71+66 例，BTFER 58+38 例）、`anger ↔ disgust`（AffectNet 57+56 例，BTFER 55+20 例）以及弱强度表情 `sad / anger → neutral`（`results/P3_test/metrics.json`）。模型输出仅表示可见面部构型对应的**面部表情（facial expression）**，不是对个体真实内在心理状态的测量。

---

## 5. 身份识别、模板与定阈规则（方法选择理由）

正式身份评估（手机照片上的测试与 A1，见 `implementation_design.md` 第 7 节）需在收到志愿者照片后补充，以下记录当前实现中的设计取舍：

- **手机照片 vs 应用内录制视频会话**：作业要求每人在不同表情、姿态和光照下采集多张注册图像。照片由志愿者自己拍，按 `enroll/`、`val/`、`test/` 文件夹分开，不需要约多次录像；原先的 S1/S2/S3 三段视频对志愿者负担过大。代价是手机照片比笔记本摄像头清晰，识别结果可能偏乐观，因此摄像头下的识别由系统场景 4、5 补充验证。

- **嵌入模型（ArcFace `w600k_mbf`）**：MobileFaceNet 架构在笔记本上推理开销低（空闲同会话 6 张脸静图性能对比变体 C 中对齐+嵌入中位 3.91 ms，`results/perf_ab/metrics.json`），适合作业 20 人以内的小图库检索；`w600k_r50` 列为补做。
- **单人均值模板 vs 多模板保留**：注册阶段按间隔 ≥0.5 s（摄像头默认 1.0 s 并带姿态提示）采集 5 帧，对 5 个单位嵌入取均值并再次 L2 归一化，每人只保存 1 个 512 维向量（`gallery/templates.sqlite3`）。这是面向小图库与隐私最小化的设计取舍：单次矩阵向量乘即可完成匹配，对单帧微小姿态或光照噪声起平滑作用，且不留存逐帧特征或原始人脸照片；多模板取最大相似度方案列为补做。
- **`τ = (b + c) / 2` 定阈规则 vs 固定 FAR 工作点**：作业要求用独立验证样本标定阈值且不得在看测试集后调阈。在只有少数同意参与的志愿者的课程设置下，未注册者的验证照片仅数十张，无法可靠估计极低尾部误接收率（如 $10^{-4}$）对应的分位数。`τ = (b + c) / 2` 取未注册探针与认错样本的最高分 `b`、以及高于 `b` 的正确匹配最低分 `c` 的中点，在验证照片上优先满足零误接收与零认错的同时最大化边界余量；无分离间隙（找不到 `c`）时报错拒写，避免静默产出不可靠阈值。
- **1:N 规模影响与临时阈值标记**：在 1:N 开集匹配中，每个未注册人脸需与全部 N 个模板比较，最大相似度随 N 增大而上升，因此误接收概率随图库规模增加。图库少于 20 人时将其作为近似，正式评估时需记录定阈时的图库规模，并在规模或光照/摄像头明显变化时重定阈。未定阈时默认 `default_tau = 0.40` 仅作开发阶段偏向拒识的保守预览值，界面以琥珀色背景与 `<name> (default τ)`（状态 `provisional`）区分于经验证照片定阈的绿色 `confirmed` 标签。

---

## 6. 系统稳定性与逐帧处理权衡（Stage 2 要求）

作业第 1 节与第 9 节同时提出两项约束：Stage 2 要求评估并关注输出稳定性，但作业第 1 节明确排除人脸跟踪与跨帧身份关联。因此本系统**不做跨帧标签平滑、卡尔曼滤波或 ID 追踪**，每帧独立执行检测、对齐与属性推理，通过以下三项机制在逐帧约束下控制输出抖动：
1. **固定几何预处理**：统一使用 5 点相似变换对齐（`margin=0` 用于识别，`margin=0.25` 用于 B2/E1），减少边界框轻微抖动带来的尺度与角度漂移。
2. **逐帧不确定度与区间表示**：外观年龄显示下界截零的 80% 验证区间 `[max(0, round(a−q)), max(low, round(a+q))]`，性别标签与面部表情使用验证集置信度阈值（`τ_g`、`τ_e`），低置信帧输出 `uncertain` 而非强行跳变。
3. **整帧步长降频与量化稳定性评估**：`frame_step`（1/2/3）仅在整帧层面跳帧并保持上一完整画面及框，避免新画面套旧框。单人定常片段上的标签每秒翻转率、外观年龄点估计标准差（`ddof=0`）、区间端点变化率及漏检/缺失计数由 `experiments/output_stability.py` 按媒体时间计算，使用系统场景 1 的前 10 s（只有一人、坐着不动），录制场景后填入实测数值。
