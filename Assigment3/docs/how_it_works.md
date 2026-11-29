# 项目实现说明

应用目前有三层功能。V1 注册和识别身份，V2 加上 apparent age（外观年龄）、dataset-defined gender label（数据集定义的性别标签）和 facial expression（面部表情），V3 加上图形界面、回放日志和性能读数。默认配置 `configs/app.toml` 用 SCRFD-10G、ArcFace `w600k_mbf`、自训 `B2_regression` 和自训 `E1`；`configs/app_pretrained.toml` 用预训练的 genderage 和 FERPlus。下文第 6、7 节以预训练基线说明接口，自训模型的接口见第 3 节。文中的 `results/` 路径指本地已有结果，由对应命令生成。 [configs/app.toml:1](../configs/app.toml#L1) · [app.py:840](../app.py#L840)

## 1. 一帧怎么走完

**做什么**　从摄像头或本地视频读入一帧，给每张检测到的脸生成对应的结果，再显示和记录。

```mermaid
flowchart LR
    S["摄像头 / 本地视频"]
    subgraph W["后台工作线程"]
        R["FrameSource<br/>读取图像、帧号和时间"] --> P{"该帧要处理吗？"}
        P -->|"处理"| D["SCRFD 检测一次<br/>框、分数、五点"]
        D --> I["身份：112 对齐、ArcFace、图库匹配"]
        D --> A["外观年龄和性别标签：B2_regression"]
        D --> E["面部表情：E1"]
        I --> F["按检测顺序写回每张脸"]
        A --> F
        E --> F
        F --> O["叠加框和标签"]
        F --> J["可选 JSONL 日志"]
        P -->|"跳过"| J
        C["注册、定阈和图库操作"]
    end
    subgraph T["Tk 主线程"]
        U["输入源、按钮和开关"]
        V["Pillow 转图并提交到视频区"]
        Y["逐段录像同意弹窗"]
        B["底部状态栏"]
    end
    subgraph M["资源监控线程"]
        X["每秒采样进程和 GPU"]
    end
    S --> R
    U --> R
    U --> C
    C -->|"请求确认"| Y
    Y -->|"同意 / 拒绝"| C
    O --> Q["最新画面信箱（1 帧）"] --> V
    V --> B
    V -. 显示时间 .-> J
    X --> B
```

**怎么做**　`FrameSource` 产出 BGR 图像、帧号和时间。`FramePipeline.process` 给三个分支共用同一份检测列表。分支各自裁剪，结果按同帧的检测索引写回 `FaceResult`。支持批量的属性模型把同帧人脸一起送入模型，固定 batch=1 的模型逐脸运行。镜像只用于预览，主画面、框、五点和对齐小窗一起翻转。 [src/video.py:65](../src/video.py#L65) · [src/pipeline.py:227](../src/pipeline.py#L227) · [src/attributes/models.py:136](../src/attributes/models.py#L136) · [src/overlay.py:26](../src/overlay.py#L26)

**为什么**　共用检测少算两遍，也让三组标签从同一个框出发。同帧批量省掉多次调用模型的开销。跨帧关联需要保存人脸状态，会违反作业逐帧处理的要求。 [implementation_design.md:39](implementation_design.md#L39)

## 2. 人脸检测

**做什么**　输出每张脸的框、分数和五点。默认 SCRFD-10G 使用 **640×640** 输入，检测分数门槛 **0.5**，NMS IoU 门槛 **0.4**。 [configs/app.toml:5](../configs/app.toml#L5)

**怎么做**

1. **预处理。** 长边缩放到 640，短边截断到整数。放在黑色画布左上角，右侧或下侧留黑。BGR 转 RGB，生成 FP32 NCHW 张量，归一化为 `(像素−127.5)/128`。 [src/detection.py:36](../src/detection.py#L36) · [src/detection.py:106](../src/detection.py#L106)
2. **解码。** stride 取 8、16、32，每个网格点有两个 anchor。先筛分数。四个框边距离乘 stride 后在 anchor 中心加减，五点偏移量乘 stride 后加回中心。框和点统一除以实际高度缩放比，回到原图坐标。 [src/detection.py:98](../src/detection.py#L98) · [src/detection.py:112](../src/detection.py#L112) · [src/detection.py:138](../src/detection.py#L138)
3. **NMS。** 从高分框开始保留，抑制和它的 IoU 大于 0.4 的框。框和交集的宽高计算使用包含端点的 `+1` 约定。 [src/detection.py:49](../src/detection.py#L49)

**为什么**　等比缩放保留脸部比例，直接拉伸到方图会改变几何形状。高度缩放比和 `+1` 跟固定的 SCRFD 参照实现一致，改用其他口径会改变小框的位置或 NMS 结果。`LETTERBOX_VERSION=2` 表示缩放和补边口径，SCRFD 的 `POSTPROCESS_VERSION=2` 表示解码、回映和 NMS 口径。改变行为时应更新版本号，它们参与阈值的配置签名。 [src/detection.py:26](../src/detection.py#L26) · [src/detection.py:85](../src/detection.py#L85) · [src/detection.py:199](../src/detection.py#L199)

**D0 验证。** 在 CPU 上用 **20 张** WIDER val 图，比对输入张量、共享 ONNX 输出的 NMS 前候选和最终框，另有小框手算的 NMS 对照。10G 与 0.5G 在候选分数门槛 0.02 下分别有 **14,001** 和 **25,083** 个候选，两款的框和五点最大误差均为 **0 px**。按应用门槛 0.5 对比的最终框最小 IoU 均为 **1.0**，未匹配框和最大分数差均为 **0**。数字来自 `results/D0/metrics.json`。WIDER AP、分辨率与延迟的权衡见 `results/D1`–`results/D4` 和 `docs/method_notes.md` 第 1 节；最终检测配置由场景 4（两人）的无窗口吞吐确认：3 次回放中位 48.5 帧/s，高于 25，保留 `SCRFD-10G@640`（`results/system_tests/20261128_222758/profile_scene4/`）。 [experiments/check_scrfd.py:57](../experiments/check_scrfd.py#L57) · [experiments/check_scrfd.py:98](../experiments/check_scrfd.py#L98)

## 3. 五点对齐

**做什么**　把双眼、鼻尖和两侧嘴角放到模型预期的位置，统一脸在裁剪中的大小和朝向。

**怎么做**　最小二乘拟合相似变换 `sR x + t`。先将两组点各自中心化，用 SVD 求旋转 `R` 和统一缩放 `s`，限制旋转不产生反射，再用两组中心求平移 `t`。用 `warpAffine` 从原图取出裁剪，越界补黑。 [src/alignment.py:25](../src/alignment.py#L25) · [src/alignment.py:57](../src/alignment.py#L57)

| 用途 | 对齐口径 |
| --- | --- |
| ArcFace 和对齐小窗 | **112×112**，`margin=0`，直接使用 ArcFace 五点模板。 [src/recognition.py:14](../src/recognition.py#L14) |
| B2 / E1 自训模型的加载接口 | **224×224**，`margin=0.25`。把放大的目标模板向中心收缩到原宽高的 75%，让脸周围留出空间。裁剪用 RGB、0–1 像素和 ImageNet 归一化。 [src/alignment.py:32](../src/alignment.py#L32) · [src/attributes/models.py:69](../src/attributes/models.py#L69) |

**为什么**　只按框裁剪无法校正平面内倾斜，一般仿射则允许剪切和横纵比例变化。相似变换保留五点之间的几何比例。genderage 和 FERPlus 仍按各自预训练接口使用框裁剪。B2 回归、B2 分组和 E1 已训练并导出（`results/B2_*`、`results/E1_*`），两个属性模型都启用时共用同一张 224×224 对齐裁剪。 [src/attributes/models.py:184](../src/attributes/models.py#L184) · [src/attributes/models.py:251](../src/attributes/models.py#L251)

## 4. 身份识别（V1）

**做什么**　为同意参与的人保存一个模板。实时画面里先找最高相似度，再决定是否显示姓名。

**怎么做**

- **注册。** 检查名字和同名替换选项，取得同意后按源时间取最先满足条件的 **5 帧**。每帧恰好检出一张脸并得到有效嵌入。摄像头先倒计时 **2 s**，再按约 **1 s** 间隔采样并给出姿态提示，人脸短边须 ≥ **56 px**；视频相邻入选间隔至少 **0.5 s**。视频用媒体时间，摄像头用收到帧的单调时间。GUI 会显示 `Collected k/5` 和单脸警告，未收满或取消时不写模板。正式评估的图库不走这一步，而由手机照片生成（第 14 节“正式评估”），规则相同。 [app.py:160](../app.py#L160) · [app.py:216](../app.py#L216) · [app.py:296](../app.py#L296)
- **模板。** ArcFace 用 112 对齐图、RGB FP32 和 `(像素−127.5)/127.5`，输出 **512 维**单位向量。5 份向量取均值后再做 L2 归一化。`gallery/templates.sqlite3` 保存名字或别名、均值模板、编码器签名和修订号，最多 **19 人**。同名覆盖需 GUI 确认或 CLI 的 `--replace`，写库时再检查一次。 [src/recognition.py:14](../src/recognition.py#L14) · [src/recognition.py:65](../src/recognition.py#L65) · [src/gallery.py:16](../src/gallery.py#L16) · [src/gallery.py:88](../src/gallery.py#L88)
- **匹配和阈值。** 用单位向量点积算余弦相似度，取 top-1，最高分 ≥ τ 显示姓名，否则显示 `Unknown`。没有为当前识别配置和当前图库定过阈时，τ 取 `recognition.default_tau`，默认 **0.40**。可选的定阈用独立于注册的已注册者和未注册者单人验证视频定阈，按媒体时间每隔至少 0.5 s 取一个探针。`b` 是未注册者最高分和认错名字的最高分中的最大值。`c` 是正确匹配且高于 `b` 的最低分。取 **τ = (b+c)/2**，浮点中点舍入到 `b` 时用 `c`。缺有效未注册探针或找不到 `c` 时，报错且不写新阈值。 [src/gallery.py:52](../src/gallery.py#L52) · [app.py:694](../app.py#L694) · [app.py:769](../app.py#L769) · [src/recognition.py:96](../src/recognition.py#L96)

| 逐脸结果 | 出现条件 |
| --- | --- |
| 姓名（`confirmed`） | 嵌入有效，最高分 ≥ 经验证照片（或 `calibrate`）定出且与当前配置和图库相配的 τ。 |
| `<name> (default τ)`（`provisional`） | 嵌入有效，当前配置或当前图库未定阈（包括定阈后又注册、替换或删除了人），最高分 ≥ 默认 τ（仅作开发预览）。 |
| `Unknown` | 图库为空、未提取到有效嵌入或分数低于 τ。 |

应用先判断图库与阈值状态，再逐脸比较分数。有最高分时可在标签旁看 `ID sim`。当前配置有 `[identity_calibration]` 段：**τ = 0.3978**，由志愿者照片的验证集拟合，并与图库版本绑定。没有这一段，或者图库、识别配置变了，就退回默认 **τ = 0.40**，状态栏显示 `Default threshold 0.400`。 [app.py:401](../app.py#L401) · [app.py:460](../app.py#L460) · [src/recognition.py:116](../src/recognition.py#L116) · [configs/app.toml:19](../configs/app.toml#L19)

**为什么**　间隔取样比连取五帧更容易包含轻微的姿态变化。小图库用每人一个均值模板即可做余弦比较，省去存下每份嵌入和原图。只看 top-1 会为未注册者也选一个名字，所以必须有阈值。阈值取决于检测、对齐和嵌入配置，在 1:N 开集识别中也取决于图库：每增减一个人都会改变误接收行为，定阈后新注册的人也从未作为验证探针出现，所以 τ 与图库版本绑定，图库一变就回到默认 τ。默认值 0.40 是开发阶段偏向拒识的保守默认值，命中结果以 `(default τ)` 区分于已验证阈值，必须用独立探针替换：开发时用 `calibrate` 和独立验证片段，正式评估用 `experiments.identity_photos --apply` 和验证照片。用独立探针找分数边界，可以在这批有效验证探针上避免误接收和认错。

## 5. 摄像头采集定阈

**做什么**　在同一个应用中采集独立验证视频，然后用第 4 节的文件定阈流程求 τ。每位参与者逐段单独入镜。这是开发和快速试用的定阈方式；正式评估的 τ 由验证照片定出（第 14 节“正式评估”）。

**怎么做**

1. GUI 点 **Calibrate**，默认全选已注册者，默认 **1** 位未注册者、每段 **15 s**、倒计时 **3 s**。它使用工具栏的摄像头编号，即便此前选的是视频文件。CLI 用 `--capture-known` 和 `--capture-unknown`，在打开摄像头前检查已注册姓名。每段前分别弹窗确认，CLI 则输入 `yes`。 [src/gui.py:240](../src/gui.py#L240) · [src/gui.py:1153](../src/gui.py#L1153) · [src/gui_controller.py:180](../src/gui_controller.py#L180) · [app.py:703](../app.py#L703) · [src/calibration_capture.py:434](../src/calibration_capture.py#L434)
2. 预览镜像显示当前段落、倒计时、已录秒数、人脸数和单脸警告。写入 MP4 的是未镜像、未叠加的摄像头帧。固定 **15 fps**，在每个输出时点取当时最近收到的帧，掉帧就重复，采得更快就丢掉多余帧。默认 15 秒写 **225 帧**。写完重新解码，核对分辨率、帧率、帧数及对应时长。打开写入器失败或验读不符会报错。 [src/calibration_capture.py:27](../src/calibration_capture.py#L27) · [src/calibration_capture.py:33](../src/calibration_capture.py#L33) · [src/calibration_capture.py:184](../src/calibration_capture.py#L184) · [src/calibration_capture.py:224](../src/calibration_capture.py#L224)
3. 每次新建 `data/identity/calib_YYYYmmdd_HHMMSS/`，重名加后缀。`session.json` 记录会话状态、创建时间、摄像头编号、帧率、分辨率、计划时长和倒计时设置。每个完成片段记录文件名、角色、已注册别名、同意确认、开录时间、时长、帧数、分辨率和 SHA256。用 **Stop** 或 CLI 的 `Q` / `Esc` 中止时删未录完的文件，保留已完成的片段，停止定阈。 [src/calibration_capture.py:162](../src/calibration_capture.py#L162) · [src/calibration_capture.py:388](../src/calibration_capture.py#L388) · [src/calibration_capture.py:455](../src/calibration_capture.py#L455)
4. 录完把这些 MP4 路径交给与文件模式共用的探针循环。GUI 自动生成 `results/v1/calibration_*.jsonl`，里面有会话及视频哈希、逐探针分类和汇总的 `b`、`c`、τ 或定阈失败原因。成功后写配置，GUI 立即重读配置和图库状态。 [app.py:738](../app.py#L738) · [app.py:809](../app.py#L809) · [src/gui_controller.py:218](../src/gui_controller.py#L218) · [src/gui_controller.py:356](../src/gui_controller.py#L356)

**为什么**　摄像头和预览检测的速度会波动。如果每次读到什么就直接写成下一帧，封装的固定帧率会把波动变成媒体时间偏差，0.5 秒抽样便会选到不同时间的脸。用单调时钟确定输出时点，可以按真实经过的时间保存并复用同一批素材。沿用文件模式也让抽帧和拟合公式只有一份。

**怎么重跑**　在 PowerShell 中保持相同图库、模型、检测参数与推理设备。用 `session.json` 里的实际文件名和新的日志路径。多个片段可重复提供 `--known NAME VIDEO` 或 `--unknown VIDEO`。 [app.py:120](../app.py#L120) · [app.py:716](../app.py#L716)

```powershell
$session = 'data/identity/calib_YYYYmmdd_HHMMSS'
python app.py calibrate --known PersonA "$session/known_PersonA.mp4" --unknown "$session/unknown_1.mp4" --log results/v1/calibration_replay.jsonl
```

## 6. 外观年龄和性别标签（V2）

**做什么**　genderage 给出 apparent age 的连续值和 dataset-defined gender label 的二分类候选。

**怎么做**　取检测框中心的 `1.5 × max(w,h)` 正方形，双线性采成 **96×96**，越界补黑，输入 RGB FP32、0–255。第三维乘 100 得到外观年龄。前两维交换成 UTKFace 的 `male/female` 顺序，做 softmax 后取最高概率。 [src/attributes/models.py:44](../src/attributes/models.py#L44) · [src/attributes/models.py:184](../src/attributes/models.py#L184)

- **q** 是验证集有效预测绝对误差的 **80% 分位数**。预测为 `a` 时显示 `[max(0, round(a−q)), max(下界, round(a+q))]`，下界截到 0。有预测但 q 未生效时显示近似值 `~round(a)`。
- **足够可见**：检测框短边小于 `[analysis] min_face_px`（默认 **32 px**）的人脸不送入属性模型，年龄、性别和表情都显示 `unavailable (small face)`，日志带 `reason = "small_face"`。身份比对不受这个门槛影响。 [experiments/calibrate_v2.py:97](../experiments/calibrate_v2.py#L97) · [src/pipeline.py:141](../src/pipeline.py#L141)
- **τ_g** 是验证集上满足接受错误率目标的最低可用阈值，同分一起接受。下表的 genderage 基线按 **≤5%** 定；当前默认的 `B2_regression` 验证准确率已约 95%，5% 时几乎不拒识，在验证集比较 1%–5% 后改为 **≤3%**。达到生效阈值时显示标签和概率，分数偏低或阈值未生效时显示 `uncertain` 和概率。无有效输出时显示 `unavailable`。模块关闭时省略对应标签。 [experiments/calibrate_v2.py:41](../experiments/calibrate_v2.py#L41) · [src/pipeline.py:152](../src/pipeline.py#L152)

| UTKFace 验证项 | 结果 |
| --- | --- |
| 单脸匹配 | **3,210/3,430（93.6%）**，零脸 106 张，多脸 114 张 |
| apparent age | MAE **9.36 岁**，RMSE **12.55 岁** |
| 年龄区间 | **q ≈ 15.323 岁**，取整后覆盖 **2,616/3,210（81.5%）** |
| dataset-defined gender label | macro-F1 **0.9099**，**τ_g ≈ 0.952079**，接受 2,720/3,210，其中 136 个错误（**5.0%**） |

数字来自 `results/v2/utkface/metrics.json`（genderage 基线）。当前默认配置改用 `B2_regression`，写入的是 **q = 7.7503 岁**和 **τ_g = 0.9891**（验证集接受错误率 ≤ 3%），来源为 `results/v2/utkface_b2/metrics.json` 和 `results/threshold_sensitivity/metrics.json`。 [configs/app.toml:29](../configs/app.toml#L29)

**为什么**　框裁剪和输入范围与原模型配套。只报外观年龄点估计会隐藏典型误差，q 给出了从数据估计的区间宽度。二分类的最高概率本来就至少为 0.5，用 0.5 当阈值几乎会全显示。τ_g 依据这批标注上的接受错误率。

## 7. 面部表情（V2）

**做什么**　FERPlus 给每张脸一个 facial expression 候选和概率，达到 τ_e 时显示标签，否则显示 `uncertain`。输出缺失时显示 `unavailable`。

**怎么做**

- **裁剪和标签。** 以检测框中心取边长 `max(w,h)` 的正方形，双线性采成 **64×64**，越界补黑，输入单通道灰度 FP32、0–255。按索引 `[0,1,3,2,6,5,4]` 取出模型 logits，顺序为 `neutral, happy, sad, surprise, fear, disgust, anger`，再做七类 softmax。`contempt` 在 softmax 前去掉，数据清单也排除该类。 [src/attributes/models.py:14](../src/attributes/models.py#L14) · [src/attributes/models.py:251](../src/attributes/models.py#L251) · [experiments/prep_expression_data.py:81](../experiments/prep_expression_data.py#L81)
- **紧裁剪补边。** 左右各补原宽的 `p`，上下各补原高的 `p`。只接受恰好检出一张脸且回映后的框中心在原图内。从框和五点扣掉左、上补边量，再从原图取模型裁剪。摄像头或正常场景帧直接检测。 [src/data/face_inputs.py:19](../src/data/face_inputs.py#L19) · [experiments/calibrate_v2.py:163](../experiments/calibrate_v2.py#L163) · [src/pipeline.py:234](../src/pipeline.py#L234)
- **选比例和定阈。** 固定 SCRFD-10G/640 和检测门槛，在去重后的 AffectNet 包内 `val` **691 张**上比较。每侧补 **25%、50%、75%、100%** 时，匹配率依次为 **141/691（20.4%）**、**691/691（100%）**、**690/691（99.9%）**、**690/691（99.9%）**。按匹配数最高、并列取较小比例，选 **50%**。定阈时把有效预测的最高概率降序排列，取第 `ceil(0.8n)` 位，同分一起接受。这里第 **553** 位给出 **τ_e = 0.6195172901870094**。来源为 `results/C_pad_select/metrics.json` 和 `results/v2/affectnet_pad_selected/metrics.json`。 [experiments/select_expression_padding.py:73](../experiments/select_expression_padding.py#L73) · [configs/attribute_crop.toml:8](../configs/attribute_crop.toml#L8) · [experiments/calibrate_v2.py:57](../experiments/calibrate_v2.py#L57)

**为什么**　七类是 AffectNet 和 BTFER 的共同标签范围。排除 `contempt` 后做 softmax，保留类的概率合计为 1。补边让脸在检测输入中占比变小，按单脸匹配率选比例可把检测适配与分类器好坏分开。用概率排序选 τ_e 可对应设计的约 80% 接受率，固定用 0.5 没有这个对应关系。

**调参集诊断。** 691 张全有有效预测，准确率 **272/691（39.4%）**，macro-F1 **0.371**。接受组 **229/553（41.4%）** 正确，**324/553（58.6%）** 与标注不符。拒绝组准确率 **43/138（31.2%）**。五种最常见错分全指向 `neutral`。原标注为 `anger`、`sad` 的各 72 张，另有 `disgust` 64 张、`surprise` 55 张、`fear` 40 张。最高概率 90%–100% 的 269 张实际只有 **50.9%** 正确。FERPlus 训练素材是 48×48 灰度人脸，AffectNet 来自真实场景彩色照片，采样与标注也不同。数字来自 `results/v2/affectnet_pad_selected/metrics.json` 和同目录 `analysis/metrics.json`、`analysis/reliability.csv`。E0 与 E1 的库内和跨库正式测试见 `results/P3_test/`。 [experiments/analyze_ferplus.py:131](../experiments/analyze_ferplus.py#L131) · [method_notes.md:30](method_notes.md#L30)

## 8. 数据准备

**做什么**　生成固定分区清单，记录路径、标签、分区和 SHA1。定阈只读取 `validation`，加载图片时校验 SHA1。检测失败仍进入覆盖率分母，阈值用匹配到脸且预测有效的样本计算。 [experiments/calibrate_v2.py:66](../experiments/calibrate_v2.py#L66) · [experiments/calibrate_v2.py:163](../experiments/calibrate_v2.py#L163)

**怎么做**

| 数据 | 划分与保留数 | 本地来源 |
| --- | --- | --- |
| UTKFace 原图 | 24,108 个文件，排除 10 个文件名无效样本及重复组后，保留 **22,855** 张。按年龄组和性别标签分层，种子 42，训练 **15,999**、验证 **3,430**、测试 **3,426**，目标比例 70/15/15。 | `results/splits/utkface_metrics.json` |
| AffectNet Aligned | 包内 train / val / test 原有 37,533 / 798 / 3,199 张。排除 `contempt` 并去掉跨分区重复后，训练 **32,984**、调参 **691**、库内测试 **2,799**。 | `results/splits/expression_metrics.json` |
| BTFER | 发布包只有一组。与 AffectNet test 查重后保留 **2,100** 张，七类各 **300** 张，整包用于跨库测试。 | `results/splits/expression_metrics.json` |

SHA1 查完全相同的文件，pHash 查视觉近似图，汉明距离上限为 **4**。UTKFace 从文件名解析年龄、性别和种族标签。重复项和代表图有标签冲突时，代表图也会被排除。AffectNet 的 0–7 编号按每类 16 张拼图核对，映射写入配置。表情数据保留优先级为 **AffectNet test → BTFER → AffectNet val → AffectNet train**。每份分区和优先级更高的所有合规原始样本比对，分区内部沿用发布包。 [src/data/image_hashes.py:17](../src/data/image_hashes.py#L17) · [experiments/prep_utkface.py:42](../experiments/prep_utkface.py#L42) · [experiments/prep_utkface.py:78](../experiments/prep_utkface.py#L78) · [configs/expression_labels.toml:2](../configs/expression_labels.toml#L2) · [experiments/prep_expression_data.py:103](../experiments/prep_expression_data.py#L103)

**为什么与限制**

- **UTKFace。** 官方 68 点下载链接失效，以恰好检出一张脸近似确定标注目标。遇到多脸时直接选最大框缺少标注依据。数据缺身份标签，去重无法做成按人划分，也可能与 genderage 的预训练数据重叠。 [implementation_design.md:140](implementation_design.md#L140) · [src/data/face_inputs.py:19](../src/data/face_inputs.py#L19)
- **AffectNet。** 图片重命名后无法追溯官方分区，原包已经提供可用的 val 和 test，重新随机拆分会改变评估口径。val 约每类 100 张，小幅 macro-F1 差异可能受少量样本影响。 [implementation_design.md:174](implementation_design.md#L174) · [method_notes.md:5](method_notes.md#L5)
- **BTFER。** 留作独立跨库测试，参与调参会失去这个用途。它是已提取的人脸裁剪，结果只对应这种输入条件。尺寸审计记录在 `results/C_data_check/audit.json`。 [experiments/prep_expression_data.py:162](../experiments/prep_expression_data.py#L162)

## 9. 阈值和配置怎么绑定

**做什么**　检查当前输入和模型能否沿用原来的阈值。身份识别还需核对图库。

**怎么做**　读入 TOML 时检查字段类型，例如 `enabled` 必须是布尔值，检测门槛必须在 0–1。属性脚本产生 `predictions.csv` 和 `metrics.json`，阈值及验证签名配套填入应用 TOML。身份定阈成功会更新 `[identity_calibration]` 的 `b`、`c`、τ 和两个签名。 [src/app_config.py:158](../src/app_config.py#L158) · [experiments/calibrate_v2.py:186](../experiments/calibrate_v2.py#L186) · [experiments/calibrate_v2.py:213](../experiments/calibrate_v2.py#L213) · [src/app_config.py:225](../src/app_config.py#L225)

| 字段 | 实际含义 |
| --- | --- |
| `config_id` | 身份签名包括检测口径和匹配版本，及由 ArcFace 权重与对齐口径组成的 `encoder_id`。属性签名包括检测口径、属性权重、模型输入与标签的口径。表情额外包含验证用的补边规则和比例。 [src/app_config.py:76](../src/app_config.py#L76) · [src/app_config.py:97](../src/app_config.py#L97) |
| `validation_id` | TOML 中记录的属性定阈签名，来自结果里的 `model.config_id`。和当前加载模型的签名一致时才用 q、τ_g 或 τ_e。 [configs/app.toml:28](../configs/app.toml#L28) · [configs/app.toml:40](../configs/app.toml#L40) · [src/pipeline.py:125](../src/pipeline.py#L125) · [src/pipeline.py:197](../src/pipeline.py#L197) |
| `gallery_version` | 按姓名排序后的模板修订号做 SHA256。注册、替换和删除会改变参与计算的修订号。识别每个处理帧读取图库快照。身份 τ 只在 `config_id` 和 `gallery_version` 都与定阈时一致时生效，否则回到默认 τ，命中显示为 `provisional`。删除定阈后新增的人、恢复到定阈时的同一组模板，τ 会重新生效。 [src/gallery.py:70](../src/gallery.py#L70) · [src/gallery.py:101](../src/gallery.py#L101) · [app.py:557](../app.py#L557) |

**为什么**　改权重、输入尺寸、NMS 或裁剪会改变预测和分数，原阈值需要在对应配置上重定。属性签名过期时，有预测则回到近似年龄或 `uncertain`。只变更图库时姓名以 `provisional` 预览，重新定阈后才能确认。若嵌入模型或对齐已经变更，先用兼容图库或重新注册。签名用权重、参数和行为版本，避免改注释也让阈值作废。数据清单哈希和设备单独记录，换验证数据要主动重做验证。 [app.py:155](../app.py#L155) · [app.py:401](../app.py#L401) · [src/app_config.py:117](../src/app_config.py#L117) · [experiments/calibrate_v2.py:191](../experiments/calibrate_v2.py#L191)

## 10. V3 图形界面

**做什么**　在一个窗口操作输入源、模型、图库和定阈，实时看每张脸的结果及运行状态。

**怎么做**

| 区域 | 作用 |
| --- | --- |
| 顶部工具栏 | `CAMERA` 输入编号，`Use camera` 切回摄像头，`Open video…` 选文件。`Start` / `Stop` 开始或停止，`Save replay log` 控制记录，状态标签显示当前操作。摄像头默认镜像，视频默认按原方向。 [src/gui.py:915](../src/gui.py#L915) · [src/gui.py:1082](../src/gui.py#L1082) |
| 视频区 | 显示叠加后的整帧。每张脸有框、检测分数和所开启模块的标签。注册时显示采集进度，定阈时显示单人录制提示。画面以等比例缩放适配区域。 [src/gui.py:881](../src/gui.py#L881) · [src/gui.py:1219](../src/gui.py#L1219) · [app.py:450](../app.py#L450) |
| **MODULES** | 开关身份、外观年龄和性别标签、面部表情。`Mirror` 控制镜像，`Show aligned faces` 控制对齐小窗，`Frame step` 选择整帧步长 1 / 2 / 3，默认 1。 [src/gui.py:954](../src/gui.py#L954) · [src/playback.py:20](../src/playback.py#L20) |
| **IDENTITY GALLERY** | 列出名字，提供 `Enroll`、`Calibrate`、`Delete`、`Clear gallery` 和 `Evaluation recording`（按脚本录五个系统场景，见第 14 节“正式评估”），`Session…` 选择评估会话目录。后台操作期间禁用有冲突的按钮。 [src/gui.py:983](../src/gui.py#L983) · [src/gui.py:1195](../src/gui.py#L1195) |
| 底部状态栏 | 展示 FPS、延迟、资源、各阶段耗时、模型实际设备和阈值状态。身份成功定阈显示 `τ … validated`，未定阈显示 `τ 0.400  default`，空图库显示 `Gallery empty`。属性阈值随收到的推理结果刷新，有效时显示数值。 [src/gui.py:829](../src/gui.py#L829) · [src/gui.py:1019](../src/gui.py#L1019) · [src/gui.py:1261](../src/gui.py#L1261) |

Tk 主线程负责控件、弹窗和显示。`GuiController` 不依赖 Tk，每次起一个工作线程调用 `app.py` 的 `live`、`enroll`、`calibrate`，或场景录制（`src/evaluation_capture.py`），或直接调用 CLI 同样使用的 `Gallery.delete/clear`。读帧、推理和生成叠加画面在工作线程，监控线程独立采样资源。Tk 主线程每约 15 ms 检查信箱。信箱仅有一个待显示画面，新帧可覆盖旧帧。录制时，工作线程把同意请求放进容量为 1 的队列，Tk 弹窗后通过响应队列回传同意或拒绝。 [app.py:840](../app.py#L840) · [src/gui_controller.py:127](../src/gui_controller.py#L127) · [src/gui_controller.py:312](../src/gui_controller.py#L312) · [src/gui_controller.py:348](../src/gui_controller.py#L348) · [src/playback.py:81](../src/playback.py#L81) · [src/gui.py:1311](../src/gui.py#L1311)

**Stop** 发出取消信号并清掉待显示帧，工作线程在当前读帧或推理返回后结束，释放视频源，收尾日志。关闭窗口还会通知监控线程退出，等两个线程停下后销毁 Tk 窗口并回收线程。 [src/gui_controller.py:304](../src/gui_controller.py#L304) · [app.py:676](../app.py#L676) · [src/calibration_capture.py:235](../src/calibration_capture.py#L235) · [src/gui.py:1311](../src/gui.py#L1311) · [src/gui.py:1346](../src/gui.py#L1346)

- **深色主题。** 在 ttk 的 `clam` 样式上配统一颜色，Windows 可用时也启用深色标题栏。 [src/gui.py:24](../src/gui.py#L24) · [src/gui.py:58](../src/gui.py#L58) · [src/gui.py:87](../src/gui.py#L87)
- **高 DPI。** Windows 在创建 Tk 前声明系统 DPI 感知，按 Tk 测到的 DPI 相对 96 DPI 调整控件尺寸，避免把整个窗口当低分辨率位图放大。 [src/gui.py:49](../src/gui.py#L49) · [src/gui.py:87](../src/gui.py#L87) · [src/gui.py:1354](../src/gui.py#L1354)
- **窗口大小。** 启动时按 DPI 换算目标尺寸，并限制在屏幕宽约 94%、高约 88% 以内。每次提交画面时按视频区实际尺寸缩放。 [src/gui.py:859](../src/gui.py#L859) · [src/gui.py:1219](../src/gui.py#L1219)

**为什么**　如果直接在按钮回调里推理，Tk 需要等模型返回才继续响应。让主线程独占 Tk 能保证后台采集时仍可操作界面。无上限的预览队列会积累已过时的帧，单帧信箱优先展示最近结果。共用应用函数则让注册间隔、定阈及拒识规则在两种入口一致。

## 11. 整帧降频和回放日志

**做什么**　用较少的处理帧减轻负载，同时保留完整源时间线，方便重放和核对。

**怎么做**　帧号从 0 起，只有 `frame_index % frame_step == 0` 的源帧进入处理。步长 3 时处理 0、3、6……。处理完才一起提交新画面和该帧的框。跳过时保留最近一次完整画面。GUI 视频回放还用源帧率和媒体时间差限速，推理较慢时回放速度可以更低。`live --no-gui` 可全速读取，用于离线复核。 [app.py:565](../app.py#L565) · [app.py:606](../app.py#L606) · [src/playback.py:105](../src/playback.py#L105)

| JSONL 行 | 记录内容 |
| --- | --- |
| 每个读到的源帧 | `frame_index`、`source_time_s`、`capture_monotonic_s`、`processed`。视频优先读媒体时间，必要时用帧号和 FPS 估算。摄像头的媒体时间是 `null`。 [src/video.py:65](../src/video.py#L65) · [src/playback.py:138](../src/playback.py#L138) |
| `processed=false` | 只写上述四个字段。 |
| `processed=true` | 额外写 `timings_ms`、设备、模块元数据、两个图库版本（当前与定阈时）、身份配置、状态和 τ。逐脸写框、分数、嵌入是否有效、候选和身份显示、属性模型输出和实际叠加文字。空图库跳过嵌入时 `embedding_valid` 为 `null`。 [app.py:502](../app.py#L502) · [app.py:611](../app.py#L611) · [src/pipeline.py:244](../src/pipeline.py#L244) |

`displayed` 表示该处理帧有无提交窗口。信箱覆盖的旧帧保留推理结果，`displayed=false`，到窗口延迟为 `null`。无窗口模式的绘制和显示延迟都为 `null`。GUI 勾选日志后写入 `results/v3/replay_*.jsonl`。 [src/playback.py:147](../src/playback.py#L147) · [src/gui_controller.py:127](../src/gui_controller.py#L127)

**回放怎么比较**　用同一视频、同一模块配置、图库和步长生成两份日志。比较器按帧号检查缺帧、处理标记、身份当前图库版本和识别签名。对同一处理帧内的人脸按 IoU 从高到低一对一配对，默认门槛 **0.99**，再比较身份和三个属性的显示字符串。输出不一致帧数、首个帧号与原因。可运行 `python -m experiments.replay_consistency results/v3/first.jsonl results/v3/second.jsonl`。冒烟测试比较 150 帧，差异为 0，来源为 `results/v3/smoke_metrics.json`。 [experiments/replay_consistency.py:50](../experiments/replay_consistency.py#L50) · [experiments/replay_consistency.py:57](../experiments/replay_consistency.py#L57) · [experiments/replay_consistency.py:87](../experiments/replay_consistency.py#L87)

**为什么**　新画面套旧框会让框跑到别处。整体保持原帧能让框与像素配对，也无需跨帧关联。用帧号复核可避开每次回放不一样的主机时间和窗口刷新时机，保留媒体时间则能为后续稳定性统计提供真实视频时间。

## 12. 性能监控

**做什么**　同时看窗口到底更新得多快、延迟花在哪些阶段，以及 CPU、内存、GPU 的使用量。

**怎么做**

- **窗口 FPS。** 只有帧成功提交到 Tk 后才计一次。取最近约 **5 s** 的记录，按提交次数减一除以从最早一帧到统计时刻的时间。状态栏约每秒刷新。处理过但未显示的帧不会抬高窗口 FPS。 [src/gui.py:1226](../src/gui.py#L1226) · [src/gui.py:1341](../src/gui.py#L1341) · [src/monitor.py:30](../src/monitor.py#L30)
- **阶段耗时。** 读帧计从请求下一帧到取得图像。检测计完整检测调用。对齐和嵌入计这两步，余弦匹配在此段之后。两个属性各计一段裁剪与模型预测。绘制计生成框、标签和缩略图叠加。叠加生成之后的 Pillow 转图与 Tk 提交计入总延迟。各段用单调时钟测量。 [app.py:558](../app.py#L558) · [app.py:606](../app.py#L606) · [src/pipeline.py:234](../src/pipeline.py#L234)
- **帧到窗口延迟。** 从源帧读回时记录的时间，到同一帧的图像提交给 Tk 并处理空闲绘制事件。它包含推理、画面等待和 Tk 转图提交。监控计算中位数和 p95，底栏六项阶段耗时显示两者，`LATENCY` 卡片目前只显示中位数。 [src/video.py:78](../src/video.py#L78) · [src/playback.py:61](../src/playback.py#L61) · [src/gui.py:1219](../src/gui.py#L1219) · [src/gui.py:1261](../src/gui.py#L1261) · [src/monitor.py:43](../src/monitor.py#L43)
- **资源和设备。** 后台约每 **1 s** 用 psutil 采样进程 CPU 和常驻内存。进程 CPU 按各核心用量相加，两个核心同时跑就可能接近 200%。NVML 在监控线程初始化，读取设备 0 的总 GPU 利用率和显存已用/总量，退出时关闭。驱动、设备或读取不可用时显示 `N/A`。模型设备另从实际加载的 ONNX Runtime provider 获取。 [src/monitor.py:57](../src/monitor.py#L57) · [src/monitor.py:131](../src/monitor.py#L131) · [src/gui.py:1271](../src/gui.py#L1271) · [src/ort_utils.py:67](../src/ort_utils.py#L67)

**已有冒烟测试。** `results/v3/smoke_metrics.json` 用本地样图重复生成 1280×720、30 FPS 的 150 帧视频，样图中有 6 张脸。步长 1，全部模型用 RTX 3070 Ti Laptop GPU 的 CUDA provider，临时图库含 1 个合成模板。去掉前 30 帧后，窗口提交 118 帧，**18.6 FPS**，无窗口吞吐 **26.1 帧/s**。退出前一次资源采样为进程 CPU 187.5%、常驻内存约 1.48 GiB、GPU 53%、显存约 4.33/8 GiB。这组样图冒烟数据来自当时的版本。正式性能用场景 4（两人）无窗口回放 3 次测得，见 `results/system_tests/20261128_222758/profile_scene4/`。

| 阶段（ms） | 中位数 | p95 |
| --- | ---: | ---: |
| 读帧 | 2.2 | 3.1 |
| 检测 | 17.1 | 21.6 |
| 对齐和嵌入 | 5.9 | 8.2 |
| 外观年龄和性别标签 | 3.1 | 4.6 |
| 面部表情 | 9.8 | 15.8 |
| 绘制 | 11.7 | 16.0 |
| 帧到窗口 | 82.1 | 101.6 |

**为什么**　源 FPS 只说明视频的时间基准，窗口 FPS 直接对应使用者看到的更新。单报推理时间会漏掉图像准备与提交等待。近期中位数反映典型开销，p95 能看到慢帧。资源查询每秒在另一线程做一次，避免每帧查询给预览增加负担。

## 13. 同意书和隐私

**做什么**　让志愿者清楚什么会留在本机、课程中如何使用、何时删除。展示片段的许可单独确认。 [consent_form.md:3](consent_form.md#L3) · [consent_form.md:20](consent_form.md#L20)

**怎么做**　`Enroll` 弹窗列出保存内容和路径，须勾选 `This person has agreed to enroll`。`Calibrate` 弹窗先说明本地存放，再在每段录制前另问一次。`Evaluation recording` 在每段开始前列出该段参与者、时长和动作提示，操作者确认后才录。这些流程都指向同意书；同意书把身份照片、注册、场景录像和演示视频分开勾选，志愿者在交照片或录像前签好。 [src/gui.py:192](../src/gui.py#L192) · [src/gui.py:408](../src/gui.py#L408) · [src/gui.py:1320](../src/gui.py#L1320)

| 保存在本机的内容 | 如何删除 |
| --- | --- |
| `gallery/templates.sqlite3` 的别名、均值模板及元数据。注册不保存 5 张原图。 | GUI 的 `Delete` / `Clear gallery`，或对应 CLI。SQLite 写连接启用 `secure_delete`。 [src/gallery.py:21](../src/gallery.py#L21) · [src/gallery.py:64](../src/gallery.py#L64) · [src/gallery.py:108](../src/gallery.py#L108) |
| `data/identity/` 的定阈 MP4 和会话清单；`data/identity/photos/` 的身份照片；`data/identity/photos_eval/pseudonyms.json` 的名字与假名对照表；`data/identity/eval/` 的场景录像、会话清单和回放日志。 | 删除对应照片文件夹、对照表和会话目录。 [src/calibration_capture.py:478](../src/calibration_capture.py#L478) · [consent_form.md:7](consent_form.md#L7) |
| `results/` 下的定阈和回放日志，可能含别名、时间、框和预测。`results/identity/photos/` 与 `results/system_tests/` 只写 ID_k / UNK_k 假名，写 `metrics.json` 前检查有无遗漏的真名。 | 删除相关日志。日志记录结构化数据，回放 JSONL 不写图像或嵌入向量。 [app.py:502](../app.py#L502) · [app.py:797](../app.py#L797) · [consent_form.md:16](consent_form.md#L16) |

**为什么**　本地存放让参与者可以通过操作者定位和删除资料。只删除数据库模板不会一起删除录像和日志，因此需要按各自的路径清理。同意书要求在课程演示及评估完成时删除可识别资料，或在志愿者要求时提前删除。 [consent_form.md:16](consent_form.md#L16)

## 14. 应用怎么运行

**做什么**　通常从 GUI 完成注册、定阈、独立画面验收和删除，批量回放时也可用 CLI。

**怎么做**

1. 在项目根目录用项目 Python 运行 `python app.py`。PowerShell 也可直接用 `.\.venv\Scripts\python.exe app.py`。输入摄像头编号，点 `Use camera`，或用 `Open video…` 选择视频。 [app.py:840](../app.py#L840) · [src/gui.py:1082](../src/gui.py#L1082)
2. 点 `Enroll`，确认同意，单独入镜等到采满 5 个有效帧。注册后即可点 `Start` 做开发预览，此时尚未为当前图库定阈，使用默认阈值 **0.40**，命中姓名以琥珀色显示为 `<name> (default τ)`。要得到经验证阈值，可用 `Calibrate` 分别拍独立的已注册者和未注册者片段（正式演示与系统评估使用下文“正式评估”中在照片验证集上拟合的 τ）。τ 与识别配置和图库版本绑定，更换模型配置，或对图库做任何注册、替换、删除，都会让当前 τ 失效并退回默认值 **0.40**，须重新定阈。录制时已注册者和未注册者都应单独出镜，以正脸为主、做轻微转头或表情变化。 [src/gui.py:1129](../src/gui.py#L1129) · [src/gui.py:1153](../src/gui.py#L1153)
3. 底栏显示 `τ 0.400  default`（未定阈，命中显示琥珀色 `<name> (default τ)`，仅作开发预览）或定阈后的 `τ … validated`（命中显示绿色确认姓名）时，点 `Start`，用独立于注册和定阈的新画面检查姓名、未注册者的 `Unknown` 和多人同框时标签是否贴对框。需要复核时先勾选 `Save replay log`。 [src/gui.py:829](../src/gui.py#L829) · [src/gui.py:1122](../src/gui.py#L1122) · [implementation_design.md:81](implementation_design.md#L81)
4. 点 `Stop` 后，用 `Delete` 或 `Clear gallery` 删模板。再按第 13 节清理本地视频和日志。 [src/gui.py:1125](../src/gui.py#L1125) · [src/gui.py:1142](../src/gui.py#L1142)

**命令行备选**

| 命令 | 用途 |
| --- | --- |
| `python app.py enroll --name PersonA --source 0` | 摄像头注册，终端确认同意。`--source` 也可给带时间信息的视频。 |
| `python app.py live --source 0` | 用 OpenCV 实时窗口。支持视频、图片或图片目录。 |
| `python app.py calibrate --source 0 --capture-known PersonA --capture-unknown 1 --log results/v1/calibration.jsonl` | 摄像头逐段采集并定阈。已有独立视频时用第 5 节的文件模式。 |
| `python app.py delete --name PersonA` / `python app.py clear` | 删除某个模板或清空图库。 |

CLI 的 `live` 可用 `I`、`G`、`E` 开关三模块，`A` 开关对齐预览，`M` 切镜像，`Q` 或 `Esc` 退出。用 `--no-gui --frame-step 1 --log 新文件.jsonl` 可做无窗口回放。属性定阈使用 `python -m experiments.calibrate_v2 utkface` 或 `python -m experiments.calibrate_v2 affectnet`，重跑加 `--output` 指向新目录，例如 `results/v2/affectnet_rerun`，定阈脚本会拒绝覆盖已有结果。 [app.py:53](../app.py#L53) · [app.py:200](../app.py#L200) · [app.py:515](../app.py#L515) · [experiments/calibrate_v2.py:131](../experiments/calibrate_v2.py#L131) · [experiments/calibrate_v2.py:224](../experiments/calibrate_v2.py#L224)

**为什么**　默认值 0.40 是开发阶段偏向拒识的保守默认值，不是公开基准给出的数值；未定阈（或图库变更导致 τ 失效）时用琥珀色 `<name> (default τ)` 提示结果未经当前图库验证，仅作开发预览。因为 1:N 开集识别中任何注册、替换或删除都会改变误接收行为，且新注册者从未作为验证探针出现，所以 τ 与图库版本绑定，图库一变就退回 0.40。正式演示使用照片验证集拟合、并与所装图库一起写入的 τ（见下文“正式评估”）；开发试用时可用 `Calibrate` 在独立验证片段上重定。用新画面验收可以检验规则在独立输入上的表现。CLI 的无窗口入口适合重复读片和保存日志。

### 正式评估（照片与场景）

**做什么**　身份识别用志愿者的手机照片评估，系统测试只录五个场景，再从同一批场景得到两人场景吞吐和输出稳定性。演示在现场用 GUI 进行。

**怎么做**

1. **身份照片。** 每人一个文件夹 `data/identity/photos/<名字>/`：`enroll/frontal|yaw|smile/`（有它才注册）、`val/`（只定 τ）、`test/frontal|yaw|far|dark|occluded/`。`experiments/identity_photos.py` 一次完成：注册照片按应用同一规则（单脸、短边 ≥ 56 px）取 5 张建模板，三种姿态轮流取；`val/` 上求 `b`、`c` 和 τ = (b+c)/2；`test/` 上按固定 τ 报 Rank-1、FAR/FRR、按条件和按人分组和 FAR/FRR 曲线；k = 1/3/5 注册张数（种子 42，至多 20 个子集）与全正脸 vs 混合；脸宽 112/64/32/24 px 缩放并放在 1280×720 黑色画布上；`val/` 上的 A1 对齐消融。HEIC 会被拒绝，读图时应用 EXIF 方向。 [experiments/identity_photos.py](../experiments/identity_photos.py)
2. **装进应用。** 加 `--apply` 时把同一图库写入 `gallery/`（有其他模板时需 `--replace-gallery`），把 τ 写入 `configs/app.toml`，逐人核对存入模板与评估模板的余弦 ≥ 0.9999，再写 `configs/frozen/identity_photos.toml`。不加时只出结果，不改应用。结果只用 ID_k / UNK_k，对照表在 `data/identity/photos_eval/`。
3. **场景录制。** 点 `Evaluation recording`，从图库名单选 P1、P2，再填一名不在图库中的场景 5 志愿者。五段按脚本录制，**30 fps**，每段的起止时刻、应有人数和在场身份随录像写入 `data/identity/eval/<时间>/session.json`。填“测试时长”时为缩短的试录，单独放在 `_test/`。 [src/evaluation_capture.py](../src/evaluation_capture.py)
4. **导出和计分。** `Export evaluation manifests` 生成 `identity_manifest.toml`、`scenarios_manifest.toml`、`stability_segment.json` 和 `run_commands.txt`。命令依次重新安装照片图库和 τ（与回放用同一配置）、无窗口步长 1 回放五段、`scenario_score --pseudonyms`（沿用照片评估的假名）和 `output_stability`（场景 1 前 10 s）。没有目标框时，单人场景以唯一的框为目标，场景 1、2 按框数计（场景 2 另报有人时缺框的帧数），场景 4 按每帧两个名字是否出现计，同一名字出现在两张脸上判失败；场景 5 中任何一张脸被确认成注册者都算误接收。场景 2 的进出边界是看视频逐帧标的：看不到脸的任何部分算无人，整张脸在画面内算有人，脸被边缘切掉的过渡帧不计分；按提示时间的原清单另存为 `scenarios_manifest.prompt_times.toml`。 [src/evaluation_manifests.py](../src/evaluation_manifests.py) · [experiments/scenario_score.py](../experiments/scenario_score.py)
5. **吞吐和演示。** 接通电源、关闭其他占用 GPU 的程序后，用同样的无窗口命令把场景 4 再回放 3 次（日志另存为 `logs/scene4_perf_r<k>.jsonl`），再用 `experiments.system_profile` 汇总。这是窗口帧率的上限，界面绘制的开销没有单独测。演示在现场用 GUI 进行，不录视频。

**为什么**　作业要求每人多张不同表情、姿态和光照的注册图像，照片由志愿者自己拍即可，不必约多次录像；文件夹决定每张照片的用途，验证和测试不会混进注册。照片比笔记本摄像头清晰，结果可能偏乐观，所以摄像头下的识别由场景 4、5 验证。场景录成 30 fps，高于 25 FPS 目标。场景 4 按名字出现计分省去了逐帧标框，代价是发现不了两人名字互换。

## 15. 局限和未完成的事

**做什么**　区分已有实现、已有验证和依然缺少的正式结果。

**怎么做**　按配置、代码和已有汇总确认进度。

- **身份识别样本很小。** 照片评估已完成：τ = 0.3978 由验证照片拟合并装进应用，测试集 Rank-1 30/30、误拒 0/30、误接收 0/15（`results/identity/photos/`）。但只有 2 名注册者和 1 名未注册者，0 错误不代表真实错误率为 0。 [configs/app.toml:19](../configs/app.toml#L19) · [experiments/identity_photos.py](../experiments/identity_photos.py) · [implementation_design.md:202](implementation_design.md#L202)
- **补做的 B1 未实现。** B2、E1 已训练导出并完成 UTKFace、AffectNet、BTFER 的正式测试（P2、P3）。FERPlus 基线容易错分成 `neutral`，E1 缓解了这一点但 `neutral` 召回下降。 [src/attributes/models.py:156](../src/attributes/models.py#L156) · [src/attributes/models.py:227](../src/attributes/models.py#L227) · [implementation_design.md:147](implementation_design.md#L147) · [implementation_design.md:184](implementation_design.md#L184)
- **属性双配置对照未实现。** 脚本一次运行一个检测配置，现有应用与离线口径相同，可按设计复用结果。将来口径不同时，仍需按两套都匹配到目标且有有效输出的样本做配对对照。 [experiments/calibrate_v2.py:139](../experiments/calibrate_v2.py#L139) · [experiments/calibrate_v2.py:198](../experiments/calibrate_v2.py#L198) · [implementation_design.md:37](implementation_design.md#L37)
- **窗口帧率没有单独测。** 五个系统场景全部通过，输出稳定性和场景 4 的无窗口吞吐（48.5 帧/s）已测（`results/system_tests/20261128_222758/`）；界面绘制和显示的开销没有单独测量。外观年龄逐帧点估计会受框、姿态和光照变化影响，q 只控制区间半宽。场景 1 前 10 s 用来测标签每秒翻转、外观年龄标准差和区间变化比例，并单列漏检和缺失输出。五个场景涵盖单人/多人、进出画面、成像条件、两位已注册者同框、未注册者拒识。 [implementation_design.md:238](implementation_design.md#L238) · [implementation_design.md:252](implementation_design.md#L252) · [implementation_design.md:259](implementation_design.md#L259) · [codex_prompt.md:196](codex_prompt.md#L196)

**为什么**　调参结果描述当前工作点，重复样图只能验证管线可运行及同源结果可复核。留出的测试集和独立真人片段才可用来衡量跨场景表现、稳定性和正式通过率。
