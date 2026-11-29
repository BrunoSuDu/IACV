# Assignment 3 — Real-Time Facial Analysis and Identity Recognition

## 1. 项目简介与流水线

本项目是面向笔记本本地运行的实时人脸分析与小规模身份识别应用（课程作业 Assignment #3，不使用云端 API，不做人脸跟踪或跨帧身份关联）。支持实时摄像头与本地视频回放，提供 Tkinter 图形界面（GUI）与命令行（CLI），并配套可复现的离线评估、训练与系统剖析脚本。

处理流水线：
`摄像头 / 本地视频 → 人脸检测（SCRFD / YuNet）→ 五点相似变换对齐 → 外观年龄与数据集定义性别标签（B2_regression） + 面部表情（E1） + 身份匹配或 Unknown（ArcFace） → 实时叠加显示、资源监控与 JSONL 日志`

---

## 2. 环境与安装

- **系统与 Python**：Windows 11，PowerShell，Python 3.11（虚拟环境位于 `.venv`）。
- **已验证 GPU 环境**：NVIDIA GeForce RTX 3070 Ti Laptop GPU（8 GB 显存，驱动 610.47），CUDA 13.0，PyTorch `2.14.0+cu130`，`onnxruntime-gpu==1.31.1`。`src/ort_utils.py` 自动从已安装的 `torch/lib` 预加载 CUDA/cuDNN 动态库。

### GPU 环境安装

在项目根目录（`D:\Desktop\IACV\Assigment3`）执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 纯 CPU 回退安装与运行

若无 NVIDIA 独显，参考 [requirements.txt](requirements.txt) 中的注释：将 `torch==2.14.0+cu130`、`torchvision==0.29.0+cu130` 替换为 `torch==2.14.0`、`torchvision==0.29.0`（去掉 `--extra-index-url`），并将 `onnxruntime-gpu==1.31.1` 替换为 `onnxruntime==1.31.1` 后安装。

运行 `live` / `enroll` / `calibrate` 子命令时可通过 `--device cpu` 强制 CPU 推理；GUI 入口（`python app.py`）没有 `--device` 参数，纯 CPU 运行请在 [configs/app.toml](configs/app.toml) 中设 `device = "cpu"`。在纯 CPU 环境下，`SCRFD-10G@640` 中位延迟 47.93 ms（约 21 FPS），加上其余模块后达不到实时，建议将 `[detection]` 切换为 `model = "scrfd_500m"`（640 输入中位 8.97 ms，Medium AP 0.8810）；`yunet` 速度相近（640 输入中位 9.56 ms），但 AP 较低（见 `results/D4/metrics.json`、`results/D2/metrics.json`）。

---

## 3. 模型获取与许可

模型权重保存在本地 `models/` 目录（已被 `.gitignore` 排除，不随代码提交）。

| 模型 / 用途 | 来源 | 本地路径 | 许可说明与分发状态 |
| --- | --- | --- | --- |
| SCRFD-10G（人脸检测 + 5 点） | InsightFace `buffalo_l`（`det_10g.onnx`） | `models/scrfd_10g_kps.onnx` | InsightFace 模型仅限非商业研究，不随作业分发 |
| SCRFD-0.5G（轻量检测 + 5 点） | InsightFace `buffalo_s`（`det_500m.onnx`） | `models/scrfd_500m_kps.onnx` | 同上，仅限非商业研究，不随作业分发 |
| YuNet（CPU 轻量检测 + 5 点） | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | `models/face_detection_yunet_2023mar.onnx` | MIT License，不随作业分发 |
| ArcFace（512 维身份嵌入） | InsightFace `buffalo_s`（`w600k_mbf.onnx`） | `models/downloads/buffalo_s/w600k_mbf.onnx` | InsightFace 仅限非商业研究，不随作业分发 |
| `genderage`（预训练年龄/性别基线 B0） | InsightFace `buffalo_s`（`genderage.onnx`） | `models/downloads/buffalo_s/genderage.onnx` | InsightFace 仅限非商业研究，不随作业分发 |
| FERPlus（预训练表情基线 E0） | [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) | `models/emotion-ferplus-8.onnx` | MIT License，不随作业分发 |
| 自训 `B2_regression`、`B2_groups`（外观年龄与性别标签） | 基于 torchvision `MobileNetV3-Large`（ImageNet 预训练）在 UTKFace 上微调导出 | `models/b2_regression.onnx`、`models/b2_groups.onnx` | torchvision 权重为 BSD-3；UTKFace 为非商业研究许可；派生权重需按数据许可确认，默认不分发（可由下文训练命令本地复现） |
| 自训 `E1`（面部表情） | 基于 torchvision `MobileNetV3-Large`（ImageNet 预训练）在 AffectNet Aligned 上微调导出 | `models/e1_mobilenetv3.onnx` | torchvision 权重为 BSD-3；AffectNet 为研究许可；派生权重需按数据许可确认，默认不分发（可由下文训练命令本地复现） |

### 获取预训练权重

InsightFace 的两个模型包来自 [InsightFace v0.7 发布页](https://github.com/deepinsight/insightface/releases/tag/v0.7)（[buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip)、[buffalo_s.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip)），使用前请阅读其非商业研究许可。YuNet 来自 [OpenCV Zoo](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)，FERPlus 来自 [ONNX Model Zoo](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx)。把四个文件下载到 `models/downloads/` 后，在项目根目录执行：

```powershell
Expand-Archive models\downloads\buffalo_l.zip -DestinationPath models\downloads\buffalo_l
Expand-Archive models\downloads\buffalo_s.zip -DestinationPath models\downloads\buffalo_s
Copy-Item models\downloads\buffalo_l\det_10g.onnx models\scrfd_10g_kps.onnx
Copy-Item models\downloads\buffalo_s\det_500m.onnx models\scrfd_500m_kps.onnx
Move-Item models\downloads\face_detection_yunet_2023mar.onnx models\
Move-Item models\downloads\emotion-ferplus-8.onnx models\
```

完成后，`models/downloads/buffalo_s/` 中应有 `w600k_mbf.onnx` 与 `genderage.onnx`。若某个 zip 解压后多出一层同名子目录，把其中的 `.onnx` 上移一层。

**没有自训权重时**：默认配置 [configs/app.toml](configs/app.toml) 使用不分发的 `B2_regression` 与 `E1`；缺少这两个文件时，年龄、性别和表情模块显示 `unavailable`，应用其余部分照常运行。只用上述预训练权重运行时，改用 [configs/app_pretrained.toml](configs/app_pretrained.toml)（`genderage` + `FERPlus`，阈值已在同一验证集上标定，见第 6 节）。

---

## 4. 数据获取与本地目录结构

数据集需自行下载并放到 `data/` 下（已被 `.gitignore` 排除），下载链接来自作业文档第 12 节：

- **WIDER FACE**（检测评估）：<http://shuoyang1213.me/WIDERFACE/>
- **UTKFace**（外观年龄与性别标签，优先使用原图 In the Wild）：项目主页 <https://susanqq.github.io/UTKFace/> ，原图 Google Drive <https://drive.google.com/drive/folders/1HROmgviy4jUUUaCdvvrQ8PcqtNg2jn3G?usp=sharing>
- **AffectNet Aligned**（表情训练、验证与库内测试）：<https://www.kaggle.com/datasets/yakhyokhuja/affectnetaligned>
- **BTFER**（表情零微调跨库测试）：<https://www.kaggle.com/datasets/gipinze/btfer7>

本地期望目录结构：

```text
data/
  widerface/
    WIDER_val/images/
    wider_face_split/wider_face_val.mat
    ground_truth/wider_{easy,medium,hard}_val.mat
  utkface/
    part1/  part2/  part3/
  affectnet/
    train/  val/  test/          # 内含 0..7 类别目录
  btfer/
    Angry/ Disgust/ Fear/ Happy/ Neutral/ Sad/ Surprise/
  samples/
    t1.jpg                       # 本地样例静图
  identity/                      # 志愿者数据（仅本地，见第 7 节与第 10 节）
    photos/                      # 身份识别评估用手机照片
    eval/                        # Evaluation recording 录制的系统场景会话
```

---

## 5. 运行应用（GUI 与 CLI）

### 启动 Tkinter 图形界面（默认入口）

```powershell
.\.venv\Scripts\python.exe app.py
```

只有预训练权重时（见第 3 节）：

```powershell
.\.venv\Scripts\python.exe app.py --config configs\app_pretrained.toml
```

界面说明：
- **顶部工具栏**：在 `CAMERA` 输入摄像头编号（如 `0`）或点 `Open video…` 选择本地视频，`Use camera` 切回摄像头；`Start` / `Stop` 控制运行；`Save replay log` 将本次运行写入 `results/v3/` 的 JSONL 日志。
- **MODULES 卡片**：可实时开关 `Identity`、`Apparent age & gender label`、`Facial expression`、`Mirror`、`Show aligned faces`，以及整帧步长 `Frame step`（`1` / `2` / `3`，跳过的帧保留上一完整画面与框）。
- **IDENTITY GALLERY 卡片**：
  - `Enroll`：输入姓名或别名并确认志愿者同意后采 5 帧生成本地均值模板（摄像头模式先 2 秒倒计时，随后按约 1 秒间隔附姿态提示采样，跳过多人或人脸过小帧；视频模式按 ≥0.5 秒间隔采样）。用于快速试用；正式评估的图库由手机照片生成（见第 7 节“身份识别评估”）。
  - `Calibrate`：支持 `From recorded videos`（选取独立录制的已注册者与未注册者视频，无需同场连录）与 `Record live now`（摄像头逐段录制并保存至本地 `data/identity/`），拟合 `τ = (b + c) / 2` 并写入 `configs/app.toml`。同样用于快速试用；正式 τ 由照片评估写入。
  - `Delete` / `Clear gallery`：确认后删除单个模板或清空本地图库。
  - `Evaluation recording`：按脚本录制五个必做系统场景，并导出回放、计分命令（见第 7 节“系统场景录制与评估”）。`Session…` 选择或切换评估会话目录。
- **底部状态栏**：显示窗口实际更新 FPS、帧到窗口延迟、进程 CPU 与内存、GPU 利用率与显存（无 NVML 时为 `N/A`）、各阶段近期中位/p95 耗时、四个显示阈值状态与各模型实际运行设备。

### 哪些人脸会被分析

每张检测到的人脸（检测分数 ≥ `score_thresh`，默认 0.5）都会画框、显示检测分数并与图库比对。外观年龄、性别标签和表情只对**足够可见**的人脸估计：检测框短边 ≥ `[analysis] min_face_px`（默认 32 px）。更小的人脸三项都显示 `unavailable (small face)`，日志中 `state = "unavailable"`、`reason = "small_face"`。32 px 是 WIDER FACE 人脸高度分箱的边界，SCRFD-10G 召回率在此处从 0.63 升到 0.86（`results/D3/metrics.json`）；属性验证集与测试集都经过离线检测链，不受这个门槛影响。

### 身份阈值状态与显示区别

- **经验证阈值（`Validated threshold`）**：τ 只对定阈时的识别配置**和图库**有效。两者都与定阈时一致时，相似度 ≥ τ 显示姓名（绿色 `confirmed` 背景），低于 τ 显示 `Unknown`。
- **默认阈值（`Default threshold 0.400`）**：尚未定阈，或定阈后更换了检测、对齐、嵌入配置，或注册、替换、删除了任何人（图库版本改变）时，使用开发保守默认值 `0.40`，命中时人脸标签显示 `<name> (default τ)`（琥珀色 `provisional` 背景），**仅作开发预览**。正式演示与系统评估使用 `experiments.identity_photos --apply` 在验证照片上拟合、并与所装图库一起写入的阈值。
- 原因：在 1:N 开集识别中，每增减一个人都会改变误接收行为，定阈后新注册的人也从未作为验证探针出现，因此图库一变就回到 `provisional`，直到重新定阈。

### 命令行（CLI）子命令

```powershell
# 实时运行（摄像头或视频；可用 --device cpu、--no-gui、--frame-step 1/2/3、--log 等）
.\.venv\Scripts\python.exe app.py live --source 0
.\.venv\Scripts\python.exe app.py live --source data\samples\t1.jpg --no-gui --device cpu --log results\v3\sample.jsonl

# 注册、删除、清空图库
.\.venv\Scripts\python.exe app.py enroll --name PersonA --source 0
.\.venv\Scripts\python.exe app.py delete --name PersonA
.\.venv\Scripts\python.exe app.py clear

# 身份阈值标定（文件模式 / 摄像头模式）
.\.venv\Scripts\python.exe app.py calibrate --known PersonA clip_a.mp4 --unknown clip_u.mp4 --log results\v1\calibration.jsonl
.\.venv\Scripts\python.exe app.py calibrate --source 0 --capture-known PersonA --capture-unknown 1 --log results\v1\calibration.jsonl
```

CLI 实时窗口快捷键：`I` / `G` / `E` 开关身份 / 年龄性别 / 表情，`A` 开关对齐小窗，`M` 切换镜像，`Q` / `Esc` 退出。

---

## 6. 当前应用配置与阈值来源

当前 [configs/app.toml](configs/app.toml) 的默认配置及验证来源如下：

| 模块 | 配置项（`configs/app.toml`） | 绑定阈值与状态 | 验证来源 |
| --- | --- | --- | --- |
| 检测 | `model = "scrfd_10g"`, `input_size = 640`, `score_thresh = 0.5`, `nms_thresh = 0.4` | D2 GPU 候选中 Medium AP 最高者；场景 4（两人）无窗口回放 3 次中位 48.5 帧/s（≥ 25），保留 640 | `results/D1/metrics.json`、`results/D2/selection.md`、`results/system_tests/20261128_222758/profile_scene4/metrics.json` |
| 属性分析门槛 | `[analysis] min_face_px = 32` | 检测框短边 < 32 px 的人脸不估计属性（显示 `unavailable (small face)`） | `results/D3/metrics.json`（人脸高度分箱召回） |
| 身份识别 | `model = "models/downloads/buffalo_s/w600k_mbf.onnx"` | `[identity_calibration] tau = 0.3978`（验证照片拟合 `τ = (b + c) / 2`，与图库版本绑定）；图库改变后回到 `default_tau = 0.40`（`provisional`） | `results/identity/photos/fit_threshold/metrics.json`、`configs/frozen/identity_photos.toml` |
| 外观年龄与性别标签 | `profile = "b2_regression"`, `model = "models/b2_regression.onnx"` | `q = 7.7503` 岁（下界截零），`tau_gender = 0.9891`（验证集接受错误率 ≤ 3%） | `results/v2/utkface_b2/metrics.json`（UTKFace val 3,210/3,430）、`results/threshold_sensitivity/metrics.json` |
| 面部表情 | `profile = "e1"`, `model = "models/e1_mobilenetv3.onnx"` | `tau_expression = 0.4812` | `results/v2/affectnet_e1/metrics.json`（AffectNet val 691/691，50% 补边） |

### 预训练基线配置（`genderage` / `ferplus`）

[configs/app_pretrained.toml](configs/app_pretrained.toml) 是只用预训练权重的完整配置，GUI 用 `app.py --config configs\app_pretrained.toml`，CLI 子命令用 `--config configs\app_pretrained.toml`。其中的验证签名和阈值来自同一验证集：
- `[age_gender]`：`profile = "genderage"`，`validation_id`、`q`（`15.3229`）与 `tau_gender`（`0.9521`，接受错误率 ≤ 5%）来自 `results/v2/utkface/metrics.json`；
- `[expression]`：`profile = "ferplus"`，`validation_id` 与 `tau_expression`（`0.6195`）来自 `results/v2/affectnet_pad_selected/metrics.json`。

身份阈值写在各自的配置文件里：用这份配置做正式身份评估时，给 `identity_photos` 加 `--config configs\app_pretrained.toml`。

支持的所有 ONNX 接口规格与内部细节见 [docs/how_it_works.md](docs/how_it_works.md)。

---

## 7. 复现实验命令

以下命令均在项目根目录 PowerShell 下运行，汇总指标见 [docs/results_summary.md](docs/results_summary.md)，方法说明见 [docs/method_notes.md](docs/method_notes.md)。

### 检测评估（D0–D5）

```powershell
# D0：SCRFD 解码与 NMS 一致性校验 -> results/D0/metrics.json
.\.venv\Scripts\python.exe -B -m experiments.check_scrfd

# D1：640x640 WIDER val AP 与上游评估器复核 -> results/D1/
.\.venv\Scripts\python.exe -B -m experiments.d1_wider_eval --config configs\d1.toml

# D4：200 图固定样本 GPU/CPU 延迟 -> results/D4/
.\.venv\Scripts\python.exe -B -m experiments.d4_latency --config configs\d4.toml

# D2：320/480/640 分辨率扫参（复用 D1 与 D4） -> results/D2/
.\.venv\Scripts\python.exe -B -m experiments.d2_resolution_sweep --config configs\d2.toml

# D3：属性分组召回与人数分组 -> results/D3/
.\.venv\Scripts\python.exe -B -m experiments.d3_attribute_breakdown --config configs\d3.toml

# D5：典型失败样例可视化 -> results/D5/
.\.venv\Scripts\python.exe -B -m experiments.d5_failure_cases --config configs\d5.toml
```

### 属性数据准备与离线缓存

```powershell
# 生成去重后的固定划分清单 -> results/splits/
.\.venv\Scripts\python.exe -B -m experiments.prep_utkface
.\.venv\Scripts\python.exe -B -m experiments.prep_expression_data

# AffectNet val 紧裁剪补边选择 -> results/C_pad_select/
.\.venv\Scripts\python.exe -B -m experiments.select_expression_padding --device cuda

# 构建固定离线检测链（SCRFD-10G@640）224x224 对齐缓存 -> data/cache/
.\.venv\Scripts\python.exe -B -m experiments.build_attribute_caches --datasets utkface affectnet btfer --device cuda
```

### 自训模型训练与 ONNX 导出（B2 / E1）

```powershell
# B2 连续年龄回归 + 性别标签（导出 models/b2_regression.onnx -> results/B2_regression/）
.\.venv\Scripts\python.exe -B -m train.train_age_gender --config configs\b2_regression.toml

# B2 9 段年龄分类 + 性别标签（导出 models/b2_groups.onnx -> results/B2_groups/）
.\.venv\Scripts\python.exe -B -m train.train_age_gender --config configs\b2_groups.toml

# E1 逆频加权面部表情（导出 models/e1_mobilenetv3.onnx -> results/E1_weighted/）
.\.venv\Scripts\python.exe -B -m train.train_expression --config configs\e1_weighted.toml

# E1 去权重消融（仅验证集对照 -> results/E1_unweighted/）
.\.venv\Scripts\python.exe -B -m train.train_expression --config configs\e1_unweighted.toml --no-export

# E1 填充方式对照：先用已缓存的关键点生成边缘复制填充缓存 data/cache/affectnet_224_rep，
# 再用同一配置只在验证集对照（-> results/E1_weighted_rep/）
.\.venv\Scripts\python.exe -B -m experiments.make_replicate_cache
.\.venv\Scripts\python.exe -B -m train.train_expression --config configs\e1_weighted.toml --cache-dir data\cache\affectnet_224_rep --output-dir results\E1_weighted_rep --no-export
```

### 应用配置验证与正式冻结测试（P2 / P3）

```powershell
# 对当前 configs/app.toml 的模型在验证集定显示阈值 -> results/v2/utkface_b2、results/v2/affectnet_e1
.\.venv\Scripts\python.exe -B -m experiments.calibrate_v2 utkface --device cuda --output results\v2\utkface_b2
.\.venv\Scripts\python.exe -B -m experiments.calibrate_v2 affectnet --device cuda --output results\v2\affectnet_e1

# 阈值敏感性（只读已有预测）：在验证集比较 q 的分位数、τ_g 的错误率目标（1%–5%）与 τ_e 的接受比例；
# configs/app.toml 的 tau_gender 取其中 ≤3% 一档。测试集各档只作描述，不参与选择 -> results/threshold_sensitivity/
.\.venv\Scripts\python.exe -B -m experiments.threshold_sensitivity

# P2 冻结测试（UTKFace test：B0 vs B2_regression vs B2_groups -> results/P2_test/）
.\.venv\Scripts\python.exe -B -m experiments.eval_age_gender --config configs\frozen\p2_age_gender.toml

# P3 冻结测试（AffectNet test 库内 + BTFER 跨库：E0 vs E1 -> results/P3_test/）
.\.venv\Scripts\python.exe -B -m experiments.eval_expression --config configs\frozen\p3_expression.toml
```

### 结果汇总、回放一致性与系统评估脚本

```powershell
# 自动从本地 results/ 生成 docs/results_summary.md
.\.venv\Scripts\python.exe -B -m experiments.make_results_summary

# 同源视频两次回放一致性检查
.\.venv\Scripts\python.exe -B -m experiments.replay_consistency results\v3\first.jsonl results\v3\second.jsonl

# 性能剖析汇总（需先录制素材并经 app.py live --log 生成 JSONL -> 输出目录）
.\.venv\Scripts\python.exe -B -m experiments.system_profile --logs results\v3\run.jsonl --output results\system_profile --warmup-frames 30

# 同会话 A/B 性能对比（需接通电源且机器空闲 -> results/perf_ab/）
.\.venv\Scripts\python.exe -B -m experiments.perf_ab

# 输出稳定性统计（单人静坐片段的步长 1 回放 JSONL；正式流程用 scene1 的前 10 秒）
.\.venv\Scripts\python.exe -B -m experiments.output_stability results\v3\steady.jsonl --start 0 --end 10 --output results\stability

# 五个必做系统场景计分。清单由 Evaluation recording 导出到会话目录（格式见 configs\scenarios_template.toml），
# 正式命令写在同一目录的 run_commands.txt 里，见下文
.\.venv\Scripts\python.exe -B -m experiments.scenario_score --config data\identity\eval\<会话>\scenarios_manifest.toml --output results\system_tests\<会话>\scenarios
```

### 身份识别评估（手机照片）

志愿者签署同意书后，用自己的手机拍照即可，不需要在应用里录视频。每人一个文件夹，文件夹名就是图库里的名字或别名（不能叫 `Unknown`）。有 `enroll/` 的人会被注册，没有 `enroll/` 的人作为未注册者。

```text
data/identity/photos/
  <注册者>/
    enroll/frontal/     正脸，建议 5 张
    enroll/yaw/         左右转头，建议 2 张（也可用 left/、right/）
    enroll/smile/       微笑，建议 2 张（也可用 expression/）
    val/                几张任意照片，只用于定 τ
    test/frontal/  test/yaw/  test/far/  test/dark/  test/occluded/
  <未注册者>/
    val/  和/或  test/...
```

- `enroll/` 至少要有 5 张“画面只有一张脸、人脸短边不小于 56 px”的照片，和应用 `Enroll` 的规则相同。三种姿态都有时，主模板按正脸、转头、微笑轮流取 5 张；正脸有 5 张时，才能比较“只用正脸”和“混合姿态”两种模板。
- `val/` 至少要有 1 名注册者和 1 名未注册者。`val/` 和 `test/` 最好与 `enroll/` 分开时间或地点拍。同一张照片的副本不能出现在两个文件夹里：脚本按文件内容（SHA1）检查，发现完全相同的文件会报错；连拍的近似照片查不出来，仍需分开拍。
- `test/` 下的子文件夹名就是测试条件；直接放在 `test/` 里的照片记为 `unspecified`。人脸尺寸实验只用 `test/frontal/`（或 `unspecified`）中脸宽不小于 112 px 的照片。
- iPhone 的 HEIC/HEIF 照片需要先转成 JPG；EXIF 旋转方向会自动处理。

```powershell
# 试跑：输出全部结果，不改应用的图库和 τ
.\.venv\Scripts\python.exe -B -m experiments.identity_photos data\identity\photos
```

```powershell
# 正式：同时把图库和 τ 写入应用（--replace-gallery 会先清空 gallery/ 里的其他模板）
.\.venv\Scripts\python.exe -B -m experiments.identity_photos data\identity\photos --apply --replace-gallery
```

一次运行完成以下分析，结果全部用 ID_k / UNK_k 假名写入 `results/identity/photos/`：

1. `enroll/`：每位注册者可用的照片数、跳过原因和主模板所用的 5 张姿态；
2. `fit_threshold/`：只在 `val/` 上拟合 `τ = (b + c) / 2`；
3. `evaluate/`：固定 τ 在 `test/` 上的闭集 Rank-1、正确识别率、FAR/FRR，按条件和按人分组，以及 FAR/FRR 曲线；
4. `enroll_count/`：注册张数 k = 1/3/5（种子 42，至多 20 个子集），以及 k = 5 时只用正脸与混合姿态的对比；
5. `face_size/`：把大脸测试照片缩到脸宽 112/64/32/24 px、放在 1280×720 黑色画布上后重新检测和识别；
6. `align_ablation/`：A1 消融，在 `val/` 上用同一检测框比较五点对齐和不对齐的方框裁剪。

名字与假名的对照表只保存在本地 `data/identity/photos_eval/pseudonyms.json`。加 `--apply` 时还会写入 `configs/frozen/identity_photos.toml`，记录 τ、图库版本和配置。之后若再注册、删除或替换人员（包括在 GUI 里点 `Enroll`），图库版本会变，应用回到默认 τ（`provisional`），需要重新运行这条命令。[experiments/identity_eval.py](experiments/identity_eval.py) 是同一套评估的视频清单版本，照片流程复用它的指标函数。

### 系统场景录制与评估（Evaluation recording）

1. 先运行上面的 `identity_photos --apply --replace-gallery`，让应用图库正好是参与评估的人。这样录制对话框里可选的名字和照片文件夹名一致，场景结果里的 ID_k 也和身份评估一致。
2. 启动 GUI，点 `Evaluation recording`，在 `ENROLLED VOLUNTEERS` 中选两名注册者（P1、P2），再填一名**未注册**的 Scene 5 志愿者。`Test duration` 留空即为正式录制；填秒数则是缩短的测试录制，单独存放在 `data/identity/eval/_test/`。
3. 点 `Start recording`，按每段提示依次录制五个场景（30 fps，保存在 `data/identity/eval/<时间>/scene/`）。GUI 回放按视频帧率限速，30 fps 才能检验 25 FPS 目标；摄像头跟不上时录制界面会警告，场景 4 需要重录：

| 场景 | 时长 | 内容 | 自动判定 |
| --- | --- | --- | --- |
| scene1 | 20 s | 前 10 s 只有 P1 静坐（同时用于输出稳定性），之后 P2 走入 | 人脸数正确的帧 ≥ 85% |
| scene2 | 20 s | 空画面 → P1 走入并停留 → 离开 | 空画面帧中出现误检框的帧数为 0，另统计在场时的多余框 |
| scene3 | 24 s | P1 转头、走远再回来、关灯或侧光 | 整体检测覆盖率 ≥ 70%，另按条件报告覆盖率和 uncertain/unavailable 比例 |
| scene4 | 15 s | P1、P2 同时在画面中自然活动 | 两人各自被确认为正确身份的比例 ≥ 80% |
| scene5 | 15 s | 未注册志愿者自然活动 | 被拒识为 Unknown 的比例 ≥ 90%，且确认误识为 0 |

这些通过条件在录制前固定，不按结果调整，依据如下：
- **scene1 85%**：P2 走入时有若干帧只露出半张脸，人数暂时不对，留 15% 余量给这段过渡。
- **scene2 0 帧**：空画面里出现的任何框都是误检，不设余量。
- **scene3 70%**：这一段故意包含侧脸、远距离和暗光，D3 显示这些条件下召回明显下降，所以门槛比 scene1 低；各条件的覆盖率另外单列。
- **scene4 80%**：要求检测、嵌入和经验证 τ 同时成立；验证 τ 优先保证零误接收，会拒掉一部分正确匹配，所以门槛低于纯检测。
- **scene5 90% 且确认误识为 0**：作业要求未注册者显示 Unknown 而不是被强行匹配。10% 余量只容纳漏检和嵌入失败（计入分母），任何一次确认误识都判失败。

计分不需要手工标框，代价是三处近似：scene3 的覆盖率把画面里任意一个框算作目标；scene4 按每帧两个名字是否出现计分，发现不了两人名字互换；scene5 在单人场景取分数最高的框作为目标，其余框上出现任何注册者名字都算误接收。scene2 另报有人时缺框的帧数，scene4 同一名字出现在两张脸上判失败。需要更严格的结果时，用 `experiments/annotate_boxes.py` 补目标框。

4. 录完后再打开 `Evaluation recording`，点 `Export evaluation manifests`。会话目录里会生成 `identity_manifest.toml`、`scenarios_manifest.toml`、`stability_segment.json` 和 `run_commands.txt`。
5. 在项目根目录按顺序执行 `run_commands.txt` 里的命令：重新安装照片图库和 τ，用 `app.py live --no-gui --frame-step 1` 回放五个场景，`scenario_score` 计分（不需要手工标框；`--pseudonyms` 沿用照片评估的假名），`output_stability` 统计 scene1 前 10 s。结果写入 `results/system_tests/<时间>/`。
6. Scene 2 的进出边界：按提示时间计分时，提示出现后人还要几秒才真正离开画面，这些帧会被误算成"空画面有框"。正式结果改为看视频逐帧标注边界：画面里看不到脸的任何部分算无人（身体可以还在），整张脸都在画面里算有人，脸被画面边缘切掉的过渡帧不计分。标注写在会话目录的 `scenarios_manifest.toml` 里（有注释），按提示时间的原版另存为 `scenarios_manifest.prompt_times.toml`，其计分结果在 `results/system_tests/<时间>/scenarios_prompt_times/`，供报告对照。
7. 性能：在接通电源、关闭其他占用 GPU 的程序后，把 `scene4.mp4`（两人）用同样的 `app.py live --no-gui --frame-step 1` 命令再回放 3 次，日志另存为 `logs/scene4_perf_r<k>.jsonl`，不覆盖计分用的日志；再用 `experiments.system_profile --logs <三份日志> --output results/system_tests/<时间>/profile_scene4` 汇总。这是无窗口吞吐，是窗口帧率的上限。演示在现场用 GUI 进行，不录制演示视频。

---

## 8. 单元测试

项目使用 Python 标准库 `unittest`（不依赖 `pytest`）：

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

---

## 9. 已知局限

- **检测在极小、重度遮挡与模糊人脸上的漏检**：在 WIDER FACE val（`score=0.5`）上，即使精度最高的 `SCRFD-10G@640`，`<16 px` 极小人脸召回率仅 0.1170，重度遮挡召回 0.2041，重度模糊召回 0.2947（来源：`results/D3/metrics.json`）。
- **性别标签口径与人群差异**：输出为 UTKFace 定义的二分类外观标签，不代表个人性别认同；在 UTKFace test 上 `B2_regression` 的 `Asian` 分组准确率（0.9067）低于其余族裔（0.9609–0.9731），0–2 岁婴幼儿组仅 0.7500（`Asian` 测试样本中 0–2 岁占 21.9%，来源：`results/P2_test/metrics.json`、`results/splits/utkface.csv`）。此外，`B2_regression` 验证准确率已达 95.05%，按 ≤5% 错误率定阈会使 `τ_g` 退化为 0.5035、几乎不拒识；在验证集上比较 1%–5% 的目标后改用 ≤3%（`τ_g=0.9891`，验证集接受 2,972/3,210），约 7.4% 的验证人脸会显示 `uncertain`（来源：`results/threshold_sensitivity/metrics.json`）。这一改动发生在 P2 冻结测试之后：`results/P2_test/` 仍按原 5% 规则报告（`τ_g=0.5049`），3% 一档的测试集数字只作描述，选择依据只有验证集。
- **年龄只做了回归与分段分类**：作业建议的扩展（序数回归或标签分布学习，如 DLDL）没有实现，`B2_regression` 与 `B2_groups` 的对比见 `results/P2_test/`。
- **小脸不估计属性**：检测框短边 < 32 px（`[analysis] min_face_px`）的人脸仍会画框和比对身份，但年龄、性别和表情显示 `unavailable (small face)`；远处人群里的人脸因此大多没有属性输出。
- **表情测试集内部有重复图**：去重只在分区之间做，分区内部沿用发布包。按文件 SHA1，BTFER 2,100 张中有 162 组完全相同的图（341 张，相当于 179 张重复，其中 5 组两份副本标签不同），AffectNet test 有 5 组（10 张，2 组标签不同）。这些副本按发布包原样计入 P3 指标（来源：`results/splits/btfer.csv`、`results/splits/affectnet.csv`）。
- **面部表情类别混淆与 `neutral` 召回下降**：`E1` 在 `fear ↔ surprise`（AffectNet test 71+66 例，BTFER 58+38 例）与 `anger ↔ disgust`（AffectNet test 57+56 例，BTFER 55+20 例）上混淆较多，且 `neutral` 召回由 `E0` 的 0.9675 / 0.9433 降至 0.5675 / 0.5733（来源：`results/P3_test/metrics.json`）。表情标签仅描述可见面部构型，不反映内在心理状态。
- **AffectNet 发布包划分来源**：所使用的 Kaggle `affectnetaligned` 图像已改名，无法确认为官方原划分，库内结果仅在本项目相同划分下可比（来源：`docs/method_notes.md`）。
- **身份识别样本很小**：只有 2 名注册者和 1 名未注册者，测试照片 45 张。测试集 0 错误（Rank-1 30/30，FAR 0/15，FRR 0/30）只能说明这组人分得开，真实错误率仍可能有几个百分点；k = 1/3/5、正脸与混合注册的对比在这组数据上没有分出差别；脸宽缩小实验（放在 1280×720 画布上）在 32 px 及以上没有错误，24 px 时 1/9 张漏检、检出的 8 张全部正确，样本太少，不能据此估计失败率（来源：`results/identity/photos/`）。scene4 中 ID_1 有 84/450 帧低于 τ 显示 Unknown，确认率 81.3%，离 80% 门槛很近（来源：`results/system_tests/20261128_222758/scenarios/metrics.json`）。
- **帧率只测了无窗口吞吐**：场景 4 无窗口吞吐（48.5 帧/s）是窗口帧率的上限，界面绘制和显示的开销没有单独测量。后台有其他程序占用 GPU 时，同一段视频只有 21.0 帧/s（来源：`results/system_tests/20261128_222758/profile_scene4/`、`profile_all/`），演示时要接通电源并关闭其他程序。
- **照片评估与视频的差别**：身份识别用的是手机照片，通常比实时摄像头画面更清晰、光线更好，因此照片上的识别率可能高于实时画面；实时情况由五个系统场景（尤其是 scene3–scene5）补充验证。
- **逐帧处理无跟踪导致的跳变风险**：作业禁止人脸跟踪与跨帧身份关联，边界帧上的标签与年龄区间端点仍可能逐帧跳变（来源：`docs/implementation_design.md`）。
- **纯 CPU 下重型检测难以实时**：`SCRFD-10G@640` 在 CPU 上单检测中位耗时 47.93 ms（20.9 FPS），再加上属性和身份模块后会更慢。无独显设备建议切换 `SCRFD-0.5G` 或增大 `frame_step`（来源：`results/D4/metrics.json`）。

---

## 10. 隐私、同意与删除

- 参与注册或录制的志愿者须先阅读并确认知情同意书：[docs/consent_form.md](docs/consent_form.md)。
- **本地存储位置**：注册别名与均值模板保存在本地 `gallery/templates.sqlite3`（启用 SQLite `secure_delete`，不保存注册原图）；志愿者照片保存在 `data/identity/photos/`，名字与假名对照表保存在 `data/identity/photos_eval/`；场景录像、会话清单和回放日志保存在 `data/identity/eval/`；校准视频保存在 `data/identity/`；GUI 回放与定阈日志保存在 `results/v1/` 与 `results/v3/`。以上目录均被 `.gitignore` 排除，不随代码或结果提交。
- **评估结果去标识**：`results/identity/photos/` 与 `results/system_tests/` 中的结果只使用 ID_k / UNK_k 假名，写入 `metrics.json` 前会检查有没有遗漏的真名；报告中不使用人脸图像。
- **删除流程**：在 GUI 中点击 `Delete` / `Clear gallery`，或运行 `app.py delete --name <ALIAS>` / `app.py clear` 删除模板；课程演示与评估结束后，手工删除 `data/identity/` 下的照片、对照表和录像会话目录，以及 `results/v1/`、`results/v3/` 下含别名或个人回放记录的日志。演示在现场进行，不录制演示视频；如另行录制，只按同意书中志愿者同意的范围使用，结束后一并删除。
- **用途边界**：本应用仅限受控课程教学演示与实验评估，**不得用于监控、考勤、门禁或任何会产生实质后果的自动化决策**。

## 相关文档

- [docs/implementation_design.md](docs/implementation_design.md)：开发与实验设计定稿
- [docs/method_notes.md](docs/method_notes.md)：方法选择理由、消融与失败样例分析
- [docs/results_summary.md](docs/results_summary.md)：自动生成的实验结果汇总表
- [docs/how_it_works.md](docs/how_it_works.md)：流水线与接口实现说明
- [docs/design_changes.md](docs/design_changes.md)：设计改动记录
- [docs/consent_form.md](docs/consent_form.md)：志愿者知情同意书模板
