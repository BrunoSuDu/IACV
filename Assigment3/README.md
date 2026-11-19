# Assignment 3 — Real-Time Facial Analysis

## V3 图形界面

`results/` 下的日志、清单和实验结果由对应命令在本地生成，不随代码提交。

在项目根目录运行。

```powershell
.\.venv\Scripts\python.exe app.py
```

- 顶部工具栏：在 **CAMERA** 里输入摄像头编号（如 `0`），或用 **Open video…** 选本地视频。**Use camera** 切回摄像头。**Start** 开始，**Stop** 停止。摄像头默认镜像，视频按原方向并以不快于源帧率的速度回放。状态标签显示当前操作。**Save replay log** 为这次运行保存本地 JSONL。
- 右侧 **MODULES** 卡片可开关三个模型模块、镜像、对齐小窗。**Frame step** 取 1、2 或 3，默认 1。跳过的源帧保持上一次完整画面。
- **Enroll** 输入名字或别名，阅读同意说明并确认志愿者同意。让对方单独入镜，等到收满 5 个有效帧。注册完立即生效，不需要先定阈：点 **Start** 后，分数达到阈值的脸显示姓名，其余显示 **Unknown**。同名替换、**Delete** 和 **Clear gallery** 都会要求确认。 [同意书](docs/consent_form.md)
- **Calibrate**（可选）用实测片段把默认阈值 0.40 换成针对本机摄像头和光照的阈值，只需在换模型或换场景时做一次，之后增删人员不必重做。使用摄像头编号采集。选择参加验证的已注册者，设置未注册者人数和每段时长。每段开始前单独确认录像同意，保持单人入镜。录像及清单留在本地 `data/identity/`，定阈日志自动写到 `results/v1/`。出现 **Validated threshold** 后，重新点 **Start**，用独立画面检验已注册者姓名、未注册者的 **Unknown** 和多人同框的标签位置。
- 底部状态栏显示窗口实际更新 FPS、帧到窗口延迟、进程 CPU（多核合计，可超过 100%）和内存、各阶段耗时的近期中位数和 p95（毫秒）、四个显示阈值的状态及各模型实际设备。NVML 可用时显示设备 0 的 GPU 利用率和显存，缺少读数时显示 **N/A**。
- 界面采用深色主题，并按系统缩放比例以原生分辨率渲染，窗口大小自动适配屏幕。

### 回放日志和一致性检查

GUI 回放日志保存在 `results/v3/`。CLI 可以用 `live --no-gui --log` 做全速回放。每个源帧都写时间和处理标记，已处理帧另写框、模型和显示状态。无窗口回放时，绘制和到窗口延迟为空。窗口丢弃的预览也会保留该帧的推理记录，并标明未提交显示。

同一个文件、图库和推理配置下生成两份日志，运行以下比较。默认 IoU 门槛为 0.99，比较在每个帧号内部进行。输出不一致帧数和第一处差异。

做输出稳定性评估时，用步长 1 回放预先标注的单人片段。用媒体时间计算连续有效输出之间的标签翻转和区间变化，漏检或缺失输出会断开片段。

```powershell
.\.venv\Scripts\python.exe app.py live --source data\identity\demo.mp4 --no-gui --frame-step 1 --log results\v3\first.jsonl
.\.venv\Scripts\python.exe app.py live --source data\identity\demo.mp4 --no-gui --frame-step 1 --log results\v3\second.jsonl
.\.venv\Scripts\python.exe -m experiments.replay_consistency results\v3\first.jsonl results\v3\second.jsonl
```

## 命令行备选

### V1 摄像头身份识别

使用项目现有的 Python 3.11 环境、本地 SCRFD 和 buffalo_s 的 ArcFace 权重。配置见 [configs/app.toml](configs/app.toml)，路径相对项目根目录。PowerShell 中从项目根目录运行。

1. 让一位同意参与的志愿者入镜，注册时输入 `yes`。画面只有一张脸时采样，累计 5 帧后保存本地模板。替换同名模板时显式加上 `--replace`。

   ```powershell
   .\.venv\Scripts\python.exe app.py enroll --name PersonA --source 0
   ```

2. 用摄像头新采一段已注册者验证视频，再采一段未注册者验证视频。按终端提示让指定的人单独入镜，取得该参与者对录像的同意后输入 `yes`。倒计时后，以正脸为主，轻微转头并换一两种表情。预览显示录制时间和人脸数，按 `Q` 或 `Esc` 中止会清理当前未完成的视频，已经存档的片段可在会话目录中查看。

   ```powershell
   .\.venv\Scripts\python.exe app.py calibrate --source 0 --capture-known PersonA --capture-unknown 1 --log results\v1\calibration.jsonl
   ```

   多位已注册者可重复传入 `--capture-known NAME`，姓名须已在当前图库。用 `--capture-unknown N` 指定未注册人数，至少一人。`--seconds` 默认 15 秒，`--countdown` 默认 3 秒。

   每次录制新建本地 `data/identity/calib_YYYYmmdd_HHMMSS/`。预览默认镜像，视频以 15 fps 存原始画面。`session.json` 记录每段的角色、同意确认、时间、实际帧数和 SHA256。完成后，程序回读视频并定阈，将 τ 写入应用配置，并记下定阈时的图库版本备查。`--log` 记录会话目录、视频哈希、抽样帧的候选和分数，以及最后的定阈汇总。每次使用新的日志路径。

   **用已存视频重跑。** 保持定阈时的图库和推理配置，将下面的目录替换为终端显示的会话目录。也可用自己准备的独立验证视频，按需要重复传入 `--known NAME VIDEO` 或 `--unknown VIDEO`。

   ```powershell
   $session = 'data\identity\calib_YYYYmmdd_HHMMSS'
   .\.venv\Scripts\python.exe app.py calibrate --known PersonA "$session\known_PersonA.mp4" --unknown "$session\unknown_1.mp4" --log results\v1\calibration_replay.jsonl
   ```

3. 打开摄像头，或用独立于注册和定阈的本地视频验收。摄像头预览默认镜像，文件回放按原方向显示。按 `M` 同时切换主画面和左下角小窗的方向，按 `A` 开关五点对齐预览，按 `Q` 或 `Esc` 退出。

   ```powershell
   .\.venv\Scripts\python.exe app.py live --source 0
   .\.venv\Scripts\python.exe app.py live --source data\identity\demo.mp4 --no-gui --log results\v1\demo.jsonl
   ```

没有为当前识别配置定过阈时，使用 `configs/app.toml` 里 `[recognition]` 的 `default_tau`（默认 0.40），状态栏显示 `Default threshold`。定阈成功后改用实测 τ，状态栏显示 `Validated threshold`。阈值只随模型和预处理配置失效，增删人员不影响。界面用 `ID sim` 标记最高身份余弦相似度。回放 JSONL 的 `source_time_s` 是媒体时间，`capture_monotonic_s` 是主机读取帧时的单调时钟时间。摄像头的 `source_time_s` 为空，空图库跳过提取时 `embedding_valid` 为空。

删除某人用 `app.py delete --name PersonA`，清空图库用 `app.py clear`。图库保存在本地 `gallery/`，只保存姓名或别名和模板。可用 `--device cpu` 指定 CPU，以及 `--gallery <目录>` 使用另一个本地图库。

同意范围限课程演示。请为校准和测试使用同意参与者的素材。课程结束后，在文件资源管理器中删除相应的 `data/identity/calib_*` 会话目录及其校准日志，再清理本地图库。

### V2 外观年龄、性别标签和面部表情

默认的 `configs/app.toml` 启用身份识别、外观年龄与性别标签、面部表情。画面上按 `I`、`G`、`E` 分别切换这三个模块。回放可用 `--no-identity`、`--no-age-gender`、`--no-expression` 控制初始状态，对应的正向选项用于开启。三个模块共用每帧的人脸检测结果。开启的属性模型缺权重或某张脸没有有效预测时，对应标签显示 `unavailable`。

```powershell
.\.venv\Scripts\python.exe app.py live --source 0
.\.venv\Scripts\python.exe app.py live --source data\samples\t1.jpg --no-gui --device cpu --log results\v2\sample.jsonl
```

默认配置使用 `genderage` 和 `ferplus`。可在 `configs/app.toml` 选择以下 ONNX 接口。

| 配置 | 输入 | 输出 |
| --- | --- | --- |
| `[age_gender]`，`profile = "genderage"` | 扩大 1.5 倍的 96×96 RGB 框裁剪，FP32 0–255 | 两个性别 logits 和年龄值 |
| `[age_gender]`，`profile = "b2_regression"` | 224×224 五点对齐，margin 0.25，RGB 与 ImageNet 归一化 | `age` 为年份，`gender` 为按 male、female 顺序排列的 logits |
| `[age_gender]`，`profile = "b2_groups"` | 同 B2 回归 | `age` 为第 5 节九个年龄组的 logits，`gender` 同 B2 回归。配置中提供按组顺序排列的 `age_group_medians` |
| `[expression]`，`profile = "ferplus"` | 64×64 灰度正方形框裁剪，FP32 0–255 | 8 个 logits，应用去除 contempt 后重排并做 softmax |
| `[expression]`，`profile = "e1"` | 224×224 五点对齐，margin 0.25，RGB 与 ImageNet 归一化 | 按 neutral、happy、sad、surprise、fear、disgust、anger 排列的 7 个 logits |

自训模型将 `model` 指向导出的 ONNX。模型输入采用 NCHW，支持动态 batch 或固定 batch=1。V2 的 JSONL 按脸记录原始点估计、分类候选和概率、实际显示状态，并记录各模型使用的后端、批量方式和配置签名。

用实际检测和属性配置的验证结果填写 `[age_gender]` 下的 `q`、`tau_gender` 以及 `[expression]` 下的 `tau_expression`。两节各自把验证日志中对应模块的 `config_id` 记为 `validation_id`。更换权重、检测或裁剪配置后按设计重新验证。未绑定 `q` 时显示近似外观年龄，未绑定分类阈值时显示 `uncertain` 和最高概率。性别标签使用 UTKFace 的二分类口径。

#### V2 验证与定阈

UTKFace 原图来自 [UTKFace 项目](https://susanqq.github.io/UTKFace/)，存放在 `data/utkface/part1`–`part3`，从文件名读取标注。固定检测器只检出一张脸时使用该框。零脸、多脸和不可读图片仍计入覆盖率分母。分区清单记录 SHA1，先做 SHA1 和 pHash 去重并排除标注冲突的重复组，再按年龄组和性别标签分层。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.check_scrfd
.\.venv\Scripts\python.exe -B -m experiments.prep_utkface
.\.venv\Scripts\python.exe -B -m experiments.calibrate_v2 utkface --device cuda
```

首次生成分区清单后，后续验证复用 `results/splits/utkface.csv`。重跑验证时用 `--output` 指向新目录。定阈脚本只读取清单中的 `validation` 记录，输出逐样本预测、实际配置和汇总结果。年龄取绝对误差的 80% 分位数，性别标签选接受错误率不超过 5% 的最低阈值。

UTKFace 验证集共 3,430 张，其中 3,210 张匹配单脸并得到有效预测。默认 V2 使用外观年龄区间半宽 q = 15.323 岁、性别标签阈值 τ_g = 0.952079，绑定到当前 SCRFD-10G 与 genderage 配置。完整结果在 `results/v2/utkface/metrics.json`。

表情沿用 [AffectNet Aligned](https://www.kaggle.com/datasets/yakhyokhuja/affectnetaligned) 发布包的 train、val、test，分别用于训练、调参和库内测试。编号 0–7 的人工确认结果在 [标签映射](configs/expression_labels.toml)，核对图和数据审计在 `results/C_data_check/`。保留两个数据集共有的七类，排除 `contempt`。

新工作副本首次准备表情数据时，生成分区并在调参集上复现补边对照。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.prep_expression_data
.\.venv\Scripts\python.exe -B -m experiments.select_expression_padding --device cuda
```

`results/splits/` 保存 AffectNet 和 BTFER 清单及排除记录。补边对照和表情定阈读取 AffectNet 包内 val 的 `split=validation`、`source_split=package_val` 行。BTFER 用于跨库评估。对照指标和拼图在本地 `results/C_pad_select/`。

在去重后的 AffectNet 发布包 val 上，每侧补边 50% 时 691 张图均匹配单脸，匹配率为 100%。该比例已写入裁剪配置。 [属性裁剪配置](configs/attribute_crop.toml)

用选定比例重跑定阈时，复用分区清单并用 `--output` 指向新目录。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.calibrate_v2 affectnet --device cuda --output results/v2/affectnet_pad_selected
```

默认 V2 应用 FERPlus 的表情阈值 τ_e = 0.6195172901870094。阈值绑定模型、检测配置和验证输入的补边规则。预测概率达到阈值时显示具体表情，低于阈值时显示 `uncertain`。原始场景图和摄像头帧直接检测。完整定阈结果在 `results/v2/affectnet_pad_selected/metrics.json`。

使用已保存的 `results/v2/affectnet_pad_selected/predictions.csv` 生成调参集错误诊断。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.analyze_ferplus --threshold '0.6195172901870094'
```

诊断图和统计写入 `results/v2/affectnet_pad_selected/analysis/`。重跑诊断时用 `--output` 指定新目录。

## Model acquisition

把课程项目使用的本地权重放到下列位置。默认 V2 使用 SCRFD-10G、ArcFace、genderage 和 FERPlus。

| 模型 | 项目路径 |
| --- | --- |
| SCRFD-10G（buffalo_l 的 `det_10g.onnx`） | `models/scrfd_10g_kps.onnx` |
| SCRFD-0.5G（buffalo_s 的 `det_500m.onnx`） | `models/scrfd_500m_kps.onnx` |
| YuNet（OpenCV Zoo） | `models/face_detection_yunet_2023mar.onnx` |
| ArcFace（buffalo_s 的 `w600k_mbf.onnx`） | `models/downloads/buffalo_s/w600k_mbf.onnx` |
| 外观年龄与性别标签（buffalo_s 的 `genderage.onnx`） | `models/downloads/buffalo_s/genderage.onnx` |
| FERPlus（[ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus)，MIT） | `models/emotion-ferplus-8.onnx` |

若 ArcFace 权重放在其他位置，在 `configs/app.toml` 设置 `[recognition]` 的 `model` 路径。
InsightFace 的预训练权重限非商业研究用途。模型权重保存在本地 `models/` 目录。
