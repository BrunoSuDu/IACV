# 任务：全面审查 Assignment 2 的提交包

你是这份课程作业的审稿人。请对即将提交的 Assignment 2 做一次尽可能全面的检查，找出一切会扣分、会让老师无法复现、或者内容前后不一致的问题。用中文回答。

## 规则（必须遵守）

1. **只读。** 不修改、不删除、不移动任何文件，也不重新打包。发现问题只报告，并给出修改建议。
2. **不跑长任务。** 不执行 notebook，不提取特征，不训练任何东西，不运行 `run_experiments.py`、`src.train`、`src.extract`、`src.deep_features`。允许运行 1 分钟以内、只读取文件的检查脚本（比如解析 CSV、notebook JSON、docx XML），以及下面"导入测试"里列出的命令。不确定是否超过 1 分钟的，先问我。
3. **不安装任何包，不联网下载。**
4. **以文件为证。** 每个结论都要给出文件路径和位置（行号、notebook 单元格序号、报告章节或页码、CSV 的行列）。没有亲眼核实的，标成"未核实"，不要猜。
5. 下面"已知并已说明的偏差"里的内容，除非你发现报告或 README 里**没有**写清楚，否则不要当成新问题报告。

## 文件位置（根目录 `D:\桌面\IACV`）

| 内容 | 路径 |
|---|---|
| 要提交的压缩包 | `Du_Pombo_Assign#2.zip` |
| 压缩包对应的文件夹 | `Du_Pombo_Assign#2/`（`README.md`、`Report/Report.pdf`、`Code/`） |
| 作业要求（权威标准） | `Assigment2/Assignment_2_Object_Recognition_and_Retrieval.pdf` |
| 报告源文件（葡萄牙语） | `Assigment2/report/Reconhecimento de objetos e pesquisa de imagens.docx`，PDF 在同一目录 |
| 开发用的工作目录 | `Assigment2/`（提交包里的 `Code/` 就是从这里复制的） |
| 老师提供的原始代码 | `Assigment2/code/`（含原始 `src/`、`README.md`、cyvlfeat wheel） |
| 老师提供的原始数据 | `Assigment2/data.zip`（约 1.5 GB，只列目录，不要解压） |
| 本机已有的 Python 环境 | `Assigment2/.IAVC_P2/`（venv，Python 3.11） |
| 上一次作业的提交包（格式参考） | `Du_Pombo_Assign#1.zip`、`Du_Pombo_Assign#1/` |

读取 docx 可以直接解析 `word/document.xml`，PDF 如果没有 `pdftotext`，就以 docx 为准，并检查 PDF 和 docx 是否是同一版本（修改时间、页数、表格数值）。

## 已知并已说明的偏差

- 数据集只有 `train` 和 `val`；`val` 当作测试集，`train` 的 20%（494 张，分层抽样）固定作为内部验证集，保存在 `data/protocol/inner_val_ids.txt`。
- 词典、描述子 PCA 和 GMM 是在划分内部验证集之前用整个 `train` 拟合的。
- `val` 在早期探索时被看过。
- 正样本只和 background 负样本比较排序。
- 手工特征看整张图，深度模型看中心裁剪。
- `data/images/` 和 `data/encodings/` 因为体积太大没有放进提交包。

## 检查清单

### A. 压缩包本身
1. 解压列表和 `Du_Pombo_Assign#2/` 文件夹是否完全一致（文件数、文件大小）。`testzip` 是否通过。
2. 是否有不该出现的文件：`__pycache__`、`.ipynb_checkpoints`、`*.saving.ipynb`、`~$` 锁文件、`.DS_Store`、虚拟环境、缓存、草稿版报告、写报告用的提示词（`docs/`）。
3. 是否缺少该有的文件：对照作业 PDF 的 "Code and reproducibility" 和 "Required report and submission" 两节，以及 `Du_Pombo_Assign#1` 的结构。
4. 文件名、目录结构是否合理；路径里有没有会在别的系统上出问题的字符；压缩包大小是否合理。

### B. 作业要求的覆盖情况（最重要）
逐条读作业 PDF，把**每个 Part、每个 Stage 的每个要求点，以及每一个 `Q:` 问题**列出来，对每一条给出：报告里在哪里回答（章节和段落）、notebook 里对应的证据（文件和单元格）、判断（完整 / 部分 / 缺失）。特别注意：
1. Part 1 Stage A–G：至少两个额外词典大小；全局直方图和空间金字塔的对比；Stage B 的训练集排序和 `RelevantVisualWordsDisplay` 可视化；Stage C 的 PR 曲线和 AP；Stage D 全部类别（airplane、motorbike、person、horse、car）；Stage E 的无归一化 / L1 / L2，并用验证集选择；Stage F 的 Hellinger 及归一化顺序；Stage G 的 10/25/50/100% 训练量、多个随机种子。
2. Part 2：VLAD、Fisher Vector；同样的分类器和划分；AP/mAP、特征维度、提取时间、存储。
3. Part 3：至少三个词典大小；A/B/C/D 四种条件；PCA 维度小于 K 且不超过训练样本数减一；准确率、macro-F1、mAP；被 PCA 去掉的维度百分比；codebook 拟合时间、编码时间、PCA 拟合时间、训练时间、单张推理时间、存储；至少三个种子或者说明了限制；BoVW 和 VLAD/FV 的区别。
4. Part 4：ResNet-18 最后三层分别做全局平均池化；ViT；DINOv2 ViT-S/14 用官方预处理；1/5/10/20/尽量多正样本的 few-shot，说明负样本怎么选；水平翻转只用于训练集；C 取 0.1–1000 的对数范围，画训练和验证曲线，用验证集选 C 后只测试一次；CLIP 零样本用官方预处理，单一提示词和多提示词模板对比，提示词不能用测试集选；Stage F 的正确和错误样例、显著性或注意力可视化。
5. Part 5：选定类别、语料库和查询集、真值定义、查询和语料之间没有近似重复；至少两种检索策略；P@5、P@10、P@20、Recall@K、AP、mAP；成功和失败的检索示例；特征提取时间、存储、查询时间；词典大小和 PCA 对检索的影响；不同查询的多样性；CLIP 文本措辞的敏感性；小语料库的局限。
6. 通用要求：每类 AP 和 mAP；混淆矩阵；在一个明确的阈值下的 precision 和 recall；说明正类和 AP 的计算约定；小数据实验至少三个种子，报告均值 ± 标准差；记录软件版本、模型标识、预训练权重、预处理、随机种子、超参数；记录硬件，以及计时是否包含预处理和模型加载。
7. 必需的对比表（BoVW、VLAD、FV、CNN/ViT、DINOv2、CLIP zero-shot 六行，含 Supervision、AP/mAP、特征维度、提取成本、推理成本）是否完整。

### C. 实验协议和测试集泄漏
1. 在所有 notebook 和 `src/experiments.py` 里，追踪每一个被"选择"的东西（归一化、空间布局、词典大小、C、PCA 维度、层、提示词、阈值、训练比例等），确认它们只用内部验证集选，没有用 `val`（测试集）。
2. 测试集是否只在最终报告时使用一次；所有方法是否使用同一批测试图像和同一套标签。
3. 数据增强是否只作用于训练集；PCA、标准化、GMM、k-means 等是否只在训练数据上拟合（除"已知偏差"里那条之外）。
4. Part 5 的查询图像是否被排除出语料库；近似重复检查是否真的做了、方法是否合理。
5. 有没有其他微妙的泄漏，例如用测试集统计量做归一化、用测试结果回头调整设置。

### D. 报告、表格、图和 notebook 输出之间的一致性
1. 报告里出现的**每一个数字**（AP、mAP、维度、时间、存储、百分比、样本数），都和 `Code/results/tables/*.csv` 或 notebook 输出逐个核对；列出所有不一致，包括四舍五入不一致。
2. 报告里的每张图，在 `Code/results/figures/` 里是否有对应文件，内容是否一致（可以比较图片哈希或尺寸，看 docx 的 `word/media/`）。
3. notebook 里每个 `to_csv` / `savefig` 生成的文件，是否都在 `results/` 里；`results/` 里有没有 notebook 不再生成的旧文件。
4. notebook 的 markdown 结论和代码输出是否一致；有没有过时的文字（数值改了，文字没改）。
5. 报告内部：图表编号、交叉引用、目录页码是否更新；摘要、各部分和结论里同一个数值是否一致；PDF 和 docx 是否同一版本。
6. 数据集统计（每类图片数）和作业 PDF 表格、`data/splits` 是否一致。

### E. 代码正确性
1. 对比 `Code/src/` 和老师原始的 `Assigment2/code/src/`，列出所有改动，逐个判断是否正确；README "Code reused" 一节对改动的描述是否完整准确。
2. 重点检查：AP / mAP / P@K / Recall@K 的计算（正类、平局处理、排序方向）；L1/L2/Hellinger 归一化及其顺序；`removeSpatialInformation` 的修正；VLAD 和 Fisher Vector 的归一化；PCA 拟合的数据；SVM 的类别权重、`max_iter`、收敛；flip 增强的特征平均；CLIP 的 logit 和余弦相似度；检索时的相似度计算。
3. 随机种子是否在所有随机环节都固定；多种子实验是否真的用了不同种子。
4. 计时方法：是否包含预处理和模型加载、单线程与默认线程、GPU 同步（`torch.cuda.synchronize`）。
5. 死代码、没有使用的导入、硬编码的绝对路径、只在本机能跑的写法。

### F. 可复现性
1. 假设老师只有这个压缩包和课程的 `data.zip`：按 `Code/README.md` 的步骤，从头到尾能不能走通？步骤顺序、命令、路径、需要的文件是否都对。课程 `data.zip` 解压后的结构（只列目录）和 README 要求的 `Code/data/` 结构是否一致。
2. `requirements.txt`、`env.yml`、`env-win.yml`：代码和 notebook 导入的每个包是否都会被安装；版本是否固定；CUDA 和 CPU 两种安装说明是否清楚；`env-win.yml` 里 wheel 的路径和 `Code/wheel/` 是否一致。
3. `run_experiments.py`：顺序和依赖关系（后面的 Part 读前面 Part 的表）是否正确。
4. 每个 notebook 需要的 encodings 目录，README 是否都说明了来源（课程提供、用包里的编码器提取、或 Part 4 自动生成）。
5. 导入测试（允许运行，都很快）：在 `Du_Pombo_Assign#2/Code` 目录下，用 `D:\桌面\IACV\Assigment2\.IAVC_P2\Scripts\python.exe -c "import src.encoders, src.features, src.utils, src.experiments, src.visualization, src.deep_models, src.deep_features"`，以及 `... run_experiments.py --help`，确认提交包里的代码能被导入。不要做其他运行。
6. 所有 notebook 是否都已执行、没有错误输出、执行顺序编号连续；notebook 元数据里的 kernel 和 Python 版本。

### G. 报告质量
1. 结构是否满足作业要求：标题、作者、任务说明、引言和背景、方法和实现细节（划分、预处理、超参数）、结果（汇总对比表和必需的图）、讨论（学习曲线、错误、提示词敏感性、计算成本、局限）、结论、参考文献。
2. **每个 Part 都要说明为什么选这个方法、为什么没有选其他方法。** 逐个 Part 检查有没有这样的理由，缺的列出来。
3. 参考文献：模型、论文、数据集、软件、复用代码是否都有引用；正文里引用的条目是否都在参考文献表里，反之亦然；格式是否统一。数据集（PASCAL VOC 等）是否引用。
4. 回答每个 `Q:` 时是否有证据支撑，而不是泛泛而谈；有没有和数据矛盾的说法、过度推断。
5. 葡萄牙语的语法、术语一致性、错别字；图表标题是否清楚；单位是否标注。
6. 报告是否超出页数限制（作业 PDF 如有规定）。

### H. 隐私和合法性
1. 提交包里有没有密钥、token、密码、个人本机路径（例如 notebook 输出里的 `D:\桌面\...`）、不该公开的邮箱。
2. 有没有不能再分发的数据或大模型权重。VLFeat/cyvlfeat 的许可是否允许随作业分发。

## 输出格式

1. **结论（3–5 句）：** 能不能直接提交；如果不能，最关键的是什么。
2. **问题清单**，按严重程度分三级，每条都包含：问题、证据（文件和位置）、为什么重要、建议怎么改：
   - **必须改**：会明显扣分、无法复现、数值错误、测试集泄漏、缺少作业要求的内容。
   - **建议改**：不一致、说明不清楚、可能被质疑的地方。
   - **可选**：措辞、格式、小优化。
3. **作业要求覆盖表**：B 部分列出的每一个要求点和 `Q:`，一行一条，写上"完整 / 部分 / 缺失"和证据位置。
4. **数值核对表**：报告里核对过的数值、来源文件、是否一致。
5. **未能核实的项目**，以及原因。

不要修改任何文件。审查完以后，等我决定改哪些。
