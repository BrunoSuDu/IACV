# Part 1 最终实现状态与审查记录

更新日期：2026-10-08。正式 benchmark 已由用户手动完成；结果库存验证通过，报告已成功生成。
本次 Codex 只读审查源码、结果与 provenance，并修复后处理及文档；未执行真实图像实验、模型推理或正式报告重生成。
完整审计、问题等级、测试与证据已归档到 `archive/history/part1_audit/`。本文件保留 Part 1 的实现记录；当前两部分的导航和入口见根目录 README。

## 最终协议与库存

协议为 `part1-17x40-v1`，正式目录为 `results/part1-17x40-v1/`，已有报告为 `comparison/`。
10种主要方法组成17种主要 method/matcher combinations：7种BF方法各用Ratio与Cross-check，
另有SuperPoint+LightGlue、SIFT+LightGlue、SuperPoint+SuperGlue。

| 集合 | 实验单位 | Primary records | Auxiliary controls |
|---|---|---:|---:|
| HPatches | 116 sequences / 580 pairs；illumination285、viewpoint295 | 9,860 | 1,160 |
| Synthetic Geometry | 固定8来源 × 28 settings（含唯一identity） | 3,808 | 448 |
| Synthetic Photometric | 固定8来源 × 12 settings | 1,632 | 192 |
| Synthetic 总计 | 320 unique source/settings pairs | 5,440 | 640 |
| HPatches + Synthetic | 两个分开报告的benchmark | 15,300 | 1,800 |
| GRAF | 2 pairs | 34 | 4 |
| Auxiliary 合计（含GRAF） | SIFT-compatible BF Ratio/Cross-check | 不计入主组合 | 1,804 |

HPatches和Synthetic均运行Ratio/Cross-check。FAST/BRIEF另有12选定pairs上的84/24条记录。
主表、compatible controls、GRAF与supplementary分开统计，不能把auxiliary计入15,300。

## 模块与调用路径

| 模块 | 当前职责与确认内容 |
|---|---|
| `run_part1.py` | 正式参数约束；all/experiments及各诊断阶段；report分支在实验入口之前返回；非空输出拒绝 |
| `src/main.py` | 独立数据集入口；显式BF策略与learned组合不兼容时拒绝；不用于拼接严格matcher-only正式对照 |
| `src/features.py` | 10配置、7BF方法、learned matcher注册、独立compatible BF control、共同features接口 |
| `src/detectors.py`, `src/descriptors.py`, `src/classical_pipeline.py` | OpenCV detector/descriptor参数、cap2048、descriptor-retained点与dtype/维度、分开计时 |
| `src/matching.py` | 严格ratio<0.8、k=2、greedy一对一；crosscheck真正mutual NN；binary Hamming / float L2 |
| `src/learned_features.py` | pinned SuperPoint/SIFT-compatible；RootSIFT、scales/oris与device；共享native features、local checkpoints、模型manifest |
| `src/superglue_adapter.py` | 固定官方源码/权重Git blob校验；outdoor；scores/像素坐标保留、描述子布局转置、mutual输出校验 |
| `src/evaluation.py`, `src/homography.py` | GT correctness及精确分母、最大一对一GT对应；RANSAC使用raw matches，GT仅用于评价；失败留行和NaN |
| `src/transformations.py`, `src/photometric.py` | 28 geometry + 12 photometric settings；原图到target的float64 H；fixed canvas；独立强度公式 |
| `src/feature_masks.py` | cap后统一support后过滤；native字段与索引同步；不补点；fingerprint含scores/image_size |
| `src/datasets/` | GRAF/HPatches路径、116序列、冻结8源图与缺输入拒绝 |
| `src/experiments/runner.py`, `run_synthetic.py` | 按feature source共享提取；reference缓存；分别计时matching；hash/ID与progress/complete |
| `src/experiments/protocol.py`, `inventory.py`, `reporting.py` | 正式参数、输出保护、input/code身份、精确组合库存、raw与分组摘要 |
| `src/experiments/build_report.py` | 只读校验已完成结果、primary/control分离、paired tables、source/sequence统计、curves与设备计时 |
| `src/experiments/uncertainty.py` | 2,000次seed0 cluster bootstrap、valid counts、leave-one-out；全NaN无警告 |
| `src/experiments/run_supplementary.py`, `src/brief.py` | FAST threshold/nonmax与SIFT对照；教学BRIEF uniform/Gaussian，固定seed与patch |
| `src/timing.py`, `src/image_io.py`, `src/visualization.py` | 同步阶段计时、中文路径、定性match展示上限不影响定量统计 |
| `tests/` | 已知数值/数组、tensor契约、mock orchestration、输出保护、库存与新报告回归；opt-in推理/smoke不执行 |

SuperPoint BF Ratio/Cross-check、LightGlue、SuperGlue共用同一份features和实际extraction measurement。
Compatible RootSIFT BF两策略与SIFT+LightGlue也共用同一次提取，真正隔离matcher差异。
原SIFT BF与SIFT+LightGlue的detector参数和normalization不同，必须作为不同完整配置比较。
正式CSV中每个相应配对的hash与extraction ID校验通过。

## 后处理修复与统计语义

全NaN timing分组是联合提取与分开计时之间的预期缺失，不能填0。
`observed_statistics`先检查有效观测数；没有观测时mean/median/std保持NaN、valid_count=0，
否则仍调用原pandas reductions（sample std）。Bootstrap的cluster权重、seed、分子/分母和CI规则没有改变。
同一保护也用于全失败homography与全缺失paired delta的median，避免无效reduction警告。

Matcher comparison的first/second mean分别按各自有效值计算，paired delta只按双方同时有效的行计算。
修复后另给每方valid count及paired means，避免把不同分母的两个mean之差误读为paired delta。
Homography error是有效估计的条件统计；失败必须结合success rate、failure count、3/5px accuracy解释。

HPatches按sequence在illumination/viewpoint内bootstrap；Synthetic按固定source在每个type/level内bootstrap。
category在Synthetic中就是transformation_type，参数相同但type不同不会合并。Identity只在curve中引用，
不新增raw测量，不把40个设置当作40个独立场景。

Runtime排除I/O、detector/descriptor和模型初始化、主要transfer、GT、mask、RANSAC与画图。
BF matching外层计时包含BFMatcher对象创建与输出整理，learned matching测forward，输入适配/输出转换在外；
设备和边界必须注明，不能据此声称相同硬件的end-to-end加速比。Descriptor memory仅数组载荷。

## 版本、结果管理与完成状态

实验HEAD：`33a0cb01ef2dbf6f6a24419f89738dca6262a55b`。
实验code/config SHA-256：`67084e64d568b688944f4bf628c86dcb71e06c72ffacf2eb0e220dae32c5dd5d`。
审查开始时工作区干净，该源码身份与全部正式metadata一致；修复后源码身份另记在审计证据中。
未来独立新报告的validation.json保留原code_sha256，并另列experiment_code_sha256与report_code_sha256。
现有metadata/validation.json不改写，不自动commit/push。

`.gitignore`已包含`/results/`、`/models/`、`data/`、`.venv/`与`tmp/`；正式产物在磁盘保留。
本次没有删除、覆盖、清空、迁移原结果；没有取消任何文件的Git跟踪。

只读库存校验：

```powershell
.\.venv\Scripts\python.exe src/experiments/build_report.py --validate-only
```

输出为 `graf=34, hpatches=9860, synthetic=5440; auxiliary={'graf': 4, 'hpatches': 1160, 'synthetic': 640}`。
正式报告`comparison/`已由用户成功生成。本次仅在内存核对统计，不创建comparison_reviewed。
需要独立重生成时必须先由用户明确同意，再使用全新目录，命令和环境复现细节保留在README。

## 未验证事项与分析准备

本地所有所需checkpoint与官方SuperGlue源码/LICENSE已存在，且只读identity校验通过；不再声称缺模型。
实验完成与库存完整已有证据，但本次没有重新做模型推理或跨机器复现。
八图视觉多样性、所有PNG逐张视觉质量、训练数据与测试场景的潜在重叠仍为UNVERIFIED。
Mask属于有限支持近似，不能证明完全去除scale-space/CNN/padding/top-k影响。
Part 2、panorama、blending和RANSAC threshold sweep仍在本次范围之外。

没有发现必须重跑现有实验的科学有效性BLOCKER；可以开始Part 1结果分析与Assignment报告的对应章节。
请结合有效观测数、失败率、median与极大有限error，并区分CPU/GPU及不同计时边界。
