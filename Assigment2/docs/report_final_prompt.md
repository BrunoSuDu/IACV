# 任务：最后一轮修改——删掉没必要的自我批评，补上最后几项

文件：`Assigment2/report/Reconhecimento de objetos e pesquisa de imagens.docx`（以及 PDF）。修改前先备份到 `report/_v17/`。
规则：正文（不算封面、目录、参考文献）不能超过 16 页；不改已有的数字；新加的数字都要能在 `results/tables/` 里找到（读 CSV 时加 `keep_default_na=False`）。

## A. 删除或改写没必要的自我批评

判断标准是：作业要求我们做的事、课程材料本来就这样做的事，或者已经测量并解释过的事，都不算局限，不要再写成问题。作业里的 Q 明确要求讨论的局限（比如 saliency 图能说明什么、prompt 是否在测试集上选、检索语料库太小）必须保留。

需要删除的句子：
1. 第 4 节："O val já tinha sido inspecionado na exploração inicial."（课程起始 notebook 本来就在 val 上评估；所有选择都在 inner val 上做，测试集只用一次，协议一节已经写了。）
2. 第 4 节："O DINOv2 foi carregado de main por Torch Hub, sem commit fixado."（课程提供的 deep_models.py 就是这样加载的，权重文件是固定的。这属于 README 的范畴，不是实验的局限。）
3. 第 4 节："A classificação binária avalia classes contra fundo."（这是作业 Stage B 规定的任务定义，不是局限。第 3 节已经解释了 AP 接近 1 时应该怎么理解。）
4. 第 4 节："Na pesquisa, a relevância depende das anotações, da prevalência e das consultas."（Part 5 已经用实验回答过，这里只是空泛的重复。）
5. 第 4 节："Os métodos locais analisam a imagem inteira e os profundos usam recorte central."（各自都用官方预处理，协议一节已经写了，Part 4 也已经测量过影响。）
6. Part 2：删掉 "A concatenação VLAD deste controlo superou a configuração selecionada no teste, com 0,7795 face a 0,7539, embora ficasse abaixo na validação, com 0,7152 face a 0,7233."。这里拿一个没被选中的对照配置去和正式配置在测试集上比较，用两种不同归一化下的布局对照来下关于选择的结论，没有分析价值。
7. 结论：删掉整段 "Vantagens em validação podem inverter-se. …"（包括 FV 和 VLAD 两句）。FV 的布局对比只是"测试集上没有显著差异"，Part 2 已经写了，不值得作为全文结论之一。腾出来的位置给下面 B 部分的决策表。
8. Part 1 Etapa D：删掉 "Estes contrastes e exemplos isolados não estabelecem a causa dos erros."。前面已经用了"compatível com a hipótese"，这句是重复的免责声明。
9. Part 1 Etapa B：删掉 "Isolar o efeito do fundo exigiria mascará-lo ou substituí-lo."。同样的意思在 Part 4 Etapa F 回答 saliency 那个 Q 时已经写了，那里保留。
10. Part 4 Etapa A：删掉 "As comparações entre famílias incluem diferenças de pré-processamento e pré-treino (Tabela 7)."。比较不同的模型家族本来就是这一节的目的。
11. Part 4 Etapa C：把 "A reflexão poderá prejudicar classes definidas pela orientação ou por sinais assimétricos, hipótese que este controlo não isolou." 改成直接回答作业的 Q："A reflexão pode prejudicar quando a orientação tem significado, como em texto, sinais de trânsito ou ações com mão dominante; as cinco categorias não têm essa assimetria."

需要改写成正面回答的句子：
12. Part 1 Etapa G：把 "Avaliar o efeito da diversidade exigiria comparar conjuntos com igual número de exemplos." 改成真正回答作业的 Q（更多样本还是更多样性更有帮助）：曲线还没有饱和，所以更多样本仍然会带来提升；最难的错误集中在小物体和不常见的场景，所以补充这类正样本，可能比再增加典型样本更有帮助。
13. 第 4 节关于编码器的那句，改成说明原因："Seguindo os codificadores fornecidos pela UC (BoVW K = 512, VLAD e FV), todos os vocabulários, a PCA dos descritores SIFT e o GMM foram ajustados no train completo, sem rótulos. A seleção supervisionada usou estes codificadores fixos."

保留不动（这些是作业要求讨论的，或者是对结论适用范围的准确说明）：
- 验证集很小、稀有类别只有 22–28 个正样本那句；
- bootstrap 区间只覆盖测试集抽样那句；
- saliency 图只能说明相对响应、不能证明因果（作业 Part 4 Stage F 的 Q）；
- 不能在测试集上选 prompt（作业 Part 4 Stage E 的 Q）；
- 003470 的标注、近重复、语料库大小的影响（作业 Part 5 的 Q）；
- horse 那句说明 PCA 拆成两步的实验只在 motorbike 上做过；
- 对 BoVW 中心化结果的推测（已经标明是推测）。

## B. 补上最后几项

14. 表 7 加一列 "Treino SVM (s)"，数据来自 `required_comparison_table.csv` 的 `SVM training (s)` 列：BoVW 0,816、VLAD 1,256、FV 4,629、ResNet-18 0,019、ViT-B/32 0,014、DINOv2 0,012、CLIP + SVM 0,035，CLIP zero-shot 写 "—"。
15. 结论最后一段（关于成本的那两句）换成一张小决策表，标题类似 "Escolha recomendada por cenário"，5–6 行，每行写场景、选择、证据：
    - 有标签，追求最高分类 mAP：CLIP + SVM（测试 0,9913）
    - 每类只有很少的正样本：CLIP + SVM（验证集上 1 个正样本 0,8779，5 个正样本 0,9614；数据来自 `part4_clip_few_shot.csv`，和 DINOv2 用的是同一套少样本协议）
    - CPU 单线程、提取成本要低：ResNet-18（48,1 ms，测试 0,9712）
    - 不训练分类器、用图片做检索：DINOv2（在 motas 和 cavalos 两个类别上都名列前茅，motas 的 P@20 是 0,8344，cavalos 的 mAP 是 0,8592）。不要写 ViT-B/32，它只在 motas 上 mAP 最高，在 cavalos 上是深度方法里最差的。
    - 概念可以用文字描述时：CLIP 文本 query（motas 用一句话就能达到 0,8813，但在 cavalos 上不如 DINOv2）
    - 只能用手工特征：FV（测试 0,7933）；存储受限时用 FV + PCA 1024（0,7921，每张图 4 KiB，原来是 80,5 KiB）
16. 结论里提到 "«motorbike» liderou (AP 0,8813)" 的地方，改成 "uma única consulta textual («motorbike») obteve AP 0,8813"，说明这是一句话的结果，不是多次 query 的平均。

## C. 仓库里两份过时的文档

17. 根目录 `README.md`（`D:\桌面\IACV\README.md`）的作业表格里，Assignment 2 那一行现在还写着 `` `Assigment2/`（后续创建） | 后续单独整理。 ``。改成和 Assignment 1 同样的格式：目录列写成链接 `[Assigment2/](Assigment2/)`；内容列写一句简介："手工编码（BoVW、VLAD、Fisher Vector）、预训练表示（ResNet-18、ViT-B/32、DINOv2、CLIP）的物体识别与图像检索；实验 notebook 在 `experiments/`，运行说明见 Assignment 2 README。"。再在文件末尾，仿照 Assignment 1 的写法，加一段进入 `Assigment2` 文件夹的命令和指向 [Assignment 2 README](Assigment2/README.md) 的链接。不要改 Assignment 1 的内容。
18. 用 `git rm` 删除 `Assigment2/HANDOFF.md`。这是组内的工作记录，里面还写着"报告 por fazer"和旧的结果（比如 FV 0,7925），已经被 README 和最终报告取代，git 历史里仍然能找回。删之前先搜一遍，确认没有别的文件链接到它（`Assigment2/docs/` 下的 prompt 文件不算）。
19. 不要 commit，改完告诉我改了哪些文件。

## 完成后

导出 PDF，告诉我正文页数，并列出实际删除和修改了哪些句子。
