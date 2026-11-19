# 报告修改清单（根据两次 Codex 审查，已逐条核实）

所有修改都只是改文字或补数字，**不需要重跑任何实验**。数字都取自 `results/tables/` 里的 CSV。
改完后在 Word 里**更新目录**，再导出 PDF，然后重新打包。

---

## 一、视情况而定

### 1. dHash（Parte 5，Etapa A，约第 13 页）
提交的代码只用了 DINOv2 余弦和灰度相关两种筛查，没有 dHash。
**如果人工检查时确实用过 dHash，可以保留，最多改成"inspeção manual, fora dos notebooks"。** 如果没有用过，就删掉：

- 原文：`A inspeção visual usou estas semelhanças e o dHash.`
- 改为：`A inspeção visual usou estas semelhanças.`

### 2. 局限性一节的测试集说明（§4，约第 17 页）——可选
说明额外的测试集对比只是分析，不加也可以。
如果要加，放在 §4 第一段（以 "Seguindo os codificadores fornecidos" 开头）**末尾**：

> As configurações principais foram fixadas na validação interna. Os restantes resultados de teste, como a comparação de disposições da Parte 2, as variantes de PCA e sementes da Parte 3, o pré-processamento do DINOv2 na Parte 4 e as formulações de texto da Parte 5, são análises e não alteraram as escolhas. O teste contém ainda dois pares de ficheiros idênticos (000338/007284 e 000949/005042), herdados do conjunto fornecido.

---

## 二、建议改

### 3. 表 3：补 4 个准确率，改表注（Parte 3，约第 8 页）

| 行 | Exatidão |
|---|---|
| VLAD | 0,8727 |
| VLAD + PCA | 0,8761 |
| FV | 0,8892 |
| FV + PCA | 0,8875 |

表注最后一句：
- 原文：`O travessão assinala valores ausentes.`
- 改为：`Na seleção de C, a PCA para 1 024 ficou limitada a N − 1 componentes (mínimo 904) nas tarefas com menos imagens de treino interno; no treino final usou 1 024.`

### 4. 图 1 不是"贡献最大"（Parte 1，Etapa B，约第 4–5 页）
课程提供的函数打出的分数，是"SVM 权重在各区域上的平均值 × 整张图的 Hellinger 直方图"，只是近似值。

正文：
- 原文：`a palavra de maior contribuição no verdadeiro positivo mais bem classificado incidiu sobretudo no asfalto`
- 改为：`a palavra com maior pontuação aproximada (peso médio do SVM entre quadrantes × histograma Hellinger global) no verdadeiro positivo de teste mais bem classificado incidiu sobretudo no asfalto`

图注：
- 原文：`Figura 1. Palavra visual com maior contribuição no positivo de mota mais bem classificado com Hellinger.`
- 改为：`Figura 1. Palavra visual com maior pontuação aproximada no positivo de teste de mota mais bem classificado com Hellinger, segundo a função fornecida.`

### 5. VLAD 的基线其实已经按区域做过 L2（Parte 2，Etapa H，约第 6 页）
`encoders.py` 调用 cyvlfeat 时用了 `unnormalized=False`，所以每个区域提取出来就已经是单位向量。

- 原文：`Na comparação de validação, L2 global obteve 0,6822`
- 改为：`Na comparação de validação, sobre o VLAD extraído, já normalizado em L2 em cada quadrante, uma L2 global obteve 0,6822`

### 6. 表 4 补上多模板组合（Parte 4，Etapa E，约第 12 页）
notebook 已经做了，报告漏了。在表 4 加一行：

| Estilo | mAP | Exatidão top-1 |
|---|---|---|
| Conjunto de todos os estilos | 0,8486 | 0,8961 |

在表 4 前后的正文里加一句：

> A média de todas as formulações obteve 0,8486 de mAP e 0,8961 de exatidão top-1. Selecionámos pelo mAP, a métrica da pesquisa por classe; pela exatidão top-1, o conjunto e a cena do mundo real seriam preferidos.

### 7. 马的那一对图写得更明确（Parte 5，约第 15–16 页）
在 `A consulta 007570 e a imagem 002261 mostram o mesmo cenário, cavalo e treinador em ações distintas.` **后面**加：

> Pertencem à mesma sessão e passaram a triagem, pelo que o mAP de horse pode estar ligeiramente sobrestimado.

### 8. 表 9 的表注列出 CLIP 阈值（约第 17 页）
在表注末尾加：

> Limiares de cosseno: motorbike 0,2445, aeroplane 0,2581, person 0,2104, horse 0,2605 e car 0,2367.

---

## 三、可选

### 9. "Diverse" 其实没有随机集分散（Parte 5，Etapa A）
三个随机集的平均余弦是 0,2476–0,2729，比 Diverse（0,3669）还低。

- 原文：`O cosseno médio entre pares foi 0,3669 em Diverse e 0,6608 em Similar.`
- 改为：`O cosseno médio entre pares foi 0,3669 em Diverse, 0,6608 em Similar e 0,2476–0,2729 nos conjuntos aleatórios. Diverse cobre os cinco grupos, mas não é o conjunto mais disperso.`

### 10. 表 10 的"低内存"推荐补上投影矩阵
- 原文：`FV. Com memória limitada, FV + PCA para 1 024 dimensões.`
- 改为：`FV. Com memória limitada, FV + PCA para 1 024 dimensões (4 KiB por imagem, mais uma projeção fixa de cerca de 80 MiB).`

### 11. 表 7 的表注区分"没测"和"不适用"
- 原文：`O travessão assinala um regime sem medição.`
- 改为：`O travessão assinala um regime não medido (CPU padrão e GPU nos descritores manuais, medidos apenas numa thread de CPU) ou não aplicável (o CLIP zero-shot não treina SVM).`

---

## 不改的项目及原因

- **重跑马的检索实验（第二份审查的 M1）：** 那两张图是同一场景、不同动作，不是重复图片。只影响 15 个查询中的 1 个，而且马只是附加实验。按第 7 条写清楚就够了。
- **在报告里新增图（基线 PR 曲线、正例热图）：** 图 3 已经有 PR 曲线，热图的正例在正文里有文字描述。加图会增加页数，收益不大。
- **重新提取 DINOv2 特征、统一排序并列的规则、清理 notebook 输出里的本机路径：** 都需要重跑实验，而且不影响任何结论。
