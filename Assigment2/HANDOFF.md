# Assignment 2 — Estado atual e próximos passos

Documento para o colega e para o agente que o ajude. A referência é sempre o enunciado, `Assignment_2_Object_Recognition_and_Retrieval.pdf`. **Entrega: 8 de novembro de 2026.**

## Resumo

| Parte | Estado |
|---|---|
| Parte 1 — BoVW | Corrigida e executada do início ao fim |
| Parte 2 — VLAD / Fisher Vector | Corrigida e executada do início ao fim |
| Parte 3 — Vocabulários grandes e PCA | Corrigida e executada do início ao fim |
| Parte 4 — CNN, ViT, DINOv2, CLIP | **Por fazer** (`experiments/part4_pretrained.ipynb` está vazio) |
| Parte 5 — Recuperação de imagens | **Por fazer** (ainda não existe notebook) |
| Relatório, README e scripts | **Por fazer** |

Só se devem acrescentar experiências que o enunciado peça. Foram retiradas de propósito extensões fora do enunciado, como validação cruzada, PCA partilhado e whitening.

## Regras que as Partes 4 e 5 têm de seguir

Estas regras mantêm os métodos comparáveis. Não as alteres sem acordo.

1. **Divisão dos dados.** Os dados não têm conjunto de teste, por isso:
   - o `val` fornecido é usado como **teste**;
   - a validação é a divisão interna fixa em `data/protocol/inner_val_ids.txt` (20% do train, estratificada). Não a geres de novo.
2. **Carregamento.**
   - `utils.loadDevSubset(cat, enc, "train" | "val")` serve para escolher configurações.
   - `utils.loadEncodingSubset(cat, enc, "train" | "val")` serve só para o treino final e para o teste.
3. **Seleção.** Escolhe uma única configuração por método para todas as categorias, pelo mAP da validação interna. Nunca escolhas nada com base nos resultados de teste. Avalia a configuração escolhida uma vez no teste.
4. **Classificador.** Usa `utils.fit_svm(X, y, C, seed=42)` (hinge, `max_iter=5000`, `tol=0.001`) e regista a convergência.
5. **Negativos e AP.** Os negativos são as imagens `background`, como devolve o carregador. O AP é `average_precision_score` com a classe 1 como positiva.
6. **Formato das características.** Guarda em `data/encodings/<nome>/<categoria>_<train|val>.npz`, incluindo `background`, com os campos `file_names` (ID sem extensão) e `histograms` (uma linha por imagem; o nome vem do código original). Assim, os dois carregadores funcionam sem alterações. A pasta `data/encodings/` está no `.gitignore`.
7. **Custos.** Regista dimensão, tempo de extração, tempo de treino, tempo de inferência e armazenamento. Indica o hardware e se os tempos incluem pré-processamento e carregamento do modelo. Mede com aquecimento e usa a mediana de várias medições.

## Como executar as Partes 1–3

Abre os notebooks na pasta `experiments/` com **Run All**, por esta ordem: Parte 1, Parte 2, Parte 3. A Parte 2 lê a configuração da Parte 1, e a Parte 3 lê resultados das duas anteriores. Demoram cerca de 6, 10 e 16 minutos.

Os resultados vão para `results/tables/` e `results/figures/`. Essa pasta está no `.gitignore`, por isso cada pessoa tem de a gerar, ou tirar as figuras das saídas guardadas nos notebooks.

Na linha de comandos, num Windows com codificação diferente de UTF-8, define antes `PYTHONUTF8=1`.

Antes da Parte 3, confirma que existem as codificações `horse` e `car` para K256 e K1024. Se faltarem, gera-as na pasta `Assigment2/`:

```bash
python -m src.extract -e data/encoders/bovw_K256_C0.npz --catg horse car
```

```bash
python -m src.extract -e data/encoders/bovw_K1024_C0.npz --catg horse car
```

## Resultados finais das Partes 1–3

Valores de teste. Estes são os números a usar no relatório.

| Categoria | BoVW | VLAD | Fisher Vector |
|---|---:|---:|---:|
| Motorbike | 0.6844 | 0.7456 | 0.8000 |
| Aeroplane | 0.7564 | 0.7592 | 0.7758 |
| Person | 0.7809 | 0.7687 | 0.8175 |
| Horse | 0.6837 | 0.6959 | 0.7532 |
| Car | 0.7574 | 0.8002 | 0.8163 |
| **mAP** | **0.7326** | **0.7539** | **0.7925** |

| Método | Configuração | Dimensão | Extração + codificação (ms/imagem) | Treino SVM (s) | Inferência (ms/imagem) |
|---|---|---:|---:|---:|---:|
| BoVW | Pirâmide 1+2x2, K=1024, Hellinger, C=10 | 5.120 | 244 | 0.85 | 0.07 |
| VLAD | K=32, C=80, signed sqrt + L2, C=10 | 10.240 | 184 | 1.27 | 0.21 |
| Fisher Vector | K=32, C=80, signed sqrt + L2, C=10 | 20.608 | 262 | 3.50 | 0.21 |

Tempos medidos num Intel Core i7-12700H, a incluir leitura da imagem e pré-processamento, sem carregamento do modelo. Os valores são aproximados e variam com a carga da máquina.

As conclusões detalhadas estão na última célula de cada notebook.

## Parte 4 (páginas 9–11)

O enunciado exige **ResNet-18 e ViT** para as características profundas (página 14). `src/deep_models.py` já tem `getModel` (`resnet18`, `vit_b_32`, `dinov2_vits14`, `clip_vit_b_32`) e `IntermediateFeatureExtractor`. Falta extrair e guardar as características de todas as imagens.

- [ ] **Stage A — CNN:** ResNet-18 congelada, com global average pooling em cada uma das 3 últimas camadas. Interpreta-as como `layer2`, `layer3` e `layer4` e indica isso no relatório. SVM linear, comparação com BoVW, VLAD e FV. Inclui também o ViT.
- [ ] **Stage B — DINOv2:** ViT-S/14 congelado, com embedding global guardado e normalizado. Reporta AP por classe, mAP, matriz de confusão, dimensão, tempo de extração e custo de inferência.
- [ ] **Stage C — Poucos exemplos:** escolhe uma representação e usa 1, 5, 10, 20 positivos e o máximo praticável. Compara sem aumento e com flip horizontal, só no treino. Indica como escolheste os negativos. Faz o gráfico de AP de validação, com média e desvio-padrão em várias amostragens.
- [ ] **Stage D — C:** avalia C = 0.1, 1, 10, 100 e 1000 na validação. Faz o gráfico de treino e validação. Avalia a configuração escolhida uma vez no teste.
- [ ] **Stage E — CLIP zero-shot:** classifica pela maior similaridade entre as cinco categorias, com matriz de confusão e métricas por classe. Para AP/mAP, ordena as imagens pela similaridade ao prompt da classe. Compara um prompt com um pequeno conjunto de prompts, escolhidos sem usar o teste.
- [ ] **Stage F — Análise visual:** exemplos certos e errados de CNN, DINOv2 e CLIP, com mapas de ativação ou similaridade de patches.

**Decisão necessária antes da matriz de confusão do CLIP:** os dados têm várias etiquetas. Cerca de 300 imagens, em cada divisão, pertencem a mais do que uma categoria, e as imagens `background` não pertencem a nenhuma das cinco. Define uma regra (por exemplo, usar só imagens com uma etiqueta), aplica-a de forma consistente e indica-a no relatório.

## Parte 5 (páginas 11–12)

A saída tem de ser uma lista ordenada por similaridade, **sem classificador**. Os resultados das Partes 1–4 obtidos com SVM não contam para esta parte.

- [ ] Escolhe uma categoria, com corpus fixo de imagens relevantes e irrelevantes, e define a relevância por consulta.
- [ ] Inclui imagens parecidas mas irrelevantes, por exemplo de outras categorias.
- [ ] Separa consultas e corpus, sem duplicados nem quase duplicados.
- [ ] Compara pelo menos 2 estratégias entre BoVW, VLAD/FV, CNN/DINOv2 e CLIP texto-imagem. Para responder a todas as perguntas, convém cobrir BoVW, FV, DINOv2 e CLIP.
- [ ] Reporta P@5, P@10, P@20, AP/mAP e Recall@K, com o mesmo corpus e a mesma relevância para todos os métodos.
- [ ] Mostra sucessos e falhas, e mede extração, armazenamento e tempo de ordenação por consulta.
- [ ] Responde às perguntas da página 12, incluindo vocabulário e PCA na recuperação, diversidade das consultas e formulação do texto no CLIP.

## Relatório e entrega (página 13)

- [ ] **Estrutura:** título e autores, introdução, métodos, resultados, discussão, conclusões e referências.
- [ ] **Tabela comparativa obrigatória:** BoVW, VLAD, FV, CNN/ViT, DINOv2 e CLIP zero-shot, com supervisão, AP/mAP, dimensão, custo de extração e de inferência.
- [ ] **Perguntas "Q":** responde explicitamente às das Partes 1–5. As conclusões atuais das Partes 1–3 não respondem a todas (por exemplo, o termo de bias e a autossimilaridade com normalização L2). A análise vale 30% da nota.
- [ ] **Análise de erros:** a Parte 1 só tem falsos positivos e negativos de `person`, e a Parte 2 não tem análise ao nível da imagem. Convém acrescentar exemplos.
- [ ] **README e scripts:** o `README.md` ainda é o original do professor. Acrescenta instruções de execução, ambiente, versões e referências ao código reutilizado, além de uma forma de reproduzir métricas e gráficos. Não incluas pesos pré-treinados.
- [ ] **Desvios a declarar:**
  - não existe conjunto de teste, por isso o `val` foi usado como teste;
  - o `val` já tinha sido consultado em explorações anteriores, por isso não é um teste totalmente intacto;
  - os negativos são só imagens `background`, por isso o AP não mede a confusão entre categorias.

## Avisos ao interpretar os resultados

- **Validação interna pequena:** as categorias mais raras têm 22–28 positivos, por isso diferenças pequenas são ruído. A pirâmide só supera a global K1024 por 0.0010 nessa validação. A global ficou bem abaixo no teste (0.7050 contra 0.7326), mas esse resultado não foi usado para escolher.
- **PCA não melhora claramente:** para K1024 espacial, as médias de 3 seeds são 0.7228 sem PCA, 0.7246 ± 0.0028 com PCA256 e 0.7260 ± 0.0010 com PCA1024. Não uses 0.7278, que é só a seed 42. As seeds não reamostram os dados, por isso estes desvios subestimam a incerteza real.
- **Comparação entre classes:** o AP de acaso é 0.477 para `person` e cerca de 0.10 para `motorbike` e `aeroplane`, por isso o AP bruto não é diretamente comparável.
- **Figuras a rever:** os mapas de visual words (`part1_visual_word_rank*.png`) foram gerados com o código corrigido, mas ainda ninguém os reviu. Confirma-os antes de os usar.

## Alterações em `src/` já feitas

- `encoders.py`: corrigido `removeSpatialInformation`, que usava o eixo errado. Acrescentados `toRepresentation`, `hellinger` e `applyNormalization`.
- `visualization.py`: corrigida a agregação de pesos de `RelevantVisualWordsDisplay`. Acrescentado o argumento `save_path`.
- `utils.py`: acrescentados `fit_svm`, `makeInnerValSplit` e `loadDevSubset`. `train_svm` passou a usar 5000 iterações por omissão.
- `features.py`: a leitura de imagens passou a funcionar em caminhos Windows com caracteres não ASCII.

Os ficheiros `src/__pycache__/*.pyc` estão no repositório por engano. Não os incluas nos commits.
