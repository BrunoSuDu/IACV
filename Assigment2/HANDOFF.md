# Assignment 2 — Estado atual e próximos passos

Documento de trabalho para o grupo. A referência é sempre o enunciado, `Assignment_2_Object_Recognition_and_Retrieval.pdf`. **Entrega: 8 de novembro de 2026.** As instruções de execução, o protocolo e as limitações estão no `README.md`.

## Resumo

| Parte | Estado |
|---|---|
| Partes 1 a 5 | Código e análise escritos, e notebooks executados do início ao fim |
| Execução final | Feita com a máquina livre; os tempos nos textos vêm desta corrida |
| Relatório | **Por fazer** |

## Objetivo que orienta o trabalho

O professor quer que percebamos o efeito de cada componente nos resultados. Por isso, cada experiência muda um fator de cada vez, explica o resultado por categoria e responde às perguntas do enunciado junto à evidência.

## Regras

1. **Divisão dos dados.** O `val` fornecido é o teste, como no notebook do professor. A validação é a divisão fixa em `data/protocol/inner_val_ids.txt`. Não a geres de novo.
2. **Carregamento.** `stage="dev"` serve para analisar e escolher, e `stage="final"` para reportar configurações já fixadas (`src/experiments.py`).
3. **Seleção.** A tabela final usa uma configuração por método, escolhida só na validação interna. As diferenças por categoria são mostradas como análise e não chegam ao teste.
4. **Classificador.** Usa sempre `utils.fit_svm` e regista a convergência.
5. **Extras.** São aceitáveis experiências pequenas que expliquem um componente ou respondam a uma pergunta. Evita extensões grandes.
6. **Características.** Ficam em `data/encodings/<nome>/<categoria>_<train|val>.npz`, com `file_names` e `histograms`.
7. **Custos.** Uma imagem de cada vez, com aquecimento e mediana, a indicar o hardware e o que está incluído.

## Como executar

```bash
.IAVC_P2/Scripts/python.exe run_experiments.py
```

Usa o Python do teu ambiente, se for outro. Demora cerca de uma hora, com as características profundas já em cache. Fecha outros programas pesados e não abras os notebooks enquanto corre.

## Resultados de teste (mAP)

Os valores completos ficam em `results/tables/`, em especial `required_comparison_table.csv` e `global_comparison_per_category.csv`.

| Método | mAP |
|---|---:|
| BoVW (pirâmide, K=1024, Hellinger, C=10) | 0.7326 |
| VLAD | 0.7539 |
| Fisher Vector | 0.7925 |
| ResNet-18 `layer4` | 0.9712 |
| ViT-B/32 | 0.9698 |
| DINOv2 | 0.9866 |
| CLIP zero-shot | 0.8651 |
| CLIP + SVM (extra) | 0.9913 |

Na Parte 5 (motorbike, consultas aleatórias), o mAP é cerca de 0.11 para BoVW, 0.56 para ResNet-18, 0.69 para ViT-B/32, 0.64 para DINOv2 e 0.45 para CLIP imagem. Uma frase simples com CLIP dá AP 0.86.

## Principais conclusões para o relatório

- **Regularização efetiva:** com C fixo, comparar normalizações também compara regularização. O L1 parece o pior sobretudo por isso; o Hellinger continua claramente melhor.
- **Contexto:** nas visual words e nos mapas de resposta, parte da decisão vem de estrada, relva ou céu.
- **Fisher Vector:** a segunda ordem é a parte que mais contribui.
- **Validação:** a média de tiles no FV ganha 0.020 na validação e perde 0.035 no teste, por isso diferenças pequenas na validação não são fiáveis.
- **PCA:** comprime muito com pouca perda, mas não há evidência de que melhore o reconhecimento. A nossa hipótese sobre as classes raras não se confirmou.
- **Profundidade:** a `layer4` reduzida a 128 dimensões continua muito acima da `layer2`, por isso a dimensão não explica a vantagem.
- **CLIP:** em `person` a zero-shot dá 0.65 e com SVM as mesmas características dão 0.99. A imagem contém a informação; as frases testadas não a encontram tão bem como uma direção aprendida com etiquetas.
- **Flip:** não acrescenta mais do que copiar as imagens.
- **Retrieval:** o melhor classificador manual é o pior a recuperar sem classificador; a escolha da consulta pesa mais do que a diferença entre modelos profundos.

## Por fazer

- [ ] Escrever o relatório: título e autores, introdução, métodos, resultados com a tabela obrigatória, discussão, conclusões e referências.
- [ ] Declarar os desvios e limitações indicados no `README.md`.
