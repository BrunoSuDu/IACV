from copy import deepcopy
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = 'Reconhecimento de objetos e pesquisa de imagens.docx'
doc = Document(ROOT / 'report' / '_v17' / NAME)


def edit(before, after=''):
    matches = [p for p in doc.paragraphs if before in p.text]
    assert len(matches) == 1, before
    p = matches[0]
    original = p.text
    start = original.index(before)
    end = start + len(before)
    offset = 0
    for r in p.runs:
        text = r.text
        limit = offset + len(text)
        if offset < end and limit > start:
            prefix = text[:max(0,start-offset)]
            suffix = text[max(0,end-offset):]
            r.text = prefix + (after if offset <= start < limit else '') + suffix
        offset = limit
    assert p.text == original[:start] + after + original[end:], before


deletions = (
    ' O val já tinha sido inspecionado na exploração inicial.',
    'O DINOv2 foi carregado de main por Torch Hub, sem commit fixado. ',
    ' A classificação binária avalia classes contra fundo.',
    ' Na pesquisa, a relevância depende das anotações, da prevalência e das consultas.',
    ' Os métodos locais analisam a imagem inteira e os profundos usam recorte central.',
    ' A concatenação VLAD deste controlo superou a configuração selecionada no teste, com 0,7795 face a 0,7539, embora ficasse abaixo na validação, com 0,7152 face a 0,7233.',
    ' Estes contrastes e exemplos isolados não estabelecem a causa dos erros.',
    ' Isolar o efeito do fundo exigiria mascará-lo ou substituí-lo.',
    ' As comparações entre famílias incluem diferenças de pré-processamento e pré-treino (Tabela 7).',
)
for sentence in deletions:
    edit(sentence)

paragraphs = [p for p in doc.paragraphs if p.text.startswith('Vantagens em validação podem inverter-se.')]
assert len(paragraphs) == 1
paragraphs[0]._p.getparent().remove(paragraphs[0]._p)

edit('A reflexão poderá prejudicar classes definidas pela orientação ou por sinais assimétricos, hipótese que este controlo não isolou.',
     'A reflexão pode prejudicar quando a orientação tem significado, como em texto, sinais de trânsito ou ações com a mão dominante. Nas cinco categorias, o rótulo mantém-se sob reflexão horizontal.')
edit('Avaliar o efeito da diversidade exigiria comparar conjuntos com igual número de exemplos.',
     'Como as curvas ainda sobem, acrescentar exemplos continua a ser promissor. Entre os erros difíceis há objetos pequenos e cenas pouco usuais. Recolher positivos desses casos pode ajudar mais do que repetir exemplos típicos.')
edit('Os vocabulários, a PCA dos descritores SIFT e o GMM foram ajustados no ',
     'Seguindo os codificadores fornecidos pela UC (BoVW K = 512, VLAD e FV), ajustámos os vocabulários, a PCA dos descritores SIFT e o GMM de forma não supervisionada, com descritores amostrados da partição ')
edit(' completo, incluindo as imagens da validação interna. A seleção supervisionada usou codificadores fixos.',
     ' completa. A seleção supervisionada usou estes codificadores fixos.')
edit('A consulta textual «motorbike» liderou (AP 0,8813).', 'Uma única consulta textual («motorbike») obteve AP 0,8813.')

for row in doc.tables[3].rows[:-1]:
    for cell in row.cells:
        cell.paragraphs[0].paragraph_format.keep_with_next = True
caption9 = next(p for p in doc.paragraphs if p.text.startswith('Tabela 9.'))
caption9.paragraph_format.page_break_before = False


def csv(name):
    return pd.read_csv(ROOT / 'results' / 'tables' / f'{name}.csv', keep_default_na=False)


def decimal(x, digits=4):
    return f'{float(x):.{digits}f}'.replace('.', ',')


comparison = csv('required_comparison_table').set_index('Method')
shots = csv('part4_clip_few_shot').groupby('shots')['AP'].mean()
shots.index = shots.index.astype(str)
retrieval = csv('part5_two_categories').set_index('method')
text_search = csv('part5_text_query_results').set_index('query')
fv_pca = csv('part3_vlad_fv_pca_summary').set_index(['encoding','final_dim']).loc['fv_K32_C80',1024]


def w(tag, **attrs):
    result = OxmlElement(f'w:{tag}')
    for key,value in attrs.items():
        result.set(qn(f'w:{key}'),str(value))
    return result


def format_cell(cell, value, width, header, align):
    cell.width = width
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p=cell.paragraphs[0]
    p.style='Célula'
    p.alignment=align
    p.paragraph_format.keep_with_next=header
    p.add_run(value).bold=header
    if header:
        cell._tc.get_or_add_tcPr().append(w('shd',val='clear',fill='EBEEF1'))


table7 = doc.tables[6]
widths = [Cm(x) for x in (2.75,3.05,1.25,1.35,1.65,1.40,.95,1.60,1.05,1.80)]
methods = [r.cells[0].text for r in table7.rows[1:]]
aliases = {'FV + SVM':'Fisher Vector + SVM','DINOv2 CLS + SVM':'DINOv2 + SVM','CLIP + SVM':'CLIP + SVM (extra)'}
times = [comparison.at[aliases.get(m,m),'SVM training (s)'] for m in methods]
values = ['Treino SVM (s)', *['—' if x=='' else decimal(x,3) for x in times]]
assert values[1:] == ['0,816','1,256','4,629','0,019','0,014','0,012','—','0,035']
table7.add_column(widths[-1])
for col,width in zip(table7.columns,widths,strict=True):
    col.width=width
for i,(row,value) in enumerate(zip(table7.rows,values,strict=True)):
    for cell,width in zip(row.cells[:-1],widths[:-1],strict=True):
        cell.width=width
    format_cell(row.cells[-1],value,widths[-1],header=i==0,align=WD_ALIGN_PARAGRAPH.CENTER)
edit('Extração por imagem em milissegundos, inferência sobre vetores já extraídos em microssegundos e memória por vetor em float32.',
     'Extração por imagem em milissegundos, treino do SVM em segundos, inferência sobre vetores extraídos em microssegundos e memória por vetor em float32.')

score='AP / mAP'
clip=comparison.loc['CLIP + SVM (extra)']
resnet=comparison.loc['ResNet-18 + SVM']
fv=comparison.loc['Fisher Vector + SVM']
dino=retrieval.loc['DINOv2']
rows = [
    ('Cenário','Escolha','Evidência'),
    ('Classificação com rótulos e prioridade ao mAP','CLIP + SVM',
     f'mAP de teste de {decimal(clip[score])}.'),
    ('Poucos positivos por classe','CLIP + SVM',
     f'mAP de validação de {decimal(shots.loc["1"])} com um positivo e de {decimal(shots.loc["5"])} com cinco, no protocolo de poucos exemplos usado com DINOv2.'),
    ('Extração rápida em CPU com uma thread','ResNet-18',
     f'{decimal(resnet["Extraction CPU 1 thread (ms)"],1)} ms por imagem e mAP de teste de {decimal(resnet[score])}.'),
    ('Pesquisa por imagem sem classificador','DINOv2',
     f'Entre os primeiros nas duas categorias. P@20 de {decimal(dino["motorbike P@20"])} para motas e mAP de {decimal(dino["horse mAP"])} para cavalos.'),
    ('Pesquisa por conceito descrito em texto','CLIP com consulta textual',
     f'AP de {decimal(text_search.at["motorbike","AP"])} com «motorbike». Para cavalos, DINOv2 ficou à frente.'),
    ('Apenas descritores locais','FV. Com memória limitada, FV + PCA para 1\u00a0024 dimensões.',
     f'mAP de teste de {decimal(fv[score])} com FV e de {decimal(fv_pca["mAP"])} com PCA. A memória por imagem desce de {decimal(fv["Storage (KiB)"],1)} para {decimal(fv_pca["storage_kib"],0)} KiB.'),
]

cost = [p for p in doc.paragraphs if p.text.startswith('Em termos de custo, ResNet-18')]
assert len(cost)==1
cost[0].text = 'A Tabela 10 reúne as escolhas para classificação e pesquisa.'
caption=doc.add_paragraph(style='Legenda de tabela')
caption.add_run('Tabela 10. ').bold=True
caption.add_run('Escolha recomendada por cenário.')
cost[0]._p.addnext(caption._p)

t=doc.add_table(rows=0,cols=3)
caption._p.addnext(t._tbl)
t.autofit=False
t.alignment=WD_TABLE_ALIGNMENT.CENTER
for key in ('tblBorders','tblCellMar'):
    t._tbl.tblPr.append(deepcopy(doc.tables[8]._tbl.tblPr.find(qn('w:'+key))))
widths=[Cm(x) for x in (5.2,3.7,8.0)]
for col,width in zip(t.columns,widths,strict=True):
    col.width=width
for i,values in enumerate(rows):
    row=t.add_row()
    row._tr.get_or_add_trPr().append(w('cantSplit'))
    if i==0:
        row._tr.get_or_add_trPr().append(w('tblHeader',val='true'))
    for c,v,width in zip(row.cells,values,widths,strict=True):
        format_cell(c,v,width,i==0,WD_ALIGN_PARAGRAPH.LEFT)

assert len(doc.tables)==10 and len(doc.inline_shapes)==13
doc.save(HERE/NAME)
