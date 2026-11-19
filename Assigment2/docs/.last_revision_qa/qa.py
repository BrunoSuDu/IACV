import importlib.util
import re
import sys
import tempfile
from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw
from pypdf import PdfReader


here=Path(__file__).resolve().parent
tempfile.tempdir=str(here)
new=next(here.glob('*.docx'))
before=Document(here.parents[1]/'report'/'_v17'/new.name)
after=Document(new)
pdf=new.with_suffix('.pdf')


def cells(table):
    return [[c.text for c in r.cells] for r in table.rows]


def figures(doc):
    return [(s.width,s.height,doc.part.related_parts[s._inline.xpath('.//a:blip')[0].embed].blob)
            for s in doc.inline_shapes]


assert figures(before)==figures(after)
assert len(after.tables)==10 and len(after.inline_shapes)==13
for i,t in enumerate(before.tables):
    observed=cells(after.tables[i])
    if i==6:
        assert [row[-1] for row in observed]==['Treino SVM (s)','0,816','1,256','4,629','0,019','0,014','0,012','—','0,035']
        observed=[row[:-1] for row in observed]
    assert observed==cells(t), i+1
assert len(after.tables[9].rows)==7
decision=cells(after.tables[9])
assert decision[0]==['Cenário','Escolha','Evidência']
assert '0,8779' in decision[2][2] and '0,9614' in decision[2][2]
assert all(x in decision[-1][2] for x in ('0,7933','0,7921','80,5','4 KiB'))

a=[p.text for p in before.paragraphs]
b=[p.text for p in after.paragraphs]
for k in ('Com apenas 22–28 positivos', 'Os intervalos bootstrap refletem a amostragem do teste, com configuração fixa.',
          'Os mapas localizam respostas relativas', 'Confirmar se o contexto causou a decisão exigiria manipular objeto e fundo separadamente.',
          'Escolher a formulação no teste', '003470', 'ensaio que separou a centragem da projeção', 'Suspeitamos que a direção comum do BoVW'):
    p=[x for x in a if k in x]
    q=[x for x in b if k in x]
    assert len(p)==len(q)==1, k
    if k not in ('Com apenas 22–28 positivos','Os intervalos bootstrap refletem a amostragem do teste, com configuração fixa.'):
        assert p==q,k
    else:
        assert re.search(r'Com apenas 22–28 positivos.+? no teste\.',p[0]).group()==re.search(r'Com apenas 22–28 positivos.+? no teste\.',q[0]).group()
for label,n in [('Figura',13),('Tabela',10)]:
    caps=[int(m[1]) for p in b if (m:=re.match(rf'^{label} (\d+)\. ',p))]
    refs={int(j) for p in b if not re.match(r'^(?:Figura|Tabela) \d+\. ',p) for j in re.findall(rf'\b{label} (\d+)\b',p)}
    assert caps==list(range(1,n+1)) and refs==set(caps),(label,caps,refs)

r=PdfReader(pdf)
pages=[p.extract_text() for p in r.pages]
start=next(i for i,t in enumerate(pages,1) if re.search(r'^1 Introdução e enquadramento\s*$',t,re.M))
end=next(i for i,t in enumerate(pages,1) if re.search(r'^Referências\s*$',t,re.M))
assert start==3 and end-start<=16,(len(pages),end-start)
assert re.search(r'Referências\s*\.{2,}\s*'+str(end)+r'\b',pages[1])
for i,p in enumerate(pages,1):
    lines=[s.strip() for s in p.splitlines() if s.strip()]
    print(i,' | '.join(lines[1:3])[:100], ' // ',lines[-1][-120:])
print('total',len(pages),'body',end-start)

skill=Path(r'C:\Users\Bruno\.codex\plugins\cache\openai-primary-runtime\documents\26.1105.12137\skills\documents\render_docx.py')
spec=importlib.util.spec_from_file_location('docx_renderer',skill)
renderer=importlib.util.module_from_spec(spec);spec.loader.exec_module(renderer)
renderer.convert_to_pdf=lambda *a,**k:(str(pdf),'Microsoft Word export')
sys.argv=[str(skill),str(new),'--output_dir',str(here/'render'),'--dpi','144']
renderer.main()
for k in range(0,len(pages),8):
    count=min(8,len(pages)-k)
    sheet=Image.new('RGB',(1280,((count+3)//4)*465),'#d5d7d9')
    for i in range(count):
        n=k+i+1
        with Image.open(here/'render'/f'page-{n}.png') as im:
            im.thumbnail((296,420))
            x,y=(i%4)*320+12,(i//4)*465+10
            sheet.paste(im,(x,y))
            ImageDraw.Draw(sheet).text((x,y+428),str(n),fill='black')
    sheet.save(here/f'contact-{k+1}.png')
