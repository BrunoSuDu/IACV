"""Gera o relatório do Trabalho 3 (DOCX) a partir de results/, com os estilos do relatório do Trabalho 2.

Todos os valores medidos passam por N() (valor lido de um ficheiro) ou D() (valor calculado a partir de
campos lidos). Cada um fica registado em report_audit.json para o verify_report.py voltar a calculá-lo.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TEMPLATE = ROOT / "report" / "tools" / "template.docx"
TITLE = "Análise facial em tempo real e reconhecimento de identidade"
OUT_DOCX = ROOT / "report" / f"{TITLE}.docx"
AUDIT_JSON = ROOT / "report" / "tools" / "report_audit.json"

SOURCES = {
    "D0": "results/D0/metrics.json",
    "D1": "results/D1/metrics.json",
    "D2": "results/D2/metrics.json",
    "D3": "results/D3/metrics.json",
    "D4": "results/D4/metrics.json",
    "PAD": "results/C_pad_select/metrics.json",
    "UTK": "results/splits/utkface_metrics.json",
    "EXP": "results/splits/expression_metrics.json",
    "UTKCSV": "results/splits/utkface.csv",
    "B2R": "results/B2_regression/val_metrics.json",
    "B2G": "results/B2_groups/val_metrics.json",
    "E1W": "results/E1_weighted/val_metrics.json",
    "E1U": "results/E1_unweighted/val_metrics.json",
    "E1R": "results/E1_weighted_rep/val_metrics.json",
    "P2": "results/P2_test/metrics.json",
    "P3": "results/P3_test/metrics.json",
    "PERF": "results/perf_ab/metrics.json",
    "TS": "results/threshold_sensitivity/metrics.json",
    "E0REL": "results/v2/affectnet_pad_selected/analysis/reliability.csv",
    "BTFERCSV": "results/splits/btfer.csv",
    "AFFCSV": "results/splits/affectnet.csv",
    "AFFCACHE": "results/splits/affectnet_cache_metadata.json",
    "IDFIT": "results/identity/photos/fit_threshold/metrics.json",
    "IDENR": "results/identity/photos/enroll/metrics.json",
    "IDEV": "results/identity/photos/evaluate/metrics.json",
    "IDK": "results/identity/photos/enroll_count/metrics.json",
    "IDFS": "results/identity/photos/face_size/metrics.json",
    "IDA1": "results/identity/photos/align_ablation/metrics.json",
    "SYS": "results/system_tests/20261128_222758/scenarios/metrics.json",
    "SYSPT": "results/system_tests/20261128_222758/scenarios_prompt_times/metrics.json",
    "STAB": "results/system_tests/20261128_222758/stability/metrics.json",
    "PROF4": "results/system_tests/20261128_222758/profile_scene4/metrics.json",
    "PROFALL": "results/system_tests/20261128_222758/profile_all/metrics.json",
}
# Manifests summarised as byte-identical duplicates inside each split (same SHA1).
DUP_ALIASES = ("BTFERCSV", "AFFCSV")

# Ordem das figuras no relatório; o texto refere-as por chave com F().
FIG_ORDER = ["pr", "aplat", "breakdown", "b2r_curves", "b2g_curves", "agemae", "thr", "demo",
             "e1_curves", "recall", "conf_aff", "conf_btfer", "farfrr"]


def F(key: str) -> str:
    return f"Figura {FIG_ORDER.index(key) + 1}"

# ---------------------------------------------------------------------------
# Formatação (convenções portuguesas; igual a verify_report.py)
# ---------------------------------------------------------------------------
NBSP = " "
WJ = "⁠"


def group(num: str) -> str:
    """'1165.07' -> '1 165,07' (espaço fino inseparável nos milhares, vírgula decimal)."""
    whole, _, dec = num.partition(".")
    sign = "-" if whole.startswith("-") else ""
    whole = f"{int(whole.lstrip('-')):,}".replace(",", NBSP)
    return sign + whole + ("," + dec if dec else "")


def fmt(raw: Any, kind: str) -> str:
    if kind == "str":
        return str(raw)
    x = float(raw)
    if kind == "int":
        return f"{int(round(x)):,}".replace(",", NBSP)
    if kind in ("f1", "f2", "f4", "f6"):
        return group(f"{x:.{kind[1]}f}")
    if kind == "pct":
        return f"{x * 100:.1f}%".replace(".", ",")
    if kind == "pct_val":
        return group(f"{x:.1f}") + "%"
    if kind in ("signed2", "signed4"):
        body = f"{abs(x):.{kind[-1]}f}".replace(".", ",")
        return ("−" if x < 0 else "+") + WJ + body
    if kind == "signed_pct":
        body = f"{abs(x) * 100:.1f}%".replace(".", ",")
        return ("−" if x < 0 else "+") + WJ + body
    if kind == "sci":
        mant, exp = f"{x:.2e}".split("e")
        sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        return f"{mant.replace('.', ',')}×10{str(int(exp)).translate(sup)}"
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Leitura das fontes e registo de cada número
# ---------------------------------------------------------------------------
_CACHE: dict[str, Any] = {}
_TOK = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def load(alias: str) -> Any:
    if alias in _CACHE:
        return _CACHE[alias]
    path = ROOT / SOURCES[alias]
    if alias == "UTKCSV":
        names = {"0": "White", "1": "Black", "2": "Asian", "3": "Indian", "4": "Others"}
        tot: Counter[str] = Counter()
        inf: Counter[str] = Counter()
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == "test":
                    tot[names[row["race"]]] += 1
                    if int(row["age"]) <= 2:
                        inf[names[row["race"]]] += 1
        data = {"test": {r: {"age_le_2": inf[r], "total": tot[r]} for r in names.values()}}
    elif alias in DUP_ALIASES:
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        data = {"splits": {}}
        for split in sorted({row["split"] for row in rows}):
            part = [row for row in rows if row["split"] == split]
            counts = Counter(row["sha1"] for row in part)
            labels: dict[str, set[str]] = {}
            for row in part:
                labels.setdefault(row["sha1"], set()).add(row["label"])
            groups = [h for h, n in counts.items() if n > 1]
            data["splits"][split] = {
                "total": len(part),
                "dup_groups": len(groups),
                "dup_rows": sum(counts[h] for h in groups),
                "conflicting_groups": sum(len(labels[h]) > 1 for h in groups),
            }
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8") as f:
            data = {"rows": list(csv.DictReader(f))}
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    _CACHE[alias] = data
    return data


def resolve(obj: Any, field: str) -> Any:
    for name, idx in _TOK.findall(field):
        obj = obj[name] if name else obj[int(idx)]
    return obj


NUMBERS: list[dict[str, Any]] = []
DERIVED: list[dict[str, Any]] = []
PENDING: list[str] = []
SECTION = ""


def N(alias: str, field: str, kind: str) -> str:
    """Valor lido diretamente de um ficheiro de resultados."""
    value = fmt(resolve(load(alias), field), kind)
    NUMBERS.append({"section": SECTION, "source": SOURCES[alias], "field": field, "kind": kind, "value": value})
    return value


def D(formula: str, kind: str, **inputs: tuple[str, str]) -> str:
    """Valor calculado a partir de campos lidos; a fórmula fica registada."""
    ns = {var: float(resolve(load(a), f)) for var, (a, f) in inputs.items()}
    raw = eval(formula, {"__builtins__": {}, "abs": abs, "max": max, "min": min, "int": int, "round": round}, ns)
    value = fmt(raw, kind)
    DERIVED.append({
        "section": SECTION, "formula": formula, "kind": kind, "value": value, "raw": raw,
        "inputs": [{"var": v, "source": SOURCES[a], "field": f} for v, (a, f) in inputs.items()],
    })
    return value


# ---------------------------------------------------------------------------
# Documento: modelo do Trabalho 2
# ---------------------------------------------------------------------------
HEADER_FILL = "EBEEF1"
BORDER = "D9D9D9"


def add_field(paragraph: Paragraph, instr: str) -> None:
    run = paragraph.add_run()
    for tag, attrs, text in (("w:fldChar", {"w:fldCharType": "begin", "w:dirty": "true"}, None),
                             ("w:instrText", {"xml:space": "preserve"}, f" {instr} "),
                             ("w:fldChar", {"w:fldCharType": "separate"}, None),
                             ("w:t", {}, "Atualizar o índice no Word."),
                             ("w:fldChar", {"w:fldCharType": "end"}, None)):
        el = OxmlElement(tag)
        for k, v in attrs.items():
            el.set(qn(k), v)
        if text is not None:
            el.text = text
        run._r.append(el)


class Report:
    def __init__(self) -> None:
        self.doc = docx.Document(str(TEMPLATE))
        self.n_tab = 0
        self.n_fig = 0
        self.after_table = False
        self._reset_template()

    # -- modelo ---------------------------------------------------------------
    def _reset_template(self) -> None:
        body = self.doc.element.body
        children = list(body.iterchildren())
        toc_idx = next(i for i, el in enumerate(children)
                       if el.tag == qn("w:p") and Paragraph(el, self.doc).style.name == "Título de índice")
        for el in children[toc_idx + 1:]:
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        for p in self.doc.paragraphs:
            if p.text.strip() == "Reconhecimento de objetos e pesquisa de imagens":
                self._set_text(p, TITLE)
            elif p.text.strip() == "Trabalho 2":
                self._set_text(p, "Trabalho 3")
            elif p.text.strip() == "Autores":
                # O título deste trabalho ocupa duas linhas: tirar três quebras para os autores caberem na capa
                for br in p._p.xpath(".//w:br")[:3]:
                    br.getparent().remove(br)
        toc = self.doc.add_paragraph()
        add_field(toc, 'TOC \\o "1-1" \\h \\z')
        toc.add_run().add_break(WD_BREAK.PAGE)
        self.doc.core_properties.title = TITLE
        self.doc.core_properties.subject = "Trabalho 3 — Inteligência Artificial para Visão por Computador"

    @staticmethod
    def _set_text(p: Paragraph, text: str) -> None:
        runs = [r for r in p.runs if r.text.strip()]
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)

    def drop_unused_rels(self) -> None:
        part = self.doc.part
        xml = part._element.xml
        for rId, rel in list(part.rels.items()):
            if rel.reltype in (RT.IMAGE, RT.HYPERLINK) and f'"{rId}"' not in xml:
                del part.rels[rId]

    # -- texto ----------------------------------------------------------------
    def _rich(self, p: Paragraph, text: str, bold: bool = False, italic: bool = False, hl: bool = False) -> None:
        pos = 0
        pattern = re.compile(r"\[\[PENDENTE:(.+?)\]\]|\*\*(.+?)\*\*|\*(.+?)\*")
        for m in pattern.finditer(text):
            if m.start() > pos:
                self._run(p, text[pos:m.start()], bold, italic, hl)
            if m.group(1) is not None:
                PENDING.append(f"[{SECTION}] PENDENTE:{m.group(1)}")
                self._run(p, f"[PENDENTE:{m.group(1)}]", True, False, True)
            elif m.group(2) is not None:
                self._rich(p, m.group(2), True, italic, hl)
            else:
                self._rich(p, m.group(3), bold, True, hl)
            pos = m.end()
        if pos < len(text):
            self._run(p, text[pos:], bold, italic, hl)

    @staticmethod
    def _run(p: Paragraph, text: str, bold: bool, italic: bool, hl: bool) -> None:
        # τ_g e τ_e: o índice sai em subscrito
        for piece in re.split(r"(?<=τ)_([ge])", text):
            if not piece:
                continue
            r = p.add_run(piece)
            if piece in ("g", "e") and r._r.getprevious() is not None and r._r.getprevious().xpath("string(.)").endswith("τ"):
                r.font.subscript = True
            if bold:
                r.bold = True
            if italic:
                r.italic = True
            if hl:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW

    def _para(self, style: str) -> Paragraph:
        para = self.doc.add_paragraph(style=style)
        if self.after_table:
            para.paragraph_format.space_before = Pt(8)
            self.after_table = False
        return para

    def h1(self, text: str, new_page: bool = False) -> None:
        global SECTION
        SECTION = text
        self.after_table = False
        para = self.doc.add_paragraph(text, style="Heading 1")
        if new_page:
            para.paragraph_format.page_break_before = True

    def h2(self, text: str) -> None:
        global SECTION
        SECTION = text
        self.after_table = False
        self.doc.add_paragraph(text, style="Heading 2")

    def p(self, text: str) -> None:
        self._rich(self._para("Normal"), text)

    # -- tabelas --------------------------------------------------------------
    def next_table(self) -> int:
        return self.n_tab + 1

    def table(self, caption: str, headers: list[str], rows: list[list[str]], widths: list[float],
              aligns: str | None = None) -> None:
        self.n_tab += 1
        cap = self._para("Legenda de tabela")
        cap.paragraph_format.keep_with_next = True
        self._run(cap, f"Tabela {self.n_tab}. ", True, False, False)
        self._rich(cap, caption)

        aligns = aligns or ("L" + "C" * (len(headers) - 1))
        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl_el = tbl._tbl
        tbl_el.remove(tbl_el.tblPr)
        tbl_el.insert(0, parse_xml(
            f'<w:tblPr {nsdecls("w")}><w:tblW w:w="0" w:type="auto"/><w:jc w:val="center"/>'
            '<w:tblBorders>' + "".join(
                f'<w:{s} w:val="single" w:sz="5" w:space="0" w:color="{BORDER}"/>'
                for s in ("top", "left", "bottom", "right", "insideH", "insideV")) +
            '</w:tblBorders><w:tblLayout w:type="fixed"/>'
            '<w:tblCellMar><w:top w:w="44" w:type="dxa"/><w:left w:w="72" w:type="dxa"/>'
            '<w:bottom w:w="44" w:type="dxa"/><w:right w:w="72" w:type="dxa"/></w:tblCellMar>'
            '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" '
            'w:noHBand="0" w:noVBand="1"/></w:tblPr>'))
        grid = tbl_el.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w * 567)))
        n_rows = len(rows) + 1
        for i, row in enumerate(tbl.rows):
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trPr.append(OxmlElement("w:tblHeader"))
            jc = OxmlElement("w:jc")
            jc.set(qn("w:val"), "center")
            trPr.append(jc)
            values = headers if i == 0 else rows[i - 1]
            for j, (cell, val) in enumerate(zip(row.cells, values)):
                cell.width = Cm(widths[j])
                tcPr = cell._tc.get_or_add_tcPr()
                if i == 0:
                    shd = OxmlElement("w:shd")
                    shd.set(qn("w:val"), "clear")
                    shd.set(qn("w:color"), "auto")
                    shd.set(qn("w:fill"), HEADER_FILL)
                    tcPr.append(shd)
                v = OxmlElement("w:vAlign")
                v.set(qn("w:val"), "center")
                tcPr.append(v)
                para = cell.paragraphs[0]
                para.style = self.doc.styles["Célula"]
                if i < n_rows - 1:
                    para.paragraph_format.keep_with_next = True
                para.alignment = {"L": WD_ALIGN_PARAGRAPH.LEFT, "C": WD_ALIGN_PARAGRAPH.CENTER,
                                  "R": WD_ALIGN_PARAGRAPH.RIGHT}[aligns[j]]
                self._rich(para, val, bold=(i == 0))
        self.after_table = True

    # -- figuras --------------------------------------------------------------
    def figure(self, key: str, rel_path: str, caption: str, width_cm: float = 16.0) -> None:
        self.n_fig += 1
        assert FIG_ORDER[self.n_fig - 1] == key, (key, self.n_fig)
        img = RESULTS / rel_path
        fp = self._para("Figura")
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.paragraph_format.keep_with_next = True
        fp.add_run().add_picture(str(img), width=Cm(width_cm))
        cap = self.doc.add_paragraph(style="Legenda de figura")
        self._run(cap, f"Figura {self.n_fig}. ", True, False, False)
        self._rich(cap, caption)

    # -- referências ----------------------------------------------------------
    def ref(self, text: str, url: str | None, label: str | None) -> None:
        p = self.doc.add_paragraph(style="Referência")
        if url is None:
            self._rich(p, text)
            return
        self._rich(p, text + " ")
        r_id = self.doc.part.relate_to(url, RT.HYPERLINK, is_external=True)
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), r_id)
        run = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        color = OxmlElement("w:color")
        color.set(qn("w:val"), "0563C1")
        u = OxmlElement("w:u")
        u.set(qn("w:val"), "single")
        rpr.append(color)
        rpr.append(u)
        run.append(rpr)
        t = OxmlElement("w:t")
        t.text = label
        run.append(t)
        link.append(run)
        p._p.append(link)

    def save(self) -> None:
        self.drop_unused_rels()
        self.doc.save(str(OUT_DOCX))


# ---------------------------------------------------------------------------
# Conteúdo
# ---------------------------------------------------------------------------

def d4(i: int, key: str) -> str:
    return N("D4", f"benchmarks[{i}].{key}", "f2")


def build() -> None:
    R = Report()

    # Índices fixos nos ficheiros (verificados em results/D2 e results/D4)
    D2_IDX = {("10G", 320): 0, ("10G", 480): 1, ("10G", 640): 2, ("0.5G", 320): 3, ("0.5G", 480): 4,
              ("0.5G", 640): 5, ("YuNet", 320): 6, ("YuNet", 480): 7, ("YuNet", 640): 8}
    D4_GPU = {("10G", 320): 0, ("10G", 480): 1, ("10G", 640): 2, ("0.5G", 320): 3, ("0.5G", 480): 4, ("0.5G", 640): 5}
    D4_CPU = {("10G", 320): 6, ("10G", 480): 7, ("10G", 640): 8, ("0.5G", 320): 9, ("0.5G", 480): 10,
              ("0.5G", 640): 11, ("YuNet", 320): 12, ("YuNet", 480): 13, ("YuNet", 640): 14}
    for key, i in D2_IDX.items():  # garante que os índices correspondem à configuração indicada
        res = load("D2")["results"][i]
        assert str(res["input_size"]) == str(key[1]), (key, res)
    for table in (D4_GPU, D4_CPU):
        for key, i in table.items():
            assert int(load("D4")["benchmarks"][i]["input_size"]) == key[1], (key, i)

    pe = "models.E0_ferplus"
    p1 = "models.E1_mobilenetv3"
    b0, br, bg = "models.B0_genderage", "models.B2_regression", "models.B2_groups"

    # =======================================================================
    R.h1("1 Introdução e enquadramento")
    R.p(
        "Desenvolvemos uma aplicação local que processa uma câmara web ou um vídeo, deteta vários rostos em cada "
        "fotograma e mostra, para cada rosto, a idade aparente, o rótulo de género definido pelo dataset, a expressão "
        "facial e a identidade de uma pequena galeria de voluntários, ou Unknown. Tudo corre no portátil, sem serviços "
        "remotos. Cada fotograma é tratado de forma independente, sem seguimento de rostos entre fotogramas "
        "(Universidade de Coimbra, 2026/27)."
    )
    R.p(
        "O RetinaFace deteta rostos e cinco pontos faciais numa única passagem (Deng et al., 2020). O SCRFD redistribui "
        "amostras de treino e cálculo entre escalas e oferece detetores com custos diferentes e a mesma saída de cinco "
        "pontos (Guo et al., 2022). O YuNet é um detetor muito leve do OpenCV Zoo (Wu et al., 2023). O ArcFace aprende "
        "embeddings faciais com uma margem angular aditiva (Deng et al., 2019), e o MobileFaceNet é uma rede compacta "
        "para reconhecimento em tempo real (Chen et al., 2018). Afinámos a MobileNetV3-Large (Howard et al., 2019) para "
        "os atributos e usámos como linhas de base o modelo genderage da InsightFace e o FER+ (Barsoum et al., 2016)."
    )
    R.p(
        "A idade é uma estimativa da idade aparente e não da idade cronológica. O género é uma classificação visual "
        "binária segundo a anotação do UTKFace e não determina a identidade de género de ninguém. A expressão descreve "
        "a configuração visível da face e não o estado emocional da pessoa (Kopalidis et al., 2024)."
    )

    # =======================================================================
    R.h1("2 Sistema e protocolo experimental")
    t_sys = R.next_table()
    R.p(
        f"**Aplicação.** Cada fotograma passa uma vez pelo detetor. As caixas e os cinco pontos alimentam três ramos: "
        f"identidade, idade aparente e género, e expressão (Tabela {t_sys}). O ArcFace recebe um recorte alinhado de "
        f"112 × 112. Os dois modelos de atributos usam o mesmo recorte alinhado de 224 × 224, calculado uma vez por "
        f"fotograma e processado num único lote com todos os rostos. A interface gráfica (Tkinter) e a linha de comandos "
        f"usam as mesmas funções. A barra de estado mostra a cadência da janela, a latência por etapa e a utilização de "
        f"CPU, GPU e memória."
    )
    R.table(
        "Módulos da aplicação. Os modelos B2_regression e E1 foram afinados por nós; os restantes são pré-treinados.",
        ["Módulo", "Modelo", "Entrada", "Saída mostrada"],
        [
            ["Deteção", "SCRFD-10G@640 (GPU); SCRFD-0.5G@640 (só CPU)", "Fotograma com letterbox", "Caixa, confiança e cinco pontos"],
            ["Identidade", "ArcFace w600k_mbf (InsightFace)", "Recorte alinhado 112 × 112", "Nome ou Unknown"],
            ["Idade e género", "B2_regression (MobileNetV3-Large)", "Recorte alinhado 224 × 224", "Intervalo de idade; rótulo ou uncertain"],
            ["Expressão", "E1 (MobileNetV3-Large)", "O mesmo recorte 224 × 224", "Classe e confiança, ou uncertain"],
            ["Monitorização", "psutil e NVML", "—", "FPS da janela, latência por etapa, CPU, GPU e memória"],
        ],
        [2.6, 5.0, 4.0, 5.4], "LLLL",
    )
    R.p(
        "**Interface.** Cada rosto tem uma caixa com a confiança da deteção e uma etiqueta. O nome aparece com fundo "
        "verde quando a semelhança passa o τ validado, com fundo âmbar e a marca *default τ* quando só existe o limiar "
        "por omissão, e Unknown com fundo cinzento. A idade mostra o intervalo, ou ~idade se não houver q calibrado. O "
        "género e a expressão mostram a classe e a confiança, ou uncertain quando a confiança fica abaixo do limiar ou "
        "não há um limiar válido; um módulo que falhe mostra unavailable, e um módulo desligado não mostra nada. Só "
        "estimamos os atributos de rostos com o lado menor da caixa de pelo menos 32 px; os rostos mais pequenos "
        "continuam a ter caixa e comparação com a galeria, mas a idade, o género e a expressão aparecem como "
        "unavailable (small face). O corte de 32 px é uma regra prática: é o limite entre as faixas de altura do WIDER "
        f"FACE em que a revocação do SCRFD-10G sobe de {N('D3', 'detectors.scrfd_10g.height_bins[1].recall', 'f4')} para "
        f"{N('D3', 'detectors.scrfd_10g.height_bins[2].recall', 'f4')}, mas essa revocação mede rostos perdidos e não o "
        "erro dos atributos nos rostos detetados, e não o calibrámos por esse erro. Mantemos a comparação com a galeria "
        "nos rostos pequenos sobretudo porque o enunciado pede um nome ou Unknown em cada rosto detetado; na Parte 4, "
        "os rostos detetados a 24 px num fotograma de 1280 × 720 continuaram a ser identificados corretamente. O painel lateral liga e desliga cada módulo, escolhe o salto "
        "de fotogramas, gere a galeria (Enroll, Calibrate, Delete e Clear gallery) e grava os cenários dos testes de "
        "sistema (Evaluation recording, Parte 6)."
    )
    R.p(
        "**Estabilidade sem seguimento.** O enunciado exclui o seguimento de rostos, mas pede saídas estáveis. Não "
        "suavizamos etiquetas entre fotogramas. Em cada fotograma, o alinhamento fixo por cinco pontos reduz o efeito de "
        "pequenas variações da caixa, e o estado uncertain no género e na expressão evita mostrar as decisões de baixa "
        "confiança, que são as que mais mudam entre fotogramas. Na idade, o intervalo indica a margem de erro da "
        "estimativa, mas não estabiliza a etiqueta: os extremos são arredondados a partir da estimativa contínua e "
        "mudam com ela. O salto de fotogramas (frame_step = 1, 2 ou 3) serve para baixar a carga: processa só um em cada "
        "n fotogramas e mantém no ecrã o último fotograma processado com as suas caixas, para não desenhar caixas "
        "antigas sobre uma imagem nova. A estabilidade medida num vídeo parado, com salto 1, fica na Parte 5."
    )
    R.p(
        "**Limiares.** Cada limiar só é aplicado se a configuração atual for a mesma da calibração. Guardamos, com cada "
        "limiar, uma assinatura SHA-256 dos pesos, da resolução, dos limiares do detetor e do pré-processamento. Se a "
        "assinatura não coincidir, a aplicação mostra só a idade aproximada, uncertain no género e na expressão, e o "
        "nome com a marca *default τ* na identidade. Assim, alterar o modelo ou a resolução não reutiliza um limiar "
        "calibrado noutras condições. O τ da identidade fica também ligado à versão da galeria (Parte 4). Um registo JSONL guarda, por fotograma, os tempos, as caixas e as etiquetas "
        "mostradas, sem imagens nem embeddings; é este registo que pontua os testes de sistema."
    )
    t_data = R.next_table()
    R.p(
        f"**Dados.** A Tabela {t_data} resume os conjuntos usados. O WIDER FACE val serviu de referência para a deteção e "
        f"também para escolher os candidatos, pelo que não é um teste independente dessa escolha. No UTKFace removemos "
        f"{N('UTK', 'excluded.invalid_filename', 'int')} ficheiros com nome inválido, "
        f"{N('UTK', 'excluded.exact_duplicate', 'int')} duplicados exatos, "
        f"{N('UTK', 'excluded.perceptual_duplicate', 'int')} duplicados percetuais (pHash, distância ≤ 4) e "
        f"{N('UTK', 'excluded.conflicting_duplicate_group', 'int')} imagens de grupos duplicados com rótulos "
        f"contraditórios. Dividimos o resto em 70/15/15, estratificado por faixa etária e género. Nas expressões usámos "
        f"as sete classes comuns ao AffectNet e ao BTFER e removemos contempt. Na deduplicação entre partições, o teste "
        f"teve prioridade: na validação do AffectNet removemos "
        f"{N('EXP', 'partitions.affectnet_validation.excluded_by_reason.perceptual_duplicate', 'int')} duplicados "
        f"percetuais próximos do teste, e no treino removemos "
        f"{N('EXP', 'partitions.affectnet_train.excluded_by_reason.exact_duplicate', 'int')} duplicados exatos e "
        f"{N('EXP', 'partitions.affectnet_train.excluded_by_reason.perceptual_duplicate', 'int')} percetuais. As partições "
        f"do pacote AffectNet do Kaggle não podem ser confirmadas como as oficiais, por isso os resultados intrabase "
        f"não são diretamente comparáveis com a literatura."
    )
    R.table(
        "Conjuntos de dados. Os pesos e os dados não são distribuídos com o trabalho.",
        ["Conjunto", "Uso", "Imagens retidas", "Licença e fonte"],
        [
            ["WIDER FACE val (Yang et al., 2016)", "Avaliação e escolha do detetor",
             f"{N('D1', 'images', 'int')} imagens; {N('D3', 'detectors.scrfd_10g.overall_at_05.gt_count', 'int')} rostos válidos",
             "Uso académico"],
            ["UTKFace (Zhang et al., 2017)", "Idade e género: treino, validação e teste",
             f"{N('UTK', 'partitions.train', 'int')} / {N('UTK', 'partitions.validation', 'int')} / {N('UTK', 'partitions.test', 'int')}",
             "Investigação não comercial"],
            ["AffectNet Aligned (Mollahosseini et al., 2019)", "Expressão: treino, validação e teste intrabase",
             f"{N('EXP', 'partitions.affectnet_train.kept', 'int')} / {N('EXP', 'partitions.affectnet_validation.kept', 'int')} / {N('EXP', 'partitions.affectnet_test.kept', 'int')}",
             "Licença de investigação; pacote Kaggle"],
            ["BTFER (BTFER7, s.d.)", "Expressão: teste entre bases",
             f"{N('EXP', 'partitions.btfer_test.kept', 'int')}", "Kaggle; só avaliação"],
        ],
        [4.4, 4.6, 4.0, 4.0], "LLCL",
    )
    R.p(
        "Os modelos da InsightFace (SCRFD, ArcFace e genderage) só podem ser usados em investigação não comercial "
        "(InsightFace, s.d.). O YuNet (OpenCV Zoo) e o FER+ (ONNX Model Zoo; ONNX, s.d.) têm licença MIT e os pesos "
        "ImageNet da MobileNetV3 vêm do torchvision (PyTorch, s.d.). O "
        "README.md indica onde obter cada modelo."
    )
    R.p(
        f"**Medições.** Usámos uma {N('PERF', 'environment.gpu_name', 'str')} "
        f"({N('PERF', 'environment.gpu_mem_total_mib', 'int')} MiB), um processador com "
        f"{N('PERF', 'environment.cpu_count_physical', 'int')} núcleos físicos e "
        f"{N('PERF', 'environment.cpu_count_logical', 'int')} lógicos, Python {N('PERF', 'environment.python_version', 'str')} "
        f"e ONNX Runtime {N('PERF', 'environment.onnxruntime_version', 'str')}. Os tempos de deteção usam "
        f"{N('D4', 'num_images', 'int')} imagens fixas do WIDER val em memória, {N('D4', 'warmup_runs', 'int')} execuções "
        f"de aquecimento e {N('D4', 'timed_runs', 'int')} cronometradas, com o portátil em repouso e ligado à corrente; o "
        f"ficheiro de resultados não regista estas condições. Antes da comparação do sistema completo (Parte 5, Etapa A), um "
        f"script verificou a carga: CPU a {N('PERF', 'environment.pre_run_cpu_5s_percent', 'pct_val')} nos 5 s "
        f"anteriores, GPU a {N('PERF', 'environment.gpu_util_percent', 'pct_val')} e bateria a "
        f"{N('PERF', 'environment.battery.percent', 'pct_val')}, ligada à corrente. Todos os limiares dos atributos foram escolhidos só com a validação; o teste serviu apenas para os reportar."
    )

    R.p(
        f"**Treino.** O B2 e o E1 partem da MobileNetV3-Large pré-treinada no ImageNet e usam AdamW (taxa de "
        f"aprendizagem 3×10⁻⁴, decaimento de pesos 10⁻⁴), redução cosseno da taxa, lotes de 64, precisão mista e "
        f"semente 42. Os aumentos de dados são inversão horizontal (p = 0,5), variações de brilho, contraste e saturação "
        f"até 15% e translação e escala até 5%. O B2 treina até 30 épocas e para ao fim de 5 épocas sem melhorar o MAE "
        f"de validação. A perda do B2_regression soma o erro L1 da idade, com peso 0,1, e a entropia cruzada do género; "
        f"o B2_groups usa a entropia cruzada das faixas no lugar do L1, com peso 1,0. Não afinámos estes "
        f"hiperparâmetros nem os pesos das perdas. O E1 treina 10 épocas com label smoothing de 0,1 "
        f"e guarda a época com maior Macro-F1 de validação. Durante o treino, a validação usa recortes guardados em "
        f"JPEG; as avaliações das Partes 2 e 3 voltam a correr o modelo ONNX nas imagens originais. Por isso, os valores "
        f"de validação diferem um pouco: o MAE do B2_regression é {N('B2R', 'val_age.mae', 'f2')} anos nos recortes "
        f"guardados e {N('P2', 'models.B2_regression.val_summary.age_mae', 'f2')} nas imagens originais, e o Macro-F1 do "
        f"E1 é {N('E1W', 'val_classification.macro_f1', 'f4')} e "
        f"{N('P3', 'models.E1_mobilenetv3.affectnet_val.classification.macro_f1', 'f4')}."
    )

    # =======================================================================
    R.h1("Parte 1  Deteção e alinhamento")
    R.h2("Etapa A  Verificação da implementação e AP de referência")
    t_d1 = R.next_table()
    R.p(
        f"Reimplementámos o pré-processamento, a descodificação e a NMS do SCRFD para ONNX Runtime. Em "
        f"{N('D0', 'images', 'int')} imagens do WIDER val, o erro máximo face ao scrfd.py da InsightFace foi "
        f"{N('D0', 'models.scrfd_10g.box_max_abs_error', 'f4')} px nas caixas e "
        f"{N('D0', 'models.scrfd_10g.landmark_max_abs_error', 'f4')} px nos cinco pontos. O nosso avaliador WIDER deu "
        f"o mesmo AP que o avaliador oficial nas {N('D1', 'detectors.scrfd_10g.total_predictions', 'int')} previsões do "
        f"SCRFD-10G (diferença máxima {N('D1', 'reference_parity_check.max_abs_diff', 'f4')})."
    )
    R.p(
        f"A 640 × 640, o SCRFD-10G obteve AP de {N('D1', 'detectors.scrfd_10g.ap.easy', 'f4')}, "
        f"{N('D1', 'detectors.scrfd_10g.ap.medium', 'f4')} e {N('D1', 'detectors.scrfd_10g.ap.hard', 'f4')} em Easy, "
        f"Medium e Hard (Tabela {t_d1}, {F('pr')}). O SCRFD-0.5G ficou no máximo "
        + D("max(abs(e1-e2), abs(m1-m2), abs(h1-h2))*100", "f2",
            e1=("D1", "detectors.scrfd_500m.ap.easy"), e2=("D1", "detectors.scrfd_500m.published_reference.easy"),
            m1=("D1", "detectors.scrfd_500m.ap.medium"), m2=("D1", "detectors.scrfd_500m.published_reference.medium"),
            h1=("D1", "detectors.scrfd_500m.ap.hard"), h2=("D1", "detectors.scrfd_500m.published_reference.hard"))
        + " pp abaixo ou acima dos valores publicados pela InsightFace. O SCRFD-10G ficou "
        + D("(p - a)*100", "f2", a=("D1", "detectors.scrfd_10g.ap.hard"), p=("D1", "detectors.scrfd_10g.published_reference.hard"))
        + " pp abaixo em Hard. A cadeia ONNX usa NMS 0,4 e os valores publicados usam 0,45; uma NMS mais forte pode "
        "eliminar rostos sobrepostos em multidões, mas não testámos esta explicação."
    )
    R.table(
        "AP em WIDER FACE val a 640 × 640 (score ≥ 0,02, NMS 0,4) e valores publicados pela InsightFace, que não "
        "publica valores para o YuNet.",
        ["Detetor", "Easy", "Medium", "Hard", "Publicado (E / M / H)"],
        [
            ["SCRFD-10G", N("D1", "detectors.scrfd_10g.ap.easy", "f4"), N("D1", "detectors.scrfd_10g.ap.medium", "f4"),
             N("D1", "detectors.scrfd_10g.ap.hard", "f4"),
             f"{N('D1', 'detectors.scrfd_10g.published_reference.easy', 'f4')} / {N('D1', 'detectors.scrfd_10g.published_reference.medium', 'f4')} / {N('D1', 'detectors.scrfd_10g.published_reference.hard', 'f4')}"],
            ["SCRFD-0.5G", N("D1", "detectors.scrfd_500m.ap.easy", "f4"), N("D1", "detectors.scrfd_500m.ap.medium", "f4"),
             N("D1", "detectors.scrfd_500m.ap.hard", "f4"),
             f"{N('D1', 'detectors.scrfd_500m.published_reference.easy', 'f4')} / {N('D1', 'detectors.scrfd_500m.published_reference.medium', 'f4')} / {N('D1', 'detectors.scrfd_500m.published_reference.hard', 'f4')}"],
            ["YuNet", N("D1", "detectors.yunet.ap.easy", "f4"), N("D1", "detectors.yunet.ap.medium", "f4"),
             N("D1", "detectors.yunet.ap.hard", "f4"), "—"],
        ],
        [3.0, 2.4, 2.4, 2.4, 5.0],
    )
    R.figure("pr", "D1/pr_curves.png",
             "Curvas precisão–revocação em WIDER FACE val a 640 × 640, nos subconjuntos Easy, Medium e Hard.", 16.0)

    R.h2("Etapa B  Resolução, latência e escolha do detetor")
    t_d2 = R.next_table()
    rows = []
    pareto = {("10G", 320): "GPU", ("10G", 480): "GPU (candidato), CPU", ("10G", 640): "GPU (candidato), CPU",
              ("0.5G", 320): "GPU, CPU", ("0.5G", 480): "GPU, CPU", ("0.5G", 640): "CPU (alternativa)",
              ("YuNet", 320): "CPU", ("YuNet", 480): "CPU", ("YuNet", 640): "—"}
    for (name, res), i in D2_IDX.items():
        g = D4_GPU.get((name, res))
        c = D4_CPU[(name, res)]
        rows.append([
            f"{'YuNet' if name == 'YuNet' else 'SCRFD-' + name}@{res}",
            N("D2", f"results[{i}].easy_ap", "f4"), N("D2", f"results[{i}].medium_ap", "f4"),
            N("D2", f"results[{i}].hard_ap", "f4"),
            f"{d4(g, 'median_ms')} / {d4(g, 'p95_ms')}" if g is not None else "—",
            f"{d4(c, 'median_ms')} / {d4(c, 'p95_ms')}", pareto[(name, res)],
        ])
    R.p(
        f"Avaliámos os três detetores a 320, 480 e 640 px e medimos a latência por imagem na GPU e na CPU "
        f"(Tabela {t_d2}, {F('aplat')}). Na GPU, a fronteira de Pareto entre Medium AP e latência mediana inclui o SCRFD-0.5G "
        f"a 320 e 480 e o SCRFD-10G nas três resoluções. O SCRFD-0.5G@640 fica fora: o SCRFD-10G@480 é "
        + D("a - b", "f2", a=("D4", "benchmarks[5].median_ms"), b=("D4", "benchmarks[1].median_ms"))
        + " ms mais rápido e tem mais "
        + D("a - b", "f4", a=("D2", "results[1].medium_ap"), b=("D2", "results[5].medium_ap"))
        + " de Medium AP. Ficámos com os dois pontos da fronteira com maior Medium AP, o SCRFD-10G@640 e o SCRFD-10G@480. "
        "O enunciado pede tempo real, mas não fixa uma cadência; fixámos nós 25 FPS como objetivo, um pouco abaixo dos "
        "30 fps a que a câmara capta. A aplicação usa o SCRFD-10G@640, o de maior Medium AP, e mantém-no se atingir "
        "25 FPS com duas pessoas; caso "
        "contrário, passa ao SCRFD-10G@480. A medição e a decisão estão na Parte 5 (Etapa B). Para o ponto de operação "
        "usamos score ≥ 0,5 e NMS 0,4, os valores por omissão do SCRFD na InsightFace, sem os afinar no WIDER val."
    )
    R.p(
        f"Na CPU, o SCRFD-10G@640 demorou {d4(8, 'median_ms')} ms só na deteção. Escolhemos o SCRFD-0.5G@640 como "
        f"alternativa sem GPU. Face ao YuNet@640, é mais rápido ({d4(11, 'median_ms')} vs. {d4(14, 'median_ms')} ms), "
        f"tem mais "
        + D("a - b", "f4", a=("D2", "results[5].medium_ap"), b=("D2", "results[8].medium_ap"))
        + " de Medium AP e usa o mesmo código e o mesmo formato de saída do SCRFD-10G, por isso a cadeia é igual nos dois "
        "modos. Preferimos o @640 ao SCRFD-0.5G@480, também na fronteira da CPU, porque na aplicação completa só na CPU "
        f"a deteção pesa pouco: {N('PERF', 'variants.F.stages_ms.detection.median', 'f2')} ms em "
        f"{N('PERF', 'variants.F.end_to_end_latency_ms.median', 'f2')} ms por fotograma com seis rostos (Parte 5), pelo "
        "que a resolução menor quase não mudaria o débito e perderia AP. Nas três resoluções, o YuNet teve AP inferior "
        "ao SCRFD-0.5G com latência semelhante, por isso ficou apenas como referência. Medimo-lo só na CPU, porque a "
        "versão do OpenCV que o executa não usa a GPU. Não avaliámos o "
        "RetinaFace: escolhemos a família SCRFD porque oferece vários custos com a mesma saída de cinco pontos e tem "
        f"pesos ONNX disponíveis na InsightFace. A medição do SCRFD-10G@480 na CPU foi instável: p95 de "
        f"{d4(7, 'p95_ms')} ms e média de {d4(7, 'mean_ms')} ms, contra uma mediana de {d4(7, 'median_ms')} ms, o que "
        f"indica que pelo menos 5% das 500 medições sofreram interferência. Esta configuração não é candidata na CPU, "
        f"por isso não altera a escolha, mas a sua latência na CPU é só indicativa."
    )
    R.table(
        "Precisão e latência por resolução. AP com score ≥ 0,02; latência por imagem com score ≥ 0,5 (mediana / p95 em ms). "
        "A última coluna indica em que fronteira de Pareto está cada configuração (— : em nenhuma). O YuNet só foi "
        "medido na CPU.",
        ["Configuração", "Easy", "Medium", "Hard", "GPU (ms)", "CPU (ms)", "Pareto"],
        rows, [2.9, 1.6, 1.6, 1.6, 2.4, 2.6, 4.3],
    )
    R.figure("aplat", "D2/ap_latency.png",
             "Medium AP em função da latência mediana na GPU (família SCRFD) e na CPU (três detetores), a 320, 480 e 640 px.",
             15.5)

    R.h2("Etapa C  Rostos pequenos, oclusão, pose e número de rostos")
    t_d3 = R.next_table()

    def rec3(path: str) -> list[str]:
        return [N("D3", f"detectors.{m}.{path}.recall", "f4") for m in ("scrfd_10g", "scrfd_500m", "yunet")]
    R.p(
        f"No ponto de operação da aplicação (score ≥ 0,5, NMS 0,4), o SCRFD-10G teve precisão de "
        f"{N('D3', 'detectors.scrfd_10g.overall_at_05.precision', 'f4')} e revocação de "
        f"{N('D3', 'detectors.scrfd_10g.overall_at_05.recall', 'f4')}. O YuNet teve precisão de "
        f"{N('D3', 'detectors.yunet.overall_at_05.precision', 'f4')}, com "
        f"{N('D3', 'detectors.yunet.overall_at_05.fp', 'int')} falsos positivos, face a "
        f"{N('D3', 'detectors.scrfd_10g.overall_at_05.fp', 'int')} no SCRFD-10G. A revocação global é baixa porque o WIDER "
        f"tem muitos rostos minúsculos (Tabela {t_d3}, {F('breakdown')}). Abaixo de 16 px, a revocação ficou entre "
        f"{N('D3', 'detectors.scrfd_500m.height_bins[0].recall', 'f4')} e {N('D3', 'detectors.scrfd_10g.height_bins[0].recall', 'f4')}; "
        f"a partir de 128 px, entre {N('D3', 'detectors.scrfd_500m.height_bins[4].recall', 'f4')} e "
        f"{N('D3', 'detectors.scrfd_10g.height_bins[4].recall', 'f4')}. A oclusão e o desfoque severos também baixaram "
        f"muito a revocação. Na pose atípica, a revocação do SCRFD-10G ficou próxima da pose típica "
        f"({N('D3', 'detectors.scrfd_10g.attributes.pose[1].recall', 'f4')} vs. "
        f"{N('D3', 'detectors.scrfd_10g.attributes.pose[0].recall', 'f4')}), enquanto o SCRFD-0.5G e o YuNet desceram. "
        f"Em iluminação extrema e em expressões exageradas, a revocação do SCRFD-10G foi mais alta do que nos grupos "
        f"normais ({N('D3', 'detectors.scrfd_10g.attributes.illumination[1].recall', 'f4')} vs. "
        f"{N('D3', 'detectors.scrfd_10g.attributes.illumination[0].recall', 'f4')} e "
        f"{N('D3', 'detectors.scrfd_10g.attributes.expression[1].recall', 'f4')} vs. "
        f"{N('D3', 'detectors.scrfd_10g.attributes.expression[0].recall', 'f4')}). Os grupos normais de pose, iluminação "
        f"e expressão incluem quase todos os rostos minúsculos das multidões, o que baixa a sua revocação: o tamanho pode "
        f"explicar a inversão na iluminação e na expressão e esconder uma perda real na pose. Não cruzámos tamanho e "
        f"atributo para o separar; a Etapa D mostra que perfis próximos de 90° falham."
    )
    R.p(
        f"Com um rosto por imagem, o SCRFD-10G teve F1 de {N('D3', 'detectors.scrfd_10g.crowd_groups[0].f1', 'f4')}. "
        f"Com mais de 20 rostos, a revocação desceu para {N('D3', 'detectors.scrfd_10g.crowd_groups[3].recall', 'f4')}, "
        f"mas a precisão manteve-se em {N('D3', 'detectors.scrfd_10g.crowd_groups[3].precision', 'f4')}. Numa câmara de "
        f"portátil, o caso habitual tem entre 1 e 5 rostos, onde o SCRFD-10G teve AP de "
        f"{N('D3', 'detectors.scrfd_10g.crowd_groups[0].ap', 'f4')} e {N('D3', 'detectors.scrfd_10g.crowd_groups[1].ap', 'f4')}."
    )
    groups = [
        ("Altura < 16 px", "height_bins[0]"), ("Altura 16–32 px", "height_bins[1]"), ("Altura 32–64 px", "height_bins[2]"),
        ("Altura 64–128 px", "height_bins[3]"), ("Altura ≥ 128 px", "height_bins[4]"),
        ("Sem oclusão", "attributes.occlusion[0]"), ("Oclusão parcial", "attributes.occlusion[1]"),
        ("Oclusão severa", "attributes.occlusion[2]"), ("Desfoque severo", "attributes.blur[2]"),
        ("Pose típica", "attributes.pose[0]"), ("Pose atípica", "attributes.pose[1]"),
        ("Iluminação normal", "attributes.illumination[0]"), ("Iluminação extrema", "attributes.illumination[1]"),
        ("Expressão típica", "attributes.expression[0]"), ("Expressão exagerada", "attributes.expression[1]"),
        ("1 rosto por imagem", "crowd_groups[0]"), ("2–5 rostos", "crowd_groups[1]"),
        ("6–20 rostos", "crowd_groups[2]"), ("Mais de 20 rostos", "crowd_groups[3]"),
    ]
    R.table(
        "Revocação em WIDER FACE val por grupo (640 × 640, score ≥ 0,5).",
        ["Grupo", "Rostos", "SCRFD-10G", "SCRFD-0.5G", "YuNet"],
        [[g, N("D3", f"detectors.scrfd_10g.{p}.gt_count", "int"), *rec3(p)] for g, p in groups],
        [4.6, 2.4, 2.6, 2.6, 2.6],
    )
    R.figure("breakdown", "D3/breakdown.png",
             "Revocação por altura do rosto, por pose, oclusão e desfoque, e por número de rostos por imagem; AP por "
             "número de rostos (640 × 640).", 15.5)

    R.h2("Etapa D  Falhas típicas")
    R.p(
        "Inspecionámos doze falhas do SCRFD-10G@640, quatro em cada categoria. Não incluímos as imagens por terem rostos. "
        "Nos rostos minúsculos, as falhas estavam em multidões distantes e em pessoas desfocadas no fundo, enquanto rostos "
        "vizinhos um pouco maiores foram detetados. Nas poses grandes, falharam perfis próximos de 90° e uma criança "
        "rodada no plano com desfoque de movimento. Noutro caso, um perfil foi detetado com confiança alta, mas a caixa "
        "ia das sobrancelhas ao queixo, enquanto a anotação incluía todo o crânio; o IoU ficou abaixo de 0,5 e o rosto "
        "contou como falhado. Na oclusão severa, mangas, cabelo e bonés tapavam os olhos e o nariz. Uma das anotações "
        "era um cartaz gráfico com uma faixa de olhos, sem um rosto completo. Estes dois últimos casos mostram que parte "
        "das falhas vem da anotação e não do detetor."
    )

    R.h2("Etapa E  Alinhamento por cinco pontos")
    R.p(
        "Alinhamos cada rosto com uma transformação de semelhança estimada a partir dos cinco pontos (Umeyama, 1991). "
        "Esta transformação corrige a rotação no plano, a escala e a posição sem deformar o rosto, ao contrário de uma "
        "transformação afim genérica. Para o ArcFace usamos o modelo canónico de 112 × 112 sem margem, o mesmo do treino "
        "do modelo. Para os atributos usamos 224 × 224 com margem de 0,25, para manter a testa, o cabelo e o contorno do "
        "queixo. Para verificar esta escolha na identidade, comparámos o alinhamento com a alternativa mais simples, um "
        "recorte quadrado da caixa redimensionado para 112 × 112, sem alinhamento (ablação A1). As duas variantes usam "
        "as mesmas fotografias de registo e de validação da Parte 4 e as mesmas deteções; só muda o recorte dado ao "
        "ArcFace. Usámos a validação e não o teste, porque se trata de uma escolha de método. Comparamos o Rank-1 e a "
        "semelhança das identificações corretas."
    )
    a1 = "aligned_5pt"
    u1 = "unaligned_box"
    R.p(
        f"As duas variantes acertaram o Rank-1 em todas as amostras de pessoas registadas da validação "
        f"({N('IDA1', f'{a1}.closed_set_rank1.fraction', 'str')} com alinhamento e "
        f"{N('IDA1', f'{u1}.closed_set_rank1.fraction', 'str')} sem). A diferença está na margem: a semelhança média "
        f"das identificações corretas foi {N('IDA1', f'{a1}.correct_match_similarity.mean', 'f4')} com alinhamento e "
        f"{N('IDA1', f'{u1}.correct_match_similarity.mean', 'f4')} sem, e o alinhamento subiu a semelhança em todos os "
        f"pares (diferença mínima de "
        f"{N('IDA1', 'paired_correct_similarity_delta_aligned_minus_unaligned.min', 'f4')}). Usando a regra de limiar da "
        f"Parte 4 (b é a maior semelhança de um erro e c a menor de uma identificação correta acima de b), o intervalo "
        f"c − b foi "
        + D("c - b", "f4", b=("IDA1", f"{a1}.own_val_fit.b"), c=("IDA1", f"{a1}.own_val_fit.c"))
        + f" com alinhamento (b = {N('IDA1', f'{a1}.own_val_fit.b', 'f4')}, c = {N('IDA1', f'{a1}.own_val_fit.c', 'f4')}) e "
        + D("c - b", "f4", b=("IDA1", f"{u1}.own_val_fit.b"), c=("IDA1", f"{u1}.own_val_fit.c"))
        + f" sem (b = {N('IDA1', f'{u1}.own_val_fit.b', 'f4')}, c = {N('IDA1', f'{u1}.own_val_fit.c', 'f4')}). Com o τ "
        f"da aplicação, ajustado na variante alinhada, o recorte sem alinhamento rejeitaria como Unknown "
        f"{N('IDA1', f'{u1}.at_app_tau.false_reject.fraction', 'str')} amostras de pessoas registadas. Com tão poucas "
        f"amostras, o resultado mostra sobretudo que o alinhamento afasta as pessoas registadas do limiar, e por isso "
        f"mantivemo-lo."
    )

    # =======================================================================
    R.h1("Parte 2  Idade aparente e rótulo de género")
    R.h2("Etapa A  Dados e modelos")
    R.p(
        f"Usámos a versão In the Wild do UTKFace para medir também a deteção em imagens naturais. Como os 68 pontos "
        f"oficiais já não estão disponíveis, detetámos os rostos com a cadeia da aplicação e mantivemos as imagens com "
        f"exatamente um rosto: {N('B2R', 'train_samples', 'int')} de {N('UTK', 'partitions.train', 'int')} no treino, "
        f"{N('P2', f'{br}.val_detection.matched', 'int')} de {N('UTK', 'partitions.validation', 'int')} "
        f"({N('P2', f'{br}.val_detection.coverage', 'pct')}) na validação e "
        f"{N('P2', f'{br}.test_detection.matched', 'int')} de {N('UTK', 'partitions.test', 'int')} "
        f"({N('P2', f'{br}.test_detection.coverage', 'pct')}) no teste."
    )
    R.p(
        f"Comparámos três modelos. O B0 é o genderage da InsightFace, sem treino. O B2_regression e o B2_groups usam a "
        f"mesma MobileNetV3-Large pré-treinada no ImageNet, as mesmas partições, aumentos de dados e semente. O primeiro "
        f"faz regressão da idade com perda L1; o segundo classifica nove faixas etárias e devolve a mediana da faixa. "
        f"Ambos têm uma saída binária para o género. Escolhemos a MobileNetV3-Large porque a aplicação corre quatro redes "
        f"por fotograma: com seis rostos, o B2_regression demorou {N('PERF', 'variants.C.stages_ms.age_gender.median', 'f2')} ms "
        f"na GPU (Parte 5). Com {N('B2R', 'train_samples', 'int')} imagens de treino, uma rede pequena também reduz o risco "
        f"de sobreajuste. Não testámos redes maiores, como a ConvNeXt-Tiny. Também não implementámos a extensão de "
        f"estimação ordinal ou por distribuição de idades (por exemplo, DLDL): demos prioridade à identificação e aos "
        f"testes de sistema. Na aplicação, a incerteza da idade é dada pelo intervalo de largura fixa calculado na "
        f"validação (Etapa C); um modelo por distribuição daria um intervalo próprio para cada rosto, o que não "
        f"verificámos."
    )

    R.h2("Etapa B  Regressão e classificação por faixas")
    t_p2 = R.next_table()
    R.p(
        f"No teste, o B2_regression teve MAE de {N('P2', f'{br}.test_age.mae', 'f2')} anos, face a "
        f"{N('P2', f'{bg}.test_age.mae', 'f2')} no B2_groups e {N('P2', f'{b0}.test_age.mae', 'f2')} no B0 (Tabela {t_p2}). "
        f"O B2_regression teve menor erro em todas as faixas etárias ({F('agemae')}), mas a diferença concentrou-se nas "
        f"crianças e adolescentes ({N('P2', f'{br}.test_age.by_age_group[1].mae', 'f2')} vs. "
        f"{N('P2', f'{bg}.test_age.by_age_group[1].mae', 'f2')} anos entre os 3 e os 9 e "
        f"{N('P2', f'{br}.test_age.by_age_group[2].mae', 'f2')} vs. {N('P2', f'{bg}.test_age.by_age_group[2].mae', 'f2')} "
        f"entre os 10 e os 19) e a partir dos 50 ({N('P2', f'{br}.test_age.by_age_group[7].mae', 'f2')} vs. "
        f"{N('P2', f'{bg}.test_age.by_age_group[7].mae', 'f2')} entre os 60 e os 69). Entre os 20 e os 39 anos, as "
        f"faixas com mais imagens, os dois ficaram quase iguais ({N('P2', f'{br}.test_age.by_age_group[3].mae', 'f2')} vs. "
        f"{N('P2', f'{bg}.test_age.by_age_group[3].mae', 'f2')} entre os 20 e os 29). O B2_groups devolve a mediana da "
        f"faixa, o que dá erro mesmo quando acerta a faixa, e as faixas têm até 10 anos (a última é aberta); não "
        f"separámos este erro do erro de trocar de faixa. A paragem antecipada também pode ter pesado: o B2_groups "
        f"atingiu o melhor resultado de validação na época {N('B2G', 'best_epoch', 'int')} de "
        f"{N('B2G', 'epochs_ran', 'int')} e o MAE de validação oscilou depois disso, enquanto o B2_regression continuou "
        f"a melhorar até à época {N('B2R', 'best_epoch', 'int')} de {N('B2R', 'epochs_ran', 'int')} (Figuras "
        f"{FIG_ORDER.index('b2r_curves') + 1} e {FIG_ORDER.index('b2g_curves') + 1}). Usámos a mesma regra de paragem "
        f"nos dois e não testámos outra. O maior ganho face ao B0 foi nas crianças: entre os 3 e os 9 anos, o MAE "
        f"desceu de {N('P2', f'{b0}.test_age.by_age_group[1].mae', 'f2')} para "
        f"{N('P2', f'{br}.test_age.by_age_group[1].mae', 'f2')} anos. Nos adultos, o erro tende a crescer com a idade e chega a "
        f"{N('P2', f'{br}.test_age.by_age_group[8].mae', 'f2')} anos acima dos 70. No teste, o B2_regression foi "
        f"ligeiramente melhor do que na validação ({N('P2', f'{br}.test_age.mae', 'f2')} vs. "
        f"{N('P2', f'{br}.val_summary.age_mae', 'f2')} anos)."
    )
    p2rows = []
    for label, m in (("B0 (genderage)", b0), ("B2_groups", bg), ("B2_regression", br)):
        p2rows.append([
            label, N("P2", f"{m}.val_summary.age_mae", "f2"), N("P2", f"{m}.test_age.mae", "f2"),
            N("P2", f"{m}.test_age.rmse", "f2"), N("P2", f"{m}.val_summary.q", "f2"),
            f"{N('P2', f'{m}.test_age.interval.coverage', 'pct')} / {N('P2', f'{m}.test_age.interval.mean_width', 'f2')}",
            N("P2", f"{m}.test_gender.macro_f1", "f4"),
        ])
    R.table(
        "Idade aparente e género no UTKFace. MAE, RMSE, q e largura em anos; q fixado na validação.",
        ["Modelo", "MAE val.", "MAE teste", "RMSE teste", "q", "Cobertura / largura", "Macro-F1 género"],
        p2rows, [3.0, 1.9, 1.9, 2.0, 1.6, 3.6, 3.0],
    )
    R.figure("b2r_curves", "B2_regression/curves.png",
             "Treino do B2_regression: perda de treino, MAE de idade e Macro-F1 do género na validação (recortes "
             "guardados), por época.", 15.5)
    R.figure("b2g_curves", "B2_groups/curves.png",
             "Treino do B2_groups, com as mesmas curvas. A paragem antecipada terminou o treino na época 9.", 15.5)
    R.figure("agemae", "P2_test/age_group_mae.png", "MAE de idade aparente por faixa etária no teste do UTKFace.", 13.5)

    R.h2("Etapa C  Intervalo de idade e rejeição no género")
    t_g = R.next_table()
    t_thr = t_g + 1
    A = "sensitivity.A_age_quantile"
    B = "sensitivity.B_gender_error_target"
    R.p(
        f"Mostramos um intervalo de idade em vez de um só valor. Definimos q como um quantil do erro absoluto na "
        f"validação e mostramos [a − q, a + q], arredondado e sem valores negativos. Comparámos na validação quantis de "
        f"70% a 95%. Passar de 80% para 90% aumentou q de {N('TS', f'{A}[2].q_val', 'f2')} para "
        f"{N('TS', f'{A}[4].q_val', 'f2')} anos, isto é, cerca de "
        + D("b - a", "f1", a=("TS", f"{A}[2].q_val"), b=("TS", f"{A}[4].q_val"))
        + " anos a mais de cada lado, para cobrir mais "
        + D("(b - a)*100", "f1", a=("TS", f"{A}[2].val_coverage"), b=("TS", f"{A}[4].val_coverage"))
        + f" pontos percentuais dos rostos; a 95%, q chega a {N('TS', f'{A}[5].q_val', 'f2')} anos. Escolhemos 80%: o "
        f"intervalo contém a idade anotada na maioria dos rostos e ainda é estreito o suficiente para ser útil no ecrã. "
        f"No teste, o intervalo do B2_regression continha a idade anotada em "
        f"{N('P2', f'{br}.test_age.interval.coverage', 'pct')} dos rostos, com largura média de "
        f"{N('P2', f'{br}.test_age.interval.mean_width', 'f2')} anos ({F('thr')}, à esquerda)."
    )
    R.p(
        f"No género, a Tabela {t_g} mostra a precisão, a revocação e o F1 por classe e a matriz de confusão. O "
        f"B2_regression teve F1 de {N('P2', f'{br}.test_gender.per_class[0].f1', 'f4')} em male e "
        f"{N('P2', f'{br}.test_gender.per_class[1].f1', 'f4')} em female. A probabilidade máxima de uma saída binária é "
        f"sempre de pelo menos 0,5, por isso um limiar de 0,5 nunca rejeitaria nada. Definimos τ_g como o menor limiar "
        f"cujo erro entre os rostos aceites na validação não ultrapassa uma meta, e comparámos metas de 1% a 5% "
        f"(Tabela {t_thr}). Com 5%, a regra não rejeita nada: o B2_regression erra só "
        f"{N('TS', f'{B}[4].val_accepted_errors', 'int')} dos {N('TS', f'{B}[4].val_total', 'int')} rostos de validação, e "
        f"τ_g fica na menor confiança observada ({N('TS', f'{B}[4].tau_g_val', 'f4')}). Cada ponto percentual a menos "
        f"retirou entre "
        + D("min(a4-a3, a3-a2, a2-a1, a1-a0)", "int", **{f"a{i}": ("TS", f"{B}[{i}].val_accepted_errors") for i in range(5)})
        + " e "
        + D("max(a4-a3, a3-a2, a2-a1, a1-a0)", "int", **{f"a{i}": ("TS", f"{B}[{i}].val_accepted_errors") for i in range(5)})
        + " erros, mas o número de rostos rejeitados cresceu: "
        + ", ".join(D("b - a", "int", a=("TS", f"{B}[{i}].val_accepted"), b=("TS", f"{B}[{i + 1}].val_accepted"))
                    for i in (3, 2, 1))
        + " e "
        + D("b - a", "int", a=("TS", f"{B}[0].val_accepted"), b=("TS", f"{B}[1].val_accepted"))
        + f". Escolhemos 3%. Na validação, τ_g = {N('TS', f'{B}[2].tau_g_val', 'f4')} aceita "
        f"{N('TS', f'{B}[2].val_accepted', 'int')} dos {N('TS', f'{B}[2].val_total', 'int')} rostos "
        f"({N('TS', f'{B}[2].val_acceptance_rate', 'pct')}), com {N('TS', f'{B}[2].val_accepted_errors', 'int')} erros; "
        f"passar a 2% rejeitaria mais "
        + D("a - b", "int", a=("TS", f"{B}[2].val_accepted"), b=("TS", f"{B}[1].val_accepted"))
        + " rostos, dos quais só "
        + D("b - a", "int", a=("TS", f"{B}[1].val_accepted_errors"), b=("TS", f"{B}[2].val_accepted_errors"))
        + f" estavam errados. No teste, o B2_regression aceitou {N('TS', f'{B}[2].test_accepted', 'int')} de "
        f"{N('TS', f'{B}[2].test_total', 'int')} rostos, com {N('TS', f'{B}[2].test_accepted_error_rate', 'pct')} de erro "
        f"entre os aceites; os restantes aparecem como uncertain ({F('thr')}, ao centro)."
    )
    R.p(
        f"A ordem destes passos importa. O teste congelado das Tabelas {t_p2} e {t_g} correu com a regra original de "
        f"5% (τ_g = {N('P2', f'{br}.val_summary.tau_gender', 'f4')}), e esse registo fica como foi obtido; as métricas de "
        f"género dessas tabelas usam todos os rostos, sem rejeição. A mudança para 3% "
        f"veio depois e baseou-se só na validação, onde a regra de 5% já aceitava todos os rostos. O script que compara "
        f"as metas também calcula cada nível no teste; essas colunas da Tabela {t_thr} servem apenas para descrever o "
        f"efeito e não entraram na escolha. Com a mesma regra de 5% e a mesma validação, o τ_g do teste congelado "
        f"({N('P2', f'{br}.val_summary.tau_gender', 'f4')}) difere um pouco do da Tabela {t_thr} "
        f"({N('TS', f'{B}[4].tau_g_val', 'f4')}): o teste congelado reutiliza os cinco pontos guardados na cache de "
        f"deteção, com quatro casas decimais, enquanto a calibração da aplicação volta a detetar cada imagem. A "
        f"pequena diferença nos pontos muda o alinhamento e, com ele, a confiança mínima observada."
    )
    grows = []
    for label, m in (("B0", b0), ("B2_groups", bg), ("B2_regression", br)):
        cm = f"{m}.test_gender.confusion_matrix.counts"
        for ci, cls in enumerate(("male", "female")):
            grows.append([
                label if ci == 0 else "", cls, N("P2", f"{m}.test_gender.per_class[{ci}].support", "int"),
                N("P2", f"{m}.test_gender.per_class[{ci}].precision", "f4"),
                N("P2", f"{m}.test_gender.per_class[{ci}].recall", "f4"),
                N("P2", f"{m}.test_gender.per_class[{ci}].f1", "f4"),
                N("P2", f"{cm}[{ci}][0]", "int"), N("P2", f"{cm}[{ci}][1]", "int"),
            ])
    R.table(
        "Rótulo de género no teste do UTKFace: métricas por classe e matriz de confusão (linhas: classe anotada).",
        ["Modelo", "Classe", "Suporte", "Precisão", "Revocação", "F1", "Previsto male", "Previsto female"],
        grows, [2.6, 1.6, 1.6, 1.8, 1.9, 1.7, 2.3, 2.5],
    )
    trows = []
    for i in range(5):
        trows.append([
            f"{N('TS', f'{B}[{i}].target_error_percent', 'int')}%" + (" (escolhida)" if i == 2 else ""),
            N("TS", f"{B}[{i}].tau_g_val", "f6"),
            f"{N('TS', f'{B}[{i}].val_accepted', 'int')} / {N('TS', f'{B}[{i}].val_total', 'int')}",
            N("TS", f"{B}[{i}].val_accepted_errors", "int"),
            f"{N('TS', f'{B}[{i}].test_accepted', 'int')} / {N('TS', f'{B}[{i}].test_total', 'int')}",
            N("TS", f"{B}[{i}].test_accepted_error_rate", "pct"),
        ])
    R.table(
        "Escolha de τ_g para o B2_regression. A meta e τ_g foram escolhidos na validação; as duas últimas colunas só "
        "reportam o teste.",
        ["Meta de erro", "τ_g", "Aceites (val.)", "Erros aceites (val.)", "Aceites (teste)", "Erro aceites (teste)"],
        trows, [2.8, 2.0, 3.0, 3.0, 3.0, 3.2],
    )
    R.figure("thr", "threshold_sensitivity/threshold_sensitivity.png",
             "Efeito do nível escolhido na validação, medido no teste: largura média do intervalo de idade em função da "
             "cobertura (esquerda), erro do género entre os aceites em função da fração aceite (centro) e o mesmo para a "
             "expressão no AffectNet test e no BTFER (direita). Cada ponto é um nível; as curvas são apenas descritivas.",
             16.5)

    R.h2("Etapa D  Diferenças entre grupos e condições de imagem")
    R.p(
        f"Nos três modelos, a exatidão do género foi mais baixa no grupo Asian do UTKFace "
        f"({N('P2', f'{br}.test_gender_by_race.Asian.accuracy', 'f4')} no B2_regression, face a "
        f"{N('P2', f'{br}.test_gender_by_race.Indian.accuracy', 'f4')}–{N('P2', f'{br}.test_gender_by_race.Black.accuracy', 'f4')} "
        f"nos outros grupos; {F('demo')}). No mesmo grupo, o MAE de idade foi o mais baixo "
        f"({N('P2', f'{br}.test_age.by_race.Asian.mae', 'f2')} anos). No manifesto de teste, "
        + D("a/t", "pct", a=("UTKCSV", "test.Asian.age_le_2"), t=("UTKCSV", "test.Asian.total"))
        + " das imagens do grupo Asian são de bebés até 2 anos, face a "
        + D("a/t", "pct", a=("UTKCSV", "test.Black.age_le_2"), t=("UTKCSV", "test.Black.total"))
        + "–"
        + D("a/t", "pct", a=("UTKCSV", "test.Indian.age_le_2"), t=("UTKCSV", "test.Indian.total"))
        + " em White, Black e Indian e "
        + D("a/t", "pct", a=("UTKCSV", "test.Others.age_le_2"), t=("UTKCSV", "test.Others.total"))
        + f" em Others. A exatidão do género depende muito da idade: foi "
        f"{N('P2', f'{br}.test_gender_by_age_group.0-2.accuracy', 'f4')} até aos 2 anos, "
        f"{N('P2', f'{br}.test_gender_by_age_group.3-9.accuracy', 'f4')} entre os 3 e os 9 e "
        f"{N('P2', f'{br}.test_gender_by_age_group.10-19.accuracy', 'f4')} entre os 10 e os 19, e ficou entre "
        + D("min(a, b, c, d, e, f)", "f4", **{k: ("P2", f"{br}.test_gender_by_age_group.{g}.accuracy") for k, g in
                                             zip("abcdef", ("20-29", "30-39", "40-49", "50-59", "60-69", "70+"))})
        + " e "
        + D("max(a, b, c, d, e, f)", "f4", **{k: ("P2", f"{br}.test_gender_by_age_group.{g}.accuracy") for k, g in
                                             zip("abcdef", ("20-29", "30-39", "40-49", "50-59", "60-69", "70+"))})
        + f" a partir dos 20. Por outro lado, a idade de um bebé tem um erro absoluto pequeno. A composição etária pode "
        f"explicar parte das duas diferenças, mas não as explica sozinha: o grupo Others tem uma proporção de bebés "
        f"parecida e, mesmo assim, uma exatidão do género de "
        f"{N('P2', f'{br}.test_gender_by_race.Others.accuracy', 'f4')}. Não fizemos a análise por grupo dentro de cada "
        f"faixa etária, por isso não separamos o efeito da idade do efeito do grupo."
    )
    ic = f"{br}.test_imaging_conditions"
    ic4 = lambda c: {k: ("P2", f"{ic}.{c}[{i}].mae") for i, k in enumerate("abcd")}
    R.p(
        f"Fixámos na validação os quartis de quatro condições de imagem e medimos o MAE do B2_regression no teste. "
        f"Entre os quartis, o MAE ficou entre "
        + D("min(a, b, c, d)", "f2", **ic4("face_height_px")) + " e "
        + D("max(a, b, c, d)", "f2", **ic4("face_height_px"))
        + " anos na altura do rosto e entre "
        + D("min(a, b, c, d)", "f2", **ic4("laplacian_var")) + " e "
        + D("max(a, b, c, d)", "f2", **ic4("laplacian_var"))
        + " anos no desfoque (variância do Laplaciano), com uma variação de cerca de "
        + D("(max(a, b, c, d) - min(a, b, c, d) + max(e, f, g, h) - min(e, f, g, h)) / 2", "f1",
            **{k: ("P2", f"{ic}.face_height_px[{i}].mae") for i, k in enumerate("abcd")},
            **{k: ("P2", f"{ic}.laplacian_var[{i}].mae") for i, k in enumerate("efgh")})
        + " anos entre quartis nos dois casos. Na assimetria dos cinco pontos, usada como indicador de pose, o MAE "
        + "ficou entre "
        + D("min(a, b, c, d)", "f2", **ic4("yaw_proxy")) + " e "
        + D("max(a, b, c, d)", "f2", **ic4("yaw_proxy"))
        + " anos. No brilho do recorte, o quartil mais escuro e o mais claro diferiram cerca de "
        + D("a - b", "f1", a=("P2", f"{ic}.crop_brightness[0].mae"), b=("P2", f"{ic}.crop_brightness[3].mae"))
        + f" anos ({N('P2', f'{ic}.crop_brightness[0].mae', 'f2')} vs. "
        + f"{N('P2', f'{ic}.crop_brightness[3].mae', 'f2')} anos)."
    )
    R.figure("demo", "P2_test/demographic_fairness.png",
             "MAE de idade aparente e exatidão do rótulo de género por grupo étnico anotado no UTKFace (teste).", 15.0)

    # =======================================================================
    R.h1("Parte 3  Expressão facial")
    R.h2("Etapa A  Dados e margem para a deteção")
    t_pad = R.next_table()
    R.p(
        f"Os recortes do AffectNet Aligned (112 × 112) e do BTFER são muito apertados e o detetor não encontra o rosto "
        f"sem margem. Para usar a mesma cadeia da aplicação, acrescentámos uma borda preta antes da deteção e testámos "
        f"25%, 50%, 75% e 100% por lado na validação (Tabela {t_pad}). Escolhemos 50%, a menor borda com as "
        f"{N('PAD', 'candidates[1].matched', 'int')} imagens com exatamente um rosto detetado. Na câmara não há borda."
    )
    R.table(
        "Borda preta por lado antes da deteção, na validação do AffectNet (SCRFD-10G@640, score ≥ 0,5).",
        ["Borda", "Um rosto", "Taxa", "Nenhum rosto", "Vários rostos"],
        [[f"{pct}%", N("PAD", f"candidates[{i}].matched", "int"), N("PAD", f"candidates[{i}].match_rate", "pct"),
          N("PAD", f"candidates[{i}].no_face", "int"), N("PAD", f"candidates[{i}].multiple_faces", "int")]
         for i, pct in enumerate((25, 50, 75, 100))],
        [2.4, 2.6, 2.4, 2.8, 2.8],
    )

    R.h2("Etapa B  Treino e ablações")
    t_abl = R.next_table()
    R.p(
        f"Afinámos uma MobileNetV3-Large (E1) durante 10 épocas e escolhemos a época pelo Macro-F1 de validação. Ao "
        f"contrário do B2, fixámos o número de épocas à partida, sem paragem antecipada, para as três variantes terem o "
        f"mesmo treino e diferirem só no que a ablação muda. No treino, {N('AFFCACHE', 'fallback_by_split.train', 'int')} das "
        f"{N('EXP', 'partitions.affectnet_train.kept', 'int')} imagens não tiveram exatamente um rosto detetado "
        f"({N('AFFCACHE', 'states_by_split.train.no_face', 'int')} sem rosto e "
        f"{N('AFFCACHE', 'states_by_split.train.multiple_faces', 'int')} com vários rostos); essas imagens entraram no "
        f"treino redimensionadas diretamente para 224 × 224, sem alinhamento. Fizemos "
        f"duas ablações (Tabela {t_abl}). Com pesos inversos à frequência, a classe disgust, a menos frequente no treino "
        f"({N('EXP', 'partitions.affectnet_train.kept_by_label.disgust', 'int')} imagens), recebeu peso "
        f"{N('E1W', 'class_weights.disgust', 'f4')}. O Macro-F1 passou de {N('E1U', 'val_classification.macro_f1', 'f4')} "
        f"para {N('E1W', 'val_classification.macro_f1', 'f4')}, uma diferença de "
        + D("a - b", "int", a=("E1W", "val_classification.correct"), b=("E1U", "val_classification.correct"))
        + f" imagens corretas em {N('E1W', 'val_classification.count', 'int')}. A revocação de fear, sad e disgust subiu, "
        f"mas a de neutral desceu de {N('E1U', 'val_classification.per_class[0].recall', 'f4')} para "
        f"{N('E1W', 'val_classification.per_class[0].recall', 'f4')} e a de anger de "
        f"{N('E1U', 'val_classification.per_class[6].recall', 'f4')} para {N('E1W', 'val_classification.per_class[6].recall', 'f4')}; "
        f"a de happy quase não mudou ({N('E1U', 'val_classification.per_class[1].recall', 'f4')} para "
        f"{N('E1W', 'val_classification.per_class[1].recall', 'f4')}). Mantivemos os pesos pelo Macro-F1 e pelo menor erro entre as previsões aceites, sabendo que a diferença é pequena. "
        f"Na variante escolhida, o Macro-F1 de validação ainda subia na última época ({F('e1_curves')}); mais épocas "
        f"podiam ajudar, mas não o testámos."
    )
    R.p(
        f"O alinhamento 224 × 224 com margem de 0,25 foi pensado para imagens completas, onde a margem guarda a testa, o "
        f"cabelo e o queixo (Parte 1). Nos recortes de 112 × 112 do AffectNet, essa margem cai em boa parte fora do "
        f"recorte original. Preenchemos essa zona com zeros; em média, a região a zeros ocupa "
        f"{N('AFFCACHE', 'black_border_frac_mean', 'pct')} da imagem de entrada. Replicar os píxeis da borda baixou o "
        f"Macro-F1 para {N('E1R', 'val_classification.macro_f1', 'f4')} e a revocação de disgust para "
        f"{N('E1R', 'val_classification.per_class[5].recall', 'f4')}, por isso mantivemos os zeros. Esta comparação só "
        f"usa recortes com borda artificial. Na câmara, a mesma zona tem cabelo e fundo reais, que o E1 não viu no "
        f"treino nem nos testes; não medimos o efeito desta diferença."
    )
    R.figure("e1_curves", "E1_weighted/curves.png",
             "Treino do E1 escolhido: perda de treino e, na validação do AffectNet (recortes guardados), Macro-F1 e "
             "exatidão balanceada por época.", 13.5)
    R.table(
        "Ablações do E1 na validação do AffectNet (recortes guardados durante o treino). O erro é medido nos 80% de "
        "imagens aceites.",
        ["Variante", "Melhor época", "Exatidão", "Exat. balanceada", "Macro-F1", "Erro aceites"],
        [[lab, f"{N(a, 'best_epoch', 'int')}/{N(a, 'epochs_ran', 'int')}", N(a, "val_classification.accuracy", "f4"),
          N(a, "val_classification.balanced_accuracy", "f4"), N(a, "val_classification.macro_f1", "f4"),
          N(a, "val_selective.accepted_error_rate", "pct")]
         for lab, a in (("Pesos inversos, zeros (escolhida)", "E1W"), ("Sem pesos, zeros", "E1U"),
                        ("Pesos inversos, borda replicada", "E1R"))],
        [5.0, 2.2, 2.2, 2.8, 2.2, 2.4], "LCCCCC",
    )

    R.h2("Etapa C  Avaliação intrabase e entre bases")
    t_p3 = R.next_table()
    R.p(
        f"Fixámos τ_e na validação como o limiar que aceita 80% das imagens: a "
        + D("-((-0.8*n)//1)", "int", n=("P3", f"{p1}.affectnet_val.classification.count"))
        + f".ª maior confiança entre as {N('P3', f'{p1}.affectnet_val.classification.count', 'int')} imagens de "
        f"validação, o que deu τ_e = {N('P3', f'{p1}.tau_expression_val', 'f4')} no E1 e "
        f"{N('P3', f'{pe}.tau_expression_val', 'f4')} no E0; não usámos a regra do género. Tal como no género, o "
        f"teste congelado reutiliza os cinco "
        f"pontos da cache com quatro casas decimais, enquanto a calibração da aplicação volta a detetar cada imagem. "
        f"Por isso, no E1 o τ_e difere ligeiramente ({N('P3', f'{p1}.tau_expression_val', 'f6')} no teste congelado "
        f"vs. {N('TS', 'sensitivity.C_expression_acceptance_ratio[2].tau_e_val', 'f6')} na calibração), o que muda "
        f"em "
        + D("a - b", "int", a=("P3", f"{p1}.affectnet_test.selective.accepted"),
            b=("TS", "sensitivity.C_expression_acceptance_ratio[2].affectnet_test_accepted"))
        + f" imagem o total aceite no AffectNet test ({N('P3', f'{p1}.affectnet_test.selective.accepted', 'int')} vs. "
        f"{N('TS', 'sensitivity.C_expression_acceptance_ratio[2].affectnet_test_accepted', 'int')}). Com sete classes, o E1 "
        f"acertou em {N('P3', f'{p1}.affectnet_val.classification.accuracy', 'pct')} das imagens originais de "
        f"validação (a Tabela {t_abl} usa os recortes guardados no treino, como explicado na Secção 2). Com a regra do "
        f"género, uma meta de 5% aceitaria só {N('TS', 'sensitivity.D_expression_gender_error_rule[0].val_accepted', 'int')} "
        f"das {N('TS', 'sensitivity.D_expression_gender_error_rule[0].val_total', 'int')} imagens de validação, e uma "
        f"de 10%, {N('TS', 'sensitivity.D_expression_gender_error_rule[1].val_accepted', 'int')}. Fixámos por isso a "
        f"fração aceite em vez do erro. Na validação, o erro entre as aceites desceu gradualmente com a fração aceite: "
        f"{N('TS', 'sensitivity.C_expression_acceptance_ratio[4].val_accepted_error_rate', 'pct')} com todas as imagens, "
        f"{N('TS', 'sensitivity.C_expression_acceptance_ratio[2].val_accepted_error_rate', 'pct')} com 80% e "
        f"{N('TS', 'sensitivity.C_expression_acceptance_ratio[0].val_accepted_error_rate', 'pct')} com 60%. Escolhemos "
        f"80% para a expressão aparecer na maioria dos rostos; aceitar só 60% baixaria o erro em mais "
        + D("(a - b)*100", "f1", a=("TS", "sensitivity.C_expression_acceptance_ratio[2].val_accepted_error_rate"),
            b=("TS", "sensitivity.C_expression_acceptance_ratio[0].val_accepted_error_rate"))
        + f" pontos, mas deixaria 40% dos rostos sem expressão ({F('thr')}, à direita). No AffectNet test, o E1 obteve Macro-F1 de "
        f"{N('P3', f'{p1}.affectnet_test.classification.macro_f1', 'f4')}, face a "
        f"{N('P3', f'{pe}.affectnet_test.classification.macro_f1', 'f4')} do E0 (Tabela {t_p3}). No BTFER, sem treino "
        f"adicional, obteve {N('P3', f'{p1}.btfer_test.classification.macro_f1', 'f4')}, face a "
        f"{N('P3', f'{pe}.btfer_test.classification.macro_f1', 'f4')}. Os dois testes têm classes equilibradas, por isso "
        f"a exatidão e a exatidão balanceada quase coincidem. No BTFER, o detetor não encontrou o rosto em "
        f"{N('P3', f'{p1}.btfer_test.fallback', 'int')} das {N('P3', f'{p1}.btfer_test.total', 'int')} imagens; nessa "
        f"imagem, a avaliação usou o recorte do conjunto redimensionado sem alinhamento, e ela conta nas métricas."
    )
    R.p(
        f"Retirámos as imagens repetidas entre partições, mas dentro de cada partição mantivemos o pacote tal como foi "
        f"publicado. No UTKFace removemos todos os duplicados antes de dividir, porque fomos nós a criar as partições; "
        f"nas expressões os testes já vêm definidos, e mexemos neles só o necessário (contempt e fugas entre "
        f"partições). Por SHA-1, o BTFER tem {N('BTFERCSV', 'splits.test.dup_groups', 'int')} grupos de ficheiros "
        f"idênticos ({N('BTFERCSV', 'splits.test.dup_rows', 'int')} das {N('BTFERCSV', 'splits.test.total', 'int')} "
        f"imagens), {N('BTFERCSV', 'splits.test.conflicting_groups', 'int')} deles com rótulos diferentes nas cópias; o "
        f"AffectNet test tem {N('AFFCSV', 'splits.test.dup_groups', 'int')} grupos "
        f"({N('AFFCSV', 'splits.test.dup_rows', 'int')} imagens), {N('AFFCSV', 'splits.test.conflicting_groups', 'int')} "
        f"com rótulos diferentes. Estas cópias contam nas métricas como no pacote, por isso as imagens repetidas pesam "
        f"mais no BTFER; não recalculámos as métricas sem elas. Quando as cópias têm rótulos diferentes, uma delas fica "
        f"necessariamente errada, mas esses grupos são poucos; as contagens dos testes referem-se a ficheiros do pacote "
        f"e não a imagens distintas."
    )
    col0 = lambda m: {f"c{i}": ("P3", f"{m}.affectnet_test.classification.confusion_matrix.counts[{i}][0]") for i in range(7)}
    sum7 = "c0+c1+c2+c3+c4+c5+c6"
    R.p(
        f"O E0 previu neutral em "
        + D(sum7, "int", **col0(pe))
        + f" das {N('P3', f'{pe}.affectnet_test.classification.count', 'int')} imagens do AffectNet test, com revocação de "
        f"{N('P3', f'{pe}.affectnet_test.classification.per_class[5].recall', 'f4')} em disgust e "
        f"{N('P3', f'{pe}.affectnet_test.classification.per_class[4].recall', 'f4')} em fear ({F('recall')}). A "
        f"confiança do E0 também não separa bem os acertos: na validação, das "
        f"{N('E0REL', 'rows[9].samples', 'int')} previsões com confiança entre 90% e 100%, só "
        f"{N('E0REL', 'rows[9].accuracy', 'pct')} estavam certas. O E1 previu "
        f"neutral em "
        + D(sum7, "int", **col0(p1))
        + " imagens, perto das "
        + N("P3", f"{p1}.affectnet_test.classification.per_class[0].support", "int")
        + f" que são de facto neutral. A contrapartida é a revocação de neutral, que desceu de "
        f"{N('P3', f'{pe}.affectnet_test.classification.per_class[0].recall', 'f4')} para "
        f"{N('P3', f'{p1}.affectnet_test.classification.per_class[0].recall', 'f4')} no AffectNet e de "
        f"{N('P3', f'{pe}.btfer_test.classification.per_class[0].recall', 'f4')} para "
        f"{N('P3', f'{p1}.btfer_test.classification.per_class[0].recall', 'f4')} no BTFER."
    )
    cm = f"{p1}.affectnet_test.classification.confusion_matrix.counts"
    R.p(
        f"Os erros do E1 concentram-se em pares de expressões parecidas ({F('conf_aff')}): fear previsto como surprise "
        f"({N('P3', f'{cm}[4][3]', 'int')} casos) e o inverso ({N('P3', f'{cm}[3][4]', 'int')}), e anger e disgust "
        f"({N('P3', f'{cm}[6][5]', 'int')} e {N('P3', f'{cm}[5][6]', 'int')}). Expressões fracas de sad e anger foram muitas "
        f"vezes previstas como neutral ({N('P3', f'{cm}[2][0]', 'int')} e {N('P3', f'{cm}[6][0]', 'int')}). O E1 teve "
        f"melhor resultado no BTFER do que no AffectNet test ({F('conf_btfer')}). Os recortes do BTFER têm maior resolução, e a qualidade das "
        f"imagens e dos rótulos pode explicar a diferença, mas não a medimos."
    )
    R.p(
        f"Com τ_e, o E1 aceitou {N('P3', f'{p1}.affectnet_test.selective.acceptance_rate', 'pct')} das imagens do "
        f"AffectNet test e o erro entre as aceites desceu de "
        + D("1 - a", "pct", a=("P3", f"{p1}.affectnet_test.classification.accuracy"))
        + f" para {N('P3', f'{p1}.affectnet_test.selective.accepted_error_rate', 'pct')}. No BTFER aceitou "
        f"{N('P3', f'{p1}.btfer_test.selective.acceptance_rate', 'pct')} e o erro desceu de "
        + D("1 - a", "pct", a=("P3", f"{p1}.btfer_test.classification.accuracy"))
        + f" para {N('P3', f'{p1}.btfer_test.selective.accepted_error_rate', 'pct')}."
    )
    p3rows = []
    for ds, dsl in (("affectnet_test", "AffectNet test"), ("btfer_test", "BTFER")):
        for lab, m in (("E0 (FER+)", pe), ("E1", p1)):
            c = f"{m}.{ds}.classification"
            p3rows.append([
                dsl, lab, N("P3", f"{c}.accuracy", "f4"), N("P3", f"{c}.balanced_accuracy", "f4"),
                N("P3", f"{c}.macro_precision", "f4"), N("P3", f"{c}.macro_recall", "f4"), N("P3", f"{c}.macro_f1", "f4"),
                f"{N('P3', f'{m}.{ds}.selective.acceptance_rate', 'pct')} / {N('P3', f'{m}.{ds}.selective.accepted_error_rate', 'pct')}",
            ])
    R.table(
        "Expressão facial no AffectNet test (intrabase) e no BTFER (entre bases, sem treino adicional). A última coluna "
        "indica a fração aceite com τ_e e o erro entre as aceites.",
        ["Teste", "Modelo", "Exatidão", "Exat. bal.", "Macro-P", "Macro-R", "Macro-F1", "Aceites / erro"],
        p3rows, [2.5, 1.9, 1.8, 1.8, 1.8, 1.8, 1.8, 3.6],
    )
    R.figure("recall", "P3_test/per_class_recall.png",
             "Revocação por classe de expressão no AffectNet test (esquerda) e no BTFER (direita).", 15.5)
    R.figure("conf_aff", "P3_test/confusion_affectnet_test.png",
             "Matrizes de confusão normalizadas por linha no AffectNet test, para o E0 (esquerda) e o E1 (direita).", 15.5)
    R.figure("conf_btfer", "P3_test/confusion_btfer_cross.png",
             "Matrizes de confusão normalizadas por linha no BTFER, sem treino adicional, para o E0 (esquerda) e o E1 (direita).",
             15.5)

    R.h2("Etapa D  Limites da interpretação")
    R.p(
        "A expressão prevista descreve a configuração visível da face num fotograma. Não indica o que a pessoa sente: a "
        "relação entre a expressão e o estado emocional depende do contexto, da cultura e da pessoa (Kopalidis et al., 2024). Os rótulos "
        "das bases também são ambíguos nas expressões fracas ou misturadas. Mesmo acima de τ_e, cerca de um terço das "
        "previsões aceites estava errado, por isso a aplicação mostra a confiança e marca uncertain abaixo do limiar."
    )

    # =======================================================================
    R.h1("Parte 4  Identificação em conjunto fechado")
    R.h2("Etapa A  Método")
    R.p(
        f"Usamos o w600k_mbf da InsightFace, uma MobileFaceNet (Chen et al., 2018) treinada com a perda ArcFace, sem "
        f"treino adicional. Produz um embedding de 512 dimensões com norma 1. "
        f"Cada pessoa registada é representada pela média de cinco embeddings, de novo com norma 1. A galeria aceita no "
        f"máximo 19 pessoas. Na identificação, calculamos a semelhança de cosseno com cada pessoa registada e mostramos o "
        f"nome da mais próxima só se a semelhança for pelo menos τ; caso contrário, mostramos Unknown."
    )
    R.p(
        "Há duas formas de registar uma pessoa, com a mesma regra: só se usa uma imagem com exatamente um rosto cujo "
        "lado menor da caixa tenha pelo menos 56 px. Este corte é mais exigente do que os 32 px da análise porque o "
        "modelo da galeria serve de referência a todas as comparações seguintes; é uma regra prática, e não testámos "
        "outros valores. Na aplicação, depois do consentimento, o botão Enroll faz uma "
        "contagem decrescente e recolhe cinco fotogramas da câmara com cerca de 1 s de intervalo, pedindo pequenas "
        "mudanças de pose. Na avaliação, os cinco embeddings vêm de fotografias de registo (Etapa B), e o mesmo script "
        "instala essa galeria e o τ na aplicação. Assim, os testes de sistema e a demonstração usam exatamente a galeria "
        "e o limiar avaliados."
    )
    R.p(
        f"Escolhemos o w600k_mbf por ser leve: o alinhamento e o embedding de seis rostos demoraram "
        f"{N('PERF', 'variants.C.stages_ms.alignment_embedding.median', 'f2')} ms na GPU (Parte 5). Não o comparámos com "
        f"o w600k_r50, maior. Uma média por pessoa guarda menos dados biométricos e reduz a pesquisa a um produto de uma "
        f"matriz por um vetor; não a comparámos com guardar os cinco embeddings."
    )
    R.h2("Etapa B  Protocolo e limiar")
    R.p(
        "Cada voluntário tira fotografias com o próprio telemóvel, em três conjuntos separados. As fotografias de "
        "registo incluem o rosto frontal, a cabeça rodada para cada lado e um sorriso, sem variação de iluminação. "
        "O enunciado pede também variação de iluminação no registo, mas não a incluímos; a baixa iluminação só "
        "aparece nas fotografias de teste (condição \"pouca luz\"). As de "
        "validação servem apenas para fixar τ e incluem pessoas não registadas. As de teste estão separadas por "
        "condição: frontal, pose, distância, pouca luz e oclusão; as pessoas não registadas também aparecem no teste. "
        "Pedimos que a validação e o teste sejam fotografados noutro momento ou local, para não comparar fotografias "
        "quase iguais às do registo. Cada conjunto fica numa pasta própria, e o script usa cada pasta só para a sua "
        "função: registo, limiar ou teste."
    )
    R.p(
        "Escolhemos fotografias em vez de sessões de vídeo gravadas com a aplicação porque cada voluntário as tira "
        "sozinho, com vários ângulos e sem marcar várias sessões de gravação. A desvantagem é que uma fotografia de "
        "telemóvel costuma ser mais nítida e mais bem iluminada do que um fotograma da câmara do portátil, por isso os "
        "resultados podem ser otimistas. A identificação com a câmara é verificada à parte nos cenários 4 e 5 da Parte 6."
    )
    R.p(
        "O modelo de cada pessoa usa cinco fotografias de registo escolhidas alternadamente entre frontal, pose e "
        "sorriso. Usamos um modelo misto porque o enunciado pede imagens de registo com várias poses e expressões; a "
        "comparação com um modelo só frontal (Etapa C) verifica esta escolha. Uma fotografia de validação ou de teste "
        "só conta como amostra válida se tiver exatamente um rosto detetado; as restantes são contadas à parte como "
        "falhas. A leitura aplica a orientação EXIF do telemóvel, e as fotografias HEIC são convertidas para JPG antes."
    )
    R.p(
        "Na validação, b é a maior semelhança de uma pessoa não registada ou de uma identificação errada, e c é a menor "
        "semelhança das identificações corretas acima de b. Fixamos τ = (b + c) / 2. Escolhemos esta regra porque a "
        f"validação tem só {N('IDA1', 'aligned_5pt.at_app_tau.valid_unenrolled_probes', 'int')} amostras de pessoas não "
        "registadas, que não chegam para estimar uma taxa de falsas aceitações baixa. O ponto médio separa os erros observados das identificações corretas com a maior "
        "margem possível. Não comparámos esta regra com outras. Os resultados guardados usam pseudónimos (ID_k para "
        "pessoas registadas e UNK_k para não registadas), e o script verifica que nenhum nome real fica nos ficheiros."
    )
    R.p(
        "Com N pessoas na galeria, cada pessoa não registada é comparada com N modelos, e a maior semelhança tende a subir "
        "com N; além disso, uma pessoa registada depois da calibração nunca foi uma amostra de validação. Por isso o τ "
        "fica ligado à configuração e à versão da galeria em que foi calibrado: registar, substituir ou eliminar "
        "qualquer pessoa devolve a aplicação ao limiar por omissão até nova calibração. Enquanto não houver um τ calibrado para "
        "a configuração e a galeria atuais, a aplicação usa 0,40 e mostra o nome com a marca *default τ*, em âmbar. Este "
        "valor por omissão foi escolhido por nós durante o desenvolvimento, de forma conservadora para favorecer Unknown, e "
        "não foi calibrado; serve só para pré-visualização. Com o τ fixado, as fotografias de registo permitem estudar o número de imagens (k = 1, 3 e 5, até 20 "
        "subconjuntos sorteados com semente 42) e a sua diversidade (cinco frontais ou o conjunto misto). As fotografias "
        "de teste frontais com o rosto de pelo menos 112 px de largura permitem estudar o tamanho do rosto: reduzimos a "
        "imagem até o rosto ter 112, 64, 32 e 24 px de largura (112 px é a entrada do ArcFace e 32 px o corte da análise "
        "de atributos), colocamo-la centrada numa tela preta de 1280 × 720 e "
        "voltamos a detetar e identificar. Assim, o detetor reduz a tela para 640 px, tal como faz com um fotograma da "
        "câmara."
    )
    R.h2("Etapa C  Resultados")
    t_id = R.next_table()
    ov = "overall"
    cond_names = (("frontal", "frontal"), ("yaw", "pose"), ("far", "distância"), ("dark", "pouca luz"),
                  ("occluded", "oclusão"))
    cond_txt = "; ".join(
        f"{lab}: {N('IDEV', f'by_condition.{c}.correct_identified.fraction', 'str')} corretas, "
        f"{N('IDEV', f'by_condition.{c}.false_accept.fraction', 'str')} FA"
        for c, lab in cond_names)
    k_txt = "; ".join(
        f"k = {k}: {N('IDK', f'by_k.{k}.correct_identification_rate.mean', 'pct')} ± "
        f"{N('IDK', f'by_k.{k}.correct_identification_rate.std', 'pct')} "
        f"({N('IDK', f'by_k.{k}.actual_subsets', 'int')} subconjuntos)"
        for k in ("1", "3", "5"))
    k_txt += (f"; só frontal {N('IDK', 'diversity_k5.frontal_only_k5.metrics.correct_identified.fraction', 'str')}, "
              f"misto {N('IDK', 'diversity_k5.mixed_diversity_k5.metrics.correct_identified.fraction', 'str')}")
    fs_txt = "; ".join(
        f"{w} px: deteção {N('IDFS', f'by_target_width_px.{w}.detection_coverage.fraction', 'str')}, corretas "
        f"{N('IDFS', f'by_target_width_px.{w}.correct_identification_rate.fraction', 'str')}"
        for w in ("112", "64", "32", "24"))
    R.p(
        f"Participaram três voluntários: {N('IDFIT', 'enrolled_people', 'int')} registados (ID_1 e ID_2) e "
        f"{N('IDFIT', 'unenrolled_people', 'int')} não registado (UNK_1). Cada pessoa registada tinha "
        f"{N('IDENR', 'identities.ID_1.usable', 'int')} fotografias de registo utilizáveis, e nenhuma fotografia de "
        f"validação ou de teste foi rejeitada por falta de rosto ou por ter vários rostos (Tabela {t_id}). No teste, "
        f"o sistema identificou corretamente todas as amostras das pessoas registadas e rejeitou todas as da pessoa "
        f"não registada, em todas as condições. A {F('farfrr')} mostra porquê: no teste, as falsas aceitações desaparecem com um τ muito "
        f"abaixo do escolhido e as falsas rejeições só começam bem acima dele, pelo que o τ fixado na validação fica "
        f"no meio de um intervalo largo sem erros. O número de imagens de registo e a sua diversidade também não "
        f"produziram erros. No ensaio de tamanho do rosto, a deteção e a identificação não tiveram erros até 32 px. "
        f"Aos 24 px, a deteção falhou em {N('IDFS', 'by_target_width_px.24.failures.no_face', 'int')} das "
        f"{N('IDFS', 'by_target_width_px.24.total_photos', 'int')} fotografias, o que baixou a identificação correta "
        f"para {N('IDFS', 'by_target_width_px.24.correct_identification_rate.fraction', 'str')}; nos "
        f"{N('IDFS', 'by_target_width_px.24.detection_coverage.k', 'int')} rostos detetados, não houve erros de "
        f"identificação nem falsas aceitações."
    )
    R.p(
        "Estes resultados não mostram que a identificação seja perfeita. Há só duas pessoas registadas e uma não "
        f"registada, e {N('IDEV', f'{ov}.valid_probes', 'int')} fotografias de teste, por isso nenhum erro observado "
        "é compatível com uma taxa real de alguns por cento. Com tão poucas pessoas, a comparação entre k = 1, 3 e 5 "
        "e entre registo frontal e misto não consegue separar as variantes, e a amostra do ensaio de tamanho de rosto "
        "também é demasiado pequena para estimar a taxa de falha aos 24 px."
    )
    R.table(
        "Identificação em conjunto fechado: galeria das fotografias de registo, τ fixado na validação, teste nas "
        "fotografias de teste.",
        ["Medida", "Definição", "Resultado"],
        [
            ["Calibração", "b, c e τ na validação; tamanho da galeria",
             f"b = {N('IDFIT', 'b', 'f4')}, c = {N('IDFIT', 'c', 'f4')}, τ = {N('IDFIT', 'tau', 'f4')}; "
             f"N = {N('IDFIT', 'enrolled_people', 'int')}; {N('IDFIT', 'valid_probes', 'int')} amostras de validação"],
            ["Amostras válidas", "Fotografias de teste com exatamente um rosto detetado",
             N("IDEV", f"{ov}.valid_probe_coverage.fraction", "str")],
            ["Rank-1", "Primeiro candidato correto, sem limiar", N("IDEV", f"{ov}.closed_set_rank1.fraction", "str")],
            ["Identificação correta", "Primeiro candidato correto e semelhança ≥ τ",
             N("IDEV", f"{ov}.correct_identified.fraction", "str")],
            ["Falsa rejeição", "Pessoa registada mostrada como Unknown", N("IDEV", f"{ov}.false_reject.fraction", "str")],
            ["Troca de identidade", "Pessoa registada com outro nome", N("IDEV", f"{ov}.wrong_identity.fraction", "str")],
            ["Falsa aceitação", "Pessoa não registada com um nome", N("IDEV", f"{ov}.false_accept.fraction", "str")],
            ["Condições", "Frontal, pose, distância, pouca luz, oclusão (corretas; FA = falsas aceitações)", cond_txt],
            ["Registo", "k = 1, 3, 5 (média ± desvio da identificação correta); k = 5 só frontal vs. misto", k_txt],
            ["Tamanho do rosto", "Fotografias frontais reduzidas até o rosto ter 112, 64, 32 e 24 px (num fotograma de 1280 × 720)", fs_txt],
        ],
        [3.2, 5.6, 8.2], "LLL",
    )
    R.figure("farfrr", "identity/photos/evaluate/far_frr_curve.png",
             "Falsas aceitações (pessoa não registada) e falsas rejeições (pessoas registadas) nas fotografias de "
             "teste em função de τ. A linha tracejada é o τ fixado na validação; a curva é apenas descritiva e não "
             "serviu para escolher τ.", 14.0)

    # =======================================================================
    R.h1("Parte 5  Desempenho em tempo real")
    R.h2("Etapa A  Custo por etapa")
    t_perf = R.next_table()
    v = "variants"
    R.p(
        f"Comparámos seis variantes na mesma sessão (Tabela {t_perf}). Usámos um vídeo sintético de "
        f"{N('PERF', 'video.frames', 'int')} fotogramas a 1280 × 720, feito a partir de uma imagem com 6 rostos, com "
        f"todos os módulos ativos e sem janela. Cada variante correu 3 vezes, em ordem alternada; descartámos os primeiros "
        f"{N('PERF', 'warmup_frames', 'int')} fotogramas de cada execução. Estes valores medem o débito sem janela e não a "
        f"cadência da janela, que inclui o desenho e a apresentação."
    )
    R.p(
        f"Partilhar o recorte 224 × 224 entre os dois modelos de atributos (B → C) subiu o débito de "
        f"{N('PERF', f'{v}.B.headless_throughput_fps.median', 'f2')} para {N('PERF', f'{v}.C.headless_throughput_fps.median', 'f2')} "
        f"fotogramas/s ("
        + D("c/b - 1", "signed_pct", b=("PERF", f"{v}.B.headless_throughput_fps.median"), c=("PERF", f"{v}.C.headless_throughput_fps.median"))
        + f") e baixou a expressão de {N('PERF', f'{v}.B.stages_ms.expression.median', 'f2')} para "
        f"{N('PERF', f'{v}.C.stages_ms.expression.median', 'f2')} ms. As saídas não mudaram: "
        f"{N('PERF', 'b_vs_c_output_parity.mismatched_frames', 'int')} de {N('PERF', 'b_vs_c_output_parity.frames_compared', 'int')} "
        f"fotogramas diferentes. Os modelos próprios custam mais do que as linhas de base (A → C): mais "
        + D("c - a", "f2", a=("PERF", f"{v}.A.end_to_end_latency_ms.median"), c=("PERF", f"{v}.C.end_to_end_latency_ms.median"))
        + " ms no total e menos "
        + D("1 - c/a", "pct", a=("PERF", f"{v}.A.headless_throughput_fps.median"), c=("PERF", f"{v}.C.headless_throughput_fps.median"))
        + " de débito, em troca de metade do MAE de idade e de mais "
        + D("a - b", "f4", a=("P3", f"{p1}.affectnet_test.classification.macro_f1"), b=("P3", f"{pe}.affectnet_test.classification.macro_f1"))
        + f" de Macro-F1 de expressão no AffectNet test. Nas variantes A, B, C, E e F, o ONNX Runtime corre com a reserva "
        f"de memória da CPU desligada e a reserva da GPU a crescer só o que cada pedido precisa, para não reservar "
        f"memória a mais; a variante D usa as opções por omissão. Esta configuração quase não mudou o débito "
        f"({N('PERF', f'{v}.C.headless_throughput_fps.median', 'f2')} vs. "
        f"{N('PERF', f'{v}.D.headless_throughput_fps.median', 'f2')} fotogramas/s)."
    )
    R.p(
        f"Com o SCRFD-10G@480 (E), a deteção desceu de {N('PERF', f'{v}.C.stages_ms.detection.median', 'f2')} para "
        f"{N('PERF', f'{v}.E.stages_ms.detection.median', 'f2')} ms e o débito subiu para "
        f"{N('PERF', f'{v}.E.headless_throughput_fps.median', 'f2')} fotogramas/s. Nas variantes com GPU, a utilização "
        f"mediana da GPU ficou entre "
        + D("min(a, b, c, d, e)/100", "pct", **{k: ("PERF", f"{v}.{k.upper()}.resources.gpu_percent.median") for k in "abcde"})
        + " e "
        + D("max(a, b, c, d, e)/100", "pct", **{k: ("PERF", f"{v}.{k.upper()}.resources.gpu_percent.median") for k in "abcde"})
        + f", e a RAM do processo entre "
        + D("min(a, b, c, d, e)", "f2", **{k: ("PERF", f"{v}.{k.upper()}.resources.memory_mib.median") for k in "abcde"})
        + " e "
        + D("max(a, b, c, d, e)", "f2", **{k: ("PERF", f"{v}.{k.upper()}.resources.memory_mib.median") for k in "abcde"})
        + f" MiB. Só na CPU (F), com o SCRFD-0.5G@640, o "
        f"débito foi {N('PERF', f'{v}.F.headless_throughput_fps.median', 'f2')} fotogramas/s. A deteção demorou "
        f"{N('PERF', f'{v}.F.stages_ms.detection.median', 'f2')} ms, muito acima dos {d4(11, 'median_ms')} ms medidos só "
        f"com o detetor. As quatro redes correm no mesmo processo e a utilização mediana de CPU foi "
        f"{N('PERF', f'{v}.F.resources.cpu_percent.median', 'pct_val')}, com pico de "
        f"{N('PERF', f'{v}.F.resources.cpu_percent.peak', 'pct_val')} (soma dos "
        f"{N('PERF', 'environment.cpu_count_logical', 'int')} núcleos lógicos); a disputa pelos núcleos pode explicar a "
        f"diferença, mas não a isolámos. Sem GPU, a aplicação completa não corre em tempo real com seis rostos. Desligar "
        f"módulos ou processar menos fotogramas reduz a carga, mas ainda não medimos quanto. A utilização e a memória de GPU dadas pelo NVML referem-se a toda a placa e incluem outros processos "
        f"({N('PERF', 'environment.gpu_mem_used_mib', 'f2')} MiB antes do ensaio); por isso não usamos a memória de GPU para comparar "
        f"variantes."
    )
    prow = []
    for key, lab in (("A", "A  Linhas de base, 10G@640"), ("B", "B  Próprios, sem partilha"),
                     ("C", "C  Próprios, com partilha"), ("D", "D  C com memória padrão do ORT"),
                     ("E", "E  C com 10G@480"), ("F", "F  Só CPU, 0.5G@640")):
        s = f"{v}.{key}"
        prow.append([
            lab, N("PERF", f"{s}.headless_throughput_fps.median", "f2"),
            f"{N('PERF', f'{s}.end_to_end_latency_ms.median', 'f2')} / {N('PERF', f'{s}.end_to_end_latency_ms.p95', 'f2')}",
            N("PERF", f"{s}.stages_ms.detection.median", "f2"), N("PERF", f"{s}.stages_ms.alignment_embedding.median", "f2"),
            N("PERF", f"{s}.stages_ms.age_gender.median", "f2"), N("PERF", f"{s}.stages_ms.expression.median", "f2"),
            N("PERF", f"{s}.resources.memory_mib.median", "f2"),
        ])
    R.table(
        "Débito sem janela com 6 rostos por fotograma (mediana de 3 execuções). Tempos em ms: total (mediana / p95) e "
        "mediana por etapa. RAM do processo em MiB.",
        ["Variante", "FPS", "Total", "Deteção", "ArcFace", "Idade e género", "Expressão", "RAM"],
        prow, [4.1, 1.4, 2.9, 1.6, 1.6, 1.8, 1.8, 1.8], "LCCCCCCC",
    )
    R.h2("Etapa B  Débito com duas pessoas e escolha final do detetor")
    t_win = R.next_table()

    def med3(field: str, kind: str) -> str:
        return D("(a + b + c) - max(a, b, c) - min(a, b, c)", kind,
                 a=("PROF4", f"runs[0].{field}"), b=("PROF4", f"runs[1].{field}"), c=("PROF4", f"runs[2].{field}"))

    fps_lo = D("min(a, b, c)", "f1", a=("PROF4", "runs[0].headless_throughput_fps"),
               b=("PROF4", "runs[1].headless_throughput_fps"), c=("PROF4", "runs[2].headless_throughput_fps"))
    fps_hi = D("max(a, b, c)", "f1", a=("PROF4", "runs[0].headless_throughput_fps"),
               b=("PROF4", "runs[1].headless_throughput_fps"), c=("PROF4", "runs[2].headless_throughput_fps"))
    R.p(
        f"Para decidir entre o SCRFD-10G@640 e o @480 com duas pessoas, usamos a cena 4 da Parte 6, com duas pessoas "
        f"registadas durante 15 s. Reproduzimo-la 3 vezes sem janela, com todos os módulos e salto de fotogramas 1, "
        f"ligada à corrente e sem outras aplicações a usar a GPU, e descartámos os primeiros "
        f"{N('PROF4', 'warmup_frames', 'int')} fotogramas de cada execução (Tabela {t_win}). Usamos os vídeos dos "
        f"cenários em vez de gravar vídeos só para medir o desempenho, para reduzir o número de gravações com "
        f"voluntários; escolhemos a cena 4 porque tem duas pessoas registadas durante todo o vídeo. Como na Etapa A, o "
        f"débito sem janela é um limite superior da cadência na janela, que não medimos à parte; a demonstração ao vivo "
        f"mostra a aplicação com a interface."
    )
    R.p(
        f"O SCRFD-10G@640 processou {fps_lo} a {fps_hi} fotogramas/s, acima dos 25 FPS da regra da Parte 1, e a deteção "
        f"continuou a ser a etapa mais cara. Seguindo a regra da Parte 1, mantivemos o SCRFD-10G@640 e não repetimos o "
        f"ensaio com o @480. A carga do portátil conta: na primeira reprodução dos cenários, com outras aplicações "
        f"abertas a usar a GPU, a mesma cena deu só {N('PROFALL', 'runs[3].headless_throughput_fps', 'f1')} "
        f"fotogramas/s, com a deteção a demorar {N('PROFALL', 'runs[3].stages_ms.detection.median', 'f2')} ms em vez de "
        f"{med3('stages_ms.detection.median', 'f2')} ms. Por isso a demonstração corre com o portátil ligado à corrente "
        f"e sem outras aplicações pesadas."
    )
    R.p(
        "A aplicação não segue os rostos, por isso medimos também a estabilidade das saídas. Usamos os primeiros 10 s da "
        "cena 1, em que uma só pessoa está sentada e parada, reproduzidos com salto 1. Contamos as mudanças de "
        "identidade, de género e de expressão por segundo entre fotogramas seguidos com saída válida, e o desvio-padrão "
        "da idade estimada; os fotogramas sem deteção são contados à parte. No género e na expressão, passar de uma "
        "classe para uncertain, ou de uncertain para uma classe, também conta como mudança."
    )
    R.p(
        f"Com a pessoa parada, a identidade e o género não mudaram e a expressão mudou cerca de uma vez por segundo. O "
        f"intervalo de idade, pelo contrário, quase nunca ficou igual de um fotograma para o seguinte: os extremos são "
        f"a estimativa ± q arredondada ao ano, e uma variação pequena da estimativa basta para mudar um deles "
        f"(desvio-padrão de {N('STAB', 'apparent_age.std_ddof0', 'f2')} anos). Sem seguimento entre fotogramas, o "
        f"intervalo mostrado oscila mesmo com a pessoa parada."
    )
    R.table(
        "Débito com duas pessoas e estabilidade. Valores do débito: mediana de 3 execuções.",
        ["Ensaio", "Condição", "Resultado"],
        [
            ["Débito sem janela", "Cena 4 (2 pessoas), SCRFD-10G@640, todos os módulos, salto 1",
             f"{med3('headless_throughput_fps', 'f1')} fotogramas/s; total {med3('end_to_end_latency_ms.median', 'f2')} / "
             f"{med3('end_to_end_latency_ms.p95', 'f2')} ms (mediana / p95); deteção "
             f"{med3('stages_ms.detection.median', 'f2')} ms; CPU {med3('resources.cpu_percent.median', 'pct_val')}; GPU "
             f"{med3('resources.gpu_percent.median', 'pct_val')} (toda a placa); RAM {med3('resources.memory_mib.median', 'int')} MiB; "
             f"memória da GPU {med3('resources.gpu_used_mib.median', 'int')} MiB (NVML, todos os processos)"],
            ["Estabilidade", "Primeiros 10 s da cena 1 (1 pessoa parada), salto 1",
             f"{N('STAB', 'processed_frames_in_window', 'int')} fotogramas, todos com 1 rosto; mudanças/s: identidade "
             f"{N('STAB', 'identity.flips_per_second', 'f2')}, género {N('STAB', 'gender_label.flips_per_second', 'f2')}, "
             f"expressão {N('STAB', 'facial_expression.flips_per_second', 'f2')}; desvio-padrão da idade "
             f"{N('STAB', 'apparent_age.std_ddof0', 'f2')} anos; extremos do intervalo de idade alterados em "
             f"{N('STAB', 'apparent_age.interval_endpoint_change_rate', 'pct')} dos pares seguidos"],
        ],
        [3.8, 6.2, 7.0], "LLL",
    )

    # =======================================================================
    R.h1("Parte 6  Testes de sistema")
    t_sys6 = R.next_table()
    R.p(
        f"Gravámos os cinco cenários do enunciado com a câmara do portátil, através da opção Evaluation recording "
        f"(Tabela {t_sys6}). A aplicação guarda, por segmento, os instantes, o número de pessoas e as identidades "
        f"esperadas, que servem de anotação. Os cenários são independentes das fotografias da Parte 4, e a pessoa do "
        f"cenário 5 não está na galeria. Com a galeria e o τ da Parte 4 instalados, reproduzimos cada vídeo sem janela, "
        f"com salto 1 e todos os módulos, e pontuamos o registo JSONL; os rostos não detetados contam no denominador."
    )
    R.p(
        "Não anotámos caixas, porque fazê-lo em todos os fotogramas custaria muito mais tempo. Nos cenários com uma "
        "pessoa, a única caixa é o alvo; no cenário 4 verificamos se cada nome aparece e se o mesmo nome aparece em "
        "dois rostos (a galeria só tem estas duas pessoas). Este método não deteta uma troca dos dois nomes, nem um "
        "rosto Unknown enquanto o outro recebe o nome errado."
    )
    R.p(
        "Fixámos os critérios antes de gravar e não os ajustámos aos resultados. Cada margem cobre um caso previsto: "
        "no cenário 1, os fotogramas com meio rosto quando P2 entra (15%); no cenário 3, os rostos pequenos e os perfis "
        "próximos de 90°, onde a Parte 1 mostrou falhas (70%, reportado por condição); no cenário 4, a regra da Parte 4, "
        "que põe o τ acima de todos os erros da validação e pode rejeitar identificações corretas (20%); no cenário 5, "
        "só as falhas de deteção e de embedding (10%), porque o enunciado pede Unknown e uma única falsa aceitação com o "
        "τ validado faz falhar o cenário. No cenário 2 não há margem: qualquer caixa num campo vazio é um falso positivo."
    )
    s2 = "scenarios[1]"
    R.p(
        "No cenário 2, os instantes dos avisos não serviram como anotação: P1 saiu alguns segundos depois do aviso e o "
        "rosto entrou pouco antes dele, e o cenário falhava "
        f"com {N('SYSPT', f'{s2}.false_box_frames_after_leave', 'int')} de {N('SYSPT', f'{s2}.empty_frames', 'int')} "
        "fotogramas \"vazios\" com caixa, todos com o rosto de P1 ainda, total ou parcialmente, no campo. Anotámos "
        "por isso as fronteiras fotograma a fotograma, com uma regra fixada antes de voltar a pontuar: o campo está "
        "vazio quando nenhuma parte do rosto é visível, a pessoa está presente quando o rosto inteiro está no campo, e "
        "os fotogramas com o rosto cortado pelo bordo não são pontuados. O critério de aprovação não mudou."
    )
    s3 = "scenarios[2].conditions"
    s4 = "scenarios[3].per_person"
    sys_c3 = "; ".join(
        f"{lab}: {N('SYS', f'{s3}.{c}.matched', 'int')}/{N('SYS', f'{s3}.{c}.targets', 'int')} detetados, expressão "
        f"uncertain {N('SYS', f'{s3}.{c}.expression_uncertain_rate', 'pct')}"
        for c, lab in (("pose", "pose"), ("distance", "distância"), ("light", "luz")))
    sys_c4 = "; ".join(
        f"{p}: {N('SYS', f'{s4}.{p}.confirmed_correct', 'int')}/{N('SYS', f'{s4}.{p}.targets', 'int')} "
        f"({N('SYS', f'{s4}.{p}.confirmed_correct_rate', 'pct')}), Unknown {N('SYS', f'{s4}.{p}.unknown', 'int')}"
        for p in ("ID_1", "ID_2")) + f"; nome em dois rostos {N('SYS', 'scenarios[3].duplicate_name_frames', 'int')}"
    R.p(
        f"Os cinco cenários passaram. O caso mais próximo do limite foi ID_1 no cenário 4: em "
        f"{N('SYS', f'{s4}.ID_1.unknown', 'int')} fotogramas a semelhança ficou abaixo de τ e o rosto apareceu como "
        f"Unknown, mas o candidato mais próximo foi sempre ID_1. A semelhança desceu na câmara do portátil, sem confusão "
        f"entre as duas pessoas; a diferença de imagem, pose ou iluminação face às fotografias de telemóvel pode "
        f"explicá-lo, mas não isolámos a causa. No cenário 3, a pose fez subir as expressões marcadas como uncertain."
    )
    R.table(
        "Testes de sistema: guião, critério de aprovação e resultado. P1 e P2 são as duas pessoas registadas (ID_1 e "
        "ID_2 nos resultados).",
        ["Cenário", "Guião", "Critério", "Resultado"],
        [
            ["1. Uma e várias pessoas", "20 s: só P1, parado (10 s); depois P1 e P2",
             "Número de rostos certo em ≥ 85% dos fotogramas",
             f"{N('SYS', 'scenarios[0].exact_count_frames', 'int')}/{N('SYS', 'scenarios[0].total_frames', 'int')} "
             f"({N('SYS', 'scenarios[0].exact_count_rate', 'pct')}); passou"],
            ["2. Entrada e saída", "20 s: campo vazio; P1 entra e fica; P1 sai (fronteiras anotadas no vídeo)",
             "0 fotogramas com caixas com o campo vazio",
             f"{N('SYS', f'{s2}.false_box_frames_after_leave', 'int')}/{N('SYS', f'{s2}.empty_frames', 'int')} vazios "
             f"com caixa; {N('SYS', f'{s2}.extra_boxes_on_present_frames', 'int')} caixas a mais e "
             f"{N('SYS', f'{s2}.missed_present_frames', 'int')} fotogramas sem a caixa de P1 em "
             f"{N('SYS', f'{s2}.annotated_present_frames', 'int')} com P1; passou"],
            ["3. Pose, distância e luz", "24 s: P1 roda a cabeça, afasta-se e volta, luz apagada ou lateral",
             "Rosto detetado em ≥ 70% dos fotogramas; resultados por condição", sys_c3 + "; passou"],
            ["4. Duas pessoas registadas", "15 s: P1 e P2 juntos",
             "Nome certo em ≥ 80% dos fotogramas de cada pessoa", sys_c4 + "; passou"],
            ["5. Pessoa não registada", "15 s: uma pessoa fora da galeria",
             "Unknown em ≥ 90% dos fotogramas e nenhuma falsa aceitação com o τ validado",
             f"{N('SYS', 'scenarios[4].correct_rejected', 'int')}/{N('SYS', 'scenarios[4].targets', 'int')} Unknown; "
             f"{N('SYS', 'scenarios[4].false_accept_confirmed', 'int')} falsas aceitações; passou"],
        ],
        [3.2, 5.0, 5.0, 3.8], "LLLL",
    )

    # =======================================================================
    R.h1("3 Limitações e reprodutibilidade")
    R.p(
        "A deteção falha sobretudo em rostos com menos de 32 px, com oclusão ou desfoque severos e em perfis próximos "
        "de 90°. O WIDER val serviu "
        "também para escolher o detetor, pelo que o AP medido não é independente dessa escolha. O UTKFace não tem "
        "identificadores de pessoa, por isso não garantimos que a mesma pessoa não aparece em partições diferentes, e o "
        "B0 pode ter sido treinado com imagens do UTKFace. As partições do AffectNet vêm de um pacote do Kaggle e não "
        "podem ser confirmadas como as oficiais. O E1 foi treinado e testado em recortes apertados com zeros na margem, "
        "enquanto a câmara dá cabelo e fundo reais nessa zona."
    )
    R.p(
        "Escolhemos q, τ_g e τ_e numa única partição de validação; com outra partição, o nível escolhido podia mudar. "
        "Treinámos cada modelo com uma única semente, "
        "pelo que diferenças pequenas, como entre as variantes do E1, podem não se repetir. Sem seguimento, um rosto "
        "perto de um limiar pode mudar de etiqueta entre fotogramas seguidos, e os extremos do intervalo de idade "
        f"mudaram em {N('STAB', 'apparent_age.interval_endpoint_change_rate', 'pct')} dos pares de fotogramas seguidos "
        "com a pessoa parada (Parte 5). Rostos com menos de 32 px não recebem atributos, pelo que pessoas distantes "
        "aparecem sem idade, género nem expressão. O débito foi medido sem janela e é um limite superior da cadência "
        "no ecrã. A identificação é avaliada em fotografias de telemóvel, em geral "
        "melhores do que a câmara do portátil, e com poucos voluntários, sem variação de iluminação nas fotografias "
        "de registo; os cenários com a câmara só a verificam em "
        "duas pessoas registadas e uma não registada."
    )
    R.p(
        "Os scripts de treino e avaliação estão em train/ e experiments/, e os resultados em results/. O README.md "
        "descreve a instalação, a obtenção dos modelos e a execução. Os pesos e os dados não são distribuídos."
    )

    # =======================================================================
    R.h1("4 Considerações éticas")
    t_eth = R.next_table()
    R.p(
        f"A aplicação trata dados biométricos e estima atributos pessoais, por isso só a usamos numa demonstração "
        f"académica com voluntários que deram consentimento. A Tabela {t_eth} responde aos requisitos do enunciado. "
        f"Uma utilização fora deste contexto exigiria uma avaliação própria de proteção de dados."
    )
    R.table(
        "Requisitos éticos do enunciado e o que a aplicação faz.",
        ["Requisito", "O que fazemos"],
        [
            ["Galeria com menos de 20 voluntários", "O código limita a galeria a 19 pessoas. Só registamos quem assinou o "
             "consentimento; não registamos pessoas de passagem nem imagens públicas."],
            ["Processamento local", "Toda a inferência, a galeria e os registos ficam no portátil; nada é enviado para "
             "serviços remotos."],
            ["Guardar só o necessário e poder apagar", "A galeria guarda o nome escolhido e um embedding médio, sem "
             "imagens. Delete e Clear gallery apagam a galeria. As fotografias, os vídeos dos cenários e os registos "
             "ficam só no portátil e são apagados no fim da avaliação ou a pedido do participante. Os resultados e o "
             "relatório usam pseudónimos e não incluem imagens de rostos."],
            ["Consentimento informado", "O formulário (docs/consent_form.md) explica o que é guardado, onde, por quanto "
             "tempo e como apagar, com consentimento separado para as fotografias, o registo, os cenários e um vídeo de "
             "demonstração opcional; neste trabalho a demonstração é ao vivo e não foi gravada. A aplicação pede "
             "confirmação antes de cada registo e de cada gravação."],
            ["Embeddings como dados biométricos", "Os embeddings ficam fora do Git e nunca são escritos nos registos JSONL."],
            ["Sem vigilância, assiduidade ou controlo de acessos", "O README.md declara que a aplicação não pode ser "
             "usada para esses fins nem para decisões com consequências."],
            ["A expressão não mede o estado emocional","A interface e o relatório usam expressão facial; a Etapa D da Parte 3 explica "
             "os limites."],
            ["Género definido pelo dataset", "A interface mostra gender label (dataset), uma classificação binária "
             "segundo o UTKFace."],
            ["Documentar limiares, diferenças entre grupos e falhas", "Partes 1 a 4, Parte 6 e Secção 3."],
        ],
        [5.0, 12.0], "LL",
    )

    # =======================================================================
    R.h1("5 Conclusões")
    R.p(
        f"O SCRFD-10G foi o melhor detetor, mas o custo depende da resolução. A 640 px obteve Medium AP de "
        f"{N('D2', 'results[2].medium_ap', 'f4')} com {d4(2, 'median_ms')} ms na GPU; a 480 px, "
        f"{N('D2', 'results[1].medium_ap', 'f4')} com {d4(1, 'median_ms')} ms. Na CPU, o SCRFD-0.5G@640 é a alternativa. "
        f"As principais perdas estão nos rostos pequenos, ocluídos ou desfocados."
    )
    R.p(
        f"Afinar uma rede compacta melhorou muito as linhas de base. O MAE de idade desceu de "
        f"{N('P2', f'{b0}.test_age.mae', 'f2')} para {N('P2', f'{br}.test_age.mae', 'f2')} anos, e a regressão superou a "
        f"classificação por faixas. Na expressão, o E1 deixou de prever neutral para quase tudo e subiu o Macro-F1 de "
        f"{N('P3', f'{pe}.affectnet_test.classification.macro_f1', 'f4')} para "
        f"{N('P3', f'{p1}.affectnet_test.classification.macro_f1', 'f4')} no AffectNet test e de "
        f"{N('P3', f'{pe}.btfer_test.classification.macro_f1', 'f4')} para {N('P3', f'{p1}.btfer_test.classification.macro_f1', 'f4')} "
        f"no BTFER."
    )
    R.p(
        f"Os limiares escolhidos na validação baixam o erro entre as saídas mostradas, mas com efeito diferente em cada "
        f"tarefa. Com a meta de 3%, o género ficou uncertain em "
        + D("1 - a/t", "pct", a=("TS", "sensitivity.B_gender_error_target[2].test_accepted"),
            t=("TS", "sensitivity.B_gender_error_target[2].test_total"))
        + f" dos rostos de teste, e o erro entre os aceites foi "
        f"{N('TS', 'sensitivity.B_gender_error_target[2].test_accepted_error_rate', 'pct')}. Na expressão, o erro entre "
        f"as aceites ficou em {N('P3', f'{p1}.affectnet_test.selective.accepted_error_rate', 'pct')} no AffectNet test e "
        f"{N('P3', f'{p1}.btfer_test.selective.accepted_error_rate', 'pct')} no BTFER, pelo que a confiança mostrada "
        "continua a ser necessária. O género foi menos exato no grupo Asian; a maior proporção de bebés nesse grupo não "
        "explica sozinha a diferença."
    )
    R.p(
        f"Na identificação, o sistema acertou {N('IDEV', 'overall.correct_identified.fraction', 'str')} amostras de "
        f"pessoas registadas e rejeitou {N('IDEV', 'overall.correct_reject.fraction', 'str')} da pessoa não registada nas "
        f"fotografias de teste, e passou os cinco cenários com a câmara do portátil. Com três voluntários, estes "
        f"resultados só mostram que o sistema separa estas pessoas; o caso mais apertado foi ID_1 no cenário 4 "
        f"({N('SYS', 'scenarios[3].per_person.ID_1.confirmed_correct_rate', 'pct')} de identificações, para um mínimo "
        f"de 80%)."
    )
    R.p(
        f"Sem perder precisão, partilhar o recorte dos atributos foi a otimização mais útil ({N('PERF', f'{v}.B.headless_throughput_fps.median', 'f2')} "
        f"→ {N('PERF', f'{v}.C.headless_throughput_fps.median', 'f2')} fotogramas/s com 6 rostos). Só na CPU, a aplicação "
        f"completa fica longe do tempo real."
    )
    t_rec = R.next_table()
    R.p(f"A Tabela {t_rec} resume as escolhas.")
    R.table(
        "Escolhas por componente: o motivo vem da validação ou do desenho; o teste só reporta o resultado.",
        ["Componente", "Escolha", "Motivo da escolha", "Resultado de teste"],
        [
            ["Deteção com GPU", "SCRFD-10G@640",
             f"Maior Medium AP na fronteira de Pareto no WIDER val; "
             + D("(a + b + c) - max(a, b, c) - min(a, b, c)", "f1",
                 a=("PROF4", "runs[0].headless_throughput_fps"), b=("PROF4", "runs[1].headless_throughput_fps"),
                 c=("PROF4", "runs[2].headless_throughput_fps"))
             + " fotogramas/s sem janela com duas pessoas, acima de 25.",
             f"Sem teste separado; no WIDER val, Medium AP {N('D2', 'results[2].medium_ap', 'f4')}."],
            ["Deteção só com CPU", "SCRFD-0.5G@640",
             "Mais rápido e com mais AP do que o YuNet@640; mesmo código do SCRFD-10G.",
             f"Sem teste separado; no WIDER val, Medium AP {N('D2', 'results[5].medium_ap', 'f4')}."],
            ["Idade e género", "B2_regression",
             f"Menor MAE na validação ({N('P2', f'{br}.val_summary.age_mae', 'f2')} anos, face a "
             f"{N('P2', f'{bg}.val_summary.age_mae', 'f2')} e {N('P2', f'{b0}.val_summary.age_mae', 'f2')}).",
             f"MAE {N('P2', f'{br}.test_age.mae', 'f2')} anos; Macro-F1 de género "
             f"{N('P2', f'{br}.test_gender.macro_f1', 'f4')}."],
            ["Expressão", "E1, pesos inversos, zeros na borda",
             f"Maior Macro-F1 nas ablações de validação ({N('E1W', 'val_classification.macro_f1', 'f4')}).",
             f"Macro-F1 {N('P3', f'{p1}.affectnet_test.classification.macro_f1', 'f4')} intrabase e "
             f"{N('P3', f'{p1}.btfer_test.classification.macro_f1', 'f4')} entre bases."],
            ["Limiares", "q a 80%; τ_g com meta de 3%; τ_e com 80% aceites",
             "Escolhidos na validação; com 5%, o τ_g não rejeitava nenhum rosto.",
             f"Erro entre os aceites: {N('TS', 'sensitivity.B_gender_error_target[2].test_accepted_error_rate', 'pct')} "
             f"no género, {N('P3', f'{p1}.affectnet_test.selective.accepted_error_rate', 'pct')} na expressão "
             f"(AffectNet test)."],
            ["Identidade", "ArcFace w600k_mbf, média por pessoa, alinhamento de cinco pontos",
             "Rede leve; uma média guarda menos dados biométricos; o alinhamento deu mais margem na validação (A1).",
             f"{N('IDEV', 'overall.correct_identified.fraction', 'str')} corretas e "
             f"{N('IDEV', 'overall.false_accept.fraction', 'str')} falsas aceitações (3 pessoas)."],
        ],
        [2.6, 3.6, 6.0, 4.8], "LLLL",
    )

    # =======================================================================
    R.h1("Referências", new_page=True)
    refs = [
        ("Barsoum, E., Zhang, C., Ferrer, C. C. e Zhang, Z. (2016). Training Deep Networks for Facial Expression "
         "Recognition with Crowd-Sourced Label Distribution. ICMI.", "https://arxiv.org/abs/1608.01041", "artigo"),
        ("BTFER7 (s.d.). Balanced Testing of Facial Expression Recognition. Kaggle.",
         "https://www.kaggle.com/datasets/gipinze/btfer7", "dados"),
        ("Chen, S., Liu, Y., Gao, X. e Han, Z. (2018). MobileFaceNets: Efficient CNNs for Accurate Real-Time Face "
         "Verification on Mobile Devices. CCBR.", "https://arxiv.org/abs/1804.07573", "artigo"),
        ("Deng, J., Guo, J., Xue, N. e Zafeiriou, S. (2019). ArcFace: Additive Angular Margin Loss for Deep Face "
         "Recognition. CVPR.", "https://arxiv.org/abs/1801.07698", "artigo"),
        ("Deng, J., Guo, J., Ververas, E., Kotsia, I. e Zafeiriou, S. (2020). RetinaFace: Single-stage Dense Face "
         "Localisation in the Wild. CVPR Workshops.", "https://arxiv.org/abs/1905.00641", "artigo"),
        ("Guo, J., Deng, J., Lattas, A. e Zafeiriou, S. (2022). Sample and Computation Redistribution for Efficient "
         "Face Detection. ICLR.", "https://arxiv.org/abs/2105.04714", "artigo"),
        ("Howard, A. et al. (2019). Searching for MobileNetV3. ICCV.", "https://arxiv.org/abs/1905.02244", "artigo"),
        ("InsightFace (s.d.). InsightFace: 2D and 3D Face Analysis Project. Modelos e documentação.",
         "https://github.com/deepinsight/insightface", "repositório"),
        ("Kopalidis, T., Solachidis, V., Vretos, N. e Daras, P. (2024). Advances in Facial Expression Recognition: A "
         "Survey of Methods, Benchmarks, Models, and Datasets. Information, 15(3).",
         "https://doi.org/10.3390/info15030135", "DOI"),
        ("Mollahosseini, A., Hasani, B. e Mahoor, M. H. (2019). AffectNet: A Database for Facial Expression, Valence, "
         "and Arousal Computing in the Wild. IEEE Transactions on Affective Computing. Pacote alinhado usado: Kaggle "
         "yakhyokhuja/affectnetaligned.", "https://arxiv.org/abs/1708.03985", "artigo"),
        ("ONNX (s.d.). ONNX Model Zoo: emotion-ferplus-8.",
         "https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus", "repositório"),
        ("PyTorch (s.d.). TorchVision: modelos e pesos pré-treinados.", "https://pytorch.org/vision/stable/models.html",
         "documentação"),
        ("Umeyama, S. (1991). Least-Squares Estimation of Transformation Parameters Between Two Point Patterns. IEEE "
         "Transactions on Pattern Analysis and Machine Intelligence.", "https://doi.org/10.1109/34.88573", "DOI"),
        ("Universidade de Coimbra (2026/27). Assignment #3 — Real-Time Facial Analysis. Enunciado da unidade "
         "curricular de Inteligência Artificial para Visão por Computador.", None, None),
        ("Wu, W., Peng, H. e Yu, S. (2023). YuNet: A Tiny Millisecond-level Face Detector. Machine Intelligence "
         "Research. Modelo no OpenCV Zoo.", "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
         "repositório"),
        ("Yang, S., Luo, P., Loy, C. C. e Tang, X. (2016). WIDER FACE: A Face Detection Benchmark. CVPR.",
         "https://arxiv.org/abs/1511.06523", "artigo"),
        ("Zhang, Z., Song, Y. e Qi, H. (2017). Age Progression/Regression by Conditional Adversarial Autoencoder "
         "(UTKFace). CVPR.", "https://susanqq.github.io/UTKFace/", "dados"),
    ]
    for text, url, label in refs:
        R.ref(text, url, label)

    R.save()
    AUDIT_JSON.write_text(json.dumps({
        "docx": str(OUT_DOCX), "tables": R.n_tab, "figures": R.n_fig,
        "numbers": NUMBERS, "derived": DERIVED, "pending": PENDING,
    }, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"OK: {OUT_DOCX.name} | tabelas {R.n_tab} | figuras {R.n_fig} | números {len(NUMBERS)} | "
          f"derivados {len(DERIVED)} | pendentes {len(PENDING)}")


if __name__ == "__main__":
    build()
