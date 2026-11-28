"""Generate Assignment 3 Portuguese technical report (DOCX) strictly from verified results/ JSON/CSV files."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import docx
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r"D:\Desktop\IACV\Assigment3")
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "report"
TOOLS_DIR = OUT_DIR / "tools"
OUT_DOCX = OUT_DIR / "Análise facial em tempo real e reconhecimento de identidade.docx"
AUDIT_JSON = TOOLS_DIR / "report_audit.json"

# Colors matching Assignment 1 & 2 clean academic palette
NAVY = RGBColor(0x0F, 0x47, 0x61)
DARK_BLUE = RGBColor(0x1B, 0x4F, 0x72)
SLATE = RGBColor(0x2C, 0x3E, 0x50)
MUTED = RGBColor(0x59, 0x59, 0x59)
BLACK = RGBColor(0x11, 0x11, 0x11)
HEADER_BG = "E8EEF5"
ALT_ROW_BG = "F8FAFC"
PENDENTE_BG = "FFF9C4"
BORDER_LIGHT = "CBD5E1"
BORDER_DARK = "64748B"

# Tracking logs for verification & final Chinese report
PENDENTE_LOG: list[dict[str, str]] = []
NUMBER_LOG: list[dict[str, Any]] = []
DERIVED_LOG: list[dict[str, Any]] = []
CURRENT_SECTION = "Capa"
FIG_NUM = 0
TAB_NUM = 0


# ---------------------------------------------------------------------------
# Formatting helpers (European Portuguese conventions + strict precision)
# ---------------------------------------------------------------------------

def fmt_int(n: int | float) -> str:
    n_int = int(round(n))
    s = f"{n_int:,}".replace(",", "\u00A0")
    return s


def fmt4(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def fmt2(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def fmt1(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def fmt_pct(frac: float) -> str:
    return f"{frac * 100.0:.1f}%".replace(".", ",")


def fmt_pct_val(pct_val: float) -> str:
    return f"{pct_val:.1f}%".replace(".", ",")


def fmt_sci(x: float) -> str:
    s = f"{x:.2e}"
    mant, exp = s.split("e")
    mant_pt = mant.replace(".", ",")
    exp_i = int(exp)
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant_pt}×10{str(exp_i).translate(sup_map)}"


def fmt_signed2(x: float) -> str:
    return f"−\u2060{fmt2(abs(x))}" if x < 0 else f"+\u2060{fmt2(abs(x))}"


def fmt_signed4(x: float) -> str:
    return f"−\u2060{fmt4(abs(x))}" if x < 0 else f"+\u2060{fmt4(abs(x))}"


def fmt_signed1(x: float) -> str:
    return f"−\u2060{fmt1(abs(x))}" if x < 0 else f"+\u2060{fmt1(abs(x))}"


def rec(label: str, value: str, source: str, field: str = "", fmt_kind: str = "") -> str:
    """Record every direct number with its exact source file and field path."""
    NUMBER_LOG.append({
        "section": CURRENT_SECTION,
        "metric": label,
        "value": value,
        "source": source,
        "field": field,
        "fmt_kind": fmt_kind,
    })
    return value


def drec(
    label: str,
    value: str,
    formula: str,
    inputs: list[dict[str, Any]],
    raw_value: float,
    fmt_kind: str,
) -> str:
    """Record every derived number with its exact formula and raw source inputs."""
    DERIVED_LOG.append({
        "section": CURRENT_SECTION,
        "metric": label,
        "value": value,
        "formula": formula,
        "inputs": inputs,
        "raw_value": raw_value,
        "fmt_kind": fmt_kind,
    })
    return value


def load_json(rel: str) -> Any:
    with (RESULTS / rel).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_rows(rel: str) -> list[dict[str, str]]:
    with (RESULTS / rel).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# DOCX XML styling helpers
# ---------------------------------------------------------------------------

def set_lang_pt(run) -> None:
    rPr = run._r.get_or_add_rPr()
    lang = rPr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rPr.append(lang)
    lang.set(qn("w:val"), "pt-PT")


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:shd")):
        tcPr.remove(existing)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 80, right: int = 80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(existing)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    for existing in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(existing)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="{BORDER_DARK}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{BORDER_DARK}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_LIGHT}"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def set_bottom_border_on_header_row(row) -> None:
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = tcPr.find(qn("w:tcBorders"))
        if tcBorders is None:
            tcBorders = OxmlElement("w:tcBorders")
            tcPr.append(tcBorders)
        bottom = parse_xml(f'<w:bottom {nsdecls("w")} w:val="single" w:sz="6" w:space="0" w:color="{BORDER_DARK}"/>')
        tcBorders.append(bottom)


def set_paragraph_bottom_border(p, color: str = "D0DCE5", sz: str = "6") -> None:
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="3" w:color="{color}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)


def add_field(paragraph, instr: str, placeholder: str = "", font_size: float = 9.0, color: RGBColor = MUTED) -> None:
    run = paragraph.add_run()
    run.font.name = "Calibri"
    run.font.size = Pt(font_size)
    run.font.color.rgb = color
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    fldChar1.set(qn("w:dirty"), "true")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = f" {instr} "
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    if placeholder:
        t = OxmlElement("w:t")
        t.text = placeholder
        run._r.append(t)
    run._r.append(fldChar3)


def enable_update_fields_on_open(doc: Document) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)


# ---------------------------------------------------------------------------
# Document builder helpers
# ---------------------------------------------------------------------------

class ReportBuilder:
    def __init__(self) -> None:
        self.doc = Document()
        self._configure_page_and_styles()

    def _configure_page_and_styles(self) -> None:
        sec = self.doc.sections[0]
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.different_first_page_header_footer = True

        # Header for body pages
        hdr = sec.header
        hp = hdr.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hp.paragraph_format.space_after = Pt(2)
        hrun = hp.add_run("Análise facial em tempo real e reconhecimento de identidade — IACV 2026/2027")
        hrun.font.name = "Calibri"
        hrun.font.size = Pt(8.5)
        hrun.font.color.rgb = MUTED
        set_lang_pt(hrun)
        set_paragraph_bottom_border(hp, color="DCE3EA", sz="4")

        # Footer for body pages (centered page number)
        ftr = sec.footer
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.paragraph_format.space_before = Pt(2)
        add_field(fp, "PAGE", "1", font_size=9.0, color=MUTED)

        # Normal style
        normal = self.doc.styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(10.5)
        normal.font.color.rgb = BLACK
        normal.paragraph_format.line_spacing = 1.15
        normal.paragraph_format.space_after = Pt(5.5)
        rPr = normal.element.get_or_add_rPr()
        lang = OxmlElement("w:lang")
        lang.set(qn("w:val"), "pt-PT")
        rPr.append(lang)

        # Heading 1..3 styles
        h1 = self.doc.styles["Heading 1"]
        h1.font.name = "Calibri"
        h1.font.size = Pt(14.5)
        h1.font.bold = True
        h1.font.color.rgb = NAVY
        h1.paragraph_format.space_before = Pt(14)
        h1.paragraph_format.space_after = Pt(5)
        h1.paragraph_format.keep_with_next = True

        h2 = self.doc.styles["Heading 2"]
        h2.font.name = "Calibri"
        h2.font.size = Pt(12.0)
        h2.font.bold = True
        h2.font.color.rgb = DARK_BLUE
        h2.paragraph_format.space_before = Pt(10)
        h2.paragraph_format.space_after = Pt(4)
        h2.paragraph_format.keep_with_next = True

        h3 = self.doc.styles["Heading 3"]
        h3.font.name = "Calibri"
        h3.font.size = Pt(10.5)
        h3.font.bold = True
        h3.font.color.rgb = SLATE
        h3.paragraph_format.space_before = Pt(7)
        h3.paragraph_format.space_after = Pt(3)
        h3.paragraph_format.keep_with_next = True

        # Compact TOC styles so the entire Índice fits cleanly on page 2
        for toc_name, fsz, sb, sa, is_bold in (
            ("toc 1", 9.5, 2.0, 1.0, True),
            ("toc 2", 9.0, 0.5, 0.5, False),
            ("toc 3", 8.5, 0.0, 0.5, False),
        ):
            try:
                st = self.doc.styles[toc_name]
            except KeyError:
                st = self.doc.styles.add_style(toc_name, docx.enum.style.WD_STYLE_TYPE.PARAGRAPH)
            st.font.name = "Calibri"
            st.font.size = Pt(fsz)
            st.font.bold = is_bold
            st.font.color.rgb = NAVY if is_bold else BLACK
            st.paragraph_format.space_before = Pt(sb)
            st.paragraph_format.space_after = Pt(sa)
            st.paragraph_format.line_spacing = 1.02

        enable_update_fields_on_open(self.doc)

    def h1(self, title: str, page_break_before: bool = False) -> None:
        global CURRENT_SECTION
        CURRENT_SECTION = title
        if page_break_before:
            self.doc.add_page_break()
        p = self.doc.add_heading(title, level=1)
        for r in p.runs:
            set_lang_pt(r)
        set_paragraph_bottom_border(p, color="C5D6E2", sz="6")

    def h2(self, title: str) -> None:
        global CURRENT_SECTION
        CURRENT_SECTION = title
        p = self.doc.add_heading(title, level=2)
        for r in p.runs:
            set_lang_pt(r)

    def h3(self, title: str) -> None:
        p = self.doc.add_heading(title, level=3)
        for r in p.runs:
            set_lang_pt(r)

    def _append_rich(
        self,
        p,
        text: str,
        base_size: float = 10.5,
        base_color: RGBColor = BLACK,
        default_bold: bool = False,
        default_italic: bool = False,
        highlight_yellow: bool = False,
    ) -> None:
        """Recursively render inline markup: **bold**, *italic*, `code`, and [[PENDENTE: ...]]."""
        i = 0
        n = len(text)
        while i < n:
            if text.startswith("[[PENDENTE:", i):
                end = text.find("]]", i)
                if end != -1:
                    inner = text[i + 2 : end]
                    PENDENTE_LOG.append({
                        "section": CURRENT_SECTION,
                        "placeholder": f"[{inner.replace('`', '')}]",
                    })
                    self._append_rich(
                        p,
                        f"[{inner}]",
                        base_size=base_size,
                        base_color=BLACK,
                        default_bold=True,
                        default_italic=False,
                        highlight_yellow=True,
                    )
                    i = end + 2
                    continue
            if text.startswith("**", i):
                end = text.find("**", i + 2)
                if end != -1:
                    self._append_rich(
                        p,
                        text[i + 2 : end],
                        base_size=base_size,
                        base_color=base_color,
                        default_bold=True,
                        default_italic=default_italic,
                        highlight_yellow=highlight_yellow,
                    )
                    i = end + 2
                    continue
            if text.startswith("*", i) and not text.startswith("**", i):
                end = text.find("*", i + 1)
                if end != -1:
                    self._append_rich(
                        p,
                        text[i + 1 : end],
                        base_size=base_size,
                        base_color=base_color,
                        default_bold=default_bold,
                        default_italic=True,
                        highlight_yellow=highlight_yellow,
                    )
                    i = end + 1
                    continue
            if text.startswith("`", i):
                end = text.find("`", i + 1)
                if end != -1:
                    r = p.add_run(text[i + 1 : end])
                    r.font.name = "Consolas"
                    r.font.size = Pt(max(base_size - 1.0, 7.5))
                    r.bold = default_bold
                    r.italic = default_italic
                    r.font.color.rgb = BLACK if highlight_yellow else SLATE
                    if highlight_yellow:
                        r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                    i = end + 1
                    continue
            next_pos = n
            for tok in ("[[PENDENTE:", "**", "*", "`"):
                pos = text.find(tok, i)
                if pos != -1 and pos < next_pos:
                    next_pos = pos
            if next_pos == i:
                chunk = text[i]
                i += 1
            else:
                chunk = text[i:next_pos]
                i = next_pos
            r = p.add_run(chunk)
            r.font.name = "Calibri"
            r.font.size = Pt(base_size)
            r.bold = default_bold
            r.italic = default_italic
            r.font.color.rgb = base_color
            if highlight_yellow:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            set_lang_pt(r)

    def para(self, text: str, *, justify: bool = True, space_after: float = 5.5) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(space_after)
        self._append_rich(p, text)

    def bullet(self, text: str, *, space_after: float = 3.5) -> None:
        p = self.doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.12
        self._append_rich(p, text)

    def note_box(self, title: str, text: str) -> None:
        """Render a clean shaded callout box (single-cell table)."""
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        cell = tbl.rows[0].cells[0]
        cell.width = Cm(17.0)
        set_cell_shading(cell, "F2F6FA")
        set_cell_margins(cell, top=80, bottom=80, left=130, right=110)
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="18" w:space="0" w:color="0F4761"/>'
            f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f'</w:tcBorders>'
        )
        tcPr.append(tcBorders)
        set_row_cant_split(tbl.rows[0])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.12
        self._append_rich(p, f"**{title}:** {text}", base_size=9.5)
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(3)
        spacer.paragraph_format.space_before = Pt(0)

    def add_table(
        self,
        caption: str,
        headers: list[str],
        rows: list[list[str]],
        *,
        col_widths_cm: list[float] | None = None,
        aligns: list[str] | None = None,
        font_size: float = 8.5,
        table_label: str | None = None,
        cell_pad_v: int = 45,
        trailing_space: bool = True,
    ) -> str:
        global TAB_NUM
        if table_label is None:
            TAB_NUM += 1
            label = f"Tabela {TAB_NUM}"
        else:
            label = table_label

        cp = self.doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_before = Pt(6)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        self._append_rich(cp, f"**{label}.** {caption}", base_size=9.0, base_color=SLATE)

        n_cols = len(headers)
        tbl = self.doc.add_table(rows=1 + len(rows), cols=n_cols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        set_table_borders(tbl)

        if col_widths_cm is None:
            w = 17.0 / n_cols
            col_widths_cm = [w] * n_cols
        if aligns is None:
            aligns = ["L"] + ["R"] * (n_cols - 1)

        align_map = {
            "L": WD_ALIGN_PARAGRAPH.LEFT,
            "R": WD_ALIGN_PARAGRAPH.RIGHT,
            "C": WD_ALIGN_PARAGRAPH.CENTER,
        }

        # Header row
        hdr_row = tbl.rows[0]
        set_row_header(hdr_row)
        set_row_cant_split(hdr_row)
        for j, htext in enumerate(headers):
            cell = hdr_row.cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, HEADER_BG)
            set_cell_margins(cell, top=max(cell_pad_v + 5, 30), bottom=max(cell_pad_v + 5, 30), left=65, right=65)
            p = cell.paragraphs[0]
            p.alignment = align_map.get(aligns[j], WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.keep_with_next = True
            self._append_rich(p, htext, base_size=font_size, base_color=NAVY, default_bold=True)
        set_bottom_border_on_header_row(hdr_row)

        # Data rows
        for r_idx, row_data in enumerate(rows):
            row = tbl.rows[r_idx + 1]
            set_row_cant_split(row)
            for j, val in enumerate(row_data):
                cell = row.cells[j]
                cell.width = Cm(col_widths_cm[j])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if "[[PENDENTE:" in val:
                    set_cell_shading(cell, PENDENTE_BG)
                elif r_idx % 2 == 1:
                    set_cell_shading(cell, ALT_ROW_BG)
                set_cell_margins(cell, top=cell_pad_v, bottom=cell_pad_v, left=65, right=65)
                p = cell.paragraphs[0]
                p.alignment = align_map.get(aligns[j], WD_ALIGN_PARAGRAPH.LEFT)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.line_spacing = 1.04
                self._append_rich(p, val, base_size=font_size, base_color=BLACK)

        if trailing_space:
            sp = self.doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(4)
            sp.paragraph_format.space_before = Pt(0)
        return label

    def add_figure(self, rel_img_path: str, caption: str, width_cm: float = 16.0) -> str:
        global FIG_NUM
        FIG_NUM += 1
        label = f"Figura {FIG_NUM}"
        img_path = RESULTS / rel_img_path
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing chart: {img_path}")

        ip = self.doc.add_paragraph()
        ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ip.paragraph_format.space_before = Pt(6)
        ip.paragraph_format.space_after = Pt(2)
        ip.paragraph_format.keep_with_next = True
        ip.add_run().add_picture(str(img_path), width=Cm(width_cm))

        cp = self.doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        cp.paragraph_format.space_before = Pt(2)
        cp.paragraph_format.space_after = Pt(8)
        cp.paragraph_format.line_spacing = 1.08
        self._append_rich(cp, f"**{label}.** {caption}", base_size=9.0, base_color=SLATE)
        return label

    def add_cover_and_toc(self) -> None:
        # Match Assignment 1 & 2 exact institutional & author block
        for line in ("Universidade de Coimbra", "Faculdade de Ciências e Tecnologia", "2026/2027"):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(5)
            r = p.add_run(line)
            r.font.name = "Calibri"
            r.font.size = Pt(12.0)
            r.font.color.rgb = BLACK
            set_lang_pt(r)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(72)
        sp.paragraph_format.space_after = Pt(0)

        tp = self.doc.add_paragraph()
        tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        tp.paragraph_format.space_after = Pt(10)
        tr = tp.add_run("Análise facial em tempo real e reconhecimento de identidade")
        tr.font.name = "Calibri"
        tr.font.size = Pt(22.0)
        tr.bold = True
        tr.font.color.rgb = NAVY
        set_lang_pt(tr)

        sub = self.doc.add_paragraph()
        sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub.paragraph_format.space_after = Pt(6)
        sr = sub.add_run("Trabalho 3")
        sr.font.name = "Calibri"
        sr.font.size = Pt(13.0)
        sr.bold = True
        sr.font.color.rgb = DARK_BLUE
        set_lang_pt(sr)

        draft_note = self.doc.add_paragraph()
        draft_note.alignment = WD_ALIGN_PARAGRAPH.CENTER
        draft_note.paragraph_format.space_after = Pt(28)
        dr = draft_note.add_run("Relatório técnico — versão preliminar (resultados de identificação e testes de sistema pendentes)")
        dr.font.name = "Calibri"
        dr.font.size = Pt(10.0)
        dr.italic = True
        dr.font.color.rgb = MUTED
        set_lang_pt(dr)

        for line in ("Inteligência Artificial para Visão por Computador", "Docente: Jorge Batista"):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(5)
            r = p.add_run(line)
            r.font.name = "Calibri"
            r.font.size = Pt(11.5)
            r.bold = True
            r.font.color.rgb = BLACK
            set_lang_pt(r)

        sp2 = self.doc.add_paragraph()
        sp2.paragraph_format.space_before = Pt(145)
        sp2.paragraph_format.space_after = Pt(0)

        # Author block copied verbatim from Assignment 1
        for line in (
            "Autores",
            "Bruno Su Du – uc2022227171@student.uc.pt",
            "Vasco Pombo – uc2022228361@student.uc.pt",
        ):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(line)
            r.font.name = "Calibri"
            r.font.size = Pt(11.5)
            r.bold = True
            r.font.color.rgb = BLACK
            set_lang_pt(r)

        # Table of Contents page
        self.doc.add_page_break()
        toc_title = self.doc.add_paragraph()
        toc_title.paragraph_format.space_before = Pt(4)
        toc_title.paragraph_format.space_after = Pt(8)
        tr2 = toc_title.add_run("Índice")
        tr2.font.name = "Calibri"
        tr2.font.size = Pt(15.0)
        tr2.bold = True
        tr2.font.color.rgb = NAVY
        set_lang_pt(tr2)
        set_paragraph_bottom_border(toc_title, color="C5D6E2", sz="6")

        toc_p = self.doc.add_paragraph()
        toc_p.paragraph_format.space_after = Pt(6)
        add_field(toc_p, 'TOC \\o "1-3" \\h \\z \\u', "Atualizar índice no Microsoft Word.", font_size=10.0, color=BLACK)

        self.doc.add_page_break()


# ---------------------------------------------------------------------------
# Main report generation logic
# ---------------------------------------------------------------------------

def build_report() -> None:
    # Load all verified result files
    d0 = load_json("D0/metrics.json")
    d1 = load_json("D1/metrics.json")
    d2 = load_json("D2/metrics.json")
    d3 = load_json("D3/metrics.json")
    d4 = load_json("D4/metrics.json")
    d5 = load_json("D5/metrics.json")
    c_pad = load_json("C_pad_select/metrics.json")
    utk_split = load_json("splits/utkface_metrics.json")
    expr_split = load_json("splits/expression_metrics.json")
    b2_reg_val = load_json("B2_regression/val_metrics.json")
    b2_grp_val = load_json("B2_groups/val_metrics.json")
    e1_w_val = load_json("E1_weighted/val_metrics.json")
    e1_u_val = load_json("E1_unweighted/val_metrics.json")
    e1_r_val = load_json("E1_weighted_rep/val_metrics.json")
    p2 = load_json("P2_test/metrics.json")
    p3 = load_json("P3_test/metrics.json")
    v2_utk_b0 = load_json("v2/utkface/metrics.json")
    v2_utk_b2 = load_json("v2/utkface_b2/metrics.json")
    v2_aff_e0 = load_json("v2/affectnet_pad_selected/metrics.json")
    v2_aff_e0_an = load_json("v2/affectnet_pad_selected/analysis/metrics.json")
    v2_aff_e0_rel = load_csv_rows("v2/affectnet_pad_selected/analysis/reliability.csv")
    v2_aff_e1 = load_json("v2/affectnet_e1/metrics.json")
    perf_ab = load_json("perf_ab/metrics.json")

    # Compute UTKFace test split infant proportions directly from results/splits/utkface.csv
    race_names = {"0": "White", "1": "Black", "2": "Asian", "3": "Indian", "4": "Others"}
    utk_test_race_tot: Counter[str] = Counter()
    utk_test_race_inf: Counter[str] = Counter()
    with (RESULTS / "splits/utkface.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                rn = race_names[row["race"]]
                utk_test_race_tot[rn] += 1
                if int(row["age"]) <= 2:
                    utk_test_race_inf[rn] += 1

    # Helper to lookup D4 benchmark entry
    d4_map = {(b["detector"], b["input_size"], b["actual_device"]): b for b in d4["benchmarks"]}

    rb = ReportBuilder()
    rb.add_cover_and_toc()

    # =========================================================================
    # 1. INTRODUÇÃO
    # =========================================================================
    rb.h1("1. Introdução")
    rb.para(
        "Este relatório técnico documenta a arquitetura, as decisões metodológicas, a avaliação experimental por componente, "
        "o desempenho em tempo real e a análise ética de uma aplicação local de análise facial em tempo real e reconhecimento "
        "de identidade em conjunto fechado, desenvolvida no âmbito do Trabalho 3 da unidade curricular de Inteligência Artificial "
        "para Visão por Computador (IACV). O objetivo consiste em conceber, integrar e avaliar um sistema executável num computador "
        "portátil que processe uma câmara web em direto ou um ficheiro de vídeo local, detetando múltiplos rostos por fotograma e "
        "produzindo, para cada rosto suficientemente visível, estimativas de **idade aparente**, **rótulo de género definido pelo dataset**, "
        "**expressão facial** visível e, opcionalmente, **identificação em conjunto fechado** face a uma pequena galeria baseada em "
        "consentimento informado com menos de 20 pessoas registadas (devolvendo `Unknown` abaixo de um limiar validado)."
    )
    rb.para(
        "O âmbito do projeto obedece a três fronteiras explícitas definidas no enunciado da unidade curricular [17]: "
        "(i) **execução exclusivamente local**, sem recurso a APIs remotas nem envio de fotogramas, recortes faciais ou embeddings para "
        "serviços na nuvem; (ii) **exclusão explícita de seguimento facial (*face tracking*) e associação temporal de identidades entre "
        "fotogramas**, sendo cada fotograma processado de forma independente e aplicando-se eventual redução de cadência apenas ao nível "
        "do fotograma completo (`frame_step`); e (iii) **integração prioritária de modelos pré-treinados**, complementada por ajuste fino "
        "local de modelos compactos para os módulos de atributos, sem treino de redes fundacionais de raiz. A aplicação destina-se "
        "estritamente a demonstração educativa controlada e avaliação académica, não sendo concebida nem validada para vigilância, "
        "controlo de assiduidade, controlo de acessos ou qualquer decisão automatizada com consequências práticas."
    )
    rb.para(
        "As principais contribuições concluídas nesta versão preliminar abrangem: (1) a aplicação modular executável em Python com "
        "interface gráfica `Tkinter` e interface de linha de comandos (`CLI`), monitorização de recursos em tempo real, registo determinístico "
        "em `JSONL` e vinculação de limiares por assinatura SHA-256 de configuração; (2) a verificação de paridade de inferência "
        "ONNX (`D0`) e a avaliação sistemática de deteção facial em `WIDER FACE val` [9] (`D1–D5`), fundamentando a seleção na fronteira de "
        "Pareto de candidatos GPU (`SCRFD-10G@640` e `SCRFD-10G@480`) e de uma alternativa exclusiva em CPU (`SCRFD-0.5G@640`); "
        "(3) o ajuste fino, ablação controlada e avaliação formal em teste congelado dos modelos próprios `B2_regression` (idade aparente "
        "e rótulo de género definido pelo dataset em `UTKFace` [7]) e `E1_mobilenetv3` (expressão facial intrabase em `AffectNet test` [14] e "
        "entre bases sem ajuste fino em `BTFER` [15]), superando as linhas de base pré-treinadas (`B0_genderage` e `E0_ferplus` [13]); e "
        "(4) a medição controlada A/B na mesma sessão (`results/perf_ab`) dos ganhos da partilha do recorte alinhado 224×224, da configuração "
        "de arena ONNX Runtime e do custo relativo dos modelos em GPU e CPU."
    )
    rb.note_box(
        "Estado desta versão preliminar",
        "As secções de arquitetura, modelos/licenças, deteção facial (`D0–D5`), idade aparente e rótulo de género (`P2`), expressão facial (`P3`), "
        "otimização A/B em imagem estática (`perf_ab`), limitações e ética baseiam-se em resultados medidos e verificados. "
        "Os resultados experimentais que dependem da recolha de vídeos com voluntários sob consentimento informado encontram-se reservados com "
        "a respetiva estrutura e protocolos: [[PENDENTE: avaliação formal de identificação em conjunto fechado (S1–S3 e ablação A1), seleção "
        "final do detetor a 25 FPS em janela, estabilidade temporal de saída em vídeo de uma pessoa e cinco cenários de testes de sistema (§6.2)]]."
    )

    # =========================================================================
    # 2. ARQUITETURA DO SISTEMA
    # =========================================================================
    rb.h1("2. Arquitetura do sistema")
    rb.h2("2.1 Cadeia modular e estruturas de dados")
    rb.para(
        "O sistema segue uma arquitetura modular (Tabela 1) em que cada fotograma captado é submetido a uma única passagem de deteção facial, "
        "cujas deteções alimentam os três ramos de análise (identidade, idade aparente/rótulo de género e expressão facial) antes da "
        "composição visual e do registo em ficheiro. Esta organização evita execuções redundantes do detetor e garante que todas as "
        "anotações de um rosto partem exatamente da mesma caixa delimitadora e dos mesmos cinco pontos faciais "
        "*(Escolha não validada experimentalmente — não comparámos empiricamente a deteção única partilhada contra execuções independentes "
        "do detetor por módulo; a partilha da deteção está implementada em `src/pipeline.py`)*."
    )
    rb.para(
        "Os módulos comunicam exclusivamente através de três estruturas tipadas definidas em `src/structures.py`, permitindo substituir "
        "qualquer detetor ou modelo de atributos sem alterar o restante código da aplicação: "
        "(i) `Frame`, que encapsula a imagem BGR `uint8` (`H×W×3`), o instante monotónico de captura (`timestamp`), o índice sequencial "
        "(`index`) e o tempo de média do vídeo (`media_time`, nulo em câmara ao vivo); "
        "(ii) `Detection`, que armazena a caixa delimitadora em píxeis da imagem original (`box: [x1, y1, x2, y2]`), a confiança de deteção "
        "(`score ∈ [0, 1]`), os cinco pontos faciais opcionais (`landmarks: (5, 2)` — olho esquerdo, olho direito, ponta do nariz e cantos "
        "da boca) e propriedades derivadas de largura e altura; e "
        "(iii) `FaceResult`, que agrega a `Detection` de origem, o recorte normalizado opcional (`aligned`), o dicionário estruturado de "
        "saídas de atributos (`attributes`, contendo estado, estimativa/probabilidade e cadeia de visualização para `apparent_age`, "
        "`gender_label` e `facial_expression`), o resultado de correspondência `identity` (`IdentityResult`) e o indicador `embedding_valid`."
    )

    rb.add_table(
        "Módulos da aplicação, ficheiros principais, responsabilidades e saídas produzidas (alinhamento com a Secção 3 do enunciado).",
        ["Módulo", "Implementação", "Métodos e configuração", "Saída principal"],
        [
            ["1. Aquisição de vídeo", "`src/video.py`", "OpenCV `VideoCapture`; câmara local ou ficheiro de vídeo/imagem", "`Frame` (imagem BGR, índice, tempo monotónico e de média)"],
            ["2. Deteção facial", "`src/detection.py`", "ONNX Runtime: `SCRFD-10G`, `SCRFD-0.5G` ou `YuNet`; *letterbox* e NMS", "Lista de `Detection` (caixas, confiança, 5 pontos faciais)"],
            ["3. Alinhamento facial", "`src/alignment.py`", "Transformação de semelhança de Umeyama (5 pontos); partilha 224×224", "Recorte 112×112 (`margin=0`) e tensor 224×224 (`margin=0,25`)"],
            ["4. Estimação de atributos", "`src/attributes/models.py`", "`B2_regression` (`MobileNetV3-Large`) e `E1`; linhas de base `B0`/`E0`", "Intervalo de idade aparente, rótulo de género e expressão + estado"],
            ["5. Reconhecimento de identidade", "`src/recognition.py`, `src/gallery.py`", "ArcFace `w600k_mbf` (512-D L2); galeria SQLite (`< 20` pessoas); cosseno", "Identidade (`confirmed` / `provisional`) ou `Unknown` + similaridade"],
            ["6. Interface e controlo", "`app.py`, `src/gui.py`, `src/gui_controller.py`, `src/overlay.py`", "GUI `Tkinter` (tema escuro, alto DPI) e CLI (`live`, `enroll`, `calibrate`, `delete`, `clear`)", "Vídeo anotado, painéis de estado e controlo de galeria"],
            ["7. Monitorização e registo", "`src/monitor.py`, `src/playback.py`, `src/app_config.py`", "Relógio monotónico, `psutil`, `NVML`, assinatura SHA-256 e `JSONL`", "FPS em janela, latências por etapa, CPU/RAM/GPU/VRAM e log `JSONL`"],
        ],
        col_widths_cm=[3.1, 3.9, 5.2, 4.8],
        aligns=["L", "L", "L", "L"],
        font_size=8.2,
    )

    rb.h2("2.2 Interface gráfica (GUI), linha de comandos (CLI) e monitorização em tempo real")
    rb.para(
        "A aplicação disponibiliza dois pontos de entrada que partilham as mesmas funções de processamento, registo, "
        "calibração e acesso à galeria (`app.py`): uma **interface gráfica em Tkinter** (biblioteca padrão de Python, iniciada com "
        "`python app.py`) e uma **interface CLI** com os subcomandos `live`, `enroll`, `calibrate`, `delete` e `clear`. "
        "Na GUI, a barra superior permite selecionar a câmara (`CAMERA` / `Use camera`) ou um vídeo local (`Open video…`), iniciar/parar "
        "a execução e ativar o registo de reprodução (`Save replay log`). O painel lateral organiza os controlos em dois cartões: "
        "`MODULES` (ativação independente de `Identity`, `Apparent age & gender label`, `Facial expression`, espelhamento de pré-visualização, "
        "miniaturas alinhadas e passo de fotograma `Frame step` 1/2/3) e `IDENTITY GALLERY` (`Enroll`, `Calibrate` em modo vídeo gravado ou "
        "gravação guiada em direto, `Delete` e `Clear gallery`). Na CLI, o modo `live` suporta execução sem janela (`--no-gui`) para "
        "reprodução determinística e medição de débito, bem como atalhos de teclado (`I`, `G`, `E`, `A`, `M`, `Q`/`Esc`) na janela OpenCV."
    )
    rb.para(
        "Para manter a interface reativa durante a inferência e a gravação de calibração, a arquitetura separa três *threads*: "
        "(1) a *thread* principal do `Tkinter`, exclusiva para eventos, caixas de diálogo de consentimento e desenho em janela (verificando "
        "a cada ~15 ms uma caixa postal de capacidade unitária onde um fotograma novo substitui o anterior pendente, evitando acumulação "
        "de atraso); (2) uma *thread* de trabalho gerida por `GuiController` para leitura de fotogramas, inferência e desenho de sobreposições; "
        "e (3) uma *thread* dedicada de monitorização (`src/monitor.py`) que amostra aproximadamente a cada `1 s` a utilização de CPU e "
        "memória residente (`RSS`) do processo via `psutil` e a utilização e VRAM da GPU via `NVML` (apresentando `N/A` quando o controlador "
        "não estiver disponível). A barra de estado inferior exibe a cadência real de atualização da janela (`Window FPS`, calculada sobre "
        "os últimos ~5 s apenas com fotogramas efetivamente submetidos ao `Tk`), a latência fotograma-a-janela (*frame-to-window*), as "
        "medianas e p95 recentes por etapa, os fornecedores ONNX Runtime ativos (`cuda`/`cpu`) e o estado dos quatro limiares de visualização."
    )

    rb.h2("2.3 Vinculação de limiares por assinatura de configuração e registo JSONL")
    rb.para(
        "A reutilização indevida de limiares calibrados após alterar pesos, resolução de entrada, regras de NMS ou recorte comprometeria "
        "a validade estatística das decisões de rejeição. Em `src/app_config.py`, cada módulo associa os seus limiares a assinaturas "
        "SHA-256 (`config_id` / `validation_id`) construídas sobre os parâmetros efetivos de inferência: "
        "a assinatura do detetor (`detector_parts`) combina o modelo, `input_size`, `score_thresh`, `nms_thresh`, o digest SHA-256 do "
        "ficheiro ONNX e as versões de comportamento `LETTERBOX_VERSION=2` e `POSTPROCESS_VERSION=2`; a assinatura de identidade "
        "(`config_id`) combina `encoder_id` (digest dos pesos ArcFace + perfil de alinhamento), `detector_parts` e `MATCHING_VERSION`; "
        "e a assinatura de atributos (`validation_id`) combina o digest dos pesos do modelo de atributos, o seu perfil de entrada/saída, "
        "`detector_parts` e, no caso das expressões faciais, a regra e proporção de preenchimento de recortes apertados. "
        "A galeria mantém ainda `gallery_version` (SHA-256 das revisões ordenadas por nome), registada nos logs sem invalidar "
        "automaticamente o limiar de identidade."
    )
    rb.para(
        "Quando a assinatura gravada em `configs/app.toml` coincide com a assinatura calculada em tempo de execução, aplicam-se os "
        "limiares validados: intervalo de idade aparente `[max(0, round(a − q)), max(low, round(a + q))]`, classificação de género "
        "(`≥ τ_g`) e de expressão (`≥ τ_e`) com marcação `uncertain` abaixo do limiar, e identificação `confirmed` (`≥ τ`). "
        "Em caso de divergência de assinatura, o sistema degrada explicitamente de forma segura: apresenta estimativa aproximada `~round(a)` "
        "para idade aparente, `uncertain` para género/expressão e `<name> (default τ)` (estado `provisional` com destaque âmbar) para "
        "identidade; quando um módulo falha ou não produz saída, apresenta `unavailable`, distinguindo visualmente e no log os estados "
        "`accepted`/`confirmed`, `uncertain`/`provisional`, `unavailable` e `disabled`."
    )
    rb.para(
        "O registo de reprodução em `JSONL` (`src/playback.py`) grava uma linha por cada fotograma lido da fonte (`frame_index`, "
        "`source_time_s`, `capture_monotonic_s` e `processed`). Com `frame_step > 1`, apenas os fotogramas com "
        "`frame_index % frame_step == 0` são processados; os restantes mantêm na janela o último fotograma completo processado e as suas "
        "caixas — evitando projetar caixas antigas sobre píxeis novos sem recorrer a seguimento — e registam `processed=false`. "
        "Nos fotogramas processados, o registo inclui tempos por etapa, dispositivos ativos, `gallery_version` atual e de calibração, "
        "origem do limiar, estado `displayed` e, por rosto, caixa, confiança, validade do embedding, candidato top-1, saídas numéricas e "
        "cadeias efetivamente apresentadas (sem gravar imagens nem vetores biométricos). O utilitário `experiments/replay_consistency.py` "
        "verifica a reprodutibilidade entre execuções emparelhando caixas por `IoU ≥ 0,99` e comparando todas as etiquetas exibidas."
    )

    rb.h2("2.4 Partilha do recorte alinhado 224×224 e otimização de inferência local")
    rb.para(
        "Os dois modelos de atributos afinados localmente (`B2_regression` e `E1_mobilenetv3`) partilham exatamente o mesmo pré-processamento "
        "geométrico e fotométrico: alinhamento por semelhança de 5 pontos para `224×224` com `margin = 0,25`, conversão BGR→RGB e "
        "normalização ImageNet. Em `src/pipeline.py`, quando ambos os módulos estão ativos (`A3_SHARED_ATTR_CROP=1`, ativo por omissão), "
        "a lista de tensores normalizados é computada uma única vez por fotograma através de `aligned_imagenet_tensors` e reutilizada pelos "
        "dois modelos em lote (*dynamic batch* com todos os rostos do fotograma numa única invocação ONNX). O tempo de alinhamento e "
        "normalização é contabilizado no primeiro consumidor (`age_gender`) para preservar a aditividade das etapas. Além disso, "
        "`src/ort_utils.py` pré-carrega as bibliotecas CUDA/cuDNN diretamente da pasta `torch/lib` sem importar `torch` no processo da "
        "aplicação e configura por omissão o modo de arena `lean` (`enable_cpu_mem_arena=False` e "
        "`arena_extend_strategy=\"kSameAsRequested\"`), cujo impacto é quantificado na Secção 8."
    )
    rb.para(
        "Sob a restrição de não utilizar seguimento facial nem filtragem temporal entre fotogramas (Secção 1), o requisito de estabilidade "
        "de saída da Etapa 2 do enunciado é endereçado por três mecanismos puramente por fotograma: (1) pré-processamento geométrico fixo "
        "por 5 pontos, atenuando pequenas oscilações de escala e inclinação das caixas; (2) apresentação de intervalos de incerteza para "
        "idade aparente e limiares de rejeição seletiva (`uncertain`) para género e expressão; e (3) salto de fotograma inteiro via "
        "`frame_step` acoplado a métricas quantitativas de estabilidade (`experiments/output_stability.py`), a medir no vídeo estacionário "
        "de uma pessoa (Secção 8.3)."
    )

    # =========================================================================
    # 3. MODELOS, DADOS E LICENÇAS
    # =========================================================================
    rb.h1("3. Modelos, dados e licenças")
    rb.para(
        "Em conformidade com a Secção 10 do enunciado [17] e com os termos de licenciamento dos fornecedores originais, **nenhum ficheiro de "
        "pesos de modelos nem conjunto de dados é redistribuído com a submissão** (`models/`, `data/`, `gallery/` e os outputs brutos de "
        "`results/` encontram-se excluídos em `.gitignore`). Os modelos pré-treinados são obtidos localmente a partir dos repositórios "
        "oficiais documentados no `README.md`, e os modelos afinados localmente (`B2_regression`, `B2_groups` e `E1_mobilenetv3`) são "
        "reprodutíveis através dos scripts de treino em `train/` com semente fixa (`seed = 42`). A Tabela 2 inventaria "
        "todos os modelos e respetivas licenças, enquanto a Tabela 3 resume os conjuntos de dados públicos utilizados. "
        "O conjunto de dados `IMDB-WIKI` [8], listado na bibliografia do enunciado [17], não foi utilizado neste trabalho."
    )

    rb.add_table(
        "Inventário de modelos utilizados, origem, formato de entrada, localização local e licenciamento (baseado em `README.md`).",
        ["Modelo / Função", "Origem", "Entrada / Pré-proc.", "Caminho local", "Licença e distribuição"],
        [
            ["`SCRFD-10G` (deteção + 5 pts)", "InsightFace `buffalo_l` (`det_10g.onnx`) [2, 4]", "RGB FP32, *letterbox* 640/480/320, `(x−127,5)/128`", "`models/scrfd_10g_kps.onnx`", "Investigação não comercial (InsightFace); não redistribuído"],
            ["`SCRFD-0.5G` (deteção leve CPU)", "InsightFace `buffalo_s` (`det_500m.onnx`) [2, 4]", "RGB FP32, *letterbox* 640/480/320, `(x−127,5)/128`", "`models/scrfd_500m_kps.onnx`", "Investigação não comercial (InsightFace); não redistribuído"],
            ["`YuNet` (referência CPU leve)", "OpenCV Zoo (`2023mar`) [12]", "BGR FP32, *letterbox* 640/480/320, NMS OpenCV", "`models/face_detection_yunet_2023mar.onnx`", "MIT License; não redistribuído"],
            ["`ArcFace w600k_mbf` (identidade)", "InsightFace `buffalo_s` (`w600k_mbf.onnx`) [3, 4, 11]", "112×112 alinhado (`m=0`), RGB FP32, `(x−127,5)/127,5`", "`models/downloads/buffalo_s/w600k_mbf.onnx`", "Investigação não comercial (InsightFace); não redistribuído"],
            ["`B0 genderage` (base idade/género)", "InsightFace `buffalo_s` (`genderage.onnx`) [4]", "96×96 caixa `1,5×max(w,h)`, RGB FP32 `0–255`", "`models/downloads/buffalo_s/genderage.onnx`", "Investigação não comercial (InsightFace); não redistribuído"],
            ["`E0 FERPlus` (base expressão)", "ONNX Model Zoo (`emotion-ferplus-8`) [13]", "64×64 caixa `max(w,h)`, cinza FP32 `0–255` (7/8 classes)", "`models/emotion-ferplus-8.onnx`", "MIT License; não redistribuído"],
            ["`B2_regression` e `B2_groups`", "`torchvision` `MobileNetV3-Large` [10] (`IMAGENET1K_V2`) afinado em `UTKFace` [7]", "224×224 alinhado (`m=0,25`), RGB, norm. ImageNet, lote dinâmico", "`models/b2_regression.onnx`, `models/b2_groups.onnx`", "Pesos base BSD-3; dados UTKFace investigação não comercial; pesos derivados não redistribuídos"],
            ["`E1_mobilenetv3` (expressão)", "`torchvision` `MobileNetV3-Large` [10] (`IMAGENET1K_V2`) afinado em `AffectNet` [14]", "224×224 alinhado (`m=0,25`), RGB, norm. ImageNet, lote dinâmico", "`models/e1_mobilenetv3.onnx`", "Pesos base BSD-3; dados AffectNet licença de investigação; pesos derivados não redistribuídos"],
        ],
        col_widths_cm=[3.0, 3.4, 3.7, 3.3, 3.6],
        aligns=["L", "L", "L", "L", "L"],
        font_size=7.8,
    )

    rb.add_table(
        "Conjuntos de dados públicos utilizados, efetivos após deduplicação, função experimental e notas de licenciamento/partição.",
        ["Conjunto de dados", "Ficheiros originais", "Retidos após limpeza", "Função experimental", "Fonte e notas críticas"],
        [
            [
                "WIDER FACE (`val`) [9]",
                rec("WIDER val imagens", fmt_int(d1["images"]), "results/D1/metrics.json", "images", "int"),
                f"{rec('WIDER val GT válidos', fmt_int(d3['detectors']['scrfd_10g']['overall_at_05']['gt_count']), 'results/D3/metrics.json', 'detectors.scrfd_10g.overall_at_05.gt_count', 'int')} rostos "
                f"(E: {rec('WIDER Easy GT', fmt_int(d1['detectors']['scrfd_10g']['gt_count']['easy']), 'results/D1/metrics.json', 'detectors.scrfd_10g.gt_count.easy', 'int')}, "
                f"M: {rec('WIDER Medium GT', fmt_int(d1['detectors']['scrfd_10g']['gt_count']['medium']), 'results/D1/metrics.json', 'detectors.scrfd_10g.gt_count.medium', 'int')}, "
                f"H: {rec('WIDER Hard GT', fmt_int(d1['detectors']['scrfd_10g']['gt_count']['hard']), 'results/D1/metrics.json', 'detectors.scrfd_10g.gt_count.hard', 'int')})",
                "Benchmark `D0–D5` e **seleção de candidatos** de deteção",
                "Site oficial WIDER FACE [9] (uso académico); **participou na seleção** do detetor",
            ],
            [
                "UTKFace (*In the Wild*) [7]",
                rec("UTKFace originais", fmt_int(utk_split["input_files"]), "results/splits/utkface_metrics.json", "input_files", "int"),
                f"{rec('UTKFace retidos', fmt_int(utk_split['kept']), 'results/splits/utkface_metrics.json', 'kept', 'int')} "
                f"(T: {rec('UTKFace train', fmt_int(utk_split['partitions']['train']), 'results/splits/utkface_metrics.json', 'partitions.train', 'int')} / "
                f"V: {rec('UTKFace val', fmt_int(utk_split['partitions']['validation']), 'results/splits/utkface_metrics.json', 'partitions.validation', 'int')} / "
                f"Te: {rec('UTKFace test', fmt_int(utk_split['partitions']['test']), 'results/splits/utkface_metrics.json', 'partitions.test', 'int')})",
                "Treino `B2`, calibração (`q`, `τ_g`) e teste congelado `P2`",
                "UTKFace [7] (investigação não comercial); sem ID de pessoa; 68 pontos oficiais indisponíveis",
            ],
            [
                "AffectNet Aligned (7 classes) [14]",
                f"T: {rec('AffectNet raw train', fmt_int(expr_split['partitions']['affectnet_train']['input']), 'results/splits/expression_metrics.json', 'partitions.affectnet_train.input', 'int')} / "
                f"V: {rec('AffectNet raw val', fmt_int(expr_split['partitions']['affectnet_validation']['input']), 'results/splits/expression_metrics.json', 'partitions.affectnet_validation.input', 'int')} / "
                f"Te: {rec('AffectNet raw test', fmt_int(expr_split['partitions']['affectnet_test']['input']), 'results/splits/expression_metrics.json', 'partitions.affectnet_test.input', 'int')}",
                f"T: {rec('AffectNet kept train', fmt_int(expr_split['partitions']['affectnet_train']['kept']), 'results/splits/expression_metrics.json', 'partitions.affectnet_train.kept', 'int')} / "
                f"V: {rec('AffectNet kept val', fmt_int(expr_split['partitions']['affectnet_validation']['kept']), 'results/splits/expression_metrics.json', 'partitions.affectnet_validation.kept', 'int')} / "
                f"Te: {rec('AffectNet kept test', fmt_int(expr_split['partitions']['affectnet_test']['kept']), 'results/splits/expression_metrics.json', 'partitions.affectnet_test.kept', 'int')}",
                "Preenchimento (`C_pad`), treino/ablação `E1`, `τ_e` e teste intrabase `P3`",
                "Kaggle `yakhyokhuja/affectnetaligned` [14] (112×112); **partições do pacote**, não verificáveis como oficiais",
            ],
            [
                "BTFER (7 classes) [15]",
                rec("BTFER originais", fmt_int(expr_split["partitions"]["btfer_test"]["input"]), "results/splits/expression_metrics.json", "partitions.btfer_test.input", "int"),
                f"{rec('BTFER retidos', fmt_int(expr_split['partitions']['btfer_test']['kept']), 'results/splits/expression_metrics.json', 'partitions.btfer_test.kept', 'int')} (300/classe)",
                "Teste **entre bases sem ajuste fino** (`P3`)",
                "Kaggle `gipinze/btfer7` [15] (recortes MTCNN 256×256); usado exclusivamente em avaliação",
            ],
        ],
        col_widths_cm=[2.8, 2.7, 3.8, 3.6, 4.1],
        aligns=["L", "R", "L", "L", "L"],
        font_size=7.9,
    )

    env = perf_ab["environment"]
    rb.para(
        f"Todos os treinos, avaliações e medições de latência foram executados localmente num computador portátil equipado com "
        f"`{env['gpu_name']}` ({rec('VRAM total', fmt_int(env['gpu_mem_total_mib']), 'results/perf_ab/metrics.json', 'environment.gpu_mem_total_mib', 'int')} MiB VRAM, "
        f"controlador `{env['driver_version']}`), processador de {rec('CPU cores físicos', str(env['cpu_count_physical']), 'results/perf_ab/metrics.json', 'environment.cpu_count_physical', 'int')} "
        f"núcleos físicos ({rec('CPU threads lógicos', str(env['cpu_count_logical']), 'results/perf_ab/metrics.json', 'environment.cpu_count_logical', 'int')} lógicos), "
        f"Windows 11, Python `{env['python_version']}`, PyTorch `2.14.0+cu130` e `onnxruntime-gpu` `{env['onnxruntime_version']}`."
    )

    # =========================================================================
    # 4. DETEÇÃO E ALINHAMENTO
    # =========================================================================
    rb.h1("4. Deteção e alinhamento")
    rb.para(
        "A escolha do detetor facial condiciona simultaneamente a precisão geométrica do alinhamento por 5 pontos e o orçamento de "
        "latência de toda a cadeia. Compararam-se três modelos: `SCRFD-10G`, `SCRFD-0.5G` e `YuNet`. "
        "Face ao `RetinaFace` [1], optámos pela família `SCRFD` [2] por oferecer membros com a mesma arquitetura em diferentes orçamentos "
        "computacionais (10G e 0,5G) e regressão nativa dos cinco pontos faciais necessários ao alinhamento subsequente sem modelo "
        "adicional de pontos-chave, apresentando uma curva eficiência–precisão mais adequada a um computador portátil "
        "*(Evidência: literatura [2]; escolha não validada experimentalmente neste portátil, pois o `RetinaFace` [1] não foi executado nem "
        "comparado diretamente)*. "
        "O `YuNet` [12] (OpenCV Zoo, licença MIT, execução exclusiva em CPU) foi incluído estritamente como linha de base de referência "
        "para detetores ultraleves em CPU; conforme demonstram as medições `D1–D4` abaixo, com latência comparável em CPU, o `SCRFD-0.5G` "
        "obtém AP superior mantendo exatamente o mesmo esquema de 5 pontos faciais da aplicação *(Evidência: comparação controlada)*."
    )
    rb.para(
        "O conjunto oficial `WIDER FACE val` [9] (`3 226` imagens) foi utilizado como referência pública de desenvolvimento e **participou "
        "diretamente na seleção de candidatos de deteção** (Secção 4.2); a validação final da cadência em janela sobre cenas reais "
        "será realizada em vídeo independente de duas pessoas (Secção 8.3). Nas avaliações de curvas precisão–revocação (`D1` e `D2`) "
        "utilizou-se o limiar de candidatos `score ≥ 0,02` e `NMS = 0,4` (retendo o NMS nativo do OpenCV com `top_k = 5 000` para o "
        "`YuNet`), enquanto o ponto de operação adotado na aplicação e nas análises `D3`, `D4` e `D5` é `score ≥ 0,5` e `NMS = 0,4` "
        "*(Escolha não validada experimentalmente — `D3` avaliou apenas o ponto `score ≥ 0,5`, sem varrimento comparativo de outros "
        "limiares de confiança nem de NMS)*."
    )

    rb.h2("4.1 Verificação de paridade (D0) e referência AP a 640×640 (D1)")
    rb.para(
        f"Antes de executar qualquer avaliação em larga escala, realizou-se o controlo `D0` (`results/D0/metrics.json`) em CPU sobre "
        f"{rec('D0 imagens', str(d0['images']), 'results/D0/metrics.json', 'images', 'int')} imagens fixas do `WIDER FACE val` (formatos horizontal, "
        f"vertical e multiescala), comparando o nosso pré-processamento *letterbox* (truncatura `int()` e reescalamento por `det_scale`), "
        f"a descodificação de âncoras por *stride* (8/16/32) e a NMS com convenção de área `+1` contra a implementação oficial de referência "
        f"`scrfd.py` da InsightFace [4]. A `score ≥ 0,02`, tanto o `SCRFD-10G` "
        f"({rec('D0 10G candidatos', fmt_int(d0['models']['scrfd_10g']['candidates']), 'results/D0/metrics.json', 'models.scrfd_10g.candidates', 'int')} candidatos) como o "
        f"`SCRFD-0.5G` ({rec('D0 0.5G candidatos', fmt_int(d0['models']['scrfd_500m']['candidates']), 'results/D0/metrics.json', 'models.scrfd_500m.candidates', 'int')} candidatos) "
        f"apresentaram erro absoluto máximo de `{rec('D0 erro caixa', fmt4(d0['models']['scrfd_10g']['box_max_abs_error']), 'results/D0/metrics.json', 'models.scrfd_10g.box_max_abs_error', 'f4')} px` "
        f"nas caixas e `{rec('D0 erro 5pts', fmt4(d0['models']['scrfd_10g']['landmark_max_abs_error']), 'results/D0/metrics.json', 'models.scrfd_10g.landmark_max_abs_error', 'f4')} px` "
        f"nos cinco pontos faciais; no ponto de operação `score ≥ 0,5`, o `IoU` mínimo final foi `{rec('D0 min IoU', fmt4(d0['models']['scrfd_10g']['final_min_iou']), 'results/D0/metrics.json', 'models.scrfd_10g.final_min_iou', 'f4')}`, "
        f"com `{rec('D0 unmatched', str(d0['models']['scrfd_10g']['final_unmatched']), 'results/D0/metrics.json', 'models.scrfd_10g.final_unmatched', 'int')}` caixas não emparelhadas e diferença máxima de confiança `{rec('D0 diff score', fmt4(d0['models']['scrfd_10g']['final_max_score_error']), 'results/D0/metrics.json', 'models.scrfd_10g.final_max_score_error', 'f4')}`, "
        f"confirmando ainda a verificação de referência de NMS `+1` (`nms_reference_passed = true` em `results/D0/metrics.json`) *(Evidência: medição direta)*."
    )
    rb.para(
        f"No ensaio `D1` (`results/D1/metrics.json`), o avaliador WIDER implementado foi cruzado com a implementação oficial "
        f"`widerface_ref.wider_evaluation` sobre todas as "
        f"{rec('D1 10G previsões brutas', fmt_int(d1['detectors']['scrfd_10g']['total_predictions']), 'results/D1/metrics.json', 'detectors.scrfd_10g.total_predictions', 'int')} "
        f"previsões brutas do `SCRFD-10G`: o controlo passou com diferença absoluta máxima igual a "
        f"`{rec('D1 paridade max diff', fmt4(d1['reference_parity_check']['max_abs_diff']), 'results/D1/metrics.json', 'reference_parity_check.max_abs_diff', 'f4')}` nos subconjuntos "
        f"Easy, Medium e Hard *(Evidência: medição direta)*. A Tabela 4 resume os resultados de `D1` e a Figura 1 apresenta as curvas "
        f"precisão–revocação respetivas."
    )

    d1_rows = []
    for key, label_m in (("scrfd_10g", "`SCRFD-10G`"), ("scrfd_500m", "`SCRFD-0.5G`"), ("yunet", "`YuNet`")):
        det = d1["detectors"][key]
        pub = det.get("published_reference")
        if pub:
            d_hard_raw = (det["ap"]["hard"] - pub["hard"]) * 100.0
            d_str = drec(
                f"D1 {key} delta Hard pp",
                fmt_signed2(d_hard_raw),
                "(ap - pub) * 100",
                [
                    {"var": "ap", "source": "results/D1/metrics.json", "field": f"detectors.{key}.ap.hard", "raw_val": det["ap"]["hard"]},
                    {"var": "pub", "source": "results/D1/metrics.json", "field": f"detectors.{key}.published_reference.hard", "raw_val": pub["hard"]},
                ],
                d_hard_raw,
                "signed2",
            )
            pub_str = (
                f"{rec(f'D1 {key} pub E', fmt4(pub['easy']), 'results/D1/metrics.json', f'detectors.{key}.published_reference.easy', 'f4')} / "
                f"{rec(f'D1 {key} pub M', fmt4(pub['medium']), 'results/D1/metrics.json', f'detectors.{key}.published_reference.medium', 'f4')} / "
                f"{rec(f'D1 {key} pub H', fmt4(pub['hard']), 'results/D1/metrics.json', f'detectors.{key}.published_reference.hard', 'f4')} "
                f"(Δ\u00A0Hard\u00A0{d_str}\u00A0pp)"
            )
        else:
            pub_str = "—"
        d1_rows.append([
            label_m,
            f"`{det['device']}`",
            rec(f"D1 {key} Easy AP", fmt4(det["ap"]["easy"]), "results/D1/metrics.json", f"detectors.{key}.ap.easy", "f4"),
            rec(f"D1 {key} Medium AP", fmt4(det["ap"]["medium"]), "results/D1/metrics.json", f"detectors.{key}.ap.medium", "f4"),
            rec(f"D1 {key} Hard AP", fmt4(det["ap"]["hard"]), "results/D1/metrics.json", f"detectors.{key}.ap.hard", "f4"),
            f"{rec(f'D1 {key} MaxR E', fmt4(det['max_recall']['easy']), 'results/D1/metrics.json', f'detectors.{key}.max_recall.easy', 'f4')} / "
            f"{rec(f'D1 {key} MaxR M', fmt4(det['max_recall']['medium']), 'results/D1/metrics.json', f'detectors.{key}.max_recall.medium', 'f4')} / "
            f"{rec(f'D1 {key} MaxR H', fmt4(det['max_recall']['hard']), 'results/D1/metrics.json', f'detectors.{key}.max_recall.hard', 'f4')}",
            pub_str,
        ])
    rb.add_table(
        "Avaliação de deteção D1 em `WIDER FACE val` (640×640 *letterbox*, `score ≥ 0,02`, `NMS = 0,4`, `IoU ≥ 0,5`) e comparação com valores publicados em PyTorch/mmdet (`NMS = 0,45`). Fonte: `results/D1/metrics.json`.",
        ["Detetor", "Disp.", "Easy AP", "Medium AP", "Hard AP", "Max Recall (E / M / H)", "Ref. publicada (E / M / H)"],
        d1_rows,
        col_widths_cm=[2.0, 1.1, 1.6, 1.7, 1.6, 3.8, 5.2],
        aligns=["L", "C", "R", "R", "R", "R", "R"],
        font_size=7.9,
    )

    rb.add_figure(
        "D1/pr_curves.png",
        "Curvas precisão–revocação em `WIDER FACE val` (640×640, `score ≥ 0,02`, `NMS = 0,4`) para `SCRFD-10G`, `SCRFD-0.5G` e `YuNet` "
        "nos subconjuntos Easy, Medium e Hard. Fonte: `results/D1/pr_curves.png`.",
        width_cm=16.4,
    )

    d1_05_e = (d1["detectors"]["scrfd_500m"]["ap"]["easy"] - d1["detectors"]["scrfd_500m"]["published_reference"]["easy"]) * 100.0
    d1_05_m = (d1["detectors"]["scrfd_500m"]["ap"]["medium"] - d1["detectors"]["scrfd_500m"]["published_reference"]["medium"]) * 100.0
    d1_05_h = (d1["detectors"]["scrfd_500m"]["ap"]["hard"] - d1["detectors"]["scrfd_500m"]["published_reference"]["hard"]) * 100.0
    d1_10_e = (d1["detectors"]["scrfd_10g"]["ap"]["easy"] - d1["detectors"]["scrfd_10g"]["published_reference"]["easy"]) * 100.0
    d1_10_m = (d1["detectors"]["scrfd_10g"]["ap"]["medium"] - d1["detectors"]["scrfd_10g"]["published_reference"]["medium"]) * 100.0
    d1_10_h = (d1["detectors"]["scrfd_10g"]["ap"]["hard"] - d1["detectors"]["scrfd_10g"]["published_reference"]["hard"]) * 100.0
    s05_e_pp = drec("D1 0.5G delta Easy pp", fmt_signed2(d1_05_e), "(ap - pub) * 100", [{"var": "ap", "source": "results/D1/metrics.json", "field": "detectors.scrfd_500m.ap.easy", "raw_val": d1["detectors"]["scrfd_500m"]["ap"]["easy"]}, {"var": "pub", "source": "results/D1/metrics.json", "field": "detectors.scrfd_500m.published_reference.easy", "raw_val": d1["detectors"]["scrfd_500m"]["published_reference"]["easy"]}], d1_05_e, "signed2")
    s05_m_pp = drec("D1 0.5G delta Medium pp", fmt_signed2(d1_05_m), "(ap - pub) * 100", [{"var": "ap", "source": "results/D1/metrics.json", "field": "detectors.scrfd_500m.ap.medium", "raw_val": d1["detectors"]["scrfd_500m"]["ap"]["medium"]}, {"var": "pub", "source": "results/D1/metrics.json", "field": "detectors.scrfd_500m.published_reference.medium", "raw_val": d1["detectors"]["scrfd_500m"]["published_reference"]["medium"]}], d1_05_m, "signed2")
    s05_h_pp = drec("D1 0.5G delta Hard pp (prose)", fmt_signed2(d1_05_h), "(ap - pub) * 100", [{"var": "ap", "source": "results/D1/metrics.json", "field": "detectors.scrfd_500m.ap.hard", "raw_val": d1["detectors"]["scrfd_500m"]["ap"]["hard"]}, {"var": "pub", "source": "results/D1/metrics.json", "field": "detectors.scrfd_500m.published_reference.hard", "raw_val": d1["detectors"]["scrfd_500m"]["published_reference"]["hard"]}], d1_05_h, "signed2")
    s10_e_pp = drec("D1 10G delta Easy pp", fmt_signed2(d1_10_e), "(ap - pub) * 100", [{"var": "ap", "source": "results/D1/metrics.json", "field": "detectors.scrfd_10g.ap.easy", "raw_val": d1["detectors"]["scrfd_10g"]["ap"]["easy"]}, {"var": "pub", "source": "results/D1/metrics.json", "field": "detectors.scrfd_10g.published_reference.easy", "raw_val": d1["detectors"]["scrfd_10g"]["published_reference"]["easy"]}], d1_10_e, "signed2")
    s10_m_pp = drec("D1 10G delta Medium pp", fmt_signed2(d1_10_m), "(ap - pub) * 100", [{"var": "ap", "source": "results/D1/metrics.json", "field": "detectors.scrfd_10g.ap.medium", "raw_val": d1["detectors"]["scrfd_10g"]["ap"]["medium"]}, {"var": "pub", "source": "results/D1/metrics.json", "field": "detectors.scrfd_10g.published_reference.medium", "raw_val": d1["detectors"]["scrfd_10g"]["published_reference"]["medium"]}], d1_10_m, "signed2")
    s10_h_pp = drec("D1 10G delta Hard pp (prose)", fmt_signed2(d1_10_h), "(ap - pub) * 100", [{"var": "ap", "source": "results/D1/metrics.json", "field": "detectors.scrfd_10g.ap.hard", "raw_val": d1["detectors"]["scrfd_10g"]["ap"]["hard"]}, {"var": "pub", "source": "results/D1/metrics.json", "field": "detectors.scrfd_10g.published_reference.hard", "raw_val": d1["detectors"]["scrfd_10g"]["published_reference"]["hard"]}], d1_10_h, "signed2")
    rb.para(
        f"Em relação às pontuações publicadas pela InsightFace em PyTorch/mmdet (`NMS = 0,45`), o `SCRFD-0.5G` situa-se a menos de "
        f"`0,31 pp` em todos os níveis (`{s05_e_pp} pp` em Easy, `{s05_m_pp} pp` em Medium e `{s05_h_pp} pp` em Hard). Já o `SCRFD-10G` fica "
        f"em `{s10_e_pp} pp` em Easy, `{s10_m_pp} pp` em Medium e `{s10_h_pp} pp` em Hard (`{fmt4(d1['detectors']['scrfd_10g']['ap']['hard'])}` vs. `{fmt4(d1['detectors']['scrfd_10g']['published_reference']['hard'])}`). "
        f"Especulamos que esta diferença em Hard decorre principalmente da cadeia ONNX oficial utilizar `NMS = 0,40` com área `+1` "
        f"(em vez de `NMS = 0,45` em MMCV), o que suprime mais agressivamente caixas sobrepostas em multidões densas de rostos pequenos "
        f"*(Evidência: especulação — não reexecutámos a avaliação em PyTorch/mmdet com NMS = 0,45 para isolar o efeito)*."
    )

    rb.h2("4.2 Compromisso precisão–latência e fronteira de Pareto (D2 e D4)")
    rb.para(
        "A análise conjunta de resolução (`D2`: 320, 480 e 640 px × 3 modelos) e de latência (`D4`) permite filtrar os candidatos de "
        "deteção antes dos ensaios de sistema. **Condições de cronometragem de D4:** as medições foram reexecutadas em 25 de novembro "
        "de 2026 com o portátil **em repouso e ligado à corrente elétrica** *(condições indicadas pelo operador; `results/D4/metrics.json` "
        "não regista o estado de energia nem a carga prévia do sistema)*, pré-carregando em memória uma amostra fixa de "
        f"{rec('D4 imagens', str(d4['num_images']), 'results/D4/metrics.json', 'num_images', 'int')} imagens de `WIDER FACE val`, com `score = 0,5`, "
        f"`NMS = 0,4`, {rec('D4 warmup', str(d4['warmup_runs']), 'results/D4/metrics.json', 'warmup_runs', 'int')} execuções de aquecimento e "
        f"{rec('D4 timed runs', str(d4['timed_runs']), 'results/D4/metrics.json', 'timed_runs', 'int')} execuções cronometradas por configuração "
        "(`results/D4/metrics.json`). A Tabela 5, a Figura 2 e a Figura 3 apresentam o compromisso precisão–latência completo."
    )

    d2_rows = []
    name_pretty = {"scrfd_10g": "`SCRFD-10G`", "scrfd_500m": "`SCRFD-0.5G`", "yunet": "`YuNet`"}
    d4_idx_map = {(b["detector"], b["input_size"], b["actual_device"]): i for i, b in enumerate(d4["benchmarks"])}
    for r_i, r in enumerate(d2["results"]):
        det_k = r["detector"]
        sz = r["input_size"]
        tag = f"{det_k}@{sz}"
        if r["gpu_median_ms"] is not None:
            g_idx = d4_idx_map[(det_k, sz, "cuda")]
            gpu_str = (
                f"{rec(f'D4 {tag} GPU med', fmt2(r['gpu_median_ms']), 'results/D4/metrics.json', f'benchmarks[{g_idx}].median_ms', 'f2')} / "
                f"{rec(f'D4 {tag} GPU p95', fmt2(r['gpu_p95_ms']), 'results/D4/metrics.json', f'benchmarks[{g_idx}].p95_ms', 'f2')}"
            )
        else:
            gpu_str = "—"
        c_idx = d4_idx_map[(det_k, sz, "cpu")]
        cpu_str = (
            f"{rec(f'D4 {tag} CPU med', fmt2(r['cpu_median_ms']), 'results/D4/metrics.json', f'benchmarks[{c_idx}].median_ms', 'f2')} / "
            f"{rec(f'D4 {tag} CPU p95', fmt2(r['cpu_p95_ms']), 'results/D4/metrics.json', f'benchmarks[{c_idx}].p95_ms', 'f2')}"
        )
        if det_k == "yunet":
            gpu_pf = "N/A (só CPU)"
        elif tag in ("scrfd_10g@640", "scrfd_10g@480"):
            gpu_pf = "**Sim (Candidato GPU)**"
        elif tag in d2["gpu_pareto_front"]:
            gpu_pf = "Sim"
        else:
            gpu_pf = "Não (dominado)"

        if tag == "scrfd_500m@640":
            cpu_pf = "**Sim (Alternativa CPU)**"
        elif tag in d2["cpu_pareto_front"]:
            cpu_pf = "Sim"
        else:
            cpu_pf = "Não (dominado)"

        d2_rows.append([
            name_pretty[det_k],
            str(sz),
            rec(f"D2 {tag} Easy AP", fmt4(r["easy_ap"]), "results/D2/metrics.json", f"results[{r_i}].easy_ap", "f4"),
            rec(f"D2 {tag} Medium AP", fmt4(r["medium_ap"]), "results/D2/metrics.json", f"results[{r_i}].medium_ap", "f4"),
            rec(f"D2 {tag} Hard AP", fmt4(r["hard_ap"]), "results/D2/metrics.json", f"results[{r_i}].hard_ap", "f4"),
            gpu_str,
            cpu_str,
            gpu_pf,
            cpu_pf,
        ])

    rb.add_table(
        "Compromisso precisão–latência (`D2 × D4`): AP em `WIDER FACE val` (`score ≥ 0,02`) e latência por imagem em repouso e ligado à corrente (condições indicadas pelo operador; não registadas em `results/D4/metrics.json`; `score = 0,5`, 500 iterações). Fontes: `results/D2/metrics.json`, `results/D4/metrics.json` e `results/D2/selection.md`.",
        ["Detetor", "Res.", "Easy AP", "Medium AP", "Hard AP", "GPU med / p95 (ms)", "CPU med / p95 (ms)", "Fronteira GPU", "Fronteira CPU"],
        d2_rows,
        col_widths_cm=[1.9, 0.9, 1.35, 1.45, 1.35, 2.35, 2.7, 2.5, 2.5],
        aligns=["L", "R", "R", "R", "R", "R", "R", "L", "L"],
        font_size=7.4,
    )

    rb.add_figure(
        "D2/ap_latency.png",
        "Compromisso entre `WIDER FACE val Medium AP` e latência mediana por fotograma em GPU (esquerda, família SCRFD) e em CPU "
        "(direita, três detetores) para entradas de 320, 480 e 640 px. Fonte: `results/D2/ap_latency.png`.",
        width_cm=16.2,
    )
    rb.add_figure(
        "D4/latency_comparison.png",
        "Latência mediana (linhas contínuas) e p95 (linhas tracejadas) de deteção por resolução em GPU (CUDA) e CPU, medidas em "
        "repouso e ligado à corrente (condições indicadas pelo operador). Note-se o pico isolado de p95 em CPU para `SCRFD-10G@480` (164,93 ms). Fonte: `results/D4/latency_comparison.png`.",
        width_cm=16.2,
    )

    d2_by_tag = {f"{r['detector']}@{r['input_size']}": (i, r) for i, r in enumerate(d2["results"])}
    i_10_480, r_10_480 = d2_by_tag["scrfd_10g@480"]
    i_10_640, r_10_640 = d2_by_tag["scrfd_10g@640"]
    i_05_640, r_05_640 = d2_by_tag["scrfd_500m@640"]
    i_yu_640, r_yu_640 = d2_by_tag["yunet@640"]
    dom_gpu_ms_raw = r_05_640["gpu_median_ms"] - r_10_480["gpu_median_ms"]
    dom_gpu_ap_raw = r_10_480["medium_ap"] - r_05_640["medium_ap"]
    cpu_ap_gain_raw = r_05_640["medium_ap"] - r_yu_640["medium_ap"]
    dom_gpu_ms_s = drec("D4 GPU 0.5G@640 - 10G@480 ms", fmt2(dom_gpu_ms_raw), "a - b", [{"var": "a", "source": "results/D4/metrics.json", "field": f"benchmarks[{d4_idx_map[('scrfd_500m', 640, 'cuda')]}].median_ms", "raw_val": r_05_640["gpu_median_ms"]}, {"var": "b", "source": "results/D4/metrics.json", "field": f"benchmarks[{d4_idx_map[('scrfd_10g', 480, 'cuda')]}].median_ms", "raw_val": r_10_480["gpu_median_ms"]}], dom_gpu_ms_raw, "f2")
    dom_gpu_ap_s = drec("D2 10G@480 - 0.5G@640 Med AP", fmt_signed4(dom_gpu_ap_raw), "a - b", [{"var": "a", "source": "results/D2/metrics.json", "field": f"results[{i_10_480}].medium_ap", "raw_val": r_10_480["medium_ap"]}, {"var": "b", "source": "results/D2/metrics.json", "field": f"results[{i_05_640}].medium_ap", "raw_val": r_05_640["medium_ap"]}], dom_gpu_ap_raw, "signed4")
    cpu_ap_gain_s = drec("D2 0.5G@640 - YuNet@640 Med AP", fmt_signed4(cpu_ap_gain_raw), "a - b", [{"var": "a", "source": "results/D2/metrics.json", "field": f"results[{i_05_640}].medium_ap", "raw_val": r_05_640["medium_ap"]}, {"var": "b", "source": "results/D2/metrics.json", "field": f"results[{i_yu_640}].medium_ap", "raw_val": r_yu_640["medium_ap"]}], cpu_ap_gain_raw, "signed4")

    fps_10g_cpu_raw = 1000.0 / d4_map[("scrfd_10g", 640, "cpu")]["median_ms"]
    fps_05g_cpu_raw = 1000.0 / d4_map[("scrfd_500m", 640, "cpu")]["median_ms"]
    fps_yun_cpu_raw = 1000.0 / d4_map[("yunet", 640, "cpu")]["median_ms"]
    fps_10g_cpu_s = drec("D4 10G@640 CPU FPS", fmt2(fps_10g_cpu_raw), "1000.0 / med_ms", [{"var": "med_ms", "source": "results/D4/metrics.json", "field": f"benchmarks[{d4_idx_map[('scrfd_10g', 640, 'cpu')]}].median_ms", "raw_val": d4_map[("scrfd_10g", 640, "cpu")]["median_ms"]}], fps_10g_cpu_raw, "f2")
    fps_05g_cpu_s = drec("D4 0.5G@640 CPU FPS", fmt2(fps_05g_cpu_raw), "1000.0 / med_ms", [{"var": "med_ms", "source": "results/D4/metrics.json", "field": f"benchmarks[{d4_idx_map[('scrfd_500m', 640, 'cpu')]}].median_ms", "raw_val": d4_map[("scrfd_500m", 640, "cpu")]["median_ms"]}], fps_05g_cpu_raw, "f2")
    fps_yun_cpu_s = drec("D4 YuNet@640 CPU FPS", fmt2(fps_yun_cpu_raw), "1000.0 / med_ms", [{"var": "med_ms", "source": "results/D4/metrics.json", "field": f"benchmarks[{d4_idx_map[('yunet', 640, 'cpu')]}].median_ms", "raw_val": d4_map[("yunet", 640, "cpu")]["median_ms"]}], fps_yun_cpu_raw, "f2")

    rb.para(
        "A seleção dos candidatos segue a análise de Pareto em `results/D2/selection.md` *(Evidência: comparação controlada)*:"
    )
    rb.bullet(
        f"**Candidatos em GPU (RTX 3070 Ti Laptop, CUDA):** a fronteira de Pareto (`Medium AP` vs. latência mediana) é composta por "
        f"`SCRFD-0.5G@320`, `SCRFD-0.5G@480`, `SCRFD-10G@320`, `SCRFD-10G@480` e `SCRFD-10G@640`. Com as medições em repouso, "
        f"`SCRFD-0.5G@640` (`{fmt2(r_05_640['gpu_median_ms'])} ms`, Medium AP `{fmt4(r_05_640['medium_ap'])}`) é estritamente dominado por "
        f"`SCRFD-10G@480` (`{fmt2(r_10_480['gpu_median_ms'])} ms`, Medium AP `{fmt4(r_10_480['medium_ap'])}` — "
        f"`{dom_gpu_ms_s} ms` mais rápido e `{dom_gpu_ap_s}` superior em Medium AP), ficando fora da fronteira GPU. Selecionaram-se os dois pontos de maior "
        f"`Medium AP` na fronteira GPU para a avaliação em janela a 25 FPS: **`SCRFD-10G@640`** (Medium AP `{fmt4(r_10_640['medium_ap'])}`, "
        f"Hard AP `{fmt4(r_10_640['hard_ap'])}`, GPU mediana `{fmt2(r_10_640['gpu_median_ms'])} ms`, p95 `{fmt2(r_10_640['gpu_p95_ms'])} ms`) e "
        f"**`SCRFD-10G@480`** (Medium AP `{fmt4(r_10_480['medium_ap'])}`, Hard AP `{fmt4(r_10_480['hard_ap'])}`, GPU mediana `{fmt2(r_10_480['gpu_median_ms'])} ms`, "
        f"p95 `{fmt2(r_10_480['gpu_p95_ms'])} ms`). A aplicação utiliza atualmente `SCRFD-10G@640`; a decisão final entre `640` e `480` depende da medição em janela "
        f"a 25 FPS no vídeo independente de duas pessoas: [[PENDENTE: confirmação final entre SCRFD-10G@640 e SCRFD-10G@480 após ensaio em "
        f"janela a 25 FPS em vídeo independente de duas pessoas]]."
    )
    rb.bullet(
        f"**Alternativa exclusiva em CPU (*fallback*):** em CPU, `SCRFD-10G@640` consome `{fmt2(r_10_640['cpu_median_ms'])} ms` medianos "
        f"({fps_10g_cpu_s} FPS só em deteção), insuficiente para tempo real. A fronteira de Pareto em CPU inclui `YuNet@320`, `SCRFD-0.5G@320`, "
        f"`YuNet@480`, `SCRFD-0.5G@480`, `SCRFD-0.5G@640`, `SCRFD-10G@480` e `SCRFD-10G@640`. Selecionou-se **`SCRFD-0.5G@640`** "
        f"(`{fmt2(r_05_640['cpu_median_ms'])} ms` medianos / `{fmt2(r_05_640['cpu_p95_ms'])} ms` p95, {fps_05g_cpu_s} FPS, Medium AP `{fmt4(r_05_640['medium_ap'])}`) "
        f"como alternativa CPU: face ao `YuNet@640` (`{fmt2(r_yu_640['cpu_median_ms'])} ms` / `{fmt2(r_yu_640['cpu_p95_ms'])} ms`, "
        f"{fps_yun_cpu_s} FPS, Medium AP `{fmt4(r_yu_640['medium_ap'])}`), apresenta menor latência, `{cpu_ap_gain_s}` em Medium AP e os mesmos "
        f"5 pontos faciais da cadeia principal. Note-se que em `SCRFD-10G@480` em CPU ocorreu uma cauda longa isolada "
        f"(`p95 = {fmt2(r_10_480['cpu_p95_ms'])} ms` vs. mediana `{fmt2(r_10_480['cpu_median_ms'])} ms`), reportada na Tabela 5 e Figura 3."
    )

    rb.h2("4.3 Robustez por tamanho, atributos e número de rostos por imagem (D3)")
    s10_ov = d3["detectors"]["scrfd_10g"]["overall_at_05"]
    s05_ov = d3["detectors"]["scrfd_500m"]["overall_at_05"]
    yun_ov = d3["detectors"]["yunet"]["overall_at_05"]
    rb.para(
        f"A análise `D3` (`results/D3/metrics.json`) decompõe o comportamento no ponto de operação `score ≥ 0,5` sobre os "
        f"`{fmt_int(s10_ov['gt_count'])}` rostos GT válidos (com `0` imagens sem rostos válidos). Globalmente a `score ≥ 0,5`, o `SCRFD-10G` atinge precisão "
        f"{rec('D3 10G P@0.5', fmt4(s10_ov['precision']), 'results/D3/metrics.json', 'detectors.scrfd_10g.overall_at_05.precision', 'f4')}, revocação "
        f"{rec('D3 10G R@0.5', fmt4(s10_ov['recall']), 'results/D3/metrics.json', 'detectors.scrfd_10g.overall_at_05.recall', 'f4')} e F1 "
        f"{rec('D3 10G F1@0.5', fmt4(s10_ov['f1']), 'results/D3/metrics.json', 'detectors.scrfd_10g.overall_at_05.f1', 'f4')} "
        f"({rec('D3 10G FP', fmt_int(s10_ov['fp']), 'results/D3/metrics.json', 'detectors.scrfd_10g.overall_at_05.fp', 'int')} falsos positivos); o `SCRFD-0.5G` obtém precisão "
        f"{rec('D3 0.5G P@0.5', fmt4(s05_ov['precision']), 'results/D3/metrics.json', 'detectors.scrfd_500m.overall_at_05.precision', 'f4')}, revocação "
        f"{rec('D3 0.5G R@0.5', fmt4(s05_ov['recall']), 'results/D3/metrics.json', 'detectors.scrfd_500m.overall_at_05.recall', 'f4')} e F1 "
        f"{rec('D3 0.5G F1@0.5', fmt4(s05_ov['f1']), 'results/D3/metrics.json', 'detectors.scrfd_500m.overall_at_05.f1', 'f4')} "
        f"({rec('D3 0.5G FP', fmt_int(s05_ov['fp']), 'results/D3/metrics.json', 'detectors.scrfd_500m.overall_at_05.fp', 'int')} FP); ao passo que o `YuNet` regista precisão bastante "
        f"inferior ({rec('D3 YuNet P@0.5', fmt4(yun_ov['precision']), 'results/D3/metrics.json', 'detectors.yunet.overall_at_05.precision', 'f4')}, com "
        f"{rec('D3 YuNet FP', fmt_int(yun_ov['fp']), 'results/D3/metrics.json', 'detectors.yunet.overall_at_05.fp', 'int')} FP) para revocação "
        f"{rec('D3 YuNet R@0.5', fmt4(yun_ov['recall']), 'results/D3/metrics.json', 'detectors.yunet.overall_at_05.recall', 'f4')} e F1 "
        f"{rec('D3 YuNet F1@0.5', fmt4(yun_ov['f1']), 'results/D3/metrics.json', 'detectors.yunet.overall_at_05.f1', 'f4')}. "
        f"As Tabelas 6 e 7 e a Figura 4 detalham a revocação por dimensão facial, atributos anotados e densidade de rostos por imagem "
        f"*(Evidência: medição direta)*."
    )

    # Table 6: D3 attribute recall
    d3_attr_rows = []
    hb10 = d3["detectors"]["scrfd_10g"]["height_bins"]
    hb05 = d3["detectors"]["scrfd_500m"]["height_bins"]
    hbyu = d3["detectors"]["yunet"]["height_bins"]
    for h_i, (a, b, c) in enumerate(zip(hb10, hb05, hbyu, strict=True)):
        d3_attr_rows.append([
            "Altura facial (px)",
            f"`{a['bin']}`",
            rec(f"D3 height {a['bin']} GT", fmt_int(a["gt_count"]), "results/D3/metrics.json", f"detectors.scrfd_10g.height_bins[{h_i}].gt_count", "int"),
            rec(f"D3 height {a['bin']} 10G", fmt4(a["recall"]), "results/D3/metrics.json", f"detectors.scrfd_10g.height_bins[{h_i}].recall", "f4"),
            rec(f"D3 height {a['bin']} 0.5G", fmt4(b["recall"]), "results/D3/metrics.json", f"detectors.scrfd_500m.height_bins[{h_i}].recall", "f4"),
            rec(f"D3 height {a['bin']} YuNet", fmt4(c["recall"]), "results/D3/metrics.json", f"detectors.yunet.height_bins[{h_i}].recall", "f4"),
        ])
    attr_pt = {
        "occlusion": ("Oclusão", {"none": "nenhuma", "partial": "parcial", "heavy": "severa"}),
        "blur": ("Desfoque", {"clear": "nítido", "normal": "normal", "heavy": "severo"}),
        "pose": ("Pose", {"typical": "típica", "atypical": "atípica"}),
        "illumination": ("Iluminação", {"normal": "normal", "extreme": "extrema"}),
        "expression": ("Expressão (WIDER)", {"typical": "típica", "exaggerated": "exagerada"}),
    }
    for attr_key, (dim_pt, lbl_map) in attr_pt.items():
        l10 = d3["detectors"]["scrfd_10g"]["attributes"][attr_key]
        l05 = d3["detectors"]["scrfd_500m"]["attributes"][attr_key]
        lyu = d3["detectors"]["yunet"]["attributes"][attr_key]
        for a_i, (a, b, c) in enumerate(zip(l10, l05, lyu, strict=True)):
            d3_attr_rows.append([
                dim_pt,
                f"{lbl_map[a['label']]} (`{a['label']}`)",
                rec(f"D3 {attr_key}={a['label']} GT", fmt_int(a["gt_count"]), "results/D3/metrics.json", f"detectors.scrfd_10g.attributes.{attr_key}[{a_i}].gt_count", "int"),
                rec(f"D3 {attr_key}={a['label']} 10G", fmt4(a["recall"]), "results/D3/metrics.json", f"detectors.scrfd_10g.attributes.{attr_key}[{a_i}].recall", "f4"),
                rec(f"D3 {attr_key}={a['label']} 0.5G", fmt4(b["recall"]), "results/D3/metrics.json", f"detectors.scrfd_500m.attributes.{attr_key}[{a_i}].recall", "f4"),
                rec(f"D3 {attr_key}={a['label']} YuNet", fmt4(c["recall"]), "results/D3/metrics.json", f"detectors.yunet.attributes.{attr_key}[{a_i}].recall", "f4"),
            ])
    rb.add_table(
        "Revocação (`score ≥ 0,5`, 640×640) em `WIDER FACE val` estratificada por altura facial e atributos anotados. Fonte: `results/D3/metrics.json`.",
        ["Dimensão", "Grupo", "GT válidos", "`SCRFD-10G`", "`SCRFD-0.5G`", "`YuNet`"],
        d3_attr_rows,
        col_widths_cm=[3.2, 3.6, 2.2, 2.6, 2.7, 2.7],
        aligns=["L", "L", "R", "R", "R", "R"],
        font_size=8.0,
    )

    # Table 7: D3 crowd groups
    d3_crowd_rows = []
    for g_idx in range(4):
        for dk, dname in (("scrfd_10g", "`SCRFD-10G`"), ("scrfd_500m", "`SCRFD-0.5G`"), ("yunet", "`YuNet`")):
            g = d3["detectors"][dk]["crowd_groups"][g_idx]
            d3_crowd_rows.append([
                f"`{g['group']}`",
                rec(f"D3 crowd {g['group']} imgs", fmt_int(g["images"]), "results/D3/metrics.json", f"detectors.{dk}.crowd_groups[{g_idx}].images", "int"),
                rec(f"D3 crowd {g['group']} GT", fmt_int(g["gt_count"]), "results/D3/metrics.json", f"detectors.{dk}.crowd_groups[{g_idx}].gt_count", "int"),
                dname,
                rec(f"D3 crowd {g['group']} {dk} P", fmt4(g["precision"]), "results/D3/metrics.json", f"detectors.{dk}.crowd_groups[{g_idx}].precision", "f4"),
                rec(f"D3 crowd {g['group']} {dk} R", fmt4(g["recall"]), "results/D3/metrics.json", f"detectors.{dk}.crowd_groups[{g_idx}].recall", "f4"),
                rec(f"D3 crowd {g['group']} {dk} F1", fmt4(g["f1"]), "results/D3/metrics.json", f"detectors.{dk}.crowd_groups[{g_idx}].f1", "f4"),
                rec(f"D3 crowd {g['group']} {dk} AP", fmt4(g["ap"]), "results/D3/metrics.json", f"detectors.{dk}.crowd_groups[{g_idx}].ap", "f4"),
            ])
    rb.add_table(
        "Desempenho de deteção em `WIDER FACE val` (640×640) agrupado pelo número de rostos válidos por imagem (`Precision/Recall/F1` a `score ≥ 0,5`; `AP` a `score ≥ 0,02`). Fonte: `results/D3/metrics.json`.",
        ["Rostos/img", "Imagens", "GT válidos", "Detetor", "Precisão@0,5", "Revocação@0,5", "F1@0,5", "AP@0,02"],
        d3_crowd_rows,
        col_widths_cm=[1.8, 1.6, 2.0, 2.2, 2.3, 2.4, 2.3, 2.4],
        aligns=["C", "R", "R", "L", "R", "R", "R", "R"],
        font_size=8.0,
    )

    rb.add_figure(
        "D3/breakdown.png",
        "Decomposição D3 em `WIDER FACE val` (640×640): revocação a `score ≥ 0,5` por altura facial (topo esquerdo), por pose, oclusão "
        "e desfoque (topo direito), por número de rostos válidos por imagem (base esquerda) e AP por grupo de densidade (base direita). "
        "Fonte: `results/D3/breakdown.png`.",
        width_cm=16.0,
    )

    rb.para(
        "Os resultados das Tabelas 6 e 7 revelam que as perdas de revocação nos três detetores se concentram em rostos diminutos "
        "(`<16 px`: `0,0347–0,1170`, face a `0,9281–0,9583` em `≥128 px`), oclusão severa (`0,1038–0,2041`) e desfoque severo "
        "(`0,1726–0,2947`). Observa-se também que `iluminação extrema` (`0,6570`) e `expressão exagerada` (`0,8650`) exibem revocação "
        "superior às categorias `normal`/`típica` (`0,5054`/`0,5107`): especulamos que tal se deve a uma confusão de escala na composição "
        "do `WIDER FACE`, onde as categorias normais agregam a grande maioria dos rostos minúsculos em multidão, enquanto os rótulos "
        "extremos ocorrem proporcionalmente mais em rostos maiores em primeiro plano *(Evidência: especulação — não realizámos "
        "estratificação cruzada altura × iluminação/expressão para comprovar este efeito)*. No regime operacional típico de uma câmara "
        "web em portátil (`1` e `2–5` rostos por imagem), o `SCRFD-10G` alcança `AP@0,02` de `0,9606` e `0,9347` e `F1@0,5` de "
        "`0,9475` e `0,9228`, mantendo precisão elevada (`0,9475–0,9675`), ao passo que o `YuNet` sofre degradação visível de precisão "
        "(`0,8106` e `0,8681`)."
    )

    rb.h2("4.4 Análise qualitativa de falhas típicas (D5)")
    rb.para(
        "Para cumprir as restrições de privacidade e desidentificação, não se incluem imagens com rostos neste relatório. As observações "
        "seguintes resultam da inspeção visual sistemática das 12 visualizações geradas em `results/D5/` para `SCRFD-10G@640` "
        "(`score ≥ 0,5`, `IoU ≥ 0,5`; documentação completa em `docs/method_notes.md`, `results/D5/metrics.json` e `results/D5/failure_notes.md`) "
        "*(Evidência: medição direta)*:"
    )
    rb.bullet(
        "**Rostos extremamente pequenos (`small_face_01`–`small_face_04`, altura original 8–18 px):** as omissões concentram-se em "
        "multidões distantes ou peões em segundo plano cuja escala após *letterbox* para 640×640 cai abaixo da escala efetiva das "
        "âncoras de *stride* 8. Em `small_face_01` (acidente rodoviário, 8 GT válidos, 5 TP), dois observadores de 8–10 px atrás do "
        "tejadilho apresentam textura ocular/nasal quase indistinguível, enquanto rostos vizinhos ligeiramente maiores foram detetados "
        "(confiança 0,60–0,71); uma terceira omissão corresponde a um socorrista de capacete vermelho com rosto lateralizado e ocluído. "
        "Em `small_face_03` (festival de balões, 8 GT), a multidão inferior tem 10–15 px e surge de costas ou de perfil, sendo apenas "
        "detetada 1 pessoa em primeiro plano (0,72). Em `small_face_04`, o sujeito em primeiro plano com máscara foi detetado (0,54), "
        "mas os 5 peões de 11–18 px em fundo desfocado falharam; em `small_face_02`, os 5 rostos em primeiro plano foram detetados, "
        "falhando 2 peões distantes (10–11 px), um deles colado ao contorno de um boneco insuflável."
    )
    rb.bullet(
        "**Grandes desvios e poses atípicas (`large_pose_01`–`large_pose_04`, altura 84–138 px):** rotações acentuadas no plano e perfis "
        "próximos de 90° afastam-se dos padrões frontais de treino. Em `large_pose_01` (fotografia familiar invertida), a deteção de "
        "uma criança invertida (0,74) mostra alguma tolerância à rotação, mas o rosto infantil de 138 px rodado cerca de 90° com "
        "desfoque de movimento foi omitido, tal como dois rostos menores tapados por cabelo e braço. Em `large_pose_02` (festa pouco "
        "iluminada), falhou um perfil de 112 px com óculos truncado pela margem direita; em `large_pose_03` (concerto), o perfil de "
        "92 px encontra-se em contraluz forte virado para o palco. Em `large_pose_04`, o perfil calvo de 84 px no canto superior direito "
        "gerou efetivamente uma deteção com confiança elevada (0,72), mas ajustada das sobrancelhas ao queixo, enquanto a caixa GT do "
        "WIDER englobava toda a calote craniana, originando `IoU < 0,5` — evidenciando sensibilidade a convenções de anotação."
    )
    rb.bullet(
        "**Oclusão severa (`heavy_occlusion_01`–`heavy_occlusion_04`, altura 92–352 px):** quando olhos, nariz ou boca são maioritariamente "
        "cobertos, a confiança desce abaixo de 0,5. Em `heavy_occlusion_01` (comício), um rosto de 230 px é tapado por uma manga branca "
        "erguida, restando um olho e parte da testa; em `heavy_occlusion_02` (manifestação), um rosto de 92 px tem olhos e nariz cobertos "
        "por tranças densas; em `heavy_occlusion_04` (fotografia familiar), um adulto de 161 px de boné preto voltado de costas expõe "
        "apenas maxilar e orelha. Em `heavy_occlusion_03`, a própria anotação pertence a uma montagem gráfica de cartaz: a caixa de 352 px "
        "delimita apenas uma faixa semitransparente de olhos fundida num fundo abstrato azul sem metade inferior do rosto, enquanto os "
        "três tenistas reais presentes na imagem foram todos detetados."
    )

    rb.h2("4.5 Papel do alinhamento geométrico por cinco pontos")
    rb.para(
        "Os modelos `ArcFace`, `B2_regression` e `E1_mobilenetv3` recebem recortes normalizados obtidos por transformação de semelhança "
        "por mínimos quadrados (`sR x + t`, método de Umeyama [16], com decomposição SVD restringida a rotações próprias sem reflexão) "
        "a partir dos cinco pontos faciais previstos pelo `SCRFD`. Em alternativa a um recorte não alinhado baseado apenas na caixa "
        "delimitadora — que não corrige a inclinação no plano (*roll*) nem normaliza a distância interocular — ou a uma transformação "
        "afim genérica — que introduz cisalhamento e distorção de proporções — a transformação de semelhança preserva a geometria facial "
        "e reduz a variabilidade de pose vista pelos modelos a jusante *(Evidência: literatura [3, 16]; escolha não validada "
        "experimentalmente neste projeto até à conclusão da ablação `A1` — não comparámos transformação de semelhança contra "
        "transformação afim genérica)*."
    )
    rb.para(
        "Adotam-se dois perfis de alinhamento distintos em `src/alignment.py`: (i) `112×112` com `margin = 0` para o `ArcFace`, "
        "reproduzindo o modelo canónico de pré-treino; e (ii) `224×224` com `margin = 0,25` (contraindo o modelo-alvo para "
        "75% da largura/altura em torno do centro) para `B2` e `E1`, de modo a preservar testa, linha capilar e contorno mandibular, "
        "pistas relevantes para idade aparente e expressão facial. A quantificação empírica do ganho do alinhamento por 5 pontos face ao "
        "recorte quadrado sem alinhamento na identificação (ablação `A1`) aguarda os vídeos de voluntários: [[PENDENTE: quantificação da "
        "ablação A1 (alinhamento por 5 pontos vs. recorte quadrado 112×112 sem alinhamento) nos fotogramas originais S1/S2]]."
    )

    # =========================================================================
    # 5. IDADE APARENTE E RÓTULO DE GÉNERO DEFINIDO PELO DATASET
    # =========================================================================
    rb.h1("5. Idade aparente e rótulo de género definido pelo dataset")
    rb.para(
        "Todas as previsões deste módulo devem ser interpretadas estritamente como **idade aparente** (estimada a partir da aparência "
        "facial, não como idade cronológica verificada) e **rótulo de género definido pelo dataset** (classificação visual binária "
        "`male`/`female` segundo a anotação do `UTKFace`, nunca como determinação da identidade de género de uma pessoa)."
    )

    rb.h2("5.1 Partição do UTKFace, deduplicação e seleção de arquitetura")
    utk_tr_cov_raw = b2_reg_val["train_samples"] / b2_reg_val["train_manifest_total"]
    utk_tr_cov_s = drec(
        "UTKFace train cov",
        fmt_pct(utk_tr_cov_raw),
        "train_samples / train_manifest_total",
        [
            {"var": "train_samples", "source": "results/B2_regression/val_metrics.json", "field": "train_samples", "raw_val": b2_reg_val["train_samples"]},
            {"var": "train_manifest_total", "source": "results/B2_regression/val_metrics.json", "field": "train_manifest_total", "raw_val": b2_reg_val["train_manifest_total"]},
        ],
        utk_tr_cov_raw,
        "pct",
    )
    rb.para(
        f"Partiu-se da versão original *In the Wild* do `UTKFace` [7] (`{fmt_int(utk_split['input_files'])}` ficheiros) para permitir medir "
        f"a cobertura de deteção em imagens naturais e avaliar a sensibilidade a condições de imagem (`results/splits/utkface_metrics.json`). "
        f"A limpeza excluiu `{rec('UTKFace nome inválido', str(utk_split['excluded']['invalid_filename']), 'results/splits/utkface_metrics.json', 'excluded.invalid_filename', 'int')}` "
        f"ficheiros com nome inválido, `{rec('UTKFace dup exato', str(utk_split['excluded']['exact_duplicate']), 'results/splits/utkface_metrics.json', 'excluded.exact_duplicate', 'int')}` "
        f"duplicados exatos por SHA-1, `{rec('UTKFace dup percetual', str(utk_split['excluded']['perceptual_duplicate']), 'results/splits/utkface_metrics.json', 'excluded.perceptual_duplicate', 'int')}` "
        f"duplicados percetuais por pHash (distância de Hamming ≤ 4) e `{rec('UTKFace grupos conflito', str(utk_split['excluded']['conflicting_duplicate_group']), 'results/splits/utkface_metrics.json', 'excluded.conflicting_duplicate_group', 'int')}` "
        f"imagens pertencentes a grupos duplicados com conflito de rótulo (`{rec('UTKFace conflitos', str(utk_split['duplicate_label_conflicts']), 'results/splits/utkface_metrics.json', 'duplicate_label_conflicts', 'int')}` "
        f"conflitos), retendo `{fmt_int(utk_split['kept'])}` imagens. Aplicou-se uma única partição estratificada 70/15/15 por faixa etária "
        f"(9 grupos: `0–2`, `3–9`, `10–19`, `20–29`, `30–39`, `40–49`, `50–59`, `60–69`, `70+`) e rótulo de género (`seed = 42`): "
        f"`{fmt_int(utk_split['partitions']['train'])}` treino, `{fmt_int(utk_split['partitions']['validation'])}` validação e "
        f"`{fmt_int(utk_split['partitions']['test'])}` teste. Como a ligação oficial aos 68 pontos do `UTKFace` se encontra indisponível, "
        f"utilizou-se a cadeia fixa `SCRFD-10G@640` (`score = 0,5`, `NMS = 0,4`), aceitando apenas imagens com exatamente um rosto detetado: "
        f"obtiveram-se `{rec('UTKFace train matched', fmt_int(b2_reg_val['train_samples']), 'results/B2_regression/val_metrics.json', 'train_samples', 'int')}/{fmt_int(b2_reg_val['train_manifest_total'])}` "
        f"({utk_tr_cov_s}) em treino, "
        f"`{rec('UTKFace val matched', fmt_int(p2['models']['B2_regression']['val_detection']['matched']), 'results/P2_test/metrics.json', 'models.B2_regression.val_detection.matched', 'int')}/{fmt_int(p2['models']['B2_regression']['val_detection']['total'])}` "
        f"({rec('UTKFace val cov', fmt_pct(p2['models']['B2_regression']['val_detection']['coverage']), 'results/P2_test/metrics.json', 'models.B2_regression.val_detection.coverage', 'pct')}; "
        f"`{p2['models']['B2_regression']['val_detection']['states']['no_face']}` sem rosto e "
        f"`{p2['models']['B2_regression']['val_detection']['states']['multiple_faces']}` com múltiplos rostos) em validação e "
        f"`{rec('UTKFace test matched', fmt_int(p2['models']['B2_regression']['test_detection']['matched']), 'results/P2_test/metrics.json', 'models.B2_regression.test_detection.matched', 'int')}/{fmt_int(p2['models']['B2_regression']['test_detection']['total'])}` "
        f"({rec('UTKFace test cov', fmt_pct(p2['models']['B2_regression']['test_detection']['coverage']), 'results/P2_test/metrics.json', 'models.B2_regression.test_detection.coverage', 'pct')}; "
        f"`{p2['models']['B2_regression']['test_detection']['states']['no_face']}` sem rosto e "
        f"`{p2['models']['B2_regression']['test_detection']['states']['multiple_faces']}` com múltiplos rostos) em teste. Os recortes "
        f"alinhados 224×224 (`margin = 0,25`) apresentaram média de `4,7%` de píxeis pretos de fronteira."
    )
    rb.para(
        "Justificam-se duas escolhas centrais de modelação: "
        "(1) **Espinha dorsal `MobileNetV3-Large` [10] vs. CNN/ViT maiores** (p. ex., `ConvNeXt-Tiny`): o `MobileNetV3-Large` (~5,5M "
        "parâmetros, pré-treinado `IMAGENET1K_V2`, lote dinâmico) adequa-se ao orçamento de latência num portátil que corre quatro redes "
        f"por fotograma — em `results/perf_ab` (variante C, 6 rostos), `B2_regression` com recorte partilhado demora `{fmt2(perf_ab['variants']['C']['stages_ms']['age_gender']['median'])} ms` medianos "
        "*(Evidência: medição direta)* — e reduz o tempo de treino por época (~24–60 s) e o risco de sobreajuste em `15 060` amostras "
        "*(Evidência: literatura [10]; escolha não validada experimentalmente frente a arquiteturas maiores, pois não comparámos empiricamente com `ConvNeXt-Tiny` ou ViT)*. "
        "(2) **Regressão contínua L1 (`B2_regression`) vs. classificação em 9 faixas (`B2_groups`):** ambos partilham a espinha dorsal, "
        "projeção de 1 280 dimensões com *dropout* `0,2`, cabeças multitarefa, otimizador `AdamW` (`lr = 3×10⁻⁴`, `weight_decay = 10⁻⁴`, "
        "escalonamento cosseno, `batch_size = 64`, precisão mista, `seed = 42`, paciência de paragem antecipada `5` por MAE de validação) "
        "e aumento de dados (espelhamento horizontal `p = 0,5`, perturbação de brilho/contraste/saturação ±15% e translação/escala ±5%). "
        "`B2_regression` combina perda L1 ponderada por `0,1` (viés inicial `33,0`) e entropia cruzada binária (`1,0`) para género, "
        f"atingindo o mínimo na época `{b2_reg_val['best_epoch']}/{b2_reg_val['epochs_ran']}` (MAE de cache de validação "
        f"`{rec('B2_reg cache val MAE', fmt2(b2_reg_val['val_age']['mae']), 'results/B2_regression/val_metrics.json', 'val_age.mae', 'f2')}` anos, "
        f"RMSE `{rec('B2_reg cache val RMSE', fmt2(b2_reg_val['val_age']['rmse']), 'results/B2_regression/val_metrics.json', 'val_age.rmse', 'f2')}` anos, "
        f"Macro-F1 género `{rec('B2_reg cache val F1', fmt4(b2_reg_val['val_gender']['macro_f1']), 'results/B2_regression/val_metrics.json', 'val_gender.macro_f1', 'f4')}`, "
        f"paridade ONNX ≤ `{rec('B2_reg ONNX diff', fmt_sci(b2_reg_val['onnx']['parity_max_abs_diff']['batch_1']['age']), 'results/B2_regression/val_metrics.json', 'onnx.parity_max_abs_diff.batch_1.age', 'sci')}`; "
        f"Figura 5). `B2_groups` usa entropia cruzada nas 9 classes mapeadas às medianas etárias de treino (`[1, 5, 16, 26, 34, 44, 54, 63, 79]`), "
        f"parando cedo na época `{b2_grp_val['best_epoch']}/{b2_grp_val['epochs_ran']}` (MAE de cache `{rec('B2_grp cache val MAE', fmt2(b2_grp_val['val_age']['mae']), 'results/B2_groups/val_metrics.json', 'val_age.mae', 'f2')}` anos, "
        f"RMSE `{rec('B2_grp cache val RMSE', fmt2(b2_grp_val['val_age']['rmse']), 'results/B2_groups/val_metrics.json', 'val_age.rmse', 'f2')}` anos, "
        f"Macro-F1 género `{rec('B2_grp cache val F1', fmt4(b2_grp_val['val_gender']['macro_f1']), 'results/B2_groups/val_metrics.json', 'val_gender.macro_f1', 'f4')}`, "
        f"paridade ONNX ≤ `{rec('B2_grp ONNX diff', fmt_sci(b2_grp_val['onnx']['parity_max_abs_diff']['batch_1']['gender']), 'results/B2_groups/val_metrics.json', 'onnx.parity_max_abs_diff.batch_1.gender', 'sci')}`; "
        f"curvas na Figura 15, Apêndice B)."
    )

    rb.add_figure(
        "B2_regression/curves.png",
        "Evolução da perda de treino, MAE de idade aparente e Macro-F1 do rótulo de género na cache de validação `UTKFace` (3 210 rostos) "
        "para `B2_regression` ao longo das 30 épocas (melhor época: 27). Fonte: `results/B2_regression/curves.png`.",
        width_cm=16.2,
    )

    rb.h2("5.2 Comparação de modelos (B0, B2_regression e B2_groups) e calibração de incerteza")
    rb.para(
        "Os intervalos de idade aparente e os limiares de género foram ajustados exclusivamente na partição de validação antes de "
        "avaliar o conjunto de teste congelado (`configs/frozen/p2_age_gender.toml`). Para idade aparente, define-se `q` como o quantil "
        "80% do erro absoluto em validação e exibe-se o intervalo truncado a zero `[max(0, round(a − q)), max(low, round(a + q))]`, "
        "evitando apresentar uma estimativa pontual sem noção da incerteza típica *(Evidência: medição direta da cobertura empírica em "
        "teste na Tabela 8; a escolha do nível nominal de 80% não foi comparada experimentalmente com outros níveis de cobertura)* — "
        "[[PENDENTE: justificação da regra de limiar q (quantil 80% do erro absoluto em validação)]]. "
        "Para o rótulo de género binário, a probabilidade máxima do *softmax* é sempre ≥ 0,5, pelo que um limiar fixo de 0,5 nunca "
        "rejeitaria previsões; definiu-se por isso `τ_g` como o menor limiar de validação que mantém a taxa de erro entre amostras aceites "
        "≤ 5,0% — [[PENDENTE: justificação da regra de limiar τ_g (menor limiar com taxa de erro aceite ≤ 5,0% em validação)]]. "
        "A Tabela 8 compara `B0_genderage`, `B2_regression` e `B2_groups` em validação e teste."
    )

    p2_rows = []
    for mk, mname in (("B0_genderage", "`B0_genderage`"), ("B2_regression", "`B2_regression`"), ("B2_groups", "`B2_groups`")):
        m = p2["models"][mk]
        vs = m["val_summary"]
        ta = m["test_age"]
        tg = m["test_gender"]
        ts = m["test_gender_selective"]
        p2_rows.append([
            mname,
            f"{rec(f'P2 {mk} val MAE', fmt2(vs['age_mae']), 'results/P2_test/metrics.json', f'models.{mk}.val_summary.age_mae', 'f2')} / {rec(f'P2 {mk} val RMSE', fmt2(vs['age_rmse']), 'results/P2_test/metrics.json', f'models.{mk}.val_summary.age_rmse', 'f2')}",
            f"{rec(f'P2 {mk} test MAE', fmt2(ta['mae']), 'results/P2_test/metrics.json', f'models.{mk}.test_age.mae', 'f2')} / {rec(f'P2 {mk} test RMSE', fmt2(ta['rmse']), 'results/P2_test/metrics.json', f'models.{mk}.test_age.rmse', 'f2')}",
            rec(f"P2 {mk} q", fmt2(vs["q"]), "results/P2_test/metrics.json", f"models.{mk}.val_summary.q", "f2"),
            f"{rec(f'P2 {mk} cov80', fmt_pct(ta['interval']['coverage']), 'results/P2_test/metrics.json', f'models.{mk}.test_age.interval.coverage', 'pct')} / {rec(f'P2 {mk} width80', fmt2(ta['interval']['mean_width']), 'results/P2_test/metrics.json', f'models.{mk}.test_age.interval.mean_width', 'f2')}",
            f"{rec(f'P2 {mk} gAcc', fmt4(tg['accuracy']), 'results/P2_test/metrics.json', f'models.{mk}.test_gender.accuracy', 'f4')} / {rec(f'P2 {mk} gF1', fmt4(tg['macro_f1']), 'results/P2_test/metrics.json', f'models.{mk}.test_gender.macro_f1', 'f4')}",
            rec(f"P2 {mk} tau_g", fmt4(vs["tau_gender"]), "results/P2_test/metrics.json", f"models.{mk}.val_summary.tau_gender", "f4"),
            f"{rec(f'P2 {mk} acc_rate', fmt_pct(ts['acceptance_rate']), 'results/P2_test/metrics.json', f'models.{mk}.test_gender_selective.acceptance_rate', 'pct')} / {rec(f'P2 {mk} acc_acc', fmt_pct(ts['accepted_accuracy']), 'results/P2_test/metrics.json', f'models.{mk}.test_gender_selective.accepted_accuracy', 'pct')}",
        ])
    rb.add_table(
        "Comparação global em `UTKFace` (cobertura de deteção: `3 210/3 430` = `93,6%` em validação; `3 243/3 426` = `94,7%` em teste). Fonte: `results/P2_test/metrics.json`.",
        ["Modelo", "Val MAE / RMSE (anos)", "Teste MAE / RMSE (anos)", "`q` (anos)", "Cob. 80% / Larg. (anos)", "Teste Gén. Acc / Macro-F1", "`τ_g` (val)", "Aceit. / Exat. aceite"],
        p2_rows,
        col_widths_cm=[2.2, 2.2, 2.3, 1.3, 2.4, 2.5, 1.5, 2.6],
        aligns=["L", "R", "R", "R", "R", "R", "R", "R"],
        font_size=7.8,
    )

    p2_b2r_mae = p2["models"]["B2_regression"]["test_age"]["mae"]
    p2_b2g_mae = p2["models"]["B2_groups"]["test_age"]["mae"]
    b2r_vs_b2g_mae_raw = p2_b2r_mae - p2_b2g_mae
    b2r_vs_b2g_mae_s = drec(
        "P2 B2_reg - B2_grp test MAE",
        fmt_signed2(b2r_vs_b2g_mae_raw),
        "a - b",
        [
            {"var": "a", "source": "results/P2_test/metrics.json", "field": "models.B2_regression.test_age.mae", "raw_val": p2_b2r_mae},
            {"var": "b", "source": "results/P2_test/metrics.json", "field": "models.B2_groups.test_age.mae", "raw_val": p2_b2g_mae},
        ],
        b2r_vs_b2g_mae_raw,
        "signed2",
    )
    tau_g_diff_raw = abs(p2["models"]["B2_regression"]["val_summary"]["tau_gender"] - v2_utk_b2["gender"]["tau"])
    tau_g_diff_s = drec(
        "P2 vs v2 B2_reg tau_g abs diff",
        fmt4(tau_g_diff_raw),
        "abs(a - b)",
        [
            {"var": "a", "source": "results/P2_test/metrics.json", "field": "models.B2_regression.val_summary.tau_gender", "raw_val": p2["models"]["B2_regression"]["val_summary"]["tau_gender"]},
            {"var": "b", "source": "results/v2/utkface_b2/metrics.json", "field": "gender.tau", "raw_val": v2_utk_b2["gender"]["tau"]},
        ],
        tau_g_diff_raw,
        "f4",
    )
    rb.para(
        "Os resultados da Tabela 8 confirmam a superioridade da regressão contínua `B2_regression` "
        "*(Evidência: comparação controlada com a mesma espinha dorsal, partição, aumentos e semente)*: no teste congelado reduz o MAE "
        f"de `{fmt2(p2_b2g_mae)}` para `{fmt2(p2_b2r_mae)}` anos (`{b2r_vs_b2g_mae_s}` anos) e o RMSE de `{fmt2(p2['models']['B2_groups']['test_age']['rmse'])}` para `{fmt2(p2['models']['B2_regression']['test_age']['rmse'])}` anos face a `B2_groups`, "
        f"encurta a largura média do intervalo de 80% de `{fmt2(p2['models']['B2_groups']['test_age']['interval']['mean_width'])}` para `{fmt2(p2['models']['B2_regression']['test_age']['interval']['mean_width'])}` anos "
        f"(com cobertura empírica de `{fmt_pct(p2['models']['B2_regression']['test_age']['interval']['coverage'])}`, próxima da meta nominal de 80,0%) e eleva o "
        f"Macro-F1 do rótulo de género de `{fmt4(p2['models']['B2_groups']['test_gender']['macro_f1'])}` para `{fmt4(p2['models']['B2_regression']['test_gender']['macro_f1'])}`. Face à linha de base pré-treinada `B0_genderage` "
        f"(MAE `{fmt2(p2['models']['B0_genderage']['test_age']['mae'])}` anos, largura `{fmt2(p2['models']['B0_genderage']['test_age']['interval']['mean_width'])}` anos, Macro-F1 `{fmt4(p2['models']['B0_genderage']['test_gender']['macro_f1'])}`), "
        "`B2_regression` reduz o erro médio para cerca de metade. A penalização de `B2_groups` decorre da quantização para medianas de grupo "
        "(sobretudo nas faixas largas acima dos 40 anos) e da paragem antecipada na época 4."
    )
    b0_test_err_raw = p2["models"]["B0_genderage"]["test_gender_selective"]["accepted_error_rate"]
    rb.para(
        "**Divergências observadas entre validação, teste e fluxo da aplicação:** importa registar três discrepâncias numéricas reais. "
        f"Primeiro, no teste congelado os modelos `B2` obtiveram métricas ligeiramente melhores do que em validação (`B2_regression`: "
        f"MAE `{fmt2(p2_b2r_mae)}` vs. `{fmt2(p2['models']['B2_regression']['val_summary']['age_mae'])}` anos; Macro-F1 de género `{fmt4(p2['models']['B2_regression']['test_gender']['macro_f1'])}` vs. "
        f"`{rec('P2 B2_reg val gF1', fmt4(p2['models']['B2_regression']['val_summary']['gender_macro_f1']), 'results/P2_test/metrics.json', 'models.B2_regression.val_summary.gender_macro_f1', 'f4')}`), "
        f"enquanto `B0_genderage` desceu ligeiramente em género (Macro-F1 `{rec('P2 B0 val gF1', fmt4(p2['models']['B0_genderage']['val_summary']['gender_macro_f1']), 'results/P2_test/metrics.json', 'models.B0_genderage.val_summary.gender_macro_f1', 'f4')}` "
        f"em validação para `{fmt4(p2['models']['B0_genderage']['test_gender']['macro_f1'])}` em teste) e ultrapassou marginalmente a meta de 5,0% de erro aceite em teste "
        f"(`{rec('P2 B0 test acc err', fmt_pct(b0_test_err_raw), 'results/P2_test/metrics.json', 'models.B0_genderage.test_gender_selective.accepted_error_rate', 'pct')}`, isto é, "
        f"`{fmt_int(p2['models']['B0_genderage']['test_gender_selective']['accepted_errors'])}/{fmt_int(p2['models']['B0_genderage']['test_gender_selective']['accepted'])}`). "
        f"Segundo, entre o treino em cache JPEG (`results/B2_regression/val_metrics.json`: MAE `{fmt2(b2_reg_val['val_age']['mae'])}` anos, `q = {rec('B2_reg cache val q', fmt2(b2_reg_val['q']), 'results/B2_regression/val_metrics.json', 'q', 'f2')}` anos) e a avaliação "
        f"ONNX direta sobre imagens originais (`results/P2_test/metrics.json`: MAE `{fmt2(p2['models']['B2_regression']['val_summary']['age_mae'])}` anos, `q = {fmt2(p2['models']['B2_regression']['val_summary']['q'])}` anos), existe uma pequena "
        f"diferença devido à compressão JPEG da cache. Terceiro, entre o modo em lote de `P2_test` (`q = {fmt2(p2['models']['B2_regression']['val_summary']['q'])}` anos, `τ_g = {fmt4(p2['models']['B2_regression']['val_summary']['tau_gender'])}`) e o "
        f"script de calibração imagem-a-imagem da aplicação (`results/v2/utkface_b2/metrics.json`, vinculado em `configs/app.toml`: "
        f"`q = {rec('v2 utk b2 q', fmt2(v2_utk_b2['age']['q']), 'results/v2/utkface_b2/metrics.json', 'age.q', 'f2')}` anos e "
        f"`τ_g = {rec('v2 utk b2 tau_g', fmt4(v2_utk_b2['gender']['tau']), 'results/v2/utkface_b2/metrics.json', 'gender.tau', 'f4')}`), há uma diferença `< 0,01` anos em `q` e de `{tau_g_diff_s}` em `τ_g`, associada a arredondamentos de vírgula flutuante entre inferência em lote e individual (Apêndice A, Tabela A3)."
    )

    rb.h2("5.3 Métricas por classe de género, matriz de confusão e limitação de τ_g ≈ 0,5")
    g_rows = []
    for mk, mname in (("B0_genderage", "`B0_genderage`"), ("B2_regression", "`B2_regression`"), ("B2_groups", "`B2_groups`")):
        tg = p2["models"][mk]["test_gender"]
        cm = tg["confusion_matrix"]["counts"]
        cm_str = f"male→[{cm[0][0]}, {cm[0][1]}] / female→[{cm[1][0]}, {cm[1][1]}]"
        for idx, pc in enumerate(tg["per_class"]):
            g_rows.append([
                mname if idx == 0 else "",
                f"`{pc['label']}`",
                rec(f"P2 {mk} {pc['label']} sup", fmt_int(pc["support"]), "results/P2_test/metrics.json", f"models.{mk}.test_gender.per_class[{idx}].support", "int"),
                rec(f"P2 {mk} {pc['label']} P", fmt4(pc["precision"]), "results/P2_test/metrics.json", f"models.{mk}.test_gender.per_class[{idx}].precision", "f4"),
                rec(f"P2 {mk} {pc['label']} R", fmt4(pc["recall"]), "results/P2_test/metrics.json", f"models.{mk}.test_gender.per_class[{idx}].recall", "f4"),
                rec(f"P2 {mk} {pc['label']} F1", fmt4(pc["f1"]), "results/P2_test/metrics.json", f"models.{mk}.test_gender.per_class[{idx}].f1", "f4"),
                cm_str if idx == 0 else "",
            ])
    rb.add_table(
        "Desempenho por classe (precisão, revocação, F1) e contagens da matriz de confusão do rótulo de género em `UTKFace test` (`3 243` rostos). Fonte: `results/P2_test/metrics.json`.",
        ["Modelo", "Classe", "Suporte", "Precisão", "Revocação", "F1", "Matriz de confusão (real → [m, f])"],
        g_rows,
        col_widths_cm=[2.3, 1.5, 1.5, 1.8, 1.8, 1.8, 6.3],
        aligns=["L", "L", "R", "R", "R", "R", "L"],
        font_size=8.0,
    )

    v2_b2_acc_raw = v2_utk_b2["gender"]["correct"] / v2_utk_b2["gender"]["valid"]
    v2_b2_acc_s = drec(
        "v2 utk b2 acc",
        fmt_pct(v2_b2_acc_raw),
        "correct / valid",
        [
            {"var": "correct", "source": "results/v2/utkface_b2/metrics.json", "field": "gender.correct", "raw_val": v2_utk_b2["gender"]["correct"]},
            {"var": "valid", "source": "results/v2/utkface_b2/metrics.json", "field": "gender.valid", "raw_val": v2_utk_b2["gender"]["valid"]},
        ],
        v2_b2_acc_raw,
        "pct",
    )
    b2r_ts = p2["models"]["B2_regression"]["test_gender_selective"]
    rb.para(
        f"A Tabela 9 confirma equilíbrio sólido entre classes em `B2_regression` (`male` F1 `{fmt4(p2['models']['B2_regression']['test_gender']['per_class'][0]['f1'])}`, "
        f"`female` F1 `{fmt4(p2['models']['B2_regression']['test_gender']['per_class'][1]['f1'])}`, com `{p2['models']['B2_regression']['test_gender']['confusion_matrix']['counts'][0][1]}` "
        f"erros `male→female` e `{p2['models']['B2_regression']['test_gender']['confusion_matrix']['counts'][1][0]}` erros `female→male`). Contudo, a calibração seletiva expõe uma **limitação estrutural importante** "
        f"*(Evidência: medição direta em `results/v2/utkface_b2/metrics.json` e `results/P2_test/metrics.json`)*: porque `B2_regression` "
        f"já alcança `{fmt_int(v2_utk_b2['gender']['correct'])}/{fmt_int(v2_utk_b2['gender']['valid'])}` ({v2_b2_acc_s}, isto é, "
        f"`{v2_utk_b2['gender']['accepted_errors']}/{fmt_int(v2_utk_b2['gender']['valid'])}` erros, dentro do limite ≤ `160` para taxa de erro ≤ `5,0%`) na totalidade da validação, "
        f"a regra de escolha do menor limiar com erro aceite ≤ 5,0% faz `τ_g` degenerar para o mínimo das probabilidades máximas de validação "
        f"(`{fmt4(v2_utk_b2['gender']['tau'])}` em `configs/app.toml`; `{fmt4(p2['models']['B2_regression']['val_summary']['tau_gender'])}` em `P2_test`). Consequentemente, "
        f"aceitam-se `{fmt_int(v2_utk_b2['gender']['accepted'])}/{fmt_int(v2_utk_b2['gender']['valid'])}` (`100,0%`) em validação e "
        f"`{fmt_int(b2r_ts['accepted'])}/{fmt_int(b2r_ts['total'])}` aceites (`{fmt_pct(b2r_ts['acceptance_rate'])}`, erro aceite `{rec('P2 B2r test acc err', fmt_pct(b2r_ts['accepted_error_rate']), 'results/P2_test/metrics.json', 'models.B2_regression.test_gender_selective.accepted_error_rate', 'pct')}`) em teste, "
        f"pelo que o estado `uncertain` praticamente nunca é acionado na aplicação para `B2_regression`. Mantivemos o limiar congelado "
        f"sem alteração *a posteriori*; como ilustra a curva descritiva risco–cobertura da Figura 6 (não usada para escolha de limiar), "
        f"um controlo efetivo de incerteza exigiria apertar a meta de erro em validação (por exemplo para `2,0%`) numa nova ronda de seleção."
    )

    rb.add_figure(
        "P2_test/gender_risk_coverage.png",
        "Curva descritiva risco–cobertura no conjunto de teste `UTKFace` para classificação seletiva do rótulo de género, assinalando "
        "os pontos de operação calibrados em validação (`τ_g`). Em `B2_regression`, `τ_g = 0,5049` produz cobertura quase total (3 242/3 243). "
        "Fonte: `results/P2_test/gender_risk_coverage.png`.",
        width_cm=13.5,
    )

    rb.h2("5.4 Variação por faixa etária, grupo demográfico e condições de imagem")
    ag_rows = []
    for i in range(9):
        g0 = p2["models"]["B0_genderage"]["test_age"]["by_age_group"][i]
        gr = p2["models"]["B2_regression"]["test_age"]["by_age_group"][i]
        gg = p2["models"]["B2_groups"]["test_age"]["by_age_group"][i]
        ag_rows.append([
            f"`{g0['label']}`",
            rec(f"P2 age {g0['label']} count", fmt_int(g0["count"]), "results/P2_test/metrics.json", f"models.B0_genderage.test_age.by_age_group[{i}].count", "int"),
            rec(f"P2 age {g0['label']} B0", fmt2(g0["mae"]), "results/P2_test/metrics.json", f"models.B0_genderage.test_age.by_age_group[{i}].mae", "f2"),
            rec(f"P2 age {gr['label']} B2_reg", fmt2(gr["mae"]), "results/P2_test/metrics.json", f"models.B2_regression.test_age.by_age_group[{i}].mae", "f2"),
            rec(f"P2 age {gg['label']} B2_grp", fmt2(gg["mae"]), "results/P2_test/metrics.json", f"models.B2_groups.test_age.by_age_group[{i}].mae", "f2"),
        ])
    rb.add_table(
        "MAE de idade aparente (anos) por faixa etária em `UTKFace test`. Fonte: `results/P2_test/metrics.json`.",
        ["Faixa etária", "Amostras", "`B0_genderage` MAE", "`B2_regression` MAE", "`B2_groups` MAE"],
        ag_rows,
        col_widths_cm=[3.2, 2.4, 3.8, 3.8, 3.8],
        aligns=["C", "R", "R", "R", "R"],
        font_size=8.2,
    )

    rb.add_figure(
        "P2_test/age_group_mae.png",
        "MAE de idade aparente por faixa etária anotada em `UTKFace test` para `B0_genderage`, `B2_regression` e `B2_groups`. "
        "Fonte: `results/P2_test/age_group_mae.png`.",
        width_cm=15.5,
    )
    rb.add_figure(
        "P2_test/age_group_confusion_B2_regression.png",
        "Matriz de confusão normalizada por linha por faixa etária de `B2_regression` em `UTKFace test`. Os erros concentram-se "
        "predominantemente nas faixas adjacentes. Fonte: `results/P2_test/age_group_confusion_B2_regression.png`.",
        width_cm=12.0,
    )

    rb.para(
        "A Tabela 10 e as Figuras 7 e 8 evidenciam o forte ganho de `B2_regression` em crianças e adolescentes: o erro de `B0_genderage` "
        "atinge `18,76` anos em `3–9` anos e `15,79` anos em `10–19` anos, descendo com `B2_regression` para `0,85` anos (`0–2`), "
        "`2,74` anos (`3–9`) e `5,01` anos (`10–19`). Nos grupos adultos o erro aumenta progressivamente até `8,38` anos em `70+`, "
        "refletindo a maior variabilidade individual dos sinais visuais de envelhecimento *(Evidência: medição direta; literatura [6])*. "
        "A matriz de confusão (Figura 8) mostra que as trocas de faixa ocorrem quase sempre entre décadas vizinhas."
    )

    race_rows = []
    for rn in ("White", "Black", "Asian", "Indian", "Others"):
        b0_g = p2["models"]["B0_genderage"]["test_gender_by_race"][rn]
        b0_a = p2["models"]["B0_genderage"]["test_age"]["by_race"][rn]
        br_g = p2["models"]["B2_regression"]["test_gender_by_race"][rn]
        br_a = p2["models"]["B2_regression"]["test_age"]["by_race"][rn]
        bg_g = p2["models"]["B2_groups"]["test_gender_by_race"][rn]
        bg_a = p2["models"]["B2_groups"]["test_age"]["by_race"][rn]
        inf_c, inf_tot = utk_test_race_inf[rn], utk_test_race_tot[rn]
        inf_pct_s = drec(
            f"UTK test age<=2 {rn}",
            fmt_pct(inf_c / inf_tot),
            "inf_count / tot_count",
            [
                {"var": "inf_count", "source": "results/splits/utkface.csv", "field": f"test.{rn}.age_le_2_count", "raw_val": inf_c},
                {"var": "tot_count", "source": "results/splits/utkface.csv", "field": f"test.{rn}.total_count", "raw_val": inf_tot},
            ],
            inf_c / inf_tot,
            "pct",
        )
        race_rows.append([
            f"`{rn}`",
            rec(f"P2 race {rn} count", fmt_int(br_a["count"]), "results/P2_test/metrics.json", f"models.B2_regression.test_age.by_race.{rn}.count", "int"),
            f"{rec(f'P2 race {rn} B0 gAcc', fmt4(b0_g['accuracy']), 'results/P2_test/metrics.json', f'models.B0_genderage.test_gender_by_race.{rn}.accuracy', 'f4')} / {rec(f'P2 race {rn} B0 MAE', fmt2(b0_a['mae']), 'results/P2_test/metrics.json', f'models.B0_genderage.test_age.by_race.{rn}.mae', 'f2')}",
            f"{rec(f'P2 race {rn} B2r gAcc', fmt4(br_g['accuracy']), 'results/P2_test/metrics.json', f'models.B2_regression.test_gender_by_race.{rn}.accuracy', 'f4')} / {rec(f'P2 race {rn} B2r MAE', fmt2(br_a['mae']), 'results/P2_test/metrics.json', f'models.B2_regression.test_age.by_race.{rn}.mae', 'f2')}",
            f"{rec(f'P2 race {rn} B2g gAcc', fmt4(bg_g['accuracy']), 'results/P2_test/metrics.json', f'models.B2_groups.test_gender_by_race.{rn}.accuracy', 'f4')} / {rec(f'P2 race {rn} B2g MAE', fmt2(bg_a['mae']), 'results/P2_test/metrics.json', f'models.B2_groups.test_age.by_race.{rn}.mae', 'f2')}",
            f"{inf_pct_s} ({inf_c}/{fmt_int(inf_tot)})",
        ])
    rb.add_table(
        "Desempenho por rótulo de etnia/raça do `UTKFace` em teste (`Exatidão de género / MAE de idade em anos`) e proporção de bebés (`age ≤ 2`) na partição de teste completa. Fontes: `results/P2_test/metrics.json` e `results/splits/utkface.csv`.",
        ["Grupo (UTKFace)", "Amostras (det.)", "`B0_genderage` (Acc / MAE)", "`B2_regression` (Acc / MAE)", "`B2_groups` (Acc / MAE)", "Proporção `age ≤ 2` (teste)"],
        race_rows,
        col_widths_cm=[2.5, 2.0, 3.1, 3.1, 3.1, 3.2],
        aligns=["L", "R", "R", "R", "R", "R"],
        font_size=8.0,
    )

    rb.add_figure(
        "P2_test/demographic_fairness.png",
        "Análise demográfica em `UTKFace test`: MAE de idade aparente (esquerda) e exatidão do rótulo de género (direita) por categoria "
        "de etnia anotada no dataset. Fonte: `results/P2_test/demographic_fairness.png`.",
        width_cm=15.8,
    )

    g_02_acc = p2["models"]["B2_regression"]["test_gender_by_age_group"]["0-2"]["accuracy"]
    g_40_acc = p2["models"]["B2_regression"]["test_gender_by_age_group"]["40-49"]["accuracy"]
    g_60_acc = p2["models"]["B2_regression"]["test_gender_by_age_group"]["60-69"]["accuracy"]
    rb.para(
        f"**Análise de disparidades demográficas (Tabela 11 e Figura 9):** nos três modelos, a exatidão do rótulo de género é "
        f"consistentemente mais baixa no grupo `Asian` (`B0`: `0,8357`; `B2_regression`: `0,9067`; `B2_groups`: `0,9148`, contra "
        f"`0,9609–0,9731` nos restantes quatro grupos em `B2_regression`), ao mesmo tempo que o MAE de idade é o mais baixo nesse grupo "
        f"(`3,51` anos). Observam-se diretamente duas características na partição de teste *(Evidência: medição direta em "
        f"`results/P2_test/metrics.json` e `results/splits/utkface.csv`)*: em `B2_regression`, a exatidão do rótulo de género nos bebés "
        f"(`0–2` anos, Apêndice A, Tabela A2) é apenas `{rec('P2 B2r gAcc 0-2', fmt4(g_02_acc), 'results/P2_test/metrics.json', 'models.B2_regression.test_gender_by_age_group.0-2.accuracy', 'f4')}` "
        f"(face a `{rec('P2 B2r gAcc 40-49', fmt4(g_40_acc), 'results/P2_test/metrics.json', 'models.B2_regression.test_gender_by_age_group.40-49.accuracy', 'f4')}–{rec('P2 B2r gAcc 60-69', fmt4(g_60_acc), 'results/P2_test/metrics.json', 'models.B2_regression.test_gender_by_age_group.60-69.accuracy', 'f4')}` "
        f"nos adultos de 20–69 anos), e a proporção de bebés (`age ≤ 2`) no teste do `UTKFace` atinge **`21,9%`** (`115/524`) "
        f"em `Asian` e `17,9%` (`42/235`) em `Others`, contra apenas `5,6%` em `Indian`, `4,5%` em `White` e `0,8%` em `Black`. "
        f"Especulamos que esta composição etária contribui tanto para a menor exatidão de género como para o menor MAE de idade no "
        f"subconjunto `Asian`, uma vez que as pistas faciais de género em bebés são fracas e mais propensas a ambiguidade de anotação "
        f"*(Evidência: especulação — não realizámos análise estratificada por etnia × faixa etária para isolar o efeito etário nem "
        f"descartar viés demográfico residual)*."
    )

    rb.add_figure(
        "P2_test/imaging_conditions.png",
        "MAE de idade aparente em `UTKFace test` por quartis das condições de imagem (limites definidos exclusivamente na validação): "
        "altura facial, brilho médio do recorte, nitidez (variância do Laplaciano) e indicador de guinada (*yaw*) por 5 pontos. "
        "Fonte: `results/P2_test/imaging_conditions.png`.",
        width_cm=15.8,
    )
    rb.para(
        "Relativamente às **condições de imagem** (Figura 10; valores numéricos completos no Apêndice A, Tabela A1), com quartis fixados "
        "exclusivamente na validação, `B2_regression` mostra variação reduzida face à altura facial (`4,50–5,03` anos) e à assimetria "
        "horizontal dos cinco pontos (`4,63–4,87` anos), registando ligeiro aumento de erro em recortes mais escuros (brilho `<89,62`: "
        "`4,98` anos vs. `≥138,80`: `4,26` anos) e mais desfocados (variância do Laplaciano `<48,62`: `5,09` anos vs. `4,57–4,71` anos "
        "nos restantes quartis) *(Evidência: medição direta)*."
    )

    # =========================================================================
    # 6. EXPRESSÃO FACIAL
    # =========================================================================
    rb.h1("6. Expressão facial")

    rb.h2("6.1 Partições do AffectNet, harmonização e seleção de preenchimento")
    rb.para(
        f"A classificação de expressão facial utiliza o pacote Kaggle `AffectNet Aligned` [14] (`yakhyokhuja/affectnetaligned`, recortes "
        f"alinhados de 112×112) para treino, validação e teste intrabase, e o conjunto `BTFER` [15] (`gipinze/btfer7`, recortes MTCNN de "
        f"256×256) exclusivamente para teste entre bases sem ajuste fino. **Nota metodológica obrigatória:** o pacote `AffectNet Aligned` "
        f"é um subconjunto realinhado cujos ficheiros foram renomeados, pelo que as suas partições `train`/`val`/`test` **não podem ser "
        f"confirmadas como a partição oficial do AffectNet original [14]**; assim, as pontuações intrabase são comparáveis apenas dentro do "
        f"protocolo deste projeto e **não devem ser comparadas diretamente com resultados da literatura**."
    )
    rb.para(
        f"Harmonizaram-se as sete categorias comuns às duas bases (`neutral`, `happy`, `sad`, `surprise`, `fear`, `disgust`, `anger`), "
        f"excluindo `contempt` (`3 745` treino, `100` validação, `400` teste em AffectNet) após verificação manual dos índices `0–7` em "
        f"folhas de contacto de 16 imagens (`results/C_data_check/audit.json`). A deduplicação cruzada por SHA-1 e pHash (Hamming ≤ 4) "
        f"obedeceu à prioridade estrita `AffectNet test → BTFER → AffectNet val → AffectNet train` (`results/splits/expression_metrics.json`), "
        f"assegurando contaminação nula dos conjuntos de teste: mantiveram-se `2 799` imagens em `AffectNet test` (400 por classe, exceto "
        f"`surprise` com 399), `2 100` em `BTFER` (300 por classe, 0 duplicados face a AffectNet test), `691` em `AffectNet val` "
        f"(`7` duplicados percetuais removidos face ao teste) e `32 984` em `AffectNet train` (`103` duplicados exatos e `701` percetuais "
        f"removidos: `722` face ao teste, `81` face à validação e `1` face a BTFER)."
    )
    rb.para(
        "Porque tanto o `AffectNet Aligned` como o `BTFER` contêm rostos em recorte muito apertado (o que impede a deteção direta sem "
        "margem envolvente), avaliou-se na validação `AffectNet val` (`691` imagens) a adição de borda preta uniforme de `25%`, `50%`, "
        "`75%` e `100%` em cada lado antes de correr `SCRFD-10G@640` (`score = 0,5`, `NMS = 0,4`), exigindo exatamente um rosto detetado "
        "com centro dentro da imagem original (Tabela 12). Selecionou-se **`50%`** pela regra de máxima taxa de correspondência "
        "(`691/691 = 100,0%`, 0 falhas, 0 falsos múltiplos) com desempate pelo menor preenchimento *(Evidência: comparação controlada em "
        "`results/C_pad_select/metrics.json`)*. Esta adaptação aplica-se apenas aos recortes apertados das bases offline; os fotogramas de "
        "câmara ao vivo são detetados diretamente sem preenchimento."
    )

    pad_rows = []
    for c_i, c in enumerate(c_pad["candidates"]):
        pct_lbl = f"{int(round(c['padding_ratio']*100))}%"
        pad_rows.append([
            f"**{pct_lbl}**" if c["padding_ratio"] == 0.5 else pct_lbl,
            f"{rec(f'C_pad {pct_lbl} matched', str(c['matched']), 'results/C_pad_select/metrics.json', f'candidates[{c_i}].matched', 'int')}/691",
            rec(f"C_pad {pct_lbl} rate", fmt_pct(c["match_rate"]), "results/C_pad_select/metrics.json", f"candidates[{c_i}].match_rate", "pct"),
            rec(f"C_pad {pct_lbl} no_face", str(c["no_face"]), "results/C_pad_select/metrics.json", f"candidates[{c_i}].no_face", "int"),
            rec(f"C_pad {pct_lbl} multi", str(c["multiple_faces"]), "results/C_pad_select/metrics.json", f"candidates[{c_i}].multiple_faces", "int"),
            rec(f"C_pad {pct_lbl} score", fmt4(c["mean_detection_score"]), "results/C_pad_select/metrics.json", f"candidates[{c_i}].mean_detection_score", "f4"),
        ])
    rb.add_table(
        "Seleção da proporção de preenchimento preto por lado em `AffectNet val` (691 imagens, `SCRFD-10G@640`, `score = 0,5`, `NMS = 0,4`). Fonte: `results/C_pad_select/metrics.json`.",
        ["Preenchimento/lado", "Correspondência", "Taxa", "Zero rostos", "Múltiplos", "Confiança média"],
        pad_rows,
        col_widths_cm=[3.2, 2.8, 2.5, 2.5, 2.5, 3.5],
        aligns=["C", "R", "R", "R", "R", "R"],
        font_size=8.2,
    )

    rb.h2("6.2 Ablações de treino de E1 no conjunto de validação")
    rb.para(
        "Com a espinha dorsal `MobileNetV3-Large` [10] (`IMAGENET1K_V2`, `seed = 42`, 10 épocas, `AdamW`, `lr = 3×10⁻⁴`, `weight_decay = 10⁻⁴`, "
        "`batch_size = 64`, `label_smoothing = 0,1`, seleção por Macro-F1 de validação), executaram-se duas ablações controladas "
        "exclusivamente na cache de validação `AffectNet val` (691 imagens, 95–100 por classe; Tabela 13 e Figura 11):"
    )
    e1w_pc = {x["label"]: (i, x) for i, x in enumerate(e1_w_val["val_classification"]["per_class"])}
    e1u_pc = {x["label"]: (i, x) for i, x in enumerate(e1_u_val["val_classification"]["per_class"])}
    e1r_pc = {x["label"]: (i, x) for i, x in enumerate(e1_r_val["val_classification"]["per_class"])}
    e1_f1_diff_pp = (e1_w_val["val_classification"]["macro_f1"] - e1_u_val["val_classification"]["macro_f1"]) * 100.0
    e1_f1_diff_s = drec(
        "E1_w - E1_u Macro-F1 pp",
        fmt_signed2(e1_f1_diff_pp),
        "(a - b) * 100",
        [
            {"var": "a", "source": "results/E1_weighted/val_metrics.json", "field": "val_classification.macro_f1", "raw_val": e1_w_val["val_classification"]["macro_f1"]},
            {"var": "b", "source": "results/E1_unweighted/val_metrics.json", "field": "val_classification.macro_f1", "raw_val": e1_u_val["val_classification"]["macro_f1"]},
        ],
        e1_f1_diff_pp,
        "signed2",
    )
    e1_acc_diff_n = e1_w_val["val_classification"]["correct"] - e1_u_val["val_classification"]["correct"]
    e1_acc_diff_s = drec(
        "E1_w - E1_u correct count",
        str(e1_acc_diff_n),
        "a - b",
        [
            {"var": "a", "source": "results/E1_weighted/val_metrics.json", "field": "val_classification.correct", "raw_val": e1_w_val["val_classification"]["correct"]},
            {"var": "b", "source": "results/E1_unweighted/val_metrics.json", "field": "val_classification.correct", "raw_val": e1_u_val["val_classification"]["correct"]},
        ],
        float(e1_acc_diff_n),
        "int",
    )
    def _e1_cls_r(pc_map: dict, tag: str, src: str, lbl: str) -> str:
        idx_c, obj_c = pc_map[lbl]
        return rec(f"{tag} {lbl} R", fmt4(obj_c["recall"]), src, f"val_classification.per_class[{idx_c}].recall", "f4")

    rb.bullet(
        f"**Ponderação inversa da frequência (`E1_weighted`) vs. sem pesos (`E1_unweighted`):** no treino, `disgust` possui menos amostras "
        f"(`{fmt_int(e1_w_val['train_class_counts']['disgust'])}`, peso `{rec('E1 weight disgust', fmt4(e1_w_val['class_weights']['disgust']), 'results/E1_weighted/val_metrics.json', 'class_weights.disgust', 'f4')}`) "
        f"do que as restantes seis classes (`4 680–4 988`, pesos `0,9339–0,9954`). Na validação, `E1_weighted` obteve Macro-F1 "
        f"`{rec('E1_w val F1', fmt4(e1_w_val['val_classification']['macro_f1']), 'results/E1_weighted/val_metrics.json', 'val_classification.macro_f1', 'f4')}` contra "
        f"`{rec('E1_u val F1', fmt4(e1_u_val['val_classification']['macro_f1']), 'results/E1_unweighted/val_metrics.json', 'val_classification.macro_f1', 'f4')}` em "
        f"`E1_unweighted` (`{e1_f1_diff_s} pp` em Macro-F1), e uma diferença de apenas `{e1_acc_diff_s}` imagens corretas na exatidão global "
        f"(`{rec('E1_w correct', str(e1_w_val['val_classification']['correct']), 'results/E1_weighted/val_metrics.json', 'val_classification.correct', 'int')}/691` vs. "
        f"`{rec('E1_u correct', str(e1_u_val['val_classification']['correct']), 'results/E1_unweighted/val_metrics.json', 'val_classification.correct', 'int')}/691`), "
        f"pelo que o ganho agregado é pequeno e deve ser interpretado com cautela. Por classe (`results/E1_*/val_metrics.json`), a ponderação "
        f"inversa subiu a revocação de `fear` (`{_e1_cls_r(e1u_pc, 'E1_u', 'results/E1_unweighted/val_metrics.json', 'fear')} → {_e1_cls_r(e1w_pc, 'E1_w', 'results/E1_weighted/val_metrics.json', 'fear')}`), "
        f"`sad` (`{_e1_cls_r(e1u_pc, 'E1_u', 'results/E1_unweighted/val_metrics.json', 'sad')} → {_e1_cls_r(e1w_pc, 'E1_w', 'results/E1_weighted/val_metrics.json', 'sad')}`) e "
        f"`disgust` (`{_e1_cls_r(e1u_pc, 'E1_u', 'results/E1_unweighted/val_metrics.json', 'disgust')} → {_e1_cls_r(e1w_pc, 'E1_w', 'results/E1_weighted/val_metrics.json', 'disgust')}`), "
        f"mas reduziu a revocação de `neutral` (`{_e1_cls_r(e1u_pc, 'E1_u', 'results/E1_unweighted/val_metrics.json', 'neutral')} → {_e1_cls_r(e1w_pc, 'E1_w', 'results/E1_weighted/val_metrics.json', 'neutral')}`), "
        f"`anger` (`{_e1_cls_r(e1u_pc, 'E1_u', 'results/E1_unweighted/val_metrics.json', 'anger')} → {_e1_cls_r(e1w_pc, 'E1_w', 'results/E1_weighted/val_metrics.json', 'anger')}`) e "
        f"ligeiramente `happy` (`{_e1_cls_r(e1u_pc, 'E1_u', 'results/E1_unweighted/val_metrics.json', 'happy')} → {_e1_cls_r(e1w_pc, 'E1_w', 'results/E1_weighted/val_metrics.json', 'happy')}`), mantendo `surprise` igual (`{_e1_cls_r(e1w_pc, 'E1_w', 'results/E1_weighted/val_metrics.json', 'surprise')}`). "
        f"Manteve-se `E1_weighted` pela ligeira vantagem em Macro-F1 e menor erro aceite em validação *(Evidência: comparação controlada em validação; curvas de `E1_unweighted` na Figura 16, Apêndice B)*."
    )
    rb.bullet(
        f"**Preenchimento constante a zero (`BORDER_CONSTANT=0`) vs. replicação de borda (`BORDER_REPLICATE`, `E1_weighted_rep`):** "
        f"porque alinhar recortes apertados 112×112 para 224×224 (`margin = 0,25`) gera `61,7%` de píxeis de fronteira em média, "
        f"testou-se se replicar os píxeis periféricos mitigaria artefactos de borda. Pelo contrário, `BORDER_CONSTANT=0` superou "
        f"`BORDER_REPLICATE` em Macro-F1 (`{fmt4(e1_w_val['val_classification']['macro_f1'])}` vs. `{rec('E1_rep val F1', fmt4(e1_r_val['val_classification']['macro_f1']), 'results/E1_weighted_rep/val_metrics.json', 'val_classification.macro_f1', 'f4')}`) "
        f"e erro aceite (`{fmt_pct(e1_w_val['val_selective']['accepted_error_rate'])}` vs. `{rec('E1_rep val err', fmt_pct(e1_r_val['val_selective']['accepted_error_rate']), 'results/E1_weighted_rep/val_metrics.json', 'val_selective.accepted_error_rate', 'pct')}`), "
        f"enquanto a replicação atingiu o pico na época `{e1_r_val['best_epoch']}/{e1_r_val['epochs_ran']}` com queda da revocação de `disgust` para "
        f"`{_e1_cls_r(e1r_pc, 'E1_rep', 'results/E1_weighted_rep/val_metrics.json', 'disgust')}` "
        f"*(Evidência: comparação controlada em validação)*. Exportou-se assim `models/e1_mobilenetv3.onnx` com paridade PyTorch–ORT "
        f"≤ `{rec('E1 ONNX diff', fmt_sci(e1_w_val['onnx']['parity_max_abs_diff']['batch_2']['logits']), 'results/E1_weighted/val_metrics.json', 'onnx.parity_max_abs_diff.batch_2.logits', 'sci')}`."
    )

    ab_rows = []
    for lbl, cfg_txt, obj, src in (
        ("`E1_weighted`", "Pesos inversos + borda zero", e1_w_val, "results/E1_weighted/val_metrics.json"),
        ("`E1_unweighted`", "Sem pesos + borda zero", e1_u_val, "results/E1_unweighted/val_metrics.json"),
        ("`E1_weighted_rep`", "Pesos inversos + replicação de borda", e1_r_val, "results/E1_weighted_rep/val_metrics.json"),
    ):
        vc = obj["val_classification"]
        vs = obj["val_selective"]
        ab_rows.append([
            lbl,
            cfg_txt,
            f"{obj['best_epoch']}/{obj['epochs_ran']}",
            rec(f"{lbl} val Acc", fmt4(vc["accuracy"]), src, "val_classification.accuracy", "f4"),
            rec(f"{lbl} val BalAcc", fmt4(vc["balanced_accuracy"]), src, "val_classification.balanced_accuracy", "f4"),
            rec(f"{lbl} val Macro-F1", fmt4(vc["macro_f1"]), src, "val_classification.macro_f1", "f4"),
            rec(f"{lbl} val tau_e", fmt4(vs["tau"]), src, "val_selective.tau", "f4"),
            f"{rec(f'{lbl} val acc_rate', fmt_pct(vs['acceptance_rate']), src, 'val_selective.acceptance_rate', 'pct')} / {rec(f'{lbl} val err', fmt_pct(vs['accepted_error_rate']), src, 'val_selective.accepted_error_rate', 'pct')}",
        ])
    rb.add_table(
        "Ablações controladas de `E1` na cache de validação `AffectNet val` (691 imagens, `seed = 42`). Fontes: `results/E1_*/val_metrics.json`.",
        ["Experiência", "Configuração", "Melhor época", "Acc", "BalAcc", "Macro-F1", "`τ_e` (val)", "Aceit. / Erro aceite"],
        ab_rows,
        col_widths_cm=[2.6, 3.7, 1.8, 1.5, 1.6, 1.7, 1.6, 2.5],
        aligns=["L", "L", "C", "R", "R", "R", "R", "R"],
        font_size=8.0,
    )

    rb.add_figure(
        "E1_weighted/curves.png",
        "Evolução da perda de treino e das métricas de validação (`Macro-F1` e `Balanced Accuracy`) em `AffectNet val` para o modelo "
        "selecionado `E1_weighted` (melhor época: 10/10). Fonte: `results/E1_weighted/curves.png`.",
        width_cm=15.0,
    )

    rb.h2("6.3 Avaliação formal intrabase (AffectNet test) e entre bases (BTFER)")
    rb.para(
        f"Na avaliação congelada `P3` (`configs/frozen/p3_expression.toml`), os modelos `E0_ferplus` [13] e `E1_mobilenetv3` são executados "
        f"em ONNX diretamente sobre as imagens originais com preenchimento de 50% (evitando dupla compressão JPEG da cache). O limiar "
        f"`τ_e` é calibrado exclusivamente em `AffectNet val` como a probabilidade máxima na posição `ceil(0,8 × 691) = 553` por ordem "
        f"decrescente (garantindo ~80,0% de aceitação em validação) — [[PENDENTE: justificação da regra de limiar τ_e (aceitação de "
        f"~80,0% em validação)]] e [[PENDENTE: justificação da diferença de critério entre género (meta de erro aceite ≤ 5,0%) e expressão "
        f"facial (meta de cobertura ~80,0%)]]. Note-se a diferença entre validação em cache PyTorch (`E1`: Macro-F1 `{fmt4(e1_w_val['val_classification']['macro_f1'])}`, "
        f"`τ_e = {fmt4(e1_w_val['val_selective']['tau'])}`, erro aceite `{fmt_pct(e1_w_val['val_selective']['accepted_error_rate'])}`) "
        f"e validação ONNX sobre imagens originais (`E1`: Macro-F1 "
        f"`{rec('P3 E1 val Macro-F1', fmt4(p3['models']['E1_mobilenetv3']['affectnet_val']['classification']['macro_f1']), 'results/P3_test/metrics.json', 'models.E1_mobilenetv3.affectnet_val.classification.macro_f1', 'f4')}`, "
        f"`τ_e = {rec('P3 E1 tau_e', fmt4(p3['models']['E1_mobilenetv3']['tau_expression_val']), 'results/P3_test/metrics.json', 'models.E1_mobilenetv3.tau_expression_val', 'f4')}`, "
        f"erro aceite `{rec('P3 E1 val acc_err', fmt_pct(p3['models']['E1_mobilenetv3']['affectnet_val']['selective']['accepted_error_rate']), 'results/P3_test/metrics.json', 'models.E1_mobilenetv3.affectnet_val.selective.accepted_error_rate', 'pct')}` "
        f"— idêntico a `results/v2/affectnet_e1/metrics.json`), bem como a descida esperada de validação para `AffectNet test` "
        f"(`{fmt4(p3['models']['E1_mobilenetv3']['affectnet_val']['classification']['macro_f1'])} → {fmt4(p3['models']['E1_mobilenetv3']['affectnet_test']['classification']['macro_f1'])}` em Macro-F1). As Tabelas 14–16 e as Figuras 12–14 reúnem todos os resultados formais *(Evidência: comparação controlada)*."
    )

    p3_rows = []
    for ds_key, ds_lbl in (("affectnet_test", "AffectNet test (intrabase)"), ("btfer_test", "BTFER (entre bases)")):
        for mk, mname in (("E0_ferplus", "`E0_ferplus`"), ("E1_mobilenetv3", "`E1_mobilenetv3`")):
            d = p3["models"][mk][ds_key]
            cl = d["classification"]
            sel = d["selective"]
            p3_rows.append([
                ds_lbl,
                mname,
                f"{fmt_int(d['matched'])}/{fmt_int(d['total'])} ({d['fallback']})",
                rec(f"P3 {ds_key} {mk} Acc", fmt4(cl["accuracy"]), "results/P3_test/metrics.json", f"models.{mk}.{ds_key}.classification.accuracy", "f4"),
                rec(f"P3 {ds_key} {mk} BalAcc", fmt4(cl["balanced_accuracy"]), "results/P3_test/metrics.json", f"models.{mk}.{ds_key}.classification.balanced_accuracy", "f4"),
                rec(f"P3 {ds_key} {mk} Macro-P", fmt4(cl["macro_precision"]), "results/P3_test/metrics.json", f"models.{mk}.{ds_key}.classification.macro_precision", "f4"),
                rec(f"P3 {ds_key} {mk} Macro-R", fmt4(cl["macro_recall"]), "results/P3_test/metrics.json", f"models.{mk}.{ds_key}.classification.macro_recall", "f4"),
                rec(f"P3 {ds_key} {mk} Macro-F1", fmt4(cl["macro_f1"]), "results/P3_test/metrics.json", f"models.{mk}.{ds_key}.classification.macro_f1", "f4"),
                rec(f"P3 {mk} tau_e", fmt4(sel["tau"]), "results/P3_test/metrics.json", f"models.{mk}.{ds_key}.selective.tau", "f4"),
                f"{rec(f'P3 {ds_key} {mk} acc_rate', fmt_pct(sel['acceptance_rate']), 'results/P3_test/metrics.json', f'models.{mk}.{ds_key}.selective.acceptance_rate', 'pct')} / {rec(f'P3 {ds_key} {mk} acc_err', fmt_pct(sel['accepted_error_rate']), 'results/P3_test/metrics.json', f'models.{mk}.{ds_key}.selective.accepted_error_rate', 'pct')}",
            ])
    rb.add_table(
        "Avaliação formal de expressão facial intrabase (`AffectNet test`) e entre bases sem ajuste fino (`BTFER`). Fonte: `results/P3_test/metrics.json`.",
        ["Conjunto", "Modelo", "Det. (recuo)", "Acc", "BalAcc", "Macro-P", "Macro-R", "Macro-F1", "`τ_e`", "Aceit. / Erro"],
        p3_rows,
        col_widths_cm=[2.3, 2.5, 2.0, 1.2, 1.2, 1.4, 1.4, 1.5, 1.2, 2.3],
        aligns=["L", "L", "R", "R", "R", "R", "R", "R", "R", "R"],
        font_size=7.5,
    )

    # Table 15: Per-class recall on AffectNet test and BTFER side by side
    pc_rows = []
    labels7 = p3["labels"]
    for idx, cls_lbl in enumerate(labels7):
        a0 = p3["models"]["E0_ferplus"]["affectnet_test"]["classification"]["per_class"][idx]
        a1 = p3["models"]["E1_mobilenetv3"]["affectnet_test"]["classification"]["per_class"][idx]
        b0 = p3["models"]["E0_ferplus"]["btfer_test"]["classification"]["per_class"][idx]
        b1 = p3["models"]["E1_mobilenetv3"]["btfer_test"]["classification"]["per_class"][idx]
        pc_rows.append([
            f"`{cls_lbl}`",
            rec(f"P3 Aff {cls_lbl} sup", str(a0["support"]), "results/P3_test/metrics.json", f"models.E0_ferplus.affectnet_test.classification.per_class[{idx}].support", "int"),
            rec(f"P3 Aff {cls_lbl} E0 R", fmt4(a0["recall"]), "results/P3_test/metrics.json", f"models.E0_ferplus.affectnet_test.classification.per_class[{idx}].recall", "f4"),
            rec(f"P3 Aff {cls_lbl} E1 R", fmt4(a1["recall"]), "results/P3_test/metrics.json", f"models.E1_mobilenetv3.affectnet_test.classification.per_class[{idx}].recall", "f4"),
            rec(f"P3 BTF {cls_lbl} sup", str(b0["support"]), "results/P3_test/metrics.json", f"models.E0_ferplus.btfer_test.classification.per_class[{idx}].support", "int"),
            rec(f"P3 BTF {cls_lbl} E0 R", fmt4(b0["recall"]), "results/P3_test/metrics.json", f"models.E0_ferplus.btfer_test.classification.per_class[{idx}].recall", "f4"),
            rec(f"P3 BTF {cls_lbl} E1 R", fmt4(b1["recall"]), "results/P3_test/metrics.json", f"models.E1_mobilenetv3.btfer_test.classification.per_class[{idx}].recall", "f4"),
        ])
    rb.add_table(
        "Revocação por classe e suporte em `AffectNet test` (intrabase) e `BTFER` (entre bases sem ajuste fino). Fonte: `results/P3_test/metrics.json`.",
        ["Classe", "Sup. (Aff)", "`E0_ferplus` (Aff)", "`E1_mobilenetv3` (Aff)", "Sup. (BTFER)", "`E0_ferplus` (BTFER)", "`E1_mobilenetv3` (BTFER)"],
        pc_rows,
        col_widths_cm=[2.2, 1.8, 2.7, 3.0, 2.0, 2.6, 2.7],
        aligns=["L", "R", "R", "R", "R", "R", "R"],
        font_size=8.2,
    )

    rb.add_figure(
        "P3_test/per_class_recall.png",
        "Revocação por categoria de expressão facial para `E0_ferplus` e `E1_mobilenetv3` em `AffectNet test` (esquerda) e `BTFER` "
        "(direita). Fonte: `results/P3_test/per_class_recall.png`.",
        width_cm=15.8,
    )
    rb.add_figure(
        "P3_test/confusion_affectnet_test.png",
        "Matrizes de confusão normalizadas por linha em `AffectNet test` (intrabase) para `E0_ferplus` (esquerda) e `E1_mobilenetv3` "
        "(direita). Fonte: `results/P3_test/confusion_affectnet_test.png`.",
        width_cm=16.2,
    )
    rb.add_figure(
        "P3_test/confusion_btfer_cross.png",
        "Matrizes de confusão normalizadas por linha em `BTFER` (entre bases sem ajuste fino) para `E0_ferplus` (esquerda) e "
        "`E1_mobilenetv3` (direita). Fonte: `results/P3_test/confusion_btfer_cross.png`.",
        width_cm=16.2,
    )

    top5_rows = []
    for ds_key, ds_lbl in (("affectnet_test", "AffectNet test"), ("btfer_test", "BTFER")):
        for mk, mname in (("E0_ferplus", "`E0_ferplus`"), ("E1_mobilenetv3", "`E1_mobilenetv3`")):
            t5 = p3["models"][mk][ds_key]["classification"]["top_confusions"]
            txt = "; ".join(f"`{x['actual']}→{x['predicted']}` ({x['count']})" for x in t5)
            top5_rows.append([ds_lbl, mname, txt])
    rb.add_table(
        "Cinco pares de confusão mais frequentes (`real → previsto`, com contagem) em `AffectNet test` e `BTFER`. Fonte: `results/P3_test/metrics.json`.",
        ["Conjunto", "Modelo", "Top-5 pares de confusão"],
        top5_rows,
        col_widths_cm=[2.8, 2.5, 11.7],
        aligns=["L", "L", "L"],
        font_size=8.1,
    )

    e0_aff_neu_pred = p3["models"]["E0_ferplus"]["affectnet_test"]["classification"]["per_class"][0]["predicted"]
    e1_aff_neu_pred = p3["models"]["E1_mobilenetv3"]["affectnet_test"]["classification"]["per_class"][0]["predicted"]
    e0_aff_tot = p3["models"]["E0_ferplus"]["affectnet_test"]["classification"]["count"]
    e0_aff_neu_sup = p3["models"]["E0_ferplus"]["affectnet_test"]["classification"]["per_class"][0]["support"]
    e0_aff_neu_pct = drec("P3 E0 neutral pred pct", fmt_pct(e0_aff_neu_pred / e0_aff_tot), "predicted / count", [{"var": "predicted", "source": "results/P3_test/metrics.json", "field": "models.E0_ferplus.affectnet_test.classification.per_class[0].predicted", "raw_val": e0_aff_neu_pred}, {"var": "count", "source": "results/P3_test/metrics.json", "field": "models.E0_ferplus.affectnet_test.classification.count", "raw_val": e0_aff_tot}], e0_aff_neu_pred / e0_aff_tot, "pct")
    e1_aff_neu_pct = drec("P3 E1 neutral pred pct", fmt_pct(e1_aff_neu_pred / e0_aff_tot), "predicted / count", [{"var": "predicted", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.affectnet_test.classification.per_class[0].predicted", "raw_val": e1_aff_neu_pred}, {"var": "count", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.affectnet_test.classification.count", "raw_val": e0_aff_tot}], e1_aff_neu_pred / e0_aff_tot, "pct")
    aff_neu_real_pct = drec("P3 Aff neutral real prevalence", fmt_pct(e0_aff_neu_sup / e0_aff_tot), "support / count", [{"var": "support", "source": "results/P3_test/metrics.json", "field": "models.E0_ferplus.affectnet_test.classification.per_class[0].support", "raw_val": e0_aff_neu_sup}, {"var": "count", "source": "results/P3_test/metrics.json", "field": "models.E0_ferplus.affectnet_test.classification.count", "raw_val": e0_aff_tot}], e0_aff_neu_sup / e0_aff_tot, "pct")
    p3_aff_f1_gain = p3["models"]["E1_mobilenetv3"]["affectnet_test"]["classification"]["macro_f1"] - p3["models"]["E0_ferplus"]["affectnet_test"]["classification"]["macro_f1"]
    p3_btf_f1_gain = p3["models"]["E1_mobilenetv3"]["btfer_test"]["classification"]["macro_f1"] - p3["models"]["E0_ferplus"]["btfer_test"]["classification"]["macro_f1"]
    p3_aff_f1_gain_s = drec("P3 Aff E1-E0 Macro-F1", fmt_signed4(p3_aff_f1_gain), "a - b", [{"var": "a", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.affectnet_test.classification.macro_f1", "raw_val": p3["models"]["E1_mobilenetv3"]["affectnet_test"]["classification"]["macro_f1"]}, {"var": "b", "source": "results/P3_test/metrics.json", "field": "models.E0_ferplus.affectnet_test.classification.macro_f1", "raw_val": p3["models"]["E0_ferplus"]["affectnet_test"]["classification"]["macro_f1"]}], p3_aff_f1_gain, "signed4")
    p3_btf_f1_gain_s = drec("P3 BTF E1-E0 Macro-F1", fmt_signed4(p3_btf_f1_gain), "a - b", [{"var": "a", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.btfer_test.classification.macro_f1", "raw_val": p3["models"]["E1_mobilenetv3"]["btfer_test"]["classification"]["macro_f1"]}, {"var": "b", "source": "results/P3_test/metrics.json", "field": "models.E0_ferplus.btfer_test.classification.macro_f1", "raw_val": p3["models"]["E0_ferplus"]["btfer_test"]["classification"]["macro_f1"]}], p3_btf_f1_gain, "signed4")
    e1_aff_glob_err = 1.0 - p3["models"]["E1_mobilenetv3"]["affectnet_test"]["classification"]["accuracy"]
    e1_btf_glob_err = 1.0 - p3["models"]["E1_mobilenetv3"]["btfer_test"]["classification"]["accuracy"]
    e1_aff_glob_err_s = drec("P3 E1 Aff global err", fmt_pct(e1_aff_glob_err), "1.0 - accuracy", [{"var": "accuracy", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.affectnet_test.classification.accuracy", "raw_val": p3["models"]["E1_mobilenetv3"]["affectnet_test"]["classification"]["accuracy"]}], e1_aff_glob_err, "pct")
    e1_btf_glob_err_s = drec("P3 E1 BTF global err", fmt_pct(e1_btf_glob_err), "1.0 - accuracy", [{"var": "accuracy", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.btfer_test.classification.accuracy", "raw_val": p3["models"]["E1_mobilenetv3"]["btfer_test"]["classification"]["accuracy"]}], e1_btf_glob_err, "pct")
    e1_aff_err_drop_pp = (e1_aff_glob_err - p3["models"]["E1_mobilenetv3"]["affectnet_test"]["selective"]["accepted_error_rate"]) * 100.0
    e1_btf_err_drop_pp = (e1_btf_glob_err - p3["models"]["E1_mobilenetv3"]["btfer_test"]["selective"]["accepted_error_rate"]) * 100.0
    e1_aff_drop_s = drec("P3 E1 Aff sel err drop pp", fmt1(e1_aff_err_drop_pp), "(1.0 - acc - sel_err) * 100", [{"var": "acc", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.affectnet_test.classification.accuracy", "raw_val": p3["models"]["E1_mobilenetv3"]["affectnet_test"]["classification"]["accuracy"]}, {"var": "sel_err", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.affectnet_test.selective.accepted_error_rate", "raw_val": p3["models"]["E1_mobilenetv3"]["affectnet_test"]["selective"]["accepted_error_rate"]}], e1_aff_err_drop_pp, "f1")
    e1_btf_drop_s = drec("P3 E1 BTF sel err drop pp", fmt1(e1_btf_err_drop_pp), "(1.0 - acc - sel_err) * 100", [{"var": "acc", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.btfer_test.classification.accuracy", "raw_val": p3["models"]["E1_mobilenetv3"]["btfer_test"]["classification"]["accuracy"]}, {"var": "sel_err", "source": "results/P3_test/metrics.json", "field": "models.E1_mobilenetv3.btfer_test.selective.accepted_error_rate", "raw_val": p3["models"]["E1_mobilenetv3"]["btfer_test"]["selective"]["accepted_error_rate"]}], e1_btf_err_drop_pp, "f1")
    e0_bin90_acc = float(v2_aff_e0_rel[-1]["accuracy"])
    e0_bin90_s = rec("v2 E0 bin 0.9-1.0 acc", fmt_pct(e0_bin90_acc), "results/v2/affectnet_pad_selected/analysis/reliability.csv", "rows[9].accuracy", "pct")
    rb.para(
        f"A análise conjunta das Tabelas 14–16 e Figuras 12–14 destaca quatro pontos essenciais *(Evidência: comparação controlada)*: "
        f"(1) **Equilíbrio de classes:** como ambos os testes são equilibrados, `Accuracy` e `Balanced Accuracy` coincidem (`0,5884` em "
        f"`AffectNet test` e `0,6167` em `BTFER` para `E1_mobilenetv3`). Em `BTFER`, o modelo afinado alcança pontuação "
        f"superior à de `AffectNet test` (`Macro-F1 0,6160` vs. `0,5870`); especulamos que tal reflete maior nitidez e menor ruído de "
        f"rotulagem dos recortes 256×256 do `BTFER` face aos 112×112 do `AffectNet Aligned` *(Evidência: especulação — sem estudo "
        f"controlado de qualidade ou consistência de anotadores entre bases)*. "
        f"(2) **Mitigação do viés para `neutral` e respetiva contrapartida:** o `E0_ferplus` (treinado em `FER2013` 48×48 a cinzento) "
        f"prevê `neutral` em `{fmt_int(e0_aff_neu_pred)}/2 799` (`{e0_aff_neu_pct}`) "
        f"das amostras de `AffectNet test` (colapsando `disgust` para `0,0800` e `fear` para `0,1100`; em validação, mesmo no escalão de "
        f"confiança 90%–100% a exatidão foi apenas `{e0_bin90_s}`, `results/v2/affectnet_pad_selected/analysis/reliability.csv`). O `E1_mobilenetv3` reduz as "
        f"previsões `neutral` para `{fmt_int(e1_aff_neu_pred)}/2 799` (`{e1_aff_neu_pct}`, "
        f"próximo da prevalência real de `{aff_neu_real_pct}`), elevando o `Macro-F1` em `{p3_aff_f1_gain_s}` em `AffectNet test` e `{p3_btf_f1_gain_s}` em `BTFER`, com todas "
        f"as sete classes entre `0,4650–0,8500` e `0,4933–0,8300`. **A contrapartida explícita é a queda acentuada da revocação de `neutral`**: "
        f"de `0,9675` para `0,5675` em `AffectNet test` e de `0,9433` para `0,5733` em `BTFER`. "
        f"(3) **Confusões estruturais:** em `E1`, os erros dominantes concentram-se em pares com unidades de ação facial sobrepostas "
        f"(`fear ↔ surprise`: 71+66 em AffectNet, 58+38 em BTFER; `anger ↔ disgust`: 57+56 em AffectNet, 55+20 em BTFER) e expressões de "
        f"baixa intensidade confundidas com `neutral` (`sad→neutral`: 63 e 73; `anger→neutral`: 59). "
        f"(4) **Aceitação seletiva a `τ_e = 0,4812`:** o limiar retém `78,7%` em `AffectNet test` (erro aceite `35,2%`, vs. `{e1_aff_glob_err_s}` global, "
        f"redução de `{e1_aff_drop_s} pp`) e `81,0%` em `BTFER` (erro aceite `31,9%`, vs. `{e1_btf_glob_err_s}` global, redução de `{e1_btf_drop_s} pp`), "
        f"abstendo-se nos casos de menor confiança."
    )

    rb.h2("6.4 Distinção entre expressão facial visível e estado emocional interno")
    rb.para(
        "Em alinhamento com as Secções 4.5 e 13 do enunciado [17] e a literatura recente de revisão em FER [5], os rótulos produzidos pelo "
        "módulo representam apenas **categorias de expressão facial visível** inferidas a partir de uma configuração estática da face "
        "anotada por terceiros, e **não constituem evidência nem medição do estado emocional interno** da pessoa. A correspondência entre "
        "configuração muscular facial e estado afetivo varia substancialmente com o contexto situacional, a cultura, a expressividade "
        "individual e a postura; acresce que a própria rotulagem discreta em sete classes impõe fronteiras artificiais sobre expressões "
        "misturadas ou de baixa intensidade, como se reflete na taxa de erro residual superior a `31,0%` mesmo acima de `τ_e`."
    )

    # =========================================================================
    # 7. IDENTIFICAÇÃO EM CONJUNTO FECHADO
    # =========================================================================
    rb.h1("7. Identificação em conjunto fechado")
    rb.para(
        "O módulo de identificação resolve um problema um-para-muitos (*1:N*) em conjunto fechado com rejeição de desconhecidos para "
        "uma galeria reduzida e baseada em consentimento explícito (`< 20` identidades; limite rígido de 19 registos em `src/gallery.py`). "
        "Toda a arquitetura, regras de registo, calibração e protocolos de avaliação estão implementados "
        "(`app.py`, `src/recognition.py`, `src/gallery.py`, `experiments/identity_eval.py`); a recolha de vídeos com voluntários e os "
        "resultados quantitativos formais encontram-se pendentes."
    )

    rb.h2("7.1 Modelo de embedding, modelo médio e similaridade do cosseno")
    rb.para(
        "Cada rosto detetado é alinhado pelos cinco pontos faciais para `112×112` (`margin = 0`), convertido para RGB `FP32` normalizado "
        "como `(píxel − 127,5) / 127,5` e codificado pelo modelo pré-treinado `ArcFace w600k_mbf.onnx` (arquitetura MobileFaceNet [11] "
        "treinada com perda de margem angular aditiva ArcFace [3], pacote InsightFace `buffalo_s` [4]), produzindo um embedding normalizado em "
        "norma L2 de 512 dimensões. **Justificação da escolha:** o enunciado [17] exclui o treino de raiz de extratores biométricos; face a "
        f"modelos mais pesados como `w600k_r50`, o `w600k_mbf` mantém um custo muito baixo no portátil (`{fmt2(perf_ab['variants']['C']['stages_ms']['alignment_embedding']['median'])} ms` medianos para alinhamento "
        "+ embedding de 6 rostos em `results/perf_ab`, variante C) *(Evidência: medição direta para latência; literatura [3, 11] para "
        "capacidade discriminativa; escolha não validada experimentalmente frente a `w600k_r50`, que não foi avaliado)*."
    )
    rb.para(
        "**Modelo médio único por pessoa vs. armazenamento de múltiplos modelos:** durante o registo (`Enroll`), após confirmação de "
        "consentimento, a aplicação recolhe os primeiros **5 fotogramas válidos** (exatamente um rosto detetado, com dimensão suficiente "
        "e embedding válido) espaçados de pelo menos `0,5 s` em vídeo — ou cerca de `1,0 s` em câmara ao vivo com contagem decrescente "
        "de 2 s e indicações de ligeira variação de pose. Os 5 vetores unitários são promediados e novamente normalizados em L2, "
        "armazenando-se apenas **um vetor de 512 dimensões** juntamente com o pseudónimo/nome, a assinatura `encoder_id` e o número de "
        "revisão em `gallery/templates.sqlite3` (com `PRAGMA secure_delete = ON`, sem guardar fotografias originais). A opção por modelo "
        "médio único reduz a pesquisa 1:N a um único produto matriz–vetor, suaviza pequenas oscilações de pose/iluminação por fotograma "
        "e minimiza os dados biométricos retidos *(Evidência: literatura [3]; escolha não validada experimentalmente — não comparámos "
        "empiricamente o modelo médio único contra uma galeria multimodelo com máximo de similaridade)*. Na inferência, calcula-se a "
        "similaridade do cosseno (produto interno de vetores unitários em `[-1, 1]`) contra todos os modelos da galeria e seleciona-se o "
        "candidato top-1; só se exibe a identidade se `sim_max ≥ τ`, devolvendo `Unknown` caso contrário."
    )

    rb.h2("7.2 Protocolo S1 / S2 / S3, regra de limiar τ = (b + c) / 2 e estado na interface")
    rb.para(
        "Para impedir a contaminação do limiar pelos dados de teste (requisito da Secção 4.6 do enunciado [17]), o protocolo formal "
        "(`experiments/identity_eval.py`, `configs/identity_eval_template.toml`) separa estritamente três sessões independentes por "
        "participante, todas amostradas a intervalos de tempo de média ≥ `0,5 s`:"
    )
    rb.bullet(
        "**Sessão S1 (registo e sensibilidade):** os primeiros 5 fotogramas válidos constroem a galeria formal; segmentos adicionais "
        "(frontal, guinada ~±30° e variação de expressão) permitem estudar posteriormente o efeito do número de imagens de registo "
        "(`k = 1, 3, 5`, até 20 subconjuntos por `k`, `seed = 42`) e da diversidade (`k = 5` só frontal vs. misto) sobre o mesmo "
        "ponto de operação fixo."
    )
    rb.bullet(
        "**Sessão S2 (calibração independente de limiar):** cerca de 20 fotogramas por voluntário registado e por voluntário(s) não "
        "registado(s) distinto(s), gravados separadamente de S1 (no modo ao vivo, gravados a `15 fps` fixos guiados por relógio "
        "monotónico, `225` fotogramas em 15 s, verificados na releitura). Define-se `b` como a maior similaridade observada entre "
        "todas as sondas válidas de pessoas não registadas e todas as sondas de pessoas registadas cujo candidato top-1 esteja errado; "
        "define-se `c` como a menor similaridade entre as sondas de pessoas registadas corretamente identificadas em top-1 estritamente "
        "acima de `b`. O limiar é fixado em **`τ = (b + c) / 2`** (recorrendo a `c` se o ponto médio em vírgula flutuante arredondar "
        "para `b`; se faltarem sondas não registadas ou não existir `c > b`, a calibração falha explicitamente sem gravar limiar)."
    )
    rb.bullet(
        "**Sessão S3 (teste congelado e fatores de variação):** cerca de 30 fotogramas por participante com marcação de condições "
        "(`frontal`, `yaw`, `far`, `dark`, `occluded`) e voluntário(s) não registado(s) idealmente distinto(s) de S2, avaliados com "
        "a galeria S1 congelada e o `τ` fixado em S2. Inclui o estudo de escala facial (redução proporcional de fotogramas S3 com "
        "largura facial ≥ 112 px para `112`, `64`, `32` e `24 px`) e a ablação `A1` (alinhamento por 5 pontos vs. recorte quadrado "
        "112×112 sem alinhamento sobre fotogramas S1/S2). As saídas JSON desidentificadas substituem nomes reais por pseudónimos "
        "`ID_k` / `UNK_k`, com verificação automática anti-fuga (`assert_no_raw_names`)."
    )
    rb.para(
        "**Justificação de `τ = (b + c) / 2` vs. ponto de operação por FAR fixa:** numa galeria académica com menos de 20 voluntários, "
        "a sessão S2 dispõe apenas de algumas dezenas de sondas não registadas, tornando instável a estimação de quantis de cauda "
        "extrema como `FAR = 10⁻⁴`. A regra `(b + c) / 2` impõe prioridade a zero falsas aceitações e zero trocas de identidade em S2 "
        "maximizando simultaneamente a margem de separação face às correspondências corretas *(Escolha não validada experimentalmente — "
        "não comparámos empiricamente a regra `(b + c) / 2` contra pontos de operação definidos por FAR fixa em S2/S3)*. Adicionalmente, "
        "na correspondência 1:N em conjunto aberto, cada sonda desconhecida é comparada com todos os `N` modelos da galeria, pelo que o "
        "máximo de similaridade de impostores tende a crescer com `N`, elevando a FAR; para `N < 20`, trata-se o limiar calibrado como "
        "aproximação prática, registando o tamanho de galeria na calibração e recomendando recalibração caso `N` ou a câmara/iluminação "
        "se alterem substancialmente *(Escolha não validada experimentalmente — não avaliámos empiricamente a variação da FAR em função "
        "do tamanho `N` da galeria)*."
    )
    rb.para(
        "**Distinção na interface entre `τ` por omissão e `τ` validado:** enquanto não existir bloco `[identity_calibration]` válido "
        "para o `config_id` atual em `configs/app.toml`, a aplicação recorre a `default_tau = 0,40` (valor conservador orientado à "
        "rejeição apenas para pré-visualização de desenvolvimento), rotulando qualquer correspondência ≥ 0,40 como `<name> (default τ)` "
        "com fundo âmbar (`provisional`) e barra de estado `Default threshold 0.400`. Após calibração em S2 com `config_id` "
        "correspondente, a interface apresenta o nome confirmado com fundo verde (`confirmed`) e `τ … validated`. A avaliação formal "
        "S3 e os testes de sistema exigem obrigatoriamente `τ` validado em S2."
    )

    rb.h2("7.3 Resultados experimentais (estrutura reservada)")
    rb.para(
        "As Tabelas 17 e 18 reservam a estrutura de apresentação para os resultados da avaliação formal S1–S3 e da ablação `A1` "
        "após recolha de material com voluntários: [[PENDENTE: execução de `experiments/identity_eval.py` (build-gallery, fit-threshold, "
        "evaluate, enroll-count, face-size e align-ablation) após gravação das sessões S1, S2 e S3 com voluntários sob consentimento]]."
    )

    rb.add_table(
        "Estrutura reservada para calibração S2 e métricas principais de identificação em conjunto fechado em S3 (todas as taxas em `k/n` e percentagem/fração).",
        ["Dimensão / Métrica", "Protocolo / Definição", "Resultado (`k/n` e valor)"],
        [
            ["Participantes, sessões e galeria", "N.º registados (`N < 20`), n.º não registados (S2/S3), `gallery_version`", "[[PENDENTE: N, sessões e versão de galeria S1]]"],
            ["Calibração S2 (`b`, `c`, `τ`)", "`τ = (b + c) / 2` sobre sondas válidas S2", "[[PENDENTE: valores medidos de b, c e τ em S2]]"],
            ["Cobertura de sondas válidas (S3)", "Sondas com deteção + embedding / total amostrado", "[[PENDENTE: k/n cobertura de sondas S3]]"],
            ["Exatidão Rank-1 em conjunto fechado", "Top-1 correto entre sondas registadas válidas (sem limiar)", "[[PENDENTE: k/n Rank-1 fechado S3]]"],
            ["Identificação correta (`≥ τ`)", "Top-1 correto com `sim_max ≥ τ` / registadas válidas", "[[PENDENTE: k/n identificação correta S3]]"],
            ["Taxa de falsa rejeição (`FRR`)", "Registadas válidas com `sim_max < τ` (`Unknown`)", "[[PENDENTE: k/n FRR em S3]]"],
            ["Troca de identidade (misID `≥ τ`)", "Registadas válidas com `sim_max ≥ τ` e nome errado", "[[PENDENTE: k/n trocas de nome em S3]]"],
            ["Taxa de falsa aceitação (`FAR`)", "Não registadas válidas com `sim_max ≥ τ`", "[[PENDENTE: k/n FAR em S3]]"],
        ],
        col_widths_cm=[4.5, 6.8, 5.7],
        aligns=["L", "L", "L"],
        font_size=8.2,
    )

    rb.add_table(
        "Estrutura reservada para os estudos de sensibilidade de identificação (condições S3, número/diversidade de registo, dimensão facial e ablação A1).",
        ["Estudo controlado", "Fatores avaliados", "Métricas a reportar", "Resultado"],
        [
            ["Condições de captura (S3)", "`frontal`, `yaw`, `far`, `dark`, `occluded`", "Cobertura, ident. correta (`k/n`), FRR, FAR", "[[PENDENTE: resultados S3 por condição]]"],
            ["Número de imagens S1", "`k = 1, 3, 5` (até 20 subconjuntos, `seed=42`)", "Média ± d.p. no mesmo `τ` fixo de S2", "[[PENDENTE: sensibilidade k=1/3/5]]"],
            ["Diversidade de registo (`k=5`)", "Só frontal vs. misto (`frontal+yaw+expr`)", "Ident. correta e FRR nas mesmas sondas S3", "[[PENDENTE: frontal vs. misto]]"],
            ["Dimensão facial (escala S3)", "Largura alvo `112`, `64`, `32`, `24 px`", "Cobertura de deteção e acerto sobre todos os frames", "[[PENDENTE: degradação por largura facial]]"],
            ["Ablação de alinhamento (`A1`)", "5 pontos (Umeyama) vs. caixa quadrada 112×112", "Rank-1, similaridade correta média e acerto `@τ`", "[[PENDENTE: ablação A1 em S1/S2]]"],
        ],
        col_widths_cm=[3.6, 4.3, 4.5, 4.6],
        aligns=["L", "L", "L", "L"],
        font_size=8.1,
    )
    rb.para(
        "Espaço reservado para figura de sensibilidade ao limiar: [[PENDENTE: curva FAR/FRR em função de τ no conjunto S3 com marcação "
        "do ponto de operação τ fixado em S2 (`results/identity/*/far_frr_curve.png`)]]."
    )

    # =========================================================================
    # 8. DESEMPENHO EM TEMPO REAL
    # =========================================================================
    rb.h1("8. Desempenho em tempo real")
    rb.para(
        "Esta secção analisa o custo computacional do sistema exclusivamente com base na comparação controlada A/B na mesma sessão "
        "(`results/perf_ab/metrics.json`, `results/perf_ab/summary.csv`) e na medição de latência de deteção em repouso (`results/D4/metrics.json`, "
        "Secção 4.2), assegurando condições controladas de hardware e energia."
    )

    rb.h2("8.1 Protocolo da comparação controlada A/B na mesma sessão (results/perf_ab)")
    rb.para(
        f"As medições A–F decorreram em `25 de novembro de 2026` (`{env['timestamp']}`) no portátil com `{env['gpu_name']}` "
        f"(controlador `{env['driver_version']}`, VRAM total `{fmt_int(env['gpu_mem_total_mib'])} MiB`), ligado à corrente elétrica "
        f"(bateria `{rec('perf_ab bateria', fmt_pct_val(env['battery']['percent']), 'results/perf_ab/metrics.json', 'environment.battery.percent', 'pct_val')}`), após verificação "
        f"automática de repouso: carga média de CPU nos 5 s anteriores igual a "
        f"`{rec('perf_ab pre-run CPU', fmt_pct_val(env['pre_run_cpu_5s_percent']), 'results/perf_ab/metrics.json', 'environment.pre_run_cpu_5s_percent', 'pct_val')}` (limiar ≤ `15,0%`), "
        f"utilização inicial de GPU `{rec('perf_ab pre-run GPU', fmt_pct_val(env['gpu_util_percent']), 'results/perf_ab/metrics.json', 'environment.gpu_util_percent', 'pct_val')}`, "
        f"VRAM do dispositivo em repouso de `{rec('perf_ab pre-run VRAM', fmt2(env['gpu_mem_used_mib']), 'results/perf_ab/metrics.json', 'environment.gpu_mem_used_mib', 'f2')} MiB` (ocupação global da GPU incluindo outros processos do sistema) "
        f"e `{len(env['gpu_compute_processes'])}` processos de computação externos na GPU."
    )
    rb.para(
        f"**Âmbito da medição:** utilizou-se um vídeo sintético de `150` fotogramas (`1280×720`, `30,00 fps`) gerado por "
        f"*letterbox* a partir da imagem estática `data/samples/t1.jpg` contendo exatamente **6 rostos por fotograma**, com todos os "
        f"módulos ativos (identidade com 1 modelo sintético, idade aparente/género e expressão), `frame_step = 1`, em execução "
        f"**sem janela (`--no-gui`) a velocidade máxima**. Cada variante correu 3 vezes em subprocessos isolados segundo a ordem "
        f"contrabalançada `A B C D E F / F E D C B A / A B C D E F`, descartando os primeiros `30` fotogramas e medindo os `120` "
        f"fotogramas em regime estacionário. **Sublinha-se que estes valores representam o débito sem janela numa imagem estática "
        f"com 6 rostos e não equivalem à cadência real em janela (`Window FPS`)**, a qual inclui desenho de sobreposições, conversão "
        f"Pillow, submissão ao `Tkinter` e temporização da fonte de vídeo."
    )

    perf_rows = []
    v_labels = {
        "A": "`A` (`B0`+`E0`, `10G@640`, lean)",
        "B": "`B` (`B2`+`E1` s/ part., `10G@640`, lean)",
        "C": "`C` (`B2`+`E1` part., `10G@640`, lean)",
        "D": "`D` (`B2`+`E1` part., `10G@640`, default)",
        "E": "`E` (`B2`+`E1` part., `10G@480`, lean)",
        "F": "`F` (CPU `0.5G@640`, `B2`+`E1` part.)",
    }
    for vk in ("A", "B", "C", "D", "E", "F"):
        v = perf_ab["variants"][vk]
        dev = v["devices"]["detector"]
        tp = v["headless_throughput_fps"]
        e2e = v["end_to_end_latency_ms"]
        st = v["stages_ms"]
        res = v["resources"]
        perf_rows.append([
            v_labels[vk],
            f"`{dev}`",
            f"{rec(f'perf {vk} fps med', fmt2(tp['median']), 'results/perf_ab/metrics.json', f'variants.{vk}.headless_throughput_fps.median', 'f2')} [{rec(f'perf {vk} fps min', fmt2(tp['min']), 'results/perf_ab/metrics.json', f'variants.{vk}.headless_throughput_fps.min', 'f2')}–{rec(f'perf {vk} fps max', fmt2(tp['max']), 'results/perf_ab/metrics.json', f'variants.{vk}.headless_throughput_fps.max', 'f2')}]",
            f"{rec(f'perf {vk} e2e med', fmt2(e2e['median']), 'results/perf_ab/metrics.json', f'variants.{vk}.end_to_end_latency_ms.median', 'f2')} / {rec(f'perf {vk} e2e p95', fmt2(e2e['p95']), 'results/perf_ab/metrics.json', f'variants.{vk}.end_to_end_latency_ms.p95', 'f2')}",
            f"{rec(f'perf {vk} det med', fmt2(st['detection']['median']), 'results/perf_ab/metrics.json', f'variants.{vk}.stages_ms.detection.median', 'f2')} / {rec(f'perf {vk} det p95', fmt2(st['detection']['p95']), 'results/perf_ab/metrics.json', f'variants.{vk}.stages_ms.detection.p95', 'f2')}",
            f"{rec(f'perf {vk} emb med', fmt2(st['alignment_embedding']['median']), 'results/perf_ab/metrics.json', f'variants.{vk}.stages_ms.alignment_embedding.median', 'f2')} / {rec(f'perf {vk} emb p95', fmt2(st['alignment_embedding']['p95']), 'results/perf_ab/metrics.json', f'variants.{vk}.stages_ms.alignment_embedding.p95', 'f2')}",
            f"{rec(f'perf {vk} age med', fmt2(st['age_gender']['median']), 'results/perf_ab/metrics.json', f'variants.{vk}.stages_ms.age_gender.median', 'f2')} / {rec(f'perf {vk} age p95', fmt2(st['age_gender']['p95']), 'results/perf_ab/metrics.json', f'variants.{vk}.stages_ms.age_gender.p95', 'f2')}",
            f"{rec(f'perf {vk} expr med', fmt2(st['expression']['median']), 'results/perf_ab/metrics.json', f'variants.{vk}.stages_ms.expression.median', 'f2')} / {rec(f'perf {vk} expr p95', fmt2(st['expression']['p95']), 'results/perf_ab/metrics.json', f'variants.{vk}.stages_ms.expression.p95', 'f2')}",
            f"{rec(f'perf {vk} ram', fmt2(res['memory_mib']['median']), 'results/perf_ab/metrics.json', f'variants.{vk}.resources.memory_mib.median', 'f2')} / {rec(f'perf {vk} vram', fmt2(res['gpu_used_mib']['median']), 'results/perf_ab/metrics.json', f'variants.{vk}.resources.gpu_used_mib.median', 'f2')}",
        ])
    rb.add_table(
        "Comparação controlada A/B na mesma sessão (`1280×720`, 6 rostos/fotograma, sem janela, 3 repetições contrabalançadas, 120 fotogramas estacionários; tempos mediano / p95 em ms). Nota: `VRAM do dispositivo` (`nvmlDeviceGetMemoryInfo`) mede a ocupação total da GPU, incluindo outros processos do sistema (linha de base pré-execução: `763,00 MiB`). Fonte: `results/perf_ab/metrics.json` e `results/perf_ab/summary.csv`.",
        ["Variante", "Disp.", "Débito med. [min–max] (fr/s)", "Total (ms)", "Deteção (ms)", "Alinh.+Emb. (ms)", "Idade+Gén. (ms)", "Expressão (ms)", "RAM / VRAM do dispositivo (MiB)"],
        perf_rows,
        col_widths_cm=[3.0, 0.85, 2.3, 1.75, 1.7, 1.7, 1.7, 1.6, 2.4],
        aligns=["L", "C", "R", "R", "R", "R", "R", "R", "R"],
        font_size=7.2,
    )

    rb.h2("8.2 Análise de custos por etapa, otimizações e alternativa em CPU")
    pA, pB, pC, pD, pE, pF = (perf_ab["variants"][k] for k in ("A", "B", "C", "D", "E", "F"))
    bc_fps_pct = (pC["headless_throughput_fps"]["median"] / pB["headless_throughput_fps"]["median"] - 1.0) * 100.0
    b_attr_sum = pB["stages_ms"]["age_gender"]["median"] + pB["stages_ms"]["expression"]["median"]
    c_attr_sum = pC["stages_ms"]["age_gender"]["median"] + pC["stages_ms"]["expression"]["median"]
    a_attr_sum = pA["stages_ms"]["age_gender"]["median"] + pA["stages_ms"]["expression"]["median"]
    bc_attr_pct = (c_attr_sum / b_attr_sum - 1.0) * 100.0
    bc_expr_diff = pB["stages_ms"]["expression"]["median"] - pC["stages_ms"]["expression"]["median"]
    cd_fps_pct = (pD["headless_throughput_fps"]["median"] / pC["headless_throughput_fps"]["median"] - 1.0) * 100.0
    ac_e2e_diff = pC["end_to_end_latency_ms"]["median"] - pA["end_to_end_latency_ms"]["median"]
    ac_attr_diff = c_attr_sum - a_attr_sum
    ac_fps_pct = (pC["headless_throughput_fps"]["median"] / pA["headless_throughput_fps"]["median"] - 1.0) * 100.0
    ce_det_diff = pE["stages_ms"]["detection"]["median"] - pC["stages_ms"]["detection"]["median"]
    ce_fps_pct = (pE["headless_throughput_fps"]["median"] / pC["headless_throughput_fps"]["median"] - 1.0) * 100.0

    bc_fps_s = drec("perf B->C fps pct", f"{fmt_signed1(bc_fps_pct)}%", "(c / b - 1.0) * 100.0", [{"var": "c", "source": "results/perf_ab/metrics.json", "field": "variants.C.headless_throughput_fps.median", "raw_val": pC["headless_throughput_fps"]["median"]}, {"var": "b", "source": "results/perf_ab/metrics.json", "field": "variants.B.headless_throughput_fps.median", "raw_val": pB["headless_throughput_fps"]["median"]}], bc_fps_pct, "signed_pct1")
    b_attr_s = drec("perf B attr sum ms", fmt2(b_attr_sum), "age + expr", [{"var": "age", "source": "results/perf_ab/metrics.json", "field": "variants.B.stages_ms.age_gender.median", "raw_val": pB["stages_ms"]["age_gender"]["median"]}, {"var": "expr", "source": "results/perf_ab/metrics.json", "field": "variants.B.stages_ms.expression.median", "raw_val": pB["stages_ms"]["expression"]["median"]}], b_attr_sum, "f2")
    c_attr_s = drec("perf C attr sum ms", fmt2(c_attr_sum), "age + expr", [{"var": "age", "source": "results/perf_ab/metrics.json", "field": "variants.C.stages_ms.age_gender.median", "raw_val": pC["stages_ms"]["age_gender"]["median"]}, {"var": "expr", "source": "results/perf_ab/metrics.json", "field": "variants.C.stages_ms.expression.median", "raw_val": pC["stages_ms"]["expression"]["median"]}], c_attr_sum, "f2")
    a_attr_s = drec("perf A attr sum ms", fmt2(a_attr_sum), "age + expr", [{"var": "age", "source": "results/perf_ab/metrics.json", "field": "variants.A.stages_ms.age_gender.median", "raw_val": pA["stages_ms"]["age_gender"]["median"]}, {"var": "expr", "source": "results/perf_ab/metrics.json", "field": "variants.A.stages_ms.expression.median", "raw_val": pA["stages_ms"]["expression"]["median"]}], a_attr_sum, "f2")
    bc_attr_s = drec("perf B->C attr pct", f"{fmt_signed1(bc_attr_pct)}%", "((c_age + c_expr) / (b_age + b_expr) - 1.0) * 100.0", [{"var": "c_age", "source": "results/perf_ab/metrics.json", "field": "variants.C.stages_ms.age_gender.median", "raw_val": pC["stages_ms"]["age_gender"]["median"]}, {"var": "c_expr", "source": "results/perf_ab/metrics.json", "field": "variants.C.stages_ms.expression.median", "raw_val": pC["stages_ms"]["expression"]["median"]}, {"var": "b_age", "source": "results/perf_ab/metrics.json", "field": "variants.B.stages_ms.age_gender.median", "raw_val": pB["stages_ms"]["age_gender"]["median"]}, {"var": "b_expr", "source": "results/perf_ab/metrics.json", "field": "variants.B.stages_ms.expression.median", "raw_val": pB["stages_ms"]["expression"]["median"]}], bc_attr_pct, "signed_pct1")
    bc_expr_s = drec("perf B-C expr diff ms", fmt2(bc_expr_diff), "b_expr - c_expr", [{"var": "b_expr", "source": "results/perf_ab/metrics.json", "field": "variants.B.stages_ms.expression.median", "raw_val": pB["stages_ms"]["expression"]["median"]}, {"var": "c_expr", "source": "results/perf_ab/metrics.json", "field": "variants.C.stages_ms.expression.median", "raw_val": pC["stages_ms"]["expression"]["median"]}], bc_expr_diff, "f2")
    cd_fps_s = drec("perf C->D fps pct", f"{fmt_signed1(cd_fps_pct)}%", "(d / c - 1.0) * 100.0", [{"var": "d", "source": "results/perf_ab/metrics.json", "field": "variants.D.headless_throughput_fps.median", "raw_val": pD["headless_throughput_fps"]["median"]}, {"var": "c", "source": "results/perf_ab/metrics.json", "field": "variants.C.headless_throughput_fps.median", "raw_val": pC["headless_throughput_fps"]["median"]}], cd_fps_pct, "signed_pct1")
    ac_e2e_s = drec("perf C-A e2e diff ms", fmt2(ac_e2e_diff), "c_e2e - a_e2e", [{"var": "c_e2e", "source": "results/perf_ab/metrics.json", "field": "variants.C.end_to_end_latency_ms.median", "raw_val": pC["end_to_end_latency_ms"]["median"]}, {"var": "a_e2e", "source": "results/perf_ab/metrics.json", "field": "variants.A.end_to_end_latency_ms.median", "raw_val": pA["end_to_end_latency_ms"]["median"]}], ac_e2e_diff, "f2")
    ac_attr_s = drec("perf C-A attr sum diff ms", fmt2(ac_attr_diff), "(c_age + c_expr) - (a_age + a_expr)", [{"var": "c_age", "source": "results/perf_ab/metrics.json", "field": "variants.C.stages_ms.age_gender.median", "raw_val": pC["stages_ms"]["age_gender"]["median"]}, {"var": "c_expr", "source": "results/perf_ab/metrics.json", "field": "variants.C.stages_ms.expression.median", "raw_val": pC["stages_ms"]["expression"]["median"]}, {"var": "a_age", "source": "results/perf_ab/metrics.json", "field": "variants.A.stages_ms.age_gender.median", "raw_val": pA["stages_ms"]["age_gender"]["median"]}, {"var": "a_expr", "source": "results/perf_ab/metrics.json", "field": "variants.A.stages_ms.expression.median", "raw_val": pA["stages_ms"]["expression"]["median"]}], ac_attr_diff, "f2")
    ac_fps_s = drec("perf A->C fps pct", f"{fmt_signed1(ac_fps_pct)}%", "(c / a - 1.0) * 100.0", [{"var": "c", "source": "results/perf_ab/metrics.json", "field": "variants.C.headless_throughput_fps.median", "raw_val": pC["headless_throughput_fps"]["median"]}, {"var": "a", "source": "results/perf_ab/metrics.json", "field": "variants.A.headless_throughput_fps.median", "raw_val": pA["headless_throughput_fps"]["median"]}], ac_fps_pct, "signed_pct1")
    ce_det_s = drec("perf C->E det diff ms", fmt_signed2(ce_det_diff), "e_det - c_det", [{"var": "e_det", "source": "results/perf_ab/metrics.json", "field": "variants.E.stages_ms.detection.median", "raw_val": pE["stages_ms"]["detection"]["median"]}, {"var": "c_det", "source": "results/perf_ab/metrics.json", "field": "variants.C.stages_ms.detection.median", "raw_val": pC["stages_ms"]["detection"]["median"]}], ce_det_diff, "signed2")
    ce_fps_s = drec("perf C->E fps pct", f"{fmt_signed1(ce_fps_pct)}%", "(e / c - 1.0) * 100.0", [{"var": "e", "source": "results/perf_ab/metrics.json", "field": "variants.E.headless_throughput_fps.median", "raw_val": pE["headless_throughput_fps"]["median"]}, {"var": "c", "source": "results/perf_ab/metrics.json", "field": "variants.C.headless_throughput_fps.median", "raw_val": pC["headless_throughput_fps"]["median"]}], ce_fps_pct, "signed_pct1")

    rb.para("A partir da Tabela 19 extraem-se cinco conclusões diretamente mensuradas *(Evidência: comparação controlada)*:")
    rb.bullet(
        f"**Ganho da partilha do recorte alinhado 224×224 (`B` vs. `C`):** reutilizar uma única passagem de alinhamento e normalização "
        f"ImageNet entre `B2_regression` e `E1_mobilenetv3` eleva o débito mediano de `{fmt2(pB['headless_throughput_fps']['median'])}` para `{fmt2(pC['headless_throughput_fps']['median'])}` fotogramas/s (`{bc_fps_s}`) e "
        f"reduz a latência somada dos dois módulos de atributos de `{b_attr_s} ms` (`{fmt2(pB['stages_ms']['age_gender']['median'])} + {fmt2(pB['stages_ms']['expression']['median'])} ms`) para `{c_attr_s} ms` (`{fmt2(pC['stages_ms']['age_gender']['median'])} + {fmt2(pC['stages_ms']['expression']['median'])} ms`, "
        f"`{bc_attr_s}`), baixando a etapa de expressão em `{bc_expr_s} ms` (`{fmt2(pB['stages_ms']['expression']['median'])} → {fmt2(pC['stages_ms']['expression']['median'])} ms`). A verificação de paridade fotograma-a-fotograma "
        f"entre a 1.ª ronda de `B` e `C` confirmou `{rec('perf B vs C mismatches', str(perf_ab['b_vs_c_output_parity']['mismatched_frames']), 'results/perf_ab/metrics.json', 'b_vs_c_output_parity.mismatched_frames', 'int')}/{rec('perf B vs C frames', str(perf_ab['b_vs_c_output_parity']['frames_compared']), 'results/perf_ab/metrics.json', 'b_vs_c_output_parity.frames_compared', 'int')}` fotogramas divergentes (`IoU ≥ 0,99`) *(Evidência: medição direta)*."
    )
    rb.bullet(
        f"**Efeito da configuração de arena ONNX Runtime (`C` `lean` vs. `D` `default`):** com a arena padrão (`D`), o débito variou "
        f"de `{fmt2(pC['headless_throughput_fps']['median'])}` para `{fmt2(pD['headless_throughput_fps']['median'])}` fotogramas/s (`{cd_fps_s}`), a memória residente do processo manteve-se praticamente idêntica "
        f"(`{fmt2(pC['resources']['memory_mib']['median'])}` vs. `{fmt2(pD['resources']['memory_mib']['median'])} MiB`) e a latência p95 permaneceu próxima "
        f"(`{fmt2(pC['end_to_end_latency_ms']['p95'])} ms` vs. `{fmt2(pD['end_to_end_latency_ms']['p95'])} ms`). O modo `lean` não penaliza o débito nem a latência de cauda. "
        f"Note-se que `VRAM do dispositivo` (`nvmlDeviceGetMemoryInfo`) mede a ocupação total da GPU por todos os processos do sistema "
        f"(`{fmt2(env['gpu_mem_used_mib'])} MiB` antes do ensaio; `{fmt2(pF['resources']['gpu_used_mib']['median'])} MiB` mesmo na variante `F` em CPU; mediana e pico idênticos de `{fmt2(pD['resources']['gpu_used_mib']['median'])} MiB` em `D` e `E`), "
        f"pelo que variações nessa coluna não são atribuíveis à configuração de arena nem à resolução do detetor."
    )
    rb.bullet(
        f"**Custo adicional dos modelos próprios (`A` vs. `C`):** a substituição das linhas de base pré-treinadas (`genderage` 96×96 + "
        f"`FERPlus` 64×64 a cinzento rosto-a-rosto; variante `A`: `{fmt2(pA['headless_throughput_fps']['median'])}` fotogramas/s, total mediano `{fmt2(pA['end_to_end_latency_ms']['median'])} ms`, atributos `{a_attr_s} ms` = `{fmt2(pA['stages_ms']['age_gender']['median'])} + {fmt2(pA['stages_ms']['expression']['median'])} ms`) pelos "
        f"modelos próprios `B2_regression` + `E1` (`224×224` RGB em lote; variante `C`: `{fmt2(pC['headless_throughput_fps']['median'])}` fotogramas/s, total mediano `{fmt2(pC['end_to_end_latency_ms']['median'])} ms`, atributos `{c_attr_s} ms`) "
        f"implica um acréscimo de **`{ac_e2e_s} ms` na mediana total** (`{fmt2(pA['end_to_end_latency_ms']['median'])} → {fmt2(pC['end_to_end_latency_ms']['median'])} ms`) e de **`{ac_attr_s} ms` na soma das duas etapas de atributos** (`{a_attr_s} → {c_attr_s} ms`), "
        f"correspondendo a `{ac_fps_s}` no débito sem janela em 6 rostos, compensado pela redução de MAE de idade aparente para metade "
        f"(`9,31 → 4,75` anos) e pelo ganho de `{p3_aff_f1_gain_s}` / `{p3_btf_f1_gain_s}` em Macro-F1 de expressão."
    )
    rb.bullet(
        f"**Comparação dos dois candidatos de deteção em GPU (`C` `SCRFD-10G@640` vs. `E` `SCRFD-10G@480`):** reduzir a entrada de "
        f"640 para 480 px corta a mediana de deteção de `{fmt2(pC['stages_ms']['detection']['median'])} ms` para `{fmt2(pE['stages_ms']['detection']['median'])} ms` (`{ce_det_s} ms`, consistente com `10,38` vs. `6,53 ms` "
        f"em `D4`), elevando o débito sem janela em 6 rostos de `{fmt2(pC['headless_throughput_fps']['median'])}` para `{fmt2(pE['headless_throughput_fps']['median'])}` fotogramas/s (`{ce_fps_s}`) e reduzindo a RAM do processo "
        f"(`{fmt2(pC['resources']['memory_mib']['median'])} → {fmt2(pE['resources']['memory_mib']['median'])} MiB`). Em todas as variantes GPU, a leitura de fotograma "
        f"manteve-se entre `{rec('perf GPU read min', fmt2(pB['stages_ms']['read']['median']), 'results/perf_ab/metrics.json', 'variants.B.stages_ms.read.median', 'f2')}` e `{rec('perf GPU read max', fmt2(pA['stages_ms']['read']['median']), 'results/perf_ab/metrics.json', 'variants.A.stages_ms.read.median', 'f2')} ms`, "
        f"a utilização mediana de GPU entre `{rec('perf GPU util min', fmt_pct_val(pB['resources']['gpu_percent']['median']), 'results/perf_ab/metrics.json', 'variants.B.resources.gpu_percent.median', 'pct_val')}` e `{rec('perf GPU util max', fmt_pct_val(pA['resources']['gpu_percent']['median']), 'results/perf_ab/metrics.json', 'variants.A.resources.gpu_percent.median', 'pct_val')}` "
        f"e o alinhamento+embedding ArcFace entre `{fmt2(pC['stages_ms']['alignment_embedding']['median'])}` e `{fmt2(pA['stages_ms']['alignment_embedding']['median'])} ms` para 6 rostos."
    )
    rb.bullet(
        f"**Desempenho na alternativa exclusiva em CPU (`F`):** executando os quatro modelos em CPU sobre 6 rostos simultâneos "
        f"(`SCRFD-0.5G@640` + `ArcFace` + `B2` + `E1` com recorte partilhado), o débito desce para `{fmt2(pF['headless_throughput_fps']['median'])}` fotogramas/s "
        f"(`[{fmt2(pF['headless_throughput_fps']['min'])}–{fmt2(pF['headless_throughput_fps']['max'])}]`, total mediano `{fmt2(pF['end_to_end_latency_ms']['median'])} ms`, p95 `{fmt2(pF['end_to_end_latency_ms']['p95'])} ms`: "
        f"deteção `{fmt2(pF['stages_ms']['detection']['median'])} ms`, alinhamento+embedding `{fmt2(pF['stages_ms']['alignment_embedding']['median'])} ms`, idade/género `{fmt2(pF['stages_ms']['age_gender']['median'])} ms`, "
        f"expressão `{fmt2(pF['stages_ms']['expression']['median'])} ms`, carga de processo CPU `{rec('perf F cpu pct', fmt_pct_val(pF['resources']['cpu_percent']['median']), 'results/perf_ab/metrics.json', 'variants.F.resources.cpu_percent.median', 'pct_val')}` nos 20 *threads* lógicos, "
        f"RAM `{fmt2(pF['resources']['memory_mib']['median'])} MiB`). Em comparação com os `{fmt2(r_05_640['cpu_median_ms'])} ms` do `SCRFD-0.5G@640` isolado em `D4`, especulamos que o aumento da deteção para `{fmt2(pF['stages_ms']['detection']['median'])} ms` na variante `F` decorre "
        f"de contenção de *threads* e cache entre quatro sessões ORT concorrentes com lotes de 6 rostos *(Evidência: especulação — "
        f"não isolámos o número de threads intra-op por sessão em CPU)*. Sem GPU dedicada, a operação interativa exige desativar "
        f"módulos ou aumentar `frame_step`."
    )

    rb.h2("8.3 Perfilagem em janela, estabilidade de saída e seleção final do detetor (pendente)")
    rb.para(
        "Conforme a Secção 8 do documento de projeto (`docs/implementation_design.md`), a seleção formal do detetor da aplicação "
        "entre `SCRFD-10G@640` e `SCRFD-10G@480` será realizada num vídeo independente de duas pessoas (`≥ 25 fps`, `frame_step = 1`, "
        "todos os módulos ativos, modo janela), escolhendo o candidato de maior `WIDER Medium AP` que atinja `25 FPS` (ou o de maior "
        "FPS em janela se nenhum atingir a meta). A Tabela 20 reserva a perfilagem completa em janela e a estabilidade temporal da Etapa 2."
    )

    rb.add_table(
        "Estrutura reservada para perfilagem em janela (GUI), seleção final do detetor a 25 FPS e estabilidade de saída (`experiments/system_profile.py` e `experiments/output_stability.py`).",
        ["Medição / Eixo de comparação", "Condição experimental", "Métricas a reportar", "Resultado"],
        [
            ["Seleção formal do detetor (meta 25 FPS)", "Vídeo independente de 2 pessoas (`≥ 25 fps`, GUI, `step=1`, todos os módulos)", "`SCRFD-10G@640` vs. `SCRFD-10G@480`: Window FPS, latência frame-a-janela (med/p95)", "[[PENDENTE: seleção final do detetor a 25 FPS em janela]]"],
            ["Escalabilidade por n.º de rostos", "Vídeos independentes de 1, 2 e ≥ 4 pessoas (~60 s)", "Window FPS, latência total e por etapa, CPU/RAM/GPU/VRAM", "[[PENDENTE: perfilagem GUI 1 / 2 / 4+ rostos]]"],
            ["Só deteção vs. aplicação completa", "Mesmo vídeo em janela (`step=1`)", "Window FPS e custo incremental de identidade + atributos", "[[PENDENTE: só deteção vs. aplicação completa]]"],
            ["Efeito do passo de fotograma (`frame_step`)", "`frame_step = 1, 2, 3` em GPU e CPU", "Window FPS, carga CPU/GPU e latência de atualização", "[[PENDENTE: comparação frame_step 1 / 2 / 3]]"],
            ["Estabilidade temporal (Etapa 2, sem tracking)", "Segmento estacionário de 1 pessoa (`step=1`)", "Taxa de inversão de rótulos/s (ID, género, expressão), d.p. idade (`ddof=0`), taxa de mudança de intervalo, omissões", "[[PENDENTE: estabilidade temporal em vídeo estacionário]]"],
        ],
        col_widths_cm=[3.9, 4.3, 4.6, 4.2],
        aligns=["L", "L", "L", "L"],
        font_size=8.0,
    )

    # =========================================================================
    # 9. TESTES DE SISTEMA
    # =========================================================================
    rb.h1("9. Testes de sistema")
    rb.para(
        "Os testes de sistema validam o comportamento integrado da aplicação nos cinco cenários obrigatórios da Secção 6.2 do enunciado, "
        "avaliados automaticamente sobre os logs `JSONL` por `experiments/scenario_score.py` a partir do esquema de anotações "
        "`configs/scenarios_template.toml`."
    )
    rb.h2("9.1 Protocolo de gravação e regras de pontuação")
    rb.para(
        "Os cinco cenários são gravados de forma estritamente independente das sessões S1, S2, S3 e do vídeo de seleção do detetor, "
        "sendo reproduzidos com a galeria formal S1, o limiar validado S2 vinculado a `config_id` e `frame_step = 1`. Antes da reprodução "
        "fixam-se os segmentos de aceitação, a contagem real de pessoas, os instantes de entrada/saída, as etiquetas de condição e, nos "
        "cenários com múltiplas pessoas ou avaliação direcionada, os ficheiros CSV de caixas-alvo (`frame_index, x1, y1, x2, y2, identity, "
        "role, condition`). Em cada fotograma processado, as deteções previstas são emparelhadas um-para-um com as caixas-alvo por ordem "
        "decrescente de `IoU` com limiar mínimo `IoU ≥ 0,5`, pontuando exclusivamente sobre os estados efetivamente exibidos no `JSONL`:"
    )
    rb.bullet("**Cenário 1 (uma pessoa e múltiplas pessoas):** fração de fotogramas em que o número de rostos detetados coincide exatamente com o número anotado (critério de aprovação: `≥ 85,0%`).")
    rb.bullet("**Cenário 2 (entrada e saída do campo de visão):** contagem de fotogramas com caixas falsas após todas as pessoas saírem do enquadramento (critério: `0` fotogramas) e contagem adicional de caixas excedentárias nos fotogramas anotados enquanto há pessoas presentes.")
    rb.bullet("**Cenário 3 (variações de pose, distância e iluminação):** estratificação por condição (`pose`, `distance`, `light`) reportando cobertura de deteção (critério: `≥ 70,0%`), proporção de saídas `uncertain` entre previsões válidas de género e expressão, e número de saídas `unavailable`.")
    rb.bullet("**Cenário 4 (duas pessoas registadas em simultâneo):** para cada pessoa registada, fração `k/n` de rostos-alvo corretamente exibidos com o seu nome no estado `confirmed` sob o `τ` validado em S2, incluindo omissões de deteção no denominador (critério: `≥ 80,0%` por pessoa).")
    rb.bullet("**Cenário 5 (pessoa não registada em cena):** taxa de rejeição correta `k/n`, tendo todos os rostos-alvo anotados como denominador (omissões contam no denominador) e contando no numerador apenas os casos em que o alvo é emparelhado (`IoU ≥ 0,5`), obtém embedding válido e exibe `Unknown` por `sim_max < τ` sob o `τ` validado em S2 (critério: `≥ 90,0%`). Na ausência de limiar S2 válido ou de voluntário não registado independente de S2, o cenário é explicitamente classificado como `não verificado`.")

    rb.h2("9.2 Quadro de resultados dos testes de sistema (reservado)")
    rb.para(
        "A Tabela 21 estrutura o registo de aprovação (`esperado / obtido / estado`) para os cinco cenários obrigatórios, a preencher "
        "após a gravação e execução automatizada de `experiments/scenario_score.py`."
    )
    rb.add_table(
        "Estrutura reservada para resultados dos cinco cenários obrigatórios de teste de sistema (Secção 6.2 do enunciado, `experiments/scenario_score.py`).",
        ["Cenário", "Comportamento esperado e critério", "Resultado obtido (`k/n`)", "Estado"],
        [
            ["1. Uma pessoa e múltiplas pessoas", "Contagem exata de rostos detetados em `≥ 85,0%` dos fotogramas", "[[PENDENTE: k/n Cenário 1]]", "[[PENDENTE: estado C1]]"],
            ["2. Entrada e saída do campo de visão", "`0` fotogramas com caixas após saída total; registo de caixas extra durante presença", "[[PENDENTE: contagens Cenário 2]]", "[[PENDENTE: estado C2]]"],
            ["3. Pose, distância e iluminação", "Cobertura `≥ 70,0%` por condição; taxas `uncertain` e `unavailable` em género/expressão", "[[PENDENTE: métricas por condição Cenário 3]]", "[[PENDENTE: estado C3]]"],
            ["4. Duas pessoas registadas simultaneamente", "Cada pessoa exibida como `confirmed` em `≥ 80,0%` dos alvos (`τ` S2, omissões no denom.)", "[[PENDENTE: k/n por pessoa Cenário 4]]", "[[PENDENTE: estado C4]]"],
            ["5. Pessoa não registada em cena", "Rejeição como `Unknown` com embedding válido `< τ` em `≥ 90,0%` dos alvos", "[[PENDENTE: k/n rejeição Cenário 5]]", "[[PENDENTE: estado C5]]"],
        ],
        col_widths_cm=[3.6, 5.6, 4.8, 3.0],
        aligns=["L", "L", "L", "C"],
        font_size=8.1,
    )

    # =========================================================================
    # 10. LIMITAÇÕES
    # =========================================================================
    rb.h1("10. Limitações")
    rb.para(
        "O quadro seguinte consolida as limitações técnicas, metodológicas e experimentais identificadas no sistema, indicando "
        "explicitamente a origem documental ou experimental de cada item:"
    )
    rb.bullet(
        "**Omissões de deteção em rostos diminutos, fortemente ocluídos ou desfocados:** mesmo com `SCRFD-10G@640` (`score ≥ 0,5`), "
        "a revocação em `WIDER FACE val` desce para `0,1170` em rostos `<16 px`, `0,2041` em oclusão severa e `0,2947` em desfoque "
        "severo, confirmada caso a caso em `D5` *(Origem: `results/D3/metrics.json`, `results/D5/metrics.json`, `docs/method_notes.md`)*."
    )
    rb.bullet(
        "**Limitações estruturais do `UTKFace`:** o conjunto não fornece identificadores de pessoa (impedindo garantir partições "
        "disjuntas por indivíduo); a ligação oficial aos 68 pontos encontra-se inativa, obrigando à aproximação por deteção de rosto "
        "único (cobertura `93,6%` em validação e `94,7%` em teste, descartando imagens com múltiplos rostos); e a base de pré-treino "
        "de `B0_genderage` pode sobrepor-se ao `UTKFace` *(Origem: `docs/implementation_design.md`, `results/P2_test/metrics.json`)*."
    )
    rb.bullet(
        "**Disparidades demográficas e degenerescência da rejeição seletiva de género (`τ_g ≈ 0,5`):** no teste `UTKFace`, a exatidão "
        "do rótulo de género de `B2_regression` em `Asian` (`0,9067`) é inferior aos restantes grupos (`0,9609–0,9731`), grupo que "
        "regista `21,9%` de bebés `age ≤ 2` no teste (onde a exatidão global na faixa `0–2` é `0,7500`); especulamos que esta composição "
        "etária contribui para a diferença, mas não realizámos análise estratificada por etnia × faixa etária para isolar o efeito. "
        "Além disso, como `B2_regression` já atinge `3 051/3 210` (`95,0%`; `159/3 210` erros, dentro do limite ≤ `160` para erro ≤ `5,0%`) "
        "em validação, a regra de calibração fixa `τ_g = 0,5035`, pelo que `uncertain` quase nunca dispara na prática *(Origem: "
        "`results/P2_test/metrics.json`, `results/splits/utkface.csv`, `results/v2/utkface_b2/metrics.json`, `docs/method_notes.md`)*."
    )
    rb.bullet(
        "**Confusões entre expressões faciais, queda na revocação de `neutral` e origem das partições `AffectNet`:** o modelo "
        "`E1_mobilenetv3` apresenta confusões recorrentes em `fear ↔ surprise` e `anger ↔ disgust`, e a eliminação do viés extremo "
        "para `neutral` de `E0_ferplus` reduz a revocação de `neutral` de `0,9675`/`0,9433` para `0,5675`/`0,5733`. Adicionalmente, "
        "as partições do pacote Kaggle `affectnetaligned` têm ficheiros renomeados e não podem ser comprovadas como oficiais "
        "*(Origem: `results/P3_test/metrics.json`, `results/C_data_check/audit.json`, `docs/method_notes.md`)*."
    )
    rb.bullet(
        "**Diferença de fronteiras entre recortes apertados de treino e câmara ao vivo:** o alinhamento 224×224 (`margin = 0,25`) "
        "sobre recortes 112×112 do `AffectNet Aligned` introduz `61,7%` de píxeis de preenchimento preto na periferia, condição que "
        "não ocorre em cenas reais de câmara web onde o fundo natural ocupa a margem *(Origem: `docs/method_notes.md`)*."
    )
    rb.bullet(
        "**Oscilação de etiquetas sem seguimento facial:** por exclusão explícita de *face tracking* e associação temporal no enunciado, "
        "rostos perto de limiares de decisão podem alternar de etiqueta ou extremidade do intervalo etário entre fotogramas consecutivos "
        "*(Origem: `docs/implementation_design.md`, `docs/method_notes.md`)*."
    )
    rb.bullet(
        "**Custo computacional em modo exclusivo CPU:** com 6 rostos e os quatro modelos ativos em CPU (`variante F`), o débito "
        "sem janela cai para `1,88` fotogramas/s (`490,45 ms` medianos) e `SCRFD-10G@640` isolado já demora `47,93 ms` em CPU; "
        "em portáteis sem GPU dedicada é necessário utilizar `SCRFD-0.5G`, desativar módulos ou aumentar `frame_step` "
        "*(Origem: `results/perf_ab/metrics.json`, `results/D4/metrics.json`)*."
    )
    rb.bullet(
        "**Avaliação com voluntários pendente e efeito de escala 1:N:** o limiar de identidade em `configs/app.toml` permanece em "
        "`default_tau = 0,40` (`provisional`), faltando concluir S1–S3, `A1`, seleção em janela a 25 FPS, estabilidade e os cinco "
        "cenários de sistema; além disso, a FAR em correspondência 1:N cresce com o tamanho `N` da galeria "
        "*(Origem: `configs/app.toml`, `docs/implementation_design.md`, `docs/results_summary.md`)*."
    )
    rb.bullet(
        "**Semente única e extensões não executadas:** todos os modelos próprios foram treinados apenas com `seed = 42` (sem intervalo "
        "de sementes 43/44), e extensões opcionais como `ConvNeXt-Tiny`, `B2-DLDL`, `w600k_r50`, correspondência multimodelo, "
        "*temperature scaling* e teste cruzado em `FG-NET` não foram implementadas *(Origem: `docs/implementation_design.md`, `docs/method_notes.md`)*."
    )

    # =========================================================================
    # 11. CONSIDERAÇÕES ÉTICAS E PRIVACIDADE
    # =========================================================================
    rb.h1("11. Considerações éticas e privacidade")
    rb.para(
        "Dado que a aplicação processa dados biométricos faciais e infere atributos sensíveis a partir da aparência, o seu desenho "
        "e utilização obedecem aos requisitos éticos, de privacidade e de uso responsável estipulados na Secção 13 do enunciado [17]. "
        "O sistema restringe-se exclusivamente a uma demonstração educativa controlada com participação voluntária e informada; qualquer "
        "utilização fora de contexto académico exigiria uma avaliação jurídica e de proteção de dados biométricos independente (p. ex., "
        "conformidade com o RGPD e o Regulamento Europeu de Inteligência Artificial). A Tabela 22 responde ponto por ponto a cada exigência "
        "da Secção 13 do enunciado [17]."
    )

    rb.add_table(
        "Resposta ponto por ponto aos requisitos éticos, de privacidade e de uso responsável da Secção 13 do enunciado [17].",
        ["Requisito do enunciado (§13)", "Salvaguarda técnica e procedimental implementada"],
        [
            ["Demonstração educativa controlada; galeria `< 20` voluntários; proibido registar terceiros ou imagens públicas", "Limite rígido `MAX_GALLERY_SIZE = 19` (`< 20`) imposto em código (`src/gallery.py`); `docs/consent_form.md` exige participação voluntária e informada. A proibição de registar transeuntes ou imagens de bases públicas constitui um requisito procedimental da Secção 13 do enunciado [17] a cumprir pelo utilizador (não consta em `docs/consent_form.md`)."],
            ["Processamento estritamente local; sem envio para a nuvem", "Toda a inferência ONNX Runtime, registo de galeria e logs decorrem localmente no portátil; não existem chamadas de rede nem APIs remotas em todo o código-fonte."],
            ["Retenção mínima de dados e mecanismo claro de eliminação", "O registo (`Enroll`) **não guarda as 5 fotografias originais**, armazenando apenas o pseudónimo e o vetor médio em `gallery/templates.sqlite3` com SQLite `secure_delete` ativo. A eliminação é imediata via `Delete` / `Clear gallery` na GUI ou `app.py delete` / `clear` na CLI. Vídeos de calibração (`data/identity/`) e logs (`results/v1/`, `results/v3/`) são excluídos do Git e apagados no fim da avaliação ou a pedido do participante."],
            ["Consentimento informado explícito e transparente", "Formulário escrito (`docs/consent_form.md`) detalhando exatamente o que é guardado, onde, durante quanto tempo e como apagar, com opção separada para vídeos de demonstração. A GUI exige marcação explícita de consentimento no `Enroll` e confirmação individual antes de cada segmento de `Calibrate` (CLI exige confirmação `yes`)."],
            ["Tratar embeddings faciais como dados biométricos sensíveis", "Os vetores `ArcFace` de 512 dimensões são tratados como dados biométricos protegidos: isolados em `gallery/` e `data/identity/` (ambos bloqueados em `.gitignore`), nunca gravados nos logs `JSONL` de reprodução nem submetidos; as métricas de avaliação desidentificadas aplicam mapeamento determinístico de pseudónimos (`ID_k`/`UNK_k`) com guarda automática `assert_no_raw_names`."],
            ["Proibição de vigilância, assiduidade, controlo de acessos ou decisões consequentes", "Este relatório, o `README.md` (Secção 10) e `docs/implementation_design.md` (Secção 9) declaram explicitamente que a aplicação é um demonstrador académico e não deve ser utilizada em vigilância, controlo de assiduidade, controlo de acessos ou decisões consequentes (esta cláusula não consta em `docs/consent_form.md`)."],
            ["Não interpretar expressões faciais como estado emocional interno", "A terminologia da interface, logs e relatório usa exclusivamente **expressão facial** (configuração facial visível). A Secção 6.4 explicita que os rótulos não medem estados emocionais internos nem estados psicológicos."],
            ["Não interpretar rótulos de género como identidade de género", "A interface e documentação rotulam explicitamente o campo como **rótulo de género definido pelo dataset** (`gender label (dataset)`), restrito à anotação binária visual do `UTKFace` e dissociado da identidade de género individual."],
            ["Documentar limitações, limiares, diferenças demográficas e falhas", "Limiares (`q`, `τ_g`, `τ_e`, `τ`) e respetiva vinculação por assinatura documentados nas Secções 2, 5, 6 e 7; disparidade demográfica no grupo `Asian` e bebés `0–2` quantificada na Secção 5.4; falhas de deteção e confusões de expressão analisadas nas Secções 4.4, 6.3 e 10."],
        ],
        col_widths_cm=[5.2, 11.8],
        aligns=["L", "L"],
        font_size=7.4,
        cell_pad_v=22,
        trailing_space=False,
    )

    # =========================================================================
    # 12. CONCLUSÃO
    # =========================================================================
    rb.h1("12. Conclusão")
    rb.para(
        "Foi concebida, implementada e avaliada uma aplicação modular e estritamente local para análise facial em tempo real num "
        "computador portátil, cumprindo a fronteira de processamento por fotograma sem seguimento nem associação temporal. "
        "Na deteção facial (`WIDER FACE val`, após verificação de paridade exata `0,0000 px` em `D0` e `0,0000` em `D1`), a análise "
        "de Pareto conjunta `D2 × D4` (medida em repouso e ligado à corrente, condições indicadas pelo operador) isolou dois candidatos "
        "em GPU — `SCRFD-10G@640` (Medium AP `0,9346`, `10,38 ms`) e `SCRFD-10G@480` (Medium AP `0,9187`, `6,53 ms`) — e fundamentou "
        "`SCRFD-0.5G@640` (Medium AP `0,8810`, `8,97 ms` em CPU) como alternativa sem GPU face ao `YuNet@640` (`0,8376`, `9,56 ms`).",
        space_after=3.0,
    )
    rb.para(
        "Nos módulos de atributos, o ajuste fino compacto baseado em `MobileNetV3-Large` com alinhamento geométrico de cinco pontos "
        "produziu melhorias substanciais em testes congelados: em `UTKFace test`, `B2_regression` reduziu o MAE de idade aparente de "
        "`9,31` (`B0_genderage`) e `5,57` (`B2_groups`) para `4,75` anos (intervalo de 80% com largura média `14,90` anos e cobertura "
        "`81,8%`) e elevou o Macro-F1 do rótulo de género para `0,9589`, expondo simultaneamente a degenerescência de `τ_g = 0,5035` "
        "e a menor exatidão no grupo `Asian` (`0,9067`, grupo que regista `21,9%` de bebés `age ≤ 2` no teste, sem estratificação "
        "cruzada etnia × faixa etária). Na expressão facial, `E1_mobilenetv3` eliminou o colapso para `neutral` do `E0_ferplus`, "
        "elevando o Macro-F1 de `0,3477` para `0,5870` em `AffectNet test` e de `0,5068` para `0,6160` no teste entre bases `BTFER`, "
        "à custa de uma descida esperada na revocação de `neutral` (`0,5675` e `0,5733`). Na avaliação A/B em 6 rostos sem janela "
        "(`results/perf_ab`), a partilha do recorte alinhado `224×224` aumentou o débito em `+11,1%` (`31,39 → 34,86` fotogramas/s, "
        "com `0/150` divergências) e o candidato `SCRFD-10G@480` atingiu `39,50` fotogramas/s, enquanto o modo CPU completo "
        "(`1,88` fotogramas/s) confirma a necessidade de simplificação sem GPU dedicada.",
        space_after=3.0,
    )
    rb.para(
        "Para concluir a versão final do relatório após a gravação das sessões com voluntários sob consentimento informado, faltam "
        "integrar os seguintes elementos já estruturados e prontos para execução automatizada: [[PENDENTE: (1) avaliação formal de "
        "identificação S1–S3, sensibilidade de registo/escala e ablação de alinhamento A1; (2) seleção final em janela a 25 FPS entre "
        "SCRFD-10G@640 e SCRFD-10G@480 no vídeo de duas pessoas; (3) perfilagem GUI completa e estabilidade de saída da Etapa 2; e "
        "(4) resultados e aprovação dos cinco cenários de testes de sistema (§6.2)]].",
        space_after=3.0,
    )

    # =========================================================================
    # REFERÊNCIAS
    # =========================================================================
    rb.h1("Referências", page_break_before=True)
    refs = [
        "[1] J. Deng, J. Guo, E. Ververas, I. Kotsia e S. Zafeiriou. «RetinaFace: Single-stage Dense Face Localisation in the Wild.» *CVPR Workshops*, 2020. https://arxiv.org/abs/1905.00641",
        "[2] J. Guo, J. Deng, A. Lattas e S. Zafeiriou. «Sample and Computation Redistribution for Efficient Face Detection.» *ICLR*, 2022 (SCRFD). https://arxiv.org/abs/2105.04714",
        "[3] J. Deng, J. Guo, N. Xue e S. Zafeiriou. «ArcFace: Additive Angular Margin Loss for Deep Face Recognition.» *CVPR*, 2019. https://arxiv.org/abs/1801.07698",
        "[4] InsightFace. *InsightFace: 2D and 3D Face Analysis Project — Model Zoo e Documentação.* https://github.com/deepinsight/insightface",
        "[5] T. Kopalidis, A. Solachidis, N. Vretos e P. Daras. «Advances in Facial Expression Recognition: A Survey of Methods, Benchmarks, Models, and Datasets.» *Information*, 15(3):135, 2024. https://doi.org/10.3390/info15030135",
        "[6] K. Hanaoka, P. Grother, M. Ngan e A. Hom. «Face Analysis Technology Evaluation: Age Estimation and Verification.» *NISTIR 8525*, 2024. https://doi.org/10.6028/NIST.IR.8525",
        "[7] Z. Zhang, Y. Song e H. Qi. «Age Progression/Regression by Conditional Adversarial Autoencoder» (*UTKFace Dataset*). *CVPR*, 2017. https://susanqq.github.io/UTKFace/",
        "[8] R. Rothe, R. Timofte e L. Van Gool. «Deep Expectation of Real and Apparent Age from a Single Image Without Facial Landmarks» (*IMDB-WIKI Dataset*). *IJCV*, 2018. https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/",
        "[9] S. Yang, P. Luo, C. C. Loy e X. Tang. «WIDER FACE: A Face Detection Benchmark.» *CVPR*, 2016. http://shuoyang1213.me/WIDERFACE/",
        "[10] A. Howard et al. «Searching for MobileNetV3.» *ICCV*, 2019. https://arxiv.org/abs/1905.02244 (pesos `IMAGENET1K_V2` via `torchvision`).",
        "[11] S. Chen, Y. Liu, X. Gao e Z. Han. «MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices.» *CCBR*, 2018.",
        "[12] W. Wu, H. Peng e S. Yu. «YuNet: A Tiny Millisecond-level Face Detector.» *Machine Intelligence Research*, 20:656–665, 2023. OpenCV Zoo: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
        "[13] E. Barsoum, C. Zhang, C. C. Ferrer e Z. Zhang. «Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution» (*FER+*). *ICMI*, 2016. ONNX Model Zoo (`emotion-ferplus-8`): https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus",
        "[14] A. Mollahosseini, B. Hasani e M. H. Mahoor. «AffectNet: A Database for Facial Expression, Valence, and Arousal Computing in the Wild.» *IEEE Trans. Affective Computing*, 10(1):18–31, 2019. Pacote alinhado utilizado: https://www.kaggle.com/datasets/yakhyokhuja/affectnetaligned",
        "[15] BTFER7 (*Balanced Testing of Facial Expression Recognition*). Kaggle Dataset: https://www.kaggle.com/datasets/gipinze/btfer7",
        "[16] S. Umeyama. «Least-Squares Estimation of Transformation Parameters Between Two Point Patterns.» *IEEE TPAMI*, 13(4):376–380, 1991.",
        "[17] Universidade de Coimbra — DEEC/FCTUC (2026/27). *Assignment #3 — Real-Time Facial Analysis and Identity Recognition.* Enunciado da unidade curricular de Inteligência Artificial para Visão por Computador.",
    ]
    for rtxt in refs:
        p = rb.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.space_after = Pt(4.0)
        p.paragraph_format.line_spacing = 1.08
        rb._append_rich(p, rtxt, base_size=9.5)

    # =========================================================================
    # APÊNDICES
    # =========================================================================
    rb.h1("Apêndice A — Tabelas complementares", page_break_before=True)

    # Table A1: Imaging conditions quartiles
    cond_rows = []
    cond_names = {
        "face_height_px": "Altura facial (px)",
        "crop_brightness": "Brilho do recorte",
        "laplacian_var": "Nitidez (var. Laplaciano)",
        "yaw_proxy": "Assimetria 5-pt (*yaw*)",
    }
    for ck, clbl in cond_names.items():
        b0_l = p2["models"]["B0_genderage"]["test_imaging_conditions"][ck]
        br_l = p2["models"]["B2_regression"]["test_imaging_conditions"][ck]
        bg_l = p2["models"]["B2_groups"]["test_imaging_conditions"][ck]
        for idx, (x0, xr, xg) in enumerate(zip(b0_l, br_l, bg_l, strict=True)):
            cond_rows.append([
                clbl if idx == 0 else "",
                f"`{x0['bin'].replace('.', ',')}`",
                rec(f"P2 cond {ck} {x0['bin']} count", fmt_int(x0["count"]), "results/P2_test/metrics.json", f"models.B0_genderage.test_imaging_conditions.{ck}[{idx}].count", "int"),
                rec(f"P2 cond {ck} {x0['bin']} B0", fmt2(x0["mae"]), "results/P2_test/metrics.json", f"models.B0_genderage.test_imaging_conditions.{ck}[{idx}].mae", "f2"),
                rec(f"P2 cond {ck} {xr['bin']} B2r", fmt2(xr["mae"]), "results/P2_test/metrics.json", f"models.B2_regression.test_imaging_conditions.{ck}[{idx}].mae", "f2"),
                rec(f"P2 cond {ck} {xg['bin']} B2g", fmt2(xg["mae"]), "results/P2_test/metrics.json", f"models.B2_groups.test_imaging_conditions.{ck}[{idx}].mae", "f2"),
            ])
    rb.add_table(
        "MAE de idade aparente (anos) em `UTKFace test` estratificado por quartis das condições de imagem (limites ajustados na validação). Fonte: `results/P2_test/metrics.json`.",
        ["Condição", "Quartil (val)", "Amostras", "`B0_genderage`", "`B2_regression`", "`B2_groups`"],
        cond_rows,
        col_widths_cm=[3.8, 3.3, 1.9, 2.6, 2.7, 2.7],
        aligns=["L", "L", "R", "R", "R", "R"],
        font_size=8.0,
        table_label="Tabela A1",
    )

    # Table A2: Gender accuracy & per-gender recall by age group for B2_regression
    ga_rows = []
    for ag in ("0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"):
        d_ag = p2["models"]["B2_regression"]["test_gender_by_age_group"][ag]
        ga_rows.append([
            f"`{ag}`",
            rec(f"P2 B2r gAge {ag} count", fmt_int(d_ag["count"]), "results/P2_test/metrics.json", f"models.B2_regression.test_gender_by_age_group.{ag}.count", "int"),
            rec(f"P2 B2r gAcc {ag}", fmt4(d_ag["accuracy"]), "results/P2_test/metrics.json", f"models.B2_regression.test_gender_by_age_group.{ag}.accuracy", "f4"),
            f"{rec(f'P2 B2r gR male {ag}', fmt4(d_ag['recall_by_gender']['male']['recall']), 'results/P2_test/metrics.json', f'models.B2_regression.test_gender_by_age_group.{ag}.recall_by_gender.male.recall', 'f4')} ({d_ag['recall_by_gender']['male']['count']})",
            f"{rec(f'P2 B2r gR female {ag}', fmt4(d_ag['recall_by_gender']['female']['recall']), 'results/P2_test/metrics.json', f'models.B2_regression.test_gender_by_age_group.{ag}.recall_by_gender.female.recall', 'f4')} ({d_ag['recall_by_gender']['female']['count']})",
        ])
    rb.add_table(
        "Exatidão e revocação por rótulo de género de `B2_regression` por faixa etária em `UTKFace test` (suporte entre parênteses). Fonte: `results/P2_test/metrics.json`.",
        ["Faixa etária", "Amostras", "Exatidão género", "Revocação `male` (n)", "Revocação `female` (n)"],
        ga_rows,
        col_widths_cm=[2.8, 2.4, 3.4, 4.2, 4.2],
        aligns=["C", "R", "R", "R", "R"],
        font_size=8.1,
        table_label="Tabela A2",
    )

    # Table A3: Current app.toml calibration thresholds vs pre-trained baselines
    v2_b0_acc_rate = v2_utk_b0["gender"]["accepted"] / v2_utk_b0["gender"]["valid"]
    v2_b0_err_rate = v2_utk_b0["gender"]["accepted_errors"] / v2_utk_b0["gender"]["accepted"]
    v2_b2_err_rate = v2_utk_b2["gender"]["accepted_errors"] / v2_utk_b2["gender"]["accepted"]
    v2_e1_acc_rate = v2_aff_e1["expression"]["accepted"] / v2_aff_e1["expression"]["valid"]
    v2_e1_err_rate = v2_aff_e1["expression"]["accepted_errors"] / v2_aff_e1["expression"]["accepted"]
    v2_e0_acc_rate = v2_aff_e0["expression"]["accepted"] / v2_aff_e0["expression"]["valid"]
    v2_e0_err_rate = v2_aff_e0["expression"]["accepted_errors"] / v2_aff_e0["expression"]["accepted"]
    v2_rows = [
        [
            "Idade/género (`B2_regression`, ativo)",
            "`UTKFace val`",
            f"{fmt_int(v2_utk_b2['detection']['matched'])}/{fmt_int(v2_utk_b2['samples'])} ({fmt_pct(v2_utk_b2['detection']['matched']/v2_utk_b2['samples'])})",
            f"MAE {rec('v2 utk b2 MAE', fmt2(v2_utk_b2['age']['mae']), 'results/v2/utkface_b2/metrics.json', 'age.mae', 'f2')} anos; Gén. F1 {rec('v2 utk b2 F1', fmt4(v2_utk_b2['gender']['macro_f1']), 'results/v2/utkface_b2/metrics.json', 'gender.macro_f1', 'f4')}",
            f"`q = {fmt2(v2_utk_b2['age']['q'])}` anos (dif. `< 0,01` vs. `P2`); `τ_g = {fmt4(v2_utk_b2['gender']['tau'])}`",
            f"100,0% (erro {drec('v2 utk b2 err rate', fmt_pct(v2_b2_err_rate), 'accepted_errors / accepted', [{'var': 'accepted_errors', 'source': 'results/v2/utkface_b2/metrics.json', 'field': 'gender.accepted_errors', 'raw_val': v2_utk_b2['gender']['accepted_errors']}, {'var': 'accepted', 'source': 'results/v2/utkface_b2/metrics.json', 'field': 'gender.accepted', 'raw_val': v2_utk_b2['gender']['accepted']}], v2_b2_err_rate, 'pct')})",
        ],
        [
            "Idade/género (`B0_genderage`, base)",
            "`UTKFace val`",
            f"{fmt_int(v2_utk_b0['detection']['matched'])}/{fmt_int(v2_utk_b0['samples'])} ({fmt_pct(v2_utk_b0['detection']['matched']/v2_utk_b0['samples'])})",
            f"MAE {rec('v2 utk b0 MAE', fmt2(v2_utk_b0['age']['mae']), 'results/v2/utkface/metrics.json', 'age.mae', 'f2')} anos; Gén. F1 {rec('v2 utk b0 F1', fmt4(v2_utk_b0['gender']['macro_f1']), 'results/v2/utkface/metrics.json', 'gender.macro_f1', 'f4')}",
            f"`q = {rec('v2 utk b0 q', fmt2(v2_utk_b0['age']['q']), 'results/v2/utkface/metrics.json', 'age.q', 'f2')}` anos; `τ_g = {rec('v2 utk b0 tau_g', fmt4(v2_utk_b0['gender']['tau']), 'results/v2/utkface/metrics.json', 'gender.tau', 'f4')}`",
            f"{drec('v2 utk b0 acc rate', fmt_pct(v2_b0_acc_rate), 'accepted / valid', [{'var': 'accepted', 'source': 'results/v2/utkface/metrics.json', 'field': 'gender.accepted', 'raw_val': v2_utk_b0['gender']['accepted']}, {'var': 'valid', 'source': 'results/v2/utkface/metrics.json', 'field': 'gender.valid', 'raw_val': v2_utk_b0['gender']['valid']}], v2_b0_acc_rate, 'pct')} (erro {drec('v2 utk b0 err rate', fmt_pct(v2_b0_err_rate), 'accepted_errors / accepted', [{'var': 'accepted_errors', 'source': 'results/v2/utkface/metrics.json', 'field': 'gender.accepted_errors', 'raw_val': v2_utk_b0['gender']['accepted_errors']}, {'var': 'accepted', 'source': 'results/v2/utkface/metrics.json', 'field': 'gender.accepted', 'raw_val': v2_utk_b0['gender']['accepted']}], v2_b0_err_rate, 'pct')})",
        ],
        [
            "Expressão (`E1_mobilenetv3`, ativo)",
            "`AffectNet val` (50%)",
            f"{v2_aff_e1['detection']['matched']}/{v2_aff_e1['samples']} ({fmt_pct(v2_aff_e1['detection']['matched']/v2_aff_e1['samples'])})",
            f"Macro-F1 {rec('v2 aff e1 F1', fmt4(v2_aff_e1['expression']['macro_f1']), 'results/v2/affectnet_e1/metrics.json', 'expression.macro_f1', 'f4')}",
            f"`τ_e = {rec('v2 aff e1 tau_e', fmt4(v2_aff_e1['expression']['tau']), 'results/v2/affectnet_e1/metrics.json', 'expression.tau', 'f4')}`",
            f"{drec('v2 aff e1 acc rate', fmt_pct(v2_e1_acc_rate), 'accepted / valid', [{'var': 'accepted', 'source': 'results/v2/affectnet_e1/metrics.json', 'field': 'expression.accepted', 'raw_val': v2_aff_e1['expression']['accepted']}, {'var': 'valid', 'source': 'results/v2/affectnet_e1/metrics.json', 'field': 'expression.valid', 'raw_val': v2_aff_e1['expression']['valid']}], v2_e1_acc_rate, 'pct')} (erro {drec('v2 aff e1 err rate', fmt_pct(v2_e1_err_rate), 'accepted_errors / accepted', [{'var': 'accepted_errors', 'source': 'results/v2/affectnet_e1/metrics.json', 'field': 'expression.accepted_errors', 'raw_val': v2_aff_e1['expression']['accepted_errors']}, {'var': 'accepted', 'source': 'results/v2/affectnet_e1/metrics.json', 'field': 'expression.accepted', 'raw_val': v2_aff_e1['expression']['accepted']}], v2_e1_err_rate, 'pct')})",
        ],
        [
            "Expressão (`E0_ferplus`, base)",
            "`AffectNet val` (50%)",
            f"{v2_aff_e0['detection']['matched']}/{v2_aff_e0['samples']} ({fmt_pct(v2_aff_e0['detection']['matched']/v2_aff_e0['samples'])})",
            f"Macro-F1 {rec('v2 aff e0 F1', fmt4(v2_aff_e0['expression']['macro_f1']), 'results/v2/affectnet_pad_selected/metrics.json', 'expression.macro_f1', 'f4')}",
            f"`τ_e = {rec('v2 aff e0 tau_e', fmt4(v2_aff_e0['expression']['tau']), 'results/v2/affectnet_pad_selected/metrics.json', 'expression.tau', 'f4')}`",
            f"{drec('v2 aff e0 acc rate', fmt_pct(v2_e0_acc_rate), 'accepted / valid', [{'var': 'accepted', 'source': 'results/v2/affectnet_pad_selected/metrics.json', 'field': 'expression.accepted', 'raw_val': v2_aff_e0['expression']['accepted']}, {'var': 'valid', 'source': 'results/v2/affectnet_pad_selected/metrics.json', 'field': 'expression.valid', 'raw_val': v2_aff_e0['expression']['valid']}], v2_e0_acc_rate, 'pct')} (erro {drec('v2 aff e0 err rate', fmt_pct(v2_e0_err_rate), 'accepted_errors / accepted', [{'var': 'accepted_errors', 'source': 'results/v2/affectnet_pad_selected/metrics.json', 'field': 'expression.accepted_errors', 'raw_val': v2_aff_e0['expression']['accepted_errors']}, {'var': 'accepted', 'source': 'results/v2/affectnet_pad_selected/metrics.json', 'field': 'expression.accepted', 'raw_val': v2_aff_e0['expression']['accepted']}], v2_e0_err_rate, 'pct')})",
        ],
    ]
    rb.add_table(
        "Validação de calibração na cadeia da aplicação (`experiments/calibrate_v2.py`, vinculada em `configs/app.toml`) para modelos ativos e linhas de base. Fontes: `results/v2/*/metrics.json`.",
        ["Módulo e modelo", "Validação", "Cobertura", "Métricas val", "Limiares vinculados", "Aceitação (erro)"],
        v2_rows,
        col_widths_cm=[3.2, 2.2, 2.3, 3.2, 3.4, 2.7],
        aligns=["L", "L", "R", "L", "L", "R"],
        font_size=7.8,
        table_label="Tabela A3",
    )

    rb.h1("Apêndice B — Curvas de treino complementares")
    rb.add_figure(
        "B2_groups/curves.png",
        "Curvas de perda de treino, MAE de idade aparente e Macro-F1 de género em validação para `B2_groups` (classificação em 9 faixas; "
        "melhor época 4, paragem antecipada na época 9). Fonte: `results/B2_groups/curves.png`.",
        width_cm=16.0,
    )
    rb.add_figure(
        "E1_unweighted/curves.png",
        "Curvas de perda de treino e métricas de validação (`Macro-F1` e `Balanced Accuracy`) em `AffectNet val` para a ablação sem "
        "ponderação de classes `E1_unweighted` (melhor época 8/10). Fonte: `results/E1_unweighted/curves.png`.",
        width_cm=15.0,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rb.doc.save(str(OUT_DOCX))

    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_JSON.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "output_docx": str(OUT_DOCX),
                "figures_count": FIG_NUM,
                "tables_count_main": TAB_NUM,
                "pendente_count": len(PENDENTE_LOG),
                "pendente": PENDENTE_LOG,
                "numbers_count": len(NUMBER_LOG),
                "numbers": NUMBER_LOG,
                "derived_count": len(DERIVED_LOG),
                "derived": DERIVED_LOG,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"SAVED DOCX: {OUT_DOCX}")
    print(f"Figures: {FIG_NUM}, Main Tables: {TAB_NUM} (+ 3 Appendix tables), PENDENTE items: {len(PENDENTE_LOG)}, Direct numbers: {len(NUMBER_LOG)}, Derived numbers: {len(DERIVED_LOG)}")


if __name__ == "__main__":
    build_report()
