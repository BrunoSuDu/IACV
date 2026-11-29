"""Verifica o relatório gerado: volta a ler cada número das fontes, recalcula os derivados e verifica a forma.

Usa a sua própria leitura das fontes (não importa generate_report.py).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import docx
from docx.enum.text import WD_COLOR_INDEX

ROOT = Path(__file__).resolve().parents[2]
DOCX = ROOT / "report" / "Análise facial em tempo real e reconhecimento de identidade.docx"
AUDIT = ROOT / "report" / "tools" / "report_audit.json"
OUT = ROOT / "report" / "tools" / "derived_check.txt"
NBSP, WJ = " ", "⁠"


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
        return ("−" if x < 0 else "+") + WJ + f"{abs(x):.{kind[-1]}f}".replace(".", ",")
    if kind == "signed_pct":
        return ("−" if x < 0 else "+") + WJ + f"{abs(x) * 100:.1f}%".replace(".", ",")
    if kind == "sci":
        mant, exp = f"{x:.2e}".split("e")
        return f"{mant.replace('.', ',')}×10{str(int(exp)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"
    raise ValueError(kind)


_cache: dict[str, Any] = {}


def read(source: str, field: str) -> Any:
    if source not in _cache:
        path = ROOT / source
        if source.endswith("utkface.csv"):
            names = {"0": "White", "1": "Black", "2": "Asian", "3": "Indian", "4": "Others"}
            rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["split"] == "test"]
            _cache[source] = {"test": {n: {"total": sum(r["race"] == k for r in rows),
                                           "age_le_2": sum(r["race"] == k and int(r["age"]) <= 2 for r in rows)}
                                       for k, n in names.items()}}
        elif source.endswith(("splits/btfer.csv", "splits/affectnet.csv")):
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            splits = {}
            for split in {r["split"] for r in rows}:
                sha = Counter(r["sha1"] for r in rows if r["split"] == split)
                dup = {h for h, n in sha.items() if n > 1}
                lab = Counter(h for h, _ in {(r["sha1"], r["label"]) for r in rows if r["split"] == split})
                splits[split] = {"total": sum(sha.values()), "dup_groups": len(dup),
                                 "dup_rows": sum(sha[h] for h in dup),
                                 "conflicting_groups": sum(lab[h] > 1 for h in dup)}
            _cache[source] = {"splits": splits}
        elif source.endswith(".csv"):
            _cache[source] = {"rows": list(csv.DictReader(path.open(encoding="utf-8")))}
        else:
            _cache[source] = json.loads(path.read_text(encoding="utf-8"))
    cur = _cache[source]
    for name, idx in re.findall(r"([^.\[\]]+)|\[(\d+)\]", field):
        cur = cur[name] if name else cur[int(idx)]
    return cur


def norm(s: str) -> str:
    return s.replace(NBSP, " ").replace(WJ, "")


def main() -> int:
    doc = docx.Document(str(DOCX))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    paras = [("body", p) for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                paras += [("table", p) for p in cell.paragraphs]
    text = norm("\n".join(p.text for _, p in paras))
    problems: list[str] = []

    # 1. Números lidos diretamente
    bad = 0
    for e in audit["numbers"]:
        try:
            expected = fmt(read(e["source"], e["field"]), e["kind"])
        except Exception as exc:  # noqa: BLE001
            problems.append(f"LEITURA {e['source']}::{e['field']}: {exc}")
            bad += 1
            continue
        if expected != e["value"]:
            problems.append(f"VALOR {e['source']}::{e['field']}: relatório {e['value']!r}, ficheiro {expected!r}")
            bad += 1
        elif norm(e["value"]) not in text:
            problems.append(f"AUSENTE {e['value']!r} ({e['field']})")
            bad += 1
    print(f"1. Números diretos: {len(audit['numbers'])}, problemas: {bad}")

    # 2. Derivados
    lines = []
    dbad = 0
    for i, e in enumerate(audit["derived"], 1):
        ns = {inp["var"]: float(read(inp["source"], inp["field"])) for inp in e["inputs"]}
        raw = eval(e["formula"], {"__builtins__": {}, "abs": abs, "max": max, "min": min, "int": int, "round": round}, ns)
        got = fmt(raw, e["kind"])
        ok = got == e["value"] and norm(got) in text
        dbad += not ok
        lines.append(f"[{i:02d}] {'OK' if ok else 'ERRO'} | {e['section']} | {e['formula']} = {raw!r} -> {got} "
                     f"(relatório: {e['value']})")
        for inp in e["inputs"]:
            lines.append(f"      {inp['var']} = {ns[inp['var']]!r}  ({inp['source']}::{inp['field']})")
        if not ok:
            problems.append(f"DERIVADO {e['formula']}: relatório {e['value']!r}, recalculado {got!r}")
    lines.append(f"TOTAL={len(audit['derived'])} OK={len(audit['derived']) - dbad} ERRO={dbad}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"2. Derivados: {len(audit['derived'])}, problemas: {dbad}")

    # 3. Forma e termos
    body_text = "\n".join(p.text for _, p in paras)
    for tok in ("`", "**", "Evidência", "emoção", "emoções", "smoke", "[[", "]]"):
        if tok in body_text:
            problems.append(f"TERMO proibido ou marcação solta: {tok!r}")
    for m in re.finditer(r"(?<![\d,])(\d+(?:,\d+)?)\s?%", body_text):
        num = m.group(1)
        if "," in num and len(num.split(",")[1]) != 1:
            problems.append(f"PERCENTAGEM com casas erradas: {m.group(0)}")
    for m in re.finditer(r"(\d+,\d+)\s?ms\b", body_text):
        if len(m.group(1).split(",")[1]) != 2:
            problems.append(f"MS com casas erradas: {m.group(0)}")
    print("3. Termos e casas decimais verificados")

    # 4. Legendas e referências cruzadas
    caps = {"Tabela": set(), "Figura": set()}
    refs = {"Tabela": Counter(), "Figura": Counter()}
    for _, p in paras:
        sty = p.style.name if p.style is not None else ""
        m = re.match(r"(Tabela|Figura) (\d+)\. ", p.text)
        if m and sty.startswith("Legenda"):
            caps[m.group(1)].add(int(m.group(2)))
            continue
        for k, n1, n2 in re.findall(r"(Tabela|Figura)s? (\d+)(?: e (\d+))?", p.text):
            refs[k][int(n1)] += 1
            if n2:
                refs[k][int(n2)] += 1
    for k in caps:
        expected = set(range(1, len(caps[k]) + 1))
        if caps[k] != expected:
            problems.append(f"NUMERAÇÃO {k}: {sorted(caps[k])}")
        for n in caps[k]:
            if refs[k][n] == 0:
                problems.append(f"SEM REFERÊNCIA no texto: {k} {n}")
        for n in refs[k]:
            if n not in caps[k]:
                problems.append(f"REFERÊNCIA a {k} {n} inexistente")
    print(f"4. Tabelas {len(caps['Tabela'])}, figuras {len(caps['Figura'])}")

    # 5. Citações autor–ano vs. lista de referências
    in_refs = False
    body_no_refs = []
    ref_lines = []
    for p in doc.paragraphs:
        if p.style.name == "Heading 1":
            in_refs = p.text.strip() == "Referências"
            continue
        (ref_lines if in_refs else body_no_refs).append(p.text)
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                body_no_refs.append(cell.text)
    body_cite = "\n".join(body_no_refs)
    for r in ref_lines:
        if not r.strip():
            continue
        author = re.split(r"[ ,.(]", r.strip())[0]
        year = re.search(r"\((\d{4}(?:/\d{2})?|s\.d\.)\)", r)
        if author not in body_cite:
            problems.append(f"REFERÊNCIA não citada: {r[:60]}")
        elif year and year.group(1) not in body_cite and author not in ("InsightFace", "ONNX"):
            problems.append(f"ANO não citado: {r[:60]}")
    for m in re.finditer(r"\(([A-Z][\w-]+)(?: et al\.| e [A-Z]\w+)?,? (\d{4}|s\.d\.)", body_cite):
        if not any(l.startswith(m.group(1)) for l in ref_lines):
            problems.append(f"CITAÇÃO sem referência: {m.group(0)}")
    print(f"5. Referências: {len([r for r in ref_lines if r.strip()])}")

    # 6. Pendentes destacados
    pend = 0
    for _, p in paras:
        for r in p.runs:
            if "PENDENTE" in r.text:
                pend += 1
                if r.font.highlight_color != WD_COLOR_INDEX.YELLOW:
                    problems.append(f"PENDENTE sem destaque: {r.text[:50]}")
    print(f"6. Pendentes: {pend}")

    # 7. Imagens e ligações órfãs
    media = [p for p in doc.part.package.parts if "/media/" in str(p.partname)]
    print(f"7. Imagens no pacote: {len(media)}")
    if len(media) != audit["figures"]:
        problems.append(f"IMAGENS no pacote ({len(media)}) != figuras ({audit['figures']})")

    # 8. Números no texto que não vêm de N()/D() (para revisão manual)
    logged = {norm(e["value"]) for e in audit["numbers"] + audit["derived"]}
    loose = Counter()
    for _, p in paras:
        if p.style is not None and p.style.name in ("Referência", "Capa", "Title"):
            continue
        t = norm(p.text)
        t = re.sub(r"(Tabela|Figura|Parte|Etapa|Secção) \d+", "", t)
        t = re.sub(r"\((?:[^()]*?)\d{4}(?:/\d{2})?\)", "", t)
        for m in re.finditer(r"(?<![\w@.-])\d+(?: \d{3})*(?:,\d+)?%?", t):
            tok = m.group(0)
            if tok not in logged:
                loose[tok] += 1
    print("8. Números sem origem registada (rever à mão): " + ", ".join(f"{k}×{v}" for k, v in sorted(loose.items())))

    print()
    if problems:
        print(f"FALHOU: {len(problems)} problema(s)")
        for pr in problems:
            print("  -", pr)
        return 1
    print("TUDO CERTO")
    return 0


if __name__ == "__main__":
    sys.exit(main())
