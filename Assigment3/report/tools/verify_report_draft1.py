"""Strict field-level and derived-value verifier for the Assignment 3 report."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import docx
from docx.enum.text import WD_COLOR_INDEX

ROOT = Path(r"D:\Desktop\IACV\Assigment3")
RESULTS = ROOT / "results"
TOOLS = ROOT / "report" / "tools"
DOCX_PATH = ROOT / "report" / "Análise facial em tempo real e reconhecimento de identidade.docx"
AUDIT_JSON = TOOLS / "report_audit.json"
DERIVED_TXT = TOOLS / "derived_check.txt"


# ---------------------------------------------------------------------------
# Formatting helpers (must match generate_report.py)
# ---------------------------------------------------------------------------

def fmt_int(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", "\u00A0")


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


def fmt_signed1(x: float) -> str:
    return f"−\u2060{fmt1(abs(x))}" if x < 0 else f"+\u2060{fmt1(abs(x))}"


def fmt_signed2(x: float) -> str:
    return f"−\u2060{fmt2(abs(x))}" if x < 0 else f"+\u2060{fmt2(abs(x))}"


def fmt_signed4(x: float) -> str:
    return f"−\u2060{fmt4(abs(x))}" if x < 0 else f"+\u2060{fmt4(abs(x))}"


def fmt_sci(x: float) -> str:
    s = f"{x:.2e}"
    mant, exp = s.split("e")
    mant_pt = mant.replace(".", ",")
    exp_i = int(exp)
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant_pt}×10{str(exp_i).translate(sup_map)}"


def format_value(raw: Any, fmt_kind: str) -> str:
    if fmt_kind == "int":
        return fmt_int(float(raw))
    if fmt_kind == "f1":
        return fmt1(float(raw))
    if fmt_kind == "f2":
        return fmt2(float(raw))
    if fmt_kind == "f4":
        return fmt4(float(raw))
    if fmt_kind == "pct":
        return fmt_pct(float(raw))
    if fmt_kind == "pct_val":
        return fmt_pct_val(float(raw))
    if fmt_kind == "signed1":
        return fmt_signed1(float(raw))
    if fmt_kind == "signed_pct1":
        return f"{fmt_signed1(float(raw))}%"
    if fmt_kind == "signed2":
        return fmt_signed2(float(raw))
    if fmt_kind == "signed4":
        return fmt_signed4(float(raw))
    if fmt_kind == "sci":
        return fmt_sci(float(raw))
    raise ValueError(f"Unknown fmt_kind: {fmt_kind!r}")


# ---------------------------------------------------------------------------
# Independent source reader & field-path resolver
# ---------------------------------------------------------------------------

_JSON_CACHE: dict[str, Any] = {}
_CSV_CACHE: dict[str, list[dict[str, str]]] = {}
_UTK_CSV_STATS: dict[str, dict[str, int]] | None = None


def resolve_field(source: str, field: str) -> Any:
    full_path = ROOT / source
    if not full_path.is_file():
        raise FileNotFoundError(f"Source file not found: {full_path}")

    if source == "results/splits/utkface.csv":
        global _UTK_CSV_STATS
        if _UTK_CSV_STATS is None:
            race_names = {"0": "White", "1": "Black", "2": "Asian", "3": "Indian", "4": "Others"}
            tot: Counter[str] = Counter()
            inf: Counter[str] = Counter()
            with full_path.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row["split"] == "test":
                        rn = race_names[row["race"]]
                        tot[rn] += 1
                        if int(row["age"]) <= 2:
                            inf[rn] += 1
            _UTK_CSV_STATS = {
                rn: {"age_le_2_count": inf[rn], "total_count": tot[rn]}
                for rn in race_names.values()
            }
        # field like "test.Asian.age_le_2_count"
        _, rn, key = field.split(".")
        return _UTK_CSV_STATS[rn][key]

    if source.endswith(".csv"):
        if source not in _CSV_CACHE:
            with full_path.open("r", encoding="utf-8") as f:
                _CSV_CACHE[source] = list(csv.DictReader(f))
        m = re.fullmatch(r"rows\[(\d+)\]\.(.+)", field)
        if not m:
            raise ValueError(f"Unsupported CSV field path: {field}")
        val = _CSV_CACHE[source][int(m.group(1))][m.group(2)]
        try:
            return float(val)
        except ValueError:
            return val

    if source not in _JSON_CACHE:
        with full_path.open("r", encoding="utf-8") as f:
            _JSON_CACHE[source] = json.load(f)

    cur = _JSON_CACHE[source]
    # Parse dot-separated tokens with optional [index]
    for part in field.split("."):
        m = re.fullmatch(r"([^\[\]]+)\[(\d+)\]", part)
        if m:
            cur = cur[m.group(1)][int(m.group(2))]
        else:
            cur = cur[part]
    return cur


def iter_all_paragraphs(doc):
    for p in doc.paragraphs:
        yield ("body", p)
    for t_idx, tbl in enumerate(doc.tables, 1):
        for r_idx, row in enumerate(tbl.rows):
            for c_idx, cell in enumerate(row.cells):
                for p in cell.paragraphs:
                    yield (f"table_{t_idx}_r{r_idx}_c{c_idx}", p)


def main() -> None:
    doc = docx.Document(str(DOCX_PATH))
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    all_paras = list(iter_all_paragraphs(doc))
    full_text = "\n".join(p.text for _, p in all_paras)
    full_text_norm = full_text.replace("\u00A0", " ").replace("\u2060", "")

    failures: list[str] = []

    # 1. Exact field-level verification of every direct number
    print("=== 1. EXACT FIELD-LEVEL DIRECT NUMBER VERIFICATION ===")
    direct_ok = 0
    direct_bad = []
    for entry in audit["numbers"]:
        src = entry["source"]
        fld = entry.get("field", "")
        fk = entry.get("fmt_kind", "")
        val = entry["value"]
        if not fld or not fk:
            direct_bad.append((entry["metric"], src, fld, "MISSING_FIELD_OR_FMT"))
            continue
        try:
            raw = resolve_field(src, fld)
            expected = format_value(raw, fk)
        except Exception as exc:
            direct_bad.append((entry["metric"], src, fld, f"RESOLVE_ERR: {exc}"))
            continue
        val_norm = val.replace("\u00A0", " ").replace("\u2060", "")
        exp_norm = expected.replace("\u00A0", " ").replace("\u2060", "")
        if val_norm != exp_norm:
            direct_bad.append((entry["metric"], src, fld, f"REPORTED={val!r} != RECOMPUTED={expected!r} (raw={raw!r})"))
        elif val_norm not in full_text_norm:
            direct_bad.append((entry["metric"], src, fld, f"NOT_FOUND_IN_DOCX={val!r}"))
        else:
            direct_ok += 1
    print(f"Direct numbers checked: {len(audit['numbers'])}, OK: {direct_ok}, BAD: {len(direct_bad)}")
    for b in direct_bad[:20]:
        print("  DIRECT MISMATCH:", b)
        failures.append(f"Direct mismatch: {b}")

    # 2. Independent formula recomputation of every derived number -> derived_check.txt
    print("\n=== 2. DERIVED VALUE RECOMPUTATION (report/tools/derived_check.txt) ===")
    derived_lines = [
        "Assignment 3 Report — Derived Values Independent Recomputation Check",
        f"DOCX: {DOCX_PATH}",
        "Method: Every derived value is recomputed directly from raw JSON/CSV source fields.",
        "=" * 96,
        "",
    ]
    d_ok = 0
    d_bad = 0
    for idx, entry in enumerate(audit["derived"], 1):
        ns: dict[str, float] = {}
        inp_desc: list[str] = []
        inp_err = None
        for inp in entry["inputs"]:
            try:
                raw_disk = resolve_field(inp["source"], inp["field"])
                ns[inp["var"]] = float(raw_disk)
                inp_desc.append(f"{inp['var']}={raw_disk!r} ({inp['source']}::{inp['field']})")
                if abs(float(raw_disk) - float(inp["raw_val"])) > 1e-12:
                    inp_err = f"INPUT_DRIFT {inp['var']}: disk={raw_disk} vs audit={inp['raw_val']}"
            except Exception as exc:
                inp_err = f"INPUT_ERR {inp['var']}: {exc}"
        if inp_err:
            status = f"MISMATCH ({inp_err})"
            recomp_raw = float("nan")
            recomp_fmt = "ERROR"
            d_bad += 1
        else:
            recomp_raw = float(eval(entry["formula"], {"__builtins__": {}, "abs": abs}, ns))
            recomp_fmt = format_value(recomp_raw, entry["fmt_kind"])
            rep_norm = entry["value"].replace("\u00A0", " ").replace("\u2060", "")
            rec_norm = recomp_fmt.replace("\u00A0", " ").replace("\u2060", "")
            in_docx = rep_norm in full_text_norm
            if rep_norm == rec_norm and in_docx:
                status = "OK"
                d_ok += 1
            else:
                status = f"MISMATCH (reported={entry['value']!r}, recomputed={recomp_fmt!r}, in_docx={in_docx})"
                d_bad += 1
                failures.append(f"Derived mismatch [{entry['metric']}]: {status}")
        derived_lines.append(f"[{idx:02d}] {status} | {entry['section']} | {entry['metric']}")
        derived_lines.append(f"     Formula    : {entry['formula']}  (fmt={entry['fmt_kind']})")
        for d_in in inp_desc:
            derived_lines.append(f"     Input      : {d_in}")
        derived_lines.append(f"     Recomputed : raw={recomp_raw:.10g} -> formatted={recomp_fmt}")
        derived_lines.append(f"     Reported   : {entry['value']}")
        derived_lines.append("")

    derived_lines.append("=" * 96)
    derived_lines.append(f"SUMMARY: TOTAL_DERIVED={len(audit['derived'])}, MATCHED={d_ok}, MISMATCHED={d_bad}")
    DERIVED_TXT.write_text("\n".join(derived_lines) + "\n", encoding="utf-8")
    print(f"Derived values checked: {len(audit['derived'])}, MATCHED: {d_ok}, MISMATCHED: {d_bad}")
    print(f"Wrote: {DERIVED_TXT}")

    # 3. Stray markdown, forbidden tokens, banned evidence tags, banned exaggerations, banned precision
    print("\n=== 3. MARKDOWN, FORBIDDEN CONTENT, EVIDENCE TAGS & WORDING ===")
    stray_bt = [(loc, p.text[:120]) for loc, p in all_paras if "`" in p.text]
    stray_ast = []
    for loc, p in all_paras:
        t = re.sub(r"results/[A-Za-z0-9_/]+/\*", "", p.text)
        t = re.sub(r"\b(?:B2|E1)_\*", "", t)
        if "*" in t:
            stray_ast.append((loc, p.text[:120]))
    print(f"Stray backticks: {len(stray_bt)}, stray asterisks: {len(stray_ast)}")
    if stray_bt or stray_ast:
        failures.append(f"Stray markdown: bt={len(stray_bt)}, ast={len(stray_ast)}")

    banned_tokens = [
        ("smoke", "18,63"), ("smoke", "26,06"), ("smoke", "12,45"), ("smoke", "77,28"),
        ("smoke", "smoke_metrics"), ("smoke", "smoke_b2e1"),
        ("face_img", "gui.png"), ("face_img", "padding_50.png"), ("face_img", "small_face_01.jpg"),
        ("face_img", "primary_failures.png"), ("face_img", "C_data_check/contact"),
        ("evidence", "decisão de projeto"), ("evidence", "análise estatística"),
        ("evidence", "verificada em D3"), ("evidence", "verificada em teste"),
        ("exaggeration", "de forma inequívoca"), ("exaggeration", "notável"),
        ("exaggeration", "rigorosamente"), ("exaggeration", "integralmente"),
        ("exaggeration", "amplamente"), ("wording", "vinculação criptográfica"),
        ("wording", "assinaturas criptográficas"), ("wording", "a latência comparável em CPU o"),
        ("precision", "7,7485"), ("precision", "7,7503"),
        ("precision", "4,95%"), ("precision", "99,97%"),
        ("unbacked_tests", "testes unitários"), ("unbacked_tests", "teste unitário"),
        ("unbacked_tests", "testados unitariamente"),
        ("terminology", "emoção"), ("terminology", "emoções"),
    ]
    for cat, tok in banned_tokens:
        hits = [loc for loc, p in all_paras if tok.lower() in p.text.lower()]
        if hits:
            print(f"  BANNED [{cat}] '{tok}': {hits}")
            failures.append(f"Banned [{cat}] '{tok}': {hits}")
    print("Banned token scan complete.")

    # 4. Number precision audit across entire DOCX
    print("\n=== 4. PRECISION AUDIT (%, ms, anos) ===")
    allowed_int_pcts = {"80%", "25%", "50%", "75%", "100%", "15%", "5%", "90%"}
    bad_pcts = []
    for loc, p in all_paras:
        for m in re.finditer(r"(\d+(?:,\d+)?)%", p.text):
            val = m.group(0)
            if "," in val:
                decs = len(val.split(",")[1]) - 1
                if decs != 1:
                    bad_pcts.append((loc, val, p.text[max(0, m.start()-20):m.end()+20]))
            elif val not in allowed_int_pcts:
                bad_pcts.append((loc, val, p.text[max(0, m.start()-20):m.end()+20]))
    print(f"Non-1-decimal percentages (excluding nominal/hyperparam integers): {len(bad_pcts)}")
    for bp in bad_pcts:
        print("  BAD PCT:", bp)
        failures.append(f"Bad pct: {bp}")

    bad_ms = []
    for loc, p in all_paras:
        for m in re.finditer(r"(\d+(?:,\d+)?)\s*ms\b", p.text):
            num = m.group(1)
            if "," in num:
                if len(num.split(",")[1]) != 2:
                    bad_ms.append((loc, m.group(0), p.text[max(0, m.start()-20):m.end()+20]))
            elif num not in {"15"}:  # ~15 ms Tkinter mailbox polling
                bad_ms.append((loc, m.group(0), p.text[max(0, m.start()-20):m.end()+20]))
    print(f"Non-2-decimal ms values: {len(bad_ms)}")
    for bm in bad_ms:
        print("  BAD MS:", bm)
        failures.append(f"Bad ms: {bm}")

    # 5. Citation check: all [1]..[17] cited outside Referências
    print("\n=== 5. CITATION CHECK ([1]..[17]) ===")
    non_ref_text_parts = []
    in_refs = False
    for loc, p in all_paras:
        if loc == "body" and p.text.strip() == "Referências":
            in_refs = True
            continue
        if loc == "body" and p.text.strip().startswith("Apêndice"):
            in_refs = False
        if not in_refs:
            non_ref_text_parts.append(p.text)
    non_ref_text = "\n".join(non_ref_text_parts)
    cited: set[int] = set()
    for m in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", non_ref_text):
        for piece in m.group(1).split(","):
            cited.add(int(piece.strip()))
    missing_cites = sorted(set(range(1, 18)) - cited)
    print(f"Cited references: {sorted(cited)} | Missing: {missing_cites}")
    if missing_cites:
        failures.append(f"Missing citations: {missing_cites}")

    # 6. Captions + body references + media + PENDENTE highlights
    print("\n=== 6. CAPTIONS, MEDIA, PENDENTE & TOC ===")
    media = [part.partname for part in doc.part.package.parts if "/media/" in str(part.partname)]
    caps = [p.text.strip() for loc, p in all_paras if loc == "body" and re.match(r"^(?:Tabela|Figura)\s+A?\d+\.", p.text.strip())]
    p_runs = 0
    unhi = 0
    for loc, p in all_paras:
        if "[PENDENTE" in p.text:
            for r in p.runs:
                if "PENDENTE" in r.text:
                    p_runs += 1
                    if r.font.highlight_color != WD_COLOR_INDEX.YELLOW:
                        unhi += 1
    toc_lines = [p.text for loc, p in all_paras if loc == "body" and p.style and p.style.name.lower().startswith("toc")]
    print(f"Media parts: {len(media)} | Captions: {len(caps)} | PENDENTE runs: {p_runs} (unhighlighted: {unhi}) | TOC entries: {len(toc_lines)}")
    if len(media) != 16 or len(caps) != 41 or unhi != 0:
        failures.append(f"Count mismatch: media={len(media)}, caps={len(caps)}, unhi={unhi}")

    print("\n=== 7. TOC PAGE NUMBERS ===")
    for line in toc_lines:
        print(" ", line.replace("\t", " .... "))

    print(f"\n=== 8. ALL PENDENTE ITEMS ({audit['pendente_count']}) ===")
    for idx, item in enumerate(audit["pendente"], 1):
        print(f"  {idx:2d}. [{item['section']}] {item['placeholder']}")

    print("\n=== FINAL VERIFICATION RESULT ===")
    if failures:
        print(f"FAILED with {len(failures)} issue(s):")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)
    print("ALL CHECKS PASSED WITH ZERO FAILURES!")


if __name__ == "__main__":
    main()
