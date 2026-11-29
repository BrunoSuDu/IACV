"""Generate docs/results_summary.md deterministically from local results JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    return data if isinstance(data, dict) else None


def _f4(value: object) -> str:
    return f"{float(value):.4f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def _f2(value: object) -> str:
    return f"{float(value):.2f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def _pct(value: object) -> str:
    return f"{float(value) * 100:.1f}%" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def _num(value: object) -> str:
    return f"{int(value):,}" if isinstance(value, int) and not isinstance(value, bool) else "—"


def _section_splits_and_padding(results_dir: Path) -> list[str]:
    lines = ["## 1. Data Splits and Tight-Crop Padding Selection", ""]
    utk = _load_json(results_dir / "splits" / "utkface_metrics.json")
    expr = _load_json(results_dir / "splits" / "expression_metrics.json")
    if utk is None and expr is None:
        lines.extend(["Result files missing.", ""])
    else:
        lines.extend([
            "| Dataset / Split | Raw Files | Kept After Deduplication | Notes |",
            "| --- | ---: | ---: | --- |",
        ])
        if utk is not None:
            parts = utk.get("partitions", {})
            lines.append(
                f"| UTKFace (total) | {_num(utk.get('input_files'))} | {_num(utk.get('kept'))} | "
                f"train {_num(parts.get('train'))} / val {_num(parts.get('validation'))} / test {_num(parts.get('test'))} |"
            )
        if expr is not None:
            parts = expr.get("partitions", {})
            for key, title in (
                ("affectnet_train", "AffectNet Aligned train"),
                ("affectnet_validation", "AffectNet Aligned val"),
                ("affectnet_test", "AffectNet Aligned test"),
                ("btfer_test", "BTFER (full release as cross-dataset test)"),
            ):
                p = parts.get(key)
                if isinstance(p, dict):
                    lines.append(
                        f"| {title} | {_num(p.get('input'))} | {_num(p.get('kept'))} | "
                        f"source split `{p.get('source_split')}` |"
                    )
        lines.extend([
            "",
            "Sources: `results/splits/utkface_metrics.json`, `results/splits/expression_metrics.json`",
            "",
        ])

    pad = _load_json(results_dir / "C_pad_select" / "metrics.json")
    lines.extend(["### Tight-Crop Padding Ratio Selection (AffectNet val)", ""])
    if pad is None:
        lines.extend(["Result files missing.", ""])
    else:
        samples = pad.get("samples", 0)
        lines.extend([
            "| Padding per Side | Single-Face Match | Match Rate | Zero Faces | Multiple Faces | Mean Detection Score |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for cand in pad.get("candidates", []):
            ratio = cand.get("padding_ratio")
            ratio_str = f"{float(ratio) * 100:.0f}%" if isinstance(ratio, (int, float)) else "—"
            lines.append(
                f"| {ratio_str} | {cand.get('matched')}/{samples} | {_pct(cand.get('match_rate'))} | "
                f"{cand.get('no_face')} | {cand.get('multiple_faces')} | {_f4(cand.get('mean_detection_score'))} |"
            )
        lines.extend(["", "Source: `results/C_pad_select/metrics.json`", ""])
    return lines


def _section_detection(results_dir: Path) -> list[str]:
    lines = ["## 2. Face Detection (WIDER FACE val, D0–D4)", ""]

    d0 = _load_json(results_dir / "D0" / "metrics.json")
    lines.extend(["### D0: SCRFD Inference and Reference Parity", ""])
    if d0 is None:
        lines.extend(["Result files missing.", ""])
    else:
        lines.extend([
            "| Model | Candidates (score≥0.02) | Box Max Error (px) | 5-Point Max Error (px) | Final Box Min IoU | Final Score Max Diff |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, info in d0.get("models", {}).items():
            lines.append(
                f"| `{name}` | {_num(info.get('candidates'))} | {_f4(info.get('box_max_abs_error'))} | "
                f"{_f4(info.get('landmark_max_abs_error'))} | {_f4(info.get('final_min_iou'))} | "
                f"{_f4(info.get('final_max_score_error'))} |"
            )
        lines.extend(["", "Source: `results/D0/metrics.json`", ""])

    d1 = _load_json(results_dir / "D1" / "metrics.json")
    lines.extend(["### D1: 640×640 Baseline AP (score≥0.02, NMS=0.4)", ""])
    if d1 is None:
        lines.extend(["Result files missing.", ""])
    else:
        lines.extend([
            "| Detector | Device | Easy AP | Medium AP | Hard AP | Easy Max Recall | Medium Max Recall | Hard Max Recall |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, info in d1.get("detectors", {}).items():
            ap = info.get("ap", {})
            rec = info.get("max_recall", {})
            lines.append(
                f"| `{name}` | {info.get('device')} | {_f4(ap.get('easy'))} | {_f4(ap.get('medium'))} | "
                f"{_f4(ap.get('hard'))} | {_f4(rec.get('easy'))} | {_f4(rec.get('medium'))} | {_f4(rec.get('hard'))} |"
            )
        ref = d1.get("reference_parity_check", {})
        if isinstance(ref, dict) and ref:
            lines.extend([
                "",
                f"Upstream `wider_evaluation` parity check (`{ref.get('detector')}`): passed={ref.get('passed')}, "
                f"Easy/Medium/Hard max abs diff `{ref.get('max_abs_diff')}`.",
            ])
        lines.extend(["", "Sources: `results/D1/metrics.json`, `results/D1/summary.csv`", ""])

    d2 = _load_json(results_dir / "D2" / "metrics.json")
    d4 = _load_json(results_dir / "D4" / "metrics.json")
    lines.extend(["### D2 × D4: Resolution and Model Accuracy–Latency Trade-Off", ""])
    if d2 is None:
        lines.extend(["Result files missing.", ""])
    else:
        d4_lookup: dict[tuple[str, int, str], dict] = {}
        if d4 is not None:
            for item in d4.get("benchmarks", []):
                key = (str(item.get("detector")), int(item.get("input_size", 0)), str(item.get("actual_device")))
                d4_lookup[key] = item
        lines.extend([
            "| Detector | Input Size | Easy AP | Medium AP | Hard AP | GPU Median / p95 (ms) | CPU Median / p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in d2.get("results", []):
            det = str(row.get("detector"))
            size = int(row.get("input_size", 0))
            gpu_med = d4_lookup.get((det, size, "cuda"), {}).get("median_ms", row.get("gpu_median_ms"))
            gpu_p95 = d4_lookup.get((det, size, "cuda"), {}).get("p95_ms", row.get("gpu_p95_ms"))
            cpu_med = d4_lookup.get((det, size, "cpu"), {}).get("median_ms", row.get("cpu_median_ms"))
            cpu_p95 = d4_lookup.get((det, size, "cpu"), {}).get("p95_ms", row.get("cpu_p95_ms"))
            gpu_text = f"{_f2(gpu_med)} / {_f2(gpu_p95)}" if gpu_med is not None else "—"
            cpu_text = f"{_f2(cpu_med)} / {_f2(cpu_p95)}" if cpu_med is not None else "—"
            lines.append(
                f"| `{det}` | {size} | {_f4(row.get('easy_ap'))} | {_f4(row.get('medium_ap'))} | "
                f"{_f4(row.get('hard_ap'))} | {gpu_text} | {cpu_text} |"
            )
        lines.extend(["", "Sources: `results/D2/metrics.json`, `results/D4/metrics.json`", ""])

    d3 = _load_json(results_dir / "D3" / "metrics.json")
    lines.extend(["### D3: Attribute-Binned Recall (score≥0.5) and Crowd-Size Breakdown", ""])
    if d3 is None:
        lines.extend(["Result files missing.", ""])
    else:
        dets = d3.get("detectors", {})
        det_names = [d for d in ("scrfd_10g", "scrfd_500m", "yunet") if d in dets]
        if not det_names:
            det_names = list(dets.keys())

        # Height bins & attributes
        lines.extend([
            "#### Recall by Face Height and Attribute Bins (score≥0.5)",
            "",
            "| Dimension | Group | Valid GT | " + " | ".join(f"`{d}` Recall" for d in det_names) + " |",
            "| --- | --- | ---: | " + " | ".join("---:" for _ in det_names) + " |",
        ])
        first = dets[det_names[0]]
        for idx, hb in enumerate(first.get("height_bins", [])):
            vals = [_f4(dets[d]["height_bins"][idx]["recall"]) for d in det_names]
            lines.append(f"| Face height (px) | `{hb['bin']}` | {_num(hb['gt_count'])} | " + " | ".join(vals) + " |")
        for attr_key, attr_title in (
            ("occlusion", "Occlusion"),
            ("blur", "Blur"),
            ("pose", "Pose"),
            ("illumination", "Illumination"),
            ("expression", "Expression"),
        ):
            attr_rows = first.get("attributes", {}).get(attr_key, [])
            for idx, item in enumerate(attr_rows):
                vals = [_f4(dets[d]["attributes"][attr_key][idx]["recall"]) for d in det_names]
                lines.append(
                    f"| {attr_title} | `{item['label']}` | {_num(item['gt_count'])} | " + " | ".join(vals) + " |"
                )
        lines.extend(["", "Sources: `results/D3/metrics.json`, `results/D3/attribute_recall.csv`", ""])

        # Crowd groups
        lines.extend([
            "#### Breakdown by Valid Faces per Image (Operating Point score≥0.5 and AP@0.02)",
            "",
            "| Faces per Image | Images | Valid GT | Detector | Precision@0.5 | Recall@0.5 | F1@0.5 | AP@0.02 |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ])
        for idx, grp in enumerate(first.get("crowd_groups", [])):
            for d in det_names:
                g = dets[d]["crowd_groups"][idx]
                lines.append(
                    f"| `{grp['group']}` | {_num(g['images'])} | {_num(g['gt_count'])} | `{d}` | "
                    f"{_f4(g['precision'])} | {_f4(g['recall'])} | {_f4(g['f1'])} | {_f4(g['ap'])} |"
                )
        lines.extend([
            "",
            f"Images with zero valid GT: {d3.get('zero_valid_gt_images', 0)}.",
            "",
            "Sources: `results/D3/metrics.json`, `results/D3/crowd_groups.csv`",
            "",
        ])
    return lines


def _section_age_gender(results_dir: Path) -> list[str]:
    lines = ["## 3. Apparent Age and Gender Label (Dataset-Defined) (UTKFace)", ""]
    p2 = _load_json(results_dir / "P2_test" / "metrics.json")
    if p2 is None:
        lines.extend(["Result files missing.", ""])
        return lines

    models = p2.get("models", {})
    model_names = [m for m in ("B0_genderage", "B2_regression", "B2_groups") if m in models] or list(models.keys())

    lines.extend([
        "### Overall Performance (Validation Set and Held-Out Test Set)",
        "",
        "| Model | Test Detection Coverage | Val MAE / RMSE (yr) | Test MAE / RMSE (yr) | `q` (yr) | 80% Interval Coverage | Mean Interval Width (yr) | Test Gender Acc | Test Gender Macro-F1 | `τ_g` | Selective Acceptance | Accepted Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in model_names:
        m = models[name]
        det = m.get("test_detection", {})
        val_s = m.get("val_summary", {})
        age = m.get("test_age", {})
        itv = age.get("interval", {})
        gen = m.get("test_gender", {})
        sel = m.get("test_gender_selective", {})
        lines.append(
            f"| `{name}` | {det.get('matched')}/{det.get('total')} ({_pct(det.get('coverage'))}) | "
            f"{_f2(val_s.get('age_mae'))} / {_f2(val_s.get('age_rmse'))} | "
            f"{_f2(age.get('mae'))} / {_f2(age.get('rmse'))} | "
            f"{_f2(itv.get('q'))} | {_pct(itv.get('coverage'))} | {_f2(itv.get('mean_width'))} | "
            f"{_f4(gen.get('accuracy'))} | {_f4(gen.get('macro_f1'))} | "
            f"{_f4(sel.get('tau'))} | {_pct(sel.get('acceptance_rate'))} | {_pct(sel.get('accepted_accuracy'))} |"
        )
    lines.extend(["", "Source: `results/P2_test/metrics.json`", ""])

    # Training validation checkpoints summary
    b2_reg = _load_json(results_dir / "B2_regression" / "val_metrics.json")
    b2_grp = _load_json(results_dir / "B2_groups" / "val_metrics.json")
    if b2_reg is not None or b2_grp is not None:
        lines.extend([
            "### Self-Trained B2 Validation Cache Metrics",
            "",
            "| Experiment | Best / Total Epochs | Val Samples | Val MAE (yr) | Val RMSE (yr) | Val Gender Macro-F1 | ONNX Max Error |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for exp_name, data in (("B2_regression", b2_reg), ("B2_groups", b2_grp)):
            if data is None:
                continue
            parity = data.get("onnx", {}).get("parity_max_abs_diff", {}) if isinstance(data.get("onnx"), dict) else {}
            diffs = [
                float(v)
                for batch_dict in parity.values()
                if isinstance(batch_dict, dict)
                for v in batch_dict.values()
                if isinstance(v, (int, float))
            ]
            max_diff = f"{max(diffs):.2e}" if diffs else "—"
            lines.append(
                f"| `{exp_name}` | {data.get('best_epoch')}/{data.get('epochs_ran')} | {_num(data.get('val_samples'))} | "
                f"{_f2(data.get('val_age', {}).get('mae'))} | {_f2(data.get('val_age', {}).get('rmse'))} | "
                f"{_f4(data.get('val_gender', {}).get('macro_f1'))} | {max_diff} |"
            )
        lines.extend([
            "",
            "Sources: `results/B2_regression/val_metrics.json`, `results/B2_groups/val_metrics.json`",
            "",
        ])

    # Per-class gender P/R/F1 and confusion matrix counts
    lines.extend([
        "### Gender Label Per-Class Precision / Recall / F1 and Confusion Matrix Counts (Test Set)",
        "",
        "| Model | Class | Support | Precision | Recall | F1 | Confusion Matrix (true male→[m,f] / true female→[m,f]) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for name in model_names:
        gen = models[name].get("test_gender", {})
        cm = gen.get("confusion_matrix", {}).get("counts", [[0, 0], [0, 0]])
        cm_str = f"male→[{cm[0][0]}, {cm[0][1]}] / female→[{cm[1][0]}, {cm[1][1]}]"
        for idx, pc in enumerate(gen.get("per_class", [])):
            lines.append(
                f"| `{name}` | `{pc['label']}` | {_num(pc['support'])} | {_f4(pc['precision'])} | "
                f"{_f4(pc['recall'])} | {_f4(pc['f1'])} | {cm_str if idx == 0 else ''} |"
            )
    lines.extend(["", "Source: `results/P2_test/metrics.json`", ""])

    # Age group MAE
    first_m = models[model_names[0]]
    age_groups = first_m.get("test_age", {}).get("by_age_group", [])
    if age_groups:
        lines.extend([
            "### MAE by Age Group (Test Set, Years)",
            "",
            "| Age Group | Samples | " + " | ".join(f"`{m}` MAE" for m in model_names) + " |",
            "| --- | ---: | " + " | ".join("---:" for _ in model_names) + " |",
        ])
        for idx, grp in enumerate(age_groups):
            vals = [_f2(models[m]["test_age"]["by_age_group"][idx]["mae"]) for m in model_names]
            lines.append(f"| `{grp['label']}` | {_num(grp['count'])} | " + " | ".join(vals) + " |")
        lines.extend(["", "Source: `results/P2_test/metrics.json`", ""])

    # Gender accuracy by race (UTKFace demographic labels)
    races = list(first_m.get("test_gender_by_race", {}).keys())
    if races:
        lines.extend([
            "### Gender Label Accuracy and Age MAE by UTKFace Race Group (Test Set)",
            "",
            "| Group | Samples | "
            + " | ".join(f"`{m}` Gender Acc / Age MAE" for m in model_names)
            + " |",
            "| --- | ---: | " + " | ".join("---:" for _ in model_names) + " |",
        ])
        for race in races:
            count = first_m["test_gender_by_race"][race]["count"]
            cells = [
                f"{_f4(models[m]['test_gender_by_race'][race]['accuracy'])} / "
                f"{_f2(models[m]['test_age']['by_race'][race]['mae'])}"
                for m in model_names
            ]
            lines.append(f"| `{race}` | {_num(count)} | " + " | ".join(cells) + " |")
        lines.extend(["", "Source: `results/P2_test/metrics.json`", ""])

    # Imaging condition bins MAE
    cond_dict = first_m.get("test_imaging_conditions", {})
    if cond_dict:
        lines.extend([
            "### Test Age MAE by Imaging-Condition Quartile Bins (Bin Edges from Validation Set, Years)",
            "",
            "| Condition | Bin | Samples | " + " | ".join(f"`{m}` MAE" for m in model_names) + " |",
            "| --- | --- | ---: | " + " | ".join("---:" for _ in model_names) + " |",
        ])
        for cond_key, cond_title in (
            ("face_height_px", "Face height (px)"),
            ("crop_brightness", "Crop brightness"),
            ("laplacian_var", "Blur (Laplacian variance)"),
            ("yaw_proxy", "5-point yaw proxy"),
        ):
            bins = cond_dict.get(cond_key, [])
            for idx, b in enumerate(bins):
                vals = [_f2(models[m]["test_imaging_conditions"][cond_key][idx]["mae"]) for m in model_names]
                lines.append(f"| {cond_title} | `{b['bin']}` | {_num(b['count'])} | " + " | ".join(vals) + " |")
        lines.extend(["", "Source: `results/P2_test/metrics.json`", ""])

    return lines


def _section_expression(results_dir: Path) -> list[str]:
    lines = ["## 4. Facial Expression (AffectNet and BTFER)", ""]

    # E1 ablations on AffectNet val
    ablation_specs = [
        ("E1_weighted", "inverse-frequency weights + constant zero border", results_dir / "E1_weighted" / "val_metrics.json"),
        ("E1_unweighted", "unweighted + constant zero border", results_dir / "E1_unweighted" / "val_metrics.json"),
        ("E1_weighted_rep", "inverse-frequency weights + replicate border", results_dir / "E1_weighted_rep" / "val_metrics.json"),
    ]
    loaded_ablations = [(name, desc, _load_json(path)) for name, desc, path in ablation_specs]
    lines.extend(["### E1 Validation Ablations and Border-Fill Comparison (AffectNet val Cache, 691 Images)", ""])
    if all(data is None for _, _, data in loaded_ablations):
        lines.extend(["Result files missing.", ""])
    else:
        lines.extend([
            "| Experiment | Configuration | Best Epoch | Acc | Balanced Acc | Macro-F1 | `τ_e` (val) | Acceptance | Accepted Error |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, desc, data in loaded_ablations:
            if data is None:
                lines.append(f"| `{name}` | {desc} | Result files missing. | — | — | — | — | — | — |")
                continue
            cls = data.get("val_classification", {})
            sel = data.get("val_selective", {})
            lines.append(
                f"| `{name}` | {desc} | {data.get('best_epoch')}/{data.get('epochs_ran')} | "
                f"{_f4(cls.get('accuracy'))} | {_f4(cls.get('balanced_accuracy'))} | {_f4(cls.get('macro_f1'))} | "
                f"{_f4(sel.get('tau'))} | {_pct(sel.get('acceptance_rate'))} | {_pct(sel.get('accepted_error_rate'))} |"
            )
        lines.extend([
            "",
            "Sources: `results/E1_weighted/val_metrics.json`, `results/E1_unweighted/val_metrics.json`, `results/E1_weighted_rep/val_metrics.json`",
            "",
        ])

    p3 = _load_json(results_dir / "P3_test" / "metrics.json")
    lines.extend(["### Formal In-Domain (AffectNet test) and Cross-Dataset Zero-Fine-Tuning (BTFER) Tests", ""])
    if p3 is None:
        lines.extend(["Result files missing.", ""])
        return lines

    models = p3.get("models", {})
    model_names = [m for m in ("E0_ferplus", "E1_mobilenetv3") if m in models] or list(models.keys())

    lines.extend([
        "| Evaluation Set | Model | Matched / Total (Fallback) | Acc | Balanced Acc | Macro-P | Macro-R | Macro-F1 | `τ_e` | `@τ_e` Acceptance | `@τ_e` Accepted Error |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for split_key, split_title in (
        ("affectnet_test", "AffectNet test (in-domain)"),
        ("btfer_test", "BTFER (cross-dataset, zero fine-tuning)"),
    ):
        for name in model_names:
            part = models[name].get(split_key, {})
            cls = part.get("classification", {})
            sel = part.get("selective", {})
            lines.append(
                f"| {split_title} | `{name}` | {part.get('matched')}/{part.get('total')} ({part.get('fallback')}) | "
                f"{_f4(cls.get('accuracy'))} | {_f4(cls.get('balanced_accuracy'))} | "
                f"{_f4(cls.get('macro_precision'))} | {_f4(cls.get('macro_recall'))} | {_f4(cls.get('macro_f1'))} | "
                f"{_f4(sel.get('tau'))} | {_pct(sel.get('acceptance_rate'))} | {_pct(sel.get('accepted_error_rate'))} |"
            )
    lines.extend(["", "Source: `results/P3_test/metrics.json`", ""])

    # Per-class recall and support
    lines.extend(["### Per-Class Recall and Support (Test Set)", ""])
    for split_key, split_title in (
        ("affectnet_test", "AffectNet test"),
        ("btfer_test", "BTFER"),
    ):
        first_pc = models[model_names[0]].get(split_key, {}).get("classification", {}).get("per_class", [])
        if not first_pc:
            continue
        lines.extend([
            f"#### {split_title}",
            "",
            "| Class | Support | " + " | ".join(f"`{m}` Recall" for m in model_names) + " |",
            "| --- | ---: | " + " | ".join("---:" for _ in model_names) + " |",
        ])
        for idx, pc in enumerate(first_pc):
            vals = [
                _f4(models[m][split_key]["classification"]["per_class"][idx]["recall"])
                for m in model_names
            ]
            lines.append(f"| `{pc['label']}` | {_num(pc['support'])} | " + " | ".join(vals) + " |")
        lines.extend(["", "Source: `results/P3_test/metrics.json`", ""])

    # Top-5 confusion pairs
    lines.extend([
        "### Top-5 Confusion Pairs (Test Set)",
        "",
        "| Evaluation Set | Model | Top-5 Confusions (actual → predicted: count) |",
        "| --- | --- | --- |",
    ])
    for split_key, split_title in (
        ("affectnet_test", "AffectNet test"),
        ("btfer_test", "BTFER"),
    ):
        for name in model_names:
            top5 = models[name].get(split_key, {}).get("classification", {}).get("top_confusions", [])[:5]
            formatted = "; ".join(f"`{c['actual']}→{c['predicted']}` ({c['count']})" for c in top5)
            lines.append(f"| {split_title} | `{name}` | {formatted} |")
    lines.extend(["", "Source: `results/P3_test/metrics.json`", ""])

    return lines


# configs/app.toml binds tau_gender to this accepted-error target on UTKFace val
# (results/threshold_sensitivity/metrics.json, sensitivity.B_gender_error_target).
APP_GENDER_ERROR_TARGET = 0.03


def _gender_target_row(results_dir: Path, target: float) -> dict | None:
    sens = _load_json(results_dir / "threshold_sensitivity" / "metrics.json")
    rows = (sens or {}).get("sensitivity", {}).get("B_gender_error_target", [])
    return next(
        (row for row in rows if row.get("found") and abs(float(row.get("target_error_rate", -1)) - target) < 1e-9),
        None,
    )


def _section_app_validation(results_dir: Path) -> list[str]:
    lines = ["## 5. Current Application Config Validation (`configs/app.toml` Bound Thresholds)", ""]
    utk_b2 = _load_json(results_dir / "v2" / "utkface_b2" / "metrics.json")
    aff_e1 = _load_json(results_dir / "v2" / "affectnet_e1" / "metrics.json")
    if utk_b2 is None and aff_e1 is None:
        lines.extend(["Result files missing.", ""])
        return lines

    lines.extend([
        "| Module / Validation Set | Model Config | Valid Matches / Total | Validation Metrics | Bound Thresholds | Acceptance |",
        "| --- | --- | ---: | --- | --- | --- |",
    ])
    sources = []
    gender_note = None
    if utk_b2 is not None:
        det = utk_b2.get("detection", {})
        age = utk_b2.get("age", {})
        gen = utk_b2.get("gender", {})
        mod = utk_b2.get("model", {})
        target = _gender_target_row(results_dir, APP_GENDER_ERROR_TARGET)
        if target is not None:
            tau_text = f"`τ_g={_f4(target.get('tau_g_val'))}` (accepted error rate ≤{APP_GENDER_ERROR_TARGET:.0%})"
            accepted, valid = target.get("val_accepted"), target.get("val_total")
            acc_rate, err_rate = target.get("val_acceptance_rate"), target.get("val_accepted_error_rate")
            gender_note = (
                f"- Gender label threshold: under the original ≤5% accepted-error target, `B2_regression`'s `τ_g` collapsed to {_f4(gen.get('tau'))} "
                f"(accepting {gen.get('accepted')}/{gen.get('valid')}, almost no abstention); after comparing 1%–5% targets on the validation set, "
                f"the application switched to ≤{APP_GENDER_ERROR_TARGET:.0%}."
            )
        else:
            tau_text = f"`τ_g={_f4(gen.get('tau'))}`"
            accepted, valid = gen.get("accepted"), gen.get("valid")
            acc_rate = (gen["accepted"] / gen["valid"]) if gen.get("valid") else None
            err_rate = (gen["accepted_errors"] / gen["accepted"]) if gen.get("accepted") else None
        lines.append(
            f"| Apparent age & gender label (dataset-defined) (UTKFace val) | `{mod.get('profile')}` (`{mod.get('weights')}`) | "
            f"{det.get('matched')}/{utk_b2.get('samples')} | "
            f"MAE {_f2(age.get('mae'))} yr, gender Macro-F1 {_f4(gen.get('macro_f1'))} | "
            f"`q={_f2(age.get('q'))}`, {tau_text} | "
            f"gender accepted {accepted}/{valid} ({_pct(acc_rate)}), error rate {_pct(err_rate)} |"
        )
        sources.append("`results/v2/utkface_b2/metrics.json`")
        if target is not None:
            sources.append("`results/threshold_sensitivity/metrics.json`")
    if aff_e1 is not None:
        det = aff_e1.get("detection", {})
        ex = aff_e1.get("expression", {})
        mod = aff_e1.get("model", {})
        acc_rate = (ex["accepted"] / ex["valid"]) if ex.get("valid") else None
        err_rate = (ex["accepted_errors"] / ex["accepted"]) if ex.get("accepted") else None
        lines.append(
            f"| Facial expression (AffectNet val, 50% padding) | `{mod.get('profile')}` (`{mod.get('weights')}`) | "
            f"{det.get('matched')}/{aff_e1.get('samples')} | "
            f"Macro-F1 {_f4(ex.get('macro_f1'))} | "
            f"`τ_e={_f4(ex.get('tau'))}` | "
            f"accepted {ex.get('accepted')}/{ex.get('valid')} ({_pct(acc_rate)}), error rate {_pct(err_rate)} |"
        )
        sources.append("`results/v2/affectnet_e1/metrics.json`")
    lines.append("")
    if gender_note is not None:
        lines.extend([gender_note, ""])
    lines.extend([f"Sources: {', '.join(sources)}", ""])
    return lines


def _section_smoke_performance(results_dir: Path) -> list[str]:
    lines = ["## 6. Smoke Performance (Repeated Still-Image Replay, Not a Live Window Benchmark)", ""]
    old_smoke = _load_json(results_dir / "v3" / "smoke_metrics.json")
    new_smoke = _load_json(results_dir / "v3" / "smoke_b2e1" / "metrics.json")

    if old_smoke is None and new_smoke is None:
        lines.extend(["Result files missing.", ""])
        return lines

    lines.extend([
        "### Legacy Config Smoke (`genderage` + `FERPlus`, still `t1.jpg` with 6 faces repeated for 150 frames; does not represent current config)",
        "",
    ])
    if old_smoke is None:
        lines.extend(["Result files missing.", ""])
    else:
        wt = old_smoke.get("window_timings_ms", {})
        lines.extend([
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Resolution / Source FPS / Steady Frames | {old_smoke.get('source_resolution')} / {old_smoke.get('source_fps')} fps / {old_smoke.get('steady_displayed_frames')} frames |",
            f"| Window FPS (legacy models) | {_f2(old_smoke.get('window_fps'))} |",
            f"| Headless throughput (legacy models) | {_f2(old_smoke.get('headless_frames_per_s'))} frames/s |",
            f"| Detection median / p95 (ms) | {_f2(wt.get('detection', {}).get('median'))} / {_f2(wt.get('detection', {}).get('p95'))} |",
            f"| Alignment & embedding median / p95 (ms) | {_f2(wt.get('alignment_embedding', {}).get('median'))} / {_f2(wt.get('alignment_embedding', {}).get('p95'))} |",
            f"| Age & gender median / p95 (ms) | {_f2(wt.get('age_gender', {}).get('median'))} / {_f2(wt.get('age_gender', {}).get('p95'))} |",
            f"| Expression median / p95 (ms) | {_f2(wt.get('expression', {}).get('median'))} / {_f2(wt.get('expression', {}).get('p95'))} |",
            f"| Frame-to-window latency median / p95 (ms) | {_f2(wt.get('display_latency', {}).get('median'))} / {_f2(wt.get('display_latency', {}).get('p95'))} |",
            "",
            "Source: `results/v3/smoke_metrics.json`",
            "",
        ])

    lines.extend([
        "### Current Config Smoke (`B2_regression` + `E1` + `ArcFace`, still `t1.jpg` with 6 faces repeated for 150 frames; full-speed headless throughput, not equivalent to live window FPS)",
        "",
    ])
    if new_smoke is None or not new_smoke.get("runs"):
        lines.extend(["Result files missing.", ""])
    else:
        run = new_smoke["runs"][0]
        st = run.get("stages_ms", {})
        res = run.get("resources", {})
        e2e = run.get("end_to_end_latency_ms", {})
        devs = run.get("devices", {})
        lines.extend([
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Resolution / Source FPS / Steady Processed Frames | {run.get('source_resolution')} / {_f2(run.get('source_fps'))} fps / {run.get('steady_processed_frames')} frames (excluding first {run.get('warmup_frames_excluded')} frames) |",
            f"| Devices (detector / encoder / age & gender / expression) | `{devs.get('detector')}` / `{devs.get('encoder')}` / `{devs.get('age_gender')}` / `{devs.get('expression')}` |",
            f"| Headless throughput (6-face still) | {_f2(run.get('headless_throughput_fps'))} frames/s |",
            f"| Pipeline total median / p95 (ms) | {_f2(e2e.get('median'))} / {_f2(e2e.get('p95'))} |",
            f"| Read median / p95 (ms) | {_f2(st.get('read', {}).get('median'))} / {_f2(st.get('read', {}).get('p95'))} |",
            f"| Detection median / p95 (ms) | {_f2(st.get('detection', {}).get('median'))} / {_f2(st.get('detection', {}).get('p95'))} |",
            f"| Alignment & embedding median / p95 (ms) | {_f2(st.get('alignment_embedding', {}).get('median'))} / {_f2(st.get('alignment_embedding', {}).get('p95'))} |",
            f"| Age & gender median / p95 (ms) | {_f2(st.get('age_gender', {}).get('median'))} / {_f2(st.get('age_gender', {}).get('p95'))} |",
            f"| Expression median / p95 (ms) | {_f2(st.get('expression', {}).get('median'))} / {_f2(st.get('expression', {}).get('p95'))} |",
            f"| Process CPU median / peak (%) | {_f2(res.get('cpu_percent', {}).get('median'))} / {_f2(res.get('cpu_percent', {}).get('peak'))} |",
            f"| Process memory median / peak (MiB) | {_f2(res.get('memory_mib', {}).get('median'))} / {_f2(res.get('memory_mib', {}).get('peak'))} |",
            f"| GPU utilization median / peak (%) | {_f2(res.get('gpu_percent', {}).get('median'))} / {_f2(res.get('gpu_percent', {}).get('peak'))} |",
            f"| VRAM used median / peak (MiB) | {_f2(res.get('gpu_used_mib', {}).get('median'))} / {_f2(res.get('gpu_used_mib', {}).get('peak'))} (total {_f2(res.get('gpu_total_mib'))}) |",
            "",
            "Source: `results/v3/smoke_b2e1/metrics.json`",
            "",
        ])
    if old_smoke is not None and new_smoke is not None:
        lines.extend([
            "> **The two smoke runs are not directly comparable.** They used different source resolutions (1280×720 vs. 1280×886) and ran at different times "
            "under different ONNX Runtime session settings and resource sampling conditions; unchanged detection and ArcFace stages also shifted. "
            "Throughput differences cannot be attributed to B2/E1; compare old and new configs on the same video in one session.",
            "",
        ])
    return lines


def _section_perf_ab(results_dir: Path) -> list[str]:
    lines = ["## 7. Performance Comparison (Same-Session A/B)", ""]
    perf = _load_json(results_dir / "perf_ab" / "metrics.json")
    if perf is None:
        lines.extend(["Result files missing.", ""])
        return lines

    env = perf.get("environment", {})
    video = perf.get("video", {})
    variants = perf.get("variants", {})
    parity = perf.get("b_vs_c_output_parity", {})
    battery = env.get("battery", {})

    lines.extend([
        f"- Environment: `{env.get('gpu_name')}` (driver `{env.get('driver_version')}`), "
        f"ONNX Runtime `{env.get('onnxruntime_version')}`, AC power=`{battery.get('power_plugged')}`, "
        f"pre-run 5 s system CPU `{_f2(env.get('pre_run_cpu_5s_percent'))}%`, "
        f"initial GPU utilization `{_f2(env.get('gpu_util_percent'))}%`, other GPU compute processes `{len(env.get('gpu_compute_processes', []))}`.",
        f"- Protocol: `{video.get('source_image')}` letterboxed to `{video.get('resolution')}`, "
        f"{_f2(video.get('fps'))} fps, {video.get('frames')} frames MP4 (6 faces/frame); identity, apparent age & gender label, and facial expression enabled, `frame_step=1`; "
        f"separate subprocesses alternated `A B C D E F / F E D C B A / A B C D E F` for 3 repeats, dropping the first {perf.get('warmup_frames')} frames each run.",
        "",
        "| Variant | Configuration | Device | Throughput Median [Range] (frames/s) | Pipeline Median / p95 (ms) | Detection (ms) | Align+Embed (ms) | Age & Gender (ms) | Expression (ms) | RAM / VRAM Median (MiB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for code in ("A", "B", "C", "D", "E", "F"):
        v = variants.get(code)
        if not isinstance(v, dict):
            continue
        devs = v.get("devices", {})
        dev_short = "cuda" if all(devs.get(k) == "cuda" for k in ("detector", "encoder", "age_gender", "expression")) else "cpu"
        fps = v.get("headless_throughput_fps", {})
        e2e = v.get("end_to_end_latency_ms", {})
        st = v.get("stages_ms", {})
        res = v.get("resources", {})
        lines.append(
            f"| `{code}` | {v.get('name')} | `{dev_short}` | "
            f"{_f2(fps.get('median'))} [{_f2(fps.get('min'))}–{_f2(fps.get('max'))}] | "
            f"{_f2(e2e.get('median'))} / {_f2(e2e.get('p95'))} | "
            f"{_f2(st.get('detection', {}).get('median'))} / {_f2(st.get('detection', {}).get('p95'))} | "
            f"{_f2(st.get('alignment_embedding', {}).get('median'))} / {_f2(st.get('alignment_embedding', {}).get('p95'))} | "
            f"{_f2(st.get('age_gender', {}).get('median'))} / {_f2(st.get('age_gender', {}).get('p95'))} | "
            f"{_f2(st.get('expression', {}).get('median'))} / {_f2(st.get('expression', {}).get('p95'))} | "
            f"{_f2(res.get('memory_mib', {}).get('median'))} / {_f2(res.get('gpu_used_mib', {}).get('median'))} |"
        )
    lines.append("")
    if isinstance(parity, dict) and "mismatched_frames" in parity:
        lines.append(
            f"- Shared 224×224 crop parity check (B vs. C, run 1): mismatched frames `{parity.get('mismatched_frames')}/{parity.get('frames_compared')}`."
        )
    lines.extend([
        "- Note: this table measures full-speed headless throughput on a 6-face still video and is not equivalent to live window FPS; final app detector confirmation uses Scene 4 (two enrolled people, 30 fps) per Section 8 of the design (see Section 9 below).",
        "",
        "Sources: `results/perf_ab/metrics.json`, `results/perf_ab/summary.csv`, `results/perf_ab/summary.md`",
        "",
    ])
    return lines


def _frac(block: object) -> str:
    return str(block.get("fraction", "—")) if isinstance(block, dict) else "—"


def _section_identity_photos(results_dir: Path) -> list[str]:
    lines = ["## 8. Identity Recognition (Phone Photos)", ""]
    base = results_dir / "identity" / "photos"
    fit = _load_json(base / "fit_threshold" / "metrics.json")
    ev = _load_json(base / "evaluate" / "metrics.json")
    if fit is None or ev is None:
        lines.extend(["Result files missing.", ""])
        return lines
    ov = ev.get("overall", {})
    lines.extend([
        f"- Threshold calibration (val): b = {_f4(fit.get('b'))}, c = {_f4(fit.get('c'))}, τ = {_f4(fit.get('tau'))}; "
        f"{_num(fit.get('enrolled_people'))} enrolled, {_num(fit.get('unenrolled_people'))} unenrolled, "
        f"{_num(fit.get('valid_probes'))} valid validation probes.",
        "",
        "| Metric (test) | Result |",
        "| --- | --- |",
        f"| Valid probes | {_frac(ov.get('valid_probe_coverage'))} |",
        f"| Closed-set Rank-1 | {_frac(ov.get('closed_set_rank1'))} |",
        f"| Correct identification (≥ τ) | {_frac(ov.get('correct_identified'))} |",
        f"| False reject (FRR) | {_frac(ov.get('frr'))} |",
        f"| Wrong identity | {_frac(ov.get('wrong_identity'))} |",
        f"| False accept (FAR) | {_frac(ov.get('far'))} |",
        "",
        "| Condition | Correct Identification | False Accept |",
        "| --- | --- | --- |",
    ])
    for cond, block in ev.get("by_condition", {}).items():
        lines.append(f"| `{cond}` | {_frac(block.get('correct_identified'))} | {_frac(block.get('false_accept'))} |")
    lines.append("")
    k = _load_json(base / "enroll_count" / "metrics.json")
    if k is not None:
        parts = [f"k = {key}: {_pct(v.get('correct_identification_rate', {}).get('mean'))} ± "
                 f"{_pct(v.get('correct_identification_rate', {}).get('std'))}"
                 for key, v in k.get("by_k", {}).items()]
        lines.append(f"- Enrollment count (correct identification rate mean ± std): {'; '.join(parts)}.")
    fs = _load_json(base / "face_size" / "metrics.json")
    if fs is not None:
        parts = [f"{w} px detected {_frac(v.get('detection_coverage'))}, correct {_frac(v.get('correct_identification_rate'))}"
                 for w, v in fs.get("by_target_width_px", {}).items()]
        lines.append(f"- Face size: {'; '.join(parts)}.")
    a1 = _load_json(base / "align_ablation" / "metrics.json")
    if a1 is not None:
        al, un = a1.get("aligned_5pt", {}), a1.get("unaligned_box", {})
        lines.append(
            f"- A1 alignment ablation (val): mean genuine similarity aligned {_f4(al.get('correct_match_similarity', {}).get('mean'))}, "
            f"unaligned {_f4(un.get('correct_match_similarity', {}).get('mean'))}; unaligned false rejects at app τ: "
            f"{_frac(un.get('at_app_tau', {}).get('false_reject'))}.")
    lines.extend(["", "Source: `results/identity/photos/*/metrics.json`", ""])
    return lines


def _section_system_tests(results_dir: Path) -> list[str]:
    lines = ["## 9. System Scenarios, Output Stability, and Two-Person Throughput", ""]
    root = results_dir / "system_tests"
    sessions = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    sessions = [p for p in sessions if (p / "scenarios" / "metrics.json").is_file()]
    if not sessions:
        lines.extend(["Result files missing.", ""])
        return lines
    sess = sessions[-1]
    rel = f"results/system_tests/{sess.name}"
    sc = _load_json(sess / "scenarios" / "metrics.json") or {}
    lines.extend(["| Scenario | Actual | Pass |", "| --- | --- | --- |"])
    for s in sc.get("scenarios", []):
        status = {"pass": "Pass", "fail": "Fail"}.get(s.get("status"), str(s.get("status")))
        lines.append(f"| {s.get('name', '—')} | {s.get('actual_summary', '—')} | {status} |")
    lines.append("")
    if (sess / "scenarios_prompt_times" / "metrics.json").is_file():
        lines.append(
            "- Scene 2 enter/leave boundaries were annotated frame by frame from video (transition frames excluded); prompt-time scoring comparison is in "
            f"`{rel}/scenarios_prompt_times/`.")
    stab = _load_json(sess / "stability" / "metrics.json")
    if stab is not None:
        lines.append(
            f"- Output stability (first 10 s of scene1, {_num(stab.get('processed_frames_in_window'))} frames): flips/s identity "
            f"{_f2(stab.get('identity', {}).get('flips_per_second'))}, gender label "
            f"{_f2(stab.get('gender_label', {}).get('flips_per_second'))}, facial expression "
            f"{_f2(stab.get('facial_expression', {}).get('flips_per_second'))}; apparent age std "
            f"{_f2(stab.get('apparent_age', {}).get('std_ddof0'))} yr.")
    prof = _load_json(sess / "profile_scene4" / "metrics.json")
    if prof is not None:
        fps = sorted(r.get("headless_throughput_fps") for r in prof.get("runs", [])
                     if isinstance(r.get("headless_throughput_fps"), (int, float)))
        if fps:
            lines.append(
                f"- Scene 4 (two people, SCRFD-10G@640, all modules, headless) {len(fps)}-run throughput "
                f"{_f2(fps[0])}–{_f2(fps[-1])} frames/s, median {_f2(fps[len(fps) // 2])} frames/s (≥ 25, keeping 640). "
                "This measures headless throughput, an upper bound on window FPS.")
    lines.extend(["", f"Source: `{rel}/`", ""])
    return lines


def build_summary(results_dir: Path) -> str:
    lines = [
        "# Experiment Results Summary",
        "",
        "Automatically generated by `experiments/make_results_summary.py` from local files under `results/`.",
        "",
    ]
    lines.extend(_section_splits_and_padding(results_dir))
    lines.extend(_section_detection(results_dir))
    lines.extend(_section_age_gender(results_dir))
    lines.extend(_section_expression(results_dir))
    lines.extend(_section_app_validation(results_dir))
    lines.extend(_section_smoke_performance(results_dir))
    lines.extend(_section_perf_ab(results_dir))
    lines.extend(_section_identity_photos(results_dir))
    lines.extend(_section_system_tests(results_dir))
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results", help="results root directory")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_DIR / "docs" / "results_summary.md",
        help="output markdown path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    content = build_summary(args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
