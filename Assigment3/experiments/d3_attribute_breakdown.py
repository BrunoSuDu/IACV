"""D3: Breakdown of detection recall by face height, WIDER attributes, and crowd size (0.5 operating point + 0.02 AP)."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import tomllib
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.d1_wider_eval import DETECTOR_COLORS, DETECTOR_LABELS, dependency_versions
from src.data.wider import WiderImage, load_wider_val
from src.eval.wider_eval import (
    Predictions,
    evaluate_operating_point,
    evaluate_subset_pr,
    load_predictions,
    normalize_scores,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "d3.toml"

HEIGHT_BINS = [
    ("<16", 0.0, 16.0),
    ("[16,32)", 16.0, 32.0),
    ("[32,64)", 32.0, 64.0),
    ("[64,128)", 64.0, 128.0),
    (">=128", 128.0, float("inf")),
]

ATTR_SPECS = {
    "pose": {0: "typical", 1: "atypical"},
    "occlusion": {0: "none", 1: "partial", 2: "heavy"},
    "blur": {0: "clear", 1: "normal", 2: "heavy"},
    "illumination": {0: "normal", 1: "extreme"},
    "expression": {0: "typical", 1: "exaggerated"},
}

CROWD_BINS = [
    ("1", 1, 1),
    ("2-5", 2, 5),
    ("6-20", 6, 20),
    (">20", 21, 10**9),
]


def _subset_preds(raw_preds: Predictions, images: list[WiderImage]) -> Predictions:
    sub: Predictions = {}
    for img in images:
        arr = raw_preds.get(img.event, {}).get(img.stem)
        if arr is None:
            arr = np.empty((0, 5), dtype=np.float64)
        sub.setdefault(img.event, {})[img.stem] = arr
    return sub


def compute_attribute_recalls(
    images: list[WiderImage],
    gt_statuses: list[np.ndarray],
) -> tuple[list[dict[str, object]], dict[str, list[dict[str, object]]]]:
    """Compute recall across height bins and WIDER attributes for valid GT faces (invalid == 0)."""
    heights = []
    matched = []
    attrs: dict[str, list[np.ndarray]] = {k: [] for k in ATTR_SPECS}

    for img, status in zip(images, gt_statuses, strict=True):
        valid = img.invalid == 0
        if not np.any(valid):
            continue
        heights.append(img.boxes[valid, 3])
        matched.append(status[valid] == 1)
        for key in ATTR_SPECS:
            attrs[key].append(getattr(img, key)[valid])

    all_h = np.concatenate(heights)
    all_m = np.concatenate(matched)

    height_rows: list[dict[str, object]] = []
    for label, lo, hi in HEIGHT_BINS:
        sel = (all_h >= lo) & (all_h < hi)
        n = int(np.sum(sel))
        tp = int(np.sum(all_m[sel]))
        height_rows.append({
            "bin": label,
            "gt_count": n,
            "tp": tp,
            "recall": tp / n if n > 0 else 0.0,
        })

    attr_tables: dict[str, list[dict[str, object]]] = {}
    for key, mapping in ATTR_SPECS.items():
        vals = np.concatenate(attrs[key])
        rows = []
        for code, name in mapping.items():
            sel = vals == code
            n = int(np.sum(sel))
            tp = int(np.sum(all_m[sel]))
            rows.append({
                "attribute": key,
                "code": code,
                "label": name,
                "gt_count": n,
                "tp": tp,
                "recall": tp / n if n > 0 else 0.0,
            })
        attr_tables[key] = rows

    return height_rows, attr_tables


def plot_breakdown(
    detectors: list[str],
    results: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    fig.patch.set_facecolor("white")
    n_det = len(detectors)
    width = 0.8 / max(1, n_det)

    # Panel 1: Recall by face height bin
    ax = axes[0, 0]
    ax.set_facecolor("white")
    labels = [b[0] for b in HEIGHT_BINS]
    xs = np.arange(len(labels))
    for i, det in enumerate(detectors):
        vals = [r["recall"] for r in results[det]["height_bins"]]
        ax.bar(xs + (i - (n_det - 1) / 2) * width, vals, width, label=DETECTOR_LABELS.get(det, det),
               color=DETECTOR_COLORS.get(det))
    ax.set_title("Recall@0.5 by Face Height (px)", fontsize=11)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("GT face height bin (px)")
    ax.set_ylabel("Recall (fraction)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    # Panel 2: Recall by key robustness attributes (pose, occlusion, blur)
    ax = axes[0, 1]
    ax.set_facecolor("white")
    attr_keys = [
        ("pose", "typical", "Pose\ntypical"),
        ("pose", "atypical", "Pose\natypical"),
        ("occlusion", "none", "Occ.\nnone"),
        ("occlusion", "partial", "Occ.\npartial"),
        ("occlusion", "heavy", "Occ.\nheavy"),
        ("blur", "clear", "Blur\nclear"),
        ("blur", "heavy", "Blur\nheavy"),
    ]
    xs = np.arange(len(attr_keys))
    for i, det in enumerate(detectors):
        vals = []
        for a, lbl, _ in attr_keys:
            row = next(r for r in results[det]["attributes"][a] if r["label"] == lbl)
            vals.append(row["recall"])
        ax.bar(xs + (i - (n_det - 1) / 2) * width, vals, width, label=DETECTOR_LABELS.get(det, det),
               color=DETECTOR_COLORS.get(det))
    ax.set_title("Recall@0.5 by Pose, Occlusion & Blur", fontsize=11)
    ax.set_xticks(xs)
    ax.set_xticklabels([k[2] for k in attr_keys], fontsize=8.5)
    ax.set_ylabel("Recall (fraction)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    # Panel 3: Crowd-group Recall@0.5
    ax = axes[1, 0]
    ax.set_facecolor("white")
    clabels = [c[0] for c in CROWD_BINS]
    xs = np.arange(len(clabels))
    for i, det in enumerate(detectors):
        vals = [r["recall"] for r in results[det]["crowd_groups"]]
        ax.bar(xs + (i - (n_det - 1) / 2) * width, vals, width, label=DETECTOR_LABELS.get(det, det),
               color=DETECTOR_COLORS.get(det))
    ax.set_title("Recall@0.5 by Valid Faces per Image", fontsize=11)
    ax.set_xticks(xs)
    ax.set_xticklabels(clabels)
    ax.set_xlabel("Valid GT faces per image")
    ax.set_ylabel("Recall (fraction)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    # Panel 4: Crowd-group AP (0.02 scan)
    ax = axes[1, 1]
    ax.set_facecolor("white")
    for i, det in enumerate(detectors):
        vals = [r["ap"] for r in results[det]["crowd_groups"]]
        ax.bar(xs + (i - (n_det - 1) / 2) * width, vals, width, label=DETECTOR_LABELS.get(det, det),
               color=DETECTOR_COLORS.get(det))
    ax.set_title("Group AP (score ≥ 0.02 scan) by Valid Faces per Image", fontsize=11)
    ax.set_xticks(xs)
    ax.set_xticklabels(clabels)
    ax.set_xlabel("Valid GT faces per image")
    ax.set_ylabel("Average Precision (fraction)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    dataset_root = PROJECT_DIR / cfg["dataset_root"]
    d1_dir = PROJECT_DIR / cfg["d1_dir"]
    output_dir = args.output if args.output is not None else PROJECT_DIR / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    input_size = int(cfg["input_size"])
    op_thresh = float(cfg["operating_score_thresh"])
    ap_thresh = float(cfg["ap_score_thresh"])
    iou_thresh = float(cfg["iou_thresh"])
    detectors = list(cfg["detectors"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("d3")
    t_start = perf_counter()

    images = load_wider_val(dataset_root)
    valid_masks = [img.difficulty_mask("valid") for img in images]
    valid_counts = [int(np.sum(m)) for m in valid_masks]
    zero_valid_images = sum(c == 0 for c in valid_counts)

    crowd_indices: dict[str, list[int]] = {}
    for label, lo, hi in CROWD_BINS:
        crowd_indices[label] = [idx for idx, c in enumerate(valid_counts) if lo <= c <= hi]
    log.info(
        "WIDER val: %d images (%d with 0 valid GT). Crowd groups: %s",
        len(images), zero_valid_images, {k: len(v) for k, v in crowd_indices.items()},
    )

    results_by_det: dict[str, dict[str, object]] = {}
    for det_name in detectors:
        pred_path = d1_dir / f"preds_{det_name}_{input_size}.npz"
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing D1 raw predictions for {det_name}: {pred_path}")
        raw_preds = load_predictions(pred_path)

        op = evaluate_operating_point(images, raw_preds, valid_masks, score_thresh=op_thresh, iou_thresh=iou_thresh)
        height_rows, attr_tables = compute_attribute_recalls(images, op["gt_statuses"])

        crowd_rows = []
        for label, _, _ in CROWD_BINS:
            idxs = crowd_indices[label]
            sub_imgs = [images[i] for i in idxs]
            sub_masks = [valid_masks[i] for i in idxs]
            sub_op = evaluate_operating_point(sub_imgs, raw_preds, sub_masks, score_thresh=op_thresh, iou_thresh=iou_thresh)
            sub_preds = normalize_scores(_subset_preds(raw_preds, sub_imgs))
            sub_pr = evaluate_subset_pr(sub_imgs, sub_preds, sub_masks, iou_thresh=iou_thresh)
            crowd_rows.append({
                "group": label,
                "images": len(sub_imgs),
                "gt_count": sub_op["gt_count"],
                "tp": sub_op["tp"],
                "fp": sub_op["fp"],
                "fn": sub_op["fn"],
                "ignored_predictions": sub_op["ignored_predictions"],
                "precision": sub_op["precision"],
                "recall": sub_op["recall"],
                "f1": sub_op["f1"],
                "ap": float(sub_pr["ap"]),
                "max_recall_at_002": float(sub_pr["max_recall"]),
            })

        results_by_det[det_name] = {
            "predictions_source": str(pred_path.relative_to(PROJECT_DIR)),
            "overall_at_05": {
                "gt_count": op["gt_count"],
                "tp": op["tp"],
                "fp": op["fp"],
                "fn": op["fn"],
                "ignored_predictions": op["ignored_predictions"],
                "precision": op["precision"],
                "recall": op["recall"],
                "f1": op["f1"],
            },
            "height_bins": height_rows,
            "attributes": attr_tables,
            "crowd_groups": crowd_rows,
        }
        log.info(
            "%-10s @0.5 | P=%.4f R=%.4f F1=%.4f | h<16 R=%.4f | pose=atyp R=%.4f | occ=heavy R=%.4f",
            det_name,
            op["precision"],
            op["recall"],
            op["f1"],
            height_rows[0]["recall"],
            attr_tables["pose"][1]["recall"],
            attr_tables["occlusion"][2]["recall"],
        )

    # Save CSVs
    with (output_dir / "attribute_recall.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["detector", "group_type", "category", "gt_count", "tp", "recall_at_05"])
        for det in detectors:
            for r in results_by_det[det]["height_bins"]:
                writer.writerow([det, "height_px", r["bin"], r["gt_count"], r["tp"], f"{r['recall']:.6f}"])
            for attr_name, rows in results_by_det[det]["attributes"].items():
                for r in rows:
                    writer.writerow([det, attr_name, r["label"], r["gt_count"], r["tp"], f"{r['recall']:.6f}"])

    with (output_dir / "crowd_groups.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "detector", "crowd_group", "images", "gt_count", "tp", "fp", "fn",
            "precision_at_05", "recall_at_05", "f1_at_05", "ap_from_002",
        ])
        for det in detectors:
            for r in results_by_det[det]["crowd_groups"]:
                writer.writerow([
                    det, r["group"], r["images"], r["gt_count"], r["tp"], r["fp"], r["fn"],
                    f"{r['precision']:.6f}", f"{r['recall']:.6f}", f"{r['f1']:.6f}", f"{r['ap']:.6f}",
                ])

    plot_breakdown(detectors, results_by_det, output_dir / "breakdown.png")

    metrics = {
        "experiment": "D3",
        "config_file": str(args.config.relative_to(PROJECT_DIR)) if args.config.is_relative_to(PROJECT_DIR) else str(args.config),
        "seed": int(cfg["seed"]),
        "dataset": "WIDER FACE val",
        "images": len(images),
        "zero_valid_gt_images": zero_valid_images,
        "input_size": input_size,
        "operating_score_thresh": op_thresh,
        "ap_score_thresh": ap_thresh,
        "iou_thresh": iou_thresh,
        "dependencies": dependency_versions(),
        "detectors": results_by_det,
        "total_elapsed_s": perf_counter() - t_start,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info("D3 completed in %.2fs", metrics["total_elapsed_s"])


if __name__ == "__main__":
    main()
