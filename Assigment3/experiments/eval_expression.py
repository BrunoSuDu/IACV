"""P3 Formal Evaluation: Evaluate E0 (FERPlus) and E1 (MobileNetV3-Large) on AffectNet test (intra) & BTFER (cross)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import tomllib
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from experiments.d1_wider_eval import dependency_versions
from src.attributes.models import (
    EXPRESSION_LABELS,
    ExpressionModel,
    _FERPLUS_ORDER,
    _FERPLUS_SIZE,
    _MEAN,
    _STD,
    _top_class,
)
from src.eval.attribute_metrics import classification_metrics, evaluate_threshold, fit_expression_threshold
from src.structures import Detection
from src.video import imread

PROJECT_DIR = Path(__file__).resolve().parents[1]
LABEL_TO_IDX = {name: i for i, name in enumerate(EXPRESSION_LABELS)}


def row_to_detection(row: dict[str, str]) -> Detection | None:
    if row["detection_state"] != "matched" or not row["x1"]:
        return None
    box = np.array([float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])], dtype=np.float32)
    kps = np.array([float(row[f"kp{i}"]) for i in range(10)], dtype=np.float32).reshape(5, 2)
    return Detection(box, float(row["det_score"]), kps)


def predict_fallback(model: ExpressionModel, img_bgr: np.ndarray):
    """Offline-only fallback directly on tight-cropped dataset image when detector missed."""
    if model.profile == "ferplus":
        crop = cv2.resize(img_bgr, (_FERPLUS_SIZE, _FERPLUS_SIZE), interpolation=cv2.INTER_LINEAR)
        tensor = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[None].astype(np.float32)
    else:
        crop = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        tensor = (rgb / np.float32(255) - _MEAN) / _STD
    out = model.model.infer([tensor])[0]
    if out is None:
        return None
    logits = np.asarray(out[0]).reshape(-1)
    if model.profile == "ferplus":
        logits = logits[list(_FERPLUS_ORDER)]
    return _top_class(logits, EXPRESSION_LABELS)


def run_model_on_partition(
    model: ExpressionModel,
    rows: list[dict[str, str]],
    data_root: Path,
    desc: str,
) -> tuple[list[dict[str, object]], Counter, int]:
    states: Counter = Counter()
    fallbacks = 0
    records: list[dict[str, object]] = []
    for row in tqdm(rows, desc=desc, unit="img"):
        state = row["detection_state"]
        states[state] += 1
        det = row_to_detection(row)
        img = imread(data_root / Path(row["path"]))
        pred = None
        used_fallback = False
        if img is not None:
            if det is not None:
                pred = model.predict(img, [det])[0]
            elif int(row.get("fallback", 0)) == 1:
                pred = predict_fallback(model, img)
                used_fallback = True
                fallbacks += 1
        records.append({
            "sample_id": int(row["sample_id"]),
            "path": row["path"],
            "detection_state": state,
            "fallback": int(used_fallback),
            "label_true": row["label"],
            "y_true": LABEL_TO_IDX[row["label"]],
            "label_pred": pred.label if pred is not None else "",
            "y_pred": LABEL_TO_IDX[pred.label] if pred is not None else None,
            "prob": pred.probability if pred is not None else None,
        })
    return records, states, fallbacks


def plot_side_by_side_cm(
    results: dict[str, dict[str, object]], split_key: str, title_prefix: str, out_path: Path
) -> None:
    names = list(results.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(6.8 * len(names), 5.6))
    fig.patch.set_facecolor("white")
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names, strict=True):
        cls = results[name][split_key]["classification"]
        norm = np.asarray(cls["confusion_matrix"]["row_normalized"], dtype=np.float64)
        im = ax.imshow(norm, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set_xticks(range(len(EXPRESSION_LABELS)))
        ax.set_yticks(range(len(EXPRESSION_LABELS)))
        ax.set_xticklabels(EXPRESSION_LABELS, rotation=35, ha="right", fontsize=9)
        ax.set_yticklabels(EXPRESSION_LABELS, fontsize=9)
        ax.set_xlabel("Predicted Expression")
        ax.set_ylabel("Annotated Expression")
        ax.set_title(
            f"{title_prefix} — {name}\n(Acc={cls['accuracy']:.3f}, BalAcc={cls['balanced_accuracy']:.3f}, Macro-F1={cls['macro_f1']:.3f})",
            fontsize=10,
        )
        for i in range(len(EXPRESSION_LABELS)):
            for j in range(len(EXPRESSION_LABELS)):
                v = norm[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 0.5 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, facecolor="white")
    plt.close(fig)


def plot_per_class_recall(results: dict[str, dict[str, object]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), sharey=True)
    fig.patch.set_facecolor("white")
    names = list(results.keys())
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e"]
    xs = np.arange(len(EXPRESSION_LABELS))
    width = 0.78 / max(1, len(names))
    for ax, split_key, title in zip(
        axes,
        ("affectnet_test", "btfer_test"),
        ("AffectNet Test (Intra-Dataset) — Per-Class Recall", "BTFER (Cross-Dataset) — Per-Class Recall"),
        strict=True,
    ):
        ax.set_facecolor("white")
        for i, name in enumerate(names):
            recs = [c["recall"] for c in results[name][split_key]["classification"]["per_class"]]
            ax.bar(xs + (i - (len(names) - 1) / 2) * width, recs, width, label=name, color=colors[i % len(colors)])
        ax.set_xticks(xs)
        ax.set_xticklabels(EXPRESSION_LABELS, rotation=20)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="white")
    axes[0].set_ylabel("Recall (fraction)")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    aff_cache = PROJECT_DIR / cfg["affectnet_cache_dir"]
    btfer_cache = PROJECT_DIR / cfg["btfer_cache_dir"]
    aff_root = PROJECT_DIR / cfg["affectnet_data_root"]
    btfer_root = PROJECT_DIR / cfg["btfer_data_root"]
    output_dir = PROJECT_DIR / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    device = str(cfg.get("device", "cuda"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("eval_p3")
    t_start = perf_counter()

    with (aff_cache / "index.csv").open(newline="", encoding="utf-8") as f:
        aff_rows = list(csv.DictReader(f))
    aff_val_rows = [r for r in aff_rows if r["split"] == "validation"]
    aff_test_rows = [r for r in aff_rows if r["split"] == "test"]
    with (btfer_cache / "index.csv").open(newline="", encoding="utf-8") as f:
        btfer_rows = [r for r in csv.DictReader(f) if r["split"] == "test"]

    aff_meta = json.loads((aff_cache / "metadata.json").read_text(encoding="utf-8"))
    btfer_meta = json.loads((btfer_cache / "metadata.json").read_text(encoding="utf-8"))

    model_results: dict[str, dict[str, object]] = {}
    for spec in cfg["models"]:
        name = str(spec["name"])
        profile = str(spec["profile"])
        weights_path = PROJECT_DIR / spec["weights"]
        model = ExpressionModel(weights_path, profile, device=device)

        # Fit tau_e on AffectNet validation partition (all valid predictions, 80% coverage, ties included)
        val_preds, val_states, val_fb = run_model_on_partition(model, aff_val_rows, aff_root, f"{name}:aff_val")
        val_valid = [r for r in val_preds if r["y_pred"] is not None]
        tau_e, _, _ = fit_expression_threshold(
            [(float(r["prob"]), r["y_pred"] == r["y_true"]) for r in val_valid], 0.8
        )
        val_cls = classification_metrics(
            np.array([r["y_true"] for r in val_valid]),
            np.array([r["y_pred"] for r in val_valid]),
            EXPRESSION_LABELS,
        )
        val_sel = evaluate_threshold(
            np.array([r["prob"] for r in val_valid]),
            np.array([r["y_pred"] == r["y_true"] for r in val_valid]),
            tau_e,
        )

        # Evaluate intra-dataset (AffectNet test) and cross-dataset (BTFER) with the exact same weights & tau_e
        eval_blocks = {}
        for split_key, rows, root in (
            ("affectnet_test", aff_test_rows, aff_root),
            ("btfer_test", btfer_rows, btfer_root),
        ):
            preds, states, fb = run_model_on_partition(model, rows, root, f"{name}:{split_key}")
            valid = [r for r in preds if r["y_pred"] is not None]
            unavailable = len(preds) - len(valid)
            cls = classification_metrics(
                np.array([r["y_true"] for r in valid]),
                np.array([r["y_pred"] for r in valid]),
                EXPRESSION_LABELS,
            )
            sel = evaluate_threshold(
                np.array([r["prob"] for r in valid]),
                np.array([r["y_pred"] == r["y_true"] for r in valid]),
                tau_e,
            )
            with (output_dir / f"predictions_{name}_{split_key}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(preds[0].keys()))
                w.writeheader()
                w.writerows(preds)
            eval_blocks[split_key] = {
                "total": len(rows),
                "matched": int(states["matched"]),
                "detection_failed": len(rows) - int(states["matched"]),
                "fallback": fb,
                "unavailable": unavailable,
                "valid_predictions": len(valid),
                "detection_coverage": states["matched"] / len(rows) if rows else 0.0,
                "states": dict(states),
                "classification": cls,
                "selective": sel,
            }
            log.info(
                "%-16s | %-14s | det=%.3f (fb=%d) | acc=%.4f bal=%.4f macro_F1=%.4f | @tau=%.3f acc_rate=%.3f err=%.3f",
                name, split_key, eval_blocks[split_key]["detection_coverage"], fb,
                cls["accuracy"], cls["balanced_accuracy"], cls["macro_f1"],
                tau_e or 0.0, sel["acceptance_rate"], sel["accepted_error_rate"] or 0.0,
            )

        model_results[name] = {
            "profile": profile,
            "weights": weights_path.name,
            "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
            "device": model.device,
            "batch_mode": model.batch_mode,
            "tau_expression_val": tau_e,
            "affectnet_val": {
                "total": len(aff_val_rows),
                "matched": int(val_states["matched"]),
                "fallback": val_fb,
                "classification": val_cls,
                "selective": val_sel,
            },
            **eval_blocks,
        }

    plot_side_by_side_cm(model_results, "affectnet_test", "AffectNet Test (Intra)", output_dir / "confusion_affectnet_test.png")
    plot_side_by_side_cm(model_results, "btfer_test", "BTFER (Cross-Dataset)", output_dir / "confusion_btfer_cross.png")
    plot_per_class_recall(model_results, output_dir / "per_class_recall.png")

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "dataset", "total", "matched", "fallback", "accuracy", "balanced_accuracy",
            "macro_precision", "macro_recall", "macro_f1", "tau_e", "accepted_rate", "accepted_error_rate",
        ])
        for name, r in model_results.items():
            for split_key in ("affectnet_val", "affectnet_test", "btfer_test"):
                blk = r[split_key]
                cls = blk["classification"]
                sel = blk["selective"]
                w.writerow([
                    name, split_key, blk["total"], blk["matched"], blk["fallback"],
                    f"{cls['accuracy']:.4f}", f"{cls['balanced_accuracy']:.4f}",
                    f"{cls['macro_precision']:.4f}", f"{cls['macro_recall']:.4f}", f"{cls['macro_f1']:.4f}",
                    "" if r["tau_expression_val"] is None else f"{r['tau_expression_val']:.6f}",
                    f"{sel['acceptance_rate']:.4f}",
                    "" if sel["accepted_error_rate"] is None else f"{sel['accepted_error_rate']:.4f}",
                ])

    metrics = {
        "experiment": "P3_expression_test",
        "config_file": str(args.config.relative_to(PROJECT_DIR)) if args.config.is_relative_to(PROJECT_DIR) else str(args.config),
        "seed": int(cfg.get("seed", 42)),
        "labels": list(EXPRESSION_LABELS),
        "affectnet_manifest": aff_meta["manifest"],
        "affectnet_manifest_sha256": aff_meta["manifest_sha256"],
        "btfer_manifest": btfer_meta["manifest"],
        "btfer_manifest_sha256": btfer_meta["manifest_sha256"],
        "offline_detector": aff_meta["detector"],
        "tight_crop_padding_ratio": aff_meta["padding_ratio"],
        "dependencies": dependency_versions(),
        "models": model_results,
        "total_elapsed_s": perf_counter() - t_start,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info("P3 formal evaluation complete in %.1fs", metrics["total_elapsed_s"])


if __name__ == "__main__":
    main()
