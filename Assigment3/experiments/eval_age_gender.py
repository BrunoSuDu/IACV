"""P2 Formal Evaluation: Evaluate B0 (genderage) and B2 (regression, 9-group) ONNX models on UTKFace val & test."""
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from experiments.d1_wider_eval import dependency_versions
from src.attributes.models import GENDER_LABELS, AgeGenderModel
from src.eval.attribute_metrics import (
    AGE_GROUP_LABELS,
    RACE_LABELS,
    age_metrics,
    classification_metrics,
    eval_condition_bins,
    evaluate_threshold,
    fit_age_quantile,
    fit_condition_bins,
    fit_gender_threshold,
    risk_coverage_curve,
)
from src.structures import Detection
from src.video import imread

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONDITIONS = (
    ("face_height_px", "Input Face Height (px)"),
    ("crop_brightness", "Crop Mean Brightness (0–255)"),
    ("laplacian_var", "Sharpness (Laplacian Var)"),
    ("yaw_proxy", "5-Point Yaw Asymmetry Proxy"),
)
MODEL_COLORS = {
    "B0_genderage": "#7f7f7f",
    "B2_regression": "#1f77b4",
    "B2_groups": "#ff7f0e",
}


def row_to_detection(row: dict[str, str]) -> Detection | None:
    if row["detection_state"] != "matched" or not row["x1"]:
        return None
    box = np.array([float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])], dtype=np.float32)
    kps = np.array([float(row[f"kp{i}"]) for i in range(10)], dtype=np.float32).reshape(5, 2)
    return Detection(box, float(row["det_score"]), kps)


def run_model_on_rows(
    model: AgeGenderModel,
    rows: list[dict[str, str]],
    data_root: Path,
    desc: str,
) -> tuple[list[dict[str, object]], Counter]:
    state_counts: Counter = Counter()
    predictions: list[dict[str, object]] = []
    for row in tqdm(rows, desc=desc, unit="img"):
        state = row["detection_state"]
        state_counts[state] += 1
        det = row_to_detection(row)
        age_pred = gender_pred = gender_prob = None
        if det is not None:
            img = imread(data_root / Path(row["path"]))
            if img is not None:
                pred = model.predict(img, [det])[0]
                if pred is not None:
                    age_pred = pred.age
                    if pred.gender is not None:
                        gender_pred = GENDER_LABELS.index(pred.gender.label)
                        gender_prob = pred.gender.probability
        predictions.append({
            "sample_id": int(row["sample_id"]),
            "path": row["path"],
            "detection_state": state,
            "age_true": int(row["age"]),
            "age_group_true": int(row["age_group"]),
            "gender_true": int(row["gender"]),
            "race": int(row["race"]),
            "age_pred": age_pred,
            "gender_pred": gender_pred,
            "gender_prob": gender_prob,
            "face_height_px": float(row["face_height_px"]) if row.get("face_height_px") else np.nan,
            "crop_brightness": float(row["crop_brightness"]) if row.get("crop_brightness") else np.nan,
            "laplacian_var": float(row["laplacian_var"]) if row.get("laplacian_var") else np.nan,
            "yaw_proxy": float(row["yaw_proxy"]) if row.get("yaw_proxy") else np.nan,
        })
    return predictions, state_counts


def gender_recall_by_group(
    valid_rows: list[dict[str, object]], key: str, labels: tuple[str, ...]
) -> dict[str, dict[str, object]]:
    out = {}
    for idx, name in enumerate(labels):
        sub = [r for r in valid_rows if int(r[key]) == idx]
        n = len(sub)
        correct = sum(int(r["gender_pred"] == r["gender_true"]) for r in sub)
        by_class = {}
        for g_idx, g_name in enumerate(GENDER_LABELS):
            g_sub = [r for r in sub if int(r["gender_true"]) == g_idx]
            g_n = len(g_sub)
            g_tp = sum(int(r["gender_pred"] == g_idx) for r in g_sub)
            by_class[g_name] = {"count": g_n, "recall": g_tp / g_n if g_n > 0 else None}
        out[name] = {
            "count": n,
            "accuracy": correct / n if n > 0 else None,
            "recall_by_gender": by_class,
        }
    return out


def plot_age_group_mae(results: dict[str, dict[str, object]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    names = list(results.keys())
    xs = np.arange(len(AGE_GROUP_LABELS))
    width = 0.8 / max(1, len(names))
    for i, name in enumerate(names):
        vals = [g["mae"] or 0.0 for g in results[name]["test_age"]["by_age_group"]]
        ax.bar(xs + (i - (len(names) - 1) / 2) * width, vals, width, label=name, color=MODEL_COLORS.get(name))
    ax.set_xticks(xs)
    ax.set_xticklabels(AGE_GROUP_LABELS)
    ax.set_xlabel("Annotated Age Group (years)")
    ax.set_ylabel("Mean Absolute Error (years)")
    ax.set_title("UTKFace Test — Apparent Age MAE by Age Group")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, facecolor="white")
    plt.close(fig)


def plot_demographic_fairness(results: dict[str, dict[str, object]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    fig.patch.set_facecolor("white")
    names = list(results.keys())
    xs = np.arange(len(RACE_LABELS))
    width = 0.8 / max(1, len(names))

    ax = axes[0]
    ax.set_facecolor("white")
    for i, name in enumerate(names):
        vals = [results[name]["test_age"]["by_race"][r]["mae"] or 0.0 for r in RACE_LABELS]
        ax.bar(xs + (i - (len(names) - 1) / 2) * width, vals, width, label=name, color=MODEL_COLORS.get(name))
    ax.set_xticks(xs)
    ax.set_xticklabels(RACE_LABELS)
    ax.set_ylabel("Age MAE (years)")
    ax.set_title("UTKFace Test — Apparent Age MAE by Dataset Race Label")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    ax = axes[1]
    ax.set_facecolor("white")
    for i, name in enumerate(names):
        vals = [results[name]["test_gender_by_race"][r]["accuracy"] or 0.0 for r in RACE_LABELS]
        ax.bar(xs + (i - (len(names) - 1) / 2) * width, vals, width, label=name, color=MODEL_COLORS.get(name))
    ax.set_xticks(xs)
    ax.set_xticklabels(RACE_LABELS)
    ax.set_ylim(0.75, 1.01)
    ax.set_ylabel("Gender Label Accuracy (fraction)")
    ax.set_title("UTKFace Test — Gender-Label Accuracy by Dataset Race Label")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, facecolor="white")
    plt.close(fig)


def plot_imaging_conditions(results: dict[str, dict[str, object]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4))
    fig.patch.set_facecolor("white")
    names = list(results.keys())
    width = 0.8 / max(1, len(names))
    for ax, (key, title) in zip(axes.ravel(), CONDITIONS, strict=True):
        ax.set_facecolor("white")
        bins = results[names[0]]["test_imaging_conditions"][key]
        labels = [b["bin"] for b in bins]
        xs = np.arange(len(labels))
        for i, name in enumerate(names):
            vals = [b["mae"] or 0.0 for b in results[name]["test_imaging_conditions"][key]]
            ax.bar(xs + (i - (len(names) - 1) / 2) * width, vals, width, label=name, color=MODEL_COLORS.get(name))
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Age MAE (years)")
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, facecolor="white")
    plt.close(fig)


def plot_risk_coverage(results: dict[str, dict[str, object]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for name, res in results.items():
        rc = res["test_gender_risk_coverage"]
        cov = [p["coverage"] for p in rc]
        risk = [p["risk"] for p in rc]
        color = MODEL_COLORS.get(name)
        ax.plot(cov, risk, marker="o", markersize=4, linewidth=2.0, label=name, color=color)
        sel = res["test_gender_selective"]
        if sel["accepted_error_rate"] is not None:
            ax.scatter(
                [sel["acceptance_rate"]], [sel["accepted_error_rate"]],
                s=90, marker="*", color=color, edgecolor="black", zorder=5,
                label=f"{name} @ τ_g={sel['tau']:.3f} (cov={sel['acceptance_rate']:.2f}, err={sel['accepted_error_rate']:.3f})",
            )
    ax.axhline(0.05, color="#d62728", linestyle="--", linewidth=1.2, label="5% validation target error")
    ax.set_xlabel("Coverage (accepted fraction of valid predictions)")
    ax.set_ylabel("Selective Risk (error rate on accepted samples)")
    ax.set_title("UTKFace Test — Gender-Label Risk–Coverage Curve")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, max(0.15, ax.get_ylim()[1]))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, facecolor="white")
    plt.close(fig)


def plot_age_group_confusion(cm_info: dict[str, object], title: str, out_path: Path) -> None:
    norm = np.asarray(cm_info["row_normalized"], dtype=np.float64)
    labels = cm_info["labels"]
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    fig.patch.set_facecolor("white")
    im = ax.imshow(norm, vmin=0.0, vmax=1.0, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Age Group")
    ax.set_ylabel("Annotated Age Group")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = norm[i, j]
            if val >= 0.005:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        color="white" if val > 0.5 else "black", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row fraction")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    cache_dir = PROJECT_DIR / cfg["cache_dir"]
    data_root = PROJECT_DIR / cfg["data_root"]
    output_dir = PROJECT_DIR / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    device = str(cfg.get("device", "cuda"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("eval_p2")
    t_start = perf_counter()

    index_path = cache_dir / "index.csv"
    with index_path.open(newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    val_rows = [r for r in all_rows if r["split"] == "validation"]
    test_rows = [r for r in all_rows if r["split"] == "test"]
    cache_meta = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))

    # Fit imaging-condition bin edges strictly on UTKFace validation matched rows
    val_matched = [r for r in val_rows if r["detection_state"] == "matched"]
    condition_edges = {}
    for key, _ in CONDITIONS:
        vals = np.array([float(r[key]) for r in val_matched if r.get(key)], dtype=np.float64)
        condition_edges[key] = fit_condition_bins(vals, num_bins=4)
    log.info("Fitted validation imaging-condition bin edges: %s", condition_edges)

    model_results: dict[str, dict[str, object]] = {}
    for spec in cfg["models"]:
        name = str(spec["name"])
        profile = str(spec["profile"])
        weights_path = PROJECT_DIR / spec["weights"]
        medians = tuple(float(v) for v in spec.get("age_group_medians", ()))
        model = AgeGenderModel(weights_path, profile, medians=medians, device=device)

        val_preds, val_states = run_model_on_rows(model, val_rows, data_root, desc=f"{name}:val")
        test_preds, test_states = run_model_on_rows(model, test_rows, data_root, desc=f"{name}:test")

        # Fit q and tau_gender on validation valid predictions
        val_valid_age = [r for r in val_preds if r["age_pred"] is not None]
        val_valid_g = [r for r in val_preds if r["gender_pred"] is not None and r["gender_prob"] is not None]
        q = fit_age_quantile(
            np.array([r["age_true"] for r in val_valid_age]),
            np.array([r["age_pred"] for r in val_valid_age]),
            0.8,
        )
        tau_g, _, _ = fit_gender_threshold([
            (float(r["gender_prob"]), r["gender_pred"] == r["gender_true"]) for r in val_valid_g
        ])
        val_age_rep = age_metrics(
            np.array([r["age_true"] for r in val_valid_age]),
            np.array([r["age_pred"] for r in val_valid_age]),
            q=q,
        )
        val_g_rep = classification_metrics(
            np.array([r["gender_true"] for r in val_valid_g]),
            np.array([r["gender_pred"] for r in val_valid_g]),
            GENDER_LABELS,
        )

        # Evaluate on test using validation-fitted q, tau_g, and condition_edges
        test_valid_age = [r for r in test_preds if r["age_pred"] is not None]
        test_valid_g = [r for r in test_preds if r["gender_pred"] is not None and r["gender_prob"] is not None]
        test_age_rep = age_metrics(
            np.array([r["age_true"] for r in test_valid_age]),
            np.array([r["age_pred"] for r in test_valid_age]),
            q=q,
            genders=np.array([r["gender_true"] for r in test_valid_age]),
            races=np.array([r["race"] for r in test_valid_age]),
        )
        test_g_rep = classification_metrics(
            np.array([r["gender_true"] for r in test_valid_g]),
            np.array([r["gender_pred"] for r in test_valid_g]),
            GENDER_LABELS,
        )
        test_g_probs = np.array([r["gender_prob"] for r in test_valid_g], dtype=np.float64)
        test_g_corr = np.array([r["gender_pred"] == r["gender_true"] for r in test_valid_g], dtype=bool)
        test_g_sel = evaluate_threshold(test_g_probs, test_g_corr, tau_g)
        test_rc = risk_coverage_curve(test_g_probs, test_g_corr, num_points=20)

        cond_eval = {}
        yt_arr = np.array([r["age_true"] for r in test_valid_age], dtype=np.float64)
        yp_arr = np.array([r["age_pred"] for r in test_valid_age], dtype=np.float64)
        for key, _ in CONDITIONS:
            vals = np.array([r[key] for r in test_valid_age], dtype=np.float64)
            cond_eval[key] = eval_condition_bins(vals, yt_arr, yp_arr, condition_edges[key])

        # Save per-sample test predictions CSV
        pred_csv = output_dir / f"predictions_{name}_test.csv"
        with pred_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(test_preds[0].keys()))
            w.writeheader()
            w.writerows(test_preds)

        model_results[name] = {
            "profile": profile,
            "weights": weights_path.name,
            "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
            "device": model.device,
            "batch_mode": model.batch_mode,
            "age_group_medians": list(medians) if medians else None,
            "val_detection": {
                "total": len(val_rows),
                "matched": int(val_states["matched"]),
                "coverage": val_states["matched"] / len(val_rows),
                "states": dict(val_states),
            },
            "test_detection": {
                "total": len(test_rows),
                "matched": int(test_states["matched"]),
                "coverage": test_states["matched"] / len(test_rows),
                "states": dict(test_states),
            },
            "val_summary": {
                "age_mae": val_age_rep["mae"],
                "age_rmse": val_age_rep["rmse"],
                "q": q,
                "gender_macro_f1": val_g_rep["macro_f1"],
                "gender_accuracy": val_g_rep["accuracy"],
                "tau_gender": tau_g,
            },
            "test_age": test_age_rep,
            "test_gender": test_g_rep,
            "test_gender_by_race": gender_recall_by_group(test_valid_g, "race", RACE_LABELS),
            "test_gender_by_age_group": gender_recall_by_group(test_valid_g, "age_group_true", AGE_GROUP_LABELS),
            "test_gender_selective": test_g_sel,
            "test_gender_risk_coverage": test_rc,
            "test_imaging_conditions": cond_eval,
        }
        log.info(
            "%-14s | val MAE=%.3f F1=%.4f | TEST MAE=%.3f RMSE=%.3f cov80=%.3f (w=%.1f) | gender F1=%.4f acc=%.4f sel_acc=%.4f@cov=%.3f",
            name,
            val_age_rep["mae"], val_g_rep["macro_f1"],
            test_age_rep["mae"], test_age_rep["rmse"],
            test_age_rep["interval"]["coverage"], test_age_rep["interval"]["mean_width"],
            test_g_rep["macro_f1"], test_g_rep["accuracy"],
            test_g_sel["accepted_accuracy"] or 0.0, test_g_sel["acceptance_rate"],
        )

    # Plots
    plot_age_group_mae(model_results, output_dir / "age_group_mae.png")
    plot_demographic_fairness(model_results, output_dir / "demographic_fairness.png")
    plot_imaging_conditions(model_results, output_dir / "imaging_conditions.png")
    plot_risk_coverage(model_results, output_dir / "gender_risk_coverage.png")
    best_name = min(model_results, key=lambda n: float(model_results[n]["val_summary"]["age_mae"]))
    plot_age_group_confusion(
        model_results[best_name]["test_age"]["age_group_confusion"],
        f"UTKFace Test — {best_name} Age-Group Confusion Matrix",
        output_dir / f"age_group_confusion_{best_name}.png",
    )

    # Summary CSV
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "profile", "test_matched", "test_total",
            "val_mae", "test_mae", "test_rmse", "q_val", "test_interval_cov", "test_interval_width",
            "val_gender_f1", "test_gender_acc", "test_gender_f1", "tau_gender_val",
            "test_gender_accepted_rate", "test_gender_accepted_acc",
        ])
        for name, r in model_results.items():
            w.writerow([
                name, r["profile"], r["test_detection"]["matched"], r["test_detection"]["total"],
                f"{r['val_summary']['age_mae']:.4f}", f"{r['test_age']['mae']:.4f}", f"{r['test_age']['rmse']:.4f}",
                f"{r['val_summary']['q']:.4f}", f"{r['test_age']['interval']['coverage']:.4f}",
                f"{r['test_age']['interval']['mean_width']:.2f}",
                f"{r['val_summary']['gender_macro_f1']:.4f}", f"{r['test_gender']['accuracy']:.4f}",
                f"{r['test_gender']['macro_f1']:.4f}",
                "" if r["val_summary"]["tau_gender"] is None else f"{r['val_summary']['tau_gender']:.6f}",
                f"{r['test_gender_selective']['acceptance_rate']:.4f}",
                "" if r["test_gender_selective"]["accepted_accuracy"] is None else f"{r['test_gender_selective']['accepted_accuracy']:.4f}",
            ])

    metrics = {
        "experiment": "P2_age_gender_test",
        "config_file": str(args.config.relative_to(PROJECT_DIR)) if args.config.is_relative_to(PROJECT_DIR) else str(args.config),
        "seed": int(cfg.get("seed", 42)),
        "dataset": "UTKFace",
        "manifest": cache_meta["manifest"],
        "manifest_sha256": cache_meta["manifest_sha256"],
        "offline_detector": cache_meta["detector"],
        "condition_bin_edges_val": condition_edges,
        "selected_best_by_val_mae": best_name,
        "dependencies": dependency_versions(),
        "models": model_results,
        "total_elapsed_s": perf_counter() - t_start,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info("P2 formal evaluation complete (best by val MAE: %s, total %.1fs)", best_name, metrics["total_elapsed_s"])


if __name__ == "__main__":
    main()
