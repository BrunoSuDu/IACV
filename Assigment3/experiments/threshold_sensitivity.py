"""Threshold sensitivity analysis for Assignment 3 (B2_regression age/gender & E1 expression).

Reads only previously saved per-sample prediction CSVs and reference metrics.json files.
All thresholds are determined strictly on validation partitions; test partitions are used
solely to report metrics at those validation-determined thresholds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval.attribute_metrics import (
    age_interval,
    age_metrics,
    evaluate_threshold,
    fit_age_quantile,
    fit_expression_threshold,
    fit_gender_threshold,
)

TOLERANCE = 1e-4

INPUT_PATHS = {
    "utkface_val_predictions": PROJECT_DIR / "results/v2/utkface_b2/predictions.csv",
    "utkface_val_metrics": PROJECT_DIR / "results/v2/utkface_b2/metrics.json",
    "utkface_test_predictions": PROJECT_DIR / "results/P2_test/predictions_B2_regression_test.csv",
    "utkface_test_metrics": PROJECT_DIR / "results/P2_test/metrics.json",
    "expression_val_predictions": PROJECT_DIR / "results/v2/affectnet_e1/predictions.csv",
    "expression_val_metrics": PROJECT_DIR / "results/v2/affectnet_e1/metrics.json",
    "affectnet_test_predictions": PROJECT_DIR / "results/P3_test/predictions_E1_mobilenetv3_affectnet_test.csv",
    "btfer_test_predictions": PROJECT_DIR / "results/P3_test/predictions_E1_mobilenetv3_btfer_test.csv",
    "expression_test_metrics": PROJECT_DIR / "results/P3_test/metrics.json",
}

AGE_QUANTILE_LEVELS: tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
GENDER_ERROR_TARGETS: tuple[float, ...] = (0.01, 0.02, 0.03, 0.04, 0.05)
EXPRESSION_ACCEPTANCE_RATIOS: tuple[float, ...] = (0.60, 0.70, 0.80, 0.90, 1.00)
EXPRESSION_ERROR_TARGETS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def fit_error_rate_threshold(
    scores: list[tuple[float, bool]],
    max_error_rate: float | Fraction = 0.05,
) -> tuple[float | None, int, int]:
    """Lowest confidence threshold with non-empty acceptance and accepted error rate <= max_error_rate.

    Mirrors ``src.eval.attribute_metrics.fit_gender_threshold`` (and ``experiments/calibrate_v2.py``),
    grouping tied scores together and using exact rational arithmetic so e.g. 5% matches
    ``20 * errors <= accepted`` identically.
    """
    target = (
        max_error_rate
        if isinstance(max_error_rate, Fraction)
        else Fraction(str(max_error_rate))
    )
    if target < 0 or target > 1:
        raise ValueError(f"max_error_rate must be in [0, 1], got {max_error_rate!r}")
    if not scores:
        return None, 0, 0

    counts: dict[float, Counter[bool]] = defaultdict(Counter)
    for score, correct in scores:
        counts[float(score)][bool(correct)] += 1

    accepted = 0
    errors = 0
    best: tuple[float | None, int, int] = (None, 0, 0)
    for threshold in sorted(counts, reverse=True):
        group = counts[threshold]
        accepted += sum(group.values())
        errors += group[False]
        if errors * target.denominator <= accepted * target.numerator:
            best = (threshold, accepted, errors)
    return best


def fit_coverage_threshold(
    scores: list[tuple[float, bool]],
    target_coverage: float = 0.8,
) -> tuple[float | None, int, int]:
    """Choose the ceil(target_coverage * n)-th descending confidence (ties included).

    Delegates directly to ``src.eval.attribute_metrics.fit_expression_threshold``.
    """
    if not (0.0 < target_coverage <= 1.0):
        raise ValueError(f"target_coverage must be in (0, 1], got {target_coverage!r}")
    return fit_expression_threshold(scores, target_coverage=target_coverage)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_utkface_val(path: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[float, bool]]]:
    rows = [row for row in _read_csv_rows(path) if row["detection_state"] == "matched"]
    y_true = np.array([float(row["expected_age"]) for row in rows], dtype=np.float64)
    y_pred = np.array([float(row["apparent_age"]) for row in rows], dtype=np.float64)
    gender_scores = [
        (float(row["probability"]), row["predicted_class"] == row["expected_class"])
        for row in rows
    ]
    return y_true, y_pred, gender_scores


def load_utkface_test(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = [row for row in _read_csv_rows(path) if row["detection_state"] == "matched"]
    y_true = np.array([float(row["age_true"]) for row in rows], dtype=np.float64)
    y_pred = np.array([float(row["age_pred"]) for row in rows], dtype=np.float64)
    probs = np.array([float(row["gender_prob"]) for row in rows], dtype=np.float64)
    corrects = np.array([int(row["gender_pred"]) == int(row["gender_true"]) for row in rows], dtype=bool)
    return y_true, y_pred, probs, corrects


def load_expression_val(path: Path) -> list[tuple[float, bool]]:
    rows = [row for row in _read_csv_rows(path) if row["detection_state"] == "matched"]
    return [
        (float(row["probability"]), row["predicted_class"] == row["expected_class"])
        for row in rows
    ]


def load_expression_test(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    # Matches experiments/eval_expression.py: include all rows with valid predictions (including offline fallback).
    rows = [row for row in _read_csv_rows(path) if row["y_pred"] != "" and row["prob"] != ""]
    probs = np.array([float(row["prob"]) for row in rows], dtype=np.float64)
    corrects = np.array([int(row["y_pred"]) == int(row["y_true"]) for row in rows], dtype=bool)
    return probs, corrects, rows


def _check_float(name: str, expected: float, actual: float, tol: float = TOLERANCE, note: str | None = None) -> dict[str, Any]:
    diff = float(actual - expected)
    entry: dict[str, Any] = {
        "name": name,
        "expected": float(expected),
        "actual": float(actual),
        "diff": diff,
        "abs_diff": abs(diff),
        "tolerance": tol,
        "passed": abs(diff) <= tol,
    }
    if note is not None:
        entry["note"] = note
    return entry


def _check_int(name: str, expected: int, actual: int, note: str | None = None) -> dict[str, Any]:
    diff = int(actual) - int(expected)
    entry: dict[str, Any] = {
        "name": name,
        "expected": int(expected),
        "actual": int(actual),
        "diff": diff,
        "abs_diff": abs(diff),
        "tolerance": 0,
        "passed": diff == 0,
    }
    if note is not None:
        entry["note"] = note
    return entry


def run_reproduction_checks(
    u_val_age_true: np.ndarray,
    u_val_age_pred: np.ndarray,
    u_val_gender: list[tuple[float, bool]],
    u_test_age_true: np.ndarray,
    u_test_age_pred: np.ndarray,
    u_test_gender_probs: np.ndarray,
    u_test_gender_corrs: np.ndarray,
    e_val_scores: list[tuple[float, bool]],
    aff_test_probs: np.ndarray,
    aff_test_corrs: np.ndarray,
    aff_test_rows: list[dict[str, str]],
    btf_test_probs: np.ndarray,
    btf_test_corrs: np.ndarray,
    u_val_ref: dict[str, Any],
    p2_ref: dict[str, Any],
    e_val_ref: dict[str, Any],
    p3_ref: dict[str, Any],
) -> dict[str, Any]:
    # 1. UTKFace val (v2/utkface_b2)
    q_val = fit_age_quantile(u_val_age_true, u_val_age_pred, 0.8)
    val_interval = age_metrics(u_val_age_true, u_val_age_pred, q=q_val)["interval"]
    tau_g_val, g_val_acc, g_val_err = fit_error_rate_threshold(u_val_gender, 0.05)
    src_tau_g, src_acc, src_err = fit_gender_threshold(u_val_gender)
    assert (tau_g_val, g_val_acc, g_val_err) == (src_tau_g, src_acc, src_err), (
        f"fit_error_rate_threshold(0.05) != fit_gender_threshold: "
        f"{(tau_g_val, g_val_acc, g_val_err)} vs {(src_tau_g, src_acc, src_err)}"
    )
    assert tau_g_val is not None

    utkface_val_checks = [
        _check_int("val_matched_count", int(u_val_ref["age"]["valid"]), int(u_val_age_true.size)),
        _check_float("val_q_80", float(u_val_ref["age"]["q"]), q_val),
        _check_int("val_rounded_covered", int(u_val_ref["age"]["rounded_covered"]), int(val_interval["covered"])),
        _check_float("val_tau_g_5pct", float(u_val_ref["gender"]["tau"]), tau_g_val),
        _check_int("val_gender_accepted", int(u_val_ref["gender"]["accepted"]), g_val_acc),
        _check_int("val_gender_accepted_errors", int(u_val_ref["gender"]["accepted_errors"]), g_val_err),
    ]

    # 2. UTKFace test (P2_test) using P2's own thresholds from results/P2_test/metrics.json
    p2_b2 = p2_ref["models"]["B2_regression"]
    p2_q = float(p2_b2["val_summary"]["q"])
    p2_tau_g = float(p2_b2["val_summary"]["tau_gender"])
    p2_age_iv = age_metrics(u_test_age_true, u_test_age_pred, q=p2_q)["interval"]
    p2_gender_sel = evaluate_threshold(u_test_gender_probs, u_test_gender_corrs, p2_tau_g)

    utkface_test_p2_checks = [
        _check_int("test_matched_count", int(p2_b2["test_age"]["count"]), int(u_test_age_true.size)),
        _check_int("test_age_covered", int(p2_b2["test_age"]["interval"]["covered"]), int(p2_age_iv["covered"])),
        _check_float("test_age_coverage", float(p2_b2["test_age"]["interval"]["coverage"]), float(p2_age_iv["coverage"])),
        _check_float("test_age_mean_width", float(p2_b2["test_age"]["interval"]["mean_width"]), float(p2_age_iv["mean_width"])),
        _check_int("test_gender_total", int(p2_b2["test_gender_selective"]["total"]), int(p2_gender_sel["total"])),
        _check_int("test_gender_accepted", int(p2_b2["test_gender_selective"]["accepted"]), int(p2_gender_sel["accepted"])),
        _check_int("test_gender_accepted_errors", int(p2_b2["test_gender_selective"]["accepted_errors"]), int(p2_gender_sel["accepted_errors"])),
        _check_float(
            "test_gender_accepted_error_rate",
            float(p2_b2["test_gender_selective"]["accepted_error_rate"]),
            float(p2_gender_sel["accepted_error_rate"]),
        ),
    ]

    # 3. Expression val (v2/affectnet_e1)
    tau_e_val, e_val_acc, e_val_err = fit_coverage_threshold(e_val_scores, 0.8)
    assert tau_e_val is not None

    expression_val_checks = [
        _check_int("val_matched_count", int(e_val_ref["expression"]["valid"]), len(e_val_scores)),
        _check_float("val_tau_e_80", float(e_val_ref["expression"]["tau"]), tau_e_val),
        _check_int("val_expression_accepted", int(e_val_ref["expression"]["accepted"]), e_val_acc),
        _check_int("val_expression_accepted_errors", int(e_val_ref["expression"]["accepted_errors"]), e_val_err),
    ]

    # 4. Expression test (P3_test): check both v2's tau_e and P3's own tau_expression_val
    p3_e1 = p3_ref["models"]["E1_mobilenetv3"]
    p3_tau_e = float(p3_e1["tau_expression_val"])
    aff_sel_v2 = evaluate_threshold(aff_test_probs, aff_test_corrs, tau_e_val)
    btf_sel_v2 = evaluate_threshold(btf_test_probs, btf_test_corrs, tau_e_val)
    aff_sel_p3 = evaluate_threshold(aff_test_probs, aff_test_corrs, p3_tau_e)
    btf_sel_p3 = evaluate_threshold(btf_test_probs, btf_test_corrs, p3_tau_e)

    lo_tau, hi_tau = min(p3_tau_e, tau_e_val), max(p3_tau_e, tau_e_val)
    boundary_samples = [
        {
            "sample_id": int(row["sample_id"]),
            "path": row["path"],
            "label_true": row["label_true"],
            "label_pred": row["label_pred"],
            "prob": float(row["prob"]),
        }
        for row in aff_test_rows
        if lo_tau <= float(row["prob"]) < hi_tau
    ]
    boundary_note = (
        f"v2 tau_e ({tau_e_val:.16f}) differs from P3 tau_expression_val ({p3_tau_e:.16f}) by "
        f"{tau_e_val - p3_tau_e:+.6e} due to 4-decimal landmark rounding in build_attribute_caches.py index.csv; "
        f"{len(boundary_samples)} AffectNet test sample(s) fall in [{lo_tau:.16f}, {hi_tau:.16f})."
    )

    p3_aff_ref = p3_e1["affectnet_test"]["selective"]
    p3_btf_ref = p3_e1["btfer_test"]["selective"]

    expression_test_with_v2_tau_checks = [
        _check_float("tau_e_v2_vs_p3", p3_tau_e, tau_e_val, note=boundary_note),
        _check_int("affectnet_test_total", int(p3_aff_ref["total"]), int(aff_sel_v2["total"])),
        _check_int("affectnet_test_accepted", int(p3_aff_ref["accepted"]), int(aff_sel_v2["accepted"]), note=boundary_note),
        _check_float(
            "affectnet_test_acceptance_rate",
            float(p3_aff_ref["acceptance_rate"]),
            float(aff_sel_v2["acceptance_rate"]),
            note=boundary_note,
        ),
        _check_int("affectnet_test_accepted_errors", int(p3_aff_ref["accepted_errors"]), int(aff_sel_v2["accepted_errors"]), note=boundary_note),
        _check_float(
            "affectnet_test_accepted_error_rate",
            float(p3_aff_ref["accepted_error_rate"]),
            float(aff_sel_v2["accepted_error_rate"]),
            note=boundary_note,
        ),
        _check_int("btfer_test_total", int(p3_btf_ref["total"]), int(btf_sel_v2["total"])),
        _check_int("btfer_test_accepted", int(p3_btf_ref["accepted"]), int(btf_sel_v2["accepted"])),
        _check_float(
            "btfer_test_acceptance_rate",
            float(p3_btf_ref["acceptance_rate"]),
            float(btf_sel_v2["acceptance_rate"]),
        ),
        _check_int("btfer_test_accepted_errors", int(p3_btf_ref["accepted_errors"]), int(btf_sel_v2["accepted_errors"])),
        _check_float(
            "btfer_test_accepted_error_rate",
            float(p3_btf_ref["accepted_error_rate"]),
            float(btf_sel_v2["accepted_error_rate"]),
        ),
    ]

    expression_test_with_p3_tau_checks = [
        _check_int("affectnet_test_accepted", int(p3_aff_ref["accepted"]), int(aff_sel_p3["accepted"])),
        _check_float(
            "affectnet_test_acceptance_rate",
            float(p3_aff_ref["acceptance_rate"]),
            float(aff_sel_p3["acceptance_rate"]),
        ),
        _check_int("affectnet_test_accepted_errors", int(p3_aff_ref["accepted_errors"]), int(aff_sel_p3["accepted_errors"])),
        _check_float(
            "affectnet_test_accepted_error_rate",
            float(p3_aff_ref["accepted_error_rate"]),
            float(aff_sel_p3["accepted_error_rate"]),
        ),
        _check_int("btfer_test_accepted", int(p3_btf_ref["accepted"]), int(btf_sel_p3["accepted"])),
        _check_float(
            "btfer_test_acceptance_rate",
            float(p3_btf_ref["acceptance_rate"]),
            float(btf_sel_p3["acceptance_rate"]),
        ),
        _check_int("btfer_test_accepted_errors", int(p3_btf_ref["accepted_errors"]), int(btf_sel_p3["accepted_errors"])),
        _check_float(
            "btfer_test_accepted_error_rate",
            float(p3_btf_ref["accepted_error_rate"]),
            float(btf_sel_p3["accepted_error_rate"]),
        ),
    ]

    # Assert all source-consistent checks pass within tolerance (stop immediately on implementation mismatch).
    strict_groups = {
        "utkface_val_v2": utkface_val_checks,
        "utkface_test_p2": utkface_test_p2_checks,
        "expression_val_v2": expression_val_checks,
        "expression_test_p3_own_tau": expression_test_with_p3_tau_checks,
    }
    for group_name, checks in strict_groups.items():
        failed = [c for c in checks if not c["passed"]]
        if failed:
            raise AssertionError(f"Reproduction check failed in {group_name}: {failed}")
    # Also assert v2 vs P3 tau_e agreement and BTFER under v2 tau_e.
    for check in expression_test_with_v2_tau_checks:
        if check["name"].startswith("btfer_") or check["name"] in ("tau_e_v2_vs_p3", "affectnet_test_total"):
            if not check["passed"]:
                raise AssertionError(f"Reproduction check failed in expression_test_v2_tau: {check}")

    return {
        "tolerance": TOLERANCE,
        "all_source_consistent_passed": True,
        "all_v2_tau_on_p3_passed": all(c["passed"] for c in expression_test_with_v2_tau_checks),
        "groups": {
            "utkface_val_v2": utkface_val_checks,
            "utkface_test_p2_own_thresholds": utkface_test_p2_checks,
            "expression_val_v2": expression_val_checks,
            "expression_test_p3_with_v2_tau": expression_test_with_v2_tau_checks,
            "expression_test_p3_with_p3_tau": expression_test_with_p3_tau_checks,
        },
        "v2_vs_p3_affectnet_boundary_samples": boundary_samples,
    }


def compute_part_a(
    val_age_true: np.ndarray,
    val_age_pred: np.ndarray,
    test_age_true: np.ndarray,
    test_age_pred: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for level in AGE_QUANTILE_LEVELS:
        q = fit_age_quantile(val_age_true, val_age_pred, level)
        val_iv = age_metrics(val_age_true, val_age_pred, q=q)["interval"]
        test_iv = age_metrics(test_age_true, test_age_pred, q=q)["interval"]
        rows.append({
            "quantile_level": level,
            "quantile_percent": int(round(level * 100)),
            "q_val": q,
            "val_covered": int(val_iv["covered"]),
            "val_total": int(val_age_true.size),
            "val_coverage": float(val_iv["coverage"]),
            "val_mean_width": float(val_iv["mean_width"]),
            "test_covered": int(test_iv["covered"]),
            "test_total": int(test_age_true.size),
            "test_coverage": float(test_iv["coverage"]),
            "test_mean_width": float(test_iv["mean_width"]),
        })
    return rows


def compute_part_b(
    val_gender_scores: list[tuple[float, bool]],
    test_gender_probs: np.ndarray,
    test_gender_corrs: np.ndarray,
) -> list[dict[str, Any]]:
    val_total = len(val_gender_scores)
    rows: list[dict[str, Any]] = []
    for target in GENDER_ERROR_TARGETS:
        tau, val_acc, val_err = fit_error_rate_threshold(val_gender_scores, target)
        test_ev = evaluate_threshold(test_gender_probs, test_gender_corrs, tau)
        rows.append({
            "target_error_rate": target,
            "target_error_percent": int(round(target * 100)),
            "found": tau is not None,
            "tau_g_val": tau,
            "val_accepted": int(val_acc),
            "val_total": int(val_total),
            "val_acceptance_rate": val_acc / val_total if val_total > 0 else 0.0,
            "val_accepted_errors": int(val_err),
            "val_accepted_error_rate": val_err / val_acc if val_acc > 0 else None,
            "test_accepted": int(test_ev["accepted"]),
            "test_total": int(test_ev["total"]),
            "test_acceptance_rate": float(test_ev["acceptance_rate"]),
            "test_accepted_errors": int(test_ev["accepted_errors"]),
            "test_accepted_error_rate": test_ev["accepted_error_rate"],
        })
    return rows


def compute_part_c(
    val_expr_scores: list[tuple[float, bool]],
    aff_test_probs: np.ndarray,
    aff_test_corrs: np.ndarray,
    btf_test_probs: np.ndarray,
    btf_test_corrs: np.ndarray,
) -> list[dict[str, Any]]:
    val_total = len(val_expr_scores)
    rows: list[dict[str, Any]] = []
    for ratio in EXPRESSION_ACCEPTANCE_RATIOS:
        tau, val_acc, val_err = fit_coverage_threshold(val_expr_scores, ratio)
        aff_ev = evaluate_threshold(aff_test_probs, aff_test_corrs, tau)
        btf_ev = evaluate_threshold(btf_test_probs, btf_test_corrs, tau)
        rows.append({
            "target_acceptance_ratio": ratio,
            "target_acceptance_percent": int(round(ratio * 100)),
            "tau_e_val": tau,
            "val_accepted": int(val_acc),
            "val_total": int(val_total),
            "val_acceptance_rate": val_acc / val_total if val_total > 0 else 0.0,
            "val_accepted_errors": int(val_err),
            "val_accepted_error_rate": val_err / val_acc if val_acc > 0 else None,
            "affectnet_test_accepted": int(aff_ev["accepted"]),
            "affectnet_test_total": int(aff_ev["total"]),
            "affectnet_test_acceptance_rate": float(aff_ev["acceptance_rate"]),
            "affectnet_test_accepted_errors": int(aff_ev["accepted_errors"]),
            "affectnet_test_accepted_error_rate": aff_ev["accepted_error_rate"],
            "btfer_test_accepted": int(btf_ev["accepted"]),
            "btfer_test_total": int(btf_ev["total"]),
            "btfer_test_acceptance_rate": float(btf_ev["acceptance_rate"]),
            "btfer_test_accepted_errors": int(btf_ev["accepted_errors"]),
            "btfer_test_accepted_error_rate": btf_ev["accepted_error_rate"],
        })
    return rows


def compute_part_d(val_expr_scores: list[tuple[float, bool]]) -> list[dict[str, Any]]:
    val_total = len(val_expr_scores)
    rows: list[dict[str, Any]] = []
    for target in EXPRESSION_ERROR_TARGETS:
        tau, val_acc, val_err = fit_error_rate_threshold(val_expr_scores, target)
        rows.append({
            "target_error_rate": target,
            "target_error_percent": int(round(target * 100)),
            "found": tau is not None,
            "tau_val": tau,
            "val_accepted": int(val_acc),
            "val_total": int(val_total),
            "val_acceptance_rate": val_acc / val_total if val_total > 0 else 0.0,
            "val_accepted_errors": int(val_err),
            "val_accepted_error_rate": val_err / val_acc if val_acc > 0 else None,
        })
    return rows


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if v is None else v for k, v in row.items()})


def plot_sensitivity_curves(
    part_a: list[dict[str, Any]],
    part_b: list[dict[str, Any]],
    part_c: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fig.patch.set_facecolor("white")

    # Panel A: Age test width vs coverage
    ax = axes[0]
    ax.set_facecolor("white")
    cov_a = [row["test_coverage"] * 100.0 for row in part_a]
    wid_a = [row["test_mean_width"] for row in part_a]
    ax.plot(cov_a, wid_a, marker="o", linewidth=2.0, color="#1f77b4")
    for row, x, y in zip(part_a, cov_a, wid_a, strict=True):
        ax.annotate(
            f"q({row['quantile_percent']}%)",
            (x, y),
            textcoords="offset points",
            xytext=(-4, 7),
            fontsize=8.5,
            ha="center",
        )
    ax.set_xlabel("UTKFace Test Coverage (%)")
    ax.set_ylabel("Mean Interval Width (years)")
    ax.set_title("A. Age Interval: Width vs. Coverage")
    ax.set_xlim(min(cov_a) - 3.0, max(cov_a) + 3.0)
    ax.set_ylim(min(wid_a) - 2.0, max(wid_a) + 3.0)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Gender test acceptance rate vs accepted error rate
    ax = axes[1]
    ax.set_facecolor("white")
    acc_b = [row["test_acceptance_rate"] * 100.0 for row in part_b]
    err_b = [row["test_accepted_error_rate"] * 100.0 for row in part_b]
    ax.plot(acc_b, err_b, marker="s", linewidth=2.0, color="#2ca02c")
    for row, x, y in zip(part_b, acc_b, err_b, strict=True):
        offset = (-12, 7) if row["target_error_percent"] == 5 else (0, 7)
        ax.annotate(
            f"{row['target_error_percent']}%",
            (x, y),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.5,
            ha="center",
        )
    ax.set_xlabel("UTKFace Test Acceptance Rate (%)")
    ax.set_ylabel("Test Accepted Error Rate (%)")
    ax.set_title("B. Gender (B2): Error Rate vs. Acceptance")
    ax.set_xlim(min(acc_b) - 4.0, 103.0)
    ax.set_ylim(0.0, max(err_b) + 1.0)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Expression test acceptance rate vs accepted error rate (AffectNet & BTFER)
    ax = axes[2]
    ax.set_facecolor("white")
    aff_acc = [row["affectnet_test_acceptance_rate"] * 100.0 for row in part_c]
    aff_err = [row["affectnet_test_accepted_error_rate"] * 100.0 for row in part_c]
    btf_acc = [row["btfer_test_acceptance_rate"] * 100.0 for row in part_c]
    btf_err = [row["btfer_test_accepted_error_rate"] * 100.0 for row in part_c]
    ax.plot(aff_acc, aff_err, marker="o", linewidth=2.0, color="#d62728", label="AffectNet test")
    ax.plot(btf_acc, btf_err, marker="^", linewidth=2.0, color="#ff7f0e", label="BTFER test")
    for row, x, y in zip(part_c, aff_acc, aff_err, strict=True):
        ax.annotate(
            f"{row['target_acceptance_percent']}%",
            (x, y),
            textcoords="offset points",
            xytext=(-3, 7),
            fontsize=8.0,
            color="#d62728",
            ha="center",
        )
    for row, x, y in zip(part_c, btf_acc, btf_err, strict=True):
        ax.annotate(
            f"{row['target_acceptance_percent']}%",
            (x, y),
            textcoords="offset points",
            xytext=(3, -12),
            fontsize=8.0,
            color="#b35900",
            ha="center",
        )
    ax.set_xlabel("Test Acceptance Rate (%)")
    ax.set_ylabel("Test Accepted Error Rate (%)")
    ax.set_title("C. Expression (E1): Error Rate vs. Acceptance")
    ax.set_xlim(min(aff_acc) - 5.0, 104.0)
    ax.set_ylim(min(btf_err) - 4.0, max(aff_err) + 4.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, facecolor="white")
    plt.close(fig)


def run_analysis(output_dir: Path) -> dict[str, Any]:
    input_manifest = {
        key: {
            "path": rel_posix(path),
            "sha256": sha256_file(path),
        }
        for key, path in INPUT_PATHS.items()
    }

    u_val_age_true, u_val_age_pred, u_val_gender = load_utkface_val(INPUT_PATHS["utkface_val_predictions"])
    u_test_age_true, u_test_age_pred, u_test_gender_probs, u_test_gender_corrs = load_utkface_test(
        INPUT_PATHS["utkface_test_predictions"]
    )
    e_val_scores = load_expression_val(INPUT_PATHS["expression_val_predictions"])
    aff_test_probs, aff_test_corrs, aff_test_rows = load_expression_test(INPUT_PATHS["affectnet_test_predictions"])
    btf_test_probs, btf_test_corrs, _ = load_expression_test(INPUT_PATHS["btfer_test_predictions"])

    u_val_ref = json.loads(INPUT_PATHS["utkface_val_metrics"].read_text(encoding="utf-8"))
    p2_ref = json.loads(INPUT_PATHS["utkface_test_metrics"].read_text(encoding="utf-8"))
    e_val_ref = json.loads(INPUT_PATHS["expression_val_metrics"].read_text(encoding="utf-8"))
    p3_ref = json.loads(INPUT_PATHS["expression_test_metrics"].read_text(encoding="utf-8"))

    reproduction_checks = run_reproduction_checks(
        u_val_age_true=u_val_age_true,
        u_val_age_pred=u_val_age_pred,
        u_val_gender=u_val_gender,
        u_test_age_true=u_test_age_true,
        u_test_age_pred=u_test_age_pred,
        u_test_gender_probs=u_test_gender_probs,
        u_test_gender_corrs=u_test_gender_corrs,
        e_val_scores=e_val_scores,
        aff_test_probs=aff_test_probs,
        aff_test_corrs=aff_test_corrs,
        aff_test_rows=aff_test_rows,
        btf_test_probs=btf_test_probs,
        btf_test_corrs=btf_test_corrs,
        u_val_ref=u_val_ref,
        p2_ref=p2_ref,
        e_val_ref=e_val_ref,
        p3_ref=p3_ref,
    )

    part_a = compute_part_a(u_val_age_true, u_val_age_pred, u_test_age_true, u_test_age_pred)
    part_b = compute_part_b(u_val_gender, u_test_gender_probs, u_test_gender_corrs)
    part_c = compute_part_c(e_val_scores, aff_test_probs, aff_test_corrs, btf_test_probs, btf_test_corrs)
    part_d = compute_part_d(e_val_scores)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_summary_csv(output_dir / "summary_a_age_q.csv", part_a)
    write_summary_csv(output_dir / "summary_b_gender_tau.csv", part_b)
    write_summary_csv(output_dir / "summary_c_expression_tau.csv", part_c)
    write_summary_csv(output_dir / "summary_d_expression_error_rule.csv", part_d)
    plot_sensitivity_curves(part_a, part_b, part_c, output_dir / "threshold_sensitivity.png")

    result: dict[str, Any] = {
        "analysis": "threshold_sensitivity",
        "probability_semantics": (
            "predicted_class_softmax_confidence (max_k softmax(logits)_k), verified from "
            "src/attributes/models.py::_top_class"
        ),
        "inputs": input_manifest,
        "reproduction_checks": reproduction_checks,
        "sensitivity": {
            "A_age_quantile": part_a,
            "B_gender_error_target": part_b,
            "C_expression_acceptance_ratio": part_c,
            "D_expression_gender_error_rule": part_d,
        },
        "outputs": {
            "metrics_json": rel_posix(output_dir / "metrics.json"),
            "summary_a_csv": rel_posix(output_dir / "summary_a_age_q.csv"),
            "summary_b_csv": rel_posix(output_dir / "summary_b_gender_tau.csv"),
            "summary_c_csv": rel_posix(output_dir / "summary_c_expression_tau.csv"),
            "summary_d_csv": rel_posix(output_dir / "summary_d_expression_error_rule.csv"),
            "plot_png": rel_posix(output_dir / "threshold_sensitivity.png"),
        },
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results/threshold_sensitivity",
        help="Output directory for metrics.json, summary CSVs, and statistical chart.",
    )
    args = parser.parse_args()
    result = run_analysis(args.output_dir)
    checks = result["reproduction_checks"]
    print(
        f"Threshold sensitivity analysis complete -> {rel_posix(args.output_dir)} "
        f"(source-consistent checks passed={checks['all_source_consistent_passed']}, "
        f"v2-tau-on-P3 all passed={checks['all_v2_tau_on_p3_passed']})."
    )


if __name__ == "__main__":
    main()
