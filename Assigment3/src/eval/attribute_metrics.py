"""Metrics for apparent age, dataset-defined gender labels, and facial expressions."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import ceil

import numpy as np

AGE_GROUP_LABELS = ("0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+")
AGE_GROUP_UPPER = (3, 10, 20, 30, 40, 50, 60, 70)
RACE_LABELS = ("White", "Black", "Asian", "Indian", "Others")


def age_to_group(age: float) -> int:
    """Map an integer/continuous age into UTKFace's 9 age groups (0..8)."""
    value = float(age)
    for idx, upper in enumerate(AGE_GROUP_UPPER):
        if value < upper:
            return idx
    return len(AGE_GROUP_UPPER)


def age_interval(predicted: float, q: float) -> tuple[int, int]:
    """Rounded apparent-age interval [round(pred - q), round(pred + q)] clamped at >= 0."""
    low = max(0, int(round(predicted - q)))
    high = max(low, int(round(predicted + q)))
    return low, high


def fit_age_quantile(y_true: np.ndarray, y_pred: np.ndarray, quantile: float = 0.8) -> float:
    """Fit 80% absolute error quantile q on validation samples."""
    errors = np.abs(np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64))
    if errors.size == 0:
        raise ValueError("Cannot fit age quantile on empty predictions.")
    return float(np.quantile(errors, quantile))


def age_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    q: float | None = None,
    genders: np.ndarray | None = None,
    races: np.ndarray | None = None,
) -> dict[str, object]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0:
        return {"count": 0, "mae": None, "rmse": None}
    err = np.abs(yp - yt)
    out: dict[str, object] = {
        "count": int(yt.size),
        "mae": float(np.mean(err)),
        "rmse": float(np.sqrt(np.mean((yp - yt) ** 2))),
    }
    if q is not None:
        covered = 0
        widths = []
        for t, p in zip(yt.tolist(), yp.tolist(), strict=True):
            lo, hi = age_interval(p, q)
            covered += int(lo <= t <= hi)
            widths.append(hi - lo)
        out["interval"] = {
            "q": float(q),
            "covered": covered,
            "coverage": covered / int(yt.size),
            "mean_width": float(np.mean(widths)),
        }

    # Per age-group MAE and 9x9 age-group confusion matrix
    true_groups = np.array([age_to_group(a) for a in yt], dtype=np.int64)
    pred_groups = np.array([age_to_group(max(0.0, round(a))) for a in yp], dtype=np.int64)
    group_rows = []
    for g_idx, label in enumerate(AGE_GROUP_LABELS):
        sel = true_groups == g_idx
        n = int(np.sum(sel))
        group_rows.append({
            "group_id": g_idx,
            "label": label,
            "count": n,
            "mae": float(np.mean(err[sel])) if n > 0 else None,
            "rmse": float(np.sqrt(np.mean((yp[sel] - yt[sel]) ** 2))) if n > 0 else None,
        })
    out["by_age_group"] = group_rows
    out["age_group_confusion"] = confusion_matrix_summary(true_groups, pred_groups, AGE_GROUP_LABELS)

    if genders is not None:
        g_arr = np.asarray(genders, dtype=np.int64)
        out["by_gender"] = {
            name: {
                "count": int(np.sum(g_arr == idx)),
                "mae": float(np.mean(err[g_arr == idx])) if np.any(g_arr == idx) else None,
            }
            for idx, name in enumerate(("male", "female"))
        }
    if races is not None:
        r_arr = np.asarray(races, dtype=np.int64)
        out["by_race"] = {
            name: {
                "count": int(np.sum(r_arr == idx)),
                "mae": float(np.mean(err[r_arr == idx])) if np.any(r_arr == idx) else None,
            }
            for idx, name in enumerate(RACE_LABELS)
        }
    return out


def confusion_matrix_summary(
    y_true: np.ndarray, y_pred: np.ndarray, labels: tuple[str, ...]
) -> dict[str, object]:
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64), strict=True):
        if 0 <= t < k and 0 <= p < k:
            cm[t, p] += 1
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1), 0.0)
    return {
        "labels": list(labels),
        "counts": cm.tolist(),
        "row_normalized": norm.tolist(),
    }


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: tuple[str, ...],
    *,
    top_k_confusions: int = 5,
) -> dict[str, object]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    k = len(labels)
    cm_info = confusion_matrix_summary(yt, yp, labels)
    cm = np.asarray(cm_info["counts"], dtype=np.int64)
    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = correct / total if total > 0 else 0.0

    per_class = []
    precs, recs, f1s = [], [], []
    for i, name in enumerate(labels):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        pred_pos = int(cm[:, i].sum())
        prec = tp / pred_pos if pred_pos > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class.append({
            "label": name,
            "support": support,
            "predicted": pred_pos,
            "tp": tp,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })
        if support > 0:
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)

    confusions = []
    for i in range(k):
        for j in range(k):
            if i != j and cm[i, j] > 0:
                confusions.append({"actual": labels[i], "predicted": labels[j], "count": int(cm[i, j])})
    confusions.sort(key=lambda x: (-x["count"], x["actual"], x["predicted"]))

    return {
        "count": total,
        "correct": correct,
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recs)) if recs else 0.0,
        "macro_precision": float(np.mean(precs)) if precs else 0.0,
        "macro_recall": float(np.mean(recs)) if recs else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm_info,
        "top_confusions": confusions[:top_k_confusions],
    }


def fit_gender_threshold(scores: list[tuple[float, bool]]) -> tuple[float | None, int, int]:
    """Lowest confidence threshold with non-empty acceptance and accepted error rate <= 5%."""
    counts: dict[float, Counter] = defaultdict(Counter)
    for score, correct in scores:
        counts[float(score)][bool(correct)] += 1
    accepted = errors = 0
    best: tuple[float | None, int, int] = (None, 0, 0)
    for threshold in sorted(counts, reverse=True):
        group = counts[threshold]
        accepted += sum(group.values())
        errors += group[False]
        if 20 * errors <= accepted:
            best = threshold, accepted, errors
    return best


def fit_expression_threshold(scores: list[tuple[float, bool]], target_coverage: float = 0.8) -> tuple[float | None, int, int]:
    """Choose the ceil(target_coverage * n)-th descending max probability (ties included)."""
    if not scores:
        return None, 0, 0
    ordered = sorted((float(s) for s, _ in scores), reverse=True)
    idx = max(0, min(len(ordered) - 1, ceil(target_coverage * len(ordered)) - 1))
    tau = ordered[idx]
    accepted = [bool(c) for s, c in scores if float(s) >= tau]
    return tau, len(accepted), sum(not c for c in accepted)


def evaluate_threshold(probs: np.ndarray, corrects: np.ndarray, tau: float | None) -> dict[str, object]:
    p = np.asarray(probs, dtype=np.float64)
    c = np.asarray(corrects, dtype=bool)
    n = int(p.size)
    if n == 0 or tau is None:
        return {"tau": tau, "total": n, "accepted": 0, "acceptance_rate": 0.0,
                "accepted_correct": 0, "accepted_errors": 0, "accepted_accuracy": None, "accepted_error_rate": None}
    acc_mask = p >= float(tau)
    accepted = int(np.sum(acc_mask))
    acc_correct = int(np.sum(c[acc_mask]))
    acc_errors = accepted - acc_correct
    return {
        "tau": float(tau),
        "total": n,
        "accepted": accepted,
        "acceptance_rate": accepted / n,
        "accepted_correct": acc_correct,
        "accepted_errors": acc_errors,
        "accepted_accuracy": acc_correct / accepted if accepted > 0 else None,
        "accepted_error_rate": acc_errors / accepted if accepted > 0 else None,
    }


def risk_coverage_curve(probs: np.ndarray, corrects: np.ndarray, num_points: int = 20) -> list[dict[str, float]]:
    """Compute risk (error rate) vs coverage curve sorted by descending confidence."""
    p = np.asarray(probs, dtype=np.float64)
    c = np.asarray(corrects, dtype=bool)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(-p, kind="mergesort")
    c_sorted = c[order]
    p_sorted = p[order]
    cum_correct = np.cumsum(c_sorted)
    ks = sorted({max(1, min(n, int(round(f * n)))) for f in np.linspace(0.05, 1.0, num_points)})
    curve = []
    for k in ks:
        acc = float(cum_correct[k - 1] / k)
        curve.append({
            "coverage": k / n,
            "risk": 1.0 - acc,
            "accuracy": acc,
            "threshold": float(p_sorted[k - 1]),
            "accepted": k,
        })
    return curve


def fit_condition_bins(values: np.ndarray, num_bins: int = 4) -> list[float]:
    """Fit quantile bin edges on validation imaging condition values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < num_bins:
        return []
    qs = np.linspace(0.0, 1.0, num_bins + 1)[1:-1]
    edges = sorted({float(v) for v in np.quantile(arr, qs)})
    return edges


def eval_condition_bins(
    values: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    interior_edges: list[float],
) -> list[dict[str, object]]:
    """Evaluate age MAE across validation-defined imaging condition bins, plus missing bucket if any."""
    vals = np.asarray(values, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = np.abs(yp - yt)
    bounds = [-np.inf, *interior_edges, np.inf]
    rows = []
    for i in range(len(bounds) - 1):
        lo, hi = bounds[i], bounds[i + 1]
        if i == 0:
            label = f"<{hi:.2f}"
            sel = np.isfinite(vals) & (vals < hi)
        elif i == len(bounds) - 2:
            label = f">={lo:.2f}"
            sel = np.isfinite(vals) & (vals >= lo)
        else:
            label = f"[{lo:.2f}, {hi:.2f})"
            sel = np.isfinite(vals) & (vals >= lo) & (vals < hi)
        n = int(np.sum(sel))
        rows.append({
            "bin": label,
            "count": n,
            "mae": float(np.mean(err[sel])) if n > 0 else None,
        })
    missing = ~np.isfinite(vals)
    if np.any(missing):
        rows.append({
            "bin": "missing",
            "count": int(np.sum(missing)),
            "mae": float(np.mean(err[missing])),
        })
    return rows
