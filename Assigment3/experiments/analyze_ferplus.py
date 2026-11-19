"""Analyze the saved FERPlus predictions on the de-duplicated AffectNet package val."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from time import perf_counter

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.attributes.models import EXPRESSION_LABELS

PROJECT = Path(__file__).resolve().parents[1]
PREDICTIONS = PROJECT / "results/v2/affectnet_pad_selected/predictions.csv"
BIN_EDGES = tuple(index / 10 for index in range(11))


@dataclass(frozen=True)
class Prediction:
    actual: str
    predicted: str
    probability: float


def read_predictions(path: Path) -> tuple[list[Prediction], str]:
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    required = {"path", "expected_class", "predicted_class", "probability", "detection_state"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError(f"{path} needs these columns: {', '.join(sorted(required))}.")
    paths = set()
    predictions = []
    for row in reader:
        source = PurePosixPath(row["path"] or "")
        if source.parts[:1] != ("val",) or len(source.parts) < 2 or ".." in source.parts:
            raise ValueError(f"Row {reader.line_num} is outside the AffectNet package val.")
        if source in paths:
            raise ValueError(f"Duplicate validation path on row {reader.line_num}.")
        paths.add(source)
        actual, predicted = row["expected_class"], row["predicted_class"]
        if row["detection_state"] != "matched" or actual not in EXPRESSION_LABELS or predicted not in EXPRESSION_LABELS:
            raise ValueError(f"Expected a matched seven-class prediction on row {reader.line_num}.")
        try:
            probability = float(row["probability"])
        except (ValueError, TypeError):
            raise ValueError(f"Invalid probability on row {reader.line_num}: {row['probability']!r}.") from None
        if not 0 <= probability <= 1:
            raise ValueError(f"Invalid probability on row {reader.line_num}: {probability!r}.")
        predictions.append(Prediction(actual, predicted, probability))
    if not predictions:
        raise ValueError(f"{path} contains no predictions.")
    return predictions, hashlib.sha256(raw).hexdigest()


def accuracy(correct: np.ndarray) -> dict:
    samples = len(correct)
    hits = int(correct.sum())
    return {"samples": samples, "correct": hits, "errors": samples - hits,
            "accuracy": hits / samples if samples else None}


def confidence_bins(probabilities: np.ndarray, correct: np.ndarray) -> list[dict]:
    indices = np.searchsorted(BIN_EDGES, probabilities, side="right") - 1
    last = len(BIN_EDGES) - 2
    indices = np.minimum(indices, last)
    bins = []
    for index, (low, high) in enumerate(zip(BIN_EDGES, BIN_EDGES[1:])):
        mask = indices == index
        summary = accuracy(correct[mask])
        bins.append({
            "lower_probability": low, "upper_probability": high, "upper_inclusive": index == last,
            **summary, "mean_probability": float(probabilities[mask].mean()) if summary["samples"] else None,
        })
    return bins


def plot_confusion(output: Path, fractions: np.ndarray, sizes: np.ndarray) -> None:
    fig = Figure(figsize=(7.5, 6.0), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    palette = matplotlib.colormaps["Blues"].with_extremes(bad="#eeeeee")
    plot = ax.imshow(fractions, cmap=palette, vmin=0, vmax=1)
    fig.colorbar(plot, ax=ax, format=PercentFormatter(1), label="Share of annotated class (%)", shrink=0.88)
    indices = range(len(EXPRESSION_LABELS))
    ax.set_xticks(indices, labels=[name.title() for name in EXPRESSION_LABELS])
    ax.set_yticks(indices, labels=[f"{name.title()} (n={size})" for name, size in zip(EXPRESSION_LABELS, sizes)])
    ax.set(xlabel="Predicted expression", ylabel="AffectNet annotation",
           title=f"FERPlus confusion matrix\nAffectNet package val (n={sizes.sum()})")
    ax.tick_params(length=0)
    for row, column in np.ndindex(fractions.shape):
        value = fractions[row, column]
        text = f"{value:.1%}" if np.isfinite(value) else "—"
        ax.text(column, row, text, ha="center", va="center", fontsize=9,
                color="white" if value >= 0.57 else "#17212d")
    fig.savefig(output, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)


def plot_reliability(output: Path, bins: list[dict], threshold: float) -> None:
    fig = Figure(figsize=(7.2, 5.8), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    ax, histogram = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (3, 1)})
    points = [bucket for bucket in bins if bucket["samples"]]
    ax.plot([0, 1], [0, 1], "--", color="#636b75", linewidth=1.3, label="Perfect calibration")
    ax.plot([bucket["mean_probability"] for bucket in points], [bucket["accuracy"] for bucket in points],
            "-o", color="#2166ac", linewidth=2, markersize=5, clip_on=False, label="FERPlus per-bin accuracy")
    ax.axvline(threshold, linestyle=":", color="#a34824", linewidth=1.6,
               label=f"Display threshold ({threshold:.2%})")
    ax.set(xlim=(0, 1), ylim=(0, 1), ylabel="Observed accuracy (%)",
           title=f"FERPlus reliability\nAffectNet package val (n={sum(bucket['samples'] for bucket in bins)})")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(color="#e2e6ea", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    histogram.bar([(bucket["lower_probability"] + bucket["upper_probability"]) / 2 for bucket in bins],
                  [bucket["samples"] for bucket in bins], width=0.092, color="#96bce0")
    histogram.set(xlabel="Maximum predicted probability (%)", ylabel="Samples (n)")
    histogram.xaxis.set_major_formatter(PercentFormatter(1))
    histogram.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    fig.savefig(output, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)


def analyze(output: Path, threshold: float) -> dict:
    start = perf_counter()
    predictions, source_hash = read_predictions(PREDICTIONS)
    labels = EXPRESSION_LABELS
    pairs = Counter((row.actual, row.predicted) for row in predictions)
    counts = np.array([[pairs[actual, guessed] for guessed in labels] for actual in labels], dtype=int)
    sizes = counts.sum(axis=1)
    fractions = np.divide(counts, sizes[:, None], out=np.full(counts.shape, np.nan), where=sizes[:, None] > 0)
    top = sorted((pair for pair in pairs if pair[0] != pair[1]), key=lambda pair: (-pairs[pair], pair))[:5]
    probabilities = np.array([row.probability for row in predictions])
    correct = np.array([row.actual == row.predicted for row in predictions])
    accepted = probabilities >= threshold
    bins = confidence_bins(probabilities, correct)

    report = {
        "dataset": "affectnet", "partition": "package_val", "model": "ferplus",
        "source": PREDICTIONS.relative_to(PROJECT).as_posix(), "source_sha256": source_hash,
        "tau_expression": threshold, "acceptance_rule": "probability >= tau_expression",
        "overall": accuracy(correct),
        "accepted": accuracy(correct[accepted]), "rejected": accuracy(correct[~accepted]),
        "recall_by_class": {
            name: {"samples": int(sizes[index]), "correct": int(counts[index, index]),
                   "recall": float(fractions[index, index]) if sizes[index] else None}
            for index, name in enumerate(labels)
        },
        "top_confusions": [
            {"actual": actual, "predicted": guessed, "count": pairs[actual, guessed]}
            for actual, guessed in top
        ],
        "confusion_matrix_units": "fraction of each annotated class",
        "confidence_bin_rule": "[lower_probability, upper_probability), with 1.0 included in the final bin",
        "reliability_axes": "Per-bin mean maximum probability and observed top-1 accuracy",
        "dependencies": {"matplotlib": matplotlib.__version__, "numpy": np.__version__},
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "confusion_matrix.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("actual_expression", *labels))
        for name, values in zip(labels, fractions):
            writer.writerow((name, *(float(value) if np.isfinite(value) else None for value in values)))
    with (output / "reliability.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(bins[0]))
        writer.writeheader()
        writer.writerows(bins)
    plot_confusion(output / "confusion_matrix.png", fractions, sizes)
    plot_reliability(output / "reliability.png", bins, threshold)
    report["analysis_elapsed_s"] = perf_counter() - start
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, required=True, help="existing tau_expression from app.toml")
    parser.add_argument("--output", type=Path, default=PREDICTIONS.parent / "analysis")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    try:
        report = analyze(args.output, args.threshold)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
