"""Fit V2 display settings from the fixed validation partition using the app's models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from math import ceil
from pathlib import Path
from platform import python_version
from random import Random
from time import perf_counter

import cv2
import numpy as np
import onnxruntime

from app import open_detector
from src.app_config import ATTRIBUTE_CROP_CONFIG, DEFAULT_CONFIG, attribute_id, load_settings, load_tight_crop_padding
from src.attributes.models import EXPRESSION_LABELS, GENDER_LABELS, AgeGenderModel, ExpressionModel
from src.data.face_inputs import DETECTION_STATES, TIGHT_CROP_ADAPTATION, detect_single, detection_state
from src.pipeline import apparent_age_readout

PROJECT = Path(__file__).resolve().parents[1]
SEED = 42


def dependency_versions() -> dict[str, str | None]:
    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        torch_version = None
    return {
        "python": python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "onnxruntime": onnxruntime.__version__, "torch": torch_version,
    }


def fit_gender_threshold(scores: list[tuple[float, bool]]) -> tuple[float | None, int, int]:
    """Find the lowest score with a nonempty acceptance set and at most 5% errors."""
    counts: dict[float, Counter] = defaultdict(Counter)
    for score, correct in scores:
        counts[score][correct] += 1
    accepted = errors = 0
    best: tuple[float | None, int, int] = (None, 0, 0)
    for threshold in sorted(counts, reverse=True):
        group = counts[threshold]
        accepted += sum(group.values())
        errors += group[False]
        if 20 * errors <= accepted:
            best = threshold, accepted, errors
    return best


def fit_expression_threshold(scores: list[tuple[float, bool]]) -> tuple[float | None, int, int]:
    if not scores:
        return None, 0, 0
    ordered = sorted((score for score, _ in scores), reverse=True)
    threshold = ordered[ceil(0.8 * len(ordered)) - 1]
    accepted = [correct for score, correct in scores if score >= threshold]
    return threshold, len(accepted), sum(not correct for correct in accepted)


def load_validation(path: Path, *, expression: bool) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"path", "sha1", "split"} | ({"label", "source_split"} if expression else {"age", "gender", "race"})
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain {', '.join(sorted(required))}.")
        rows = [row for row in reader if row["split"] == "validation"]
    if not rows:
        raise ValueError(f"{path} contains no validation rows.")
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError(f"{path} contains duplicate validation paths.")
    if expression and any(
        row["source_split"] != "package_val"
        or Path(row["path"]).parts[:1] != ("val",)
        or row["label"] not in EXPRESSION_LABELS
        for row in rows
    ):
        raise ValueError("Use the AffectNet package val folder with the seven manually verified expression labels.")
    return rows


def read_image(root: Path, row: dict[str, str]) -> np.ndarray | None:
    path = Path(row["path"])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a dataset-relative path: {path}")
    raw = (root / path).read_bytes()
    if hashlib.sha1(raw).hexdigest() != row["sha1"].lower():
        raise ValueError(f"Image does not match the split manifest: {path}")
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None


def age_report(pairs: list[tuple[float, int]]) -> dict[str, float | int | None]:
    if not pairs:
        return {"valid": 0, "mae": None, "rmse": None, "q": None, "rounded_covered": 0}
    absolute_errors = np.asarray([abs(predicted - expected) for predicted, expected in pairs])
    q = float(np.quantile(absolute_errors, 0.8))
    covered = 0
    for predicted, expected in pairs:
        low, high = apparent_age_readout(predicted, q, enabled=True)["interval"]
        covered += low <= expected <= high
    return {
        "valid": len(pairs), "mae": float(absolute_errors.mean()), "rmse": float(np.sqrt((absolute_errors ** 2).mean())),
        "q": q, "rounded_covered": covered,
    }


def classification_report(pairs: list[tuple[float, bool]], fit) -> dict[str, float | int | None]:
    tau, accepted, errors = fit(pairs)
    return {"valid": len(pairs), "correct": sum(correct for _, correct in pairs),
            "tau": tau, "accepted": accepted, "accepted_errors": errors}


def macro_f1(predictions: list[dict], labels: tuple[str, ...]) -> float | None:
    pairs = Counter((row["expected_class"], row["predicted_class"]) for row in predictions if row["predicted_class"])
    if not pairs:
        return None
    scores = []
    for label in labels:
        true_positive = pairs[label, label]
        expected = sum(pairs[label, other] for other in labels)
        predicted = sum(pairs[other, label] for other in labels)
        scores.append(2 * true_positive / (expected + predicted) if expected + predicted else 0.0)
    return sum(scores) / len(scores)


def calibrate(args: argparse.Namespace) -> dict:
    expression = args.dataset == "affectnet"
    rows = load_validation(args.manifest, expression=expression)
    if args.limit is not None:
        rows = Random(SEED).sample(rows, min(args.limit, len(rows)))
    for path in (args.output / "predictions.csv", args.output / "metrics.json"):
        if path.exists():
            raise FileExistsError(f"Choose a new output directory. {path} already exists.")
    settings = load_settings(args.config, device=args.device)
    padding = load_tight_crop_padding() if expression else None
    detector = open_detector(settings)
    cfg = settings.expression if expression else settings.age_gender
    model = (
        ExpressionModel(cfg.model, cfg.profile, settings.device) if expression
        else AgeGenderModel(cfg.model, cfg.profile, cfg.age_group_medians, settings.device)
    )
    detector_parts = settings.detector_parts()
    validation_id = attribute_id(cfg.model, model.signature(), detector_parts, tight_crop_padding=padding)
    offline_detector = load_settings(ATTRIBUTE_CROP_CONFIG)
    ages: list[tuple[float, int]] = []
    classes: list[tuple[float, bool]] = []
    counts = Counter()
    predictions = []
    print(f"{args.dataset} {'smoke' if args.limit is not None else 'validation'}: "
          f"{len(rows)} images on {detector.device}/{model.device}.", flush=True)
    start = perf_counter()
    for index, source in enumerate(rows, 1):
        prediction = {
            "path": source["path"], "face_count": "", "expected_age": source.get("age", ""),
            "expected_class": source["label"] if expression else GENDER_LABELS[int(source["gender"])],
            "apparent_age": "", "predicted_class": "", "probability": "",
        }
        image = read_image(args.data, source)
        if image is None:
            state = "unreadable"
        else:
            face, face_count = detect_single(image, detector, padding_ratio=padding or 0.0)
            prediction["face_count"] = face_count
            state = detection_state(face, face_count)
            if face is not None:
                output = model.predict(image, [face])[0]
                if expression:
                    classification = output
                else:
                    classification = output.gender if output is not None else None
                    if output is not None and output.age is not None:
                        ages.append((output.age, int(source["age"])))
                        prediction["apparent_age"] = output.age
                if classification is not None:
                    prediction.update(predicted_class=classification.label, probability=classification.probability)
                    classes.append((classification.probability, classification.label == prediction["expected_class"]))
        counts[state] += 1
        predictions.append({**prediction, "detection_state": state})
        if index % 250 == 0:
            print(f"Validated {index}/{len(rows)} images.", flush=True)
    report = {
        "dataset": args.dataset,
        "partition": "validation",
        "mode": "smoke" if args.limit is not None else "calibration",
        "seed": SEED,
        "dependencies": dependency_versions(),
        "manifest": args.manifest.name,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "detector": {"name": detector.name, "device": detector.device, "input_size": settings.input_size,
                     "score_thresh": settings.score_thresh, "nms_thresh": settings.nms_thresh},
        "model": {"profile": cfg.profile, "weights": cfg.model.name, "device": model.device, "config_id": validation_id},
        "input_adaptation": TIGHT_CROP_ADAPTATION if expression else "raw",
        "matches_offline_detector": detector_parts == offline_detector.detector_parts(),
        "samples": len(rows),
        "detection": {state: counts[state] for state in DETECTION_STATES},
        "inference_elapsed_s": perf_counter() - start,
    }
    if expression:
        report["tight_crop_padding_ratio"] = padding
        report["expression"] = {
            **classification_report(classes, fit_expression_threshold), "macro_f1": macro_f1(predictions, EXPRESSION_LABELS)
        }
    else:
        report["age"] = age_report(ages)
        report["gender"] = {
            **classification_report(classes, fit_gender_threshold), "macro_f1": macro_f1(predictions, GENDER_LABELS)
        }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    with (args.output / "metrics.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("utkface", "affectnet"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--limit", type=int, help="run a reproducible smoke subset")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    args.data = args.data or PROJECT / "data" / args.dataset
    args.manifest = args.manifest or PROJECT / "results/splits" / f"{args.dataset}.csv"
    args.output = args.output or PROJECT / "results/v2" / args.dataset
    try:
        report = calibrate(args)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
