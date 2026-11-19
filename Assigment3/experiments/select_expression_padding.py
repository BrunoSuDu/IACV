"""Compare tight-crop padding using only AffectNet's de-duplicated package val split."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from app import open_detector
from src.app_config import ATTRIBUTE_CROP_CONFIG, load_settings
from src.data.face_inputs import (
    DETECTION_STATES, TIGHT_CROP_ADAPTATION, TIGHT_CROP_PADDING_RATIOS, detect_single, detection_state,
)
from src.overlay import draw_detection
from src.structures import Detection
from src.video import imwrite

from .calibrate_v2 import PROJECT, SEED, dependency_versions, load_validation, read_image


def draw_sample(tile: np.ndarray, image: np.ndarray, face: Detection) -> None:
    """Keep the image and the full mapped box visible on a neutral background."""
    height, width = image.shape[:2]
    lower = np.minimum(face.box[:2], (0, 0))
    upper = np.maximum(face.box[2:], (width, height))
    if face.landmarks is not None:
        lower = np.minimum(lower, face.landmarks.min(axis=0))
        upper = np.maximum(upper, face.landmarks.max(axis=0))
    viewport = np.array([tile.shape[1], tile.shape[0] - 24])
    extent = upper - lower
    scale = float(np.min((viewport - 24) / extent))
    origin = np.rint((viewport - extent * scale) / 2 - lower * scale).astype(int)
    x, y = origin
    resized = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    h, w = resized.shape[:2]
    tile[y:y + h, x:x + w] = resized
    box = face.box * scale + np.tile(origin, 2)
    landmarks = face.landmarks * scale + origin if face.landmarks is not None else None
    draw_detection(tile, Detection(box, face.score, landmarks))


def write_contact_sheet(
    path: Path, ratio: float, data: Path, examples: list[tuple[dict[str, str], Detection]]
) -> None:
    tile_size = 224
    header = 44
    sheet = np.full((header + 4 * tile_size, 4 * tile_size, 3), 45, dtype=np.uint8)
    color = (230, 230, 230)
    cv2.putText(sheet, f"Black padding {ratio:.0%} per side", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1, cv2.LINE_AA)
    for index, (row, face) in enumerate(examples):
        image = read_image(data, row)
        if image is None:
            raise ValueError(f"Cannot decode the matched sample {row['path']}.")
        grid_row, grid_column = divmod(index, 4)
        y, x = header + grid_row * tile_size, grid_column * tile_size
        tile = sheet[y:y + tile_size, x:x + tile_size]
        tile[1:-1, 1:-1] = 67
        draw_sample(tile, image, face)
        cv2.putText(tile, Path(row["path"]).name, (12, tile_size - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    if not imwrite(path, sheet):
        raise OSError(f"Could not write {path}.")


def compare(args: argparse.Namespace) -> dict:
    rows = load_validation(args.manifest, expression=True)
    ratios = TIGHT_CROP_PADDING_RATIOS
    sheet_names = {ratio: f"padding_{round(ratio * 100)}.png" for ratio in ratios}
    for name in ("metrics.json", *sheet_names.values()):
        path = args.output / name
        if path.exists():
            raise FileExistsError(f"Choose a new output directory. {path} already exists.")
    settings = load_settings(ATTRIBUTE_CROP_CONFIG, device=args.device)
    detector = open_detector(settings)
    detector_parts = settings.detector_parts()
    counts = {ratio: Counter() for ratio in ratios}
    matches: dict[float, list[tuple[dict[str, str], Detection]]] = {ratio: [] for ratio in ratios}
    print(f"Comparing {len(rows)} validation images on {detector.device}.", flush=True)
    start = perf_counter()
    for index, row in enumerate(rows, 1):
        image = read_image(args.data, row)
        for ratio in ratios:
            if image is None:
                counts[ratio]["unreadable"] += 1
                continue
            face, count = detect_single(image, detector, padding_ratio=ratio)
            counts[ratio][detection_state(face, count)] += 1
            if face is not None:
                matches[ratio].append((row, face))
        if index % 250 == 0:
            print(f"Compared {index}/{len(rows)} images.", flush=True)
    elapsed = perf_counter() - start
    selected = max(ratios, key=lambda ratio: (counts[ratio]["matched"], -ratio))
    args.output.mkdir(parents=True, exist_ok=True)
    candidates = []
    for ratio in ratios:
        matched = matches[ratio]
        examples = Random(SEED).sample(matched, min(16, len(matched)))
        write_contact_sheet(args.output / sheet_names[ratio], ratio, args.data, examples)
        candidates.append({
            "padding_ratio": ratio,
            **{state: counts[ratio][state] for state in DETECTION_STATES},
            "match_rate": len(matched) / len(rows),
            "mean_detection_score": mean(face.score for _, face in matched) if matched else None,
            "contact_sheet": sheet_names[ratio],
            "examples": [row["path"] for row, _ in examples],
        })
    report = {
        "dataset": "affectnet",
        "partition": "validation",
        "source_split": "package_val",
        "samples": len(rows),
        "manifest": args.manifest.name,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "seed": SEED,
        "dependencies": dependency_versions(),
        "detector": {
            "name": detector.name, "device": detector.device, "input_size": settings.input_size,
            "score_thresh": settings.score_thresh, "nms_thresh": settings.nms_thresh,
            "weights_sha256": detector_parts[4], "profile_id": detector_parts[5],
        },
        "input_adaptation": TIGHT_CROP_ADAPTATION,
        "selection_rule": "Highest matched count on the same validation rows; ties use smaller padding.",
        "selected_padding_ratio": selected,
        "candidates": candidates,
        "inference_elapsed_s": elapsed,
    }
    with (args.output / "metrics.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "affectnet")
    parser.add_argument("--manifest", type=Path, default=PROJECT / "results/splits/affectnet.csv")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/C_pad_select")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    try:
        report = compare(args)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")
    for row in report["candidates"]:
        print(f"{row['padding_ratio']:.0%}: {row['matched']}/{report['samples']} ({row['match_rate']:.1%})")
    print(f"Selected {report['selected_padding_ratio']:.0%}. Metrics: {args.output / 'metrics.json'}")


if __name__ == "__main__":
    main()
