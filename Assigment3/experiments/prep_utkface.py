"""Create the fixed UTKFace raw-image split after label checks and pHash de-duplication."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import perf_counter

import cv2

from src.data.image_hashes import HAMMING_DISTANCE, DuplicateIndex, perceptual_hash
from src.video import IMAGE_EXT

PROJECT = Path(__file__).resolve().parents[1]
PARTS = ("part1", "part2", "part3")
FILENAME = re.compile(r"(\d{1,3})_([01])_([0-4])_(\d{17})")
AGE_CUTS = (3, 10, 20, 30, 40, 50, 60, 70)
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_PERCENTAGES = (70, 15, 15)
SEED = 42


@dataclass(frozen=True)
class Sample:
    path: str
    age: int
    gender: int
    race: int
    age_group: int
    sha1: str
    phash: int | None


def read_sample(root: Path, path: Path) -> tuple[Sample | None, dict[str, str] | None]:
    relative = path.relative_to(root).as_posix()
    labels = FILENAME.fullmatch(path.stem)
    if path.suffix.lower() not in IMAGE_EXT or labels is None or int(labels[1]) > 116:
        return None, {"path": relative, "reason": "invalid_filename", "duplicate_of": ""}
    age, gender, race = (int(labels[index]) for index in (1, 2, 3))
    data = path.read_bytes()
    return Sample(
        relative, age, gender, race, bisect_right(AGE_CUTS, age),
        hashlib.sha1(data).hexdigest(), perceptual_hash(data),
    ), None


def deduplicate(samples: list[Sample]) -> tuple[list[Sample], list[dict[str, str]], int]:
    kept: list[Sample] = []
    excluded: list[dict[str, str]] = []
    index = DuplicateIndex[Sample]()
    conflicting_representatives: set[str] = set()
    conflicting_labels = 0
    for sample in samples:
        match = index.match(sample.sha1, sample.phash)
        if match is not None:
            duplicate, reason = match
            if (sample.age, sample.gender, sample.race) != (duplicate.age, duplicate.gender, duplicate.race):
                conflicting_labels += 1
                conflicting_representatives.add(duplicate.path)
            excluded.append({"path": sample.path, "reason": reason, "duplicate_of": duplicate.path})
            continue
        kept.append(sample)
        index.add(sample.sha1, sample.phash, sample)
    for sample in kept:
        if sample.path in conflicting_representatives:
            excluded.append({"path": sample.path, "reason": "conflicting_duplicate_group", "duplicate_of": ""})
    return [sample for sample in kept if sample.path not in conflicting_representatives], excluded, conflicting_labels


def stratify(samples: list[Sample]) -> dict[str, str]:
    groups: dict[tuple[int, int], list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.age_group, sample.gender].append(sample)
    rng = Random(SEED)
    assignments: dict[str, str] = {}
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda row: row.path)
        rng.shuffle(group)
        counts, remainders = zip(*(divmod(len(group) * percent, 100) for percent in SPLIT_PERCENTAGES))
        counts = list(counts)
        remainder_order = sorted(range(3), key=lambda index: (-remainders[index], index))
        for index in remainder_order[:len(group) - sum(counts)]:
            counts[index] += 1
        start = 0
        for name, count in zip(SPLIT_NAMES, counts, strict=True):
            for sample in group[start:start + count]:
                assignments[sample.path] = name
            start += count
    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data/utkface")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/splits")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    manifest = args.output / "utkface.csv"
    excluded_path = args.output / "utkface_excluded.csv"
    report_path = args.output / "utkface_metrics.json"
    if any(path.exists() for path in (manifest, excluded_path, report_path)):
        parser.error("The UTKFace split or its audit files already exist. Reuse the existing manifest.")
    missing = [name for name in PARTS if not (args.data / name).is_dir()]
    if missing:
        parser.error(f"Expected part1, part2 and part3 under {args.data}. See https://susanqq.github.io/UTKFace/")
    start = perf_counter()
    paths = sorted(path for name in PARTS for path in (args.data / name).iterdir()
                   if path.is_file() and not path.name.startswith("."))
    cv2.setNumThreads(1)
    samples, exclusions = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for index, (sample, exclusion) in enumerate(workers.map(lambda path: read_sample(args.data, path), paths), 1):
            if sample is not None:
                samples.append(sample)
            if exclusion is not None:
                exclusions.append(exclusion)
            if index % 5000 == 0:
                print(f"Scanned {index}/{len(paths)} UTKFace files.", flush=True)
    valid_labels = len(samples)
    kept, duplicates, conflicting_labels = deduplicate(samples)
    if not kept:
        raise ValueError("UTKFace has no eligible images.")
    exclusions.extend(duplicates)
    assignments = stratify(kept)
    args.output.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "split", "age", "gender", "race", "age_group", "sha1", "phash"])
        writer.writeheader()
        for sample in kept:
            row = asdict(sample)
            row["phash"] = f"{sample.phash:016x}" if sample.phash is not None else ""
            writer.writerow({**row, "split": assignments[sample.path]})
    with excluded_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "reason", "duplicate_of"])
        writer.writeheader()
        writer.writerows(exclusions)
    report = {
        "input_files": len(paths),
        "filename_labels_valid": valid_labels,
        "excluded": dict(Counter(row["reason"] for row in exclusions)),
        "duplicate_label_conflicts": conflicting_labels,
        "kept": len(kept),
        "unreadable_kept": sum(sample.phash is None for sample in kept),
        "partitions": dict(Counter(assignments.values())),
        "seed": SEED,
        "phash_max_hamming": HAMMING_DISTANCE,
        "elapsed_s": perf_counter() - start,
    }
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
