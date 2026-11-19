"""Keep the AffectNet package splits and remove overlap with reserved expression partitions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import cv2

from src.attributes.models import EXPRESSION_LABELS
from src.data.image_hashes import HAMMING_DISTANCE, DuplicateIndex, perceptual_hash
from src.video import IMAGE_EXT

PROJECT = Path(__file__).resolve().parents[1]
OUTPUTS = ("affectnet.csv", "btfer.csv", "expression_excluded.csv", "expression_metrics.json")
MANIFEST_FIELDS = ("dataset", "path", "split", "source_split", "class_id", "label", "sha1", "phash")
MATCH_FIELDS = ("reason", "matched_dataset", "matched_path", "matched_source_split", "matched_label")


@dataclass(frozen=True)
class Partition:
    dataset: str
    split: str
    source_split: str
    root: Path
    directory: Path

    @property
    def name(self) -> str:
        return f"{self.dataset}_{self.split}"


@dataclass(frozen=True)
class Sample:
    dataset: str
    path: str
    split: str
    source_split: str
    class_id: str
    label: str
    sha1: str = ""
    phash: int | None = None


@dataclass(frozen=True)
class Exclusion:
    sample: Sample
    reason: str
    match: Sample | None = None


def load_labels(path: Path) -> dict[str, dict[str, str]]:
    with path.open("rb") as file:
        labels = tomllib.load(file)
    affectnet, btfer = labels.get("affectnet", {}), labels.get("btfer", {})
    expected = set(EXPRESSION_LABELS)
    if set(affectnet) != {str(i) for i in range(8)} or set(affectnet.values()) != expected | {"contempt"}:
        raise ValueError("AffectNet must map all eight confirmed folder numbers to the seven classes and contempt.")
    if len(btfer) != len(expected) or set(btfer.values()) != expected:
        raise ValueError("BTFER must map its seven folders to the project's seven expression classes.")
    return labels


def scan_partition(
    partition: Partition, labels: dict[str, str], workers: ThreadPoolExecutor
) -> tuple[list[Sample], list[Exclusion]]:
    if not partition.directory.is_dir():
        raise FileNotFoundError(f"Expected expression folders under {partition.directory}. See README.md.")
    folders = {p.name for p in partition.directory.iterdir() if p.is_dir() and not p.name.startswith(".")}
    if folders != set(labels):
        raise ValueError(f"Unexpected class folders under {partition.directory}: {sorted(folders ^ set(labels))}")
    eligible, excluded = [], []
    for class_id, label in sorted(labels.items()):
        images = sorted(p for p in (partition.directory / class_id).rglob("*")
                        if p.is_file() and p.suffix.lower() in IMAGE_EXT)
        if not images:
            raise ValueError(f"No images in {partition.directory / class_id}")
        for path in images:
            sample = Sample(
                partition.dataset, path.relative_to(partition.root).as_posix(),
                partition.split, partition.source_split, class_id, label,
            )
            if label == "contempt":
                excluded.append(Exclusion(sample, "excluded_class"))
            else:
                eligible.append(sample)

    def hash_sample(sample: Sample) -> Sample:
        data = (partition.root / sample.path).read_bytes()
        return replace(sample, sha1=hashlib.sha1(data).hexdigest(), phash=perceptual_hash(data))

    return list(workers.map(hash_sample, eligible)), excluded


def remove_overlaps(partitions: list[list[Sample]]) -> tuple[list[list[Sample]], list[Exclusion]]:
    """Compare each partition with all eligible images in earlier, reserved partitions."""
    earlier: list[DuplicateIndex[Sample]] = []
    retained, exclusions = [], []
    for samples in partitions:
        kept = []
        for sample in samples:
            match = next(
                (pair for index in earlier if (pair := index.match(sample.sha1, sample.phash)) is not None), None
            )
            if match is None:
                kept.append(sample)
            else:
                prior, reason = match
                exclusions.append(Exclusion(sample, reason, prior))
        retained.append(kept)
        index = DuplicateIndex[Sample]()
        for sample in samples:
            index.add(sample.sha1, sample.phash, sample)
        earlier.append(index)
    return retained, exclusions


def manifest_row(sample: Sample) -> dict:
    row = asdict(sample)
    row["phash"] = f"{sample.phash:016x}" if sample.phash is not None else ""
    return row


def write_outputs(output: Path, kept: list[Sample], excluded: list[Exclusion], report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with ExitStack() as stack:
            files = {}
            for name in OUTPUTS:
                path = output / name
                files[name] = stack.enter_context(path.open("x", newline="", encoding="utf-8"))
                created.append(path)
            for dataset in ("affectnet", "btfer"):
                writer = csv.DictWriter(files[f"{dataset}.csv"], fieldnames=MANIFEST_FIELDS)
                writer.writeheader()
                writer.writerows(manifest_row(sample) for sample in kept if sample.dataset == dataset)
            writer = csv.DictWriter(files["expression_excluded.csv"], fieldnames=(*MANIFEST_FIELDS, *MATCH_FIELDS))
            writer.writeheader()
            for item in excluded:
                row = {**manifest_row(item.sample), "reason": item.reason}
                if item.match is not None:
                    row.update(matched_dataset=item.match.dataset, matched_path=item.match.path,
                               matched_source_split=item.match.source_split, matched_label=item.match.label)
                writer.writerow(row)
            json.dump(report, files["expression_metrics.json"], indent=2, allow_nan=False)
            files["expression_metrics.json"].write("\n")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def prepare(args: argparse.Namespace) -> dict:
    labels = load_labels(args.labels)
    btfer_has_test = (args.btfer / "test").is_dir()
    btfer_dir = args.btfer / "test" if btfer_has_test else args.btfer
    partitions = [
        Partition("affectnet", "test", "package_test", args.affectnet, args.affectnet / "test"),
        Partition("btfer", "test", "package_test" if btfer_has_test else "all_images", args.btfer, btfer_dir),
        Partition("affectnet", "validation", "package_val", args.affectnet, args.affectnet / "val"),
        Partition("affectnet", "train", "package_train", args.affectnet, args.affectnet / "train"),
    ]
    start = perf_counter()
    cv2.setNumThreads(1)
    groups, class_exclusions = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for partition in partitions:
            eligible, excluded = scan_partition(partition, labels[partition.dataset], workers)
            groups.append(eligible)
            class_exclusions.extend(excluded)
            print(f"{partition.name}: {len(eligible)} eligible and {len(excluded)} removed by class.", flush=True)
    retained, overlaps = remove_overlaps(groups)
    excluded = [*class_exclusions, *overlaps]
    if any(not kept for kept in retained):
        raise ValueError("At least one required expression partition has no retained images.")
    report = {
        "label_mapping": labels,
        "phash_max_hamming": HAMMING_DISTANCE,
        "cross_partition_priority": [partition.name for partition in partitions],
        "overlap_reference": "all eligible images in earlier source partitions",
        "partitions": {},
        "cross_partition_label_conflicts": sum(item.sample.label != item.match.label for item in overlaps),
    }
    for partition, kept in zip(partitions, retained, strict=True):
        dropped = [item for item in excluded if item.sample.dataset == partition.dataset
                   and item.sample.split == partition.split]
        report["partitions"][partition.name] = {
            "source_split": partition.source_split,
            "input": len(kept) + len(dropped),
            "kept": len(kept),
            "kept_by_label": dict(sorted(Counter(sample.label for sample in kept).items())),
            "excluded_by_reason": dict(Counter(item.reason for item in dropped)),
            "excluded_by_label": dict(sorted(Counter(item.sample.label for item in dropped).items())),
            "matched_source_counts": dict(Counter(
                f"{item.match.dataset}:{item.match.source_split}" for item in dropped if item.match is not None
            )),
            "unreadable_kept": sum(sample.phash is None for sample in kept),
        }
    report["elapsed_s"] = perf_counter() - start
    write_outputs(args.output, [sample for group in retained for sample in group], excluded, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--affectnet", type=Path, default=PROJECT / "data/affectnet")
    parser.add_argument("--btfer", type=Path, default=PROJECT / "data/btfer")
    parser.add_argument("--labels", type=Path, default=PROJECT / "configs/expression_labels.toml")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/splits")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if any((args.output / name).exists() for name in OUTPUTS):
        parser.error("The expression split or its audit already exists. Reuse the existing manifests.")
    try:
        report = prepare(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
