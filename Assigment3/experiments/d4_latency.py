"""D4: Measure CPU and GPU detection latency (median & p95 ms) over 200 fixed WIDER val images."""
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

from experiments.d1_wider_eval import DETECTOR_COLORS, DETECTOR_LABELS, dependency_versions, file_sha256
from src.data.wider import load_wider_val
from src.detection import build_detector, detector_model_path
from src.video import imread

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "d4.toml"


def benchmark_config(
    detector_name: str,
    input_size: int,
    device: str,
    images: list[np.ndarray],
    *,
    score_thresh: float,
    nms_thresh: float,
    warmup_runs: int,
    timed_runs: int,
) -> dict[str, object]:
    weights_path = detector_model_path(detector_name)
    detector = build_detector(
        detector_name,
        score_thresh=score_thresh,
        nms_thresh=nms_thresh,
        input_size=input_size,
        device=device,
    )
    n = len(images)
    for i in range(warmup_runs):
        detector.detect(images[i % n])

    times_ms = np.empty(timed_runs, dtype=np.float64)
    total_faces = 0
    for i in range(timed_runs):
        img = images[i % n]
        t0 = perf_counter()
        dets = detector.detect(img)
        times_ms[i] = (perf_counter() - t0) * 1000.0
        total_faces += len(dets)

    median_ms = float(np.median(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    mean_ms = float(np.mean(times_ms))
    return {
        "detector": detector_name,
        "weights": weights_path.name,
        "weights_sha256": file_sha256(weights_path),
        "requested_device": device,
        "actual_device": detector.device,
        "input_size": input_size,
        "score_thresh": score_thresh,
        "nms_thresh": nms_thresh,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "mean_ms": mean_ms,
        "min_ms": float(np.min(times_ms)),
        "max_ms": float(np.max(times_ms)),
        "median_fps": 1000.0 / median_ms if median_ms > 0 else 0.0,
        "mean_detections_per_image": total_faces / timed_runs,
    }


def plot_latency(records: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    fig.patch.set_facecolor("white")
    for ax, dev, title in zip(
        axes,
        ("cuda", "cpu"),
        ("GPU (CUDA) Detection Latency", "CPU Detection Latency"),
        strict=True,
    ):
        ax.set_facecolor("white")
        sub = [r for r in records if r["actual_device"] == dev]
        by_det: dict[str, list[dict[str, object]]] = {}
        for r in sub:
            by_det.setdefault(str(r["detector"]), []).append(r)
        for det_name, rows in by_det.items():
            rows = sorted(rows, key=lambda r: int(r["input_size"]))
            xs = [int(r["input_size"]) for r in rows]
            med = [float(r["median_ms"]) for r in rows]
            p95 = [float(r["p95_ms"]) for r in rows]
            color = DETECTOR_COLORS.get(det_name)
            label = DETECTOR_LABELS.get(det_name, det_name)
            ax.plot(xs, med, marker="o", linewidth=2.0, color=color, label=f"{label} (median)")
            ax.plot(xs, p95, marker="^", linewidth=1.2, linestyle="--", alpha=0.65, color=color, label=f"{label} (p95)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Input resolution (px)", fontsize=10)
        ax.set_ylabel("Latency per frame (ms)", fontsize=10)
        ax.set_xticks([320, 480, 640])
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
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
    output_dir = args.output if args.output is not None else PROJECT_DIR / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    num_images = int(cfg["num_images"])
    warmup_runs = int(cfg["warmup_runs"])
    timed_runs = int(cfg["timed_runs"])
    score_thresh = float(cfg["score_thresh"])
    nms_thresh = float(cfg["nms_thresh"])
    resolutions = [int(r) for r in cfg["resolutions"]]
    cpu_detectors = list(cfg["cpu_detectors"])
    gpu_detectors = list(cfg["gpu_detectors"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("d4")
    t_start = perf_counter()

    all_records = load_wider_val(dataset_root)
    rng = np.random.default_rng(seed)
    chosen_indices = sorted(rng.choice(len(all_records), size=num_images, replace=False).tolist())
    chosen = [all_records[i] for i in chosen_indices]
    manifest_lines = [f"{r.event}/{r.stem}.jpg" for r in chosen]
    (output_dir / "sample_manifest.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    log.info("Pre-loading %d fixed WIDER val images into memory...", len(chosen))
    images: list[np.ndarray] = []
    for rec in chosen:
        img = imread(rec.path)
        if img is None:
            raise RuntimeError(f"Failed to read sampled image: {rec.path}")
        images.append(img)

    benchmarks: list[dict[str, object]] = []
    # Run GPU configs first, then CPU configs, in deterministic order.
    plan = [(d, size, "cuda") for d in gpu_detectors for size in resolutions] + [
        (d, size, "cpu") for d in cpu_detectors for size in resolutions
    ]
    for det_name, size, dev in plan:
        res = benchmark_config(
            det_name, size, dev, images,
            score_thresh=score_thresh, nms_thresh=nms_thresh,
            warmup_runs=warmup_runs, timed_runs=timed_runs,
        )
        benchmarks.append(res)
        log.info(
            "%-10s | size=%3d | req=%-4s actual=%-4s | median=%6.2f ms | p95=%6.2f ms | %.1f FPS",
            det_name, size, dev, res["actual_device"], res["median_ms"], res["p95_ms"], res["median_fps"],
        )

    csv_path = output_dir / "latency.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "detector", "input_size", "requested_device", "actual_device",
            "median_ms", "p95_ms", "mean_ms", "median_fps", "mean_detections_per_image",
        ])
        for r in benchmarks:
            writer.writerow([
                r["detector"], r["input_size"], r["requested_device"], r["actual_device"],
                f"{r['median_ms']:.4f}", f"{r['p95_ms']:.4f}", f"{r['mean_ms']:.4f}",
                f"{r['median_fps']:.2f}", f"{r['mean_detections_per_image']:.2f}",
            ])

    plot_latency(benchmarks, output_dir / "latency_comparison.png")

    metrics = {
        "experiment": "D4",
        "config_file": str(args.config.relative_to(PROJECT_DIR)) if args.config.is_relative_to(PROJECT_DIR) else str(args.config),
        "seed": seed,
        "dataset": "WIDER FACE val (fixed 200-image sample)",
        "num_images": num_images,
        "sample_manifest": "sample_manifest.txt",
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "score_thresh": score_thresh,
        "nms_thresh": nms_thresh,
        "dependencies": dependency_versions(),
        "benchmarks": benchmarks,
        "total_elapsed_s": perf_counter() - t_start,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info("D4 completed in %.2fs", metrics["total_elapsed_s"])


if __name__ == "__main__":
    main()
