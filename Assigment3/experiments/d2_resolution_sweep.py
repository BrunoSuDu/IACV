"""D2: Resolution sweep (320/480/640 x 3 detectors) AP vs D4 latency tradeoff and candidate shortlisting."""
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

from experiments.d1_wider_eval import (
    DETECTOR_COLORS,
    DETECTOR_LABELS,
    dependency_versions,
    run_detector_on_wider,
)
from src.data.wider import load_wider_val
from src.eval.wider_eval import evaluate_wider, load_predictions

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "d2.toml"


def plot_ap_latency(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], "gpu_median_ms", "WIDER Medium AP vs GPU Latency (SCRFD)"),
        (axes[1], "cpu_median_ms", "WIDER Medium AP vs CPU Latency (All Detectors)"),
    ]
    for ax, lat_key, title in panels:
        ax.set_facecolor("white")
        by_det: dict[str, list[dict[str, object]]] = {}
        for r in rows:
            if r.get(lat_key) is not None:
                by_det.setdefault(str(r["detector"]), []).append(r)
        for det_name, items in by_det.items():
            items = sorted(items, key=lambda x: int(x["input_size"]))
            xs = [float(x[lat_key]) for x in items]
            ys = [float(x["medium_ap"]) for x in items]
            color = DETECTOR_COLORS.get(det_name)
            ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=7, color=color,
                    label=DETECTOR_LABELS.get(det_name, det_name))
            for x, y, item in zip(xs, ys, items, strict=True):
                ax.annotate(
                    f"{item['input_size']}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=8.5,
                    color=color,
                )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Detection latency — median (ms / frame)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=9, frameon=True, facecolor="white")
    axes[0].set_ylabel("WIDER FACE Val Medium AP (fraction)", fontsize=10)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=200, facecolor="white")
    plt.close(fig)


GPU_CANDIDATES = 2
CPU_FALLBACK_KEY = ("scrfd_500m", 640)


def _key(row: dict[str, object]) -> str:
    return f"{row['detector']}@{row['input_size']}"


def pareto_front(rows: list[dict[str, object]], latency_key: str) -> list[dict[str, object]]:
    """Rows not dominated in (lower latency, higher Medium AP); rows without that latency are skipped."""
    timed = [r for r in rows if r.get(latency_key) is not None]
    front = []
    for r in timed:
        lat, ap = float(r[latency_key]), float(r["medium_ap"])
        dominated = any(
            float(o[latency_key]) <= lat and float(o["medium_ap"]) >= ap
            and (float(o[latency_key]) < lat or float(o["medium_ap"]) > ap)
            for o in timed if o is not r
        )
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda r: float(r[latency_key]))


def write_selection_markdown(
    rows: list[dict[str, object]], candidates: list[dict[str, object]], path: Path, *,
    gpu_front: list[dict[str, object]], cpu_front: list[dict[str, object]],
    cpu_fallback: dict[str, object] | None,
) -> None:
    lines = [
        "# D2 Detection Resolution Trade-off and Candidate Selection",
        "",
        "The official WIDER FACE val split is the development benchmark and is also used for candidate selection, so it is not an independent test set.",
        "The table combines the Easy/Medium/Hard AP from D1/D2 with the per-frame median/p95 latency from D4 (200 images, 50 warm-up runs, 500 timed runs, score=0.5, NMS=0.4).",
        "",
        "| Detector | Input | Easy AP | Medium AP | Hard AP | GPU median / p95 (ms) | CPU median / p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        gpu = (
            f"{r['gpu_median_ms']:.2f} / {r['gpu_p95_ms']:.2f}"
            if r.get("gpu_median_ms") is not None
            else "N/A (CPU only)"
        )
        cpu = (
            f"{r['cpu_median_ms']:.2f} / {r['cpu_p95_ms']:.2f}"
            if r.get("cpu_median_ms") is not None
            else "N/A"
        )
        lines.append(
            f"| {DETECTOR_LABELS.get(str(r['detector']), r['detector'])} | {r['input_size']} | "
            f"{r['easy_ap']:.4f} | {r['medium_ap']:.4f} | {r['hard_ap']:.4f} | {gpu} | {cpu} |"
        )
    lines.extend([
        "",
        "## GPU Application Candidates (confirmed with system Scene 4)",
        "",
        "Pareto front of SCRFD on GPU, Medium AP vs. median latency (lowest latency first): "
        + ", ".join(f"`{_key(r)}`" for r in gpu_front) + ".",
        f"The {len(candidates)} configurations on the front with the highest Medium AP go to the full-pipeline (detection + ArcFace + B2 + E1) 25 FPS check:",
        "",
    ])
    for i, c in enumerate(candidates, 1):
        lines.append(
            f"{i}. **`{c['detector']}` @ {c['input_size']}** — "
            f"Medium AP = {c['medium_ap']:.4f}, Hard AP = {c['hard_ap']:.4f}, "
            f"GPU median = {c['gpu_median_ms']:.2f} ms (p95 {c['gpu_p95_ms']:.2f} ms)."
        )
    lines.extend([
        "",
        "## CPU Fallback Candidate",
        "",
        "Pareto front of the three detectors on CPU (lowest latency first): "
        + ", ".join(f"`{_key(r)}`" for r in cpu_front) + ".",
    ])
    if cpu_fallback is not None:
        on_front = any(r is cpu_fallback for r in cpu_front)
        lines.append(
            f"Without a discrete GPU, the fallback candidate is **`{_key(cpu_fallback)}`**: CPU median {cpu_fallback['cpu_median_ms']:.2f} ms, "
            f"Medium AP {cpu_fallback['medium_ap']:.4f}, "
            + ("on the CPU front" if on_front else "not on the CPU front")
            + ". It outputs the same five landmarks as the application, is measured separately in CPU mode, and is not compared with the GPU candidates."
        )
    lines.extend([
        "",
        "> **Final confirmation**: the frame rate is confirmed with system Scene 4 (two enrolled people, 30 fps): keep `scrfd_10g@640` if it reaches 25 FPS, otherwise switch to `scrfd_10g@480`. It was measured as headless replay (frame step 1, all modules on, median of 3 runs 48.5 frames/s, `results/system_tests/20261128_222758/profile_scene4/`), so `scrfd_10g@640` is kept; window frame rate was not measured separately, and headless throughput is its upper bound.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--reuse-preds", action="store_true")
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    dataset_root = PROJECT_DIR / cfg["dataset_root"]
    output_dir = args.output if args.output is not None else PROJECT_DIR / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    d1_dir = PROJECT_DIR / cfg["d1_dir"]
    d4_path = PROJECT_DIR / cfg["d4_metrics"]
    resolutions = [int(r) for r in cfg["resolutions"]]
    detectors = list(cfg["detectors"])
    score_thresh = float(cfg["score_thresh"])
    nms_thresh = float(cfg["nms_thresh"])
    iou_thresh = float(cfg["iou_thresh"])
    device = args.device or cfg["device"]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("d2")
    t_start = perf_counter()

    # Load D4 latency table if available
    latency_lookup: dict[tuple[str, int, str], dict[str, object]] = {}
    if d4_path.is_file():
        d4 = json.loads(d4_path.read_text(encoding="utf-8"))
        for b in d4["benchmarks"]:
            latency_lookup[(str(b["detector"]), int(b["input_size"]), str(b["actual_device"]))] = b
        log.info("Loaded %d latency benchmarks from %s", len(latency_lookup), d4_path)
    else:
        log.warning("D4 latency file not found at %s; latency columns will be empty", d4_path)

    images = load_wider_val(dataset_root)
    rows: list[dict[str, object]] = []

    for det_name in detectors:
        for size in resolutions:
            d1_cache = d1_dir / f"preds_{det_name}_{size}.npz"
            d2_cache = output_dir / f"preds_{det_name}_{size}.npz"
            if size == 640 and d1_cache.is_file():
                log.info("Reusing D1 640 predictions for %s from %s", det_name, d1_cache)
                preds = load_predictions(d1_cache)
                reused_from = str(d1_cache.relative_to(PROJECT_DIR))
                infer_s = None
                eval_device = "reused_from_D1"
            else:
                preds, meta = run_detector_on_wider(
                    det_name, images,
                    input_size=size, score_thresh=score_thresh, nms_thresh=nms_thresh,
                    device=device, cache_path=d2_cache, reuse_cache=args.reuse_preds,
                )
                reused_from = str(d2_cache.relative_to(PROJECT_DIR)) if meta["reused_cached_predictions"] else None
                infer_s = meta["inference_elapsed_s"]
                eval_device = str(meta["device"])

            res = evaluate_wider(images, preds, iou_thresh=iou_thresh)
            gpu_b = latency_lookup.get((det_name, size, "cuda"))
            cpu_b = latency_lookup.get((det_name, size, "cpu"))
            row = {
                "detector": det_name,
                "input_size": size,
                "eval_device": eval_device,
                "reused_predictions": reused_from,
                "inference_elapsed_s": infer_s,
                "easy_ap": float(res["easy"]["ap"]),
                "medium_ap": float(res["medium"]["ap"]),
                "hard_ap": float(res["hard"]["ap"]),
                "easy_max_recall": float(res["easy"]["max_recall"]),
                "medium_max_recall": float(res["medium"]["max_recall"]),
                "hard_max_recall": float(res["hard"]["max_recall"]),
                "total_predictions": int(res["hard"]["total_predictions"]),
                "gpu_median_ms": float(gpu_b["median_ms"]) if gpu_b else None,
                "gpu_p95_ms": float(gpu_b["p95_ms"]) if gpu_b else None,
                "cpu_median_ms": float(cpu_b["median_ms"]) if cpu_b else None,
                "cpu_p95_ms": float(cpu_b["p95_ms"]) if cpu_b else None,
            }
            rows.append(row)
            log.info(
                "%-10s @ %3d | Easy=%.4f Med=%.4f Hard=%.4f | GPU=%s ms | CPU=%s ms",
                det_name, size, row["easy_ap"], row["medium_ap"], row["hard_ap"],
                f"{row['gpu_median_ms']:.2f}" if row["gpu_median_ms"] is not None else "N/A",
                f"{row['cpu_median_ms']:.2f}" if row["cpu_median_ms"] is not None else "N/A",
            )

    # GPU candidates: the two highest-Medium-AP SCRFD configurations on the GPU AP-latency Pareto front.
    # CPU fallback: SCRFD-0.5G@640, checked against the CPU front of all three detectors.
    scrfd_rows = [r for r in rows if str(r["detector"]).startswith("scrfd")]
    gpu_front = pareto_front(scrfd_rows, "gpu_median_ms")
    candidates = sorted(gpu_front, key=lambda r: float(r["medium_ap"]), reverse=True)[:GPU_CANDIDATES]
    cpu_front = pareto_front(rows, "cpu_median_ms")
    cpu_fallback = next(
        (r for r in scrfd_rows if (r["detector"], r["input_size"]) == CPU_FALLBACK_KEY), None
    )

    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "detector", "input_size", "easy_ap", "medium_ap", "hard_ap",
            "gpu_median_ms", "gpu_p95_ms", "cpu_median_ms", "cpu_p95_ms", "total_predictions",
        ])
        for r in rows:
            writer.writerow([
                r["detector"], r["input_size"],
                f"{r['easy_ap']:.6f}", f"{r['medium_ap']:.6f}", f"{r['hard_ap']:.6f}",
                "" if r["gpu_median_ms"] is None else f"{r['gpu_median_ms']:.4f}",
                "" if r["gpu_p95_ms"] is None else f"{r['gpu_p95_ms']:.4f}",
                "" if r["cpu_median_ms"] is None else f"{r['cpu_median_ms']:.4f}",
                "" if r["cpu_p95_ms"] is None else f"{r['cpu_p95_ms']:.4f}",
                r["total_predictions"],
            ])

    plot_ap_latency(rows, output_dir / "ap_latency.png")
    write_selection_markdown(
        rows, candidates, output_dir / "selection.md",
        gpu_front=gpu_front, cpu_front=cpu_front, cpu_fallback=cpu_fallback,
    )

    metrics = {
        "experiment": "D2",
        "config_file": str(args.config.relative_to(PROJECT_DIR)) if args.config.is_relative_to(PROJECT_DIR) else str(args.config),
        "seed": int(cfg["seed"]),
        "dataset": "WIDER FACE val",
        "images": len(images),
        "score_thresh": score_thresh,
        "nms_thresh": nms_thresh,
        "iou_thresh": iou_thresh,
        "d4_latency_source": str(d4_path.relative_to(PROJECT_DIR)) if d4_path.is_file() else None,
        "dependencies": dependency_versions(),
        "results": rows,
        "shortlisted_candidates": [
            {"detector": c["detector"], "input_size": c["input_size"], "medium_ap": c["medium_ap"],
             "hard_ap": c["hard_ap"], "gpu_median_ms": c["gpu_median_ms"], "cpu_median_ms": c["cpu_median_ms"]}
            for c in candidates
        ],
        "candidate_rule": (
            f"Top {GPU_CANDIDATES} SCRFD configurations by Medium AP on the GPU AP-latency Pareto front; "
            "the CPU fallback is reported separately."
        ),
        "gpu_pareto_front": [_key(r) for r in gpu_front],
        "cpu_pareto_front": [_key(r) for r in cpu_front],
        "cpu_fallback_candidate": None if cpu_fallback is None else {
            "detector": cpu_fallback["detector"], "input_size": cpu_fallback["input_size"],
            "medium_ap": cpu_fallback["medium_ap"], "hard_ap": cpu_fallback["hard_ap"],
            "cpu_median_ms": cpu_fallback["cpu_median_ms"],
            "on_cpu_pareto_front": any(r is cpu_fallback for r in cpu_front),
        },
        "total_elapsed_s": perf_counter() - t_start,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info("D2 completed in %.2fs", metrics["total_elapsed_s"])


if __name__ == "__main__":
    main()
