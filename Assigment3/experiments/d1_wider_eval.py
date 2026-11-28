"""D1: Evaluate SCRFD-10G, SCRFD-0.5G, and YuNet on WIDER FACE val (640x640) with reference AP parity check."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
import logging
import platform
import tempfile
import tomllib
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.data.wider import WiderImage, load_wider_val, prepare_reference_gt_dir
from src.detection import YUNET_TOP_K, build_detector, detector_model_path
from src.eval.wider_eval import (
    Predictions,
    copy_predictions,
    detections_to_xywh,
    evaluate_wider,
    load_predictions,
    save_predictions,
)
from src.video import imread
from tests.third_party import widerface_ref

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "d1.toml"

# Published InsightFace mmdet (PyTorch .pth, NMS=0.45) single-scale 640 WIDER val APs for diagnostic context.
PUBLISHED_SCRFD_AP = {
    "scrfd_10g": {"easy": 0.9516, "medium": 0.9387, "hard": 0.8305, "source": "InsightFace SCRFD-10GF KPS (PyTorch/mmdet, NMS 0.45)"},
    "scrfd_500m": {"easy": 0.9057, "medium": 0.8812, "hard": 0.6851, "source": "InsightFace SCRFD-500M KPS (PyTorch/mmdet, NMS 0.45)"},
}

DETECTOR_LABELS = {
    "scrfd_10g": "SCRFD-10G",
    "scrfd_500m": "SCRFD-0.5G",
    "yunet": "YuNet",
}
DETECTOR_COLORS = {
    "scrfd_10g": "#1f77b4",
    "scrfd_500m": "#ff7f0e",
    "yunet": "#2ca02c",
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dependency_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for pkg in ("numpy", "opencv-python", "onnxruntime-gpu", "scipy", "matplotlib"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def run_detector_on_wider(
    detector_name: str,
    images: list[WiderImage],
    *,
    input_size: int,
    score_thresh: float,
    nms_thresh: float,
    device: str,
    cache_path: Path | None = None,
    reuse_cache: bool = False,
) -> tuple[Predictions, dict[str, object]]:
    """Run one detector over all WIDER val images and return raw score-descending predictions."""
    weights_path = detector_model_path(detector_name)
    detector = build_detector(
        detector_name,
        score_thresh=score_thresh,
        nms_thresh=nms_thresh,
        input_size=input_size,
        device=device,
    )
    actual_device = detector.device
    if reuse_cache and cache_path is not None and cache_path.is_file():
        preds = load_predictions(cache_path)
        meta = {
            "weights": weights_path.name,
            "weights_sha256": file_sha256(weights_path),
            "device": actual_device,
            "input_size": input_size,
            "score_thresh": score_thresh,
            "nms_thresh": nms_thresh,
            "yunet_top_k": YUNET_TOP_K if detector_name == "yunet" else None,
            "reused_cached_predictions": True,
            "inference_elapsed_s": None,
            "unreadable_images": 0,
        }
        return preds, meta

    preds: Predictions = {}
    unreadable = 0
    total_boxes = 0
    t0 = perf_counter()
    for rec in tqdm(images, desc=f"{detector_name}@{input_size}", unit="img"):
        img = imread(rec.path)
        if img is None:
            unreadable += 1
            arr = np.empty((0, 5), dtype=np.float64)
        else:
            dets = detector.detect(img)
            arr = detections_to_xywh(dets)
        total_boxes += len(arr)
        preds.setdefault(rec.event, {})[rec.stem] = arr
    elapsed = perf_counter() - t0
    if cache_path is not None:
        save_predictions(cache_path, preds)
    meta = {
        "weights": weights_path.name,
        "weights_sha256": file_sha256(weights_path),
        "device": actual_device,
        "input_size": input_size,
        "score_thresh": score_thresh,
        "nms_thresh": nms_thresh,
        "yunet_top_k": YUNET_TOP_K if detector_name == "yunet" else None,
        "reused_cached_predictions": False,
        "inference_elapsed_s": elapsed,
        "mean_ms_per_image": (elapsed / len(images)) * 1000.0 if images else 0.0,
        "total_predictions": total_boxes,
        "unreadable_images": unreadable,
    }
    return preds, meta


def plot_pr_curves(eval_results: dict[str, dict[str, dict[str, object]]], output_path: Path, input_size: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, diff in zip(axes, ("easy", "medium", "hard"), strict=True):
        ax.set_facecolor("white")
        for det_name, res in eval_results.items():
            sub = res[diff]
            label = f"{DETECTOR_LABELS.get(det_name, det_name)} (AP={sub['ap']:.4f})"
            ax.plot(
                sub["recall"],
                sub["precision"],
                label=label,
                color=DETECTOR_COLORS.get(det_name),
                linewidth=1.8,
            )
        ax.set_title(f"WIDER FACE Val — {diff.title()} ({input_size}×{input_size})", fontsize=11)
        ax.set_xlabel("Recall (fraction)", fontsize=10)
        if diff == "easy":
            ax.set_ylabel("Precision (fraction)", fontsize=10)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=9, frameon=True, facecolor="white")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=200, facecolor="white")
    plt.close(fig)


def run_reference_parity_check(
    preds: Predictions,
    ours_res: dict[str, dict[str, object]],
    dataset_root: Path,
    iou_thresh: float,
) -> dict[str, object]:
    """Run InsightFace's widerface_ref.wider_evaluation on an independent copy of raw predictions."""
    t0 = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        gt_dir = prepare_reference_gt_dir(Path(tmp), dataset_root)
        ref_aps = widerface_ref.wider_evaluation(copy_predictions(preds), str(gt_dir), iou_thresh=iou_thresh)
    elapsed = perf_counter() - t0
    ref_map = {"easy": float(ref_aps[0]), "medium": float(ref_aps[1]), "hard": float(ref_aps[2])}
    ours_map = {k: float(ours_res[k]["ap"]) for k in ("easy", "medium", "hard")}
    abs_diffs = {k: abs(ours_map[k] - ref_map[k]) for k in ("easy", "medium", "hard")}
    all_finite = all(np.isfinite(v) for v in (*ref_map.values(), *ours_map.values()))
    max_diff = max(abs_diffs.values())
    passed = all_finite and max_diff < 1e-6
    if not passed:
        raise RuntimeError(
            f"Reference AP parity check FAILED: ours={ours_map}, ref={ref_map}, abs_diffs={abs_diffs}"
        )
    return {
        "passed": passed,
        "tolerance": 1e-6,
        "reference_elapsed_s": elapsed,
        "ours_ap": ours_map,
        "reference_ap": ref_map,
        "abs_diff": abs_diffs,
        "max_abs_diff": max_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--reuse-preds", action="store_true", help="reuse cached raw predictions if present")
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    dataset_root = PROJECT_DIR / cfg["dataset_root"]
    output_dir = args.output if args.output is not None else PROJECT_DIR / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or cfg["device"]
    input_size = int(cfg["input_size"])
    score_thresh = float(cfg["score_thresh"])
    nms_thresh = float(cfg["nms_thresh"])
    iou_thresh = float(cfg["iou_thresh"])
    detectors = list(cfg["detectors"])
    ref_detector = str(cfg.get("reference_check_detector", "scrfd_10g"))

    log_path = output_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("d1")
    t_start = perf_counter()

    log.info("Loading WIDER FACE val from %s", dataset_root)
    images = load_wider_val(dataset_root)
    log.info("Loaded %d images", len(images))

    raw_preds_by_det: dict[str, Predictions] = {}
    eval_by_det: dict[str, dict[str, dict[str, object]]] = {}
    detector_records: dict[str, dict[str, object]] = {}

    for det_name in detectors:
        cache_path = output_dir / f"preds_{det_name}_{input_size}.npz"
        preds, meta = run_detector_on_wider(
            det_name,
            images,
            input_size=input_size,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            device=device,
            cache_path=cache_path,
            reuse_cache=args.reuse_preds,
        )
        raw_preds_by_det[det_name] = preds
        t_eval = perf_counter()
        res = evaluate_wider(images, preds, iou_thresh=iou_thresh)
        eval_s = perf_counter() - t_eval
        eval_by_det[det_name] = res

        record = {
            **meta,
            "eval_elapsed_s": eval_s,
            "predictions_file": cache_path.name,
            "ap": {d: float(res[d]["ap"]) for d in ("easy", "medium", "hard")},
            "max_recall": {d: float(res[d]["max_recall"]) for d in ("easy", "medium", "hard")},
            "gt_count": {d: int(res[d]["gt_count"]) for d in ("easy", "medium", "hard")},
            "total_predictions": int(res["hard"]["total_predictions"]),
        }
        if det_name in PUBLISHED_SCRFD_AP:
            pub = PUBLISHED_SCRFD_AP[det_name]
            record["published_reference"] = pub
            record["delta_vs_published_ap"] = {
                d: float(res[d]["ap"]) - float(pub[d]) for d in ("easy", "medium", "hard")
            }
        detector_records[det_name] = record
        log.info(
            "%s (%s, %d): Easy=%.4f, Medium=%.4f, Hard=%.4f | preds=%d | infer=%.2fs, eval=%.2fs",
            det_name,
            meta["device"],
            input_size,
            record["ap"]["easy"],
            record["ap"]["medium"],
            record["ap"]["hard"],
            record["total_predictions"],
            meta["inference_elapsed_s"] or 0.0,
            eval_s,
        )

    log.info("Running InsightFace widerface_ref parity check on %s full raw predictions...", ref_detector)
    parity = run_reference_parity_check(
        raw_preds_by_det[ref_detector], eval_by_det[ref_detector], dataset_root, iou_thresh
    )
    log.info("Reference parity check PASSED (max_abs_diff=%.3e)", parity["max_abs_diff"])

    pr_path = output_dir / "pr_curves.png"
    plot_pr_curves(eval_by_det, pr_path, input_size)
    log.info("Saved PR curves to %s", pr_path)

    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "detector", "device", "input_size", "score_thresh", "nms_thresh",
            "easy_ap", "medium_ap", "hard_ap",
            "easy_max_recall", "medium_max_recall", "hard_max_recall",
            "total_predictions", "inference_elapsed_s", "mean_ms_per_image",
        ])
        for det_name in detectors:
            r = detector_records[det_name]
            writer.writerow([
                det_name, r["device"], input_size, score_thresh, nms_thresh,
                f"{r['ap']['easy']:.6f}", f"{r['ap']['medium']:.6f}", f"{r['ap']['hard']:.6f}",
                f"{r['max_recall']['easy']:.6f}", f"{r['max_recall']['medium']:.6f}", f"{r['max_recall']['hard']:.6f}",
                r["total_predictions"],
                "" if r["inference_elapsed_s"] is None else f"{r['inference_elapsed_s']:.3f}",
                "" if r.get("mean_ms_per_image") is None else f"{r['mean_ms_per_image']:.3f}",
            ])

    metrics = {
        "experiment": "D1",
        "config_file": str(args.config.relative_to(PROJECT_DIR)) if args.config.is_relative_to(PROJECT_DIR) else str(args.config),
        "seed": int(cfg["seed"]),
        "dataset": "WIDER FACE val",
        "images": len(images),
        "input_size": input_size,
        "score_thresh": score_thresh,
        "nms_thresh": nms_thresh,
        "iou_thresh": iou_thresh,
        "dependencies": dependency_versions(),
        "detectors": detector_records,
        "reference_parity_check": {
            "detector": ref_detector,
            **parity,
        },
        "total_elapsed_s": perf_counter() - t_start,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info("Saved metrics to %s (total %.2fs)", metrics_path, metrics["total_elapsed_s"])


if __name__ == "__main__":
    main()
