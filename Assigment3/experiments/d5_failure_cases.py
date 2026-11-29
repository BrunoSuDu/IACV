"""D5: Select and visualize typical failure cases (small faces, large pose, heavy occlusion) with GT (green) and pred (red)."""
from __future__ import annotations

import argparse
import json
import logging
import tomllib
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.d1_wider_eval import DETECTOR_LABELS, dependency_versions
from src.data.wider import WiderImage, load_wider_val
from src.eval.wider_eval import evaluate_image, load_predictions
from src.video import imread, imwrite

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "d5.toml"

CATEGORY_TITLES = {
    "small_face": "Small Faces (<24 px height)",
    "large_pose": "Large / Atypical Head Pose",
    "heavy_occlusion": "Heavy Facial Occlusion",
}


def annotate_failure(
    image: np.ndarray,
    rec: WiderImage,
    gt_status: np.ndarray,
    preds_05: np.ndarray,
    target_indices: list[int],
    *,
    category: str,
    detector_label: str,
) -> np.ndarray:
    """Draw valid GT in green (bold for target missed faces) and predictions >= 0.5 in red."""
    vis = image.copy()
    h, w = vis.shape[:2]
    thick_base = max(1, round(max(h, w) / 500))
    target_set = set(target_indices)
    valid_mask = rec.invalid == 0

    for idx, box in enumerate(rec.boxes):
        if not valid_mask[idx]:
            continue
        x, y, bw, bh = box
        x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(x + bw)), int(round(y + bh))
        if idx in target_set:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), thick_base + 2)
            label = f"MISS {int(round(bh))}px"
            cv2.putText(
                vis, label, (max(0, x1), max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA,
            )
        else:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 180, 40), max(1, thick_base))

    for row in preds_05:
        x, y, bw, bh, score = row
        x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(x + bw)), int(round(y + bh))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 240), max(1, thick_base))
        cv2.putText(
            vis, f"{score:.2f}", (max(0, x1), min(h - 4, y2 + 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 240), 1, cv2.LINE_AA,
        )

    banner_h = 34
    canvas = np.zeros((h + banner_h, w, 3), dtype=np.uint8)
    canvas[:banner_h] = (28, 28, 28)
    canvas[banner_h:] = vis
    n_valid = int(np.sum(valid_mask))
    n_tp = int(np.sum(gt_status[valid_mask] == 1))
    n_fn = n_valid - n_tp
    text = (
        f"{CATEGORY_TITLES[category]} | {detector_label} | {rec.stem} | "
        f"GT={n_valid} TP={n_tp} FN={n_fn} Pred={len(preds_05)} | Green=GT  Red=Pred(>=0.5)"
    )
    cv2.putText(canvas, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def select_candidates(
    images: list[WiderImage],
    gt_statuses: list[np.ndarray],
    preds_05_list: list[np.ndarray],
    cases_per_category: int,
    exclude_stems: set[str] | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Deterministically pick legible, representative failure images per category."""
    used_stems: set[str] = set(exclude_stems or ())
    selected: dict[str, list[dict[str, object]]] = {}

    rules = {
        "small_face": lambda rec, idx: rec.boxes[idx, 3] < 24.0 and rec.boxes[idx, 3] >= 8.0 and rec.occlusion[idx] <= 1,
        "large_pose": lambda rec, idx: rec.pose[idx] == 1 and rec.boxes[idx, 3] >= 36.0 and rec.occlusion[idx] == 0 and rec.blur[idx] <= 1,
        "heavy_occlusion": lambda rec, idx: rec.occlusion[idx] == 2 and rec.boxes[idx, 3] >= 36.0 and rec.pose[idx] == 0 and rec.blur[idx] <= 1,
    }

    for category, predicate in rules.items():
        pool = []
        for img_idx, (rec, status, preds_05) in enumerate(zip(images, gt_statuses, preds_05_list, strict=True)):
            valid = rec.invalid == 0
            n_valid = int(np.sum(valid))
            if n_valid < 1 or n_valid > 18:
                continue
            # Prefer images that also have at least 1 detected face (or clean moderate scenes) for visual contrast
            missed_targets = [
                i for i in range(len(rec.boxes))
                if valid[i] and status[i] == 0 and predicate(rec, i)
            ]
            if not missed_targets:
                continue
            max_target_h = max(float(rec.boxes[i, 3]) for i in missed_targets)
            min_target_h = min(float(rec.boxes[i, 3]) for i in missed_targets)
            has_tp = int(np.sum(status[valid] == 1)) > 0
            # Rank: prefer has_tp (shows model works on easy faces while failing on target), legible face count, clear target size
            if category == "small_face":
                score = (int(has_tp), len(missed_targets) >= 2, -abs(n_valid - 8), -min_target_h)
            else:
                score = (int(has_tp), max_target_h >= 60.0, -abs(n_valid - 4), max_target_h)
            pool.append((score, img_idx, missed_targets))

        pool.sort(key=lambda x: x[0], reverse=True)
        picked = []
        for _, img_idx, missed_targets in pool:
            rec = images[img_idx]
            if rec.stem in used_stems:
                continue
            used_stems.add(rec.stem)
            picked.append({"img_idx": img_idx, "target_indices": missed_targets})
            if len(picked) >= cases_per_category:
                break
        selected[category] = picked
    return selected


def explain_case(category: str, rec: WiderImage, target_indices: list[int], other_missed: dict[str, int]) -> str:
    heights = [float(rec.boxes[i, 3]) for i in target_indices]
    widths = [float(rec.boxes[i, 2]) for i in target_indices]
    comp = ", ".join(f"{DETECTOR_LABELS.get(k, k)} missed {v}/{len(target_indices)}" for k, v in other_missed.items())
    if category == "small_face":
        return (
            f"Contains {len(target_indices)} missed small valid face(s) (height {min(heights):.0f}–{max(heights):.0f} px, "
            f"width {min(widths):.0f}–{max(widths):.0f} px). After 640×640 letterboxing, tiny faces shrink below the "
            f"effective receptive scale of stride-8 anchors and fall below score 0.5 ({comp})."
        )
    if category == "large_pose":
        return (
            f"Contains {len(target_indices)} missed atypical-pose face(s) (height {min(heights):.0f}–{max(heights):.0f} px, "
            f"non-occluded). Extreme yaw/profile angle hides one eye and distorts facial geometry relative to canonical "
            f"frontal training priors ({comp})."
        )
    return (
        f"Contains {len(target_indices)} missed heavily occluded face(s) (height {min(heights):.0f}–{max(heights):.0f} px, "
        f"typical pose). Major facial landmarks are blocked by foreground objects/hands/crowds, reducing confidence below "
        f"the 0.5 threshold ({comp})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    dataset_root = PROJECT_DIR / cfg["dataset_root"]
    d1_dir = PROJECT_DIR / cfg["d1_dir"]
    output_dir = args.output if args.output is not None else PROJECT_DIR / cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    input_size = int(cfg["input_size"])
    op_thresh = float(cfg["operating_score_thresh"])
    iou_thresh = float(cfg["iou_thresh"])
    primary_det = str(cfg["primary_detector"])
    compare_dets = list(cfg["compare_detectors"])
    cases_per_cat = int(cfg["cases_per_category"])
    exclude_stems = set(cfg.get("exclude_stems", []))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger("d5")
    t_start = perf_counter()

    images = load_wider_val(dataset_root)
    preds_by_det = {det: load_predictions(d1_dir / f"preds_{det}_{input_size}.npz") for det in compare_dets}

    # Evaluate primary detector at operating threshold 0.5
    prim_statuses: list[np.ndarray] = []
    prim_preds_05: list[np.ndarray] = []
    for rec in images:
        raw = preds_by_det[primary_det].get(rec.event, {}).get(rec.stem, np.empty((0, 5)))
        p05 = raw[raw[:, 4] >= op_thresh] if len(raw) else np.empty((0, 5))
        _, _, status = evaluate_image(p05, rec.boxes, rec.difficulty_mask("valid"), iou_thresh=iou_thresh)
        prim_statuses.append(status)
        prim_preds_05.append(p05)

    selected = select_candidates(images, prim_statuses, prim_preds_05, cases_per_cat, exclude_stems=exclude_stems)
    case_records: dict[str, list[dict[str, object]]] = {}
    primary_panels: list[tuple[str, np.ndarray]] = []
    md_lines = [
        "# D5 Typical Detection Failure Cases",
        "",
        f"Primary detector: **{DETECTOR_LABELS.get(primary_det, primary_det)}** (640×640, score ≥ {op_thresh}, IoU ≥ {iou_thresh}). "
        "**Green boxes** are valid ground-truth annotations (thick green boxes mark the missed targets of that category); **red boxes** are detector outputs.",
        "",
        "> Each reason sentence is generated by the script from a per-category template and states only the common cause for that category; it is not a per-image conclusion. "
        "Some misses have other causes: in `large_pose_04` the predicted box and the ground-truth box follow different definitions, so IoU < 0.5, "
        "and `heavy_occlusion_03` is a non-natural annotation on a poster.",
        "",
    ]

    for category, picks in selected.items():
        md_lines.append(f"## {CATEGORY_TITLES[category]}")
        md_lines.append("")
        records = []
        for rank, item in enumerate(picks, 1):
            img_idx = int(item["img_idx"])
            targets = list(item["target_indices"])
            rec = images[img_idx]
            img = imread(rec.path)
            if img is None:
                continue

            other_missed: dict[str, int] = {}
            for det in compare_dets:
                raw = preds_by_det[det].get(rec.event, {}).get(rec.stem, np.empty((0, 5)))
                p05 = raw[raw[:, 4] >= op_thresh] if len(raw) else np.empty((0, 5))
                _, _, st = evaluate_image(p05, rec.boxes, rec.difficulty_mask("valid"), iou_thresh=iou_thresh)
                other_missed[det] = sum(int(st[t] == 0) for t in targets)

            vis = annotate_failure(
                img, rec, prim_statuses[img_idx], prim_preds_05[img_idx], targets,
                category=category, detector_label=DETECTOR_LABELS.get(primary_det, primary_det),
            )
            out_file = output_dir / f"{category}_{rank:02d}.jpg"
            imwrite(out_file, vis)
            if rank == 1:
                primary_panels.append((category, vis))

            explanation = explain_case(category, rec, targets, other_missed)
            entry = {
                "rank": rank,
                "primary": rank == 1,
                "file": out_file.name,
                "event": rec.event,
                "stem": rec.stem,
                "image_size": [int(img.shape[1]), int(img.shape[0])],
                "valid_gt_count": int(np.sum(rec.invalid == 0)),
                "primary_tp": int(np.sum(prim_statuses[img_idx][rec.invalid == 0] == 1)),
                "primary_pred_count": len(prim_preds_05[img_idx]),
                "target_missed_indices": targets,
                "target_boxes_xywh": [rec.boxes[i].tolist() for i in targets],
                "missed_by_detector": other_missed,
                "explanation": explanation,
            }
            records.append(entry)
            tag = "[Primary]" if rank == 1 else f"[Extra #{rank}]"
            md_lines.append(f"- {tag} `{out_file.name}` (`{rec.event}/{rec.stem}.jpg`): {explanation}")
        md_lines.append("")
        case_records[category] = records
        log.info("Category %-16s: saved %d failure case(s)", category, len(records))

    # Build clean 1x3 contact sheet for the 3 primary failure cases
    if primary_panels:
        fig, axes = plt.subplots(1, len(primary_panels), figsize=(15.5, 5.2))
        fig.patch.set_facecolor("white")
        if len(primary_panels) == 1:
            axes = [axes]
        for ax, (cat, bgr) in zip(axes, primary_panels, strict=True):
            ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ax.set_title(CATEGORY_TITLES[cat], fontsize=11)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(str(output_dir / "primary_failures.png"), dpi=200, facecolor="white")
        plt.close(fig)

    (output_dir / "failure_notes.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    metrics = {
        "experiment": "D5",
        "config_file": str(args.config.relative_to(PROJECT_DIR)) if args.config.is_relative_to(PROJECT_DIR) else str(args.config),
        "seed": int(cfg["seed"]),
        "primary_detector": primary_det,
        "input_size": input_size,
        "operating_score_thresh": op_thresh,
        "iou_thresh": iou_thresh,
        "dependencies": dependency_versions(),
        "categories": case_records,
        "total_elapsed_s": perf_counter() - t_start,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info("D5 completed in %.2fs", metrics["total_elapsed_s"])


if __name__ == "__main__":
    main()
