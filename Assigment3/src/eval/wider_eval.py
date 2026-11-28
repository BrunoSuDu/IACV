"""WIDER FACE evaluation matching InsightFace's widerface.py protocol (+1 IoU, 1000-point VOC AP)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.wider import WiderImage
from src.structures import Detection

# Nested mapping: event -> image stem -> (N, 5) float64 array of (x, y, w, h, raw_score), sorted descending.
Predictions = dict[str, dict[str, np.ndarray]]


def detections_to_xywh(detections: list[Detection]) -> np.ndarray:
    """Convert [x1, y1, x2, y2] Detections into score-descending (x, y, w, h, score) rows."""
    if not detections:
        return np.empty((0, 5), dtype=np.float64)
    rows = np.empty((len(detections), 5), dtype=np.float64)
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = (float(v) for v in det.box)
        rows[i] = (x1, y1, x2 - x1, y2 - y1, float(det.score))
    order = np.argsort(-rows[:, 4], kind="mergesort")
    return rows[order]


def copy_predictions(preds: Predictions) -> Predictions:
    """Return an independent deep copy of predictions."""
    return {
        event: {stem: np.array(arr, dtype=np.float64, copy=True) for stem, arr in items.items()}
        for event, items in preds.items()
    }


def save_predictions(path: Path, preds: Predictions) -> None:
    """Save raw predictions cleanly to a compressed .npz archive (no pickle)."""
    events: list[str] = []
    stems: list[str] = []
    counts: list[int] = []
    chunks: list[np.ndarray] = []
    for event in sorted(preds):
        for stem in sorted(preds[event]):
            arr = np.asarray(preds[event][stem], dtype=np.float64).reshape(-1, 5)
            events.append(event)
            stems.append(stem)
            counts.append(len(arr))
            if len(arr):
                chunks.append(arr)
    flat = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 5), dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(path),
        events=np.asarray(events, dtype=str),
        stems=np.asarray(stems, dtype=str),
        counts=np.asarray(counts, dtype=np.int64),
        boxes=flat,
    )


def load_predictions(path: Path) -> Predictions:
    """Load raw predictions saved by save_predictions."""
    with np.load(str(path), allow_pickle=False) as data:
        events = data["events"]
        stems = data["stems"]
        counts = data["counts"]
        flat = np.asarray(data["boxes"], dtype=np.float64)
    preds: Predictions = {}
    offset = 0
    for event, stem, count in zip(events.tolist(), stems.tolist(), counts.tolist(), strict=True):
        arr = flat[offset : offset + count].copy() if count else np.empty((0, 5), dtype=np.float64)
        offset += count
        preds.setdefault(event, {})[stem] = arr
    return preds


def normalize_scores(preds: Predictions) -> Predictions:
    """Global min-max normalization on an independent copy, matching widerface_ref.norm_score."""
    normed = copy_predictions(preds)
    max_score = -np.inf
    min_score = np.inf
    has_any = False
    for items in normed.values():
        for arr in items.values():
            if len(arr) == 0:
                continue
            has_any = True
            min_score = min(min_score, float(np.min(arr[:, 4])))
            max_score = max(max_score, float(np.max(arr[:, 4])))
    if not has_any:
        return normed
    diff = max_score - min_score
    for items in normed.values():
        for arr in items.values():
            if len(arr) == 0:
                continue
            if diff > 0:
                arr[:, 4] = (arr[:, 4] - min_score) / diff
            else:
                arr[:, 4] = 1.0
    return normed


def bbox_iou_inclusive(pred_xyxy: np.ndarray, gt_xyxy: np.ndarray) -> np.ndarray:
    """Inclusive (+1) pixel IoU matrix of shape (N_pred, N_gt), matching widerface_ref.bbox_overlap."""
    if len(pred_xyxy) == 0 or len(gt_xyxy) == 0:
        return np.empty((len(pred_xyxy), len(gt_xyxy)), dtype=np.float64)
    xx1 = np.maximum(pred_xyxy[:, None, 0], gt_xyxy[None, :, 0])
    yy1 = np.maximum(pred_xyxy[:, None, 1], gt_xyxy[None, :, 1])
    xx2 = np.minimum(pred_xyxy[:, None, 2], gt_xyxy[None, :, 2])
    yy2 = np.minimum(pred_xyxy[:, None, 3], gt_xyxy[None, :, 3])
    w = xx2 - xx1 + 1.0
    h = yy2 - yy1 + 1.0
    inter = w * h
    area_p = (pred_xyxy[:, 2] - pred_xyxy[:, 0] + 1.0) * (pred_xyxy[:, 3] - pred_xyxy[:, 1] + 1.0)
    area_g = (gt_xyxy[:, 2] - gt_xyxy[:, 0] + 1.0) * (gt_xyxy[:, 3] - gt_xyxy[:, 1] + 1.0)
    union = area_p[:, None] + area_g[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where((w > 0) & (h > 0) & (union > 0), inter / union, 0.0)
    return iou


def evaluate_image(
    pred_xywh: np.ndarray,
    gt_xywh: np.ndarray,
    valid_mask: np.ndarray,
    iou_thresh: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match sorted predictions against GT boxes using WIDER FACE ignore rules.

    Parameters
    ----------
    pred_xywh : (N, 5) float64, sorted descending by score.
    gt_xywh   : (M, 4) float64.
    valid_mask: (M,) bool where True marks positive GT in the evaluated subset and False marks ignore GT.

    Returns
    -------
    pred_recall   : (N,) float64 cumulative TP count up to each prediction.
    proposal_list : (N,) int64 where 1 = valid proposal (TP or FP), -1 = ignored proposal.
    gt_status     : (M,) int64 where 1 = matched valid GT, -1 = matched ignore GT, 0 = unmatched.
    """
    n_pred = len(pred_xywh)
    n_gt = len(gt_xywh)
    pred_recall = np.zeros(n_pred, dtype=np.float64)
    proposal_list = np.ones(n_pred, dtype=np.int64)
    gt_status = np.zeros(n_gt, dtype=np.int64)
    if n_pred == 0 or n_gt == 0:
        return pred_recall, proposal_list, gt_status

    pred_xyxy = pred_xywh[:, :4].astype(np.float64, copy=True)
    pred_xyxy[:, 2] += pred_xyxy[:, 0]
    pred_xyxy[:, 3] += pred_xyxy[:, 1]
    gt_xyxy = gt_xywh.astype(np.float64, copy=True)
    gt_xyxy[:, 2] += gt_xyxy[:, 0]
    gt_xyxy[:, 3] += gt_xyxy[:, 1]

    overlaps = bbox_iou_inclusive(pred_xyxy, gt_xyxy)
    max_indices = np.argmax(overlaps, axis=1)
    max_overlaps = overlaps[np.arange(n_pred), max_indices]

    tp_count = 0
    for h in range(n_pred):
        if max_overlaps[h] >= iou_thresh:
            idx = int(max_indices[h])
            if not valid_mask[idx]:
                gt_status[idx] = -1
                proposal_list[h] = -1
            elif gt_status[idx] == 0:
                gt_status[idx] = 1
                tp_count += 1
        pred_recall[h] = tp_count

    return pred_recall, proposal_list, gt_status


def img_pr_counts(
    scores: np.ndarray,
    proposal_list: np.ndarray,
    pred_recall: np.ndarray,
    thresh_num: int = 1000,
) -> np.ndarray:
    """Compute per-threshold (valid_pred_count, tp_count) for one image, matching widerface_ref.img_pr_info."""
    pr_info = np.zeros((thresh_num, 2), dtype=np.float64)
    if len(scores) == 0:
        return pr_info
    thresholds = 1.0 - (np.arange(thresh_num, dtype=np.float64) + 1.0) / thresh_num
    # scores is sorted descending; -scores is sorted ascending.
    # right-insertion index minus 1 gives the last index h where scores[h] >= thresh.
    r_indices = np.searchsorted(-scores, -thresholds, side="right") - 1
    valid_cum = np.cumsum(proposal_list == 1, dtype=np.float64)
    has_pred = r_indices >= 0
    idx = r_indices[has_pred]
    pr_info[has_pred, 0] = valid_cum[idx]
    pr_info[has_pred, 1] = pred_recall[idx]
    return pr_info


def voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Compute VOC-style interpolated Average Precision, matching widerface_ref.voc_ap."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


def evaluate_subset_pr(
    images: list[WiderImage],
    normed_preds: Predictions,
    valid_masks: list[np.ndarray],
    iou_thresh: float = 0.5,
    thresh_num: int = 1000,
) -> dict[str, object]:
    """Compute AP and 1000-point PR curve for a list of images using already-normalized predictions."""
    pr_counts = np.zeros((thresh_num, 2), dtype=np.float64)
    gt_count = 0
    total_preds = 0
    for img, mask in zip(images, valid_masks, strict=True):
        gt_count += int(np.sum(mask))
        pred_arr = normed_preds.get(img.event, {}).get(img.stem)
        if pred_arr is None or len(pred_arr) == 0:
            continue
        total_preds += len(pred_arr)
        pred_recall, proposal_list, _ = evaluate_image(pred_arr, img.boxes, mask, iou_thresh=iou_thresh)
        pr_counts += img_pr_counts(pred_arr[:, 4], proposal_list, pred_recall, thresh_num=thresh_num)

    valid_preds = pr_counts[:, 0]
    tps = pr_counts[:, 1]
    precision = np.where(valid_preds > 0, tps / np.maximum(valid_preds, 1.0), 0.0)
    recall = tps / gt_count if gt_count > 0 else np.zeros_like(tps)
    ap = voc_ap(recall, precision) if gt_count > 0 else 0.0
    return {
        "ap": ap,
        "gt_count": gt_count,
        "total_predictions": total_preds,
        "max_recall": float(np.max(recall)) if len(recall) else 0.0,
        "precision": precision,
        "recall": recall,
    }


def evaluate_wider(
    images: list[WiderImage],
    raw_preds: Predictions,
    iou_thresh: float = 0.5,
    thresh_num: int = 1000,
) -> dict[str, dict[str, object]]:
    """Run full WIDER FACE Easy/Medium/Hard evaluation on raw predictions (non-mutating)."""
    normed = normalize_scores(raw_preds)
    results: dict[str, dict[str, object]] = {}
    for difficulty in ("easy", "medium", "hard"):
        masks = [img.difficulty_mask(difficulty) for img in images]
        results[difficulty] = evaluate_subset_pr(
            images, normed, masks, iou_thresh=iou_thresh, thresh_num=thresh_num
        )
    return results


def evaluate_operating_point(
    images: list[WiderImage],
    raw_preds: Predictions,
    valid_masks: list[np.ndarray],
    score_thresh: float = 0.5,
    iou_thresh: float = 0.5,
) -> dict[str, object]:
    """Evaluate precision/recall/F1 at a raw score threshold, returning per-image GT match status."""
    tp = fp = fn = ignored = gt_total = 0
    gt_statuses: list[np.ndarray] = []
    for img, mask in zip(images, valid_masks, strict=True):
        gt_valid = int(np.sum(mask))
        gt_total += gt_valid
        pred_arr = raw_preds.get(img.event, {}).get(img.stem)
        if pred_arr is not None and len(pred_arr):
            filtered = pred_arr[pred_arr[:, 4] >= score_thresh]
        else:
            filtered = np.empty((0, 5), dtype=np.float64)
        pred_recall, proposal_list, gt_status = evaluate_image(filtered, img.boxes, mask, iou_thresh=iou_thresh)
        img_tp = int(pred_recall[-1]) if len(pred_recall) else 0
        img_valid_preds = int(np.sum(proposal_list == 1))
        img_ignored = int(np.sum(proposal_list == -1))
        tp += img_tp
        fp += img_valid_preds - img_tp
        fn += gt_valid - img_tp
        ignored += img_ignored
        gt_statuses.append(gt_status)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / gt_total if gt_total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ignored_predictions": ignored,
        "gt_count": gt_total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "gt_statuses": gt_statuses,
    }
