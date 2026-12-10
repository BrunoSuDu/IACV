"""Detection metrics: COCO-style AP over IoU 0.50:0.95 and an operating-point P/R/F1.

Matching follows COCO: predictions are taken in order of decreasing confidence and each one
claims the unmatched ground-truth box with the highest IoU, if that IoU reaches the
threshold. AP is the area under the interpolated precision-recall curve sampled at 101
recall points. Written here (rather than calling a library) so that the same code scores
RAIVD and our own annotated video frames, and per-scenario subsets of either.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_image(pred: np.ndarray, conf: np.ndarray, gt: np.ndarray,
                thresholds: np.ndarray = IOU_THRESHOLDS) -> np.ndarray:
    """Boolean (N_pred, T): prediction i is a true positive at IoU threshold t."""
    tp = np.zeros((len(pred), len(thresholds)), bool)
    if len(pred) == 0 or len(gt) == 0:
        return tp
    iou = box_iou(pred, gt)
    order = np.argsort(-conf, kind="stable")
    order = order[iou[order].max(1) >= thresholds.min()]  # the rest can never match
    for k, t in enumerate(thresholds):
        taken = np.zeros(len(gt), bool)
        for i in order:
            cand = np.where(~taken & (iou[i] >= t), iou[i], -1.0)
            j = int(cand.argmax())
            if cand[j] >= 0:
                taken[j] = True
                tp[i, k] = True
    return tp


def average_precision(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> np.ndarray:
    """AP per IoU threshold (101-point interpolation, as in COCO)."""
    if n_gt == 0:
        return np.full(tp.shape[1], np.nan)
    if len(conf) == 0:
        return np.zeros(tp.shape[1])
    order = np.argsort(-conf, kind="stable")
    tp = tp[order]
    ctp = np.cumsum(tp, 0)
    cfp = np.cumsum(~tp, 0)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1)
    rec_pts = np.linspace(0, 1, 101)
    ap = np.zeros(tp.shape[1])
    for k in range(tp.shape[1]):
        p = np.maximum.accumulate(precision[::-1, k])[::-1]  # precision envelope
        idx = np.searchsorted(recall[:, k], rec_pts, side="left")
        ap[k] = np.where(idx < len(p), p[np.minimum(idx, len(p) - 1)], 0).mean()
    return ap


@dataclass
class DetectionScorer:
    """Accumulates per-image matches; `summary()` gives the metrics."""
    op_conf: float = 0.25  # operating confidence threshold for P/R/F1 and count error
    tps: list = field(default_factory=list)
    confs: list = field(default_factory=list)
    n_gt: int = 0
    n_images: int = 0
    count_err: list = field(default_factory=list)

    def add(self, pred: np.ndarray, conf: np.ndarray, gt: np.ndarray) -> None:
        self.tps.append(match_image(pred, conf, gt))
        self.confs.append(conf)
        self.n_gt += len(gt)
        self.n_images += 1
        self.count_err.append(int((conf >= self.op_conf).sum()) - len(gt))

    def summary(self) -> dict:
        tp = np.concatenate(self.tps) if self.tps else np.zeros((0, len(IOU_THRESHOLDS)), bool)
        conf = np.concatenate(self.confs) if self.confs else np.zeros(0)
        ap = average_precision(tp, conf, self.n_gt)
        sel = conf >= self.op_conf
        n_tp = int(tp[sel, 0].sum())
        n_pred = int(sel.sum())
        p = n_tp / n_pred if n_pred else 0.0
        r = n_tp / self.n_gt if self.n_gt else 0.0
        ce = np.asarray(self.count_err)
        # best F1 over all confidence thresholds (IoU 0.5)
        f1_best, conf_best = 0.0, 1.0
        if len(conf) and self.n_gt:
            order = np.argsort(-conf, kind="stable")
            ctp = np.cumsum(tp[order, 0])
            prec, rec = ctp / np.arange(1, len(ctp) + 1), ctp / self.n_gt
            f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
            i = int(f1.argmax())
            f1_best, conf_best = float(f1[i]), float(conf[order][i])
        return {
            "images": self.n_images, "gt": self.n_gt,
            "AP50": float(ap[0]), "AP75": float(ap[5]), "AP50_95": float(np.nanmean(ap)),
            "P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
            "F1_best": f1_best, "conf_best": conf_best,
            "count_mae": float(np.abs(ce).mean()) if len(ce) else 0.0,
            "count_bias": float(ce.mean()) if len(ce) else 0.0,
        }
