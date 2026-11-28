"""Unit tests for WIDER FACE evaluation rules and reference parity."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.wider import WiderImage
from src.eval.wider_eval import (
    bbox_iou_inclusive,
    detections_to_xywh,
    evaluate_image,
    evaluate_operating_point,
    evaluate_subset_pr,
    img_pr_counts,
    load_predictions,
    normalize_scores,
    save_predictions,
    voc_ap,
)
from src.structures import Detection
from tests.third_party import widerface_ref


def _dummy_image(stem: str, boxes: list[list[float]], valid_indices: list[int]) -> WiderImage:
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4) if boxes else np.empty((0, 4), dtype=np.float64)
    n = len(arr)
    zeros = np.zeros(n, dtype=np.int64)
    idx = np.asarray(valid_indices, dtype=np.int64)
    return WiderImage(
        event="0--Test", stem=stem, path=Path(f"{stem}.jpg"), boxes=arr,
        blur=zeros, expression=zeros, illumination=zeros, invalid=zeros, occlusion=zeros, pose=zeros,
        easy_idx=idx, medium_idx=idx, hard_idx=idx,
    )


class WiderEvalTests(unittest.TestCase):
    def test_inclusive_iou_matches_reference(self):
        gt = np.array([[10.0, 20.0, 50.0, 60.0], [100.0, 100.0, 110.0, 110.0]], dtype=np.float64)
        pred = np.array([[12.0, 20.0, 52.0, 60.0], [105.0, 105.0, 115.0, 115.0], [0.0, 0.0, 5.0, 5.0]], dtype=np.float64)
        ours = bbox_iou_inclusive(pred, gt)
        for i in range(len(pred)):
            ref = widerface_ref.bbox_overlap(gt, pred[i])
            np.testing.assert_allclose(ours[i], ref, rtol=0, atol=1e-12)

    def test_evaluate_image_handles_tp_fp_ignore_and_duplicate_hits(self):
        # GT 0 is valid, GT 1 is ignore.
        gt = np.array([[10, 10, 20, 20], [100, 100, 20, 20]], dtype=np.float64)
        valid_mask = np.array([True, False])
        # Pred 0: hits GT 0 (TP)
        # Pred 1: duplicate hit on GT 0 (FP)
        # Pred 2: hits GT 1 (ignored -> proposal_list == -1)
        # Pred 3: misses everything (FP)
        preds = np.array([
            [10, 10, 20, 20, 0.95],
            [11, 10, 20, 20, 0.85],
            [100, 100, 20, 20, 0.75],
            [200, 200, 20, 20, 0.65],
        ], dtype=np.float64)
        pred_recall, proposal_list, gt_status = evaluate_image(preds, gt, valid_mask, iou_thresh=0.5)
        np.testing.assert_array_equal(pred_recall, [1, 1, 1, 1])
        np.testing.assert_array_equal(proposal_list, [1, 1, -1, 1])
        np.testing.assert_array_equal(gt_status, [1, -1])

        # Verify bit-for-bit match against reference img_pr_info
        ours_pr = img_pr_counts(preds[:, 4], proposal_list, pred_recall, thresh_num=1000)
        ref_pr, _ = widerface_ref.img_pr_info(1000, preds, proposal_list, pred_recall)
        np.testing.assert_array_equal(ours_pr, ref_pr)

    def test_empty_predictions_yield_zero_precision_and_zero_ap_without_nan(self):
        img = _dummy_image("empty", [[10, 10, 20, 20]], [0])
        preds = {"0--Test": {"empty": np.empty((0, 5), dtype=np.float64)}}
        normed = normalize_scores(preds)
        res = evaluate_subset_pr([img], normed, [np.array([True])])
        self.assertEqual(res["ap"], 0.0)
        self.assertTrue(np.isfinite(res["precision"]).all())
        self.assertTrue(np.isfinite(res["recall"]).all())
        self.assertEqual(res["gt_count"], 1)

    def test_zero_gt_image_counts_predictions_as_false_positives(self):
        img = _dummy_image("no_gt", [], [])
        preds = {"0--Test": {"no_gt": np.array([[10, 10, 20, 20, 0.9]], dtype=np.float64)}}
        op = evaluate_operating_point([img], preds, [np.zeros(0, dtype=bool)], score_thresh=0.5)
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (0, 1, 0))

    def test_normalize_scores_does_not_mutate_raw_predictions(self):
        raw = {"0--Test": {"a": np.array([[0, 0, 10, 10, 0.8], [20, 20, 10, 10, 0.2]], dtype=np.float64)}}
        normed = normalize_scores(raw)
        np.testing.assert_allclose(raw["0--Test"]["a"][:, 4], [0.8, 0.2])
        np.testing.assert_allclose(normed["0--Test"]["a"][:, 4], [1.0, 0.0])

    def test_voc_ap_matches_reference(self):
        rec = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)
        prec = np.array([1.0, 0.5, 0.75, 0.6], dtype=np.float64)
        self.assertAlmostEqual(voc_ap(rec, prec), float(widerface_ref.voc_ap(rec, prec)), places=12)

    def test_save_load_and_detections_to_xywh_preserve_sorting_and_raw_scores(self):
        dets = [
            Detection(np.array([10, 20, 30, 50], np.float32), 0.4, None),
            Detection(np.array([1, 2, 11, 22], np.float32), 0.9, None),
        ]
        arr = detections_to_xywh(dets)
        np.testing.assert_allclose(arr[0], [1, 2, 10, 20, 0.9], atol=1e-6)
        np.testing.assert_allclose(arr[1], [10, 20, 20, 30, 0.4], atol=1e-6)

        preds = {"0--Test": {"img1": arr, "img2": np.empty((0, 5), dtype=np.float64)}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preds.npz"
            save_predictions(path, preds)
            loaded = load_predictions(path)
        np.testing.assert_array_equal(loaded["0--Test"]["img1"], arr)
        self.assertEqual(loaded["0--Test"]["img2"].shape, (0, 5))


if __name__ == "__main__":
    unittest.main()
