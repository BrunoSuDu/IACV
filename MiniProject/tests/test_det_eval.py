import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roundabout.det_eval import DetectionScorer, average_precision, box_iou, match_image  # noqa: E402

GT = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32)


class DetEvalTest(unittest.TestCase):
    def test_iou(self):
        iou = box_iou(np.array([[0, 0, 10, 10]], np.float32), np.array([[5, 0, 15, 10]], np.float32))
        self.assertAlmostEqual(float(iou[0, 0]), 50 / 150, places=5)

    def test_perfect(self):
        sc = DetectionScorer()
        sc.add(GT.copy(), np.array([0.9, 0.8], np.float32), GT)
        s = sc.summary()
        self.assertAlmostEqual(s["AP50"], 1.0)
        self.assertAlmostEqual(s["AP50_95"], 1.0)
        self.assertEqual((s["P"], s["R"], s["count_mae"]), (1.0, 1.0, 0.0))

    def test_duplicate_is_false_positive(self):
        pred = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], np.float32)
        tp = match_image(pred, np.array([0.9, 0.8], np.float32), GT[:1])
        self.assertEqual(tp[:, 0].tolist(), [True, False])

    def test_high_conf_false_positive_lowers_ap(self):
        # FP ranked first, then both GT found: precision 1/2 at recall 0.5, 2/3 at recall 1
        tp = np.array([[False], [True], [True]])
        ap = average_precision(tp, np.array([0.9, 0.8, 0.7]), n_gt=2)
        self.assertAlmostEqual(float(ap[0]), 2 / 3, places=5)

    def test_missed_gt(self):
        sc = DetectionScorer()
        sc.add(GT[:1].copy(), np.array([0.9], np.float32), GT)
        s = sc.summary()
        self.assertAlmostEqual(s["R"], 0.5)
        self.assertAlmostEqual(s["AP50"], 51 / 101, places=5)  # recall points 0..0.5 have precision 1
        self.assertEqual(s["count_bias"], -1.0)

    def test_localisation_matters_at_high_iou(self):
        pred = np.array([[0, 0, 10, 12]], np.float32)  # IoU = 100/120 = 0.83
        tp = match_image(pred, np.array([0.9], np.float32), GT[:1])
        self.assertTrue(tp[0, 0])            # IoU 0.50
        self.assertFalse(tp[0, -1])          # IoU 0.95


if __name__ == "__main__":
    unittest.main()
