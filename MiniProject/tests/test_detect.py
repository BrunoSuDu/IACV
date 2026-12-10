import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.detect import COCO_VEHICLE_IDS, Detections  # noqa: E402

WEIGHTS = ROOT / "models" / "yolo26n.pt"


class DetectionsTest(unittest.TestCase):
    def test_filter_and_centers(self):
        d = Detections(np.array([[0, 0, 10, 20], [10, 10, 30, 30]], np.float32),
                       np.array([0.9, 0.2], np.float32), np.array([0, 0]))
        kept = d.filter(d.conf > 0.5)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept.centers.tolist(), [[5.0, 10.0]])
        self.assertEqual(len(Detections.empty()), 0)


@unittest.skipUnless(WEIGHTS.exists(), "models/yolo26n.pt not downloaded")
class DetectorTest(unittest.TestCase):
    def test_coco_model_keeps_vehicle_classes_only(self):
        from roundabout.detect import Detector

        det = Detector(WEIGHTS, imgsz=320)
        self.assertTrue(det.is_coco)
        self.assertEqual(det.classes, COCO_VEHICLE_IDS)
        d = det(np.zeros((360, 640, 3), np.uint8))
        self.assertEqual(d.xyxy.shape[1], 4)
        self.assertTrue(set(d.cls.tolist()) <= set(COCO_VEHICLE_IDS))
        self.assertIn("total", det.last_ms)


if __name__ == "__main__":
    unittest.main()
