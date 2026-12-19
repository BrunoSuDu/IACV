"""OBB adapter tests without downloading a checkpoint."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roundabout.detect import Detector, dota_vehicle_ids


class Array:
    def __init__(self, value):
        self.value = np.array(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class Box:
    xyxyxyxy = Array([[[2, -1], [6, 3], [2, 7], [-2, 3]]])
    cls = Array([9])
    conf = Array([0.8])

    def __len__(self):
        return 1


class OBBTests(unittest.TestCase):
    def test_envelope(self):
        result = SimpleNamespace(obb=Box(), boxes=None, orig_shape=(20, 20))
        d = Detector._to_detections(result)
        np.testing.assert_array_equal(d.xyxy, [[0, 0, 6, 7]])
        np.testing.assert_array_equal(d.corners, result.obb.xyxyxyxy.value)
        self.assertEqual(d.filter(d.conf > 0.95).corners.shape, (0, 4, 2))

    def test_classes(self):
        self.assertEqual(dota_vehicle_ids({0: "ship", 9: "large vehicle", 10: "small-vehicle"}), (9, 10))
        with self.assertRaises(ValueError):
            dota_vehicle_ids({0: "ship"})
