import unittest

import numpy as np

from src.detection import _letterbox, nms


class DetectionTests(unittest.TestCase):
    def test_letterbox_uses_truncated_dimensions_and_actual_scales(self):
        image = np.full((271, 409, 3), 255, dtype=np.uint8)
        dims = [(image, (640 / 409, 424 / 271), (424, 640)),
                (image.transpose(1, 0, 2), (424 / 271, 640 / 409), (640, 424))]
        for original, expected, (height, width) in dims:
            with self.subTest(shape=original.shape):
                canvas, scales = _letterbox(original, 640)
                self.assertEqual(scales, expected)
                self.assertTrue(np.all(canvas[:height, :width] == 255))
                self.assertEqual(np.count_nonzero(canvas), height * width * 3)

    def test_nms_uses_inclusive_pixels_for_small_boxes(self):
        boxes = np.array([[0, 0, 2, 2], [1, 0, 3, 2], [10, 10, 10, 10]], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        # The first two boxes overlap by 6 of 12 inclusive pixels.
        np.testing.assert_array_equal(nms(boxes, scores, 0.4), [0, 2])
        np.testing.assert_array_equal(nms(boxes, scores, 0.5), [0, 1, 2])
