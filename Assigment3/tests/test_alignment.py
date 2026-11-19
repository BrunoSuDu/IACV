import unittest
from math import cos, radians, sin

import numpy as np

from src.alignment import ARCFACE_TEMPLATE, similarity_matrix


class AlignmentTests(unittest.TestCase):
    def test_five_landmarks_recover_rotation_scale_and_translation(self):
        angle = radians(27)
        scale = 1.35
        linear = scale * np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
        translation = np.array([14.2, -21.7])
        expected = np.column_stack((linear, translation))

        for size, margin in ((112, 0.0), (224, 0.25)):
            with self.subTest(size=size, margin=margin):
                center = size / 2
                template = ARCFACE_TEMPLATE.astype(np.float64) * (size / 112)
                target = center + (template - center) * (1 - margin)
                landmarks = np.linalg.solve(linear, (target - translation).T).T

                actual = similarity_matrix(landmarks, size, margin)

                self.assertLess(float(np.max(np.abs(actual - expected))), 1e-4)
