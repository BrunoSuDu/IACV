import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from experiments.calibrate_v2 import fit_expression_threshold, fit_gender_threshold, load_validation
from experiments.prep_utkface import Sample, deduplicate, stratify
from src.data.face_inputs import detect_single, detection_state
from src.structures import Detection


class CalibrationTests(unittest.TestCase):
    def test_gender_threshold_considers_ties_and_all_candidate_acceptance_sets(self):
        probes = [(0.99, False)] + [(0.9, True)] * 19 + [(0.89, False)] + [(0.8, True)] * 19
        self.assertEqual(fit_gender_threshold(probes), (0.8, 40, 2))
        self.assertEqual(fit_gender_threshold([(0.9, False), (0.9, True)]), (None, 0, 0))

    def test_expression_threshold_includes_ties_at_eighty_percent(self):
        probes = [(0.98, True), (0.8, True), (0.75, True), (0.60, False), (0.60, True)]
        self.assertEqual(fit_expression_threshold(probes), (0.60, 5, 1))
        self.assertEqual(fit_expression_threshold([]), (None, 0, 0))

    def test_target_matching_counts_zero_and_multiple_and_maps_padding_back(self):
        image = np.zeros((41, 81, 3), dtype=np.uint8)
        detector = Mock()
        padded_face = Detection(np.array([66, 33, 96, 56], dtype=np.float32), 0.9,
                                np.full((5, 2), (68, 41), dtype=np.float32))
        outside_face = Detection(np.array([5, 10, 20, 28], dtype=np.float32), 0.8)
        detector.detect.side_effect = [[], [padded_face, outside_face], [padded_face]]
        self.assertEqual(detect_single(image, detector), (None, 0))
        self.assertEqual(detect_single(image, detector, padding_ratio=0.75), (None, 2))
        self.assertIs(detector.detect.call_args_list[0].args[0], image)
        face, count = detect_single(image, detector, padding_ratio=0.75)
        self.assertEqual(count, 1)
        self.assertEqual(detector.detect.call_args.args[0].shape, (103, 203, 3))
        np.testing.assert_array_equal(face.box, [5, 2, 35, 25])
        np.testing.assert_array_equal(face.landmarks, np.full((5, 2), (7, 10)))

    def test_padded_single_face_is_rejected_if_center_is_outside_original(self):
        image = np.full((40, 80, 3), 255, dtype=np.uint8)
        detector = Mock()
        boundary_face = Detection(np.array([110, 24, 130, 44], dtype=np.float32), 0.9)
        detector.detect.return_value = [boundary_face]

        face, count = detect_single(image, detector, padding_ratio=0.5)

        self.assertIsNone(face)
        self.assertEqual(count, 1)
        self.assertEqual(detection_state(face, count), "center_outside")
        canvas = detector.detect.call_args.args[0]
        self.assertFalse(np.any(canvas[:20]))
        np.testing.assert_array_equal(canvas[20:60, 40:120], image)

    def test_expression_manifest_selects_package_val_and_ignores_test_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "affectnet.csv"
            columns = "path,sha1,split,label,source_split\n"
            test_row = "test/1/file.jpg,abc,test,neutral,package_test\n"
            manifest.write_text(columns + test_row + "val/2/file.jpg,abc,validation,happy,package_val\n", encoding="utf-8")
            self.assertEqual([row["path"] for row in load_validation(manifest, expression=True)], ["val/2/file.jpg"])
            manifest.write_text(columns + "test/1/file.jpg,abc,validation,happy,package_val\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "package val folder"):
                load_validation(manifest, expression=True)

    def test_utkface_removes_conflicting_duplicate_groups_before_stratifying(self):
        samples = [
            Sample("original", 31, 0, 0, 4, "sha", 0),
            Sample("relabeled", 32, 0, 0, 4, "sha", 0),
            Sample("near", 31, 0, 0, 4, "different", 1),
            Sample("distinct", 34, 0, 0, 4, "third", 0xFFFF),
        ]
        kept, excluded, conflicting = deduplicate(samples)
        self.assertEqual([sample.path for sample in kept], ["distinct"])
        self.assertEqual(conflicting, 1)
        self.assertEqual({row["path"]: row["reason"] for row in excluded}, {
            "original": "conflicting_duplicate_group", "relabeled": "exact_duplicate", "near": "perceptual_duplicate",
        })
        cohort = [Sample(str(i), 31, 0, 0, 4, str(i), None) for i in range(20)]
        assignments = stratify(cohort)
        self.assertEqual(list(assignments.values()).count("train"), 14)
        self.assertEqual(list(assignments.values()).count("validation"), 3)
        self.assertEqual(list(assignments.values()).count("test"), 3)
        self.assertEqual(assignments, stratify(cohort))
