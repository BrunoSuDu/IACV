"""Unit tests for attribute metrics, age intervals, and selective prediction thresholds."""
from __future__ import annotations

import unittest

import numpy as np

from src.eval.attribute_metrics import (
    AGE_GROUP_LABELS,
    age_interval,
    age_metrics,
    age_to_group,
    classification_metrics,
    eval_condition_bins,
    evaluate_threshold,
    fit_age_quantile,
    fit_condition_bins,
    fit_expression_threshold,
    fit_gender_threshold,
    risk_coverage_curve,
)


class AttributeMetricsTests(unittest.TestCase):
    def test_age_to_group_boundaries(self):
        expected = [(0, 0), (2, 0), (3, 1), (9, 1), (10, 2), (19, 2), (20, 3), (30, 4), (40, 5), (50, 6), (60, 7), (70, 8), (116, 8)]
        for age, grp in expected:
            self.assertEqual(age_to_group(age), grp, f"age={age}")
        self.assertEqual(len(AGE_GROUP_LABELS), 9)

    def test_age_quantile_interval_and_demographic_breakdown(self):
        y_true = np.array([5, 25, 45, 65, 85], dtype=np.float64)
        y_pred = np.array([7, 22, 49, 60, 90], dtype=np.float64)
        # Abs errors: [2, 3, 4, 5, 5] -> 80% quantile = 5.0
        q = fit_age_quantile(y_true, y_pred, 0.8)
        self.assertAlmostEqual(q, 5.0)
        self.assertEqual(age_interval(2.0, 5.0), (0, 7))
        report = age_metrics(
            y_true, y_pred, q=q,
            genders=np.array([0, 0, 1, 1, 1]),
            races=np.array([0, 1, 2, 3, 4]),
        )
        self.assertAlmostEqual(report["mae"], 3.8)
        self.assertEqual(report["interval"]["covered"], 5)
        self.assertAlmostEqual(report["interval"]["coverage"], 1.0)
        self.assertAlmostEqual(report["by_gender"]["male"]["mae"], 2.5)
        self.assertAlmostEqual(report["by_race"]["White"]["mae"], 2.0)

    def test_classification_metrics_balanced_accuracy_macro_f1_and_confusions(self):
        labels = ("neutral", "happy", "sad")
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 0, 0, 2])
        res = classification_metrics(y_true, y_pred, labels, top_k_confusions=2)
        self.assertAlmostEqual(res["accuracy"], 4 / 6)
        # Recalls: 1.0, 0.5, 0.5 -> balanced acc = 2/3
        self.assertAlmostEqual(res["balanced_accuracy"], 2 / 3)
        self.assertEqual(len(res["top_confusions"]), 2)
        self.assertEqual(res["top_confusions"][0]["predicted"], "neutral")

    def test_thresholds_and_risk_coverage(self):
        scores = [(0.95, True), (0.90, True), (0.85, False), (0.80, True), (0.70, True)]
        tau_g, acc, errs = fit_gender_threshold([(0.95, True)] * 19 + [(0.80, False), (0.50, False)])
        self.assertAlmostEqual(tau_g, 0.80)
        self.assertEqual((acc, errs), (20, 1))

        tau_e, acc_e, errs_e = fit_expression_threshold(scores, target_coverage=0.8)
        self.assertAlmostEqual(tau_e, 0.80)
        self.assertEqual((acc_e, errs_e), (4, 1))

        ev = evaluate_threshold(np.array([0.95, 0.90, 0.85, 0.80, 0.70]), np.array([True, True, False, True, True]), tau_e)
        self.assertEqual(ev["accepted"], 4)
        self.assertAlmostEqual(ev["accepted_error_rate"], 0.25)

        rc = risk_coverage_curve(np.array([0.9, 0.8, 0.7, 0.6]), np.array([True, True, False, False]), num_points=4)
        self.assertAlmostEqual(rc[-1]["coverage"], 1.0)
        self.assertAlmostEqual(rc[-1]["risk"], 0.5)

    def test_condition_bins_handle_missing(self):
        val = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
        edges = fit_condition_bins(val, num_bins=4)
        self.assertEqual(len(edges), 3)
        rows = eval_condition_bins(
            np.array([15.0, 75.0, np.nan]),
            np.array([20.0, 30.0, 40.0]),
            np.array([22.0, 34.0, 50.0]),
            edges,
        )
        self.assertEqual(rows[-1]["bin"], "missing")
        self.assertAlmostEqual(rows[-1]["mae"], 10.0)


if __name__ == "__main__":
    unittest.main()
