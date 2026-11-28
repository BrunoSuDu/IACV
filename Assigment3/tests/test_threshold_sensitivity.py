"""Unit tests for tau_g (error-rate) and tau_e (coverage) threshold selectors on synthetic data."""
from __future__ import annotations

import unittest

from experiments.threshold_sensitivity import fit_coverage_threshold, fit_error_rate_threshold
from src.eval.attribute_metrics import fit_gender_threshold


class ThresholdSelectorTests(unittest.TestCase):
    def test_error_rate_selector_finds_lowest_valid_threshold_across_non_monotonic_risk(self):
        # Cumulative (accepted, errors) descending:
        # 0.99 -> (1, 1) err=100%
        # 0.90 -> (20, 1) err=5%
        # 0.85 -> (21, 2) err=9.52%
        # 0.80 -> (40, 2) err=5%
        # 0.70 -> (41, 3) err=7.32%
        scores = (
            [(0.99, False)]
            + [(0.90, True)] * 19
            + [(0.85, False)]
            + [(0.80, True)] * 19
            + [(0.70, False)]
        )
        self.assertEqual(fit_error_rate_threshold(scores, 0.05), (0.80, 40, 2))
        self.assertEqual(fit_error_rate_threshold(scores, 0.05), fit_gender_threshold(scores))
        # At 4% target, no prefix has <= 4% error rate
        self.assertEqual(fit_error_rate_threshold(scores, 0.04), (None, 0, 0))
        # At 10% target, all 41 samples have 3/41 = 7.32% <= 10%
        self.assertEqual(fit_error_rate_threshold(scores, 0.10), (0.70, 41, 3))

    def test_error_rate_selector_exact_rational_boundaries_and_ties(self):
        # 97 correct at 0.95, 3 wrong at 0.80 -> 3/100 == 0.03 exactly
        scores = [(0.95, True)] * 97 + [(0.80, False)] * 3 + [(0.70, False)]
        self.assertEqual(fit_error_rate_threshold(scores, 0.03), (0.80, 100, 3))
        self.assertEqual(fit_error_rate_threshold(scores, 0.02), (0.95, 97, 0))
        self.assertEqual(fit_error_rate_threshold(scores, 0.04), (0.70, 101, 4))

        # Tied scores are grouped together and never split
        tied = [(0.90, True), (0.90, True), (0.90, True), (0.90, False)]  # 1/4 = 25%
        self.assertEqual(fit_error_rate_threshold(tied, 0.20), (None, 0, 0))
        self.assertEqual(fit_error_rate_threshold(tied, 0.25), (0.90, 4, 1))

    def test_error_rate_selector_handles_empty_and_invalid_targets(self):
        self.assertEqual(fit_error_rate_threshold([], 0.05), (None, 0, 0))
        with self.assertRaises(ValueError):
            fit_error_rate_threshold([(0.9, True)], -0.01)
        with self.assertRaises(ValueError):
            fit_error_rate_threshold([(0.9, True)], 1.01)

    def test_coverage_selector_picks_ceil_rank_and_includes_ties(self):
        # 5 samples: descending [0.95, 0.85, 0.70, 0.70, 0.40]
        scores = [
            (0.40, False),
            (0.95, True),
            (0.70, False),
            (0.85, True),
            (0.70, True),
        ]
        # ceil(0.6 * 5) = 3 -> 3rd score is 0.70; tie at 0.70 includes 4th sample too
        self.assertEqual(fit_coverage_threshold(scores, 0.60), (0.70, 4, 1))
        # ceil(0.8 * 5) = 4 -> 4th score is 0.70
        self.assertEqual(fit_coverage_threshold(scores, 0.80), (0.70, 4, 1))
        # ceil(1.0 * 5) = 5 -> minimum score 0.40, all 5 accepted
        self.assertEqual(fit_coverage_threshold(scores, 1.00), (0.40, 5, 2))

        # Non-integer ceil(target * n): n = 7
        distinct = [(0.9 - 0.1 * i, i % 2 == 0) for i in range(7)]
        # ceil(0.6 * 7) = ceil(4.2) = 5 -> index 4 -> 0.5, errors at i=1,3 -> 2
        tau_60, acc_60, err_60 = fit_coverage_threshold(distinct, 0.60)
        self.assertAlmostEqual(tau_60, 0.5)
        self.assertEqual((acc_60, err_60), (5, 2))
        # ceil(0.9 * 7) = ceil(6.3) = 7 -> index 6 -> 0.3, errors at i=1,3,5 -> 3
        tau_90, acc_90, err_90 = fit_coverage_threshold(distinct, 0.90)
        self.assertAlmostEqual(tau_90, 0.3)
        self.assertEqual((acc_90, err_90), (7, 3))

    def test_coverage_selector_handles_empty_and_invalid_ratios(self):
        self.assertEqual(fit_coverage_threshold([], 0.80), (None, 0, 0))
        with self.assertRaises(ValueError):
            fit_coverage_threshold([(0.8, True)], 0.0)
        with self.assertRaises(ValueError):
            fit_coverage_threshold([(0.8, True)], 1.1)


if __name__ == "__main__":
    unittest.main()
