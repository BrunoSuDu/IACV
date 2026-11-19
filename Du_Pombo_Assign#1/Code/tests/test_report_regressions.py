"""Saved-table statistics only: no dataset decoding, extraction or inference."""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from experiments.build_report import (PAIRED_METRICS, aggregate, curve_data,
                                      homography_table, learned_comparison, paired_bf)
from experiments.uncertainty import cluster_summary


class ClusterMissingValueTests(unittest.TestCase):
    def summary(self, values, clusters, replicates=200):
        frame = pd.DataFrame({'method': ['m'] * len(values), 'cluster': clusters, 'metric': values})
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            return cluster_summary(frame, ['method'], ['metric'], 'cluster', replicates=replicates).iloc[0]

    def test_all_nan_preserves_missing_statistics_and_zero_counts(self):
        row = self.summary([np.nan] * 4, ['a', 'a', 'b', 'c'])
        for name in ('mean', 'median', 'std', 'ci95_low', 'ci95_high',
                     'leave_one_cluster_out_min', 'leave_one_cluster_out_max'):
            self.assertTrue(np.isnan(row[name]), name)
        for name in ('valid_count', 'valid_cluster_count', 'bootstrap_valid_replicates'):
            self.assertEqual(row[name], 0, name)
        self.assertEqual(row.row_count, 4)
        self.assertEqual(row.cluster_count, 3)

    def test_single_observation_keeps_sample_std_and_ci_undefined(self):
        row = self.summary([2., np.nan, np.nan], ['a', 'a', 'b'])
        self.assertEqual(row['mean'], 2.)
        self.assertEqual(row['median'], 2.)
        self.assertEqual(row.valid_count, 1)
        self.assertEqual(row.valid_cluster_count, 1)
        self.assertTrue(np.isnan(row['std']))
        self.assertTrue(np.isnan(row.ci95_low))
        self.assertTrue(np.isnan(row.ci95_high))

    def test_single_valid_cluster_with_multiple_observations_has_no_ci(self):
        row = self.summary([1., 3., np.nan], ['a', 'a', 'b'])
        self.assertEqual(row['mean'], 2.)
        self.assertAlmostEqual(row['std'], np.sqrt(2.))
        self.assertEqual(row.valid_count, 2)
        self.assertTrue(np.isnan(row.ci95_low))

    def test_partial_nan_keeps_row_weighting_and_original_cluster_resampling(self):
        # Clusters have unequal valid counts: mean must be 5, not mean([3, 11])=7.
        values, clusters = [1., 3., 5., np.nan, 11., np.nan], ['a', 'a', 'a', 'b', 'b', 'c']
        row = self.summary(values, clusters, replicates=500)
        weights = np.random.default_rng(0).multinomial(3, [1/3] * 3, size=500)
        denominator = weights @ np.array([3., 1., 0.])
        samples = (weights[denominator > 0] @ np.array([9., 11., 0.])) / denominator[denominator > 0]
        expected = np.quantile(samples, [.025, .975])
        np.testing.assert_array_equal([row.ci95_low, row.ci95_high], expected)
        self.assertEqual(row['mean'], 5.)
        self.assertEqual(row['median'], 4.)
        self.assertEqual(row.valid_count, 4)
        self.assertEqual(row.valid_cluster_count, 2)
        self.assertEqual(row.bootstrap_valid_replicates, len(samples))
        self.assertEqual(row.leave_one_cluster_out_min, 3.)
        self.assertEqual(row.leave_one_cluster_out_max, 11.)

    def test_normal_values_preserve_pandas_statistics_and_determinism(self):
        values, clusters = [1., 2., 4., 9.], ['a', 'a', 'b', 'c']
        a, b = self.summary(values, clusters), self.summary(values, clusters)
        for name in ('mean', 'median', 'std'):
            self.assertEqual(a[name], getattr(pd.Series(values), name)())
        pd.testing.assert_series_equal(a, b)

    def test_infinity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Infinite measurement'):
            self.summary([1., np.inf], ['a', 'b'])


class ReportTableTests(unittest.TestCase):
    def matcher_frame(self, all_failed=False):
        methods = [('sift', 'bf_ratio'), ('sift_lightglue', 'lightglue'),
                   ('superpoint', 'bf_ratio'), ('superpoint', 'bf_crosscheck'),
                   ('superpoint_lightglue', 'lightglue'), ('superpoint_superglue', 'superglue'),
                   ('sift_compatible_bf', 'bf_ratio'), ('sift_compatible_bf', 'bf_crosscheck')]
        rows = []
        # Two different transformations intentionally share parameter 0.1.
        for kind in ('translation_x', 'translation_y'):
            for index, (method, strategy) in enumerate(methods):
                row = {metric: float(index) for metric in PAIRED_METRICS}
                row.update(dataset='synthetic', sequence='i_fixture', pair=kind + '_0.1',
                           category=kind, source_image='fixture/1.ppm',
                           transformation_type=kind, transformation_strength=.1,
                           method=method, matching_strategy=strategy,
                           feature_sha256_image1='a', feature_sha256_image2='b',
                           extraction_id_image1='one', extraction_id_image2=kind,
                           homography_success=not all_failed,
                           homography_error_px=np.nan if all_failed else float(index))
                rows.append(row)
        return pd.DataFrame(rows)

    def test_aggregate_keeps_transformation_type_and_strategy_separate(self):
        frame = self.matcher_frame()
        table = aggregate(frame, ['method', 'matching_strategy', 'transformation_type',
                                  'transformation_strength'], ['precision'])
        self.assertEqual(len(table), len(frame))
        self.assertTrue(table.precision_count.eq(1).all())

    def test_aggregate_all_missing_keeps_zero_valid_count_without_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            table = aggregate(self.matcher_frame(True), ['category'], ['homography_error_px'])
        self.assertTrue(table.homography_error_px_count.eq(0).all())
        self.assertTrue(table.homography_error_px_mean.isna().all())

    def test_homography_failures_stay_in_accuracy_denominator(self):
        frame = pd.DataFrame({'method': ['m'] * 3, 'homography_error_px': [2., 6., np.nan],
                              'homography_success': [True, True, False], 'ransac_inliers': [4, 5, 0],
                              'ransac_reprojection_error_px': [1., 2., np.nan]})
        row = homography_table(frame, ['method']).iloc[0]
        self.assertEqual(row.pair_count, 3)
        self.assertEqual(row.failure_count, 1)
        self.assertEqual(row.valid_count, 2)
        self.assertEqual(row.mean_error_px, 4.)
        self.assertEqual(row.accuracy_3px, 1/3)
        self.assertEqual(row.accuracy_5px, 1/3)

    def test_all_failed_homography_and_learned_pairs_have_no_runtime_warning(self):
        frame = self.matcher_frame(True)
        frame['ransac_reprojection_error_px'] = np.nan
        primary = frame[frame.method != 'sift_compatible_bf']
        control = frame[frame.method == 'sift_compatible_bf']
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            ht = homography_table(frame, ['category'])
            learned = learned_comparison(primary, control)
        self.assertTrue(ht.valid_count.eq(0).all())
        self.assertTrue(ht.mean_error_px.isna().all())
        self.assertTrue(ht.accuracy_3px.eq(0).all())
        self.assertTrue(learned.homography_error_px_paired_valid_count.eq(0).all())
        self.assertTrue(learned.homography_error_px_delta_median.isna().all())

    def test_learned_comparisons_keep_types_and_all_matcher_pairings(self):
        frame = self.matcher_frame()
        table, pairs = learned_comparison(frame[frame.method != 'sift_compatible_bf'],
                                           frame[frame.method == 'sift_compatible_bf'], return_pairs=True)
        self.assertEqual(len(table), 22)  # 11 comparisons x 2 transformation types.
        self.assertEqual(len(pairs), 22)
        self.assertTrue(table.pair_count.eq(1).all())
        self.assertEqual(set(table.category), {'translation_x', 'translation_y'})
        self.assertTrue(table.shared_extraction_measurement.all())

    def test_marginal_and_paired_means_expose_different_missing_value_denominators(self):
        first = self.matcher_frame()
        first['precision'] /= 10
        second = first.copy()
        second['sequence'] = 'v_fixture'
        second['pair'] += '_copy'
        selected = second.category.eq('translation_x') & second.method.eq('superpoint')
        second.loc[selected & second.matching_strategy.eq('bf_ratio'), 'precision'] = np.nan
        second.loc[selected & second.matching_strategy.eq('bf_crosscheck'), 'precision'] = 1.
        frame = pd.concat([first, second], ignore_index=True)
        table = learned_comparison(frame[frame.method != 'sift_compatible_bf'],
                                   frame[frame.method == 'sift_compatible_bf'])
        row = table[(table['first'] == 'superpoint') & (table.second == 'superpoint')
                    & table.category.eq('translation_x')].iloc[0]
        self.assertEqual(row.precision_first_valid_count, 1)
        self.assertEqual(row.precision_second_valid_count, 2)
        self.assertEqual(row.precision_paired_valid_count, 1)
        self.assertEqual(row.precision_first_mean, .2)
        self.assertEqual(row.precision_second_mean, .65)
        self.assertEqual(row.precision_first_paired_mean, .2)
        self.assertEqual(row.precision_second_paired_mean, .3)
        self.assertAlmostEqual(row.precision_delta_mean, .1)

    def test_bf_delta_direction_missing_pairs_and_extraction_mismatch(self):
        frame = self.matcher_frame()
        frame = frame[frame.method.isin(['superpoint', 'sift_compatible_bf'])].copy()
        table = paired_bf(frame)
        self.assertTrue(table.precision_delta_crosscheck_minus_ratio.eq(1.).all())
        with self.assertRaisesRegex(ValueError, 'pairs are missing'):
            paired_bf(frame.iloc[:-1])
        frame.loc[frame.index[-1], 'extraction_id_image2'] = 'separate measurement'
        with self.assertRaisesRegex(ValueError, 'same extraction measurements'):
            paired_bf(frame)

    def test_identity_references_are_not_extra_raw_observations(self):
        frame = pd.DataFrame({'transformation_type': ['identity', 'translation_x', 'translation_y', 'gamma'],
                              'transformation_strength': [0., .1, .1, .8], 'source_image': ['a'] * 4})
        original = frame.copy(deep=True)
        curves = curve_data(frame)
        pd.testing.assert_frame_equal(frame, original)
        for kind in ('translation_x', 'translation_y', 'gamma'):
            selected = curves[curves.curve == kind]
            self.assertEqual(len(selected), 2)
            baseline = selected[selected.baseline_reference]
            self.assertEqual(baseline.curve_parameter.iloc[0], 1. if kind == 'gamma' else 0.)


if __name__ == '__main__':
    unittest.main()
