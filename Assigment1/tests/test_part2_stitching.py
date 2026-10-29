"""Known geometry and pixel values, not comparisons against the implementation."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from stitching import (StitchingFailure, compose_to_reference, plan_canvas,
                       warp_images, composite, overlap_metrics, project_points, boundary_jump)


def translation(x, y=0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], float)


class Part2GeometryTests(unittest.TestCase):
    def test_negative_translation_keeps_entire_images(self):
        plan = plan_canvas([(5, 7, 3)] * 2, [translation(-3, -2), np.eye(3)])
        self.assertEqual((plan.width, plan.height), (10, 7))
        np.testing.assert_allclose(project_points([[0, 0], [6, 4]], plan.transforms[0]), [[0, 0], [6, 4]])
        np.testing.assert_allclose(project_points([[0, 0]], plan.transforms[1]), [[3, 2]])

    def test_three_image_reference_composition(self):
        edges = {(0, 1): translation(20), (2, 1): translation(-20)}
        centre = compose_to_reference(3, edges, 1)
        left = compose_to_reference(3, edges, 0)
        np.testing.assert_allclose(centre[0], translation(20))
        np.testing.assert_allclose(centre[2], translation(-20))
        np.testing.assert_allclose(left[1], translation(-20))
        np.testing.assert_allclose(left[2], translation(-40))

    def test_disconnected_graph_is_failure(self):
        with self.assertRaisesRegex(StitchingFailure, 'disconnected'):
            compose_to_reference(3, {(0, 1): np.eye(3)}, 1)

    def test_horizon_crossing_is_failure(self):
        matrix = np.array([[1, 0, 0], [0, 1, 0], [.2, 0, -1]], float)
        with self.assertRaisesRegex(StitchingFailure, 'horizon'):
            plan_canvas([(10, 10, 3)], [matrix])

    def test_canvas_limit_checked_before_allocation(self):
        with self.assertRaisesRegex(StitchingFailure, 'resource_limit'):
            plan_canvas([(10, 10, 3)] * 2, [np.eye(3), translation(100_000)])

    def test_homography_global_scale_does_not_change_geometry(self):
        plan = plan_canvas([(5, 7, 3)], [np.eye(3) * 1e-20])
        self.assertEqual((plan.width, plan.height), (7, 5))

    def test_true_black_is_valid_and_averaged(self):
        black = np.zeros((6, 8, 3), np.uint8)
        white = np.full_like(black, 200)
        plan = plan_canvas([black.shape, white.shape], [np.eye(3), np.eye(3)])
        warped, masks = warp_images([black, white], plan)
        result, valid = composite(warped, masks)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(result, np.full_like(black, 100))
        metrics = overlap_metrics(warped, masks)
        self.assertEqual(metrics['overlap_rgb_mae'], 200)
        self.assertEqual(metrics['overlap_pixels'], 48)

    def test_three_image_average_uses_pixel_counts(self):
        mask = np.ones((4, 5), bool)
        images = [np.full((4, 5, 3), x, np.uint8) for x in (0, 100, 200)]
        result, _ = composite(images, [mask] * 3)
        np.testing.assert_array_equal(result, images[1])

    def test_nonoverlap_pixel_is_not_dimmed(self):
        first = np.full((4, 6, 3), 70, np.uint8)
        second = np.full_like(first, 190)
        plan = plan_canvas([first.shape, second.shape], [np.eye(3), translation(3)])
        warped, masks = warp_images([first, second], plan)
        result, _ = composite(warped, masks)
        np.testing.assert_array_equal(result[:, :3], 70)
        np.testing.assert_array_equal(result[:, 3:6], 130)
        np.testing.assert_array_equal(result[:, 6:], 190)

    def test_feather_preserves_constant_colour_and_invalid_pixels(self):
        image = np.full((6, 8, 3), 123, np.uint8)
        mask = np.zeros((6, 8), bool)
        mask[1:5, 2:6] = True
        result, valid = composite([image], [mask], blend='feather')
        np.testing.assert_array_equal(result[valid], 123)
        np.testing.assert_array_equal(result[~valid], 0)

    def test_singular_matrix_fails(self):
        with self.assertRaisesRegex(StitchingFailure, 'singular'):
            plan_canvas([(5, 5, 3)], [np.zeros((3, 3))])

    def test_blend_boundary_excludes_invalid_outer_canvas(self):
        mask=np.zeros((8,10),bool);mask[2:6,3:7]=True
        image=np.zeros((8,10,3),np.uint8);image[mask]=200
        metrics=boundary_jump(image,[mask])
        self.assertEqual(metrics['blend_boundary_channel_count'],0)
        self.assertTrue(np.isnan(metrics['blend_boundary_rgb_jump']))

    def test_feather_reduces_artificial_constant_colour_boundary(self):
        first=np.full((20,12,3),70,np.uint8);second=np.full_like(first,190)
        plan=plan_canvas([first.shape,second.shape],[np.eye(3),translation(6)])
        warped,masks=warp_images([first,second],plan)
        average,_=composite(warped,masks,'average');feather,_=composite(warped,masks,'feather')
        self.assertLess(boundary_jump(feather,masks)['blend_boundary_rgb_jump'],
                        boundary_jump(average,masks)['blend_boundary_rgb_jump'])


if __name__ == '__main__':
    unittest.main()
