"""Unit tests for scene geometry and configuration loading.

    python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.scene import Ring, in_polygon, load_scene, side_of_line  # noqa: E402
from roundabout.stabilize import decompose_similarity, transform_points  # noqa: E402
from roundabout.video import find_segments  # noqa: E402


class SegmentTest(unittest.TestCase):
    def test_intro_cut_transition_outro(self):
        # 10 dark intro frames, shot A (100), 1 transition frame, shot B (100), dark outro (10)
        bright = np.array([5.0] * 10 + [100.0] * 100 + [90.0] + [120.0] * 100 + [3.0] * 10)
        diff = np.full(len(bright), 0.3)
        diff[10] = 95.0   # intro -> shot A
        diff[110] = 60.0  # shot A -> transition frame
        diff[111] = 60.0  # transition frame -> shot B
        diff[211] = 117.0  # shot B -> outro
        self.assertEqual(find_segments(bright, diff), [(10, 110), (111, 211)])

    def test_no_cuts(self):
        self.assertEqual(find_segments(np.full(50, 100.0), np.zeros(50)), [(0, 50)])


class GeometryTest(unittest.TestCase):
    def test_side_of_line(self):
        line = np.array([[0, 0], [10, 0]], dtype=np.float32)
        self.assertEqual(side_of_line(line, [[5, 3]])[0], -side_of_line(line, [[5, -3]])[0])
        self.assertEqual(side_of_line(line, [[5, 0]])[0], 0)

    def test_in_polygon(self):
        sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
        self.assertListEqual(in_polygon(sq, [[5, 5], [15, 5], [10, 5]]).tolist(), [True, False, True])

    def test_ring(self):
        r = Ring(np.array([0.0, 0.0]), 10, 20)
        self.assertListEqual(r.contains([[0, 5], [0, 15], [0, 25]]).tolist(), [False, True, False])

    def test_similarity_roundtrip(self):
        a = np.radians(3.0)
        H = np.array([[1.01 * np.cos(a), -1.01 * np.sin(a), 12], [1.01 * np.sin(a), 1.01 * np.cos(a), -7], [0, 0, 1]])
        tx, ty, rot, s = decompose_similarity(H)
        self.assertAlmostEqual(rot, 3.0, places=6)
        self.assertAlmostEqual(s, 1.01, places=6)
        p = np.array([[100.0, 200.0]])
        back = transform_points(np.linalg.inv(H), transform_points(H, p))
        np.testing.assert_allclose(back, p, atol=1e-9)


class SceneConfigTest(unittest.TestCase):
    def test_video_002_loads(self):
        scene = load_scene(ROOT / "configs" / "scenes" / "video_002.toml")
        self.assertEqual(scene.gate_names, ["T", "L", "R", "B"])
        self.assertEqual(scene.traffic, "left")
        self.assertEqual(scene.start_frame, 149)
        self.assertEqual(scene.segment_of(9759), None)  # transition frame between shots
        self.assertEqual(scene.segment_of(9760), 1)
        # every exit line has the ring centre strictly on one side
        for g in scene.gates:
            self.assertNotEqual(side_of_line(g.exit_line, [scene.ring.center])[0], 0)


if __name__ == "__main__":
    unittest.main()
