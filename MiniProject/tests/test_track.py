"""Unit tests for multi-object tracking (ByteTrack, SORT baseline, Kalman filter, I/O).

    python -m unittest tests/test_track.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.track import (  # noqa: E402
    TRACK_COLUMNS,
    ByteTracker,
    KalmanBoxFilter,
    TrackerConfig,
    filter_detections_roi,
    load_tracks,
    save_tracks,
    xywh_to_xyxy,
    xyxy_to_xywh,
)


def _box(cx: float, cy: float, w: float = 60.0, h: float = 36.0) -> np.ndarray:
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


class KalmanAndCoordTest(unittest.TestCase):
    def test_xyxy_xywh_roundtrip(self):
        boxes = np.array([[10, 20, 70, 56], [100, 200, 140, 260]], dtype=np.float64)
        np.testing.assert_allclose(xywh_to_xyxy(xyxy_to_xywh(boxes)), boxes, atol=1e-9)

    def test_kalman_tracks_constant_velocity(self):
        kf = KalmanBoxFilter()
        mean, cov = kf.initiate(np.array([100.0, 200.0, 60.0, 36.0]))
        vx, vy = 5.0, -2.0
        for step in range(1, 25):
            mean, cov = kf.predict(mean, cov)
            z = np.array([100.0 + vx * step, 200.0 + vy * step, 60.0, 36.0])
            mean, cov = kf.update(mean, cov, z)
        self.assertAlmostEqual(mean[4], vx, delta=0.5)
        self.assertAlmostEqual(mean[5], vy, delta=0.5)
        # Covariance stays symmetric positive semi-definite
        np.testing.assert_allclose(cov, cov.T, atol=1e-9)
        eigvals = np.linalg.eigvalsh(cov)
        self.assertGreater(eigvals.min(), 0.0)


class ByteTrackerSyntheticTest(unittest.TestCase):
    def test_constant_velocity_single_target(self):
        tracker = ByteTracker(TrackerConfig.bytetrack(fps=30.0, track_buffer_s=1.0))
        seen_ids: set[int] = set()
        for f in range(30):
            det = _box(100.0 + 4.0 * f, 200.0 + 1.5 * f)[None, :]
            out = tracker.update(f, det, np.array([0.9], np.float32))
            if f == 0:
                self.assertEqual(len(out), 0)  # unconfirmed on first sighting
            else:
                self.assertEqual(len(out), 1)
                self.assertTrue(out[0].matched)
                seen_ids.add(out[0].track_id)
                cx = 0.5 * (out[0].xyxy[0] + out[0].xyxy[2])
                cy = 0.5 * (out[0].xyxy[1] + out[0].xyxy[3])
                self.assertAlmostEqual(cx, 100.0 + 4.0 * f, delta=4.0)
                self.assertAlmostEqual(cy, 200.0 + 1.5 * f, delta=4.0)
        self.assertEqual(seen_ids, {1})

    def test_reacquire_same_id_after_k_missed_frames(self):
        tracker = ByteTracker(TrackerConfig.bytetrack(fps=30.0, track_buffer_s=1.0))
        vx = 4.0
        gap = range(15, 22)  # 7 consecutive missed frames
        id_before = None
        coast_count = 0
        id_after = None

        for f in range(35):
            if f in gap:
                dets = np.zeros((0, 4), np.float32)
                confs = np.zeros(0, np.float32)
            else:
                dets = _box(100.0 + vx * f, 300.0)[None, :]
                confs = np.array([0.88], np.float32)
            out = tracker.update(f, dets, confs)
            if f == 14:
                self.assertEqual(len(out), 1)
                id_before = out[0].track_id
            elif f in gap:
                self.assertEqual(len(out), 1)
                self.assertFalse(out[0].matched)
                self.assertEqual(out[0].track_id, id_before)
                coast_count += 1
            elif f >= 22:
                self.assertEqual(len(out), 1)
                self.assertTrue(out[0].matched)
                id_after = out[0].track_id
                self.assertEqual(id_after, id_before)

        self.assertEqual(coast_count, len(gap))
        self.assertEqual(id_before, 1)
        self.assertEqual(id_after, 1)

    def test_low_score_detection_rescues_bytetrack_but_not_sort(self):
        bt = ByteTracker(TrackerConfig.bytetrack(high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6))
        st = ByteTracker(TrackerConfig.sort(high_thresh=0.5, min_hits=2))

        bt_matched_low = 0
        st_matched_low = 0
        for f in range(20):
            det = _box(100.0 + 3.0 * f, 250.0)[None, :]
            score = 0.22 if 10 <= f <= 14 else 0.90
            out_bt = bt.update(f, det, np.array([score], np.float32))
            out_st = st.update(f, det, np.array([score], np.float32))
            if 10 <= f <= 14:
                self.assertEqual(len(out_bt), 1)
                self.assertEqual(out_bt[0].track_id, 1)
                if out_bt[0].matched:
                    bt_matched_low += 1
                self.assertEqual(len(out_st), 1)
                if out_st[0].matched:
                    st_matched_low += 1

        self.assertEqual(bt_matched_low, 5)  # ByteTrack matches all 5 low-score frames
        self.assertEqual(st_matched_low, 0)  # SORT ignores < high_thresh and coasts instead

    def test_rescue_lost_reattaches_low_score_after_empty_frame(self):
        # A queued car: confident, one frame with no box at all, then 2 s of low-score boxes.
        # The paper's stage 2 (active tracks only) loses the ID; rescue_lost keeps it.
        box = _box(400.0, 300.0)[None, :]
        none = np.zeros((0, 4), np.float32)
        for rescue, expected_ids in ((False, {1, 2}), (True, {1})):
            tr = ByteTracker(TrackerConfig.bytetrack(fps=30.0, track_buffer_s=1.0, rescue_lost=rescue))
            ids = set()
            for f in range(100):
                if f == 10:
                    out = tr.update(f, none, np.zeros(0, np.float32))
                else:
                    out = tr.update(f, box, np.array([0.2 if 10 < f < 70 else 0.9], np.float32))
                ids |= {t.track_id for t in out}
            self.assertEqual(ids, expected_ids)

    def test_rescue_lost_never_births_or_jumps_to_distant_low_score_box(self):
        tr = ByteTracker(TrackerConfig.bytetrack(fps=30.0, track_buffer_s=1.0, rescue_lost=True))
        near, far = _box(400.0, 300.0)[None, :], _box(500.0, 300.0)[None, :]
        for f in range(10):
            tr.update(f, near, np.array([0.9], np.float32))
        for f in range(10, 60):  # only a low-score box elsewhere: the track must expire
            out = tr.update(f, far, np.array([0.3], np.float32))
            self.assertFalse(any(t.matched for t in out))
        self.assertEqual(out, [])

    def test_two_vehicles_passing_close_no_id_swap(self):
        # Two vehicles travelling in opposite directions on parallel lanes (centre gap 25 px,
        # so boxes briefly overlap vertically near f=25), plus a second test with diagonal crossing.
        tracker = ByteTracker(TrackerConfig.bytetrack(fps=30.0, track_buffer_s=1.0))
        init_ids: dict[str, int] = {}

        for f in range(60):
            box_a = _box(100.0 + 6.0 * f, 300.0, w=60.0, h=32.0)  # moving right
            box_b = _box(400.0 - 6.0 * f, 324.0, w=60.0, h=32.0)  # moving left (passes A at f=25)
            dets = np.stack([box_a, box_b], axis=0)
            confs = np.array([0.9, 0.88], np.float32)
            out = tracker.update(f, dets, confs)
            if f == 5:
                self.assertEqual(len(out), 2)
                for tr in out:
                    cx = 0.5 * (tr.xyxy[0] + tr.xyxy[2])
                    if abs(cx - (100.0 + 6.0 * f)) < 15.0:
                        init_ids["A"] = tr.track_id
                    else:
                        init_ids["B"] = tr.track_id
                self.assertEqual(len(set(init_ids.values())), 2)
            elif f == 55:
                self.assertEqual(len(out), 2)
                by_id = {tr.track_id: tr for tr in out}
                cx_a = 0.5 * (by_id[init_ids["A"]].xyxy[0] + by_id[init_ids["A"]].xyxy[2])
                cx_b = 0.5 * (by_id[init_ids["B"]].xyxy[0] + by_id[init_ids["B"]].xyxy[2])
                self.assertAlmostEqual(cx_a, 100.0 + 6.0 * f, delta=10.0)
                self.assertAlmostEqual(cx_b, 400.0 - 6.0 * f, delta=10.0)

    def test_birth_noise_rejection_and_expiry(self):
        # 10 fps with 0.5 s buffer => max_age = 5 frames
        tracker = ByteTracker(
            TrackerConfig.bytetrack(fps=10.0, track_buffer_s=0.5, new_track_thresh=0.6, min_hits=2)
        )
        # Single-frame spike should never be confirmed or consume an ID
        out0 = tracker.update(0, _box(500, 500)[None, :], np.array([0.95], np.float32))
        self.assertEqual(len(out0), 0)
        out1 = tracker.update(1, np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
        self.assertEqual(len(out1), 0)

        # Low-confidence box below new_track_thresh should not birth a track even on repeated frames
        for f in range(2, 6):
            out = tracker.update(f, _box(200, 200)[None, :], np.array([0.55], np.float32))
            self.assertEqual(len(out), 0)

        # Real vehicle appears for 4 frames, then vanishes: should coast for 5 frames then expire
        for f in range(6, 10):
            out = tracker.update(f, _box(300, 300)[None, :], np.array([0.85], np.float32))
            if f == 6:
                self.assertEqual(len(out), 0)
            else:
                self.assertEqual(len(out), 1)
                self.assertEqual(out[0].track_id, 1)  # ID 1, confirming noise didn't waste IDs

        # 5 frames of coasting (time_since_update = 1..5), then dropped on frame 6 (f = 15)
        for missed, f in enumerate(range(10, 16), start=1):
            out = tracker.update(f, np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
            if missed <= 5:
                self.assertEqual(len(out), 1)
                self.assertFalse(out[0].matched)
                self.assertEqual(out[0].time_since_update, missed)
            else:
                self.assertEqual(len(out), 0)

    def test_out_of_frame_coasting_pruned_causally(self):
        tracker = ByteTracker(
            TrackerConfig.bytetrack(fps=30.0, track_buffer_s=1.0, frame_size=(200, 200))
        )
        # Car driving rightward towards x=200 at +10 px/frame
        for f in range(10):
            det = _box(100.0 + 10.0 * f, 100.0, w=40.0, h=30.0)[None, :]
            tracker.update(f, det, np.array([0.9], np.float32))
        # At f=9, cx=190, vx~+10. When detection stops, centre leaves [0, 200) within 1-2 frames
        remaining_coast = 0
        for f in range(10, 20):
            out = tracker.update(f, np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
            remaining_coast += len(out)
        self.assertLessEqual(remaining_coast, 2)

    def test_reset_preserves_monotonic_global_ids(self):
        tracker = ByteTracker(TrackerConfig.bytetrack(min_hits=2))
        for f in range(4):
            out = tracker.update(f, _box(100 + 2 * f, 100)[None, :], np.array([0.9], np.float32))
        self.assertEqual(out[0].track_id, 1)

        tracker.reset()
        # No active tracks carry over across the cut
        self.assertEqual(tracker.update(100, np.zeros((0, 4), np.float32), np.zeros(0, np.float32)), [])

        for f in range(101, 104):
            out2 = tracker.update(f, _box(100 + 2 * (f - 100), 100)[None, :], np.array([0.9], np.float32))
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2[0].track_id, 2)

    def test_degenerate_boxes_and_fuse_score(self):
        tracker = ByteTracker(TrackerConfig.bytetrack(fuse_score=True, min_hits=2))
        bad = np.array([[50, 50, 50, 80], [20, 40, 10, 80]], dtype=np.float32)  # zero/negative width
        self.assertEqual(tracker.update(0, bad, np.array([0.9, 0.9], np.float32)), [])
        for f in range(1, 6):
            out = tracker.update(f, _box(200 + 3 * f, 200)[None, :], np.array([0.92], np.float32))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].track_id, 1)

    def test_sort_min_hits_requires_three_frames(self):
        tracker = ByteTracker(TrackerConfig.sort(high_thresh=0.5, min_hits=3))
        for f in range(4):
            out = tracker.update(f, _box(100 + 3 * f, 150)[None, :], np.array([0.85], np.float32))
            if f < 2:
                self.assertEqual(len(out), 0)
            else:
                self.assertEqual(len(out), 1)
                self.assertEqual(out[0].track_id, 1)


class RoiAndIoTest(unittest.TestCase):
    def test_filter_detections_roi_with_margin(self):
        roi = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
        H = np.eye(3, dtype=np.float64)
        # Centres at (50, 50) inside, (105, 50) 5px outside, (130, 50) 30px outside
        boxes = np.stack([_box(50, 50, 10, 10), _box(105, 50, 10, 10), _box(130, 50, 10, 10)])
        confs = np.array([0.9, 0.8, 0.7], np.float32)

        b0, _, keep0 = filter_detections_roi(boxes, confs, H, roi, margin_px=0.0)
        self.assertEqual(keep0.tolist(), [True, False, False])
        self.assertEqual(len(b0), 1)

        b10, _, keep10 = filter_detections_roi(boxes, confs, H, roi, margin_px=10.0)
        self.assertEqual(keep10.tolist(), [True, True, False])
        self.assertEqual(len(b10), 2)

    def test_save_and_load_tracks_roundtrip(self):
        df = pd.DataFrame(
            {
                "segment": np.array([0, 0], np.int32),
                "frame": np.array([150, 151], np.int32),
                "t_s": np.array([5.0, 5.033], np.float64),
                "track_id": np.array([1, 1], np.int32),
                "x1": np.array([10.0, 14.0], np.float32),
                "y1": np.array([20.0, 20.0], np.float32),
                "x2": np.array([70.0, 74.0], np.float32),
                "y2": np.array([56.0, 56.0], np.float32),
                "cx_ref": np.array([40.0, 44.0], np.float32),
                "cy_ref": np.array([38.0, 38.0], np.float32),
                "score": np.array([0.9, 0.9], np.float32),
                "matched": np.array([True, False], bool),
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tracks.npz"
            save_tracks(
                p,
                df,
                frames=np.array([150, 151], np.int32),
                tracker_ms=np.array([0.12, 0.15], np.float32),
                fps=29.97,
                meta={"tracker": "bytetrack"},
            )
            loaded, meta = load_tracks(p, return_meta=True)
            self.assertEqual(tuple(loaded.columns), TRACK_COLUMNS)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded["matched"].tolist(), [True, False])
            self.assertEqual(meta["tracker"], "bytetrack")
            self.assertAlmostEqual(meta["fps"], 29.97, places=4)


if __name__ == "__main__":
    unittest.main()
