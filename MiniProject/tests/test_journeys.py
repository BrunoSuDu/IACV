"""Synthetic gate events and traffic summaries."""

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.journeys import GateState, analyse
from roundabout.analytics import delays, summarise
from roundabout.scene import load_scene


def tracks(points, segment=0, tid=1, start=200):
    rows = [
        (segment, start + i, tid, x, y, True, x - 10, y - 10, x + 10, y + 10, 0.9)
        for i, (x, y) in enumerate(points)
    ]
    df = pd.DataFrame(
        rows, columns="segment frame track_id cx_ref cy_ref matched x1 y1 x2 y2 score".split()
    )
    df.attrs["fps"] = 10.0
    return df


class JourneyTests(unittest.TestCase):
    def setUp(self):
        self.scene = load_scene(ROOT / "configs/scenes/video_002.toml")
        self.start = [(600, 490), (710, 490)]
        self.finish = [(1270, 550), (1330, 550)]

    def journey(self, points):
        return analyse(self.scene, tracks(points))[0].iloc[0]

    def test_interpolation(self):
        a = self.journey(self.start + self.finish)
        self.assertEqual((a.entry_gate, a.exit_gate, a.status), ("L", "R", "complete"))
        self.assertAlmostEqual(a.t_exit, 20.25)
        self.assertAlmostEqual(a.travel_time_s, a.travel_frames / 10)
        self.assertAlmostEqual(a.travel_time_s, a.t_exit - a.t_entry)

    def test_uturn_after_laps(self):
        lap = [(950, 370), (1150, 570), (950, 760), (750, 570)]
        a = self.journey(self.start + lap * 2 + [(680, 650), (610, 650)])
        self.assertEqual((a.entry_gate, a.exit_gate), ("L", "L"))

    def test_direction_endpoints_and_predictions(self):
        state = GateState(self.scene, 10)
        for i, p in enumerate([(1330, 550), (1270, 550), (1270, 620), (1330, 620)]):
            self.assertFalse(state.update(i, *p))
        self.assertFalse(state.update(4, 1270, 550))
        self.assertFalse(state.update(5, 1350, 550, False))
        self.assertFalse(state.update(6, 1250, 550))
        self.assertEqual(state.update(7, 1350, 592)[0].gate, "R")

    def test_hysteresis(self):
        state = GateState(self.scene, 10)
        events = []
        for f, x in enumerate([1280, 1300, 1299, 1301, 1298, 1306, 1290, 1310]):
            events.extend(state.update(f, x, 540))
        self.assertEqual([e.frame for e in events], [1.0])
        self.assertEqual(self.journey([(1280, 540), (1301, 540), (1280, 540)]).status, "not_a_passage")

    def test_missing_and_cut(self):
        a = pd.concat([tracks(self.start, start=9757), tracks(self.finish, 1, start=9761)])
        df, log, _ = analyse(self.scene, a)
        self.assertEqual(df.status.tolist(), ["missing_exit", "missing_entry"])
        self.assertEqual(df.reason.tolist(), ["shot_end", "shot_start"])
        self.assertTrue(log.empty)
        self.assertTrue(df.travel_time_s.isna().all())

    def test_gap_cannot_create_entry(self):
        state = GateState(self.scene, 10)
        state.update(10, 600, 490)
        self.assertFalse(state.update(55, 710, 490, new_fragment=True))

    def test_zero_wait_and_stop(self):
        a = tracks([(x, 500) for x in range(510, 720, 10)] + self.finish)
        b = tracks(
            [(x, 500) for x in range(510, 610, 10)]
            + [(600, 500)] * 25
            + [(x, 500) for x in range(610, 720, 10)],
            tid=2,
            start=300,
        )
        c = tracks([(1559, 636)] * 200, tid=3)
        table = pd.concat([a, b, c])
        raw, _, _ = analyse(self.scene, table)
        df, pending = delays(self.scene, table, raw, 0.5)
        self.assertEqual(df.wait_s.iloc[0], 0)
        self.assertGreater(df.wait_s.iloc[1], 2.0)
        self.assertTrue(pd.isna(df.wait_s.iloc[2]))
        self.assertTrue(pending.empty)
        gates, od = summarise(self.scene, df)
        left = gates[(gates.segment == "all") & (gates.gate == "L")].iloc[0]
        self.assertEqual((left.entries, left.stopped_n), (2, 1))
        self.assertAlmostEqual(left.mean_wait_s * 2, left.stopped_mean_s)
        self.assertEqual(od[od.segment == "all"].n.sum(), 1)

    def test_censored_queue(self):
        a = tracks([(510, 500), (590, 500)] + [(600, 500)] * 18, start=9739)
        raw, _, _ = analyse(self.scene, a)
        df, pending = delays(self.scene, a, raw, 0.5)
        self.assertTrue(df.wait_s.isna().all())
        self.assertEqual(pending.gate.tolist(), ["L"])

    def test_fragment_resumes_immediately_before_line(self):
        a = tracks([(500, 500), (550, 500), (605, 500)])
        b = tracks([(686, 500), (689, 500), (715, 500)] + self.finish, tid=2, start=260)
        raw, links, _ = analyse(self.scene, pd.concat([a, b]))
        self.assertEqual(links.action.tolist(), ["stitch"])
        self.assertEqual(raw.track_ids.tolist(), ["1|2"])
        self.assertEqual(raw.status.tolist(), ["complete"])
        self.assertGreater(raw.t_entry.iloc[0], 26)

    def test_duplicate_retained_without_counting(self):
        a = tracks([(550, 490), (570, 490), (620, 490), (670, 490), (710, 490)] + self.finish)
        b = a.iloc[1:5].copy()
        b["track_id"] = 2
        b["score"] = 0.4
        raw, links, _ = analyse(self.scene, pd.concat([a, b]))
        self.assertEqual(links.action.tolist(), ["duplicate"])
        self.assertEqual(raw.entry_gate.count(), 1)
        self.assertEqual(raw.reason.iloc[1], "duplicate_of_1")

    def test_bad_segment(self):
        with self.assertRaises(ValueError):
            analyse(self.scene, tracks(self.start, segment=0, start=9761))
