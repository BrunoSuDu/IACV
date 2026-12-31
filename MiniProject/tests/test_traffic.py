"""Tests for causal counters and blind passage-list scoring."""

import sys
import unittest
from pathlib import Path
import tempfile

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
from annotate_journeys import mark, save
from score_journeys import score, window
from roundabout.live import LiveTraffic
from roundabout.scene import load_scene


def passage(number, gate, time):
    """One vehicle seen only at its entry, usable both as a label and as a system journey."""
    return dict(
        vehicle_idx=number,
        journey_id=number,
        track_ids=str(number),
        entry_gate=gate,
        exit_gate=np.nan,
        t_entry=time,
        t_exit=np.nan,
        t_queue_join=np.nan,
        wait_known=1,
        wait_s=0.0,
    )


class PairingTests(unittest.TestCase):
    def test_simultaneous_entries_are_not_swapped(self):
        truth = pd.DataFrame([passage(1, "T", 10.00), passage(2, "R", 10.12)])
        system = pd.DataFrame([passage(1, "T", 10.11), passage(2, "R", 10.02)])
        result, _, _ = score(truth, system, ["T", "R"])
        self.assertEqual((result["matched"], result["entry_correct_mean"]), (2, 1.0))

    def test_wrong_gate_is_still_paired_and_counted(self):
        truth = pd.DataFrame([passage(1, "T", 10.0), passage(2, "R", 20.0)])
        system = pd.DataFrame([passage(1, "R", 10.1), passage(2, "R", 20.1)])
        result, _, _ = score(truth, system, ["T", "R"])
        self.assertEqual((result["matched"], result["missed"]), (2, 0))
        self.assertEqual(result["entry_correct_mean"], 0.5)


class TrafficTests(unittest.TestCase):
    def test_blind_log_and_mismatch(self):
        row = dict(vehicle_idx=1, segment=0)
        mark(row, "q", 101.0)
        mark(row, "l", 103.0)
        mark(row, "B", 110.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            save(path, [row])
            gt = pd.read_csv(path)
        pred = pd.DataFrame(
            [
                dict(
                    segment=0,
                    journey_id=33,
                    track_ids="11|15",
                    entry_gate="R",
                    exit_gate="B",
                    t_entry=103.2,
                    t_exit=110.1,
                    wait_s=1.5,
                )
            ]
        )
        result, errors, pairs = score(gt, pred, ["T", "L", "R", "B"])
        self.assertEqual(result["od_l1"], 2)
        self.assertEqual(result["single_id_matches"], 0)
        self.assertEqual(result["entry_correct_mean"], 0)
        self.assertEqual(result["exit_correct_mean"], 1)
        self.assertAlmostEqual(result["travel_abs_s_mean"], 0.1)
        self.assertAlmostEqual(result["wait_abs_s_mean"], 0.5)
        self.assertEqual(result["matched"], 1)
        self.assertEqual(errors.error.abs().sum(), 4)
        self.assertFalse(pairs.ambiguous.iloc[0])

    def test_clip_limits(self):
        pred = pd.DataFrame([dict(segment=0, entry_gate="L", exit_gate="B", t_entry=99.0, t_exit=110.0)])
        clipped = window(pred, 0, 30)
        self.assertTrue(pd.isna(clipped.entry_gate.iloc[0]))
        self.assertEqual(clipped.exit_gate.iloc[0], "B")

    def test_live_wait_and_static(self):
        scene = load_scene(ROOT / "configs/scenes/video_002.toml")
        live = LiveTraffic(scene, 10)
        for f, x in enumerate([500, 530, 560, 590] + [600] * 20 + [630, 670, 700, 720]):
            live.update(
                f,
                [
                    (1, x, 500, np.array([x - 20, 480, x + 20, 520]), 0.95),
                    (2, 1559, 636, np.array([1540, 620, 1575, 650]), 0.5),
                ],
            )
            if f == 17:
                self.assertEqual(live.queue["L"], 1)
                self.assertEqual(live.queue["R"], 0)
        self.assertEqual(live.entries["L"], 1)
        self.assertGreater(live.wait["L"], 1)
        self.assertEqual(live.queue["L"], 0)
