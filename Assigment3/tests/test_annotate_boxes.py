import contextlib
import csv
import io
import json
import tempfile
import tomllib
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import app
from experiments.annotate_boxes import (
    NOTE_TEXT, Box, FrameReview, load_reviews, load_scenario, sampled_frames, save_reviews, segment_at,
)
from src.app_config import load_settings
from src.gallery import Gallery
from src.monitor import Resources


class EmptyDetector:
    name = "synthetic detector"
    device = "cpu"

    def detect(self, _image):
        return []


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.project = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.directory = self.project / "data" / "identity" / "eval" / "20261125_120000"
        self.directory.mkdir(parents=True)
        self.video = self.directory / "scene3.mp4"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 15, (96, 64))
        self.assertTrue(writer.isOpened())
        try:
            for index in range(32):
                writer.write(np.full((64, 96, 3), 4 * index, dtype=np.uint8))
        finally:
            writer.release()
        self.manifest = self.directory / "scenarios_manifest.toml"
        self.manifest.write_text(
            '[[scenarios]]\nname = "Scene 3"\ntype = "conditions"\nvideo = "scene3.mp4"\n'
            'log = "logs/scene3.jsonl"\n'
            '[[scenarios.segments]]\nstart_s = 0.0\nend_s = 0.5\ncondition = "pose"\n'
            'present_identities = ["Alpha"]\nexpected_count = 1\n'
            '[[scenarios.segments]]\nstart_s = 0.5\nend_s = 3.0\ncondition = "light"\n'
            'present_identities = []\nexpected_count = 1\n',
            encoding="utf-8",
        )

    def test_sampled_indices_match_live_playback_log(self):
        config = self.project / "app.toml"
        config.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
        log = self.directory / "logs" / "scene3.jsonl"
        args = Namespace(source=str(self.video), no_gui=True, log=log, frame_step=1,
                         identity=False, age_gender=False, expression=False)
        with (
            patch("app.open_detector", return_value=EmptyDetector()),
            patch("src.app_config.Settings.detector_parts", return_value=("synthetic", 640)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(app.live(args, load_settings(config), Gallery(self.project / "gallery"), resources=Resources), 0)
        live_rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()][1:]
        self.assertEqual([row["frame_index"] for row in live_rows], list(range(32)))
        sampled = list(sampled_frames(self.video, 0.5))
        self.assertEqual([frame.index for frame in sampled], [0, 8, 15, 23, 30])
        self.assertEqual(
            [(frame.index, frame.media_time) for frame in sampled],
            [(live_rows[frame.index]["frame_index"], live_rows[frame.index]["source_time_s"]) for frame in sampled],
        )

    def test_export_only_reviewed_frames_and_restore_empty_reviewed_frames(self):
        source = load_scenario(self.manifest, "conditions", project=self.project)
        reviews = {
            0: FrameReview("pose", [Box((1, 2, 20, 30), "Alpha")], reviewed=True),
            8: FrameReview("light", [Box((1, 2, 50, 60))]),
            15: FrameReview("light", [], reviewed=True),
            23: FrameReview("light", [Box((3, 5, 40, 50))], reviewed=True),
        }
        self.assertEqual(save_reviews(source, reviews), 3)
        with source.boxes_csv.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["frame_index"] for row in rows], ["0", "23"])
        self.assertEqual([(row["identity"], row["role"], row["condition"]) for row in rows],
                         [("Alpha", "enrolled", "pose"), ("", "unenrolled", "light")])
        self.assertEqual(rows[0]["x1"], "1")
        note = json.loads(source.note_path.read_text(encoding="utf-8"))
        self.assertEqual(note["note"], NOTE_TEXT)
        self.assertEqual(note["reviewed_frame_count"], 3)
        self.assertEqual(note["scenarios"]["Scene 3"]["reviewed_frame_indices"], [0, 15, 23])
        cfg = tomllib.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(cfg["scenarios"][0]["boxes_csv"], "annotations/scene3_boxes.csv")
        self.assertEqual(segment_at(cfg["scenarios"][0], 0.5)["condition"], "light")
        restored = load_reviews(load_scenario(self.manifest, "Scene 3", project=self.project))
        self.assertEqual(set(restored), {0, 15, 23})
        self.assertTrue(restored[15].reviewed)
        self.assertFalse(restored[15].boxes)
        self.assertFalse((self.project / "results").exists())


if __name__ == "__main__":
    unittest.main()
