import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app import main, parse_args
from src.calibration_capture import CAPTURE_FPS, ONE_FACE_WARNING, FixedRateResampler, _new_session_directory
from src.gallery import Gallery
from src.overlay import draw_capture_status
from src.recognition import EMBEDDING_SIZE
from src.structures import Detection, Frame


def embedding(axis: int) -> np.ndarray:
    vector = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
    vector[axis] = 1
    return vector


class ResamplingTests(unittest.TestCase):
    def test_resamples_dropped_and_irregular_frames_on_fixed_slots(self):
        start = 125.0

        def frame(offset: float, value: int) -> Frame:
            return Frame(np.full((2, 2, 3), value, dtype=np.uint8), start + offset, 0)

        pixels = []
        writer = FixedRateResampler(frame(0, 10), CAPTURE_FPS, lambda image: pixels.append(int(image[0, 0, 0])))
        for offset, value in ((0.02, 20), (0.045, 30), (2 / CAPTURE_FPS, 40), (0.51, 50), (0.92, 60), (1.2, 70)):
            writer.add(frame(offset, value))
        writer.write_before(writer.end_time)

        self.assertEqual(writer.end_time - start, 1)
        self.assertEqual(writer.frames_written, CAPTURE_FPS)
        # Each entry corresponds to its index divided by CAPTURE_FPS.
        self.assertEqual(pixels, [10, 30] + [40] * 6 + [50] * 6 + [60])

    def test_fills_remaining_slots_with_last_observation_at_end(self):
        output = []
        frame = Frame(np.zeros((2, 2, 3), dtype=np.uint8), 40.0, 0)
        writer = FixedRateResampler(frame, 3, output.append)
        writer.write_before(writer.start_time + 1 / CAPTURE_FPS)
        self.assertEqual(len(output), 1)
        writer.write_before(writer.end_time)
        self.assertEqual(len(output), 3)


class CameraCalibrationArgsTests(unittest.TestCase):
    def test_camera_options_default_and_repeat_known_names(self):
        args = parse_args([
            "calibrate", "--source", "0", "--capture-known", "PersonA", "--capture-known", "Alice",
            "--capture-unknown", "2",
        ])
        self.assertEqual(args.capture_known, ["PersonA", "Alice"])
        self.assertEqual((args.source, args.capture_unknown, args.seconds, args.countdown), (0, 2, 15, 3))

    def test_camera_and_file_modes_cannot_mix(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            parse_args([
                "calibrate", "--known", "PersonA", "known.mp4", "--unknown", "unknown.mp4",
                "--source", "0", "--capture-known", "PersonA", "--capture-unknown", "1",
            ])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Camera mode cannot be combined", stderr.getvalue())

    def test_camera_requires_positive_unknown_count_and_valid_timing(self):
        prefix = ["calibrate", "--source", "0", "--capture-known", "PersonA"]
        for options, field in (
            (["--capture-unknown", "0"], "--capture-unknown"),
            (["--capture-unknown", "1", "--seconds", "0"], "--seconds"),
            (["--capture-unknown", "1", "--countdown", "-1"], "--countdown"),
        ):
            with self.subTest(options=options):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                    parse_args(prefix + options)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(field, stderr.getvalue())


class FakeCamera:
    is_live = True

    def __init__(self, clock: list[float], ordinal: int):
        self.clock = clock
        self.ordinal = ordinal
        self.elapsed = 0.0
        self.released = False

    def __iter__(self):
        start = self.clock[0]
        for index, offset in enumerate((0, 0.08, 0.24, 0.29, 0.52, 0.68, 1.03, 1.25)):
            self.clock[0] = start + offset
            self.elapsed = offset
            image = np.full((192, 320, 3), 32, dtype=np.uint8)
            image[:, 160:] = 210 if self.ordinal == 1 else 115
            if index == 0:
                image[:] = 0
            yield Frame(image, self.clock[0], index)

    def release(self):
        self.released = True


class CameraCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = self.root / "app.toml"
        self.config.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
        self.gallery = self.root / "gallery"
        Gallery(self.gallery).enroll("PersonA", [embedding(0)] * 5, "encoder")
        self.archive = self.root / "data" / "identity"
        self.log = self.root / "capture.jsonl"
        self.common_args = ["calibrate", "--config", str(self.config), "--gallery", str(self.gallery)]
        self.enterContext(patch("src.app_config.Settings.identities", return_value=("encoder", "config")))
        self.enterContext(patch("app.IDENTITY_CAPTURE_ROOT", self.archive))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.clock = [50.0]
        self.cameras = []

        face = Detection(np.array([140, 80, 180, 140], dtype=np.float32), 0.94)
        self.detector = Mock()
        self.detector.detect.side_effect = lambda image: [face] if image[-1, -1, 0] else []
        self.encoder = Mock()
        self.encoder.embed_faces.side_effect = lambda image, faces: [
            embedding(0 if image[-1, -1, 0] > 150 else 1)
        ]

    def capture_args(self, name="PersonA"):
        return self.common_args + [
            "--source", "0", "--capture-known", name, "--capture-unknown", "1",
            "--seconds", "1", "--countdown", "0.2", "--log", str(self.log),
        ]

    def open_camera(self, source, *, width, height):
        self.assertEqual(source, "0")
        camera = FakeCamera(self.clock, len(self.cameras) + 1)
        self.cameras.append(camera)
        return camera

    def start_mocks(self, show=None):
        self.enterContext(patch("src.calibration_capture.FrameSource", side_effect=self.open_camera))
        self.enterContext(patch("src.calibration_capture.perf_counter", side_effect=lambda: self.clock[0]))
        self.enterContext(patch("src.calibration_capture.cv2.destroyAllWindows"))
        self.enterContext(patch("app.open_models", return_value=(self.detector, self.encoder)))
        self.enterContext(patch("app.show", side_effect=show, return_value=255))
        return self.enterContext(patch("builtins.input", side_effect=["yes", "yes"]))

    def read_session(self):
        [directory] = self.archive.iterdir()
        return directory, json.loads((directory / "session.json").read_text(encoding="utf-8"))

    def read_log(self, path: Path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_missing_name_fails_before_opening_camera_or_creating_outputs(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), patch("app.capture_session") as capture, patch("app.open_models") as models:
            self.assertEqual(main(self.capture_args("Missing")), 1)
        self.assertIn("'Missing' is absent from the gallery", stderr.getvalue())
        models.assert_not_called()
        capture.assert_not_called()
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.log.exists())

    def test_camera_archives_raw_video_and_replays_identical_file_calibration(self):
        mirrors = []

        def show(source, view):
            mirrors.append((int(view[-1, 0, 0]), int(view[-1, -1, 0])))
            return 255

        consent = self.start_mocks(show)
        with patch("src.calibration_capture.draw_capture_status", wraps=draw_capture_status) as preview:
            self.assertEqual(main(self.capture_args()), 0)
        self.assertEqual(consent.call_count, 2)
        self.assertIn("PersonA alone in front of the camera", consent.call_args_list[0].args[0])
        self.assertIn("unenrolled volunteer 1 alone in front of the camera", consent.call_args_list[1].args[0])
        self.assertIn((210, 32), mirrors)
        self.assertIn((115, 32), mirrors)
        self.assertTrue(any(call.kwargs["warning"] == ONE_FACE_WARNING for call in preview.call_args_list))
        self.assertTrue(all(camera.released for camera in self.cameras))

        directory, session = self.read_session()
        self.assertEqual(session["status"], "completed")
        self.assertEqual((session["camera_index"], session["resolution"], session["fps"]), (0, [320, 192], 15))
        self.assertEqual(session["countdown_seconds"], 0.2)
        self.assertEqual([clip["file"] for clip in session["clips"]], ["known_PersonA.mp4", "unknown_1.mp4"])
        self.assertEqual([clip["role"] for clip in session["clips"]], ["known", "unknown"])
        self.assertEqual([clip["name"] for clip in session["clips"]], ["PersonA", None])
        for clip, expected_right in zip(session["clips"], (210, 115), strict=True):
            self.assertTrue(clip["consent_confirmed"])
            self.assertIsNotNone(datetime.fromisoformat(clip["started_at"]).tzinfo)
            self.assertEqual((clip["frame_count"], clip["duration_s"]), (15, 1))
            path = directory / clip["file"]
            self.assertEqual(clip["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            reader = cv2.VideoCapture(str(path))
            try:
                self.assertEqual(reader.get(cv2.CAP_PROP_FPS), 15)
                count = 0
                while True:
                    ok, raw = reader.read()
                    if not ok:
                        break
                    # The archive retains the original orientation and has no preview graphics.
                    self.assertLess(np.max(np.abs(raw[:, :150].astype(int) - 32)), 8)
                    self.assertLess(np.max(np.abs(raw[:, 170:].astype(int) - expected_right)), 8)
                    count += 1
                self.assertEqual(count, clip["frame_count"])
            finally:
                reader.release()

        camera_log = self.read_log(self.log)
        self.assertEqual(camera_log[0], {
            "type": "capture_session", "session_dir": str(directory), "status": "completed", "clips": session["clips"],
        })
        self.assertEqual(
            {key: camera_log[-1][key] for key in ("sampled", "usable", "b", "c", "tau")},
            {"sampled": 4, "usable": 4, "b": 0.0, "c": 1.0, "tau": 0.5},
        )
        config_after_capture = self.config.read_bytes()
        replay_log = self.root / "replay.jsonl"
        self.assertEqual(main(self.common_args + [
            "--known", "PersonA", str(directory / "known_PersonA.mp4"),
            "--unknown", str(directory / "unknown_1.mp4"), "--log", str(replay_log),
        ]), 0)
        self.assertEqual(self.read_log(replay_log), camera_log[1:])
        self.assertEqual(self.config.read_bytes(), config_after_capture)
        self.assertEqual(len(self.cameras), 2)

    def test_cancel_discards_partial_clip_and_keeps_completed_clip(self):
        def show(source, view):
            if source.ordinal == 2 and source.elapsed >= 0.52:
                self.assertTrue(any(self.archive.glob("*/unknown_1.mp4")))
                return None
            return 255

        self.start_mocks(show)
        original_config = self.config.read_bytes()
        self.assertEqual(main(self.capture_args()), 130)
        directory, session = self.read_session()
        self.assertEqual(session["status"], "cancelled")
        self.assertEqual([item["file"] for item in session["clips"]], ["known_PersonA.mp4"])
        self.assertEqual(sorted(path.name for path in directory.iterdir()), ["known_PersonA.mp4", "session.json"])
        self.assertEqual([row["type"] for row in self.read_log(self.log)], ["capture_session"])
        self.assertEqual(self.config.read_bytes(), original_config)
        self.encoder.embed_faces.assert_not_called()
        self.assertTrue(all(camera.released for camera in self.cameras))

    def test_same_second_sessions_use_different_directories(self):
        moment = datetime(2026, 11, 19, 12).astimezone()
        first = _new_session_directory(self.archive, moment)
        previous_video = first / "known_PersonA.mp4"
        previous_video.write_bytes(b"previous archive")
        second = _new_session_directory(self.archive, moment)
        self.assertNotEqual(first, second)
        self.assertEqual(previous_video.read_bytes(), b"previous archive")
        self.assertEqual(list(second.iterdir()), [])

    def test_writer_open_failure_leaves_no_video_and_never_calibrates(self):
        self.start_mocks()
        stderr = io.StringIO()
        writer = Mock()
        writer.isOpened.return_value = False
        original_config = self.config.read_bytes()
        with contextlib.redirect_stderr(stderr), patch("src.calibration_capture.cv2.VideoWriter", return_value=writer):
            self.assertEqual(main(self.capture_args()), 1)
        self.assertIn("VideoWriter could not open", stderr.getvalue())
        directory, session = self.read_session()
        self.assertEqual(session["status"], "failed")
        self.assertEqual(session["clips"], [])
        self.assertEqual([path.name for path in directory.iterdir()], ["session.json"])
        self.assertEqual(self.config.read_bytes(), original_config)
        writer.release.assert_called_once()
        self.encoder.embed_faces.assert_not_called()
