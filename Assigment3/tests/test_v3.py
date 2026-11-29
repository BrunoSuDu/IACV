import io
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event, current_thread
from unittest.mock import Mock, patch

import numpy as np

import app
from experiments.replay_consistency import compare, read_frames
from src.alignment import ARCFACE_TEMPLATE
from src.app_config import load_settings
from src.gallery import Gallery
from src.gui_controller import AppActions, GuiController
from src.monitor import NvmlReader, Resources, WindowStats, format_resources
from src.playback import LatestFrame, LiveOptions, PlaybackLog, PreviewFrame, VideoPacer, frame_row
from src.recognition import EMBEDDING_SIZE
from src.structures import Detection, Frame
from src.video import FrameSource


class FrameListSource:
    is_live = True
    is_images = False
    fps = None

    def __init__(self, times, *, level=None, clock=None):
        self.times = times
        self.level = level
        self.clock = clock
        self.released = False

    def __iter__(self):
        start = self.clock[0] if self.clock is not None else 0.0
        for index, offset in enumerate(self.times):
            timestamp = start + offset
            if self.clock is not None:
                self.clock[0] = timestamp
            image = np.full((136, 192, 3), index if self.level is None else self.level, dtype=np.uint8)
            yield Frame(image, timestamp, index)

    def release(self):
        self.released = True


def embedding(axis):
    value = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
    value[axis] = 1.0
    return value


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = self.root / "app.toml"
        config.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
        self.settings = load_settings(config)
        self.gallery = Gallery(self.root / "gallery")
        self.detector = Mock(device="cpu")
        self.detector.name = "mock"
        self.detector.detect.return_value = []
        self.enterContext(patch("app.open_detector", return_value=self.detector))
        self.enterContext(patch("app.Settings.detector_parts", return_value=()))

    def test_cli_frame_step_logs_all_source_frames_with_skipped_rows_minimal(self):
        source = FrameListSource(range(8))
        log = self.root / "step.jsonl"
        args = app.parse_args([
            "live", "--source", "0", "--no-gui", "--no-identity", "--no-age-gender", "--no-expression",
            "--frame-step", "3", "--log", str(log),
        ])
        with patch("app.FrameSource", return_value=source), patch("app.show") as show:
            self.assertEqual(app.live(args, self.settings, self.gallery), 0)
        show.assert_not_called()
        self.assertTrue(source.released)
        all_rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        header = all_rows[0]
        self.assertEqual(header["type"], "header")
        self.assertEqual(header["source_resolution"], [192, 136])
        self.assertIsNone(header["source_fps"])
        self.assertTrue(header["is_camera"])
        self.assertEqual(header["detector"]["name"], "mock")
        self.assertEqual(header["detector"]["device"], "cpu")
        rows = all_rows[1:]
        self.assertEqual([row["frame_index"] for row in rows], list(range(8)))
        self.assertEqual([row["frame_index"] for row in rows if row["processed"]], [0, 3, 6])
        self.assertEqual([int(call.args[0][0, 0, 0]) for call in self.detector.detect.call_args_list], [0, 3, 6])
        self.assertEqual(rows[1], {
            "frame_index": 1, "capture_monotonic_s": 1, "source_time_s": None, "processed": False,
        })
        self.assertEqual(set(rows[0]["timings_ms"]), {
            "read", "detection", "alignment_embedding", "age_gender", "expression", "draw", "display_latency",
        })
        self.assertEqual(
            set(rows[0]["resources"]),
            {"cpu_percent", "memory_bytes", "gpu_percent", "gpu_used", "gpu_total"},
        )
        self.assertIsNone(rows[0]["timings_ms"]["display_latency"])
        self.assertFalse(rows[0]["displayed"])

    def test_live_logs_provisional_state_with_default_threshold(self):
        self.gallery.enroll("PersonA", [embedding(0)] * 5, "encoder")
        face = Detection(np.array([35, 24, 93, 110], np.float32), 0.95, ARCFACE_TEMPLATE.copy())
        self.detector.detect.return_value = [face]
        encoder = Mock(device="cpu")
        encoder.embed_crops.return_value = [embedding(0)]
        identity = app.IdentitySession(encoder, "encoder", "identity-config")
        source = FrameListSource([0.0])
        log = self.root / "provisional.jsonl"
        args = app.parse_args([
            "live", "--source", "0", "--no-gui", "--identity", "--no-age-gender", "--no-expression",
            "--log", str(log),
        ])
        with (
            patch("app.FrameSource", return_value=source),
            patch("app.open_identity", return_value=identity),
        ):
            self.assertEqual(
                app.live(args, self.settings, self.gallery, resources=lambda: Resources(12.5, 1024, 5, 10, 100)),
                0,
            )
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["type"], "header")
        self.assertEqual(rows[0]["recognition"]["config_id"], "identity-config")
        frame_row_data = rows[1]
        self.assertEqual(frame_row_data["calibration_state"], "default")
        self.assertEqual(frame_row_data["resources"]["cpu_percent"], 12.5)
        self.assertEqual(frame_row_data["faces"][0]["state"], "provisional")
        self.assertEqual(frame_row_data["faces"][0]["name"], "PersonA")
        self.assertEqual(frame_row_data["faces"][0]["display"], "PersonA (default τ)")

    def test_stop_releases_source_after_first_preview(self):
        source = FrameListSource(range(6))
        controls = LiveOptions(False, False, False, False, False)
        stop = Event()

        def preview(packet):
            packet.present(lambda: None)
            stop.set()

        args = app.parse_args(["live", "--source", "0", "--no-gui"])
        with patch("app.FrameSource", return_value=source):
            app.live(args, self.settings, self.gallery, options=lambda: controls, preview=preview, stop=stop)
        self.assertTrue(source.released)
        self.assertEqual(self.detector.detect.call_count, 1)

    def test_gui_skips_holding_the_complete_preceding_frame(self):
        current = None
        received = []
        held_on_read = []

        class Source(FrameListSource):
            def __iter__(self):
                for frame in super().__iter__():
                    held_on_read.append(current)
                    yield frame

        source = Source(range(6))
        controls = LiveOptions(False, False, False, False, False, 2)

        def render(frame, faces, options, status, keyboard_help):
            output = frame.image.copy()
            output[1, 1] = frame.index + 100
            return output

        def preview(packet):
            nonlocal current
            current = int(packet.image[0, 0, 0]), int(packet.image[1, 1, 0])
            received.append(current)
            packet.present(lambda: None)

        args = app.parse_args(["live", "--source", "0", "--no-gui"])
        with patch("app.FrameSource", return_value=source), patch("app.render_preview", side_effect=render):
            app.live(args, self.settings, self.gallery, options=lambda: controls, preview=preview)
        self.assertEqual(received, [(0, 100), (2, 102), (4, 104)])
        self.assertEqual(held_on_read, [None, (0, 100), (0, 100), (2, 102), (2, 102), (4, 104)])
        self.assertTrue(source.released)

    def test_latest_frame_marks_dropped_frames_and_logs_actual_submission(self):
        image = np.zeros((2, 2, 3), np.uint8)
        mailbox = LatestFrame()
        first = PreviewFrame(image, 1.0)
        newest = PreviewFrame(image, 1.1)
        stream = io.StringIO()
        log = PlaybackLog(stream)
        mailbox.put(first)
        log.add({**frame_row(Frame(image, 1.0, 0), processed=True), "timings_ms": {}}, first)
        log.add(frame_row(Frame(image, 1.05, 1), processed=False))
        mailbox.put(newest)
        log.add({**frame_row(Frame(image, 1.1, 2), processed=True), "timings_ms": {}}, newest)
        self.assertIs(mailbox.take(), newest)
        self.assertTrue(first.done.is_set())
        with patch("src.playback.perf_counter", return_value=1.13):
            newest.present(lambda: None)
        log.finish()
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([r["frame_index"] for r in records], [0, 1, 2])
        self.assertFalse(records[0]["displayed"])
        self.assertTrue(records[2]["displayed"])
        self.assertAlmostEqual(records[2]["timings_ms"]["display_latency"], 30)

    def test_video_pacing_uses_nominal_rate_and_media_gaps(self):
        clock = [0.0]
        waits = []

        def wait(delay):
            waits.append(delay)
            clock[0] += delay
            return False

        stop = Mock(spec=Event, wait=wait)
        stop.is_set.return_value = False
        pacer = VideoPacer(25, clock=lambda: clock[0])
        for t in (0.0, 0.034, 0.094):
            self.assertTrue(pacer.wait(t, stop))
        np.testing.assert_allclose(waits, [0.04, 0.06])


class MetricsTests(unittest.TestCase):
    def test_fps_median_and_p95_use_completed_window_updates(self):
        stats = WindowStats(seconds=5)
        for now, elapsed in ((20.0, 1.0), (20.5, 3.0), (21.0, 9.0)):
            stats.add(now, {"detection": elapsed})
        report = stats.report(21.0)
        self.assertEqual(report.fps, 2)
        self.assertEqual(report.stages["detection"][0], 3)
        self.assertAlmostEqual(report.stages["detection"][1], 8.4)
        self.assertEqual(stats.report(27).fps, 0)
        self.assertEqual(stats.report(27).stages, {})

    def test_nvml_failure_displays_na(self):
        nvml = Mock()
        nvml.nvmlInit.side_effect = OSError("Unusable driver")
        with patch("src.monitor.import_module", return_value=nvml):
            reader = NvmlReader()
        self.assertEqual(reader.read(), (None, None, None))
        values = Resources(12.0, 100 * 2**20, *reader.read())
        self.assertIn("GPU  N/A   VRAM  N/A", format_resources(values))
        reader.close()
        nvml.nvmlShutdown.assert_not_called()

    def test_nvml_queries_device_zero_and_closes(self):
        nvml = Mock()
        nvml.nvmlDeviceGetUtilizationRates.return_value.gpu = 27
        nvml.nvmlDeviceGetMemoryInfo.return_value.used = 64
        nvml.nvmlDeviceGetMemoryInfo.return_value.total = 256
        with patch("src.monitor.import_module", return_value=nvml):
            reader = NvmlReader()
        self.assertEqual(reader.read(), (27, 64, 256))
        reader.close()
        nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(0)
        nvml.nvmlShutdown.assert_called_once()


class ConsistencyTests(unittest.TestCase):
    def test_pairs_faces_by_iou_and_checks_the_display_not_hidden_label(self):
        a = {"box": [0, 0, 20, 20], "display": "A"}
        b = {"box": [40, 20, 50, 40], "display": "Unknown",
             "attributes": {"facial_expression": {"display": "uncertain (0.58)", "label": "neutral"}}}
        c = {**b, "attributes": {"facial_expression": {"display": "uncertain (0.58)", "label": "sad"}}}
        first = {0: {"processed": True, "faces": [a, b]}, 1: {"processed": False}}
        second = {0: {"processed": True, "faces": [c, a]}, 1: {"processed": False}}
        self.assertEqual(compare(first, second)["mismatched_frames"], 0)
        c["attributes"]["facial_expression"]["display"] = "sad (0.58)"
        result = compare(first, second)
        self.assertEqual(result["mismatched_frames"], 1)
        self.assertEqual(result["first_mismatch"]["frame_index"], 0)

    def test_reports_missing_skipped_and_drifted_frames_in_order(self):
        first = {0: {"processed": False}, 1: {"processed": True, "faces": []},
                 2: {"processed": True, "faces": [{"box": [0, 0, 12, 12]}]}}
        second = {1: {"processed": False}, 2: {"processed": True, "faces": [{"box": [1, 0, 13, 12]}]}}
        report = compare(first, second)
        self.assertEqual(report["mismatched_frames"], 3)
        self.assertEqual(report["first_mismatch"]["frame_index"], 0)
        self.assertEqual(compare(first, second, iou_threshold=0.8)["mismatched_frames"], 2)

    def test_rejects_duplicate_frame_records(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "duplicate.jsonl"
            log.write_text('{"frame_index":0,"processed":false}\n{"frame_index":0,"processed":false}\n')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_frames(log)

    def test_ignores_header_rows_and_resource_differences(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.jsonl"
            second = Path(folder) / "second.jsonl"
            header = json.dumps({"type": "header", "source_resolution": [640, 480], "source_fps": 30.0})
            row_a = json.dumps({
                "frame_index": 0, "processed": True, "faces": [{"box": [10, 10, 50, 50], "display": "PersonA"}],
                "resources": {"cpu_percent": 10.0, "memory_bytes": 1000, "gpu_percent": 5, "gpu_used": 1, "gpu_total": 8},
            })
            row_b = json.dumps({
                "frame_index": 0, "processed": True, "faces": [{"box": [10, 10, 50, 50], "display": "PersonA"}],
                "resources": {"cpu_percent": 95.0, "memory_bytes": 9999, "gpu_percent": 80, "gpu_used": 4, "gpu_total": 8},
            })
            first.write_text(f"{header}\n{row_a}\n", encoding="utf-8")
            second.write_text(f"{header}\n{row_b}\n", encoding="utf-8")
            self.assertEqual(compare(read_frames(first), read_frames(second))["mismatched_frames"], 0)


class GuiControllerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = self.root / "app.toml"
        self.gallery = Gallery(self.root / "gallery")
        gallery_path = self.gallery.path.parent.as_posix()
        self.config.write_text(f'[app]\n device = "cpu"\n gallery = "{gallery_path}"\n', encoding="utf-8")
        actions = AppActions(app.live, app.enroll, app.calibrate, app.gallery_overview)
        self.controller = GuiController(self.config, actions, self.root)
        self.main_thread = current_thread()
        self.sources = []
        self.clock = [50.0]
        self.cameras = []
        self.detector = Mock(device="cpu")
        self.detector.name = "mock"
        face = Detection(np.array([35, 24, 93, 110], np.float32), 0.95, ARCFACE_TEMPLATE.copy())

        def detect(_image):
            self.assertIsNot(current_thread(), self.main_thread)
            return [face]

        self.detector.detect.side_effect = detect
        self.encoder = Mock(device="cpu")
        self.encoder.embed_crops.return_value = [embedding(0)]
        self.encoder.embed_faces.side_effect = lambda image, _faces: [embedding(0 if image[-1, -1, 0] > 120 else 1)]
        self.enterContext(patch("app.open_models", return_value=(self.detector, self.encoder)))
        self.enterContext(patch("app.Settings.identities", return_value=("encoder", "identity-config")))
        self.enterContext(patch("app.FrameSource", side_effect=self._source))
        self.enterContext(patch("src.calibration_capture.FrameSource", side_effect=self._camera))
        self.enterContext(patch("src.calibration_capture.perf_counter", side_effect=lambda: self.clock[0]))
        self.enterContext(patch("builtins.input", side_effect=AssertionError("GUI must use consent callbacks")))
        self.addCleanup(self.controller.join)
        self.addCleanup(self.controller.stop)

    def _source(self, source, **kwargs):
        if source.isdigit():
            fake = FrameListSource((0.0, 1.0, 2.0, 2.5, 3.05, 4.05, 5.05, 6.05))
            self.sources.append(fake)
            return fake
        return FrameSource(source, **kwargs)

    def _camera(self, source, **kwargs):
        fake = FrameListSource((0, 2.9, 3.05, 3.25, 3.66, 4.15),
                               level=205 if not self.cameras else 65, clock=self.clock)
        self.cameras.append(fake)
        return fake

    def _result(self, *, consent=True):
        deadline = time.perf_counter() + 5
        while time.perf_counter() < deadline:
            request = self.controller.take_consent()
            if request is not None:
                request.response.put_nowait(consent)
            result = self.controller.take_result()
            if result is not None:
                self.assertIsNone(result.error)
                self.assertFalse(self.controller.running)
                return result
            time.sleep(0.005)
        self.fail("The controller did not finish in time.")

    def test_enroll_calibrate_reload_delete_and_clear_without_tk(self):
        self.controller.refresh()
        self.assertEqual(self._result().identity_status, "Gallery is empty")
        self.controller.enroll("0", "PersonA", consent=True, replace=False)
        enrolled = self._result()
        self.assertEqual(enrolled.names, ("PersonA",))
        self.assertEqual(enrolled.identity_status, "Default threshold 0.400")
        self.assertTrue(self.sources[0].released)

        self.controller.calibrate(0, ("PersonA",), 1, 1.0)
        calibrated = self._result()
        self.assertEqual(calibrated.identity_status, "Validated threshold 0.500")
        self.assertEqual(load_settings(self.config).calibration.tau, 0.5)
        [log] = (self.root / "results/v1").glob("calibration_*.jsonl")
        lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[0]["status"], "completed")
        self.assertEqual(lines[-1]["status"], "fitted")
        self.assertTrue(all(camera.released for camera in self.cameras))

        # Ari was not part of the calibration gallery, so the threshold is no longer validated.
        self.controller.enroll("0", "Ari", consent=True, replace=False)
        self.assertEqual(self._result().identity_status, "Default threshold 0.400")
        # Removing Ari restores exactly the calibrated gallery.
        self.controller.delete("Ari")
        deleted = self._result()
        self.assertEqual(deleted.names, ("PersonA",))
        self.assertEqual(deleted.identity_status, "Validated threshold 0.500")
        self.controller.clear()
        self.assertEqual(self._result().names, ())
        self.assertEqual(self.gallery.snapshot().names, ())

    def test_file_enrollment_paces_previews(self):
        class Video(FrameListSource):
            is_live = False
            fps = 2

            def __iter__(self):
                for frame in super().__iter__():
                    yield replace(frame, media_time=frame.timestamp)

        source = Video((0, 0.5, 1.0, 1.5, 2.0))
        with patch("app.FrameSource", return_value=source), patch("app.VideoPacer") as pacer:
            pacer.return_value.wait.return_value = True
            self.controller.enroll("probes.mp4", "Ari", consent=True, replace=False)
            self.assertEqual(self._result().names, ("Ari",))
        pacer.assert_called_once_with(source.fps)
        self.assertEqual([call.args[0] for call in pacer.return_value.wait.call_args_list], list(source.times))
        self.assertTrue(source.released)

    def test_no_subcommand_routes_to_gui(self):
        with patch("src.gui.run_gui", return_value=0) as launch, patch("app.FrameSource") as source:
            self.assertEqual(app.main([]), 0)
        launch.assert_called_once()
        source.assert_not_called()

    def test_declined_recording_opens_no_camera_or_threshold(self):
        self.controller.enroll("0", "PersonA", consent=True, replace=False)
        self._result()
        self.controller.calibrate(0, ("PersonA",), 1, 1.0)
        result = self._result(consent=False)
        self.assertEqual(result.message, "Calibration cancelled")
        self.assertEqual(self.cameras, [])
        self.assertIsNone(load_settings(self.config).calibration)

    def test_live_enrollment_respects_countdown_interval_and_min_face_size(self):
        # Frames at 0.0, 1.0 are during 2s countdown; frame at 2.0 has a tiny face (40x40 < 56);
        # frame at 2.4 is valid (#1); frame at 3.0 is too soon (< 1.0s after 2.4);
        # frames at 3.4, 4.4, 5.4, 6.4 are valid (#2-#5).
        times = (0.0, 1.0, 2.0, 2.4, 3.0, 3.4, 4.4, 5.4, 6.4)
        source = FrameListSource(times)
        tiny_face = Detection(np.array([10, 10, 50, 50], np.float32), 0.95, ARCFACE_TEMPLATE.copy())
        good_face = Detection(np.array([35, 24, 93, 110], np.float32), 0.95, ARCFACE_TEMPLATE.copy())
        call_index = [0]

        def detect(_image):
            idx = call_index[0]
            call_index[0] += 1
            return [tiny_face] if idx == 2 else [good_face]

        self.detector.detect.side_effect = detect
        self.encoder.embed_crops.reset_mock()
        with patch("app.FrameSource", return_value=source):
            self.controller.enroll("0", "PersonA", consent=True, replace=False)
            result = self._result()
        self.assertEqual(result.names, ("PersonA",))
        self.assertEqual(self.encoder.embed_crops.call_count, 5)
        self.assertEqual(call_index[0], len(times))

    def test_calibrate_files_uses_offline_videos_without_camera(self):
        self.controller.enroll("0", "PersonA", consent=True, replace=False)
        self._result()

        known_path = self.root / "known_PersonA.mp4"
        unknown_path = self.root / "unknown_guest.mp4"
        known_path.write_bytes(b"placeholder")
        unknown_path.write_bytes(b"placeholder")

        with self.assertRaisesRegex(ValueError, "only once"):
            self.controller.calibrate_files([("PersonA", known_path)], [known_path])
        with self.assertRaisesRegex(ValueError, "not found"):
            self.controller.calibrate_files([("PersonA", known_path)], [self.root / "missing.mp4"])

        class OfflineVideo(FrameListSource):
            is_live = False
            fps = 15

            def __iter__(self):
                for frame in super().__iter__():
                    yield replace(frame, media_time=frame.timestamp)

        def fake_source(path_str, **kwargs):
            level = 205 if Path(path_str).name == known_path.name else 65
            return OfflineVideo((0.0, 0.5, 1.0), level=level)

        with patch("app.FrameSource", side_effect=fake_source):
            self.controller.calibrate_files([("PersonA", known_path)], [unknown_path])
            calibrated = self._result()
        self.assertEqual(self.cameras, [])
        self.assertEqual(calibrated.identity_status, "Validated threshold 0.500")
        self.assertEqual(load_settings(self.config).calibration.tau, 0.5)
        logs = list((self.root / "results/v1").glob("calibration_*.jsonl"))
        self.assertEqual(len(logs), 1)
        lines = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[-1]["status"], "fitted")
