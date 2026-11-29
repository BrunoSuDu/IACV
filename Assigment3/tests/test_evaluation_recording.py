import contextlib
import hashlib
import io
import json
import tempfile
import time
import tomllib
import unittest
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from threading import Event, current_thread
from unittest.mock import Mock, patch

import cv2
import numpy as np

import app
from experiments import identity_eval
from experiments.scenario_score import build_scenario_pseudonyms, score_scenarios
from src.alignment import ARCFACE_TEMPLATE
from src.app_config import load_settings
from src.calibration_capture import ClipCaptureMetrics, RecordedClip, RecordedSegment, _verify_video
from src.evaluation_capture import (
    S1_CUES, S2_PROMPT, S3_CUES, RecordingSelection, clip_record, identity_shot, plan_test_recording,
    record_shot, run_test_recording,
)
from src.evaluation_manifests import (
    IDENTITY_MANIFEST, RUN_COMMANDS, SCENARIOS_MANIFEST, STABILITY_SEGMENT, export_evaluation_manifests,
)
from src.evaluation_session import EVALUATION_DIR, LAST_SESSION_FILE, TEST_HEADER, EvaluationSession, list_sessions, load_last_session
from src.gallery import Gallery
from src.gui_controller import AppActions, GuiController
from src.recognition import EMBEDDING_SIZE
from src.structures import Detection, Frame


def embedding(axis):
    vector = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
    vector[axis] = 1.0
    return vector


class SyntheticCamera:
    def __init__(self, clock, duration, level, *, small_first=False):
        self.clock = clock
        self.duration = duration
        self.level = level
        self.small_first = small_first
        self.released = False

    def __iter__(self):
        start = self.clock[0]
        for index in range(round(15 * self.duration) + 3):
            self.clock[0] = start + index / 15
            level = 25 if self.small_first and index == 0 else self.level
            yield Frame(np.full((192, 320, 3), level, dtype=np.uint8), self.clock[0], index)

    def release(self):
        self.released = True


class SyntheticDetector:
    name = "synthetic detector"
    device = "cpu"

    def detect(self, image):
        small = image[100, 100, 0] < 40
        box = [40, 35, 75 if small else 160, 70 if small else 155]
        return [Detection(np.asarray(box, dtype=np.float32), 0.99, ARCFACE_TEMPLATE + 35.0)]


class SyntheticEncoder:
    device = "cpu"

    def embed_crops(self, crops):
        return [None if crop is None else embedding(0 if crop.mean() > 130 else 1) for crop in crops]

    def embed_faces(self, image, detections):
        return self.embed_crops([image] * len(detections))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.project = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.config = self.project / "app.toml"
        self.gallery_path = self.project / "gallery"
        self.config.write_text(f'[app]\ndevice = "cpu"\ngallery = "{self.gallery_path.as_posix()}"\n', encoding="utf-8")
        self.settings = load_settings(self.config)
        self.gallery = Gallery(self.gallery_path)
        self.session = EvaluationSession.create(self.project, now=datetime(2026, 11, 25, 12))

    def _models(self):
        detector, encoder = SyntheticDetector(), SyntheticEncoder()
        self.enterContext(patch("app.open_detector", return_value=detector))
        self.enterContext(patch("app.open_models", return_value=(detector, encoder)))
        self.enterContext(patch("experiments.identity_eval.open_models", return_value=(detector, encoder)))
        self.enterContext(patch("experiments.identity_eval.PROJECT_DIR", self.project))
        self.enterContext(patch(
            "experiments.identity_eval.detector_model_path", return_value=self.project / "models" / "det.onnx",
        ))
        self.enterContext(patch("src.app_config.Settings.identities", return_value=("encoder", "config")))
        self.enterContext(patch("src.app_config.Settings.detector_parts", return_value=("synthetic", 640)))
        self.enterContext(patch("src.calibration_capture.draw_capture_status"))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def _fake_saved_shot(self, shot, session=None):
        session = session or self.session
        video = b"Synthetic fixture for " + shot.file.encode()
        path = session.path(shot.file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(video)
        segments = tuple(RecordedSegment(c.start_s, c.end_s, c.prompt, c.tag) for c in shot.cues)
        fps = shot.fps
        clip = RecordedClip(shot.filename, None, "unknown", "", shot.duration_s,
                            round(shot.duration_s * fps), (320, 192), True, hashlib.sha256(video).hexdigest())
        metrics = ClipCaptureMetrics(fps, float(fps), clip.frame_count, 0, 0, 0, segments, {"frontal": 125.0})
        session.record(clip_record(shot, clip, metrics, "detector-signature"))

    def test_create_restore_switch_and_test_isolation(self):
        pointer = self.project / EVALUATION_DIR / LAST_SESSION_FILE
        original = pointer.read_bytes()
        self.assertEqual(self.session.directory.name, "20261125_120000")
        self.assertEqual(json.loads(original), {"save_dir": self.session.ref(self.session.directory)})
        test = EvaluationSession.create(self.project, test_mode=True, now=datetime(2026, 11, 25, 12))
        self.assertEqual(test.directory.parent, self.project / EVALUATION_DIR / "_test")
        self.assertIs(test.read()["test_mode"], True)
        self.assertEqual(pointer.read_bytes(), original)
        self.assertEqual(load_last_session(self.project), self.session)
        self.assertEqual(list_sessions(self.project), (self.session,))
        with self.assertRaises(ValueError):
            EvaluationSession.open(self.project, test.directory)
        with self.assertRaises(ValueError):
            EvaluationSession.open(self.project, self.session.directory, test_mode=True)
        with self.assertRaises(ValueError):
            test.remember()
        duplicate = EvaluationSession.create(self.project, now=datetime(2026, 11, 25, 12))
        self.assertEqual(duplicate.directory.name, "20261125_120001")
        self.assertEqual(load_last_session(self.project), duplicate)
        self.session.remember()
        self.assertEqual(load_last_session(self.project), self.session)
        pointer.write_text('{"save_dir": "data/identity/eval/20200101_010101"}', encoding="utf-8")
        self.assertIsNone(load_last_session(self.project))

    def test_recording_plans_follow_selected_people_and_independent_blocks(self):
        names = ("Alpha", "Beta")
        self.session.reserve_unenrolled("s2", ("U1", "U2"))
        state = self.session.read()
        perf = plan_test_recording(RecordingSelection("selection", count=5), state)
        self.assertEqual([shot.clip_id for shot in perf.shots], ["perf_2p", "perf_1p", "perf_4p"])
        self.assertEqual([len(shot.participants) for shot in perf.shots], [2, 1, 5])
        self.assertEqual([shot.purpose for shot in perf.shots], ["selection", "perf", "perf"])
        self.assertFalse(perf.new_guests)
        self.assertTrue(perf.shots[-1].optional)
        self.assertTrue(all(shot.fps == 30 and shot.face_check == "none" for shot in perf.shots))
        self.assertEqual(perf.shots[1].cues[1].start_s, 20)
        s3 = plan_test_recording(RecordingSelection("s3", names, 2), state)
        self.assertEqual(s3.new_guests, ("U3", "U4"))
        self.assertEqual([shot.filename for shot in s3.shots], ["Alpha.mp4", "Beta.mp4", "U3.mp4", "U4.mp4"])
        self.assertTrue(all(shot.cues == S3_CUES and shot.duration_s == 25 and shot.fps == 15 for shot in s3.shots))
        self.session.reserve_unenrolled("s3", s3.new_guests)
        state = self.session.read()
        self.assertEqual(plan_test_recording(RecordingSelection("s3", names, 3), state).new_guests, ("U5",))
        scenes = plan_test_recording(RecordingSelection("scene", names, scenario_names=names, scenario_guest="U3"), state)
        self.assertEqual([shot.clip_id for shot in scenes.shots], [f"scene{i}" for i in range(1, 6)])
        self.assertEqual(scenes.shots[-1].participants, ("U3",))
        self.assertEqual(scenes.shots[0].cues[1].present_identities, names)
        self.assertFalse(scenes.new_guests)
        self.assertEqual(
            [(cue.start_s, cue.end_s, cue.expected_count) for cue in scenes.shots[1].cues],
            [(0, 4, 0), (4, 12, 1), (12, 20, 0)],
        )
        with self.assertRaisesRegex(ValueError, "Choose an S3 or scenario volunteer"):
            plan_test_recording(RecordingSelection("scene", names, scenario_names=names, scenario_guest="U1"), state)
        self.assertEqual(len(plan_test_recording(RecordingSelection("selection", count=2), state).shots), 2)

    def test_photo_protocol_exports_scenes_identity_photos_and_scene1_stability(self):
        # Identity comes from phone photos, so the session only holds the five scene recordings.
        names = ("Alpha", "Beta")
        scenes = plan_test_recording(RecordingSelection("scene", names, scenario_names=names), self.session.read())
        # Window FPS comes from a paced GUI replay of scene4, so scenes must be recorded above 25 fps.
        self.assertTrue(all(shot.fps == 30 for shot in scenes.shots))
        self.session.reserve_unenrolled("scene", scenes.new_guests)
        for shot in scenes.shots:
            self._fake_saved_shot(shot)
        export_evaluation_manifests(self.session, self.settings)
        commands = self.session.path(RUN_COMMANDS).read_text(encoding="utf-8")
        # Same config as the replays, so they use the gallery and tau the photo evaluation installs.
        self.assertIn("experiments.identity_photos 'data/identity/photos' --config 'app.toml' --apply --replace-gallery",
                      commands)
        self.assertIn("--pseudonyms 'data/identity/photos_eval/pseudonyms.json'", commands)
        self.assertNotIn("identity_eval", commands)
        self.assertLess(commands.index("identity_photos"), commands.index("app.py live"))
        self.assertEqual(commands.count("app.py live"), 5)  # scene1 is not replayed twice for stability
        self.assertIn("output_stability 'data/identity/eval/", commands)
        self.assertIn("logs/scene1.jsonl' --start 0 --end 10", commands)
        self.assertIn("Window FPS and demo video", commands)
        stable = json.loads(self.session.path(STABILITY_SEGMENT).read_text(encoding="utf-8"))
        self.assertEqual((stable["clip_id"], stable["start_s"], stable["end_s"]), ("scene1", 0, 10))
        self.assertIn("sit still", stable["stable_segment"]["prompt"])

    def test_formal_exports_parse_and_commands_reference_available_videos(self):
        names = ("Alpha", "Beta")
        self.session.reserve_unenrolled("s2", ("U1",))
        for name in names:
            self._fake_saved_shot(identity_shot("s1", name, enrolled=True, cues=S1_CUES))
            self._fake_saved_shot(identity_shot("s2", name, enrolled=True, cues=S1_CUES))
        self._fake_saved_shot(identity_shot("s2", "U1", enrolled=False, cues=S1_CUES))
        s3 = plan_test_recording(RecordingSelection("s3", names), self.session.read())
        self.session.reserve_unenrolled("s3", s3.new_guests)
        scenes = plan_test_recording(RecordingSelection("scene", names, scenario_names=names, scenario_guest="U2"),
                                     self.session.read())
        perf = plan_test_recording(RecordingSelection("selection", count=2), self.session.read())
        for shot in (*s3.shots, *scenes.shots, *perf.shots):
            self._fake_saved_shot(shot)
        paths = export_evaluation_manifests(self.session, self.settings)
        self.assertEqual({path.name for path in paths}, {IDENTITY_MANIFEST, SCENARIOS_MANIFEST, STABILITY_SEGMENT, RUN_COMMANDS})
        parsed, _, _ = identity_eval._load_manifest(self.session.path(IDENTITY_MANIFEST))
        self.assertEqual(identity_eval._collect_manifest_names(parsed), (list(names), ["U1", "U2"]))
        self.assertEqual(len(parsed["face_size"]["clips"]), 3)
        self.assertEqual([seg["pose"] for seg in parsed["s1"]["enrolled"][0]["diversity_segments"]],
                         ["frontal", "yaw", "expression"])
        scenario_file = self.session.path(SCENARIOS_MANIFEST)
        # Scenario outputs must use the same pseudonyms as the identity evaluation of this session.
        expected_map = identity_eval.build_pseudonym_map(*identity_eval._collect_manifest_names(parsed))
        scenario_map = build_scenario_pseudonyms(tomllib.loads(scenario_file.read_text(encoding="utf-8")), scenario_file)
        self.assertEqual({k: scenario_map[k] for k in expected_map}, expected_map)
        data = tomllib.loads(scenario_file.read_text(encoding="utf-8"))["scenarios"]
        self.assertEqual(data[0]["log"], "logs/scene1.jsonl")
        self.assertEqual(data[0]["boxes_csv"], "annotations/scene1_boxes.csv")
        self.assertEqual([seg["expected_count"] for seg in data[1]["segments"]], [0, 1, 0])
        replay = self.session.path("logs/scene2.jsonl")
        replay.parent.mkdir()
        replay.write_text("\n".join(
            json.dumps({"frame_index": index, "source_time_s": timestamp, "processed": True, "faces": faces})
            for index, timestamp, faces in [(0, 0.0, []), (60, 4.0, [{"box": [0, 0, 20, 20]}]), (180, 12.0, [])]
        ), encoding="utf-8")
        report = score_scenarios(scenario_file)["scenarios"]
        self.assertEqual(len(report), 5)
        self.assertEqual((report[1]["status"], report[1]["empty_frames"]), ("pass", 2))
        stable = json.loads(self.session.path(STABILITY_SEGMENT).read_text(encoding="utf-8"))
        self.assertEqual((stable["start_s"], stable["end_s"]), (20, 40))
        commands = self.session.path(RUN_COMMANDS).read_text(encoding="utf-8")
        self.assertIn("--use-existing", commands)
        self.assertEqual(commands.count("app.py live"), 6)
        self.assertIn("--start 20 --end 40", commands)
        self.assertIn("Step 0: detector selection", commands)
        self.assertLess(commands.index("Step 0: detector selection"), commands.index("build-gallery"))
        self.assertIn("perf_2p.mp4", commands)
        self.assertNotIn(str(self.project), commands)
        self.assertFalse((self.project / "results").exists())

    def test_test_recording_checks_mode_and_exports_only_test_artifacts(self):
        test = EvaluationSession.create(self.project, test_mode=True)
        selection = RecordingSelection("selection", count=2, duration_override=1.0)
        with self.assertRaisesRegex(ValueError, "matches the recording mode"):
            run_test_recording(self.session, selection, 0, Mock(), "sig", Mock(), Mock(), Mock(), Mock(), stop=Event())
        plan = plan_test_recording(selection, test.read())
        for shot in plan.shots:
            self._fake_saved_shot(shot, test)
        paths = export_evaluation_manifests(test, self.settings)
        for path in paths:
            with self.subTest(path=path.name):
                text = path.read_text(encoding="utf-8")
                if path.suffix == ".json":
                    # JSON cannot hold the comment header; it must stay valid and carry a flag instead.
                    self.assertIs(json.loads(text)["test_mode"], True)
                else:
                    self.assertEqual(text.splitlines()[0], TEST_HEADER)
        self.assertEqual(self.session.read()["clips"], {})
        self.assertEqual(load_last_session(self.project), self.session)

    def test_s1_uses_file_enrollment_and_verifies_identical_existing_gallery(self):
        self._models()
        clock = [50.0]
        camera = SyntheticCamera(clock, 23.0, 205, small_first=True)
        # A zero countdown exposes the intentionally small first face to both samplers.
        original_capture = app.record_shot
        def capture(*args, **kwargs):
            return original_capture(*args, **kwargs, countdown=0.0)
        with (
            patch("app.record_shot", side_effect=capture),
            patch("src.calibration_capture.FrameSource", return_value=camera),
            patch("src.calibration_capture.perf_counter", side_effect=lambda: clock[0]),
        ):
            args = Namespace(source="0", name="Alpha", replace=False, no_gui=True, countdown=None, interval=None)
            self.assertEqual(app.enroll(args, self.settings, self.gallery, consent=True, evaluation_session=self.session), 0)
        self.assertTrue(camera.released)
        path = self.session.path("s1/Alpha.mp4")
        _verify_video(path, 300, (320, 192))
        rec = self.session.read()["clips"]["s1/Alpha.mp4"]
        self.assertEqual(len(rec["enrollment_frame_indices"]), 5)
        self.assertGreater(rec["enrollment_frame_indices"][0], 0)
        self.assertEqual([seg["tag"] for seg in rec["segments"]], ["frontal", "yaw", "expression"])
        self.assertTrue(rec["detector_signature"])
        export_evaluation_manifests(self.session, self.settings)
        common = ["build-gallery", "--manifest", str(self.session.path(IDENTITY_MANIFEST)), "--output", str(self.project / "out")]
        existing = self.gallery.snapshot()
        self.assertEqual(identity_eval.main([*common, "--use-existing"]), 0)
        self.assertEqual(self.gallery.snapshot().version, existing.version)
        with np.load(self.session.path("biometrics/s1_embeddings.npz")) as cache:
            [key] = [key for key in cache if key.endswith("__enroll_frames")]
            self.assertEqual(cache[key].tolist(), rec["enrollment_frame_indices"])
        other = self.project / "rebuilt"
        self.assertEqual(identity_eval.main([*common, "--gallery", str(other)]), 0)
        np.testing.assert_array_equal(Gallery(other).snapshot().vectors, existing.vectors)

        old_video = path.read_bytes()
        old_state = self.session.read()
        with (
            patch("app.record_shot", side_effect=capture),
            patch("src.calibration_capture.FrameSource", return_value=SyntheticCamera(clock, 21, 100)),
            patch("src.calibration_capture.perf_counter", side_effect=lambda: clock[0]),
            patch.object(self.gallery, "enroll", side_effect=RuntimeError("Could not save gallery")),
            self.assertRaisesRegex(RuntimeError, "Could not save gallery"),
        ):
            args.replace = True
            app.enroll(args, self.settings, self.gallery, consent=True, evaluation_session=self.session)
        self.assertEqual(path.read_bytes(), old_video)
        self.assertEqual(self.session.read(), old_state)
        self.assertEqual(self.gallery.snapshot().version, existing.version)

        self.gallery.enroll("Alpha", [embedding(3)] * 5, "encoder", replace=True)
        wrong_version = self.gallery.snapshot().version
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(identity_eval.main([*common, "--use-existing"]), 1)
        self.assertIn("templates differ from S1: Alpha", stderr.getvalue())
        self.assertEqual(self.gallery.snapshot().version, wrong_version)

    def test_live_calibration_stores_s2_and_tau_and_s3_continues_numbering(self):
        self._models()
        self.gallery.enroll("Alpha", [embedding(0)] * 5, "encoder")
        clock = [20.0]
        cameras = [SyntheticCamera(clock, 1, 205), SyntheticCamera(clock, 1, 70)]
        consent = Mock(return_value=True)
        with (
            patch("src.calibration_capture.FrameSource", side_effect=cameras),
            patch("src.calibration_capture.perf_counter", side_effect=lambda: clock[0]),
        ):
            args = Namespace(source=0, capture_known=("Alpha",), capture_unknown=1, seconds=1.0, countdown=0.0, log=None)
            self.assertEqual(app.calibrate(
                args, self.settings, self.gallery, evaluation_session=self.session,
                confirm=consent, preview=lambda packet: packet.discard(),
            ), 0)
        self.assertTrue(all(camera.released for camera in cameras))
        self.assertEqual(consent.call_count, 2)
        state = self.session.read()
        self.assertEqual(list(state["clips"]), ["s2/Alpha.mp4", "s2/U1.mp4"])
        self.assertEqual(state["clips"]["s2/U1.mp4"]["segments"][0]["prompt"], S2_PROMPT)
        self.assertEqual(state["calibration"]["clips"], list(state["clips"]))
        self.assertEqual(state["calibration"]["tau"], 0.5)
        self.assertEqual(state["calibration"]["sampled"], 4)
        self.assertEqual(load_settings(self.config).calibration.tau, 0.5)
        restarted = load_last_session(self.project)
        s3 = plan_test_recording(RecordingSelection("s3", ("Alpha",)), restarted.read())
        self.assertEqual(s3.new_guests, ("U2",))
        restarted.reserve_unenrolled("s3", s3.new_guests)
        self.assertEqual(restarted.read()["participants"]["unenrolled"], {"U1": "s2", "U2": "s3"})

        export_evaluation_manifests(self.session, self.settings)
        out = self.project / "threshold_results"
        args = ["fit-threshold", "--manifest", str(self.session.path(IDENTITY_MANIFEST)), "--output", str(out)]
        self.assertEqual(identity_eval.main(args), 0)
        metrics = json.loads((out / "fit_threshold" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual((metrics["tau"], metrics["calibration_tau"], metrics["tau_difference"]), (0.5, 0.5, 0.0))
        state = self.session.read()
        state["calibration"]["tau"] = 0.4
        self.session.save(state)
        warning = io.StringIO()
        with contextlib.redirect_stderr(warning):
            self.assertEqual(identity_eval.main([*args, "--force"]), 0)
        self.assertIn("differs from the session's Calibrate tau", warning.getvalue())

    def test_test_recording_worker_rerecords_with_one_consent_per_volunteer(self):
        self._models()
        names = ("Alpha", "Beta")
        for index, name in enumerate(names):
            self.gallery.enroll(name, [embedding(index)] * 5, "encoder")
        actions = AppActions(
            app.live, app.enroll, app.calibrate, lambda *_: (names, "Ready"), lambda _: SyntheticDetector(),
        )
        controller = GuiController(self.config, actions, self.project)
        self.addCleanup(controller.join)
        self.addCleanup(controller.stop)
        selection = RecordingSelection("scene", names, scenario_names=names, duration_override=1.0)
        clock = [70.0]
        cameras = iter(SyntheticCamera(clock, 1, level) for level in (180, 155, 90, 160))
        choices = iter(("start", "start", "start", "skip", "skip", "start"))
        reviews = iter(("rerecord", "next", "next", "next"))
        consents, digests = [], []
        result = None
        with (
            patch("src.calibration_capture.FrameSource", side_effect=lambda *_args, **_kw: next(cameras)),
            patch("src.calibration_capture.perf_counter", side_effect=lambda: clock[0]),
        ):
            controller.start_test_recording(0, selection, countdown=0.0)
            deadline = time.perf_counter() + 8
            while time.perf_counter() < deadline:
                frame = controller.frames.take()
                if frame is not None:
                    frame.discard()
                request = controller.take_recording_prompt()
                if request is not None:
                    request.response.put(next(choices))
                request = controller.take_consent()
                if request is not None:
                    consents.append(request.prompt)
                    request.response.put(True)
                request = controller.take_recording_review()
                if request is not None:
                    digests.append(request.info.clip.sha256)
                    request.response.put(next(reviews))
                result = controller.take_result()
                if result is not None:
                    break
                time.sleep(0.005)
        self.assertIsNotNone(result)
        self.assertIsNone(result.error)
        self.assertEqual(result.message, "Recording complete (3 saved)")
        self.assertEqual(len(consents), 3)
        self.assertEqual(len(digests), 4)
        self.assertNotEqual(digests[0], digests[1])
        test = controller.last_test_session
        self.assertEqual(test.directory.parent, self.project / EVALUATION_DIR / "_test")
        state = test.read()
        self.assertEqual(list(state["clips"]), ["scene/scene1.mp4", "scene/scene2.mp4", "scene/scene5.mp4"])
        self.assertEqual(state["clips"]["scene/scene1.mp4"]["sha256"], digests[1])
        self.assertEqual(self.session.read()["clips"], {})
        self.assertEqual(load_last_session(self.project), self.session)

    def test_performance_capture_does_not_wait_for_slow_preview_detector(self):
        camera_thread = current_thread()
        calls = []

        class Camera:
            def __iter__(self):
                start = time.perf_counter()
                for index in range(80):
                    time.sleep(max(0, start + index / 30 - time.perf_counter()))
                    yield Frame(np.full((120, 160, 3), index, dtype=np.uint8), time.perf_counter(), index)

            def release(self):
                pass

        def slow_detect(image):
            calls.append((int(image[0, 0, 0]), current_thread()))
            time.sleep(0.05)
            return []

        detector = Mock()
        detector.detect.side_effect = slow_detect
        selection = RecordingSelection("selection", count=2, duration_override=1.0)
        shot = plan_test_recording(selection, {}).shots[0]
        path = self.session.path(shot.file)
        with patch("src.calibration_capture.FrameSource", return_value=Camera()), patch("src.calibration_capture.draw_capture_status"):
            clip, metrics = record_shot(shot, path, 0, detector, lambda _source, _image: 255, countdown=0.0)
        self.assertGreaterEqual(metrics.achieved_fps, 27.0)
        self.assertEqual(clip.frame_count, 30)
        self.assertGreaterEqual(len(calls), 2)
        self.assertTrue(all(index % 5 == 0 and thread is not camera_thread for index, thread in calls))
        _verify_video(path, 30, (160, 120), fps=30)


if __name__ == "__main__":
    unittest.main()
