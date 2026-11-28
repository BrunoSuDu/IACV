import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from app import calibrate, calibration_frames, parse_args, require_compatible_gallery, threshold_state
from src import detection
from src.app_config import load_settings, save_calibration
from src.gallery import Gallery
from src.overlay import draw_identity, prepare_preview
from src.recognition import DEFAULT_TAU, EMBEDDING_SIZE, Probe, choose_threshold, identify
from src.structures import Detection, Frame


def axis(index: int) -> np.ndarray:
    vector = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
    vector[index] = 1.0
    return vector


class IdentityTests(unittest.TestCase):
    def test_calibration_rejects_wrong_id_and_unknown(self):
        fit = choose_threshold([
            Probe(None, "A", 0.62), Probe("A", "B", 0.7),
            Probe("A", "A", 0.68), Probe("B", "B", 0.84), Probe("A", "A", 0.92),
        ])
        self.assertAlmostEqual(fit.tau, 0.77)
        self.assertEqual(identify("A", 0.7, fit.tau, validated=True).label, "Unknown")
        self.assertEqual(identify("B", 0.84, fit.tau, validated=True).label, "B")
        with self.assertRaises(ValueError):
            choose_threshold([Probe("A", "A", 0.92)])
        with self.assertRaisesRegex(ValueError, r"b=0\.930.*best correct=0\.920"):
            choose_threshold([Probe(None, "A", 0.93), Probe("A", "A", 0.92)])

    def test_gallery_persists_normalised_mean_and_deletion(self):
        with tempfile.TemporaryDirectory() as folder:
            gallery = Gallery(Path(folder))
            gallery.enroll("A", [axis(0)] * 3 + [axis(1)] * 2, "encoder")
            gallery.enroll("B", [axis(2)] * 5, "encoder")
            loaded = Gallery(Path(folder)).snapshot()
            np.testing.assert_allclose(loaded.vectors[0, :3], [3 / np.sqrt(13), 2 / np.sqrt(13), 0])
            self.assertEqual(loaded.match(axis(2)), ("B", 1.0))
            self.assertTrue(gallery.delete("A"))
            self.assertNotEqual(gallery.snapshot().version, loaded.version)
            self.assertEqual(gallery.clear(), 1)
            self.assertEqual(gallery.snapshot().match(axis(2)), (None, None))

    def test_gallery_requires_explicit_template_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            gallery = Gallery(Path(folder))
            gallery.enroll("A", [axis(0)] * 5, "encoder")
            original = gallery.snapshot()

            with self.assertRaisesRegex(ValueError, "--replace"):
                gallery.enroll("A", [axis(1)] * 5, "encoder")
            self.assertEqual(gallery.snapshot().version, original.version)
            self.assertEqual(gallery.snapshot().match(axis(0)), ("A", 1.0))

            gallery.enroll("A", [axis(1)] * 5, "encoder", replace=True)
            self.assertNotEqual(gallery.snapshot().version, original.version)
            self.assertEqual(gallery.snapshot().match(axis(1)), ("A", 1.0))

    def test_calibration_tracks_detector_and_alignment_behavior(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "models"
            encoder = weights / "downloads" / "buffalo_s" / "w600k_mbf.onnx"
            encoder.parent.mkdir(parents=True)
            encoder.write_bytes(b"test encoder")
            (weights / "scrfd_10g_kps.onnx").write_bytes(b"test detector")
            config = root / "app.toml"
            config.write_text("", encoding="utf-8")

            with patch("src.app_config.PROJECT_DIR", root), patch("src.detection.MODELS_DIR", weights):
                settings = load_settings(config)
                encoder_id, config_id = settings.identities()
                gallery = Gallery(root)
                gallery.enroll("A", [axis(0)] * 5, encoder_id)
                snapshot = gallery.snapshot()
                require_compatible_gallery(snapshot, encoder_id)
                fit = choose_threshold([Probe(None, "A", 0.0), Probe("A", "A", 1.0)])
                save_calibration(config, snapshot.version, config_id, fit)
                settings = load_settings(config)
                self.assertEqual(threshold_state(settings, snapshot, config_id), (0.5, "verified"))

                for owner, version in (
                    (detection.SCRFDDetector, "POSTPROCESS_VERSION"), (detection, "LETTERBOX_VERSION")
                ):
                    with self.subTest(version=version), patch.object(owner, version, getattr(owner, version) + 1):
                        same_encoder, changed_config = settings.identities()
                        self.assertEqual(same_encoder, encoder_id)
                        self.assertNotEqual(changed_config, config_id)
                        self.assertEqual(
                            threshold_state(settings, snapshot, changed_config), (settings.default_tau, "default")
                        )

                with patch("src.recognition.ALIGNMENT_MARGIN", 0.25):
                    changed_encoder, _ = settings.identities()
                with self.assertRaisesRegex(ValueError, "different encoder or alignment"):
                    require_compatible_gallery(snapshot, changed_encoder)

    def test_calibration_log_distinguishes_no_face_and_multiple_faces(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "app.toml"
            config.write_text("", encoding="utf-8")
            gallery = Gallery(root / "gallery")
            gallery.enroll("A", [axis(0)] * 5, "encoder")
            log = root / "calibration.jsonl"
            args = parse_args([
                "calibrate", "--known", "A", str(root / "known.mp4"), "--unknown", str(root / "unknown.mp4"),
                "--log", str(log),
            ])
            image = np.zeros((4, 4, 3), dtype=np.uint8)
            face = object()
            detector = Mock()
            detector.detect.side_effect = [[], [face, face]] + [[face]] * 4
            encoder = Mock()
            encoder.embed_faces.side_effect = [[axis(0)]] + [[axis(1)]] * 3
            with (
                patch("app.FrameSource") as source,
                patch("app.open_models", return_value=(detector, encoder)),
                patch("src.app_config.Settings.identities", return_value=("encoder", "config")),
                patch("builtins.print"),
            ):
                source.return_value.is_live = False
                source.return_value.__iter__.return_value = [Frame(image, i, i, i * 0.5) for i in range(3)]
                self.assertEqual(calibrate(args, load_settings(config), gallery), 0)

            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(
                [(row["category"], row["detected_faces"]) for row in rows[:2]],
                [("no_face", 0), ("multiple_faces", 2)],
            )
            summary = rows[-1]
            self.assertEqual(summary["counts"]["no_face"], 1)
            self.assertEqual(summary["counts"]["multiple_faces"], 1)
            self.assertEqual((summary["sampled"], summary["usable"], summary["tau"]), (6, 4, 0.5))

    def test_enrollment_alone_names_people_with_the_default_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "app.toml"
            config.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
            settings = load_settings(config)
            self.assertEqual(settings.default_tau, DEFAULT_TAU)
            gallery = Gallery(root)
            self.assertEqual(threshold_state(settings, gallery.snapshot(), "config"), (None, "empty"))
            gallery.enroll("A", [axis(0)] * 5, "encoder")
            snapshot = gallery.snapshot()
            tau, state = threshold_state(settings, snapshot, "config")
            self.assertEqual((tau, state), (DEFAULT_TAU, "default"))
            provisional = identify(*snapshot.match(axis(0)), tau, validated=(state == "verified"))
            self.assertEqual(provisional.state, "provisional")
            self.assertEqual(provisional.name, "A")
            self.assertEqual(provisional.label, "A (default τ)")
            self.assertEqual(
                identify(*snapshot.match(axis(1)), tau, validated=(state == "verified")).label, "Unknown"
            )

            config.write_text('[recognition]\ndefault_tau = 0.3\n', encoding="utf-8")
            self.assertEqual(load_settings(config).default_tau, 0.3)

    def test_identify_distinguishes_provisional_confirmed_and_unknown(self):
        provisional = identify("PersonA", 0.65, DEFAULT_TAU, validated=False)
        self.assertEqual((provisional.state, provisional.name, provisional.label), (
            "provisional", "PersonA", "PersonA (default τ)",
        ))

        confirmed = identify("PersonA", 0.65, 0.55, validated=True)
        self.assertEqual((confirmed.state, confirmed.name, confirmed.label), (
            "confirmed", "PersonA", "PersonA",
        ))

        below_default = identify("PersonA", 0.30, DEFAULT_TAU, validated=False)
        self.assertEqual((below_default.state, below_default.name, below_default.label), (
            "unknown", None, "Unknown",
        ))
        below_validated = identify("PersonA", 0.50, 0.55, validated=True)
        self.assertEqual((below_validated.state, below_validated.name, below_validated.label), (
            "unknown", None, "Unknown",
        ))

        canvas = np.zeros((200, 320, 3), dtype=np.uint8)
        det = Detection(np.array([40, 40, 120, 120], dtype=np.float32), 0.95)
        draw_identity(canvas, det, provisional.label, provisional.state)
        self.assertTrue(np.any(canvas > 0))

    def test_gui_config_flag_does_not_clash_with_command_config(self):
        self.assertIsNone(parse_args([]).command)
        self.assertEqual(parse_args(["--config", "configs/app_pretrained.toml"]).gui_config,
                         Path("configs/app_pretrained.toml"))
        live = parse_args(["live", "--config", "configs/app_pretrained.toml"])
        self.assertEqual(live.config, Path("configs/app_pretrained.toml"))

    def test_gallery_edits_fall_back_to_default_threshold_until_recalibrated(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "app.toml"
            config.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
            gallery = Gallery(root)
            gallery.enroll("A", [axis(0)] * 5, "encoder")
            snapshot = gallery.snapshot()
            fit = choose_threshold([Probe(None, "A", 0.0), Probe("A", "A", 1.0)])
            save_calibration(config, snapshot.version, "config", fit)
            settings = load_settings(config)
            self.assertEqual(threshold_state(settings, snapshot, "config"), (0.5, "verified"))

            # A person enrolled after calibration was never a validation probe: names become provisional.
            gallery.enroll("B", [axis(1)] * 5, "encoder")
            changed = gallery.snapshot()
            threshold, state = threshold_state(settings, changed, "config")
            self.assertEqual((threshold, state), (DEFAULT_TAU, "default"))
            self.assertEqual(identify("B", 0.95, threshold, validated=(state == "verified")).label, "B (default τ)")
            self.assertEqual(threshold_state(settings, changed, "different"), (DEFAULT_TAU, "default"))

            # Recalibrating on the edited gallery validates it again.
            save_calibration(config, changed.version, "config", fit)
            settings = load_settings(config)
            self.assertEqual(threshold_state(settings, changed, "config"), (0.5, "verified"))
            self.assertEqual(config.read_text(encoding="utf-8").count("[identity_calibration]"), 1)

            # Removing a person also leaves the gallery the threshold was validated on.
            gallery.delete("B")
            self.assertEqual(threshold_state(settings, gallery.snapshot(), "config"), (DEFAULT_TAU, "default"))

    def test_mirror_applies_to_the_frame_and_each_aligned_thumbnail(self):
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        frame[1, 1] = (25, 50, 75)
        first = np.zeros((4, 4, 3), dtype=np.uint8)
        first[1, 0] = (40, 80, 120)
        second = np.zeros((4, 4, 3), dtype=np.uint8)
        second[2, 1] = (60, 120, 180)

        for mirror in (False, True):
            with self.subTest(mirror=mirror):
                displayed, _ = prepare_preview(frame, [], mirror, aligned=[first, None, second])
                background = frame[:, ::-1] if mirror else frame
                thumbs = [first[:, ::-1], second[:, ::-1]] if mirror else [first, second]
                np.testing.assert_array_equal(displayed[:8], background[:8])
                np.testing.assert_array_equal(displayed[8:, :8], np.hstack(thumbs))
        np.testing.assert_array_equal(first[1, 0], [40, 80, 120])
        np.testing.assert_array_equal(second[2, 1], [60, 120, 180])

    def test_video_sampling_uses_media_time(self):
        class Video:
            is_live = False

            def __iter__(self):
                image = np.zeros((4, 4, 3), dtype=np.uint8)
                for i in range(61):
                    yield Frame(image, i / 10000, i, i / 20)

        self.assertEqual([frame.index for frame in calibration_frames(Video())], [0, 10, 20, 30, 40, 50, 60])


if __name__ == "__main__":
    unittest.main()
