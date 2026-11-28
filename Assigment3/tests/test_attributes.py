import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import app
from src.alignment import ALIGNMENT_VERSION, ARCFACE_TEMPLATE
from src.app_config import DEFAULT_CONFIG, attribute_id, load_settings, save_calibration
from src.attributes.models import (
    EXPRESSION_LABELS,
    GENDER_LABELS,
    AgeGenderModel,
    AgeGenderPrediction,
    Classification,
    ExpressionModel,
)
from src.gallery import Gallery
from src.pipeline import FramePipeline, apparent_age_readout
from src.recognition import EMBEDDING_SIZE, ThresholdFit
from src.structures import Detection, Frame


def make_detection(x: int, y: int = 70) -> Detection:
    return Detection(
        np.array([x, y, x + 112, y + 112], dtype=np.float32),
        0.95,
        ARCFACE_TEMPLATE + np.array([x, y], dtype=np.float32),
    )


def mock_onnx_session(shape, outputs=("logits",)):
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="image", shape=shape, type="tensor(float)")]
    session.get_outputs.return_value = [SimpleNamespace(name=name) for name in outputs]
    session.get_providers.return_value = ["CPUExecutionProvider"]
    return session


def axis(index: int) -> np.ndarray:
    vector = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
    vector[index] = 1.0
    return vector


class AttributeTests(unittest.TestCase):
    def test_genderage_batches_rgb_crops_and_preserves_detection_indices(self):
        session = mock_onnx_session(["N", 3, 96, 96])
        session.run.return_value = [np.array([[0.0, 3.0, 0.27], [3.0, 0.0, 0.51]], dtype=np.float32)]
        image = np.zeros((300, 600, 3), dtype=np.uint8)
        image[:, :300] = (11, 22, 33)
        image[:, 300:] = (44, 55, 66)
        left, right = make_detection(75), make_detection(375)
        invalid = Detection(np.zeros(4, dtype=np.float32), 0.95)
        with tempfile.TemporaryDirectory() as folder, patch("src.attributes.models.create_session", return_value=session):
            weights = Path(folder) / "genderage.onnx"
            weights.touch()
            model = AgeGenderModel(weights, "genderage", device="cpu")
            predictions = model.predict(image, [left, invalid, right])

        session.run.assert_called_once()
        blob = session.run.call_args.args[1]["image"]
        self.assertEqual(blob.shape, (2, 3, 96, 96))
        self.assertEqual(blob.dtype, np.float32)
        np.testing.assert_array_equal(blob[:, :, 48, 48], [[33, 22, 11], [66, 55, 44]])
        self.assertIsNone(predictions[1])
        self.assertEqual([predictions[0].gender.label, predictions[2].gender.label], ["male", "female"])
        self.assertAlmostEqual(predictions[0].age, 27.0, places=4)
        self.assertAlmostEqual(predictions[2].age, 51.0, places=4)

    def test_ferplus_runs_per_face_and_excludes_contempt_before_softmax(self):
        session = mock_onnx_session([1, 1, 64, 64])
        session.run.side_effect = [
            [np.array([[0, 0, 0, 2, 0, 0, 0, 100]], dtype=np.float32)],
            [np.array([[0, 0, 0, 0, 0, 0, 2, 100]], dtype=np.float32)],
        ]
        image = np.full((300, 600, 3), 120, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder, patch("src.attributes.models.create_session", return_value=session):
            weights = Path(folder) / "ferplus.onnx"
            weights.touch()
            model = ExpressionModel(weights, "ferplus", device="cpu")
            predictions = model.predict(image, [make_detection(75), make_detection(375)])

        self.assertEqual(model.batch_mode, "per_face")
        self.assertEqual(session.run.call_count, 2)
        for call in session.run.call_args_list:
            blob = call.args[1]["image"]
            self.assertEqual(blob.shape, (1, 1, 64, 64))
            self.assertEqual(blob.dtype, np.float32)
            np.testing.assert_array_equal(blob, 120)
        self.assertEqual([prediction.label for prediction in predictions], ["sad", "fear"])
        self.assertAlmostEqual(predictions[0].probability, np.exp(2) / (np.exp(2) + 6))

    def test_attribute_signature_changes_with_detector_profile_or_weight_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "weights.onnx"
            weights.write_bytes(b"first weights")
            original = attribute_id(weights, ("genderage",), ("scrfd", 640))
            self.assertNotEqual(original, attribute_id(weights, ("genderage",), ("scrfd", 320)))
            self.assertNotEqual(original, attribute_id(weights, ("b2_regression",), ("scrfd", 640)))
            expression = attribute_id(weights, ("ferplus",), ("scrfd", 640), tight_crop_padding=0.75)
            self.assertNotEqual(expression, attribute_id(weights, ("ferplus",), ("scrfd", 640)))
            self.assertNotEqual(
                expression, attribute_id(weights, ("ferplus",), ("scrfd", 640), tight_crop_padding=1.0)
            )
            weights.write_bytes(b"second weights")
            self.assertNotEqual(original, attribute_id(weights, ("genderage",), ("scrfd", 640)))

    def test_live_maps_attributes_to_faces_and_switches_all_three_modules(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "app.toml"
            config.write_text(
                '[age_gender]\nenabled=true\nq=4.0\ntau_gender=0.8\nvalidation_id="age-config"\n'
                '[expression]\nenabled=true\ntau_expression=0.8\nvalidation_id="expression-config"\n',
                encoding="utf-8",
            )
            gallery = Gallery(root / "gallery")
            gallery.enroll("A", [axis(0)] * 5, "encoder")
            save_calibration(config, gallery.snapshot().version, "identity-config", ThresholdFit(0.0, 1.0, 0.5))
            log = root / "live.jsonl"
            image = np.zeros((420, 760, 3), dtype=np.uint8)
            left, right = make_detection(70), make_detection(450)
            detector = Mock(name="detector", device="cpu")
            detector.name = "synthetic"
            detector.detect.return_value = [left, right]
            encoder = Mock(device="cpu")
            encoder.embed_crops.return_value = [axis(0), axis(1)]
            identity = app.IdentitySession(encoder, "encoder", "identity-config")
            ages = Mock(profile="genderage", device="cpu", batch_mode="batch")
            ages.predict.return_value = [
                AgeGenderPrediction(32.6, Classification("female", 0.9)),
                AgeGenderPrediction(40.4, Classification("male", 0.6)),
            ]
            expressions = Mock(profile="ferplus", device="cpu", batch_mode="per_face")
            expressions.predict.return_value = [Classification("happy", 0.9), None]
            keys = [ord("i"), ord("g"), ord("e"), ord("g"), ord("e"), ord("i"), None]

            with (
                patch("app.FrameSource") as source,
                patch("app.Settings.detector_parts", return_value=()),
                patch("app.open_detector", return_value=detector),
                patch("app.open_identity", return_value=identity),
                patch("src.pipeline.FramePipeline.open_age_gender", return_value=(ages, "age-config")) as load_ages,
                patch("src.pipeline.FramePipeline.open_expression", return_value=(expressions, "different-config")),
                patch("app.show", side_effect=keys),
                patch("app.cv2.destroyAllWindows"),
                patch("app.draw_identity", wraps=app.draw_identity) as overlay,
            ):
                source.return_value.is_live = True
                source.return_value.__iter__.return_value = [Frame(image, i, i) for i in range(len(keys))]
                self.assertEqual(app.main([
                    "live", "--config", str(config), "--gallery", str(root / "gallery"), "--log", str(log)
                ]), 0)

            all_rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(all_rows[0]["type"], "header")
            self.assertEqual(all_rows[0]["source_resolution"], [760, 420])
            self.assertTrue(all_rows[0]["is_camera"])
            rows = all_rows[1:]
            self.assertEqual(detector.detect.call_count, len(rows))
            self.assertEqual(len(rows), len(keys))
            self.assertEqual(
                set(rows[0]["resources"]),
                {"cpu_percent", "memory_bytes", "gpu_percent", "gpu_used", "gpu_total"},
            )
            self.assertEqual(encoder.embed_crops.call_count, 2)
            self.assertEqual(load_ages.call_count, 1)
            first, second = rows[0]["faces"]
            self.assertEqual((first["display"], second["display"]), ("A", "Unknown"))
            self.assertEqual((first["state"], second["state"]), ("confirmed", "unknown"))
            self.assertEqual(first["attributes"]["apparent_age"]["interval"], [29, 37])
            self.assertEqual(second["attributes"]["apparent_age"]["interval"], [36, 44])
            self.assertEqual(first["attributes"]["gender_label"]["state"], "accepted")
            self.assertEqual(second["attributes"]["gender_label"]["state"], "uncertain")
            self.assertEqual(first["attributes"]["facial_expression"]["state"], "uncertain")
            self.assertEqual(second["attributes"]["facial_expression"]["state"], "unavailable")
            self.assertIsNone(rows[0]["attribute_modules"]["expression"]["tau_expression"])
            self.assertEqual(rows[1]["calibration_state"], "disabled")
            self.assertEqual(rows[2]["faces"][0]["attributes"]["apparent_age"]["state"], "disabled")
            self.assertEqual(rows[3]["faces"][0]["attributes"]["facial_expression"]["state"], "disabled")
            self.assertTrue(rows[4]["attribute_modules"]["age_gender"]["enabled"])
            self.assertTrue(rows[5]["attribute_modules"]["expression"]["enabled"])
            self.assertEqual(rows[6]["calibration_state"], "verified")
            first_overlay, second_overlay = overlay.call_args_list[:2]
            self.assertEqual(first_overlay.args[1].box[0], image.shape[1] - 1 - left.box[2])
            self.assertEqual(second_overlay.args[1].box[0], image.shape[1] - 1 - right.box[2])
            self.assertIn("Apparent age 29-37", first_overlay.kwargs["attributes"])
            self.assertIn("Apparent age 36-44", second_overlay.kwargs["attributes"])

    def test_apparent_age_readout_clamps_negative_bounds_to_zero(self):
        infant = apparent_age_readout(1.0, 7.75, enabled=True)
        self.assertEqual(infant["interval"], [0, 9])
        self.assertEqual(infant["display"], "0-9")

        adult = apparent_age_readout(30.0, 7.75, enabled=True)
        self.assertEqual(adult["interval"], [22, 38])
        self.assertEqual(adult["display"], "22-38")

        no_q = apparent_age_readout(-0.6, None, enabled=True)
        self.assertIsNone(no_q["interval"])
        self.assertEqual(no_q["display"], "~0")

    def test_shared_aligned_crop_matches_unshared_onnx_inputs_and_predictions_exactly(self):
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, size=(420, 760, 3), dtype=np.uint8)
        face_a = make_detection(75, 80)
        face_no_kps = Detection(np.array([250, 80, 362, 192], dtype=np.float32), 0.90, None)
        face_b = make_detection(460, 120)
        detections = [face_a, face_no_kps, face_b]

        def make_recording_session(outputs, return_fn):
            recorded: list[np.ndarray] = []
            session = mock_onnx_session(["N", 3, 224, 224], outputs=outputs)

            def run(_output_names, feed):
                blob = next(iter(feed.values()))
                recorded.append(blob.copy())
                return return_fn(blob)

            session.run.side_effect = run
            return session, recorded

        def b2_outputs(blob: np.ndarray):
            n = blob.shape[0]
            ages = np.linspace(24.5, 41.5, n, dtype=np.float32).reshape(n, 1)
            genders = np.tile(np.array([[2.0, -1.0]], dtype=np.float32), (n, 1))
            return [ages, genders]

        def e1_outputs(blob: np.ndarray):
            n = blob.shape[0]
            logits = np.zeros((n, len(EXPRESSION_LABELS)), dtype=np.float32)
            logits[:, 1] = 3.0
            return [logits]

        def run_once(env_value: str):
            b2_sess, b2_inputs = make_recording_session(("age", "gender"), b2_outputs)
            e1_sess, e1_inputs = make_recording_session(("logits",), e1_outputs)
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                b2_w = root / "b2.onnx"
                e1_w = root / "e1.onnx"
                b2_w.write_bytes(b"b2")
                e1_w.write_bytes(b"e1")
                cfg = root / "app.toml"
                cfg.write_text(
                    '[app]\ndevice = "cpu"\n'
                    f'[age_gender]\nenabled = true\nprofile = "b2_regression"\nmodel = "{b2_w.as_posix()}"\n'
                    'validation_id = "ag-ok"\nq = 7.75\ntau_gender = 0.5\n'
                    f'[expression]\nenabled = true\nprofile = "e1"\nmodel = "{e1_w.as_posix()}"\n'
                    'validation_id = "ex-ok"\ntau_expression = 0.48\n',
                    encoding="utf-8",
                )
                settings = load_settings(cfg)
                detector = Mock(device="cpu")
                detector.name = "synthetic"
                detector.detect.return_value = detections
                with (
                    patch("src.attributes.models.create_session", side_effect=[b2_sess, e1_sess]),
                    patch("src.pipeline.attribute_id", side_effect=["ag-ok", "ex-ok"]),
                    patch("src.attributes.models._aligned_imagenet", wraps=AgeGenderModel.__module__ and __import__("src.attributes.models", fromlist=["_aligned_imagenet"])._aligned_imagenet) as crop_spy,
                    patch.dict(os.environ, {"A3_SHARED_ATTR_CROP": env_value}),
                ):
                    pipeline = FramePipeline(detector, settings, (), age_gender=True, expression=True)
                    timings: dict[str, float] = {}
                    faces = pipeline.process(Frame(image, 0.0, 0), timings_ms=timings)
            return faces, b2_inputs, e1_inputs, crop_spy.call_count, timings

        unshared_faces, b2_unshared, e1_unshared, unshared_calls, unshared_timings = run_once("0")
        shared_faces, b2_shared, e1_shared, shared_calls, shared_timings = run_once("1")

        self.assertEqual(len(b2_shared), 1)
        self.assertEqual(len(e1_shared), 1)
        self.assertTrue(np.array_equal(b2_shared[0], b2_unshared[0]))
        self.assertTrue(np.array_equal(e1_shared[0], e1_unshared[0]))
        self.assertTrue(np.array_equal(b2_shared[0], e1_shared[0]))
        self.assertEqual(shared_calls, len(detections))
        self.assertEqual(unshared_calls, 2 * len(detections))
        self.assertEqual(
            [f.attributes for f in shared_faces],
            [f.attributes for f in unshared_faces],
        )
        self.assertEqual(set(shared_timings), set(unshared_timings))
        self.assertIn("age_gender", shared_timings)
        self.assertIn("expression", shared_timings)

    def test_non_aligned_profiles_reject_aligned_tensors_and_keep_signatures_unchanged(self):
        expected_aligned = (
            ALIGNMENT_VERSION, ARCFACE_TEMPLATE.tolist(),
            224, 0.25, "rgb-0-1", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225),
        )
        with tempfile.TemporaryDirectory() as folder:
            w = Path(folder) / "m.onnx"
            w.touch()
            with patch("src.attributes.models.create_session", return_value=mock_onnx_session(["N", 3, 224, 224], ("age", "gender"))):
                b2_reg = AgeGenderModel(w, "b2_regression", device="cpu")
                self.assertEqual(b2_reg.signature(), ("b2_regression", expected_aligned, (), GENDER_LABELS))
                medians = (1.0, 5.0, 16.0, 26.0, 34.0, 44.0, 54.0, 63.0, 79.0)
                b2_grp = AgeGenderModel(w, "b2_groups", medians, device="cpu")
                self.assertEqual(b2_grp.signature(), ("b2_groups", expected_aligned, medians, GENDER_LABELS))
            with patch("src.attributes.models.create_session", return_value=mock_onnx_session(["N", 3, 96, 96])):
                ga = AgeGenderModel(w, "genderage", device="cpu")
                self.assertEqual(
                    ga.signature(),
                    ("genderage", "box-bilinear-black-v1", 96, 1.5, "rgb-0-255", 100, (1, 0), GENDER_LABELS),
                )
                with self.assertRaises(ValueError):
                    ga.predict(np.zeros((100, 100, 3), dtype=np.uint8), [], aligned_tensors=[])
            with patch("src.attributes.models.create_session", return_value=mock_onnx_session(["N", 3, 224, 224])):
                e1 = ExpressionModel(w, "e1", device="cpu")
                self.assertEqual(e1.signature(), ("e1", expected_aligned, EXPRESSION_LABELS))
            with patch("src.attributes.models.create_session", return_value=mock_onnx_session([1, 1, 64, 64])):
                fp = ExpressionModel(w, "ferplus", device="cpu")
                self.assertEqual(
                    fp.signature(),
                    ("ferplus", "box-bilinear-black-v1", 64, "gray-0-255", (0, 1, 3, 2, 6, 5, 4), EXPRESSION_LABELS),
                )
                with self.assertRaises(ValueError):
                    fp.predict(np.zeros((100, 100, 3), dtype=np.uint8), [], aligned_tensors=[])

    def test_default_app_toml_pipeline_thresholds_remain_validated_and_non_none(self):
        settings = load_settings(DEFAULT_CONFIG, device="cpu")
        if not (settings.age_gender.model.is_file() and settings.expression.model.is_file()):
            self.skipTest("Local model weights are not present.")
        b2_sess = mock_onnx_session(["N", 3, 224, 224], ("age", "gender"))
        e1_sess = mock_onnx_session(["N", 3, 224, 224], ("logits",))
        detector = Mock(device="cpu")
        detector.name = settings.detector
        with patch("src.attributes.models.create_session", side_effect=[b2_sess, e1_sess]):
            pipeline = FramePipeline(
                detector, settings, settings.detector_parts(), age_gender=True, expression=True,
            )
            q, tau_gender, tau_expression = pipeline.thresholds()
        self.assertIsNotNone(q)
        self.assertIsNotNone(tau_gender)
        self.assertIsNotNone(tau_expression)
        self.assertEqual(q, settings.age_gender.q)
        self.assertEqual(tau_gender, settings.age_gender.tau_gender)
        self.assertEqual(tau_expression, settings.expression.tau_expression)

    def test_pretrained_app_toml_thresholds_remain_validated(self):
        config = DEFAULT_CONFIG.with_name("app_pretrained.toml")
        settings = load_settings(config, device="cpu")
        self.assertEqual((settings.age_gender.profile, settings.expression.profile), ("genderage", "ferplus"))
        if not (settings.age_gender.model.is_file() and settings.expression.model.is_file()):
            self.skipTest("Local model weights are not present.")
        ga_sess = mock_onnx_session([1, 3, 96, 96])
        fp_sess = mock_onnx_session([1, 1, 64, 64])
        detector = Mock(device="cpu")
        detector.name = settings.detector
        with patch("src.attributes.models.create_session", side_effect=[ga_sess, fp_sess]):
            pipeline = FramePipeline(
                detector, settings, settings.detector_parts(), age_gender=True, expression=True,
            )
            q, tau_gender, tau_expression = pipeline.thresholds()
        self.assertEqual(q, settings.age_gender.q)
        self.assertEqual(tau_gender, settings.age_gender.tau_gender)
        self.assertEqual(tau_expression, settings.expression.tau_expression)

    def test_shared_crop_only_activates_when_both_modules_use_aligned_profiles(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = root / "app.toml"
            cfg.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
            settings = load_settings(cfg)
            detector = Mock(device="cpu")
            detector.name = "synthetic"
            for ag_profile, ex_profile, expected_shared in (
                ("b2_regression", "e1", True),
                ("b2_groups", "e1", True),
                ("genderage", "e1", False),
                ("b2_regression", "ferplus", False),
                ("genderage", "ferplus", False),
            ):
                with self.subTest(ag_profile=ag_profile, ex_profile=ex_profile):
                    ag_mock = Mock(profile=ag_profile, device="cpu", batch_mode="batch")
                    ex_mock = Mock(profile=ex_profile, device="cpu", batch_mode="batch")
                    with (
                        patch("src.pipeline.FramePipeline.open_age_gender", return_value=(ag_mock, "ag")),
                        patch("src.pipeline.FramePipeline.open_expression", return_value=(ex_mock, "ex")),
                    ):
                        pipeline = FramePipeline(detector, settings, (), age_gender=True, expression=True)
                        self.assertEqual(pipeline._uses_shared_aligned_crops(), expected_shared)
                        pipeline.expression.set_enabled(False)
                        self.assertFalse(pipeline._uses_shared_aligned_crops())

    def test_faces_below_min_size_are_shown_unavailable_and_not_analysed(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = Path(folder) / "app.toml"
            cfg.write_text(
                '[app]\ndevice = "cpu"\n[analysis]\nmin_face_px = 32\n'
                '[age_gender]\nenabled=true\nq=4.0\ntau_gender=0.8\nvalidation_id="ag"\n'
                '[expression]\nenabled=true\ntau_expression=0.5\nvalidation_id="ex"\n',
                encoding="utf-8",
            )
            settings = load_settings(cfg)
            self.assertEqual(settings.min_analysis_face_px, 32.0)
            large = make_detection(70)
            small = Detection(np.array([400, 70, 430, 110], dtype=np.float32), 0.9, None)  # 30 x 40 px
            detector = Mock(device="cpu")
            detector.name = "synthetic"
            detector.detect.return_value = [small, large]
            ages = Mock(profile="genderage", device="cpu", batch_mode="batch")
            ages.predict.return_value = [AgeGenderPrediction(30.0, Classification("male", 0.9))]
            expressions = Mock(profile="ferplus", device="cpu", batch_mode="batch")
            expressions.predict.return_value = [Classification("happy", 0.9)]
            with (
                patch("src.pipeline.FramePipeline.open_age_gender", return_value=(ages, "ag")),
                patch("src.pipeline.FramePipeline.open_expression", return_value=(expressions, "ex")),
            ):
                pipeline = FramePipeline(detector, settings, (), age_gender=True, expression=True)
                faces = pipeline.process(Frame(np.zeros((420, 760, 3), np.uint8), 0.0, 0))

            # Only the sufficiently visible face reaches the attribute models.
            self.assertEqual(ages.predict.call_args.args[1], [large])
            self.assertEqual(expressions.predict.call_args.args[1], [large])
            small_face, large_face = faces
            for key in ("apparent_age", "gender_label", "facial_expression"):
                self.assertEqual(small_face.attributes[key]["state"], "unavailable")
                self.assertEqual(small_face.attributes[key]["reason"], "small_face")
                self.assertEqual(small_face.attributes[key]["display"], "unavailable (small face)")
            self.assertEqual(large_face.attributes["apparent_age"]["interval"], [26, 34])
            self.assertEqual(large_face.attributes["gender_label"]["state"], "accepted")
            self.assertEqual(large_face.attributes["facial_expression"]["state"], "accepted")

            pipeline.age_gender.set_enabled(False)
            ages.predict.reset_mock()
            faces = pipeline.process(Frame(np.zeros((420, 760, 3), np.uint8), 0.0, 1))
            self.assertEqual(faces[0].attributes["apparent_age"]["state"], "disabled")
            self.assertEqual(faces[0].attributes["facial_expression"]["state"], "unavailable")
            ages.predict.assert_not_called()

    def test_min_face_px_must_be_a_non_negative_number(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = Path(folder) / "app.toml"
            cfg.write_text('[analysis]\nmin_face_px = -1\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "analysis.min_face_px"):
                load_settings(cfg)
            cfg.write_text("", encoding="utf-8")
            self.assertEqual(load_settings(cfg).min_analysis_face_px, 32.0)


if __name__ == "__main__":
    unittest.main()
