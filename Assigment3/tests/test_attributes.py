import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import app
from src.alignment import ARCFACE_TEMPLATE
from src.app_config import attribute_id, save_calibration
from src.attributes.models import AgeGenderModel, AgeGenderPrediction, Classification, ExpressionModel
from src.gallery import Gallery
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

            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(detector.detect.call_count, len(rows))
            self.assertEqual(len(rows), len(keys))
            self.assertEqual(encoder.embed_crops.call_count, 2)
            self.assertEqual(load_ages.call_count, 1)
            first, second = rows[0]["faces"]
            self.assertEqual((first["display"], second["display"]), ("A", "Unknown"))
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


if __name__ == "__main__":
    unittest.main()
