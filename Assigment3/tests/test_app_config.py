import tempfile
import unittest
from pathlib import Path

from src.app_config import load_settings


class SettingsTypeTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "app.toml"

    def load(self, text: str, *, device: str | None = None):
        self.path.write_text(text, encoding="utf-8")
        return load_settings(self.path, device=device)

    def assert_invalid(self, table: str, field: str, literal: str, actual: object):
        with self.assertRaises(ValueError) as raised:
            self.load(f"[{table}]\n{field} = {literal}\n")
        self.assertIn(f"{table}.{field}", str(raised.exception))
        self.assertIn(repr(actual), str(raised.exception))

    def test_enabled_rejects_quoted_false_in_each_module(self):
        for table in ("recognition", "age_gender", "expression"):
            with self.subTest(table=table):
                self.assert_invalid(table, "enabled", '"false"', "false")

    def test_input_size_requires_a_positive_integer(self):
        for literal, actual in (("640.0", 640.0), ("true", True), ("0", 0), ("-1", -1)):
            with self.subTest(literal=literal):
                self.assert_invalid("detection", "input_size", literal, actual)

    def test_detector_thresholds_require_finite_numbers_in_the_unit_interval(self):
        invalid_values = (
            ("-0.01", -0.01), ("1.01", 1.01), ('"0.5"', "0.5"),
            ("true", True), ("inf", float("inf")), ("nan", float("nan")),
        )
        for field in ("score_thresh", "nms_thresh"):
            for literal, actual in invalid_values:
                with self.subTest(field=field, literal=literal):
                    self.assert_invalid("detection", field, literal, actual)

    def test_models_profiles_validation_ids_and_device_are_validated(self):
        for table in ("detection", "recognition", "age_gender", "expression"):
            with self.subTest(table=table, field="model"):
                self.assert_invalid(table, "model", "7", 7)
        for table in ("age_gender", "expression"):
            for field in ("profile", "validation_id"):
                with self.subTest(table=table, field=field):
                    self.assert_invalid(table, field, "7", 7)
        self.assert_invalid("app", "device", '"gpu"', "gpu")
        with self.assertRaisesRegex(ValueError, "app\\.device.*'gpu'"):
            self.load('[app]\ndevice = "gpu"\n', device="cpu")

    def test_other_fields_fail_with_their_names_and_values(self):
        self.assert_invalid("app", "gallery", "false", False)
        self.assert_invalid("age_gender", "q", "false", False)
        self.assert_invalid("identity_calibration", "tau", "1.1", 1.1)
        with self.assertRaisesRegex(ValueError, r"age_gender\.age_group_medians\[1\].*'bad'"):
            self.load('[age_gender]\nage_group_medians = [20, "bad"]\n')
        with self.assertRaisesRegex(ValueError, "expression.*True"):
            self.load("expression = true\n")

    def test_valid_booleans_threshold_boundaries_and_optional_ids(self):
        settings = self.load(
            '[app]\ndevice = "cpu"\n'
            '[detection]\ninput_size = 320\nscore_thresh = 0\nnms_thresh = 1\n'
            '[recognition]\nenabled = false\n'
            '[age_gender]\nenabled = false\nvalidation_id = "validated-age-gender"\n'
            '[expression]\nenabled = false\n',
            device="cuda",
        )
        self.assertIs(settings.identity_enabled, False)
        self.assertIs(settings.age_gender.enabled, False)
        self.assertIs(settings.expression.enabled, False)
        self.assertEqual(settings.input_size, 320)
        self.assertEqual(settings.score_thresh, 0.0)
        self.assertEqual(settings.nms_thresh, 1.0)
        self.assertEqual(settings.device, "cuda")
        self.assertEqual(settings.age_gender.validation_id, "validated-age-gender")
        self.assertIsNone(settings.expression.validation_id)
