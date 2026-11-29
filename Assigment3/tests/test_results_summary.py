import json
import tempfile
import unittest
from pathlib import Path

from experiments.make_results_summary import build_summary


class ResultsSummaryTests(unittest.TestCase):
    def test_generates_detection_table_and_handles_missing_files_gracefully(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            d1_dir = root / "D1"
            d1_dir.mkdir(parents=True)
            (d1_dir / "metrics.json").write_text(json.dumps({
                "detectors": {
                    "scrfd_10g": {
                        "device": "cuda",
                        "ap": {"easy": 0.948459, "medium": 0.934614, "hard": 0.812751},
                        "max_recall": {"easy": 0.9836, "medium": 0.9754, "hard": 0.8776},
                    },
                },
                "reference_parity_check": {
                    "detector": "scrfd_10g",
                    "passed": True,
                    "max_abs_diff": 0.0,
                },
            }), encoding="utf-8")

            md = build_summary(root)
            self.assertIn("`scrfd_10g`", md)
            self.assertIn("0.9485", md)
            self.assertIn("0.9346", md)
            self.assertIn("0.8128", md)
            self.assertIn("results/D1/metrics.json", md)
            # Missing sections must report missing rather than raising.
            self.assertIn("Result files missing.", md)

    def test_generates_perf_ab_section_when_present(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ab_dir = root / "perf_ab"
            ab_dir.mkdir(parents=True)
            (ab_dir / "metrics.json").write_text(json.dumps({
                "environment": {
                    "gpu_name": "RTX Test", "driver_version": "610.47", "onnxruntime_version": "1.31.1",
                    "battery": {"power_plugged": True}, "pre_run_cpu_5s_percent": 6.3,
                    "gpu_util_percent": 1.0, "gpu_compute_processes": [],
                },
                "video": {"source_image": "data/samples/t1.jpg", "resolution": [1280, 720], "fps": 30.0, "frames": 150},
                "warmup_frames": 30,
                "b_vs_c_output_parity": {"frames_compared": 150, "mismatched_frames": 0},
                "variants": {
                    "C": {
                        "name": "B2+E1 shared",
                        "devices": {"detector": "cuda", "encoder": "cuda", "age_gender": "cuda", "expression": "cuda"},
                        "headless_throughput_fps": {"median": 34.86, "min": 34.49, "max": 34.86},
                        "end_to_end_latency_ms": {"median": 27.92, "p95": 28.80},
                        "stages_ms": {
                            "detection": {"median": 10.67, "p95": 11.07},
                            "alignment_embedding": {"median": 3.91, "p95": 4.25},
                            "age_gender": {"median": 7.29, "p95": 7.74},
                            "expression": {"median": 4.39, "p95": 4.72},
                        },
                        "resources": {
                            "memory_mib": {"median": 1212.5},
                            "gpu_used_mib": {"median": 1510.8},
                        },
                    },
                },
            }), encoding="utf-8")

            md = build_summary(root)
            self.assertIn("Performance Comparison (Same-Session A/B)", md)
            self.assertIn("34.86", md)
            self.assertIn("0/150", md)
            self.assertIn("results/perf_ab/metrics.json", md)

    def test_app_validation_reports_the_gender_threshold_bound_in_app_toml(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "v2" / "utkface_b2").mkdir(parents=True)
            (root / "v2" / "utkface_b2" / "metrics.json").write_text(json.dumps({
                "samples": 3430, "detection": {"matched": 3210},
                "model": {"profile": "b2_regression", "weights": "b2_regression.onnx"},
                "age": {"mae": 4.83, "q": 7.75},
                "gender": {"tau": 0.5035, "accepted": 3210, "valid": 3210, "accepted_errors": 159, "macro_f1": 0.9504},
            }), encoding="utf-8")
            (root / "threshold_sensitivity").mkdir()
            (root / "threshold_sensitivity" / "metrics.json").write_text(json.dumps({"sensitivity": {
                "B_gender_error_target": [
                    {"target_error_rate": 0.03, "found": True, "tau_g_val": 0.98908, "val_accepted": 2972,
                     "val_total": 3210, "val_acceptance_rate": 0.9259, "val_accepted_error_rate": 0.0299},
                ],
            }}), encoding="utf-8")

            md = build_summary(root)
            self.assertIn("`τ_g=0.9891` (accepted error rate ≤3%)", md)
            self.assertIn("gender accepted 2972/3210", md)
            self.assertIn("collapsed to 0.5035", md)
            self.assertIn("results/threshold_sensitivity/metrics.json", md)
            self.assertNotIn("S1–S3", md)


if __name__ == "__main__":
    unittest.main()
