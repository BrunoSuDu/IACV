import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from experiments.perf_ab import (
    VARIANTS,
    _parse_pmon_output,
    aggregate_variant_runs,
    build_benchmark_video,
    build_summary_markdown,
    letterbox_frame,
    render_variant_config,
    run_preflight_checks,
)
from src.app_config import DEFAULT_CONFIG, load_settings


class PerfAbTests(unittest.TestCase):
    def test_parse_pmon_separates_compute_and_gui_processes(self):
        sample = (
            "# gpu pid type sm mem enc dec jpg ofa command\n"
            "# Idx # C/G % % % % % % name\n"
            "  0 13524 C+G - - - - - - explorer.exe\n"
            "  0 11424 C+G 0 0 - - - - Antigravity.exe\n"
            "  0 99999 C   42 18 - - - - python.exe\n"
        )
        procs = _parse_pmon_output(sample, self_pid=1234)
        self.assertEqual(len(procs), 3)
        self.assertEqual(procs[2]["type"], "C")
        self.assertEqual(procs[2]["sm_percent"], 42)
        # Own PID is excluded.
        self.assertEqual(len(_parse_pmon_output(sample, self_pid=99999)), 2)

    def test_preflight_checks_reject_battery_high_cpu_or_gpu_compute(self):
        idle_gpu = {
            "gpu_name": "RTX Test", "driver_version": "610.0",
            "gpu_util_percent": 0.0, "gpu_mem_used_mib": 500.0, "gpu_mem_total_mib": 8192.0,
            "gpu_all_processes_count": 2, "gpu_compute_processes": [],
        }
        plugged = SimpleNamespace(percent=100, power_plugged=True)
        unplugged = SimpleNamespace(percent=80, power_plugged=False)

        with (
            patch("experiments.perf_ab.psutil.sensors_battery", return_value=plugged),
            patch("experiments.perf_ab.psutil.cpu_percent", return_value=7.5),
            patch("experiments.perf_ab._query_nvidia_smi", return_value=idle_gpu),
        ):
            env = run_preflight_checks(cpu_sample_seconds=0.01)
            self.assertTrue(env["preflight_passed"])
            self.assertEqual(env["pre_run_cpu_5s_percent"], 7.5)

        with (
            patch("experiments.perf_ab.psutil.sensors_battery", return_value=unplugged),
            patch("experiments.perf_ab.psutil.cpu_percent", return_value=5.0),
            patch("experiments.perf_ab._query_nvidia_smi", return_value=idle_gpu),
            self.assertRaisesRegex(RuntimeError, "battery"),
        ):
            run_preflight_checks(cpu_sample_seconds=0.01)

        with (
            patch("experiments.perf_ab.psutil.sensors_battery", return_value=plugged),
            patch("experiments.perf_ab.psutil.cpu_percent", return_value=22.0),
            patch("experiments.perf_ab._query_nvidia_smi", return_value=idle_gpu),
            self.assertRaisesRegex(RuntimeError, "CPU"),
        ):
            run_preflight_checks(cpu_sample_seconds=0.01)

        busy_gpu = {**idle_gpu, "gpu_compute_processes": [{"command": "python.exe", "pid": 99, "type": "C", "sm_percent": 30}]}
        with (
            patch("experiments.perf_ab.psutil.sensors_battery", return_value=plugged),
            patch("experiments.perf_ab.psutil.cpu_percent", return_value=5.0),
            patch("experiments.perf_ab._query_nvidia_smi", return_value=busy_gpu),
            self.assertRaisesRegex(RuntimeError, "GPU compute"),
        ):
            run_preflight_checks(cpu_sample_seconds=0.01)

    def test_letterbox_and_video_creation_preserve_aspect_ratio_and_frame_count(self):
        img = np.full((886, 1280, 3), 200, dtype=np.uint8)
        canvas = letterbox_frame(img, 1280, 720)
        self.assertEqual(canvas.shape, (720, 1280, 3))
        # Left/right black pillarboxes exist; center is non-zero.
        self.assertTrue(np.all(canvas[:, :50] == 0))
        self.assertTrue(np.all(canvas[:, -50:] == 0))
        self.assertTrue(np.all(canvas[360, 640] == 200))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            img_path = root / "sample.png"
            vid_path = root / "out.mp4"
            cv2.imwrite(str(img_path), img)
            info = build_benchmark_video(img_path, vid_path, frames=5)
            self.assertEqual(info["resolution"], [1280, 720])
            cap = cv2.VideoCapture(str(vid_path))
            count = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                self.assertEqual(frame.shape, (720, 1280, 3))
                count += 1
            cap.release()
            self.assertEqual(count, 5)

    def test_render_variant_configs_produce_valid_settings(self):
        baseline_cal = {
            "age_gender_validation_id": "ag-base-id",
            "q": 15.32,
            "tau_gender": 0.95,
            "expression_validation_id": "ex-base-id",
            "tau_expression": 0.62,
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for code, spec in VARIANTS.items():
                text = render_variant_config(DEFAULT_CONFIG, spec, baseline_cal)
                parsed = tomllib.loads(text)
                cfg_path = root / f"app_{code}.toml"
                cfg_path.write_text(text, encoding="utf-8")
                settings = load_settings(cfg_path)
                self.assertEqual(settings.detector, spec.detector)
                self.assertEqual(settings.input_size, spec.input_size)
                self.assertEqual(settings.device, spec.device)
                if code == "A":
                    self.assertEqual(settings.age_gender.profile, "genderage")
                    self.assertEqual(settings.expression.profile, "ferplus")
                    self.assertEqual(parsed["age_gender"]["validation_id"], "ag-base-id")
                else:
                    self.assertEqual(settings.age_gender.profile, "b2_regression")
                    self.assertEqual(settings.expression.profile, "e1")

    def test_aggregate_and_markdown_summary(self):
        def fake_run(fps: float, det: float, ag: float, ex: float) -> dict[str, object]:
            return {
                "headless_throughput_fps": fps,
                "mean_faces_per_frame": 6.0,
                "end_to_end_latency_ms": {"median": det + ag + ex + 10.0, "p95": det + ag + ex + 12.0},
                "stages_ms": {
                    "read": {"median": 1.0, "p95": 1.2},
                    "detection": {"median": det, "p95": det + 1.0},
                    "alignment_embedding": {"median": 9.0, "p95": 10.0},
                    "age_gender": {"median": ag, "p95": ag + 1.0},
                    "expression": {"median": ex, "p95": ex + 1.0},
                    "draw": {"median": None, "p95": None},
                    "display_latency": {"median": None, "p95": None},
                },
                "resources": {
                    "cpu_percent": {"median": 25.0, "peak": 40.0},
                    "memory_mib": {"median": 800.0, "peak": 850.0},
                    "gpu_percent": {"median": 50.0, "peak": 65.0},
                    "gpu_used_mib": {"median": 1200.0, "peak": 1300.0},
                    "gpu_total_mib": 8192.0,
                },
                "devices": {"detector": "cuda", "encoder": "cuda", "age_gender": "cuda", "expression": "cuda"},
            }

        agg_b = aggregate_variant_runs(VARIANTS["B"], [fake_run(20.0, 10.0, 20.0, 18.0), fake_run(21.0, 10.1, 20.1, 17.9), fake_run(19.5, 10.2, 20.2, 18.1)])
        agg_c = aggregate_variant_runs(VARIANTS["C"], [fake_run(22.0, 10.0, 20.0, 14.0), fake_run(22.5, 10.0, 20.0, 14.2), fake_run(21.5, 10.0, 20.0, 13.8)])
        self.assertAlmostEqual(agg_b["headless_throughput_fps"]["median"], 20.0)
        self.assertAlmostEqual(agg_c["headless_throughput_fps"]["min"], 21.5)
        self.assertAlmostEqual(agg_c["headless_throughput_fps"]["max"], 22.5)
        md = build_summary_markdown({
            "environment": {
                "timestamp": "2026-11-25T16:00:00+00:00", "python_version": "3.11.9", "onnxruntime_version": "1.31.1",
                "gpu_name": "RTX", "driver_version": "610.47", "gpu_util_percent": 0.0, "gpu_compute_processes": [],
                "battery": {"power_plugged": True, "percent": 100.0}, "pre_run_cpu_5s_percent": 5.0,
                "cpu_idle_threshold_percent": 15.0,
            },
            "video": {"source_image": "data/samples/t1.jpg", "source_image_resolution": [1280, 886], "resolution": [1280, 720], "fps": 30.0, "frames": 150},
            "warmup_frames": 30,
            "b_vs_c_output_parity": {"frames_compared": 150, "mismatched_frames": 0},
            "variants": {"B": agg_b, "C": agg_c},
        })
        self.assertIn("headless full-speed throughput on a 6-face still image", md)
        self.assertIn("mismatched frames=0/150", md)


if __name__ == "__main__":
    unittest.main()
