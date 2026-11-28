import os
import unittest
from unittest.mock import Mock, patch

from src.ort_utils import ORT_ARENA_ENV, build_session_config, create_session, ort_arena_mode


class OrtArenaConfigTests(unittest.TestCase):
    def test_arena_mode_defaults_to_lean_and_switches_to_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ORT_ARENA_ENV, None)
            self.assertEqual(ort_arena_mode(), "lean")
            lean_opts, lean_providers = build_session_config("auto")

        with patch.dict(os.environ, {ORT_ARENA_ENV: "lean"}):
            self.assertEqual(ort_arena_mode(), "lean")
            explicit_lean_opts, explicit_lean_providers = build_session_config("auto")

        with patch.dict(os.environ, {ORT_ARENA_ENV: "default"}):
            self.assertEqual(ort_arena_mode(), "default")
            default_opts, default_providers = build_session_config("auto")

        self.assertFalse(lean_opts.enable_cpu_mem_arena)
        self.assertFalse(explicit_lean_opts.enable_cpu_mem_arena)
        self.assertTrue(default_opts.enable_cpu_mem_arena)
        self.assertNotEqual(lean_opts.enable_cpu_mem_arena, default_opts.enable_cpu_mem_arena)

        self.assertEqual(
            lean_providers,
            [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"],
        )
        self.assertEqual(explicit_lean_providers, lean_providers)
        self.assertEqual(default_providers, ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertNotEqual(lean_providers, default_providers)

    def test_create_session_passes_mode_specific_options_and_rejects_invalid_value(self):
        fake_session = Mock()
        fake_session.get_providers.return_value = ["CPUExecutionProvider"]

        with (
            patch("src.ort_utils._preload_cuda_dlls"),
            patch("src.ort_utils.ort.InferenceSession", return_value=fake_session) as mock_ctor,
        ):
            with patch.dict(os.environ, {ORT_ARENA_ENV: "lean"}):
                create_session("dummy.onnx", device="auto")
            lean_call = mock_ctor.call_args

            with patch.dict(os.environ, {ORT_ARENA_ENV: "default"}):
                create_session("dummy.onnx", device="auto")
            default_call = mock_ctor.call_args

        self.assertFalse(lean_call.kwargs["sess_options"].enable_cpu_mem_arena)
        self.assertTrue(default_call.kwargs["sess_options"].enable_cpu_mem_arena)
        self.assertNotEqual(lean_call.kwargs["providers"], default_call.kwargs["providers"])

        with patch.dict(os.environ, {ORT_ARENA_ENV: "invalid_mode"}):
            with self.assertRaises(ValueError):
                build_session_config("cpu")


if __name__ == "__main__":
    unittest.main()
