"""ONNX Runtime session creation with GPU when available and CPU otherwise."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import onnxruntime as ort

_dlls_loaded = False
_dll_handles: list[object] = []
ORT_ARENA_ENV = "A3_ORT_ARENA"


def ort_arena_mode() -> str:
    """Read A3_ORT_ARENA ('lean' default or 'default' ORT arena settings)."""
    raw = os.environ.get(ORT_ARENA_ENV)
    if raw is None or not raw.strip():
        return "lean"
    mode = raw.strip().lower()
    if mode not in ("lean", "default"):
        raise ValueError(f"{ORT_ARENA_ENV} must be 'lean' or 'default', got {raw!r}")
    return mode


def build_session_config(device: str = "auto") -> tuple[ort.SessionOptions, list[object]]:
    """Build SessionOptions and execution providers according to A3_ORT_ARENA."""
    mode = ort_arena_mode()
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if mode == "lean":
        opts.enable_cpu_mem_arena = False
    if device == "cpu":
        providers: list[object] = ["CPUExecutionProvider"]
    else:
        cuda_provider: object = (
            ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
            if mode == "lean"
            else "CUDAExecutionProvider"
        )
        providers = [cuda_provider, "CPUExecutionProvider"]
    return opts, providers


def _preload_cuda_dlls() -> None:
    # Load CUDA and cuDNN DLLs from the installed PyTorch wheel without importing torch,
    # saving ~450 MB of Windows commit charge and avoiding slow startup.
    global _dlls_loaded
    if _dlls_loaded:
        return
    _dlls_loaded = True
    try:
        spec = importlib.util.find_spec("torch")
        if spec and spec.submodule_search_locations:
            torch_lib = Path(next(iter(spec.submodule_search_locations))) / "lib"
            if torch_lib.is_dir():
                if hasattr(os, "add_dll_directory"):
                    _dll_handles.append(os.add_dll_directory(str(torch_lib)))
                os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
                ort.preload_dlls(directory=str(torch_lib))
                return
        ort.preload_dlls()
    except Exception:
        pass


def create_session(model_path: str, device: str = "auto") -> ort.InferenceSession:
    """device: 'auto' (CUDA if it works, else CPU), 'cuda' or 'cpu'."""
    opts, providers = build_session_config(device)
    if device != "cpu":
        _preload_cuda_dlls()
    session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"CUDA was requested but is not available for {model_path}")
    return session


def session_device(session: ort.InferenceSession) -> str:
    return "cuda" if session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
