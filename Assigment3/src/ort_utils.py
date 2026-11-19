"""ONNX Runtime session creation with GPU when available and CPU otherwise."""
from __future__ import annotations

import onnxruntime as ort

_dlls_loaded = False


def _preload_cuda_dlls() -> None:
    # onnxruntime-gpu finds the CUDA and cuDNN libraries shipped with the PyTorch
    # wheel only after this call. It is harmless when PyTorch is not installed.
    global _dlls_loaded
    if _dlls_loaded:
        return
    _dlls_loaded = True
    try:
        import torch  # noqa: F401  (loads the CUDA libraries into the process)
        ort.preload_dlls()
    except Exception:
        pass


def create_session(model_path: str, device: str = "auto") -> ort.InferenceSession:
    """device: 'auto' (CUDA if it works, else CPU), 'cuda' or 'cpu'."""
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if device == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        _preload_cuda_dlls()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"CUDA was requested but is not available for {model_path}")
    return session


def session_device(session: ort.InferenceSession) -> str:
    return "cuda" if session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
