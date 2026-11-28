"""Shared PyTorch training utilities, augmentations, and verified dynamic-batch ONNX export."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gpu_normalize(x_uint8_or_float: torch.Tensor) -> torch.Tensor:
    """Convert NCHW uint8 [0,255] or float [0,1] tensor on device to ImageNet-normalized float32."""
    x = x_uint8_or_float.float() / 255.0 if x_uint8_or_float.dtype == torch.uint8 else x_uint8_or_float.float()
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def gpu_augment_and_normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    """Fast GPU batch augmentations matching design spec: hflip (0.5), mild color jitter, +-5% translate/scale."""
    x = x_uint8.float() / 255.0
    b, _, h, w = x.shape
    device = x.device

    # Random horizontal flip (p=0.5)
    flip_mask = torch.rand(b, device=device) < 0.5
    if flip_mask.any():
        x[flip_mask] = torch.flip(x[flip_mask], dims=[3])

    # Mild color jitter: brightness +-15%, contrast +-15%, saturation +-15%
    bright = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 0.30 - 0.15)
    x = (x * bright).clamp(0.0, 1.0)
    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 0.30 - 0.15)
    mean_img = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - mean_img) * contrast + mean_img).clamp(0.0, 1.0)
    sat = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 0.30 - 0.15)
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    x = ((x - gray) * sat + gray).clamp(0.0, 1.0)

    # Random affine: +-5% translation and +-5% scale (0.95..1.05)
    scales = 1.0 / (0.95 + torch.rand(b, device=device) * 0.10)  # inverse scale for grid_sample
    tx = (torch.rand(b, device=device) * 0.10 - 0.05) * 2.0
    ty = (torch.rand(b, device=device) * 0.10 - 0.05) * 2.0
    theta = torch.zeros((b, 2, 3), device=device, dtype=torch.float32)
    theta[:, 0, 0] = scales
    theta[:, 1, 1] = scales
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, size=x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    return gpu_normalize(x)


class ThreadedBatchLoader:
    """In-process multithreaded JPEG batch loader (zero spawned child processes, GIL-free cv2.imdecode)."""

    def __init__(self, items: list, batch_size: int, fetch_fn, *, shuffle: bool = False, threads: int = 4, seed: int = 42):
        self.items = items
        self.batch_size = batch_size
        self.fetch_fn = fetch_fn
        self.shuffle = shuffle
        self.threads = threads
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return (len(self.items) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = np.arange(len(self.items))
        if self.shuffle:
            self._rng.shuffle(indices)
        batches = [indices[i : i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            futures = [pool.submit(self._load_batch, b_idx) for b_idx in batches[:4]]
            next_submit = 4
            for pos in range(len(batches)):
                yield futures[pos].result()
                futures[pos] = None
                if next_submit < len(batches):
                    futures.append(pool.submit(self._load_batch, batches[next_submit]))
                    next_submit += 1

    def _load_batch(self, idxs: np.ndarray):
        samples = [self.fetch_fn(self.items[int(i)]) for i in idxs]
        # Collate tuple of arrays into stacked tensors
        n_fields = len(samples[0])
        cols = []
        for f in range(n_fields):
            vals = [s[f] for s in samples]
            if isinstance(vals[0], np.ndarray):
                cols.append(torch.from_numpy(np.stack(vals)))
            else:
                cols.append(torch.tensor(vals))
        return tuple(cols)


def build_train_transform() -> transforms.Compose:
    """Standard augmentation per implementation_design.md: hflip, mild color jitter, +-5% affine."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transform() -> transforms.Compose:
    """Deterministic RGB [0,1] + ImageNet normalization matching src/attributes/models.py."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def read_rgb(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Could not decode cached crop: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_rgb_chw_uint8(path: Path) -> np.ndarray:
    rgb = read_rgb(path)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def export_and_verify_onnx(
    model: nn.Module,
    onnx_path: Path,
    *,
    output_names: tuple[str, ...],
    input_name: str = "input",
    tolerance: float = 1e-3,
    seed: int = 42,
) -> dict[str, object]:
    """Export a dynamic-batch single-file ONNX model and verify batch=1 and batch=2 parity vs PyTorch."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    dynamic_axes = {input_name: {0: "batch"}}
    for name in output_names:
        dynamic_axes[name] = {0: "batch"}

    # Remove stale sidecar external data if any existed from prior runs
    data_sidecar = onnx_path.with_suffix(onnx_path.suffix + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=[input_name],
            output_names=list(output_names),
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    # Ensure everything is embedded in one self-contained .onnx file and structurally valid
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)
    if data_sidecar.exists():
        onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
        data_sidecar.unlink(missing_ok=True)

    # Verify batch=1 and batch=2 with identical FP32 inputs on CPU ORT vs PyTorch
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    parity: dict[str, dict[str, float]] = {}
    for batch_size in (1, 2):
        x_np = rng.standard_normal((batch_size, 3, 224, 224)).astype(np.float32)
        with torch.no_grad():
            pt_out = model_cpu(torch.from_numpy(x_np))
            if isinstance(pt_out, torch.Tensor):
                pt_list = [pt_out.numpy()]
            else:
                pt_list = [t.numpy() for t in pt_out]
        ort_list = sess.run(list(output_names), {input_name: x_np})
        diffs = {}
        for name, a, b in zip(output_names, pt_list, ort_list, strict=True):
            max_diff = float(np.max(np.abs(a - b)))
            diffs[name] = max_diff
            if not np.isfinite(max_diff) or max_diff >= tolerance:
                raise RuntimeError(
                    f"ONNX parity check failed for {onnx_path.name} batch={batch_size} "
                    f"output={name}: max_abs_diff={max_diff:.6g} >= {tolerance}"
                )
        parity[f"batch_{batch_size}"] = diffs

    return {
        "onnx_path": str(onnx_path),
        "opset": 17,
        "output_names": list(output_names),
        "tolerance": tolerance,
        "parity_max_abs_diff": parity,
        "passed": True,
    }
