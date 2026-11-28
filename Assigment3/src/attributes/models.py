"""ONNX inference and model-specific preprocessing for facial attributes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .. import alignment
from ..ort_utils import create_session, session_device
from ..structures import Detection

GENDER_LABELS = ("male", "female")
EXPRESSION_LABELS = ("neutral", "happy", "sad", "surprise", "fear", "disgust", "anger")
_FERPLUS_ORDER = (0, 1, 3, 2, 6, 5, 4)
_GENDERAGE_ORDER = (1, 0)
_GENDERAGE_SIZE = 96
_GENDERAGE_MARGIN = 1.5
_FERPLUS_SIZE = 64
_ALIGNED_SIZE = 224
_ALIGNED_MARGIN = 0.25
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_MEAN = np.asarray(_IMAGENET_MEAN, dtype=np.float32)[:, None, None]
_STD = np.asarray(_IMAGENET_STD, dtype=np.float32)[:, None, None]
_AGE_GROUPS = 9
ALIGNED_AGE_GENDER_PROFILES = ("b2_regression", "b2_groups")
ALIGNED_EXPRESSION_PROFILES = ("e1",)


@dataclass(frozen=True)
class Classification:
    label: str
    probability: float


@dataclass(frozen=True)
class AgeGenderPrediction:
    age: float | None
    gender: Classification | None


def square_box_crop(
    image: np.ndarray, detection: Detection, size: int, expansion: float = 1.0
) -> np.ndarray | None:
    """Sample a square about the detection centre with black padding."""
    box = detection.box
    if not np.isfinite(box).all():
        return None
    x1, y1, x2, y2 = (float(value) for value in box)
    if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= image.shape[1] or y1 >= image.shape[0]:
        return None
    scale = size / (max(x2 - x1, y2 - y1) * expansion)
    matrix = np.array([
        [scale, 0, size / 2 - (x1 + x2) / 2 * scale],
        [0, scale, size / 2 - (y1 + y2) / 2 * scale],
    ], dtype=np.float64)
    return cv2.warpAffine(
        image, matrix, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def _rgb_chw(crop: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)


def _aligned_imagenet(image: np.ndarray, detection: Detection) -> np.ndarray | None:
    landmarks = detection.landmarks
    if landmarks is None or not np.isfinite(landmarks).all():
        return None
    try:
        crop = alignment.align_face(image, landmarks, size=_ALIGNED_SIZE, margin=_ALIGNED_MARGIN)
    except (ValueError, np.linalg.LinAlgError):
        return None
    return (_rgb_chw(crop) / np.float32(255) - _MEAN) / _STD


def aligned_imagenet_tensors(image: np.ndarray, detections: list[Detection]) -> list[np.ndarray | None]:
    """Compute 224x224 5-point aligned ImageNet tensors once per face for shared attribute models."""
    return [_aligned_imagenet(image, det) for det in detections]


def _aligned_profile() -> tuple[object, ...]:
    return (
        alignment.ALIGNMENT_VERSION, alignment.ARCFACE_TEMPLATE.tolist(),
        _ALIGNED_SIZE, _ALIGNED_MARGIN, "rgb-0-1", _IMAGENET_MEAN, _IMAGENET_STD,
    )


def _top_class(logits: np.ndarray, labels: tuple[str, ...]) -> Classification | None:
    if not np.isfinite(logits).all():
        return None
    weights = np.exp(logits.astype(np.float64) - float(np.max(logits)))
    index = int(np.argmax(weights))
    return Classification(labels[index], float(weights[index] / weights.sum()))


class _AttributeSession:
    def __init__(
        self, path: Path, device: str, input_chw: tuple[int, int, int],
        output_names: tuple[str, ...] | None = None,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Model weights not found: {path}. See README, 'Model acquisition'.")
        self.path = path
        try:
            self.session = create_session(str(path), device)
        except Exception as exc:
            raise RuntimeError(f"Could not load {path.name}: {exc}") from exc
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"{path.name} must have one image input.")
        model_input = inputs[0]
        shape = model_input.shape
        if model_input.type != "tensor(float)" or shape is None or len(shape) != 4 or any(
            isinstance(size, int) and size != expected for size, expected in zip(shape[1:], input_chw, strict=True)
        ):
            raise ValueError(f"{path.name} must take NCHW float32 input with CHW {input_chw}.")
        if isinstance(shape[0], int) and shape[0] != 1:
            raise ValueError(f"{path.name} must support dynamic batches or have a fixed batch of 1.")
        self.input_name = model_input.name
        self.per_face = shape[0] == 1
        available = [output.name for output in self.session.get_outputs()]
        if output_names is None:
            if len(available) != 1:
                raise ValueError(f"{path.name} must have one output.")
            self.output_names = available
        else:
            if not set(output_names).issubset(available):
                raise ValueError(f"{path.name} must have outputs named {', '.join(output_names)}.")
            self.output_names = list(output_names)
        self.device = session_device(self.session)

    def infer(self, tensors: list[np.ndarray | None]) -> list[tuple[np.ndarray, ...] | None]:
        results: list[tuple[np.ndarray, ...] | None] = [None] * len(tensors)
        usable = [(index, tensor) for index, tensor in enumerate(tensors) if tensor is not None]
        if not usable:
            return results
        step = 1 if self.per_face else len(usable)
        for start in range(0, len(usable), step):
            batch = usable[start:start + step]
            inputs = np.stack([tensor for _, tensor in batch])
            try:
                outputs = self.session.run(self.output_names, {self.input_name: inputs})
            except Exception as exc:
                raise RuntimeError(f"Inference failed for {self.path.name}: {exc}") from exc
            if any(output.ndim == 0 or output.shape[0] != len(batch) for output in outputs):
                raise RuntimeError(f"{self.path.name} returned an output with the wrong batch size.")
            for row, (index, _) in enumerate(batch):
                results[index] = tuple(output[row] for output in outputs)
        return results


class AgeGenderModel:
    def __init__(self, path: Path, profile: str, medians: tuple[float, ...] = (), device: str = "auto"):
        self.profile = profile
        self.medians = medians
        if profile == "genderage":
            self.model = _AttributeSession(path, device, (3, _GENDERAGE_SIZE, _GENDERAGE_SIZE))
        elif profile in ("b2_regression", "b2_groups"):
            if profile == "b2_groups" and (len(medians) != _AGE_GROUPS or not np.isfinite(medians).all()):
                raise ValueError("b2_groups needs nine finite training age-group medians.")
            self.model = _AttributeSession(path, device, (3, _ALIGNED_SIZE, _ALIGNED_SIZE), ("age", "gender"))
        else:
            raise ValueError(f"Unknown age/gender ONNX profile {profile!r}.")

    @property
    def device(self) -> str:
        return self.model.device

    @property
    def batch_mode(self) -> str:
        return "per_face" if self.model.per_face else "batch"

    def signature(self) -> tuple[object, ...]:
        if self.profile == "genderage":
            return (self.profile, "box-bilinear-black-v1", _GENDERAGE_SIZE, _GENDERAGE_MARGIN,
                    "rgb-0-255", 100, _GENDERAGE_ORDER, GENDER_LABELS)
        medians = self.medians if self.profile == "b2_groups" else ()
        return (self.profile, _aligned_profile(), medians, GENDER_LABELS)

    def predict(
        self,
        image: np.ndarray,
        detections: list[Detection],
        aligned_tensors: list[np.ndarray | None] | None = None,
    ) -> list[AgeGenderPrediction | None]:
        if self.profile == "genderage":
            if aligned_tensors is not None:
                raise ValueError("aligned_tensors is only supported for aligned B2 profiles.")
            crops = [square_box_crop(image, det, _GENDERAGE_SIZE, _GENDERAGE_MARGIN) for det in detections]
            tensors = [_rgb_chw(crop) if crop is not None else None for crop in crops]
        elif aligned_tensors is not None:
            if len(aligned_tensors) != len(detections):
                raise ValueError("aligned_tensors length must match detections length.")
            tensors = aligned_tensors
        else:
            tensors = aligned_imagenet_tensors(image, detections)

        results = []
        for output in self.model.infer(tensors):
            if output is None:
                results.append(None)
                continue
            if self.profile == "genderage":
                row = np.asarray(output[0]).reshape(-1)
                if row.size != 3:
                    raise RuntimeError("genderage must return two gender logits and one age prediction per face.")
                value = float(row[2]) * 100
                gender_logits = row[list(_GENDERAGE_ORDER)]
            else:
                ages, gender_logits = (np.asarray(head).reshape(-1) for head in output)
                expected = _AGE_GROUPS if self.profile == "b2_groups" else 1
                if ages.size != expected or gender_logits.size != 2:
                    raise RuntimeError("B2 age or gender output has the wrong number of values per face.")
                if self.profile == "b2_groups":
                    value = self.medians[int(np.argmax(ages))] if np.isfinite(ages).all() else np.nan
                else:
                    value = float(ages[0])
            age = float(value) if np.isfinite(value) else None
            results.append(AgeGenderPrediction(age, _top_class(gender_logits, GENDER_LABELS)))
        return results


class ExpressionModel:
    def __init__(self, path: Path, profile: str, device: str = "auto"):
        self.profile = profile
        if profile == "ferplus":
            self.model = _AttributeSession(path, device, (1, _FERPLUS_SIZE, _FERPLUS_SIZE))
        elif profile == "e1":
            self.model = _AttributeSession(path, device, (3, _ALIGNED_SIZE, _ALIGNED_SIZE))
        else:
            raise ValueError(f"Unknown facial-expression ONNX profile {profile!r}.")

    @property
    def device(self) -> str:
        return self.model.device

    @property
    def batch_mode(self) -> str:
        return "per_face" if self.model.per_face else "batch"

    def signature(self) -> tuple[object, ...]:
        if self.profile == "ferplus":
            return (self.profile, "box-bilinear-black-v1", _FERPLUS_SIZE, "gray-0-255",
                    _FERPLUS_ORDER, EXPRESSION_LABELS)
        return (self.profile, _aligned_profile(), EXPRESSION_LABELS)

    def predict(
        self,
        image: np.ndarray,
        detections: list[Detection],
        aligned_tensors: list[np.ndarray | None] | None = None,
    ) -> list[Classification | None]:
        if self.profile == "ferplus":
            if aligned_tensors is not None:
                raise ValueError("aligned_tensors is only supported for the aligned e1 profile.")
            crops = [square_box_crop(image, det, _FERPLUS_SIZE) for det in detections]
            tensors = [
                cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[None].astype(np.float32) if crop is not None else None
                for crop in crops
            ]
        elif aligned_tensors is not None:
            if len(aligned_tensors) != len(detections):
                raise ValueError("aligned_tensors length must match detections length.")
            tensors = aligned_tensors
        else:
            tensors = aligned_imagenet_tensors(image, detections)
        results = []
        expected = 8 if self.profile == "ferplus" else len(EXPRESSION_LABELS)
        for output in self.model.infer(tensors):
            if output is None:
                results.append(None)
                continue
            logits = np.asarray(output[0]).reshape(-1)
            if logits.size != expected:
                raise RuntimeError(f"{self.profile} must return {expected} logits per face.")
            if self.profile == "ferplus":
                logits = logits[list(_FERPLUS_ORDER)]
            results.append(_top_class(logits, EXPRESSION_LABELS))
        return results
