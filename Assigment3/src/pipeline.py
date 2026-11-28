"""Run detection once and keep each module's output with its source face."""
from __future__ import annotations

import os
import sys
from collections.abc import Callable
from time import perf_counter
from typing import Generic, Protocol, TypeVar

import cv2
import numpy as np

from .app_config import Settings, attribute_id, load_tight_crop_padding
from .attributes.models import (
    ALIGNED_AGE_GENDER_PROFILES,
    ALIGNED_EXPRESSION_PROFILES,
    AgeGenderModel,
    AgeGenderPrediction,
    Classification,
    ExpressionModel,
    aligned_imagenet_tensors,
)
from .detection import FaceDetector
from .eval.attribute_metrics import age_interval
from .gallery import GallerySnapshot
from .recognition import ArcFace, IdentityResult, align_faces, identify
from .structures import Detection, FaceResult, Frame

Prediction = TypeVar("Prediction", AgeGenderPrediction, Classification)
SHARED_ATTR_CROP_ENV = "A3_SHARED_ATTR_CROP"
SMALL_FACE_REASON = "small_face"


def sufficiently_visible(detection: Detection, min_face_px: float) -> bool:
    """Analyse apparent age, gender label and expression only when the box's shorter side reaches min_face_px."""
    return min(detection.width, detection.height) >= min_face_px


def small_face_readout(kind: str) -> dict[str, object]:
    """Readout for a detected face that is too small for the attribute models (shown, never guessed)."""
    empty = {"estimate": None, "interval": None} if kind == "age" else {"label": None, "probability": None}
    return {"state": "unavailable", **empty, "display": "unavailable (small face)", "reason": SMALL_FACE_REASON}


def _scatter(values: list[Prediction | None], visible: list[bool]) -> list[Prediction | None]:
    """Put predictions made for the visible faces back at their detection indices."""
    if len(values) != sum(visible):
        raise RuntimeError("Attribute predictions do not match the number of analysed faces.")
    remaining = iter(values)
    return [next(remaining) if ok else None for ok in visible]


def shared_attr_crop_enabled() -> bool:
    """Return whether aligned B2/E1 models share one 224x224 crop per face (benchmark toggle)."""
    raw = os.environ.get(SHARED_ATTR_CROP_ENV)
    if raw is None or not raw.strip():
        return True
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{SHARED_ATTR_CROP_ENV} must be 0 or 1, got {raw!r}")


class _AttributeModel(Protocol[Prediction]):
    profile: str

    @property
    def device(self) -> str: ...

    @property
    def batch_mode(self) -> str: ...

    def predict(
        self,
        image: np.ndarray,
        detections: list[Detection],
        aligned_tensors: list[np.ndarray | None] | None = None,
    ) -> list[Prediction | None]: ...


class AttributeModule(Generic[Prediction]):
    def __init__(
        self, name: str, load: Callable[[], tuple[_AttributeModel[Prediction], str]], enabled: bool
    ):
        self.name = name
        self.load = load
        self.model: _AttributeModel[Prediction] | None = None
        self.config_id: str | None = None
        self.error: str | None = None
        self.set_enabled(enabled)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if enabled and self.model is None:
            try:
                self.model, self.config_id = self.load()
                self.error = None
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                self.mark_unavailable(exc)

    def mark_unavailable(self, exc: Exception) -> None:
        self.model = None
        self.config_id = None
        self.error = str(exc)
        print(f"{self.name} unavailable. {exc}", file=sys.stderr)

    def predict(
        self,
        image: np.ndarray,
        detections: list[Detection],
        *,
        aligned_tensors: list[np.ndarray | None] | None = None,
    ) -> list[Prediction | None]:
        if self.enabled and self.model is not None:
            try:
                if aligned_tensors is not None:
                    return self.model.predict(image, detections, aligned_tensors=aligned_tensors)
                return self.model.predict(image, detections)
            except (RuntimeError, cv2.error) as exc:
                self.mark_unavailable(exc)
        return [None] * len(detections)

    def uses_validation(self, validation_id: str | None) -> bool:
        return self.enabled and self.config_id is not None and self.config_id == validation_id

    def metadata(self) -> dict[str, object]:
        active = self.model if self.enabled else None
        return {
            "enabled": self.enabled,
            "available": active is not None,
            "profile": active.profile if active is not None else None,
            "config_id": self.config_id if active is not None else None,
            "device": active.device if active is not None else None,
            "batch_mode": active.batch_mode if active is not None else None,
            "error": self.error if self.enabled else None,
        }


def apparent_age_readout(age: float | None, q: float | None, *, enabled: bool) -> dict[str, object]:
    if not enabled:
        return {"state": "disabled", "estimate": None, "interval": None, "display": None}
    if age is None:
        return {"state": "unavailable", "estimate": None, "interval": None, "display": "unavailable"}
    if q is None:
        return {"state": "estimate", "estimate": age, "interval": None, "display": f"~{max(0, round(age))}"}
    low, high = age_interval(age, q)
    return {"state": "interval", "estimate": age, "interval": [low, high], "display": f"{low}-{high}"}


def classification_readout(
    prediction: Classification | None, tau: float | None, *, enabled: bool
) -> dict[str, object]:
    if not enabled:
        return {"state": "disabled", "label": None, "probability": None, "display": None}
    if prediction is None:
        return {"state": "unavailable", "label": None, "probability": None, "display": "unavailable"}
    accepted = tau is not None and prediction.probability >= tau
    label = prediction.label if accepted else "uncertain"
    return {
        "state": "accepted" if accepted else "uncertain",
        "label": prediction.label,
        "probability": prediction.probability,
        "display": f"{label} ({prediction.probability:.2f})",
    }


class FramePipeline:
    def __init__(
        self, detector: FaceDetector, settings: Settings, detector_parts: tuple[object, ...],
        *, age_gender: bool, expression: bool,
    ):
        self.detector = detector
        self.settings = settings
        self.detector_parts = detector_parts
        self.age_gender = AttributeModule[AgeGenderPrediction](
            "Apparent age and gender label", self.open_age_gender, age_gender
        )
        self.expression = AttributeModule[Classification](
            "Facial expression", self.open_expression, expression
        )

    def open_age_gender(self) -> tuple[AgeGenderModel, str]:
        cfg = self.settings.age_gender
        model = AgeGenderModel(cfg.model, cfg.profile, cfg.age_group_medians, self.settings.device)
        return model, attribute_id(cfg.model, model.signature(), self.detector_parts)

    def open_expression(self) -> tuple[ExpressionModel, str]:
        cfg = self.settings.expression
        padding = load_tight_crop_padding()
        model = ExpressionModel(cfg.model, cfg.profile, self.settings.device)
        return model, attribute_id(
            cfg.model, model.signature(), self.detector_parts, tight_crop_padding=padding
        )

    def thresholds(self) -> tuple[float | None, float | None, float | None]:
        age_gender = self.settings.age_gender
        expression = self.settings.expression
        age_gender_valid = self.age_gender.uses_validation(age_gender.validation_id)
        expression_valid = self.expression.uses_validation(expression.validation_id)
        return (
            age_gender.q if age_gender_valid else None,
            age_gender.tau_gender if age_gender_valid else None,
            expression.tau_expression if expression_valid else None,
        )

    def metadata(self) -> dict[str, dict[str, object]]:
        q, tau_gender, tau_expression = self.thresholds()
        return {
            "age_gender": {**self.age_gender.metadata(), "q": q, "tau_gender": tau_gender},
            "expression": {**self.expression.metadata(), "tau_expression": tau_expression},
        }

    def _uses_shared_aligned_crops(self) -> bool:
        if not shared_attr_crop_enabled():
            return False
        age_model = self.age_gender.model if self.age_gender.enabled else None
        expr_model = self.expression.model if self.expression.enabled else None
        return (
            age_model is not None
            and expr_model is not None
            and age_model.profile in ALIGNED_AGE_GENDER_PROFILES
            and expr_model.profile in ALIGNED_EXPRESSION_PROFILES
        )

    def process(
        self, frame: Frame, *,
        encoder: ArcFace | None = None,
        gallery: GallerySnapshot | None = None,
        tau: float | None = None,
        identity_validated: bool = False,
        show_aligned: bool = False,
        timings_ms: dict[str, float] | None = None,
    ) -> list[FaceResult]:
        started = perf_counter()
        detections = self.detector.detect(frame.image)
        if timings_ms is not None:
            timings_ms["detection"] = (perf_counter() - started) * 1000
        faces = [FaceResult(detection) for detection in detections]

        started = perf_counter()
        has_templates = encoder is not None and gallery is not None and bool(gallery.names)
        crops = align_faces(frame.image, detections) if has_templates or show_aligned else [None] * len(faces)
        embeddings = encoder.embed_crops(crops) if has_templates and encoder is not None else [None] * len(faces)
        if timings_ms is not None:
            timings_ms["alignment_embedding"] = (perf_counter() - started) * 1000
        for face, crop, vector in zip(faces, crops, embeddings, strict=True):
            face.aligned = crop
            if encoder is not None and gallery is not None:
                face.embedding_valid = (vector is not None) if has_templates else None
                face.identity = identify(*gallery.match(vector), tau, validated=identity_validated)

        # Attributes are estimated only for sufficiently visible faces; smaller ones are shown as unavailable.
        visible = [sufficiently_visible(det, self.settings.min_analysis_face_px) for det in detections]
        analysed = [det for det, ok in zip(detections, visible, strict=True) if ok]

        # Share one 224x224 aligned crop per face when both B2 and E1 are active.
        # Crop time is credited to the first consumer (age_gender) so stage sums remain consistent.
        if self._uses_shared_aligned_crops():
            started = perf_counter()
            try:
                shared_tensors: list[np.ndarray | None] | None = aligned_imagenet_tensors(frame.image, analysed)
            except cv2.error as exc:
                self.age_gender.mark_unavailable(exc)
                self.expression.mark_unavailable(exc)
                shared_tensors = None
                age_gender: list[AgeGenderPrediction | None] = [None] * len(analysed)
            else:
                age_gender = self.age_gender.predict(frame.image, analysed, aligned_tensors=shared_tensors)
            if timings_ms is not None:
                timings_ms["age_gender"] = (perf_counter() - started) * 1000
            started = perf_counter()
            expressions = (
                self.expression.predict(frame.image, analysed, aligned_tensors=shared_tensors)
                if shared_tensors is not None
                else [None] * len(analysed)
            )
            if timings_ms is not None:
                timings_ms["expression"] = (perf_counter() - started) * 1000
        else:
            started = perf_counter()
            age_gender = self.age_gender.predict(frame.image, analysed)
            if timings_ms is not None:
                timings_ms["age_gender"] = (perf_counter() - started) * 1000
            started = perf_counter()
            expressions = self.expression.predict(frame.image, analysed)
            if timings_ms is not None:
                timings_ms["expression"] = (perf_counter() - started) * 1000
        age_gender = _scatter(age_gender, visible)
        expressions = _scatter(expressions, visible)
        q, tau_gender, tau_expression = self.thresholds()
        for face, ok, attributes, expression in zip(faces, visible, age_gender, expressions, strict=True):
            if not ok:
                face.attributes = {
                    "apparent_age": small_face_readout("age") if self.age_gender.enabled
                    else apparent_age_readout(None, q, enabled=False),
                    "gender_label": small_face_readout("label") if self.age_gender.enabled
                    else classification_readout(None, tau_gender, enabled=False),
                    "facial_expression": small_face_readout("label") if self.expression.enabled
                    else classification_readout(None, tau_expression, enabled=False),
                }
                continue
            face.attributes = {
                "apparent_age": apparent_age_readout(
                    attributes.age if attributes is not None else None, q, enabled=self.age_gender.enabled
                ),
                "gender_label": classification_readout(
                    attributes.gender if attributes is not None else None, tau_gender, enabled=self.age_gender.enabled
                ),
                "facial_expression": classification_readout(
                    expression, tau_expression, enabled=self.expression.enabled
                ),
            }
        return faces
