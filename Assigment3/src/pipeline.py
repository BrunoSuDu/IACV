"""Run detection once and keep each module's output with its source face."""
from __future__ import annotations

import sys
from collections.abc import Callable
from time import perf_counter
from typing import Generic, Protocol, TypeVar

import cv2
import numpy as np

from .app_config import Settings, attribute_id, load_tight_crop_padding
from .attributes.models import AgeGenderModel, AgeGenderPrediction, Classification, ExpressionModel
from .detection import FaceDetector
from .gallery import GallerySnapshot
from .recognition import ArcFace, IdentityResult, align_faces, identify
from .structures import Detection, FaceResult, Frame

Prediction = TypeVar("Prediction", AgeGenderPrediction, Classification)


class _AttributeModel(Protocol[Prediction]):
    profile: str

    @property
    def device(self) -> str: ...

    @property
    def batch_mode(self) -> str: ...

    def predict(self, image: np.ndarray, detections: list[Detection]) -> list[Prediction | None]: ...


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

    def predict(self, image: np.ndarray, detections: list[Detection]) -> list[Prediction | None]:
        if self.enabled and self.model is not None:
            try:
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
        return {"state": "estimate", "estimate": age, "interval": None, "display": f"~{round(age)}"}
    low, high = round(age - q), round(age + q)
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

    def process(
        self, frame: Frame, *,
        encoder: ArcFace | None = None,
        gallery: GallerySnapshot | None = None,
        tau: float | None = None,
        identity_verified: bool = False,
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
                face.identity = identify(*gallery.match(vector), tau, validated=identity_verified)

        started = perf_counter()
        age_gender = self.age_gender.predict(frame.image, detections)
        if timings_ms is not None:
            timings_ms["age_gender"] = (perf_counter() - started) * 1000
        started = perf_counter()
        expressions = self.expression.predict(frame.image, detections)
        if timings_ms is not None:
            timings_ms["expression"] = (perf_counter() - started) * 1000
        q, tau_gender, tau_expression = self.thresholds()
        for face, attributes, expression in zip(faces, age_gender, expressions, strict=True):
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
