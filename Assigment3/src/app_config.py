"""Load local model settings and keep display calibration tied to inference settings."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from sys import float_info
from typing import TypeVar, cast

from .data.face_inputs import TIGHT_CROP_ADAPTATION, TIGHT_CROP_PADDING_RATIOS
from .detection import DEFAULT_INPUT_SIZE, detector_model_path, detector_profile
from .gallery import MATCHING_VERSION
from .recognition import DEFAULT_TAU, ThresholdFit, embedding_profile

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "app.toml"
ATTRIBUTE_CROP_CONFIG = PROJECT_DIR / "configs" / "attribute_crop.toml"
# A face is "sufficiently visible" for apparent age, gender label and expression when the
# shorter side of its detection box is at least this many pixels. 32 px is the WIDER FACE
# height-bin edge above which SCRFD-10G recall rises from 0.63 to 0.86 (results/D3).
DEFAULT_MIN_ANALYSIS_FACE_PX = 32.0
_CALIBRATION_BLOCK = re.compile(
    r"(?ms)^# BEGIN identity calibration\n.*?^# END identity calibration\n?"
)
_T = TypeVar("_T")


@dataclass(frozen=True)
class Calibration:
    tau: float
    gallery_version: str
    config_id: str


@dataclass(frozen=True)
class AgeGenderSettings:
    enabled: bool
    model: Path
    profile: str
    age_group_medians: tuple[float, ...]
    validation_id: str | None
    q: float | None
    tau_gender: float | None


@dataclass(frozen=True)
class ExpressionSettings:
    enabled: bool
    model: Path
    profile: str
    validation_id: str | None
    tau_expression: float | None


@dataclass(frozen=True)
class Settings:
    path: Path
    gallery: Path
    detector: str
    input_size: int
    score_thresh: float
    nms_thresh: float
    model: Path
    device: str
    default_tau: float
    calibration: Calibration | None
    identity_enabled: bool
    age_gender: AgeGenderSettings
    expression: ExpressionSettings
    min_analysis_face_px: float = DEFAULT_MIN_ANALYSIS_FACE_PX

    def detector_parts(self) -> tuple[object, ...]:
        return (
            self.detector, self.input_size, self.score_thresh, self.nms_thresh,
            _model_digest(detector_model_path(self.detector)), _fingerprint(detector_profile(self.detector)),
        )

    def identities(self, *, detector_parts: tuple[object, ...] | None = None) -> tuple[str, str]:
        """Return identifiers for embedding compatibility and threshold calibration."""
        if detector_parts is None:
            detector_parts = self.detector_parts()
        encoder_weights = _model_digest(self.model)
        encoder_profile_id = _fingerprint(embedding_profile())
        encoder_id = _fingerprint(encoder_weights, encoder_profile_id)
        config_id = _fingerprint(encoder_id, *detector_parts, MATCHING_VERSION)
        return encoder_id, config_id


def detector_id(detector_parts: tuple[object, ...]) -> str:
    return _fingerprint(*detector_parts)


def attribute_id(
    model: Path, profile: tuple[object, ...], detector_parts: tuple[object, ...],
    *, tight_crop_padding: float | None = None,
) -> str:
    if tight_crop_padding is not None:
        profile = (*profile, (TIGHT_CROP_ADAPTATION, tight_crop_padding))
    return _fingerprint(_model_digest(model), profile, *detector_parts)


def load_tight_crop_padding(path: Path = ATTRIBUTE_CROP_CONFIG) -> float:
    with path.open("rb") as stream:
        adaptation = tomllib.load(stream).get("input_adaptation", {})
    ratio = adaptation.get("tight_crop_padding_ratio") if isinstance(adaptation, dict) else None
    if type(ratio) not in (int, float) or ratio not in TIGHT_CROP_PADDING_RATIOS:
        raise ValueError(
            f"{path}: input_adaptation.tight_crop_padding_ratio must be one of {TIGHT_CROP_PADDING_RATIOS}."
        )
    return float(ratio)


def _model_digest(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Model weights not found: {path}. See README, 'Model acquisition'."
        ) from None


def _fingerprint(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts).encode("ascii")).hexdigest()


def _expect_type(value: object, name: str, expected: type[_T]) -> _T:
    if type(value) is not expected:
        raise ValueError(f"{name} must be {expected.__name__}, got {value!r}")
    return cast(_T, value)


def _number(value: object, name: str, minimum: float = 0, maximum: float = float_info.max) -> float:
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a finite number in [{minimum}, {maximum}], got {value!r}")
    return float(value)


def _optional_number(value: object, name: str, maximum: float = float_info.max) -> float | None:
    return None if value is None else _number(value, name, maximum=maximum)


def _validation_id(value: object, name: str) -> str | None:
    return None if value is None else _expect_type(value, name, str)


def _device(value: object, name: str) -> str:
    value = _expect_type(value, name, str)
    if value not in ("auto", "cpu", "cuda"):
        raise ValueError(f"{name} must be auto, cpu or cuda, got {value!r}")
    return value


def load_settings(path: Path, device: str | None = None, gallery: Path | None = None) -> Settings:
    path = path.resolve()
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    app = _expect_type(data.get("app", {}), "app", dict)
    detection = _expect_type(data.get("detection", {}), "detection", dict)
    recognition = _expect_type(data.get("recognition", {}), "recognition", dict)
    age_gender = _expect_type(data.get("age_gender", {}), "age_gender", dict)
    expression = _expect_type(data.get("expression", {}), "expression", dict)
    analysis = _expect_type(data.get("analysis", {}), "analysis", dict)
    calibration = None
    if "identity_calibration" in data:
        identity = _expect_type(data["identity_calibration"], "identity_calibration", dict)
        calibration = Calibration(
            tau=_number(identity.get("tau"), "identity_calibration.tau", -1, 1),
            gallery_version=_expect_type(identity.get("gallery_version"), "identity_calibration.gallery_version", str),
            config_id=_expect_type(identity.get("config_id"), "identity_calibration.config_id", str),
        )
    input_size = _expect_type(detection.get("input_size", DEFAULT_INPUT_SIZE), "detection.input_size", int)
    if input_size <= 0:
        raise ValueError(f"detection.input_size must be a positive integer, got {input_size!r}")
    configured_device = _device(app.get("device", "auto"), "app.device")
    configured_gallery = PROJECT_DIR / _expect_type(app.get("gallery", "gallery"), "app.gallery", str)
    medians = _expect_type(age_gender.get("age_group_medians", []), "age_gender.age_group_medians", list)
    return Settings(
        path=path,
        gallery=(gallery if gallery is not None else configured_gallery).resolve(),
        detector=_expect_type(detection.get("model", "scrfd_10g"), "detection.model", str),
        input_size=input_size,
        score_thresh=_number(detection.get("score_thresh", 0.5), "detection.score_thresh", maximum=1),
        nms_thresh=_number(detection.get("nms_thresh", 0.4), "detection.nms_thresh", maximum=1),
        model=PROJECT_DIR / _expect_type(
            recognition.get("model", "models/downloads/buffalo_s/w600k_mbf.onnx"), "recognition.model", str
        ),
        device=configured_device if device is None else _device(device, "device override"),
        default_tau=_number(recognition.get("default_tau", DEFAULT_TAU), "recognition.default_tau", -1, 1),
        calibration=calibration,
        identity_enabled=_expect_type(recognition.get("enabled", True), "recognition.enabled", bool),
        age_gender=AgeGenderSettings(
            enabled=_expect_type(age_gender.get("enabled", False), "age_gender.enabled", bool),
            model=PROJECT_DIR / _expect_type(
                age_gender.get("model", "models/downloads/buffalo_s/genderage.onnx"), "age_gender.model", str
            ),
            profile=_expect_type(age_gender.get("profile", "genderage"), "age_gender.profile", str),
            age_group_medians=tuple(
                _number(age, f"age_gender.age_group_medians[{index}]", minimum=-float_info.max)
                for index, age in enumerate(medians)
            ),
            validation_id=_validation_id(age_gender.get("validation_id"), "age_gender.validation_id"),
            q=_optional_number(age_gender.get("q"), "age_gender.q"),
            tau_gender=_optional_number(age_gender.get("tau_gender"), "age_gender.tau_gender", 1),
        ),
        expression=ExpressionSettings(
            enabled=_expect_type(expression.get("enabled", False), "expression.enabled", bool),
            model=PROJECT_DIR / _expect_type(
                expression.get("model", "models/emotion-ferplus-8.onnx"), "expression.model", str
            ),
            profile=_expect_type(expression.get("profile", "ferplus"), "expression.profile", str),
            validation_id=_validation_id(expression.get("validation_id"), "expression.validation_id"),
            tau_expression=_optional_number(expression.get("tau_expression"), "expression.tau_expression", 1),
        ),
        min_analysis_face_px=_number(
            analysis.get("min_face_px", DEFAULT_MIN_ANALYSIS_FACE_PX), "analysis.min_face_px"
        ),
    )


def save_calibration(path: Path, gallery_version: str, config_id: str, fit: ThresholdFit) -> None:
    original = path.read_text(encoding="utf-8")
    base = _CALIBRATION_BLOCK.sub("", original).rstrip()
    text = (
        f"{base}\n\n# BEGIN identity calibration\n[identity_calibration]\n"
        f"tau = {fit.tau!r}\nb = {fit.b!r}\nc = {fit.c!r}\n"
        f'gallery_version = "{gallery_version}"\nconfig_id = "{config_id}"\n'
        "# END identity calibration\n"
    )
    tomllib.loads(text)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temp_path = Path(stream.name)
        stream.write(text)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
