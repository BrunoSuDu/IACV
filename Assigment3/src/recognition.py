"""ArcFace embeddings and the validation rule for identity matching."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import alignment
from .ort_utils import create_session, session_device
from .structures import Detection

INPUT_SIZE = 112
EMBEDDING_SIZE = 512
ALIGNMENT_MARGIN = 0.0
INPUT_MEAN = (127.5, 127.5, 127.5)
INPUT_SCALE = 1.0 / 127.5
INPUT_SWAP_RB = True
# Bump when the embedding pipeline changes beyond the parameters below.
EMBEDDING_VERSION = 1
# Conservative heuristic cosine-similarity default used during development before
# calibration. It favors Unknown rejection and must be replaced via `calibrate`.
DEFAULT_TAU = 0.40


def embedding_profile() -> tuple[object, ...]:
    return (
        EMBEDDING_VERSION, alignment.ALIGNMENT_VERSION, alignment.ARCFACE_TEMPLATE.tolist(),
        INPUT_SIZE, ALIGNMENT_MARGIN, INPUT_MEAN, INPUT_SCALE, INPUT_SWAP_RB, EMBEDDING_SIZE,
    )


def unit_vector(vector: np.ndarray) -> np.ndarray | None:
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        return None
    return (vector / norm).astype(np.float32, copy=False)


def align_faces(image: np.ndarray, detections: list[Detection]) -> list[np.ndarray | None]:
    """Return one ArcFace crop per detection, using None for unusable landmarks."""
    crops: list[np.ndarray | None] = [None] * len(detections)
    for index, det in enumerate(detections):
        if det.landmarks is None or not np.isfinite(det.landmarks).all():
            continue
        try:
            crops[index] = alignment.align_face(
                image, det.landmarks, size=INPUT_SIZE, margin=ALIGNMENT_MARGIN
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
    return crops


class ArcFace:
    def __init__(self, model: Path, device: str = "auto"):
        self.session = create_session(str(model), device)
        self.device = session_device(self.session)
        self.input_name = self.session.get_inputs()[0].name

    def embed_faces(self, image: np.ndarray, detections: list[Detection]) -> list[np.ndarray | None]:
        return self.embed_crops(align_faces(image, detections))

    def embed_crops(self, crops: list[np.ndarray | None]) -> list[np.ndarray | None]:
        """Batch usable crops and keep the result in the original detection order."""
        embeddings: list[np.ndarray | None] = [None] * len(crops)
        indices = [index for index, crop in enumerate(crops) if crop is not None]
        if indices:
            blob = cv2.dnn.blobFromImages(
                [crops[index] for index in indices],
                INPUT_SCALE, (INPUT_SIZE, INPUT_SIZE), INPUT_MEAN, swapRB=INPUT_SWAP_RB,
            )
            vectors = self.session.run(None, {self.input_name: blob})[0]
            if vectors.shape != (len(indices), EMBEDDING_SIZE):
                raise RuntimeError(f"Unexpected ArcFace output shape: {vectors.shape}")
            for index, vector in zip(indices, vectors, strict=True):
                embeddings[index] = unit_vector(vector)
        return embeddings


@dataclass(frozen=True)
class Probe:
    expected: str | None
    candidate: str
    score: float


@dataclass(frozen=True)
class ThresholdFit:
    b: float
    c: float
    tau: float


def choose_threshold(probes: list[Probe]) -> ThresholdFit:
    if not any(probe.expected is None for probe in probes):
        raise ValueError("Calibration needs at least one usable unenrolled probe.")
    b = max(probe.score for probe in probes if probe.expected != probe.candidate)
    all_correct = [probe.score for probe in probes if probe.expected == probe.candidate]
    correct = [score for score in all_correct if score > b]
    if not correct:
        best = f"{max(all_correct):.3f}" if all_correct else "N/A"
        raise ValueError(
            f"No correctly matched enrolled probe scored above the highest incorrect match "
            f"(b={b:.3f}, best correct={best}). Use clear, single-face clips without heavy occlusion."
        )
    c = min(correct)
    tau = (b + c) / 2
    if tau == b:  # Consecutive representable scores can round the midpoint down.
        tau = c
    return ThresholdFit(b, c, tau)


@dataclass(frozen=True)
class IdentityResult:
    candidate: str | None
    score: float | None
    name: str | None = None
    state: str = "unknown"

    @property
    def label(self) -> str:
        if self.name is None:
            return "Unknown"
        if self.state == "provisional":
            return f"{self.name} (default τ)"
        return self.name


def identify(
    candidate: str | None, score: float | None, tau: float | None, *, validated: bool,
) -> IdentityResult:
    """Name the closest enrolled person when similarity reaches tau, marking unvalidated matches provisional."""
    if candidate is None or score is None or tau is None or score < tau:
        return IdentityResult(candidate, score)
    state = "confirmed" if validated else "provisional"
    return IdentityResult(candidate, score, name=candidate, state=state)
