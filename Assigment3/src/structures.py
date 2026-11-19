"""Data structures passed between the modules of the pipeline.

Every module reads and writes these types only, so a detector or an attribute
model can be replaced without changing the rest of the application.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .recognition import IdentityResult


@dataclass
class Frame:
    image: np.ndarray          # BGR, uint8, HxWx3
    timestamp: float           # seconds, time.perf_counter() at capture
    index: int                 # frame number in the stream
    media_time: float | None = None  # seconds on the source video timeline


@dataclass
class Detection:
    box: np.ndarray            # (4,) float32, x1 y1 x2 y2 in frame pixels
    score: float               # detector confidence in [0, 1]
    landmarks: np.ndarray | None = None  # (5, 2) float32: eyes, nose, mouth corners

    @property
    def width(self) -> float:
        return float(self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])


@dataclass
class FaceResult:
    """Everything known about one face in one frame. Filled by later modules."""
    detection: Detection
    aligned: np.ndarray | None = None      # normalised crop from the alignment module
    attributes: dict[str, dict[str, object]] = field(default_factory=dict)
    identity: IdentityResult | None = None
    embedding_valid: bool | None = None
