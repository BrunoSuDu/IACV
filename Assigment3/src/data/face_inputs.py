"""Adapt aligned dataset face crops before matching a detected face."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..structures import Detection

if TYPE_CHECKING:
    from ..detection import FaceDetector

TIGHT_CROP_PADDING_RATIOS = (0.25, 0.50, 0.75, 1.00)
TIGHT_CROP_ADAPTATION = "black_padding_per_side_center_inside_v1"
DETECTION_STATES = ("matched", "no_face", "multiple_faces", "center_outside", "unreadable")


def detect_single(
    image: np.ndarray, detector: FaceDetector, *, padding_ratio: float = 0.0
) -> tuple[Detection | None, int]:
    """Return the matched face in source coordinates and the raw detection count."""
    height, width = image.shape[:2]
    top, left = round(height * padding_ratio), round(width * padding_ratio)
    canvas = image
    if padding_ratio:
        canvas = cv2.copyMakeBorder(image, top, top, left, left, cv2.BORDER_CONSTANT, value=0)
    faces = detector.detect(canvas)
    if len(faces) != 1:
        return None, len(faces)
    face = faces[0]
    if not padding_ratio:
        return face, 1
    offset = np.array([left, top], dtype=np.float32)
    box = face.box - np.tile(offset, 2)
    center_x, center_y = (box[:2] + box[2:]) / 2
    if not (0 <= center_x < width and 0 <= center_y < height):
        return None, 1
    landmarks = face.landmarks - offset if face.landmarks is not None else None
    return Detection(box, face.score, landmarks), 1


def detection_state(face: Detection | None, count: int) -> str:
    if face is not None:
        return "matched"
    if count == 0:
        return "no_face"
    return "center_outside" if count == 1 else "multiple_faces"
