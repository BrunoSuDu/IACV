"""Landmark-based face alignment.

The 5 detected landmarks are mapped onto the ArcFace reference template with a
similarity transform (rotation, uniform scale, translation). A similarity keeps
the face shape, so only in-plane rotation and size are normalised.
"""
from __future__ import annotations

import cv2
import numpy as np

# Bump when the similarity fit or warp behavior changes.
ALIGNMENT_VERSION = 1

# Reference positions of the 5 landmarks in a 112x112 crop (InsightFace / ArcFace).
ARCFACE_TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def similarity_matrix(landmarks: np.ndarray, size: int = 112, margin: float = 0.0) -> np.ndarray:
    """Fit a least-squares similarity transform using all five landmarks.

    Margin shrinks the target template about the crop centre. A margin of 0.25
    makes the template 75% as wide and tall as the standard ArcFace template.
    """
    if not 0.0 <= margin < 1.0:
        raise ValueError("margin must be in [0, 1)")

    source = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    target = ARCFACE_TEMPLATE.astype(np.float64) * (size / 112.0)
    target = (1.0 - margin) * target + margin * (size / 2.0)

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_sum_sq = np.sum(source_centered ** 2)
    if source_sum_sq == 0:
        raise ValueError("landmarks must include at least two distinct points")

    u, singular_values, vt = np.linalg.svd(target_centered.T @ source_centered)
    signs = np.ones(2)
    if np.linalg.det(u @ vt) < 0:
        signs[-1] = -1.0
    rotation = u @ np.diag(signs) @ vt
    scale = (singular_values @ signs) / source_sum_sq
    linear = scale * rotation
    offset = target_mean - linear @ source_mean
    return np.column_stack((linear, offset))


def align_face(
    image: np.ndarray, landmarks: np.ndarray, size: int = 112, margin: float = 0.0
) -> np.ndarray:
    """Return a size x size aligned crop (BGR)."""
    matrix = similarity_matrix(landmarks, size, margin)
    return cv2.warpAffine(image, matrix, (size, size), borderValue=0.0)
