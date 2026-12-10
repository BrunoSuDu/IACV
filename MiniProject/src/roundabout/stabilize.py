"""Online registration of each frame to a fixed reference frame.

The drone hovers but drifts (tens of pixels and a few degrees over a clip), so gate lines
drawn in pixel coordinates would slide over the road. Every frame is registered to the
reference frame on which the scene was configured; trajectories and gate logic then live
in reference coordinates. Only the current frame and the stored reference are used, so
the method is causal and can run live.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class RegistrationInfo:
    ok: bool
    inliers: int
    matches: int
    held: bool          # transform reused from a previous frame (interval > 1 or failure)
    ms: float           # time spent in this call


@dataclass
class Stabilizer:
    reference_bgr: np.ndarray
    model: str = "similarity"      # "similarity" (4 DoF) or "homography" (8 DoF)
    work_width: int = 960          # registration runs on a downscaled grey image
    n_features: int = 3000
    interval: int = 1              # register every n-th frame, hold the transform in between
    min_inliers: int = 40
    ransac_thresh: float = 2.0     # pixels at work resolution
    ratio: float = 0.8             # Lowe ratio test
    _H: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.model not in ("similarity", "homography"):
            raise ValueError(f"unknown model {self.model!r}")
        h, w = self.reference_bgr.shape[:2]
        self.ref_size = (w, h)
        self.s = self.work_width / w
        self._S = np.diag([self.s, self.s, 1.0])
        self._S_inv = np.diag([1 / self.s, 1 / self.s, 1.0])
        self.orb = cv2.ORB_create(self.n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        kp, self.ref_desc = self.orb.detectAndCompute(self._prep(self.reference_bgr), None)
        self.ref_pts = np.float32([k.pt for k in kp])
        self._H = np.eye(3)
        self._count = 0

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)

    @property
    def H(self) -> np.ndarray:
        """Current frame -> reference transform (3x3, full resolution)."""
        return self._H

    def register(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, int, int]:
        """Estimate frame -> reference transform from scratch. Returns (H, inliers, matches)."""
        kp, desc = self.orb.detectAndCompute(self._prep(frame_bgr), None)
        if desc is None or len(kp) < self.min_inliers:
            return None, 0, 0
        knn = self.matcher.knnMatch(desc, self.ref_desc, k=2)
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if len(good) < self.min_inliers:
            return None, 0, len(good)
        src = np.float32([kp[m.queryIdx].pt for m in good])
        dst = self.ref_pts[[m.trainIdx for m in good]]
        if self.model == "similarity":
            M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                 ransacReprojThreshold=self.ransac_thresh)
            H = None if M is None else np.vstack([M, [0.0, 0.0, 1.0]])
        else:
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_thresh)
        n_inl = 0 if inl is None else int(inl.sum())
        if H is None or n_inl < self.min_inliers:
            return None, n_inl, len(good)
        return self._S_inv @ H @ self._S, n_inl, len(good)

    def update(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, RegistrationInfo]:
        """Online step: returns the frame -> reference transform for this frame."""
        t0 = time.perf_counter()
        due = self._count % self.interval == 0
        if not due:
            self._count += 1
            return self._H, RegistrationInfo(True, 0, 0, True, (time.perf_counter() - t0) * 1e3)
        H, n_inl, n_match = self.register(frame_bgr)
        ok = H is not None
        if ok:
            self._H = H
            self._count += 1
        # on failure the counter is not advanced, so the next frame retries immediately
        ms = (time.perf_counter() - t0) * 1e3
        return self._H, RegistrationInfo(ok, n_inl, n_match, not ok, ms)

    def reset(self) -> None:
        """Forget the current transform (call at a shot cut)."""
        self._H = np.eye(3)
        self._count = 0


def transform_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def decompose_similarity(H: np.ndarray) -> tuple[float, float, float, float]:
    """(tx, ty, rotation_deg, scale) of the linear part of H, for reporting drift."""
    a, b = H[0, 0], H[1, 0]
    return float(H[0, 2]), float(H[1, 2]), float(np.degrees(np.arctan2(b, a))), float(np.hypot(a, b))
