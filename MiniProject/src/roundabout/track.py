"""Online multi-object vehicle tracking (ByteTrack and SORT baseline).

This module implements causal, motion-only tracking-by-detection in image coordinates:
  * ``KalmanBoxFilter``: constant-velocity Kalman filter over ``[cx, cy, w, h, vx, vy, vw, vh]``.
    Using ``(w, h)`` directly rather than ``(aspect, h)`` treats x and y symmetrically, which
    fits nadir roundabout footage where vehicles rotate through 360 degrees.
  * ``ByteTracker``: two-stage IoU association (high-score detections first, then low-score
    detections to rescue occluded/weak tracks, by default also tracks that are already lost,
    unlike the paper) with Jonker-Volgenant linear assignment
    (``lap.lapjv``). Setting ``mode="sort"`` disables the low-score stage to form the SORT
    baseline using the same Kalman filter and assignment solver.
  * ``UltralyticsByteTracker``: thin adapter around ``ultralytics.trackers.BYTETracker`` used
    only as a cross-check.

Track table schema (output of Task 3, input to Task 4)
------------------------------------------------------
Saved as compressed ``.npz`` by ``save_tracks()`` and read back as a ``pandas.DataFrame`` by
``load_tracks()``. Each row corresponds to one ``(track_id, frame)`` observation:

    segment   int32    shot index in Scene.segments
    frame     int32    0-based video frame index
    t_s       float64  timestamp in seconds (frame / fps)
    track_id  int32    globally unique vehicle ID across all shots of the video
    x1, y1,
    x2, y2    float32  bounding box in raw image pixels
    cx_ref,
    cy_ref    float32  box centre mapped to scene reference-frame pixels via H
    score     float32  matched detection confidence (last matched score while coasting)
    matched   bool     True if matched to a detection on this frame, False if Kalman-predicted
                       (coasting)

The archive also stores per-frame arrays ``frames (F,) int32`` and ``tracker_ms (F,) float32``,
scalar ``fps float64``, and a JSON metadata string ``meta_json``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import lap
import numpy as np
import pandas as pd

from .det_eval import box_iou
from .stabilize import transform_points

TRACK_COLUMNS: tuple[str, ...] = (
    "segment",
    "frame",
    "t_s",
    "track_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx_ref",
    "cy_ref",
    "score",
    "matched",
)


def xyxy_to_xywh(xyxy: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] box(es) to [cx, cy, w, h]."""
    arr = np.asarray(xyxy, dtype=np.float64)
    out = np.empty_like(arr)
    out[..., 2] = arr[..., 2] - arr[..., 0]
    out[..., 3] = arr[..., 3] - arr[..., 1]
    out[..., 0] = arr[..., 0] + 0.5 * out[..., 2]
    out[..., 1] = arr[..., 1] + 0.5 * out[..., 3]
    return out


def xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h] box(es) to [x1, y1, x2, y2], clamping w and h to >= 1 px."""
    arr = np.asarray(xywh, dtype=np.float64)
    w = np.maximum(arr[..., 2], 1.0)
    h = np.maximum(arr[..., 3], 1.0)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0] - 0.5 * w
    out[..., 1] = arr[..., 1] - 0.5 * h
    out[..., 2] = arr[..., 0] + 0.5 * w
    out[..., 3] = arr[..., 1] + 0.5 * h
    return out


def linear_assignment(
    cost_matrix: np.ndarray, thresh: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Minimum-cost bipartite matching with an upper cost limit using Jonker-Volgenant."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))
    cost = np.ascontiguousarray(cost_matrix, dtype=np.float64)
    x, y = lap.lapjv(cost, extend_cost=True, cost_limit=float(thresh), return_cost=False)
    matches = [(i, int(j)) for i, j in enumerate(x) if j >= 0]
    unmatched_rows = [i for i, j in enumerate(x) if j < 0]
    unmatched_cols = [j for j, i in enumerate(y) if i < 0]
    return matches, unmatched_rows, unmatched_cols


class KalmanBoxFilter:
    """8D constant-velocity Kalman filter with state [cx, cy, w, h, vx, vy, vw, vh].

    Process and measurement noise scale with box width (for x, w) and height (for y, h),
    following BoT-SORT's XYWH formulation. This keeps the filter invariant to 90-degree vehicle
    rotations around a nadir roundabout and avoids aspect-ratio singularities.
    """

    def __init__(self, std_weight_pos: float = 1.0 / 20.0, std_weight_vel: float = 1.0 / 160.0):
        self.wp = float(std_weight_pos)
        self.wv = float(std_weight_vel)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.FT = self.F.T.copy()
        self.I8 = np.eye(8, dtype=np.float64)

    def initiate(self, xywh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(xywh, dtype=np.float64)
        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = z
        w = max(float(z[2]), 1.0)
        h = max(float(z[3]), 1.0)
        std = np.array(
            [
                2.0 * self.wp * w,
                2.0 * self.wp * h,
                2.0 * self.wp * w,
                2.0 * self.wp * h,
                10.0 * self.wv * w,
                10.0 * self.wv * h,
                10.0 * self.wv * w,
                10.0 * self.wv * h,
            ],
            dtype=np.float64,
        )
        cov = np.diag(std * std)
        return mean, cov

    def predict(
        self, mean: np.ndarray, cov: np.ndarray, *, freeze_size_vel: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        m = mean.copy()
        if freeze_size_vel:
            m[6] = 0.0
            m[7] = 0.0
        w = max(float(m[2]), 1.0)
        h = max(float(m[3]), 1.0)
        std = np.array(
            [
                self.wp * w,
                self.wp * h,
                self.wp * w,
                self.wp * h,
                self.wv * w,
                self.wv * h,
                self.wv * w,
                self.wv * h,
            ],
            dtype=np.float64,
        )
        new_mean = self.F @ m
        # Guard against predicted box collapsing during long coasting
        new_mean[2] = max(new_mean[2], 1.0)
        new_mean[3] = max(new_mean[3], 1.0)
        new_cov = self.F @ cov @ self.FT + np.diag(std * std)
        return new_mean, new_cov

    def update(
        self, mean: np.ndarray, cov: np.ndarray, xywh: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(xywh, dtype=np.float64)
        w = max(float(mean[2]), 1.0)
        h = max(float(mean[3]), 1.0)
        r_std = np.array([self.wp * w, self.wp * h, self.wp * w, self.wp * h], dtype=np.float64)
        R = np.diag(r_std * r_std)
        S = cov[:4, :4] + R
        # K = P H^T S^{-1}, where H = [I_4, 0_4]
        K = np.linalg.solve(S, cov[:4, :]).T
        innovation = z - mean[:4]
        new_mean = mean + K @ innovation
        new_mean[2] = max(new_mean[2], 1.0)
        new_mean[3] = max(new_mean[3], 1.0)
        # Joseph form keeps covariance symmetric positive semi-definite
        I_KH = self.I8.copy()
        I_KH[:, :4] -= K
        new_cov = I_KH @ cov @ I_KH.T + K @ R @ K.T
        return new_mean, new_cov


@dataclass
class TrackerConfig:
    """Configuration for ``ByteTracker`` (supports ByteTrack and SORT modes)."""

    mode: str = "bytetrack"               # "bytetrack" or "sort"
    high_thresh: float = 0.5              # stage-1 detection confidence threshold (tau_high)
    low_thresh: float = 0.1               # stage-2 lower confidence bound (tau_low; ByteTrack only)
    new_track_thresh: float = 0.6         # minimum score to birth a new track (tau_new)
    match_thresh: float = 0.8             # stage-1 max cost (1 - IoU; 0.8 => IoU >= 0.2)
    second_match_thresh: float = 0.5      # stage-2 max cost (1 - IoU; 0.5 => IoU >= 0.5)
    unconfirmed_match_thresh: float = 0.7 # unconfirmed matching max cost (1 - IoU; 0.7 => IoU >= 0.3)
    rescue_lost: bool = True              # stage 2 also matches lost tracks (paper: False, active only)
    track_buffer_s: float = 1.0           # seconds a lost track is retained before removal
    fps: float = 30.0                     # frame rate used to convert track_buffer_s to frames
    min_hits: int = 2                     # consecutive detections to confirm a track
    fuse_score: bool = False              # if True, stage-1/unconfirmed cost is 1 - IoU * score
    emit_lost: bool = True                # emit Kalman-predicted coasting boxes (matched=False)
    frame_size: tuple[int, int] | None = None  # optional (W, H); prunes lost tracks once centre exits frame

    def __post_init__(self) -> None:
        if self.mode not in ("bytetrack", "sort"):
            raise ValueError(f"unknown tracker mode {self.mode!r}; expected 'bytetrack' or 'sort'")
        if self.min_hits < 1:
            raise ValueError(f"min_hits must be >= 1, got {self.min_hits}")
        if self.fps <= 0:
            raise ValueError(f"fps must be > 0, got {self.fps}")

    @property
    def max_age(self) -> int:
        return max(1, int(round(self.track_buffer_s * self.fps)))

    @classmethod
    def bytetrack(cls, **overrides) -> "TrackerConfig":
        return cls(mode="bytetrack", **overrides)

    @classmethod
    def sort(cls, **overrides) -> "TrackerConfig":
        defaults: dict[str, Any] = dict(
            mode="sort",
            high_thresh=0.5,
            new_track_thresh=0.5,
            min_hits=3,
            fuse_score=False,
        )
        defaults.update(overrides)
        return cls(**defaults)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["max_age_frames"] = self.max_age
        return d


@dataclass
class ActiveTrack:
    """Single active track observation emitted on one frame."""

    track_id: int
    xyxy: np.ndarray        # (4,) float32 in image pixels
    score: float
    matched: bool           # True = updated with a detection, False = Kalman prediction (coasting)
    age: int
    time_since_update: int


class _Track:
    """Internal track state owned by ``ByteTracker``."""

    __slots__ = (
        "track_id",
        "mean",
        "cov",
        "score",
        "state",
        "hits",
        "age",
        "time_since_update",
        "start_frame",
        "last_frame",
    )

    def __init__(self, mean: np.ndarray, cov: np.ndarray, score: float, frame_idx: int):
        self.track_id: int | None = None
        self.mean = mean
        self.cov = cov
        self.score = float(score)
        self.state = "unconfirmed"
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.start_frame = int(frame_idx)
        self.last_frame = int(frame_idx)

    @property
    def xyxy(self) -> np.ndarray:
        return xywh_to_xyxy(self.mean[:4]).astype(np.float32)

    @property
    def center(self) -> tuple[float, float]:
        return float(self.mean[0]), float(self.mean[1])


class ByteTracker:
    """Causal online multi-object tracker implementing ByteTrack and a SORT baseline.

    Call ``update(frame_idx, xyxy, conf)`` once per video frame in chronological order
    (including frames with zero detections so Kalman prediction and track expiry advance).
    Call ``reset()`` at shot cuts; track IDs keep incrementing monotonically across resets so
    every vehicle ID is unique across the whole video.
    """

    def __init__(self, config: TrackerConfig | None = None, **kwargs):
        if config is None:
            config = TrackerConfig(**kwargs)
        elif kwargs:
            merged = asdict(config)
            merged.update(kwargs)
            config = TrackerConfig(**merged)
        self.cfg = config
        self.kf = KalmanBoxFilter()
        self._next_id = 1
        self._tracked: list[_Track] = []
        self._lost: list[_Track] = []
        self._unconfirmed: list[_Track] = []
        self.frame_count = 0

    def reset(self) -> None:
        """Clear all active and lost tracks at a shot cut while preserving global IDs."""
        self._tracked.clear()
        self._lost.clear()
        self._unconfirmed.clear()
        self.frame_count = 0

    def _allocate_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _in_frame(self, track: _Track) -> bool:
        if self.cfg.frame_size is None:
            return True
        w, h = self.cfg.frame_size
        cx, cy = track.center
        return 0.0 <= cx < w and 0.0 <= cy < h

    @staticmethod
    def _iou_cost(
        tracks: list[_Track],
        det_xyxy: np.ndarray,
        det_conf: np.ndarray | None = None,
        fuse: bool = False,
    ) -> np.ndarray:
        if not tracks or len(det_xyxy) == 0:
            return np.zeros((len(tracks), len(det_xyxy)), dtype=np.float64)
        t_boxes = np.stack([t.xyxy for t in tracks], axis=0)
        ious = box_iou(t_boxes, det_xyxy).astype(np.float64)
        if fuse and det_conf is not None:
            ious = ious * det_conf[None, :]
        return 1.0 - ious

    def update(self, frame_idx: int, xyxy: np.ndarray, conf: np.ndarray) -> list[ActiveTrack]:
        """Advance the tracker by one frame and return currently active confirmed tracks."""
        self.frame_count += 1
        boxes = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(conf, dtype=np.float32).reshape(-1)
        if len(boxes) != len(scores):
            raise ValueError(f"xyxy ({len(boxes)}) and conf ({len(scores)}) length mismatch")

        # Filter degenerate boxes
        if len(boxes):
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[valid]
            scores = scores[valid]

        # Split detections into high-score and (in ByteTrack mode) low-score pools
        high_mask = scores >= self.cfg.high_thresh
        high_boxes, high_scores = boxes[high_mask], scores[high_mask]
        if self.cfg.mode == "bytetrack":
            low_mask = (scores >= self.cfg.low_thresh) & (~high_mask)
            low_boxes, low_scores = boxes[low_mask], scores[low_mask]
        else:
            low_boxes = np.zeros((0, 4), dtype=np.float32)
            low_scores = np.zeros(0, dtype=np.float32)

        # Predict all tracks forward by one frame
        confirmed_pool = self._tracked + self._lost
        for t in confirmed_pool:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov, freeze_size_vel=(t.state == "lost"))
            t.age += 1
        for t in self._unconfirmed:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov, freeze_size_vel=False)
            t.age += 1

        next_tracked: list[_Track] = []
        next_lost: list[_Track] = []
        next_unconfirmed: list[_Track] = []

        # --- Stage 1: match confirmed tracks (tracked + lost) with high-score detections ---
        cost1 = self._iou_cost(confirmed_pool, high_boxes, high_scores, fuse=self.cfg.fuse_score)
        matches1, u_tracks1, u_dets1 = linear_assignment(cost1, self.cfg.match_thresh)
        for ti, di in matches1:
            t = confirmed_pool[ti]
            t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xywh(high_boxes[di]))
            t.score = float(high_scores[di])
            t.state = "tracked"
            t.hits += 1
            t.time_since_update = 0
            t.last_frame = int(frame_idx)
            next_tracked.append(t)

        # Separate remaining unmatched tracks from Stage 1
        rem_tracked: list[_Track] = []
        rem_lost: list[_Track] = []
        for ti in u_tracks1:
            t = confirmed_pool[ti]
            if t.state == "tracked":
                rem_tracked.append(t)
            else:
                t.time_since_update += 1
                rem_lost.append(t)

        # --- Stage 2 (ByteTrack): match remaining tracks with low-score detections ---
        # The paper uses active tracks only, so one empty frame stops a track from ever using
        # low-score boxes again; rescue_lost keeps that option open during the track buffer.
        pool2 = rem_tracked + (rem_lost if self.cfg.rescue_lost else [])
        if self.cfg.mode == "bytetrack" and pool2 and len(low_boxes):
            # Pure IoU only (no score fusion) per ByteTrack paper section 3.2
            cost2 = self._iou_cost(pool2, low_boxes, fuse=False)
            matches2, u_tracks2, _ = linear_assignment(cost2, self.cfg.second_match_thresh)
            if self.cfg.rescue_lost:
                rem_lost = []  # rebuilt below from the tracks left unmatched
            for ti, di in matches2:
                t = pool2[ti]
                t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xywh(low_boxes[di]))
                t.score = float(low_scores[di])
                t.state = "tracked"
                t.hits += 1
                t.time_since_update = 0
                t.last_frame = int(frame_idx)
                next_tracked.append(t)
            for ti in u_tracks2:
                t = pool2[ti]
                if t.state == "tracked":
                    t.state = "lost"
                    t.time_since_update = 1
                rem_lost.append(t)
        else:
            for t in rem_tracked:
                t.state = "lost"
                t.time_since_update = 1
                rem_lost.append(t)

        # --- Stage 3: match unconfirmed tracks with leftover high-score detections ---
        left_boxes = high_boxes[u_dets1] if u_dets1 else np.zeros((0, 4), dtype=np.float32)
        left_scores = high_scores[u_dets1] if u_dets1 else np.zeros(0, dtype=np.float32)
        if self._unconfirmed and len(left_boxes):
            cost_u = self._iou_cost(
                self._unconfirmed, left_boxes, left_scores, fuse=self.cfg.fuse_score
            )
            matches_u, _, u_dets_left = linear_assignment(cost_u, self.cfg.unconfirmed_match_thresh)
            for ti, di in matches_u:
                t = self._unconfirmed[ti]
                t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xywh(left_boxes[di]))
                t.score = float(left_scores[di])
                t.hits += 1
                t.time_since_update = 0
                t.last_frame = int(frame_idx)
                if t.hits >= self.cfg.min_hits:
                    t.state = "tracked"
                    t.track_id = self._allocate_id()
                    next_tracked.append(t)
                else:
                    next_unconfirmed.append(t)
            # Unmatched unconfirmed tracks are immediately dropped
            u_birth = u_dets_left
        else:
            u_birth = list(range(len(left_boxes)))

        # --- Birth new tracks from remaining high-score detections ---
        birth_thresh = max(self.cfg.high_thresh, self.cfg.new_track_thresh)
        for di in u_birth:
            sc = float(left_scores[di])
            if sc < birth_thresh:
                continue
            mean, cov = self.kf.initiate(xyxy_to_xywh(left_boxes[di]))
            t = _Track(mean, cov, sc, frame_idx)
            if self.cfg.min_hits <= 1:
                t.state = "tracked"
                t.track_id = self._allocate_id()
                next_tracked.append(t)
            else:
                next_unconfirmed.append(t)

        # --- Expire stale or out-of-frame lost tracks ---
        max_age = self.cfg.max_age
        for t in rem_lost:
            if t.time_since_update <= max_age and self._in_frame(t):
                next_lost.append(t)

        self._tracked = next_tracked
        self._lost = next_lost
        self._unconfirmed = next_unconfirmed

        # --- Emit confirmed active tracks ---
        outputs: list[ActiveTrack] = []
        for t in self._tracked:
            assert t.track_id is not None
            outputs.append(
                ActiveTrack(
                    track_id=t.track_id,
                    xyxy=t.xyxy,
                    score=t.score,
                    matched=True,
                    age=t.age,
                    time_since_update=0,
                )
            )
        if self.cfg.emit_lost:
            for t in self._lost:
                assert t.track_id is not None
                outputs.append(
                    ActiveTrack(
                        track_id=t.track_id,
                        xyxy=t.xyxy,
                        score=t.score,
                        matched=False,
                        age=t.age,
                        time_since_update=t.time_since_update,
                    )
                )
        outputs.sort(key=lambda a: a.track_id)
        return outputs


class _UltraDetAdapter:
    """Minimal detection container matching ultralytics.trackers.BYTETracker.update()."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.xywh = xyxy_to_xywh(self.xyxy).astype(np.float32)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "_UltraDetAdapter":
        out = _UltraDetAdapter.__new__(_UltraDetAdapter)
        out.xyxy = self.xyxy[mask]
        out.xywh = self.xywh[mask]
        out.conf = self.conf[mask]
        out.cls = self.cls[mask]
        return out


class UltralyticsByteTracker:
    """Cross-check adapter around Ultralytics 8.4.230's BYTETracker.

    Exposes the same ``update(frame_idx, xyxy, conf)`` and ``reset()`` interface as
    ``ByteTracker``, offsetting IDs across shot resets so IDs stay globally unique.
    Note that Ultralytics BYTETracker only emits matched (activated) tracks on each frame
    and does not output coasting predictions.
    """

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer_s: float = 1.0,
        fps: float = 30.0,
        match_thresh: float = 0.8,
        fuse_score: bool = True,
    ):
        from ultralytics.trackers.byte_tracker import BYTETracker as _UltraBYTETracker

        self._args = SimpleNamespace(
            track_high_thresh=float(high_thresh),
            track_low_thresh=float(low_thresh),
            new_track_thresh=float(new_track_thresh),
            track_buffer=max(1, int(round(track_buffer_s * fps))),
            match_thresh=float(match_thresh),
            fuse_score=bool(fuse_score),
        )
        self._tracker = _UltraBYTETracker(self._args)
        self._id_offset = 0
        self._max_seen_id = 0
        self._ages: dict[int, int] = {}

    def reset(self) -> None:
        self._id_offset = self._max_seen_id
        self._tracker.reset()
        self._ages.clear()

    def update(self, frame_idx: int, xyxy: np.ndarray, conf: np.ndarray) -> list[ActiveTrack]:
        del frame_idx
        res = self._tracker.update(_UltraDetAdapter(xyxy, conf))
        if res is None or len(res) == 0:
            return []
        outputs: list[ActiveTrack] = []
        for row in res:
            tid = int(row[4]) + self._id_offset
            if tid > self._max_seen_id:
                self._max_seen_id = tid
            self._ages[tid] = self._ages.get(tid, 0) + 1
            outputs.append(
                ActiveTrack(
                    track_id=tid,
                    xyxy=np.asarray(row[:4], dtype=np.float32),
                    score=float(row[5]),
                    matched=True,
                    age=self._ages[tid],
                    time_since_update=0,
                )
            )
        outputs.sort(key=lambda a: a.track_id)
        return outputs


def filter_detections_roi(
    xyxy: np.ndarray,
    conf: np.ndarray,
    H: np.ndarray,
    roi: np.ndarray,
    margin_px: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter detections whose box centre (mapped to reference coords) falls outside ROI.

    ``margin_px >= 0`` expands the accepted region outward by Euclidean distance to the ROI
    polygon boundary (using ``cv2.pointPolygonTest(..., measureDist=True)``).
    """
    boxes = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(conf, dtype=np.float32).reshape(-1)
    if len(boxes) == 0:
        return boxes, scores, np.zeros(0, dtype=bool)
    centers = np.column_stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5))
    centers_ref = transform_points(H, centers)
    poly = np.asarray(roi, dtype=np.float32)
    thresh = -float(margin_px)
    keep = np.array(
        [cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= thresh for x, y in centers_ref],
        dtype=bool,
    )
    return boxes[keep], scores[keep], keep


def save_tracks(
    path: str | Path,
    df: pd.DataFrame,
    *,
    frames: np.ndarray,
    tracker_ms: np.ndarray,
    fps: float,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save a track table DataFrame and per-frame timing metadata to a compressed .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    missing = [c for c in TRACK_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"track table missing required columns: {missing}")

    np.savez_compressed(
        path,
        segment=df["segment"].to_numpy(dtype=np.int32),
        frame=df["frame"].to_numpy(dtype=np.int32),
        t_s=df["t_s"].to_numpy(dtype=np.float64),
        track_id=df["track_id"].to_numpy(dtype=np.int32),
        x1=df["x1"].to_numpy(dtype=np.float32),
        y1=df["y1"].to_numpy(dtype=np.float32),
        x2=df["x2"].to_numpy(dtype=np.float32),
        y2=df["y2"].to_numpy(dtype=np.float32),
        cx_ref=df["cx_ref"].to_numpy(dtype=np.float32),
        cy_ref=df["cy_ref"].to_numpy(dtype=np.float32),
        score=df["score"].to_numpy(dtype=np.float32),
        matched=df["matched"].to_numpy(dtype=bool),
        frames=np.asarray(frames, dtype=np.int32),
        tracker_ms=np.asarray(tracker_ms, dtype=np.float32),
        fps=np.float64(fps),
        meta_json=json.dumps(meta or {}, sort_keys=True),
    )
    return path


def load_tracks(
    path: str | Path, *, return_meta: bool = False
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Load a track table saved by ``save_tracks()`` as a DataFrame (Task 4 input).

    When ``return_meta=True``, returns ``(df, meta_dict)`` where ``meta_dict`` contains the
    parsed JSON metadata plus ``fps``, ``frames``, and ``tracker_ms`` arrays.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        df = pd.DataFrame({col: data[col] for col in TRACK_COLUMNS})
        meta_raw = str(data["meta_json"].item()) if "meta_json" in data else "{}"
        meta: dict[str, Any] = json.loads(meta_raw)
        meta["fps"] = float(data["fps"].item()) if "fps" in data else float("nan")
        if "frames" in data:
            meta["frames"] = data["frames"].copy()
        if "tracker_ms" in data:
            meta["tracker_ms"] = data["tracker_ms"].copy()
    df.attrs["fps"] = meta["fps"]
    if return_meta:
        return df, meta
    return df
