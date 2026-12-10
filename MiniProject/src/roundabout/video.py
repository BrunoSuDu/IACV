"""Video reading helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    n_frames: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


def open_video(path: str | Path) -> tuple[cv2.VideoCapture, VideoInfo]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    info = VideoInfo(
        path=str(path),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS)),
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    return cap, info


def read_frame(path: str | Path, index: int) -> np.ndarray:
    cap, _ = open_video(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IndexError(f"cannot read frame {index} of {path}")
    return frame


def frame_differences(path: str | Path, size: tuple[int, int] = (160, 90)) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame mean brightness and mean absolute difference to the previous frame, on a
    small grey thumbnail. diff[0] is 0."""
    cap, info = open_video(path)
    prev = None
    bright, diff = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float32)
        bright.append(float(g.mean()))
        diff.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    return np.asarray(bright), np.asarray(diff)


def find_segments(bright: np.ndarray, diff: np.ndarray, cut_diff: float = 20.0, dark: float = 25.0,
                  min_len: int = 30) -> list[tuple[int, int]]:
    """Split a video into continuous shots [start, end) at hard cuts and drop dark frames
    (black intros, fades and end cards).

    A cut is a frame whose thumbnail differs from the previous one by more than `cut_diff`
    grey levels on average; drone motion changes consecutive frames by only a few levels.
    Shots shorter than `min_len` frames (transition frames) are dropped."""
    n = len(bright)
    cuts = set(np.nonzero(diff > cut_diff)[0].tolist())
    segments, start = [], None
    for i in range(n + 1):
        boundary = i == n or i in cuts or bright[i] < dark
        if start is not None and boundary:
            if i - start >= min_len:
                segments.append((start, i))
            start = None
        if i < n and bright[i] >= dark and start is None:
            start = i
    return segments


def dark_lead_in(path: str | Path, max_frames: int = 900, ratio: float = 0.5) -> int:
    """Index of the first frame whose mean intensity reaches `ratio` of the clip's typical
    brightness. Several videos open with a few seconds of black or a fade-in."""
    cap, info = open_video(path)
    means = []
    for _ in range(min(max_frames, info.n_frames)):
        ok, frame = cap.read()
        if not ok:
            break
        means.append(float(frame[::8, ::8].mean()))
    cap.release()
    if not means:
        return 0
    means = np.asarray(means)
    typical = np.median(means[len(means) // 2:])
    above = np.nonzero(means >= ratio * typical)[0]
    return int(above[0]) if len(above) else 0
