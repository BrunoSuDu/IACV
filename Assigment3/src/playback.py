"""Shared playback pacing, frame delivery and JSONL output."""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
from typing import TextIO

import numpy as np

from .structures import Frame


@dataclass(frozen=True)
class LiveOptions:
    identity: bool
    age_gender: bool
    expression: bool
    mirror: bool
    aligned: bool
    frame_step: int = 1


@dataclass(frozen=True)
class LiveStatus:
    identity_state: str
    tau: float | None
    detector: str
    detector_device: str
    encoder_device: str | None
    attribute_modules: dict[str, dict[str, object]]


def identity_status_text(state: str, tau: float | None) -> str:
    if state == "verified" and tau is not None:
        return f"Validated threshold {tau:.3f}"
    if state == "default" and tau is not None:
        return f"Default threshold {tau:.3f}"
    return {
        "empty": "Gallery is empty",
        "disabled": "Identity off",
        "unavailable": "Identity unavailable",
    }[state]


@dataclass
class PreviewFrame:
    image: np.ndarray
    received_at: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    status: LiveStatus | None = None
    done: Event = field(default_factory=Event, init=False)
    submitted_at: float | None = field(default=None, init=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def present(self, submit: Callable[[], None]) -> float | None:
        with self._lock:
            if self.done.is_set():
                return None
            submit()
            self.submitted_at = perf_counter()
            self.done.set()
            return self.submitted_at

    def discard(self) -> None:
        with self._lock:
            self.done.set()

    @property
    def display_latency_ms(self) -> float | None:
        if self.submitted_at is None:
            return None
        return (self.submitted_at - self.received_at) * 1000


class LatestFrame:
    """A one-frame mailbox. Publishing drops any preview still waiting to be shown."""

    def __init__(self):
        self._lock = Lock()
        self._frame: PreviewFrame | None = None

    def put(self, frame: PreviewFrame) -> None:
        with self._lock:
            previous, self._frame = self._frame, frame
        if previous is not None:
            previous.discard()

    def take(self) -> PreviewFrame | None:
        with self._lock:
            frame, self._frame = self._frame, None
        return frame

    def discard(self) -> None:
        frame = self.take()
        if frame is not None:
            frame.discard()


class VideoPacer:
    """Limit frame delivery to source media intervals, including skipped frames."""

    def __init__(self, fps: float | None, clock: Callable[[], float] = perf_counter):
        self._interval = 1 / fps if fps else 0.0
        self._clock = clock
        self._last_media: float | None = None
        self._last_delivery: float | None = None

    def wait(self, media_time: float | None, stop: Event) -> bool:
        if self._last_delivery is not None:
            interval = self._interval
            if media_time is not None and self._last_media is not None:
                interval = max(interval, media_time - self._last_media)
            if stop.wait(max(0.0, self._last_delivery + interval - self._clock())):
                return False
        self._last_media = media_time
        self._last_delivery = self._clock()
        return not stop.is_set()


def open_log(path: Path | None) -> AbstractContextManager[TextIO | None]:
    if path is None:
        return nullcontext()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("x", encoding="utf-8")


def write_log(log: TextIO | None, row: dict[str, object]) -> None:
    if log is not None:
        log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def frame_row(frame: Frame, *, processed: bool) -> dict[str, object]:
    return {
        "frame_index": frame.index,
        "source_time_s": frame.media_time,
        "capture_monotonic_s": frame.timestamp,
        "processed": processed,
    }


class PlaybackLog:
    """Keep source order while waiting briefly for the main thread to present a frame."""

    _MAX_PENDING = 8
    _PRESENT_WAIT_S = 0.15

    def __init__(self, stream: TextIO | None):
        self._stream = stream
        self._pending: deque[tuple[dict, PreviewFrame | None]] = deque()

    def add(self, row: dict, preview: PreviewFrame | None = None) -> None:
        if self._stream is None:
            return
        self._pending.append((row, preview))
        self._flush()

    def finish(self, *, cancelled: bool = False) -> None:
        self._flush(final=True, cancelled=cancelled)

    def _flush(self, *, final: bool = False, cancelled: bool = False) -> None:
        while self._pending:
            row, preview = self._pending[0]
            if preview is not None and not preview.done.is_set():
                if not final and len(self._pending) < self._MAX_PENDING:
                    return
                if cancelled or not preview.done.wait(self._PRESENT_WAIT_S):
                    preview.discard()
            self._pending.popleft()
            if row["processed"]:
                latency = preview.display_latency_ms if preview is not None else None
                row["timings_ms"]["display_latency"] = latency
                row["displayed"] = latency is not None
            write_log(self._stream, row)
