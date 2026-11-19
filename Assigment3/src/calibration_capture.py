"""Capture local, fixed-rate calibration videos for the existing file workflow."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import count
from math import ceil, isclose
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
import numpy as np

from .detection import FaceDetector
from .overlay import draw_capture_status, draw_detection, prepare_preview
from .structures import Frame
from .video import FrameSource

CAPTURE_FPS = 15
DEFAULT_SECONDS = 15.0
DEFAULT_COUNTDOWN = 3.0
ONE_FACE_WARNING = "Only one person may be in the frame"


class FixedRateResampler:
    """Write each output slot using the newest frame received by that slot."""

    def __init__(self, first: Frame, frame_count: int, write: Callable[[np.ndarray], None]):
        self.start_time = first.timestamp
        self.end_time = self.start_time + frame_count / CAPTURE_FPS
        self.frame_count = frame_count
        self.frames_written = 0
        self._latest = first.image.copy()
        self._write = write

    def add(self, frame: Frame) -> None:
        # Fill earlier slots before updating the frame. A slot at the same time
        # as this observation uses this new frame, even if written later.
        self.write_before(frame.timestamp)
        self._latest = frame.image.copy()

    def write_before(self, cutoff: float) -> None:
        while self.frames_written < self.frame_count:
            slot = self.start_time + self.frames_written / CAPTURE_FPS
            if slot >= cutoff:
                break
            self._write(self._latest)
            self.frames_written += 1


@dataclass(frozen=True)
class CapturePlan:
    camera_index: int
    known_names: list[str]
    unknown_count: int
    seconds: float
    countdown: float


@dataclass(frozen=True)
class RecordedClip:
    file: str
    name: str | None
    role: str
    started_at: str
    duration_s: float
    frame_count: int
    resolution: tuple[int, int]
    consent_confirmed: bool
    sha256: str


@dataclass(frozen=True)
class CaptureSession:
    directory: Path
    clips: list[RecordedClip]
    status: str


Preview = Callable[[FrameSource, np.ndarray], int | None]


def _new_session_directory(root: Path, created_at: datetime) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stem = created_at.strftime("calib_%Y%m%d_%H%M%S")
    for index in count(1):
        name = stem if index == 1 else f"{stem}_{index}"
        directory = root / name
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory


def _clip_path(directory: Path, stem: str, used: set[str]) -> Path:
    for index in count(1):
        suffix = "" if index == 1 else f"_{index}"
        name = f"{stem}{suffix}.mp4"
        if name.casefold() not in used:
            used.add(name.casefold())
            return directory / name


def _verify_video(path: Path, frame_count: int, resolution: tuple[int, int]) -> None:
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise RuntimeError(f"Could not reopen recorded video {path}.")
        fps = video.get(cv2.CAP_PROP_FPS)
        if not isclose(fps, CAPTURE_FPS, rel_tol=0, abs_tol=1e-3):
            raise RuntimeError(f"{path.name} has frame rate {fps:g}, expected {CAPTURE_FPS} fps.")
        decoded = 0
        while True:
            ok, image = video.read()
            if not ok:
                break
            height, width = image.shape[:2]
            if (width, height) != resolution:
                raise RuntimeError(f"{path.name} has resolution {(width, height)}, expected {resolution}.")
            decoded += 1
        duration = decoded / fps
        expected_duration = frame_count / CAPTURE_FPS
        if decoded != frame_count or not isclose(duration, expected_duration, rel_tol=0, abs_tol=1e-3):
            raise RuntimeError(
                f"{path.name} decoded {decoded} frames ({duration:.3f}s), "
                f"expected {frame_count} ({expected_duration:.3f}s)."
            )
    finally:
        video.release()


def _capture_frames(
    path: Path, label: str, plan: CapturePlan, frame_count: int, detector: FaceDetector, show: Preview,
    *, stop: Event | None, manage_window: bool,
) -> tuple[str, tuple[int, int]] | None:
    duration = frame_count / CAPTURE_FPS
    with ExitStack() as resources:
        source = FrameSource(str(plan.camera_index), width=1280, height=720)
        if manage_window:
            resources.callback(cv2.destroyAllWindows)
        resources.callback(source.release)
        countdown_end = perf_counter() + plan.countdown
        recording = None
        for frame in source:
            if stop is not None and stop.is_set():
                return None
            height, width = frame.image.shape[:2]
            if recording is None and frame.timestamp >= countdown_end:
                started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
                resolution = (width, height)
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), CAPTURE_FPS, resolution)
                resources.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError(f"VideoWriter could not open {path}.")
                recording = FixedRateResampler(frame, frame_count, writer.write)
            elif recording is not None:
                if (width, height) != resolution:
                    raise RuntimeError(f"Camera resolution changed during recording of {path.name}.")
                recording.add(frame)

            detections = detector.detect(frame.image)
            view, preview_faces = prepare_preview(frame.image, detections, mirror=True)
            for face in preview_faces:
                draw_detection(view, face)
            now = perf_counter()
            remaining = max(0, ceil(countdown_end - now))
            elapsed = min(duration, now - recording.start_time) if recording is not None else 0.0
            draw_capture_status(view, [
                f"Clip: {label}", f"Countdown: {remaining} s", f"Recorded: {elapsed:.1f} / {duration:.1f} s",
                f"Faces detected: {len(detections)}", "Q / Esc: cancel" if manage_window else "Stop to cancel",
            ], warning=ONE_FACE_WARNING if len(detections) != 1 else None)
            if show(source, view) is None:
                return None
            if recording is not None and perf_counter() >= recording.end_time:
                recording.write_before(recording.end_time)
                return started_at, resolution
    if stop is not None and stop.is_set():
        return None
    raise RuntimeError(f"Camera {plan.camera_index} stopped before {path.name} was complete.")


def _record_clip(
    path: Path, label: str, name: str | None, plan: CapturePlan, frame_count: int,
    detector: FaceDetector, show: Preview, *, stop: Event | None, manage_window: bool,
) -> RecordedClip | None:
    # Reserve our own output exclusively before passing it to OpenCV.
    path.touch(exist_ok=False)
    completed = False
    try:
        captured = _capture_frames(path, label, plan, frame_count, detector, show, stop=stop, manage_window=manage_window)
        if captured is None:
            return None
        started_at, resolution = captured
        _verify_video(path, frame_count, resolution)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        clip = RecordedClip(
            path.name, name, "known" if name is not None else "unknown", started_at,
            frame_count / CAPTURE_FPS, frame_count, resolution, True, digest,
        )
        completed = True
        return clip
    finally:
        if not completed:
            path.unlink(missing_ok=True)


def terminal_consent(prompt: str) -> bool:
    return input(f"{prompt} Type yes once this person has agreed to be recorded: ").strip().lower() == "yes"


def capture_session(
    root: Path, plan: CapturePlan, detector: FaceDetector, show: Preview, *,
    confirm: Callable[[str], bool] | None = None, stop: Event | None = None, manage_window: bool = True,
) -> CaptureSession:
    print("These clips are used only to set the identity threshold. They are stored locally in "
          "data/identity/ and should be deleted after the course.")
    confirm = terminal_consent if confirm is None else confirm
    frame_count = ceil(plan.seconds * CAPTURE_FPS)
    created_at = datetime.now().astimezone()
    directory = _new_session_directory(root, created_at)
    requests = []
    for name in plan.known_names:
        safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)[:80].strip(" .") or "participant"
        requests.append((name, name, f"known_{safe_name}"))
    requests.extend(
        (None, f"unenrolled volunteer {index}", f"unknown_{index}") for index in range(1, plan.unknown_count + 1)
    )
    clips: list[RecordedClip] = []
    used_files: set[str] = set()
    status = "failed"
    try:
        for name, label, stem in requests:
            prompt = f"Next clip: {label} alone in front of the camera."
            if (stop is not None and stop.is_set()) or not confirm(prompt):
                status = "cancelled"
                break
            path = _clip_path(directory, stem, used_files)
            clip = _record_clip(
                path, label, name, plan, frame_count, detector, show, stop=stop, manage_window=manage_window,
            )
            if clip is None:
                status = "cancelled"
                break
            clips.append(clip)
            print(f"Saved {clip.file}")
        else:
            status = "completed"
    except (EOFError, KeyboardInterrupt):
        status = "cancelled"
    finally:
        resolutions = {clip.resolution for clip in clips}
        report = {
            "status": status, "camera_index": plan.camera_index, "created_at": created_at.isoformat(),
            "resolution": next(iter(resolutions)) if len(resolutions) == 1 else None, "fps": CAPTURE_FPS,
            "requested_seconds": plan.seconds, "countdown_seconds": plan.countdown,
            "clips": [asdict(clip) for clip in clips],
        }
        with (directory / "session.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    return CaptureSession(directory, clips, status)
