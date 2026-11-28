"""Capture local, fixed-rate calibration videos for the existing file workflow."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import count
from math import ceil, isclose, isfinite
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

    def __init__(
        self, first: Frame, frame_count: int, write: Callable[[np.ndarray], None], fps: int = CAPTURE_FPS,
    ):
        if fps <= 0:
            raise ValueError("Capture fps must be positive.")
        self.fps = fps
        self.start_time = first.timestamp
        self.end_time = self.start_time + frame_count / fps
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
            slot = self.start_time + self.frames_written / self.fps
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
class CaptureCue:
    start_s: float
    end_s: float
    prompt: str
    tag: str | None = None


@dataclass(frozen=True)
class RecordedSegment:
    start_s: float
    end_s: float
    prompt: str
    tag: str | None = None


@dataclass(frozen=True)
class ClipCaptureMetrics:
    target_fps: int
    achieved_fps: float
    observed_frames: int
    single_face_frames: int
    multi_face_frames: int
    zero_face_frames: int
    actual_segments: tuple[RecordedSegment, ...]
    median_face_width_by_tag: dict[str, float]
    reported_camera_fps: float | None = None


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


def _active_cue_index(elapsed: float, cues: Sequence[CaptureCue]) -> int:
    for idx, cue in enumerate(cues):
        if elapsed < cue.end_s:
            return idx
    return len(cues) - 1


def _build_actual_segments(
    cues: Sequence[CaptureCue],
    cue_first_slot: dict[int, int],
    frame_count: int,
    fps: int,
) -> tuple[RecordedSegment, ...]:
    if not cues:
        return ()
    total_duration = round(frame_count / fps, 3)
    count_cues = len(cues)
    starts: list[float] = [0.0] * count_cues
    for idx in range(1, count_cues):
        upper = total_duration
        for later in range(idx + 1, count_cues):
            if later in cue_first_slot:
                upper = min(upper, round(cue_first_slot[later] / fps, 3))
                break
        if idx in cue_first_slot:
            candidate = round(cue_first_slot[idx] / fps, 3)
        else:
            candidate = round(min(total_duration, cues[idx].start_s), 3)
        starts[idx] = max(starts[idx - 1], min(upper, candidate))
    segments: list[RecordedSegment] = []
    for idx, cue in enumerate(cues):
        seg_start = starts[idx]
        seg_end = starts[idx + 1] if idx + 1 < count_cues else total_duration
        segments.append(RecordedSegment(seg_start, seg_end, cue.prompt, cue.tag))
    return tuple(segments)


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


def _verify_video(
    path: Path, frame_count: int, resolution: tuple[int, int], *, fps: int = CAPTURE_FPS,
) -> None:
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise RuntimeError(f"Could not reopen recorded video {path}.")
        video_fps = video.get(cv2.CAP_PROP_FPS)
        if not isclose(video_fps, fps, rel_tol=0, abs_tol=1e-3):
            raise RuntimeError(f"{path.name} has frame rate {video_fps:g}, expected {fps} fps.")
        decoded = 0
        while True:
            ok, image = video.read()
            if not ok:
                break
            height, width = image.shape[:2]
            if (width, height) != resolution:
                raise RuntimeError(f"{path.name} has resolution {(width, height)}, expected {resolution}.")
            decoded += 1
        duration = decoded / video_fps
        expected_duration = frame_count / fps
        if decoded != frame_count or not isclose(duration, expected_duration, rel_tol=0, abs_tol=1e-3):
            raise RuntimeError(
                f"{path.name} decoded {decoded} frames ({duration:.3f}s), "
                f"expected {frame_count} ({expected_duration:.3f}s)."
            )
    finally:
        video.release()


def _face_warning(face_count: int, face_check: str) -> str | None:
    if face_check == "exact_one":
        return ONE_FACE_WARNING if face_count != 1 else None
    if face_check == "max_one":
        return ONE_FACE_WARNING if face_count > 1 else None
    if face_check in ("none", "unrestricted"):
        return None
    raise ValueError(f"Unknown face_check mode: {face_check!r}")


def _capture_frames(
    path: Path, label: str, plan: CapturePlan, frame_count: int, detector: FaceDetector, show: Preview,
    *, stop: Event | None, manage_window: bool,
    fps: int = CAPTURE_FPS,
    cues: Sequence[CaptureCue] | None = None,
    face_check: str = "exact_one",
    metrics_out: list[ClipCaptureMetrics] | None = None,
) -> tuple[str, tuple[int, int]] | None:
    if fps <= 0:
        raise ValueError("Capture fps must be positive.")
    duration = frame_count / fps
    with ExitStack() as resources:
        source = FrameSource(str(plan.camera_index), width=1280, height=720)
        if manage_window:
            resources.callback(cv2.destroyAllWindows)
        resources.callback(source.release)
        cap = getattr(source, "cap", None)
        if cap is not None and fps != CAPTURE_FPS:
            cap.set(cv2.CAP_PROP_FPS, fps)
        raw_cap_fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else None
        reported_camera_fps = (
            float(raw_cap_fps)
            if isinstance(raw_cap_fps, (int, float)) and not isinstance(raw_cap_fps, bool)
            and isfinite(float(raw_cap_fps)) and float(raw_cap_fps) > 0
            else None
        )
        countdown_end = perf_counter() + plan.countdown
        recording = None
        observed_frames = 0
        single_face_frames = 0
        multi_face_frames = 0
        zero_face_frames = 0
        last_recorded_ts = 0.0
        cue_first_slot: dict[int, int] = {}
        face_widths_by_tag: dict[str, list[float]] = {}
        # With no face checks, keep at most one preview inference in flight and
        # leave the video writer and source timestamps on the capture thread.
        preview_worker = (
            resources.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture-preview"))
            if face_check == "none" else None
        )
        pending_detection = None
        preview_error = False
        detections = []
        for frame_number, frame in enumerate(source):
            if stop is not None and stop.is_set():
                return None
            height, width = frame.image.shape[:2]
            active_cue_idx: int | None = None
            if recording is None and frame.timestamp >= countdown_end:
                started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
                resolution = (width, height)
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, resolution)
                resources.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError(f"VideoWriter could not open {path}.")
                recording = FixedRateResampler(frame, frame_count, writer.write, fps=fps)
                observed_frames = 1
                last_recorded_ts = frame.timestamp
                if cues:
                    active_cue_idx = 0
                    cue_first_slot[0] = 0
            elif recording is not None:
                if (width, height) != resolution:
                    raise RuntimeError(f"Camera resolution changed during recording of {path.name}.")
                recording.add(frame)
                observed_frames += 1
                last_recorded_ts = frame.timestamp
                if cues:
                    frame_elapsed = max(0.0, frame.timestamp - recording.start_time)
                    active_cue_idx = _active_cue_index(frame_elapsed, cues)
                    if active_cue_idx not in cue_first_slot and recording.frames_written < frame_count:
                        cue_first_slot[active_cue_idx] = recording.frames_written

            if preview_worker is None:
                detections = detector.detect(frame.image)
            else:
                if pending_detection is not None and pending_detection.done():
                    try:
                        detections = pending_detection.result()
                    except Exception:
                        preview_error = True
                        detections = []
                    pending_detection = None
                if frame_number % 5 == 0 and pending_detection is None and not preview_error:
                    pending_detection = preview_worker.submit(detector.detect, frame.image.copy())
            if recording is not None and preview_worker is None:
                face_count = len(detections)
                if face_count == 0:
                    zero_face_frames += 1
                elif face_count == 1:
                    single_face_frames += 1
                    if cues and active_cue_idx is not None:
                        tag = cues[active_cue_idx].tag
                        if tag:
                            width_px = float(detections[0].box[2] - detections[0].box[0])
                            if width_px > 0:
                                face_widths_by_tag.setdefault(tag, []).append(width_px)
                else:
                    multi_face_frames += 1

            view, preview_faces = prepare_preview(frame.image, detections, mirror=True)
            for face in preview_faces:
                draw_detection(view, face)
            now = perf_counter()
            remaining = max(0, ceil(countdown_end - now))
            elapsed = min(duration, max(0.0, now - recording.start_time)) if recording is not None else 0.0
            warning = "Face preview is unavailable." if preview_error else _face_warning(len(detections), face_check)
            if cues is None:
                draw_capture_status(view, [
                    f"Clip: {label}", f"Countdown: {remaining} s", f"Recorded: {elapsed:.1f} / {duration:.1f} s",
                    f"Faces detected: {len(detections)}", "Q / Esc: cancel" if manage_window else "Stop to cancel",
                ], warning=warning)
            else:
                if recording is None:
                    cue_banner = f"Get ready in {remaining} s · {cues[0].prompt}"
                    lines = [
                        f"Clip: {label}",
                        f"Duration: {duration:.1f} s ({fps} fps)",
                        f"Faces detected: {len(detections)}",
                        "Q / Esc: cancel" if manage_window else "Stop to cancel",
                    ]
                else:
                    disp_cue = cues[_active_cue_index(elapsed, cues)]
                    tag_prefix = f"[{disp_cue.tag}] " if disp_cue.tag else ""
                    cue_banner = f"{tag_prefix}{disp_cue.prompt}"
                    remaining_rec = max(0.0, duration - elapsed)
                    lines = [
                        f"Clip: {label}",
                        f"Remaining: {remaining_rec:.1f} s ({elapsed:.1f} / {duration:.1f} s recorded)",
                        f"Faces detected: {len(detections)}",
                        "Q / Esc: cancel" if manage_window else "Stop to cancel",
                    ]
                draw_capture_status(view, lines, warning=warning, highlight=cue_banner)
            if show(source, view) is None:
                return None
            if recording is not None and perf_counter() >= recording.end_time:
                recording.write_before(recording.end_time)
                if metrics_out is not None:
                    span = max(duration, last_recorded_ts - recording.start_time)
                    achieved_fps = observed_frames / span if span > 0 else 0.0
                    actual_segments = _build_actual_segments(cues, cue_first_slot, recording.frames_written, fps) if cues else ()
                    median_widths = {
                        tag: round(float(np.median(vals)), 1)
                        for tag, vals in face_widths_by_tag.items()
                        if vals
                    }
                    metrics_out.append(ClipCaptureMetrics(
                        target_fps=fps,
                        achieved_fps=achieved_fps,
                        observed_frames=observed_frames,
                        single_face_frames=single_face_frames,
                        multi_face_frames=multi_face_frames,
                        zero_face_frames=zero_face_frames,
                        actual_segments=actual_segments,
                        median_face_width_by_tag=median_widths,
                        reported_camera_fps=reported_camera_fps,
                    ))
                return started_at, resolution
    if stop is not None and stop.is_set():
        return None
    raise RuntimeError(f"Camera {plan.camera_index} stopped before {path.name} was complete.")


def _record_clip(
    path: Path, label: str, name: str | None, plan: CapturePlan, frame_count: int,
    detector: FaceDetector, show: Preview, *, stop: Event | None, manage_window: bool,
    fps: int = CAPTURE_FPS,
    cues: Sequence[CaptureCue] | None = None,
    face_check: str = "exact_one",
    overwrite: bool = False,
    metrics_out: list[ClipCaptureMetrics] | None = None,
) -> RecordedClip | None:
    if fps <= 0:
        raise ValueError("Capture fps must be positive.")
    if overwrite:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.stem}.", suffix=path.suffix or ".mp4", delete=False,
        ) as handle:
            target = Path(handle.name)
    else:
        # Reserve our own output exclusively before passing it to OpenCV.
        path.touch(exist_ok=False)
        target = path
    completed = False
    try:
        captured = _capture_frames(
            target, label, plan, frame_count, detector, show, stop=stop, manage_window=manage_window,
            fps=fps, cues=cues, face_check=face_check, metrics_out=metrics_out,
        )
        if captured is None:
            return None
        started_at, resolution = captured
        _verify_video(target, frame_count, resolution, fps=fps)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if overwrite:
            target.replace(path)
        clip = RecordedClip(
            path.name, name, "known" if name is not None else "unknown", started_at,
            frame_count / fps, frame_count, resolution, True, digest,
        )
        completed = True
        return clip
    finally:
        if not completed:
            target.unlink(missing_ok=True)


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
