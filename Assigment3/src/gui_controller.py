"""Threaded application actions with no dependency on Tk widgets."""
from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import perf_counter

from .app_config import Settings, detector_id, load_settings
from .calibration_capture import CAPTURE_FPS, DEFAULT_COUNTDOWN
from .detection import FaceDetector, build_detector
from .gallery import Gallery
from .evaluation_capture import ClipPrompt, ClipReview, RecordingSelection, plan_test_recording, run_test_recording
from .evaluation_manifests import export_evaluation_manifests
from .evaluation_session import EvaluationSession, load_last_session
from .monitor import Resources
from .playback import LatestFrame, LiveOptions, PreviewFrame


@dataclass(frozen=True)
class AppActions:
    live: Callable[..., int]
    enroll: Callable[..., int]
    calibrate: Callable[..., int]
    gallery_overview: Callable[[Settings, Gallery], tuple[tuple[str, ...], str]]
    open_detector: Callable[[Settings], FaceDetector] | None = None


@dataclass(frozen=True)
class ActionResult:
    action: str
    message: str
    error: str | None
    names: tuple[str, ...] | None
    identity_status: str | None


@dataclass(frozen=True)
class ConsentRequest:
    prompt: str
    response: Queue[bool]


@dataclass(frozen=True)
class RecordingPromptRequest:
    info: ClipPrompt
    response: Queue[str]


@dataclass(frozen=True)
class RecordingReviewRequest:
    info: ClipReview
    response: Queue[str]


class GuiController:
    """Owns one application worker, one pending preview, and one consent request."""

    def __init__(
        self, config: Path, actions: AppActions, project: Path, *,
        resources: Callable[[], Resources] | None = None,
    ):
        self.config_path = config
        self.actions = actions
        self.project = project
        self.evaluation_session = load_last_session(project)
        self.last_test_session: EvaluationSession | None = None
        self._resources = resources
        settings = load_settings(config)
        self.gallery_path = settings.gallery
        self.frames = LatestFrame()
        self._options = LiveOptions(
            settings.identity_enabled, settings.age_gender.enabled, settings.expression.enabled, True, True,
        )
        self._options_lock = Lock()
        self._results: Queue[ActionResult] = Queue(maxsize=1)
        self._consents: Queue[ConsentRequest] = Queue(maxsize=1)
        self._recording_prompts: Queue[RecordingPromptRequest] = Queue(maxsize=1)
        self._recording_reviews: Queue[RecordingReviewRequest] = Queue(maxsize=1)
        self._worker: Thread | None = None
        self._stop = Event()
        self.action = ""

    @property
    def busy(self) -> bool:
        return self._worker is not None

    @property
    def running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def options(self) -> LiveOptions:
        with self._options_lock:
            return self._options

    def set_options(self, options: LiveOptions) -> None:
        with self._options_lock:
            self._options = options

    def refresh(self) -> None:
        self._start("refresh", lambda settings, gallery: "Ready")

    def select_session(self, path: Path | None = None) -> EvaluationSession:
        if self.busy:
            raise RuntimeError("Stop the current operation before switching sessions.")
        if path is None:
            session = EvaluationSession.create(self.project)
        else:
            session = EvaluationSession.open(self.project, path)
            session.remember()
        self.evaluation_session = session
        return session

    def export_session(self, *, test_mode: bool = False) -> tuple[Path, ...]:
        if self.busy:
            raise RuntimeError("Stop recording before exporting manifests.")
        session = self.last_test_session if test_mode else self.evaluation_session
        if session is None:
            raise ValueError("Start a test-mode recording first." if test_mode else "Create or select an evaluation session first.")
        return export_evaluation_manifests(session, load_settings(self.config_path))

    def start_live(self, source: str, save_log: bool) -> None:
        def run(settings: Settings, gallery: Gallery) -> str:
            path = self._log_path("v3", "replay") if save_log else None
            args = Namespace(source=source, no_gui=True, log=path)
            self.actions.live(
                args, settings, gallery, options=self.options, preview=self.frames.put,
                stop=self._stop, resources=self._resources,
            )
            message = "Stopped" if self._stop.is_set() else "Playback finished"
            return f"{message}. Log saved to {path.name}" if path is not None else message

        self._start("live", run)

    def enroll(
        self, source: str, name: str, *, consent: bool, replace: bool,
        countdown: float | None = None, interval: float | None = None,
        record_s1: bool = False,
    ) -> None:
        if not consent:
            raise ValueError("The volunteer must agree to enroll.")
        session = None
        if record_s1:
            if not source.isdigit():
                raise ValueError("Select a camera source to record S1.")
            session = self.evaluation_session or self.select_session()

        def run(settings: Settings, gallery: Gallery) -> str:
            options = self.options()
            args = Namespace(source=source, name=name, replace=replace, no_gui=True,
                             aligned=options.aligned, mirror=options.mirror,
                             countdown=countdown, interval=interval)
            capture = {"evaluation_session": session} if session is not None else {}
            code = self.actions.enroll(
                args, settings, gallery, consent=consent, preview=self.frames.put, stop=self._stop,
                **capture,
            )
            if code == 0:
                return f"Enrolled {name.strip()}"
            if self._stop.is_set():
                return "Enrollment cancelled"
            raise ValueError("Enrollment ended before collecting five usable frames.")

        self._start("enroll", run)

    def delete(self, name: str) -> None:
        def run(settings: Settings, gallery: Gallery) -> str:
            return f"Deleted {name}" if gallery.delete(name) else f"No template for {name}"

        self._start("delete", run)

    def clear(self) -> None:
        self._start("clear", lambda settings, gallery: f"Removed {gallery.clear()} template(s)")

    def calibrate(self, camera: int, names: tuple[str, ...], unknowns: int, seconds: float) -> None:
        if not names or unknowns < 1 or camera < 0:
            raise ValueError("Select at least one enrolled volunteer and one unenrolled volunteer, and a camera.")
        if seconds <= 0 or not isfinite(seconds * CAPTURE_FPS):
            raise ValueError("Seconds per clip must be finite and positive.")
        session = self.evaluation_session

        def run(settings: Settings, gallery: Gallery) -> str:
            if session is None:
                log_path = self._log_path("v1", "calibration")
            else:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                log_path = session.path(f"logs/calibration_{stamp}.jsonl")
            capture = {"evaluation_session": session} if session is not None else {}
            args = Namespace(source=camera, capture_known=names, capture_unknown=unknowns,
                             seconds=seconds, countdown=DEFAULT_COUNTDOWN, log=log_path)
            code = self.actions.calibrate(
                args, settings, gallery, confirm=self._confirm, preview=self.frames.put,
                stop=self._stop, capture_root=self.project / "data" / "identity",
                **capture,
            )
            return (f"Threshold saved. Log saved to {log_path.name}" if code == 0 else "Calibration cancelled")

        self._start("calibrate", run)

    def calibrate_files(self, known: list[tuple[str, Path]], unknown: list[Path]) -> None:
        if not known or not unknown:
            raise ValueError("Select at least one enrolled video and one unenrolled video.")
        known_clips = [(name.strip(), Path(path).resolve()) for name, path in known]
        unknown_clips = [Path(path).resolve() for path in unknown]
        all_paths = [path for _, path in known_clips] + unknown_clips
        if len(set(all_paths)) != len(all_paths):
            raise ValueError("List each independent calibration clip only once.")
        missing = [path.name for path in all_paths if not path.is_file()]
        if missing:
            raise ValueError(f"Calibration video not found: {', '.join(missing)}.")

        def run(settings: Settings, gallery: Gallery) -> str:
            log_path = self._log_path("v1", "calibration")
            args = Namespace(
                source=None, known=[(name, str(path)) for name, path in known_clips], unknown=unknown_clips,
                capture_known=None, capture_unknown=None, seconds=None, countdown=None, log=log_path,
            )
            code = self.actions.calibrate(args, settings, gallery, stop=self._stop)
            return (f"Threshold saved. Log saved to {log_path.name}" if code == 0 else "Calibration cancelled")

        self._start("calibrate", run)

    def start_test_recording(self, camera: int, selection: RecordingSelection, *, countdown: float = DEFAULT_COUNTDOWN) -> None:
        if camera < 0:
            raise ValueError("Enter a non-negative camera index.")
        test_mode = selection.duration_override is not None
        current = None if test_mode else self.evaluation_session
        plan_test_recording(selection, current.read() if current is not None else {})
        if current is None and not test_mode:
            current = self.select_session()

        def run(settings: Settings, gallery: Gallery) -> str:
            missing = set(selection.enrolled) - set(gallery.snapshot().names)
            if selection.section != "selection" and missing:
                raise ValueError(f"These names are absent from the gallery: {', '.join(sorted(missing))}.")
            detector = (
                self.actions.open_detector(settings)
                if self.actions.open_detector is not None
                else build_detector(
                    settings.detector, score_thresh=settings.score_thresh, nms_thresh=settings.nms_thresh,
                    input_size=settings.input_size, device=settings.device,
                )
            )
            signature = detector_id(settings.detector_parts())
            session = current if current is not None else EvaluationSession.create(self.project, test_mode=True)
            if test_mode:
                self.last_test_session = session

            def show_capture(_source, image) -> int | None:
                if self._stop.is_set():
                    return None
                self.frames.put(PreviewFrame(image, perf_counter()))
                return 255

            status, recorded = run_test_recording(
                session, selection, camera, detector, signature, show_capture,
                self._confirm, self._ask_recording_prompt, self._ask_recording_review,
                stop=self._stop, countdown=countdown,
            )
            return f"Recording {status} ({recorded} saved)"

        self._start("evaluation recording", run)

    def take_consent(self) -> ConsentRequest | None:
        try:
            return self._consents.get_nowait()
        except Empty:
            return None

    def take_recording_prompt(self) -> RecordingPromptRequest | None:
        try:
            return self._recording_prompts.get_nowait()
        except Empty:
            return None

    def take_recording_review(self) -> RecordingReviewRequest | None:
        try:
            return self._recording_reviews.get_nowait()
        except Empty:
            return None

    def take_result(self) -> ActionResult | None:
        if self._worker is None or self.running:
            return None
        self._worker.join()
        self._worker = None
        request = self.take_consent()
        if request is not None:
            request.response.put_nowait(False)
        prompt_req = self.take_recording_prompt()
        if prompt_req is not None:
            prompt_req.response.put_nowait("finish")
        review_req = self.take_recording_review()
        if review_req is not None:
            review_req.response.put_nowait("finish")
        self.action = ""
        return self._results.get_nowait()

    def stop(self) -> None:
        self._stop.set()
        self.frames.discard()

    def join(self) -> None:
        if self._worker is not None:
            self._worker.join()

    def _confirm(self, prompt: str) -> bool:
        request = ConsentRequest(prompt, Queue(maxsize=1))
        self._consents.put_nowait(request)
        while not self._stop.is_set():
            try:
                return request.response.get(timeout=0.05) and not self._stop.is_set()
            except Empty:
                continue
        return False

    def _ask_recording_prompt(self, info: ClipPrompt) -> str:
        request = RecordingPromptRequest(info, Queue(maxsize=1))
        self._recording_prompts.put_nowait(request)
        while not self._stop.is_set():
            try:
                choice = request.response.get(timeout=0.05)
                return "finish" if self._stop.is_set() else choice
            except Empty:
                continue
        return "finish"

    def _ask_recording_review(self, info: ClipReview) -> str:
        request = RecordingReviewRequest(info, Queue(maxsize=1))
        self._recording_reviews.put_nowait(request)
        while not self._stop.is_set():
            try:
                choice = request.response.get(timeout=0.05)
                return "finish" if self._stop.is_set() else choice
            except Empty:
                continue
        return "finish"

    def _log_path(self, version: str, label: str) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return self.project / "results" / version / f"{label}_{stamp}.jsonl"

    def _start(self, action: str, operation: Callable[[Settings, Gallery], str]) -> None:
        if self.busy:
            raise RuntimeError("Stop the current operation first.")
        self.frames.discard()
        self._stop = Event()
        self.action = action

        def run() -> None:
            message = ""
            error = None
            try:
                settings = load_settings(self.config_path)
                message = operation(settings, Gallery(settings.gallery))
            except Exception as exc:
                error = str(exc)
            names = identity_status = None
            try:
                settings = load_settings(self.config_path)
                names, identity_status = self.actions.gallery_overview(settings, Gallery(settings.gallery))
            except Exception as exc:
                error = error or str(exc)
            self._results.put_nowait(ActionResult(action, message, error, names, identity_status))

        self._worker = Thread(target=run, name=f"facial-analysis-{action}")
        self._worker.start()
