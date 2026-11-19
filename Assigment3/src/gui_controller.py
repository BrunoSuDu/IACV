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

from .app_config import Settings, load_settings
from .calibration_capture import CAPTURE_FPS, DEFAULT_COUNTDOWN
from .gallery import Gallery
from .playback import LatestFrame, LiveOptions


@dataclass(frozen=True)
class AppActions:
    live: Callable[..., int]
    enroll: Callable[..., int]
    calibrate: Callable[..., int]
    gallery_overview: Callable[[Settings, Gallery], tuple[tuple[str, ...], str]]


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


class GuiController:
    """Owns one application worker, one pending preview, and one consent request."""

    def __init__(self, config: Path, actions: AppActions, project: Path):
        self.config_path = config
        self.actions = actions
        self.project = project
        settings = load_settings(config)
        self.gallery_path = settings.gallery
        self.frames = LatestFrame()
        self._options = LiveOptions(
            settings.identity_enabled, settings.age_gender.enabled, settings.expression.enabled, True, True,
        )
        self._options_lock = Lock()
        self._results: Queue[ActionResult] = Queue(maxsize=1)
        self._consents: Queue[ConsentRequest] = Queue(maxsize=1)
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

    def start_live(self, source: str, save_log: bool) -> None:
        def run(settings: Settings, gallery: Gallery) -> str:
            path = self._log_path("v3", "replay") if save_log else None
            args = Namespace(source=source, no_gui=True, log=path)
            self.actions.live(args, settings, gallery, options=self.options, preview=self.frames.put, stop=self._stop)
            message = "Stopped" if self._stop.is_set() else "Playback finished"
            return f"{message}. Log saved to {path.name}" if path is not None else message

        self._start("live", run)

    def enroll(self, source: str, name: str, *, consent: bool, replace: bool) -> None:
        if not consent:
            raise ValueError("The volunteer must agree to enroll.")

        def run(settings: Settings, gallery: Gallery) -> str:
            options = self.options()
            args = Namespace(source=source, name=name, replace=replace, no_gui=True,
                             aligned=options.aligned, mirror=options.mirror)
            code = self.actions.enroll(
                args, settings, gallery, consent=consent, preview=self.frames.put, stop=self._stop,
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

        def run(settings: Settings, gallery: Gallery) -> str:
            log_path = self._log_path("v1", "calibration")
            args = Namespace(source=camera, capture_known=names, capture_unknown=unknowns,
                             seconds=seconds, countdown=DEFAULT_COUNTDOWN, log=log_path)
            code = self.actions.calibrate(
                args, settings, gallery, confirm=self._confirm, preview=self.frames.put,
                stop=self._stop, capture_root=self.project / "data" / "identity",
            )
            return (f"Threshold saved. Log saved to {log_path.name}" if code == 0 else "Calibration cancelled")

        self._start("calibrate", run)

    def take_consent(self) -> ConsentRequest | None:
        try:
            return self._consents.get_nowait()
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
