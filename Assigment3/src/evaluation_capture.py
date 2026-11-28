"""Recording plans and capture for S1, S2, and the evaluation test blocks."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite
from pathlib import Path
from threading import Event

from .calibration_capture import (
    CAPTURE_FPS, DEFAULT_COUNTDOWN, CaptureCue, CapturePlan, CaptureSession, ClipCaptureMetrics, Preview,
    RecordedClip, _record_clip, terminal_consent,
)
from .detection import FaceDetector
from .evaluation_session import EvaluationSession, enrolled_filename, next_unenrolled

PERF_FPS = 30
LOW_FPS_WARN_RATIO = 0.9
SECTION_TITLES = {
    "selection": "Detector selection and performance",
    "s3": "S3 test",
    "scene": "System scenarios",
}
# Sections offered in the GUI. Identity uses phone photos and window FPS uses the scene replays,
# so only the system scenarios are recorded with the camera.
VISIBLE_SECTIONS = ("scene",)
SECTION_NOTICES = {
    "selection": "Record this block first",
    "s3": "Record S3 at a different time or on another day than S1/S2.",
}
S1_CUES = (
    CaptureCue(0, 8, "Look straight at the camera and stay still", "frontal"),
    CaptureCue(8, 14, "Turn your head left and right (about 30°)", "yaw"),
    CaptureCue(14, 20, "Smile and change expressions; keep your face visible", "expression"),
)
S2_PROMPT = "Natural frontal face, small movements (use a different spot or light than S1)"
S3_CUES = (
    CaptureCue(0, 5, "Come close, face large and frontal", "frontal"),
    CaptureCue(5, 10, "Clearly turn or tilt your head", "yaw"),
    CaptureCue(10, 15, "Step back, far from the camera", "far"),
    CaptureCue(15, 20, "Dim the lights", "dark"),
    CaptureCue(20, 25, "Cover half of your face (hand or mask)", "occluded"),
)


@dataclass(frozen=True)
class ScenarioCue(CaptureCue):
    expected_count: int = 0
    present_identities: tuple[str, ...] = ()


@dataclass(frozen=True)
class Shot:
    clip_id: str
    purpose: str
    file: str
    participants: tuple[str, ...]
    enrolled: tuple[str, ...]
    cues: tuple[CaptureCue, ...]
    fps: int = CAPTURE_FPS
    face_check: str = "max_one"
    optional: bool = False
    scenario: dict | None = None

    @property
    def filename(self) -> str:
        return Path(self.file).name

    @property
    def duration_s(self) -> float:
        return self.cues[-1].end_s


@dataclass(frozen=True)
class RecordingSelection:
    section: str
    enrolled: tuple[str, ...] = ()
    count: int = 1
    scenario_names: tuple[str, ...] = ()
    scenario_guest: str | None = None
    duration_override: float | None = None


@dataclass(frozen=True)
class TestPlan:
    shots: tuple[Shot, ...]
    new_guests: tuple[str, ...] = ()


def identity_shot(purpose: str, name: str, *, enrolled: bool, cues: tuple[CaptureCue, ...]) -> Shot:
    filename = enrolled_filename(name) if enrolled else f"{name}.mp4"
    return Shot(
        name, purpose, f"{purpose}/{filename}", (name,), (name,) if enrolled else (), cues,
        face_check="exact_one" if purpose == "s2" else "max_one",
    )


def _performance_shots(count: int) -> tuple[Shot, ...]:
    if not 2 <= count <= 99:
        raise ValueError("Enter between 2 and 99 people for the detector selection block.")
    people = tuple(f"Volunteer {index}" for index in range(1, count + 1))
    one, two = people[:2]
    shots = [
        Shot(
            "perf_2p", "selection", "selection/perf_2p.mp4", people[:2], (),
            (CaptureCue(0, 60, f"{one} and {two} together, move naturally"),), PERF_FPS, "none",
        ),
        Shot(
            "perf_1p", "perf", "perf/perf_1p.mp4", (one,), (),
            (
                CaptureCue(0, 20, f"{one} natural frontal movement (sit still after 20 s)"),
                CaptureCue(20, 40, "Sit still", "stable_segment"),
                CaptureCue(40, 60, f"{one} natural movement (still segment is over)"),
            ), PERF_FPS, "none",
        ),
    ]
    if count >= 4:
        subjects = ", ".join(people[:-1]) + f" and {people[-1]}" if count == 4 else f"All {count} volunteers"
        shots.append(Shot(
            "perf_4p", "perf", "perf/perf_4p.mp4", people, (),
            (CaptureCue(0, 60, f"{subjects} together (optional)"),), PERF_FPS, "none", optional=True,
        ))
    return tuple(shots)


def _scenario_shots(first: str, second: str, guest: str) -> tuple[Shot, ...]:
    pair = (first, second)
    solo = (first,)

    def scene(
        number: int, title: str, kind: str, participants: tuple[str, ...], registered: tuple[str, ...],
        cues: tuple[ScenarioCue, ...], expected: str, threshold: str, value: float | int,
    ) -> Shot:
        clip_id = f"scene{number}"
        return Shot(
            clip_id, "scene", f"scene/{clip_id}.mp4", participants, registered, cues,
            # GUI replays are paced at the source frame rate, so window FPS is measured on scene4 and
            # the clips must be recorded above the 25 FPS target.
            fps=PERF_FPS,
            face_check="max_one" if len(participants) == 1 else "unrestricted",
            scenario={
                "name": f"Scene {number} - {title}", "type": kind, "expected_behavior": expected, threshold: value,
            },
        )

    return (
        scene(
            1, "Single and multiple faces", "single_multi", pair, pair,
            (
                # The first 10 s double as the steady segment for the output-stability measurement.
                ScenarioCue(0, 10, f"Only {first} in frame; sit still", expected_count=1, present_identities=solo),
                ScenarioCue(10, 20, f"{second} walks in, both in frame", expected_count=2, present_identities=pair),
            ),
            "Detected face count matches annotated count on >= 85% of frames", "min_exact_count_rate", 0.85,
        ),
        scene(
            2, "Enter and leave field of view", "enter_leave", solo, solo,
            (
                ScenarioCue(0, 4, "Empty frame, keep the camera still", expected_count=0),
                ScenarioCue(4, 12, f"{first} walks in and stays", expected_count=1, present_identities=solo),
                ScenarioCue(12, 20, f"{first} leaves; keep the frame empty", expected_count=0),
            ),
            "Zero false boxes while the frame is empty. Count extra boxes while present.",
            "max_false_box_frames", 0,
        ),
        scene(
            3, "Pose, distance, and illumination changes", "conditions", solo, solo,
            (
                ScenarioCue(0, 8, "Turn your head", "pose", 1, solo),
                ScenarioCue(8, 16, "Walk away and come back", "distance", 1, solo),
                ScenarioCue(16, 24, "Lights off or side light", "light", 1, solo),
            ),
            "Report detection coverage and uncertain/unavailable rates by condition", "min_detection_coverage", 0.70,
        ),
        scene(
            4, "Two enrolled people simultaneously", "two_enrolled", pair, pair,
            (ScenarioCue(0, 15, f"{first} and {second} together, move naturally", expected_count=2,
                         present_identities=pair),),
            f"Both {first} and {second} confirmed on >= 80% of target faces using validated tau",
            "min_person_correct_rate", 0.80,
        ),
        scene(
            5, "Unenrolled person appears", "unenrolled", (guest,), (),
            (ScenarioCue(0, 15, f"{guest} moves naturally", expected_count=1),),
            "Unenrolled person rejected as Unknown (valid embedding < validated tau) on >= 90% of target faces",
            "min_rejection_rate", 0.90,
        ),
    )


def plan_test_recording(selection: RecordingSelection, state: dict) -> TestPlan:
    section = selection.section
    names = selection.enrolled
    if len(set(names)) != len(names):
        raise ValueError("Select distinct enrolled volunteers.")
    guests = state.get("participants", {}).get("unenrolled", {})
    new_guests: tuple[str, ...] = ()
    if section == "selection":
        shots = _performance_shots(selection.count)
    elif section == "s3":
        if not names or not 1 <= selection.count <= 99:
            raise ValueError("S3 needs at least one enrolled and one unenrolled volunteer.")
        previous = tuple(label for label, purpose in guests.items() if purpose == "s3")[:selection.count]
        new_guests = next_unenrolled(state, selection.count - len(previous))
        shots = tuple(identity_shot("s3", name, enrolled=True, cues=S3_CUES) for name in names) + tuple(
            identity_shot("s3", label, enrolled=False, cues=S3_CUES) for label in (*previous, *new_guests)
        )
    elif section == "scene":
        pair = selection.scenario_names
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair).issubset(names):
            raise ValueError("Choose two different volunteers from the selected gallery names for P1 and P2.")
        for name in pair:
            enrolled_filename(name)
        guest = selection.scenario_guest
        if guest is None:
            new_guests = next_unenrolled(state, 1)
            guest = new_guests[0]
        elif guests.get(guest) not in ("s3", "scene"):
            raise ValueError("Choose an S3 or scenario volunteer, or assign a new number for Scene 5.")
        shots = _scenario_shots(*pair, guest)
    else:
        raise ValueError("Select an evaluation recording block.")

    duration = selection.duration_override
    if duration is not None:
        if duration <= 0 or not isfinite(duration * PERF_FPS):
            raise ValueError("Enter a finite, positive test duration in seconds.")
        shots = tuple(replace(shot, cues=tuple(
            replace(cue, start_s=cue.start_s * duration / shot.duration_s,
                    end_s=cue.end_s * duration / shot.duration_s)
            for cue in shot.cues
        )) for shot in shots)
    return TestPlan(shots, new_guests)


def clip_record(
    shot: Shot, clip: RecordedClip, metrics: ClipCaptureMetrics, detector_signature: str,
) -> dict:
    segments = []
    for cue, observed in zip(shot.cues, metrics.actual_segments, strict=True):
        row = asdict(observed)
        if isinstance(cue, ScenarioCue):
            row.update(expected_count=cue.expected_count, present_identities=cue.present_identities)
        segments.append(row)
    return {
        **asdict(clip), "file": shot.file, "clip_id": shot.clip_id, "purpose": shot.purpose,
        "participants": shot.participants, "enrolled": shot.enrolled,
        "detector_signature": detector_signature, "segments": segments, "scenario": shot.scenario,
        "fps": metrics.target_fps, "metrics": {key: value for key, value in asdict(metrics).items()
                                              if key != "actual_segments"},
    }


def record_shot(
    shot: Shot, path: Path, camera: int, detector: FaceDetector, show: Preview, *,
    stop: Event | None = None, countdown: float = DEFAULT_COUNTDOWN, manage_window: bool = False,
) -> tuple[RecordedClip, ClipCaptureMetrics] | None:
    plan = CapturePlan(camera, list(shot.enrolled), len(shot.participants) - len(shot.enrolled), shot.duration_s, countdown)
    metrics: list[ClipCaptureMetrics] = []
    label = f"{shot.filename} ({', '.join(shot.participants)})"
    clip = _record_clip(
        path, label, shot.enrolled[0] if len(shot.enrolled) == 1 else None,
        plan, max(1, ceil(shot.duration_s * shot.fps)), detector, show,
        stop=stop, manage_window=manage_window, fps=shot.fps, cues=shot.cues,
        face_check=shot.face_check, overwrite=True, metrics_out=metrics,
    )
    return (clip, metrics[0]) if clip is not None else None


def record_s2(
    session: EvaluationSession, plan: CapturePlan, detector: FaceDetector, detector_signature: str, show: Preview, *,
    confirm: Callable[[str], bool] | None = None, stop: Event | None = None, manage_window: bool = False,
) -> CaptureSession:
    if session.test_mode:
        raise ValueError("Record calibration in a formal evaluation session.")
    if len(set(plan.known_names)) != len(plan.known_names):
        raise ValueError("Select each enrolled volunteer only once.")
    confirm = terminal_consent if confirm is None else confirm
    guests = next_unenrolled(session.read(), plan.unknown_count)
    cues = (CaptureCue(0, plan.seconds, S2_PROMPT),)
    shots = [identity_shot("s2", name, enrolled=True, cues=cues) for name in plan.known_names]
    shots.extend(identity_shot("s2", name, enrolled=False, cues=cues) for name in guests)
    paths = [session.clip_path(shot.file) for shot in shots]
    if len({path.name.casefold() for path in paths}) != len(paths):
        raise ValueError("The selected gallery names produce conflicting video filenames.")
    session.reserve_unenrolled("s2", guests)
    clips: list[RecordedClip] = []
    status = "completed"
    for shot, path in zip(shots, paths, strict=True):
        if (stop is not None and stop.is_set()) or not confirm(
            f"Record {shot.participants[0]} alone in front of the camera for S2.",
        ):
            status = "cancelled"
            break
        captured = record_shot(
            shot, path, plan.camera_index, detector, show,
            stop=stop, countdown=plan.countdown, manage_window=manage_window,
        )
        if captured is None:
            status = "cancelled"
            break
        clip, metrics = captured
        session.record(clip_record(shot, clip, metrics, detector_signature))
        clips.append(clip)
    return CaptureSession(session.path("s2"), clips, status)


def fps_warning(shot: Shot, clip: RecordedClip, metrics: ClipCaptureMetrics) -> str | None:
    if shot.fps <= CAPTURE_FPS or metrics.achieved_fps >= shot.fps * LOW_FPS_WARN_RATIO:
        return None
    reported = (
        f" (camera reported {metrics.reported_camera_fps:.1f} fps)" if metrics.reported_camera_fps is not None else ""
    )
    text = (
        f"The camera or recording process could not sustain the target of {shot.fps} fps. "
        f"Captured {metrics.observed_frames} frames at about {metrics.achieved_fps:.1f} fps{reported}. "
        f"The video was written at {shot.fps} fps ({clip.frame_count} frames), with repeated frames filling the gaps."
    )
    use = {"perf_1p": "the stability analysis", "scene1": "the stability analysis",
           "scene4": "the window FPS test"}.get(shot.clip_id)
    if use:
        text += f" Re-record before using this clip for {use}."
    return text


@dataclass(frozen=True)
class ClipPrompt:
    section: str
    shot: Shot
    index: int
    shots: tuple[Shot, ...]
    statuses: tuple[str, ...]
    note: str | None


@dataclass(frozen=True)
class ClipReview:
    shot: Shot
    index: int
    total: int
    clip: RecordedClip
    metrics: ClipCaptureMetrics
    fps_warning: str | None


def shot_is_recorded(session: EvaluationSession, state: dict, shot: Shot) -> bool:
    saved = state["clips"].get(shot.file)
    return bool(saved and tuple(saved["participants"]) == shot.participants and session.path(shot.file).is_file())


def run_test_recording(
    session: EvaluationSession, selection: RecordingSelection, camera: int,
    detector: FaceDetector, detector_signature: str, show: Preview,
    confirm: Callable[[str], bool], prompt: Callable[[ClipPrompt], str], review: Callable[[ClipReview], str],
    *, stop: Event, countdown: float = DEFAULT_COUNTDOWN,
) -> tuple[str, int]:
    if session.test_mode != (selection.duration_override is not None):
        raise ValueError("Choose the evaluation session that matches the recording mode.")
    state = session.read()
    plan = plan_test_recording(selection, state)
    shots = plan.shots
    paths = tuple(session.clip_path(shot.file) for shot in shots)
    if len({path.as_posix().casefold() for path in paths}) != len(paths):
        raise ValueError("The selected gallery names produce conflicting video filenames.")
    session.reserve_unenrolled(selection.section, plan.new_guests)
    statuses = ["Completed" if shot_is_recorded(session, state, shot) else "Pending" for shot in shots]
    pending = [index for index, status in enumerate(statuses) if status == "Pending"]
    consent: dict[str, bool] = {}
    saved: set[int] = set()
    for index in pending or range(len(shots)):
        shot = shots[index]
        note = None
        while not stop.is_set():
            action = prompt(ClipPrompt(selection.section, shot, index, shots, tuple(statuses), note))
            if stop.is_set():
                break
            if action == "skip":
                if statuses[index] != "Completed":
                    statuses[index] = "Skipped"
                break
            if action != "start":
                return "ended", len(saved)
            for person in shot.participants:
                if person not in consent:
                    consent[person] = confirm(f"{person} will be recorded locally for {shot.filename}.")
                if not consent[person] or stop.is_set():
                    break
            if stop.is_set():
                break
            if not all(consent.get(person) for person in shot.participants):
                note = "Recording requires consent from every participant. Select Skip or End block."
                continue
            captured = record_shot(shot, paths[index], camera, detector, show, stop=stop, countdown=countdown)
            if captured is None:
                note = "Recording cancelled."
                continue
            clip, metrics = captured
            session.record(clip_record(shot, clip, metrics, detector_signature))
            statuses[index] = "Completed"
            saved.add(index)
            action = review(ClipReview(shot, index, len(shots), clip, metrics, fps_warning(shot, clip, metrics)))
            if action != "rerecord" or stop.is_set():
                if action == "finish":
                    return ("cancelled" if stop.is_set() else "ended"), len(saved)
                break
            note = f"Start will replace {shot.filename} with a new take."
        if stop.is_set():
            return "cancelled", len(saved)
    return "complete", len(saved)
