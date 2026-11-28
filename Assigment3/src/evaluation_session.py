"""Local evaluation sessions shared by enrollment, calibration, and evaluation recording."""
from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

IDENTITY_DIR = Path("data/identity")
EVALUATION_DIR = IDENTITY_DIR / "eval"
SESSION_FILE = "session.json"
LAST_SESSION_FILE = ".last_evaluation_session.json"
TEST_HEADER = "# TEST RUN - not for evaluation"
_TIMESTAMP = re.compile(r"[0-9]{8}_[0-9]{6}")
_INVALID_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_FILENAME = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", re.IGNORECASE)


def identity_path(project: Path, path: Path) -> Path:
    root = project.resolve() / IDENTITY_DIR
    resolved = (project / path).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError("Evaluation files must be inside data/identity/.")
    return resolved


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="\n", prefix=f".{path.name}.", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def enrolled_filename(name: str) -> str:
    if re.fullmatch(r"U[0-9]+", name, re.IGNORECASE):
        raise ValueError(f"{name!r} is reserved for numbered unenrolled volunteers in evaluation sessions.")
    stem = _INVALID_FILENAME.sub("_", name)[:80].strip(" .")
    if stem != name or not stem or _RESERVED_FILENAME.fullmatch(stem.split(".")[0]):
        suffix = sha256(name.encode("utf-8")).hexdigest()[:10]
        stem = f"person_{suffix}"
    return f"{stem}.mp4"


@dataclass(frozen=True)
class EvaluationSession:
    project: Path
    directory: Path
    test_mode: bool

    @classmethod
    def create(cls, project: Path, *, test_mode: bool = False, now: datetime | None = None) -> EvaluationSession:
        project = project.resolve()
        container = EVALUATION_DIR / "_test" if test_mode else EVALUATION_DIR
        root = identity_path(project, container)
        root.mkdir(parents=True, exist_ok=True)
        moment = now if now is not None else datetime.now()
        while True:
            path = root / moment.strftime("%Y%m%d_%H%M%S")
            try:
                path.mkdir()
                break
            except FileExistsError:
                moment += timedelta(seconds=1)
        session = cls(project, path, test_mode)
        session.save({
            "created_at": moment.astimezone().isoformat(timespec="seconds"),
            "test_mode": test_mode,
            "participants": {"enrolled": [], "unenrolled": {}},
            "clips": {},
            "calibration": None,
        })
        if not test_mode:
            session.remember()
        return session

    @classmethod
    def open(cls, project: Path, path: Path, *, test_mode: bool = False) -> EvaluationSession:
        project = project.resolve()
        directory = identity_path(project, path)
        root = project / EVALUATION_DIR
        if test_mode:
            root = root / "_test"
        if directory.parent != root or not _TIMESTAMP.fullmatch(directory.name):
            raise ValueError("Choose a timestamped evaluation session directory for this recording mode.")
        session = cls(project, directory, test_mode)
        session.read()
        return session

    def path(self, file: str | Path) -> Path:
        location = identity_path(self.project, self.directory / file)
        if not location.is_relative_to(self.directory) or location == self.directory:
            raise ValueError("Evaluation files must be inside their session directory.")
        return location

    def ref(self, path: Path) -> str:
        return path.resolve().relative_to(self.project).as_posix()

    def read(self) -> dict:
        path = self.path(SESSION_FILE)
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            raise ValueError(f"Could not read the evaluation session in {self.directory.name}.") from None
        participants = state.get("participants") if isinstance(state, dict) else None
        if (
            not isinstance(participants, dict)
            or not isinstance(participants.get("enrolled"), list)
            or not isinstance(participants.get("unenrolled"), dict)
            or not isinstance(state.get("clips"), dict)
            or state.get("test_mode") is not self.test_mode
        ):
            raise ValueError(f"The session in {self.directory.name} has invalid data or the wrong recording mode.")
        return state

    def save(self, state: dict) -> None:
        write_json(self.path(SESSION_FILE), state)

    def remember(self) -> None:
        if self.test_mode:
            raise ValueError("Select a formal session for the gallery.")
        write_json(
            identity_path(self.project, EVALUATION_DIR / LAST_SESSION_FILE),
            {"save_dir": self.ref(self.directory)},
        )

    def clip_path(self, file: str) -> Path:
        path = self.path(file)
        for saved_file, clip in self.read()["clips"].items():
            if saved_file != file and saved_file.casefold() == file.casefold():
                people = ", ".join(clip["participants"])
                raise ValueError(f"{path.name} conflicts with the video for {people}.")
        return path

    def reserve_unenrolled(self, purpose: str, labels: tuple[str, ...]) -> None:
        if not labels:
            return
        state = self.read()
        volunteers = state["participants"]["unenrolled"]
        if labels != next_unenrolled(state, len(labels)):
            raise ValueError("Volunteer numbering changed. Reopen the recording setup and try again.")
        volunteers.update(dict.fromkeys(labels, purpose))
        self.save(state)

    def record(self, clip: dict) -> None:
        state = self.read()
        enrolled = state["participants"]["enrolled"]
        for name in clip["enrolled"]:
            if name not in enrolled:
                enrolled.append(name)
        state["clips"][clip["file"]] = clip
        calibration = state.get("calibration")
        if calibration and clip["file"] in calibration["clips"]:
            state["calibration"] = None
        self.save(state)


def next_unenrolled(state: dict, count: int) -> tuple[str, ...]:
    existing = state.get("participants", {}).get("unenrolled", {})
    start = len(existing) + 1
    return tuple(f"U{number}" for number in range(start, start + count))


def load_last_session(project: Path) -> EvaluationSession | None:
    try:
        pointer = identity_path(project, EVALUATION_DIR / LAST_SESSION_FILE)
        saved = json.loads(pointer.read_text(encoding="utf-8"))["save_dir"]
        if isinstance(saved, str) and saved and not Path(saved).anchor:
            return EvaluationSession.open(project, Path(saved))
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def list_sessions(project: Path) -> tuple[EvaluationSession, ...]:
    root = project / EVALUATION_DIR
    if not root.is_dir():
        return ()
    sessions = []
    for path in sorted(root.iterdir(), reverse=True):
        if _TIMESTAMP.fullmatch(path.name):
            try:
                sessions.append(EvaluationSession.open(project, path))
            except (OSError, ValueError):
                continue
    return tuple(sessions)
