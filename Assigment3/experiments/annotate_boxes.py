"""Review detector proposals and save target boxes for one evaluation scenario."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tkinter as tk
import tomllib
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from math import floor, isfinite
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from app import open_detector
from src.app_config import DEFAULT_CONFIG, PROJECT_DIR, load_settings
from src.detection import FaceDetector
from src.evaluation_session import atomic_write_text, identity_path, write_json
from src.gui import configure_style
from src.structures import Frame
from src.video import FrameSource

FIELDNAMES = ("frame_index", "x1", "y1", "x2", "y2", "identity", "role", "condition")
NOTE_FILE = "annotation_note.json"
NOTE_TEXT = "boxes were pre-filled by the detector and manually reviewed"


@dataclass(frozen=True)
class AnnotationSource:
    project: Path
    manifest: Path
    scenario_index: int
    scenario: dict
    video: Path
    video_sha256: str
    boxes_csv: Path

    @property
    def note_path(self) -> Path:
        return identity_path(self.project, self.boxes_csv.parent / NOTE_FILE)


def load_scenario(manifest: Path, selector: str, *, project: Path = PROJECT_DIR) -> AnnotationSource:
    project = project.resolve()
    manifest = identity_path(project, manifest)
    with manifest.open("rb") as stream:
        scenarios = tomllib.load(stream).get("scenarios", [])
    wanted = selector.casefold()
    matches = [
        (index, scenario) for index, scenario in enumerate(scenarios)
        if wanted in (scenario["name"].casefold(), scenario["type"].casefold(),
                      Path(scenario.get("video", "")).stem.casefold())
    ]
    if len(matches) != 1:
        raise ValueError("Choose one scenario by its name or type.")
    index, scenario = matches[0]
    if not scenario.get("video"):
        raise ValueError("The selected scenario needs a video path.")
    relative = Path(scenario["video"])
    video = (manifest.parent / relative).resolve()
    if not video.is_file() and not relative.is_absolute():
        video = (project / relative).resolve()
    if not video.is_file():
        raise ValueError(f"Scenario video was not found: {relative}.")
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if scenario.get("video_sha256", digest) != digest:
        raise ValueError("The scenario video has changed. Export evaluation manifests again before annotating.")
    csv_path = identity_path(project, manifest.parent / "annotations" / f"{video.stem}_boxes.csv")
    return AnnotationSource(project, manifest, index, scenario, video, digest, csv_path)


def sampled_frames(video: Path, step: float) -> Iterator[Frame]:
    """Sample by source time and retain the original decoder's zero-based frame number."""
    if not isfinite(step) or step <= 0:
        raise ValueError("The annotation step must be finite and positive.")
    source = FrameSource(str(video.resolve()))
    next_time = 0.0
    try:
        for frame in source:
            time_s = frame.media_time
            if time_s is None:
                raise ValueError("The scenario video needs usable source timestamps.")
            if time_s + 1e-9 >= next_time:
                yield frame
                slots = (time_s + 1e-9) / step
                next_time = (floor(slots) + 1) * step if isfinite(slots) else time_s
    finally:
        source.release()


def segment_at(scenario: dict, time_s: float) -> dict:
    return next((
        seg for seg in scenario.get("segments", [])
        if float(seg["start_s"]) <= round(time_s, 3) < float(seg["end_s"])
    ), {})


@dataclass(frozen=True)
class Box:
    bounds: tuple[float, float, float, float]
    identity: str | None = None


@dataclass
class FrameReview:
    condition: str
    boxes: list[Box] = field(default_factory=list)
    reviewed: bool = False


def _read_note(source: AnnotationSource) -> dict:
    if source.note_path.is_file():
        return json.loads(source.note_path.read_text(encoding="utf-8"))
    return {"note": NOTE_TEXT, "scenarios": {}}


def load_reviews(source: AnnotationSource) -> dict[int, FrameReview]:
    entry = _read_note(source)["scenarios"].get(source.scenario["name"], {})
    if entry.get("video_sha256") != source.video_sha256 or not source.boxes_csv.is_file():
        return {}
    reviews = {index: FrameReview("", reviewed=True) for index in entry["reviewed_frame_indices"]}
    with source.boxes_csv.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            index = int(row["frame_index"])
            if index in reviews:
                bounds = tuple(float(row[key]) for key in FIELDNAMES[1:5])
                reviews[index].boxes.append(Box(bounds, row["identity"] or None))
                reviews[index].condition = row["condition"]
    return reviews


def _manifest_with_csv(source: AnnotationSource) -> str:
    text = source.manifest.read_text(encoding="utf-8")
    scenarios = tomllib.loads(text)["scenarios"]
    path = source.boxes_csv.relative_to(source.manifest.parent).as_posix()
    current = scenarios[source.scenario_index]
    if current["name"] != source.scenario["name"] or current.get("video") != source.scenario["video"]:
        raise ValueError("The manifest changed. Reopen the annotator and select the scenario again.")
    if current.get("video_sha256", source.video_sha256) != source.video_sha256:
        raise ValueError("The manifest refers to a new recording. Reopen the annotator.")
    if current.get("boxes_csv") == path:
        return text
    headers = list(re.finditer(r"(?m)^[ \t]*\[\[[ \t]*scenarios[ \t]*\]\][^\n]*\n", text))
    if len(headers) != len(scenarios):
        raise ValueError("Use the [[scenarios]] table format for annotation export.")
    index = source.scenario_index
    start = headers[index].end()
    end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
    subtables = re.search(r"(?m)^[ \t]*\[", text[start:end])
    if subtables:
        end = start + subtables.start()
    fields = text[start:end]
    line = f"boxes_csv = {json.dumps(path, ensure_ascii=False)}\n"
    key = re.compile(r"""(?m)^[ \t]*(?:boxes_csv|"boxes_csv"|'boxes_csv')[ \t]*=[^\n]*(?:\n|$)""")
    updated = key.sub(lambda _match: line, fields, count=1) if key.search(fields) else line + fields
    result = text[:start] + updated + text[end:]
    tomllib.loads(result)
    return result


def save_reviews(source: AnnotationSource, reviews: dict[int, FrameReview]) -> int:
    manifest_text = _manifest_with_csv(source)
    reviewed_indices = sorted(index for index, review in reviews.items() if review.reviewed)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDNAMES)
    for index in reviewed_indices:
        review = reviews[index]
        for box in review.boxes:
            writer.writerow((index, *box.bounds, box.identity or "",
                             "enrolled" if box.identity is not None else "unenrolled", review.condition))
    note = _read_note(source)
    note["scenarios"][source.scenario["name"]] = {
        "video_sha256": source.video_sha256,
        "reviewed_frame_indices": reviewed_indices,
        "reviewed_frame_count": len(reviewed_indices),
    }
    note["reviewed_frame_count"] = sum(row["reviewed_frame_count"] for row in note["scenarios"].values())
    atomic_write_text(source.boxes_csv, stream.getvalue())
    write_json(source.note_path, note)
    atomic_write_text(source.manifest, manifest_text)
    return len(reviewed_indices)


@dataclass(frozen=True)
class DisplayFrame:
    index: int
    time_s: float
    size: tuple[int, int]
    image: Image.Image
    identities: tuple[str | None, ...]


class AnnotationWindow:
    def __init__(
        self, root: tk.Tk, source: AnnotationSource, detector: FaceDetector, frames: Iterator[Frame],
    ):
        self.root = root
        self.source = source
        self.detector = detector
        self.frames = frames
        self.reviews = load_reviews(source)
        self.display: list[DisplayFrame] = []
        self.position = 0
        self.selected: int | None = None
        self.drag_origin: tuple[float, float] | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.max_size = (min(980, int(root.winfo_screenwidth() * 0.68)),
                         min(630, int(root.winfo_screenheight() * 0.67)))
        configure_style(root)
        root.title(f"Target box annotation · {source.scenario['name']}")
        main = ttk.Frame(root, padding=12)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text=source.scenario["name"], style="Title.TLabel").pack(anchor="w")
        self.status = ttk.Label(main)
        self.status.pack(anchor="w", pady=(5, 6))
        workspace = ttk.Frame(main)
        workspace.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(workspace, highlightthickness=0, cursor="crosshair", background="#080b10")
        self.canvas.pack(side="left", anchor="nw")
        self.frame_list = tk.Listbox(workspace, width=21, height=12, exportselection=False)
        self.frame_list.pack(side="left", fill="y", padx=(8, 0))
        self.frame_list.bind("<<ListboxSelect>>", self._jump)
        controls = ttk.Frame(main)
        controls.pack(fill="x", pady=(8, 0))
        self.previous = ttk.Button(controls, text="Previous", command=lambda: self._move(-1))
        self.previous.pack(side="left", padx=(0, 4))
        self.next = ttk.Button(controls, text="Next", command=lambda: self._move(1))
        self.next.pack(side="left", padx=(0, 4))
        ttk.Button(controls, text="Mark reviewed", command=self._mark, style="Accent.TButton").pack(side="left", padx=(0, 4))
        ttk.Button(controls, text="Save", command=self._save).pack(side="left")
        self.feedback = ttk.Label(main, text="Click to cycle identity. Drag to add. Delete removes the selected box.")
        self.feedback.pack(anchor="w", pady=(6, 0))
        ttk.Label(main, text="Left and Right change frames. R marks reviewed. S saves reviewed frames.").pack(anchor="w")
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        root.bind("<Left>", lambda _event: self._move(-1))
        root.bind("<Right>", lambda _event: self._move(1))
        root.bind("<Delete>", lambda _event: self._delete())
        root.bind("<KeyPress-r>", lambda _event: self._mark())
        root.bind("<KeyPress-s>", lambda _event: self._save())
        if not self._load_next():
            raise ValueError("The scenario video contains no frames.")
        self._render()

    def _load_next(self) -> bool:
        frame = next(self.frames, None)
        if frame is None:
            return False
        segment = segment_at(self.source.scenario, frame.media_time)
        identities = (*segment.get("present_identities", []), None)
        if frame.index not in self.reviews:
            initial = identities[0] if len(identities) == 2 else None
            boxes = [Box(tuple(map(float, detection.box)), initial) for detection in self.detector.detect(frame.image)]
            self.reviews[frame.index] = FrameReview(segment.get("condition", ""), boxes)
        image = Image.fromarray(frame.image[:, :, ::-1])
        size = image.size
        image.thumbnail(self.max_size, Image.Resampling.BILINEAR)
        self.display.append(DisplayFrame(frame.index, frame.media_time, size, image, identities))
        return True

    def _render(self) -> None:
        frame = self.display[self.position]
        review = self.reviews[frame.index]
        self.photo = ImageTk.PhotoImage(frame.image, master=self.root)
        self.canvas.configure(width=frame.image.width, height=frame.image.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        sx, sy = frame.image.width / frame.size[0], frame.image.height / frame.size[1]
        for index, box in enumerate(review.boxes):
            x1, y1, x2, y2 = box.bounds
            color = "#ffd166" if index == self.selected else "#46e79b"
            self.canvas.create_rectangle(x1 * sx, y1 * sy, x2 * sx, y2 * sy, outline=color, width=2)
            self.canvas.create_text(
                x1 * sx + 3, y1 * sy + 3, anchor="nw", text=box.identity or "unenrolled", fill=color,
            )
        status = "Reviewed" if review.reviewed else "Review needed"
        self.status.configure(text=f"Frame {frame.index} · {frame.time_s:.3f} s · {status}")
        self.previous.state(("disabled",) if self.position == 0 else ("!disabled",))
        self.frame_list.delete(0, tk.END)
        for item in self.display:
            label = "Reviewed" if self.reviews[item.index].reviewed else "Pending"
            self.frame_list.insert(tk.END, f"{item.index}  {label}")
        self.frame_list.selection_set(self.position)
        self.frame_list.see(self.position)

    def _move(self, offset: int) -> str:
        target = self.position + offset
        if target >= len(self.display):
            try:
                if not self._load_next():
                    self.feedback.configure(text="Last sampled frame.")
                    return "break"
            except (OSError, ValueError, RuntimeError) as exc:
                messagebox.showerror("Annotation", str(exc), parent=self.root)
                return "break"
        if target >= 0:
            self._select_frame(target)
        return "break"

    def _jump(self, _event) -> None:
        selection = self.frame_list.curselection()
        if selection and selection[0] != self.position:
            self._select_frame(selection[0])

    def _select_frame(self, position: int) -> None:
        self.position = position
        self.selected = None
        self._render()

    def _press(self, event) -> None:
        self.canvas.focus_set()
        self.drag_origin = (event.x, event.y)

    def _drag(self, event) -> None:
        if self.drag_origin is not None:
            self.canvas.delete("drag")
            self.canvas.create_rectangle(*self.drag_origin, event.x, event.y, outline="#fff", tags="drag")

    def _release(self, event) -> None:
        if self.drag_origin is None:
            return
        start_x, start_y = self.drag_origin
        self.drag_origin = None
        frame = self.display[self.position]
        review = self.reviews[frame.index]
        x_scale, y_scale = frame.size[0] / frame.image.width, frame.size[1] / frame.image.height
        x = max(0, min(frame.size[0], event.x * x_scale))
        y = max(0, min(frame.size[1], event.y * y_scale))
        if abs(start_x - event.x) >= 4 and abs(start_y - event.y) >= 4:
            x1, x2 = sorted((max(0, min(frame.size[0], start_x * x_scale)), x))
            y1, y2 = sorted((max(0, min(frame.size[1], start_y * y_scale)), y))
            review.boxes.append(Box((x1, y1, x2, y2), frame.identities[0]))
            self.selected = len(review.boxes) - 1
            review.reviewed = False
        else:
            self.selected = None
            for index in reversed(range(len(review.boxes))):
                box = review.boxes[index]
                x1, y1, x2, y2 = box.bounds
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.selected = index
                    current = frame.identities.index(box.identity) if box.identity in frame.identities else -1
                    review.boxes[index] = Box(box.bounds, frame.identities[(current + 1) % len(frame.identities)])
                    review.reviewed = False
                    break
        self._render()

    def _delete(self) -> str:
        if self.selected is not None:
            review = self.reviews[self.display[self.position].index]
            del review.boxes[self.selected]
            review.reviewed = False
            self.selected = None
            self._render()
        return "break"

    def _mark(self) -> str:
        self.reviews[self.display[self.position].index].reviewed = True
        self._render()
        return "break"

    def _save(self) -> str:
        try:
            count = save_reviews(self.source, self.reviews)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Save annotations", str(exc), parent=self.root)
        else:
            self.feedback.configure(text=f"Saved {count} reviewed frames to {self.source.boxes_csv.name}.")
        return "break"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scenario", required=True, help="scenario name or type")
    parser.add_argument("--step", type=float, default=0.5, help="seconds between sampled frames")
    args = parser.parse_args(argv)
    try:
        if not isfinite(args.step) or args.step <= 0:
            raise ValueError("The annotation step must be finite and positive.")
        source = load_scenario(args.manifest, args.scenario)
        detector = open_detector(load_settings(DEFAULT_CONFIG))
        frames = sampled_frames(source.video, args.step)
        root = tk.Tk()
        try:
            AnnotationWindow(root, source, detector, frames)
            root.mainloop()
        finally:
            frames.close()
            with suppress(tk.TclError):
                root.destroy()
    except (OSError, ValueError, RuntimeError, tk.TclError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
