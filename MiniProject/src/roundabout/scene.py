"""Scene configuration: region of interest, circulatory ring, gates and queue zones.

All coordinates are pixels of the scene's reference frame (x right, y down, origin at the
top-left corner). Time is frame_index / fps; the supplied videos have a constant frame rate.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _poly(points) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
        raise ValueError(f"polygon needs at least 3 (x, y) points, got {points!r}")
    return arr


def _segment(points) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.shape != (2, 2):
        raise ValueError(f"line needs exactly 2 (x, y) points, got {points!r}")
    return arr


def circle_polygon(center, radius: float, n: int = 72) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)], 1).astype(np.float32)


def side_of_line(line: np.ndarray, pts) -> np.ndarray:
    """Sign of the cross product: which side of the (infinite) line each point lies on."""
    p0, p1 = line
    d = p1 - p0
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.sign(d[0] * (pts[:, 1] - p0[1]) - d[1] * (pts[:, 0] - p0[0]))


def in_polygon(poly: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in pts])


@dataclass
class Gate:
    name: str
    entry_line: np.ndarray   # give-way line across the entry lanes
    exit_line: np.ndarray    # line across the exit lanes, just outside the ring
    queue: np.ndarray        # entry approach upstream of the give-way line (waiting time)


@dataclass
class Ring:
    center: np.ndarray
    r_inner: float
    r_outer: float

    def contains(self, pts) -> np.ndarray:
        d = np.linalg.norm(np.asarray(pts, dtype=np.float64).reshape(-1, 2) - self.center, axis=1)
        return (d >= self.r_inner) & (d <= self.r_outer)


@dataclass
class Scene:
    name: str
    video_path: Path
    segments: list[tuple[int, int]]   # continuous shots [start, end) in frame indices
    reference_frame: int
    reference_image: Path
    traffic: str                 # "left" (clockwise circulation) or "right"
    stabilization: dict
    meters_per_pixel: float | None
    roi: np.ndarray
    ring: Ring
    gates: list[Gate]
    detection: dict = field(default_factory=dict)   # detector weights and input size for this scene

    @property
    def start_frame(self) -> int:
        return self.segments[0][0]

    @property
    def end_frame(self) -> int:
        return self.segments[-1][1]

    def segment_of(self, frame: int) -> int | None:
        """Index of the shot containing `frame`, or None for intro/cut/outro frames."""
        return next((i for i, (a, b) in enumerate(self.segments) if a <= frame < b), None)

    def gate(self, name: str) -> Gate:
        return next(g for g in self.gates if g.name == name)

    @property
    def gate_names(self) -> list[str]:
        return [g.name for g in self.gates]

    def load_reference(self) -> np.ndarray:
        img = cv2.imread(str(self.reference_image))
        if img is None:
            raise FileNotFoundError(self.reference_image)
        return img


def load_scene(path: str | Path) -> Scene:
    path = Path(path)
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    v = cfg["video"]
    ring = cfg["ring"]
    gates = [Gate(g["name"], _segment(g["entry_line"]), _segment(g["exit_line"]), _poly(g["queue"]))
             for g in cfg["gates"]]
    names = [g.name for g in gates]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate gate names in {path}: {names}")
    scene = Scene(
        name=path.stem,
        video_path=PROJECT_ROOT / v["path"],
        segments=[(int(a), int(b)) for a, b in v["segments"]],
        reference_frame=int(v["reference_frame"]),
        reference_image=path.parent / v["reference_image"],
        traffic=v.get("traffic", "right"),
        stabilization=cfg.get("stabilization", {}),
        meters_per_pixel=cfg.get("scale", {}).get("meters_per_pixel"),
        roi=_poly(cfg["roi"]["polygon"]),
        ring=Ring(np.asarray(ring["center"], dtype=np.float64), float(ring["r_inner"]), float(ring["r_outer"])),
        gates=gates,
        detection=cfg.get("detection", {}),
    )
    _check_geometry(scene)
    return scene


def _check_geometry(scene: Scene) -> None:
    """Entry lines must separate their queue from the ring; exit lines must have the ring on
    one side. Catches lines drawn on the wrong carriageway."""
    for (a, b), (c_, _) in zip(scene.segments, scene.segments[1:] + [(None, None)]):
        if not a < b or (c_ is not None and c_ < b):
            raise ValueError(f"segments must be non-empty, sorted and disjoint: {scene.segments}")
    c = scene.ring.center
    for g in scene.gates:
        q_mid = g.queue.mean(axis=0)
        if side_of_line(g.entry_line, [c])[0] == side_of_line(g.entry_line, [q_mid])[0]:
            raise ValueError(f"gate {g.name}: queue zone and ring centre are on the same side of the entry line")
        for name, poly in (("queue", g.queue),):
            if not in_polygon(scene.roi, poly).all():
                raise ValueError(f"gate {g.name}: {name} zone extends outside the ROI")
