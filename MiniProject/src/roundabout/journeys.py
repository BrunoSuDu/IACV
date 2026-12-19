"""Directional crossings and shot-local journey reconstruction in reference pixels."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np
import pandas as pd

from .scene import Scene, in_polygon, side_of_line

XY = ["cx_ref", "cy_ref"]
COLUMNS = (
    "journey_id segment track_ids entry_gate exit_gate t_queue_join t_entry "
    "t_exit travel_frames travel_time_s wait_s status reason stitched coast_share"
).split()


@dataclass(frozen=True)
class Crossing:
    kind: str
    gate: str
    frame: float


class GateState:
    """One vehicle in one shot. Feed matched centres in chronological order."""

    def __init__(self, scene: Scene, fps: float, margin: float = 5):
        self.lines = []
        for g in scene.gates:
            for kind, line in (("entry", g.entry_line), ("exit", g.exit_line)):
                (x, y), (u, v) = line.tolist()
                dx, dy = u - x, v - y
                length = hypot(dx, dy)
                sign = float(side_of_line(line, scene.ring.center)[0])
                if not sign:
                    raise ValueError(f"undefined crossing direction at {g.name}")
                scale = (sign if kind == "entry" else -sign) / length
                self.lines.append((kind, g.name, x, y, dx, dy, -dy * scale, dx * scale))
        self.margin = margin
        self.max_gap = max(1, round(fps))
        self.armed = set()
        self.pending = {}
        self.previous = None
        self.entry = self.exit = None

    def update(
        self, frame: int, x: float, y: float, matched: bool = True, *, new_fragment: bool = False
    ) -> list[Crossing]:
        """Emit once confirmed, retaining the fractional time of first contact."""
        if not matched or self.exit:
            return []
        prev = self.previous
        if prev and frame <= prev[0]:
            raise ValueError("frames must increase within a journey")
        self.previous = frame, x, y
        gap = prev and (new_fragment or frame - prev[0] > self.max_gap)
        if gap:
            self.pending.clear()
        hits = []
        for i, (kind, gate, ax, ay, dx, dy, nx, ny) in enumerate(self.lines):
            if self.entry and kind == "entry":
                continue
            d = (x - ax) * nx + (y - ay) * ny
            if d <= -self.margin:
                self.armed.add(i)
                self.pending.pop(i, None)
                continue
            if i not in self.armed or not prev:
                continue
            if gap:
                # A resumption upstream retains approach evidence, never a crossing.
                if d >= 0:
                    self.armed.discard(i)
                continue
            f, px, py = prev
            old = (px - ax) * nx + (py - ay) * ny
            if old < 0 <= d and i not in self.pending:
                t = -old / (d - old)
                along = (px + t * (x - px) - ax) * dx + (py + t * (y - py) - ay) * dy
                if 0 <= along <= dx * dx + dy * dy:
                    self.pending[i] = Crossing(kind, gate, f + t * (frame - f))
            if d >= self.margin:
                self.armed.discard(i)
                if i in self.pending:
                    hits.append(self.pending.pop(i))
        emitted = []
        for hit in sorted(hits, key=lambda e: e.frame):
            if hit.kind == "entry" and not self.entry:
                self.entry = hit
            elif hit.kind == "exit" and (not self.entry or hit.frame > self.entry.frame):
                self.exit = hit
            else:
                continue
            emitted.append(hit)
            if self.exit:
                break
        return emitted


@dataclass
class Fragment:
    tid: int
    frames: np.ndarray
    points: np.ndarray
    boxes: np.ndarray
    score: float

    @classmethod
    def from_rows(cls, tid, rows):
        a = rows[rows.matched]
        return cls(
            tid,
            a.frame.to_numpy(),
            a[XY].to_numpy(float),
            a[["x1", "y1", "x2", "y2"]].to_numpy(float),
            a.score.mean(),
        )

    @property
    def displacement(self):
        return np.linalg.norm(self.points[-1] - self.points[0])


def duplicate(main, part):
    """Test a shorter, lower-confidence track against a concurrent vehicle."""
    if main.score <= part.score or len(main.frames) <= len(part.frames):
        return None
    if main.frames[0] > part.frames[0] or main.frames[-1] < part.frames[-1]:
        return None
    _, i, j = np.intersect1d(main.frames, part.frames, return_indices=True, assume_unique=True)
    if len(i) < 3 or len(i) < 0.25 * len(part.frames):
        return None
    a, b = main.boxes[i], part.boxes[j]
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    overlap = np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])
    coverage = np.prod(overlap.clip(min=0), axis=1) / np.minimum(area_a, area_b)
    if np.median(coverage) > 0.75:
        return "nested_box"
    # A small trailer maintains an unusually stable coupling distance even on bends.
    delta = main.points[i] - part.points[j]
    distance = np.linalg.norm(delta, axis=1)
    motion = main.points[i[-1]] - main.points[i[0]]
    if (
        len(i) >= 8
        and np.median(area_b / area_a) < 0.4
        and 40 < np.median(distance) < 85
        and np.std(distance) < 2
        and np.dot(motion, delta[-1]) > 0
    ):
        return "coupled_trailer"
    return None


def link_gap(scene, fps, old, new):
    """Conservative forward link for a short loss on an approach or on the ring."""
    frames = int(new.frames[0] - old.frames[-1])
    if not 0 < frames <= 13 * fps or min(old.displacement, new.displacement) < 30:
        return None
    p, q = old.points[-1], new.points[0]
    dist = np.linalg.norm(q - p)
    if dist > min(250, frames * 5 + 15):
        return None
    centre = scene.ring.center
    if np.dot(q - p, centre - p) <= 0:
        return None
    if np.dot(old.points[-1] - old.points[0], q - p) <= 0:
        return None
    for gate in scene.gates:
        inside, resumed = in_polygon(gate.queue, [p, q])
        if inside and (resumed or np.linalg.norm(q - gate.entry_line.mean(0)) < 80):
            return "approach_" + gate.name
    if frames <= 3 * fps and scene.ring.contains([p, q]).all() and np.dot(new.points[-1] - q, q - p) > 0:
        return "ring"
    return None


def associate(scene, fps, fragments):
    """Return disjoint chains and an audit log. Leave ambiguous matches separate."""
    parents, following, audit = {}, {}, []
    ordered = sorted(fragments, key=lambda a: a.frames[0])
    for part in ordered:
        if part.displacement < 25:
            continue
        for main in ordered:
            if main.frames[0] > part.frames[0]:
                break
            why = duplicate(main, part)
            if why:
                parents[part.tid] = main.tid
                audit.append(("duplicate", main.tid, part.tid, why, None, None))
                break
    active = [a for a in ordered if a.tid not in parents]
    for j, new in enumerate(active):
        candidates = []
        for old in active[:j]:
            if old.tid in following:
                continue
            why = link_gap(scene, fps, old, new)
            if why:
                candidates.append((old, why))
        if len(candidates) == 1:
            old, why = candidates[0]
            following[old.tid] = new.tid
            audit.append(
                (
                    "stitch",
                    old.tid,
                    new.tid,
                    why,
                    (new.frames[0] - old.frames[-1]) / fps,
                    np.linalg.norm(new.points[0] - old.points[-1]),
                )
            )
    return parents, following, audit


def analyse(scene: Scene, tracks: pd.DataFrame):
    """Return the journey table, association log and independent occupancy check."""
    fps = tracks.attrs["fps"]
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("a positive fps is required")
    if not tracks.segment.isin(range(len(scene.segments))).all():
        raise ValueError("unknown shot index")
    if tracks.duplicated(["segment", "track_id", "frame"]).any():
        raise ValueError("duplicate observation for the same track and frame")
    records, links, balances = [], [], []
    for seg, (start, end) in enumerate(scene.segments):
        subset = tracks[tracks.segment == seg].sort_values("frame")
        if not subset.frame.between(start, end, inclusive="left").all():
            raise ValueError(f"observation outside shot {seg}")
        groups = dict(tuple(subset.groupby("track_id")))
        parts = {k: Fragment.from_rows(k, a) for k, a in groups.items()}
        observed = [a for a in parts.values() if len(a.frames)]
        parents, following, log = associate(scene, fps, observed)
        links.extend((seg, *r) for r in log)
        rows = []
        for tid, part in parts.items():
            if tid in following.values():
                continue
            chain = [tid]
            while chain[-1] in following:
                chain.append(following[chain[-1]])
            state = GateState(scene, fps)
            status, reason = "not_a_passage", "no_gate_crossing"
            if tid in parents:
                reason = f"duplicate_of_{parents[tid]}"
            elif not len(part.frames):
                reason = "predictions_only"
            else:
                for k in chain:
                    a = parts[k]
                    for j, (f, (x, y)) in enumerate(zip(a.frames.tolist(), a.points.tolist())):
                        state.update(f, x, y, new_fragment=j == 0 and k != tid)
                        if state.exit:
                            break
                first = part.frames[0] <= start + 2
                last = parts[chain[-1]].frames[-1] >= end - 2
                if state.entry and state.exit:
                    status, reason = "complete", ""
                elif state.entry:
                    status = "missing_exit"
                    reason = "shot_end" if last else "lost_or_uncertain_exit"
                    if last and any(e.kind == "exit" for e in state.pending.values()):
                        reason = "shot_end_unconfirmed_exit"
                elif state.exit:
                    status = "missing_entry"
                    reason = (
                        "shot_start"
                        if first
                        else ("gap_at_entry" if len(chain) > 1 else "late_start_or_uncertain_entry")
                    )
                elif part.displacement < 20:
                    reason = "stationary_or_short"
                elif last:
                    reason = "shot_end_before_crossing"
                elif first:
                    reason = "shot_start_no_crossing"
                elif state.pending:
                    reason = "unconfirmed_crossing"
            en, ex = state.entry, state.exit
            travel = ex.frame - en.frame if en and ex else None
            count = sum(len(groups[k]) for k in chain)
            coast = 1 - sum(len(parts[k].frames) for k in chain) / count
            rows.append(
                (
                    len(records) + len(rows) + 1,
                    seg,
                    "|".join(map(str, chain)),
                    en and en.gate,
                    ex and ex.gate,
                    None,
                    en and en.frame / fps,
                    ex and ex.frame / fps,
                    travel,
                    travel / fps if travel else None,
                    None,
                    status,
                    reason,
                    len(chain) > 1,
                    coast,
                )
            )
        records.extend(rows)
        balances.append(balance(scene, seg, observed, parents, pd.DataFrame(rows, columns=COLUMNS)))
    log_cols = "segment action primary secondary evidence gap_s distance_px".split()
    return (
        pd.DataFrame(records, columns=COLUMNS),
        pd.DataFrame(links, columns=log_cols),
        pd.DataFrame(balances),
    )


def balance(scene, seg, parts, parents, rows):
    """Count moving centres inside the perimeter through all gate endpoints at each cut."""
    endpoints = np.concatenate(
        [line for gate in scene.gates for line in (gate.entry_line, gate.exit_line)]
    )
    angles = np.arctan2(*(endpoints - scene.ring.center).T[::-1])
    perimeter = endpoints[np.argsort(angles)]
    start, end = scene.segments[seg]
    before, after = [], []
    for part in parts:
        if part.tid in parents or part.displacement < 20:
            continue
        if part.frames[0] <= start + 2 and in_polygon(perimeter, part.points[0])[0]:
            before.append(part.tid)
        if part.frames[-1] >= end - 2 and in_polygon(perimeter, part.points[-1])[0]:
            after.append(part.tid)
    entered, exited = rows.entry_gate.count(), rows.exit_gate.count()
    return dict(
        segment=seg,
        entries=entered,
        exits=exited,
        initial=len(before),
        final=len(after),
        residual=entered - exited - (len(after) - len(before)),
        initial_ids="|".join(map(str, before)),
        final_ids="|".join(map(str, after)),
    )
