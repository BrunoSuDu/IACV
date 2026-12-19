"""Visualisation helpers for multi-object tracking (Task 3).

Provides:
  * ``track_color(track_id)``: deterministic, high-contrast BGR colour per vehicle ID.
  * ``draw_tracks_frame(...)``: online frame overlay with solid boxes (matched), dashed boxes
    (Kalman-predicted / coasting), vehicle IDs, recent trajectory tails, and optional gate lines.
  * ``draw_trajectories_overview(...)``: static per-shot trajectory map in reference coordinates
    drawn over the scene reference image.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np
import pandas as pd

from .scene import Scene
from .stabilize import transform_points
from .track import ActiveTrack
from .viz import ENTRY_COLOR, EXIT_COLOR, ROI_COLOR


def track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic bright BGR colour per track_id using golden-angle hue spacing."""
    hue = int((track_id * 137.50776405) % 180)
    hsv = np.array([[[hue, 220, 240]]], dtype=np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash: int = 8,
    gap: int = 5,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 1e-3:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    step = dash + gap
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        a = (int(round(x1 + dx * pos)), int(round(y1 + dy * pos)))
        b = (int(round(x1 + dx * end)), int(round(y1 + dy * end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += step


def draw_dashed_rect(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash: int = 8,
    gap: int = 5,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    _draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash, gap)
    _draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash, gap)
    _draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash, gap)
    _draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash, gap)


def draw_gate_lines(
    img: np.ndarray,
    scene: Scene,
    H_ref_to_frame: np.ndarray | None = None,
    *,
    draw_roi: bool = False,
) -> np.ndarray:
    """Overlay entry/exit gate lines (and optionally ROI) mapped via H_ref_to_frame."""
    out = img.copy()

    def _map(pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        if H_ref_to_frame is not None:
            arr = transform_points(H_ref_to_frame, arr)
        return np.round(arr).astype(np.int32)

    if draw_roi:
        cv2.polylines(out, [_map(scene.roi)], True, ROI_COLOR, 1, cv2.LINE_AA)

    for g in scene.gates:
        for line, color, tag in ((g.entry_line, ENTRY_COLOR, "in"), (g.exit_line, EXIT_COLOR, "out")):
            p = _map(line)
            cv2.line(out, tuple(p[0]), tuple(p[1]), color, 3, cv2.LINE_AA)
            m = p.mean(axis=0).astype(int)
            text = f"{g.name}-{tag}"
            cv2.putText(out, text, (m[0] + 4, m[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, text, (m[0] + 4, m[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return out


def draw_tracks_frame(
    img: np.ndarray,
    tracks: Sequence[ActiveTrack],
    history: Mapping[int, Sequence[tuple[float, float]]],
    *,
    frame_idx: int | None = None,
    t_s: float | None = None,
    segment: int | None = None,
    scene: Scene | None = None,
    H_ref_to_frame: np.ndarray | None = None,
    draw_roi: bool = False,
    show_score: bool = False,
) -> np.ndarray:
    """Draw active vehicle tracks, IDs, coasting styles and recent tails onto a BGR frame."""
    out = draw_gate_lines(img, scene, H_ref_to_frame, draw_roi=draw_roi) if scene is not None else img.copy()

    # Draw tails first so boxes and IDs sit cleanly on top
    for tr in tracks:
        color = track_color(tr.track_id)
        pts = history.get(tr.track_id)
        if pts and len(pts) >= 2:
            arr = np.round(np.asarray(pts, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [arr], False, color, 2, cv2.LINE_AA)

    n_matched = 0
    n_coast = 0
    for tr in tracks:
        color = track_color(tr.track_id)
        x1, y1, x2, y2 = [int(round(v)) for v in tr.xyxy]
        if tr.matched:
            n_matched += 1
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            label = f"#{tr.track_id}" + (f" {tr.score:.2f}" if show_score else "")
        else:
            n_coast += 1
            draw_dashed_rect(out, (x1, y1), (x2, y2), color, thickness=2, dash=7, gap=5)
            label = f"#{tr.track_id}*"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(out, (x1, ty - th - 3), (x1 + tw + 4, ty + 2), (20, 20, 20), -1)
        cv2.putText(out, label, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    if frame_idx is not None:
        parts = []
        if segment is not None:
            parts.append(f"shot {segment}")
        parts.append(f"frame {frame_idx}")
        if t_s is not None:
            parts.append(f"t={t_s:.2f}s")
        parts.append(f"active={n_matched}+{n_coast}*")
        hud = "  |  ".join(parts)
        cv2.rectangle(out, (10, 10), (10 + 11 * len(hud), 42), (15, 15, 15), -1)
        cv2.putText(out, hud, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA)
    return out


def draw_trajectories_overview(
    ref_img: np.ndarray,
    df: pd.DataFrame,
    scene: Scene,
    *,
    matched_only: bool = True,
    min_points: int = 5,
    dim_alpha: float = 0.55,
) -> np.ndarray:
    """Draw all trajectories per shot in reference coordinates over the reference image.

    Returns a single composite image with one panel per shot in ``scene.segments`` plus
    gate lines and ROI overlay.
    """
    h, w = ref_img.shape[:2]
    base = cv2.convertScaleAbs(ref_img, alpha=dim_alpha, beta=0)
    base = draw_gate_lines(base, scene, H_ref_to_frame=None, draw_roi=True)

    sub = df[df["matched"]] if matched_only else df
    n_segs = len(scene.segments)
    panels: list[np.ndarray] = []

    for seg_idx, (a, b) in enumerate(scene.segments):
        canvas = base.copy()
        seg_df = sub[sub["segment"] == seg_idx]
        n_tracks = 0
        for tid, grp in seg_df.groupby("track_id", sort=False):
            if len(grp) < min_points:
                continue
            n_tracks += 1
            pts = np.round(grp[["cx_ref", "cy_ref"]].to_numpy(dtype=np.float64)).astype(np.int32)
            color = track_color(int(tid))
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(pts[0]), 3, (255, 255, 255), -1, cv2.LINE_AA)
        dur_min = (b - a) / float(df.attrs.get("fps", 29.97)) / 60.0
        title = f"Shot {seg_idx} (frames {a}-{b}, {dur_min:.1f} min)  |  {n_tracks} tracks (>={min_points} pts)"
        cv2.rectangle(canvas, (14, 14), (14 + 14 * len(title), 58), (15, 15, 15), -1)
        cv2.putText(canvas, title, (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        # Resize each panel to half width so 3 panels form a crisp, compact figure
        panels.append(cv2.resize(canvas, (w // 2, h // 2), interpolation=cv2.INTER_AREA))

    if n_segs == 1:
        return panels[0]
    if n_segs == 3:
        # 2x2 grid with legend/summary panel in bottom-right
        legend = np.full_like(panels[0], 24)
        total_tracks = int(df["track_id"].nunique())
        total_obs = len(df)
        coast_pct = 100.0 * float((~df["matched"]).mean()) if total_obs else 0.0
        lines = [
            f"Scene: {scene.name}",
            f"Total tracks: {total_tracks}",
            f"Total observations: {total_obs:,}",
            f"Coasting rows: {coast_pct:.2f}%",
            "",
            "Legend:",
            "  Coloured polylines = matched track centres",
            "  White dot          = track start",
            "  Green / Red lines  = entry / exit gates",
            "  Yellow polygon     = ROI (ref coords)",
        ]
        y = 70
        for i, line in enumerate(lines):
            scale = 0.85 if i == 0 else 0.65
            thick = 2 if i == 0 else 1
            cv2.putText(legend, line, (40, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), thick, cv2.LINE_AA)
            y += 42 if i == 0 else 34
        top = np.hstack([panels[0], panels[1]])
        bot = np.hstack([panels[2], legend])
        return np.vstack([top, bot])
    return np.vstack(panels)
