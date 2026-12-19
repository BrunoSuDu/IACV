"""Drawing helpers for scene overlays."""
from __future__ import annotations

import cv2
import numpy as np

from .scene import Scene, circle_polygon
from .stabilize import transform_points

ENTRY_COLOR = (60, 200, 60)
EXIT_COLOR = (40, 40, 230)
QUEUE_COLOR = (0, 200, 255)
ROI_COLOR = (0, 230, 230)
RING_COLOR = (230, 160, 40)


def _map(pts: np.ndarray, H_ref_to_frame: np.ndarray | None) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if H_ref_to_frame is not None:
        pts = transform_points(H_ref_to_frame, pts)
    return np.round(pts).astype(np.int32)


def draw_scene(img: np.ndarray, scene: Scene, H_ref_to_frame: np.ndarray | None = None,
               alpha: float = 0.25, labels: bool = True) -> np.ndarray:
    """Overlay ROI, ring, queue zones and gate lines. Pass H_ref_to_frame to draw the
    reference-frame geometry onto a raw (unstabilised) frame."""
    out = img.copy()
    fill = img.copy()
    for g in scene.gates:
        cv2.fillPoly(fill, [_map(g.queue, H_ref_to_frame)], QUEUE_COLOR)
    out = cv2.addWeighted(fill, alpha, out, 1 - alpha, 0)

    cv2.polylines(out, [_map(scene.roi, H_ref_to_frame)], True, ROI_COLOR, 2, cv2.LINE_AA)
    for r in (scene.ring.r_inner, scene.ring.r_outer):
        cv2.polylines(out, [_map(circle_polygon(scene.ring.center, r), H_ref_to_frame)], True,
                      RING_COLOR, 2, cv2.LINE_AA)
    for g in scene.gates:
        cv2.polylines(out, [_map(g.queue, H_ref_to_frame)], True, QUEUE_COLOR, 1, cv2.LINE_AA)
        for line, color, tag in ((g.entry_line, ENTRY_COLOR, "in"), (g.exit_line, EXIT_COLOR, "out")):
            p = _map(line, H_ref_to_frame)
            cv2.line(out, tuple(p[0]), tuple(p[1]), color, 4, cv2.LINE_AA)
            if labels:
                m = p.mean(axis=0).astype(int)
                text = f"{g.name}-{tag}"
                cv2.putText(out, text, (m[0] + 6, m[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(out, text, (m[0] + 6, m[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return out


def draw_detections(img: np.ndarray, dets, min_conf: float = 0.0, color=(255, 0, 255),
                    thickness: int = 2, show_conf: bool = True) -> np.ndarray:
    """Draw detection boxes (a `Detections`), with the score above each box."""
    out = img.copy()
    scale = max(img.shape[:2]) / 1920
    for i, ((x1, y1, x2, y2), c) in enumerate(zip(dets.xyxy, dets.conf)):
        if c < min_conf:
            continue
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        width = max(1, round(thickness * scale))
        if dets.corners is None:
            cv2.rectangle(out, p1, p2, color, width, cv2.LINE_AA)
        else:
            cv2.polylines(out, [dets.corners[i].round().astype(np.int32)], True,
                          color, width, cv2.LINE_AA)
        if show_conf:
            cv2.putText(out, f"{c:.2f}", (p1[0], p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45 * scale, color, max(1, round(scale)), cv2.LINE_AA)
    return out
