"""Drawing helpers for the live view."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .structures import Detection

# One colour per landmark: left eye, right eye, nose, left mouth, right mouth (image left/right).
LANDMARK_COLORS = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255)]
BOX_COLOR = (80, 200, 80)


def draw_label(img: np.ndarray, text: str, org: tuple[int, int], color=(255, 255, 255),
               bg=(0, 0, 0), scale: float = 0.5) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y + 2), bg, -1)
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def prepare_preview(
    image: np.ndarray,
    detections: list[Detection],
    mirror: bool,
    *,
    aligned: list[np.ndarray | None] | None = None,
) -> tuple[np.ndarray, list[Detection]]:
    """Compose the frame and aligned thumbnails with one display orientation."""
    view = cv2.flip(image, 1) if mirror else image.copy()
    preview_detections = detections
    if mirror:
        right_edge = image.shape[1] - 1
        preview_detections = []
        for det in detections:
            x1, y1, x2, y2 = det.box
            box = np.array([right_edge - x2, y1, right_edge - x1, y2], dtype=det.box.dtype)
            landmarks = None
            if det.landmarks is not None:
                landmarks = det.landmarks.copy()
                landmarks[:, 0] = right_edge - landmarks[:, 0]
            preview_detections.append(Detection(box, det.score, landmarks))
    if aligned:
        draw_aligned_preview(view, aligned, mirror=mirror)
    return view, preview_detections


def draw_detection(img: np.ndarray, det: Detection) -> None:
    x1, y1, x2, y2 = det.box.round().astype(int)
    thickness = max(1, round(max(img.shape[:2]) / 600))
    cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, thickness)
    draw_label(img, f"{det.score:.2f}", (x1, max(y1, 14)), bg=BOX_COLOR, color=(0, 0, 0))
    if det.landmarks is not None:
        r = max(1, thickness + 1)
        for (x, y), c in zip(det.landmarks.round().astype(int), LANDMARK_COLORS):
            cv2.circle(img, (int(x), int(y)), r, c, -1)


@lru_cache(maxsize=8)
def _identity_font(size: int = 17):
    from PIL import ImageFont

    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    return ImageFont.truetype(str(font_path), size) if font_path.is_file() else ImageFont.load_default(size)


def draw_identity(
    img: np.ndarray, det: Detection, text: str | None, state: str, *,
    attributes: list[str] | None = None,
    occupied: list[tuple[int, int, int, int]] | None = None,
) -> None:
    """Keep one face's identity and attribute readouts together."""
    from PIL import Image, ImageDraw

    lines = ([] if text is None else [text]) + (attributes or [])
    if not lines:
        return
    frame_height, frame_width = img.shape[:2]
    font = _identity_font()
    bounds = [font.getbbox(line) for line in lines]
    text_width = max(right - left for left, _, right, _ in bounds)
    if text_width + 8 > frame_width:
        font = _identity_font(max(9, int(17 * max(1, frame_width - 8) / text_width)))
        bounds = [font.getbbox(line) for line in lines]
        text_width = max(right - left for left, _, right, _ in bounds)
    line_heights = [bottom - top + 5 for _, top, _, bottom in bounds]
    label = Image.new("RGB", (text_width + 8, sum(line_heights) + 1), (45, 45, 45))
    draw = ImageDraw.Draw(label)
    if text is not None:
        background = {
            "confirmed": (23, 99, 62),
            "provisional": (137, 84, 18),
            "unknown": (45, 45, 45),
        }
        draw.rectangle((0, 0, label.width - 1, line_heights[0] - 1), fill=background[state])
    row_y = 0
    for line, (left, top, _, _), line_height in zip(lines, bounds, line_heights, strict=True):
        draw.text((4 - left, row_y + 2 - top), line, font=font, fill=(255, 255, 255))
        row_y += line_height

    pixels = np.asarray(label)
    height, width = min(frame_height, label.height), min(frame_width, label.width)
    x1, y1, x2, y2 = (round(float(value)) for value in det.box)
    below, above = y2 + 2, y1 - height - 18
    if below + height > frame_height:
        below, above = above, below
    anchors = [(x1, below), (x2 - width, below), (x1, above), (x2 - width, above)]
    anchors.extend([(x2 + 2, y1), (x1 - width - 2, y1)])
    placements = [
        (min(max(0, x), frame_width - width), min(max(0, y), frame_height - height))
        for x, y in anchors
    ]
    x, y = next((
        (x, y) for x, y in placements
        if not any(x < right and x + width > left and y < bottom and y + height > top
                   for left, top, right, bottom in (occupied or ()))
    ), placements[0])
    if occupied is not None:
        occupied.append((x, y, x + width, y + height))
    img[y:y + height, x:x + width] = pixels[:height, :width, ::-1]


def draw_status(img: np.ndarray, lines: list[str]) -> None:
    y = 20
    for line in lines:
        draw_label(img, line, (6, y), scale=0.55, bg=(40, 40, 40))
        y += 22


def draw_capture_status(
    img: np.ndarray, lines: list[str], *, warning: str | None = None, highlight: str | None = None,
) -> None:
    """Draw the recording status and any warning on the preview copy."""
    from PIL import Image, ImageDraw

    font = _identity_font()
    highlight_font = _identity_font(21)
    rows: list[tuple[str, tuple[int, int, int], object]] = []
    if highlight is not None:
        rows.append((highlight, (31, 111, 235), highlight_font))
    rows.extend((line, (40, 40, 40), font) for line in lines)
    if warning is not None:
        rows.append((warning, (181, 42, 23), font))
    bounds = [row_font.getbbox(text) for text, _, row_font in rows]
    heights = [bottom - top + 8 for _, top, _, bottom in bounds]
    width = min(img.shape[1], max(right - left for left, _, right, _ in bounds) + 12)
    panel = Image.new("RGB", (width, sum(heights)))
    draw = ImageDraw.Draw(panel)
    y = 0
    for (text, background, row_font), (left, top, _, _), height in zip(rows, bounds, heights, strict=True):
        draw.rectangle((0, y, width - 1, y + height - 1), fill=background)
        draw.text((6 - left, y + 4 - top), text, fill=(255, 255, 255), font=row_font)
        y += height
    height = min(img.shape[0], panel.height)
    img[:height, :width] = np.asarray(panel)[:height, :, ::-1]


def crops_strip(crops: list[np.ndarray], size: int = 112, max_n: int = 8) -> np.ndarray | None:
    if not crops:
        return None
    crops = [cv2.resize(c, (size, size)) for c in crops[:max_n]]
    return np.hstack(crops)


def draw_aligned_preview(
    img: np.ndarray, aligned: list[np.ndarray | None], *, mirror: bool = False
) -> None:
    """Show the current aligned face crops in the lower-left corner."""
    height, width = img.shape[:2]
    size = min(112, width, max(1, height // 3))
    max_faces = min(8, width // size)
    crops = [crop for crop in aligned if crop is not None][:max_faces]
    if mirror:
        crops = [cv2.flip(crop, 1) for crop in crops]
    strip = crops_strip(crops, size=size)
    if strip is not None:
        img[-strip.shape[0]:, :strip.shape[1]] = strip
