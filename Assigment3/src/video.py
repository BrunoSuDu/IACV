"""Frame sources: webcam, video file, or a list of images (for repeatable tests)."""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

from .structures import Frame

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# cv2.imread/imwrite fail on Windows paths with non-ASCII characters; these do not.
def imread(path) -> "np.ndarray | None":
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, image) -> bool:
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", image)
    if ok:
        buf.tofile(str(path))
    return ok


class FrameSource:
    """Iterate over Frames. `source` is a webcam index ("0"), a video path,
    an image path or a folder of images."""

    def __init__(self, source: str, width: int | None = None, height: int | None = None):
        self.source = source
        self.images: list[Path] | None = None
        self.cap = None
        p = Path(source)
        if source.isdigit():
            self.cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        elif p.is_dir():
            self.images = sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXT)
        elif p.suffix.lower() in IMAGE_EXT:
            self.images = [p]
        else:
            self.cap = cv2.VideoCapture(str(p))
        if self.cap is not None and not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source {source!r}")
        if self.images is not None and not self.images:
            raise RuntimeError(f"No images found in {source!r}")
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap is not None and not self.is_live else 0.0
        self.fps = fps if math.isfinite(fps) and fps > 0 else None

    @property
    def is_images(self) -> bool:
        return self.images is not None

    @property
    def is_live(self) -> bool:
        return self.source.isdigit()

    def __iter__(self):
        if self.images is not None:
            for i, path in enumerate(self.images):
                img = imread(path)
                if img is not None:
                    yield Frame(img, time.perf_counter(), i)
            return
        i = 0
        last_media_time = -math.inf
        while True:
            ok, img = self.cap.read()
            if not ok:
                break
            capture_time = time.perf_counter()
            media_time = None
            if not self.is_live:
                position = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if math.isfinite(position) and position >= 0 and position > last_media_time:
                    media_time = position
                elif self.fps is not None:
                    media_time = i / self.fps
                if media_time is not None:
                    last_media_time = media_time
            yield Frame(img, capture_time, i, media_time)
            i += 1

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
