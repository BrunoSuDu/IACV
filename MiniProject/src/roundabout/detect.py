"""Vehicle detector wrapper around Ultralytics YOLO.

One class, `Detector`, hides the model family and returns plain numpy arrays so the tracker
and the evaluation code do not depend on Ultralytics result objects.

A COCO-pretrained model is reduced to one "vehicle" class by keeping the COCO vehicle ids
and running class-agnostic NMS, so a van scored as both "car" and "truck" yields one box.
A model fine-tuned on RAIVD already has the single class `vehicle`.
DOTAv1 OBB predictions retain their corners for drawing and use clipped horizontal
envelopes for the same IoU evaluation as the horizontal detectors.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# bicycle, car, motorcycle, bus, truck (RAIVD's "cycle" class covers bicycles and motorbikes)
COCO_VEHICLE_IDS = (1, 2, 3, 5, 7)


def dota_vehicle_ids(names):
    labels = {"large vehicle", "small vehicle"}
    ids = tuple(i for i, name in names.items() if name.lower().replace("-", " ") in labels)
    if len(ids) != 2:
        raise ValueError("expected DOTAv1 vehicle labels or explicit classes")
    return ids


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) float32, pixels of the input frame
    conf: np.ndarray  # (N,) float32
    cls: np.ndarray   # (N,) int, class id of the model (0 for the RAIVD model)
    corners: np.ndarray | None = None  # (N, 4, 2), OBB only

    def __len__(self) -> int:
        return len(self.conf)

    def filter(self, keep: np.ndarray) -> "Detections":
        return Detections(self.xyxy[keep], self.conf[keep], self.cls[keep],
                          None if self.corners is None else self.corners[keep])

    @property
    def centers(self) -> np.ndarray:
        return np.column_stack(((self.xyxy[:, 0] + self.xyxy[:, 2]) / 2,
                                (self.xyxy[:, 1] + self.xyxy[:, 3]) / 2))

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))


@dataclass
class Detector:
    weights: str | Path
    imgsz: int = 960
    conf: float = 0.25
    iou: float = 0.7
    device: str | int = 0
    half: bool = True
    max_det: int = 300
    classes: tuple[int, ...] | None = None  # None: vehicle ids for COCO models, all otherwise
    last_ms: dict = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        # Importing Ultralytics limits OpenCV to one thread for the whole process, which makes
        # the registration of the stabiliser several times slower. Restore the previous setting.
        threads = cv2.getNumThreads()
        from ultralytics import YOLO
        cv2.setNumThreads(threads)

        self.model = YOLO(str(self.weights))
        names = self.model.names
        self.is_coco = len(names) == 80 and names.get(2) == "car"
        if self.classes is None and self.is_coco:
            self.classes = COCO_VEHICLE_IDS
        elif self.classes is None and self.model.task == "obb":
            self.classes = dota_vehicle_ids(names)
        try:
            import torch
            if not torch.cuda.is_available():
                self.device, self.half = "cpu", False
        except ImportError:  # pragma: no cover
            self.device, self.half = "cpu", False

    def _predict(self, source, **overrides):
        kw = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device,
                  quantize="fp16" if self.half else None, max_det=self.max_det, verbose=False,
                  classes=list(self.classes) if self.classes else None, agnostic_nms=True)
        kw.update(overrides)
        return self.model.predict(source, **kw)

    @staticmethod
    def _to_detections(res) -> Detections:
        b = res.obb if res.obb is not None else res.boxes
        if b is None or len(b) == 0:
            return Detections.empty()
        corners = None
        if res.obb is not None:
            corners = b.xyxyxyxy.cpu().numpy().astype(np.float32)
            h, w = res.orig_shape
            boxes = np.column_stack((corners.min(1), corners.max(1)))
            np.clip(boxes, 0, [w, h, w, h], out=boxes)
        else:
            boxes = b.xyxy.cpu().numpy().astype(np.float32)
        return Detections(boxes,
                          b.conf.cpu().numpy().astype(np.float32),
                          b.cls.cpu().numpy().astype(int), corners)

    def __call__(self, frame: np.ndarray, **overrides) -> Detections:
        """Detect vehicles in one BGR frame. Timings of the call are left in `last_ms`."""
        t0 = time.perf_counter()
        res = self._predict(frame, **overrides)[0]
        dets = self._to_detections(res)
        self.last_ms = dict(res.speed, total=(time.perf_counter() - t0) * 1000)
        return dets

    def predict_many(self, sources, batch: int = 8, **overrides):
        """Yield (path_or_index, Detections) for a list of image paths or frames."""
        for i in range(0, len(sources), batch):
            chunk = sources[i:i + batch]
            for j, res in enumerate(self._predict(chunk, **overrides)):
                yield i + j, self._to_detections(res)

    def warmup(self, shape=(1080, 1920, 3), n: int = 3) -> None:
        dummy = np.zeros(shape, np.uint8)
        for _ in range(n):
            self(dummy)
