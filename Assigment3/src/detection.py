"""Face detectors with a common interface.

- SCRFD (InsightFace), two members of the family with different cost:
  SCRFD-10GF (det_10g, from the buffalo_l pack) and SCRFD-0.5GF (det_500m, buffalo_s).
  The ONNX graphs end at the raw head outputs; anchor decoding and NMS are done here.
- YuNet (OpenCV Zoo), a much smaller detector run through cv2.FaceDetectorYN,
  used as the lightweight alternative.

All detectors return a list of Detection with box, score and 5 landmarks in the
order: left eye, right eye, nose tip, left mouth corner, right mouth corner
(left/right as seen in the image).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .ort_utils import create_session, session_device
from .structures import Detection

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_INPUT_SIZE = 640
# Bump when the shared resize or padding behavior changes.
LETTERBOX_VERSION = 2
YUNET_TOP_K = 5000

DETECTOR_FILES = {
    "scrfd_10g": "scrfd_10g_kps.onnx",
    "scrfd_500m": "scrfd_500m_kps.onnx",
    "yunet": "face_detection_yunet_2023mar.onnx",
}


def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, tuple[float, float]]:
    """Build the SCRFD ONNX canvas and return the actual x and y resize scales."""
    h, w = image.shape[:2]
    ratio = h / w
    if ratio > 1:
        nh, nw = size, max(1, int(size / ratio))
    else:
        nh, nw = max(1, int(size * ratio)), size
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(image, (nw, nh))
    return canvas, (nw / w, nh / h)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Apply the SCRFD ONNX sample's inclusive-pixel IoU convention."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1 + 1, 0, None) * np.clip(yy2 - yy1 + 1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


class FaceDetector:
    name = "base"
    device = "cpu"

    def detect(self, image: np.ndarray) -> list[Detection]:
        raise NotImplementedError


class SCRFDDetector(FaceDetector):
    """SCRFD with 5-point landmarks (strides 8, 16, 32; 2 anchors per location)."""

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2
    INPUT_MEAN = (127.5, 127.5, 127.5)
    INPUT_SCALE = 1.0 / 128
    INPUT_SWAP_RB = True
    # Bump for changes to decoding, coordinate remapping or NMS.
    POSTPROCESS_VERSION = 2

    def __init__(self, model_path: str, input_size: int = DEFAULT_INPUT_SIZE, score_thresh: float = 0.5,
                 nms_thresh: float = 0.4, device: str = "auto", name: str = "scrfd"):
        self.session = create_session(model_path, device)
        self.device = session_device(self.session)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.name = name
        self._centers: dict[tuple[int, int, int], np.ndarray] = {}

    def _anchor_centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        if key not in self._centers:
            ys, xs = np.mgrid[:h, :w]
            centers = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            self._centers[key] = np.repeat(centers, self.NUM_ANCHORS, axis=0)
        return self._centers[key]

    def input_blob(self, canvas: np.ndarray) -> np.ndarray:
        return cv2.dnn.blobFromImage(
            canvas, self.INPUT_SCALE, (self.input_size, self.input_size),
            self.INPUT_MEAN, swapRB=self.INPUT_SWAP_RB,
        )

    def decode(self, outs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode thresholded candidates in stride and anchor order."""
        n = len(self.STRIDES)

        boxes_all, scores_all, kps_all = [], [], []
        for i, stride in enumerate(self.STRIDES):
            scores = outs[i].reshape(-1)
            keep = scores >= self.score_thresh
            if not keep.any():
                continue
            fh = fw = self.input_size // stride
            centers = self._anchor_centers(fh, fw, stride)[keep]
            dist = outs[i + n].reshape(-1, 4)[keep] * stride
            kps = outs[i + 2 * n].reshape(-1, 10)[keep] * stride
            # Distances from the anchor centre to the four sides of the box.
            boxes = np.concatenate([centers - dist[:, :2], centers + dist[:, 2:]], axis=1)
            kps = kps.reshape(-1, 5, 2) + centers[:, None, :]
            boxes_all.append(boxes)
            scores_all.append(scores[keep])
            kps_all.append(kps)

        if not boxes_all:
            return (np.empty((0, 4), np.float32), np.empty(0, np.float32),
                    np.empty((0, 5, 2), np.float32))
        return np.concatenate(boxes_all), np.concatenate(scores_all), np.concatenate(kps_all)

    def detect(self, image: np.ndarray) -> list[Detection]:
        canvas, (_, scale) = _letterbox(image, self.input_size)
        blob = self.input_blob(canvas)
        boxes, scores, kps = self.decode(self.session.run(None, {self.input_name: blob}))
        boxes, kps = boxes / scale, kps / scale
        order = scores.argsort()[::-1]
        keep = order[nms(boxes[order], scores[order], self.nms_thresh)]
        return [Detection(boxes[i].astype(np.float32), float(scores[i]), kps[i].astype(np.float32))
                for i in keep]


class YuNetDetector(FaceDetector):
    """OpenCV YuNet on CPU. Set input_size to None for native-resolution input."""

    POSTPROCESS_VERSION = 2

    def __init__(self, model_path: str, score_thresh: float = 0.5, nms_thresh: float = 0.4,
                 top_k: int = YUNET_TOP_K, name: str = "yunet", *, input_size: int | None = None):
        # Loaded from a buffer: OpenCV cannot open file paths with non-ASCII characters on Windows.
        buffer = np.fromfile(model_path, dtype=np.uint8)
        self.model = cv2.FaceDetectorYN.create("onnx", buffer, np.empty(0, np.uint8), (320, 320),
                                               score_thresh, nms_thresh, top_k)
        self.name = name
        self.device = "cpu"
        self.input_size = input_size
        self._size = None

    def detect(self, image: np.ndarray) -> list[Detection]:
        canvas, scales = (image, (1.0, 1.0))
        if self.input_size is not None:
            canvas, scales = _letterbox(image, self.input_size)
        h, w = canvas.shape[:2]
        if self._size != (w, h):
            self.model.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self.model.detect(canvas)
        if faces is None:
            return []
        dets = []
        scale_xy = np.asarray(scales, dtype=np.float32)
        for f in faces:
            coordinates = (f[:14].reshape(-1, 2) / scale_xy).reshape(-1)
            x, y, bw, bh = coordinates[:4]
            box = np.array([x, y, x + bw, y + bh], dtype=np.float32)
            # YuNet order: right eye, left eye, nose, right mouth, left mouth
            # (subject's right/left, i.e. image left first), same as SCRFD.
            kps = coordinates[4:].reshape(5, 2)
            dets.append(Detection(box, float(f[14]), kps))
        return dets


def detector_model_path(name: str) -> Path:
    filename = DETECTOR_FILES.get(name)
    if filename is None:
        raise ValueError(f"Unknown detector {name!r}; choose from {list(DETECTOR_FILES)}")
    path = MODELS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Detector weights not found: {path}. See README, 'Model acquisition'.")
    return path


def detector_profile(name: str) -> tuple[object, ...]:
    if name == "yunet":
        return ("yunet", LETTERBOX_VERSION, YuNetDetector.POSTPROCESS_VERSION, YUNET_TOP_K)
    return (
        "scrfd", LETTERBOX_VERSION, SCRFDDetector.POSTPROCESS_VERSION,
        SCRFDDetector.STRIDES, SCRFDDetector.NUM_ANCHORS, SCRFDDetector.INPUT_MEAN,
        SCRFDDetector.INPUT_SCALE, SCRFDDetector.INPUT_SWAP_RB,
    )


def build_detector(name: str, score_thresh: float = 0.5, nms_thresh: float = 0.4,
                   input_size: int | None = DEFAULT_INPUT_SIZE, device: str = "auto") -> FaceDetector:
    path = detector_model_path(name)
    if name == "yunet":
        return YuNetDetector(
            str(path), score_thresh, nms_thresh, top_k=YUNET_TOP_K, name=name, input_size=input_size
        )
    size = DEFAULT_INPUT_SIZE if input_size is None else input_size
    return SCRFDDetector(str(path), size, score_thresh, nms_thresh, device, name=name)
