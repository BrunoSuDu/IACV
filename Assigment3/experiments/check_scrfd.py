"""Compare production SCRFD preprocessing and decoding with the pinned ONNX reference."""
from __future__ import annotations

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter

import numpy as np

from src.detection import SCRFDDetector, _letterbox, detector_model_path, nms
from src.video import imread

PROJECT = Path(__file__).resolve().parents[1]
REFERENCE = PROJECT / "tests/third_party/scrfd_ref.py"


class RecordedInference:
    """Give the reference the same ONNX outputs after checking its input tensor."""

    def __init__(self, blob: np.ndarray, outputs: list[np.ndarray]):
        self.blob = blob
        self.outputs = outputs

    def run(self, output_names, inputs):
        np.testing.assert_array_equal(next(iter(inputs.values())), self.blob)
        return self.outputs


def compare_final(ours, reference: np.ndarray) -> tuple[int, float, float]:
    if not ours or not len(reference):
        return len(ours) + len(reference), 1.0, 0.0
    boxes = np.stack([face.box for face in ours])
    other = reference[:, :4]
    common_low = np.maximum(boxes[:, None, :2], other[None, :, :2])
    common_high = np.minimum(boxes[:, None, 2:], other[None, :, 2:])
    intersection = np.prod(np.maximum(common_high - common_low + 1, 0), axis=2)
    area = np.prod(boxes[:, 2:] - boxes[:, :2] + 1, axis=1)
    other_area = np.prod(other[:, 2:] - other[:, :2] + 1, axis=1)
    overlaps = intersection / (area[:, None] + other_area - intersection)
    minimum, error = 1.0, 0.0
    matched = 0
    for index in range(min(len(ours), len(reference))):
        first, second = np.unravel_index(np.argmax(overlaps), overlaps.shape)
        iou = float(overlaps[first, second])
        if iou <= 0:
            break
        minimum = min(minimum, iou)
        error = max(error, abs(ours[first].score - float(reference[second, 4])))
        overlaps[first, :] = -1
        overlaps[:, second] = -1
        matched = index + 1
    return len(ours) + len(reference) - 2 * matched, minimum, error


def check_model(name: str, images: list[Path], reference_class) -> dict[str, int | float]:
    path = detector_model_path(name)
    model = SCRFDDetector(str(path), score_thresh=0.02, device="cpu", name=name)
    session = model.session
    upstream = reference_class(str(path), session=session)
    box_error = landmark_error = final_error = 0.0
    final_iou = 1.0
    candidate_count = unmatched = 0
    for source in images:
        image = imread(source)
        if image is None:
            raise ValueError(f"Could not read WIDER image {source}")
        canvas, _ = _letterbox(image, model.input_size)
        blob = model.input_blob(canvas)
        outputs = session.run(None, {model.input_name: blob})
        model.score_thresh = 0.02
        boxes, scores, points = model.decode(outputs)
        upstream.session = RecordedInference(blob, outputs)
        other_scores, other_boxes, other_points = upstream.forward(canvas, 0.02)
        np.testing.assert_array_equal(scores, np.concatenate(other_scores).reshape(-1), err_msg=str(source))
        candidate_count += len(scores)
        box_error = max(box_error, float(np.max(np.abs(boxes - np.concatenate(other_boxes)), initial=0)))
        landmark_error = max(landmark_error, float(np.max(np.abs(points - np.concatenate(other_points)), initial=0)))

        upstream.session = session
        model.score_thresh = 0.5
        ours = model.detect(image)
        reference, _ = upstream.detect(image, thresh=0.5, input_size=(640, 640))
        missing, iou, score_delta = compare_final(ours, reference)
        unmatched += missing
        final_iou = min(final_iou, iou)
        final_error = max(final_error, score_delta)

    if box_error >= 1e-3 or landmark_error >= 1e-3:
        raise ValueError(f"{name} pre-NMS differences exceed tolerance: boxes={box_error}, landmarks={landmark_error}")
    return {
        "candidates": candidate_count, "box_max_abs_error": box_error, "landmark_max_abs_error": landmark_error,
        "final_unmatched": unmatched, "final_min_iou": final_iou, "final_max_score_error": final_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=PROJECT / "data/widerface/WIDER_val/images")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/D0/metrics.json")
    args = parser.parse_args()
    manifest = PROJECT / "tests/fixtures/scrfd_wider_samples.txt"
    images = [args.images / line for line in manifest.read_text(encoding="utf-8").splitlines()
              if line and not line.startswith("#")]
    if not images:
        raise ValueError("The D0 image manifest is empty.")
    spec = spec_from_file_location("scrfd_reference", REFERENCE)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    upstream_nms = object.__new__(module.SCRFD)
    upstream_nms.nms_thresh = 0.4
    boxes = np.array([[0, 0, 2, 2], [1, 0, 3, 2], [10, 10, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    np.testing.assert_array_equal(nms(boxes, scores, 0.4), [0, 2])
    np.testing.assert_array_equal(upstream_nms.nms(np.column_stack((boxes, scores))), [0, 2])
    start = perf_counter()
    models = {}
    for name in ("scrfd_10g", "scrfd_500m"):
        models[name] = check_model(name, images, module.SCRFD)
        print(name, models[name], flush=True)
    result = {"images": len(images), "device": "cpu", "score_thresh": 0.02, "nms_reference_passed": True, "models": models,
              "elapsed_s": perf_counter() - start}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as report:
        json.dump(result, report, indent=2, allow_nan=False)
        report.write("\n")


if __name__ == "__main__":
    main()
