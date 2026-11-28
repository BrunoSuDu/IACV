"""Compare the displayed results of two replays on the same source frames."""
from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path


def read_frames(path: Path) -> dict[int, dict]:
    frames = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must contain a frame record.")
            if row.get("type") == "header":
                continue
            index, processed = row.get("frame_index"), row.get("processed")
            if type(index) is not int or index < 0 or type(processed) is not bool or index in frames:
                raise ValueError(f"{path}:{line_number} has an invalid or duplicate frame index or processed flag.")
            if processed:
                faces = row.get("faces")
                if not isinstance(faces, list):
                    raise ValueError(f"{path}:{line_number} must contain a face list.")
                for face in faces:
                    box = face.get("box") if isinstance(face, dict) else None
                    if not isinstance(box, list) or len(box) != 4 or any(
                        type(value) not in (int, float) or not isfinite(value) for value in box
                    ):
                        raise ValueError(f"{path}:{line_number} has an invalid detection box.")
            frames[index] = row
    if not frames:
        raise ValueError(f"{path} contains no frames.")
    return frames


def box_iou(a: list[float], b: list[float]) -> float:
    if a == b:
        return 1.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def display_labels(face: dict) -> tuple:
    attributes = face.get("attributes", {})
    return (face.get("display"), *(
        attributes.get(key, {}).get("display") for key in ("apparent_age", "gender_label", "facial_expression")
    ))


def difference(first: dict, second: dict, threshold: float) -> str | None:
    if first["processed"] != second["processed"]:
        return "Processed flags differ."
    if not first["processed"]:
        return None
    for key in ("gallery_version", "recognition_config"):
        if first.get(key) != second.get(key):
            return f"{key} differs."
    first_faces, second_faces = first["faces"], second["faces"]
    if len(first_faces) != len(second_faces):
        return f"Face counts differ ({len(first_faces)} and {len(second_faces)})."
    pairs = sorted(
        (box_iou(a["box"], b["box"]), i, j)
        for i, a in enumerate(first_faces) for j, b in enumerate(second_faces)
    )
    matched_first, matched_second = set(), set()
    for iou, i, j in reversed(pairs):
        if iou < threshold:
            break
        if i in matched_first or j in matched_second:
            continue
        if display_labels(first_faces[i]) != display_labels(second_faces[j]):
            return "Displayed labels differ for a matched face."
        matched_first.add(i)
        matched_second.add(j)
    if len(matched_first) != len(first_faces):
        return f"Could not pair every face at IoU >= {threshold:g}."
    return None


def compare(first: dict[int, dict], second: dict[int, dict], iou_threshold: float = 0.99) -> dict:
    indices = sorted(first.keys() | second.keys())
    first_mismatch = None
    total = 0
    for index in indices:
        if index not in first:
            reason = "Frame is missing from the first replay."
        elif index not in second:
            reason = "Frame is missing from the second replay."
        else:
            reason = difference(first[index], second[index], iou_threshold)
        if reason is not None:
            total += 1
            if first_mismatch is None:
                first_mismatch = {"frame_index": index, "reason": reason}
    return {
        "iou_threshold": iou_threshold, "frames_compared": len(indices),
        "mismatched_frames": total, "first_mismatch": first_mismatch,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.99)
    args = parser.parse_args()
    if not 0 < args.iou_threshold <= 1:
        parser.error("--iou-threshold must be in (0, 1].")
    try:
        result = compare(read_frames(args.first), read_frames(args.second), args.iou_threshold)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["mismatched_frames"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
