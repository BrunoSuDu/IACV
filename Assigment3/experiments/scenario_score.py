"""Score the five required system test scenarios (Assignment section 6.2) from replay JSONL logs."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tomllib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from experiments.replay_consistency import box_iou

DEFAULT_IOU_THRESHOLD = 0.5


def _emit_warning(warnings_list: list[str], message: str) -> None:
    warnings_list.append(message)
    print(f"WARNING: {message}", file=sys.stderr)


@dataclass(frozen=True)
class TargetBox:
    frame_index: int
    box: list[float]
    identity: str | None
    role: str
    condition: str | None


def _load_jsonl_frames(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    frames: list[dict] = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if isinstance(row, dict) and row.get("type") != "header" and row.get("processed") is True:
                frames.append(row)
    frames.sort(key=lambda row: int(row.get("frame_index", 0)))
    return frames


def _load_target_boxes(path: Path | None) -> dict[int, list[TargetBox]]:
    by_frame: dict[int, list[TargetBox]] = defaultdict(list)
    if path is None or not path.is_file():
        return by_frame
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            frame_idx = int(row["frame_index"])
            box = [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            identity = (row.get("identity") or "").strip() or None
            role = (row.get("role") or ("enrolled" if identity else "unenrolled")).strip()
            condition = (row.get("condition") or "").strip() or None
            by_frame[frame_idx].append(TargetBox(frame_idx, box, identity, role, condition))
    return by_frame


def match_predictions_to_targets(
    faces: list[dict],
    targets: list[TargetBox],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> tuple[dict[int, dict], list[dict]]:
    """Greedy one-to-one IoU matching sorted descending; returns (target_idx -> face, unmatched_faces)."""
    pairs: list[tuple[float, int, int]] = []
    for p_idx, face in enumerate(faces):
        p_box = face.get("box")
        if not isinstance(p_box, list) or len(p_box) != 4:
            continue
        for t_idx, target in enumerate(targets):
            iou = box_iou(p_box, target.box)
            if iou >= iou_threshold:
                pairs.append((iou, p_idx, t_idx))
    pairs.sort(key=lambda item: item[0], reverse=True)

    matched_pred: set[int] = set()
    matched_targets: dict[int, dict] = {}
    for _iou, p_idx, t_idx in pairs:
        if p_idx in matched_pred or t_idx in matched_targets:
            continue
        matched_pred.add(p_idx)
        matched_targets[t_idx] = faces[p_idx]
    unmatched = [face for p_idx, face in enumerate(faces) if p_idx not in matched_pred]
    return matched_targets, unmatched


def _frame_time_s(row: dict) -> float | None:
    for key in ("source_time_s", "capture_monotonic_s"):
        val = row.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and isfinite(float(val)):
            return float(val)
    return None


def _frames_in_segment(frames: list[dict], seg: dict) -> list[dict]:
    start_s = seg.get("start_s")
    end_s = seg.get("end_s")
    exclusive_end = seg.get("end_exclusive", False)
    selected = []
    for row in frames:
        t = _frame_time_s(row)
        if t is not None and exclusive_end:
            t = round(t, 3)
        if start_s is not None and (t is None or t < float(start_s)):
            continue
        if end_s is not None and (t is None or t > float(end_s) or (exclusive_end and t == float(end_s))):
            continue
        selected.append(row)
    return selected


def _ratio(k: int, n: int) -> float | None:
    return float(k / n) if n > 0 else None


def _score_single_multi(scenario: dict, frames: list[dict]) -> dict[str, object]:
    exact = 0
    total = 0
    for seg in scenario.get("segments", []):
        expected_count = int(seg["expected_count"])
        for row in _frames_in_segment(frames, seg):
            total += 1
            faces = row.get("faces") if isinstance(row.get("faces"), list) else []
            if len(faces) == expected_count:
                exact += 1
    rate = _ratio(exact, total)
    min_rate = float(scenario.get("min_exact_count_rate", 0.85))
    if total == 0:
        status = "unverified"
    else:
        status = "pass" if rate is not None and rate >= min_rate else "fail"
    return {
        "exact_count_frames": exact,
        "total_frames": total,
        "exact_count_rate": rate,
        "actual_summary": f"{exact}/{total} ({rate * 100:.1f}%)" if rate is not None else "0/0 (N/A)",
        "status": status,
    }


def _score_enter_leave(
    scenario: dict, frames: list[dict], targets_by_frame: dict[int, list[TargetBox]], iou_threshold: float,
) -> dict[str, object]:
    empty_frames = 0
    false_box_frames = 0
    annotated_present_frames = 0
    extra_boxes_on_present = 0
    counted_present_frames = 0
    extra_boxes_by_count = 0
    missed_present_frames = 0

    for seg in scenario.get("segments", []):
        expected_count = int(seg["expected_count"])
        for row in _frames_in_segment(frames, seg):
            faces = row.get("faces") if isinstance(row.get("faces"), list) else []
            if expected_count == 0:
                empty_frames += 1
                if len(faces) > 0:
                    false_box_frames += 1
            else:
                # Reported only: the pass rule is about boxes on an empty field, but a run that never detects the
                # person must not look clean, so frames with fewer boxes than people are counted.
                if len(faces) < expected_count:
                    missed_present_frames += 1
                targets = targets_by_frame.get(int(row["frame_index"]))
                if targets:
                    annotated_present_frames += 1
                    _, unmatched = match_predictions_to_targets(faces, targets, iou_threshold)
                    extra_boxes_on_present += len(unmatched)
                else:
                    # Without target boxes, boxes beyond the annotated head count are the extra boxes.
                    counted_present_frames += 1
                    extra_boxes_by_count += max(0, len(faces) - expected_count)
    if annotated_present_frames == 0:
        annotated_present_frames, extra_boxes_on_present = counted_present_frames, extra_boxes_by_count
        present_method = "count (no target boxes)"
    else:
        present_method = "IoU match to target boxes"

    max_false = int(scenario.get("max_false_box_frames", 0))
    if empty_frames == 0:
        status = "unverified"
    else:
        status = "pass" if false_box_frames <= max_false else "fail"
    return {
        "empty_frames": empty_frames,
        "false_box_frames_after_leave": false_box_frames,
        "annotated_present_frames": annotated_present_frames,
        "extra_boxes_on_present_frames": extra_boxes_on_present,
        "missed_present_frames": missed_present_frames,
        "present_frames_method": present_method,
        "actual_summary": (
            f"empty false-box {false_box_frames}/{empty_frames}; "
            f"extra boxes while present {extra_boxes_on_present} ({annotated_present_frames} frames); "
            f"present frames with a missing face {missed_present_frames}"
        ),
        "status": status,
    }


def _score_conditions(
    scenario: dict, frames: list[dict], targets_by_frame: dict[int, list[TargetBox]], iou_threshold: float,
) -> dict[str, object]:
    by_cond: dict[str, dict[str, int]] = defaultdict(lambda: {
        "targets": 0, "matched": 0,
        "gender_valid": 0, "gender_uncertain": 0, "gender_unavailable": 0,
        "expr_valid": 0, "expr_uncertain": 0, "expr_unavailable": 0,
    })
    warnings_list: list[str] = []
    scenario_name = str(scenario.get("name", "conditions"))

    for seg_idx, seg in enumerate(scenario.get("segments", [])):
        seg_cond = str(seg.get("condition", "unspecified"))
        expected_count = int(seg.get("expected_count", 1))
        seg_frames = _frames_in_segment(frames, seg)
        unboxed_multi_frames = 0
        for row in seg_frames:
            faces = row.get("faces") if isinstance(row.get("faces"), list) else []
            targets = targets_by_frame.get(int(row["frame_index"]))
            if targets:
                matched_map, _ = match_predictions_to_targets(faces, targets, iou_threshold)
                for t_idx, target in enumerate(targets):
                    cond = target.condition or seg_cond
                    bucket = by_cond[cond]
                    bucket["targets"] += 1
                    face = matched_map.get(t_idx)
                    if face is not None:
                        bucket["matched"] += 1
                        _accumulate_attr_counts(bucket, face)
            else:
                if expected_count > 1:
                    unboxed_multi_frames += 1
                bucket = by_cond[seg_cond]
                bucket["targets"] += expected_count
                matched_faces = faces[:expected_count]
                bucket["matched"] += len(matched_faces)
                for face in matched_faces:
                    _accumulate_attr_counts(bucket, face)
        if expected_count > 1 and unboxed_multi_frames > 0:
            _emit_warning(
                warnings_list,
                f"Scenario '{scenario_name}' (conditions) segment {seg_idx} "
                f"[{seg.get('start_s')}..{seg.get('end_s')}s]: expected_count={expected_count} > 1 "
                f"without per-frame target boxes on {unboxed_multi_frames}/{len(seg_frames)} frame(s); "
                "falling back to face-list order is approximate and unverified.",
            )

    summary_by_cond: dict[str, dict[str, object]] = {}
    total_targets = 0
    total_matched = 0
    for cond, b in sorted(by_cond.items()):
        total_targets += b["targets"]
        total_matched += b["matched"]
        summary_by_cond[cond] = {
            "matched": b["matched"],
            "targets": b["targets"],
            "detection_coverage": _ratio(b["matched"], b["targets"]),
            "gender_uncertain": b["gender_uncertain"],
            "gender_valid": b["gender_valid"],
            "gender_uncertain_rate": _ratio(b["gender_uncertain"], b["gender_valid"]),
            "gender_unavailable": b["gender_unavailable"],
            "expression_uncertain": b["expr_uncertain"],
            "expression_valid": b["expr_valid"],
            "expression_uncertain_rate": _ratio(b["expr_uncertain"], b["expr_valid"]),
            "expression_unavailable": b["expr_unavailable"],
        }

    overall_cov = _ratio(total_matched, total_targets)
    min_cov = float(scenario.get("min_detection_coverage", 0.70))
    if total_targets == 0:
        status = "unverified"
    else:
        status = "pass" if overall_cov is not None and overall_cov >= min_cov else "fail"
    parts = [
        f"{cond}: cov {d['matched']}/{d['targets']}"
        for cond, d in summary_by_cond.items()
    ]
    return {
        "conditions": summary_by_cond,
        "overall_detection_coverage": overall_cov,
        "warnings": warnings_list,
        "actual_summary": "; ".join(parts) if parts else "0/0 (N/A)",
        "status": status,
    }


def _accumulate_attr_counts(bucket: dict[str, int], face: dict) -> None:
    attrs = face.get("attributes") if isinstance(face.get("attributes"), dict) else {}
    gender = attrs.get("gender_label") if isinstance(attrs.get("gender_label"), dict) else {}
    g_state = gender.get("state")
    if g_state == "accepted":
        bucket["gender_valid"] += 1
    elif g_state == "uncertain":
        bucket["gender_valid"] += 1
        bucket["gender_uncertain"] += 1
    elif g_state == "unavailable":
        bucket["gender_unavailable"] += 1

    expr = attrs.get("facial_expression") if isinstance(attrs.get("facial_expression"), dict) else {}
    e_state = expr.get("state")
    if e_state == "accepted":
        bucket["expr_valid"] += 1
    elif e_state == "uncertain":
        bucket["expr_valid"] += 1
        bucket["expr_uncertain"] += 1
    elif e_state == "unavailable":
        bucket["expr_unavailable"] += 1


def _score_two_enrolled(
    scenario: dict, frames: list[dict], targets_by_frame: dict[int, list[TargetBox]], iou_threshold: float,
) -> dict[str, object]:
    per_person: dict[str, dict[str, int]] = defaultdict(lambda: {
        "targets": 0, "matched": 0, "confirmed_correct": 0, "provisional_correct": 0,
        "wrong_name": 0, "unknown": 0, "missed": 0,
    })
    verified_frames = 0
    unverified_frames = 0
    warnings_list: list[str] = []
    unverified_segments: list[dict[str, object]] = []
    scenario_name = str(scenario.get("name", "two_enrolled"))
    name_presence_segments = 0
    unexpected_names = 0
    duplicate_name_frames = 0

    for seg_idx, seg in enumerate(scenario.get("segments", [])):
        expected_count = int(seg.get("expected_count", 2))
        seg_frames = _frames_in_segment(frames, seg)
        annotated_in_seg = [
            (
                row,
                [
                    t for t in targets_by_frame.get(int(row["frame_index"]), [])
                    if t.identity is not None
                ],
            )
            for row in seg_frames
        ]
        frames_with_boxes = [(row, tgts) for row, tgts in annotated_in_seg if tgts]
        present = [str(n).strip() for n in seg.get("present_identities", []) if str(n).strip()]
        if seg_frames and not frames_with_boxes and len(present) >= 2:
            # No target boxes: score whether each present person's name is shown as confirmed in the frame.
            # Without boxes a swap (A's face labelled B and B's face labelled A) still counts as correct.
            name_presence_segments += 1
            for row in seg_frames:
                if row.get("calibration_state") == "verified":
                    verified_frames += 1
                else:
                    unverified_frames += 1
                faces = row.get("faces") if isinstance(row.get("faces"), list) else []
                confirmed = [f.get("name") for f in faces if f.get("state") == "confirmed"]
                provisional = [f.get("name") for f in faces if f.get("state") == "provisional"]
                unexpected_names += sum(1 for name in confirmed if name not in present)
                # The same name confirmed on two faces means one of them carries another person's name.
                duplicated = len(confirmed) != len(set(confirmed))
                duplicate_name_frames += int(duplicated)
                for person in present:
                    b = per_person[person]
                    b["targets"] += 1
                    if person in confirmed:
                        b["matched"] += 1
                        b["confirmed_correct"] += 1
                    elif person in provisional:
                        b["matched"] += 1
                        b["provisional_correct"] += 1
                    elif duplicated:
                        b["matched"] += 1
                        b["wrong_name"] += 1
                    elif len(faces) < len(present):
                        b["missed"] += 1
                    else:
                        b["unknown"] += 1
            continue
        if expected_count > 1 and seg_frames and not frames_with_boxes:
            _emit_warning(
                warnings_list,
                f"Scenario '{scenario_name}' (two_enrolled) segment {seg_idx} "
                f"[{seg.get('start_s')}..{seg.get('end_s')}s]: expected_count={expected_count} > 1 "
                "has no per-frame target boxes; marking segment unverified and excluding from pass/fail.",
            )
            unverified_segments.append({
                "segment_index": seg_idx,
                "start_s": seg.get("start_s"),
                "end_s": seg.get("end_s"),
                "expected_count": expected_count,
                "frames": len(seg_frames),
                "status": "unverified",
                "reason": "expected_count > 1 without per-frame target boxes",
            })
            continue
        for row, targets in frames_with_boxes:
            cal_state = row.get("calibration_state")
            is_verified = cal_state == "verified"
            if is_verified:
                verified_frames += 1
            else:
                unverified_frames += 1
            faces = row.get("faces") if isinstance(row.get("faces"), list) else []
            matched_map, _ = match_predictions_to_targets(faces, targets, iou_threshold)
            for t_idx, target in enumerate(targets):
                person = str(target.identity)
                b = per_person[person]
                b["targets"] += 1
                face = matched_map.get(t_idx)
                if face is None:
                    b["missed"] += 1
                    continue
                b["matched"] += 1
                state = face.get("state")
                name = face.get("name")
                if state == "confirmed" and name == person:
                    b["confirmed_correct"] += 1
                elif state == "provisional" and name == person:
                    b["provisional_correct"] += 1
                elif state in ("confirmed", "provisional") and name != person:
                    b["wrong_name"] += 1
                else:
                    b["unknown"] += 1

    results_by_person: dict[str, dict[str, object]] = {}
    min_rate = float(scenario.get("min_person_correct_rate", 0.80))
    all_pass = bool(per_person)
    for person, b in sorted(per_person.items()):
        rate = _ratio(b["confirmed_correct"], b["targets"])
        if rate is None or rate < min_rate:
            all_pass = False
        results_by_person[person] = {
            **b,
            "confirmed_correct_rate": rate,
        }

    if not per_person or verified_frames == 0 or unverified_frames > 0:
        status = "unverified"
    else:
        status = "pass" if all_pass else "fail"
    parts = [
        f"{p}: {d['confirmed_correct']}/{d['targets']} confirmed"
        + (f" ({d['provisional_correct']} provisional)" if d["provisional_correct"] else "")
        for p, d in results_by_person.items()
    ]
    if unverified_segments:
        parts.append(f"{len(unverified_segments)} unverified segment(s) skipped")
    if name_presence_segments:
        parts.append(
            f"name shown per frame, no target boxes; unexpected confirmed names {unexpected_names}; "
            f"frames with a name on two faces {duplicate_name_frames}"
        )
        if unexpected_names or duplicate_name_frames:
            status = "fail" if status == "pass" else status
    return {
        "per_person": results_by_person,
        "scoring_method": "name presence per frame (no target boxes; a swapped pair is not detected)"
        if name_presence_segments else "IoU match to target boxes",
        "unexpected_confirmed_names": unexpected_names,
        "duplicate_name_frames": duplicate_name_frames,
        "verified_frames": verified_frames,
        "unverified_frames": unverified_frames,
        "unverified_segments": unverified_segments,
        "warnings": warnings_list,
        "actual_summary": "; ".join(parts) if parts else "0/0 (no annotated targets)",
        "status": status,
    }


def _score_unenrolled(
    scenario: dict, frames: list[dict], targets_by_frame: dict[int, list[TargetBox]], iou_threshold: float,
) -> dict[str, object]:
    targets_total = 0
    matched = 0
    missed = 0
    embedding_failed = 0
    correct_rejected = 0
    false_accept_confirmed = 0
    provisional_hits = 0
    verified_frames = 0
    unverified_frames = 0
    warnings_list: list[str] = []
    unverified_segments: list[dict[str, object]] = []
    scenario_name = str(scenario.get("name", "unenrolled"))

    for seg_idx, seg in enumerate(scenario.get("segments", [])):
        expected_n = int(seg.get("expected_count", 0))
        seg_frames = _frames_in_segment(frames, seg)
        annotated_in_seg = [
            (
                row,
                [
                    t for t in targets_by_frame.get(int(row["frame_index"]), [])
                    if t.role == "unenrolled" or t.identity is None
                ],
            )
            for row in seg_frames
        ]
        frames_with_boxes = [(row, tgts) for row, tgts in annotated_in_seg if tgts]
        if expected_n > 1 and seg_frames and not frames_with_boxes:
            _emit_warning(
                warnings_list,
                f"Scenario '{scenario_name}' (unenrolled) segment {seg_idx} "
                f"[{seg.get('start_s')}..{seg.get('end_s')}s]: expected_count={expected_n} > 1 "
                "has no per-frame target boxes; marking segment unverified and excluding from pass/fail.",
            )
            unverified_segments.append({
                "segment_index": seg_idx,
                "start_s": seg.get("start_s"),
                "end_s": seg.get("end_s"),
                "expected_count": expected_n,
                "frames": len(seg_frames),
                "status": "unverified",
                "reason": "expected_count > 1 without per-frame target boxes",
            })
            continue
        for row, targets in annotated_in_seg:
            cal_state = row.get("calibration_state")
            is_verified = cal_state == "verified"
            faces = row.get("faces") if isinstance(row.get("faces"), list) else []
            if targets:
                if is_verified:
                    verified_frames += 1
                else:
                    unverified_frames += 1
                matched_map, _ = match_predictions_to_targets(faces, targets, iou_threshold)
                for t_idx, _target in enumerate(targets):
                    targets_total += 1
                    face = matched_map.get(t_idx)
                    if face is None:
                        missed += 1
                        continue
                    matched += 1
                    counters = [0, 0, 0, 0]
                    _tally_unenrolled_face(face, is_verified=is_verified, counters=counters)
                    embedding_failed += counters[0]
                    correct_rejected += counters[1]
                    false_accept_confirmed += counters[2]
                    provisional_hits += counters[3]
            elif expected_n == 1:
                if is_verified:
                    verified_frames += 1
                else:
                    unverified_frames += 1
                targets_total += 1
                if not faces:
                    missed += 1
                    continue
                matched += 1
                counters = [0, 0, 0, 0]
                _tally_unenrolled_face(faces[0], is_verified=is_verified, counters=counters)
                embedding_failed += counters[0]
                correct_rejected += counters[1]
                false_accept_confirmed += counters[2]
                provisional_hits += counters[3]
                # Only unenrolled people are in the field, so a name on any extra box is also a false accept.
                for extra in faces[1:]:
                    if extra.get("embedding_valid") is True and extra.get("state") == "confirmed":
                        false_accept_confirmed += 1
                    elif extra.get("embedding_valid") is True and extra.get("state") == "provisional":
                        provisional_hits += 1

    rej_rate = _ratio(correct_rejected, targets_total)
    min_rate = float(scenario.get("min_rejection_rate", 0.90))
    if targets_total == 0 or verified_frames == 0 or unverified_frames > 0:
        status = "unverified"
    else:
        status = "pass" if (rej_rate is not None and rej_rate >= min_rate and false_accept_confirmed == 0) else "fail"
    summary = (
        f"{correct_rejected}/{targets_total} rejected"
        + (f" ({rej_rate * 100:.1f}%)" if rej_rate is not None else "")
        + f"; false_accept={false_accept_confirmed}; provisional={provisional_hits}; missed={missed}"
    )
    if unverified_segments:
        summary += f"; {len(unverified_segments)} unverified segment(s) skipped"
    return {
        "targets": targets_total,
        "matched": matched,
        "missed": missed,
        "embedding_failed": embedding_failed,
        "correct_rejected": correct_rejected,
        "false_accept_confirmed": false_accept_confirmed,
        "provisional_hits": provisional_hits,
        "correct_rejection_rate": rej_rate,
        "verified_frames": verified_frames,
        "unverified_frames": unverified_frames,
        "unverified_segments": unverified_segments,
        "warnings": warnings_list,
        "actual_summary": summary,
        "status": status,
    }


def _tally_unenrolled_face(face: dict, *, is_verified: bool, counters: list[int]) -> None:
    if face.get("embedding_valid") is not True:
        counters[0] += 1
        return
    state = face.get("state")
    if state == "confirmed":
        counters[2] += 1
    elif state == "provisional":
        counters[3] += 1
    elif state == "unknown" and is_verified:
        counters[1] += 1


IDENTITY_MANIFEST_NAME = "identity_manifest.toml"


def _identity_manifest_names(path: Path) -> tuple[list[str], list[str]]:
    """Enrolled names and unenrolled labels in the same order as identity_eval._collect_manifest_names.

    Kept as a copy so this script does not import the model stack; a test checks both orders agree.
    """
    with path.open("rb") as stream:
        manifest = tomllib.load(stream)
    enrolled: list[str] = []
    unenrolled: list[str] = []
    for section in ("s1", "s2", "s3"):
        sec = manifest.get(section, {})
        for item in sec.get("enrolled", []):
            name = str(item["name"]).strip()
            if name and name not in enrolled:
                enrolled.append(name)
        for item in sec.get("unenrolled", []):
            label = str(item.get("label", "")).strip()
            if label and label not in unenrolled:
                unenrolled.append(label)
    for clip in manifest.get("face_size", {}).get("clips", []):
        for key, bucket in (("name", enrolled), ("label", unenrolled)):
            value = str(clip.get(key) or "").strip()
            if value and value not in bucket:
                bucket.append(value)
    return enrolled, unenrolled


def load_pseudonym_file(path: Path) -> dict[str, str]:
    """name -> ID_k / UNK_k map written by the identity evaluation (pseudonyms.json)."""
    record = json.loads(path.read_text(encoding="utf-8"))
    mapping = record.get("name_to_pseudonym") if isinstance(record, dict) else None
    if not isinstance(mapping, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and re.fullmatch(r"(ID|UNK)_[1-9][0-9]*", v) for k, v in mapping.items()
    ):
        raise ValueError(f"{path.name} is not a pseudonym map (expected name_to_pseudonym with ID_k / UNK_k).")
    return mapping


def _ordered(mapping: dict[str, str], prefix: str) -> list[str]:
    names = [name for name, pid in mapping.items() if pid.startswith(prefix)]
    return sorted(names, key=lambda name: int(mapping[name].removeprefix(prefix)))


def build_scenario_pseudonyms(
    cfg: dict, config_path: Path, targets: Iterable[TargetBox] = (), known: dict[str, str] | None = None,
) -> dict[str, str]:
    """Map every identity name that can reach the outputs to ID_k / UNK_k.

    With ``known`` (the identity evaluation's pseudonyms.json), its names keep their ID_k / UNK_k,
    so a person has the same pseudonym in the identity and scenario results. Otherwise names from
    the identity manifest come first, so ID_k matches experiments/identity_eval.py. Any other name
    in the scenario manifest or target boxes is appended after them.
    """
    enrolled: list[str] = []
    unenrolled: list[str] = []
    manifest_ref = cfg.get("identity_manifest")
    manifest_path = (config_path.parent / str(manifest_ref)) if manifest_ref else config_path.parent / IDENTITY_MANIFEST_NAME
    if known:
        enrolled, unenrolled = _ordered(known, "ID_"), _ordered(known, "UNK_")
        if [known[n] for n in enrolled] != [f"ID_{i}" for i in range(1, len(enrolled) + 1)] or \
                [known[n] for n in unenrolled] != [f"UNK_{i}" for i in range(1, len(unenrolled) + 1)]:
            raise ValueError("The pseudonym map must number ID_k and UNK_k from 1 without gaps.")
    elif manifest_path.is_file():
        enrolled, unenrolled = _identity_manifest_names(manifest_path)
    for scenario in cfg.get("scenarios", []):
        for seg in scenario.get("segments", []):
            for name in seg.get("present_identities", []):
                name = str(name).strip()
                if name and name not in enrolled and name not in unenrolled:
                    enrolled.append(name)
    for target in targets:
        name = (target.identity or "").strip()
        if not name or name in enrolled or name in unenrolled:
            continue
        (unenrolled if target.role == "unenrolled" else enrolled).append(name)
    mapping = {name: f"ID_{i}" for i, name in enumerate(enrolled, 1)}
    mapping.update({label: f"UNK_{i}" for i, label in enumerate(unenrolled, 1)})
    return mapping


def _name_pattern(name: str) -> re.Pattern[str]:
    # Whole-word match, so a short name never rewrites part of an unrelated word.
    return re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")


def deidentify(obj: object, mapping: dict[str, str]) -> object:
    """Replace identity names in every string and dictionary key of a report."""
    patterns = [(_name_pattern(name), alias) for name, alias in sorted(mapping.items(), key=lambda kv: -len(kv[0]))]

    def text(value: str) -> str:
        if value in mapping:
            return mapping[value]
        for pattern, alias in patterns:
            value = pattern.sub(alias, value)
        return value

    def walk(value: object) -> object:
        if isinstance(value, str):
            return text(value)
        if isinstance(value, dict):
            return {text(k) if isinstance(k, str) else k: walk(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(v) for v in value]
        return value

    return walk(obj)


def assert_deidentified(report: object, names: Iterable[str]) -> None:
    serialized = json.dumps(report, ensure_ascii=False)
    for name in names:
        if name and _name_pattern(name).search(serialized):
            raise AssertionError(f"De-identified scenario output still contains the name {name!r}.")


def score_scenarios(
    config_path: Path, output_dir: Path | None = None, known: dict[str, str] | None = None,
) -> dict[str, object]:
    """Score every scenario. The returned report keeps real names for in-process use;
    files written to output_dir use ID_k / UNK_k pseudonyms (see public_report)."""
    report, _ = _score_scenarios(config_path)
    if output_dir is not None:
        _write_outputs(public_report(config_path, report, known), output_dir)
    return report


def public_report(
    config_path: Path, report: dict[str, object], known: dict[str, str] | None = None,
) -> dict[str, object]:
    """De-identified copy of a report, checked for leftover names."""
    with config_path.open("rb") as stream:
        cfg = tomllib.load(stream)
    targets: list[TargetBox] = []
    for scenario in cfg.get("scenarios", []):
        boxes_raw = scenario.get("boxes_csv")
        if boxes_raw:
            boxes_path = Path(boxes_raw)
            if not boxes_path.is_absolute():
                boxes_path = (config_path.parent / boxes_path).resolve()
            for frame_targets in _load_target_boxes(boxes_path).values():
                targets.extend(frame_targets)
    mapping = build_scenario_pseudonyms(cfg, config_path, targets, known)
    public = deidentify(report, mapping)
    assert_deidentified(public, mapping)
    source = "identity evaluation pseudonym map" if known else "identity_eval manifest order"
    public["identities"] = f"pseudonymised (ID_k enrolled, UNK_k unenrolled; same IDs as the {source})"
    return public


def _score_scenarios(config_path: Path) -> tuple[dict[str, object], dict]:
    with config_path.open("rb") as stream:
        cfg = tomllib.load(stream)
    base_dir = config_path.parent
    iou_threshold = float(cfg.get("iou_threshold", DEFAULT_IOU_THRESHOLD))
    results: list[dict[str, object]] = []

    for scenario in cfg.get("scenarios", []):
        name = str(scenario["name"])
        kind = str(scenario["type"])
        log_path = Path(scenario["log"])
        if not log_path.is_absolute():
            log_path = (base_dir / log_path).resolve()
        boxes_raw = scenario.get("boxes_csv")
        boxes_path = None
        if boxes_raw:
            boxes_path = Path(boxes_raw)
            if not boxes_path.is_absolute():
                boxes_path = (base_dir / boxes_path).resolve()

        frames = _load_jsonl_frames(log_path)
        if boxes_path is not None and boxes_path.is_file() and scenario.get("video_sha256"):
            note_path = boxes_path.parent / "annotation_note.json"
            if note_path.is_file():
                note = json.loads(note_path.read_text(encoding="utf-8"))
                reviewed = note.get("scenarios", {}).get(name)
                if reviewed and reviewed.get("video_sha256") != scenario["video_sha256"]:
                    print(f"WARNING: Target boxes for {name} refer to a previous recording.", file=sys.stderr)
                    boxes_path = None
        targets_by_frame = _load_target_boxes(boxes_path)
        if kind == "single_multi":
            detail = _score_single_multi(scenario, frames)
        elif kind == "enter_leave":
            detail = _score_enter_leave(scenario, frames, targets_by_frame, iou_threshold)
        elif kind == "conditions":
            detail = _score_conditions(scenario, frames, targets_by_frame, iou_threshold)
        elif kind == "two_enrolled":
            detail = _score_two_enrolled(scenario, frames, targets_by_frame, iou_threshold)
        elif kind == "unenrolled":
            detail = _score_unenrolled(scenario, frames, targets_by_frame, iou_threshold)
        else:
            raise ValueError(f"Unknown scenario type: {kind!r}")

        results.append({
            "name": name,
            "type": kind,
            "expected": str(scenario.get("expected_behavior", "")),
            "log": log_path.name,
            **detail,
        })

    report: dict[str, object] = {
        "config": config_path.name,
        "iou_threshold": iou_threshold,
        "scenarios": results,
    }
    return report, cfg


def _write_outputs(report: dict[str, object], output_dir: Path) -> None:
    results = report["scenarios"]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    md_lines = [
        "# System Scenario Acceptance Table",
        "",
        "| Scenario | Type | Expected | Actual | Result |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in results:
        status_text = {"pass": "Pass", "fail": "Fail", "unverified": "Unverified"}[str(row["status"])]
        md_lines.append(
            f"| {row['name']} | {row['type']} | {row['expected']} | {row['actual_summary']} | {status_text} |"
        )
    (output_dir / "acceptance_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", "type", "expected", "actual_summary", "status"])
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in ("name", "type", "expected", "actual_summary", "status")})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="scenario annotation TOML file")
    parser.add_argument("--output", type=Path, default=None, help="optional directory for metrics.json and tables")
    parser.add_argument("--pseudonyms", type=Path, default=None,
                        help="pseudonyms.json from the identity evaluation, so each person keeps the same ID_k")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    known = load_pseudonym_file(args.pseudonyms) if args.pseudonyms is not None else None
    report = score_scenarios(args.config, args.output, known)
    # Console output is often pasted into notes or the report, so it is pseudonymised as well.
    print(json.dumps(public_report(args.config, report, known), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
