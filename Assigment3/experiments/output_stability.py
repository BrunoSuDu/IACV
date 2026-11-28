"""Measure frame-to-frame output stability on a steady single-person replay log."""
from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np


def _finite_number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(float(value)):
        return float(value)
    return None


def _frame_time(row: dict) -> tuple[float | None, str | None]:
    media = _finite_number(row.get("source_time_s"))
    if media is not None:
        return media, "source_time_s"
    mono = _finite_number(row.get("capture_monotonic_s"))
    if mono is not None:
        return mono, "capture_monotonic_s"
    return None, None


def _classification_label(attr: object) -> str | None:
    if not isinstance(attr, dict):
        return None
    state = attr.get("state")
    if state == "accepted":
        label = attr.get("label")
        return label if isinstance(label, str) else None
    if state == "uncertain":
        return "uncertain"
    return None


def _identity_label(face: dict) -> str | None:
    state = face.get("state")
    if state not in ("confirmed", "provisional", "unknown"):
        return None
    display = face.get("display")
    return display if isinstance(display, str) else None


def _summarize_label_series(
    observations: list[tuple[float | None, str | None]],
) -> dict[str, object]:
    valid_frames = 0
    missing_frames = 0
    valid_pairs = 0
    flips = 0
    total_dt = 0.0
    segments = 0

    prev_t: float | None = None
    prev_label: str | None = None
    for t, label in observations:
        if label is None or t is None:
            if label is None:
                missing_frames += 1
            prev_t = None
            prev_label = None
            continue
        valid_frames += 1
        if prev_label is None or prev_t is None:
            segments += 1
        else:
            dt = t - prev_t
            if dt > 0:
                valid_pairs += 1
                total_dt += dt
                if label != prev_label:
                    flips += 1
            else:
                segments += 1
        prev_t = t
        prev_label = label

    flips_per_s = float(flips / total_dt) if valid_pairs > 0 and total_dt > 0 else None
    return {
        "valid_frames": valid_frames,
        "missing_frames": missing_frames,
        "segments": segments,
        "valid_pairs": valid_pairs,
        "flips": flips,
        "total_pair_time_s": float(total_dt) if valid_pairs > 0 else 0.0,
        "flips_per_second": flips_per_s,
    }


def compute_stability(
    log_path: Path,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
) -> dict[str, object]:
    frames: list[dict] = []
    if log_path.is_file():
        with log_path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, dict) or row.get("type") == "header":
                    continue
                if row.get("processed") is True:
                    frames.append(row)

    frames.sort(key=lambda row: int(row.get("frame_index", 0)))

    windowed: list[tuple[float | None, dict]] = []
    time_sources: set[str] = set()
    for row in frames:
        t, src = _frame_time(row)
        if start_s is not None or end_s is not None:
            if t is None:
                continue
            if start_s is not None and t < start_s:
                continue
            if end_s is not None and t > end_s:
                continue
        if src is not None:
            time_sources.add(src)
        windowed.append((t, row))

    missed_detection_frames = 0
    multiple_face_frames = 0
    single_face_frames = 0

    id_obs: list[tuple[float | None, str | None]] = []
    gender_obs: list[tuple[float | None, str | None]] = []
    expr_obs: list[tuple[float | None, str | None]] = []

    age_estimates: list[float] = []
    age_missing_estimates = 0
    age_interval_missing = 0
    age_interval_valid_frames = 0
    age_interval_pairs = 0
    age_interval_changes = 0
    prev_interval: tuple[int, int] | None = None

    for t, row in windowed:
        faces = row.get("faces")
        if not isinstance(faces, list) or len(faces) == 0:
            missed_detection_frames += 1
            # Break all active continuity segments without counting detection misses as module output misses.
            id_obs.append((None, "__BREAK__"))
            gender_obs.append((None, "__BREAK__"))
            expr_obs.append((None, "__BREAK__"))
            prev_interval = None
            continue
        if len(faces) > 1:
            multiple_face_frames += 1
            id_obs.append((None, "__BREAK__"))
            gender_obs.append((None, "__BREAK__"))
            expr_obs.append((None, "__BREAK__"))
            prev_interval = None
            continue

        single_face_frames += 1
        face = faces[0] if isinstance(faces[0], dict) else {}
        attrs = face.get("attributes") if isinstance(face.get("attributes"), dict) else {}

        id_obs.append((t, _identity_label(face)))
        gender_obs.append((t, _classification_label(attrs.get("gender_label"))))
        expr_obs.append((t, _classification_label(attrs.get("facial_expression"))))

        age_attr = attrs.get("apparent_age") if isinstance(attrs.get("apparent_age"), dict) else {}
        est = _finite_number(age_attr.get("estimate"))
        if est is not None and age_attr.get("state") in ("interval", "estimate"):
            age_estimates.append(est)
        else:
            age_missing_estimates += 1

        raw_interval = age_attr.get("interval")
        if (
            age_attr.get("state") == "interval"
            and isinstance(raw_interval, list)
            and len(raw_interval) == 2
            and all(isinstance(v, int) for v in raw_interval)
        ):
            curr_interval = (int(raw_interval[0]), int(raw_interval[1]))
            age_interval_valid_frames += 1
            if prev_interval is not None:
                age_interval_pairs += 1
                if curr_interval != prev_interval:
                    age_interval_changes += 1
            prev_interval = curr_interval
        else:
            age_interval_missing += 1
            prev_interval = None

    def _summarize_with_breaks(series: list[tuple[float | None, str | None]]) -> dict[str, object]:
        # Sentinel "__BREAK__" breaks continuity without incrementing missing_frames.
        cleaned: list[tuple[float | None, str | None]] = []
        break_count = 0
        for t_val, lbl in series:
            if lbl == "__BREAK__":
                break_count += 1
                cleaned.append((None, None))
            else:
                cleaned.append((t_val, lbl))
        stats = _summarize_label_series(cleaned)
        stats["missing_frames"] = max(0, int(stats["missing_frames"]) - break_count)
        return stats

    age_std = float(np.std(np.asarray(age_estimates, dtype=np.float64), ddof=0)) if age_estimates else None
    interval_change_rate = (
        float(age_interval_changes / age_interval_pairs) if age_interval_pairs > 0 else None
    )

    return {
        "log": log_path.name,
        "window_s": {"start": start_s, "end": end_s},
        "time_source": sorted(time_sources)[0] if len(time_sources) == 1 else sorted(time_sources),
        "processed_frames_in_window": len(windowed),
        "single_face_frames": single_face_frames,
        "missed_detection_frames": missed_detection_frames,
        "multiple_face_frames": multiple_face_frames,
        "identity": _summarize_with_breaks(id_obs),
        "gender_label": _summarize_with_breaks(gender_obs),
        "facial_expression": _summarize_with_breaks(expr_obs),
        "apparent_age": {
            "valid_estimate_frames": len(age_estimates),
            "missing_estimate_frames": age_missing_estimates,
            "mean": float(np.mean(age_estimates)) if age_estimates else None,
            "std_ddof0": age_std,
            "valid_interval_frames": age_interval_valid_frames,
            "missing_interval_frames": age_interval_missing,
            "valid_interval_pairs": age_interval_pairs,
            "interval_endpoint_changes": age_interval_changes,
            "interval_endpoint_change_rate": interval_change_rate,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="live JSONL replay log from a steady single-person clip")
    parser.add_argument("--start", type=float, default=None, help="window start time in seconds (inclusive)")
    parser.add_argument("--end", type=float, default=None, help="window end time in seconds (inclusive)")
    parser.add_argument("--output", type=Path, default=None, help="optional directory to write metrics.json")
    args = parser.parse_args(argv)
    if args.start is not None and args.end is not None and args.end < args.start:
        parser.error("--end must be greater than or equal to --start.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = compute_stability(args.log, start_s=args.start, end_s=args.end)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "metrics.json").open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
