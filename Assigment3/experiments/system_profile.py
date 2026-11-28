"""Summarize FPS, latency, stage timings, and resource metrics from live JSONL logs."""
from __future__ import annotations

import argparse
import csv
import json
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

STAGES = (
    "read",
    "detection",
    "alignment_embedding",
    "age_gender",
    "expression",
    "draw",
    "display_latency",
)
PIPELINE_STAGES = (
    "read",
    "detection",
    "alignment_embedding",
    "age_gender",
    "expression",
    "draw",
)


def _finite_number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(float(value)):
        return float(value)
    return None


def _median_p95(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p95": None}
    arr = np.asarray(values, dtype=np.float64)
    med, p95 = np.percentile(arr, [50, 95])
    return {"median": float(med), "p95": float(p95)}


def _median_peak(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "peak": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(arr)), "peak": float(np.max(arr))}


def _probe_video_source(path: Path | None) -> tuple[list[int] | None, float | None]:
    if path is None or not path.is_file():
        return None, None
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None, None
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = _finite_number(cap.get(cv2.CAP_PROP_FPS))
        resolution = [width, height] if width > 0 and height > 0 else None
        return resolution, fps if fps and fps > 0 else None
    finally:
        cap.release()


def _extract_devices(header: dict | None, processed: list[dict]) -> dict[str, str | None]:
    devices: dict[str, str | None] = {
        "detector": None,
        "encoder": None,
        "age_gender": None,
        "expression": None,
    }
    if header is not None:
        det = header.get("detector")
        if isinstance(det, dict) and isinstance(det.get("device"), str):
            devices["detector"] = det["device"]
        rec = header.get("recognition")
        if isinstance(rec, dict) and isinstance(rec.get("device"), str):
            devices["encoder"] = rec["device"]
        mods = header.get("attribute_modules")
        if isinstance(mods, dict):
            for key in ("age_gender", "expression"):
                mod = mods.get(key)
                if isinstance(mod, dict) and isinstance(mod.get("device"), str):
                    devices[key] = mod["device"]
    for row in processed:
        if devices["detector"] is None and isinstance(row.get("detector_device"), str):
            devices["detector"] = row["detector_device"]
        if devices["encoder"] is None and isinstance(row.get("encoder_device"), str):
            devices["encoder"] = row["encoder_device"]
        mods = row.get("attribute_modules")
        if isinstance(mods, dict):
            for key in ("age_gender", "expression"):
                if devices[key] is None:
                    mod = mods.get(key)
                    if isinstance(mod, dict) and isinstance(mod.get("device"), str):
                        devices[key] = mod["device"]
        if all(value is not None for value in devices.values()):
            break
    return devices


def profile_log(
    log_path: Path,
    *,
    warmup_frames: int = 30,
    source_fallback: Path | None = None,
) -> dict[str, object]:
    header: dict | None = None
    frames: list[dict] = []
    if log_path.is_file():
        with log_path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, dict):
                    continue
                if row.get("type") == "header":
                    header = row
                elif "frame_index" in row:
                    frames.append(row)

    processed = [row for row in frames if row.get("processed") is True]
    excluded = min(max(0, warmup_frames), len(processed))
    steady = processed[excluded:]

    # Source metadata: prefer log header, fall back to --source video file if needed.
    resolution: list[int] | None = None
    source_fps: float | None = None
    is_camera: bool | None = None
    frame_step: int | None = None
    if header is not None:
        raw_res = header.get("source_resolution")
        if (
            isinstance(raw_res, list)
            and len(raw_res) == 2
            and all(isinstance(v, int) and v > 0 for v in raw_res)
        ):
            resolution = [int(raw_res[0]), int(raw_res[1])]
        source_fps = _finite_number(header.get("source_fps"))
        if isinstance(header.get("is_camera"), bool):
            is_camera = header["is_camera"]
        if isinstance(header.get("frame_step"), int):
            frame_step = header["frame_step"]
    if (resolution is None or source_fps is None) and source_fallback is not None:
        fb_res, fb_fps = _probe_video_source(source_fallback)
        if resolution is None:
            resolution = fb_res
        if source_fps is None:
            source_fps = fb_fps

    # Window FPS from actually displayed steady frames.
    displayed_times: list[float] = []
    for row in steady:
        if row.get("displayed") is not True:
            continue
        ts = _finite_number(row.get("capture_monotonic_s"))
        timings = row.get("timings_ms") if isinstance(row.get("timings_ms"), dict) else {}
        disp_ms = _finite_number(timings.get("display_latency"))
        if ts is not None and disp_ms is not None:
            displayed_times.append(ts + disp_ms / 1000.0)
    window_fps: float | None = None
    if len(displayed_times) >= 2:
        span = displayed_times[-1] - displayed_times[0]
        if span > 0:
            window_fps = float((len(displayed_times) - 1) / span)

    # Headless throughput when run without a window (no displayed frames).
    headless_throughput_fps: float | None = None
    if not displayed_times and len(steady) >= 2:
        mono_times = [
            ts for row in steady
            if (ts := _finite_number(row.get("capture_monotonic_s"))) is not None
        ]
        if len(mono_times) >= 2:
            span = mono_times[-1] - mono_times[0]
            if span > 0:
                headless_throughput_fps = float((len(mono_times) - 1) / span)

    # Stage timings and end-to-end latency.
    stages_ms: dict[str, dict[str, float | None]] = {}
    for stage in STAGES:
        vals: list[float] = []
        for row in steady:
            timings = row.get("timings_ms")
            if isinstance(timings, dict):
                v = _finite_number(timings.get(stage))
                if v is not None:
                    vals.append(v)
        stages_ms[stage] = _median_p95(vals)

    pipeline_totals: list[float] = []
    for row in steady:
        timings = row.get("timings_ms")
        if not isinstance(timings, dict):
            continue
        parts = [v for s in PIPELINE_STAGES if (v := _finite_number(timings.get(s))) is not None]
        if parts:
            pipeline_totals.append(sum(parts))

    if stages_ms["display_latency"]["median"] is not None:
        end_to_end_latency_ms = {
            **stages_ms["display_latency"],
            "basis": "display_latency",
        }
    elif pipeline_totals:
        end_to_end_latency_ms = {
            **_median_p95(pipeline_totals),
            "basis": "pipeline_stages_sum",
        }
    else:
        end_to_end_latency_ms = {"median": None, "p95": None, "basis": None}

    # Resource readings (CPU%, memory MiB, GPU%, VRAM MiB).
    cpu_vals: list[float] = []
    mem_mib_vals: list[float] = []
    gpu_vals: list[float] = []
    vram_mib_vals: list[float] = []
    vram_total_mib: float | None = None
    for row in steady:
        res = row.get("resources")
        if not isinstance(res, dict):
            continue
        if (v := _finite_number(res.get("cpu_percent"))) is not None:
            cpu_vals.append(v)
        if (v := _finite_number(res.get("memory_bytes"))) is not None:
            mem_mib_vals.append(v / (1024.0 * 1024.0))
        if (v := _finite_number(res.get("gpu_percent"))) is not None:
            gpu_vals.append(v)
        if (v := _finite_number(res.get("gpu_used"))) is not None:
            vram_mib_vals.append(v / (1024.0 * 1024.0))
        if vram_total_mib is None and (v := _finite_number(res.get("gpu_total"))) is not None:
            vram_total_mib = v / (1024.0 * 1024.0)

    face_counts = [
        len(row["faces"]) for row in steady if isinstance(row.get("faces"), list)
    ]
    mean_faces = float(np.mean(face_counts)) if face_counts else None

    return {
        "log": log_path.name,
        "source_resolution": resolution,
        "source_fps": source_fps,
        "is_camera": is_camera,
        "frame_step": frame_step,
        "total_source_frames": len(frames),
        "processed_frames": len(processed),
        "warmup_frames_excluded": excluded,
        "steady_processed_frames": len(steady),
        "steady_displayed_frames": len(displayed_times),
        "mean_faces_per_frame": mean_faces,
        "window_fps": window_fps,
        "headless_throughput_fps": headless_throughput_fps,
        "end_to_end_latency_ms": end_to_end_latency_ms,
        "stages_ms": stages_ms,
        "resources": {
            "cpu_percent": _median_peak(cpu_vals),
            "memory_mib": _median_peak(mem_mib_vals),
            "gpu_percent": _median_peak(gpu_vals),
            "gpu_used_mib": _median_peak(vram_mib_vals),
            "gpu_total_mib": vram_total_mib,
        },
        "devices": _extract_devices(header, processed),
        "config_ids": {
            "detector": header.get("detector", {}).get("config_id") if isinstance(header, dict) and isinstance(header.get("detector"), dict) else None,
            "recognition": header.get("recognition", {}).get("config_id") if isinstance(header, dict) and isinstance(header.get("recognition"), dict) else None,
            "age_gender": header.get("attribute_modules", {}).get("age_gender", {}).get("config_id") if isinstance(header, dict) and isinstance(header.get("attribute_modules"), dict) and isinstance(header["attribute_modules"].get("age_gender"), dict) else None,
            "expression": header.get("attribute_modules", {}).get("expression", {}).get("config_id") if isinstance(header, dict) and isinstance(header.get("attribute_modules"), dict) and isinstance(header["attribute_modules"].get("expression"), dict) else None,
        },
    }


def _csv_row(run: dict[str, object]) -> dict[str, object]:
    res = run["source_resolution"]
    res_text = f"{res[0]}x{res[1]}" if isinstance(res, list) and len(res) == 2 else ""
    e2e = run["end_to_end_latency_ms"]
    stages = run["stages_ms"]
    resources = run["resources"]
    devices = run["devices"]
    row: dict[str, object] = {
        "log": run["log"],
        "resolution": res_text,
        "source_fps": run["source_fps"],
        "is_camera": run["is_camera"],
        "frame_step": run["frame_step"],
        "processed_frames": run["processed_frames"],
        "steady_processed_frames": run["steady_processed_frames"],
        "steady_displayed_frames": run["steady_displayed_frames"],
        "window_fps": run["window_fps"],
        "headless_throughput_fps": run["headless_throughput_fps"],
        "e2e_median_ms": e2e["median"],
        "e2e_p95_ms": e2e["p95"],
        "e2e_basis": e2e["basis"],
    }
    for stage in STAGES:
        row[f"{stage}_median_ms"] = stages[stage]["median"]
        row[f"{stage}_p95_ms"] = stages[stage]["p95"]
    row.update({
        "cpu_median_pct": resources["cpu_percent"]["median"],
        "cpu_peak_pct": resources["cpu_percent"]["peak"],
        "memory_median_mib": resources["memory_mib"]["median"],
        "memory_peak_mib": resources["memory_mib"]["peak"],
        "gpu_median_pct": resources["gpu_percent"]["median"],
        "gpu_peak_pct": resources["gpu_percent"]["peak"],
        "vram_median_mib": resources["gpu_used_mib"]["median"],
        "vram_peak_mib": resources["gpu_used_mib"]["peak"],
        "vram_total_mib": resources["gpu_total_mib"],
        "detector_device": devices["detector"],
        "encoder_device": devices["encoder"],
        "age_gender_device": devices["age_gender"],
        "expression_device": devices["expression"],
    })
    return row


def run_profile(
    logs: list[Path],
    output_dir: Path,
    *,
    warmup_frames: int = 30,
    source_fallback: Path | None = None,
) -> dict[str, object]:
    runs = [
        profile_log(path, warmup_frames=warmup_frames, source_fallback=source_fallback)
        for path in logs
    ]
    report: dict[str, object] = {
        "warmup_frames": warmup_frames,
        "runs": runs,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    rows = [_csv_row(run) for run in runs]
    fieldnames = list(rows[0]) if rows else ["log"]
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", type=Path, required=True, help="live JSONL log file(s)")
    parser.add_argument("--output", type=Path, required=True, help="output directory for metrics.json and summary.csv")
    parser.add_argument("--warmup-frames", type=int, default=30, help="initial processed frames to exclude")
    parser.add_argument(
        "--source", type=Path, default=None,
        help="optional fallback video file to read resolution/fps for logs without a header line",
    )
    args = parser.parse_args(argv)
    if args.warmup_frames < 0:
        parser.error("--warmup-frames must be non-negative.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_profile(
        args.logs, args.output, warmup_frames=args.warmup_frames, source_fallback=args.source,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
