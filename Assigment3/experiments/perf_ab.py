"""Same-session A/B performance benchmark across attribute, ORT arena, detector, and CPU variants."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
import psutil

from experiments.replay_consistency import compare, read_frames
from experiments.system_profile import PIPELINE_STAGES, STAGES, profile_log
from src.app_config import DEFAULT_CONFIG, PROJECT_DIR, load_settings
from src.gallery import Gallery
from src.recognition import EMBEDDING_SIZE
from src.video import imread

DEFAULT_IMAGE = PROJECT_DIR / "data" / "samples" / "t1.jpg"
DEFAULT_OUTPUT = PROJECT_DIR / "results" / "perf_ab"
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 30.0
VIDEO_FRAMES = 150
WARMUP_FRAMES = 30
MAX_IDLE_CPU_PCT = 15.0
MAX_IDLE_GPU_UTIL_PCT = 15.0
MAX_PROCESS_GPU_SM_PCT = 5
RUN_SCHEDULE = (
    "A", "B", "C", "D", "E", "F",
    "F", "E", "D", "C", "B", "A",
    "A", "B", "C", "D", "E", "F",
)


@dataclass(frozen=True)
class VariantSpec:
    code: str
    name: str
    description: str
    detector: str
    input_size: int
    device: str
    attribute_set: str  # "baseline" or "current"
    shared_crop: bool
    ort_arena: str  # "lean" or "default"


VARIANTS: dict[str, VariantSpec] = {
    "A": VariantSpec(
        "A", "genderage+ferplus (scrfd_10g@640, lean)",
        "Pre-trained baseline attributes (genderage + ferplus) on GPU with scrfd_10g@640",
        "scrfd_10g", 640, "auto", "baseline", True, "lean",
    ),
    "B": VariantSpec(
        "B", "B2+E1 unshared crop (scrfd_10g@640, lean)",
        "Current B2_regression + E1 on GPU without shared 224x224 crop (A3_SHARED_ATTR_CROP=0)",
        "scrfd_10g", 640, "auto", "current", False, "lean",
    ),
    "C": VariantSpec(
        "C", "B2+E1 shared crop (scrfd_10g@640, lean)",
        "Current B2_regression + E1 on GPU with shared 224x224 crop and lean ORT arena",
        "scrfd_10g", 640, "auto", "current", True, "lean",
    ),
    "D": VariantSpec(
        "D", "B2+E1 shared crop (scrfd_10g@640, default arena)",
        "Same as C with A3_ORT_ARENA=default (ORT default CPU/CUDA arena)",
        "scrfd_10g", 640, "auto", "current", True, "default",
    ),
    "E": VariantSpec(
        "E", "B2+E1 shared crop (scrfd_10g@480, lean)",
        "Same as C with GPU detector candidate scrfd_10g@480",
        "scrfd_10g", 480, "auto", "current", True, "lean",
    ),
    "F": VariantSpec(
        "F", "CPU fallback (scrfd_500m@640, B2+E1 shared, lean)",
        "CPU fallback: device=cpu, scrfd_500m@640, current B2_regression + E1 shared crop",
        "scrfd_500m", 640, "cpu", "current", True, "lean",
    ),
}


def _parse_pmon_output(text: str, self_pid: int) -> list[dict[str, object]]:
    """Parse `nvidia-smi pmon -c 1` lines into structured GPU process entries."""
    processes: list[dict[str, object]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        gpu_idx, pid_str, proc_type, sm_str, mem_str = parts[0], parts[1], parts[2], parts[3], parts[4]
        cmd = " ".join(parts[9:])
        if pid_str == "-":
            continue
        try:
            pid = int(pid_str)
        except ValueError:
            continue
        if pid == self_pid:
            continue
        sm = int(sm_str) if sm_str.isdigit() else None
        mem = int(mem_str) if mem_str.isdigit() else None
        processes.append({
            "gpu": int(gpu_idx) if gpu_idx.isdigit() else 0,
            "pid": pid,
            "type": proc_type,
            "sm_percent": sm,
            "mem_percent": mem,
            "command": cmd,
        })
    return processes


def _query_nvidia_smi(self_pid: int) -> dict[str, object]:
    """Query GPU metadata, utilization, and active compute processes via nvidia-smi."""
    gpu_proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=False, timeout=10,
    )
    if gpu_proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi GPU query failed: {gpu_proc.stderr.strip() or gpu_proc.stdout.strip()}")
    first_line = next((ln.strip() for ln in gpu_proc.stdout.splitlines() if ln.strip()), "")
    fields = [item.strip() for item in first_line.split(",")]
    if len(fields) < 5:
        raise RuntimeError(f"Unexpected nvidia-smi GPU query output: {first_line!r}")

    pmon_proc = subprocess.run(
        ["nvidia-smi", "pmon", "-c", "1"],
        capture_output=True, text=True, check=False, timeout=10,
    )
    if pmon_proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi pmon failed: {pmon_proc.stderr.strip() or pmon_proc.stdout.strip()}")

    processes = _parse_pmon_output(pmon_proc.stdout, self_pid)
    # On Windows WDDM, desktop UI processes appear as C+G with sm="-" or 0.
    # Pure CUDA compute apps appear as type=="C", and active GPU compute shows sm >= threshold.
    compute_procs = [
        p for p in processes
        if p["type"] == "C" or (isinstance(p["sm_percent"], int) and p["sm_percent"] >= MAX_PROCESS_GPU_SM_PCT)
    ]
    return {
        "gpu_name": fields[0],
        "driver_version": fields[1],
        "gpu_util_percent": float(fields[2]),
        "gpu_mem_used_mib": float(fields[3]),
        "gpu_mem_total_mib": float(fields[4]),
        "gpu_all_processes_count": len(processes),
        "gpu_compute_processes": compute_procs,
    }


def run_preflight_checks(
    *,
    cpu_sample_seconds: float = 5.0,
    max_cpu_pct: float = MAX_IDLE_CPU_PCT,
    max_gpu_util_pct: float = MAX_IDLE_GPU_UTIL_PCT,
) -> dict[str, object]:
    """Verify AC power, idle GPU compute, and idle CPU (<15% over 5s); raise on failure."""
    battery = psutil.sensors_battery()
    battery_info = (
        {
            "present": True,
            "percent": float(battery.percent),
            "power_plugged": bool(battery.power_plugged),
        }
        if battery is not None
        else {"present": False, "percent": None, "power_plugged": None}
    )

    gpu_info = _query_nvidia_smi(os.getpid())
    cpu_5s = float(psutil.cpu_percent(interval=cpu_sample_seconds))

    failures: list[str] = []
    if battery is not None and not battery.power_plugged:
        failures.append(f"Machine is running on battery ({battery.percent:.0f}%); AC power is required.")
    if gpu_info["gpu_compute_processes"]:
        procs = ", ".join(
            f"{p['command']}(pid={p['pid']},type={p['type']},sm={p['sm_percent']})"
            for p in gpu_info["gpu_compute_processes"]
        )
        failures.append(f"Other GPU compute process(es) detected: {procs}")
    if float(gpu_info["gpu_util_percent"]) >= max_gpu_util_pct:
        failures.append(
            f"Pre-run GPU utilization is {gpu_info['gpu_util_percent']:.1f}% (>= {max_gpu_util_pct:.1f}%)."
        )
    if cpu_5s > max_cpu_pct:
        failures.append(
            f"Pre-run {cpu_sample_seconds:g}s system CPU utilization is {cpu_5s:.1f}% (> {max_cpu_pct:.1f}%)."
        )

    env_record: dict[str, object] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "battery": battery_info,
        "pre_run_cpu_5s_percent": cpu_5s,
        "cpu_idle_threshold_percent": max_cpu_pct,
        **gpu_info,
        "preflight_passed": not failures,
        "preflight_failures": failures,
    }
    if failures:
        raise RuntimeError("Pre-flight check failed:\n  - " + "\n  - ".join(failures))
    return env_record


def letterbox_frame(image: np.ndarray, width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT) -> np.ndarray:
    """Resize preserving aspect ratio and center-pad with black borders to (width, height)."""
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x0 = (width - new_w) // 2
    y0 = (height - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def build_benchmark_video(
    image_path: Path,
    video_path: Path,
    *,
    width: int = VIDEO_WIDTH,
    height: int = VIDEO_HEIGHT,
    fps: float = VIDEO_FPS,
    frames: int = VIDEO_FRAMES,
) -> dict[str, object]:
    """Create a constant-frame letterboxed MP4 from a sample image."""
    image = imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read sample image: {image_path}")
    canvas = letterbox_frame(image, width, height)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter could not open {video_path}")
    try:
        for _ in range(frames):
            writer.write(canvas)
    finally:
        writer.release()
    return {
        "source_image": image_path.relative_to(PROJECT_DIR).as_posix()
        if image_path.is_relative_to(PROJECT_DIR)
        else str(image_path),
        "source_image_resolution": [int(image.shape[1]), int(image.shape[0])],
        "resolution": [width, height],
        "fps": fps,
        "frames": frames,
    }


def _load_baseline_calibration(results_dir: Path) -> dict[str, object]:
    utk_path = results_dir / "v2" / "utkface" / "metrics.json"
    aff_path = results_dir / "v2" / "affectnet_pad_selected" / "metrics.json"
    with utk_path.open(encoding="utf-8-sig") as f:
        utk = json.load(f)
    with aff_path.open(encoding="utf-8-sig") as f:
        aff = json.load(f)
    return {
        "age_gender_validation_id": str(utk["model"]["config_id"]),
        "q": float(utk["age"]["q"]),
        "tau_gender": float(utk["gender"]["tau"]),
        "expression_validation_id": str(aff["model"]["config_id"]),
        "tau_expression": float(aff["expression"]["tau"]),
    }


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"Unsupported TOML value: {value!r}")


def render_variant_config(
    base_config_path: Path,
    variant: VariantSpec,
    baseline_cal: dict[str, object],
) -> str:
    """Create a modified TOML copy of configs/app.toml for a given benchmark variant."""
    with base_config_path.open("rb") as stream:
        data = tomllib.load(stream)
    # Remove any local identity_calibration block if present; benchmark uses synthetic gallery.
    data.pop("identity_calibration", None)

    app_sec = dict(data.get("app", {}))
    app_sec["device"] = variant.device

    det_sec = dict(data.get("detection", {}))
    det_sec["model"] = variant.detector
    det_sec["input_size"] = variant.input_size

    rec_sec = dict(data.get("recognition", {}))
    rec_sec["enabled"] = True

    ag_sec = dict(data.get("age_gender", {}))
    ag_sec["enabled"] = True
    ex_sec = dict(data.get("expression", {}))
    ex_sec["enabled"] = True

    if variant.attribute_set == "baseline":
        ag_sec["profile"] = "genderage"
        ag_sec["model"] = "models/downloads/buffalo_s/genderage.onnx"
        ag_sec["validation_id"] = baseline_cal["age_gender_validation_id"]
        ag_sec["q"] = baseline_cal["q"]
        ag_sec["tau_gender"] = baseline_cal["tau_gender"]
        ag_sec.pop("age_group_medians", None)

        ex_sec["profile"] = "ferplus"
        ex_sec["model"] = "models/emotion-ferplus-8.onnx"
        ex_sec["validation_id"] = baseline_cal["expression_validation_id"]
        ex_sec["tau_expression"] = baseline_cal["tau_expression"]

    sections = [
        ("app", app_sec),
        ("detection", det_sec),
        ("recognition", rec_sec),
        ("age_gender", ag_sec),
        ("expression", ex_sec),
    ]
    lines: list[str] = []
    for section_name, section_map in sections:
        lines.append(f"[{section_name}]")
        for key, value in section_map.items():
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    text = "\n".join(lines)
    tomllib.loads(text)
    return text


def _median_and_range(values: list[float]) -> dict[str, object]:
    if not values:
        return {"median": None, "min": None, "max": None, "values": []}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in values],
    }


def aggregate_variant_runs(variant: VariantSpec, runs: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate repeated system_profile summaries for one benchmark variant."""
    fps_vals = [float(r["headless_throughput_fps"]) for r in runs if r.get("headless_throughput_fps") is not None]
    e2e_meds = [
        float(r["end_to_end_latency_ms"]["median"])
        for r in runs
        if r.get("end_to_end_latency_ms", {}).get("median") is not None
    ]
    e2e_p95s = [
        float(r["end_to_end_latency_ms"]["p95"])
        for r in runs
        if r.get("end_to_end_latency_ms", {}).get("p95") is not None
    ]
    face_vals = [float(r["mean_faces_per_frame"]) for r in runs if r.get("mean_faces_per_frame") is not None]

    stages_summary: dict[str, dict[str, object]] = {}
    for stage in STAGES:
        meds = [
            float(r["stages_ms"][stage]["median"])
            for r in runs
            if r.get("stages_ms", {}).get(stage, {}).get("median") is not None
        ]
        p95s = [
            float(r["stages_ms"][stage]["p95"])
            for r in runs
            if r.get("stages_ms", {}).get(stage, {}).get("p95") is not None
        ]
        stages_summary[stage] = {
            "median": float(np.median(meds)) if meds else None,
            "median_min": float(np.min(meds)) if meds else None,
            "median_max": float(np.max(meds)) if meds else None,
            "p95": float(np.median(p95s)) if p95s else None,
            "p95_min": float(np.min(p95s)) if p95s else None,
            "p95_max": float(np.max(p95s)) if p95s else None,
        }

    def _agg_res(key: str) -> dict[str, float | None]:
        meds = [
            float(r["resources"][key]["median"])
            for r in runs
            if r.get("resources", {}).get(key, {}).get("median") is not None
        ]
        peaks = [
            float(r["resources"][key]["peak"])
            for r in runs
            if r.get("resources", {}).get(key, {}).get("peak") is not None
        ]
        return {
            "median": float(np.median(meds)) if meds else None,
            "peak": float(np.max(peaks)) if peaks else None,
        }

    vram_totals = [
        float(r["resources"]["gpu_total_mib"])
        for r in runs
        if r.get("resources", {}).get("gpu_total_mib") is not None
    ]

    devices = runs[0].get("devices", {}) if runs else {}
    return {
        "variant": variant.code,
        "name": variant.name,
        "description": variant.description,
        "detector": f"{variant.detector}@{variant.input_size}",
        "requested_device": variant.device,
        "devices": devices,
        "attribute_set": variant.attribute_set,
        "shared_crop": variant.shared_crop,
        "ort_arena": variant.ort_arena,
        "repeats": len(runs),
        "mean_faces_per_frame": float(np.median(face_vals)) if face_vals else None,
        "headless_throughput_fps": _median_and_range(fps_vals),
        "end_to_end_latency_ms": {
            "median": float(np.median(e2e_meds)) if e2e_meds else None,
            "median_min": float(np.min(e2e_meds)) if e2e_meds else None,
            "median_max": float(np.max(e2e_meds)) if e2e_meds else None,
            "p95": float(np.median(e2e_p95s)) if e2e_p95s else None,
            "p95_min": float(np.min(e2e_p95s)) if e2e_p95s else None,
            "p95_max": float(np.max(e2e_p95s)) if e2e_p95s else None,
        },
        "stages_ms": stages_summary,
        "resources": {
            "cpu_percent": _agg_res("cpu_percent"),
            "memory_mib": _agg_res("memory_mib"),
            "gpu_percent": _agg_res("gpu_percent"),
            "gpu_used_mib": _agg_res("gpu_used_mib"),
            "gpu_total_mib": vram_totals[0] if vram_totals else None,
        },
    }


def _fmt(val: object, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}" if isinstance(val, (int, float)) and not isinstance(val, bool) else "—"


def _pct_delta(new_val: float | None, old_val: float | None) -> str:
    if new_val is None or old_val is None or old_val == 0:
        return "—"
    delta = (new_val - old_val) / old_val * 100.0
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.1f}%"


def build_summary_markdown(report: dict[str, object]) -> str:
    env = report["environment"]
    video = report["video"]
    variants = report["variants"]
    parity = report.get("b_vs_c_output_parity")

    lines = [
        "# Same-Session A/B Performance Comparison (`results/perf_ab`)",
        "",
        "## Test Conditions and Pre-Run Checks",
        "",
        f"- Time: `{env['timestamp']}`; Python `{env['python_version']}`; ONNX Runtime `{env['onnxruntime_version']}`.",
        f"- GPU: `{env['gpu_name']}` (driver `{env['driver_version']}`); GPU utilisation before the run `{_fmt(env['gpu_util_percent'], 1)}%`, other compute processes `{len(env['gpu_compute_processes'])}`.",
        f"- Power: plugged in=`{env['battery']['power_plugged']}` (battery `{_fmt(env['battery']['percent'], 0)}%`); system CPU load over the 5 s before the run `{_fmt(env['pre_run_cpu_5s_percent'], 1)}%` (threshold ≤ `{_fmt(env['cpu_idle_threshold_percent'], 0)}%`).",
        f"- Test input: `{video['source_image']}` (`{video['source_image_resolution'][0]}×{video['source_image_resolution'][1]}`) scaled with preserved aspect ratio and black padding to a `{video['resolution'][0]}×{video['resolution'][1]}`, {video['fps']:.0f} fps, {video['frames']}-frame MP4 (6 faces per frame); identity (synthetic gallery `PersonA`), apparent age and gender label, and facial expression enabled, `frame_step=1`, headless at full speed.",
        f"- Schedule and warm-up: each variant is repeated 3 times in separate subprocesses, alternating in the order `A B C D E F / F E D C B A / A B C D E F`; the first {report['warmup_frames']} frames of each run are dropped and the steady-state 120 frames are measured.",
        "",
        "> **Important**: this table reports **headless full-speed throughput on a 6-face still image**, which is not real-time window FPS; the application detector is still selected with the separately recorded two-person video of system Scene 4.",
        "",
        "## Variant Comparison (median of 3 repeats; stage times are median / p95 in ms)",
        "",
        "| Variant | Configuration | Device (det/emb/age/expr) | Mean faces | Throughput median [range] (frames/s) | Pipeline total (ms) | Detection (ms) | Alignment+embedding (ms) | Age & gender (ms) | Expression (ms) | Process CPU / memory | GPU / VRAM |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code in ("A", "B", "C", "D", "E", "F"):
        if code not in variants:
            continue
        v = variants[code]
        devs = v["devices"]
        dev_str = f"`{devs.get('detector')}/{devs.get('encoder')}/{devs.get('age_gender')}/{devs.get('expression')}`"
        fps = v["headless_throughput_fps"]
        fps_str = f"{_fmt(fps['median'])} [{_fmt(fps['min'])}–{_fmt(fps['max'])}]"
        e2e = v["end_to_end_latency_ms"]
        st = v["stages_ms"]
        res = v["resources"]
        cpu_mem = f"{_fmt(res['cpu_percent']['median'], 0)}% / {_fmt(res['memory_mib']['median'], 0)} MiB"
        gpu_vram = f"{_fmt(res['gpu_percent']['median'], 0)}% / {_fmt(res['gpu_used_mib']['median'], 0)} MiB"
        lines.append(
            f"| **{code}** | {v['name']} | {dev_str} | {_fmt(v['mean_faces_per_frame'], 1)} | {fps_str} | "
            f"{_fmt(e2e['median'])} / {_fmt(e2e['p95'])} | "
            f"{_fmt(st['detection']['median'])} / {_fmt(st['detection']['p95'])} | "
            f"{_fmt(st['alignment_embedding']['median'])} / {_fmt(st['alignment_embedding']['p95'])} | "
            f"{_fmt(st['age_gender']['median'])} / {_fmt(st['age_gender']['p95'])} | "
            f"{_fmt(st['expression']['median'])} / {_fmt(st['expression']['p95'])} | "
            f"{cpu_mem} | {gpu_vram} |"
        )

    lines.extend(["", "## Comparison Conclusions (based only on the measurements above)", ""])
    if "B" in variants and "C" in variants:
        b, c = variants["B"], variants["C"]
        b_fps, c_fps = b["headless_throughput_fps"]["median"], c["headless_throughput_fps"]["median"]
        b_attr = (b["stages_ms"]["age_gender"]["median"] or 0.0) + (b["stages_ms"]["expression"]["median"] or 0.0)
        c_attr = (c["stages_ms"]["age_gender"]["median"] or 0.0) + (c["stages_ms"]["expression"]["median"] or 0.0)
        parity_txt = ""
        if isinstance(parity, dict):
            compared = parity.get("frames_compared")
            parity_txt = f"; first-round B/C frame-by-frame replay output comparison: mismatched frames={parity.get('mismatched_frames')}/{compared}"
        lines.append(
            f"- **B vs C (shared 224×224 aligned crop)**: with the shared crop, throughput goes from {_fmt(b_fps)} frames/s to {_fmt(c_fps)} frames/s ({_pct_delta(c_fps, b_fps)}), "
            f"the median total of the two attribute stages (age & gender + expression; the shared crop is counted in the age & gender stage) goes from {_fmt(b_attr)} ms to {_fmt(c_attr)} ms ({_pct_delta(c_attr, b_attr)}), "
            f"and the expression stage goes from {_fmt(b['stages_ms']['expression']['median'])} ms to {_fmt(c['stages_ms']['expression']['median'])} ms{parity_txt}."
        )
    if "C" in variants and "D" in variants:
        c, d = variants["C"], variants["D"]
        c_fps, d_fps = c["headless_throughput_fps"]["median"], d["headless_throughput_fps"]["median"]
        c_mem, d_mem = c["resources"]["memory_mib"]["median"], d["resources"]["memory_mib"]["median"]
        c_vram, d_vram = c["resources"]["gpu_used_mib"]["median"], d["resources"]["gpu_used_mib"]["median"]
        lines.append(
            f"- **C vs D (ORT arena: `lean` vs `default`)**: with `default` instead of `lean`, throughput goes from {_fmt(c_fps)} frames/s to {_fmt(d_fps)} frames/s ({_pct_delta(d_fps, c_fps)}), "
            f"median process memory from {_fmt(c_mem, 0)} MiB to {_fmt(d_mem, 0)} MiB, and median VRAM from {_fmt(c_vram, 0)} MiB to {_fmt(d_vram, 0)} MiB."
        )
    if "A" in variants and "C" in variants:
        a, c = variants["A"], variants["C"]
        a_fps, c_fps = a["headless_throughput_fps"]["median"], c["headless_throughput_fps"]["median"]
        a_attr = (a["stages_ms"]["age_gender"]["median"] or 0.0) + (a["stages_ms"]["expression"]["median"] or 0.0)
        c_attr = (c["stages_ms"]["age_gender"]["median"] or 0.0) + (c["stages_ms"]["expression"]["median"] or 0.0)
        lines.append(
            f"- **A vs C (old baseline `genderage`+`ferplus` vs self-trained `B2_regression`+`E1`)**: both with `scrfd_10g@640` on GPU and the `lean` arena, "
            f"A reaches {_fmt(a_fps)} frames/s (two attribute stages, median total {_fmt(a_attr)} ms) and C reaches {_fmt(c_fps)} frames/s (two attribute stages, median total {_fmt(c_attr)} ms; throughput change {_pct_delta(c_fps, a_fps)})."
        )
    if "C" in variants and "E" in variants:
        c, e = variants["C"], variants["E"]
        c_fps, e_fps = c["headless_throughput_fps"]["median"], e["headless_throughput_fps"]["median"]
        lines.append(
            f"- **C vs E (GPU detector candidates `scrfd_10g@640` vs `scrfd_10g@480`)**: median detection time goes from {_fmt(c['stages_ms']['detection']['median'])} ms "
            f"to {_fmt(e['stages_ms']['detection']['median'])} ms, and headless throughput from {_fmt(c_fps)} frames/s to {_fmt(e_fps)} frames/s ({_pct_delta(e_fps, c_fps)}). "
            "Both reflect only headless throughput on a 6-face still image and do not replace the two-person video check of system Scene 4."
        )
    if "F" in variants:
        f_var = variants["F"]
        f_fps = f_var["headless_throughput_fps"]["median"]
        lines.append(
            f"- **F (CPU fallback `scrfd_500m@640` + `B2` + `E1` + `ArcFace`)**: median CPU-only headless throughput with 6 faces is {_fmt(f_fps)} frames/s"
            f" (median pipeline total {_fmt(f_var['end_to_end_latency_ms']['median'])} ms: detection {_fmt(f_var['stages_ms']['detection']['median'])} ms, "
            f"alignment+embedding {_fmt(f_var['stages_ms']['alignment_embedding']['median'])} ms, age & gender {_fmt(f_var['stages_ms']['age_gender']['median'])} ms, "
            f"expression {_fmt(f_var['stages_ms']['expression']['median'])} ms)."
        )

    lines.extend(["", "Sources: `results/perf_ab/metrics.json`, `results/perf_ab/summary.csv`", ""])
    return "\n".join(lines)


def _variant_csv_row(v: dict[str, object]) -> dict[str, object]:
    fps = v["headless_throughput_fps"]
    e2e = v["end_to_end_latency_ms"]
    st = v["stages_ms"]
    res = v["resources"]
    devs = v["devices"]
    row: dict[str, object] = {
        "variant": v["variant"],
        "name": v["name"],
        "detector": v["detector"],
        "requested_device": v["requested_device"],
        "detector_device": devs.get("detector"),
        "encoder_device": devs.get("encoder"),
        "age_gender_device": devs.get("age_gender"),
        "expression_device": devs.get("expression"),
        "shared_crop": v["shared_crop"],
        "ort_arena": v["ort_arena"],
        "repeats": v["repeats"],
        "mean_faces_per_frame": v["mean_faces_per_frame"],
        "throughput_median_fps": fps["median"],
        "throughput_min_fps": fps["min"],
        "throughput_max_fps": fps["max"],
        "e2e_median_ms": e2e["median"],
        "e2e_p95_ms": e2e["p95"],
    }
    for stage in PIPELINE_STAGES:
        row[f"{stage}_median_ms"] = st[stage]["median"]
        row[f"{stage}_p95_ms"] = st[stage]["p95"]
    row.update({
        "cpu_median_pct": res["cpu_percent"]["median"],
        "cpu_peak_pct": res["cpu_percent"]["peak"],
        "memory_median_mib": res["memory_mib"]["median"],
        "memory_peak_mib": res["memory_mib"]["peak"],
        "gpu_median_pct": res["gpu_percent"]["median"],
        "gpu_peak_pct": res["gpu_percent"]["peak"],
        "vram_median_mib": res["gpu_used_mib"]["median"],
        "vram_peak_mib": res["gpu_used_mib"]["peak"],
        "vram_total_mib": res["gpu_total_mib"],
    })
    return row


def run_benchmark(
    *,
    output_dir: Path = DEFAULT_OUTPUT,
    sample_image: Path = DEFAULT_IMAGE,
    base_config: Path = DEFAULT_CONFIG,
    schedule: tuple[str, ...] = RUN_SCHEDULE,
    frames: int = VIDEO_FRAMES,
    warmup_frames: int = WARMUP_FRAMES,
) -> dict[str, object]:
    t0 = perf_counter()
    env_info = run_preflight_checks()
    print(
        f"Pre-flight OK: AC={env_info['battery']['power_plugged']}, "
        f"CPU(5s)={env_info['pre_run_cpu_5s_percent']:.1f}%, "
        f"GPU={env_info['gpu_name']} (util={env_info['gpu_util_percent']:.0f}%, compute_procs=0)"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_cal = _load_baseline_calibration(PROJECT_DIR / "results")
    base_settings = load_settings(base_config)
    encoder_id, _ = base_settings.identities()

    with tempfile.TemporaryDirectory(prefix="a3_perf_ab_") as temp_root:
        tmp = Path(temp_root)
        video_path = tmp / "sample_1280x720_30fps.mp4"
        video_info = build_benchmark_video(sample_image, video_path, frames=frames)

        # Synthetic single-identity gallery so ArcFace embedding & matching actually run.
        gallery_dir = tmp / "gallery"
        gallery = Gallery(gallery_dir)
        synthetic_vec = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
        synthetic_vec[0] = 1.0
        gallery.enroll("PersonA", [synthetic_vec], encoder_id)

        config_paths: dict[str, Path] = {}
        for code in sorted(set(schedule)):
            spec = VARIANTS[code]
            cfg_path = tmp / f"app_{code}.toml"
            cfg_path.write_text(render_variant_config(base_config, spec, baseline_cal), encoding="utf-8")
            config_paths[code] = cfg_path

        repeat_counts: dict[str, int] = {code: 0 for code in VARIANTS}
        all_runs: list[dict[str, object]] = []
        by_variant: dict[str, list[dict[str, object]]] = {code: [] for code in VARIANTS}
        first_log_by_variant: dict[str, Path] = {}

        for run_idx, code in enumerate(schedule, start=1):
            spec = VARIANTS[code]
            repeat_counts[code] += 1
            rep = repeat_counts[code]
            log_path = output_dir / f"run_{run_idx:02d}_{code}_r{rep}.jsonl"
            if log_path.exists():
                log_path.unlink()

            sub_env = os.environ.copy()
            sub_env["A3_SHARED_ATTR_CROP"] = "1" if spec.shared_crop else "0"
            sub_env["A3_ORT_ARENA"] = spec.ort_arena

            cmd = [
                sys.executable, "-B", str(PROJECT_DIR / "app.py"),
                "live",
                "--source", str(video_path),
                "--no-gui",
                "--log", str(log_path),
                "--gallery", str(gallery_dir),
                "--config", str(config_paths[code]),
                "--frame-step", "1",
                "--identity", "--age-gender", "--expression",
            ]
            run_started = perf_counter()
            proc = subprocess.run(
                cmd, cwd=str(PROJECT_DIR), env=sub_env,
                capture_output=True, text=True, check=False,
            )
            elapsed_s = perf_counter() - run_started
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Run {run_idx:02d} ({code} r{rep}) failed (exit {proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            summary = profile_log(log_path, warmup_frames=warmup_frames, source_fallback=video_path)
            summary_entry: dict[str, object] = {
                "run_index": run_idx,
                "variant": code,
                "repeat": rep,
                "wall_elapsed_s": elapsed_s,
                "env": {
                    "A3_SHARED_ATTR_CROP": sub_env["A3_SHARED_ATTR_CROP"],
                    "A3_ORT_ARENA": sub_env["A3_ORT_ARENA"],
                },
                **summary,
            }
            all_runs.append(summary_entry)
            by_variant[code].append(summary_entry)
            first_log_by_variant.setdefault(code, log_path)
            print(
                f"[{run_idx:02d}/{len(schedule)}] {code} r{rep}: "
                f"fps={_fmt(summary['headless_throughput_fps'])}, "
                f"e2e={_fmt(summary['end_to_end_latency_ms']['median'])} ms, "
                f"faces={_fmt(summary['mean_faces_per_frame'], 1)}, "
                f"wall={elapsed_s:.1f}s"
            )

    b_vs_c_parity: dict[str, object] | None = None
    if "B" in first_log_by_variant and "C" in first_log_by_variant:
        b_vs_c_parity = compare(
            read_frames(first_log_by_variant["B"]),
            read_frames(first_log_by_variant["C"]),
        )

    variants_summary = {
        code: aggregate_variant_runs(VARIANTS[code], by_variant[code])
        for code in ("A", "B", "C", "D", "E", "F")
        if by_variant[code]
    }
    report: dict[str, object] = {
        "experiment": "perf_ab",
        "environment": env_info,
        "video": video_info,
        "warmup_frames": warmup_frames,
        "run_order": list(schedule),
        "b_vs_c_output_parity": b_vs_c_parity,
        "variants": variants_summary,
        "runs": all_runs,
        "total_elapsed_s": perf_counter() - t0,
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

    csv_rows = [_variant_csv_row(variants_summary[c]) for c in ("A", "B", "C", "D", "E", "F") if c in variants_summary]
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    md = build_summary_markdown(report)
    (output_dir / "summary.md").write_text(md, encoding="utf-8", newline="\n")
    print(f"Benchmark completed in {report['total_elapsed_s']:.1f}s -> {output_dir}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output directory")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="sample still image")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="base app.toml path")
    parser.add_argument("--frames", type=int, default=VIDEO_FRAMES, help="number of frames in synthetic video")
    parser.add_argument("--warmup-frames", type=int, default=WARMUP_FRAMES, help="warmup frames to discard")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_benchmark(
            output_dir=args.output,
            sample_image=args.image,
            base_config=args.config,
            frames=args.frames,
            warmup_frames=args.warmup_frames,
        )
    except RuntimeError as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
