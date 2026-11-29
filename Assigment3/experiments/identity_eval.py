"""Formal identity recognition evaluation pipeline (Design Section 7 & A1 ablation).

Subcommands:
  build-gallery   Enroll 5 qualifying S1 frames per person and cache S1 embeddings under data/identity/.
  fit-threshold   Fit tau=(b+c)/2 on S2 and freeze configs/frozen/s3_identity.toml.
  apply-threshold Write the frozen S2 tau into the app config so live runs show validated names.
  evaluate        Evaluate S3 at fixed S2 tau (Rank-1, FAR, FRR, condition breakdown, FAR/FRR curve).
  enroll-count    Evaluate k=1/3/5 S1 subset sensitivity (up to 20 subsets, seed 42) and k=5 diversity.
  face-size       Downscale reserved S3 frames to target face widths (112/64/32/24 px) and re-evaluate.
  align-ablation  A1 ablation: 5-point similarity alignment vs unaligned square box crop (112x112).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import sys
import tomllib
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app import (
    ENROLLMENT_FRAMES,
    SAMPLE_INTERVAL,
    at_sampling_interval,
    calibration_frames,
    enrollment_face_issue,
    face_is_large_enough,
    open_models,
    require_compatible_gallery,
    source_time,
)
from src.app_config import DEFAULT_CONFIG, PROJECT_DIR, Settings, load_settings, save_calibration
from src.attributes.models import square_box_crop
from src.detection import detector_model_path
from src.gallery import Gallery, GallerySnapshot, enrollment_template
from src.recognition import (
    EMBEDDING_SIZE,
    INPUT_SIZE,
    Probe,
    ThresholdFit,
    align_faces,
    choose_threshold,
    identify,
    unit_vector,
)
from src.video import FrameSource

DEFAULT_TARGET_WIDTHS = (112, 64, 32, 24)
DEFAULT_K_VALUES = (1, 3, 5)
DEFAULT_MAX_SUBSETS = 20
DIVERSITY_POSES = ("frontal", "yaw", "expression")


# ---------------------------------------------------------------------------
# Pure core evaluation, sampling, and privacy functions
# ---------------------------------------------------------------------------

def ratio_entry(k: int, n: int) -> dict[str, object]:
    """Return both exact k/n counts and numeric rate (None if n == 0)."""
    return {
        "k": int(k),
        "n": int(n),
        "fraction": f"{int(k)}/{int(n)}",
        "rate": float(k / n) if n > 0 else None,
    }


def build_pseudonym_map(
    enrolled_names: Collection[str],
    unenrolled_labels: Collection[str] = (),
) -> dict[str, str]:
    """Assign deterministic pseudonyms (ID_1.. for enrolled, UNK_1.. for unenrolled)."""
    mapping: dict[str, str] = {}
    enr_idx = 0
    for name in enrolled_names:
        clean = name.strip()
        if clean and clean not in mapping:
            enr_idx += 1
            mapping[clean] = f"ID_{enr_idx}"
    unk_idx = 0
    for label in unenrolled_labels:
        clean = label.strip()
        if clean and clean not in mapping:
            unk_idx += 1
            mapping[clean] = f"UNK_{unk_idx}"
    return mapping


def pseudonymize(name: str | None, mapping: dict[str, str]) -> str | None:
    if name is None:
        return None
    if name not in mapping:
        raise KeyError(f"Unmapped identity name cannot be written to de-identified output: {name!r}")
    return mapping[name]


def assert_no_raw_names(payload: object, raw_names: Collection[str]) -> None:
    """Guard against leaking any manifest identity name into de-identified JSON outputs."""
    needles = [n.strip() for n in raw_names if isinstance(n, str) and n.strip()]
    if not needles:
        return
    serialized = json.dumps(payload, ensure_ascii=False)
    for name in needles:
        if name in serialized:
            raise AssertionError(f"De-identified output unexpectedly contains raw name {name!r}.")


def evaluate_probes(
    probes: list[Probe],
    tau: float,
    *,
    failure_counts: dict[str, int] | None = None,
) -> dict[str, object]:
    """Compute closed-set Rank-1 and open-set operating-point counts/rates at fixed tau."""
    enrolled = [p for p in probes if p.expected is not None]
    unenrolled = [p for p in probes if p.expected is None]

    rank1_correct = 0
    correct_identified = 0
    false_reject = 0
    wrong_identity = 0
    for p in enrolled:
        if p.expected == p.candidate:
            rank1_correct += 1
        res = identify(p.candidate, p.score, tau, validated=True)
        if res.name is None:
            false_reject += 1
        elif res.name == p.expected:
            correct_identified += 1
        else:
            wrong_identity += 1

    false_accept = 0
    correct_reject = 0
    for p in unenrolled:
        res = identify(p.candidate, p.score, tau, validated=True)
        if res.name is not None:
            false_accept += 1
        else:
            correct_reject += 1

    n_enr = len(enrolled)
    n_unk = len(unenrolled)
    result: dict[str, object] = {
        "valid_probes": len(probes),
        "valid_enrolled_probes": n_enr,
        "valid_unenrolled_probes": n_unk,
        "closed_set_rank1": ratio_entry(rank1_correct, n_enr),
        "correct_identified": ratio_entry(correct_identified, n_enr),
        "false_reject": ratio_entry(false_reject, n_enr),
        "wrong_identity": ratio_entry(wrong_identity, n_enr),
        "false_accept": ratio_entry(false_accept, n_unk),
        "correct_reject": ratio_entry(correct_reject, n_unk),
        "far": ratio_entry(false_accept, n_unk),
        "frr": ratio_entry(false_reject, n_enr),
    }
    if failure_counts is not None:
        no_face = int(failure_counts.get("no_face", 0))
        multiple_faces = int(failure_counts.get("multiple_faces", 0))
        embedding_failed = int(failure_counts.get("embedding_failed", 0))
        sampled = len(probes) + no_face + multiple_faces + embedding_failed
        result["sampled_frames"] = sampled
        result["valid_probe_coverage"] = ratio_entry(len(probes), sampled)
        result["failures"] = {
            "detection_failed": no_face,
            "multiple_faces": multiple_faces,
            "embedding_failed": embedding_failed,
        }
    return result


@dataclass(frozen=True)
class TaggedSample:
    condition: str
    status: str  # "valid", "no_face", "multiple_faces", "embedding_failed"
    probe: Probe | None = None


def evaluate_by_condition(
    samples: list[TaggedSample],
    tau: float,
) -> dict[str, dict[str, object]]:
    """Group tagged probe records by condition and compute metrics + failure counts per group."""
    groups: dict[str, list[TaggedSample]] = {}
    for item in samples:
        groups.setdefault(item.condition, []).append(item)
    out: dict[str, dict[str, object]] = {}
    for cond in sorted(groups):
        items = groups[cond]
        probes = [it.probe for it in items if it.status == "valid" and it.probe is not None]
        failures = {
            "no_face": sum(1 for it in items if it.status == "no_face"),
            "multiple_faces": sum(1 for it in items if it.status == "multiple_faces"),
            "embedding_failed": sum(1 for it in items if it.status == "embedding_failed"),
        }
        out[cond] = evaluate_probes(probes, tau, failure_counts=failures)
    return out


def compute_far_frr_curve(
    probes: list[Probe],
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float | None]]:
    """Compute FAR and FRR across threshold grid for sensitivity visualization."""
    if thresholds is None:
        grid = np.linspace(0.0, 1.0, 201)
        extras = np.asarray([p.score for p in probes], dtype=np.float64)
        all_t = np.unique(np.clip(np.concatenate([grid, extras]), -1.0, 1.0))
    else:
        all_t = np.asarray(thresholds, dtype=np.float64)

    enrolled_scores = np.asarray([p.score for p in probes if p.expected is not None], dtype=np.float64)
    unenrolled_scores = np.asarray([p.score for p in probes if p.expected is None], dtype=np.float64)
    n_enr = len(enrolled_scores)
    n_unk = len(unenrolled_scores)
    points: list[dict[str, float | None]] = []
    for t in all_t:
        tf = float(t)
        frr = float(np.sum(enrolled_scores < tf) / n_enr) if n_enr > 0 else None
        far = float(np.sum(unenrolled_scores >= tf) / n_unk) if n_unk > 0 else None
        points.append({"tau": tf, "far": far, "frr": frr})
    return points


def build_mean_snapshot(
    embeddings_by_name: dict[str, list[np.ndarray]],
    encoder_id: str = "in_memory",
) -> GallerySnapshot:
    """Build an in-memory GallerySnapshot using the exact same normalized mean rule as Gallery.enroll."""
    names = tuple(sorted(embeddings_by_name))
    vectors: list[np.ndarray] = []
    for name in names:
        embs = embeddings_by_name[name]
        if not embs:
            raise ValueError(f"No embeddings supplied for {name!r}.")
        template = unit_vector(np.mean(embs, axis=0))
        if template is None:
            raise ValueError(f"Zero/non-finite mean template for {name!r}.")
        vectors.append(template.astype(np.float32, copy=False))
    matrix = np.stack(vectors) if vectors else np.empty((0, EMBEDDING_SIZE), dtype=np.float32)
    return GallerySnapshot(names, matrix, "in_memory", encoder_id)


def sample_distinct_subsets(
    available_counts: dict[str, int],
    k: int,
    *,
    max_subsets: int = DEFAULT_MAX_SUBSETS,
    seed: int = 42,
) -> list[dict[str, tuple[int, ...]]]:
    """Deterministically draw up to max_subsets distinct per-person k-frame index subsets."""
    if k <= 0 or not available_counts:
        return []
    people = sorted(available_counts)
    if any(available_counts[p] < k for p in people):
        return []

    total_possible = 1
    for p in people:
        total_possible *= math.comb(available_counts[p], k)
        if total_possible > max_subsets * 25:
            break

    rng = random.Random(seed)
    if total_possible <= max_subsets * 25:
        per_person_combos = [list(itertools.combinations(range(available_counts[p]), k)) for p in people]
        all_joint = list(itertools.product(*per_person_combos))
        if len(all_joint) <= max_subsets:
            chosen = all_joint
        else:
            chosen = rng.sample(all_joint, max_subsets)
        return [{p: combo for p, combo in zip(people, item, strict=True)} for item in chosen]

    seen: set[tuple[tuple[int, ...], ...]] = set()
    selected: list[dict[str, tuple[int, ...]]] = []
    while len(selected) < max_subsets:
        draw = tuple(tuple(sorted(rng.sample(range(available_counts[p]), k))) for p in people)
        if draw not in seen:
            seen.add(draw)
            selected.append({p: combo for p, combo in zip(people, draw, strict=True)})
    return selected


def select_diversity_indices(
    poses: list[str],
    k: int = ENROLLMENT_FRAMES,
) -> tuple[list[int] | None, list[int] | None]:
    """Select k frontal-only indices and k mixed (frontal+yaw+expression) indices if available."""
    by_pose: dict[str, list[int]] = {pose: [] for pose in DIVERSITY_POSES}
    for idx, pose in enumerate(poses):
        p = pose.strip().lower()
        if p in by_pose:
            by_pose[p].append(idx)

    frontal_only = by_pose["frontal"][:k] if len(by_pose["frontal"]) >= k else None

    mixed: list[int] | None = None
    if all(by_pose[p] for p in DIVERSITY_POSES):
        chosen: list[int] = []
        cursors = {p: 0 for p in DIVERSITY_POSES}
        while len(chosen) < k:
            progressed = False
            for p in DIVERSITY_POSES:
                if len(chosen) >= k:
                    break
                if cursors[p] < len(by_pose[p]):
                    chosen.append(by_pose[p][cursors[p]])
                    cursors[p] += 1
                    progressed = True
            if not progressed:
                break
        if len(chosen) == k:
            mixed = chosen
    return frontal_only, mixed


def resize_frame_to_target_face_width(
    image: np.ndarray,
    original_face_width_px: float,
    target_width_px: float,
) -> tuple[np.ndarray, float]:
    """Proportionally resize a full frame so the target face width approximates target_width_px."""
    if original_face_width_px <= 0 or target_width_px <= 0:
        raise ValueError("original_face_width_px and target_width_px must be positive.")
    scale = float(target_width_px) / float(original_face_width_px)
    h, w = image.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, new_h), interpolation=interp), scale


def _summarize_scalar(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# Manifest, TOML, file I/O, and plotting helpers
# ---------------------------------------------------------------------------

def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p.resolve()
    cand_proj = (PROJECT_DIR / p).resolve()
    if cand_proj.exists():
        return cand_proj
    cand_base = (base_dir / p).resolve()
    if cand_base.exists():
        return cand_base
    return cand_proj


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_manifest(path: Path) -> tuple[dict, str, Path]:
    resolved = path.resolve()
    with resolved.open("rb") as stream:
        data = tomllib.load(stream)
    return data, _file_sha256(resolved), resolved.parent


def _collect_manifest_names(manifest: dict) -> tuple[list[str], list[str]]:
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
        if clip.get("name"):
            name = str(clip["name"]).strip()
            if name and name not in enrolled:
                enrolled.append(name)
        if clip.get("label"):
            label = str(clip["label"]).strip()
            if label and label not in unenrolled:
                unenrolled.append(label)
    return enrolled, unenrolled


def _save_pseudonyms(biometric_dir: Path, mapping: dict[str, str]) -> Path:
    biometric_dir.mkdir(parents=True, exist_ok=True)
    path = biometric_dir / "pseudonyms.json"
    record = {
        "name_to_pseudonym": mapping,
        "pseudonym_to_name": {v: k for k, v in mapping.items()},
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _write_deidentified_json(path: Path, payload: dict[str, object], raw_names: Collection[str]) -> None:
    assert_no_raw_names(payload, raw_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _match_segment_tag(time_s: float | None, segments: list[dict], key: str, default: str = "unspecified") -> str:
    if not segments or time_s is None:
        return default
    for seg in segments:
        start_s = seg.get("start_s")
        end_s = seg.get("end_s")
        if start_s is not None and time_s < float(start_s):
            continue
        if end_s is not None and time_s > float(end_s):
            continue
        return str(seg.get(key, default))
    return default


def _iter_sampled_frames(
    source: FrameSource,
    interval: float = SAMPLE_INTERVAL,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
):
    if interval == SAMPLE_INTERVAL and start_s is None and end_s is None:
        yield from calibration_frames(source)
        return
    last = float("-inf")
    for frame in source:
        ts = source_time(source, frame)
        if start_s is not None and ts < start_s:
            continue
        if end_s is not None and ts > end_s:
            break
        if at_sampling_interval(ts, last, interval):
            yield frame
            last = ts


def _toml_literal(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    raise TypeError(f"Unsupported TOML literal: {value!r}")


FROZEN_HEADER_S2 = (
    "# Frozen identity threshold and gallery configuration fitted exclusively on S2.",
    "# Used unchanged for S3 formal evaluation, enroll-count, face-size, and A1 ablation.",
)


def _write_frozen_toml(path: Path, data: dict[str, object], header: tuple[str, ...] = FROZEN_HEADER_S2) -> None:
    lines = [*header, ""]
    for key, val in data.items():
        lines.append(f"{key} = {_toml_literal(val)}")
    text = "\n".join(lines) + "\n"
    tomllib.loads(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _load_settings_for_eval(
    manifest: dict,
    manifest_dir: Path,
    config_arg: Path | None,
    gallery_arg: Path | None,
    device_arg: str | None,
) -> Settings:
    cfg_path = config_arg if config_arg is not None else _resolve_path(
        manifest.get("app_config", DEFAULT_CONFIG), manifest_dir,
    )
    gal_path = gallery_arg if gallery_arg is not None else _resolve_path(
        manifest.get("gallery_dir", "gallery"), manifest_dir,
    )
    return load_settings(cfg_path, device=device_arg, gallery=gal_path)


def _paths_from_manifest(
    manifest: dict,
    manifest_dir: Path,
    output_arg: Path | None = None,
    biometric_arg: Path | None = None,
    frozen_arg: Path | None = None,
) -> tuple[Path, Path, Path]:
    run_name = str(manifest.get("run_name", "default_run"))
    out_dir = output_arg if output_arg is not None else _resolve_path(
        manifest.get("output_dir", "results/identity"), manifest_dir,
    )
    bio_dir = biometric_arg if biometric_arg is not None else _resolve_path(
        manifest.get("biometric_dir", f"data/identity/{run_name}"), manifest_dir,
    )
    frozen_path = frozen_arg if frozen_arg is not None else _resolve_path(
        manifest.get("frozen_config", "configs/frozen/s3_identity.toml"), manifest_dir,
    )
    return out_dir, bio_dir, frozen_path


def _plot_far_frr_curve(
    points: list[dict[str, float | None]],
    operating_tau: float,
    output_path: Path,
    *,
    title: str = "S3 threshold sensitivity (FAR / FRR vs tau)",
    tau_label: str = "S2 operating tau",
) -> None:
    taus = [p["tau"] for p in points]
    fars = [p["far"] for p in points]
    frrs = [p["frr"] for p in points]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    if any(v is not None for v in fars):
        ax.plot(taus, [v if v is not None else np.nan for v in fars], label="FAR (unenrolled)", color="#d62728", linewidth=2.0)
    if any(v is not None for v in frrs):
        ax.plot(taus, [v if v is not None else np.nan for v in frrs], label="FRR (enrolled)", color="#1f77b4", linewidth=2.0)
    ax.axvline(operating_tau, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"{tau_label} = {operating_tau:.3f}")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Cosine similarity threshold (tau)", fontsize=10)
    ax.set_ylabel("Error rate", fontsize=10)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True, facecolor="white")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=200, facecolor="white")
    plt.close(fig)


def _plot_enroll_count(k_results: dict[str, dict[str, object]], output_path: Path) -> None:
    ks = sorted(int(k) for k in k_results)
    if not ks:
        return
    xs = np.arange(len(ks))
    id_means = [k_results[str(k)]["correct_identification_rate"]["mean"] or 0.0 for k in ks]
    id_stds = [k_results[str(k)]["correct_identification_rate"]["std"] or 0.0 for k in ks]
    r1_means = [k_results[str(k)]["closed_set_rank1"]["mean"] or 0.0 for k in ks]
    r1_stds = [k_results[str(k)]["closed_set_rank1"]["std"] or 0.0 for k in ks]

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.errorbar(xs, r1_means, yerr=r1_stds, marker="o", capsize=4, linewidth=2.0, label="Closed-set Rank-1")
    ax.errorbar(xs, id_means, yerr=id_stds, marker="s", capsize=4, linewidth=2.0, label="Correct ID @ fixed S2 tau")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Enrollment frames per identity (k)")
    ax.set_ylabel("Rate (mean +/- std across subsets)")
    ax.set_title("Enrollment Frame Count Sensitivity on S3")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=200, facecolor="white")
    plt.close(fig)


def _plot_face_size(by_width: dict[str, dict[str, object]], output_path: Path) -> None:
    widths = sorted((int(w) for w in by_width), reverse=True)
    if not widths:
        return
    xs = np.arange(len(widths))
    cov = [by_width[str(w)]["detection_coverage"]["rate"] or 0.0 for w in widths]
    cid = [by_width[str(w)]["correct_identification_rate"]["rate"] for w in widths]
    crej = [by_width[str(w)]["correct_rejection_rate"]["rate"] for w in widths]

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(xs, cov, marker="o", linewidth=2.0, label="Detection coverage")
    if any(v is not None for v in cid):
        ax.plot(xs, [v if v is not None else np.nan for v in cid], marker="s", linewidth=2.0, label="Correct ID (all enrolled frames)")
    if any(v is not None for v in crej):
        ax.plot(xs, [v if v is not None else np.nan for v in crej], marker="^", linewidth=2.0, label="Correct rejection (all unenrolled frames)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{w} px" for w in widths])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Target face width (px)")
    ax.set_ylabel("Rate")
    ax.set_title("Identity Performance vs Downscaled Face Width")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, facecolor="white")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------

def check_target_gallery(
    existing: Collection[str], s1_names: Collection[str], *, replace: bool, gallery_dir: Path,
) -> None:
    """Refuse a target gallery that would mix the formal S1 templates with other people.

    Extra templates change the 1:N comparison set, so S2/S3 false-accept rates and the recorded
    gallery size would no longer describe the formal gallery. Counts only, no names, are reported.
    """
    wanted = set(s1_names)
    foreign = [name for name in existing if name not in wanted]
    if foreign:
        raise ValueError(
            f"Target gallery {gallery_dir} already holds {len(foreign)} template(s) not listed in [s1]. "
            "Clear it first (app.py clear --gallery <dir>) or pass --gallery with an empty directory."
        )
    overlap = [name for name in existing if name in wanted]
    if overlap and not replace:
        raise ValueError(
            f"{len(overlap)} [s1] name(s) are already enrolled in {gallery_dir}. "
            "Pass --replace to rebuild their templates from S1."
        )


def cmd_build_gallery(args: argparse.Namespace) -> int:
    manifest, manifest_sha, manifest_dir = _load_manifest(args.manifest)
    settings = _load_settings_for_eval(manifest, manifest_dir, args.config, args.gallery, args.device)
    output_dir, biometric_dir, _ = _paths_from_manifest(manifest, manifest_dir, args.output, args.biometric_dir)

    enrolled_names, unenrolled_labels = _collect_manifest_names(manifest)
    raw_names = enrolled_names + unenrolled_labels
    pseudonyms = build_pseudonym_map(enrolled_names, unenrolled_labels)

    encoder_id, config_id = settings.identities()
    gallery = Gallery(settings.gallery)
    existing = gallery.snapshot()
    require_compatible_gallery(existing, encoder_id)
    s1_entries = manifest.get("s1", {}).get("enrolled", [])
    if not s1_entries:
        raise ValueError("Manifest contains no [[s1.enrolled]] entries.")
    s1_names = [str(entry["name"]).strip() for entry in s1_entries]
    use_existing = getattr(args, "use_existing", False)
    existing_vectors = dict(zip(existing.names, existing.vectors, strict=True))
    if use_existing:
        different_names = sorted(set(existing.names).symmetric_difference(s1_names))
        if different_names:
            raise ValueError(f"Existing gallery and S1 contain different names: {', '.join(different_names)}.")
    else:
        check_target_gallery(existing.names, s1_names, replace=args.replace, gallery_dir=settings.gallery)
    detector, encoder = open_models(settings)
    interval = float(manifest.get("sample_interval_s", SAMPLE_INTERVAL))
    if interval < SAMPLE_INTERVAL:
        raise ValueError(f"sample_interval_s must be at least {SAMPLE_INTERVAL:g} s.")

    mismatched: list[str] = []
    npz_payload: dict[str, np.ndarray] = {}
    per_identity_summary: dict[str, dict[str, object]] = {}
    npz_meta: dict[str, object] = {
        "encoder_id": encoder_id,
        "identity_config_id": config_id,
        "manifest_sha256": manifest_sha,
        "identities": {},
    }

    for entry in s1_entries:
        name = str(entry["name"]).strip()
        pid = pseudonyms[name]
        video_path = _resolve_path(entry["video"], manifest_dir)
        segments = list(entry.get("diversity_segments", []))

        qualifying_embs: list[np.ndarray] = []
        qualifying_frames: list[int] = []
        qualifying_times: list[float] = []
        qualifying_poses: list[str] = []
        skipped_counts = {"no_face": 0, "multiple_faces": 0, "small_face": 0, "embedding_failed": 0}
        last_sample = float("-inf")

        source = FrameSource(str(video_path))
        try:
            for frame in source:
                ts = source_time(source, frame)
                if not at_sampling_interval(ts, last_sample, interval):
                    continue
                detections = detector.detect(frame.image)
                issue = enrollment_face_issue(detections, require_large_face=True)
                if issue:
                    skipped_counts[issue] += 1
                    continue
                crops = align_faces(frame.image, detections)
                vector = encoder.embed_crops(crops)[0]
                if vector is None:
                    skipped_counts["embedding_failed"] += 1
                    continue
                qualifying_embs.append(vector.astype(np.float32, copy=False))
                qualifying_frames.append(int(frame.index))
                qualifying_times.append(float(ts))
                qualifying_poses.append(_match_segment_tag(ts, segments, "pose", default="unspecified"))
                last_sample = ts
        finally:
            source.release()

        if len(qualifying_embs) < ENROLLMENT_FRAMES:
            raise ValueError(
                f"S1 video for {pid} produced only {len(qualifying_embs)}/{ENROLLMENT_FRAMES} qualifying frames."
            )

        enroll_embs = qualifying_embs[:ENROLLMENT_FRAMES]
        enroll_frame_indices = qualifying_frames[:ENROLLMENT_FRAMES]
        if use_existing:
            similarity = float(existing_vectors[name] @ enrollment_template(enroll_embs))
            if not math.isfinite(similarity) or similarity < 0.9999:
                mismatched.append(name)
        else:
            gallery.enroll(name, enroll_embs, encoder_id, replace=args.replace)

        # Optional extra diversity clips (do not alter the 5 main enrollment frames).
        for extra in entry.get("diversity_clips", []):
            extra_path = _resolve_path(extra["video"], manifest_dir)
            extra_pose = str(extra.get("pose", "unspecified"))
            extra_start = extra.get("start_s")
            extra_end = extra.get("end_s")
            last_extra = float("-inf")
            extra_src = FrameSource(str(extra_path))
            try:
                for frame in extra_src:
                    ts = source_time(extra_src, frame)
                    if extra_start is not None and ts < float(extra_start):
                        continue
                    if extra_end is not None and ts > float(extra_end):
                        break
                    if not at_sampling_interval(ts, last_extra, interval):
                        continue
                    dets = detector.detect(frame.image)
                    if len(dets) != 1 or not face_is_large_enough(dets[0]):
                        continue
                    vec = encoder.embed_crops(align_faces(frame.image, dets))[0]
                    if vec is None:
                        continue
                    qualifying_embs.append(vec.astype(np.float32, copy=False))
                    qualifying_frames.append(-1)  # indicates extra clip frame, not main S1 frame index
                    qualifying_times.append(float(ts))
                    qualifying_poses.append(extra_pose)
                    last_extra = ts
            finally:
                extra_src.release()

        npz_payload[f"{pid}__embeddings"] = np.stack(qualifying_embs).astype(np.float32)
        npz_payload[f"{pid}__frame_indices"] = np.asarray(qualifying_frames, dtype=np.int64)
        npz_payload[f"{pid}__times"] = np.asarray(qualifying_times, dtype=np.float64)
        npz_payload[f"{pid}__poses"] = np.asarray(qualifying_poses)
        npz_payload[f"{pid}__enroll_frames"] = np.asarray(enroll_frame_indices, dtype=np.int64)

        pose_counts: dict[str, int] = {}
        for pose in qualifying_poses:
            pose_counts[pose] = pose_counts.get(pose, 0) + 1

        npz_meta["identities"][pid] = {
            "enrollment_frame_indices": enroll_frame_indices,
            "qualifying_embeddings": len(qualifying_embs),
            "pose_counts": pose_counts,
        }
        per_identity_summary[pid] = {
            "enrollment_frames_used": ENROLLMENT_FRAMES,
            "enrollment_frame_indices": enroll_frame_indices,
            "total_qualifying_embeddings": len(qualifying_embs),
            "pose_counts": pose_counts,
            "skipped_counts": skipped_counts,
        }

    if mismatched:
        raise ValueError(f"Existing gallery templates differ from S1: {', '.join(mismatched)}.")
    snapshot = gallery.snapshot()
    if use_existing and snapshot.version != existing.version:
        raise ValueError("The gallery changed while verifying S1. Run build-gallery again.")
    _save_pseudonyms(biometric_dir, pseudonyms)
    npz_path = biometric_dir / "s1_embeddings.npz"
    npz_payload["metadata_json"] = np.asarray(json.dumps(npz_meta, ensure_ascii=False))
    np.savez(npz_path, **npz_payload)

    metrics: dict[str, object] = {
        "command": "build-gallery",
        "manifest_sha256": manifest_sha,
        "gallery_version": snapshot.version,
        "gallery_size": len(snapshot.names),
        "encoder_id": encoder_id,
        "identity_config_id": config_id,
        "detector": {
            "name": detector.name,
            "device": detector.device,
            "input_size": settings.input_size,
            "score_thresh": settings.score_thresh,
            "nms_thresh": settings.nms_thresh,
        },
        "recognition": {
            "model": settings.model.name,
            "device": encoder.device,
        },
        "sample_interval_s": interval,
        "identities": per_identity_summary,
    }
    _write_deidentified_json(output_dir / "build_gallery" / "metrics.json", metrics, raw_names)
    action = "Verified existing gallery" if use_existing else "Built gallery"
    print(f"{action} ({len(snapshot.names)} identities, version={snapshot.version[:12]}) -> {settings.gallery}")
    print(f"Saved S1 embeddings (biometric, local only) -> {npz_path}")
    return 0


def cmd_fit_threshold(args: argparse.Namespace) -> int:
    manifest, manifest_sha, manifest_dir = _load_manifest(args.manifest)
    settings = _load_settings_for_eval(manifest, manifest_dir, args.config, args.gallery, args.device)
    output_dir, biometric_dir, frozen_path = _paths_from_manifest(
        manifest, manifest_dir, args.output, args.biometric_dir, args.frozen_out,
    )

    if frozen_path.exists() and not args.force:
        print(
            f"Refusing to overwrite existing frozen file {frozen_path}. Pass --force to overwrite.",
            file=sys.stderr,
        )
        return 1

    enrolled_names, unenrolled_labels = _collect_manifest_names(manifest)
    raw_names = enrolled_names + unenrolled_labels
    pseudonyms = build_pseudonym_map(enrolled_names, unenrolled_labels)
    _save_pseudonyms(biometric_dir, pseudonyms)

    encoder_id, config_id = settings.identities()
    snapshot = Gallery(settings.gallery).snapshot()
    require_compatible_gallery(snapshot, encoder_id)
    if not snapshot.names:
        print("Error: Gallery is empty. Run build-gallery first.", file=sys.stderr)
        return 1

    detector, encoder = open_models(settings)
    interval = float(manifest.get("sample_interval_s", SAMPLE_INTERVAL))
    s2 = manifest.get("s2", {})
    clips: list[tuple[str | None, str, Path]] = []
    for item in s2.get("enrolled", []):
        name = str(item["name"]).strip()
        if name not in snapshot.names:
            raise ValueError(f"S2 enrolled name {pseudonyms.get(name, '?')} is absent from gallery.")
        clips.append((name, pseudonyms[name], _resolve_path(item["video"], manifest_dir)))
    for idx, item in enumerate(s2.get("unenrolled", []), start=1):
        label = str(item.get("label", f"Guest{idx}")).strip()
        pid = pseudonyms.get(label, f"UNK_{idx}")
        clips.append((None, pid, _resolve_path(item["video"], manifest_dir)))

    probes: list[Probe] = []
    counts = dict.fromkeys(
        ("correct", "wrong_identity", "unenrolled", "no_face", "multiple_faces", "embedding_failed"), 0
    )
    csv_rows: list[dict[str, object]] = []

    for clip_idx, (expected, subject_pid, video_path) in enumerate(clips, start=1):
        source = FrameSource(str(video_path))
        try:
            for frame in _iter_sampled_frames(source, interval):
                dets = detector.detect(frame.image)
                face_count = len(dets)
                vector = encoder.embed_faces(frame.image, dets)[0] if face_count == 1 else None
                candidate, score = snapshot.match(vector)
                if face_count == 0:
                    category = "no_face"
                elif face_count > 1:
                    category = "multiple_faces"
                elif candidate is None or score is None:
                    category = "embedding_failed"
                else:
                    probes.append(Probe(expected, candidate, score))
                    if expected is None:
                        category = "unenrolled"
                    else:
                        category = "correct" if expected == candidate else "wrong_identity"
                counts[category] += 1
                csv_rows.append({
                    "clip_index": clip_idx,
                    "subject_id": subject_pid,
                    "role": "enrolled" if expected is not None else "unenrolled",
                    "frame_index": frame.index,
                    "source_time_s": frame.media_time,
                    "detected_faces": face_count,
                    "expected_id": pseudonymize(expected, pseudonyms) if expected is not None else "",
                    "candidate_id": pseudonymize(candidate, pseudonyms) if candidate is not None else "",
                    "score": score,
                    "category": category,
                })
        finally:
            source.release()

    sub_out = output_dir / "fit_threshold"
    _write_csv(
        sub_out / "probes.csv",
        csv_rows,
        ["clip_index", "subject_id", "role", "frame_index", "source_time_s", "detected_faces",
         "expected_id", "candidate_id", "score", "category"],
    )

    sampled = sum(counts.values())
    base_metrics: dict[str, object] = {
        "command": "fit-threshold",
        "manifest_sha256": manifest_sha,
        "gallery_version": snapshot.version,
        "gallery_size": len(snapshot.names),
        "encoder_id": encoder_id,
        "identity_config_id": config_id,
        "sampled_frames": sampled,
        "valid_probes": len(probes),
        "valid_probe_coverage": ratio_entry(len(probes), sampled),
        "counts": counts,
        "enrolled_clips": len(s2.get("enrolled", [])),
        "unenrolled_clips": len(s2.get("unenrolled", [])),
    }

    try:
        fit: ThresholdFit = choose_threshold(probes)
    except ValueError as exc:
        base_metrics["status"] = "unavailable"
        base_metrics["reason"] = str(exc)
        _write_deidentified_json(sub_out / "metrics.json", base_metrics, raw_names)
        print(f"Cannot fit threshold on S2: {exc}", file=sys.stderr)
        return 1

    det_weights = detector_model_path(settings.detector)
    frozen_data: dict[str, object] = {
        "tau": float(fit.tau),
        "b": float(fit.b),
        "c": float(fit.c),
        "gallery_version": snapshot.version,
        "gallery_size": len(snapshot.names),
        "identity_config_id": config_id,
        "encoder_id": encoder_id,
        "manifest": args.manifest.name,
        "manifest_sha256": manifest_sha,
        "seed": int(manifest.get("seed", 42)),
        "detector": settings.detector,
        "detector_model": det_weights.relative_to(PROJECT_DIR).as_posix()
        if det_weights.is_relative_to(PROJECT_DIR)
        else str(det_weights),
        "detector_input_size": settings.input_size,
        "detector_score_thresh": settings.score_thresh,
        "detector_nms_thresh": settings.nms_thresh,
        "recognition_model": settings.model.relative_to(PROJECT_DIR).as_posix()
        if settings.model.is_relative_to(PROJECT_DIR)
        else str(settings.model),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    _write_frozen_toml(frozen_path, frozen_data)

    base_metrics.update({
        "status": "fitted",
        "tau": float(fit.tau),
        "b": float(fit.b),
        "c": float(fit.c),
        "frozen_config": frozen_path.relative_to(PROJECT_DIR).as_posix()
        if frozen_path.is_relative_to(PROJECT_DIR)
        else str(frozen_path),
    })
    session_file = manifest.get("evaluation_session")
    if session_file:
        session = json.loads(_resolve_path(session_file, manifest_dir).read_text(encoding="utf-8"))
        calibration = session.get("calibration")
        if calibration is not None:
            app_tau = float(calibration["tau"])
            difference = float(fit.tau) - app_tau
            base_metrics.update(calibration_tau=app_tau, tau_difference=difference)
            print(f"Calibrate tau={app_tau:.9g}, fitted tau={fit.tau:.9g}, difference={difference:.9g}.")
            if abs(difference) > 1e-6:
                print("WARNING: S2 fitted tau differs from the session's Calibrate tau by more than 1e-6.", file=sys.stderr)
    _write_deidentified_json(sub_out / "metrics.json", base_metrics, raw_names)
    print(f"Fitted S2 threshold tau={fit.tau:.6f} (b={fit.b:.6f}, c={fit.c:.6f}) -> {frozen_path}")
    return 0


def cmd_apply_threshold(args: argparse.Namespace) -> int:
    """Write the frozen S2 threshold into the app config so live runs show validated names."""
    manifest, _, manifest_dir = _load_manifest(args.manifest)
    settings = _load_settings_for_eval(manifest, manifest_dir, args.config, args.gallery, args.device)
    _, _, frozen_path = _paths_from_manifest(manifest, manifest_dir, frozen_arg=args.frozen)
    frozen = _load_frozen(frozen_path)
    _, config_id = settings.identities()
    snapshot = Gallery(settings.gallery).snapshot()
    if frozen.get("identity_config_id") != config_id:
        raise ValueError(
            "The detection, alignment or embedding configuration differs from the one used on S2. "
            "Restore it or rerun fit-threshold."
        )
    if frozen.get("gallery_version") != snapshot.version:
        raise ValueError(
            f"The gallery in {settings.gallery} changed after S2 (enroll, replace or delete). "
            "Restore the formal gallery or rerun build-gallery and fit-threshold."
        )
    fit = ThresholdFit(float(frozen["b"]), float(frozen["c"]), float(frozen["tau"]))
    save_calibration(settings.path, snapshot.version, config_id, fit)
    print(f"Applied S2 tau={fit.tau:.6f} from {frozen_path} to {settings.path} (validated threshold).")
    return 0


def _load_frozen(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Frozen S3 identity config not found: {path}. Run fit-threshold first.")
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _extract_s3_embeddings(
    manifest: dict,
    manifest_dir: Path,
    detector,
    encoder,
    pseudonyms: dict[str, str],
    interval: float,
) -> list[dict[str, object]]:
    """Sample all S3 clips once and store frame status, condition, and unit embedding."""
    s3 = manifest.get("s3", {})
    clips: list[tuple[str | None, str, Path, list[dict]]] = []
    for item in s3.get("enrolled", []):
        name = str(item["name"]).strip()
        clips.append((name, pseudonyms[name], _resolve_path(item["video"], manifest_dir), list(item.get("segments", []))))
    for idx, item in enumerate(s3.get("unenrolled", []), start=1):
        label = str(item.get("label", f"Guest{idx}")).strip()
        pid = pseudonyms.get(label, f"UNK_{idx}")
        clips.append((None, pid, _resolve_path(item["video"], manifest_dir), list(item.get("segments", []))))

    records: list[dict[str, object]] = []
    for clip_idx, (expected, subject_pid, video_path, segments) in enumerate(clips, start=1):
        source = FrameSource(str(video_path))
        try:
            for frame in _iter_sampled_frames(source, interval):
                cond = _match_segment_tag(frame.media_time, segments, "condition", default="unspecified")
                dets = detector.detect(frame.image)
                face_count = len(dets)
                if face_count == 0:
                    status, vector = "no_face", None
                elif face_count > 1:
                    status, vector = "multiple_faces", None
                else:
                    vector = encoder.embed_faces(frame.image, dets)[0]
                    status = "valid" if vector is not None else "embedding_failed"
                records.append({
                    "clip_index": clip_idx,
                    "subject_id": subject_pid,
                    "expected": expected,
                    "condition": cond,
                    "frame_index": int(frame.index),
                    "source_time_s": frame.media_time,
                    "detected_faces": face_count,
                    "status": status,
                    "embedding": vector,
                })
        finally:
            source.release()
    return records


def cmd_evaluate(args: argparse.Namespace) -> int:
    manifest, manifest_sha, manifest_dir = _load_manifest(args.manifest)
    settings = _load_settings_for_eval(manifest, manifest_dir, args.config, args.gallery, args.device)
    output_dir, biometric_dir, frozen_path = _paths_from_manifest(
        manifest, manifest_dir, args.output, args.biometric_dir, args.frozen,
    )
    frozen = _load_frozen(frozen_path)
    tau = float(frozen["tau"])

    enrolled_names, unenrolled_labels = _collect_manifest_names(manifest)
    raw_names = enrolled_names + unenrolled_labels
    pseudonyms = build_pseudonym_map(enrolled_names, unenrolled_labels)
    _save_pseudonyms(biometric_dir, pseudonyms)

    encoder_id, config_id = settings.identities()
    snapshot = Gallery(settings.gallery).snapshot()
    require_compatible_gallery(snapshot, encoder_id)
    if snapshot.version != frozen["gallery_version"]:
        raise ValueError(
            f"Gallery version mismatch: snapshot={snapshot.version} vs frozen={frozen['gallery_version']}."
        )
    if config_id != frozen["identity_config_id"]:
        raise ValueError(
            f"Identity config_id mismatch: current={config_id} vs frozen={frozen['identity_config_id']}."
        )

    detector, encoder = open_models(settings)
    interval = float(manifest.get("sample_interval_s", SAMPLE_INTERVAL))
    records = _extract_s3_embeddings(manifest, manifest_dir, detector, encoder, pseudonyms, interval)

    probes: list[Probe] = []
    tagged: list[TaggedSample] = []
    failures = {"no_face": 0, "multiple_faces": 0, "embedding_failed": 0}
    per_subject_probes: dict[str, list[Probe]] = {}
    csv_rows: list[dict[str, object]] = []

    for rec in records:
        status = str(rec["status"])
        expected = rec["expected"]
        subject_pid = str(rec["subject_id"])
        cond = str(rec["condition"])
        if status == "valid":
            candidate, score = snapshot.match(rec["embedding"])
            if candidate is None or score is None:
                status = "embedding_failed"
                failures["embedding_failed"] += 1
                tagged.append(TaggedSample(cond, "embedding_failed", None))
                res_state, res_name = "unavailable", None
            else:
                probe = Probe(expected, candidate, score)
                probes.append(probe)
                tagged.append(TaggedSample(cond, "valid", probe))
                per_subject_probes.setdefault(subject_pid, []).append(probe)
                res = identify(candidate, score, tau, validated=True)
                res_state, res_name = res.state, res.name
        else:
            failures[status] += 1
            tagged.append(TaggedSample(cond, status, None))
            candidate, score, res_state, res_name = None, None, status, None

        csv_rows.append({
            "clip_index": rec["clip_index"],
            "subject_id": subject_pid,
            "role": "enrolled" if expected is not None else "unenrolled",
            "condition": cond,
            "frame_index": rec["frame_index"],
            "source_time_s": rec["source_time_s"],
            "detected_faces": rec["detected_faces"],
            "status": status,
            "expected_id": pseudonymize(expected, pseudonyms) if expected is not None else "",
            "candidate_id": pseudonymize(candidate, pseudonyms) if candidate is not None else "",
            "score": score,
            "decision_state": res_state,
            "decision_id": pseudonymize(res_name, pseudonyms) if res_name is not None else "",
        })

    overall = evaluate_probes(probes, tau, failure_counts=failures)
    by_condition = evaluate_by_condition(tagged, tau)
    by_subject = {
        pid: evaluate_probes(sub_probes, tau)
        for pid, sub_probes in sorted(per_subject_probes.items())
    }
    curve = compute_far_frr_curve(probes)

    sub_out = output_dir / "evaluate"
    _write_csv(
        sub_out / "probes.csv",
        csv_rows,
        ["clip_index", "subject_id", "role", "condition", "frame_index", "source_time_s",
         "detected_faces", "status", "expected_id", "candidate_id", "score", "decision_state", "decision_id"],
    )
    _plot_far_frr_curve(curve, tau, sub_out / "far_frr_curve.png")

    metrics: dict[str, object] = {
        "command": "evaluate",
        "manifest_sha256": manifest_sha,
        "frozen_config": frozen_path.name,
        "operating_point": {
            "tau": tau,
            "b": float(frozen["b"]),
            "c": float(frozen["c"]),
            "source": "S2_frozen",
        },
        "gallery_version": snapshot.version,
        "gallery_size": len(snapshot.names),
        "identity_config_id": config_id,
        "participants": {
            "enrolled_people": len({str(item["name"]).strip() for item in manifest.get("s3", {}).get("enrolled", [])}),
            "unenrolled_people": len(manifest.get("s3", {}).get("unenrolled", [])),
        },
        "overall": overall,
        "by_condition": by_condition,
        "by_subject": by_subject,
        "curve_points_count": len(curve),
    }
    _write_deidentified_json(sub_out / "metrics.json", metrics, raw_names)
    print(
        f"S3 evaluation @ tau={tau:.4f}: Rank-1={overall['closed_set_rank1']['fraction']}, "
        f"FAR={overall['far']['fraction']}, FRR={overall['frr']['fraction']}"
    )
    return 0


def cmd_enroll_count(args: argparse.Namespace) -> int:
    manifest, manifest_sha, manifest_dir = _load_manifest(args.manifest)
    settings = _load_settings_for_eval(manifest, manifest_dir, args.config, args.gallery, args.device)
    output_dir, biometric_dir, frozen_path = _paths_from_manifest(
        manifest, manifest_dir, args.output, args.biometric_dir, args.frozen,
    )
    frozen = _load_frozen(frozen_path)
    tau = float(frozen["tau"])
    seed = int(args.seed if args.seed is not None else manifest.get("seed", 42))
    max_subsets = int(args.max_subsets)

    enrolled_names, unenrolled_labels = _collect_manifest_names(manifest)
    raw_names = enrolled_names + unenrolled_labels
    pseudonyms = build_pseudonym_map(enrolled_names, unenrolled_labels)
    pid_to_name = {v: k for k, v in pseudonyms.items()}

    npz_path = biometric_dir / "s1_embeddings.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"S1 embeddings cache not found: {npz_path}. Run build-gallery first.")
    npz = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(npz["metadata_json"].item()))
    enrolled_pids = sorted(meta["identities"].keys())
    s1_embs: dict[str, np.ndarray] = {pid: npz[f"{pid}__embeddings"] for pid in enrolled_pids}
    s1_poses: dict[str, list[str]] = {pid: [str(p) for p in npz[f"{pid}__poses"].tolist()] for pid in enrolled_pids}
    available_counts = {pid: int(s1_embs[pid].shape[0]) for pid in enrolled_pids}

    detector, encoder = open_models(settings)
    interval = float(manifest.get("sample_interval_s", SAMPLE_INTERVAL))
    records = _extract_s3_embeddings(manifest, manifest_dir, detector, encoder, pseudonyms, interval)
    valid_records = [r for r in records if r["status"] == "valid" and r["embedding"] is not None]

    def eval_with_snapshot(snap: GallerySnapshot) -> dict[str, object]:
        trial_probes: list[Probe] = []
        for rec in valid_records:
            cand, score = snap.match(rec["embedding"])
            if cand is not None and score is not None:
                trial_probes.append(Probe(rec["expected"], cand, score))
        return evaluate_probes(trial_probes, tau)

    k_summary: dict[str, dict[str, object]] = {}
    csv_rows: list[dict[str, object]] = []
    for k in DEFAULT_K_VALUES:
        subsets = sample_distinct_subsets(available_counts, k, max_subsets=max_subsets, seed=seed)
        r1_vals, cid_vals, far_vals, frr_vals = [], [], [], []
        for trial_idx, sub in enumerate(subsets, start=1):
            embs_by_name = {
                pid_to_name[pid]: [s1_embs[pid][i] for i in indices]
                for pid, indices in sub.items()
            }
            snap = build_mean_snapshot(embs_by_name)
            ev = eval_with_snapshot(snap)
            if ev["closed_set_rank1"]["rate"] is not None:
                r1_vals.append(float(ev["closed_set_rank1"]["rate"]))
            if ev["correct_identified"]["rate"] is not None:
                cid_vals.append(float(ev["correct_identified"]["rate"]))
            if ev["far"]["rate"] is not None:
                far_vals.append(float(ev["far"]["rate"]))
            if ev["frr"]["rate"] is not None:
                frr_vals.append(float(ev["frr"]["rate"]))
            csv_rows.append({
                "experiment": f"k={k}",
                "k": k,
                "trial_index": trial_idx,
                "rank1_rate": ev["closed_set_rank1"]["rate"],
                "correct_id_rate": ev["correct_identified"]["rate"],
                "far": ev["far"]["rate"],
                "frr": ev["frr"]["rate"],
            })
        k_summary[str(k)] = {
            "k": k,
            "requested_max_subsets": max_subsets,
            "actual_subsets": len(subsets),
            "closed_set_rank1": _summarize_scalar(r1_vals),
            "correct_identification_rate": _summarize_scalar(cid_vals),
            "far": _summarize_scalar(far_vals),
            "frr": _summarize_scalar(frr_vals),
        }

    # k=5 diversity comparison: frontal-only vs mixed (frontal + yaw + expression)
    frontal_picks: dict[str, list[int]] = {}
    mixed_picks: dict[str, list[int]] = {}
    missing_frontal: list[str] = []
    missing_mixed: list[str] = []
    for pid in enrolled_pids:
        f_idx, m_idx = select_diversity_indices(s1_poses[pid], k=ENROLLMENT_FRAMES)
        if f_idx is None:
            missing_frontal.append(pid)
        else:
            frontal_picks[pid] = f_idx
        if m_idx is None:
            missing_mixed.append(pid)
        else:
            mixed_picks[pid] = m_idx

    diversity_comparison: dict[str, object] = {}
    if not missing_frontal:
        snap_f = build_mean_snapshot({
            pid_to_name[pid]: [s1_embs[pid][i] for i in idxs]
            for pid, idxs in frontal_picks.items()
        })
        ev_f = eval_with_snapshot(snap_f)
        diversity_comparison["frontal_only_k5"] = {"available": True, "metrics": ev_f}
    else:
        diversity_comparison["frontal_only_k5"] = {
            "available": False,
            "reason": f"Fewer than {ENROLLMENT_FRAMES} frontal-tagged S1 frames for: {', '.join(missing_frontal)}",
        }
    if not missing_mixed:
        snap_m = build_mean_snapshot({
            pid_to_name[pid]: [s1_embs[pid][i] for i in idxs]
            for pid, idxs in mixed_picks.items()
        })
        ev_m = eval_with_snapshot(snap_m)
        diversity_comparison["mixed_diversity_k5"] = {"available": True, "metrics": ev_m}
    else:
        diversity_comparison["mixed_diversity_k5"] = {
            "available": False,
            "reason": f"Missing frontal/yaw/expression S1 diversity frames for: {', '.join(missing_mixed)}",
        }

    sub_out = output_dir / "enroll_count"
    _write_csv(
        sub_out / "subsets.csv",
        csv_rows,
        ["experiment", "k", "trial_index", "rank1_rate", "correct_id_rate", "far", "frr"],
    )
    _plot_enroll_count(k_summary, sub_out / "enroll_count.png")

    metrics: dict[str, object] = {
        "command": "enroll-count",
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "max_subsets": max_subsets,
        "operating_point_tau": tau,
        "s3_valid_probes": len(valid_records),
        "available_s1_frames_by_subject": available_counts,
        "by_k": k_summary,
        "diversity_k5": diversity_comparison,
    }
    _write_deidentified_json(sub_out / "metrics.json", metrics, raw_names)
    print(f"Completed enroll-count sensitivity (seed={seed}) -> {sub_out}")
    return 0


def cmd_face_size(args: argparse.Namespace) -> int:
    manifest, manifest_sha, manifest_dir = _load_manifest(args.manifest)
    settings = _load_settings_for_eval(manifest, manifest_dir, args.config, args.gallery, args.device)
    output_dir, biometric_dir, frozen_path = _paths_from_manifest(
        manifest, manifest_dir, args.output, args.biometric_dir, args.frozen,
    )
    frozen = _load_frozen(frozen_path)
    tau = float(frozen["tau"])

    enrolled_names, unenrolled_labels = _collect_manifest_names(manifest)
    raw_names = enrolled_names + unenrolled_labels
    pseudonyms = build_pseudonym_map(enrolled_names, unenrolled_labels)
    _save_pseudonyms(biometric_dir, pseudonyms)

    encoder_id, config_id = settings.identities()
    snapshot = Gallery(settings.gallery).snapshot()
    require_compatible_gallery(snapshot, encoder_id)
    if snapshot.version != frozen["gallery_version"]:
        raise ValueError("Gallery version does not match frozen config.")

    fs_cfg = manifest.get("face_size", {})
    target_widths = [int(w) for w in fs_cfg.get("target_widths_px", DEFAULT_TARGET_WIDTHS)]
    clips_cfg = list(fs_cfg.get("clips", []))
    if not clips_cfg:
        raise ValueError("Manifest contains no [[face_size.clips]] entries.")

    detector, encoder = open_models(settings)
    interval = float(manifest.get("sample_interval_s", SAMPLE_INTERVAL))

    # Pre-load reserved frames once so every target width evaluates the exact same frame set.
    reserved_frames: list[dict[str, object]] = []
    for clip_idx, clip in enumerate(clips_cfg, start=1):
        role = str(clip["role"]).strip().lower()
        if role not in ("enrolled", "unenrolled"):
            raise ValueError(f"face_size clip role must be 'enrolled' or 'unenrolled', got {role!r}.")
        expected = str(clip["name"]).strip() if role == "enrolled" else None
        subject_pid = pseudonyms[expected] if expected is not None else pseudonyms.get(
            str(clip.get("label", f"Guest{clip_idx}")).strip(), f"UNK_{clip_idx}",
        )
        orig_w = float(clip["original_face_width_px"])
        video_path = _resolve_path(clip["video"], manifest_dir)
        start_s = float(clip["start_s"]) if clip.get("start_s") is not None else None
        end_s = float(clip["end_s"]) if clip.get("end_s") is not None else None

        source = FrameSource(str(video_path))
        try:
            for frame in _iter_sampled_frames(source, interval, start_s=start_s, end_s=end_s):
                reserved_frames.append({
                    "clip_index": clip_idx,
                    "role": role,
                    "expected": expected,
                    "subject_id": subject_pid,
                    "original_face_width_px": orig_w,
                    "frame_index": int(frame.index),
                    "source_time_s": frame.media_time,
                    "image": frame.image.copy(),
                })
        finally:
            source.release()

    by_width: dict[str, dict[str, object]] = {}
    csv_rows: list[dict[str, object]] = []

    for target_w in target_widths:
        total_frames = len(reserved_frames)
        total_enrolled = sum(1 for r in reserved_frames if r["role"] == "enrolled")
        total_unenrolled = sum(1 for r in reserved_frames if r["role"] == "unenrolled")
        single_detected = 0
        no_face = 0
        multiple_faces = 0
        embedding_failed = 0
        enrolled_detected = 0
        correct_identified = 0
        wrong_identity = 0
        false_reject = 0
        correct_rejected = 0
        false_accept = 0

        for rec in reserved_frames:
            scaled_img, scale = resize_frame_to_target_face_width(
                rec["image"], float(rec["original_face_width_px"]), float(target_w),
            )
            dets = detector.detect(scaled_img)
            n_faces = len(dets)
            expected = rec["expected"]
            candidate, score, status, decision_id = None, None, "", ""
            if n_faces == 0:
                no_face += 1
                status = "no_face"
            elif n_faces > 1:
                multiple_faces += 1
                status = "multiple_faces"
            else:
                single_detected += 1
                vec = encoder.embed_faces(scaled_img, dets)[0]
                if vec is None:
                    embedding_failed += 1
                    status = "embedding_failed"
                else:
                    candidate, score = snapshot.match(vec)
                    res = identify(candidate, score, tau, validated=True)
                    decision_id = pseudonymize(res.name, pseudonyms) if res.name is not None else ""
                    if expected is not None:
                        if res.name == expected:
                            correct_identified += 1
                            status = "correct_identified"
                        elif res.name is None:
                            false_reject += 1
                            status = "false_reject"
                        else:
                            wrong_identity += 1
                            status = "wrong_identity"
                        enrolled_detected += 1
                    else:
                        if res.name is None:
                            correct_rejected += 1
                            status = "correct_rejected"
                        else:
                            false_accept += 1
                            status = "false_accept"

            csv_rows.append({
                "target_width_px": target_w,
                "scale": scale,
                "clip_index": rec["clip_index"],
                "subject_id": rec["subject_id"],
                "role": rec["role"],
                "frame_index": rec["frame_index"],
                "detected_faces": n_faces,
                "candidate_id": pseudonymize(candidate, pseudonyms) if candidate is not None else "",
                "score": score,
                "decision_id": decision_id,
                "status": status,
            })

        # Denominator for correct ID and correct rejection is ALL reserved frames of that role!
        by_width[str(target_w)] = {
            "target_width_px": target_w,
            "total_frames": total_frames,
            "enrolled_frames": total_enrolled,
            "unenrolled_frames": total_unenrolled,
            "detection_coverage": ratio_entry(single_detected, total_frames),
            "failures": {
                "no_face": no_face,
                "multiple_faces": multiple_faces,
                "embedding_failed": embedding_failed,
            },
            "correct_identification_rate": ratio_entry(correct_identified, total_enrolled),
            "wrong_identity_rate": ratio_entry(wrong_identity, total_enrolled),
            "false_reject_on_detected": ratio_entry(false_reject, enrolled_detected),
            "correct_rejection_rate": ratio_entry(correct_rejected, total_unenrolled),
            "false_accept_rate": ratio_entry(false_accept, total_unenrolled),
        }

    sub_out = output_dir / "face_size"
    _write_csv(
        sub_out / "probes.csv",
        csv_rows,
        ["target_width_px", "scale", "clip_index", "subject_id", "role", "frame_index",
         "detected_faces", "candidate_id", "score", "decision_id", "status"],
    )
    _plot_face_size(by_width, sub_out / "face_size.png")

    metrics: dict[str, object] = {
        "command": "face-size",
        "manifest_sha256": manifest_sha,
        "operating_point_tau": tau,
        "gallery_version": snapshot.version,
        "identity_config_id": config_id,
        "target_widths_px": target_widths,
        "by_target_width_px": by_width,
    }
    _write_deidentified_json(sub_out / "metrics.json", metrics, raw_names)
    print(f"Completed face-size evaluation ({len(reserved_frames)} frames x {len(target_widths)} widths) -> {sub_out}")
    return 0


def cmd_align_ablation(args: argparse.Namespace) -> int:
    manifest, manifest_sha, manifest_dir = _load_manifest(args.manifest)
    settings = _load_settings_for_eval(manifest, manifest_dir, args.config, args.gallery, args.device)
    output_dir, biometric_dir, frozen_path = _paths_from_manifest(
        manifest, manifest_dir, args.output, args.biometric_dir, args.frozen,
    )
    tau: float | None = None
    if frozen_path.is_file():
        tau = float(_load_frozen(frozen_path)["tau"])

    enrolled_names, unenrolled_labels = _collect_manifest_names(manifest)
    raw_names = enrolled_names + unenrolled_labels
    pseudonyms = build_pseudonym_map(enrolled_names, unenrolled_labels)
    _save_pseudonyms(biometric_dir, pseudonyms)

    # Use recorded S1 enrollment frame indices from build-gallery when available.
    recorded_enroll_frames: dict[str, set[int]] = {}
    npz_path = biometric_dir / "s1_embeddings.npz"
    if npz_path.is_file():
        npz = np.load(npz_path, allow_pickle=False)
        meta = json.loads(str(npz["metadata_json"].item()))
        for pid, info in meta.get("identities", {}).items():
            recorded_enroll_frames[pid] = {int(i) for i in info.get("enrollment_frame_indices", [])}

    detector, encoder = open_models(settings)
    interval = float(manifest.get("sample_interval_s", SAMPLE_INTERVAL))

    aligned_s1: dict[str, list[np.ndarray]] = {}
    unaligned_s1: dict[str, list[np.ndarray]] = {}
    s1_used_frames: dict[str, list[int]] = {}

    for entry in manifest.get("s1", {}).get("enrolled", []):
        name = str(entry["name"]).strip()
        pid = pseudonyms[name]
        target_indices = recorded_enroll_frames.get(pid)
        video_path = _resolve_path(entry["video"], manifest_dir)
        aligned_vecs: list[np.ndarray] = []
        unaligned_vecs: list[np.ndarray] = []
        used: list[int] = []
        last_sample = float("-inf")

        source = FrameSource(str(video_path))
        try:
            for frame in source:
                if target_indices is not None:
                    if frame.index not in target_indices:
                        continue
                else:
                    ts = source_time(source, frame)
                    if not at_sampling_interval(ts, last_sample, interval):
                        continue
                dets = detector.detect(frame.image)
                if len(dets) != 1:
                    continue
                if target_indices is None and not face_is_large_enough(dets[0]):
                    continue
                crop_aligned = align_faces(frame.image, dets)[0]
                crop_box = square_box_crop(frame.image, dets[0], INPUT_SIZE, expansion=1.0)
                vec_a = encoder.embed_crops([crop_aligned])[0]
                vec_u = encoder.embed_crops([crop_box])[0]
                if vec_a is None or vec_u is None:
                    continue
                aligned_vecs.append(vec_a)
                unaligned_vecs.append(vec_u)
                used.append(int(frame.index))
                if target_indices is None:
                    last_sample = source_time(source, frame)
                    if len(used) == ENROLLMENT_FRAMES:
                        break
        finally:
            source.release()

        if len(aligned_vecs) == 0:
            raise ValueError(f"A1 ablation found no usable S1 enrollment frames for {pid}.")
        aligned_s1[name] = aligned_vecs
        unaligned_s1[name] = unaligned_vecs
        s1_used_frames[pid] = used

    snap_aligned = build_mean_snapshot(aligned_s1, encoder_id="a1_aligned")
    snap_unaligned = build_mean_snapshot(unaligned_s1, encoder_id="a1_unaligned")

    # Query on S2 frames using the SAME detections per frame for both branches.
    s2 = manifest.get("s2", {})
    s2_clips: list[tuple[str | None, str, Path]] = []
    for item in s2.get("enrolled", []):
        name = str(item["name"]).strip()
        s2_clips.append((name, pseudonyms[name], _resolve_path(item["video"], manifest_dir)))
    for idx, item in enumerate(s2.get("unenrolled", []), start=1):
        label = str(item.get("label", f"Guest{idx}")).strip()
        s2_clips.append((None, pseudonyms.get(label, f"UNK_{idx}"), _resolve_path(item["video"], manifest_dir)))

    probes_aligned: list[Probe] = []
    probes_unaligned: list[Probe] = []
    correct_sim_aligned: list[float] = []
    correct_sim_unaligned: list[float] = []
    paired_sim_deltas: list[float] = []
    csv_rows: list[dict[str, object]] = []
    shared_detection_failures = {"no_face": 0, "multiple_faces": 0, "embedding_failed_aligned": 0, "embedding_failed_unaligned": 0}

    for clip_idx, (expected, subject_pid, video_path) in enumerate(s2_clips, start=1):
        source = FrameSource(str(video_path))
        try:
            for frame in _iter_sampled_frames(source, interval):
                dets = detector.detect(frame.image)
                if len(dets) == 0:
                    shared_detection_failures["no_face"] += 1
                    continue
                if len(dets) > 1:
                    shared_detection_failures["multiple_faces"] += 1
                    continue
                crop_a = align_faces(frame.image, dets)[0]
                crop_u = square_box_crop(frame.image, dets[0], INPUT_SIZE, expansion=1.0)
                vec_a = encoder.embed_crops([crop_a])[0]
                vec_u = encoder.embed_crops([crop_u])[0]
                cand_a, score_a = snap_aligned.match(vec_a)
                cand_u, score_u = snap_unaligned.match(vec_u)
                if cand_a is None or score_a is None:
                    shared_detection_failures["embedding_failed_aligned"] += 1
                else:
                    probes_aligned.append(Probe(expected, cand_a, score_a))
                    if expected is not None and cand_a == expected:
                        correct_sim_aligned.append(score_a)
                if cand_u is None or score_u is None:
                    shared_detection_failures["embedding_failed_unaligned"] += 1
                else:
                    probes_unaligned.append(Probe(expected, cand_u, score_u))
                    if expected is not None and cand_u == expected:
                        correct_sim_unaligned.append(score_u)
                if (
                    expected is not None
                    and cand_a == expected and score_a is not None
                    and cand_u == expected and score_u is not None
                ):
                    paired_sim_deltas.append(score_a - score_u)

                csv_rows.append({
                    "clip_index": clip_idx,
                    "subject_id": subject_pid,
                    "expected_id": pseudonymize(expected, pseudonyms) if expected is not None else "",
                    "frame_index": frame.index,
                    "aligned_candidate_id": pseudonymize(cand_a, pseudonyms) if cand_a is not None else "",
                    "aligned_score": score_a,
                    "unaligned_candidate_id": pseudonymize(cand_u, pseudonyms) if cand_u is not None else "",
                    "unaligned_score": score_u,
                })
        finally:
            source.release()

    def branch_summary(probes: list[Probe], correct_sims: list[float]) -> dict[str, object]:
        enr = [p for p in probes if p.expected is not None]
        rank1_k = sum(1 for p in enr if p.expected == p.candidate)
        info: dict[str, object] = {
            "valid_probes": len(probes),
            "valid_enrolled_probes": len(enr),
            "closed_set_rank1": ratio_entry(rank1_k, len(enr)),
            "correct_match_similarity": _summarize_scalar(correct_sims),
        }
        if tau is not None:
            info["at_s2_tau"] = evaluate_probes(probes, tau)
        return info

    sub_out = output_dir / "align_ablation"
    _write_csv(
        sub_out / "probes.csv",
        csv_rows,
        ["clip_index", "subject_id", "expected_id", "frame_index",
         "aligned_candidate_id", "aligned_score", "unaligned_candidate_id", "unaligned_score"],
    )

    metrics: dict[str, object] = {
        "command": "align-ablation",
        "manifest_sha256": manifest_sha,
        "s1_enrollment_frame_indices": s1_used_frames,
        "s2_tau_used": tau,
        "shared_detection_failures": shared_detection_failures,
        "aligned_5pt": branch_summary(probes_aligned, correct_sim_aligned),
        "unaligned_box": branch_summary(probes_unaligned, correct_sim_unaligned),
        "paired_correct_similarity_delta_aligned_minus_unaligned": _summarize_scalar(paired_sim_deltas),
    }
    _write_deidentified_json(sub_out / "metrics.json", metrics, raw_names)
    print(f"Completed A1 align-ablation -> {sub_out}")
    return 0


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", type=Path, required=True, help="identity evaluation TOML manifest")
    common.add_argument("--config", type=Path, default=None, help="override configs/app.toml")
    common.add_argument("--gallery", type=Path, default=None, help="override gallery directory")
    common.add_argument("--output", type=Path, default=None, help="override results/identity output root")
    common.add_argument("--biometric-dir", type=Path, default=None, help="override data/identity/<run> directory")
    common.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None, help="override inference device")

    p_build = sub.add_parser("build-gallery", parents=[common], help="build or verify S1 templates and cache S1 embeddings")
    gallery_mode = p_build.add_mutually_exclusive_group()
    gallery_mode.add_argument("--replace", action="store_true", help="allow replacing existing gallery templates")
    gallery_mode.add_argument("--use-existing", action="store_true", help="verify S1 against existing templates")

    p_fit = sub.add_parser("fit-threshold", parents=[common], help="fit tau on S2 and freeze s3_identity.toml")
    p_fit.add_argument("--frozen-out", type=Path, default=None, help="output frozen TOML path")
    p_fit.add_argument("--force", action="store_true", help="allow overwriting an existing frozen TOML file")

    p_apply = sub.add_parser(
        "apply-threshold", parents=[common], help="write the frozen S2 tau into the app config for live runs",
    )
    p_apply.add_argument("--frozen", type=Path, default=None, help="frozen S3 identity TOML path")

    p_eval = sub.add_parser("evaluate", parents=[common], help="evaluate S3 at frozen S2 tau")
    p_eval.add_argument("--frozen", type=Path, default=None, help="frozen S3 identity TOML path")

    p_cnt = sub.add_parser("enroll-count", parents=[common], help="evaluate k=1/3/5 subsets and k=5 diversity")
    p_cnt.add_argument("--frozen", type=Path, default=None, help="frozen S3 identity TOML path")
    p_cnt.add_argument("--seed", type=int, default=None, help="override random seed (default from manifest)")
    p_cnt.add_argument("--max-subsets", type=int, default=DEFAULT_MAX_SUBSETS, help="max distinct subsets per k")

    p_size = sub.add_parser("face-size", parents=[common], help="evaluate downscaled target face widths")
    p_size.add_argument("--frozen", type=Path, default=None, help="frozen S3 identity TOML path")

    p_a1 = sub.add_parser("align-ablation", parents=[common], help="A1: 5-point alignment vs unaligned box crop")
    p_a1.add_argument("--frozen", type=Path, default=None, help="optional frozen S3 TOML for fixed-tau comparison")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    handlers = {
        "build-gallery": cmd_build_gallery,
        "fit-threshold": cmd_fit_threshold,
        "apply-threshold": cmd_apply_threshold,
        "evaluate": cmd_evaluate,
        "enroll-count": cmd_enroll_count,
        "face-size": cmd_face_size,
        "align-ablation": cmd_align_ablation,
    }
    try:
        return handlers[args.command](args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
