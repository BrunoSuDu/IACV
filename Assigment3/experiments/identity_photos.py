"""Closed-set identity evaluation from phone photos.

Each person has one folder; its name is the gallery name (enrolled people) or the label
(unenrolled people). A person with an ``enroll`` folder is enrolled; anyone else is unenrolled.

    <root>/<Person>/enroll/<pose>/*.jpg     pose: frontal | yaw | smile (or expression)
    <root>/<Person>/val/**/*.jpg            threshold fitting only
    <root>/<Person>/test/<condition>/*.jpg  condition: frontal | yaw | far | dark | occluded
                                            (photos directly in test/ count as "unspecified")

One run, using the same rules and metric functions as experiments/identity_eval.py:
  1. builds each enrolled person's template from 5 enrollment photos (round-robin frontal, yaw,
     expression, as select_diversity_indices defines the mixed k=5 set);
  2. fits tau = (b + c) / 2 on val photos only;
  3. evaluates the test photos at that fixed tau (overall, by condition, by person, FAR/FRR curve);
  4. compares templates from k = 1, 3, 5 enrollment photos and frontal-only vs mixed k = 5;
  5. downscales large test faces to 112 / 64 / 32 / 24 px on a 1280x720 black canvas;
  6. A1 ablation on val photos: 5-point alignment vs a square box crop without alignment.
Written results use ID_k / UNK_k pseudonyms only. With --apply it also writes the gallery and tau
into the app, so live runs, system tests and the demo use the evaluated gallery and threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from app import ENROLLMENT_FRAMES, enrollment_face_issue, open_models, require_compatible_gallery
from experiments.identity_eval import (
    DEFAULT_K_VALUES,
    DEFAULT_MAX_SUBSETS,
    DEFAULT_TARGET_WIDTHS,
    TaggedSample,
    _plot_enroll_count,
    _plot_face_size,
    _plot_far_frr_curve,
    _save_pseudonyms,
    _summarize_scalar,
    _write_csv,
    _write_deidentified_json,
    _write_frozen_toml,
    build_mean_snapshot,
    build_pseudonym_map,
    compute_far_frr_curve,
    evaluate_by_condition,
    evaluate_probes,
    pseudonymize,
    ratio_entry,
    resize_frame_to_target_face_width,
    sample_distinct_subsets,
    select_diversity_indices,
)
from src.app_config import DEFAULT_CONFIG, PROJECT_DIR, load_settings, save_calibration
from src.attributes.models import square_box_crop

FROZEN_HEADER_PHOTOS = (
    "# Frozen identity threshold and gallery configuration fitted exclusively on the validation photos.",
    "# Used unchanged for the test-photo evaluation, enroll-count, face-size, and A1 ablation.",
)
from src.gallery import MAX_ENROLLED, Gallery, GallerySnapshot
from src.recognition import INPUT_SIZE, Probe, ThresholdFit, align_faces, choose_threshold, identify
from src.video import IMAGE_EXT, imread

POSE_ALIASES = {
    "frontal": "frontal", "front": "frontal",
    "yaw": "yaw", "left": "yaw", "right": "yaw", "turn": "yaw", "side": "yaw",
    "smile": "expression", "expression": "expression",
}
CONDITIONS = ("frontal", "yaw", "far", "dark", "occluded")
UNSUPPORTED_EXT = {".heic", ".heif"}
MIN_FACE_SIZE_WIDTH_PX = 112.0  # face-size study keeps only photos whose face is at least this wide
FACE_SIZE_CANVAS = (1280, 720)  # (width, height) black canvas matching the 1280x720 camera frame
TEMPLATE_MATCH_MIN_COSINE = 0.9999
DEFAULT_OUTPUT = PROJECT_DIR / "results" / "identity" / "photos"
DEFAULT_BIOMETRIC = PROJECT_DIR / "data" / "identity" / "photos_eval"
DEFAULT_FROZEN = PROJECT_DIR / "configs" / "frozen" / "identity_photos.toml"


# ---------------------------------------------------------------------------
# Folder scan
# ---------------------------------------------------------------------------

@dataclass
class Person:
    name: str
    enrolled: bool
    enroll: list[tuple[Path, str]] = field(default_factory=list)   # (photo, pose)
    val: list[Path] = field(default_factory=list)
    test: list[tuple[Path, str]] = field(default_factory=list)     # (photo, condition)


def _photos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT)


def _label_of(photo: Path, base: Path) -> str:
    """Name of the first sub-folder under base, or "" for photos directly in base."""
    parts = photo.relative_to(base).parts
    return parts[0].strip().lower() if len(parts) > 1 else ""


def scan_photos(root: Path) -> list[Person]:
    """Read the folder layout and fail early with a message a volunteer coordinator can act on."""
    if not root.is_dir():
        raise ValueError(f"Photo folder not found: {root}")
    unsupported = sorted(p for p in root.rglob("*") if p.suffix.lower() in UNSUPPORTED_EXT)
    if unsupported:
        listed = "\n  ".join(p.relative_to(root).as_posix() for p in unsupported[:10])
        raise ValueError(f"Convert these HEIC/HEIF photos to JPG first:\n  {listed}")

    people: list[Person] = []
    seen: set[str] = set()
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        name = folder.name.strip()
        if not name or not name.isprintable() or name.casefold() == "unknown":
            raise ValueError(f"Folder name {folder.name!r} cannot be used as a person name.")
        if name.casefold() in seen:
            raise ValueError(f"Two folders use the name {name!r}.")
        seen.add(name.casefold())
        person = Person(name, enrolled=(folder / "enroll").is_dir())
        if person.enrolled:
            for photo in _photos(folder / "enroll"):
                label = _label_of(photo, folder / "enroll")
                person.enroll.append((photo, POSE_ALIASES.get(label, label or "unspecified")))
        if (folder / "val").is_dir():
            person.val = _photos(folder / "val")
        if (folder / "test").is_dir():
            person.test = [(p, _label_of(p, folder / "test") or "unspecified") for p in _photos(folder / "test")]
        if not (person.enroll or person.val or person.test):
            raise ValueError(f"{folder.name}: no photos in enroll/, val/ or test/.")
        people.append(person)

    enrolled = [p for p in people if p.enrolled]
    if not enrolled:
        raise ValueError("No enrolled person: add <Person>/enroll/ with at least 5 photos.")
    if len(enrolled) > MAX_ENROLLED:
        raise ValueError(f"At most {MAX_ENROLLED} people can be enrolled.")
    if not any(p.val for p in enrolled) or not any(p.val for p in people if not p.enrolled):
        raise ValueError("val/ needs photos of at least one enrolled and one unenrolled person.")
    if not any(p.test for p in people):
        raise ValueError("No test photos found.")
    check_duplicate_photos(root, people)
    return people


def check_duplicate_photos(root: Path, people: list[Person]) -> None:
    """Refuse byte-identical copies: one photo in enroll/, val/ and test/ at once would leak across sets.

    Only exact copies are detected; near-identical burst shots still need the volunteers to take
    val/ and test/ at another time or place, as the README asks.
    """
    seen: dict[str, Path] = {}
    clashes: list[str] = []
    for person in people:
        photos = [p for p, _ in person.enroll] + list(person.val) + [p for p, _ in person.test]
        for photo in photos:
            digest = hashlib.sha1(photo.read_bytes()).hexdigest()
            first = seen.setdefault(digest, photo)
            if first != photo:
                clashes.append(f"{first.relative_to(root).as_posix()} = {photo.relative_to(root).as_posix()}")
    if clashes:
        listed = "\n  ".join(clashes[:10])
        raise ValueError(f"These photos are identical copies; keep each photo in one folder only:\n  {listed}")


# ---------------------------------------------------------------------------
# Photo processing (same rules as identity_eval: gallery frames need one large face;
# probes need exactly one detected face)
# ---------------------------------------------------------------------------

def _read(photo: Path) -> np.ndarray:
    image = imread(photo)
    if image is None:
        raise ValueError(f"Cannot read photo {photo.name}.")
    return image


def _unaligned_embedding(image: np.ndarray, det, encoder) -> np.ndarray | None:
    """A1 baseline: square box crop resized to the ArcFace input, without landmark alignment."""
    crop = square_box_crop(image, det, INPUT_SIZE, expansion=1.0)
    if crop is None:
        return None
    vector = encoder.embed_crops([crop])[0]
    return None if vector is None else vector.astype(np.float32, copy=False)


def enrollment_embeddings(
    person: Person, detector, encoder,
) -> tuple[list[np.ndarray], list[str], dict[str, int], list[np.ndarray | None]]:
    """Aligned embeddings of the usable enrollment photos, their poses, skip counts, and the
    unaligned box-crop embedding of the same photos and detections (for the A1 ablation)."""
    embs: list[np.ndarray] = []
    poses: list[str] = []
    unaligned: list[np.ndarray | None] = []
    skipped = {"no_face": 0, "multiple_faces": 0, "small_face": 0, "embedding_failed": 0}
    for photo, pose in person.enroll:
        image = _read(photo)
        dets = detector.detect(image)
        issue = enrollment_face_issue(dets, require_large_face=True)
        if issue:
            skipped[issue] += 1
            continue
        vector = encoder.embed_crops(align_faces(image, dets))[0]
        if vector is None:
            skipped["embedding_failed"] += 1
            continue
        embs.append(vector.astype(np.float32, copy=False))
        poses.append(pose)
        unaligned.append(_unaligned_embedding(image, dets[0], encoder))
    return embs, poses, skipped, unaligned


def gallery_indices(poses: list[str]) -> list[int]:
    """Five enrollment photos for the main template: the mixed k=5 set when every pose exists,
    otherwise the first five usable photos (frontal first)."""
    _, mixed = select_diversity_indices(poses, k=ENROLLMENT_FRAMES)
    if mixed is not None:
        return mixed
    order = {"frontal": 0, "yaw": 1, "expression": 2}
    ranked = sorted(range(len(poses)), key=lambda i: (order.get(poses[i], 3), i))
    return ranked[:ENROLLMENT_FRAMES]


@dataclass
class ProbeRecord:
    expected: str | None
    subject_id: str
    split: str
    condition: str
    photo_index: int
    detected_faces: int
    status: str
    embedding: np.ndarray | None
    face_width_px: float | None
    image: np.ndarray | None  # kept only for face-size candidates
    unaligned: np.ndarray | None = None  # A1 box-crop embedding, val photos only


def probe_records(
    people: list[Person], split: str, detector, encoder, pseudonyms: dict[str, str],
) -> list[ProbeRecord]:
    records: list[ProbeRecord] = []
    for person in people:
        photos = person.val if split == "val" else [p for p, _ in person.test]
        conditions = ["unspecified"] * len(photos) if split == "val" else [c for _, c in person.test]
        for index, (photo, condition) in enumerate(zip(photos, conditions, strict=True)):
            image = _read(photo)
            dets = detector.detect(image)
            width, unaligned = None, None
            if not dets:
                status, vector = "no_face", None
            elif len(dets) > 1:
                status, vector = "multiple_faces", None
            else:
                vector = encoder.embed_faces(image, dets)[0]
                status = "valid" if vector is not None else "embedding_failed"
                width = float(dets[0].box[2] - dets[0].box[0])
                if split == "val" and vector is not None:
                    unaligned = _unaligned_embedding(image, dets[0], encoder)
            keep = (split == "test" and status == "valid" and width is not None
                    and width >= MIN_FACE_SIZE_WIDTH_PX and condition in ("frontal", "unspecified"))
            records.append(ProbeRecord(
                person.name if person.enrolled else None, pseudonyms[person.name], split, condition, index,
                len(dets), status, vector, width, image if keep else None, unaligned,
            ))
    return records


def _probes(records: list[ProbeRecord], snapshot: GallerySnapshot) -> tuple[list[Probe], dict[str, int]]:
    probes: list[Probe] = []
    failures = {"no_face": 0, "multiple_faces": 0, "embedding_failed": 0}
    for rec in records:
        if rec.status != "valid":
            failures[rec.status] += 1
            continue
        candidate, score = snapshot.match(rec.embedding)
        if candidate is None or score is None:
            failures["embedding_failed"] += 1
            continue
        probes.append(Probe(rec.expected, candidate, score))
    return probes, failures


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------

def evaluate_test(
    records: list[ProbeRecord], snapshot: GallerySnapshot, tau: float, pseudonyms: dict[str, str],
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, float | None]]]:
    probes: list[Probe] = []
    tagged: list[TaggedSample] = []
    failures = {"no_face": 0, "multiple_faces": 0, "embedding_failed": 0}
    by_subject: dict[str, list[Probe]] = {}
    rows: list[dict[str, object]] = []
    for rec in records:
        status, candidate, score, state, decision = rec.status, None, None, rec.status, None
        if status == "valid":
            candidate, score = snapshot.match(rec.embedding)
            if candidate is None or score is None:
                status = state = "embedding_failed"
            else:
                probe = Probe(rec.expected, candidate, score)
                probes.append(probe)
                tagged.append(TaggedSample(rec.condition, "valid", probe))
                by_subject.setdefault(rec.subject_id, []).append(probe)
                result = identify(candidate, score, tau, validated=True)
                state, decision = result.state, result.name
        if status != "valid":
            failures[status] += 1
            tagged.append(TaggedSample(rec.condition, status, None))
        rows.append({
            "subject_id": rec.subject_id,
            "role": "enrolled" if rec.expected is not None else "unenrolled",
            "condition": rec.condition,
            "photo_index": rec.photo_index,
            "detected_faces": rec.detected_faces,
            "status": status,
            "expected_id": pseudonymize(rec.expected, pseudonyms) or "",
            "candidate_id": pseudonymize(candidate, pseudonyms) or "",
            "score": score,
            "decision_state": state,
            "decision_id": pseudonymize(decision, pseudonyms) or "",
        })
    metrics = {
        "overall": evaluate_probes(probes, tau, failure_counts=failures),
        "by_condition": evaluate_by_condition(tagged, tau),
        "by_subject": {pid: evaluate_probes(p, tau) for pid, p in sorted(by_subject.items())},
    }
    return metrics, rows, compute_far_frr_curve(probes)


def enroll_count_study(
    embeddings: dict[str, list[np.ndarray]], poses: dict[str, list[str]], test: list[ProbeRecord],
    tau: float, *, seed: int, max_subsets: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    valid = [r for r in test if r.status == "valid" and r.embedding is not None]

    def run(snapshot: GallerySnapshot) -> dict[str, object]:
        probes = []
        for rec in valid:
            candidate, score = snapshot.match(rec.embedding)
            if candidate is not None and score is not None:
                probes.append(Probe(rec.expected, candidate, score))
        return evaluate_probes(probes, tau)

    counts = {name: len(embs) for name, embs in embeddings.items()}
    by_k: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    for k in DEFAULT_K_VALUES:
        values: dict[str, list[float]] = {"closed_set_rank1": [], "correct_identified": [], "far": [], "frr": []}
        subsets = sample_distinct_subsets(counts, k, max_subsets=max_subsets, seed=seed)
        for trial, subset in enumerate(subsets, start=1):
            ev = run(build_mean_snapshot({n: [embeddings[n][i] for i in idx] for n, idx in subset.items()}))
            for key in values:
                if ev[key]["rate"] is not None:
                    values[key].append(float(ev[key]["rate"]))
            rows.append({"k": k, "trial_index": trial, "rank1_rate": ev["closed_set_rank1"]["rate"],
                         "correct_id_rate": ev["correct_identified"]["rate"], "far": ev["far"]["rate"],
                         "frr": ev["frr"]["rate"]})
        by_k[str(k)] = {
            "k": k, "requested_max_subsets": max_subsets, "actual_subsets": len(subsets),
            "closed_set_rank1": _summarize_scalar(values["closed_set_rank1"]),
            "correct_identification_rate": _summarize_scalar(values["correct_identified"]),
            "far": _summarize_scalar(values["far"]),
            "frr": _summarize_scalar(values["frr"]),
        }

    diversity: dict[str, object] = {}
    picks = {name: select_diversity_indices(poses[name], k=ENROLLMENT_FRAMES) for name in embeddings}
    for key, slot, needed in (("frontal_only_k5", 0, "5 frontal photos"),
                              ("mixed_diversity_k5", 1, "frontal, yaw and smile photos")):
        missing = sorted(name for name, pair in picks.items() if pair[slot] is None)
        if missing:
            diversity[key] = {"available": False, "reason": f"{len(missing)} enrolled person(s) lack {needed}"}
        else:
            snapshot = build_mean_snapshot({n: [embeddings[n][i] for i in picks[n][slot]] for n in embeddings})
            diversity[key] = {"available": True, "metrics": run(snapshot)}
    return {"available_photos_by_subject": None, "by_k": by_k, "diversity_k5": diversity}, rows


def place_on_canvas(image: np.ndarray, size: tuple[int, int] = FACE_SIZE_CANVAS) -> np.ndarray:
    """Place image on a black (width, height) canvas: center-paste if smaller, center-crop if larger."""
    canvas_w, canvas_h = size
    h, w = image.shape[:2]
    canvas = np.zeros((canvas_h, canvas_w, *image.shape[2:]), dtype=image.dtype)
    if h <= canvas_h:
        src_y, dst_y, copy_h = 0, (canvas_h - h) // 2, h
    else:
        src_y, dst_y, copy_h = (h - canvas_h) // 2, 0, canvas_h
    if w <= canvas_w:
        src_x, dst_x, copy_w = 0, (canvas_w - w) // 2, w
    else:
        src_x, dst_x, copy_w = (w - canvas_w) // 2, 0, canvas_w
    canvas[dst_y:dst_y + copy_h, dst_x:dst_x + copy_w] = image[src_y:src_y + copy_h, src_x:src_x + copy_w]
    return canvas


def face_size_study(
    test: list[ProbeRecord], snapshot: GallerySnapshot, tau: float, detector, encoder, pseudonyms: dict[str, str],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    reserved = [r for r in test if r.image is not None]
    by_width: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    for target in DEFAULT_TARGET_WIDTHS:
        tally = dict.fromkeys(("detected", "no_face", "multiple_faces", "embedding_failed", "correct_identified",
                               "wrong_identity", "false_reject", "correct_rejected", "false_accept"), 0)
        enrolled_detected = 0
        for rec in reserved:
            resized, scale = resize_frame_to_target_face_width(rec.image, float(rec.face_width_px), float(target))
            image = place_on_canvas(resized, FACE_SIZE_CANVAS)
            dets = detector.detect(image)
            status, candidate, score, decision = "", None, None, None
            if not dets:
                status = "no_face"
            elif len(dets) > 1:
                status = "multiple_faces"
            else:
                tally["detected"] += 1
                vector = encoder.embed_faces(image, dets)[0]
                if vector is None:
                    status = "embedding_failed"
                else:
                    candidate, score = snapshot.match(vector)
                    decision = identify(candidate, score, tau, validated=True).name
                    if rec.expected is not None:
                        status = ("correct_identified" if decision == rec.expected
                                  else "false_reject" if decision is None else "wrong_identity")
                    else:
                        status = "correct_rejected" if decision is None else "false_accept"
            tally[status] += 1
            if status in ("correct_identified", "false_reject", "wrong_identity"):
                enrolled_detected += 1
            rows.append({"target_width_px": target, "scale": scale, "subject_id": rec.subject_id,
                         "role": "enrolled" if rec.expected is not None else "unenrolled",
                         "photo_index": rec.photo_index, "detected_faces": len(dets),
                         "candidate_id": pseudonymize(candidate, pseudonyms) or "", "score": score,
                         "decision_id": pseudonymize(decision, pseudonyms) or "", "status": status})
        enrolled = sum(1 for r in reserved if r.expected is not None)
        unenrolled = len(reserved) - enrolled

        def ratio(k: int, n: int) -> dict[str, object]:
            return {"k": k, "n": n, "rate": (k / n) if n else None, "fraction": f"{k}/{n}"}

        by_width[str(target)] = {
            "target_width_px": target, "total_photos": len(reserved),
            "enrolled_photos": enrolled, "unenrolled_photos": unenrolled,
            "detection_coverage": ratio(tally["detected"], len(reserved)),
            "failures": {k: tally[k] for k in ("no_face", "multiple_faces", "embedding_failed")},
            "correct_identification_rate": ratio(tally["correct_identified"], enrolled),
            "wrong_identity_rate": ratio(tally["wrong_identity"], enrolled),
            "false_reject_on_detected": ratio(tally["false_reject"], enrolled_detected),
            "correct_rejection_rate": ratio(tally["correct_rejected"], unenrolled),
            "false_accept_rate": ratio(tally["false_accept"], unenrolled),
        }
    return {
        "min_original_face_width_px": MIN_FACE_SIZE_WIDTH_PX,
        "canvas_px": list(FACE_SIZE_CANVAS),
        "by_target_width_px": by_width,
    }, rows


def align_ablation(
    unaligned_enroll: dict[str, list[np.ndarray | None]], picks: dict[str, list[int]],
    val: list[ProbeRecord], aligned_snapshot: GallerySnapshot, tau: float, pseudonyms: dict[str, str],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """A1: 5-point similarity alignment (the app's crop) vs a square box crop without alignment.

    Both branches use the same template photos, the same val photos and the same detections. Only
    val photos are used, so the test split stays reserved for the final evaluation.
    """
    templates: dict[str, list[np.ndarray]] = {}
    for name, idx in picks.items():
        vectors = [unaligned_enroll[name][i] for i in idx if unaligned_enroll[name][i] is not None]
        if not vectors:
            return {"available": False, "reason": f"{pseudonyms[name]} has no usable unaligned crop"}, []
        templates[name] = vectors
    unaligned_snapshot = build_mean_snapshot(templates, encoder_id="a1_unaligned_box")

    probes: dict[str, list[Probe]] = {"aligned": [], "unaligned": []}
    correct_sims: dict[str, list[float]] = {"aligned": [], "unaligned": []}
    deltas: list[float] = []
    failures = {"not_valid": 0, "unaligned_embedding_failed": 0, "match_failed": 0}
    rows: list[dict[str, object]] = []
    for rec in val:
        if rec.status != "valid" or rec.embedding is None:
            failures["not_valid"] += 1
            continue
        if rec.unaligned is None:
            failures["unaligned_embedding_failed"] += 1
            continue
        matches = {"aligned": aligned_snapshot.match(rec.embedding),
                   "unaligned": unaligned_snapshot.match(rec.unaligned)}
        if any(candidate is None or score is None for candidate, score in matches.values()):
            failures["match_failed"] += 1
            continue
        for branch, (candidate, score) in matches.items():
            probes[branch].append(Probe(rec.expected, candidate, score))
            if rec.expected is not None and candidate == rec.expected:
                correct_sims[branch].append(score)
        (cand_a, score_a), (cand_u, score_u) = matches["aligned"], matches["unaligned"]
        if rec.expected is not None and cand_a == rec.expected and cand_u == rec.expected:
            deltas.append(score_a - score_u)
        rows.append({
            "subject_id": rec.subject_id, "role": "enrolled" if rec.expected is not None else "unenrolled",
            "photo_index": rec.photo_index, "expected_id": pseudonymize(rec.expected, pseudonyms) or "",
            "aligned_candidate_id": pseudonymize(cand_a, pseudonyms), "aligned_score": score_a,
            "unaligned_candidate_id": pseudonymize(cand_u, pseudonyms), "unaligned_score": score_u,
        })

    def summary(branch: str) -> dict[str, object]:
        items = probes[branch]
        enrolled = [p for p in items if p.expected is not None]
        info: dict[str, object] = {
            "valid_probes": len(items),
            "valid_enrolled_probes": len(enrolled),
            "closed_set_rank1": ratio_entry(sum(p.expected == p.candidate for p in enrolled), len(enrolled)),
            "correct_match_similarity": _summarize_scalar(correct_sims[branch]),
            "at_app_tau": evaluate_probes(items, tau),
        }
        try:
            own = choose_threshold(items)
            info["own_val_fit"] = {"available": True, "tau": own.tau, "b": own.b, "c": own.c,
                                   "metrics": evaluate_probes(items, own.tau)}
        except ValueError as exc:
            info["own_val_fit"] = {"available": False, "reason": str(exc)}
        return info

    metrics = {
        "available": True,
        "probe_split": "val",
        "note": ("Same template photos, val photos and detections in both branches. at_app_tau uses the tau "
                 "fitted on the aligned val probes, which favours the aligned branch; own_val_fit refits "
                 "tau = (b + c) / 2 on each branch's own val probes."),
        "template_photos_by_subject": {pseudonyms[n]: len(v) for n, v in sorted(templates.items())},
        "failures": failures,
        "aligned_5pt": summary("aligned"),
        "unaligned_box": summary("unaligned"),
        "paired_correct_similarity_delta_aligned_minus_unaligned": _summarize_scalar(deltas),
    }
    return metrics, rows


# ---------------------------------------------------------------------------
# Writing the app gallery and threshold
# ---------------------------------------------------------------------------

def apply_to_app(
    settings, gallery_embeddings: dict[str, list[np.ndarray]], fit: ThresholdFit, expected: GallerySnapshot,
    *, replace_gallery: bool,
) -> GallerySnapshot:
    encoder_id, config_id = settings.identities()
    gallery = Gallery(settings.gallery)
    existing = gallery.snapshot()
    require_compatible_gallery(existing, encoder_id)
    foreign = sorted(set(existing.names) - set(gallery_embeddings))
    if foreign and not replace_gallery:
        raise ValueError(
            f"The app gallery holds {len(foreign)} other template(s). Pass --replace-gallery to clear it, "
            "so the system tests use exactly the evaluated people."
        )
    if replace_gallery:
        gallery.clear()
    for name, embs in sorted(gallery_embeddings.items()):
        gallery.enroll(name, embs, encoder_id, replace=True)
    snapshot = gallery.snapshot()
    for name in expected.names:
        stored = snapshot.vectors[snapshot.names.index(name)].astype(np.float64)
        built = expected.vectors[expected.names.index(name)].astype(np.float64)
        if float(stored @ built) < TEMPLATE_MATCH_MIN_COSINE:
            raise RuntimeError("A stored template differs from the evaluated one; the gallery was not trusted.")
    save_calibration(settings.path, snapshot.version, config_id, fit)
    return snapshot


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> int:
    people = scan_photos(args.photos.resolve())
    enrolled_names = [p.name for p in people if p.enrolled]
    unenrolled_labels = [p.name for p in people if not p.enrolled]
    raw_names = enrolled_names + unenrolled_labels
    pseudonyms = build_pseudonym_map(enrolled_names, unenrolled_labels)
    _save_pseudonyms(args.biometric_dir, pseudonyms)

    settings = load_settings(args.config, device=args.device)
    encoder_id, config_id = settings.identities()
    if args.apply and not args.replace_gallery:
        # Check before the slow part, so a refused --apply fails at once.
        foreign = set(Gallery(settings.gallery).snapshot().names) - set(enrolled_names)
        if foreign:
            raise ValueError(
                f"The app gallery holds {len(foreign)} other template(s). Pass --replace-gallery to clear it, "
                "so the system tests use exactly the evaluated people."
            )
    detector, encoder = open_models(settings)

    # 1. Templates from enrollment photos.
    all_embs: dict[str, list[np.ndarray]] = {}
    all_poses: dict[str, list[str]] = {}
    all_unaligned: dict[str, list[np.ndarray | None]] = {}
    all_picks: dict[str, list[int]] = {}
    gallery_embs: dict[str, list[np.ndarray]] = {}
    enroll_summary: dict[str, object] = {}
    for person in (p for p in people if p.enrolled):
        embs, poses, skipped, unaligned = enrollment_embeddings(person, detector, encoder)
        pid = pseudonyms[person.name]
        if len(embs) < ENROLLMENT_FRAMES:
            raise ValueError(
                f"{pid}: only {len(embs)} of {len(person.enroll)} enrollment photos show exactly one large face; "
                f"{ENROLLMENT_FRAMES} are needed (skipped: {skipped})."
            )
        picks = gallery_indices(poses)
        all_embs[person.name], all_poses[person.name] = embs, poses
        all_unaligned[person.name], all_picks[person.name] = unaligned, picks
        gallery_embs[person.name] = [embs[i] for i in picks]
        enroll_summary[pid] = {
            "photos": len(person.enroll), "usable": len(embs), "skipped": skipped,
            "pose_counts": {pose: poses.count(pose) for pose in sorted(set(poses))},
            "template_poses": [poses[i] for i in picks],
        }
    snapshot = build_mean_snapshot(gallery_embs, encoder_id)

    # 2. tau from val photos only.
    val = probe_records(people, "val", detector, encoder, pseudonyms)
    val_probes, val_failures = _probes(val, snapshot)
    fit_metrics: dict[str, object] = {
        "val_photos": len(val), "valid_probes": len(val_probes), "failures": val_failures,
        "enrolled_people": sum(1 for p in people if p.enrolled and p.val),
        "unenrolled_people": sum(1 for p in people if not p.enrolled and p.val),
    }
    try:
        fit = choose_threshold(val_probes)
    except ValueError as exc:
        fit_metrics.update(status="unavailable", reason=str(exc))
        _write_deidentified_json(args.output / "fit_threshold" / "metrics.json", fit_metrics, raw_names)
        print(f"Cannot fit the threshold on the val photos: {exc}", file=sys.stderr)
        return 1
    fit_metrics.update(status="fitted", tau=fit.tau, b=fit.b, c=fit.c)

    # 3. Test at the fixed tau.
    test = probe_records(people, "test", detector, encoder, pseudonyms)
    test_metrics, test_rows, curve = evaluate_test(test, snapshot, fit.tau, pseudonyms)

    # 4. Number and diversity of enrollment photos.
    count_metrics, count_rows = enroll_count_study(
        all_embs, all_poses, test, fit.tau, seed=args.seed, max_subsets=args.max_subsets,
    )
    count_metrics["available_photos_by_subject"] = {pseudonyms[n]: len(e) for n, e in all_embs.items()}

    # 5. Face size.
    size_metrics, size_rows = face_size_study(test, snapshot, fit.tau, detector, encoder, pseudonyms)

    # 6. A1 alignment ablation on val photos.
    a1_metrics, a1_rows = align_ablation(all_unaligned, all_picks, val, snapshot, fit.tau, pseudonyms)

    common = {
        "photos_root": args.photos.name, "identity_config_id": config_id, "encoder_id": encoder_id,
        "detector": {"name": detector.name, "input_size": settings.input_size,
                     "score_thresh": settings.score_thresh, "nms_thresh": settings.nms_thresh},
        "operating_point": {"tau": fit.tau, "b": fit.b, "c": fit.c, "source": "val photos"},
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    out = args.output
    _write_deidentified_json(out / "fit_threshold" / "metrics.json", {**common, **fit_metrics}, raw_names)
    _write_deidentified_json(out / "enroll" / "metrics.json", {**common, "identities": enroll_summary}, raw_names)
    _write_deidentified_json(out / "evaluate" / "metrics.json", {**common, **test_metrics}, raw_names)
    _write_csv(out / "evaluate" / "probes.csv", test_rows, list(test_rows[0]) if test_rows else ["subject_id"])
    _plot_far_frr_curve(
        curve, fit.tau, out / "evaluate" / "far_frr_curve.png",
        title="Test photos: FAR / FRR vs tau", tau_label="tau fitted on validation photos",
    )
    _write_deidentified_json(out / "enroll_count" / "metrics.json", {**common, **count_metrics}, raw_names)
    _write_csv(out / "enroll_count" / "subsets.csv", count_rows,
               ["k", "trial_index", "rank1_rate", "correct_id_rate", "far", "frr"])
    _plot_enroll_count(count_metrics["by_k"], out / "enroll_count" / "enroll_count.png")
    _write_deidentified_json(out / "face_size" / "metrics.json", {**common, **size_metrics}, raw_names)
    if size_rows:
        _write_csv(out / "face_size" / "probes.csv", size_rows, list(size_rows[0]))
        _plot_face_size(size_metrics["by_target_width_px"], out / "face_size" / "face_size.png")
    _write_deidentified_json(out / "align_ablation" / "metrics.json", {**common, **a1_metrics}, raw_names)
    _write_csv(out / "align_ablation" / "probes.csv", a1_rows,
               ["subject_id", "role", "photo_index", "expected_id", "aligned_candidate_id", "aligned_score",
                "unaligned_candidate_id", "unaligned_score"])

    overall = test_metrics["overall"]
    print(f"tau = {fit.tau:.4f} (b = {fit.b:.4f}, c = {fit.c:.4f}) from {len(val_probes)} val probes")
    print(f"Test: Rank-1 {overall['closed_set_rank1']['fraction']}, correct {overall['correct_identified']['fraction']}, "
          f"FRR {overall['frr']['fraction']}, FAR {overall['far']['fraction']}")
    if a1_metrics.get("available"):
        print(f"A1 (val): Rank-1 aligned {a1_metrics['aligned_5pt']['closed_set_rank1']['fraction']}, "
              f"unaligned {a1_metrics['unaligned_box']['closed_set_rank1']['fraction']}")
    else:
        print(f"A1 not run: {a1_metrics['reason']}")
    print(f"Results (pseudonymised) -> {out}")

    if args.apply:
        stored = apply_to_app(settings, gallery_embs, fit, snapshot, replace_gallery=args.replace_gallery)
        _write_frozen_toml(args.frozen, {
            "tau": float(fit.tau), "b": float(fit.b), "c": float(fit.c),
            "gallery_version": stored.version, "gallery_size": len(stored.names),
            "identity_config_id": config_id, "encoder_id": encoder_id, "source": "phone photos (val split)",
            "detector": settings.detector, "detector_input_size": settings.input_size,
            "created_at": common["created_at"],
        }, header=FROZEN_HEADER_PHOTOS)
        print(f"App gallery ({len(stored.names)} people) and tau written; frozen record -> {args.frozen}")
    else:
        print("Dry run: the app gallery and threshold were not changed. Add --apply to use them in the app.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path, help="folder with one sub-folder per person")
    parser.add_argument("--apply", action="store_true", help="write the gallery and tau into the app")
    parser.add_argument("--replace-gallery", action="store_true", help="with --apply, clear other templates first")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--biometric-dir", type=Path, default=DEFAULT_BIOMETRIC,
                        help="local folder for the name-to-pseudonym map (never commit)")
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-subsets", type=int, default=DEFAULT_MAX_SUBSETS)
    args = parser.parse_args(argv)
    if args.replace_gallery and not args.apply:
        parser.error("--replace-gallery only makes sense with --apply.")
    return args


def main(argv: list[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
