"""Build fixed offline SCRFD-10G/640 224x224 aligned caches for UTKFace, AffectNet, and BTFER."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import tomllib
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from tqdm import tqdm

from src.alignment import ALIGNMENT_VERSION, align_face, similarity_matrix
from src.app_config import ATTRIBUTE_CROP_CONFIG, load_tight_crop_padding
from src.data.face_inputs import TIGHT_CROP_ADAPTATION, detect_single, detection_state
from src.detection import build_detector, detector_model_path
from src.video import imwrite

PROJECT_DIR = Path(__file__).resolve().parents[1]
ALIGNED_SIZE = 224
ALIGNED_MARGIN = 0.25
JPEG_QUALITY = 98


def compute_yaw_proxy(landmarks: np.ndarray | None) -> float | None:
    """Scale- and roll-invariant 5-point yaw proxy: |proj(nose on eye line) - 0.5|."""
    if landmarks is None or not np.isfinite(landmarks).all():
        return None
    left_eye, right_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    eye_vec = right_eye - left_eye
    denom = float(np.dot(eye_vec, eye_vec))
    if denom <= 1e-6:
        return None
    t = float(np.dot(nose - left_eye, eye_vec) / denom)
    return abs(t - 0.5)


def compute_imaging_stats(crop_bgr: np.ndarray, box: np.ndarray, landmarks: np.ndarray | None) -> dict[str, float | None]:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return {
        "face_height_px": float(box[3] - box[1]),
        "crop_brightness": float(np.mean(gray)),
        "laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "yaw_proxy": compute_yaw_proxy(landmarks),
    }


def align_with_border(image: np.ndarray, landmarks: np.ndarray, *, border_mode: str = "constant") -> np.ndarray:
    if border_mode == "constant":
        return align_face(image, landmarks, size=ALIGNED_SIZE, margin=ALIGNED_MARGIN)
    matrix = similarity_matrix(landmarks, ALIGNED_SIZE, ALIGNED_MARGIN)
    return cv2.warpAffine(image, matrix, (ALIGNED_SIZE, ALIGNED_SIZE), borderMode=cv2.BORDER_REPLICATE)


def read_verified_bgr(path: Path, expected_sha1: str) -> np.ndarray | None:
    raw = path.read_bytes()
    if expected_sha1 and hashlib.sha1(raw).hexdigest() != expected_sha1.lower():
        raise ValueError(f"SHA1 mismatch for {path}")
    if not raw:
        return None
    try:
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        # Fallback to Pillow for huge or slightly truncated JPEGs
        import io
        from PIL import Image, ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        gc.collect()
        try:
            with Image.open(io.BytesIO(raw)) as pil_im:
                rgb = np.asarray(pil_im.convert("RGB"), dtype=np.uint8)
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    return img


def save_jpeg(path: Path, bgr: np.ndarray) -> None:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG: {path}")
    buf.tofile(str(path))


def build_cache_for_dataset(
    name: str,
    manifest_path: Path,
    data_root: Path,
    cache_dir: Path,
    detector,
    *,
    padding_ratio: float,
    allow_fallback: bool,
    compute_conditions: bool,
    border_mode: str = "constant",
) -> dict[str, object]:
    log = logging.getLogger("cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = cache_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty manifest: {manifest_path}")

    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    state_by_split: dict[str, Counter] = {}
    fallback_by_split: Counter = Counter()
    black_fracs: list[float] = []
    t0 = perf_counter()

    base_fields = list(rows[0].keys())
    extra_fields = [
        "detection_state", "raw_face_count", "fallback", "crop_path", "det_score",
        "x1", "y1", "x2", "y2", "black_border_frac",
        *(f"kp{k}" for k in range(10)),
    ]
    if compute_conditions:
        extra_fields.extend(["face_height_px", "crop_brightness", "laplacian_var", "yaw_proxy"])
    fieldnames = ["sample_id", *base_fields, *extra_fields]

    index_path = cache_dir / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(tqdm(rows, desc=f"cache:{name}", unit="img")):
            split = row["split"]
            state_by_split.setdefault(split, Counter())
            src_path = data_root / Path(row["path"])
            img = read_verified_bgr(src_path, row.get("sha1", ""))
            if img is None:
                state = "unreadable"
                face = None
                raw_count = 0
            else:
                face, raw_count = detect_single(img, detector, padding_ratio=padding_ratio)
                state = detection_state(face, raw_count)

            state_by_split[split][state] += 1
            crop_rel = ""
            fallback_used = 0
            box_vals = ["", "", "", ""]
            det_score = ""
            kps_vals = [""] * 10
            black_frac = ""
            cond_vals = {"face_height_px": "", "crop_brightness": "", "laplacian_var": "", "yaw_proxy": ""}

            if state == "matched" and face is not None and face.landmarks is not None and np.isfinite(face.landmarks).all():
                try:
                    crop = align_with_border(img, face.landmarks, border_mode=border_mode)
                except (ValueError, np.linalg.LinAlgError):
                    crop = None
                if crop is not None:
                    crop_name = f"{idx:06d}.jpg"
                    save_jpeg(crops_dir / crop_name, crop)
                    crop_rel = f"crops/{crop_name}"
                    box_vals = [f"{float(v):.4f}" for v in face.box]
                    det_score = f"{float(face.score):.6f}"
                    kps_vals = [f"{float(v):.4f}" for v in face.landmarks.reshape(-1)]
                    bf = float(np.mean(np.all(crop == 0, axis=2)))
                    black_frac = f"{bf:.6f}"
                    black_fracs.append(bf)
                    if compute_conditions:
                        stats = compute_imaging_stats(crop, face.box, face.landmarks)
                        cond_vals = {
                            k: "" if v is None else f"{v:.6f}" for k, v in stats.items()
                        }
                    del crop
            elif allow_fallback and img is not None:
                # Offline fallback for tight-cropped single-face expression datasets only.
                fallback_crop = cv2.resize(img, (ALIGNED_SIZE, ALIGNED_SIZE), interpolation=cv2.INTER_LINEAR)
                crop_name = f"{idx:06d}_fb.jpg"
                save_jpeg(crops_dir / crop_name, fallback_crop)
                crop_rel = f"crops/{crop_name}"
                fallback_used = 1
                fallback_by_split[split] += 1
                del fallback_crop

            del img
            out_row: dict[str, object] = {
                "sample_id": idx,
                **row,
                "detection_state": state,
                "raw_face_count": raw_count,
                "fallback": fallback_used,
                "crop_path": crop_rel,
                "det_score": det_score,
                "x1": box_vals[0], "y1": box_vals[1], "x2": box_vals[2], "y2": box_vals[3],
                "black_border_frac": black_frac,
            }
            for k_idx, val in enumerate(kps_vals):
                out_row[f"kp{k_idx}"] = val
            if compute_conditions:
                out_row.update(cond_vals)
            writer.writerow(out_row)
            if (idx + 1) % 500 == 0:
                out_f.flush()
                gc.collect()

    elapsed = perf_counter() - t0

    meta = {
        "dataset": name,
        "manifest": str(manifest_path.relative_to(PROJECT_DIR)),
        "manifest_sha256": manifest_sha256,
        "detector": {
            "name": detector.name,
            "weights": detector_model_path(detector.name).name,
            "input_size": detector.input_size,
            "score_thresh": detector.score_thresh,
            "nms_thresh": detector.nms_thresh,
            "device": detector.device,
        },
        "alignment": {
            "version": ALIGNMENT_VERSION,
            "size": ALIGNED_SIZE,
            "margin": ALIGNED_MARGIN,
            "border_mode": border_mode,
            "jpeg_quality": JPEG_QUALITY,
        },
        "input_adaptation": TIGHT_CROP_ADAPTATION if padding_ratio > 0 else "raw",
        "padding_ratio": padding_ratio,
        "allow_fallback": allow_fallback,
        "total_samples": len(rows),
        "states_by_split": {s: dict(c) for s, c in state_by_split.items()},
        "fallback_by_split": dict(fallback_by_split),
        "black_border_frac_mean": float(np.mean(black_fracs)) if black_fracs else None,
        "black_border_frac_p95": float(np.percentile(black_fracs, 95)) if black_fracs else None,
        "elapsed_s": elapsed,
    }
    (cache_dir / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info(
        "Built %s cache (%d samples, %.1fs): states=%s, fallbacks=%s, black_frac_mean=%s",
        name, len(rows), elapsed, meta["states_by_split"], meta["fallback_by_split"],
        f"{meta['black_border_frac_mean']:.4f}" if meta["black_border_frac_mean"] is not None else "N/A",
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["utkface", "affectnet", "btfer"],
                        default=["utkface", "affectnet", "btfer"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--border-mode", choices=["constant", "replicate"], default="constant")
    parser.add_argument("--suffix", default="", help="optional cache folder suffix (e.g. _rep)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    crop_cfg = tomllib.loads(ATTRIBUTE_CROP_CONFIG.read_text(encoding="utf-8"))
    det_cfg = crop_cfg["detection"]
    pad_ratio = load_tight_crop_padding(ATTRIBUTE_CROP_CONFIG)

    detector = build_detector(
        det_cfg["model"],
        score_thresh=float(det_cfg["score_thresh"]),
        nms_thresh=float(det_cfg["nms_thresh"]),
        input_size=int(det_cfg["input_size"]),
        device=args.device,
    )

    specs = {
        "utkface": (
            PROJECT_DIR / "results/splits/utkface.csv",
            PROJECT_DIR / "data/utkface",
            PROJECT_DIR / f"data/cache/utkface_224{args.suffix}",
            0.0, False, True,
        ),
        "affectnet": (
            PROJECT_DIR / "results/splits/affectnet.csv",
            PROJECT_DIR / "data/affectnet",
            PROJECT_DIR / f"data/cache/affectnet_224{args.suffix}",
            pad_ratio, True, False,
        ),
        "btfer": (
            PROJECT_DIR / "results/splits/btfer.csv",
            PROJECT_DIR / "data/btfer",
            PROJECT_DIR / f"data/cache/btfer_224{args.suffix}",
            pad_ratio, True, False,
        ),
    }

    for ds in args.datasets:
        manifest, root, out_dir, pad, fb, conds = specs[ds]
        build_cache_for_dataset(
            ds, manifest, root, out_dir, detector,
            padding_ratio=pad, allow_fallback=fb, compute_conditions=conds, border_mode=args.border_mode,
        )


if __name__ == "__main__":
    main()
