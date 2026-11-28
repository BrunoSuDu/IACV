"""WIDER FACE validation dataset loader using the official MAT annotations."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_WIDER_ROOT = PROJECT_DIR / "data" / "widerface"


@dataclass(frozen=True)
class WiderImage:
    event: str
    stem: str
    path: Path
    boxes: np.ndarray          # (M, 4) float64 in (x, y, w, h)
    blur: np.ndarray           # (M,) int: 0=clear, 1=normal, 2=heavy
    expression: np.ndarray     # (M,) int: 0=typical, 1=exaggerated
    illumination: np.ndarray   # (M,) int: 0=normal, 1=extreme
    invalid: np.ndarray        # (M,) int: 0=valid, 1=invalid
    occlusion: np.ndarray      # (M,) int: 0=none, 1=partial, 2=heavy
    pose: np.ndarray           # (M,) int: 0=typical, 1=atypical
    easy_idx: np.ndarray       # 0-based indices into boxes
    medium_idx: np.ndarray     # 0-based indices into boxes
    hard_idx: np.ndarray       # 0-based indices into boxes

    def difficulty_mask(self, difficulty: str) -> np.ndarray:
        """Boolean mask of valid GT boxes for 'easy', 'medium', 'hard', or 'valid' (invalid==0)."""
        n = len(self.boxes)
        if difficulty == "valid":
            return self.invalid == 0
        idx = {"easy": self.easy_idx, "medium": self.medium_idx, "hard": self.hard_idx}[difficulty]
        mask = np.zeros(n, dtype=bool)
        if len(idx):
            mask[idx] = True
        return mask


def _unpack_1based_indices(cell: np.ndarray) -> np.ndarray:
    arr = np.asarray(cell).reshape(-1)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    return arr.astype(np.int64) - 1


def wider_mat_paths(root: Path = DEFAULT_WIDER_ROOT) -> dict[str, Path]:
    paths = {
        "base": root / "wider_face_split" / "wider_face_val.mat",
        "easy": root / "ground_truth" / "wider_easy_val.mat",
        "medium": root / "ground_truth" / "wider_medium_val.mat",
        "hard": root / "ground_truth" / "wider_hard_val.mat",
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing WIDER FACE MAT file(s): {', '.join(missing)}")
    return paths


def prepare_reference_gt_dir(target_dir: Path, root: Path = DEFAULT_WIDER_ROOT) -> Path:
    """Place all four WIDER val MAT files into one directory for widerface_ref.wider_evaluation."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in wider_mat_paths(root).values():
        dst = target_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
    return target_dir


def load_wider_val(root: Path = DEFAULT_WIDER_ROOT) -> list[WiderImage]:
    """Load all 3,226 WIDER FACE validation images, boxes, attributes, and difficulty indices."""
    images_dir = root / "WIDER_val" / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"WIDER_val images directory not found: {images_dir}")

    mats = {key: loadmat(str(path)) for key, path in wider_mat_paths(root).items()}
    base = mats["base"]
    event_list = base["event_list"]
    file_list = base["file_list"]
    facebox_list = base["face_bbx_list"]

    easy_gt = mats["easy"]["gt_list"]
    medium_gt = mats["medium"]["gt_list"]
    hard_gt = mats["hard"]["gt_list"]

    records: list[WiderImage] = []
    for i in range(len(event_list)):
        event = str(event_list[i][0][0])
        files = file_list[i][0]
        boxes_ev = facebox_list[i][0]
        for key in ("easy", "medium", "hard"):
            if str(mats[key]["event_list"][i][0][0]) != event:
                raise ValueError(f"Event mismatch in {key} MAT at index {i}: {event}")

        for j in range(len(files)):
            stem = str(files[j][0][0])
            raw_boxes = np.asarray(boxes_ev[j][0], dtype=np.float64)
            boxes = raw_boxes.reshape(-1, 4) if raw_boxes.size else np.empty((0, 4), dtype=np.float64)
            records.append(
                WiderImage(
                    event=event,
                    stem=stem,
                    path=images_dir / event / f"{stem}.jpg",
                    boxes=boxes,
                    blur=np.asarray(base["blur_label_list"][i][0][j][0], dtype=np.int64).reshape(-1),
                    expression=np.asarray(base["expression_label_list"][i][0][j][0], dtype=np.int64).reshape(-1),
                    illumination=np.asarray(base["illumination_label_list"][i][0][j][0], dtype=np.int64).reshape(-1),
                    invalid=np.asarray(base["invalid_label_list"][i][0][j][0], dtype=np.int64).reshape(-1),
                    occlusion=np.asarray(base["occlusion_label_list"][i][0][j][0], dtype=np.int64).reshape(-1),
                    pose=np.asarray(base["pose_label_list"][i][0][j][0], dtype=np.int64).reshape(-1),
                    easy_idx=_unpack_1based_indices(easy_gt[i][0][j][0]),
                    medium_idx=_unpack_1based_indices(medium_gt[i][0][j][0]),
                    hard_idx=_unpack_1based_indices(hard_gt[i][0][j][0]),
                )
            )
    return records
