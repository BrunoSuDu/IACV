"""Build BORDER_REPLICATE 224x224 cache for AffectNet directly from cached SCRFD landmarks (no re-detection)."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from tqdm import tqdm

from experiments.build_attribute_caches import ALIGNED_SIZE, align_with_border, save_jpeg
from src.video import imread

PROJECT_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    src_cache = PROJECT_DIR / "data/cache/affectnet_224"
    dst_cache = PROJECT_DIR / "data/cache/affectnet_224_rep"
    data_root = PROJECT_DIR / "data/affectnet"
    (dst_cache / "crops").mkdir(parents=True, exist_ok=True)

    with (src_cache / "index.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    t0 = perf_counter()
    for row in tqdm(rows, desc="cache:affectnet_rep", unit="img"):
        if not row["crop_path"]:
            continue
        dst_path = dst_cache / row["crop_path"]
        img = imread(data_root / Path(row["path"]))
        if img is None:
            continue
        if row["detection_state"] == "matched" and row["kp0"]:
            kps = np.array([float(row[f"kp{i}"]) for i in range(10)], dtype=np.float32).reshape(5, 2)
            crop = align_with_border(img, kps, border_mode="replicate")
        else:
            crop = cv2.resize(img, (ALIGNED_SIZE, ALIGNED_SIZE), interpolation=cv2.INTER_LINEAR)
        save_jpeg(dst_path, crop)

    shutil.copy2(src_cache / "index.csv", dst_cache / "index.csv")
    print(f"Built affectnet_224_rep in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
