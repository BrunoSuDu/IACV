"""Convert RAIVD (original images only) to a single-class YOLO dataset split by roundabout.

The split is by physical roundabout (`id_roundabout`), never by image: frames of one scene
are near-duplicates, so an image-level split would put almost the same picture in train and
test. Holding out whole roundabouts measures what we need for the course videos, which show
roundabouts the detector has never seen.

Images are resized to 1280 px wide (labels are normalised, so they are unaffected). This
keeps every evaluation size we use (640, 960, 1280) at or below the stored resolution while
making JPEG decoding in the training loader about 2x cheaper.

    python tools/prepare_raivd.py
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "datasets" / "RAIVD"
DST = ROOT / "data" / "datasets" / "raivd_yolo"

# Roundabout ids (see roundabouts.csv). Test: one standard 120 m roundabout with trucks and
# buses (7) and the only zoomed sequence (2, effective 60 m, larger vehicles, hard shadows).
# Val (training curves only, not used to pick a checkpoint): roundabout 8.
SPLITS = {"train": [1, 3, 4, 5, 6], "val": [8], "test": [2, 7]}
# Keep every k-th frame of each scene: consecutive RAIVD frames are near-duplicates.
STRIDE = {"train": 2, "val": 2, "test": 1}
WIDTH = 1280
IMG_W, IMG_H = 1920, 1080


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(SRC / "data.csv")
    d = d[d.image_name.str.startswith("original/")].copy()
    d["scene"] = d.image_name.str.extract(r"imgs/(\d{5})_")[0].astype(int)
    d["frame"] = d.image_name.str.extract(r"_frame(\d+)_")[0].astype(int)
    r = pd.read_csv(SRC / "roundabouts.csv", skipinitialspace=True)
    r.columns = [c.strip() for c in r.columns]
    d = d.merge(r[["scene", "id_roundabout"]], on="scene", how="left")
    if d.id_roundabout.isna().any():
        raise ValueError("scene without roundabout id")
    return d, r


def yolo_lines(rows: pd.DataFrame) -> list[str]:
    rows = rows.dropna(subset=["class_name"])
    if rows.empty:
        return []
    b = rows[["x_min", "y_min", "x_max", "y_max"]].to_numpy(float, copy=True)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, IMG_W)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, IMG_H)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    keep = (w > 1) & (h > 1)
    b, w, h = b[keep], w[keep], h[keep]
    cx, cy = (b[:, 0] + b[:, 2]) / 2 / IMG_W, (b[:, 1] + b[:, 3]) / 2 / IMG_H
    return [f"0 {x:.6f} {y:.6f} {ww / IMG_W:.6f} {hh / IMG_H:.6f}" for x, y, ww, hh in zip(cx, cy, w, h)]


def resize_one(job: tuple[str, str]) -> bool:
    src, dst = job
    if Path(dst).exists():
        return True
    img = cv2.imread(src)
    if img is None or img.shape[:2] != (IMG_H, IMG_W):
        return False
    img = cv2.resize(img, (WIDTH, round(IMG_H * WIDTH / IMG_W)), interpolation=cv2.INTER_AREA)
    return cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    d, _ = load_tables()
    jobs, summary = [], {}
    for split, ids in SPLITS.items():
        img_dir, lab_dir = DST / "images" / split, DST / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        part = d[d.id_roundabout.isin(ids)]
        frames = part[["image_name", "scene", "frame", "id_roundabout"]].drop_duplicates("image_name")
        frames = frames.sort_values(["scene", "frame"])
        rank = frames.groupby("scene").cumcount()
        frames = frames[rank % STRIDE[split] == 0]
        groups = part.groupby("image_name")
        n_boxes = 0
        for name in frames.image_name:
            base = Path(name).stem
            lines = yolo_lines(groups.get_group(name))
            n_boxes += len(lines)
            (lab_dir / f"{base}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            jobs.append((str(SRC / name), str(img_dir / f"{base}.jpg")))
        per_rb = frames.groupby("id_roundabout").size().to_dict()
        summary[split] = {"roundabouts": ids, "stride": STRIDE[split], "images": len(frames),
                          "boxes": n_boxes, "images_per_roundabout": {int(k): int(v) for k, v in per_rb.items()}}
        print(f"{split}: {len(frames)} images, {n_boxes} boxes, roundabouts {ids}")

    with ProcessPoolExecutor(args.workers) as ex:
        ok = list(ex.map(resize_one, jobs, chunksize=32))
    if not all(ok):
        bad = [j[0] for j, o in zip(jobs, ok) if not o]
        print(f"failed to convert {len(bad)} images, e.g. {bad[:3]}", file=sys.stderr)
        return 1

    yaml = DST / "raivd.yaml"
    yaml.write_text(
        f"path: {DST.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: vehicle\n"
    )
    (DST / "split.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {yaml}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
