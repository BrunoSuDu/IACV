"""Score detectors on the held-out RAIVD roundabouts, overall and per roundabout.

    python experiments/t2_eval_raivd.py --weights models/yolo26s.pt models/yolo11s.pt --imgsz 640 960 1280

Predictions use conf=0.001 (needed for AP); P/R/F1 and the count error use --op-conf.
Rows are merged into results/T2/raivd_eval.csv keyed by (model, imgsz, subset), so runs for
different models can be added one at a time.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.det_eval import DetectionScorer  # noqa: E402
from roundabout.detect import Detector  # noqa: E402

DATA = ROOT / "data" / "datasets" / "raivd_yolo"
RAIVD = ROOT / "data" / "datasets" / "RAIVD"
OUT = ROOT / "results" / "T2" / "raivd_eval.csv"
# What each held-out roundabout represents (see roundabouts.csv and tools/prepare_raivd.py).
SUBSET_NAMES = {2: "rb2_zoom60m", 7: "rb7_120m", 8: "rb8_120m"}


def read_labels(path: Path, w: int, h: int) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 4), np.float32)
    a = np.loadtxt(path, ndmin=2)[:, 1:5]
    cx, cy, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
    return np.column_stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)).astype(np.float32)


def scene_to_roundabout() -> dict[int, int]:
    r = pd.read_csv(RAIVD / "roundabouts.csv", skipinitialspace=True)
    r.columns = [c.strip() for c in r.columns]
    return dict(zip(r.scene.astype(int), r.id_roundabout.astype(int)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--imgsz", nargs="+", type=int, default=[960])
    ap.add_argument("--split", default="test")
    ap.add_argument("--op-conf", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", default="", help="suffix for the model name in the table")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    images = sorted((DATA / "images" / args.split).glob("*.jpg"))
    if not images:
        print(f"no images in {DATA / 'images' / args.split}; run tools/prepare_raivd.py", file=sys.stderr)
        return 1
    rb_of = scene_to_roundabout()
    W, H = 1280, 720
    gts = [read_labels(DATA / "labels" / args.split / f"{p.stem}.txt", W, H) for p in images]
    rbs = [rb_of[int(p.stem[:5])] for p in images]

    rows = []
    for weights in args.weights:
        name = Path(weights).stem if Path(weights).parent.name != "weights" else Path(weights).parents[1].name
        name += args.tag
        for imgsz in args.imgsz:
            det = Detector(weights, imgsz=imgsz, conf=0.001)
            scorers = {"all": DetectionScorer(args.op_conf)}
            t0 = time.perf_counter()
            for i, d in det.predict_many([str(p) for p in images], batch=args.batch):
                key = SUBSET_NAMES.get(rbs[i], f"rb{rbs[i]}")
                scorers.setdefault(key, DetectionScorer(args.op_conf))
                for k in ("all", key):
                    scorers[k].add(d.xyxy, d.conf, gts[i])
            dt = time.perf_counter() - t0
            for subset, sc in scorers.items():
                s = sc.summary()
                rows.append({"model": name, "imgsz": imgsz, "split": args.split, "subset": subset, **s})
            s = scorers["all"].summary()
            print(f"{name:28s} imgsz={imgsz:4d}  AP50={s['AP50']:.3f}  AP50-95={s['AP50_95']:.3f}  "
                  f"P={s['P']:.3f} R={s['R']:.3f}  bestF1={s['F1_best']:.3f}@{s['conf_best']:.2f}  "
                  f"({len(images) / dt:.0f} img/s incl. loading)")

    new = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        old = pd.read_csv(args.out)
        keys = ["model", "imgsz", "split", "subset"]
        old = old.merge(new[keys], on=keys, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["split", "subset", "model", "imgsz"]).to_csv(args.out, index=False, float_format="%.4f")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
