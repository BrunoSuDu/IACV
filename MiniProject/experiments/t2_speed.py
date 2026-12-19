"""Per-frame detector latency on real 1920x1080 video frames (batch 1, as in a live pipeline).

    python experiments/t2_speed.py --weights models/yolo26s.pt models/yolo26s_960.pt --imgsz 640 960 1280

Frames are decoded into memory first so that only the detector is timed. Reports the
Ultralytics split (letterbox+upload / network / box decoding+NMS) and the wall time of the
whole call. Results are merged into results/T2/speed.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.detect import Detector  # noqa: E402
from roundabout.scene import load_scene  # noqa: E402

OUT = ROOT / "results" / "T2" / "speed.csv"


def model_name(weights: str) -> str:
    p = Path(weights)
    return p.parents[1].name if p.parent.name == "weights" else p.stem


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--imgsz", nargs="+", type=int, default=[960])
    ap.add_argument("--scene", default="configs/scenes/video_002.toml")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    scene = load_scene(ROOT / args.scene)
    cap = cv2.VideoCapture(str(scene.video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, scene.start_frame + 300)
    frames = []
    for _ in range(args.frames):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    print(f"{len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]} from {scene.video_path.name}")

    device = int(args.device) if args.device.isdigit() else args.device
    rows = []
    for w in args.weights:
        for imgsz in args.imgsz:
            det = Detector(w, imgsz=imgsz, device=device, half=device != "cpu")
            det.warmup(frames[0].shape)
            rec = []
            for f in frames:
                n = len(det(f))
                rec.append([det.last_ms["preprocess"], det.last_ms["inference"],
                            det.last_ms["postprocess"], det.last_ms["total"], n])
            a = np.asarray(rec)
            row = {"model": model_name(w), "imgsz": imgsz, "device": str(args.device),
                   "pre_ms": a[:, 0].mean(), "inf_ms": a[:, 1].mean(), "post_ms": a[:, 2].mean(),
                   "total_ms": a[:, 3].mean(), "total_p95_ms": np.percentile(a[:, 3], 95),
                   "fps": 1000 / a[:, 3].mean(), "dets_per_frame": a[:, 4].mean()}
            rows.append(row)
            print(f"{row['model']:24s} {imgsz:5d}  pre {row['pre_ms']:5.1f}  inf {row['inf_ms']:5.1f}  "
                  f"post {row['post_ms']:5.1f}  total {row['total_ms']:5.1f} ms (p95 {row['total_p95_ms']:5.1f})"
                  f"  {row['fps']:5.1f} FPS  {row['dets_per_frame']:.1f} dets")

    new = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        old = pd.read_csv(args.out)
        keys = ["model", "imgsz", "device"]
        old["device"] = old["device"].astype(str)
        old = old.merge(new[keys], on=keys, how="left", indicator=True)
        new = pd.concat([old[old["_merge"] == "left_only"].drop(columns="_merge"), new], ignore_index=True)
    new.to_csv(args.out, index=False, float_format="%.2f")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
