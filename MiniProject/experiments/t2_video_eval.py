"""Detection accuracy on frames of the course videos, per scenario, against manual labels.

Step 1 (export): pick frames, save them losslessly and pre-label them with a detector.
    python experiments/t2_video_eval.py export --weights models/yolo26s_960.pt
Step 2 (manual): correct every frame in the annotator.
    python tools/annotate.py annotations/detection
Step 3 (score): evaluate any number of detectors on the corrected labels.
    python experiments/t2_video_eval.py score --models models/yolo26s.pt@1280 models/yolo26s_960.pt@960

Labels (YOLO txt, one class) and frames.csv live in annotations/detection/ and are
committed; the frame images go to data/annotation_frames/ (re-created by export).
Pre-labels come from the fine-tuned detector at a low threshold so the annotator mostly
deletes false boxes and adds the few misses; this can bias box placement towards that
model, which matters little at IoU 0.5 (the threshold used for counting) but more at 0.75+.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.det_eval import DetectionScorer  # noqa: E402
from roundabout.detect import Detector  # noqa: E402

ANN = ROOT / "annotations" / "detection"
IMG_DIR = ROOT / "data" / "annotation_frames"
OUT = ROOT / "results" / "T2" / "video_eval.csv"

# (video, shot index, positions inside the shot as fractions, scenario label)
PLAN = [
    ("video_002.mp4", 0, (0.25, 0.75), "002 overcast"),
    # shot 2 turns from overcast to sunny about two thirds in; shot 3 is sunny throughout
    ("video_002.mp4", 1, (0.75,), "002 sunny, hard shadows"),
    ("video_002.mp4", 2, (0.5,), "002 sunny, hard shadows"),
    ("video_003.mp4", 0, (0.5,), "003 UK roundabout"),
    ("video_006.mp4", 0, (0.25, 0.75), "006 single long shot"),
    ("video_012.mp4", 0, (0.5,), "012 rotating camera"),
    ("video_004.mp4", 0, (0.5,), "004 high altitude, tiny vehicles"),
    ("video_005.mp4", 0, (0.5,), "005 dense, 720p"),
    ("video_007.mp4", 0, (0.3, 0.7), "007 night"),
    ("video_009.mp4", 0, (0.5,), "009 4K portrait, dense"),
    ("video_013_flip.mp4", 0, (0.5,), "013 multi-roundabout junction"),
]


def read_labels(path: Path, w: int, h: int) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 4), np.float32)
    a = np.loadtxt(path, ndmin=2)[:, 1:5]
    cx, cy, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
    return np.column_stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)).astype(np.float32)


def grab(video: str, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(ROOT / "data" / "videos" / video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {video} frame {idx}")
    return img


def export(args) -> int:
    inv = pd.read_csv(ROOT / "results" / "T1" / "videos.csv").set_index("video")
    (ANN / "labels").mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    det = Detector(args.weights, imgsz=args.imgsz, conf=args.conf)
    rows = []
    for video, shot, fracs, label in PLAN:
        a, b = json.loads(inv.loc[video, "segments"])[shot]
        for f in fracs:
            idx = int(a + f * (b - a))
            stem = f"{Path(video).stem}_{idx:06d}"
            img_path = IMG_DIR / f"{stem}.png"
            img = cv2.imread(str(img_path)) if img_path.exists() else None
            if img is None:
                img = grab(video, idx)
                cv2.imwrite(str(img_path), img)
            lab = ANN / "labels" / f"{stem}.txt"
            if lab.exists() and not args.overwrite:
                print(f"keep existing labels {lab.name}")
            else:
                d = det(img)
                h, w = img.shape[:2]
                lines = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                         for x1, y1, x2, y2 in d.xyxy]
                lab.write_text("\n".join(lines) + ("\n" if lines else ""))
                print(f"{stem}: {len(d)} pre-labels")
            rows.append({"image": img_path.relative_to(ROOT).as_posix(), "video": video, "frame": idx,
                         "scenario": label})
    pd.DataFrame(rows).to_csv(ANN / "frames.csv", index=False)
    (ANN / "README.md").write_text(
        "Manual vehicle boxes for detector evaluation on the course videos (Task 2/6).\n\n"
        "- `frames.csv`: video, frame index and scenario of each labelled frame.\n"
        "- `labels/<video>_<frame>.txt`: YOLO format, class 0 = vehicle, normalised to the full frame.\n"
        f"- Pre-labels: `{Path(args.weights).as_posix()}` at imgsz {args.imgsz}, conf >= {args.conf}, "
        "then corrected by hand with `tools/annotate.py`.\n"
        "- `status.csv` records which frames have been checked.\n"
        "- Frame images are not stored; `experiments/t2_video_eval.py export` re-creates them.\n"
    )
    print(f"wrote {ANN / 'frames.csv'} ({len(rows)} frames)")
    return 0


def score(args) -> int:
    frames = pd.read_csv(ANN / "frames.csv")
    status = ANN / "status.csv"
    if status.exists():
        done = set(pd.read_csv(status).query("checked == 1").image)
        frames = frames[frames.image.isin(done)]
    if frames.empty:
        print("no checked frames (annotations/detection/status.csv)", file=sys.stderr)
        return 1
    rows = []
    for spec in args.models:
        w, sz = spec.rsplit("@", 1)
        p = Path(w)
        name = p.parents[1].name if p.parent.name == "weights" else p.stem
        det = Detector(w, imgsz=int(sz), conf=0.001)
        scorers = {"all": DetectionScorer(args.op_conf)}
        for r in frames.itertuples():
            img = cv2.imread(str(ROOT / r.image))
            h, wd = img.shape[:2]
            gt = read_labels(ANN / "labels" / f"{Path(r.image).stem}.txt", wd, h)
            d = det(img)
            # "day": everything except the night video, a known failure (no night training data)
            keys = ("all", r.scenario) if "night" in r.scenario else ("all", "day", r.scenario)
            for k in keys:
                scorers.setdefault(k, DetectionScorer(args.op_conf)).add(d.xyxy, d.conf, gt)
        for k, sc in scorers.items():
            rows.append({"model": name, "imgsz": int(sz), "scenario": k, **sc.summary()})
        s = scorers["all"].summary()
        print(f"{name:24s} {sz:>5s}  AP50={s['AP50']:.3f} AP50-95={s['AP50_95']:.3f} "
              f"P={s['P']:.3f} R={s['R']:.3f} count MAE={s['count_mae']:.2f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.4f")
    print(f"wrote {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--weights", required=True)
    e.add_argument("--imgsz", type=int, default=960)
    e.add_argument("--conf", type=float, default=0.2)
    e.add_argument("--overwrite", action="store_true", help="replace existing (possibly corrected) labels")
    s = sub.add_parser("score")
    s.add_argument("--models", nargs="+", required=True, help="weights@imgsz")
    s.add_argument("--op-conf", type=float, default=0.25)
    s.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    return export(args) if args.cmd == "export" else score(args)


if __name__ == "__main__":
    sys.exit(main())
