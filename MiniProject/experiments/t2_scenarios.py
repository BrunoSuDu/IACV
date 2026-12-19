"""Run detectors on one frame from each course video and save side-by-side views.

    python experiments/t2_scenarios.py --models models/yolo26s.pt@1280 models/yolo26s_960.pt@960

The frame is the middle of each video's longest shot (shots from results/T1/videos.csv).
For each video, writes results/T2/scenarios/<video>.jpg with one panel per model
(boxes with conf >= --conf), and a table results/T2/scenarios/summary.csv with the number
of boxes and the median confidence per model. Full-resolution annotated frames go to
results/T2/scenarios/frames/ (not committed).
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

from roundabout.detect import Detector  # noqa: E402
from roundabout.viz import draw_detections  # noqa: E402

# video -> what makes it a distinct scenario (from Task 1 inspection)
SCENARIOS = {
    "video_002.mp4": "UK 4-arm, overcast shot",
    "video_003.mp4": "UK, long sequence",
    "video_004.mp4": "high altitude, tiny vehicles",
    "video_005.mp4": "dense traffic, 720p",
    "video_006.mp4": "single 20 min shot",
    "video_007.mp4": "night, 50 fps",
    "video_009.mp4": "4K portrait, dense",
    "video_012.mp4": "rotating camera",
    "video_013_flip.mp4": "multi-roundabout junction",
    "video_001_Crop.mp4": "short clip",
    "video_000.mp4": "portrait 720p",
    "video_008.mp4": "portrait, bright",
}
EXTRA = [("video_002.mp4", 18500, "UK 4-arm, sunny (shot 3), long hard shadows")]
PANEL_W = 1280


def pick_frames() -> list[tuple[str, int, str]]:
    inv = pd.read_csv(ROOT / "results" / "T1" / "videos.csv").set_index("video")
    out = []
    for v, label in SCENARIOS.items():
        segs = json.loads(inv.loc[v, "segments"])
        a, b = max(segs, key=lambda s: s[1] - s[0])
        out.append((v, (a + b) // 2, label))
    return out + EXTRA


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="weights@imgsz")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "T2" / "scenarios")
    args = ap.parse_args()

    out_dir = args.out
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    detectors = []
    for spec in args.models:
        w, sz = spec.rsplit("@", 1)
        p = Path(w)
        name = (p.parents[1].name if p.parent.name == "weights" else p.stem) + f"@{sz}"
        detectors.append((name, Detector(w, imgsz=int(sz), conf=args.conf)))

    rows = []
    for video, idx, label in pick_frames():
        cap = cv2.VideoCapture(str(ROOT / "data" / "videos" / video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        cap.release()
        if not ok:
            print(f"cannot read {video} frame {idx}")
            continue
        panels = []
        for name, det in detectors:
            d = det(img)
            vis = draw_detections(img, d)
            cv2.imwrite(str(out_dir / "frames" / f"{Path(video).stem}_{idx}_{name.replace('@', '_')}.jpg"), vis)
            s = PANEL_W / img.shape[1]
            vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            title = f"{name}: {len(d)} boxes"
            cv2.putText(vis, title, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(vis, title, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(vis)
            rows.append({"video": video, "frame": idx, "scenario": label, "model": name,
                         "boxes": len(d), "median_conf": float(np.median(d.conf)) if len(d) else np.nan,
                         "ms": det.last_ms["total"]})
        stem = Path(video).stem + ("_sunny" if (video, idx, label) in EXTRA else "")
        grid = np.hstack(panels) if img.shape[0] <= img.shape[1] else np.hstack(panels)
        cv2.imwrite(str(out_dir / f"{stem}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{video:20s} f{idx:6d}  " + "  ".join(f"{r['model']}={r['boxes']}" for r in rows[-len(detectors):]))

    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False, float_format="%.3f")
    return 0


if __name__ == "__main__":
    sys.exit(main())
