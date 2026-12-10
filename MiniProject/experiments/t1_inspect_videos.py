"""Task 1: characterise every supplied video.

For each video: codec, resolution, orientation, frame rate, duration; continuous shots
(hard cuts, dark intros and end cards removed); brightness; and camera drift, measured
against a frame near the start of the first shot at a 3x3 grid of points spread over the
frame (frames sampled every --step-s seconds inside the shots).

    python experiments/t1_inspect_videos.py [--step-s 5]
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

from roundabout.stabilize import Stabilizer, decompose_similarity, transform_points  # noqa: E402
from roundabout.video import find_segments, frame_differences, open_video  # noqa: E402


def fourcc(cap) -> str:
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip()


def inspect(path: Path, step_s: float) -> dict:
    bright, diff = frame_differences(path)
    segments = find_segments(bright, diff)
    cap, info = open_video(path)
    base = {
        "video": path.name,
        "codec": fourcc(cap),
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 3),
        "frames": len(bright),
        "duration_s": round(len(bright) / info.fps, 1),
        "segments": json.dumps([list(s) for s in segments]),
        "n_segments": len(segments),
        "usable_s": round(sum(b - a for a, b in segments) / info.fps, 1),
        "longest_segment_s": round(max((b - a for a, b in segments), default=0) / info.fps, 1),
        "median_brightness": round(float(np.median(bright)), 1),
    }
    if not segments:
        cap.release()
        return base
    ref_idx = segments[0][0] + min(15, (segments[0][1] - segments[0][0]) // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    h, w = ref.shape[:2]
    base.update(width=w, height=h, orientation="portrait" if h > w else "landscape")
    grid = np.array([[x, y] for x in (0.1 * w, 0.5 * w, 0.9 * w) for y in (0.1 * h, 0.5 * h, 0.9 * h)])
    st = Stabilizer(ref, model="similarity", work_width=960)
    step = max(1, round(step_s * info.fps))
    samples = [i for a, b in segments for i in range(a, b, step) if i != ref_idx]
    disp, rots, scales, oks = [], [], [], []
    for i in samples:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            continue
        H, _, _ = st.register(frame)
        oks.append(H is not None)
        if H is None:
            continue
        Hi = np.linalg.inv(H)  # reference -> frame
        disp.append(float(np.linalg.norm(transform_points(Hi, grid) - grid, axis=1).max()))
        _, _, r, s = decompose_similarity(Hi)
        rots.append(r)
        scales.append(s)
    cap.release()
    nan = float("nan")
    base.update({
        "drift_samples": len(oks),
        "registration_ok": round(float(np.mean(oks)), 3) if oks else nan,
        "max_drift_px": round(max(disp), 1) if disp else nan,
        "max_drift_rel": round(max(disp) / max(w, h), 4) if disp else nan,
        "rot_range_deg": round(max(rots) - min(rots), 2) if rots else nan,
        "scale_min": round(min(scales), 3) if scales else nan,
        "scale_max": round(max(scales), 3) if scales else nan,
    })
    return base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(ROOT / "data" / "videos"))
    ap.add_argument("--step-s", type=float, default=5.0)
    args = ap.parse_args()
    out = ROOT / "results" / "T1"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(Path(args.videos).iterdir(), key=lambda p: p.name.lower()):
        r = inspect(p, args.step_s)
        print(json.dumps(r), flush=True)
        rows.append(r)
        pd.DataFrame(rows).to_csv(out / "videos.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["segments"]).to_string(index=False))


if __name__ == "__main__":
    main()
