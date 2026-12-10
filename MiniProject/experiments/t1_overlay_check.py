"""Task 1: visual check that the gate geometry stays on the road when the drone drifts.

For a few frames spread over the video, draws the scene geometry on the raw frame twice:
fixed in pixel coordinates (no stabilisation) and mapped through the frame -> reference
transform (stabilised). Crops around one gate so the offset is visible.

    python experiments/t1_overlay_check.py configs/scenes/video_002.toml --gate R
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.scene import load_scene  # noqa: E402
from roundabout.stabilize import Stabilizer  # noqa: E402
from roundabout.video import open_video  # noqa: E402
from roundabout.viz import draw_scene  # noqa: E402


def label(img, text):
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--gate", default=None, help="gate to crop around (default: first gate)")
    ap.add_argument("--times", default="100,380,700", help="seconds into the video")
    ap.add_argument("--half", type=int, default=230, help="half size of the crop in pixels")
    args = ap.parse_args()

    scene = load_scene(args.scene)
    ref = scene.load_reference()
    st = Stabilizer(ref, **{k: v for k, v in scene.stabilization.items() if k != "enabled"})
    g = scene.gate(args.gate) if args.gate else scene.gates[0]
    cx, cy = np.vstack([g.entry_line, g.exit_line]).mean(axis=0).astype(int)
    cap, info = open_video(scene.video_path)
    rows = []
    for t_s in [float(x) for x in args.times.split(",")]:
        idx = int(round(t_s * info.fps))
        if scene.segment_of(idx) is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        H, _, _ = st.register(frame)  # sampled frames are far apart: register each one
        if H is None:
            continue
        fixed = draw_scene(frame, scene, None, labels=False)
        stab = draw_scene(frame, scene, np.linalg.inv(H), labels=False)
        y0, x0 = max(0, cy - args.half), max(0, cx - args.half)
        crop = lambda im: im[y0:cy + args.half, x0:cx + args.half].copy()  # noqa: E731
        t = idx / info.fps
        rows.append(np.hstack([label(crop(fixed), f"t={t:.0f}s fixed pixels"),
                               label(crop(stab), f"t={t:.0f}s stabilised")]))
    cap.release()
    out = ROOT / "results" / "T1" / f"{scene.name}_overlay_check_{g.name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", out)


if __name__ == "__main__":
    main()
