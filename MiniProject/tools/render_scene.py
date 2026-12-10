"""Export a scene's reference frame (if missing) and render the scene overlay on it.

    python tools/render_scene.py configs/scenes/video_002.toml [--out results/T1/video_002_scene.jpg]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.scene import load_scene  # noqa: E402
from roundabout.video import read_frame  # noqa: E402
from roundabout.viz import draw_scene  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scene_path = Path(args.scene)
    import tomllib
    with open(scene_path, "rb") as fh:
        cfg = tomllib.load(fh)
    ref_path = scene_path.parent / cfg["video"]["reference_image"]
    if not ref_path.exists():
        frame = read_frame(ROOT / cfg["video"]["path"], int(cfg["video"]["reference_frame"]))
        cv2.imwrite(str(ref_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print("saved reference frame:", ref_path)

    scene = load_scene(scene_path)
    out = Path(args.out) if args.out else ROOT / "results" / "T1" / f"{scene.name}_scene.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw_scene(scene.load_reference(), scene), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved overlay:", out)


if __name__ == "__main__":
    main()
