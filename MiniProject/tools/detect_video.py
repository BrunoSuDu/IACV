"""Run the vehicle detector on every frame of a scene's shots and cache the boxes.

    python tools/detect_video.py configs/scenes/video_002.toml
    python tools/detect_video.py configs/scenes/video_002.toml --imgsz 960 --render 0:900

Writes results/T2/dets/<scene>__<model>_<imgsz>.npz with flat arrays
    frame (M,) int32, xyxy (M,4) float32, conf (M,) float32
plus per-frame arrays frames (F,) and ms (F,) with the detector time per frame. Frames
outside the scene's shots (intro, cuts, end card) are skipped. The cache lets tracker
variants be compared on identical detections; the live pipeline (Task 7) calls the
detector directly instead. --render a:b also writes an annotated MP4 of frames a..b
(offsets from the first shot start).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.detect import Detector  # noqa: E402
from roundabout.scene import load_scene  # noqa: E402
from roundabout.viz import draw_detections  # noqa: E402


def model_name(weights: str) -> str:
    p = Path(weights)
    return p.parents[1].name if p.parent.name == "weights" else p.stem


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--weights", default=None, help="default: [detection] weights of the scene")
    ap.add_argument("--imgsz", type=int, default=None, help="default: [detection] imgsz of the scene")
    ap.add_argument("--conf", type=float, default=0.1,
                    help="low on purpose: the tracker decides what to keep (ByteTrack uses low-score boxes)")
    ap.add_argument("--render", default=None, help="a:b frame offsets to render as MP4")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    scene = load_scene(ROOT / args.scene)
    args.weights = args.weights or scene.detection.get("weights", "models/yolo26s_960.pt")
    args.imgsz = args.imgsz or int(scene.detection.get("imgsz", 960))
    det = Detector(args.weights, imgsz=args.imgsz, conf=args.conf)
    out_dir = ROOT / "results" / "T2" / "dets"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{scene.name}__{model_name(args.weights)}_{args.imgsz}"

    r0 = r1 = None
    writer = None
    if args.render:
        a, b = (int(x) for x in args.render.split(":"))
        r0, r1 = scene.start_frame + a, scene.start_frame + b

    cap = cv2.VideoCapture(str(scene.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, scene.start_frame)
    idx = scene.start_frame
    F, B, C, frames, ms = [], [], [], [], []
    t0 = time.perf_counter()
    n_done = 0
    while idx < scene.end_frame:
        ok, img = cap.read()
        if not ok:
            break
        if scene.segment_of(idx) is not None:
            d = det(img)
            F.append(np.full(len(d), idx, np.int32))
            B.append(d.xyxy)
            C.append(d.conf)
            frames.append(idx)
            ms.append(det.last_ms["total"])
            if r0 is not None and r0 <= idx < r1:
                if writer is None:
                    h, w = img.shape[:2]
                    writer = cv2.VideoWriter(str(out_dir / f"{tag}_{args.render.replace(':', '-')}.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(draw_detections(img, d, min_conf=0.25))
            n_done += 1
            if n_done % 1000 == 0:
                el = time.perf_counter() - t0
                print(f"  frame {idx}  {n_done / el:.1f} FPS overall, detector {np.mean(ms[-1000:]):.1f} ms")
            if args.max_frames and n_done >= args.max_frames:
                break
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()

    np.savez_compressed(out_dir / f"{tag}.npz",
                        frame=np.concatenate(F) if F else np.zeros(0, np.int32),
                        xyxy=np.concatenate(B) if B else np.zeros((0, 4), np.float32),
                        conf=np.concatenate(C) if C else np.zeros(0, np.float32),
                        frames=np.asarray(frames, np.int32), ms=np.asarray(ms, np.float32),
                        imgsz=args.imgsz, weights=str(args.weights))
    ms_a = np.asarray(ms)
    n_boxes = sum(len(c) for c in C)
    print(f"{tag}: {len(frames)} frames, {n_boxes} boxes (conf>={args.conf}), "
          f"detector {ms_a.mean():.1f} ms/frame (p95 {np.percentile(ms_a, 95):.1f}), "
          f"wall {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
