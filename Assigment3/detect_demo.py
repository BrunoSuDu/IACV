"""Stage 1: live face detection with landmarks and aligned crops.

Examples
    python detect_demo.py                          # webcam 0, SCRFD-10GF
    python detect_demo.py --detector yunet
    python detect_demo.py --source clip.mp4
    python detect_demo.py --source photos/ --save results/detect_demo

Keys in the window
    1 / 2 / 3   switch to SCRFD-10GF / SCRFD-0.5GF / YuNet
    a           show / hide the aligned 112x112 crops
    space       pause (video and webcam) or next image (image folders)
    q / Esc     quit
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.alignment import align_face
from src.detection import DEFAULT_INPUT_SIZE, DETECTOR_FILES, build_detector
from src.overlay import crops_strip, draw_detection, draw_status
from src.video import FrameSource, imwrite

KEY_TO_DETECTOR = {ord("1"): "scrfd_10g", ord("2"): "scrfd_500m", ord("3"): "yunet"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="webcam index, video file, image or image folder")
    ap.add_argument("--detector", default="scrfd_10g", choices=list(DETECTOR_FILES))
    ap.add_argument("--score", type=float, default=0.5, help="detection score threshold")
    ap.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE,
                    help="square detector input side in pixels")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--width", type=int, default=1280, help="requested webcam width")
    ap.add_argument("--height", type=int, default=720, help="requested webcam height")
    ap.add_argument("--save", default=None, help="folder to write annotated frames (images only)")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    return ap.parse_args()


def main():
    args = parse_args()
    detectors = {}

    def get_detector(name):
        if name not in detectors:
            detectors[name] = build_detector(name, args.score, input_size=args.input_size,
                                             device=args.device)
        return detectors[name]

    det_name = args.detector
    detector = get_detector(det_name)
    source = FrameSource(args.source, args.width, args.height)
    save_dir = Path(args.save) if args.save else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    show_crops = True
    det_ms = deque(maxlen=30)
    frame_times = deque(maxlen=30)
    win = "Face detection"

    try:
        for frame in source:
            t0 = time.perf_counter()
            dets = detector.detect(frame.image)
            det_ms.append((time.perf_counter() - t0) * 1000)

            vis = frame.image.copy()
            crops = []
            for d in dets:
                draw_detection(vis, d)
                if d.landmarks is not None:
                    crops.append(align_face(frame.image, d.landmarks))

            frame_times.append(time.perf_counter())
            fps = ((len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                   if len(frame_times) > 1 else 0.0)
            h, w = frame.image.shape[:2]
            draw_status(vis, [
                f"{detector.name} ({detector.device})  faces: {len(dets)}",
                f"detect {np.mean(det_ms):.1f} ms" + (f"   FPS {fps:.1f}" if not source.is_images else ""),
                f"source {w}x{h}  detector {args.input_size}x{args.input_size}",
            ])
            if show_crops:
                strip = crops_strip(crops)
                if strip is not None and strip.shape[1] <= vis.shape[1] and strip.shape[0] < vis.shape[0]:
                    vis[-strip.shape[0]:, :strip.shape[1]] = strip

            if source.is_images:
                name = Path(source.images[frame.index]).name
                print(f"{name}: {len(dets)} faces, {det_ms[-1]:.1f} ms "
                      f"(scores: {', '.join(f'{d.score:.2f}' for d in dets[:10])})")
                if save_dir:
                    imwrite(save_dir / f"{det_name}_{name}", vis)

            if args.no_show:
                continue
            cv2.imshow(win, vis)
            key = cv2.waitKey(0 if source.is_images else 1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                show_crops = not show_crops
            elif key == ord(" ") and not source.is_images:
                cv2.waitKey(0)
            elif key in KEY_TO_DETECTOR:
                det_name = KEY_TO_DETECTOR[key]
                detector = get_detector(det_name)
                det_ms.clear()
    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
