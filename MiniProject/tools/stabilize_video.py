"""Compute and cache per-frame frame-to-reference stabilisation transforms for a scene.

    python tools/stabilize_video.py configs/scenes/video_002.toml

Writes results/T3/stab/<scene>_H.npz with per-frame arrays:
    frames (F,) int32, segment (F,) int32, H (F, 3, 3) float64,
    ok (F,) bool, held (F,) bool, inliers (F,) int32, ms (F,) float32,
plus scalar metadata fps, width, height.

The Stabilizer is reset at the start of every shot in scene.segments so transforms never
carry across a cut. Caching H avoids re-decoding the video when comparing tracker variants
offline on cached detections.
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

from roundabout.scene import load_scene  # noqa: E402
from roundabout.stabilize import Stabilizer  # noqa: E402
from roundabout.video import open_video  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Cache per-frame stabilisation transforms for a scene.")
    ap.add_argument("scene", help="path to scene TOML (e.g. configs/scenes/video_002.toml)")
    ap.add_argument("--out", default=None, help="output .npz path (default: results/T3/stab/<scene>_H.npz)")
    args = ap.parse_args()

    scene_path = Path(args.scene)
    if not scene_path.is_absolute() and not scene_path.exists():
        scene_path = ROOT / scene_path
    scene = load_scene(scene_path)

    out_path = Path(args.out) if args.out else ROOT / "results" / "T3" / "stab" / f"{scene.name}_H.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    enabled = bool(scene.stabilization.get("enabled", True))
    stab_kwargs = {k: v for k, v in scene.stabilization.items() if k != "enabled"}
    stabilizer = Stabilizer(scene.load_reference(), **stab_kwargs) if enabled else None

    cap, info = open_video(scene.video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, scene.start_frame)

    frames: list[int] = []
    segments: list[int] = []
    Hs: list[np.ndarray] = []
    oks: list[bool] = []
    helds: list[bool] = []
    inliers: list[int] = []
    ms_list: list[float] = []

    idx = scene.start_frame
    prev_seg: int | None = None
    n_done = 0
    t0 = time.perf_counter()

    while idx < scene.end_frame:
        ok_read, frame = cap.read()
        if not ok_read:
            break
        seg = scene.segment_of(idx)
        if seg is not None:
            if stabilizer is not None:
                if seg != prev_seg:
                    stabilizer.reset()
                    prev_seg = seg
                H, reg = stabilizer.update(frame)
                Hs.append(H.astype(np.float64, copy=True))
                oks.append(bool(reg.ok))
                helds.append(bool(reg.held))
                inliers.append(int(reg.inliers))
                ms_list.append(float(reg.ms))
            else:
                prev_seg = seg
                Hs.append(np.eye(3, dtype=np.float64))
                oks.append(True)
                helds.append(True)
                inliers.append(0)
                ms_list.append(0.0)
            frames.append(idx)
            segments.append(seg)
            n_done += 1
            if n_done % 2000 == 0:
                el = time.perf_counter() - t0
                print(f"  frame {idx} ({n_done} done)  {n_done / el:.1f} FPS overall, "
                      f"stab mean {np.mean(ms_list[-2000:]):.2f} ms/frame", flush=True)
        idx += 1
    cap.release()

    H_arr = np.stack(Hs, axis=0) if Hs else np.zeros((0, 3, 3), dtype=np.float64)
    ok_arr = np.asarray(oks, dtype=bool)
    held_arr = np.asarray(helds, dtype=bool)
    ms_arr = np.asarray(ms_list, dtype=np.float32)

    np.savez_compressed(
        out_path,
        frames=np.asarray(frames, dtype=np.int32),
        segment=np.asarray(segments, dtype=np.int32),
        H=H_arr,
        ok=ok_arr,
        held=held_arr,
        inliers=np.asarray(inliers, dtype=np.int32),
        ms=ms_arr,
        fps=np.float64(info.fps),
        width=np.int32(info.width),
        height=np.int32(info.height),
    )

    attempted = (~held_arr) | (~ok_arr)
    n_att = int(attempted.sum())
    n_fail = int((~ok_arr).sum())
    reg_med = float(np.median(ms_arr[attempted])) if n_att else 0.0
    print(
        f"saved {out_path}: {len(frames)} frames across {len(scene.segments)} shots, "
        f"{n_att} registrations ({n_fail} failed), "
        f"stab {ms_arr.mean():.2f} ms/frame avg (reg median {reg_med:.1f} ms), "
        f"wall {time.perf_counter() - t0:.1f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
