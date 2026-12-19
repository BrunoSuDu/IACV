"""Short paired latency diagnostic. Run after the full video with no other GPU task."""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roundabout.detect import Detector
from roundabout.scene import load_scene
from roundabout.stabilize import Stabilizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=90)
    args = parser.parse_args()
    scene = load_scene(ROOT / "configs/scenes/video_002.toml")
    cap = cv2.VideoCapture(str(scene.video_path))
    start = scene.start_frame + 300
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    images = [cap.read()[1] for _ in range(args.frames)]
    detector = Detector(ROOT / scene.detection["weights"], imgsz=scene.detection["imgsz"], conf=0.1)
    detector.warmup(images[0].shape, n=8)
    stabilizer = Stabilizer(
        scene.load_reference(), **{k: v for k, v in scene.stabilization.items() if k != "enabled"}
    )
    modes = ["memory", "decode", "decode_register"]
    rows = []
    try:
        # Reverse order in the second pass to expose drift during a run.
        for run, order in enumerate([modes, modes[::-1]]):
            for mode in order:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                stabilizer.reset()
                samples = []
                for image in images:
                    begin = time.perf_counter()
                    img = image if mode == "memory" else cap.read()[1]
                    decoded = time.perf_counter()
                    if mode == "decode_register":
                        stabilizer.update(img)
                    registered = time.perf_counter()
                    det = detector(img)
                    end = time.perf_counter()
                    samples.append(
                        [
                            (decoded - begin) * 1000,
                            (registered - decoded) * 1000,
                            detector.last_ms["preprocess"],
                            detector.last_ms["inference"],
                            detector.last_ms["postprocess"],
                            (end - registered) * 1000,
                            (end - begin) * 1000,
                            len(det),
                        ]
                    )
                data = np.asarray(samples)
                names = (
                    "read_ms stab_ms pre_ms inference_ms post_ms detector_ms total_ms detections".split()
                )
                rows.append(
                    dict(
                        run=run,
                        mode=mode,
                        frames=len(images),
                        **dict(zip(names, data.mean(axis=0))),
                        p95_ms=np.percentile(data[:, 6], 95),
                    )
                )
    finally:
        cap.release()
    summary = pd.DataFrame(rows)
    print(summary.round(2).to_string(index=False))
    output = ROOT / "results/T7/latency.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    summary.to_csv(output, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
