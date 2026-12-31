"""Paired latency comparison of the pipeline front end (decoding, registration, detection).

Every mode processes the same consecutive frames and must return the same transforms and boxes.
The second pass runs the modes in reverse order to expose drift of the machine during a run.

    serial, 1 CV thread   one stage after another, OpenCV limited to one thread. Importing
                          Ultralytics sets that limit for the whole process.
    serial                the same with the OpenCV threads restored
    parallel              tools/run_pipeline.py: decoding ahead, registration beside detection
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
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
from roundabout.video import read_ahead

MODES = ["serial, 1 CV thread", "serial", "parallel"]


def run(mode, cap, start, count, stabilizer, detector, pool):
    """Return per-frame samples in ms and the outputs of every frame."""
    stabilizer.reset()
    samples, outputs = [], []
    with closing(read_ahead(cap, start, start + count)) as ahead:
        if mode != "parallel":
            ahead.close()
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(count):
            begin = time.perf_counter()
            img = next(ahead)[1] if mode == "parallel" else cap.read()[1]
            decoded = time.perf_counter()
            if mode == "parallel":
                pending = pool.submit(stabilizer.update, img)
                det = detector(img)
                detected = time.perf_counter()
                H, info = pending.result()
                end = time.perf_counter()
                detect, wait = detected - decoded, end - detected
            else:
                H, info = stabilizer.update(img)
                registered = time.perf_counter()
                det = detector(img)
                end = time.perf_counter()
                detect, wait = end - registered, registered - decoded
            samples.append(
                (
                    (decoded - begin) * 1000,
                    detect * 1000,
                    wait * 1000,
                    np.nan if info.held else info.ms,
                    (end - begin) * 1000,
                )
            )
            outputs.append((H.copy(), det.xyxy, det.conf))
    return np.array(samples), outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args()
    scene = load_scene(ROOT / "configs/scenes/video_002.toml")
    cap = cv2.VideoCapture(str(scene.video_path))
    start = scene.start_frame + 300
    detector = Detector(ROOT / scene.detection["weights"], imgsz=scene.detection["imgsz"], conf=0.1)
    threads = cv2.getNumThreads()
    detector.warmup((int(cap.get(4)), int(cap.get(3)), 3), n=8)
    stabilizer = Stabilizer(
        scene.load_reference(), **{k: v for k, v in scene.stabilization.items() if k != "enabled"}
    )
    rows, reference = [], None
    try:
        with ThreadPoolExecutor(1) as pool:
            for number in range(args.passes):
                for mode in MODES[:: -1 if number % 2 else 1]:
                    cv2.setNumThreads(1 if mode == MODES[0] else threads)
                    data, outputs = run(mode, cap, start, args.frames, stabilizer, detector, pool)
                    reference = reference or outputs
                    same = all(
                        np.array_equal(a, b) for x, y in zip(reference, outputs) for a, b in zip(x, y)
                    )
                    rows.append(
                        dict(
                            run=number,
                            mode=mode,
                            frames=len(data),
                            read_ms=data[:, 0].mean(),
                            detect_ms=data[:, 1].mean(),
                            stab_wait_ms=data[:, 2].mean(),
                            registration_ms=np.nanmedian(data[:, 3]),
                            total_ms=data[:, 4].mean(),
                            median_ms=np.median(data[:, 4]),
                            p95_ms=np.percentile(data[:, 4], 95),
                            fps=1000 / data[:, 4].mean(),
                            same_output=same,
                        )
                    )
    finally:
        cv2.setNumThreads(threads)
        cap.release()
    summary = pd.DataFrame(rows)
    print(summary.round(1).to_string(index=False))
    output = ROOT / "results/T7/latency.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    summary.to_csv(output, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
