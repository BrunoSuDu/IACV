"""Process raw frames in chronological order. No detector, tracker or registration cache."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sys
from time import perf_counter as clock

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roundabout.analytics import delays, summarise
from roundabout.detect import Detector
from roundabout.journeys import analyse
from roundabout.live import LiveTraffic
from roundabout.scene import load_scene
from roundabout.stabilize import Stabilizer, transform_points
from roundabout.track import TRACK_COLUMNS, filter_detections_roi, save_tracks
from roundabout.track_viz import draw_tracks_frame
from roundabout.video import read_ahead
from track_video import make_tracker

DEMOS = [(10800, 11700, "overcast"), (18300, 20100, "sunny")]


def overlay(img, live, active, tails, H, frame, seg):
    vis = draw_tracks_frame(
        img,
        active,
        tails,
        scene=live.scene,
        H_ref_to_frame=np.linalg.inv(H),
        frame_idx=frame,
        segment=seg,
        t_s=frame / live.fps,
    )
    cv2.rectangle(vis, (10, 52), (424, 232), (28, 25, 16), -1)
    for i, gate in enumerate(["", *live.scene.gate_names]):
        if not gate:
            fields = ["Gate", "In", "Out", "Queue", "Wait (s)"]
        else:
            wait = f"{live.wait[gate] / live.n[gate]:.1f}" if live.n[gate] else "-"
            fields = [gate, live.entries[gate], live.exits[gate], live.queue[gate], wait]
        for x, val in zip([24, 105, 165, 235, 320], fields):
            cv2.putText(
                vis,
                str(val),
                (x, 82 + i * 33),
                0,
                0.63,
                (200, 225, 250) if i else (90, 210, 220),
                1 if not i else 2,
                cv2.LINE_AA,
            )
    return vis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--demos", action="store_true", help="two video_002 examples")
    parser.add_argument("--mp4", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results/T7")
    parser.add_argument("--limit", type=int, help="first N frames for profiling")
    args = parser.parse_args()
    scene = load_scene(args.scene)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(scene.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = int(cap.get(3)), int(cap.get(4))
    if not cap.isOpened() or fps <= 0:
        raise IOError(scene.video_path)
    weights = ROOT / scene.detection["weights"]
    if not weights.exists():
        raise FileNotFoundError(weights)
    detector = Detector(weights, imgsz=scene.detection["imgsz"], conf=0.1)
    detector.warmup((size[1], size[0], 3))
    tracker, _ = make_tracker("bytetrack", fps=fps, frame_size=size)
    stab = Stabilizer(
        scene.load_reference(), **{k: v for k, v in scene.stabilization.items() if k != "enabled"}
    )
    stabilised = scene.stabilization.get("enabled", True)
    worker = ThreadPoolExecutor(1)
    writers, rows, events, times = {}, [], [], []
    stop = False
    started = clock()
    try:
        for seg, (start, end) in enumerate(scene.segments):
            tracker.reset()
            stab.reset()
            live = LiveTraffic(scene, fps)
            tails = defaultdict(lambda: deque(maxlen=round(3 * fps)))
            # Decoding runs ahead in one thread. Registration and detection need only the current
            # frame, so they run side by side. Tracking and counting stay strictly in order.
            with closing(read_ahead(cap, start, end)) as frames:
                t0 = clock()
                for f, img in frames:
                    t1 = clock()
                    pending = worker.submit(stab.update, img) if stabilised else None
                    det = detector(img)
                    t2 = clock()
                    H = pending.result()[0] if stabilised else np.eye(3)
                    t3 = clock()
                    boxes, scores, _ = filter_detections_roi(det.xyxy, det.conf, H, scene.roi, margin_px=5)
                    active = tracker.update(f, boxes, scores)
                    t4 = clock()
                    hits = []
                    if active:
                        points = np.array([(tr.xyxy[:2] + tr.xyxy[2:]) * 0.5 for tr in active])
                        for tr, raw, (x, y) in zip(
                            active, points, transform_points(H, points).astype(np.float32).tolist()
                        ):
                            tails[tr.track_id].append(raw)
                            rows.append((seg, f, f / fps, tr.track_id, *tr.xyxy, x, y, tr.score, tr.matched))
                            if tr.matched:
                                hits.append((tr.track_id, x, y, tr.xyxy, tr.score))
                    live.update(f, hits)
                    t5 = clock()
                    destinations = [args.mp4] if args.mp4 else []
                    if args.demos:
                        destinations.extend(out / f"{name}.mp4" for a, b, name in DEMOS if a <= f < b)
                    if destinations or args.show:
                        vis = overlay(img, live, active, tails, H, f, seg)
                        for path in destinations:
                            if path not in writers:
                                path.parent.mkdir(parents=True, exist_ok=True)
                                writer = cv2.VideoWriter(
                                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
                                )
                                if not writer.isOpened():
                                    raise IOError(path)
                                writers[path] = writer
                            writers[path].write(vis)
                        if args.show:
                            cv2.imshow("Roundabout", vis)
                            stop = cv2.waitKey(1) & 255 in (27, ord("q"))
                    times.append(
                        (
                            f,
                            seg,
                            int(bool(destinations or args.show)),
                            *np.diff([t0, t1, t2, t3, t4, t5, clock()]) * 1000,
                        )
                    )
                    if len(times) % 1000 == 0:
                        print(
                            f"{len(times)} frames at {len(times) / (clock() - started):.2f} FPS", flush=True
                        )
                    if stop or (args.limit and len(times) >= args.limit):
                        stop = True
                        break
                    t0 = clock()
            events.extend((seg, *event) for event in live.events)
            if stop:
                break
    finally:
        worker.shutdown()
        cap.release()
        for writer in writers.values():
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    elapsed = clock() - started
    df = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    df.attrs["fps"] = fps
    timing = pd.DataFrame(
        times, columns="frame segment rendered read detect stab roi_track analytics draw_write".split()
    )
    timing["total"] = timing.iloc[:, 3:].sum(axis=1)
    timing["block"] = np.arange(len(times)) // 1000
    timing.groupby(["block", "segment", "rendered"]).mean().to_csv(
        out / "profile.csv", float_format="%.4f"
    )
    print(f"{len(times)} frames in {elapsed:.2f} s, {len(times) / elapsed:.2f} FPS")
    print(timing.iloc[:, 3:-1].mean())
    np.savez_compressed(out / "timings.npz", **timing.to_dict("list"))
    save_tracks(
        out / "tracks.npz",
        df,
        frames=timing.frame.to_numpy(),
        fps=fps,
        tracker_ms=timing.roi_track.to_numpy(),
    )
    pd.DataFrame(events, columns="segment track_id kind gate frame wait_s".split()).to_csv(
        out / "live.csv", index=False, float_format="%.6f"
    )
    # Final audit uses only this run's observations and never feeds the display.
    raw, links, balances = analyse(scene, df)
    journeys, pending = delays(scene, df, raw, 0.5)
    counts, od = summarise(scene, journeys)
    for name, table in [
        ("journeys", journeys),
        ("gates", counts),
        ("travel", od),
        ("associations", links),
        ("balance", balances),
        ("censored", pending),
    ]:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
