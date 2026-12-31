"""Blind passage logging. Reads only video, scene geometry and the operator's own CSV."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roundabout.scene import load_scene
from roundabout.stabilize import Stabilizer
from roundabout.viz import draw_scene

CLIPS = {0: (3000, 6596), 2: (17816, 21412)}
SCENE_CLIPS = {"video_002": CLIPS, "video_003": {0: (4500, 8096)}}
FIELDS = "segment vehicle_idx entry_gate exit_gate t_queue_join t_entry t_exit wait_known".split()


def save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(
            r for r in records if r.get("t_entry") or r.get("t_exit") or r.get("t_queue_join")
        )
    tmp.replace(path)


def mark(row, key, time):
    if key in "tlrbTLRB":
        event = "entry" if key.islower() else "exit"
        row[event + "_gate"] = key.upper()
        row["t_" + event] = time
    elif key == "q":
        row.update(t_queue_join=time, wait_known=1)
    elif key in ("0", "?"):
        row.update(t_queue_join="", wait_known=int(key == "0"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=int)
    parser.add_argument("--scene", choices=SCENE_CLIPS, default="video_002")
    args = parser.parse_args()
    seg = args.segment
    if seg not in SCENE_CLIPS[args.scene]:
        parser.error(f"No clip for {args.scene} segment {seg}")
    start, stop = SCENE_CLIPS[args.scene][seg]
    scene = load_scene(ROOT / f"configs/scenes/{args.scene}.toml")
    path = ROOT / f"annotations/journeys/{scene.name}_{seg}.csv"
    records = []
    if path.exists():
        with path.open(encoding="utf8") as file:
            records = list(csv.DictReader(file))
    cap = cv2.VideoCapture(str(scene.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) < stop or abs(fps - 29.97) > .05:
        parser.error(f"Check the original course video at {scene.video_path}")
    options = {k: v for k, v in scene.stabilization.items() if k != "enabled"}
    stab = Stabilizer(scene.load_reference(), **options)
    # Register each visited block independently so rereading an earlier frame is deterministic.
    transforms = {}
    frame, loaded, playing, rate = start, None, False, 1.0
    cursor = len(records)
    records.append(
        dict(segment=seg, vehicle_idx=max([int(r["vehicle_idx"]) for r in records] + [0]) + 1)
    )
    cv2.namedWindow("Blind annotation", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Blind annotation", 1440, 880)
    try:
        while True:
            tick = perf_counter()
            if frame != loaded:
                base = frame - (frame - scene.segments[seg][0]) % stab.interval
                if base not in transforms:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, base)
                    ok, still = cap.read()
                    if not ok:
                        raise IOError(base)
                    H, _, _ = stab.register(still)
                    if H is None:
                        raise ValueError(f"registration failed at {base}")
                    transforms[base] = np.linalg.inv(H)
                if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, img = cap.read()
                if not ok:
                    raise IOError(frame)
                view = draw_scene(img, scene, transforms[base], alpha=0.10)
                loaded = frame
            row = records[cursor]
            panel = cv2.copyMakeBorder(view, 100, 0, 0, 0, cv2.BORDER_CONSTANT)
            text = [
                f"{scene.name}   Shot {seg}   Frame {frame} / {stop - 1}   {frame / fps:.3f}s   {rate:g}x   Vehicle {row['vehicle_idx']}   j / k  -15 / +15 frames",
                "    ".join(f"{k} {row.get(k, '-')}" for k in FIELDS[2:]),
                "Space play   , . step   - + speed   n new   [ ] select   t l r b enter   SHIFT exit   q join   0 no wait   ? unknown   x delete   Esc save",
            ]
            for i, line in enumerate(text):
                cv2.putText(panel, line, (12, 27 + 31 * i), 0, 0.68, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.imshow("Blind annotation", panel)
            delay = max(1, round(1000 * (1 / fps / rate - (perf_counter() - tick)))) if playing else 40
            key = cv2.waitKey(delay)
            if key == 27 or cv2.getWindowProperty("Blind annotation", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == -1:
                if playing and frame < stop - 1:
                    frame += 1
                else:
                    playing = False
                continue
            ch = chr(key & 255)
            if ch == " ":
                playing = not playing
            elif ch in "+=-":
                rate = min(4.0, max(0.125, rate * (0.5 if ch == "-" else 2)))
            elif ch in ",.<>jk":
                playing = False
                step = {",": -1, ".": 1, "<": -round(fps), ">": round(fps), "j": -15, "k": 15}[ch]
                frame = min(stop - 1, max(start, frame + step))
            elif ch in "[]":
                cursor = (cursor + (1 if ch == "]" else -1)) % len(records)
            elif ch == "n":
                records.append(dict(segment=seg, vehicle_idx=int(records[-1]["vehicle_idx"]) + 1))
                cursor = len(records) - 1
            elif ch == "x":
                records[cursor] = dict(segment=seg, vehicle_idx=row["vehicle_idx"])
                save(path, records)
            elif ch in "tlrbTLRBq0?":
                mark(row, ch, round(frame / fps, 6))
                save(path, records)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
