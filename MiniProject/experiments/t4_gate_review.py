"""Visual diagnostics for video_002. No edits to tracks or per-vehicle decisions."""

from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.journeys import GateState, XY
from roundabout.scene import load_scene
from roundabout.stabilize import transform_points
from roundabout.track import load_tracks


def main():
    scene = load_scene(ROOT / "configs/scenes/video_002.toml")
    tracks = load_tracks(ROOT / "results/T3/tracks/video_002__bytetrack.npz")
    groups = dict(tuple(tracks[tracks.matched].groupby("track_id")))
    target = ROOT / "results/T4"
    report = pd.read_csv(target / "journeys.csv")
    old = load_scene(ROOT / "configs/scenes/video_002.toml")
    old.gate("L").entry_line[0] = (697, 405)
    frame = scene.load_reference()
    for model, color, width in [(scene, (0, 245, 230), 5), (old, (180, 20, 180), 2)]:
        line = model.gate("L").entry_line
        cv2.line(frame, *line.astype(int), color, width, cv2.LINE_AA)
    recovered = []
    for row in report[report.entry_gate == "L"].itertuples():
        state = GateState(old, tracks.attrs["fps"])
        for tid in row.track_ids.split("|"):
            a = groups[int(tid)]
            for j, r in enumerate(a.itertuples()):
                state.update(r.frame, r.cx_ref, r.cy_ref, new_fragment=j == 0)
            if not state.entry and len(row.track_ids.split("|")) == 1:
                recovered.append((row.segment, tid, row.exit_gate, row.t_entry))
                cv2.polylines(
                    frame, [a[XY].to_numpy().astype(np.int32)], False, (60, 240, 40), 1, cv2.LINE_AA
                )
    print("New L entries on single-ID paths:", len(recovered))
    pd.DataFrame(recovered, columns=["segment", "track_id", "exit_gate", "t_entry"]).to_csv(
        target / "extended_L.csv", index=False, float_format="%.6f"
    )
    cv2.imwrite(str(target / "extended_L.jpg"), frame[150:650, 290:950])
    with np.load(ROOT / "results/T3/stab/video_002_H.npz") as data:
        transforms = dict(zip(data["frames"], data["H"]))
    samples = [
        (24, 0, "L", "entry"),
        (32, 0, "L", "entry"),
        (483, 0, "L", "entry"),
        (547, -1, "B", "exit"),
    ]
    cap = cv2.VideoCapture(str(scene.video_path))
    tiles = []
    try:
        for tid, index, gate, side in samples:
            r = groups[tid].iloc[index]
            f = int(r.frame)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                raise IOError(f)
            line = getattr(scene.gate(gate), side + "_line")
            coords = transform_points(np.linalg.inv(transforms[f]), line).round().astype(int)
            cv2.line(img, *coords, (0, 230, 250), 2, cv2.LINE_AA)
            x, y = int((r.x1 + r.x2) / 2), int((r.y1 + r.y2) / 2)
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (250, 190, 20), 1)
            cv2.circle(img, (x, y), 3, (30, 35, 255), -1)
            tile = img[y - 125 : y + 125, x - 205 : x + 205].copy()
            cv2.rectangle(tile, (0, 0), (409, 29), (34, 26, 14), -1)
            cv2.putText(
                tile,
                f"#{tid}   frame {f}     {gate} {side}",
                (8, 21),
                0,
                0.57,
                (250, 250, 250),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
    finally:
        cap.release()
    cv2.imwrite(str(target / "edge_cases.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))


if __name__ == "__main__":
    main()
