"""Audit an already completed raw-video run without feeding caches to the pipeline."""

from pathlib import Path
import argparse

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]


def flatten(journeys, fps):
    rows = []
    for r in journeys.itertuples():
        for side in ("entry", "exit"):
            label = getattr(r, side + "_gate")
            if pd.notna(label):
                rows.append(
                    dict(
                        segment=r.segment,
                        kind=side,
                        gate=label,
                        frame=getattr(r, "t_" + side) * fps,
                        track_id=r.track_ids,
                        wait_s=r.wait_s if side == "entry" else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def compare(reference, stream, name):
    """Match events within a gate and 0.5 s, with no assumption that IDs repeat."""
    rows = []
    for (seg, kind, gate), group in pd.concat([reference, stream]).groupby(["segment", "kind", "gate"]):

        def select(table):
            return (
                table[(table.segment == seg) & (table.kind == kind) & (table.gate == gate)]
                .sort_values("frame")
                .reset_index(drop=True)
            )

        a, b = select(reference), select(stream)
        cost = np.abs(a.frame.to_numpy()[:, None] - b.frame.to_numpy()[None, :])
        i, j = linear_sum_assignment(np.where(cost <= 15, cost, 1e6))
        ok = cost[i, j] <= 15
        i, j = i[ok], j[ok]
        waits = np.abs(a.wait_s.to_numpy()[i] - b.wait_s.to_numpy()[j])
        rows.append(
            dict(
                comparison=name,
                segment=seg,
                kind=kind,
                gate=gate,
                reference=len(a),
                compared=len(b),
                paired=len(i),
                max_frame_delta=cost[i, j].max() if len(i) else np.nan,
                wait_pairs=np.isfinite(waits).sum(),
                max_wait_delta_s=np.nanmax(waits) if np.isfinite(waits).any() else np.nan,
            )
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/T7")
    parser.add_argument(
        "--reference", type=Path, default=ROOT / "results", help="folder with the T4 and T5 tables"
    )
    args = parser.parse_args()
    out = args.out
    with np.load(out / "tracks.npz") as data:
        fps = float(data["fps"].item())
    reference = pd.read_csv(args.reference / "T4/journeys.csv")
    final = pd.read_csv(out / "journeys.csv")
    live = pd.read_csv(out / "live.csv")
    tables = [
        compare(flatten(reference, fps), live, "T4 vs live"),
        compare(flatten(final, fps), live, "T7 final vs live"),
    ]
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(out / "consistency.csv", index=False, float_format="%.6f")
    for title, a in summary.groupby("comparison"):
        print(
            title,
            a[["reference", "compared", "paired", "wait_pairs"]].sum().to_dict(),
            a[["max_frame_delta", "max_wait_delta_s"]].max().to_dict(),
        )
    for name, folder in (("journeys", "T4"), ("gates", "T5"), ("travel", "T5")):
        old = pd.read_csv(args.reference / f"{folder}/{name}.csv")
        new = pd.read_csv(out / f"{name}.csv")
        print(name, "equal at CSV precision", old.equals(new))
    with np.load(out / "timings.npz") as data:
        timing = pd.DataFrame(dict(data))
    stages = "read detect stab roi_track analytics draw_write total".split()
    print("Frames", len(timing), "mean FPS", 1000 / timing.total.mean())
    for rendered, a in timing.groupby("rendered"):
        print("Rendered", rendered, "frames", len(a))
        print(a[stages].describe(percentiles=[0.5, 0.95]).loc[["mean", "50%", "95%"]].round(2))
    for name, length in (("overcast", 900), ("sunny", 1800)):
        path = out / f"{name}.mp4"
        if path.exists():
            cap = cv2.VideoCapture(str(path))
            try:
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if n != length:
                    raise ValueError(f"{name}: {n} frames, expected {length}")
                for f in [0, n // 2, n - 1]:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                    ok, img = cap.read()
                    if not ok:
                        raise IOError(f"decode failed: {path} at {f}")
                    if f == n // 2:
                        cv2.imwrite(str(out / f"{name}.jpg"), img)
                print(name, n, "frames decoded at start, middle and end")
            finally:
                cap.release()


if __name__ == "__main__":
    main()
