"""Reconstruct journeys, audit associations and render traffic statistics."""

import argparse
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.journeys import analyse, XY
from roundabout.analytics import delays, summarise
from roundabout.scene import load_scene
from roundabout.track import load_tracks


def review(scene, tracks, links, path):
    """Show both sides of each gap, or two concurrent raw boxes for duplicates."""
    cap = cv2.VideoCapture(str(scene.video_path))
    tiles = []
    groups = dict(tuple(tracks[tracks.matched].groupby(["segment", "track_id"])))
    try:
        for r in links.itertuples():
            first = groups[r.segment, r.primary].set_index("frame")
            second = groups[r.segment, r.secondary].set_index("frame")
            if r.action == "stitch":
                frames = [first.index[-1], second.index[0]]
            else:
                common = first.index.intersection(second.index)
                frames = [common[len(common) // 3], common[2 * len(common) // 3]]
            pair = []
            for frame in frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                ok, img = cap.read()
                if not ok:
                    raise IOError(f"cannot decode {frame}")
                for a, color in [(first, (30, 230, 250)), (second, (255, 170, 35))]:
                    if frame in a.index:
                        b = a.loc[frame]
                        x, y = int((b.x1 + b.x2) / 2), int((b.y1 + b.y2) / 2)
                        cv2.rectangle(img, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), color, 2)
                img = cv2.copyMakeBorder(img, 80, 80, 170, 170, cv2.BORDER_CONSTANT)
                tile = img[y : y + 160, x : x + 340].copy()
                cv2.putText(tile, str(frame), (8, 22), 0, 0.55, (255, 255, 255), 2)
                pair.append(tile)
            title = np.full((30, 680, 3), 27, np.uint8)
            cv2.putText(
                title,
                f"{r.action}   #{r.primary} + #{r.secondary}   {r.evidence}",
                (10, 21),
                0,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(np.vstack([title, np.hstack(pair)]))
    finally:
        cap.release()
    if tiles:
        if len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]))


def plots(scene, tracks, data, matrix, path):
    ref = cv2.cvtColor(scene.load_reference(), cv2.COLOR_BGR2RGB)
    gates = scene.gate_names
    colors = dict(zip(gates, plt.get_cmap("tab10").colors))
    groups = dict(tuple(tracks[tracks.matched].groupby(["segment", "track_id"])))
    density = np.zeros(ref.shape[:2], np.float32)
    fig, axes = plt.subplots(2, 1, figsize=(12, 12), layout="constrained")
    for ax, label in zip(axes, ["entry", "exit"]):
        ax.imshow(ref)
        ax.axis("off")
        ax.set_title(f"Complete journeys by {label} gate")
        for gate in gates:
            ax.plot([], [], lw=4, color=colors[gate], label=gate)
        ax.legend(ncol=len(gates), loc="upper left")
    for row in data.itertuples():
        if row.status == "not_a_passage":
            continue
        for tid in row.track_ids.split("|"):
            a = groups[row.segment, int(tid)]
            pts = a[XY].to_numpy()
            y, x = pts[:, ::-1].round().astype(int).T
            valid = (x >= 0) & (x < ref.shape[1]) & (y >= 0) & (y < ref.shape[0])
            np.add.at(density, (y[valid], x[valid]), 1 / tracks.attrs["fps"])
            if row.status == "complete":
                for ax, gate in zip(axes, [row.entry_gate, row.exit_gate]):
                    ax.plot(*pts.T, color=colors[gate], lw=0.6, alpha=0.36)
    fig.savefig(path / "trajectories.jpg", dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    dwell = cv2.boxFilter(density, -1, (41, 41), normalize=False)
    ax.imshow(ref)
    heat = ax.imshow(np.ma.masked_less(dwell, 0.1), cmap="inferno", alpha=0.74, norm="log")
    fig.colorbar(heat, ax=ax, label="Observed vehicle-seconds in a 41 x 41 px window")
    ax.set_title("Dwell time of vehicles with at least one confirmed crossing")
    ax.axis("off")
    fig.savefig(path / "dwell.jpg", dpi=150)
    plt.close(fig)
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=range(len(gates)),
        yticks=range(len(gates)),
        xticklabels=gates,
        yticklabels=gates,
        xlabel="Exit",
        ylabel="Entry",
        title="Complete journeys",
    )
    for (i, j), n in np.ndenumerate(matrix.to_numpy()):
        ax.text(
            j,
            i,
            str(n),
            ha="center",
            va="center",
            color="white" if n > matrix.max().max() * 0.55 else "#102040",
        )
    waits = [data.loc[data.entry_gate == gate, "wait_s"].dropna().astype(float) for gate in gates]
    bins = [0, 0.000001, 1, 2, 5, 10, 20, 40, np.inf]
    for i, (gate, w) in enumerate(zip(gates, waits)):
        hist.bar(
            np.arange(8) + 0.19 * (i - 1.5),
            np.histogram(w, bins)[0],
            0.18,
            label=gate,
            color=colors[gate],
        )
    hist.set(
        xticks=range(8),
        xticklabels=["0", "<1", "1–2", "2–5", "5–10", "10–20", "20–40", "40+"],
        xlabel="Observed wait (s)",
        ylabel="Vehicles",
        title="Entry delays including zero waits",
    )
    hist.legend()
    fig.savefig(path / "traffic.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("--tracks", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    scene = load_scene(args.scene)
    tracks = load_tracks(args.tracks or ROOT / f"results/T3/tracks/{scene.name}__bytetrack.npz")
    t4, t5 = args.out / "T4", args.out / "T5"
    for path in (t4, t5):
        path.mkdir(parents=True, exist_ok=True)
    raw, links, balances = analyse(scene, tracks)
    data, pending = delays(scene, tracks, raw, 0.5)
    counts, od = summarise(scene, data)
    matrix = od[od.segment == "all"].pivot(index="entry", columns="exit", values="n")
    matrix = matrix.loc[scene.gate_names, scene.gate_names]
    matrix.to_csv(t5 / "od.csv")
    sensitivity = []
    # The threshold was selected on shot 1 of video_002. A single-shot scene has no such table.
    for threshold in (0.25, 0.5, 0.75, 1.0, 1.25) if len(scene.segments) > 1 else ():
        sample, _ = delays(scene, tracks[tracks.segment == 1], raw[raw.segment == 1], threshold)
        w = sample.wait_s.dropna().astype(float)
        sensitivity.append(
            dict(
                segment=1,
                threshold_m_s=threshold,
                n=len(w),
                stopped_n=(w > 0).sum(),
                mean_wait_s=w.mean(),
                stopped_mean_s=w[w > 0].mean(),
            )
        )
    for table, file in [
        (data, t4 / "journeys.csv"),
        (links, t4 / "associations.csv"),
        (balances, t4 / "balance.csv"),
        (counts, t5 / "gates.csv"),
        (pending, t5 / "censored.csv"),
        (od, t5 / "travel.csv"),
    ]:
        table.to_csv(file, index=False, float_format="%.6f")
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(t5 / "sensitivity.csv", index=False, float_format="%.6f")
    print(
        data.status.value_counts(),
        balances.to_string(index=False),
        counts.tail(len(scene.gates)),
        sep="\n",
    )
    if not args.tables_only:
        review(scene, tracks, links, t4 / "review.jpg")
        plots(scene, tracks, data, matrix, t5)


if __name__ == "__main__":
    main()
