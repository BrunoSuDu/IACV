"""Aggregate the three manual passage evaluations, weighting each observation once."""

import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from score_journeys import SCENE_CLIPS, load_scene, score, window

OUT = ROOT / "results/T6"


def pair_ids(table):
    matched = table.dropna(subset=["vehicle_idx", "journey_id"])
    return set(zip(matched.vehicle_idx, matched.journey_id))


def clip_data(name, seg, bounds):
    scene = load_scene(ROOT / f"configs/scenes/{name}.toml")
    cap = cv2.VideoCapture(str(scene.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps > 0:
        raise IOError(scene.video_path)
    stem = f"{name}_{seg}"
    gt = pd.read_csv(ROOT / f"annotations/journeys/{stem}.csv")
    start, stop = bounds
    frames = gt[["t_entry", "t_exit", "t_queue_join"]] * fps
    outside = (frames.round() < start) | (frames.round() >= stop)
    if outside.any().any() or (frames - frames.round()).abs().gt(0.001).any().any():
        raise ValueError(f"{stem}: invalid frame time")
    if gt.duplicated(subset=["t_entry", "t_exit", "entry_gate", "exit_gate"]).any():
        raise ValueError(f"{stem}: check duplicate passage")
    if (gt.t_queue_join.notna() & (gt.wait_known.ne(1) | gt.t_entry.isna())).any():
        raise ValueError(f"{stem}: invalid wait")
    base = ROOT / "results" if name == "video_002" else ROOT / "results" / name
    pred = window(pd.read_csv(base / "T4/journeys.csv"), seg, fps, SCENE_CLIPS[name])
    pairs = pd.read_csv(base / f"T6/matches_{seg}.csv")
    errors = pd.read_csv(base / f"T6/errors_{seg}.csv")
    sensitivity = []
    for tol, penalty in [(0.75, 0.25), (0.75, 0), (0.25, 0), (0.5, 0), (1.25, 0)]:
        stats, _, other = score(gt, pred, scene.gate_names, tol=tol, gate_penalty=penalty)
        changes = len(pair_ids(pairs) ^ pair_ids(other))
        if penalty and changes:
            raise ValueError(f"{stem}: rerun tools/score_journeys.py")
        sensitivity.append(
            dict(
                clip=stem,
                tolerance_s=tol,
                gate_penalty_s=penalty,
                pair_set_difference=changes,
                **stats,
            )
        )
    data = pairs.merge(
        gt[["vehicle_idx", "wait_known", "t_queue_join"]],
        how="left",
        on="vehicle_idx",
        validate="many_to_one",
    )
    data = data.merge(
        pred[["journey_id", "wait_s", "wait_quality", "t_queue_join"]],
        how="left",
        on="journey_id",
        suffixes=("", "_system"),
        validate="many_to_one",
    )
    data["manual_wait_s"] = (
        (data.gt_t_entry - data.t_queue_join)
        .fillna(0)
        .where(data.wait_known.eq(1) & data.gt_t_entry.notna())
    )
    # An exit-only record may have had a queue episode before the evaluation clip.
    data["system_wait_s"] = data.wait_s.where(data.system_t_entry.notna())
    data["wait_bias_s"] = data.system_wait_s - data.manual_wait_s
    np.testing.assert_allclose(data.wait_bias_s.abs(), data.wait_abs_s, atol=1e-6)
    return data.assign(clip=stem), errors.assign(clip=stem), sensitivity


def wait_stats(data):
    a = data.dropna(subset=["wait_abs_s"])
    slow = a.manual_wait_s.gt(0)
    detected = a.system_wait_s.gt(0)
    return dict(
        wait_pairs=len(a),
        manual_mean_s=a.manual_wait_s.mean(),
        system_mean_s=a.system_wait_s.mean(),
        bias_s=a.wait_bias_s.mean(),
        wait_mae_s=a.wait_abs_s.mean(),
        wait_p90_s=a.wait_abs_s.quantile(0.9),
        manual_waiting_n=slow.sum(),
        manual_waiting_mae_s=a.loc[slow, "wait_abs_s"].mean(),
        both_wait=(slow & detected).sum(),
        manual_only_wait=(slow & ~detected).sum(),
        system_only_wait=(~slow & detected).sum(),
        neither_wait=(~slow & ~detected).sum(),
    )


def summary(clip, data, counts):
    entry = counts[counts.kind == "entry"]
    ex = counts[counts.kind == "exit"]
    travel = data.travel_abs_s.dropna()
    return dict(
        clip=clip,
        manual=data.vehicle_idx.count(),
        system=data.journey_id.count(),
        matched=len(data.dropna(subset=["vehicle_idx", "journey_id"])),
        ambiguous=data.ambiguous.eq(True).sum(),
        entries_manual=entry.truth.sum(),
        entries_system=entry.system.sum(),
        exits_manual=ex.truth.sum(),
        exits_system=ex.system.sum(),
        entry_l1=entry.error.abs().sum(),
        exit_l1=ex.error.abs().sum(),
        count_mae=counts.loc[counts.kind != "od", "error"].abs().mean(),
        od_l1=counts.loc[counts.kind == "od", "error"].abs().sum(),
        entry_compared=data.entry_correct.count(),
        entry_correct=data.entry_correct.sum(),
        exit_compared=data.exit_correct.count(),
        exit_correct=data.exit_correct.sum(),
        manual_complete=len(data.dropna(subset=["gt_t_entry", "gt_t_exit"])),
        single_id=data.single_id.sum(),
        travel_pairs=len(travel),
        travel_mae_s=travel.mean(),
        travel_p90_s=travel.quantile(0.9),
        **wait_stats(data),
    )


def plot(waits, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.14, top=0.82, wspace=0.12)
    top = max(waits.manual_wait_s.max(), waits.system_wait_s.max()) + 1
    for ax, (clip, a) in zip(axes, waits.groupby("clip")):
        ax.plot([0, top], [0, top], "--", color="#a6b0bd", zorder=1)
        for (x, y), group in a.groupby(["manual_wait_s", "system_wait_s"]):
            ax.scatter(
                x,
                y,
                color="#037971" if x * y or x == y else "#ce5425",
                alpha=0.78,
                s=28 if len(group) == 1 else 100,
                zorder=2,
            )
        ax.set_title(f"{clip}   ·   n = {len(a)}", fontsize=11)
        ax.set_xlabel("Manual wait (s)")
        ax.set(xlim=(-1, top), ylim=(-1, top), aspect="equal")
        ax.text(
            0.96,
            0.05,
            f"Both zero: {(a.manual_wait_s.eq(0) & a.system_wait_s.eq(0)).sum()}",
            transform=ax.transAxes,
            ha="right",
            fontsize=9,
        )
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("System wait (s)")
    fig.suptitle(
        "Waiting time per vehicle   /   Orange indicates disagreement on whether it waited",
        fontsize=13,
    )
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main():
    records, counts, checks = [], [], []
    for name, clips in SCENE_CLIPS.items():
        for seg, bounds in clips.items():
            a, e, sensitivity = clip_data(name, seg, bounds)
            records.append(a)
            counts.append(e)
            checks.extend(sensitivity)
    pairs = pd.concat(records, ignore_index=True)
    errors = pd.concat(counts, ignore_index=True)
    rows, gate_waits = [], []
    for clip, a in pairs.groupby("clip"):
        rows.append(summary(clip, a, errors[errors["clip"] == clip]))
        for gate, b in a.groupby("gt_entry"):
            gate_waits.append(dict(clip=clip, gate=gate, **wait_stats(b)))
    rows.append(summary("all", pairs, errors))
    result = pd.DataFrame(rows)
    waits = pairs.dropna(subset=["wait_abs_s"]).sort_values("wait_abs_s", ascending=False)
    cols = [
        "clip",
        "vehicle_idx",
        "journey_id",
        "track_ids",
        "gt_entry",
        "gt_t_entry",
        "t_queue_join",
        "t_queue_join_system",
        "manual_wait_s",
        "system_wait_s",
        "wait_bias_s",
        "wait_abs_s",
        "wait_quality",
    ]
    for name, table in [
        ("summary", result),
        ("gate_waits", pd.DataFrame(gate_waits)),
        ("wait_pairs", waits[cols]),
        ("pairing_sensitivity", pd.DataFrame(checks)),
    ]:
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")
    plot(waits, OUT / "wait_comparison.png")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
