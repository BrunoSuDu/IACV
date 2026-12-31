"""Evaluate absolute-time passage logs. Gates never decide whether a pair is allowed."""

import argparse

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from annotate_journeys import CLIPS, SCENE_CLIPS, ROOT, load_scene


def window(table, seg, fps, clips=CLIPS):
    start, stop = clips[seg]
    a = table[table.segment == seg].copy()
    for event in ("entry", "exit"):
        col = "t_" + event
        keep = (a[col] >= start / fps - 1e-6) & (a[col] < stop / fps - 1e-6)
        a.loc[~keep, [col, event + "_gate"]] = np.nan
    return a.dropna(subset=["t_entry", "t_exit"], how="all").reset_index(drop=True)


def score(gt, pred, gates, tol=0.75, gate_penalty=0.25):
    """Report unpaired counts and OD, then pair vehicles whose times agree inside a tolerance.

    Times alone decide which pairs are allowed, so a wrong gate is still paired and counted.
    `gate_penalty` (seconds) only ranks the allowed pairs: it stops two vehicles that cross
    different gates at almost the same moment from being swapped."""
    errors = []
    for kind, cols in [
        ("entry", ["entry_gate"]),
        ("exit", ["exit_gate"]),
        ("od", ["entry_gate", "exit_gate"]),
    ]:
        keys = gates if len(cols) == 1 else pd.MultiIndex.from_product([gates, gates])

        def counts(df):
            return df.groupby(cols).size().reindex(keys, fill_value=0)

        for key, actual, estimate in zip(keys, counts(gt), counts(pred)):
            errors.append(
                dict(
                    kind=kind,
                    gate=key if isinstance(key, str) else ">".join(key),
                    truth=actual,
                    system=estimate,
                    error=estimate - actual,
                )
            )
    cost = np.zeros((len(gt), len(pred)))
    shared = np.zeros_like(cost)
    mismatch = np.zeros_like(cost)
    for col in ["t_entry", "t_exit"]:
        diff = np.abs(gt[col].to_numpy(float)[:, None] - pred[col].to_numpy(float)[None, :])
        shared += np.isfinite(diff)
        cost += np.nan_to_num(diff, nan=0)
        gate = col.replace("t_", "") + "_gate"
        differs = gt[gate].to_numpy(object)[:, None] != pred[gate].to_numpy(object)[None, :]
        mismatch += np.isfinite(diff) & differs
    cost = np.where(shared > 0, cost / np.maximum(shared, 1), np.inf)
    cost[cost > tol] = 1e6
    # Prefer matches supported by both events when a one-sided alternative is close.
    cost += (shared == 1) * 0.1 + gate_penalty * mismatch / np.maximum(shared, 1)
    pairs = []
    for i, j in zip(*linear_sum_assignment(cost)):
        if cost[i, j] >= 1e6:
            continue
        a, b = gt.iloc[i], pred.iloc[j]
        record = dict(
            vehicle_idx=a.vehicle_idx,
            journey_id=b.journey_id,
            track_ids=b.track_ids,
            gt_entry=a.entry_gate,
            system_entry=b.entry_gate,
            gt_exit=a.exit_gate,
            system_exit=b.exit_gate,
            gt_t_entry=a.t_entry,
            system_t_entry=b.t_entry,
            gt_t_exit=a.t_exit,
            system_t_exit=b.t_exit,
            ambiguous=(cost[i] < 1e6).sum() > 1 or (cost[:, j] < 1e6).sum() > 1,
        )
        for side in ["entry", "exit"]:
            col = side + "_gate"
            if pd.notna(a[col]) and pd.notna(b[col]):
                record[side + "_correct"] = int(a[col] == b[col])
        if shared[i, j] == 2:
            record["travel_abs_s"] = abs((a.t_exit - a.t_entry) - (b.t_exit - b.t_entry))
            record["single_id"] = int("|" not in str(b.track_ids))
        if a.wait_known == 1 and pd.notna(a.t_entry) and pd.notna(b.wait_s) and pd.notna(b.t_entry):
            wait = a.t_entry - a.t_queue_join if pd.notna(a.t_queue_join) else 0
            record["wait_abs_s"] = abs(wait - b.wait_s)
        pairs.append(record)
    result = dict(
        truth=len(gt),
        system=len(pred),
        matched=len(pairs),
        missed=len(gt) - len(pairs),
        extra=len(pred) - len(pairs),
        ambiguous=sum(int(p["ambiguous"]) for p in pairs),
        od_l1=sum(abs(r["error"]) for r in errors if r["kind"] == "od"),
        complete_truth=int(gt[["t_entry", "t_exit"]].notna().all(axis=1).sum()),
        single_id_matches=sum(r.get("single_id", 0) for r in pairs),
    )
    for name in ("entry_correct", "exit_correct", "travel_abs_s", "wait_abs_s"):
        values = [r[name] for r in pairs if name in r]
        result[name + "_n"] = len(values)
        result[name + "_mean"] = np.mean(values) if values else np.nan
    matched_gt = {r["vehicle_idx"] for r in pairs}
    matched_pred = {r["journey_id"] for r in pairs}
    for r in gt.itertuples():
        if r.vehicle_idx not in matched_gt:
            pairs.append(
                dict(
                    vehicle_idx=r.vehicle_idx,
                    gt_entry=r.entry_gate,
                    gt_exit=r.exit_gate,
                    gt_t_entry=r.t_entry,
                    gt_t_exit=r.t_exit,
                )
            )
    for r in pred.itertuples():
        if r.journey_id not in matched_pred:
            pairs.append(
                dict(
                    journey_id=r.journey_id,
                    track_ids=r.track_ids,
                    system_entry=r.entry_gate,
                    system_exit=r.exit_gate,
                    system_t_entry=r.t_entry,
                    system_t_exit=r.t_exit,
                )
            )
    return result, pd.DataFrame(errors), pd.DataFrame(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENE_CLIPS, default="video_002")
    parser.add_argument("--segment", type=int, nargs="+")
    args = parser.parse_args()
    clips = SCENE_CLIPS[args.scene]
    segments = args.segment or list(clips)
    if not set(segments).issubset(clips):
        parser.error("Invalid segment for the selected scene")
    scene = load_scene(ROOT / f"configs/scenes/{args.scene}.toml")
    cap = cv2.VideoCapture(str(scene.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps <= 0:
        parser.error(f"cannot obtain frame rate from {scene.video_path}")
    base = ROOT / "results"
    if scene.name != "video_002":
        base = base / scene.name
    predictions = base / "T4/journeys.csv"
    if not predictions.exists():
        parser.error(f"Missing system journeys: {predictions}")
    pred = pd.read_csv(predictions)
    output = base / "T6"
    output.mkdir(parents=True, exist_ok=True)
    for seg in segments:
        path = ROOT / f"annotations/journeys/{scene.name}_{seg}.csv"
        if not path.exists():
            parser.error(f"blind annotations required: {path}")
        gt = pd.read_csv(path)
        if (gt.t_entry.notna() & ~gt.wait_known.isin([0, 1])).any():
            parser.error("specify each wait with q, 0 or ? before scoring")
        if (
            gt.empty
            or gt.vehicle_idx.duplicated().any()
            or (gt.segment != seg).any()
            or (gt.t_exit <= gt.t_entry).any()
            or (gt.t_queue_join > gt.t_entry).any()
            or gt[["t_entry", "t_exit"]].isna().all(axis=1).any()
        ):
            parser.error(f"check missing, duplicate or out-of-order annotations in {path}")
        for event in ("entry", "exit"):
            if (gt["t_" + event].notna() != gt[event + "_gate"].isin(scene.gate_names)).any():
                parser.error(f"check {event} gate/time pairs")
        stats, errors, pairs = score(window(gt, seg, fps, clips), window(pred, seg, fps, clips), scene.gate_names)
        print(seg, stats)
        for name, table in [("metrics", pd.DataFrame([stats])), ("errors", errors), ("matches", pairs)]:
            table.to_csv(output / f"{name}_{seg}.csv", index=False)


if __name__ == "__main__":
    main()
