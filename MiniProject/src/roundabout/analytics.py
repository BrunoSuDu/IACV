"""Observed queue delays and per-gate summaries. All times are absolute video seconds."""

import numpy as np
import pandas as pd

from .journeys import XY
from .scene import in_polygon


def speed(frames, points, fps, scale):
    """Trailing half-second displacement. Reject windows spanning long losses."""
    window = max(1, round(0.5 * fps))
    left = np.searchsorted(frames, frames - window, side="right") - 1
    elapsed = frames - frames[left]
    ok = (left >= 0) & (elapsed <= window + round(0.1 * fps))
    breaks = np.cumsum(np.diff(frames, prepend=frames[0]) > round(0.2 * fps))
    ok &= breaks == breaks[left]
    v = np.full(len(points), np.nan)
    v[ok] = np.linalg.norm(points[ok] - points[left[ok]], axis=1) * scale * fps / elapsed[ok]
    return v


def delays(scene, tracks, journeys, threshold):
    """Fill wait fields. Keep unreliable measurements and censored waits identifiable."""
    scale = scene.meters_per_pixel
    if not scale or scale <= 0 or threshold <= 0:
        raise ValueError("speed threshold and scene scale must be positive")
    fps = tracks.attrs["fps"]
    groups = dict(tuple(tracks[tracks.matched].groupby(["segment", "track_id"])))
    waits, censored = [], []
    for row in journeys.itertuples():
        entered = pd.notna(row.entry_gate)
        if not entered and row.reason != "shot_end_before_crossing":
            continue
        ids = list(map(int, row.track_ids.split("|")))
        a = pd.concat([groups[row.segment, i] for i in ids]).sort_values("frame")
        if entered:
            a = a[a.frame <= row.t_entry * fps]
        if a.empty:
            continue
        frames = a.frame.to_numpy()
        points = a[XY].to_numpy(float)
        v = speed(frames, points, fps, scale)
        for gate in scene.gates:
            if entered and gate.name != row.entry_gate:
                continue
            inside = in_polygon(gate.queue, points)
            slow = np.flatnonzero(inside & (v < threshold))
            join = frames[slow[0]] / fps if len(slow) else None
            if not entered:
                if join is not None and inside[-1]:
                    censored.append(
                        (
                            row.segment,
                            row.track_ids,
                            gate.name,
                            join,
                            frames[-1] / fps - join,
                            v[-1] < threshold,
                        )
                    )
                continue
            observed = inside & np.isfinite(v)
            flags = []
            if not observed.any():
                flags.append("insufficient_approach")
            if len(np.unique(a.track_id)) > 1:
                flags.append("fragmented")
            if np.any(np.diff(frames) > 0.2 * fps):
                flags.append("observation_gap")
            if inside[0] and len(slow) and slow[0] == np.argmax(observed):
                flags.append("already_slow")
            delay = row.t_entry - join if join is not None else (0.0 if observed.any() else None)
            waits.append((row.journey_id, join, delay, "|".join(flags) or "ok"))
    df = journeys.drop(columns=["wait_s", "t_queue_join"]).merge(
        pd.DataFrame(waits, columns=["journey_id", "t_queue_join", "wait_s", "wait_quality"]),
        on="journey_id",
        how="left",
    )
    pending = pd.DataFrame(
        censored, columns=["segment", "track_ids", "gate", "t_queue_join", "observed_s", "slow_at_cut"]
    )
    return df[list(journeys.columns) + ["wait_quality"]], pending


def summarise(scene, journeys):
    counts, od = [], []
    for seg in [*range(len(scene.segments)), "all"]:
        a = journeys if seg == "all" else journeys[journeys.segment == seg]
        for gate in scene.gate_names:
            arrivals = a[a.entry_gate == gate]
            w = arrivals.wait_s.dropna().astype(float)
            stopped = w[w > 0]
            reliable = arrivals.loc[arrivals.wait_quality == "ok", "wait_s"].astype(float)
            counts.append(
                dict(
                    segment=seg,
                    gate=gate,
                    entries=len(arrivals),
                    exits=int((a.exit_gate == gate).sum()),
                    wait_n=len(w),
                    mean_wait_s=w.mean(),
                    stopped_n=len(stopped),
                    stopped_mean_s=stopped.mean(),
                    reliable_n=len(reliable),
                    reliable_mean_s=reliable.mean(),
                )
            )
            for dest in scene.gate_names:
                complete = (arrivals.exit_gate == dest) & (arrivals.status == "complete")
                times = arrivals.loc[complete, "travel_time_s"].astype(float)
                od.append(
                    dict(
                        segment=seg,
                        entry=gate,
                        exit=dest,
                        n=len(times),
                        mean_s=times.mean(),
                        median_s=times.median(),
                        p90_s=times.quantile(0.9),
                    )
                )
    return pd.DataFrame(counts), pd.DataFrame(od)
