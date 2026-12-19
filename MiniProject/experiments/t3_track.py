"""Task 3 experiments: motion analysis, tracker ablations, proxy metrics, and inspection mosaics.

    python experiments/t3_track.py configs/scenes/video_002.toml

Produces under results/T3/:
  * motion_stats.json         camera drift vs vehicle displacement, consecutive-frame IoU,
                              detection confidence distribution, ROI margin counts, Task 2 timing check
  * tracker_comparison.csv    all tracker variants and ablations over the full video
  * per_shot_metrics.csv      per-shot breakdown for key variants
  * frag_candidates.csv       fragmentation candidates for the main ByteTrack model
  * idsw_candidates.csv       ID-switch / kinematic-jump candidates for the main ByteTrack model
  * stationary_and_short_tracks.csv   stationary / short tracks for the main ByteTrack model
  * input_size_comparison.csv detector input size (every cached size) x stage-2 rule, per shot
  * interior_ends.csv         moving tracks that end inside the frame, the list behind
                              inspect_incomplete_causes.jpg
  * inspect_*.jpg             visual verification strips for manual inspection (never summarise
                              failure modes without looking at these images)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from roundabout.det_eval import box_iou  # noqa: E402
from roundabout.scene import Scene, in_polygon, load_scene  # noqa: E402
from roundabout.stabilize import transform_points  # noqa: E402
from roundabout.track import (  # noqa: E402
    filter_detections_roi,
    linear_assignment,
    save_tracks,
)
from roundabout.track_viz import track_color  # noqa: E402
from track_video import (  # noqa: E402
    default_dets_path,
    load_caches,
    make_tracker,
    resolve_path,
    run_tracker_cached,
)


# ---------------------------------------------------------------------------
# 1. Motion, IoU, ROI margin, and Task 2 latency diagnostics
# ---------------------------------------------------------------------------

def compute_motion_stats(scene: Scene, cache: dict, dets_path: Path, stab_path: Path) -> dict:
    frames = cache["frames"]
    segments = cache["segment"]
    Hs = cache["H"]
    det_xyxy = cache["det_xyxy"]
    det_conf = cache["det_conf"]
    starts = cache["starts"]
    ends = cache["ends"]
    fps = float(cache["fps"])

    with np.load(stab_path, allow_pickle=False) as s:
        stab_ok = s["ok"].astype(bool)
        stab_held = s["held"].astype(bool)
        stab_ms = s["ms"].astype(np.float32)
    with np.load(dets_path, allow_pickle=False) as d:
        det_frame = d["frame"].astype(np.int32)
        det_ms = d["ms"].astype(np.float32)

    # Camera displacement between consecutive successful registrations within each shot
    gate_pts = np.vstack(
        [np.vstack([g.entry_line, g.exit_line]) for g in scene.gates] + [scene.ring.center[None, :]]
    ).astype(np.float64)
    reg_idx = np.flatnonzero((~stab_held) & stab_ok)
    step_med, step_max, rate_med = [], [], []
    for a, b in zip(reg_idx[:-1], reg_idx[1:]):
        if segments[a] != segments[b]:
            continue
        dt_f = int(frames[b] - frames[a])
        pa = transform_points(np.linalg.inv(Hs[a]), gate_pts)
        pb = transform_points(np.linalg.inv(Hs[b]), gate_pts)
        dist = np.linalg.norm(pb - pa, axis=1)
        step_med.append(float(np.median(dist)))
        step_max.append(float(dist.max()))
        rate_med.append(float(np.median(dist) / dt_f))

    # Map all detection centres to reference coords once
    idx_in_frames = np.searchsorted(frames, det_frame)
    cx = 0.5 * (det_xyxy[:, 0] + det_xyxy[:, 2])
    cy = 0.5 * (det_xyxy[:, 1] + det_xyxy[:, 3])
    H_det = Hs[idx_in_frames]
    denom = H_det[:, 2, 0] * cx + H_det[:, 2, 1] * cy + H_det[:, 2, 2]
    cx_r = (H_det[:, 0, 0] * cx + H_det[:, 0, 1] * cy + H_det[:, 0, 2]) / denom
    cy_r = (H_det[:, 1, 0] * cx + H_det[:, 1, 1] * cy + H_det[:, 1, 2]) / denom

    poly = scene.roi.astype(np.float32)
    roi_dists = np.array(
        [cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in zip(cx_r, cy_r)],
        dtype=np.float32,
    )
    roi_margin_counts = {}
    for m in (0, 5, 10, 15):
        k = roi_dists >= -float(m)
        roi_margin_counts[f"margin_{m}px"] = {
            "kept_all": int(k.sum()),
            "total_all": int(len(k)),
            "kept_pct": round(100.0 * float(k.mean()), 2),
            "kept_conf_ge_0_5": int((k & (det_conf >= 0.5)).sum()),
        }

    # Consecutive-frame vehicle displacement and IoU inside ROI (margin=5px, conf>=0.5)
    in_roi = roi_dists >= -5.0
    disps_all, ious_all = [], []
    disps_mov, ious_mov = [], []
    prev_boxes, prev_seg = None, None
    for i in range(len(frames)):
        seg = int(segments[i])
        s, e = int(starts[i]), int(ends[i])
        mask = in_roi[s:e] & (det_conf[s:e] >= 0.5)
        b = det_xyxy[s:e][mask]
        if prev_seg == seg and prev_boxes is not None and len(prev_boxes) and len(b):
            iou_m = box_iou(prev_boxes, b)
            matches, _, _ = linear_assignment(1.0 - iou_m, 0.8)
            for pi, ci in matches:
                p_c = 0.5 * (prev_boxes[pi, :2] + prev_boxes[pi, 2:])
                c_c = 0.5 * (b[ci, :2] + b[ci, 2:])
                d = float(np.linalg.norm(c_c - p_c))
                v = float(iou_m[pi, ci])
                disps_all.append(d)
                ious_all.append(v)
                if d >= 1.5:
                    disps_mov.append(d)
                    ious_mov.append(v)
        prev_boxes, prev_seg = b, seg

    da, ia = np.asarray(disps_all), np.asarray(ious_all)
    dm, im = np.asarray(disps_mov), np.asarray(ious_mov)

    def _pcts(arr: np.ndarray, qs=(1, 5, 10, 50, 95, 99)) -> dict:
        return {f"p{q}": round(float(np.percentile(arr, q)), 4) for q in qs}

    # Task 2 detector timing check (15.9 ms mean vs 9.7 ms standalone)
    attempted_stab = (~stab_held) | (~stab_ok)
    return {
        "scene": scene.name,
        "n_frames": int(len(frames)),
        "fps": fps,
        "stabilisation_cache": {
            "registrations_attempted": int(attempted_stab.sum()),
            "registrations_failed": int((~stab_ok).sum()),
            "avg_ms_per_frame": round(float(stab_ms.mean()), 3),
            "reg_median_ms": round(float(np.median(stab_ms[attempted_stab])), 2),
        },
        "camera_motion": {
            "step_15f_median_px": round(float(np.median(step_med)), 4),
            "step_15f_p95_px": round(float(np.percentile(step_med, 95)), 4),
            "step_15f_maxpt_median_px": round(float(np.median(step_max)), 4),
            "per_frame_rate_median_px": round(float(np.median(rate_med)), 4),
            "per_frame_rate_p95_px": round(float(np.percentile(rate_med, 95)), 4),
            "per_frame_rate_max_px": round(float(np.max(rate_med)), 4),
        },
        "vehicle_motion_all_roi_conf05": {
            "n_pairs": int(len(da)),
            "disp_px": _pcts(da, (10, 25, 50, 75, 95, 99)),
            "iou": _pcts(ia, (1, 5, 10, 25, 50)),
        },
        "vehicle_motion_moving_ge1p5px": {
            "n_pairs": int(len(dm)),
            "share_pct": round(100.0 * len(dm) / max(len(da), 1), 2),
            "disp_px": _pcts(dm, (10, 25, 50, 75, 95, 99)),
            "iou": _pcts(im, (1, 5, 10, 25, 50)),
        },
        "roi_filtering": roi_margin_counts,
        "task2_detector_ms_diagnostic": {
            "mean_ms": round(float(det_ms.mean()), 2),
            "median_ms": round(float(np.median(det_ms)), 2),
            "p95_ms": round(float(np.percentile(det_ms, 95)), 2),
            "frame0_cold_start_ms": round(float(det_ms[0]), 2),
            "first_600_mean_ms": round(float(det_ms[:600].mean()), 2),
            "first_600_excl_f0_mean_ms": round(float(det_ms[1:600].mean()), 2),
            "after_600_mean_ms": round(float(det_ms[600:].mean()), 2),
            "after_600_median_ms": round(float(np.median(det_ms[600:])), 2),
            "after_600_p95_ms": round(float(np.percentile(det_ms[600:], 95)), 2),
        },
    }


# ---------------------------------------------------------------------------
# 2. Unlabelled proxy metrics and candidate extraction
# ---------------------------------------------------------------------------

def _near_arm_border(x: float, y: float, w: int = 1920, h: int = 1080, margin: float = 95.0) -> bool:
    return x <= margin or x >= (w - margin) or y <= margin or y >= (h - margin)


def analyse_tracks(
    df: pd.DataFrame,
    scene: Scene,
    fps: float,
    *,
    width: int = 1920,
    height: int = 1080,
    border_margin: float = 95.0,
    stationary_span_px: float = 50.0,
    frag_max_dt_s: float = 2.0,
    frag_max_dist_px: float = 75.0,
    idsw_speed_px_per_f: float = 15.0,
    idsw_min_step_px: float = 25.0,
    idsw_area_ratio: float = 2.2,
    segment_filter: int | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute unlabelled MOT proxy metrics and extract candidate failure lists.

    Returns ``(metrics_dict, track_summary_df, frag_candidates_df, idsw_candidates_df)``.
    """
    sub = df if segment_filter is None else df[df["segment"] == segment_filter]
    if len(sub) == 0:
        empty = pd.DataFrame()
        return {"n_tracks": 0}, empty, empty, empty

    seg_bounds = {i: (a, b) for i, (a, b) in enumerate(scene.segments)}
    track_rows = []
    idsw_rows = []

    mid_coast_rows = 0
    tail_coast_rows = 0

    for tid, grp in sub.groupby("track_id", sort=False):
        seg = int(grp["segment"].iloc[0])
        seg_start, seg_end = seg_bounds[seg]
        frames_all = grp["frame"].to_numpy(dtype=np.int32)
        matched_mask = grp["matched"].to_numpy(dtype=bool)
        n_total = len(grp)
        n_matched = int(matched_mask.sum())
        if n_matched == 0:
            continue

        m = grp[matched_mask]
        mf = m["frame"].to_numpy(dtype=np.int32)
        mx = m["cx_ref"].to_numpy(dtype=np.float64)
        my = m["cy_ref"].to_numpy(dtype=np.float64)
        mx1 = m["x1"].to_numpy(dtype=np.float64)
        my1 = m["y1"].to_numpy(dtype=np.float64)
        mx2 = m["x2"].to_numpy(dtype=np.float64)
        my2 = m["y2"].to_numpy(dtype=np.float64)

        f_start, f_end = int(mf[0]), int(mf[-1])
        # Separate mid-track coasting (bridged gap) from trailing coasting (before expiry)
        is_coast = ~matched_mask
        mid_c = int((is_coast & (frames_all < f_end)).sum())
        tail_c = int((is_coast & (frames_all > f_end)).sum())
        mid_coast_rows += mid_c
        tail_coast_rows += tail_c

        span_px = float(np.hypot(mx.max() - mx.min(), my.max() - my.min()))
        net_disp = float(np.hypot(mx[-1] - mx[0], my[-1] - my[0]))
        dur_matched_s = (f_end - f_start) / fps
        dur_total_s = (int(frames_all[-1]) - int(frames_all[0])) / fps
        is_stationary = span_px < stationary_span_px

        start_border = _near_arm_border(mx[0], my[0], width, height, border_margin)
        end_border = _near_arm_border(mx[-1], my[-1], width, height, border_margin)
        trunc_start = f_start <= seg_start + 15
        trunc_end = f_end >= seg_end - 15
        crossed_ring = bool(scene.ring.contains(np.column_stack((mx, my))).any())

        # Estimate exit velocity over last up to 5 matched observations (px/frame in ref coords)
        if len(mf) >= 2:
            k = min(5, len(mf) - 1)
            dt_v = max(1, int(mf[-1] - mf[-1 - k]))
            vx_end = float((mx[-1] - mx[-1 - k]) / dt_v)
            vy_end = float((my[-1] - my[-1 - k]) / dt_v)
        else:
            vx_end = vy_end = 0.0

        track_rows.append(
            {
                "track_id": int(tid),
                "segment": seg,
                "f_start": f_start,
                "f_end": f_end,
                "n_rows": n_total,
                "n_matched": n_matched,
                "n_mid_coast": mid_c,
                "n_tail_coast": tail_c,
                "dur_s": dur_matched_s,
                "dur_total_s": dur_total_s,
                "x_start": float(mx[0]),
                "y_start": float(my[0]),
                "x_end": float(mx[-1]),
                "y_end": float(my[-1]),
                "vx_end": vx_end,
                "vy_end": vy_end,
                "span_px": span_px,
                "net_disp_px": net_disp,
                "mean_score": float(m["score"].mean()),
                "is_stationary": is_stationary,
                "start_border": start_border,
                "end_border": end_border,
                "trunc_start": trunc_start,
                "trunc_end": trunc_end,
                "crossed_ring": crossed_ring,
            }
        )

        # ID-switch candidate checks on consecutive matched steps
        if len(mf) >= 2:
            dt = np.diff(mf)
            dx = np.diff(mx)
            dy = np.diff(my)
            step = np.hypot(dx, dy)
            speed = step / np.maximum(dt, 1)
            areas = np.maximum((mx2 - mx1) * (my2 - my1), 1.0)
            aratio = np.maximum(areas[1:] / areas[:-1], areas[:-1] / areas[1:])
            # Boxes near raw image border naturally change area as vehicle enters/exits
            near_raw_edge = (
                (mx1[:-1] < 20) | (mx2[:-1] > width - 20) | (my1[:-1] < 20) | (my2[:-1] > height - 20)
                | (mx1[1:] < 20) | (mx2[1:] > width - 20) | (my1[1:] < 20) | (my2[1:] > height - 20)
            )
            bad_jump = (speed > idsw_speed_px_per_f) & (step > idsw_min_step_px)
            bad_area = (dt <= 3) & (aratio > idsw_area_ratio) & (~near_raw_edge)
            for k_idx in np.flatnonzero(bad_jump | bad_area):
                reason = []
                if bad_jump[k_idx]:
                    reason.append("pos_jump")
                if bad_area[k_idx]:
                    reason.append("area_jump")
                idsw_rows.append(
                    {
                        "track_id": int(tid),
                        "segment": seg,
                        "frame_prev": int(mf[k_idx]),
                        "frame_curr": int(mf[k_idx + 1]),
                        "dt_frames": int(dt[k_idx]),
                        "step_px": round(float(step[k_idx]), 1),
                        "speed_px_f": round(float(speed[k_idx]), 2),
                        "area_ratio": round(float(aratio[k_idx]), 2),
                        "cx_ref": round(float(mx[k_idx + 1]), 1),
                        "cy_ref": round(float(my[k_idx + 1]), 1),
                        "reason": "+".join(reason),
                    }
                )

    tdf = pd.DataFrame(track_rows)

    # Fragmentation candidates: track A ends strictly inside ROI interior (not border, not shot end),
    # and track B starts within [-2 frames, +frag_max_dt_s] within frag_max_dist_px (static or extrapolated)
    max_dt_f = int(round(frag_max_dt_s * fps))
    frag_rows = []
    for seg_id, sg in tdf.groupby("segment", sort=False):
        ending = sg[(~sg["end_border"]) & (~sg["trunc_end"])]
        if len(ending) == 0:
            continue
        b_ids = sg["track_id"].to_numpy()
        b_fs = sg["f_start"].to_numpy()
        b_xs = sg["x_start"].to_numpy()
        b_ys = sg["y_start"].to_numpy()
        b_durs = sg["dur_s"].to_numpy()

        for row in ending.itertuples(index=False):
            dt_arr = b_fs - row.f_end
            cand_mask = (b_ids != row.track_id) & (dt_arr >= -2) & (dt_arr <= max_dt_f)
            if not cand_mask.any():
                continue
            cand_idx = np.flatnonzero(cand_mask)
            best = None
            for ci in cand_idx:
                dt_f = int(dt_arr[ci])
                d_static = float(np.hypot(b_xs[ci] - row.x_end, b_ys[ci] - row.y_end))
                dt_ext = max(0, min(dt_f, int(round(1.0 * fps))))
                px = row.x_end + row.vx_end * dt_ext
                py = row.y_end + row.vy_end * dt_ext
                d_extrap = float(np.hypot(b_xs[ci] - px, b_ys[ci] - py))
                d_min = min(d_static, d_extrap)
                if d_min <= frag_max_dist_px:
                    if best is None or d_min < best[0]:
                        best = (d_min, d_static, d_extrap, dt_f, ci)
            if best is not None:
                d_min, d_static, d_extrap, dt_f, ci = best
                frag_rows.append(
                    {
                        "segment": int(seg_id),
                        "track_a": int(row.track_id),
                        "track_b": int(b_ids[ci]),
                        "f_end_a": int(row.f_end),
                        "f_start_b": int(b_fs[ci]),
                        "dt_frames": dt_f,
                        "dt_s": round(dt_f / fps, 3),
                        "dist_static_px": round(d_static, 1),
                        "dist_extrap_px": round(d_extrap, 1),
                        "x_end_a": round(float(row.x_end), 1),
                        "y_end_a": round(float(row.y_end), 1),
                        "dur_a_s": round(float(row.dur_s), 2),
                        "dur_b_s": round(float(b_durs[ci]), 2),
                        "a_stationary": bool(row.is_stationary),
                    }
                )

    frag_df = pd.DataFrame(frag_rows)
    idsw_df = pd.DataFrame(idsw_rows)

    # Deduplicate consecutive ID-switch flags within 5 frames on the same track
    if len(idsw_df):
        idsw_df = idsw_df.sort_values(["track_id", "frame_curr"]).reset_index(drop=True)
        keep_idsw = []
        last_seen: dict[int, int] = {}
        for r in idsw_df.itertuples():
            prev_f = last_seen.get(r.track_id, -100)
            if r.frame_curr - prev_f > 5:
                keep_idsw.append(r.Index)
                last_seen[r.track_id] = r.frame_curr
        idsw_df = idsw_df.loc[keep_idsw].reset_index(drop=True)

    # Close-encounter mutual-swap detector (distinct from single-track jumps)
    swap_rows = _detect_close_swaps(sub, fps)
    if swap_rows:
        swap_df = pd.DataFrame(swap_rows)
        idsw_df = pd.concat([idsw_df, swap_df], ignore_index=True)

    # Summary metrics
    n_tracks = len(tdf)
    mov = tdf[~tdf["is_stationary"]]
    stat = tdf[tdf["is_stationary"]]
    mov_eval = mov[(~mov["trunc_start"]) & (~mov["trunc_end"])]
    arm_to_arm = mov_eval[mov_eval["start_border"] & mov_eval["end_border"]]
    arm_or_ring = mov_eval[mov_eval["start_border"] & (mov_eval["end_border"] | mov_eval["crossed_ring"])]

    total_rows = len(sub)
    coast_pct = 100.0 * float((~sub["matched"]).mean()) if total_rows else 0.0
    mid_coast_pct = 100.0 * mid_coast_rows / max(total_rows, 1)
    tail_coast_pct = 100.0 * tail_coast_rows / max(total_rows, 1)

    metrics = {
        "n_tracks": int(n_tracks),
        "n_moving": int(len(mov)),
        "n_stationary": int(len(stat)),
        "n_short_lt1s": int((tdf["dur_s"] < 1.0).sum()),
        "n_rows": int(total_rows),
        "dur_all_med_s": round(float(tdf["dur_s"].median()), 2) if n_tracks else 0.0,
        "dur_mov_med_s": round(float(mov["dur_s"].median()), 2) if len(mov) else 0.0,
        "dur_mov_mean_s": round(float(mov["dur_s"].mean()), 2) if len(mov) else 0.0,
        "dur_mov_p95_s": round(float(mov["dur_s"].quantile(0.95)), 2) if len(mov) else 0.0,
        "coast_pct": round(coast_pct, 2),
        "mid_coast_pct": round(mid_coast_pct, 2),
        "tail_coast_pct": round(tail_coast_pct, 2),
        "n_mov_non_trunc": int(len(mov_eval)),
        "n_arm_to_arm": int(len(arm_to_arm)),
        "complete_arm2arm_pct": round(100.0 * len(arm_to_arm) / max(len(mov_eval), 1), 1),
        "complete_or_ring_pct": round(100.0 * len(arm_or_ring) / max(len(mov_eval), 1), 1),
        "n_frag_cand": int(len(frag_df)),
        "n_frag_moving": int((~frag_df["a_stationary"]).sum()) if len(frag_df) else 0,
        "n_idsw_cand": int(len(idsw_df)),
    }
    return metrics, tdf, frag_df, idsw_df


def _detect_close_swaps(df: pd.DataFrame, fps: float, close_px: float = 48.0) -> list[dict]:
    """Flag pairs of tracks that approach within close_px and both turn > 75 deg simultaneously."""
    del fps
    m = df[df["matched"]]
    if len(m) == 0:
        return []
    # Build per-track lookup for fast velocity checks
    by_tid: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tid, g in m.groupby("track_id", sort=False):
        if len(g) < 12:
            continue
        by_tid[int(tid)] = (
            g["frame"].to_numpy(np.int32),
            g["cx_ref"].to_numpy(np.float64),
            g["cy_ref"].to_numpy(np.float64),
        )
    # Check close pairs every 3rd frame
    swaps: list[dict] = []
    seen_pairs: set[tuple[int, int]] = set()
    for f_idx, fg in m.groupby("frame", sort=False):
        if int(f_idx) % 3 != 0 or len(fg) < 2:
            continue
        tids = fg["track_id"].to_numpy(np.int32)
        xs = fg["cx_ref"].to_numpy(np.float64)
        ys = fg["cy_ref"].to_numpy(np.float64)
        seg = int(fg["segment"].iloc[0])
        dx = xs[:, None] - xs[None, :]
        dy = ys[:, None] - ys[None, :]
        dmat = np.hypot(dx, dy)
        ii, jj = np.where(np.triu(dmat <= close_px, k=1))
        for a_i, b_i in zip(ii, jj):
            ta, tb = int(tids[a_i]), int(tids[b_i])
            pair = (min(ta, tb), max(ta, tb))
            if pair in seen_pairs or ta not in by_tid or tb not in by_tid:
                continue
            # Check heading change before vs after f_idx for both tracks
            ang_changes = []
            for t_id in pair:
                fr, tx, ty = by_tid[t_id]
                pos = int(np.searchsorted(fr, f_idx))
                if pos < 5 or pos + 5 >= len(fr):
                    break
                v1 = np.array([tx[pos] - tx[pos - 5], ty[pos] - ty[pos - 5]])
                v2 = np.array([tx[pos + 5] - tx[pos], ty[pos + 5] - ty[pos]])
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 < 8.0 or n2 < 8.0:
                    break
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                ang_changes.append(float(np.degrees(np.arccos(cos_a))))
            if len(ang_changes) == 2 and min(ang_changes) > 75.0:
                seen_pairs.add(pair)
                swaps.append(
                    {
                        "track_id": ta,
                        "segment": seg,
                        "frame_prev": int(f_idx),
                        "frame_curr": int(f_idx),
                        "dt_frames": 0,
                        "step_px": round(float(dmat[a_i, b_i]), 1),
                        "speed_px_f": round(min(ang_changes), 1),
                        "area_ratio": 1.0,
                        "cx_ref": round(0.5 * (xs[a_i] + xs[b_i]), 1),
                        "cy_ref": round(0.5 * (ys[a_i] + ys[b_i]), 1),
                        "reason": f"close_swap(#{ta},#{tb})",
                    }
                )
    return swaps


# ---------------------------------------------------------------------------
# 3. Visual inspection strip/mosaic generator
# ---------------------------------------------------------------------------

def _crop_with_tracks(
    cap: cv2.VideoCapture,
    frame_idx: int,
    center_ref: tuple[float, float],
    H: np.ndarray,
    frame_df: pd.DataFrame,
    highlight_ids: set[int],
    title: str,
    half: int = 160,
) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, img = cap.read()
    if not ok:
        return np.zeros((2 * half, 2 * half, 3), dtype=np.uint8)
    # Map reference center into raw frame coords
    c_raw = transform_points(np.linalg.inv(H), np.array([center_ref], dtype=np.float64))[0]
    h_img, w_img = img.shape[:2]
    cx = int(np.clip(round(c_raw[0]), half, w_img - half))
    cy = int(np.clip(round(c_raw[1]), half, h_img - half))

    vis = img.copy()
    for row in frame_df.itertuples(index=False):
        tid = int(row.track_id)
        x1, y1, x2, y2 = int(round(row.x1)), int(round(row.y1)), int(round(row.x2)), int(round(row.y2))
        col = track_color(tid)
        thick = 3 if tid in highlight_ids else 1
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
        tag = f"#{tid}" + ("" if row.matched else "*")
        cv2.putText(vis, tag, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

    crop = vis[cy - half : cy + half, cx - half : cx + half].copy()
    cv2.rectangle(crop, (0, 0), (crop.shape[1], 24), (15, 15, 15), -1)
    cv2.putText(crop, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return crop


def compare_input_sizes(scene: Scene, stab_path: Path, sizes=(640, 960, 1280)) -> pd.DataFrame:
    """Same tracker on detections cached at different input sizes; sizes without a cache are skipped."""
    queues = [g.queue for g in scene.gates]
    rows = []
    for size in sizes:
        path = default_dets_path(scene, size)
        if not path.exists():
            continue
        cache = load_caches(scene, path, stab_path)
        fs = (int(cache["width"]), int(cache["height"]))
        for rescue in (False, True):
            tracker, _ = make_tracker("bytetrack", fps=float(cache["fps"]), frame_size=fs, rescue_lost=rescue)
            df, _ = run_tracker_cached(scene, cache, tracker)
            for seg in (None, *range(len(scene.segments))):
                m, tdf, _, _ = analyse_tracks(df, scene, float(cache["fps"]), width=fs[0], height=fs[1],
                                              segment_filter=seg)
                ends = interior_ends(tdf)
                in_queue = np.any([in_polygon(q, ends[["x_end", "y_end"]].to_numpy()) for q in queues], axis=0)
                rows.append({"imgsz": size, "rescue_lost": rescue, "segment": "all" if seg is None else seg,
                             **{k: m[k] for k in ("n_tracks", "n_moving", "n_stationary", "n_mov_non_trunc",
                                                  "n_arm_to_arm", "complete_arm2arm_pct", "n_frag_cand",
                                                  "n_idsw_cand", "mid_coast_pct")},
                             "n_interior_ends": len(ends), "n_ends_in_queue": int(in_queue.sum())})
    return pd.DataFrame(rows)


def interior_ends(tdf: pd.DataFrame) -> pd.DataFrame:
    """Moving tracks whose last matched box is inside the frame and not at a shot end."""
    return tdf[(~tdf["is_stationary"]) & (~tdf["end_border"]) & (~tdf["trunc_end"])]


def export_inspection_mosaics(
    scene: Scene,
    df: pd.DataFrame,
    cache: dict,
    tdf: pd.DataFrame,
    frag_df: pd.DataFrame,
    idsw_df: pd.DataFrame,
    out_dir: Path,
    max_items: int = 16,
) -> list[Path]:
    """Generate visual strips for fragmentation, ID-switch, stationary, and trailer cases."""
    H_by_frame = {int(f): cache["H"][i] for i, f in enumerate(cache["frames"])}
    by_frame = {int(f): g for f, g in df.groupby("frame", sort=False)}
    cap = cv2.VideoCapture(str(scene.video_path))
    saved: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    # A) Fragmentation candidates (up to max_items)
    if len(frag_df):
        sample = frag_df.head(max_items)
        strips = []
        for idx_r, r in enumerate(sample.itertuples(index=False)):
            f1 = int(r.f_end_a)
            f2 = int(round(0.5 * (r.f_end_a + r.f_start_b)))
            f3 = int(r.f_start_b)
            # Clamp to cached frames
            f2 = f2 if f2 in H_by_frame else f1
            pt = (float(r.x_end_a), float(r.y_end_a))
            hi = {int(r.track_a), int(r.track_b)}
            c1 = _crop_with_tracks(cap, f1, pt, H_by_frame[f1], by_frame.get(f1, pd.DataFrame()), hi,
                                   f"F{idx_r+1} A#{r.track_a} end f={f1}")
            c2 = _crop_with_tracks(cap, f2, pt, H_by_frame[f2], by_frame.get(f2, pd.DataFrame()), hi,
                                   f"mid f={f2} dt={r.dt_s:.2f}s d={r.dist_static_px:.0f}px")
            c3 = _crop_with_tracks(cap, f3, pt, H_by_frame[f3], by_frame.get(f3, pd.DataFrame()), hi,
                                   f"B#{r.track_b} start f={f3}")
            strips.append(np.hstack([c1, c2, c3]))
        p = out_dir / "inspect_fragmentations.jpg"
        cv2.imwrite(str(p), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(p)

    # B) ID-switch / jump candidates
    if len(idsw_df):
        sample = idsw_df.head(max_items)
        strips = []
        for idx_r, r in enumerate(sample.itertuples(index=False)):
            f_curr = int(r.frame_curr)
            f_prev = int(r.frame_prev) if int(r.frame_prev) != f_curr else max(scene.start_frame, f_curr - 5)
            f_next = f_curr + 5 if (f_curr + 5) in H_by_frame else f_curr
            f_prev = f_prev if f_prev in H_by_frame else f_curr
            pt = (float(r.cx_ref), float(r.cy_ref))
            hi = {int(r.track_id)}
            c1 = _crop_with_tracks(cap, f_prev, pt, H_by_frame[f_prev], by_frame.get(f_prev, pd.DataFrame()), hi,
                                   f"I{idx_r+1} #{r.track_id} prev f={f_prev}")
            c2 = _crop_with_tracks(cap, f_curr, pt, H_by_frame[f_curr], by_frame.get(f_curr, pd.DataFrame()), hi,
                                   f"curr f={f_curr} {r.reason} s={r.step_px:.0f} r={r.area_ratio:.1f}")
            c3 = _crop_with_tracks(cap, f_next, pt, H_by_frame[f_next], by_frame.get(f_next, pd.DataFrame()), hi,
                                   f"after f={f_next}")
            strips.append(np.hstack([c1, c2, c3]))
        p = out_dir / "inspect_id_switches.jpg"
        cv2.imwrite(str(p), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(p)

    # C) Stationary / parked tracks inside ROI
    stat = tdf[tdf["is_stationary"]].sort_values("dur_s", ascending=False).head(12)
    if len(stat):
        tiles = []
        for r in stat.itertuples(index=False):
            fm = int(round(0.5 * (r.f_start + r.f_end)))
            if fm not in H_by_frame:
                fm = int(r.f_start)
            pt = (0.5 * (float(r.x_start) + float(r.x_end)), 0.5 * (float(r.y_start) + float(r.y_end)))
            tiles.append(
                _crop_with_tracks(
                    cap, fm, pt, H_by_frame[fm], by_frame.get(fm, pd.DataFrame()), {int(r.track_id)},
                    f"#{r.track_id} dur={r.dur_s:.1f}s span={r.span_px:.0f}px f={fm}",
                    half=140,
                )
            )
        cols = 4
        while len(tiles) % cols != 0:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
        p = out_dir / "inspect_stationary.jpg"
        cv2.imwrite(str(p), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(p)

    # E) Every moving track that ends inside the frame: last box, then 1, 3 and 6 s later
    ends = interior_ends(tdf)
    if len(ends):
        strips = []
        for r in ends.itertuples(index=False):
            tiles = []
            for dt_s in (0.0, 1.0, 3.0, 6.0):
                f = int(r.f_end + round(dt_s * float(cache["fps"])))
                if f not in H_by_frame:
                    tiles.append(np.zeros((260, 260, 3), np.uint8))
                    continue
                tiles.append(_crop_with_tracks(cap, f, (float(r.x_end), float(r.y_end)), H_by_frame[f],
                                               by_frame.get(f, pd.DataFrame()), {int(r.track_id)},
                                               f"#{r.track_id} end f={r.f_end} +{dt_s:.0f}s", half=130))
            strips.append(np.hstack(tiles))
        if len(strips) % 2:
            strips.append(np.zeros_like(strips[0]))
        p = out_dir / "inspect_incomplete_causes.jpg"
        cv2.imwrite(str(p), np.vstack([np.hstack(strips[i:i + 2]) for i in range(0, len(strips), 2)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        saved.append(p)

    # D) Camper van + towed trailer around frame 19620 (known Task 2 false-double case)
    if 19620 in H_by_frame:
        trailer_frames = [19440, 19530, 19620, 19710]
        tiles = []
        for tf in trailer_frames:
            if tf not in H_by_frame:
                continue
            fg = by_frame.get(tf, pd.DataFrame())
            # Focus near frame 19620 region (or track closest to (900, 950) at 19620)
            if tf == 19620:
                ref_c = transform_points(H_by_frame[tf], np.array([[900.0, 950.0]]))[0]
                pt = (float(ref_c[0]), float(ref_c[1]))
            elif len(fg):
                # Centre on vehicles on/near the ring or south arm
                ref_c = transform_points(H_by_frame[tf], np.array([[900.0, 750.0]]))[0]
                pt = (float(ref_c[0]), float(ref_c[1]))
            else:
                pt = (955.0, 750.0)
            tiles.append(
                _crop_with_tracks(cap, tf, pt, H_by_frame[tf], fg, set(), f"trailer seq f={tf}", half=220)
            )
        if tiles:
            p = out_dir / "inspect_trailer_19620.jpg"
            cv2.imwrite(str(p), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
            saved.append(p)

    cap.release()
    return saved


# ---------------------------------------------------------------------------
# 4. Main ablation suite
# ---------------------------------------------------------------------------

VARIANTS: list[dict] = [
    # Main ByteTrack model
    dict(tag="bytetrack", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=5.0, save=True),
    # Stage 2 on active tracks only, as in the ByteTrack paper
    dict(tag="bytetrack_paper", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=5.0,
         rescue_lost=False),
    # Score fusion ablation
    dict(tag="bytetrack_fuse", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=True, roi_filter=True, roi_margin=5.0),
    # High threshold ablations
    dict(tag="bytetrack_h025", tracker="bytetrack", high_thresh=0.25, low_thresh=0.1, new_track_thresh=0.35,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=5.0),
    dict(tag="bytetrack_h060", tracker="bytetrack", high_thresh=0.6, low_thresh=0.1, new_track_thresh=0.7,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=5.0),
    # Track buffer ablations (0.5 s, 2.0 s vs 1.0 s main)
    dict(tag="bytetrack_buf05", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.8, track_buffer_s=0.5, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=5.0),
    dict(tag="bytetrack_buf20", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.8, track_buffer_s=2.0, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=5.0),
    # Match threshold ablations (IoU >= 0.3 and IoU >= 0.1 vs 0.2)
    dict(tag="bytetrack_m07", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.7, track_buffer_s=1.0, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=5.0),
    dict(tag="bytetrack_m09", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.9, track_buffer_s=1.0, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=5.0),
    # ROI ablations
    dict(tag="bytetrack_roi0", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=False, roi_filter=True, roi_margin=0.0),
    dict(tag="bytetrack_noroi", tracker="bytetrack", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=False, roi_filter=False, roi_margin=0.0, save=True),
    # SORT baselines
    dict(tag="sort", tracker="sort", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.5,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=3, fuse_score=False, roi_filter=True, roi_margin=5.0, save=True),
    dict(tag="sort_h025", tracker="sort", high_thresh=0.25, low_thresh=0.1, new_track_thresh=0.25,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=3, fuse_score=False, roi_filter=True, roi_margin=5.0),
    # Ultralytics BYTETracker cross-checks (matched thresholds + Ultralytics YAML defaults)
    dict(tag="ultralytics_bt", tracker="ultralytics", high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=True, roi_filter=True, roi_margin=5.0, save=True),
    dict(tag="ultralytics_default", tracker="ultralytics", high_thresh=0.25, low_thresh=0.1, new_track_thresh=0.25,
         match_thresh=0.8, track_buffer_s=1.0, min_hits=2, fuse_score=True, roi_filter=True, roi_margin=5.0),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Task 3 tracker evaluation and ablations.")
    ap.add_argument("scene", help="path to scene TOML (e.g. configs/scenes/video_002.toml)")
    ap.add_argument("--dets", default=None)
    ap.add_argument("--stab", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--skip-mosaics", action="store_true")
    args = ap.parse_args()

    scene = load_scene(resolve_path(args.scene))
    dets_path = (
        resolve_path(args.dets)
        if args.dets
        else default_dets_path(scene)
    )
    stab_path = (
        resolve_path(args.stab)
        if args.stab
        else ROOT / "results" / "T3" / "stab" / f"{scene.name}_H.npz"
    )
    out_dir = resolve_path(args.out_dir) if args.out_dir else ROOT / "results" / "T3"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_dir = out_dir / "tracks"

    cache = load_caches(scene, dets_path, stab_path)
    fps = float(cache["fps"])
    frame_size = (int(cache["width"]), int(cache["height"]))

    print("=== 1. Motion, IoU & ROI diagnostics ===")
    mstats = compute_motion_stats(scene, cache, dets_path, stab_path)
    (out_dir / "motion_stats.json").write_text(json.dumps(mstats, indent=2))
    print(json.dumps(mstats, indent=2))

    print("\n=== 2. Running tracker variants ===")
    comp_rows = []
    shot_rows = []
    key_tags = {"bytetrack", "sort", "ultralytics_bt", "bytetrack_noroi"}

    main_df = main_tdf = main_frag = main_idsw = None

    for v in VARIANTS:
        tag = v["tag"]
        tracker, cfg_meta = make_tracker(
            v["tracker"],
            fps=fps,
            frame_size=frame_size,
            high_thresh=v["high_thresh"],
            low_thresh=v["low_thresh"],
            new_track_thresh=v["new_track_thresh"],
            match_thresh=v["match_thresh"],
            track_buffer_s=v["track_buffer_s"],
            min_hits=v["min_hits"],
            fuse_score=v["fuse_score"],
            emit_lost=True,
            rescue_lost=v.get("rescue_lost", True),
        )
        df, t_ms = run_tracker_cached(
            scene,
            cache,
            tracker,
            roi_filter=v["roi_filter"],
            roi_margin_px=v["roi_margin"],
        )
        if v.get("save"):
            save_tracks(
                tracks_dir / f"{scene.name}__{tag}.npz",
                df,
                frames=cache["frames"],
                tracker_ms=t_ms,
                fps=fps,
                meta={
                    "scene": scene.name,
                    "tag": tag,
                    "tracker": v["tracker"],
                    "config": cfg_meta,
                    "roi_filter": v["roi_filter"],
                    "roi_margin_px": v["roi_margin"],
                },
            )

        metrics, tdf, frag_df, idsw_df = analyse_tracks(
            df, scene, fps, width=frame_size[0], height=frame_size[1]
        )
        row = {
            "tag": tag,
            "tracker": v["tracker"],
            "high": v["high_thresh"],
            "new": v["new_track_thresh"],
            "match": v["match_thresh"],
            "buf_s": v["track_buffer_s"],
            "min_hits": v["min_hits"],
            "fuse": v["fuse_score"],
            "rescue_lost": v["tracker"] == "bytetrack" and v.get("rescue_lost", True),
            "roi": v["roi_filter"],
            "roi_margin": v["roi_margin"],
            **metrics,
            "ms_mean": round(float(t_ms.mean()), 3),
            "ms_med": round(float(np.median(t_ms)), 3),
            "ms_p95": round(float(np.percentile(t_ms, 95)), 3),
        }
        comp_rows.append(row)
        print(
            f"  {tag:20s} tracks={metrics['n_tracks']:4d} (mov={metrics['n_moving']:3d}, stat={metrics['n_stationary']:3d}) "
            f"dur_med={metrics['dur_mov_med_s']:5.2f}s coast={metrics['coast_pct']:4.2f}% "
            f"arm2arm={metrics['complete_arm2arm_pct']:5.1f}% frag={metrics['n_frag_cand']:2d} "
            f"idsw={metrics['n_idsw_cand']:2d}  {row['ms_mean']:.3f} ms/f"
        )

        if tag in key_tags:
            for seg_i in range(len(scene.segments)):
                sm, _, _, _ = analyse_tracks(
                    df, scene, fps, width=frame_size[0], height=frame_size[1], segment_filter=seg_i
                )
                shot_rows.append({"tag": tag, "segment": seg_i, **sm})

        if tag == "bytetrack":
            main_df, main_tdf, main_frag, main_idsw = df, tdf, frag_df, idsw_df

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "tracker_comparison.csv", index=False)
    pd.DataFrame(shot_rows).to_csv(out_dir / "per_shot_metrics.csv", index=False)

    assert main_df is not None and main_tdf is not None and main_frag is not None and main_idsw is not None
    main_frag.to_csv(out_dir / "frag_candidates.csv", index=False)
    main_idsw.to_csv(out_dir / "idsw_candidates.csv", index=False)
    main_tdf[main_tdf["is_stationary"] | (main_tdf["dur_s"] < 1.0)].to_csv(
        out_dir / "stationary_and_short_tracks.csv", index=False
    )

    interior_ends(main_tdf).to_csv(out_dir / "interior_ends.csv", index=False)

    print("\n=== 2b. Detector input size ===")
    sizes_df = compare_input_sizes(scene, stab_path)
    sizes_df.to_csv(out_dir / "input_size_comparison.csv", index=False)
    print(sizes_df.to_string(index=False))

    if not args.skip_mosaics:
        print("\n=== 3. Exporting visual inspection mosaics ===")
        paths = export_inspection_mosaics(
            scene, main_df, cache, main_tdf, main_frag, main_idsw, out_dir
        )
        for p in paths:
            print("  saved", p)

    print("\nDone. Tables written to", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
