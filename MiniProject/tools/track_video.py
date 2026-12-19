"""Run multi-object tracking offline on cached detections and stabilisation transforms.

    python tools/track_video.py configs/scenes/video_002.toml
    python tools/track_video.py configs/scenes/video_002.toml --tracker sort --tag sort
    python tools/track_video.py configs/scenes/video_002.toml --render 0:900 --gates \
        --overview results/T3/video_002_trajectories.jpg

Writes results/T3/tracks/<scene>__<tag>.npz following the Task 3 -> Task 4 track table
schema (see roundabout.track). Tracker latency is timed per frame independently of
detection, stabilisation and rendering.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.scene import Scene, load_scene  # noqa: E402
from roundabout.stabilize import transform_points  # noqa: E402
from roundabout.track import (  # noqa: E402
    TRACK_COLUMNS,
    ActiveTrack,
    ByteTracker,
    TrackerConfig,
    UltralyticsByteTracker,
    filter_detections_roi,
    save_tracks,
)
from roundabout.track_viz import draw_tracks_frame, draw_trajectories_overview  # noqa: E402


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    return path


def default_dets_path(scene: Scene, imgsz: int | None = None) -> Path:
    """Detection cache written by tools/detect_video.py for the scene's detector settings."""
    det = scene.detection
    stem = Path(det.get("weights", "models/yolo26s_960.pt")).stem
    size = imgsz or int(det.get("imgsz", 960))
    return ROOT / "results" / "T2" / "dets" / f"{scene.name}__{stem}_{size}.npz"


def load_caches(
    scene: Scene, dets_path: Path, stab_path: Path
) -> dict[str, np.ndarray | float | int]:
    """Load and validate aligned detection and stabilisation caches."""
    with np.load(dets_path, allow_pickle=False) as d:
        det_frames = d["frames"].astype(np.int32)
        det_frame = d["frame"].astype(np.int32)
        det_xyxy = d["xyxy"].astype(np.float32)
        det_conf = d["conf"].astype(np.float32)
    with np.load(stab_path, allow_pickle=False) as s:
        stab_frames = s["frames"].astype(np.int32)
        stab_seg = s["segment"].astype(np.int32)
        stab_H = s["H"].astype(np.float64)
        fps = float(s["fps"].item())
        width = int(s["width"].item())
        height = int(s["height"].item())

    if not np.array_equal(det_frames, stab_frames):
        raise ValueError(
            f"frame index mismatch between {dets_path} ({len(det_frames)}) "
            f"and {stab_path} ({len(stab_frames)})"
        )
    # Pre-index flat detection arrays per frame (requires det_frame sorted non-decreasing)
    starts = np.searchsorted(det_frame, det_frames, side="left")
    ends = np.searchsorted(det_frame, det_frames, side="right")
    return {
        "frames": det_frames,
        "segment": stab_seg,
        "H": stab_H,
        "det_xyxy": det_xyxy,
        "det_conf": det_conf,
        "starts": starts,
        "ends": ends,
        "fps": fps,
        "width": width,
        "height": height,
    }


def make_tracker(
    tracker_name: str,
    *,
    fps: float,
    frame_size: tuple[int, int] | None,
    high_thresh: float = 0.5,
    low_thresh: float = 0.1,
    new_track_thresh: float | None = None,
    match_thresh: float = 0.8,
    second_match_thresh: float = 0.5,
    unconfirmed_match_thresh: float = 0.7,
    track_buffer_s: float = 1.0,
    min_hits: int | None = None,
    fuse_score: bool = False,
    emit_lost: bool = True,
    rescue_lost: bool = True,
) -> tuple[ByteTracker | UltralyticsByteTracker, dict]:
    """Build a tracker instance and a JSON-serialisable dict of its parameters."""
    if tracker_name == "bytetrack":
        cfg = TrackerConfig.bytetrack(
            high_thresh=high_thresh,
            low_thresh=low_thresh,
            new_track_thresh=0.6 if new_track_thresh is None else new_track_thresh,
            match_thresh=match_thresh,
            second_match_thresh=second_match_thresh,
            unconfirmed_match_thresh=unconfirmed_match_thresh,
            rescue_lost=rescue_lost,
            track_buffer_s=track_buffer_s,
            fps=fps,
            min_hits=2 if min_hits is None else min_hits,
            fuse_score=fuse_score,
            emit_lost=emit_lost,
            frame_size=frame_size,
        )
        return ByteTracker(cfg), cfg.to_dict()
    if tracker_name == "sort":
        cfg = TrackerConfig.sort(
            high_thresh=high_thresh,
            new_track_thresh=high_thresh if new_track_thresh is None else new_track_thresh,
            match_thresh=match_thresh,
            unconfirmed_match_thresh=unconfirmed_match_thresh,
            track_buffer_s=track_buffer_s,
            fps=fps,
            min_hits=3 if min_hits is None else min_hits,
            fuse_score=fuse_score,
            emit_lost=emit_lost,
            frame_size=frame_size,
        )
        return ByteTracker(cfg), cfg.to_dict()
    if tracker_name == "ultralytics":
        nt = (high_thresh + 0.1) if new_track_thresh is None else new_track_thresh
        tr = UltralyticsByteTracker(
            high_thresh=high_thresh,
            low_thresh=low_thresh,
            new_track_thresh=nt,
            track_buffer_s=track_buffer_s,
            fps=fps,
            match_thresh=match_thresh,
            fuse_score=fuse_score,
        )
        meta = dict(
            mode="ultralytics_bytetrack",
            high_thresh=high_thresh,
            low_thresh=low_thresh,
            new_track_thresh=nt,
            match_thresh=match_thresh,
            track_buffer_s=track_buffer_s,
            max_age_frames=max(1, int(round(track_buffer_s * fps))),
            fps=fps,
            fuse_score=fuse_score,
            emit_lost=False,
        )
        return tr, meta
    raise ValueError(f"unknown tracker {tracker_name!r}")


def run_tracker_cached(
    scene: Scene,
    cache: dict,
    tracker: ByteTracker | UltralyticsByteTracker,
    *,
    roi_filter: bool = True,
    roi_margin_px: float = 5.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Step ``tracker`` over every frame in ``cache``, resetting at shot boundaries.

    Returns ``(track_df, tracker_ms)`` where ``tracker_ms`` has length ``len(frames)`` and
    measures only ``tracker.update(...)``.
    """
    frames = cache["frames"]
    segments = cache["segment"]
    Hs = cache["H"]
    det_xyxy = cache["det_xyxy"]
    det_conf = cache["det_conf"]
    starts = cache["starts"]
    ends = cache["ends"]
    fps = float(cache["fps"])
    roi = scene.roi

    n_frames = len(frames)
    tracker_ms = np.zeros(n_frames, dtype=np.float32)

    # Pre-filter detections with ROI in a single vectorised pass when enabled so the
    # benchmark focuses on tracker time; logic is identical to per-frame filter_detections_roi.
    if roi_filter:
        roi_keep = np.zeros(len(det_conf), dtype=bool)
        # Keep frame-by-frame exact H mapping
        for i in range(n_frames):
            s, e = int(starts[i]), int(ends[i])
            if s < e:
                _, _, k = filter_detections_roi(det_xyxy[s:e], det_conf[s:e], Hs[i], roi, margin_px=roi_margin_px)
                roi_keep[s:e] = k
    else:
        roi_keep = np.ones(len(det_conf), dtype=bool)

    out_seg: list[int] = []
    out_frame: list[int] = []
    out_ts: list[float] = []
    out_tid: list[int] = []
    out_x1: list[float] = []
    out_y1: list[float] = []
    out_x2: list[float] = []
    out_y2: list[float] = []
    out_cxr: list[float] = []
    out_cyr: list[float] = []
    out_score: list[float] = []
    out_matched: list[bool] = []

    prev_seg: int | None = None
    for i in range(n_frames):
        f_idx = int(frames[i])
        seg = int(segments[i])
        if seg != prev_seg:
            tracker.reset()
            prev_seg = seg

        s, e = int(starts[i]), int(ends[i])
        if s < e:
            mask = roi_keep[s:e]
            boxes = det_xyxy[s:e][mask]
            scores = det_conf[s:e][mask]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros(0, dtype=np.float32)

        t0 = time.perf_counter()
        active: list[ActiveTrack] = tracker.update(f_idx, boxes, scores)
        tracker_ms[i] = (time.perf_counter() - t0) * 1e3

        if not active:
            continue
        centers = np.array(
            [[0.5 * (tr.xyxy[0] + tr.xyxy[2]), 0.5 * (tr.xyxy[1] + tr.xyxy[3])] for tr in active],
            dtype=np.float64,
        )
        centers_ref = transform_points(Hs[i], centers)
        t_s = f_idx / fps
        for tr, (cxr, cyr) in zip(active, centers_ref):
            out_seg.append(seg)
            out_frame.append(f_idx)
            out_ts.append(t_s)
            out_tid.append(tr.track_id)
            out_x1.append(float(tr.xyxy[0]))
            out_y1.append(float(tr.xyxy[1]))
            out_x2.append(float(tr.xyxy[2]))
            out_y2.append(float(tr.xyxy[3]))
            out_cxr.append(float(cxr))
            out_cyr.append(float(cyr))
            out_score.append(float(tr.score))
            out_matched.append(bool(tr.matched))

    df = pd.DataFrame(
        {
            "segment": np.asarray(out_seg, dtype=np.int32),
            "frame": np.asarray(out_frame, dtype=np.int32),
            "t_s": np.asarray(out_ts, dtype=np.float64),
            "track_id": np.asarray(out_tid, dtype=np.int32),
            "x1": np.asarray(out_x1, dtype=np.float32),
            "y1": np.asarray(out_y1, dtype=np.float32),
            "x2": np.asarray(out_x2, dtype=np.float32),
            "y2": np.asarray(out_y2, dtype=np.float32),
            "cx_ref": np.asarray(out_cxr, dtype=np.float32),
            "cy_ref": np.asarray(out_cyr, dtype=np.float32),
            "score": np.asarray(out_score, dtype=np.float32),
            "matched": np.asarray(out_matched, dtype=bool),
        },
        columns=list(TRACK_COLUMNS),
    )
    df.attrs["fps"] = fps
    return df, tracker_ms


def render_clip(
    scene: Scene,
    df: pd.DataFrame,
    cache: dict,
    out_mp4: Path,
    frame_start: int,
    frame_end: int,
    *,
    draw_gates: bool = True,
    tail_s: float = 3.0,
) -> None:
    """Render an annotated MP4 over absolute frame range [frame_start, frame_end)."""
    fps = float(cache["fps"])
    tail_len = max(2, int(round(tail_s * fps)))
    frames = cache["frames"]
    Hs = cache["H"]
    H_by_frame = {int(f): Hs[i] for i, f in enumerate(frames)}

    # Group track rows by frame for fast lookup, including lead-in frames to build tails
    lead_start = max(scene.start_frame, frame_start - tail_len)
    sub = df[(df["frame"] >= lead_start) & (df["frame"] < frame_end)]
    by_frame: dict[int, list[ActiveTrack]] = defaultdict(list)
    for row in sub.itertuples(index=False):
        by_frame[int(row.frame)].append(
            ActiveTrack(
                track_id=int(row.track_id),
                xyxy=np.array([row.x1, row.y1, row.x2, row.y2], dtype=np.float32),
                score=float(row.score),
                matched=bool(row.matched),
                age=0,
                time_since_update=0 if row.matched else 1,
            )
        )

    history: dict[int, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=tail_len))
    prev_seg: int | None = None
    # Warm up trajectory history before frame_start
    for f_idx in range(lead_start, frame_start):
        seg = scene.segment_of(f_idx)
        if seg is None:
            continue
        if seg != prev_seg:
            history.clear()
            prev_seg = seg
        for tr in by_frame.get(f_idx, ()):
            cx = 0.5 * float(tr.xyxy[0] + tr.xyxy[2])
            cy = 0.5 * float(tr.xyxy[1] + tr.xyxy[3])
            history[tr.track_id].append((cx, cy))

    cap = cv2.VideoCapture(str(scene.video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for f_idx in range(frame_start, frame_end):
        ok, img = cap.read()
        if not ok:
            break
        seg = scene.segment_of(f_idx)
        if seg is None:
            continue
        if seg != prev_seg:
            history.clear()
            prev_seg = seg
        active = by_frame.get(f_idx, [])
        for tr in active:
            cx = 0.5 * float(tr.xyxy[0] + tr.xyxy[2])
            cy = 0.5 * float(tr.xyxy[1] + tr.xyxy[3])
            history[tr.track_id].append((cx, cy))
        H_inv = np.linalg.inv(H_by_frame[f_idx]) if (draw_gates and f_idx in H_by_frame) else None
        vis = draw_tracks_frame(
            img,
            active,
            history,
            frame_idx=f_idx,
            t_s=f_idx / fps,
            segment=seg,
            scene=scene if draw_gates else None,
            H_ref_to_frame=H_inv,
        )
        if writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(vis)
    cap.release()
    if writer is not None:
        writer.release()


def save_snapshot_frames(
    scene: Scene,
    df: pd.DataFrame,
    cache: dict,
    frame_indices: list[int],
    out_dir: Path,
    tag: str,
    *,
    draw_gates: bool = True,
    tail_s: float = 3.0,
) -> list[Path]:
    """Save representative still frames with boxes, IDs, 3 s tails and optional gate lines."""
    fps = float(cache["fps"])
    tail_len = max(2, int(round(tail_s * fps)))
    frames = cache["frames"]
    Hs = cache["H"]
    H_by_frame = {int(f): Hs[i] for i, f in enumerate(frames)}
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    cap = cv2.VideoCapture(str(scene.video_path))
    for f_idx in frame_indices:
        seg = scene.segment_of(f_idx)
        if seg is None:
            continue
        seg_start = scene.segments[seg][0]
        win = df[(df["segment"] == seg) & (df["frame"] >= max(seg_start, f_idx - tail_len)) & (df["frame"] <= f_idx)]
        history: dict[int, list[tuple[float, float]]] = {}
        active: list[ActiveTrack] = []
        for tid, grp in win.groupby("track_id", sort=False):
            cx = 0.5 * (grp["x1"].to_numpy() + grp["x2"].to_numpy())
            cy = 0.5 * (grp["y1"].to_numpy() + grp["y2"].to_numpy())
            history[int(tid)] = list(zip(cx.tolist(), cy.tolist()))
            last = grp.iloc[-1]
            if int(last["frame"]) == f_idx:
                active.append(
                    ActiveTrack(
                        track_id=int(tid),
                        xyxy=np.array([last["x1"], last["y1"], last["x2"], last["y2"]], dtype=np.float32),
                        score=float(last["score"]),
                        matched=bool(last["matched"]),
                        age=len(grp),
                        time_since_update=0 if bool(last["matched"]) else 1,
                    )
                )
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, img = cap.read()
        if not ok:
            continue
        H_inv = np.linalg.inv(H_by_frame[f_idx]) if (draw_gates and f_idx in H_by_frame) else None
        vis = draw_tracks_frame(
            img,
            active,
            history,
            frame_idx=f_idx,
            t_s=f_idx / fps,
            segment=seg,
            scene=scene if draw_gates else None,
            H_ref_to_frame=H_inv,
        )
        out_path = out_dir / f"{scene.name}_{tag}_f{f_idx:06d}.jpg"
        cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        saved.append(out_path)
    cap.release()
    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description="Run MOT on cached detections and stabilisation transforms.")
    ap.add_argument("scene", help="path to scene TOML (e.g. configs/scenes/video_002.toml)")
    ap.add_argument("--dets", default=None, help="detection cache .npz (default: the scene's [detection] weights and imgsz)")
    ap.add_argument("--stab", default=None, help="stabilisation cache .npz (default: results/T3/stab/<scene>_H.npz)")
    ap.add_argument("--tracker", choices=("bytetrack", "sort", "ultralytics"), default="bytetrack")
    ap.add_argument("--high-thresh", type=float, default=0.5)
    ap.add_argument("--low-thresh", type=float, default=0.1)
    ap.add_argument("--new-track-thresh", type=float, default=None)
    ap.add_argument("--match-thresh", type=float, default=0.8)
    ap.add_argument("--second-match-thresh", type=float, default=0.5)
    ap.add_argument("--track-buffer-s", type=float, default=1.0)
    ap.add_argument("--no-rescue-lost", action="store_true", help="stage 2 on active tracks only (ByteTrack paper)")
    ap.add_argument("--min-hits", type=int, default=None)
    ap.add_argument("--fuse-score", action="store_true")
    ap.add_argument("--no-emit-lost", action="store_true")
    ap.add_argument("--no-roi", action="store_true")
    ap.add_argument("--roi-margin", type=float, default=5.0, help="ROI outward margin in reference px (default: 5.0)")
    ap.add_argument("--tag", default=None, help="tag for output filename (default: tracker name)")
    ap.add_argument("--out", default=None, help="explicit output .npz path")
    ap.add_argument("--render", default=None, help="a:b frame offsets from first shot start to render as MP4")
    ap.add_argument("--gates", action="store_true", help="overlay gate lines via H^{-1} when rendering")
    ap.add_argument("--overview", default=None, help="optional path to save per-shot trajectory overview JPG")
    ap.add_argument("--snapshots", default=None, help="comma-separated absolute frame indices to save as JPGs")
    ap.add_argument("--snapshots-dir", default=None, help="directory for snapshot JPGs (default: results/T3)")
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
    cache = load_caches(scene, dets_path, stab_path)
    fps = float(cache["fps"])
    frame_size = (int(cache["width"]), int(cache["height"]))

    tracker, cfg_meta = make_tracker(
        args.tracker,
        fps=fps,
        frame_size=frame_size,
        high_thresh=args.high_thresh,
        low_thresh=args.low_thresh,
        new_track_thresh=args.new_track_thresh,
        match_thresh=args.match_thresh,
        second_match_thresh=args.second_match_thresh,
        track_buffer_s=args.track_buffer_s,
        min_hits=args.min_hits,
        fuse_score=args.fuse_score,
        emit_lost=not args.no_emit_lost,
        rescue_lost=not args.no_rescue_lost,
    )

    t0 = time.perf_counter()
    df, tracker_ms = run_tracker_cached(
        scene,
        cache,
        tracker,
        roi_filter=not args.no_roi,
        roi_margin_px=args.roi_margin,
    )
    wall_s = time.perf_counter() - t0

    tag = args.tag or args.tracker
    out_path = (
        resolve_path(args.out)
        if args.out
        else ROOT / "results" / "T3" / "tracks" / f"{scene.name}__{tag}.npz"
    )
    meta = {
        "scene": scene.name,
        "tag": tag,
        "tracker": args.tracker,
        "config": cfg_meta,
        "roi_filter": not args.no_roi,
        "roi_margin_px": float(args.roi_margin),
        "dets_path": str(dets_path.relative_to(ROOT)) if dets_path.is_relative_to(ROOT) else str(dets_path),
        "stab_path": str(stab_path.relative_to(ROOT)) if stab_path.is_relative_to(ROOT) else str(stab_path),
    }
    save_tracks(out_path, df, frames=cache["frames"], tracker_ms=tracker_ms, fps=fps, meta=meta)

    n_tracks = int(df["track_id"].nunique())
    coast_pct = 100.0 * float((~df["matched"]).mean()) if len(df) else 0.0
    print(
        f"{scene.name}__{tag}: {len(cache['frames'])} frames, {n_tracks} tracks, "
        f"{len(df):,} rows (coasting {coast_pct:.2f}%), "
        f"tracker {tracker_ms.mean():.3f} ms/frame (med {np.median(tracker_ms):.3f}, "
        f"p95 {np.percentile(tracker_ms, 95):.3f}, {1000.0 / max(tracker_ms.mean(), 1e-6):.0f} FPS), "
        f"wall {wall_s:.1f} s -> {out_path}"
    )

    if args.overview:
        ov_path = resolve_path(args.overview)
        ov_path.parent.mkdir(parents=True, exist_ok=True)
        ov = draw_trajectories_overview(scene.load_reference(), df, scene)
        cv2.imwrite(str(ov_path), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("saved overview:", ov_path)

    if args.snapshots:
        f_list = [int(x.strip()) for x in args.snapshots.split(",") if x.strip()]
        snap_dir = resolve_path(args.snapshots_dir) if args.snapshots_dir else ROOT / "results" / "T3"
        paths = save_snapshot_frames(scene, df, cache, f_list, snap_dir, tag, draw_gates=args.gates)
        for p in paths:
            print("saved snapshot:", p)

    if args.render:
        a, b = (int(x) for x in args.render.split(":"))
        r0, r1 = scene.start_frame + a, scene.start_frame + b
        mp4_path = out_path.with_name(f"{out_path.stem}_{a}-{b}.mp4")
        render_clip(scene, df, cache, mp4_path, r0, r1, draw_gates=args.gates)
        print("saved clip:", mp4_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
