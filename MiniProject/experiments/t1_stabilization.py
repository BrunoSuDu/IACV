"""Task 1: camera drift and frame-to-reference stabilisation on one configured scene.

Measures, in pixels at the gate positions (entry/exit line end points):
  * drift      - how far the gates move in the raw video over time (no stabilisation);
  * residual   - how far they are still off after stabilisation, measured independently with
                 SIFT between the stabilised frame and the reference;
  * hold error - how much the transform changes within k frames, i.e. the error of
                 registering only every k-th frame (interval = k);
  * latency    - milliseconds per registration for several settings.

    python experiments/t1_stabilization.py configs/scenes/video_002.toml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roundabout.scene import load_scene  # noqa: E402
from roundabout.stabilize import Stabilizer, decompose_similarity, transform_points  # noqa: E402
from roundabout.video import open_video  # noqa: E402

SETTINGS = {  # name -> Stabilizer kwargs; the first one is the configured default
    "sim_960": dict(model="similarity", work_width=960, n_features=3000),
    "hom_960": dict(model="homography", work_width=960, n_features=3000),
    "sim_640": dict(model="similarity", work_width=640, n_features=1500),
    "sim_1280": dict(model="similarity", work_width=1280, n_features=4000),
}
HOLD_K = [1, 2, 5, 10, 15, 30]


def gate_points(scene) -> np.ndarray:
    return np.vstack([np.vstack([g.entry_line, g.exit_line]) for g in scene.gates]).astype(np.float64)


class SiftChecker:
    """Independent residual check: SIFT + RANSAC homography between a stabilised frame and the
    reference, evaluated at the gate points."""

    def __init__(self, reference: np.ndarray, width: int = 1280):
        self.s = width / reference.shape[1]
        self.sift = cv2.SIFT_create(4000)
        self.kp, self.desc = self.sift.detectAndCompute(self._prep(reference), None)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def _prep(self, img):
        return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=self.s, fy=self.s,
                          interpolation=cv2.INTER_AREA)

    def residual(self, warped: np.ndarray, pts: np.ndarray) -> float:
        kp, desc = self.sift.detectAndCompute(self._prep(warped), None)
        knn = self.matcher.knnMatch(desc, self.desc, k=2)
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 30:
            return float("nan")
        src = np.float32([kp[m.queryIdx].pt for m in good]) / self.s
        dst = np.float32([self.kp[m.trainIdx].pt for m in good]) / self.s
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if H is None:
            return float("nan")
        return float(np.linalg.norm(transform_points(H, pts) - pts, axis=1).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--step-s", type=float, default=2.0, help="seconds between sampled frames for the drift curve")
    ap.add_argument("--dense-frames", type=int, default=900, help="consecutive frames for hold error and latency")
    args = ap.parse_args()

    scene = load_scene(args.scene)
    ref = scene.load_reference()
    pts = gate_points(scene)
    out_dir = ROOT / "results" / "T1"
    out_dir.mkdir(parents=True, exist_ok=True)
    cap, info = open_video(scene.video_path)
    stabs = {k: Stabilizer(ref, **v) for k, v in SETTINGS.items()}
    checker = SiftChecker(ref)

    # 1) drift curve and residual over the whole video
    step = max(1, round(args.step_s * info.fps))
    rows = []
    idx = scene.start_frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    while idx < scene.end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        seg = scene.segment_of(idx)
        if seg is None:  # cut transition frame
            idx += 1
            continue
        row = {"frame": idx, "t_s": idx / info.fps, "segment": seg}
        for name, st in stabs.items():
            H, n_inl, _ = st.register(frame)
            if H is None:
                row[f"{name}_ok"] = False
                continue
            row[f"{name}_ok"] = True
            row[f"{name}_inliers"] = n_inl
            # where the gate points appear in the raw frame vs the reference
            row[f"{name}_drift_px"] = float(np.linalg.norm(transform_points(np.linalg.inv(H), pts) - pts, axis=1).max())
            if name in ("sim_960", "hom_960"):
                warped = cv2.warpPerspective(frame, H, (ref.shape[1], ref.shape[0]))
                row[f"{name}_residual_px"] = checker.residual(warped, pts)
            if name == "sim_960":
                tx, ty, rot, sc = decompose_similarity(np.linalg.inv(H))
                row.update(tx=tx, ty=ty, rot_deg=rot, scale=sc)
        rows.append(row)
        idx += step
        for _ in range(step - 1):
            if not cap.grab():
                break
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{scene.name}_drift.csv", index=False)

    # 2) hold error and latency on a dense run of consecutive frames
    dense_start = scene.start_frame + int(0.5 * (info.n_frames - scene.start_frame - args.dense_frames))
    cap.set(cv2.CAP_PROP_POS_FRAMES, dense_start)
    ms = {name: [] for name in stabs}
    gate_pos = []  # gate points as seen in each raw frame (sim_960), shape (T, P, 2)
    n_dense = 0
    for _ in range(args.dense_frames):
        ok, f = cap.read()
        if not ok:
            break
        n_dense += 1
        for name, st in stabs.items():
            st._count = 0  # force a fresh registration on every frame
            H, r = st.update(f)
            ms[name].append(r.ms)
            if name == "sim_960":
                gate_pos.append(transform_points(np.linalg.inv(H), pts))
    cap.release()
    latency = {k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))} for k, v in ms.items()}
    gp = np.stack(gate_pos)
    hold = {}
    for k in HOLD_K:
        d = np.linalg.norm(gp[k:] - gp[:-k], axis=2).max(axis=1)
        hold[k] = {"median_px": float(np.median(d)), "p95_px": float(np.percentile(d, 95)), "max_px": float(d.max())}

    def stats(col):
        s = df[col].dropna()
        return {"median": float(s.median()), "p95": float(s.quantile(0.95)), "max": float(s.max()), "n": int(len(s))}

    metrics = {
        "scene": scene.name,
        "video": {"fps": info.fps, "n_frames": info.n_frames, "width": info.width, "height": info.height},
        "sample_step_frames": step,
        "registration_success": {k: float(df[f"{k}_ok"].mean()) for k in SETTINGS},
        "drift_px_at_gates_no_stabilisation": stats("sim_960_drift_px"),
        "residual_px_at_gates": {k: stats(f"{k}_residual_px") for k in ("sim_960", "hom_960")},
        "rotation_deg_range": [float(df.rot_deg.min()), float(df.rot_deg.max())],
        "scale_range": [float(df.scale.min()), float(df.scale.max())],
        "hold_error_px_by_interval": hold,
        "latency_ms_per_registration": latency,
        "dense_segment": {"start_frame": dense_start, "frames": n_dense},
    }
    (out_dir / f"{scene.name}_stabilization.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(df.t_s / 60, df.tx, label="tx")
    ax[0].plot(df.t_s / 60, df.ty, label="ty")
    ax[0].set_ylabel("translation (px)")
    ax[0].legend()
    ax[1].plot(df.t_s / 60, df.rot_deg, color="C2")
    ax[1].set_ylabel("rotation (deg)")
    ax[2].plot(df.t_s / 60, df.sim_960_drift_px, label="no stabilisation")
    ax[2].plot(df.t_s / 60, df.sim_960_residual_px, label="after stabilisation (similarity)")
    ax[2].set_ylabel("max gate offset (px)")
    ax[2].set_xlabel("time (min)")
    ax[2].legend()
    for a in ax:
        for start, _ in scene.segments[1:]:
            a.axvline(start / info.fps / 60, color="0.5", ls="--", lw=1)
    fig.suptitle(f"{scene.name}: camera drift relative to reference frame {scene.reference_frame}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{scene.name}_drift.png", dpi=130)


if __name__ == "__main__":
    main()
