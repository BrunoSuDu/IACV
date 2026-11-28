"""Export an evaluation session in the existing experiment input formats."""
from __future__ import annotations

import json
import tomllib
from os.path import relpath
from pathlib import Path

from .app_config import Settings
from .evaluation_session import SESSION_FILE, TEST_HEADER, EvaluationSession, atomic_write_text

IDENTITY_MANIFEST = "identity_manifest.toml"
SCENARIOS_MANIFEST = "scenarios_manifest.toml"
STABILITY_SEGMENT = "stability_segment.json"
RUN_COMMANDS = "run_commands.txt"
PHOTOS_DIR = "data/identity/photos"  # experiments/identity_photos.py layout
PHOTO_PSEUDONYMS = "data/identity/photos_eval/pseudonyms.json"  # written by identity_photos
FROZEN_THRESHOLD = "identity_threshold.toml"


def _literal(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _table(lines: list[str], key: str, values: dict) -> None:
    lines.extend(("", key))
    lines.extend(f"{name} = {_literal(value)}" for name, value in values.items())


def _existing_clips(session: EvaluationSession, state: dict) -> dict[str, list[dict]]:
    by_purpose: dict[str, list[dict]] = {}
    for clip in state["clips"].values():
        if not session.path(clip["file"]).is_file():
            raise ValueError(f"Recorded clip is missing: {clip['file']}.")
        by_purpose.setdefault(clip["purpose"], []).append(clip)
    if state.get("calibration"):
        by_purpose["s2"] = [state["clips"][file] for file in state["calibration"]["clips"]]
    return by_purpose


def _identity_lines(session: EvaluationSession, clips: dict[str, list[dict]], settings: Settings) -> list[str]:
    folder = session.ref(session.directory)
    out = f"{folder}/metrics/identity" if session.test_mode else f"results/identity/{session.directory.name}"
    lines = ["# Identity evaluation data from the local recording session."]
    values = {
        "run_name": session.directory.name,
        "app_config": Path(relpath(settings.path, session.project)).as_posix(),
        "gallery_dir": Path(relpath(settings.gallery, session.project)).as_posix(),
        "biometric_dir": f"{folder}/biometrics",
        "output_dir": out,
        "frozen_config": f"{folder}/{FROZEN_THRESHOLD}",
        "evaluation_session": f"{folder}/{SESSION_FILE}",
        "seed": 42,
        "sample_interval_s": 0.5,
    }
    lines.extend(f"{key} = {_literal(value)}" for key, value in values.items())
    names: dict[str, list[str]] = {"registered": [], "unregistered": []}
    for purpose in ("s1", "s2", "s3"):
        for clip in clips.get(purpose, []):
            name = clip["participants"][0]
            group = names["registered" if clip["enrolled"] else "unregistered"]
            if name not in group:
                group.append(name)
    _table(lines, "[participants]", names)

    sizes: list[dict] = []
    for purpose in ("s1", "s2", "s3"):
        for clip in clips.get(purpose, []):
            enrolled = bool(clip["enrolled"])
            role = "enrolled" if enrolled else "unenrolled"
            name_key = "name" if enrolled else "label"
            video = f"{folder}/{clip['file']}"
            subject = {name_key: clip["participants"][0], "video": video}
            entry = f"{purpose}.{role}"
            _table(lines, f"[[{entry}]]", subject)
            if purpose == "s2":
                continue
            for segment in clip["segments"]:
                tag = segment["tag"]
                if tag is None:
                    continue
                bounds = {"start_s": segment["start_s"], "end_s": segment["end_s"]}
                if purpose == "s1":
                    _table(lines, f"[[{entry}.diversity_segments]]", {**bounds, "pose": tag})
                else:
                    _table(lines, f"[[{entry}.segments]]", {**bounds, "condition": tag})
                    widths = clip["metrics"]["median_face_width_by_tag"]
                    if tag == "frontal" and widths.get(tag, 0) > 0 and bounds["end_s"] > bounds["start_s"]:
                        sizes.append({"role": role, **subject, **bounds, "original_face_width_px": widths[tag]})
    if sizes:
        _table(lines, "[face_size]", {"target_widths_px": [112, 64, 32, 24]})
        for size in sizes:
            _table(lines, "[[face_size.clips]]", size)
    return lines


def _scenario_lines(scenes: list[dict]) -> list[str]:
    lines = ["# System scenarios. Segment start times are inclusive and end times are exclusive.", "iou_threshold = 0.5"]
    for clip in scenes:
        clip_id = clip["clip_id"]
        _table(lines, "[[scenarios]]", {
            **clip["scenario"], "video": clip["file"], "video_sha256": clip["sha256"],
            "log": f"logs/{clip_id}.jsonl", "boxes_csv": f"annotations/{clip_id}_boxes.csv",
        })
        for seg in clip["segments"]:
            fields = {key: seg[key] for key in ("start_s", "end_s", "expected_count", "present_identities")}
            fields["end_exclusive"] = True
            if seg["tag"]:
                fields["condition"] = seg["tag"]
            _table(lines, "[[scenarios.segments]]", fields)
    return lines


def _stability_data(session: EvaluationSession, clips: list[dict], scenes: list[dict] = ()) -> dict | None:
    """Steady single-person segment for output_stability: perf_1p's still part when recorded,
    otherwise the first segment of scene1, where the first person sits still alone."""
    clip = next((clip for clip in clips if clip["clip_id"] == "perf_1p"), None)
    if clip is not None:
        segment = next(seg for seg in clip["segments"] if seg["tag"] == "stable_segment")
    else:
        clip = next((scene for scene in scenes if scene["clip_id"] == "scene1"), None)
        if clip is None or not clip["segments"]:
            return None
        segment = clip["segments"][0]
    bounds = {"start_s": segment["start_s"], "end_s": segment["end_s"]}
    return {
        "clip_id": clip["clip_id"], "video": session.ref(session.path(clip["file"])),
        "fps": clip["fps"], "duration_s": clip["duration_s"], **bounds,
        "stable_segment": {**bounds, "prompt": segment["prompt"]},
    }


def _quote(path: str) -> str:
    return "'" + path.replace("'", "''") + "'"


def _selection_lines(session: EvaluationSession, python: str, folder: str, clip: dict) -> list[str]:
    """Window-FPS detector selection on perf_2p. It needs the GUI, so the steps are comments."""
    video = f"{folder}/{clip['file']}"
    root = f"{folder}/metrics" if session.test_mode else f"results/system_tests/{session.directory.name}"
    lines = [
        "# --- Step 0: detector selection. Finish it before Enroll (S1) and Calibrate (S2), because tau is",
        "# bound to the detector configuration. ---",
        "# For each candidate (input_size = 640, then 480 under [detection] in configs/app.toml):",
        f"#   1. Start the GUI with {python} app.py and use Open video... to load {video}.",
        "#   2. Turn on Identity, Apparent age & gender label and Facial expression, set Frame step to 1,",
        "#      turn on Save replay log, press Start and let the whole clip play.",
        "#   3. The log is written to results/v3/replay_<time>.jsonl. Summarise it (replace <log>):",
    ]
    for size in (640, 480):
        lines.append(
            f"#      {python} -m experiments.system_profile --logs <log_{size}> "
            f"--output {_quote(f'{root}/selection_{size}')} --source {_quote(video)}"
        )
    lines += [
        "# Keep 640 (higher WIDER Medium AP) if its window FPS is at least 25; otherwise keep 480 if it reaches 25;",
        "# if neither does, keep the one with the higher window FPS. Leave that input_size in configs/app.toml.",
        "",
    ]
    return lines


def _commands(
    session: EvaluationSession, manifest: dict, scenes: list[dict], stable: dict | None,
    selection: dict | None = None,
) -> list[str]:
    python = r".\.venv\Scripts\python.exe"
    folder = session.ref(session.directory)
    lines = ["# Run these commands in PowerShell from the Assignment 3 project root."]
    if selection is not None:
        lines += _selection_lines(session, python, folder, selection)
    identity = f"{python} -m experiments.identity_eval"
    manifest_flag = f"--manifest {_quote(f'{folder}/{IDENTITY_MANIFEST}')}"
    has_s1 = bool(manifest.get("s1", {}).get("enrolled"))
    s2 = manifest.get("s2", {})
    has_s2 = bool(s2.get("enrolled") and s2.get("unenrolled"))
    has_s3 = bool(manifest.get("s3"))
    if has_s1:
        lines.append(f"{identity} build-gallery {manifest_flag} --use-existing")
        if has_s2:
            lines.append(f"{identity} fit-threshold {manifest_flag}")
            if has_s3:
                for command in ("evaluate", "enroll-count", "face-size", "align-ablation"):
                    lines.append(f"{identity} {command} {manifest_flag}")
    if not has_s1:
        # Identity is evaluated from phone photos; this also installs the gallery and tau the scenes replay with.
        lines.append("# Identity from phone photos: evaluates them and installs the gallery and tau in the app.")
        lines.append(f"{python} -m experiments.identity_photos {_quote(PHOTOS_DIR)} "
                     f"--config {_quote(manifest['app_config'])} --apply --replace-gallery")
    elif not (has_s2 and has_s3):
        lines.append("# Record S1, S2, and S3 and export again for the complete identity evaluation.")

    if has_s1 and has_s2 and (scenes or stable):
        lines.append(f"{identity} apply-threshold {manifest_flag}")
    replay = (
        f"{python} app.py live --config {_quote(manifest['app_config'])} --gallery {_quote(manifest['gallery_dir'])} "
        "--no-gui --frame-step 1 --identity --age-gender --expression"
    )
    for scene in scenes:
        video = f"{folder}/{scene['file']}"
        log = f"{folder}/logs/{scene['clip_id']}.jsonl"
        lines.append(f"{replay} --source {_quote(video)} --log {_quote(log)}")
    result_root = f"{folder}/metrics" if session.test_mode else f"results/system_tests/{session.directory.name}"
    if scenes:
        # With phone photos, reuse their pseudonym map so a person has the same ID_k in both results.
        pseudonyms = "" if has_s1 else f" --pseudonyms {_quote(PHOTO_PSEUDONYMS)}"
        lines.append(f"{python} -m experiments.scenario_score --config {_quote(f'{folder}/{SCENARIOS_MANIFEST}')} "
                     f"--output {_quote(f'{result_root}/scenarios')}{pseudonyms}")
    if stable:
        log = _quote(f"{folder}/logs/{stable['clip_id']}.jsonl")
        if stable["clip_id"] != "scene1":  # scene1 was already replayed above
            lines.append(f"{replay} --source {_quote(stable['video'])} --log {log}")
        lines.append(f"{python} -m experiments.output_stability {log} "
                     f"--start {stable['start_s']:g} --end {stable['end_s']:g} "
                     f"--output {_quote(f'{result_root}/stability')}")
    if scenes:
        lines += [
            "",
            "# --- Window FPS and demo video (GUI) ---",
            f"# Start {python} app.py, use Open video... on {folder}/scene/scene4.mp4 (two people), keep every",
            "# module on and Frame step 1, turn on Save replay log and press Start. Screen-record this replay",
            "# (and scene5) for the demo video. Then summarise the new results/v3/replay_<time>.jsonl:",
            f"#   {python} -m experiments.system_profile --logs <log> --output {_quote(f'{result_root}/window_fps')}",
        ]
    return lines


def export_evaluation_manifests(session: EvaluationSession, settings: Settings) -> tuple[Path, ...]:
    clips = _existing_clips(session, session.read())
    scenes = sorted(clips.get("scene", []), key=lambda clip: clip["clip_id"])
    stable = _stability_data(session, clips.get("perf", []), scenes)
    header = f"{TEST_HEADER}\n" if session.test_mode else ""
    identity_text = header + "\n".join(_identity_lines(session, clips, settings)) + "\n"
    scenario_text = header + "\n".join(_scenario_lines(scenes)) + "\n"
    identity = tomllib.loads(identity_text)
    tomllib.loads(scenario_text)
    output = {IDENTITY_MANIFEST: identity_text, SCENARIOS_MANIFEST: scenario_text}
    if stable is not None:
        # JSON has no comments, so a test session is marked with a field instead of the TOML header line.
        payload = {"test_mode": True, **stable} if session.test_mode else stable
        output[STABILITY_SEGMENT] = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    selection = next(
        (clip for clip in (*clips.get("selection", []), *clips.get("perf", [])) if clip["clip_id"] == "perf_2p"), None,
    )
    output[RUN_COMMANDS] = header + "\n".join(_commands(session, identity, scenes, stable, selection)) + "\n"
    paths = {session.path(filename): content for filename, content in output.items()}
    for path, content in paths.items():
        atomic_write_text(path, content)
    return tuple(paths)
