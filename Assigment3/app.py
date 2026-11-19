"""Assignment 3. Local real-time facial analysis and identity matching."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
import numpy as np

from src.app_config import DEFAULT_CONFIG, PROJECT_DIR, Settings, load_settings, save_calibration
from src.calibration_capture import CAPTURE_FPS, DEFAULT_COUNTDOWN, DEFAULT_SECONDS, CapturePlan, capture_session
from src.detection import FaceDetector, build_detector
from src.gallery import Gallery, GallerySnapshot, check_enrollment_name
from src.overlay import draw_capture_status, draw_detection, draw_identity, draw_status, prepare_preview
from src.pipeline import FramePipeline
from src.playback import (
    LiveOptions, LiveStatus, PlaybackLog, PreviewFrame, VideoPacer, frame_row, identity_status_text, open_log, write_log,
)
from src.recognition import ArcFace, IdentityResult, Probe, align_faces, choose_threshold
from src.structures import FaceResult, Frame
from src.video import FrameSource

ENROLLMENT_FRAMES = 5
SAMPLE_INTERVAL = 0.5
WINDOW = "Assignment 3 | Facial analysis"
IDENTITY_CAPTURE_ROOT = PROJECT_DIR / "data" / "identity"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="application TOML file")
    common.add_argument("--gallery", type=Path, help="override the local gallery directory")

    inference = argparse.ArgumentParser(add_help=False)
    inference.add_argument("--device", choices=["auto", "cpu", "cuda"], help="override the inference device")

    capture = argparse.ArgumentParser(add_help=False)
    capture.add_argument("--source", default="0", help="webcam index or local video")
    capture.add_argument("--no-gui", action="store_true", help="run without the OpenCV window")

    enroll = commands.add_parser("enroll", parents=[common, inference, capture], help="enroll five frames")
    enroll.add_argument("--name", required=True, help="the volunteer's name or alias")
    enroll.add_argument("--replace", action="store_true", help="allow replacing an existing template")

    live = commands.add_parser("live", parents=[common, inference, capture], help="show real-time facial analysis")
    live.add_argument("--log", type=Path, help="write a new JSONL file with scores and display states")
    live.add_argument("--frame-step", type=int, choices=(1, 2, 3), default=1, help="process one frame per step")
    live.add_argument("--identity", action=argparse.BooleanOptionalAction, help="enable identity recognition")
    live.add_argument("--age-gender", action=argparse.BooleanOptionalAction, help="enable apparent age and gender labels")
    live.add_argument("--expression", action=argparse.BooleanOptionalAction, help="enable facial expression")

    calibrate = commands.add_parser(
        "calibrate", parents=[common, inference], help="fit tau on existing or newly recorded validation videos",
    )
    files = calibrate.add_argument_group("existing videos")
    files.add_argument(
        "--known", action="append", nargs=2, metavar=("NAME", "VIDEO"),
        help="single-person clip of an enrolled volunteer, independent of enrollment; repeat as needed",
    )
    files.add_argument(
        "--unknown", action="append", type=Path, metavar="VIDEO",
        help="single-person clip of an unenrolled volunteer; repeat as needed",
    )
    camera = calibrate.add_argument_group("camera capture")
    camera.add_argument("--source", type=int, metavar="INDEX", help="camera index for recording validation clips")
    camera.add_argument("--capture-known", action="append", metavar="NAME", help="enrolled volunteer; repeat as needed")
    camera.add_argument("--capture-unknown", type=int, metavar="N", help="number of unenrolled volunteers")
    camera.add_argument("--seconds", type=float, help=f"seconds per clip (default {DEFAULT_SECONDS:g})")
    camera.add_argument("--countdown", type=float, help=f"countdown before each clip (default {DEFAULT_COUNTDOWN:g})")
    calibrate.add_argument("--log", type=Path, help="write sampled probes and fit results to a new JSONL file")

    delete = commands.add_parser("delete", parents=[common], help="delete an enrolled identity")
    delete.add_argument("--name", required=True)
    commands.add_parser("clear", parents=[common], help="remove all enrolled identities")
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        check_calibration_args(args, calibrate)
    return args


def check_calibration_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    camera_mode = any(value is not None for value in (
        args.source, args.capture_known, args.capture_unknown, args.seconds, args.countdown,
    ))
    if not camera_mode:
        if args.known is None or args.unknown is None:
            parser.error("File mode requires --known NAME VIDEO and --unknown VIDEO.")
        return
    if args.known is not None or args.unknown is not None:
        parser.error("Camera mode cannot be combined with --known or --unknown.")
    if args.source is None or args.source < 0:
        parser.error("Camera mode requires a non-negative camera index with --source.")
    if args.capture_known is None:
        parser.error("Camera mode requires at least one --capture-known NAME.")
    if args.capture_unknown is None or args.capture_unknown < 1:
        parser.error("--capture-unknown must be at least 1.")
    args.seconds = DEFAULT_SECONDS if args.seconds is None else args.seconds
    args.countdown = DEFAULT_COUNTDOWN if args.countdown is None else args.countdown
    if not isfinite(args.seconds * CAPTURE_FPS) or args.seconds <= 0:
        parser.error("--seconds must be a finite positive duration.")
    if not isfinite(args.countdown) or args.countdown < 0:
        parser.error("--countdown must be a finite non-negative duration.")


def open_detector(settings: Settings) -> FaceDetector:
    return build_detector(
        settings.detector, score_thresh=settings.score_thresh, nms_thresh=settings.nms_thresh,
        input_size=settings.input_size, device=settings.device,
    )


def open_models(settings: Settings) -> tuple[FaceDetector, ArcFace]:
    return open_detector(settings), ArcFace(settings.model, settings.device)


def require_compatible_gallery(snapshot: GallerySnapshot, encoder_id: str) -> None:
    if snapshot.encoder_id is not None and snapshot.encoder_id != encoder_id:
        raise ValueError("This gallery was created with a different encoder or alignment. Select another --gallery.")


def source_time(source: FrameSource, frame: Frame) -> float:
    if source.is_live:
        return frame.timestamp
    if frame.media_time is None:
        raise ValueError("Enrollment and calibration require a video with usable timestamps or frame rate.")
    return frame.media_time


def at_sampling_interval(timestamp: float, last: float) -> bool:
    return timestamp + 1e-9 >= last + SAMPLE_INTERVAL


def show(
    source: FrameSource, image: np.ndarray, *, submitted: Callable[[], None] | None = None,
) -> int | None:
    cv2.imshow(WINDOW, image)
    if submitted is not None:
        submitted()
    return read_preview_key(source)


def read_preview_key(source: FrameSource, *, skipped: bool = False) -> int | None:
    delay = 1
    if source.is_images:
        delay = 1 if skipped else 0
    elif not source.is_live and source.fps:
        delay = max(1, round(1000 / source.fps))
    key = cv2.waitKey(delay) & 0xFF
    if key in (ord("q"), ord("Q"), 27):
        return None
    try:
        visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        visible = False
    return key if visible else None


def enroll(
    args: argparse.Namespace, settings: Settings, gallery: Gallery, *,
    consent: bool | None = None, preview: Callable[[PreviewFrame], None] | None = None,
    stop: Event | None = None,
) -> int:
    stop = stop if stop is not None else Event()
    name = args.name.strip()
    if not name or not name.isprintable() or name.casefold() == "unknown":
        raise ValueError("Choose a non-empty name or alias other than Unknown.")
    snapshot = gallery.snapshot()
    check_enrollment_name(name, snapshot.names, replace=args.replace)
    encoder_id, _ = settings.identities()
    require_compatible_gallery(snapshot, encoder_id)

    if consent is None:
        print("Enrollment is for a consenting volunteer in this course demo.")
        print("Only the name or alias and mean face embedding are saved locally in the gallery.")
        print("The template can be removed with delete or clear and should be deleted after the exercise.")
        consent = input("Has this person agreed to enroll? Type yes to continue: ").strip().lower() == "yes"
    if not consent or stop.is_set():
        print("Enrollment cancelled.")
        return 1

    detector, encoder = open_models(settings)
    source = FrameSource(args.source, width=1280, height=720)
    embeddings = []
    last_sample = float("-inf")
    cli_window = preview is None and not args.no_gui
    show_crops = getattr(args, "aligned", cli_window)
    mirror_preview = getattr(args, "mirror", source.is_live)
    pacer = VideoPacer(source.fps) if preview is not None and not source.is_live and not source.is_images else None
    try:
        for frame in source:
            if stop.is_set():
                break
            timestamp = source_time(source, frame)
            detections = detector.detect(frame.image)
            sample = len(detections) == 1 and at_sampling_interval(timestamp, last_sample)
            crops = align_faces(frame.image, detections) if sample or show_crops else []
            if sample:
                vector = encoder.embed_crops(crops)[0]
                if vector is not None:
                    embeddings.append(vector)
                    last_sample = timestamp
                    if len(embeddings) == ENROLLMENT_FRAMES and preview is None:
                        break
            if cli_window or preview is not None:
                view, preview_detections = prepare_preview(
                    frame.image, detections, mirror_preview, aligned=crops if show_crops else None
                )
                for det in preview_detections:
                    draw_detection(view, det)
                progress = f"Collected {len(embeddings)}/{ENROLLMENT_FRAMES}"
                if preview is not None:
                    draw_capture_status(
                        view, [progress, f"Faces detected: {len(detections)}"],
                        warning="Only one person should be in frame." if len(detections) != 1 else None,
                    )
                    if pacer is not None and not pacer.wait(frame.media_time, stop):
                        break
                    preview(PreviewFrame(view, frame.timestamp))
                else:
                    draw_status(view, [
                        f"One face in frame | {progress}",
                        "A face preview | M mirror | Q / Esc cancel",
                    ])
                    key = show(source, view)
                    if key is None:
                        break
                    if key in (ord("a"), ord("A")):
                        show_crops = not show_crops
                    elif key in (ord("m"), ord("M")):
                        mirror_preview = not mirror_preview
            if len(embeddings) == ENROLLMENT_FRAMES:
                break
    finally:
        source.release()
        if cli_window:
            cv2.destroyAllWindows()

    if len(embeddings) != ENROLLMENT_FRAMES or stop.is_set():
        print(f"Enrollment stopped after {len(embeddings)}/{ENROLLMENT_FRAMES} usable frames.", file=sys.stderr)
        return 1
    gallery.enroll(name, embeddings, encoder_id, replace=args.replace)
    print(f"Enrolled {name} from {ENROLLMENT_FRAMES} frames.")
    return 0


def threshold_state(
    settings: Settings, snapshot: GallerySnapshot, config_id: str
) -> tuple[float | None, str]:
    """Use the calibrated tau for this model configuration, otherwise the default tau.

    Tau describes how similar faces of different people look to the encoder, so it depends on
    the models and preprocessing (config_id), not on who is enrolled. Enrolling or deleting a
    person therefore keeps the current threshold.
    """
    if not snapshot.names:
        return None, "empty"
    calibration = settings.calibration
    if calibration is not None and calibration.config_id == config_id:
        return calibration.tau, "verified"
    return settings.default_tau, "default"


@dataclass(frozen=True)
class IdentitySession:
    encoder: ArcFace
    encoder_id: str
    config_id: str


def open_identity(settings: Settings, gallery: Gallery, detector_parts: tuple[object, ...]) -> IdentitySession:
    encoder_id, config_id = settings.identities(detector_parts=detector_parts)
    require_compatible_gallery(gallery.snapshot(), encoder_id)
    return IdentitySession(ArcFace(settings.model, settings.device), encoder_id, config_id)


def gallery_overview(settings: Settings, gallery: Gallery) -> tuple[tuple[str, ...], str]:
    snapshot = gallery.snapshot()
    config_id = ""
    if snapshot.names and settings.calibration is not None:
        try:
            encoder_id, config_id = settings.identities()
            require_compatible_gallery(snapshot, encoder_id)
        except (OSError, ValueError):
            return snapshot.names, identity_status_text("unavailable", None)
    tau, state = threshold_state(settings, snapshot, config_id)
    return snapshot.names, identity_status_text(state, tau)


def render_preview(
    frame: Frame, faces: list[FaceResult], options: LiveOptions, status: LiveStatus, *, keyboard_help: bool,
) -> np.ndarray:
    view, detections = prepare_preview(
        frame.image, [face.detection for face in faces], options.mirror,
        aligned=[face.aligned for face in faces] if options.aligned else None,
    )
    for det in detections:
        draw_detection(view, det)
    positions: list[tuple[int, int, int, int]] = []
    for det, face in zip(detections, faces, strict=True):
        result = face.identity
        label = result.label if result is not None else None
        if result is not None and result.score is not None:
            label = f"{label} | ID sim {result.score:.2f}"
        attribute_lines = [
            f"{title} {face.attributes[key]['display']}"
            for key, title in (
                ("apparent_age", "Apparent age"),
                ("gender_label", "Gender label (dataset)"),
                ("facial_expression", "Facial expression"),
            )
            if face.attributes[key]["display"] is not None
        ]
        draw_identity(
            view, det, label, result.state if result is not None else "unknown",
            attributes=attribute_lines, occupied=positions,
        )
    if keyboard_help:
        detector_status = f"{status.detector} ({status.detector_device})"
        if status.encoder_device is not None:
            detector_status += f" | ArcFace ({status.encoder_device})"
        modules = status.attribute_modules
        age_state = module_status(modules["age_gender"])
        expr_state = module_status(modules["expression"])
        lines = [identity_status_text(status.identity_state, status.tau)] if options.identity else []
        lines.extend([
            detector_status,
            f"I identity {'on' if options.identity else 'off'} | G age and gender label {age_state}"
            f" | E facial expression {expr_state}",
            "A face preview | M mirror",
        ])
        draw_status(view, lines)
    return view


def module_status(module: dict[str, object]) -> str:
    if not module["enabled"]:
        return "off"
    return "on" if module["available"] else "unavailable"


def face_log_rows(faces: list[FaceResult]) -> list[dict]:
    rows = []
    for face in faces:
        result = face.identity or IdentityResult(None, None, state="disabled")
        rows.append({
            "box": face.detection.box.tolist(), "detection_score": face.detection.score,
            "embedding_valid": face.embedding_valid, **asdict(result),
            "display": face.identity.label if face.identity is not None else None,
            "attributes": face.attributes,
        })
    return rows


def keyboard_options(options: LiveOptions, key: int) -> LiveOptions:
    field = {"a": "aligned", "m": "mirror", "i": "identity", "g": "age_gender", "e": "expression"}.get(
        chr(key).lower()
    )
    return replace(options, **{field: not getattr(options, field)}) if field else options


def live(
    args: argparse.Namespace, settings: Settings, gallery: Gallery, *,
    options: Callable[[], LiveOptions] | None = None,
    preview: Callable[[PreviewFrame], None] | None = None,
    stop: Event | None = None,
) -> int:
    stop = stop if stop is not None else Event()
    cli_window = preview is None and not args.no_gui
    detector_parts = settings.detector_parts()
    detector = open_detector(settings)
    selected = options() if options is not None else LiveOptions(
        settings.identity_enabled if args.identity is None else args.identity,
        settings.age_gender.enabled if args.age_gender is None else args.age_gender,
        settings.expression.enabled if args.expression is None else args.expression,
        str(args.source).isdigit(), cli_window, getattr(args, "frame_step", 1),
    )
    requested_identity = selected.identity
    identity = open_identity(settings, gallery, detector_parts) if requested_identity else None
    pipeline = FramePipeline(
        detector, settings, detector_parts, age_gender=selected.age_gender, expression=selected.expression,
    )
    frame_count = 0
    with open_log(args.log) as log:
        source = FrameSource(args.source, width=1280, height=720)
        pacer = VideoPacer(source.fps) if preview is not None and not source.is_live and not source.is_images else None
        logger = PlaybackLog(log)
        try:
            frames = iter(source)
            while not stop.is_set():
                read_started = perf_counter()
                try:
                    frame = next(frames)
                except StopIteration:
                    break
                read_ms = (perf_counter() - read_started) * 1000
                frame_count += 1
                if options is not None:
                    selected = options()
                processed = frame.index % selected.frame_step == 0 and not stop.is_set()
                row = frame_row(frame, processed=processed)
                packet = None
                if processed:
                    if selected.identity and not requested_identity:
                        try:
                            if identity is None:
                                identity = open_identity(settings, gallery, detector_parts)
                            else:
                                require_compatible_gallery(gallery.snapshot(), identity.encoder_id)
                        except (OSError, RuntimeError, ValueError, sqlite3.Error, cv2.error) as exc:
                            identity = None
                            print(f"Identity unavailable. {exc}", file=sys.stderr)
                    requested_identity = selected.identity
                    active = identity if selected.identity else None
                    if pipeline.age_gender.enabled != selected.age_gender:
                        pipeline.age_gender.set_enabled(selected.age_gender)
                    if pipeline.expression.enabled != selected.expression:
                        pipeline.expression.set_enabled(selected.expression)
                    snapshot = None
                    tau, state = None, "unavailable" if selected.identity else "disabled"
                    if active is not None:
                        snapshot = gallery.snapshot()
                        require_compatible_gallery(snapshot, active.encoder_id)
                        tau, state = threshold_state(settings, snapshot, active.config_id)

                    timing = {"read": read_ms}
                    faces = pipeline.process(
                        frame, encoder=active.encoder if active is not None else None, gallery=snapshot,
                        tau=tau, show_aligned=selected.aligned,
                        timings_ms=timing,
                    )
                    status = LiveStatus(
                        state, tau, detector.name, detector.device,
                        active.encoder.device if active is not None else None, pipeline.metadata(),
                    )
                    if cli_window or preview is not None:
                        started = perf_counter()
                        view = render_preview(frame, faces, selected, status, keyboard_help=cli_window)
                        timing["draw"] = (perf_counter() - started) * 1000
                        packet = PreviewFrame(view, frame.timestamp, timing, status)
                    if log is not None:
                        calibration = settings.calibration
                        row.update({
                            "gallery_version": snapshot.version if snapshot is not None else None,
                            "calibration_gallery_version": calibration.gallery_version
                            if calibration and selected.identity else None,
                            "recognition_config": active.config_id if active is not None else None,
                            "calibration_state": state, "tau": tau,
                            "detector_device": status.detector_device, "encoder_device": status.encoder_device,
                            "attribute_modules": status.attribute_modules, "faces": face_log_rows(faces),
                            "timings_ms": {"draw": None, **timing},
                        })

                show_frame = pacer is None or pacer.wait(frame.media_time, stop)
                key = 255
                if packet is not None and show_frame and not stop.is_set():
                    if preview is not None:
                        preview(packet)
                    else:
                        key = show(source, packet.image, submitted=lambda: packet.present(lambda: None))
                        packet.discard()
                elif cli_window and not stop.is_set():
                    key = read_preview_key(source, skipped=True)
                elif packet is not None:
                    packet.discard()
                logger.add(row, packet)
                if not show_frame or key is None:
                    break
                if cli_window:
                    selected = keyboard_options(selected, key)
        finally:
            try:
                source.release()
                if cli_window:
                    cv2.destroyAllWindows()
            finally:
                logger.finish(cancelled=stop.is_set())
    if not frame_count and not stop.is_set():
        raise ValueError("The source returned no frames.")
    print(f"Processed {frame_count} frame(s).")
    return 0


def calibration_frames(source: FrameSource) -> Iterator[Frame]:
    last = float("-inf")
    for frame in source:
        timestamp = source_time(source, frame)
        if at_sampling_interval(timestamp, last):
            yield frame
            last = timestamp


def calibrate(
    args: argparse.Namespace, settings: Settings, gallery: Gallery, *,
    confirm: Callable[[str], bool] | None = None,
    preview: Callable[[PreviewFrame], None] | None = None,
    stop: Event | None = None,
    capture_root: Path | None = None,
) -> int:
    encoder_id, config_id = settings.identities()
    snapshot = gallery.snapshot()
    require_compatible_gallery(snapshot, encoder_id)
    if not snapshot.names:
        raise ValueError("Enroll at least one volunteer before calibration.")
    camera_index = getattr(args, "source", None)
    clips: list[tuple[str | None, Path]] = []
    if camera_index is None:
        known_clips = [(name.strip(), Path(path).resolve()) for name, path in args.known]
        known_names = [name for name, _ in known_clips]
        clips.extend(known_clips)
    else:
        known_names = [name.strip() for name in args.capture_known]
    for name in known_names:
        if name not in snapshot.names:
            raise ValueError(f"Calibration name {name!r} is absent from the gallery.")
    if camera_index is None:
        clips.extend((None, path.resolve()) for path in args.unknown)
        if len({path for _, path in clips}) != len(clips):
            raise ValueError("List each independent calibration clip only once.")

    detector, encoder = open_models(settings)
    probes: list[Probe] = []
    counts = dict.fromkeys(
        ("correct", "wrong_identity", "unenrolled", "no_face", "multiple_faces", "embedding_failed"), 0
    )
    with open_log(args.log) as log:
        if camera_index is not None:
            plan = CapturePlan(camera_index, known_names, args.capture_unknown, args.seconds, args.countdown)
            def show_capture(source: FrameSource, image: np.ndarray) -> int | None:
                if preview is None:
                    return show(source, image)
                if stop is not None and stop.is_set():
                    return None
                preview(PreviewFrame(image, perf_counter()))
                return 255

            session = capture_session(
                capture_root if capture_root is not None else IDENTITY_CAPTURE_ROOT,
                plan, detector, show_capture, confirm=confirm, stop=stop, manage_window=preview is None,
            )
            write_log(log, {
                "type": "capture_session", "session_dir": str(session.directory), "status": session.status,
                "clips": [asdict(clip) for clip in session.clips],
            })
            print(f"Session saved to {session.directory}")
            if session.status == "cancelled":
                print("Capture cancelled.")
                return 130
            clips = [(clip.name, session.directory / clip.file) for clip in session.clips]
        for clip_index, (expected, path) in enumerate(clips, start=1):
            if stop is not None and stop.is_set():
                return 130
            first = len(probes)
            sampled = 0
            source = FrameSource(str(path))
            try:
                for frame in calibration_frames(source):
                    if stop is not None and stop.is_set():
                        return 130
                    sampled += 1
                    detections = detector.detect(frame.image)
                    face_count = len(detections)
                    vector = encoder.embed_faces(frame.image, detections)[0] if face_count == 1 else None
                    candidate, score = snapshot.match(vector)
                    if face_count == 0:
                        category = "no_face"
                    elif face_count > 1:
                        category = "multiple_faces"
                    elif candidate is None or score is None:
                        category = "embedding_failed"
                    else:
                        probes.append(Probe(expected, candidate, score))
                        if expected is None:
                            category = "unenrolled"
                        else:
                            category = "correct" if expected == candidate else "wrong_identity"
                    counts[category] += 1
                    write_log(log, {
                        "type": "probe", "clip_index": clip_index, "clip": path.name,
                        "frame_index": frame.index, "source_time_s": frame.media_time,
                        "detected_faces": face_count, "expected": expected, "candidate": candidate,
                        "score": score, "category": category,
                    })
            finally:
                source.release()
            print(f"{path.name}: {len(probes) - first}/{sampled} usable probes.")

        if stop is not None and stop.is_set():
            return 130
        print("Calibration samples (" + ", ".join(f"{name}={count}" for name, count in counts.items()) + ")")
        summary = {
            "type": "summary", "counts": counts, "sampled": sum(counts.values()), "usable": len(probes),
            "gallery_version": snapshot.version, "recognition_config": config_id,
        }
        try:
            fit = choose_threshold(probes)
        except ValueError as exc:
            write_log(log, {**summary, "status": "unavailable", "reason": str(exc)})
            raise
        write_log(log, {**summary, "status": "fitted", **asdict(fit)})

    save_calibration(settings.path, snapshot.version, config_id, fit)
    print(f"Validated tau={fit.tau:.6f} (b={fit.b:.6f}, c={fit.c:.6f}); saved to {settings.path}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command is None:
            from src.gui import run_gui
            from src.gui_controller import AppActions

            return run_gui(DEFAULT_CONFIG, AppActions(live, enroll, calibrate, gallery_overview), PROJECT_DIR)
        settings = load_settings(args.config, getattr(args, "device", None), args.gallery)
        gallery = Gallery(settings.gallery)
        if args.command == "delete":
            name = args.name.strip()
            print(f"Deleted {name}." if gallery.delete(name) else f"No template for {name}.")
            return 0
        if args.command == "clear":
            print(f"Removed {gallery.clear()} template(s).")
            return 0
        return {"enroll": enroll, "live": live, "calibrate": calibrate}[args.command](args, settings, gallery)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
