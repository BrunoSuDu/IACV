import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from experiments import identity_eval as ie
from src.alignment import ARCFACE_TEMPLATE
from src.app_config import load_settings
from src.gallery import Gallery
from src.recognition import EMBEDDING_SIZE, Probe
from src.structures import Detection


def _unit_axis(index: int, noise: float = 0.0) -> np.ndarray:
    vec = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
    vec[index] = 1.0
    if noise:
        vec[(index + 10) % EMBEDDING_SIZE] = noise
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _write_synthetic_video(path: Path, levels: list[int], fps: float = 2.0, size: tuple[int, int] = (320, 240)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for val in levels:
            frame = np.full((size[1], size[0], 3), val, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class IdentityEvalPureTests(unittest.TestCase):
    def test_evaluate_probes_counts_rank1_far_frr_and_failures(self):
        probes = [
            Probe("PersonA", "PersonA", 0.85),  # confirmed correct
            Probe("PersonA", "PersonA", 0.45),  # rank-1 correct, false reject (< 0.5)
            Probe("PersonA", "PersonB", 0.60),  # wrong identity (>= 0.5)
            Probe("PersonB", "PersonB", 0.72),  # confirmed correct
            Probe(None, "PersonA", 0.55),       # false accept (>= 0.5)
            Probe(None, "PersonB", 0.30),       # correct reject (< 0.5)
            Probe(None, "PersonA", 0.20),       # correct reject (< 0.5)
        ]
        res = ie.evaluate_probes(
            probes, 0.50, failure_counts={"no_face": 2, "multiple_faces": 1, "embedding_failed": 0},
        )
        self.assertEqual(res["closed_set_rank1"]["fraction"], "3/4")
        self.assertEqual(res["correct_identified"]["fraction"], "2/4")
        self.assertEqual(res["false_reject"]["fraction"], "1/4")
        self.assertEqual(res["wrong_identity"]["fraction"], "1/4")
        self.assertEqual(res["false_accept"]["fraction"], "1/3")
        self.assertEqual(res["correct_reject"]["fraction"], "2/3")
        self.assertAlmostEqual(res["far"]["rate"], 1 / 3)
        self.assertAlmostEqual(res["frr"]["rate"], 1 / 4)
        self.assertEqual(res["valid_probe_coverage"]["fraction"], "7/10")
        self.assertEqual(res["failures"]["detection_failed"], 2)
        self.assertEqual(res["failures"]["multiple_faces"], 1)

    def test_target_gallery_must_hold_only_s1_people(self):
        folder = Path("gallery_formal")
        ie.check_target_gallery([], ["PersonA", "PersonB"], replace=False, gallery_dir=folder)
        ie.check_target_gallery(["PersonA"], ["PersonA", "PersonB"], replace=True, gallery_dir=folder)
        with self.assertRaisesRegex(ValueError, "not listed in \\[s1\\]") as caught:
            ie.check_target_gallery(["PersonA", "Dev1"], ["PersonA"], replace=True, gallery_dir=folder)
        self.assertNotIn("Dev1", str(caught.exception))
        with self.assertRaisesRegex(ValueError, "--replace"):
            ie.check_target_gallery(["PersonA"], ["PersonA", "PersonB"], replace=False, gallery_dir=folder)

    def test_evaluate_by_condition_groups_metrics_and_failures(self):
        samples = [
            ie.TaggedSample("frontal", "valid", Probe("PersonA", "PersonA", 0.85)),
            ie.TaggedSample("frontal", "valid", Probe(None, "PersonA", 0.20)),
            ie.TaggedSample("dark", "no_face", None),
            ie.TaggedSample("dark", "valid", Probe("PersonA", "PersonA", 0.40)),
        ]
        grouped = ie.evaluate_by_condition(samples, 0.50)
        self.assertEqual(set(grouped), {"frontal", "dark"})
        self.assertEqual(grouped["frontal"]["correct_identified"]["fraction"], "1/1")
        self.assertEqual(grouped["frontal"]["far"]["fraction"], "0/1")
        self.assertEqual(grouped["dark"]["valid_probe_coverage"]["fraction"], "1/2")
        self.assertEqual(grouped["dark"]["frr"]["fraction"], "1/1")

    def test_subset_sampling_is_deterministic_distinct_and_bounded(self):
        counts = {"ID_1": 7, "ID_2": 6}
        first = ie.sample_distinct_subsets(counts, k=3, max_subsets=20, seed=42)
        second = ie.sample_distinct_subsets(counts, k=3, max_subsets=20, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        # All drawn subsets must be distinct.
        as_tuples = [tuple((k, v) for k, v in sorted(sub.items())) for sub in first]
        self.assertEqual(len(set(as_tuples)), 20)
        # When total combinations < max_subsets (e.g. 5 choose 5 = 1), return exact max possible.
        exact = ie.sample_distinct_subsets({"ID_1": 5, "ID_2": 5}, k=5, max_subsets=20, seed=42)
        self.assertEqual(len(exact), 1)
        # Insufficient frames returns empty.
        self.assertEqual(ie.sample_distinct_subsets({"ID_1": 2, "ID_2": 5}, k=3, max_subsets=20, seed=42), [])

    def test_pseudonym_replacement_and_leak_guard(self):
        mapping = ie.build_pseudonym_map(["PersonA", "PersonB"], ["Guest1"])
        self.assertEqual(mapping, {"PersonA": "ID_1", "PersonB": "ID_2", "Guest1": "UNK_1"})
        self.assertEqual(ie.pseudonymize("PersonA", mapping), "ID_1")
        ie.assert_no_raw_names({"subject": "ID_1", "score": 0.9}, ["PersonA", "PersonB", "Guest1"])
        with self.assertRaises(AssertionError):
            ie.assert_no_raw_names({"nested": {"who": "PersonA"}}, ["PersonA", "PersonB"])

    def test_select_diversity_indices_distinguishes_frontal_and_mixed(self):
        poses = ["frontal", "frontal", "frontal", "frontal", "frontal", "yaw", "yaw", "expression"]
        frontal, mixed = ie.select_diversity_indices(poses, k=5)
        self.assertEqual(frontal, [0, 1, 2, 3, 4])
        self.assertIsNotNone(mixed)
        self.assertEqual(len(mixed), 5)
        picked_poses = {poses[i] for i in mixed}
        self.assertEqual(picked_poses, {"frontal", "yaw", "expression"})

    def test_identity_eval_template_is_valid_toml_with_placeholders_only(self):
        template = Path(__file__).resolve().parents[1] / "configs" / "identity_eval_template.toml"
        data = tomllib.loads(template.read_text(encoding="utf-8"))
        self.assertEqual(data["seed"], 42)
        self.assertEqual(data["face_size"]["target_widths_px"], [112, 64, 32, 24])
        enrolled, unenrolled = ie._collect_manifest_names(data)
        self.assertEqual(enrolled, ["PersonA", "PersonB"])
        self.assertEqual(unenrolled, ["Guest1", "Guest2"])


class IdentityEvalEndToEndTests(unittest.TestCase):
    def test_end_to_end_pipeline_with_synthetic_videos_and_privacy_guarantee(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            videos = root / "videos"
            videos.mkdir()

            # Pixel intensity encodes synthetic person identity:
            # 200 -> PersonA (axis 0), 140 -> PersonB (axis 1), 60 -> Guest1/Guest2 (axis 2).
            # 2 fps -> frames are 0.5 s apart, so every frame passes >= 0.5 s sampling.
            _write_synthetic_video(videos / "s1_a.mp4", [200] * 12, fps=2.0)
            _write_synthetic_video(videos / "s1_b.mp4", [140] * 12, fps=2.0)
            _write_synthetic_video(videos / "s2_a.mp4", [200] * 4, fps=2.0)
            _write_synthetic_video(videos / "s2_b.mp4", [140] * 4, fps=2.0)
            _write_synthetic_video(videos / "s2_g1.mp4", [60] * 4, fps=2.0)
            _write_synthetic_video(videos / "s3_a.mp4", [200] * 6, fps=2.0)
            _write_synthetic_video(videos / "s3_b.mp4", [140] * 6, fps=2.0)
            _write_synthetic_video(videos / "s3_g2.mp4", [60] * 4, fps=2.0)

            app_cfg = root / "app.toml"
            app_cfg.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
            gallery_dir = root / "gallery"
            bio_dir = root / "data" / "identity" / "synth_run"
            out_dir = root / "results" / "identity"
            frozen_path = root / "configs" / "frozen" / "s3_identity.toml"

            manifest_path = root / "manifest.toml"
            manifest_path.write_text(
                f'run_name = "synth_run"\n'
                f'app_config = "{app_cfg.as_posix()}"\n'
                f'gallery_dir = "{gallery_dir.as_posix()}"\n'
                f'biometric_dir = "{bio_dir.as_posix()}"\n'
                f'output_dir = "{out_dir.as_posix()}"\n'
                f'frozen_config = "{frozen_path.as_posix()}"\n'
                'seed = 42\n'
                'sample_interval_s = 0.5\n'
                '[s1]\n'
                f'  [[s1.enrolled]]\n  name = "PersonA"\n  video = "{(videos / "s1_a.mp4").as_posix()}"\n'
                '    [[s1.enrolled.diversity_segments]]\n    start_s = 0.0\n    end_s = 2.5\n    pose = "frontal"\n'
                '    [[s1.enrolled.diversity_segments]]\n    start_s = 2.6\n    end_s = 4.0\n    pose = "yaw"\n'
                '    [[s1.enrolled.diversity_segments]]\n    start_s = 4.1\n    end_s = 6.0\n    pose = "expression"\n'
                f'  [[s1.enrolled]]\n  name = "PersonB"\n  video = "{(videos / "s1_b.mp4").as_posix()}"\n'
                '    [[s1.enrolled.diversity_segments]]\n    start_s = 0.0\n    end_s = 2.5\n    pose = "frontal"\n'
                '    [[s1.enrolled.diversity_segments]]\n    start_s = 2.6\n    end_s = 4.0\n    pose = "yaw"\n'
                '    [[s1.enrolled.diversity_segments]]\n    start_s = 4.1\n    end_s = 6.0\n    pose = "expression"\n'
                '[s2]\n'
                f'  [[s2.enrolled]]\n  name = "PersonA"\n  video = "{(videos / "s2_a.mp4").as_posix()}"\n'
                f'  [[s2.enrolled]]\n  name = "PersonB"\n  video = "{(videos / "s2_b.mp4").as_posix()}"\n'
                f'  [[s2.unenrolled]]\n  label = "Guest1"\n  video = "{(videos / "s2_g1.mp4").as_posix()}"\n'
                '[s3]\n'
                f'  [[s3.enrolled]]\n  name = "PersonA"\n  video = "{(videos / "s3_a.mp4").as_posix()}"\n'
                '    [[s3.enrolled.segments]]\n    start_s = 0.0\n    end_s = 1.2\n    condition = "frontal"\n'
                '    [[s3.enrolled.segments]]\n    start_s = 1.3\n    end_s = 3.0\n    condition = "yaw"\n'
                f'  [[s3.enrolled]]\n  name = "PersonB"\n  video = "{(videos / "s3_b.mp4").as_posix()}"\n'
                '    [[s3.enrolled.segments]]\n    start_s = 0.0\n    end_s = 3.0\n    condition = "frontal"\n'
                f'  [[s3.unenrolled]]\n  label = "Guest2"\n  video = "{(videos / "s3_g2.mp4").as_posix()}"\n'
                '    [[s3.unenrolled.segments]]\n    start_s = 0.0\n    end_s = 2.0\n    condition = "frontal"\n'
                '[face_size]\n'
                'target_widths_px = [112, 64, 32, 24]\n'
                f'  [[face_size.clips]]\n  role = "enrolled"\n  name = "PersonA"\n  video = "{(videos / "s3_a.mp4").as_posix()}"\n'
                '  start_s = 0.0\n  end_s = 1.1\n  original_face_width_px = 120.0\n'
                f'  [[face_size.clips]]\n  role = "unenrolled"\n  label = "Guest2"\n  video = "{(videos / "s3_g2.mp4").as_posix()}"\n'
                '  start_s = 0.0\n  end_s = 1.1\n  original_face_width_px = 120.0\n',
                encoding="utf-8",
            )

            class FakeDetector:
                name = "synthetic_det"
                device = "cpu"

                def detect(self, image: np.ndarray) -> list[Detection]:
                    h, w = image.shape[:2]
                    # Simulate detector missing tiny downscaled frames (< 80px image width).
                    if w < 80:
                        return []
                    box = np.array([40.0, 40.0, min(w - 10.0, 160.0), min(h - 10.0, 160.0)], dtype=np.float32)
                    kps = (ARCFACE_TEMPLATE + np.array([40.0, 40.0], dtype=np.float32)).astype(np.float32)
                    return [Detection(box, 0.99, kps)]

            class FakeEncoder:
                device = "cpu"

                def embed_crops(self, crops: list[np.ndarray | None]) -> list[np.ndarray | None]:
                    out = []
                    for crop in crops:
                        if crop is None:
                            out.append(None)
                            continue
                        mean_val = float(np.mean(crop))
                        if mean_val > 170:
                            out.append(_unit_axis(0))
                        elif mean_val > 100:
                            out.append(_unit_axis(1))
                        else:
                            out.append(_unit_axis(2))
                    return out

                def embed_faces(self, image: np.ndarray, detections: list[Detection]) -> list[np.ndarray | None]:
                    return self.embed_crops([image for _ in detections])

            fake_det, fake_enc = FakeDetector(), FakeEncoder()
            with (
                patch("experiments.identity_eval.open_models", return_value=(fake_det, fake_enc)),
                patch("src.app_config.Settings.identities", return_value=("enc-1", "cfg-1")),
                patch("experiments.identity_eval.detector_model_path", return_value=root / "det.onnx"),
            ):
                # 1. build-gallery
                self.assertEqual(ie.main(["build-gallery", "--manifest", str(manifest_path)]), 0)
                self.assertTrue((bio_dir / "s1_embeddings.npz").is_file())
                self.assertTrue((bio_dir / "pseudonyms.json").is_file())

                # 2. fit-threshold
                self.assertEqual(ie.main(["fit-threshold", "--manifest", str(manifest_path)]), 0)
                self.assertTrue(frozen_path.is_file())
                frozen_cfg = tomllib.loads(frozen_path.read_text(encoding="utf-8"))
                self.assertAlmostEqual(frozen_cfg["tau"], 0.5)
                self.assertEqual(frozen_cfg["gallery_size"], 2)
                # Refuses overwrite without --force
                self.assertNotEqual(ie.main(["fit-threshold", "--manifest", str(manifest_path)]), 0)
                # Allows overwrite with --force
                self.assertEqual(ie.main(["fit-threshold", "--manifest", str(manifest_path), "--force"]), 0)

                # 3. evaluate
                self.assertEqual(ie.main(["evaluate", "--manifest", str(manifest_path)]), 0)
                eval_metrics = json.loads((out_dir / "evaluate" / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(eval_metrics["overall"]["closed_set_rank1"]["rate"], 1.0)
                self.assertEqual(eval_metrics["overall"]["far"]["rate"], 0.0)
                self.assertEqual(eval_metrics["overall"]["frr"]["rate"], 0.0)
                self.assertIn("frontal", eval_metrics["by_condition"])
                self.assertIn("yaw", eval_metrics["by_condition"])
                self.assertTrue((out_dir / "evaluate" / "far_frr_curve.png").is_file())

                # 4. enroll-count
                self.assertEqual(ie.main(["enroll-count", "--manifest", str(manifest_path)]), 0)
                ec_metrics = json.loads((out_dir / "enroll_count" / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(ec_metrics["by_k"]["1"]["actual_subsets"], 20)
                self.assertEqual(ec_metrics["by_k"]["3"]["actual_subsets"], 20)
                self.assertEqual(ec_metrics["by_k"]["5"]["actual_subsets"], 20)
                self.assertTrue(ec_metrics["diversity_k5"]["frontal_only_k5"]["available"])
                self.assertTrue(ec_metrics["diversity_k5"]["mixed_diversity_k5"]["available"])

                # 5. face-size
                self.assertEqual(ie.main(["face-size", "--manifest", str(manifest_path)]), 0)
                fs_metrics = json.loads((out_dir / "face_size" / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(fs_metrics["by_target_width_px"]["112"]["detection_coverage"]["rate"], 1.0)
                self.assertEqual(fs_metrics["by_target_width_px"]["24"]["detection_coverage"]["rate"], 0.0)
                self.assertEqual(fs_metrics["by_target_width_px"]["24"]["correct_identification_rate"]["rate"], 0.0)

                # 6. align-ablation
                self.assertEqual(ie.main(["align-ablation", "--manifest", str(manifest_path)]), 0)
                a1_metrics = json.loads((out_dir / "align_ablation" / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(a1_metrics["aligned_5pt"]["closed_set_rank1"]["rate"], 1.0)
                self.assertEqual(a1_metrics["unaligned_box"]["closed_set_rank1"]["rate"], 1.0)
                self.assertIn("at_s2_tau", a1_metrics["aligned_5pt"])

                # 7. apply-threshold writes the frozen S2 tau into the app config as a validated threshold.
                self.assertEqual(ie.main(["apply-threshold", "--manifest", str(manifest_path)]), 0)
                calibration = load_settings(app_cfg).calibration
                self.assertIsNotNone(calibration)
                self.assertAlmostEqual(calibration.tau, frozen_cfg["tau"])
                self.assertEqual(calibration.config_id, "cfg-1")
                self.assertEqual(calibration.gallery_version, frozen_cfg["gallery_version"])

                # Rebuilding into the same gallery needs --replace.
                self.assertNotEqual(ie.main(["build-gallery", "--manifest", str(manifest_path)]), 0)

                # Once the gallery changes after S2, the frozen tau no longer applies.
                Gallery(gallery_dir).enroll("Extra", [_unit_axis(5)], "enc-1")
                self.assertNotEqual(ie.main(["apply-threshold", "--manifest", str(manifest_path)]), 0)
                # And build-gallery refuses a gallery holding people outside [s1].
                self.assertNotEqual(
                    ie.main(["build-gallery", "--manifest", str(manifest_path), "--replace"]), 0
                )

            # Verify privacy: NO metrics.json under results/identity/ contains any manifest name!
            # And NO .npz embeddings exist under results/.
            self.assertEqual(list(out_dir.rglob("*.npz")), [])
            raw_names = ("PersonA", "PersonB", "Guest1", "Guest2")
            metrics_files = list(out_dir.rglob("metrics.json"))
            self.assertEqual(len(metrics_files), 6)
            for mf in metrics_files:
                text = mf.read_text(encoding="utf-8")
                for raw_name in raw_names:
                    self.assertNotIn(raw_name, text, f"Raw name {raw_name!r} leaked in {mf}")

    def test_fit_threshold_exits_nonzero_when_data_insufficient(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            videos = root / "videos"
            videos.mkdir()
            _write_synthetic_video(videos / "s1_a.mp4", [200] * 6, fps=2.0)
            _write_synthetic_video(videos / "s2_a.mp4", [200] * 3, fps=2.0)
            # No unenrolled clips in S2 -> choose_threshold fails!
            app_cfg = root / "app.toml"
            app_cfg.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
            frozen_path = root / "frozen.toml"
            manifest_path = root / "manifest.toml"
            manifest_path.write_text(
                f'run_name = "insufficient"\n'
                f'app_config = "{app_cfg.as_posix()}"\n'
                f'gallery_dir = "{(root / "gallery").as_posix()}"\n'
                f'biometric_dir = "{(root / "bio").as_posix()}"\n'
                f'output_dir = "{(root / "res").as_posix()}"\n'
                f'frozen_config = "{frozen_path.as_posix()}"\n'
                '[s1]\n'
                f'  [[s1.enrolled]]\n  name = "PersonA"\n  video = "{(videos / "s1_a.mp4").as_posix()}"\n'
                '[s2]\n'
                f'  [[s2.enrolled]]\n  name = "PersonA"\n  video = "{(videos / "s2_a.mp4").as_posix()}"\n',
                encoding="utf-8",
            )

            class Det:
                name = "det"
                device = "cpu"

                def detect(self, _img):
                    return [Detection(np.array([20, 20, 120, 120], np.float32), 0.99, ARCFACE_TEMPLATE + 20.0)]

            class Enc:
                device = "cpu"

                def embed_crops(self, crops):
                    return [_unit_axis(0) for _ in crops]

                def embed_faces(self, _img, dets):
                    return [_unit_axis(0) for _ in dets]

            with (
                patch("experiments.identity_eval.open_models", return_value=(Det(), Enc())),
                patch("src.app_config.Settings.identities", return_value=("enc-1", "cfg-1")),
            ):
                self.assertEqual(ie.main(["build-gallery", "--manifest", str(manifest_path)]), 0)
                self.assertNotEqual(ie.main(["fit-threshold", "--manifest", str(manifest_path)]), 0)
                self.assertFalse(frozen_path.exists())
                fit_metrics = json.loads((root / "res" / "fit_threshold" / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(fit_metrics["status"], "unavailable")
                self.assertIn("unenrolled", fit_metrics["reason"])


if __name__ == "__main__":
    unittest.main()
