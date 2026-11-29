import json
import shutil
import tempfile
import tomllib
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app import SAMPLE_INTERVAL, calibration_frames, source_time
from experiments import identity_photos as ip
from src.alignment import ARCFACE_TEMPLATE
from src.gallery import Gallery
from src.recognition import EMBEDDING_SIZE
from src.structures import Detection
from src.video import FrameSource, imread, imwrite

NAMES = ("Alice", "Bob", "Carol", "Dave")


def _axis(index: int) -> np.ndarray:
    vec = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
    vec[index] = 1.0
    return vec


class FakeDetector:
    """One 120 px face per photo; nothing once the non-black content is downscaled below 80 px wide."""
    name = "fake_det"
    device = "cpu"

    def detect(self, image):
        cols = np.flatnonzero(np.any(image > 0, axis=(0, 2)))
        content_w = int(cols[-1] - cols[0] + 1) if cols.size else 0
        if content_w < 80:
            return []
        box = np.array([40.0, 40.0, 160.0, 160.0], dtype=np.float32)
        kps = (ARCFACE_TEMPLATE + np.array([40.0, 40.0], dtype=np.float32)).astype(np.float32)
        return [Detection(box, 0.99, kps)]


class FakeEncoder:
    """Bright photos are Alice, mid-grey photos Bob, dark photos an unenrolled person."""
    device = "cpu"

    def embed_crops(self, crops):
        out = []
        for crop in crops:
            mask = np.any(crop > 0, axis=2) if crop.ndim == 3 else (crop > 0)
            level = float(np.mean(crop[mask])) if np.any(mask) else 0.0
            out.append(_axis(0) if level > 170 else _axis(1) if level > 100 else _axis(2))
        return out

    def embed_faces(self, image, detections):
        return self.embed_crops([image for _ in detections])


def _photo(path: Path, level: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((240, 320, 3), level, dtype=np.uint8)
    # A per-file marker in the top row (outside the face box) keeps every photo a distinct file.
    marker = zlib.crc32(path.as_posix().encode("utf-8")).to_bytes(4, "little")
    image[0, :4, 0] = np.frombuffer(marker, dtype=np.uint8)
    assert imwrite(path, image)


def _layout(root: Path) -> None:
    for i in range(5):
        _photo(root / "Alice/enroll/frontal" / f"f{i}.png", 200)
        _photo(root / "Bob/enroll/frontal" / f"f{i}.png", 140)
    for i in range(2):
        _photo(root / "Alice/enroll/left" / f"y{i}.png", 200)
        _photo(root / "Alice/enroll/smile" / f"s{i}.png", 200)
        _photo(root / "Alice/test/frontal" / f"t{i}.png", 200)
        _photo(root / "Alice/test/dark" / f"d{i}.png", 200)
        _photo(root / "Bob/test/frontal" / f"t{i}.png", 140)
        _photo(root / "Dave/test/frontal" / f"t{i}.png", 60)
    for i in range(3):
        _photo(root / "Alice/val" / f"v{i}.png", 200)
        _photo(root / "Bob/val" / f"v{i}.png", 140)
        _photo(root / "Carol/val" / f"v{i}.png", 60)


class ScanTests(unittest.TestCase):
    def test_layout_roles_poses_and_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _layout(root)
            _photo(root / "Bob/test/loose.png", 140)
            people = {p.name: p for p in ip.scan_photos(root)}
        self.assertEqual(sorted(people), list(NAMES))
        self.assertTrue(people["Alice"].enrolled and people["Bob"].enrolled)
        self.assertFalse(people["Carol"].enrolled or people["Dave"].enrolled)
        self.assertEqual(sorted({pose for _, pose in people["Alice"].enroll}), ["expression", "frontal", "yaw"])
        self.assertEqual(sorted({c for _, c in people["Bob"].test}), ["frontal", "unspecified"])

    def test_rejects_heic_and_missing_unenrolled_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _layout(root)
            (root / "Alice/val/phone.HEIC").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "HEIC"):
                ip.scan_photos(root)
            (root / "Alice/val/phone.HEIC").unlink()
            for photo in (root / "Carol/val").iterdir():
                photo.unlink()
            (root / "Carol/val").rmdir()
            (root / "Carol").rmdir()
            with self.assertRaisesRegex(ValueError, "unenrolled"):
                ip.scan_photos(root)

    def test_rejects_the_same_photo_copied_into_enroll_and_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _layout(root)
            self.assertEqual(len(ip.scan_photos(root)), len(NAMES))
            shutil.copyfile(root / "Alice/enroll/frontal/f0.png", root / "Alice/test/frontal/copy.png")
            with self.assertRaisesRegex(ValueError, "Alice/enroll/frontal/f0.png = Alice/test/frontal/copy.png"):
                ip.scan_photos(root)

    def test_gallery_uses_mixed_set_or_falls_back_to_frontal_first(self):
        self.assertEqual(ip.gallery_indices(["frontal"] * 5 + ["yaw", "expression"]), [0, 5, 6, 1, 2])
        self.assertEqual(ip.gallery_indices(["yaw", "frontal", "frontal", "frontal", "frontal", "frontal"]),
                         [1, 2, 3, 4, 5])


class FaceSizeCanvasTests(unittest.TestCase):
    def test_place_on_canvas_center_pastes_smaller_image(self):
        small = np.full((100, 200, 3), 180, dtype=np.uint8)
        canvas = ip.place_on_canvas(small, (1280, 720))
        self.assertEqual(canvas.shape, (720, 1280, 3))
        self.assertTrue(np.all(canvas[310:410, 540:740] == 180))
        self.assertEqual(int(canvas[0, 0, 0]), 0)
        self.assertEqual(int(canvas[309, 540, 0]), 0)
        self.assertEqual(int(canvas[410, 739, 0]), 0)

    def test_place_on_canvas_center_crops_larger_image(self):
        large = np.zeros((900, 1600, 3), dtype=np.uint8)
        large[90:810, 160:1440] = 220
        canvas = ip.place_on_canvas(large, (1280, 720))
        self.assertEqual(canvas.shape, (720, 1280, 3))
        self.assertTrue(np.all(canvas == 220))

    def test_place_on_canvas_handles_mixed_dimensions(self):
        tall = np.zeros((900, 400, 3), dtype=np.uint8)
        tall[90:810, :] = 150
        canvas = ip.place_on_canvas(tall, (1280, 720))
        self.assertEqual(canvas.shape, (720, 1280, 3))
        self.assertTrue(np.all(canvas[:, 440:840] == 150))
        self.assertTrue(np.all(canvas[:, :440] == 0))
        self.assertTrue(np.all(canvas[:, 840:] == 0))

    def test_face_size_study_runs_detection_and_embedding_on_1280x720_canvas(self):
        from experiments.identity_eval import build_mean_snapshot

        seen_det_shapes: list[tuple[int, int]] = []
        seen_emb_shapes: list[tuple[int, int]] = []

        class RecordingDetector(FakeDetector):
            def detect(self, image):
                seen_det_shapes.append(image.shape[:2])
                return super().detect(image)

        class RecordingEncoder(FakeEncoder):
            def embed_faces(self, image, detections):
                seen_emb_shapes.append(image.shape[:2])
                return super().embed_faces(image, detections)

        snapshot = build_mean_snapshot({"Alice": [_axis(0)]})
        rec = ip.ProbeRecord("Alice", "ID_1", "test", "frontal", 0, 1, "valid", _axis(0), 120.0,
                             np.full((240, 320, 3), 200, dtype=np.uint8))
        metrics, _ = ip.face_size_study([rec], snapshot, 0.5, RecordingDetector(), RecordingEncoder(), {"Alice": "ID_1"})
        self.assertEqual(metrics["canvas_px"], [1280, 720])
        self.assertEqual(seen_det_shapes, [(720, 1280)] * 4)
        self.assertEqual(seen_emb_shapes, [(720, 1280)] * 3)  # 112, 64, 32 detected; 24 missed


class AlignAblationTests(unittest.TestCase):
    def test_branches_use_their_own_templates_and_probe_embeddings(self):
        from experiments.identity_eval import build_mean_snapshot

        def record(expected, pid, aligned, unaligned, index):
            return ip.ProbeRecord(expected, pid, "val", "unspecified", index, 1, "valid", aligned, 120.0, None, unaligned)

        aligned_gallery = build_mean_snapshot({"Alice": [_axis(0)], "Bob": [_axis(1)]})
        unaligned_enroll = {"Alice": [_axis(0)] * 5, "Bob": [_axis(1)] * 5}
        picks = {"Alice": [0, 1, 2, 3, 4], "Bob": [0, 1, 2, 3, 4]}
        pseudonyms = {"Alice": "ID_1", "Bob": "ID_2", "Carol": "UNK_1"}
        val = [
            record("Alice", "ID_1", _axis(0), _axis(1), 0),   # unaligned crop matches the wrong person
            record("Bob", "ID_2", _axis(1), _axis(1), 0),
            record(None, "UNK_1", _axis(2), _axis(2), 0),
            ip.ProbeRecord(None, "UNK_1", "val", "unspecified", 1, 0, "no_face", None, None, None),
        ]
        metrics, rows = ip.align_ablation(unaligned_enroll, picks, val, aligned_gallery, 0.5, pseudonyms)
        self.assertEqual(metrics["aligned_5pt"]["closed_set_rank1"]["fraction"], "2/2")
        self.assertEqual(metrics["unaligned_box"]["closed_set_rank1"]["fraction"], "1/2")
        self.assertEqual(metrics["failures"]["not_valid"], 1)
        self.assertEqual(metrics["paired_correct_similarity_delta_aligned_minus_unaligned"]["count"], 1)
        self.assertEqual(rows[0]["unaligned_candidate_id"], "ID_2")


class PhotoInputTests(unittest.TestCase):
    def test_photo_folders_sample_every_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(4):
                _photo(Path(tmp) / f"{i}.png", 100)
            source = FrameSource(tmp)
            frames = list(calibration_frames(source))
            self.assertEqual([f.index for f in frames], [0, 1, 2, 3])
            self.assertEqual(source_time(source, frames[2]), 2 * SAMPLE_INTERVAL)

    def test_phone_exif_orientation_is_applied(self):
        # Phones store many photos sideways with an EXIF rotation tag; faces must come out upright.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rotated.jpg"
            exif = Image.Exif()
            exif[0x0112] = 6
            Image.new("RGB", (60, 20), (255, 0, 0)).save(path, exif=exif.tobytes())
            self.assertEqual(imread(path).shape[:2], (60, 20))


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.photos = root / "photos"
        _layout(self.photos)
        self.config = root / "app.toml"
        self.config.write_text('[app]\ndevice = "cpu"\n', encoding="utf-8")
        self.gallery = root / "gallery"
        self.output = root / "out"
        self.bio = root / "bio"
        self.frozen = root / "frozen.toml"

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *extra: str) -> int:
        args = [str(self.photos), "--config", str(self.config), "--output", str(self.output),
                "--biometric-dir", str(self.bio), "--frozen", str(self.frozen), *extra]
        with (
            patch("experiments.identity_photos.open_models", return_value=(FakeDetector(), FakeEncoder())),
            patch("src.app_config.Settings.identities", return_value=("enc-1", "cfg-1")),
            patch("experiments.identity_photos.load_settings", side_effect=self._settings),
        ):
            return ip.main(args)

    def _settings(self, path, device=None):
        from src.app_config import load_settings
        return load_settings(path, device=device, gallery=self.gallery)

    def _metrics(self, part: str) -> dict:
        return json.loads((self.output / part / "metrics.json").read_text(encoding="utf-8"))

    def test_dry_run_fits_tau_on_val_and_reports_every_analysis(self):
        self.assertEqual(self._run(), 0)
        fit = self._metrics("fit_threshold")
        self.assertEqual((fit["status"], fit["b"], fit["c"], fit["tau"]), ("fitted", 0.0, 1.0, 0.5))

        overall = self._metrics("evaluate")["overall"]
        self.assertEqual(overall["closed_set_rank1"]["fraction"], "6/6")
        self.assertEqual(overall["far"]["fraction"], "0/2")
        evaluation = self._metrics("evaluate")
        self.assertEqual(sorted(evaluation["by_condition"]), ["dark", "frontal"])
        self.assertEqual(sorted(evaluation["by_subject"]), ["ID_1", "ID_2", "UNK_2"])

        counts = self._metrics("enroll_count")
        self.assertTrue(all(counts["by_k"][k]["actual_subsets"] > 0 for k in ("1", "3", "5")))
        self.assertTrue(counts["diversity_k5"]["frontal_only_k5"]["available"])
        self.assertFalse(counts["diversity_k5"]["mixed_diversity_k5"]["available"])  # Bob has frontal only
        enroll = self._metrics("enroll")["identities"]
        self.assertEqual(enroll["ID_1"]["template_poses"], ["frontal", "yaw", "expression", "frontal", "yaw"])

        face_size = self._metrics("face_size")
        self.assertEqual(face_size["canvas_px"], [1280, 720])
        sizes = face_size["by_target_width_px"]
        self.assertEqual(sizes["112"]["detection_coverage"]["fraction"], "6/6")
        self.assertEqual(sizes["112"]["correct_identification_rate"]["fraction"], "4/4")
        self.assertEqual(sizes["24"]["detection_coverage"]["fraction"], "0/6")

        a1 = self._metrics("align_ablation")
        self.assertEqual((a1["available"], a1["probe_split"]), (True, "val"))
        self.assertEqual(a1["template_photos_by_subject"], {"ID_1": 5, "ID_2": 5})
        for branch in ("aligned_5pt", "unaligned_box"):
            self.assertEqual(a1[branch]["valid_probes"], 9)
            self.assertEqual(a1[branch]["closed_set_rank1"]["fraction"], "6/6")

        for path in self.output.rglob("*"):
            if path.suffix in (".json", ".csv"):
                text = path.read_text(encoding="utf-8")
                for name in NAMES:
                    self.assertNotIn(name, text, f"{name} leaked into {path.name}")
        self.assertIn("Alice", (self.bio / "pseudonyms.json").read_text(encoding="utf-8"))
        self.assertFalse((self.gallery / "templates.sqlite3").exists())
        self.assertNotIn("identity_calibration", self.config.read_text(encoding="utf-8"))

    def test_apply_writes_gallery_and_tau_and_refuses_foreign_templates(self):
        Gallery(self.gallery).enroll("Stranger", [_axis(5)], "enc-1")
        self.assertEqual(self._run("--apply"), 1)
        self.assertEqual(Gallery(self.gallery).snapshot().names, ("Stranger",))

        self.assertEqual(self._run("--apply", "--replace-gallery"), 0)
        snapshot = Gallery(self.gallery).snapshot()
        self.assertEqual(snapshot.names, ("Alice", "Bob"))
        config = tomllib.loads(self.config.read_text(encoding="utf-8"))
        self.assertAlmostEqual(config["identity_calibration"]["tau"], 0.5)
        frozen = tomllib.loads(self.frozen.read_text(encoding="utf-8"))
        self.assertEqual(frozen["gallery_version"], snapshot.version)


if __name__ == "__main__":
    unittest.main()
