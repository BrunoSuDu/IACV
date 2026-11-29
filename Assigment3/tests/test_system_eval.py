import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from experiments.output_stability import compute_stability
from experiments.scenario_score import load_pseudonym_file, score_scenarios
from experiments.scenario_score import main as scenario_main
from experiments.system_profile import profile_log, run_profile


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


class SystemProfileTests(unittest.TestCase):
    def test_profile_handles_empty_log_and_missing_fields_without_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            empty = root / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            report = run_profile([empty], root / "out", warmup_frames=5)
            run = report["runs"][0]
            self.assertEqual(run["processed_frames"], 0)
            self.assertIsNone(run["window_fps"])
            self.assertIsNone(run["headless_throughput_fps"])
            self.assertIsNone(run["source_resolution"])
            self.assertIsNone(run["resources"]["cpu_percent"]["median"])
            self.assertTrue((root / "out" / "metrics.json").is_file())
            self.assertTrue((root / "out" / "summary.csv").is_file())

    def test_profile_computes_window_fps_headless_throughput_timings_and_resources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            header = {
                "type": "header",
                "source_resolution": [1280, 720],
                "source_fps": 30.0,
                "is_camera": False,
                "frame_step": 1,
                "detector": {"name": "scrfd_10g", "device": "cuda", "config_id": "det-1"},
                "recognition": {"enabled": True, "device": "cuda", "config_id": "rec-1"},
                "attribute_modules": {
                    "age_gender": {"device": "cuda", "config_id": "ag-1"},
                    "expression": {"device": "cuda", "config_id": "ex-1"},
                },
            }
            windowed_rows = [header]
            headless_rows = [header]
            for i in range(6):
                base = {
                    "frame_index": i,
                    "source_time_s": i * 0.04,
                    "capture_monotonic_s": 100.0 + i * 0.05,
                    "processed": True,
                    "faces": [{"box": [0, 0, 50, 50]}],
                    "timings_ms": {
                        "read": 1.0,
                        "detection": 10.0 + i,
                        "alignment_embedding": 4.0,
                        "age_gender": 3.0,
                        "expression": 2.0,
                        "draw": 2.0,
                        "display_latency": 20.0,
                    },
                    "displayed": True,
                    "resources": {
                        "cpu_percent": 50.0 + i * 10,
                        "memory_bytes": (500 + i * 10) * 1024 * 1024,
                        "gpu_percent": 40 + i,
                        "gpu_used": 2048 * 1024 * 1024,
                        "gpu_total": 8192 * 1024 * 1024,
                    },
                }
                windowed_rows.append(base)
                headless_rows.append({
                    **base,
                    "displayed": False,
                    "timings_ms": {**base["timings_ms"], "draw": None, "display_latency": None},
                })

            win_log = root / "windowed.jsonl"
            hl_log = root / "headless.jsonl"
            _write_jsonl(win_log, windowed_rows)
            _write_jsonl(hl_log, headless_rows)

            win = profile_log(win_log, warmup_frames=2)
            self.assertEqual(win["steady_processed_frames"], 4)
            self.assertEqual(win["steady_displayed_frames"], 4)
            self.assertAlmostEqual(win["window_fps"], 20.0, places=5)
            self.assertIsNone(win["headless_throughput_fps"])
            self.assertEqual(win["source_resolution"], [1280, 720])
            self.assertAlmostEqual(win["source_fps"], 30.0)
            self.assertEqual(win["end_to_end_latency_ms"]["basis"], "display_latency")
            self.assertAlmostEqual(win["end_to_end_latency_ms"]["median"], 20.0)
            self.assertAlmostEqual(win["resources"]["cpu_percent"]["peak"], 100.0)
            self.assertAlmostEqual(win["resources"]["memory_mib"]["median"], 535.0)
            self.assertAlmostEqual(win["resources"]["gpu_total_mib"], 8192.0)
            self.assertEqual(win["devices"]["detector"], "cuda")

            hl = profile_log(hl_log, warmup_frames=2)
            self.assertIsNone(hl["window_fps"])
            self.assertAlmostEqual(hl["headless_throughput_fps"], 20.0, places=5)
            self.assertEqual(hl["end_to_end_latency_ms"]["basis"], "pipeline_stages_sum")


class OutputStabilityTests(unittest.TestCase):
    def test_stability_counts_flips_age_std_and_breaks_segments_on_misses(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "steady.jsonl"

            def make_face(id_disp, g_state, g_label, e_state, e_label, age_est, interval):
                return {
                    "box": [10, 10, 100, 100],
                    "state": "confirmed" if id_disp != "Unknown" else "unknown",
                    "display": id_disp,
                    "attributes": {
                        "apparent_age": {
                            "state": "interval" if interval is not None else "unavailable",
                            "estimate": age_est,
                            "interval": interval,
                        },
                        "gender_label": {"state": g_state, "label": g_label},
                        "facial_expression": {"state": e_state, "label": e_label},
                    },
                }

            rows = [
                {"type": "header", "source_resolution": [640, 480], "source_fps": 2.0},
                # Segment 1: frames 0, 1 (dt = 0.5 s) -> identity stays PersonA, expr flips happy -> neutral, interval changes
                {"frame_index": 0, "source_time_s": 0.0, "processed": True,
                 "faces": [make_face("PersonA", "accepted", "male", "accepted", "happy", 24.0, [16, 32])]},
                {"frame_index": 1, "source_time_s": 0.5, "processed": True,
                 "faces": [make_face("PersonA", "accepted", "male", "accepted", "neutral", 26.0, [18, 34])]},
                # Missed detection at frame 2 breaks continuity!
                {"frame_index": 2, "source_time_s": 1.0, "processed": True, "faces": []},
                # Segment 2: frames 3, 4 (dt = 0.5 s) -> identity changes from PersonA (in seg 1) to Unknown at seg 2 start (NOT counted as flip!),
                # then Unknown -> PersonA on frame 4 (1 flip over 0.5 s).
                {"frame_index": 3, "source_time_s": 1.5, "processed": True,
                 "faces": [make_face("Unknown", "uncertain", "male", "unavailable", None, 25.0, [17, 33])]},
                {"frame_index": 4, "source_time_s": 2.0, "processed": True,
                 "faces": [make_face("PersonA", "accepted", "male", "accepted", "happy", 25.0, [17, 33])]},
            ]
            _write_jsonl(log, rows)
            stats = compute_stability(log)
            self.assertEqual(stats["missed_detection_frames"], 1)
            self.assertEqual(stats["single_face_frames"], 4)
            # Identity: 2 valid pairs (0->1 no flip, 3->4 flip), total dt = 1.0 s -> 1.0 flip/s
            self.assertEqual(stats["identity"]["segments"], 2)
            self.assertEqual(stats["identity"]["valid_pairs"], 2)
            self.assertEqual(stats["identity"]["flips"], 1)
            self.assertAlmostEqual(stats["identity"]["flips_per_second"], 1.0)
            # Gender: 0->1 male->male (no flip), 3->4 uncertain->male (1 flip), total dt = 1.0 s
            self.assertEqual(stats["gender_label"]["flips"], 1)
            self.assertAlmostEqual(stats["gender_label"]["flips_per_second"], 1.0)
            # Expression: frame 3 unavailable breaks seg 2, so only 1 valid pair (0->1, flip, dt=0.5s -> 2.0 flips/s)
            self.assertEqual(stats["facial_expression"]["missing_frames"], 1)
            self.assertEqual(stats["facial_expression"]["valid_pairs"], 1)
            self.assertAlmostEqual(stats["facial_expression"]["flips_per_second"], 2.0)
            # Age: estimates [24, 26, 25, 25], mean=25, std(ddof=0)=sqrt(0.5)
            self.assertAlmostEqual(stats["apparent_age"]["std_ddof0"], 0.5 ** 0.5, places=6)
            # Age interval pairs: (0->1 changed), (3->4 unchanged) -> 1/2 = 0.5
            self.assertEqual(stats["apparent_age"]["valid_interval_pairs"], 2)
            self.assertAlmostEqual(stats["apparent_age"]["interval_endpoint_change_rate"], 0.5)

    def test_stability_handles_empty_log(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "empty.jsonl"
            log.write_text("", encoding="utf-8")
            stats = compute_stability(log)
            self.assertIsNone(stats["identity"]["flips_per_second"])
            self.assertIsNone(stats["apparent_age"]["std_ddof0"])
            self.assertIsNone(stats["apparent_age"]["interval_endpoint_change_rate"])


class ScenarioScoreTests(unittest.TestCase):
    def test_scores_all_five_scenarios_with_iou_matching_and_provisional_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Scene 1: single_multi (1 exact, 1 mismatch -> 1/2)
            _write_jsonl(root / "s1.jsonl", [
                {"frame_index": 0, "source_time_s": 0.0, "processed": True, "faces": [{"box": [0, 0, 50, 50]}]},
                {"frame_index": 1, "source_time_s": 1.0, "processed": True, "faces": []},
            ])
            # Scene 2: enter_leave (present with 1 extra box; empty with 0 false boxes -> pass)
            _write_jsonl(root / "s2.jsonl", [
                {"frame_index": 0, "source_time_s": 0.0, "processed": True,
                 "faces": [{"box": [0, 0, 50, 50]}, {"box": [100, 100, 140, 140]}]},
                {"frame_index": 1, "source_time_s": 5.0, "processed": True, "faces": []},
            ])
            (root / "s2_boxes.csv").write_text(
                "frame_index,x1,y1,x2,y2,identity,role,condition\n"
                "0,0,0,50,50,PersonA,enrolled,\n",
                encoding="utf-8",
            )
            # Scene 3: conditions (pose: 1/1 matched, gender uncertain, expr unavailable)
            _write_jsonl(root / "s3.jsonl", [
                {"frame_index": 0, "source_time_s": 0.0, "processed": True, "faces": [{
                    "box": [0, 0, 50, 50],
                    "attributes": {
                        "gender_label": {"state": "uncertain", "label": "male"},
                        "facial_expression": {"state": "unavailable", "label": None},
                    },
                }]},
            ])
            # Scene 4: two_enrolled (PersonA confirmed, PersonB provisional -> provisional does NOT count as confirmed)
            _write_jsonl(root / "s4.jsonl", [
                {"frame_index": 0, "source_time_s": 0.0, "processed": True, "calibration_state": "verified", "faces": [
                    {"box": [0, 0, 50, 50], "state": "confirmed", "name": "PersonA"},
                    {"box": [100, 0, 150, 50], "state": "provisional", "name": "PersonB"},
                ]},
            ])
            (root / "s4_boxes.csv").write_text(
                "frame_index,x1,y1,x2,y2,identity,role,condition\n"
                "0,0,0,50,50,PersonA,enrolled,\n"
                "0,100,0,150,50,PersonB,enrolled,\n",
                encoding="utf-8",
            )
            # Scene 5: unenrolled (1 rejected properly, 1 missed -> 1/2)
            _write_jsonl(root / "s5.jsonl", [
                {"frame_index": 0, "source_time_s": 0.0, "processed": True, "calibration_state": "verified",
                 "faces": [{"box": [0, 0, 50, 50], "embedding_valid": True, "state": "unknown", "name": None}]},
                {"frame_index": 1, "source_time_s": 1.0, "processed": True, "calibration_state": "verified",
                 "faces": []},
            ])
            (root / "s5_boxes.csv").write_text(
                "frame_index,x1,y1,x2,y2,identity,role,condition\n"
                "0,0,0,50,50,,unenrolled,\n"
                "1,0,0,50,50,,unenrolled,\n",
                encoding="utf-8",
            )

            cfg = root / "scenarios.toml"
            cfg.write_text(
                'iou_threshold = 0.5\n'
                '[[scenarios]]\nname="S1"\ntype="single_multi"\nlog="s1.jsonl"\nmin_exact_count_rate=0.5\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=1\n'
                '[[scenarios]]\nname="S2"\ntype="enter_leave"\nlog="s2.jsonl"\nboxes_csv="s2_boxes.csv"\nmax_false_box_frames=0\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=1\n'
                '  [[scenarios.segments]]\n  start_s=4.0\n  end_s=6.0\n  expected_count=0\n'
                '[[scenarios]]\nname="S3"\ntype="conditions"\nlog="s3.jsonl"\nmin_detection_coverage=0.5\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=1\n  condition="pose"\n'
                '[[scenarios]]\nname="S4"\ntype="two_enrolled"\nlog="s4.jsonl"\nboxes_csv="s4_boxes.csv"\nmin_person_correct_rate=0.8\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=2\n'
                '[[scenarios]]\nname="S5"\ntype="unenrolled"\nlog="s5.jsonl"\nboxes_csv="s5_boxes.csv"\nmin_rejection_rate=0.9\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=1\n',
                encoding="utf-8",
            )
            out_dir = root / "out"
            report = score_scenarios(cfg, out_dir)
            by_name = {s["name"]: s for s in report["scenarios"]}
            self.assertEqual(by_name["S1"]["status"], "pass")
            self.assertEqual(by_name["S1"]["exact_count_frames"], 1)
            self.assertEqual(by_name["S2"]["status"], "pass")
            self.assertEqual(by_name["S2"]["extra_boxes_on_present_frames"], 1)
            self.assertEqual(by_name["S3"]["conditions"]["pose"]["gender_uncertain"], 1)
            self.assertEqual(by_name["S3"]["conditions"]["pose"]["expression_unavailable"], 1)
            self.assertEqual(by_name["S4"]["per_person"]["PersonA"]["confirmed_correct"], 1)
            self.assertEqual(by_name["S4"]["per_person"]["PersonB"]["confirmed_correct"], 0)
            self.assertEqual(by_name["S4"]["per_person"]["PersonB"]["provisional_correct"], 1)
            self.assertEqual(by_name["S4"]["status"], "fail")
            self.assertEqual(by_name["S5"]["correct_rejected"], 1)
            self.assertEqual(by_name["S5"]["missed"], 1)
            self.assertEqual(by_name["S5"]["status"], "fail")
            self.assertTrue((out_dir / "acceptance_table.md").is_file())
            # Written files must carry pseudonyms only; the in-memory report keeps real names.
            for written in ("metrics.json", "acceptance_table.md", "summary.csv"):
                text = (out_dir / written).read_text(encoding="utf-8")
                self.assertNotIn("PersonA", text, written)
                self.assertNotIn("PersonB", text, written)
            public = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            s4 = {s["name"]: s for s in public["scenarios"]}["S4"]
            self.assertEqual(set(s4["per_person"]), {"ID_1", "ID_2"})
            self.assertIn("ID_1", s4["actual_summary"])
            self.assertTrue((out_dir / "metrics.json").is_file())

    def test_scenes_without_boxes_use_counts_and_name_presence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = {"box": [0, 0, 50, 50], "state": "confirmed", "name": "PersonA"}
            b = {"box": [100, 0, 150, 50], "state": "confirmed", "name": "PersonB"}
            unknown = {"box": [100, 0, 150, 50], "state": "unknown", "name": None}
            _write_jsonl(root / "s2.jsonl", [
                {"frame_index": 0, "source_time_s": 0.5, "processed": True, "faces": []},
                {"frame_index": 1, "source_time_s": 1.5, "processed": True, "faces": [a, unknown]},  # 1 extra box
                {"frame_index": 2, "source_time_s": 2.5, "processed": True, "faces": [a]},
                {"frame_index": 3, "source_time_s": 3.5, "processed": True, "faces": []},
            ])
            _write_jsonl(root / "s4.jsonl", [
                {"frame_index": i, "source_time_s": 0.1 + i, "processed": True, "calibration_state": "verified",
                 "faces": faces}
                for i, faces in enumerate([[a, b], [a, b], [a, unknown], [a, b], [a, b]])
            ])
            cfg = root / "scenarios.toml"
            cfg.write_text(
                '[[scenarios]]\nname="S2"\ntype="enter_leave"\nlog="s2.jsonl"\nmax_false_box_frames=0\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=1.0\n  expected_count=0\n'
                '  [[scenarios.segments]]\n  start_s=1.0\n  end_s=3.0\n  expected_count=1\n'
                '  [[scenarios.segments]]\n  start_s=3.0\n  end_s=4.0\n  expected_count=0\n'
                '[[scenarios]]\nname="S4"\ntype="two_enrolled"\nlog="s4.jsonl"\nmin_person_correct_rate=0.8\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=5.0\n  expected_count=2\n'
                '  present_identities=["PersonA", "PersonB"]\n',
                encoding="utf-8",
            )
            out_dir = root / "out"
            report = {s["name"]: s for s in score_scenarios(cfg, out_dir)["scenarios"]}

            s2 = report["S2"]
            self.assertEqual((s2["status"], s2["empty_frames"], s2["false_box_frames_after_leave"]), ("pass", 2, 0))
            self.assertEqual((s2["annotated_present_frames"], s2["extra_boxes_on_present_frames"]), (2, 1))
            self.assertEqual(s2["present_frames_method"], "count (no target boxes)")

            s4 = report["S4"]
            self.assertEqual(s4["per_person"]["PersonA"]["confirmed_correct"], 5)
            self.assertEqual(s4["per_person"]["PersonB"]["confirmed_correct"], 4)
            self.assertEqual(s4["per_person"]["PersonB"]["unknown"], 1)
            self.assertEqual(s4["status"], "pass")  # 4/5 = 0.8 for PersonB
            self.assertIn("name presence", s4["scoring_method"])
            self.assertEqual(s4["unverified_segments"], [])
            written = (out_dir / "metrics.json").read_text(encoding="utf-8")
            self.assertNotIn("PersonB", written)
            self.assertEqual(json.loads(written)["scenarios"][1]["per_person"]["ID_1"]["confirmed_correct"], 5)

            # The photo evaluation's map keeps each person's pseudonym (PersonB is ID_1 there).
            pmap = root / "pseudonyms.json"
            pmap.write_text(json.dumps({"name_to_pseudonym": {"PersonB": "ID_1", "PersonA": "ID_2", "Guest": "UNK_1"}}),
                            encoding="utf-8")
            known_out = root / "known"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(scenario_main(["--config", str(cfg), "--output", str(known_out),
                                                "--pseudonyms", str(pmap)]), 0)
            per_person = json.loads((known_out / "metrics.json").read_text(encoding="utf-8"))["scenarios"][1]["per_person"]
            self.assertEqual((per_person["ID_1"]["unknown"], per_person["ID_2"]["confirmed_correct"]), (1, 5))
            pmap.write_text(json.dumps({"name_to_pseudonym": {"PersonB": "ID_2"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "without gaps"):
                score_scenarios(cfg, root / "bad", load_pseudonym_file(pmap))

    def test_scoring_without_boxes_catches_misses_duplicate_names_and_extra_face_accepts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = {"box": [0, 0, 50, 50], "state": "confirmed", "name": "PersonA", "embedding_valid": True}
            b = {"box": [100, 0, 150, 50], "state": "confirmed", "name": "PersonB", "embedding_valid": True}
            b_again = {"box": [0, 0, 50, 50], "state": "confirmed", "name": "PersonB", "embedding_valid": True}
            unknown = {"box": [0, 0, 50, 50], "state": "unknown", "name": None, "embedding_valid": True}
            _write_jsonl(root / "s2.jsonl", [
                {"frame_index": 0, "source_time_s": 0.5, "processed": True, "faces": []},
                {"frame_index": 1, "source_time_s": 1.5, "processed": True, "faces": []},  # person missed
                {"frame_index": 2, "source_time_s": 2.5, "processed": True, "faces": [a]},
            ])
            _write_jsonl(root / "s4.jsonl", [
                {"frame_index": i, "source_time_s": 0.1 + i, "processed": True, "calibration_state": "verified",
                 "faces": faces}
                for i, faces in enumerate([[a, b], [a, b], [a, b], [a, b], [b_again, b]])
            ])
            _write_jsonl(root / "s5.jsonl", [
                {"frame_index": i, "source_time_s": 0.1 + i, "processed": True, "calibration_state": "verified",
                 "faces": faces}
                for i, faces in enumerate([[unknown]] * 9 + [[unknown, a]])
            ])
            cfg = root / "scenarios.toml"
            cfg.write_text(
                '[[scenarios]]\nname="S2"\ntype="enter_leave"\nlog="s2.jsonl"\nmax_false_box_frames=0\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=1.0\n  expected_count=0\n'
                '  [[scenarios.segments]]\n  start_s=1.0\n  end_s=3.0\n  expected_count=1\n'
                '[[scenarios]]\nname="S4"\ntype="two_enrolled"\nlog="s4.jsonl"\nmin_person_correct_rate=0.8\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=5.0\n  expected_count=2\n'
                '  present_identities=["PersonA", "PersonB"]\n'
                '[[scenarios]]\nname="S5"\ntype="unenrolled"\nlog="s5.jsonl"\nmin_rejection_rate=0.9\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=10.0\n  expected_count=1\n',
                encoding="utf-8",
            )
            report = {s["name"]: s for s in score_scenarios(cfg, root / "out")["scenarios"]}

            self.assertEqual((report["S2"]["status"], report["S2"]["missed_present_frames"]), ("pass", 1))

            s4 = report["S4"]
            self.assertEqual(s4["duplicate_name_frames"], 1)
            self.assertEqual(s4["per_person"]["PersonA"]["wrong_name"], 1)
            self.assertEqual(s4["per_person"]["PersonB"]["confirmed_correct"], 5)
            self.assertEqual(s4["status"], "fail")  # rates are 4/5 and 5/5, but one face carried the other's name

            s5 = report["S5"]
            self.assertEqual((s5["correct_rejected"], s5["false_accept_confirmed"]), (10, 1))
            self.assertEqual(s5["status"], "fail")

    def test_multi_face_without_boxes_warns_and_marks_identity_segments_unverified(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Unenrolled scenario: segment 0 has boxes (1 target, passes), segment 1 has expected_count=2 and no boxes.
            _write_jsonl(root / "u_mixed.jsonl", [
                {"frame_index": 0, "source_time_s": 1.0, "processed": True, "calibration_state": "verified",
                 "faces": [{"box": [0, 0, 50, 50], "embedding_valid": True, "state": "unknown", "name": None}]},
                {"frame_index": 1, "source_time_s": 5.0, "processed": True, "calibration_state": "verified",
                 "faces": [
                     {"box": [0, 0, 50, 50], "embedding_valid": True, "state": "confirmed", "name": "PersonA"},
                     {"box": [100, 0, 150, 50], "embedding_valid": True, "state": "unknown", "name": None},
                 ]},
            ])
            (root / "u_mixed_boxes.csv").write_text(
                "frame_index,x1,y1,x2,y2,identity,role,condition\n"
                "0,0,0,50,50,,unenrolled,\n",
                encoding="utf-8",
            )
            # Unenrolled scenario with only an unboxed multi-face segment -> overall status unverified.
            _write_jsonl(root / "u_only_unboxed.jsonl", [
                {"frame_index": 0, "source_time_s": 1.0, "processed": True, "calibration_state": "verified",
                 "faces": [
                     {"box": [0, 0, 50, 50], "embedding_valid": True, "state": "unknown", "name": None},
                     {"box": [100, 0, 150, 50], "embedding_valid": True, "state": "unknown", "name": None},
                 ]},
            ])
            # Two enrolled scenario: segment 0 annotated (passes), segment 1 unboxed (unverified & excluded).
            _write_jsonl(root / "two_mixed.jsonl", [
                {"frame_index": 0, "source_time_s": 1.0, "processed": True, "calibration_state": "verified",
                 "faces": [
                     {"box": [0, 0, 50, 50], "state": "confirmed", "name": "PersonA"},
                     {"box": [100, 0, 150, 50], "state": "confirmed", "name": "PersonB"},
                 ]},
                {"frame_index": 1, "source_time_s": 5.0, "processed": True, "calibration_state": "verified",
                 "faces": [
                     {"box": [0, 0, 50, 50], "state": "unknown", "name": None},
                     {"box": [100, 0, 150, 50], "state": "unknown", "name": None},
                 ]},
            ])
            (root / "two_mixed_boxes.csv").write_text(
                "frame_index,x1,y1,x2,y2,identity,role,condition\n"
                "0,0,0,50,50,PersonA,enrolled,\n"
                "0,100,0,150,50,PersonB,enrolled,\n",
                encoding="utf-8",
            )
            # Conditions scenario with expected_count=2 and no boxes -> warns.
            _write_jsonl(root / "cond_multi.jsonl", [
                {"frame_index": 0, "source_time_s": 1.0, "processed": True,
                 "faces": [{"box": [0, 0, 50, 50], "attributes": {}}, {"box": [80, 0, 130, 50], "attributes": {}}]},
            ])

            cfg = root / "scenarios.toml"
            cfg.write_text(
                'iou_threshold = 0.5\n'
                '[[scenarios]]\nname="UnenrolledMixed"\ntype="unenrolled"\nlog="u_mixed.jsonl"\n'
                'boxes_csv="u_mixed_boxes.csv"\nmin_rejection_rate=0.9\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=1\n'
                '  [[scenarios.segments]]\n  start_s=4.0\n  end_s=6.0\n  expected_count=2\n'
                '[[scenarios]]\nname="UnenrolledUnboxed"\ntype="unenrolled"\nlog="u_only_unboxed.jsonl"\n'
                'min_rejection_rate=0.9\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=2\n'
                '[[scenarios]]\nname="TwoEnrolledMixed"\ntype="two_enrolled"\nlog="two_mixed.jsonl"\n'
                'boxes_csv="two_mixed_boxes.csv"\nmin_person_correct_rate=0.8\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=2\n'
                '  [[scenarios.segments]]\n  start_s=4.0\n  end_s=6.0\n  expected_count=2\n'
                '[[scenarios]]\nname="CondMulti"\ntype="conditions"\nlog="cond_multi.jsonl"\n'
                'min_detection_coverage=0.5\n'
                '  [[scenarios.segments]]\n  start_s=0.0\n  end_s=2.0\n  expected_count=2\n  condition="pose"\n',
                encoding="utf-8",
            )
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                report = score_scenarios(cfg)

            stderr_text = stderr_buf.getvalue()
            by_name = {s["name"]: s for s in report["scenarios"]}

            # UnenrolledMixed: segment 1 (which would have caused a false accept!) is excluded as unverified.
            um = by_name["UnenrolledMixed"]
            self.assertEqual(um["status"], "pass")
            self.assertEqual(um["targets"], 1)
            self.assertEqual(um["false_accept_confirmed"], 0)
            self.assertEqual(len(um["unverified_segments"]), 1)
            self.assertEqual(um["unverified_segments"][0]["status"], "unverified")
            self.assertEqual(um["unverified_segments"][0]["segment_index"], 1)
            self.assertEqual(len(um["warnings"]), 1)
            self.assertIn("UnenrolledMixed", stderr_text)

            # UnenrolledUnboxed: only segment is unverified -> scenario status unverified.
            uu = by_name["UnenrolledUnboxed"]
            self.assertEqual(uu["status"], "unverified")
            self.assertEqual(uu["targets"], 0)
            self.assertEqual(len(uu["unverified_segments"]), 1)
            self.assertEqual(len(uu["warnings"]), 1)
            self.assertIn("UnenrolledUnboxed", stderr_text)

            # TwoEnrolledMixed: segment 1 excluded as unverified -> segment 0 passes.
            tm = by_name["TwoEnrolledMixed"]
            self.assertEqual(tm["status"], "pass")
            self.assertEqual(tm["per_person"]["PersonA"]["targets"], 1)
            self.assertEqual(tm["per_person"]["PersonB"]["targets"], 1)
            self.assertEqual(len(tm["unverified_segments"]), 1)
            self.assertEqual(tm["unverified_segments"][0]["status"], "unverified")
            self.assertEqual(len(tm["warnings"]), 1)
            self.assertIn("TwoEnrolledMixed", stderr_text)

            # CondMulti: emits warning.
            cm = by_name["CondMulti"]
            self.assertEqual(len(cm["warnings"]), 1)
            self.assertIn("CondMulti", stderr_text)


if __name__ == "__main__":
    unittest.main()
