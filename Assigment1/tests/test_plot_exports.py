"""Export contracts; no real experiments or report figures are generated."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.plot_outputs import PlotOutputs
from experiments.report_part2 import build_report


class PlotExportTests(unittest.TestCase):
    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            sentinel = directory / "existing.csv"
            sentinel.write_text("original", encoding="utf8")
            with self.assertRaises(FileExistsError):
                PlotOutputs(directory)
            self.assertEqual(sentinel.read_text(encoding="utf8"), "original")

    def test_named_index_precision_and_missing_values_survive_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = PlotOutputs(Path(temporary) / "exports")
            output.section("matching")
            original = pd.DataFrame(
                {"precision": [0.123456789012345, np.nan]},
                index=pd.Index(["sift/bf_ratio", "orb/bf_ratio"], name="config"),
            )
            output.table(original)
            actual = pd.read_csv(output.tables / "matching_01.csv", index_col="config")
            pd.testing.assert_frame_equal(original, actual)

    def test_all_pending_figures_get_distinct_names_and_are_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = PlotOutputs(Path(temporary) / "exports")
            output.section("geometry")
            first, second = Mock(), Mock()
            with patch("matplotlib.pyplot.get_fignums", return_value=[1, 2]), \
                 patch("matplotlib.pyplot.figure", side_effect=[first, second]), \
                 patch("matplotlib.pyplot.close") as close:
                output.save_figures()
            self.assertEqual(first.savefig.call_args.args[0].name, "geometry_01.png")
            self.assertEqual(second.savefig.call_args.args[0].name, "geometry_02.png")
            self.assertEqual(close.call_count, 2)

    def test_part2_report_keeps_summary_tables_and_calls_png_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            runs = pd.DataFrame([
                {"is_primary": True, "config": "sift/bf_crosscheck", "scene": "example",
                 "image_count": 2, "reference": 1, "ransac_threshold_px": 3., "blend": blend,
                 "panorama_success": False, "blend_boundary_rgb_jump": np.nan,
                 "blend_ms": np.nan}
                for blend in ["average", "feather"]
            ])
            frames = ({"code_sha256": "experiment"}, {"run_id": "run"}, runs,
                      pd.DataFrame({"has_ground_truth": pd.Series(dtype=bool)}),
                      pd.DataFrame(), pd.DataFrame())
            with patch("experiments.report_part2.validate_results", return_value=frames), \
                 patch("experiments.report_part2.source_identity", return_value="report"), \
                 patch("experiments.plot_part2.generate_plots") as plot:
                build_report(directory)
            plot.assert_called_once_with(directory)
            self.assertTrue((directory / "comparison/run_summary.csv").is_file())
            self.assertTrue((directory / "comparison/blend_comparisons.csv").is_file())
            self.assertFalse(list(directory.rglob("*.ipynb")))
            self.assertFalse(list(directory.rglob("*.html")))


if __name__ == "__main__":
    unittest.main()
