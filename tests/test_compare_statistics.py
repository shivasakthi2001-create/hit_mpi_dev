"""Numerical and CLI regressions for multi-run scientific comparisons."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_statistics as compare


def run(label, x, y, **columns):
    return compare.Run(Path(label), label, {"time": np.asarray(x, dtype=float),
        "tke": np.asarray(y, dtype=float), **{k: np.asarray(v, dtype=float) for k, v in columns.items()}})


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, header, rows):
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def test_linear_signal_on_different_grids_and_overlap(self):
        reference = run("ref", [0, 1, 2, 3], [0, 2, 4, 6])
        other = run("other", [.5, 1.5, 2.5, 4], [4, 6, 8, 11])
        x, a, b, delta = compare.aligned_difference(other, reference, "tke")
        np.testing.assert_allclose(x, [.5, 1, 1.5, 2, 2.5, 3])
        np.testing.assert_allclose(delta, 3)
        self.assertLessEqual(x[-1], 3)  # no extrapolation to t=4

    def test_identical_samples_difference_is_zero(self):
        r = run("r", [0, .2, 1], [3, 5, 2])
        np.testing.assert_array_equal(compare.aligned_difference(r, r, "tke")[3], 0)

    def test_clipped_window_without_original_knots(self):
        a, b = run("a", [0, 10], [2, 12]), run("b", [0, 10], [0, 10])
        x, _, _, delta = compare.aligned_difference(a, b, "tke", xmin=4, xmax=6)
        np.testing.assert_array_equal(x, [4, 6])
        np.testing.assert_array_equal(delta, [2, 2])

    def test_exact_alignment(self):
        a, b = run("a", [0, 1, 2], [2, 4, 6]), run("b", [0, .5, 2], [1, 2, 3])
        x, _, _, delta = compare.aligned_difference(a, b, "tke", alignment="exact")
        np.testing.assert_array_equal(x, [0, 2])
        np.testing.assert_array_equal(delta, [1, 3])

    def test_nonoverlapping_runs_rejected(self):
        with self.assertRaisesRegex(ValueError, "no overlapping"):
            compare.aligned_difference(run("a", [0, 1], [1, 2]), run("b", [2, 3], [3, 4]), "tke")

    def test_relative_zero_and_threshold_are_undefined(self):
        a = run("a", [0, 1, 2, 3], [1, 3, -1, 2])
        b = run("b", [0, 1, 2, 3], [0, 2, -2, 1e-12])
        result = compare.aligned_difference(a, b, "tke", mode="percent", zero_threshold=1e-10)[3]
        np.testing.assert_allclose(result, [np.nan, 50, -50, np.nan], equal_nan=True)

    def test_absolute_mode(self):
        a, b = run("a", [0, 1], [1, 4]), run("b", [0, 1], [3, 2])
        np.testing.assert_array_equal(compare.aligned_difference(a, b, "tke", mode="absolute")[3], [2, 2])

    def test_nan_gap_not_bridged(self):
        a = run("a", [0, 1, 2], [1, np.nan, 3])
        b = run("b", [0, .5, 1, 1.5, 2], [0, 0, 0, 0, 0])
        delta = compare.aligned_difference(a, b, "tke")[3]
        np.testing.assert_allclose(delta, [1, np.nan, np.nan, np.nan, 3], equal_nan=True)

    def test_groups_use_common_columns_but_explicit_missing_rejected(self):
        a = run("a", [0, 1], [1, 2], turnover_time=[2, 2])
        b = run("b", [0, 1], [1, 3])
        self.assertEqual(compare.select_statistics([a, b], "time")[0], ["tke"])
        with self.assertRaisesRegex(ValueError, "turnover_time"):
            compare.select_statistics([a, b], "time", ["turnover_time"])

    def test_pair_count_and_reference_sign(self):
        self.assertEqual(compare.comparison_pairs(3, 1, "reference"), [(0, 1), (2, 1)])
        self.assertEqual(compare.comparison_pairs(3, 0, "all"), [(1, 0), (2, 0), (2, 1)])

    def test_bad_time_coordinates_rejected(self):
        path = self.write("bad.csv", ["time", "tke"], [[0, 2], [0, 3]])
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            compare.read_run(path, "bad")

    def test_spectrum_snapshot_selection(self):
        path = self.write("spectrum.csv", ["step", "time", "shell", "energy"],
            [[0, 0, 0, 0], [0, 0, 1, 2], [5, .5, 0, 0], [5, .5, 1, 3]])
        r = compare.read_run(path, "spectrum", "shell", "last")
        self.assertEqual(r.spectrum_time, .5)
        np.testing.assert_array_equal(r.data["energy"], [0, 3])
        with self.assertRaisesRegex(ValueError, "outside"):
            compare.read_run(path, "spectrum", "shell", "1")

    def test_input_is_never_overwritten(self):
        a = self.write("01_tke_differences.csv", ["time", "tke"], [[0, 1], [1, 2]])
        b = self.write("b.csv", ["time", "tke"], [[0, 2], [1, 3]])
        before = a.read_bytes()
        args = compare.parser().parse_args([str(a), str(b), "--stats", "tke", "-o", str(self.root)])
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            compare.run_comparison(args)
        self.assertEqual(before, a.read_bytes())

    def test_interactive_paths_repeated_plots_and_no_exit(self):
        a = self.write("run one.csv", ["time", "tke", "min_u"], [[0, 1, -2], [1, 2, -3]])
        b = self.write("run two.csv", ["time", "tke", "min_u"], [[0, 2, -1], [1, 3, -2]])
        output = self.root / "interactive"
        # An existing selection must survive another session.
        (output / "plot-001").mkdir(parents=True)
        answers = [str(self.root / "missing.csv"), f'"{a}"', str(a), "", str(b), "",
                   "list", "unknown_stat", "tke", "min_u", "no"]
        with patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(io.StringIO()) as captured:
            self.assertEqual(compare.main(["--formats", "png", "-o", str(output)]), 0)
        self.assertIn("Cannot use that file", captured.getvalue())
        self.assertIn("already selected", captured.getvalue())
        self.assertIn("Could not plot", captured.getvalue())
        for number, stat in [(2, "tke"), (3, "min_u")]:
            folder = output / f"plot-{number:03d}"
            manifest = json.loads((folder / "comparison_summary.json").read_text())
            self.assertEqual(manifest["statistics"], [stat])
            self.assertEqual(len(list(folder.glob("*.png"))), 2)
        self.assertFalse((output / "plot-004").exists())

    def test_interactive_with_cli_files_supports_groups(self):
        files = [self.write(f"r{i}.csv", ["time", "tke", "min_u"], [[0, i+1, -1], [1, i+2, -2]]) for i in range(2)]
        args = compare.parser().parse_args([*map(str, files), "--interactive", "--stats", "tke", "-o", str(self.root / "plots")])
        # Each answer replaces earlier selections rather than accumulating them.
        with patch("builtins.input", side_effect=["velocity", "all", "no"]), patch.object(compare, "run_comparison") as plot, contextlib.redirect_stdout(io.StringIO()):
            compare.interactive_comparison(args)
        self.assertEqual(plot.call_count, 2)
        self.assertTrue(plot.call_args_list[0].args[0].velocity)
        self.assertEqual(plot.call_args_list[0].args[0].stats, [])
        self.assertTrue(plot.call_args_list[1].args[0].all)
        self.assertFalse(plot.call_args_list[1].args[0].velocity)

    def test_interactive_can_exit_before_entering_files(self):
        with patch("builtins.input", return_value="no"), patch.object(compare, "run_comparison") as plot, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare.main([]), 0)
        plot.assert_not_called()
        with patch("builtins.input", side_effect=EOFError), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compare.main([]), 0)

    def test_three_run_plot_exports_and_csv_values(self):
        files = [self.write(f"run{i}.csv", ["time", "tke"], [[0, i + 1], [1, i + 2]]) for i in range(3)]
        output = self.root / "plots"
        args = compare.parser().parse_args([*map(str, files), "--labels", "A", "B", "C",
            "--stats", "tke", "--pairs", "all", "--formats", "png", "svg", "-o", str(output)])
        manifest = compare.run_comparison(args)
        self.assertEqual(len(manifest["difference_summaries"]["tke"]), 3)
        self.assertEqual(len(list(output.glob("*.png"))), 2)
        self.assertEqual(len(list(output.glob("*.svg"))), 2)
        self.assertTrue(all(p.stat().st_size > 100 for p in output.iterdir()))
        self.assertEqual(json.loads((output / "comparison_summary.json").read_text())["statistics"], ["tke"])
        with (output / "01_tke_differences.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([float(row["difference"]) for row in rows], [1, 1, 2, 2, 1, 1])


if __name__ == "__main__":
    unittest.main()
