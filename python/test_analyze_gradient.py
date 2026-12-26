"""Tests of analyze_gradient.py on made-up input.

Run it from any folder with
    python -I test_analyze_gradient.py

The tests write the tables of gradient_experiment.py for eight made-up episodes of four points each into temporary
folders, which they remove. Along cc3 and cc4 the value changes across the window at the even points only, so each
episode's share is one half. Along cc0 the slope across every window is 2, the mean of 11 gradients 1.8 and of 21
gradients 1.9, so the missed share falls from 0.1 to 0.05 and the paired row lies below 0; along cc1 the two means are
equal, so the paired row is 0. Episode FAILED has a value that is not finite at its point 0. In the control the
relative difference is 1e-3 in single precision and 1e-7 in double, one window has the speed floor below its limit and
one has a flat value and gradient. The program prints each failure and the counts of tests, and its exit code is 0 if
every test passed and 1 otherwise.
"""
import contextlib
import csv
import importlib.util
import io
import pathlib
import re
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


grad = load("analyze_gradient")
EPISODES = (3, 7, 11, 12, 20, 41, 50, 51)
FAILED = 12
POINTS = 4


def sumo_point(e, p):
    row = {"episode": e, "point": p, "n_frames": 200, "value": "nan" if (e == FAILED and p == 0) else "100.5",
           "reference": "100.5",
           "scalar_replay": "100.5", "largest_gradient_cc3": "0.0", "largest_gradient_cc4": "0.0",
           grad.WINDOW_FAILURE_COLUMN: 0, "gradients_computed": 1 + 9 * 3 * 11 + 2 * 3 * 10,
           "nonzero_gradients_cc3": 0, "nonzero_gradients_cc4": 0}
    row.update({f"gradient_{n}": "0.5" for n in grad.SUMO_NAMES})
    row["gradient_cc3"] = row["gradient_cc4"] = "0.0"
    return row


def sumo_window(e, p, name):
    row = {"episode": e, "point": p, "parameter": name, "width": "0.1", "low_value": "10.0", "high_value": "10.0",
           "mean_gradient": "0.0", "gradients_not_finite": 0, "mean_gradient_21": "", "gradients_not_finite_21": ""}
    if name in grad.SWITCH_PARAMETERS:
        row["high_value"] = "10.5" if p % 2 == 0 else "10.0"
    if name in grad.MIXED_PARAMETERS:
        row.update(high_value="10.2", mean_gradient="1.8", gradients_not_finite_21=0,
                   mean_gradient_21="1.9" if name == "cc0" else "1.8")
    return row


def idm_point(e, p):
    row = {"episode": e, "point": p, "value": "50.0"}
    row.update({f"gradient_{n}": "0.1" for n in grad.IDM_NAMES})
    return row


def idm_window(e, p, name):
    row = {"episode": e, "point": p, "parameter": name, "width": "0.01", "low_value": "5.0", "high_value": "5.01",
           "mean_gradient": repr(1.0 / (1 - 1e-3)), "gradients_not_finite": 0,
           "mean_gradient_double": repr(1.0 / (1 - 1e-7)), "gradients_not_finite_double": 0,
           "low_value_single": "5.0", "high_value_single": "5.01", "mean_gradient_21": repr(1.0 / (1 - 5e-4)),
           "mean_gradient_double_21": repr(1.0 / (1 - 1e-7)), "lowest_floor_argument": "3.0",
           "largest_difference_of_single_from_double_at_the_ends": "1e-06",
           "largest_scaled_difference_of_own_replay": "1e-12"}
    if e == 3 and p == 1 and name == "v0":
        row["lowest_floor_argument"] = "0.001"
    if e == 3 and p == 2 and name == "v0":
        row.update(high_value="5.0", mean_gradient="0.0", mean_gradient_double="0.0")
    return row


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([row[c] for c in header] for row in rows)


class Made:
    """A temporary folder with the program's tables and the list of the run."""

    def __init__(self, change=None):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="test_gradient_"))
        self.input = self.root / "experiment"
        self.output = self.root / "analysis"
        self.input.mkdir()
        self.ids = self.root / "ids.txt"
        text = "".join(f"{e}\n" for e in EPISODES)
        self.ids.write_text(text, newline="\n")
        (self.input / "episode_ids_read.txt").write_text(text, newline="\n")
        keys = [(e, p) for e in EPISODES for p in range(POINTS)]
        self.sumo_points = [sumo_point(e, p) for e, p in keys]
        self.windows = [[sumo_window(e, p, n) for e, p in keys if not (e == FAILED and p == 0)
                         for n in grad.SUMO_NAMES] for _ in grad.SUMO_WINDOWS_FILES]
        self.idm_points = [idm_point(e, p) for e, p in keys]
        self.idm_windows = [idm_window(e, p, n) for e, p in keys for n in grad.IDM_NAMES]
        if change is not None:
            change(self)
        write_csv(self.input / grad.SUMO_POINTS_FILE, grad.SUMO_POINT_COLUMNS, self.sumo_points)
        for name, rows in zip(grad.SUMO_WINDOWS_FILES, self.windows):
            write_csv(self.input / name, grad.SUMO_WINDOW_COLUMNS, rows)
        write_csv(self.input / grad.IDM_POINTS_FILE, grad.IDM_POINT_COLUMNS, self.idm_points)
        write_csv(self.input / grad.IDM_WINDOWS_FILE, grad.IDM_WINDOW_COLUMNS, self.idm_windows)

    def analyze(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = grad.main([str(self.input), str(self.output), "--episode-ids", str(self.ids)])
        report = self.output / grad.REPORT_FILE
        return code, out.getvalue() + err.getvalue(), report.read_text(encoding="ascii") if report.is_file() else ""

    def remove(self):
        shutil.rmtree(self.root)


def run_with(change=None):
    made = Made(change)
    try:
        code, text, report = made.analyze()
        table = []
        if (made.output / grad.EPISODES_FILE).is_file():
            with open(made.output / grad.EPISODES_FILE, newline="", encoding="ascii") as f:
                table = list(csv.DictReader(f))
        return code, text, report, table
    finally:
        made.remove()


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code, cls.text, cls.report, cls.table = run_with()

    def section(self, start):
        return self.report.split(start, 1)[1]

    def test_exit_and_words(self):
        self.assertEqual(self.code, 0, self.text)
        for word in ("holds", "fails", "passes", "verdict"):
            self.assertIsNone(re.search(rf"\b{word}\b", self.report.lower()), word)
        stated = int(re.search(r"This report prints (\d+) intervals", self.report).group(1))
        self.assertEqual(stated, len(re.findall(r"95% interval ", self.report)))

    def test_checks(self):
        computed = (len(EPISODES) * POINTS - 1) * (1 + 9 * 3 * 11 + 2 * 3 * 10)
        self.assertIn(f"Gradients computed at the points that enter: {computed}; with a component along cc3 that is "
                      "not zero: 0; along cc4: 0", self.report)
        self.assertIn("Failures with a value that is not finite: 1", self.report)

    def test_switch_shares(self):
        rows = [r for r in self.table if r["parameter"] == "cc4" and r["window"] == "0.01"]
        self.assertEqual(len(rows), len(EPISODES))
        for r in rows:
            expected = 1 / 3 if int(r["episode"]) == FAILED else 0.5
            self.assertAlmostEqual(float(r["share_changed"]), expected, places=12)

    def test_paired_rows(self):
        text = self.section("cc0, window of 1 percent of the range")
        text = text.split("cc1, window of", 1)[0]
        self.assertIn("the interval contains the theory's value 0: no; it contains a value below 0, the rival's: yes; "
                      "it lies wholly below 0: yes", text)
        self.assertIn("above zero on 0 of 8 episodes, below zero on 8", text)
        text = self.section("cc1, window of 1 percent of the range").split("== ", 1)[0]
        self.assertIn("the interval contains the theory's value 0: yes; it contains a value below 0, the rival's: no; "
                      "it lies wholly below 0: no", text)
        rows = [r for r in self.table if r["parameter"] == "cc0" and r["window"] == "0.1"]
        self.assertAlmostEqual(float(rows[0]["median_size_11"]), 0.1, places=9)
        self.assertAlmostEqual(float(rows[0]["median_size_21"]), 0.05, places=9)

    def test_control(self):
        text = self.section("== The control")
        self.assertIn("1 because the speed floor's argument fell below 0.01 m/s", text)
        self.assertIn("1 in single precision and 1 in double", text)
        self.assertIn("Single minus double on the same window: above zero on 158 of 158 windows", text)
        self.assertIn("windows compared in one precision only: 0", text)
        control = text.split("The control of the paired row", 1)[1]
        self.assertIn("gradients in single precision:", control)
        self.assertIn("above zero on 0 of 8 episodes, below zero on 8", control.split("gradients in double", 1)[0])

    def test_full_digits(self):
        self.assertIn("in full, median -0.05", self.section("cc0, window of 1 percent of the range"))


class CheckTests(unittest.TestCase):
    def test_nonzero_gradient(self):
        def change(made):
            made.sumo_points[5]["nonzero_gradients_cc4"] = 1
        code, _, report, _ = run_with(change)
        self.assertEqual(code, 3)
        self.assertIn("1 points have a finite gradient along cc3 or cc4 that is not zero", report)

    def test_reference(self):
        def change(made):
            made.sumo_points[5]["reference"] = "100.6"
        code, _, report, _ = run_with(change)
        self.assertEqual(code, 3)
        self.assertIn("gl_value and gl_reference differ beyond the tolerance at 1 points", report)

    def test_own_replay(self):
        def change(made):
            made.idm_windows[7]["largest_scaled_difference_of_own_replay"] = "1e-6"
        code, _, report, _ = run_with(change)
        self.assertEqual(code, 3)
        self.assertIn("differ beyond the tolerance in 1 windows", report)

    def test_reference_scaled_by_half_the_frames(self):
        """Near zero a difference of 5e-4 nats lies within 1e-5 times half of 200 frames, and 2e-3 does not."""
        def near(made):
            made.sumo_points[5].update(value="0.0001", reference="0.0006", scalar_replay="0.0001")
        self.assertEqual(run_with(near)[0], 0)

        def far(made):
            made.sumo_points[5].update(value="0.0001", reference="0.0021")
        self.assertEqual(run_with(far)[0], 3)

    def test_a_failure_with_a_gradient_along_cc4(self):
        def change(made):
            made.sumo_points[0].update(gradient_cc0="nan", nonzero_gradients_cc4=1)
        code, _, report, _ = run_with(change)
        self.assertEqual(code, 3)
        self.assertIn("points that are failures with a finite one that is not zero: 1", report)

    def test_a_missing_window(self):
        def change(made):
            del made.windows[1][20]
        code, text, _, _ = run_with(change)
        self.assertEqual(code, 2)
        self.assertIn("windows, where it needs 9", text)

    def test_windows_of_a_point_without_a_finite_value(self):
        def change(made):
            made.sumo_points[3]["value"] = "inf"
        code, text, _, _ = run_with(change)
        self.assertEqual(code, 2)
        self.assertIn("its value is not finite", text)

    def test_repeated_window(self):
        def change(made):
            made.windows[0].insert(1, dict(made.windows[0][0]))
        code, text, _, _ = run_with(change)
        self.assertEqual(code, 2)
        self.assertIn("repeats an earlier one", text)

    def test_ids_read_differ(self):
        def change(made):
            (made.input / "episode_ids_read.txt").write_text("3\n", newline="\n")
        code, _, _, _ = run_with(change)
        self.assertEqual(code, 2)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
