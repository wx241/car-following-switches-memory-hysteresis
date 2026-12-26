"""Tests of analyze_recovery.py on made-up input.

Run it from any folder with
    python -I test_analyze_recovery.py

The tests write the files of recovery_experiment.py and the file of the truth for eight made-up real episodes of two
synthetic episodes each into temporary folders, which they remove. The starts are those of recovery_experiment.py,
from its seed. L-BFGS on the hard model ends at the truth in every parameter but cc3 and cc4, which stay at the start;
L-BFGS on the smoothed model ends a hundredth of each range above the truth; the Nelder-Mead method ends at the truth,
and one of its runs failed. The synthetic episode LEFT_OUT disagrees with the generator and has no run. The program
prints each failure and the counts of tests, and its exit code is 0 if every test passed and 1 otherwise.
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

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import gradlib  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rec = load("analyze_recovery")
driver = load("recovery_experiment")
REALS = tuple(range(3, 11))
SYNTHETIC = tuple(r * 100 + d for r in REALS for d in range(2))
LEFT_OUT = 1100
FAILED = (301, "nelder_mead", "4")
# The library's bounds are single-precision numbers.
LO = np.array([0.5, 0.5, 1.0, -20.0, -1.0, 0.1, 0.0, 0.1, 1.0], dtype=np.float32).astype(float)
HI = np.array([3.0, 3.0, 8.0, -2.0, -0.1, 1.0, 20.0, 1.0, 5.0], dtype=np.float32).astype(float)


def truth_of(sid):
    rng = np.random.default_rng([7, sid])
    return LO + (HI - LO) * rng.random(len(LO))


def end_of(method, start, truth):
    if method == "lbfgs_hard":
        end = truth.copy()
        end[3], end[4] = start[3], start[4]
        return end
    if method == "lbfgs_smoothed":
        return truth + 0.01 * (HI - LO)
    return truth.copy()


def run_rows(sid, real):
    truth = np.array([float(repr(float(v))) for v in truth_of(sid)])
    starts = [(str(s), gradlib.to_box(LO, HI, gradlib.from_box(LO, HI, x)))
              for s, x in enumerate(driver.draw_starts(sid, LO, HI))]
    starts.append(("truth", gradlib.to_box(LO, HI, gradlib.from_box(LO, HI, truth))))
    rows = []
    for method in rec.METHODS:
        for name, start in starts:
            failed = (sid, method, name) == FAILED
            end = start if failed else end_of(method, start, truth)
            row = {"synthetic_id": sid, "real_id": real, "method": method, "start": name, "end_objective": "50.0",
                   "capped": "1" if name == "0" else "0", "line_search": "1" if name == "1" and method != "nelder_mead"
                   else "0", "failed": "1" if failed else "0"}
            row.update({f"start_{n}": repr(float(v)) for n, v in zip(rec.NAMES, start)})
            row.update({f"end_{n}": repr(float(v)) for n, v in zip(rec.NAMES, end)})
            rows.append(row)
    return rows


RUN_HEADER = (["synthetic_id", "real_id", "method", "start", "end_objective", "capped", "line_search", "failed"]
              + [f"start_{n}" for n in rec.NAMES] + [f"end_{n}" for n in rec.NAMES])
SCAN_HEADER = ["synthetic_id", "start", "end_objective", "smallest_objective_along_cc4", "largest_objective_along_cc4"]


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([row[c] for c in header] for row in rows)


class Made:
    def __init__(self, change=None):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="test_recovery_"))
        self.input = self.root / "experiment"
        self.output = self.root / "analysis"
        self.input.mkdir()
        self.truth_file = self.root / "synthetic_truth.csv"
        ids = SYNTHETIC + (LEFT_OUT,)
        real = {sid: sid // 100 for sid in ids}
        self.truth = [dict({"synthetic_id": sid, "real_id": real[sid]},
                           **{n: repr(float(v)) for n, v in zip(rec.NAMES, truth_of(sid))}) for sid in ids]
        self.screening = [{"synthetic_id": sid, "real_id": real[sid], "grid_values_within_1.92_nats": sid % 50,
                           "objective_at_truth": "-300.5", "generator_objective_at_truth":
                           "-300.0" if sid == LEFT_OUT else "-300.5001",
                           "agrees_with_generator": "0" if sid == LEFT_OUT else "1",
                           "enters": "0" if sid == LEFT_OUT else "1"} for sid in ids]
        self.runs = [row for sid in SYNTHETIC for row in run_rows(sid, real[sid])]
        self.scans = [{"synthetic_id": r["synthetic_id"], "start": r["start"], "end_objective": "50.0",
                       "smallest_objective_along_cc4": "48.0", "largest_objective_along_cc4": "53.0"}
                      for r in self.runs if r["method"] == "lbfgs_hard" and r["start"] != "truth"]
        self.box = [{"parameter": n, "lower": repr(float(lo)), "upper": repr(float(hi))}
                    for n, lo, hi in zip(rec.NAMES, LO, HI)]
        if change is not None:
            change(self)
        write_csv(self.truth_file, ["synthetic_id", "real_id"] + list(rec.NAMES), self.truth)
        write_csv(self.input / rec.SCREENING_FILE, ["synthetic_id", "real_id", "grid_values_within_1.92_nats",
                                                    "objective_at_truth", "generator_objective_at_truth",
                                                    "agrees_with_generator", "enters"], self.screening)
        write_csv(self.input / rec.RUNS_FILE, RUN_HEADER, self.runs)
        write_csv(self.input / rec.SCAN_FILE, SCAN_HEADER, self.scans)
        write_csv(self.input / rec.BOX_FILE, ["parameter", "lower", "upper"], self.box)
        (self.input / rec.RECORD_FILE).write_text("The record of a made-up run.", encoding="ascii")

    def analyze(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rec.main([str(self.input), str(self.truth_file), str(self.output)])
        report = self.output / rec.REPORT_FILE
        return code, out.getvalue() + err.getvalue(), report.read_text(encoding="ascii") if report.is_file() else ""

    def remove(self):
        shutil.rmtree(self.root)


def run_with_empty(change):
    """As run_with, for a change that leaves the tables of runs and scans empty, whose header is then written alone."""
    made = Made(lambda m: (change(m), setattr(m, "empty", True)))
    try:
        return made.analyze()
    finally:
        made.remove()


def run_with(change=None):
    made = Made(change)
    try:
        return made.analyze()
    finally:
        made.remove()


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code, cls.text, cls.report = run_with()

    def section(self, method):
        return self.report.split(f"== {rec.METHOD_TEXT[method]}", 1)[1].split("\n== ", 1)[0]

    def test_exit_and_words(self):
        self.assertEqual(self.code, 0, self.text)
        for word in ("holds", "fails", "passes", "verdict"):
            self.assertIsNone(re.search(rf"\b{word}\b", self.report.lower()), word)
        stated = int(re.search(r"This report prints (\d+) intervals", self.report).group(1))
        self.assertEqual(stated, len(re.findall(r"95% interval ", self.report)))

    def test_checks(self):
        self.assertIn("runs in which one moved 0 of 176", self.report)
        self.assertIn("starts that differ 0 of 528", self.report)
        self.assertIn("real episodes on which the two differ 0 of 8", self.report)
        self.assertIn("left out by the check against the generator, within 1e-05 times the larger of the "
                      "generator's size and 1, 1, of which 0 with a value that is not finite", self.report)
        self.assertIn("synthetic episode 1100: the library -300.5, the generator -300.0", self.report)
        self.assertIn("The runs from the truth are an empty control in cc3 and cc4", self.report)
        self.assertIn("The record of a made-up run.", self.report)

    def test_hard_lbfgs(self):
        text = self.section("lbfgs_hard")
        error = text.split("The error from random starts", 1)[1]
        self.assertIn("cc0: median 0,", error)
        moved = text.split("The distance moved from random starts", 1)[1]
        self.assertIn("cc3: median 0,", moved)
        self.assertIn("cc4: median 0,", moved)

    def test_smoothed(self):
        text = self.section("lbfgs_smoothed").split("The error from random starts", 1)[1]
        self.assertIn("cc2: median 0.01,", text)

    def test_failed_run(self):
        text = self.section("nelder_mead")
        self.assertIn("failed 1, of which 1 from random starts", text)
        self.assertIn("with each failed run at an error of 1", text)
        self.assertNotIn("with each failed run", self.section("lbfgs_smoothed"))


class TableTests(unittest.TestCase):
    def test_the_table_holds_the_paired_rows_and_the_control(self):
        made = Made()
        try:
            self.assertEqual(made.analyze()[0], 0)
            with open(made.output / rec.ERRORS_FILE, newline="", encoding="ascii") as f:
                rows = list(csv.DictReader(f))
        finally:
            made.remove()
        kinds = {r["kind"] for r in rows}
        self.assertTrue({"error", "moved", "error_failed_at_1", "paired_error", "paired_moved",
                         "error_cc4_from_seeds"} <= kinds)
        row = next(r for r in rows if r["method"] == "lbfgs_hard" and r["kind"] == "error" and r["arm"] == "random")
        control = next(r for r in rows if r["real_id"] == row["real_id"] and r["kind"] == "error_cc4_from_seeds")
        self.assertEqual(row["cc4"], control["cc4"])
        self.assertEqual(row["synthetic_episodes"], "2")
        self.assertEqual(row["runs"], "20")


class CheckTests(unittest.TestCase):
    def test_nothing_calibrated(self):
        def change(made):
            for row in made.screening:
                row["agrees_with_generator"] = row["enters"] = "0"
            made.runs = made.runs[:0]
            made.scans = made.scans[:0]
        code, _, report = run_with_empty(change)
        self.assertEqual(code, 3)
        self.assertIn("no synthetic episode was calibrated", report)

    def test_cc4_moves(self):
        def change(made):
            row = next(r for r in made.runs if r["method"] == "lbfgs_hard")
            row["end_cc4"] = repr(float(row["end_cc4"]) + 0.01)
        code, _, report = run_with(change)
        self.assertEqual(code, 3)
        self.assertIn("cc3 or cc4 moved in 1 runs", report)

    def test_a_start_differs(self):
        def change(made):
            row = next(r for r in made.runs if r["method"] == "nelder_mead" and r["start"] == "3")
            row["start_cc0"] = repr(float(row["start_cc0"]) + 1e-12)
        code, _, report = run_with(change)
        self.assertEqual(code, 3)
        self.assertIn("1 recorded starts differ", report)

    def test_a_missing_run(self):
        def change(made):
            del made.runs[5]
        code, text, _ = run_with(change)
        self.assertEqual(code, 2)
        self.assertIn("the entering episodes need", text)

    def test_enters_against_the_rule(self):
        def change(made):
            made.screening[0]["enters"] = "0"
        code, text, _ = run_with(change)
        self.assertEqual(code, 2)
        self.assertIn("against the rule of the screening", text)


class DrawTests(unittest.TestCase):
    def test_the_analysis_draws_the_driver_s_starts(self):
        for sid in (301, 1000):
            ours = rec.seed_starts(sid, (LO, HI))
            theirs = [gradlib.to_box(LO, HI, gradlib.from_box(LO, HI, x)) for x in driver.draw_starts(sid, LO, HI)]
            self.assertEqual(np.array(ours).tobytes(), np.array(theirs).tobytes())
        self.assertEqual(rec.START_SEED, driver.START_SEED)
        self.assertEqual(rec.RANDOM_STARTS, driver.RANDOM_STARTS)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
