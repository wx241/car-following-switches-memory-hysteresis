"""Tests of analyze_mechanism.py on made-up input.

Run it from any folder with
    python -I test_analyze_mechanism.py

The tests build the two files that the program mechanism_test writes, for six made-up episodes, in temporary folders
that they remove. At every step count k each episode has re-timings of size 0.25 / k, so the exponent of their median
jump is -1, and visits of the reset set of size 0.5, so its exponent is 0. Each visit of the restoring set, at 16 steps
per frame, has a restored jump of a quarter of the original, so the ratio is 0.25. Episode FEW_RETIMINGS has only 5
re-timings at 2 steps per frame, episode ALL_FAILED has a failure for every restored replay, and episode FEW_RESETS has
only 4 visits of the reset set at 16 steps per frame. The program prints each failure and the counts of tests, and its
exit code is 0 if every test passed and 1 otherwise.
"""
import contextlib
import csv
import importlib.util
import io
import math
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


mech = load("analyze_mechanism")
EPISODES = (3, 7, 11, 12, 20, 41)
FEW_RETIMINGS = 11
ALL_FAILED = 12
FEW_RESETS = 20
STEPS = mech.STEP_COUNTS
BASE = 10.0


def empty_row():
    return {name: "" for name in mech.JUMPS_COLUMNS}


def jump(e, k, index, size, cls):
    row = empty_row()
    row.update(episode=str(e), k=str(k), index=str(index), value_lo="1.0", value_hi="1.5",
               objective_lo=repr(BASE), objective_hi=repr(BASE + size), **{"class": cls}, first_step="5")
    return row


def visit(e, k, index, size, reset, remaining, floor="0"):
    row = jump(e, k, index, size, "visit")
    after = -0.75 if reset else 0.375
    row.update(visit_side="hi", visit_steps="1", held_before="0.25", stored_output=repr(after), held_after=repr(after),
               held_change=repr(abs(after - 0.25)), reset="1" if reset else "0", sign="opposite" if reset else "same",
               remaining_steps=str(remaining), floor_binds=floor)
    return row


def curve(e, k):
    """The rows of one made-up curve, in increasing order of index."""
    rows = []
    index = 1
    retimings = 5 if (e == FEW_RETIMINGS and k == 2) else 12
    resets = 4 if (e == FEW_RESETS and k == 16) else 12
    for _ in range(retimings):
        # The episodes of the test of the facts have exponents spread around -1, from -1.07 to -0.93.
        tilt = k ** ((e - 53.5) / 50) if e >= 50 else 1
        row = jump(e, k, index, 0.25 / k * tilt, "retiming")
        row.update(retiming_kind="entry", moved_steps="1", departing_regime="closing")
        rows.append(row)
        index += 1
    for _ in range(resets):
        row = visit(e, k, index, 0.5, True, 20 * k)
        if k == 16:
            row["restored_objective"] = (mech.PROGRAM_FAILURE_TEXT if e == ALL_FAILED else repr(BASE + 0.125))
        rows.append(row)
        index += 1
    rows.append(visit(e, k, index, 0.0625, False, 3 * k))
    rows.append(visit(e, k, index + 1, 0.5, True, 20 * k, floor="1"))
    other = jump(e, k, index + 2, 0.03125, "other")
    other["detail"] = "shape"
    rows.append(other)
    return rows


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([row[name] for name in header] for row in rows)


def summary_row(e, k, rows):
    count = {c: sum(1 for r in rows if r["class"] == c) for c in mech.CLASSES}
    return {"episode": str(e), "k": str(k), "jumps": str(len(rows)), "failure_changes": "0",
            "visits": str(count["visit"]), "retimings": str(count["retiming"]), "others": str(count["other"])}


class Made:
    """A temporary folder with the program's files and the list of the run."""

    def __init__(self, change=None, episodes=EPISODES):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="test_mechanism_"))
        self.input = self.root / "test"
        self.output = self.root / "analysis"
        self.input.mkdir()
        self.ids = self.root / "ids.txt"
        text = "".join(f"{e}\n" for e in episodes)
        self.ids.write_text(text, newline="\n")
        (self.input / "episode_ids_read.txt").write_text(text, newline="\n")
        self.curves = {(e, k): curve(e, k) for e in episodes for k in STEPS}
        self.summary = [summary_row(e, k, self.curves[(e, k)]) for e in episodes for k in STEPS]
        if change is not None:
            change(self)
        rows = [row for e in episodes for k in STEPS for row in self.curves[(e, k)]]
        write_csv(self.input / mech.JUMPS_FILE_NAME, mech.JUMPS_COLUMNS, rows)
        write_csv(self.input / mech.SUMMARY_FILE_NAME, mech.SUMMARY_COLUMNS, self.summary)

    def analyze(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = mech.main([str(self.input), str(self.output), "--episode-ids", str(self.ids)])
        return code, out.getvalue() + err.getvalue()

    def report(self):
        return (self.output / mech.REPORT_FILE_NAME).read_text(encoding="utf-8")

    def table(self, name):
        with open(self.output / name, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def remove(self):
        shutil.rmtree(self.root)


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.made = Made()
        cls.code, cls.text = cls.made.analyze()

    @classmethod
    def tearDownClass(cls):
        cls.made.remove()

    def rows(self, quantity):
        return {int(r["episode"]): r for r in self.made.table(mech.EPISODES_FILE_NAME) if r["quantity"] == quantity}

    def test_exit_and_outputs(self):
        self.assertEqual(self.code, 0, self.text)
        for name in (mech.REPORT_FILE_NAME, mech.EPISODES_FILE_NAME, mech.CURVES_FILE_NAME, mech.HELD_CHANGE_FILE_NAME):
            self.assertTrue((self.made.output / name).is_file(), name)

    def test_no_forbidden_word(self):
        report = self.made.report().lower()
        for word in ("holds", "fails", "passes", "verdict"):
            self.assertIsNone(re.search(rf"\b{word}\b", report), word)

    def test_interval_count(self):
        report = self.made.report()
        stated = int(re.search(r"This report prints (\d+) intervals", report).group(1))
        self.assertEqual(stated, len(re.findall(r"95% interval ", report)))
        self.assertGreater(stated, 0)

    def test_retiming_exponents(self):
        for quantity in (mech.Q_RETIMING, mech.Q_RETIMING_ALL):
            rows = self.rows(quantity)
            for e in EPISODES:
                if e == FEW_RETIMINGS:
                    self.assertEqual(rows[e]["enters"], "0")
                    self.assertIn("k 2 (5)", rows[e]["reason"])
                else:
                    self.assertEqual(rows[e]["enters"], "1")
                    self.assertAlmostEqual(float(rows[e]["value"]), -1.0, places=12)
        self.assertEqual(self.rows(mech.Q_RETIMING)[3]["count_k1"], "12")

    def test_reset_exponent(self):
        rows = self.rows(mech.Q_RESET)
        for e in EPISODES:
            if e == FEW_RESETS:
                self.assertEqual(rows[e]["enters"], "0")
                self.assertIn("k 16 (4)", rows[e]["reason"])
            else:
                self.assertAlmostEqual(float(rows[e]["value"]), 0.0, places=12)

    def test_the_signed_ratio(self):
        signed = self.rows(mech.Q_RATIO_SIGNED)
        self.assertEqual(float(signed[3]["value"]), 0.25)
        self.assertEqual(signed[ALL_FAILED]["enters"], "0")
        self.assertEqual(mech.NAMED_QUANTITIES, (mech.Q_RETIMING, mech.Q_RATIO_SIGNED))

    def test_ratios(self):
        without = self.rows(mech.Q_RATIO)
        with_one = self.rows(mech.Q_RATIO_FAILED_AT_ONE)
        for e in EPISODES:
            if e == FEW_RESETS:
                self.assertEqual(without[e]["enters"], "0")
                self.assertEqual(with_one[e]["enters"], "0")
            elif e == ALL_FAILED:
                self.assertEqual(without[e]["enters"], "0")
                self.assertIn("every one of the 12", without[e]["reason"])
                self.assertEqual(float(with_one[e]["value"]), 1.0)
                self.assertEqual(with_one[e]["failed_restores"], "12")
            else:
                self.assertEqual(float(without[e]["value"]), 0.25)
                self.assertEqual(float(with_one[e]["value"]), 0.25)
                self.assertEqual(float(without[e]["median_k16"]), 0.5)

    def test_curves_table(self):
        rows = {(int(r["episode"]), int(r["k"])): r for r in self.made.table(mech.CURVES_FILE_NAME)}
        self.assertEqual(len(rows), len(EPISODES) * len(STEPS))
        row = rows[(3, 16)]
        self.assertEqual(row["count_visit_reset"], "13")
        self.assertEqual(row["count_visit_no_reset"], "1")
        self.assertEqual(row["count_retiming"], "12")
        self.assertEqual(row["count_other"], "1")
        self.assertEqual(row["largest_class"], "visit_reset")
        self.assertEqual(float(row["sum_retiming"]), 12 * 0.25 / 16)
        self.assertEqual(row["reset_set"], "12")
        self.assertEqual(row["restoring"], "12")
        self.assertEqual(rows[(FEW_RESETS, 16)]["restoring"], "4")

    def test_report_sections(self):
        report = self.made.report()
        self.assertIn("the interval named in advance", report)
        self.assertIn("the rival's value 0, if the jumps do not shrink", report)
        self.assertIn("the reset changes nothing, so the jump shrinks as a re-timing's does", report)
        self.assertNotIn("if None", report)
        self.assertIn("visit with a reset: 78 of 162", report)
        self.assertIn("largest change without a reset 0.125, smallest with one 1", report)
        self.assertIn(f"episode {FEW_RETIMINGS}: fewer than 10 jumps at k 2 (5)", report)
        self.assertIn("left out of the reset set by the floor: 6 of 78", report)
        self.assertIn("restoring set of every episode: 64 jumps, of which 12 restored replays are failures", report)
        self.assertIn("In the 4 episodes that enter the first median: 48 replays, of which 0 are failures", report)
        self.assertIn("visits with remaining time that have no reset, a description that the definition of a reset "
                      "partly builds in: 6, median jump 0.0625 nats", report)
        self.assertIn("at k 2, the median of each episode's median jump: 0.125 nats over the 5 episodes that enter; "
                      "with the 1 left out placed below all others 0.125, placed above all others 0.125", report)
        self.assertNotIn("below 0.5:", report)

    def test_held_change_table(self):
        rows = [r for r in self.made.table(mech.HELD_CHANGE_FILE_NAME) if r["k"] == "1"]
        self.assertEqual(len(rows), 101)
        self.assertEqual(rows[0]["visits"], "84")
        self.assertEqual(rows[0]["resets"], "78")
        self.assertEqual(float(rows[0]["held_change"]), 0.125)
        self.assertEqual(float(rows[7]["held_change"]), 0.125)
        self.assertEqual(float(rows[8]["held_change"]), 1.0)
        self.assertEqual(float(rows[100]["held_change"]), 1.0)


class FactsTests(unittest.TestCase):
    """Eight episodes that all enter, so that every named row has an interval and prints its facts."""

    @classmethod
    def setUpClass(cls):
        made = Made(episodes=tuple(range(50, 58)))
        try:
            cls.code, _ = made.analyze()
            cls.report = made.report()
        finally:
            made.remove()

    def section(self, heading):
        return self.report.split(heading, 1)[1].split("\n== ", 1)[0]

    def test_facts_of_the_named_rows(self):
        self.assertEqual(self.code, 0)
        retiming = self.section("== The median jump of re-timings, fitted over k 2, 4, 8, 16")
        self.assertIn("95% interval -1.0700 to -0.9300", retiming)
        self.assertIn("the interval contains the theory's value: yes; the interval contains the rival's value: no",
                      retiming)
        self.assertNotIn("the bound contains", retiming)
        reset = self.section("== The median jump of the reset set")
        self.assertIn("the interval contains the theory's value: yes; the interval contains the rival's value: no",
                      reset)
        ratio = self.section("== The ratio of the restored jump")
        self.assertIn("95% interval +0.2500 to +0.2500", ratio)
        self.assertIn("the interval contains the theory's value: no; the interval contains the rival's value: no",
                      ratio)


class CheckTests(unittest.TestCase):
    def run_with(self, change):
        made = Made(change)
        try:
            code, text = made.analyze()
            report = made.report() if (made.output / mech.REPORT_FILE_NAME).is_file() else ""
        finally:
            made.remove()
        return code, text, report

    def test_summary_disagreement(self):
        def change(made):
            made.summary[0]["retimings"] = "13"
        code, _, report = self.run_with(change)
        self.assertEqual(code, 3)
        self.assertIn("the summary file gives 13 retimings, and the file of jumps has 12", report)

    def test_reset_cut(self):
        def change(made):
            row = made.curves[(3, 4)][-3]
            row.update(held_before="0.25", held_after="2.25", stored_output="2.25", held_change="2.0")
        code, _, report = self.run_with(change)
        self.assertEqual(code, 3)
        self.assertIn("k 4: a visit without a reset has a change of the held value of 2.0", report)

    def test_rows_not_consecutive(self):
        def change(made):
            made.curves[(3, 1)], made.curves[(3, 2)] = made.curves[(3, 1)][:3], made.curves[(3, 2)] + \
                made.curves[(3, 1)][3:]
        code, text, _ = self.run_with(change)
        self.assertEqual(code, 2)
        self.assertIn("are not consecutive", text)

    def test_restored_outside_set(self):
        def change(made):
            made.curves[(3, 8)][13]["restored_objective"] = "10.0"
        code, text, _ = self.run_with(change)
        self.assertEqual(code, 2)
        self.assertIn("outside the restoring set", text)

    def test_missing_summary_row(self):
        def change(made):
            del made.summary[-1]
        code, text, _ = self.run_with(change)
        self.assertEqual(code, 2)
        self.assertIn("lacks 1 of the 30 curves", text)

    def test_ids_read_differ(self):
        def change(made):
            (made.input / "episode_ids_read.txt").write_text("3\n7\n", newline="\n")
        code, _, _ = self.run_with(change)
        self.assertEqual(code, 2)

    def test_refuses_to_overwrite(self):
        made = Made()
        try:
            self.assertEqual(made.analyze()[0], 0)
            code, text = made.analyze()
            self.assertEqual(code, 2)
            self.assertIn("refusing to overwrite", text)
        finally:
            made.remove()


class PieceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mech.load_refine_script()

    def test_fit_agrees_with_refinement_fit(self):
        values = [3.0, 2.5, 1.1, 0.7, 0.2]
        mine = mech.fit_power_law(mech.STEP_COUNTS, values)
        theirs = mech.ar.fit_power_law(values)
        for name in ("slope", "ends", "largest_residual", "flagged"):
            self.assertEqual(mine[name], theirs[name], name)
        self.assertEqual(mine["ratios"], theirs["ratios"])

    def test_fit_over_four(self):
        fit = mech.fit_power_law(mech.RETIMING_STEP_COUNTS, [1 / k for k in mech.RETIMING_STEP_COUNTS])
        self.assertAlmostEqual(fit["slope"], -1.0, places=12)
        self.assertAlmostEqual(fit["ends"], -1.0, places=12)

    def test_failure_text(self):
        self.assertTrue(mech.is_failure(mech.to_single(float(mech.PROGRAM_FAILURE_TEXT))))
        self.assertTrue(mech.is_failure(math.inf))
        self.assertFalse(mech.is_failure(1.0e30))

    def test_bands(self):
        def band(steps, k):
            return mech.remaining_band({"k": k, "visit": {"remaining_steps": steps}})
        self.assertEqual(band(0, 4), -1)
        self.assertEqual(band(1, 16), 0)
        self.assertEqual(band(40, 4), 3)
        self.assertEqual(band(400, 1), 5)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
