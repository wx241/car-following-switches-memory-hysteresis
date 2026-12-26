"""Tests of analyze_refine.py and summarize_refine.py on made-up input.

Run it from any folder with
    python -I test_analyze_refine.py

The tests build the files that refine_test writes from made-up curves whose exponents are known, in temporary folders
that they remove. Along each made-up curve the values alternate between two levels, so every row is a jump of the
same size. A curve at k steps per frame has c k jumps, where c depends on the episode. With the memory off each jump
is 0.5 / k, and with the memory on it is 0.5. So the exponents of the number, the median, the 90th percentile, the
largest and the sum are 1, -1, -1, -1 and 0 with the memory off, and 1, 0, 0, 0 and 1 with it on, exactly. The
program prints each failure and the counts of tests, and its exit code is 0 if every test passed and 1 otherwise.
"""
import contextlib
import csv
import io
import importlib.util
import math
import pathlib
import re
import shutil
import struct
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


ar = load("analyze_refine")
summarize_refine = load("summarize_refine")

BASE = 100.0
# The episodes of the made-up run; the last two have too few jumps at one step per frame and are left out.
EPISODES = tuple(range(0, 30, 3))
FEW = {24, 27}


def jumps_at_one_step(episode, memory):
    return 5 if episode in FEW else 20 + episode + (1 if memory == "on" else 0)


def step_text(rate, k):
    """The step h at k steps per frame and a rate, as the program prints it: the single-precision frame interval over
    k, rounded to single precision, as the shortest text of the double."""
    single = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]  # noqa: E731
    return repr(single(single(1.0 / rate) / k))


def curve_rows(episode, k, memory, shift=0.0, rate=10):
    """The rows (index, value) of one made-up curve."""
    count = jumps_at_one_step(episode, memory) * k
    size = 0.5 if memory == "on" else 0.5 / k
    spacing = (ar.GRID_INTERVALS_PER_STEP * k * rate // 10) // (count + 1)
    rows = [(0, BASE + shift)]
    for j in range(count):
        rows.append(((j + 1) * spacing, BASE + shift + (size if j % 2 == 0 else 0.0)))
    return rows


def write_run(folder, design, episodes, changes_name, summary_name, rows_of=curve_rows, summary_shift=0, rate=10):
    """Writes the file of changes and the summary of a made-up run of the design at a rate."""
    changes = [list(ar.KEY_COLUMNS) + ["rate", "h", "index", "value", "objective", "failure"]]
    summary = [list(ar.KEY_COLUMNS) + ["rate", "h"] + list(ar.SUMMARY_COUNT_COLUMNS)]
    for episode in episodes:
        for parameter in design.parameters:
            for arm in design.arms:
                for memory in ar.MEMORIES:
                    for k in ar.STEP_COUNTS:
                        for score in design.scores:
                            rows = rows_of(episode, k, memory, 1.0 if score == "spacing" else 0.0, rate) \
                                if rows_of is curve_rows else rows_of(episode, parameter, arm, memory, k, score)
                            key = [episode, parameter, arm, memory, k, score]
                            scale = [rate, step_text(rate, k)]
                            changes += [key + scale + [i, -1.0, repr(v), 0] for i, v in rows]
                            jumps = len(rows) - 1
                            summary.append(key + scale + [ar.GRID_INTERVALS_PER_STEP * k * rate // 10 + 1,
                                                          jumps + summary_shift, jumps, 0, 0, 0, len(rows)])
    for name, table in ((changes_name, changes), (summary_name, summary)):
        with open(folder / name, "w", newline="", encoding="ascii") as f:
            csv.writer(f, lineterminator="\n").writerows(table)


def make_input(folder, design=ar.REFINEMENT, summary_shift=0, rows_of=curve_rows, rate=10, episodes=EPISODES,
               control_rate=None, episodes_folder=None):
    """Writes a made-up part of a run, of the episodes given, at a rate, and the run's list of every episode beside its
    folder. The controls are at the rate of the run unless control_rate gives another."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "episode_ids_read.txt").write_text("".join(f"{e}\n" for e in episodes), encoding="ascii", newline="\n")
    source = episodes_folder or "X:\\episodes\\one"
    (folder / "episodes_read.txt").write_text("".join(f"{source}\\episode_{e:04d}.bin\n" for e in episodes),
                                              encoding="ascii", newline="\n")
    ids = folder.parent / "ids.txt"
    ids.write_text("".join(f"{e}\n" for e in EPISODES), encoding="ascii", newline="\n")
    write_run(folder, design, episodes, ar.CHANGES_FILE_NAME, ar.SUMMARY_FILE_NAME, rows_of, summary_shift, rate)
    write_run(folder, ar.control_design(design), ar.CONTROL_EPISODES, ar.CONTROL_CHANGES_FILE_NAME,
              ar.CONTROL_SUMMARY_FILE_NAME, rate=rate if control_rate is None else control_rate)
    return ids


def run_analysis(folder, out, ids, design="refinement"):
    """Runs the analysis on one folder, or on several parts given as a list, and returns its exit code and output."""
    folders = [str(f) for f in folder] if isinstance(folder, list) else [str(folder)]
    ar.RUN_RATE = None
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = ar.main(folders + [str(out), "--episode-ids", str(ids), "--design", design])
    return code, stdout.getvalue() + stderr.getvalue()


class Folder(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root)


class IntervalTests(unittest.TestCase):
    def test_ranks_for_52_and_1340_values(self):
        low, high, coverage = ar.median_interval_ranks(52)
        self.assertEqual((low, high), (19, 34))
        self.assertAlmostEqual(float(coverage), 0.964, places=3)
        low, high, coverage = ar.median_interval_ranks(1340)
        self.assertTrue(630 <= low <= 640 and high == 1341 - low and coverage >= ar.MEDIAN_INTERVAL_COVERAGE)
        self.assertIsNone(ar.median_interval_ranks(5))
        self.assertIsNotNone(ar.median_interval_ranks(6))

    def test_episodes_left_out_move_the_median_down_and_up(self):
        result = ar.summarize([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 9)
        self.assertEqual(result["median"], 4.0)
        self.assertEqual(result["below"][0], 3.0)
        self.assertEqual(result["above"][0], 5.0)
        self.assertEqual(result["left_out"], 2)
        self.assertLessEqual(result["below"][1][3], result["interval"][3])
        self.assertGreaterEqual(result["above"][1][4], result["interval"][4])

    def test_facts_of_a_contradiction(self):
        interval = (1, 9, 0.95, -1.1, -0.9)
        both = ar.facts_text(interval, ar.Pattern(-1.0, 0.0, "x", "y"))
        self.assertIn("theory's value: yes", both)
        self.assertIn("rival's value: no", both)
        rival_only = ar.facts_text(interval, ar.Pattern(None, -1.0, "x", "y"))
        self.assertNotIn("theory", rival_only)
        self.assertIn("rival's value: yes", rival_only)
        self.assertIn("not compared", ar.facts_text(None, ar.Pattern(1.0, None, None, "y")))

    def test_episodes_left_out_can_bring_the_rival_into_the_bound(self):
        report = ar.Report()
        report.summary(ar.summarize([-1.0] * 6, 10), ar.Pattern(-1.0, 0.0, "x", "y"))
        text = "\n".join(report.lines)
        self.assertIn("the interval contains the rival's value: no", text)
        self.assertIn("the bound contains the theory's value: yes; the bound contains the rival's value: yes", text)

    def test_counts_have_every_episode_as_denominator(self):
        text = ar.paired_counts([0.5, -0.1, 0.0], 5)
        self.assertIn("above zero on 1 of 5", text)
        self.assertIn("below zero on 1", text)
        self.assertIn("exactly zero on 1", text)
        self.assertIn("2 episodes left out", text)


class CurveTests(unittest.TestCase):
    def test_the_smallest_change_in_units_of_the_last_place(self):
        one = 1.0
        next_up = struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", one))[0] + 1))[0]
        points = [(0, one, False), (5, next_up, False), (9, next_up + 3 * (next_up - one), False)]
        changes, _, _, _, smallest = ar.walk_points(points)
        self.assertEqual(len(changes), 2)
        self.assertEqual(smallest, 1.0)

    def test_no_change_across_a_failure(self):
        points = [(0, 1.0, False), (3, ar.LARGEST_SINGLE, True), (5, 2.0, False), (7, 2.0, False)]
        changes, to_or_from, runs, repeated, _ = ar.walk_points(points)
        self.assertEqual((changes, to_or_from, runs, repeated), ([], 2, 1, 1))

    def test_the_share_of_filled_intervals(self):
        ar.set_rate(10)
        result = ar.analyze_curve([(0, 1.0, False), (10, 2.0, False)], 2)
        self.assertEqual(result["share_filled"], 1 / (ar.GRID_INTERVALS_PER_STEP * 2))
        self.assertEqual(result["subgrid_count"], 1)

    def test_the_grid_and_the_common_points_at_30_frames_per_second(self):
        ar.set_rate(30)
        self.assertEqual((ar.grid_intervals(1), ar.grid_intervals(16), ar.common_stride(4)), (24000, 384000, 12))
        # The common points at k 1 are every third index. The values 1, 2 and 1 at indices 0, 1 and 2 return to 1
        # before index 3, so the common points see 1 at 0 and 3 and 3 at 6: three changes, one on the common points.
        result = ar.analyze_curve([(0, 1.0, False), (1, 2.0, False), (2, 1.0, False), (5, 3.0, False)], 1)
        self.assertEqual((result["C"], result["subgrid_count"]), (3, 1))
        self.assertEqual(result["share_filled"], 3 / 24000)
        self.assertEqual(ar.expected_step(1), struct.unpack("<f", struct.pack("<f", 1 / 30))[0])
        ar.set_rate(10)
        with self.assertRaises(ar.InputError):
            ar.set_rate(25)


class RefinementTests(Folder):
    def test_known_exponents_and_the_report(self):
        ids = make_input(self.root / "test")
        code, output = run_analysis(self.root / "test", self.root / "analysis", ids)
        self.assertEqual(code, 0, output)
        with open(self.root / "analysis" / ar.EXPONENTS_FILE_NAME, newline="") as f:
            rows = list(csv.DictReader(f))
        known = {("off", "C"): 1, ("off", "M"): -1, ("off", "Q"): -1, ("off", "X"): -1, ("off", "T"): 0,
                 ("on", "C"): 1, ("on", "M"): 0, ("on", "Q"): 0, ("on", "X"): 0, ("on", "T"): 1}
        entered = [r for r in rows if r["enters"] == "yes"]
        self.assertEqual(len(entered), (len(EPISODES) - len(FEW)) * 2 * 2 * 2 * 5)
        for row in entered:
            self.assertAlmostEqual(float(row["exponent_fit"]), known[(row["memory"], row["statistic"])], places=9)
        report = (self.root / "analysis" / ar.REPORT_FILE_NAME).read_text(encoding="utf-8")
        for word in ar.FORBIDDEN_WORDS:
            self.assertIsNone(re.search(rf"\b{word}\b", report + output, re.IGNORECASE), word)
        count = int(re.search(r"This report prints (\d+) intervals", report).group(1))
        self.assertEqual(count, report.count("% interval "))
        self.assertGreater(count, 0)
        block = report.split("-- cc4, main computation, memory off, score speed: exponent of the median change (M)")[1]
        block = block.split("\n\n")[0]
        self.assertIn("the interval named in advance", block)
        self.assertIn("the interval contains the theory's value: yes", block)
        self.assertIn("the interval contains the rival's value: no", block)
        self.assertIn("2 episodes left out placed below all others", block)
        self.assertIn("the value known from the construction -1", block)
        self.assertIn("episode 24 is left out: fewer than 20 nonzero changes at k 1 (memory on 5, memory off 5)",
                      report)

    def test_a_summary_that_disagrees_gives_status_3(self):
        ids = make_input(self.root / "test", summary_shift=1)
        code, output = run_analysis(self.root / "test", self.root / "analysis", ids)
        self.assertEqual(code, 3, output)

    def test_arms_that_differ_at_one_step_give_status_3(self):
        def rows_of(episode, parameter, arm, memory, k, score):
            return curve_rows(episode, k, memory, 0.25 if (arm == "held" and k == 1 and episode == 0) else 0.0)
        ids = make_input(self.root / "test", rows_of=rows_of)
        code, _ = run_analysis(self.root / "test", self.root / "analysis", ids)
        self.assertEqual(code, 3)
        report = (self.root / "analysis" / ar.REPORT_FILE_NAME).read_text(encoding="utf-8")
        self.assertIn("differ at k 1 on 4 of", report)

    def test_a_missing_curve_and_an_existing_output_give_status_2(self):
        ids = make_input(self.root / "test")
        path = self.root / "test" / ar.CHANGES_FILE_NAME
        lines = path.read_text(encoding="ascii").splitlines(keepends=True)
        path.write_text("".join(line for line in lines if not line.startswith("0,cc3,held,on,16,")), encoding="ascii",
                        newline="")
        code, _ = run_analysis(self.root / "test", self.root / "analysis", ids)
        self.assertEqual(code, 2)
        ids = make_input(self.root / "again")
        (self.root / "out").mkdir()
        (self.root / "out" / ar.REPORT_FILE_NAME).write_text("x", encoding="ascii")
        code, _ = run_analysis(self.root / "again", self.root / "out", ids)
        self.assertEqual(code, 2)

    def test_the_interface_that_the_transversality_analysis_reads(self):
        ids = make_input(self.root / "test")
        ar.RUN_RATE = None
        ar.set_expected_episodes(ar.episode_list.check_ids_read(ids, self.root / "test"))
        curves = ar.read_changes(self.root / "test" / ar.CHANGES_FILE_NAME)
        summary = ar.read_summary(self.root / "test" / ar.SUMMARY_FILE_NAME)
        analysis = ar.analyze(curves, summary)
        self.assertEqual(analysis["disagreements"], [])
        self.assertEqual(analysis["arm_differences"], [])
        self.assertEqual(len(analysis["entry"][("cc4", "main")]["entering"]), len(EPISODES) - len(FEW))
        points = curves[(0, "cc4", "main", "off", 16)]
        self.assertEqual(list(zip(points, points[1:]))[0][1], points[1])

    def test_the_readings(self):
        ids = make_input(self.root / "test")
        code, output = run_analysis(self.root / "test", self.root / "analysis", ids)
        self.assertEqual(code, 0, output)
        out = self.root / "readings.txt"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(summarize_refine.main([str(self.root), str(out)]), 0)
        text = out.read_text(encoding="ascii")
        for word in ar.FORBIDDEN_WORDS:
            self.assertIsNone(re.search(rf"\b{word}\b", text, re.IGNORECASE), word)
        self.assertIn("cc4 main memory off M: 8 of 10 enter; fitted -1.0000", text)
        self.assertIn("the largest change with the memory on is the larger on 8 of 10 episodes", text)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(summarize_refine.main([str(self.root), str(out)]), 2)


class RateAndPartTests(Folder):
    def exponents(self, out):
        with open(out / ar.EXPONENTS_FILE_NAME, newline="") as f:
            return list(csv.DictReader(f))

    def test_a_run_at_30_frames_per_second(self):
        ids = make_input(self.root / "test", rate=30)
        code, output = run_analysis(self.root / "test", self.root / "analysis", ids)
        self.assertEqual(code, 0, output)
        report = (self.root / "analysis" / ar.REPORT_FILE_NAME).read_text(encoding="utf-8")
        self.assertIn("at 30 frames per second, in 1 part(s)", report)
        self.assertIn("the main and the held computation are not compared", report)
        self.assertEqual(len([r for r in self.exponents(self.root / "analysis") if r["enters"] == "yes"]),
                         (len(EPISODES) - len(FEW)) * 2 * 2 * 2 * 5)

    def test_arms_that_differ_at_one_step_are_not_compared_at_30_frames_per_second(self):
        def rows_of(episode, parameter, arm, memory, k, score):
            return curve_rows(episode, k, memory, 0.25 if (arm == "held" and k == 1 and episode == 0) else 0.0, 30)
        ids = make_input(self.root / "test", rows_of=rows_of, rate=30)
        code, output = run_analysis(self.root / "test", self.root / "analysis", ids)
        self.assertEqual(code, 0, output)

    def test_parts_give_the_run_of_one_folder(self):
        ids = make_input(self.root / "whole" / "test")
        code, output = run_analysis(self.root / "whole" / "test", self.root / "whole" / "analysis", ids)
        self.assertEqual(code, 0, output)
        first, second = EPISODES[:4], EPISODES[4:]
        ids = make_input(self.root / "parts" / "a", episodes=first)
        make_input(self.root / "parts" / "b", episodes=second)
        code, output = run_analysis([self.root / "parts" / "a", self.root / "parts" / "b"],
                                    self.root / "parts" / "analysis", ids)
        self.assertEqual(code, 0, output)
        self.assertEqual(self.exponents(self.root / "whole" / "analysis"),
                         self.exponents(self.root / "parts" / "analysis"))
        report = (self.root / "parts" / "analysis" / ar.REPORT_FILE_NAME).read_text(encoding="utf-8")
        self.assertIn("in 2 part(s)", report)
        whole, parts = self.root / "whole.txt", self.root / "parts.txt"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(summarize_refine.main([str(self.root / "whole"), str(whole)]), 0)
            changes = [arg for part in ("a", "b")
                       for arg in ("--changes", str(self.root / "parts" / part / ar.CHANGES_FILE_NAME))]
            self.assertEqual(summarize_refine.main([str(self.root / "parts"), str(parts)] + changes), 0)
        self.assertEqual(whole.read_text(encoding="ascii").splitlines()[1:],
                         parts.read_text(encoding="ascii").splitlines()[1:])
        lacking = self.root / "lacking.txt"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(summarize_refine.main([str(self.root / "parts"), str(lacking)] + changes[:2]), 2)
        with open(self.root / "parts" / "analysis" / ar.EXPONENTS_FILE_NAME, newline="") as f:
            self.assertEqual({row["rate"] for row in csv.DictReader(f)}, {"10"})

    def test_parts_that_do_not_divide_the_list_are_refused(self):
        ids = make_input(self.root / "a", episodes=EPISODES[:5])
        make_input(self.root / "b", episodes=EPISODES[4:])
        code, output = run_analysis([self.root / "a", self.root / "b"], self.root / "out", ids)
        self.assertEqual(code, 2)
        self.assertIn("1 identifiers are in two parts", output)
        ids = make_input(self.root / "c", episodes=EPISODES[:4])
        make_input(self.root / "d", episodes=EPISODES[5:])
        code, output = run_analysis([self.root / "c", self.root / "d"], self.root / "out", ids)
        self.assertEqual(code, 2)
        self.assertIn("1 listed identifiers are in no part", output)
        code, output = run_analysis([self.root / "c", self.root / "c"], self.root / "out", ids)
        self.assertEqual(code, 2)
        self.assertIn("a part is given twice", output)
        ids = make_input(self.root / "e", episodes=EPISODES[:4])
        make_input(self.root / "f", episodes=EPISODES[4:] + (99,))
        code, output = run_analysis([self.root / "e", self.root / "f"], self.root / "out", ids)
        self.assertEqual(code, 2)
        self.assertIn("1 identifiers of a part are not listed", output)
        make_input(self.root / "g", episodes=EPISODES[4:], episodes_folder="X:\\episodes\\other")
        code, output = run_analysis([self.root / "e", self.root / "g"], self.root / "out", ids)
        self.assertEqual(code, 2)
        self.assertIn("lie in 2 folders", output)

    def test_parts_with_other_controls_or_rates_are_refused(self):
        ids = make_input(self.root / "a", episodes=EPISODES[:4])
        make_input(self.root / "b", episodes=EPISODES[4:], control_rate=30)
        code, output = run_analysis([self.root / "a", self.root / "b"], self.root / "out", ids)
        self.assertEqual(code, 2)
        self.assertIn("differs between the parts", output)
        make_input(self.root / "c", episodes=EPISODES[4:], rate=30, control_rate=10)
        code, output = run_analysis([self.root / "a", self.root / "c"], self.root / "out", ids)
        self.assertEqual(code, 2)
        self.assertIn("the parts hold the rates [10, 30]", output)

    def test_a_wrong_step_and_the_step_counts_3_to_48_are_refused(self):
        ids = make_input(self.root / "test")
        path = self.root / "test" / ar.SUMMARY_FILE_NAME
        text = path.read_text(encoding="ascii")
        path.write_text(text.replace(step_text(10, 2), step_text(30, 2), 1), encoding="ascii", newline="")
        code, output = run_analysis(self.root / "test", self.root / "analysis", ids)
        self.assertEqual(code, 2)
        self.assertIn("is not the program's step", output)
        ids = make_input(self.root / "three")
        for name in (ar.CHANGES_FILE_NAME, ar.SUMMARY_FILE_NAME):
            path = self.root / "three" / name
            lines = path.read_text(encoding="ascii").splitlines(keepends=True)
            path.write_text(lines[0] + "".join(line.replace(",1,speed,", ",3,speed,", 1) for line in lines[1:]),
                            encoding="ascii", newline="")
        code, output = run_analysis(self.root / "three", self.root / "out3", ids)
        self.assertEqual(code, 2)
        self.assertIn("first step count is one step per frame", output)


class SecondScoreTests(Folder):
    def test_both_scores_and_their_paired_rows(self):
        ids = make_input(self.root / "test", ar.SECOND_SCORE)
        code, output = run_analysis(self.root / "test", self.root / "analysis", ids, "second-score")
        self.assertEqual(code, 0, output)
        report = (self.root / "analysis" / ar.REPORT_FILE_NAME).read_text(encoding="utf-8")
        self.assertIn("8 of 10 episodes enter under both scores and are compared.", report)
        self.assertIn("score spacing minus score speed", report)
        self.assertIn("memory off k 16: the numbers differ on 0 of 10 curves", report)
        with open(self.root / "analysis" / ar.EXPONENTS_FILE_NAME, newline="") as f:
            scores = {row["score"] for row in csv.DictReader(f)}
        self.assertEqual(scores, {"speed", "spacing"})

    def test_a_refinement_input_is_refused_as_second_score(self):
        ids = make_input(self.root / "test")
        code, _ = run_analysis(self.root / "test", self.root / "analysis", ids, "second-score")
        self.assertEqual(code, 2)


def main():
    """Runs every test and prints each failure and the counts. It prints no time, which the runner of unittest
    would."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TestResult()
    suite.run(result)
    for test, trace in result.failures + result.errors:
        print(f"FAIL {test.id()}\n{trace}")
    failed = len(result.failures) + len(result.errors)
    print(f"{result.testsRun} tests, {failed} failed, {len(result.skipped)} skipped.")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
