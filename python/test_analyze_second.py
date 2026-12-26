"""Tests of analyze_second.py on made-up input.

Run it from any folder with
    python -I test_analyze_second.py

The tests build the files that the transversality test program writes, for three made-up episodes, in temporary
folders that they remove. The made-up values have known exponents. Part one's curves alternate between two levels, as
in the tests of analyze_refine.py, so the exponents of the number, the median and the sum of the jumps are 1, -1 and 0
with the memory off and 1, 0 and 1 with it on. In part two, every value of a set along cc4 crosses once at every step
count and every value of a set along cc3 crosses k times, so the exponents of the number of crossings are 0 and 1;
the jumps' exponents given for the refinement run are 1 along cc4 and 2 along cc3, so the relation is 1 everywhere. In
part three, the sign-change share is constant with the memory off and falls as 1 / k with it on, the settled amplitude
falls as 1 / k with the memory off and is constant with it on, and the regime-change share falls as 1 / k, except for
the model with one threshold, where it is constant. The program prints each failure and the counts of tests, and its
exit code is 0 if every test passed and 1 otherwise.
"""
import contextlib
import csv
import hashlib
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


second = load("analyze_second")
refine_tests = load("test_analyze_refine")
recorder = load("run_refine_analysis")
EPISODES = (3, 7, 11, 12, 20, 41)
# The episode with too few crossings along cc3 with the memory on, so that it is left out of that set.
FEW_CROSSINGS = 11
STEPS = second.STEP_COUNTS
VALUES = range(second.VALUE_COUNT)
FLIP = 500


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="ascii") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chaudhari_points(episode, memory, k):
    """The rows (index, objective) of a made-up curve of part one."""
    return refine_tests.curve_rows(episode, k, memory)


def objective_at(points, index):
    found = points[0][1]
    for i, value in points:
        if i <= index:
            found = value
    return found


def replay_counts(s, e, k):
    """The counts of one replay of a set, the same at every value."""
    model, memory, parameter = s
    crossings = k if parameter == "cc3" else 1
    if s == second.SUMO_ON_CC3 and e == FEW_CROSSINGS:
        crossings = 0
    if model == "idm_step":
        crossings = 1
    substeps = 100 * k
    regime = 20 * k if model == "idm_step" else 2
    return {"substeps": substeps, "sided_steps": substeps, "no_flip_steps": 0, "crossings": crossings,
            "transversal": crossings, "pushed_back": 0, "returning": 0, "unclassified": 0, "crossings_gap_part": 0,
            "near_misses": 0, "rate_count": crossings, "regime_changes": regime, "floor_binds": 0,
            "floor_binds_zero_speed": 0, "clamp_binds": 0, "unreadable_steps": 0}


def rate_of(s, k):
    return 0.25 if s[2] == "cc4" else 0.25 / k


class Run:
    """A made-up output folder of the program, the list of identifiers and the refinement run's exponents."""

    def __init__(self, root):
        self.root = root
        self.folder = root / "test"
        self.folder.mkdir()
        self.ids = root / "ids.txt"
        text = "".join(f"{e}\n" for e in EPISODES)
        self.ids.write_text(text, encoding="ascii", newline="\n")
        (self.folder / "episode_ids_read.txt").write_text(text, encoding="ascii", newline="\n")
        self.curves = {}
        self.aggregate_shift = 0
        self.straddle_objective = None
        self.skip_replay = None
        self.repeat_replay = False
        self.record_pairs = len(EPISODES)
        self.zero_pairs_at_16 = None

    def part_one(self):
        changes = [list(second.CURVE_CHANGES_COLUMNS)]
        summary = [list(second.CURVE_KEY_COLUMNS + second.CURVE_SUMMARY_COUNTS)]
        for e in EPISODES:
            for memory in second.MEMORIES:
                for k in STEPS:
                    points = chaudhari_points(e, memory, k)
                    self.curves[(memory, e, k)] = points
                    key = [e, second.CURVE_MODEL, second.CURVE_PARAMETER, memory, k]
                    changes += [key + [i, -1.0, repr(v), 0] for i, v in points]
                    jumps = len(points) - 1
                    summary.append(key + [second.GRID_INTERVALS_PER_STEP * k + 1, jumps, jumps, 0, 0, 0, len(points)])
        write_csv(self.folder / second.CURVE_CHANGES_FILE_NAME, changes)
        write_csv(self.folder / second.CURVE_SUMMARY_FILE_NAME, summary)

    def objective(self, s, e, k, j):
        memory = {second.CHAUDHARI_ON: "on", second.CHAUDHARI_OFF: "off"}.get(s)
        if memory is None:
            return 1.0
        return objective_at(self.curves[(memory, e, k)], second.VALUE_STRIDE * j * k)

    def part_two(self):
        replays = [list(second.REPLAYS_COLUMNS)]
        aggregates = [list(second.TRANSVERSALITY_COLUMNS)]
        regimes = [list(second.REGIME_CHANGES_COLUMNS)]
        for s in second.SETS:
            for e in EPISODES:
                for k in STEPS:
                    counts = replay_counts(s, e, k)
                    for j in VALUES:
                        if (s, e, k, j) == self.skip_replay:
                            continue
                        last = 1000 if s == second.STRADDLE_SET and k == 16 and j < 100 else -1
                        rate = rate_of(s, k) if counts["crossings"] else ""
                        row = [*s, e, k, j, j / 400.0, repr(self.objective(s, e, k, j))]
                        row += [counts[c] for c in second.REPLAY_COUNTS] + [0.5, rate, rate, last]
                        replays.append(row)
                        if self.repeat_replay and (s, e, k, j) == (second.SETS[0], EPISODES[0], 1, 3):
                            replays.append(row)
                    totals = [second.VALUE_COUNT * counts[c] for c in second.REPLAY_COUNTS]
                    totals[0] += self.aggregate_shift
                    rate = rate_of(s, k) if counts["crossings"] else ""
                    aggregates.append([*s, e, k, second.VALUE_COUNT] + totals + [0.5, rate, rate])
                    names = second.REGIME_NAMES[s[0]]
                    regimes.append([*s, e, k, "all", names[0], names[1], second.VALUE_COUNT * counts["regime_changes"]])
                    regimes.append([*s, e, k, "midpoint", names[0], names[1], counts["regime_changes"]])
        write_csv(self.folder / second.REPLAYS_FILE_NAME, replays)
        write_csv(self.folder / second.TRANSVERSALITY_FILE_NAME, aggregates)
        write_csv(self.folder / second.REGIME_CHANGES_FILE_NAME, regimes)

    def part_three(self):
        following = [list(second.FOLLOWING_COLUMNS)]
        stays = [list(second.STAYS_COLUMNS)]
        for s in second.FOLLOWING_SETS:
            for e in EPISODES:
                for k in STEPS:
                    counts = replay_counts(s, e, k)
                    value = second.MIDPOINT_VALUE / 400.0
                    if s == second.THRESHOLD:
                        following.append([*s, e, k, counts["substeps"], counts["regime_changes"], 0, 0, 0, 0, 0, 0, 0,
                                          0, 0, value, "", "", "", ""])
                        continue
                    memory_on = s[1] == "on"
                    sign_changes = 5 if memory_on else 5 * k
                    pairs = 50 * k
                    if (s, e, k) == self.zero_pairs_at_16:
                        pairs, sign_changes = 0, 0
                    amplitude = 0.125 if memory_on else 0.125 / k
                    for number in range(12):
                        stays.append([*s, e, k, number, 10 * number * k, 5 * k, 0.5, 1, 2, 0.125, 3, 0.25])
                    following.append([*s, e, k, counts["substeps"], counts["regime_changes"], 60 * k, pairs,
                                      sign_changes, 12, 12, 24, 36, 0, 12, value, 0.5, amplitude, 0.25, 0.125])
        write_csv(self.folder / second.FOLLOWING_FILE_NAME, following)
        write_csv(self.folder / second.STAYS_FILE_NAME, stays)

    def straddle(self):
        rows = [list(second.STRADDLE_COLUMNS)]
        for number, e in enumerate(EPISODES):
            objective = 1.0
            refine = objective if self.straddle_objective is None else self.straddle_objective
            last_lo = 600 if number == 0 else -1
            flip = -1 if number == 2 else FLIP
            rows.append([e, 64000, 64001, 0.5, 0.5, repr(refine), repr(refine), repr(objective), repr(objective), 1, 1,
                         flip] + [0, 0, 0, 0, 0, 0, last_lo] + [0, 0, 0, 0, 0, 0, -1])
        write_csv(self.folder / second.STRADDLE_FILE_NAME, rows)
        (self.folder / second.PROGRAM_RECORD_FILE_NAME).write_text(
            f"The rule\n  Straddling values: {self.record_pairs} pairs, along cc4 of the SUMO formulation without "
            "memory at k 16.\n", encoding="utf-8")

    def refinement(self, passed=True, change_after=False):
        """The refinement run's exponents, two folders below its record, with the record."""
        analysis = self.root / "refine" / "analysis"
        analysis.mkdir(parents=True)
        path = analysis / "refine_exponents.csv"
        rows = [["episode", "parameter", "arm", "memory", "score", "rate", "statistic", "enters", "exponent_fit"]]
        for e in EPISODES:
            for parameter in ("cc3", "cc4"):
                for arm in ("main", "held"):
                    for memory in second.MEMORIES:
                        for statistic in ("C", "M"):
                            slope = 2.0 if parameter == "cc3" else 1.0
                            rows.append([e, parameter, arm, memory, "speed", 10, statistic, "yes", repr(slope)])
        write_csv(path, rows)
        lines = [f"SHA256 hash of {path}:", sha256_of(path)]
        if passed:
            lines.append("The analysis exit code: 0, on 2026-11-26.")
        (self.root / "refine" / "run_record.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if change_after:
            with open(path, "a", encoding="ascii") as f:
                f.write(f"{EPISODES[0]},cc4,held,on,speed,10,X,yes,0.0\n")
        return path

    def make(self, **refinement):
        self.part_one()
        self.part_two()
        self.part_three()
        self.straddle()
        return self.refinement(**refinement)


def analyse(run, exponents, out_name="out"):
    out = run.root / out_name
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = second.main([str(run.folder), str(out), "--episode-ids", str(run.ids), "--refine-exponents",
                            str(exponents)])
    report = out / second.REPORT_FILE_NAME
    return code, (report.read_text(encoding="utf-8") if report.is_file() else stdout.getvalue() + stderr.getvalue())


def section(report, title):
    """The lines of the report from the line that starts with title to the next line that starts with --."""
    lines = report.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(title))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("--") or lines[i].startswith("==")),
               len(lines))
    return "\n".join(lines[start:end])


class Folder(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp())
        self.made = Run(self.root)

    def tearDown(self):
        shutil.rmtree(self.root)


class AnalysisTests(Folder):
    def test_known_exponents_and_the_report(self):
        code, report = analyse(self.made, self.made.make())
        self.assertEqual(code, 0, report)
        self.assertRegex(report, r"This report prints \d+ intervals\.")
        self.assertEqual(report.count("; the interval named in advance"), 4)
        for word in ("holds", "fails", "passes", "verdict"):
            self.assertIsNone(re.search(rf"\b{word}\b", report, re.IGNORECASE), word)
        crossings = section(report, "-- the SUMO formulation, memory off, along cc4: exponent of the number of "
                                    "crossings")
        self.assertIn("median +0.0000", crossings)
        self.assertIn("the theory's value 0; the rival's value 1", crossings)
        self.assertIn("the interval contains the theory's value: yes; the interval contains the rival's value: no",
                      crossings)
        cc3 = section(report, "-- the SUMO formulation, memory off, along cc3: exponent of the number of crossings")
        self.assertIn("median +1.0000", cc3)
        for parameter in ("cc3", "cc4"):
            relation = section(report, f"-- along {parameter}, memory on: exponent of the jumps less")
            self.assertIn("median +1.0000", relation)
        sign = section(report, "-- Chaudhari's formulation, memory on, along cc4: exponent of the sign-change share")
        self.assertIn("median -1.0000", sign)
        amplitude = section(report, "-- the SUMO formulation, memory off, along cc4: exponent of the settled amplitude")
        self.assertIn("median -1.0000", amplitude)
        threshold = section(report, "-- the model with one threshold, along s0: exponent of the regime-change share")
        self.assertIn("median +0.0000", threshold)
        median_jump = section(report, "-- memory off: exponent of the median change (M)")
        self.assertIn("median -1.0000", median_jump)
        relation_rows = list(csv.reader(open(self.root / "out" / second.RELATION_FILE_NAME, encoding="utf-8")))
        self.assertEqual(len(relation_rows), 1 + len(EPISODES) * 4)
        self.assertTrue(all(float(row[5]) == 1.0 for row in relation_rows[1:] if row[5]))

    def test_an_episode_left_out_is_counted_by_the_bound(self):
        _, report = analyse(self.made, self.made.make())
        cc3 = section(report, "-- the SUMO formulation, memory on, along cc3: exponent of the number of crossings")
        self.assertIn(f"episode {FEW_CROSSINGS} is left out: 0 crossings at k 1", cc3)
        self.assertIn("left out placed below all others", cc3)
        self.assertIn("the bound from the 1 episode left out runs from", cc3)

    def test_the_bracket_of_the_straddling_pairs(self):
        _, report = analyse(self.made, self.made.make())
        p = 100 / 401
        compared = len(EPISODES) - 1
        self.assertIn(f"pairs with an event: 1 of the {compared} pairs whose regimes differ", report)
        self.assertIn(f"the sum of p: {compared * p:.4f}", report)
        self.assertIn(f"the sum of 1 - (1 - p)^2: {compared * (1 - (1 - p) ** 2):.4f}", report)
        self.assertIn(f"episode {EPISODES[2]}: the regimes never differ", report)

    def test_an_aggregate_that_disagrees_gives_status_3(self):
        self.made.aggregate_shift = 1
        code, report = analyse(self.made, self.made.make())
        self.assertEqual(code, 3)
        self.assertIn("substeps sums to", report)

    def test_a_straddling_objective_that_differs_from_the_refinement_run_gives_status_3(self):
        self.made.straddle_objective = 2.0
        code, report = analyse(self.made, self.made.make())
        self.assertEqual(code, 3)
        self.assertIn("in the refinement run", report)

    def test_a_number_of_pairs_that_differs_from_the_program_s_record_gives_status_3(self):
        self.made.record_pairs = len(EPISODES) + 1
        code, report = analyse(self.made, self.made.make())
        self.assertEqual(code, 3)
        self.assertIn("the program's record says it read", report)

    def test_an_episode_left_out_for_an_undefined_fit_is_named_with_its_values(self):
        self.made.zero_pairs_at_16 = (second.SUMO_OFF_CC4, EPISODES[1], 16)
        code, report = analyse(self.made, self.made.make())
        self.assertEqual(code, 0, report)
        sign = section(report, "-- the SUMO formulation, memory off, along cc4: exponent of the sign-change share")
        self.assertIn(f"episode {EPISODES[1]} is left out: the statistic of the SUMO formulation, memory off, along "
                      "cc4 is zero or missing at some step count (", sign)
        self.assertIn("k 16 missing", sign)
        relation = section(report, "-- along cc3, memory on: exponent of the jumps less")
        self.assertIn(f"episode {FEW_CROSSINGS} is left out: the number of crossings is zero at some step count",
                      relation)
        self.assertIn(f"1 of the {len(EPISODES)} episodes of the run", report)

    def test_a_missing_or_repeated_replay_gives_status_2(self):
        for change in ("skip", "repeat"):
            with self.subTest(change=change):
                root = self.root / change
                root.mkdir()
                run = Run(root)
                if change == "skip":
                    run.skip_replay = (second.SETS[2], EPISODES[1], 4, 7)
                else:
                    run.repeat_replay = True
                code, text = analyse(run, run.make())
                self.assertEqual(code, 2, text)

    def test_exponents_changed_since_their_record_or_a_record_without_its_analysis_give_status_2(self):
        for refinement in ({"change_after": True}, {"passed": False}):
            with self.subTest(refinement=refinement):
                root = self.root / ("changed" if "change_after" in refinement else "failed")
                root.mkdir()
                run = Run(root)
                code, text = analyse(run, run.make(**refinement))
                self.assertEqual(code, 2, text)
                self.assertFalse((root / "out").exists())

    def test_an_existing_output_and_a_missing_option_are_refused(self):
        exponents = self.made.make()
        (self.root / "out").mkdir()
        (self.root / "out" / second.RELATION_FILE_NAME).write_text("x", encoding="ascii")
        self.assertEqual(analyse(self.made, exponents)[0], 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            second.main([str(self.made.folder), str(self.root / "other"), "--episode-ids", str(self.made.ids)])
        self.assertEqual(caught.exception.code, 2)


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root)

    def make_refinement(self, rate=10, passed=True):
        test = self.root / "refine" / "test"
        ids = refine_tests.make_input(test, rate=rate)
        lines = []
        for path in (second.REFINE_SCRIPT, ids, test / "refine_changes.csv", test / "refine_summary.csv"):
            lines += [f"SHA256 hash of {path}:", sha256_of(path)]
        if passed:
            lines.append("The analysis exit code: 0, on 2026-11-26.")
        (self.root / "refine" / "run_record.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return test, ids

    def extract(self, test, ids):
        listed = self.root / "straddle.csv"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = second.main(["--extract-straddle", str(test), str(listed), "--episode-ids", str(ids)])
        return code, listed

    def test_one_pair_for_each_episode_that_enters(self):
        code, listed = self.extract(*self.make_refinement())
        self.assertEqual(code, 0)
        rows = list(csv.reader(open(listed, encoding="ascii")))
        self.assertEqual(rows[0], list(second.STRADDLE_LIST_COLUMNS))
        entering = [e for e in refine_tests.EPISODES if e not in refine_tests.FEW]
        self.assertEqual([int(row[0]) for row in rows[1:]], entering)
        self.assertTrue(all(int(row[2]) == int(row[1]) + 1 for row in rows[1:]))

    def test_a_run_at_30_frames_per_second_or_without_its_analysis_is_refused(self):
        for rate, passed in ((30, True), (10, False)):
            with self.subTest(rate=rate, passed=passed):
                shutil.rmtree(self.root / "refine", ignore_errors=True)
                (self.root / "straddle.csv").unlink(missing_ok=True)
                code, listed = self.extract(*self.make_refinement(rate, passed))
                self.assertEqual(code, 2)
                self.assertFalse(listed.exists())

    def record(self, ids):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return recorder.main([str(self.root / "refine"), "--episode-ids", str(ids)])

    def test_the_record_that_run_refine_analysis_writes_is_accepted(self):
        test, ids = self.make_refinement()
        record = self.root / "refine" / recorder.RECORD_FILE
        self.assertEqual(self.record(ids), 2)  # A record exists already.
        record.unlink()
        self.assertEqual(self.record(ids), 0)
        self.assertEqual(self.extract(test, ids)[0], 0)
        exponents = self.root / "refine" / "analysis" / "refine_exponents.csv"
        second.verify_against_record(exponents, second.refine_record(record), record)

    def test_a_list_with_the_name_of_a_file_of_the_test_is_refused(self):
        test, ids = self.make_refinement()
        (self.root / "refine" / recorder.RECORD_FILE).unlink()
        listed = self.root / "episode_ids_read.txt"
        shutil.copy(ids, listed)
        self.assertEqual(self.record(listed), 2)
        self.assertFalse((self.root / "refine" / "analysis").exists())

    def test_no_record_is_written_after_an_analysis_that_failed(self):
        test, ids = self.make_refinement()
        record = self.root / "refine" / recorder.RECORD_FILE
        record.unlink()
        (test / "refine_summary.csv").write_text("", encoding="ascii")
        self.assertNotEqual(self.record(ids), 0)
        self.assertFalse(record.exists())


class BracketTests(unittest.TestCase):
    def test_the_sums_and_their_spreads(self):
        second.load_refine_script()

        class Digest:
            last_events = {1: [5] * 100 + [-1] * 301, 2: [5] * 401}

        straddle = {e: {"flip": 0, "last_event_lo": -1, "last_event_hi": 3 if e == 2 else -1} for e in (1, 2)}
        bracket = second.straddle_bracket(straddle, Digest())
        p = [100 / 401, 1.0]
        self.assertEqual(bracket["compared"], 2)
        self.assertEqual(bracket["shown"], 1)
        self.assertAlmostEqual(bracket["same"][0], sum(p))
        self.assertAlmostEqual(bracket["same"][1], (sum(q * (1 - q) for q in p)) ** 0.5)
        independent = [1 - (1 - q) ** 2 for q in p]
        self.assertAlmostEqual(bracket["independent"][0], sum(independent))


def main():
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    print(f"{result.testsRun} tests, {len(result.failures) + len(result.errors)} failed")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
