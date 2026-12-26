"""Tests of analyze_frame_rate.py on seven made-up runs, which read no recorded data.

Run it from any folder with
    python -I test_analyze_frame_rate.py

Each made-up run has two parts of six episodes each, in the layout that refine_test writes: the file of changes, the
summary, the two files of the controls, the record, and the lists of the episodes and of the files read. Along each
curve the jumps of an episode number (20 + the episode) k with the memory off and one more with it on, each of 0.5 / k
with the memory off and of 0.5 with it on, so the rates are 1 for the counts, minus 1 for the median with the memory
off, and 1 for the contrast of the sums. The runs of the chain are made the same, so every paired difference of a rate
is zero.
"""
import contextlib
import csv
import io
import pathlib
import re
import shutil
import struct
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE))
import analyze_frame_rate as fr  # noqa: E402
import analyze_refine as ar  # noqa: E402

EPISODES = tuple(range(12))
PARTS = (EPISODES[:6], EPISODES[6:])
BASE = 100.0


def single(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def step_text(rate, k):
    return repr(single(single(1.0 / rate) / k))


def curve_rows(episode, k, memory, rate, extra=0, empty=()):
    """The rows (index, value) of one made-up curve at k steps per frame and a rate; a curve of an episode in empty has
    no change."""
    count = 0 if episode in empty else (20 + episode + (1 if memory == "on" else 0) + extra) * k
    size = 0.5 if memory == "on" else 0.5 / k
    spacing = (ar.GRID_INTERVALS_PER_STEP * k * rate // 10) // (count + 1)
    rows = [(0, BASE)]
    for j in range(count):
        rows.append(((j + 1) * spacing, BASE + (size if j % 2 == 0 else 0.0)))
    return rows


def common_changes(rows, stride, intervals):
    """The number of changes of a curve's rows on the common points, every stride-th point: a row is seen there when
    a multiple of the stride lies between its index and the next row's."""
    seen = []
    for position, (index, value) in enumerate(rows):
        end = rows[position + 1][0] - 1 if position + 1 < len(rows) else intervals
        if -(-index // stride) * stride <= end:
            seen.append(value)
    return sum(1 for a, b in zip(seen, seen[1:]) if a != b)


def write_tables(folder, episodes, steps, rate, changes_name, summary_name, parameters, arms, extra=0, empty=()):
    changes = [list(ar.KEY_COLUMNS) + ["rate", "h", "index", "value", "objective", "failure"]]
    summary = [list(ar.KEY_COLUMNS) + ["rate", "h"] + list(ar.SUMMARY_COUNT_COLUMNS)]
    for episode in episodes:
        for parameter in parameters:
            for arm in arms:
                for memory in ar.MEMORIES:
                    for k in steps:
                        rows = curve_rows(episode, k, memory, rate, extra, empty)
                        key = [episode, parameter, arm, memory, k, "speed"]
                        scale = [rate, step_text(rate, k)]
                        changes += [key + scale + [i, -1.0, repr(v), 0] for i, v in rows]
                        intervals = ar.GRID_INTERVALS_PER_STEP * k * rate // 10
                        summary.append(key + scale + [intervals + 1, len(rows) - 1,
                                                      common_changes(rows, k * rate // 10, intervals), 0, 0, 0,
                                                      len(rows)])
    for name, table in ((changes_name, changes), (summary_name, summary)):
        with open(folder / name, "w", newline="", encoding="ascii") as f:
            csv.writer(f, lineterminator="\n").writerows(table)


def write_part(folder, run, episodes, extra=0, record_rate=None, empty=()):
    """One made-up part of a run."""
    _, rate, steps_name, _ = fr.RUN_OF[run]
    steps = fr.STEP_LISTS[steps_name]
    folder.mkdir(parents=True)
    (folder / "episode_ids_read.txt").write_text("".join(f"{e}\n" for e in episodes), encoding="ascii",
                                                 newline="\n")
    source = "tenhz" if run in fr.TEN_HZ else run
    (folder / "episodes_read.txt").write_text("".join(f"X:\\episodes\\{source}\\episode_{e:04d}.bin\n"
                                                      for e in episodes), encoding="ascii", newline="\n")
    record_rate = rate if record_rate is None else record_rate
    (folder / "refine_record.txt").write_text(
        f"refine_test record\n  Frame rate: {record_rate} frames per second.\n  Step counts: {steps_name} (k = ...).\n"
        f"Scoring stride in frames: {record_rate // 10}\n", encoding="ascii", newline="\n")
    write_tables(folder, episodes, steps, rate, ar.CHANGES_FILE_NAME, ar.SUMMARY_FILE_NAME, ar.REFINEMENT.parameters,
                 ar.REFINEMENT.arms, extra, empty)
    write_tables(folder, ar.CONTROL_EPISODES, steps, rate, ar.CONTROL_CHANGES_FILE_NAME, ar.CONTROL_SUMMARY_FILE_NAME,
                 ("cc4",), ("main",))


def write_runs(root, extra_of=None, record_rate_of=None, empty_of=None):
    extra_of = extra_of or {}
    record_rate_of = record_rate_of or {}
    empty_of = empty_of or {}
    folders = {}
    for run in fr.RUN_NAMES:
        folders[run] = []
        for letter, part in zip("AB", PARTS):
            folder = root / run / letter
            write_part(folder, run, part, extra_of.get(run, 0), record_rate_of.get(run), empty_of.get(run, ()))
            folders[run].append(folder)
    ids = root / "ids.txt"
    ids.write_text("".join(f"{e}\n" for e in EPISODES), encoding="ascii", newline="\n")
    return folders, ids


def run_analysis(out, ids, folders):
    args = [str(out), "--episode-ids", str(ids)]
    for run, parts in folders.items():
        args += ["--run", run] + [str(p) for p in parts]
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = fr.main(args)
    return code, stdout.getvalue() + stderr.getvalue()


class FrameRateTests(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_the_report_of_seven_runs(self):
        folders, ids = write_runs(self.root / "runs")
        code, output = run_analysis(self.root / "out", ids, folders)
        self.assertEqual(code, 0, output)
        report = (self.root / "out" / fr.REPORT_FILE_NAME).read_text(encoding="utf-8")
        count = int(re.search(r"This report prints (\d+) intervals", report).group(1))
        self.assertEqual(count, report.count("% interval "))
        for word in ar.FORBIDDEN_WORDS:
            self.assertIsNone(re.search(rf"\b{word}\b", report, re.IGNORECASE), word)
        self.assertIn("the 10 Hz record at 3 to 48 steps per frame, under the rule at equal h", report)
        self.assertIn("medians of the ring experiments, over the episodes that enter: A", report)
        named = report.split("== the real 30 Hz record, under the main rule")[1]
        named = named.split("-- cc4, main computation")[1]
        block = named.split("rate of C, memory on; the interval named in advance")[1].split("\n   rate")[0]
        self.assertIn("the interval contains the theory's value: yes", block)
        first = report.split("== Paired differences of the rates, the first step of the chain")[1]
        first = first.split("-- cc4, main computation")[1].split("rate of X, memory on; the interval named")[1]
        self.assertIn("over the 12 episodes that enter: median +0.0000", first.split("\n   rate")[0])
        self.assertIn("the interval contains zero: yes", first.split("\n   rate")[0])
        self.assertIn("concerns neither the theory nor the objection", first.split("\n   rate")[0])
        self.assertIn("Each statement rests on one of the 39 intervals named in advance", report)
        with open(self.root / "out" / fr.TABLE_FILE_NAMES["rates"], newline="") as f:
            rows = list(csv.DictReader(f))
        on_c = [r for r in rows if r["run"] == "straight" and r["quantity"] == "rate of C, memory on"
                and r["parameter"] == "cc4" and r["arm"] == "main"]
        self.assertAlmostEqual(float(on_c[0]["median"]), 1.0, places=6)
        off_m = [r for r in rows if r["run"] == "straight" and r["quantity"] == "rate of M, memory off"
                 and r["parameter"] == "cc4" and r["arm"] == "main"]
        self.assertAlmostEqual(float(off_m[0]["median"]), -1.0, places=6)
        self.assertIn("a below b", report)

    def test_a_difference_between_runs_shows_in_the_paired_levels(self):
        folders, ids = write_runs(self.root / "runs", extra_of={"recorded": 10})
        code, output = run_analysis(self.root / "out", ids, folders)
        self.assertEqual(code, 0, output)
        with open(self.root / "out" / fr.TABLE_FILE_NAMES["paired"], newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["comparison"] == "the third step of the chain"
                    and r["kind"] == "C level" and r["parameter"] == "cc4" and r["arm"] == "main"]
        self.assertTrue(all(float(r["median"]) > 0 for r in rows))

    def test_a_curve_without_changes_enters_the_level_at_minus_infinity(self):
        folders, ids = write_runs(self.root / "runs", empty_of={"recorded": (3,)})
        code, output = run_analysis(self.root / "out", ids, folders)
        self.assertEqual(code, 0, output)
        report = (self.root / "out" / fr.REPORT_FILE_NAME).read_text(encoding="utf-8")
        block = report.split("== Paired differences of the counts and the sizes, the third step of the chain")[1]
        block = block.split("cc4, main computation, memory on, T: the level; the interval named in advance")[1]
        block = block.split("     at h")[0]
        self.assertIn("over the 12 episodes that enter", block)
        self.assertIn("extremes below all", block)

    def test_parts_not_named_by_their_experiments_are_refused(self):
        folders, ids = write_runs(self.root / "runs")
        renamed = []
        for folder in folders["smooth"]:
            target = folder.with_name("part" + folder.name + "X")
            folder.rename(target)
            renamed.append(target)
        code, output = run_analysis(self.root / "out", ids, dict(folders, smooth=renamed))
        self.assertEqual(code, 2)
        self.assertIn("not named by the letters of their ring experiments", output)

    def test_refusals(self):
        folders, ids = write_runs(self.root / "runs")
        missing = {k: v for k, v in folders.items() if k != "constant"}
        code, output = run_analysis(self.root / "out1", ids, missing)
        self.assertEqual(code, 2)
        self.assertIn("are needed", output)
        swapped = dict(folders, smooth=list(reversed(folders["smooth"])))
        code, output = run_analysis(self.root / "out2", ids, swapped)
        self.assertEqual(code, 2)
        self.assertIn("in the same order", output)
        mixed = dict(folders, tenhz_3_48=folders["straight"])
        code, output = run_analysis(self.root / "out3", ids, mixed)
        self.assertEqual(code, 2)

    def test_a_wrong_record_and_a_disagreeing_summary(self):
        folders, ids = write_runs(self.root / "a", record_rate_of={"smooth": 10})
        code, output = run_analysis(self.root / "out1", ids, folders)
        self.assertEqual(code, 2)
        self.assertIn("does not state the frame rate 30", output)
        folders, ids = write_runs(self.root / "b")
        path = folders["coarse"][0] / ar.SUMMARY_FILE_NAME
        lines = path.read_text(encoding="ascii").splitlines(keepends=True)
        fields = lines[1].rstrip("\n").split(",")
        fields[-1] = str(int(fields[-1]) + 1)
        path.write_text(lines[0] + ",".join(fields) + "\n" + "".join(lines[2:]), encoding="ascii", newline="")
        code, output = run_analysis(self.root / "out2", ids, folders)
        self.assertEqual(code, 3, output)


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
