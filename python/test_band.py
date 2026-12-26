"""Tests of bandlib.py, band_experiment.py and analyze_band.py on episodes made up here.

Run it from any folder with
    python -I test_band.py [FILE]

FILE is the path of band_lib.dll, by default build/band_lib.dll beside this folder. The tests write into temporary
folders, which they remove. The simulation, the objective and the gradient of the library are compared with an
implementation in Python written here from the description of the rules. The exit code is 0 if every test passed and 1
otherwise.
"""
import contextlib
import io
import math
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import analyze_band  # noqa: E402
import band_experiment as experiment  # noqa: E402
import bandlib  # noqa: E402
import gradlib  # noqa: E402

LIBRARY = HERE.parent / "build" / "band_lib.dll"
IDS = (3, 7, 12)
# Two leaders that stop. Behind the first, some true values collide. Behind the second, all of them do.
STOPPING = {20: (12.0, 14.0, 3.0), 21: (25.0, 3.0, 8.0)}
FRAMES = 250


def leader_of(episode, frames=FRAMES):
    """The leader's positions and speeds and the follower's first speed, in single precision as the file holds them."""
    rng = np.random.default_rng(episode)
    t = 0.1 * np.arange(frames)
    v = np.full(frames, rng.uniform(7.0, 12.0))
    for _ in range(3):
        v = v + rng.uniform(0.5, 1.5) * np.sin(2 * math.pi * t / rng.uniform(12, 40) + rng.uniform(0, 6))
    v = np.maximum(v, 0.0)
    x = 25.0 + np.concatenate([[0.0], np.cumsum(0.1 * v[:-1])])
    return x.astype(np.float32), v.astype(np.float32), np.float32(v[0])


def write_episodes(folder, start_speed=None):
    for episode in IDS:
        x, v, v0 = leader_of(episode)
        first = v0 if start_speed is None else np.float32(start_speed)
        data = struct.pack("<6i2f", episode, 1, 2, 1, 0, FRAMES, 5.0, 5.0)
        for k in range(FRAMES):
            data += struct.pack("<i6f", k, x[k], v[k], 0.0, first, x[k] - 5.0, first - v[k])
        (folder / f"episode_{episode:04d}.bin").write_bytes(data)
    (folder.parent / "ids.txt").write_text("".join(f"{i}\n" for i in IDS), encoding="ascii", newline="\n")


def write_stopping_episodes(folder):
    """Leaders that brake from the first frame until they stand. STOPPING gives the speed of both vehicles and the gap
    at the start, and the leader's braking in m/s^2."""
    for episode, (speed, gap, braking) in STOPPING.items():
        v = np.maximum(speed - 0.1 * braking * np.arange(FRAMES), 0.0).astype(np.float32)
        x = (gap + 5.0 + np.concatenate([[0.0], np.cumsum(0.1 * v[:-1])])).astype(np.float32)
        data = struct.pack("<6i2f", episode, 1, 2, 1, 0, FRAMES, 5.0, 5.0)
        for k in range(FRAMES):
            data += struct.pack("<i6f", k, x[k], v[k], 0.0, speed, x[k] - 5.0, speed - v[k])
        (folder / f"episode_{episode:04d}.bin").write_bytes(data)


def python_acceleration(rule, s, v, p):
    s0, t1, w, own = p
    near, far = s0 + t1 * v, s0 + (t1 + w) * v
    if near <= s <= far:
        return 0.0
    sign, gap_time, edge = (1.0, t1 + w, far) if s > far else (-1.0, t1, near)
    if rule in ("newell", "newell_jump"):
        a = (min(max((s - s0) / gap_time, 0.0), 30.0) - v) / own
        return a + 0.5 * sign if rule == "newell_jump" else a
    return own * min(max(s - edge, -1.0), 1.0) if rule == "gradual_push" else sign * own


def python_speeds(rule, episode, p):
    x_leader, _, v0 = leader_of(episode)
    x, v, speeds, gaps = 0.0, float(v0), [], []
    for k in range(FRAMES):
        s = float(x_leader[k]) - 5.0 - x
        speeds.append(v)
        gaps.append(s)
        a = python_acceleration(rule, s, v, p)
        x, v = x + 0.1 * v, max(0.0, v + 0.1 * a)
    return np.array(speeds), min(gaps)


def python_objective(rule, episode, observed, p):
    e = python_speeds(rule, episode, p)[0][2:] - observed[2:]
    return 0.5 * len(e) * math.log(float(np.dot(e, e)) / len(e))


class LibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        episodes = pathlib.Path(cls.folder.name) / "episodes"
        episodes.mkdir()
        write_episodes(episodes)
        cls.episodes = episodes
        cls.lib = bandlib.BandLibrary(LIBRARY, episodes, IDS)
        cls.points = {}
        rng = np.random.default_rng(1)
        for rule in bandlib.RULES:
            lo, hi = cls.lib.bounds(rule)
            cls.points[rule] = lo + (hi - lo) * rng.random((6, 4))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_simulation_agrees_with_python(self):
        for rule in bandlib.RULES:
            for i, episode in enumerate(IDS):
                for p in self.points[rule]:
                    speeds, gap, _, _ = self.lib.simulate(rule, i, p)
                    expected, smallest = python_speeds(rule, episode, p)
                    np.testing.assert_allclose(speeds, expected, atol=1e-9)
                    self.assertAlmostEqual(gap, smallest, places=8)

    def test_objective_and_gradient(self):
        for rule in bandlib.RULES:
            truth, other = self.points[rule][:2]
            observed = python_speeds(rule, IDS[0], truth)[0] + 0.1 * np.sin(np.arange(FRAMES))
            value, value_grad = self.lib.objective(rule, 0, observed)
            f, g = value_grad(other)
            self.assertEqual(f, value(other))
            self.assertAlmostEqual(f, python_objective(rule, IDS[0], observed, other), places=7)
            for j in range(4):
                if rule == "sudden_push" and j < 3:
                    self.assertEqual(g[j], 0.0)
                    continue
                step = np.eye(4)[j] * 1e-7
                slope = (python_objective(rule, IDS[0], observed, other + step)
                         - python_objective(rule, IDS[0], observed, other - step)) / 2e-7
                self.assertAlmostEqual(g[j], slope, delta=1e-3 * (1.0 + abs(slope)))

    def test_shared_ranges(self):
        for rule in bandlib.RULES[1:]:
            for a, b in zip(self.lib.bounds(rule), self.lib.bounds("newell")):
                np.testing.assert_array_equal(a[:3], b[:3])

    def test_refusals(self):
        for ids in ((3, 8), (99,)):
            with self.assertRaises(gradlib.LibraryError):
                bandlib.BandLibrary(LIBRARY, self.episodes, ids)
        self.lib = type(self).lib = bandlib.BandLibrary(LIBRARY, self.episodes, IDS)
        with self.assertRaises(gradlib.LibraryError):
            self.lib.n_frames(len(IDS))
        with self.assertRaises(gradlib.LibraryError):
            self.lib.loop_area("newell", self.points["newell"][0], 10.0, 20.0, 1.0, 0.0)


def run_quietly(main, arguments):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return main([str(a) for a in arguments])


class ExperimentTests(unittest.TestCase):
    """One small run of the experiment, made twice, and its analysis."""

    @classmethod
    def setUpClass(cls):
        cls.kept = {name: getattr(experiment, name) for name in ("SETS_PER_EPISODE", "RANDOM_STARTS", "SLOPE_POINTS",
                                                                 "LOOP_SETS", "LOOP_PERIODS", "LOOP_STEPS")}
        experiment.SETS_PER_EPISODE, experiment.RANDOM_STARTS, experiment.SLOPE_POINTS = 2, 3, 2
        experiment.LOOP_SETS, experiment.LOOP_PERIODS, experiment.LOOP_STEPS = 2, (300.0,), (0.1,)
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.folder.name)
        (cls.root / "episodes").mkdir()
        write_episodes(cls.root / "episodes")
        cls.codes = [cls.experiment(name) for name in ("one", "two")]
        cls.analysis = run_quietly(analyze_band.main, ["--input-dir", cls.root / "one",
                                                       "--out-dir", cls.root / "report",
                                                       "--episode-ids", cls.root / "ids.txt"])

    @classmethod
    def tearDownClass(cls):
        for name, value in cls.kept.items():
            setattr(experiment, name, value)
        cls.folder.cleanup()

    @classmethod
    def experiment(cls, name, episodes="episodes", ids="ids.txt", processes=1):
        return run_quietly(experiment.main, ["--library", LIBRARY, "--episodes-dir", cls.root / episodes,
                                             "--episode-ids", cls.root / ids, "--out-dir", cls.root / name,
                                             "--processes", processes])

    def test_two_runs_give_the_same_files(self):
        self.assertEqual(self.codes, [0, 0])
        names = sorted(p.name for p in (self.root / "one").iterdir())
        self.assertEqual(len(names), 8)
        for name in names:
            self.assertEqual((self.root / "one" / name).read_bytes(), (self.root / "two" / name).read_bytes(), name)

    def test_sets_that_collide(self):
        (self.root / "stopping").mkdir()
        write_stopping_episodes(self.root / "stopping")
        (self.root / "stopping_ids.txt").write_text("20\n21\n", encoding="ascii", newline="\n")
        self.assertEqual(self.experiment("stopping_out", "stopping", "stopping_ids.txt"), 0)
        tables = analyze_band.read(self.root / "stopping_out")
        truth, runs = tables[:2]
        some, never = truth[truth.episode == 20], truth[truth.episode == 21]
        self.assertEqual(set(some.status), {experiment.ENTERS})
        self.assertGreater(some.draws.max(), 1)
        self.assertTrue((some.smallest_gap > 0.0).all())
        self.assertEqual(set(never.status), {experiment.LEFT_OUT_COLLISION})
        self.assertEqual(set(never.draws), {experiment.MAX_DRAWS})
        self.assertGreaterEqual(some.collisions.sum(), some[some.rule == "newell"].draws.sum() - 2)
        self.assertEqual(set(runs.episode), {20})
        self.assertEqual(analyze_band.checks(*tables, (20, 21)), [])
        self.assertEqual(run_quietly(analyze_band.main, ["--input-dir", self.root / "stopping_out", "--out-dir",
                                                         self.root / "stopping_report"]), 0)

    def test_an_existing_folder_is_refused(self):
        self.assertEqual(self.experiment("one"), 2)

    def test_the_analysis_holds_its_checks(self):
        self.assertEqual(self.analysis, 0)
        self.assertIn("Checks: all hold", (self.root / "report" / "report.txt").read_text())

    def test_the_rules_share_truths_starts_and_noise(self):
        truth, runs, *_ = analyze_band.read(self.root / "one")
        for _, part in truth.groupby(["episode", "set"]):
            self.assertEqual(len(part[["p1", "p2", "p3"]].drop_duplicates()), 1)
        for _, part in runs[runs.start != "truth"].groupby(["episode", "set", "start"]):
            self.assertEqual(len(part[["start_p1", "start_p2", "start_p3"]].drop_duplicates()), 1)

    def test_the_analysis_recomputed(self):
        truth, runs, _, _, box = analyze_band.read(self.root / "one")
        table = analyze_band.with_errors(truth, runs, box)
        row = table.iloc[5]
        source = truth[(truth.episode == row.episode) & (truth.set == row.set) & (truth.rule == row.rule)].iloc[0]
        self.assertAlmostEqual(row.end_error_3, abs(row.end_p3 - source.p3) / 1.3, places=6)
        self.assertAlmostEqual(row.end_error_sum, abs(row.end_p2 + row.end_p3 - source.p2 - source.p3) / 2.8, places=6)
        self.assertAlmostEqual(row.above_truth, row.end_objective - source.objective_at_truth, places=12)

    def test_the_share_of_sets_that_reach_the_truth(self):
        truth, runs, _, _, box = analyze_band.read(self.root / "one")
        table = analyze_band.with_errors(truth, runs, box)
        table = table[table.start != experiment.TRUTH_START].copy()
        table["reaches_truth"] = False
        table["end_objective"] = 1.0
        first = (table.set == 0) & (table.start == "1")
        table.loc[first, "reaches_truth"] = True
        table.loc[first, "end_objective"] = 0.0
        report = analyze_band.Report()
        analyze_band.run_lines(report, table)
        values = [row[1] for row in report.rows if "share of sets whose lowest end" in row[0]]
        self.assertEqual(values, [0.5] * (len(analyze_band.bandlib.RULES) * len(experiment.METHODS)))

    def test_a_damaged_table_fails_the_checks(self):
        names = ("truth", "runs", "slopes", "loops", "box")
        tables = dict(zip(names, analyze_band.read(self.root / "one")))

        def faults(name=None, table=None, ids=IDS):
            return len(analyze_band.checks(*({**tables, name: table} if name else tables).values(), ids))

        self.assertEqual(faults(), 0)
        self.assertGreater(faults(ids=IDS[:2]), 0)
        for name, table in tables.items():
            twice = table.copy()
            twice.iloc[1] = twice.iloc[0]
            for damaged in (table.iloc[1:], table.iloc[:-1], table.iloc[::-1], twice):
                self.assertGreater(faults(name, damaged), 0, name)
        changes = [("truth", 0, "set", 9), ("truth", 0, "status", "typo"), ("truth", 0, "draws", 77),
                   ("truth", 0, "status", experiment.LEFT_OUT_SPEED), ("truth", 0, "p3", 0.5),
                   ("runs", 3, "episode", 9999), ("runs", 3, "rule", "xx"), ("runs", 3, "method", "lbfgsx"),
                   ("runs", 1, "start", "11"), ("runs", 1, "start_p3", 0.5), ("runs", 1, "end_p3", np.nan),
                   ("runs", 1, "end_objective", np.nan), ("slopes", 2, "window", 0.5), ("slopes", 2, "change", np.nan),
                   ("loops", 2, "ratio", np.nan), ("loops", 2, "step", 0.2), ("box", 2, "upper", np.nan)]
        for name, row, column, value in changes:
            damaged = tables[name].copy()
            damaged.loc[row, column] = value
            self.assertGreater(faults(name, damaged), 0, (name, column, value))
        runs = tables["runs"].copy()
        place = runs.index[(runs.rule == "sudden_push") & (runs.method == "lbfgs")][0]
        runs.loc[place, "end_p3"] += 1e-12
        self.assertEqual(faults("runs", runs), 1)

    def test_what_a_run_records(self):
        runs = analyze_band.read(self.root / "one")[1]
        self.assertTrue((runs.evaluations > 0).all())
        self.assertTrue((runs.lowest_met <= runs.end_objective).all())
        simplex = runs[runs.method == "nelder_mead"]
        self.assertTrue((simplex.lowest_met == simplex.end_objective).all())
        smooth = runs[(runs.rule == "newell") & (runs.method == "lbfgs") & (runs.line_search == 0)]
        self.assertLess(smooth.end_gradient.median(), 0.1)

    def test_the_gradient_in_the_coordinates_of_the_search(self):
        lo, hi, u = np.array([1.0, 0.5]), np.array([5.0, 2.0]), np.array([0.3, -0.8])
        weights = np.array([2.0, -3.0])
        slopes = [(weights @ gradlib.to_box(lo, hi, u + h) - weights @ gradlib.to_box(lo, hi, u - h)) / 2e-6
                  for h in 1e-6 * np.eye(2)]
        found = experiment.largest_search_gradient(weights, lo, hi, gradlib.to_box(lo, hi, u))
        self.assertAlmostEqual(found, np.max(np.abs(slopes)), places=7)

    def test_a_start_above_the_cap_is_left_out(self):
        (self.root / "fast").mkdir()
        write_episodes(self.root / "fast", start_speed=31.0)
        self.assertEqual(self.experiment("fast_out", "fast"), 0)
        truth, runs, *_ = analyze_band.read(self.root / "fast_out")
        self.assertEqual(set(truth.status), {experiment.LEFT_OUT_SPEED})
        self.assertEqual(len(runs), 0)


class IntervalTests(unittest.TestCase):
    def test_ranks_of_the_interval(self):
        # For 10 values the ranks 2 and 9 cover 97.9 percent, and the ranks 3 and 8 only 89.1.
        self.assertEqual(analyze_band.median_interval(range(1, 11)), (5.5, 2.0, 9.0, 10))
        self.assertTrue(math.isnan(analyze_band.median_interval(range(5))[1]))

    def test_coverage(self):
        rng = np.random.default_rng(0)
        for n in (6, 25, 200):
            inside = [low <= 0.0 <= high for _, low, high, _ in
                      (analyze_band.median_interval(rng.normal(size=n)) for _ in range(2000))]
            self.assertGreater(np.mean(inside), 0.935)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        LIBRARY = pathlib.Path(sys.argv.pop(1)).resolve()
    outcome = unittest.main(exit=False).result
    sys.exit(0 if outcome.wasSuccessful() else 1)
