"""Tests of band_fit_experiment.py and analyze_band_fit.py on episodes made up here.

Run it from any folder with
    python -I test_band_fit.py [BAND_LIBRARY GRADIENT_LIBRARY]

The arguments are the paths of band_lib.dll and grad_lib.dll, by default in build beside this folder. The tests write
into temporary folders, which they remove. The followers' speeds are made up too: some episodes are made by a rule, so
that the best fit is known, and one by none of the models. The objective of each library on these speeds is compared
with an implementation in Python written here. The exit code is 0 if every test passed and 1 otherwise.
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
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import analyze_band_fit as analysis  # noqa: E402
import band_fit_experiment as experiment  # noqa: E402

LIBRARIES = [HERE.parent / "build" / name for name in ("band_lib.dll", "grad_lib.dll")]
FRAMES = 250
LENGTH = 5.0
# Each made-up episode with the follower and the lane of its header and the parameters of the rule adapted from Newell
# that drives its follower, or None for a follower that no model here describes.
MADE = {3: (11, 1, (2.0, 1.0, 0.6, 0.8)), 7: (11, 2, (3.0, 1.2, 0.9, 1.1)), 12: (15, 1, None),
        20: (16, 2, (2.5, 0.8, 0.5, 0.6))}


def leader_of(episode):
    rng = np.random.default_rng(episode)
    t = 0.1 * np.arange(FRAMES)
    v = 10.0 + 4.0 * np.sin(2 * math.pi * t / rng.uniform(15, 25)) + np.sin(2 * math.pi * t / rng.uniform(6, 9))
    x = 25.0 + np.concatenate([[0.0], np.cumsum(0.1 * v[:-1])])
    return x.astype(np.float32), v.astype(np.float32)


def newell(s, v, p):
    s0, t1, w, tau = p
    near, far = s0 + t1 * v, s0 + (t1 + w) * v
    if near <= s <= far:
        return 0.0
    return (min(max((s - s0) / (t1 + w if s > far else t1), 0.0), 30.0) - v) / tau


def idm(s, dv, v, p):
    v0, s0, headway, a, b = p
    desired = s0 + v * headway + v * dv / (2.0 * math.sqrt(a * b))
    return a * (1.0 - (v / v0) ** 4 - (desired / s) ** 2)


def replay(episode, first_speed, acceleration):
    """The positions and speeds of a follower whose acceleration is a function of the gap, dv and its speed."""
    x_leader, v_leader = leader_of(episode)
    x, v, places, speeds = 0.0, float(first_speed), [], []
    for k in range(FRAMES):
        places.append(x)
        speeds.append(v)
        a = acceleration(float(x_leader[k]) - LENGTH - x, v - float(v_leader[k]), v)
        x, v = x + 0.1 * v, max(0.0, v + 0.1 * a)
    return np.array(places), np.array(speeds)


def recorded(episode):
    """The follower's positions and speeds as the file holds them."""
    parameters = MADE[episode][2]
    first = leader_of(episode)[1][0]
    if parameters is None:
        x, v = replay(episode, first, lambda s, dv, v: 0.4 * (s - 8.0 - v) - 0.9 * dv)
    else:
        x, v = replay(episode, first, lambda s, dv, v: newell(s, v, parameters))
        v = np.maximum(v + np.random.default_rng([episode, 1]).normal(0.0, 0.05, FRAMES), 0.0)
    return x.astype(np.float32), v.astype(np.float32)


def write_episodes(folder, start_speed=None):
    folder.mkdir()
    for episode, (follower, lane, _) in MADE.items():
        (x_leader, v_leader), (x, v) = leader_of(episode), recorded(episode)
        if start_speed is not None:
            v[0] = start_speed
        data = struct.pack("<6i2f", episode, follower, 2, lane, 0, FRAMES, LENGTH, LENGTH)
        for k in range(FRAMES):
            data += struct.pack("<i6f", k, x_leader[k], v_leader[k], x[k], v[k], x_leader[k] - LENGTH - x[k],
                                v[k] - v_leader[k])
        (folder / f"episode_{episode:04d}.bin").write_bytes(data)


def run_quietly(main, arguments):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return main([str(a) for a in arguments])


class Tests(unittest.TestCase):
    """One small run of the experiment, made twice, and its analysis."""

    @classmethod
    def setUpClass(cls):
        cls.kept = experiment.RANDOM_STARTS
        experiment.RANDOM_STARTS = 4
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.folder.name)
        write_episodes(cls.root / "episodes")
        (cls.root / "ids.txt").write_text("".join(f"{i}\n" for i in MADE), encoding="ascii", newline="\n")
        cls.codes = [cls.experiment(name) for name in ("one", "two")]
        cls.report_code = cls.analysis("one", "report")
        cls.tables = analysis.read(cls.root / "one")

    @classmethod
    def tearDownClass(cls):
        experiment.RANDOM_STARTS = cls.kept
        cls.folder.cleanup()

    @classmethod
    def experiment(cls, name, episodes="episodes", ids="ids.txt"):
        return run_quietly(experiment.main, ["--band-library", LIBRARIES[0], "--gradient-library", LIBRARIES[1],
                                             "--episodes-dir", cls.root / episodes, "--episode-ids", cls.root / ids,
                                             "--out-dir", cls.root / name, "--processes", 1])

    @classmethod
    def analysis(cls, name, report, clusters=4):
        return run_quietly(analysis.main, ["--input-dir", cls.root / name, "--out-dir", cls.root / report,
                                           "--cluster-by", "lane+follower", "--clusters", clusters,
                                           "--by-lane", "--episode-ids", cls.root / "ids.txt"])

    def test_two_runs_give_the_same_files(self):
        self.assertEqual(self.codes, [0, 0])
        names = sorted(p.name for p in (self.root / "one").iterdir())
        self.assertEqual(len(names), 6)
        for name in names:
            self.assertEqual((self.root / "one" / name).read_bytes(), (self.root / "two" / name).read_bytes(), name)

    def test_the_objective_agrees_with_python(self):
        runs = self.tables[1]
        for row in runs[runs.start == 1].itertuples():
            observed = recorded(row.episode)[1].astype(float)
            for when, tolerance in (("start", 1e-3), ("end", 1e-3)):
                p = [getattr(row, f"{when}_p{j}") for j in range(1, 6)]
                if row.model == "newell":
                    model = lambda s, dv, v: newell(s, v, p[:4])  # noqa: E731
                elif row.model == experiment.IDM:
                    model = lambda s, dv, v: idm(s, dv, v, p)  # noqa: E731
                else:
                    continue
                e = (replay(row.episode, observed[0], model)[1] - observed)[2:]
                expected = 0.5 * len(e) * math.log(float(e @ e) / len(e))
                self.assertAlmostEqual(getattr(row, f"{when}_objective"), expected, delta=tolerance)

    def test_the_speed_error(self):
        episodes, runs, _ = self.tables
        table = analysis.with_errors(episodes, runs)
        row = table[(table.model == "newell") & (table.start == 0)].iloc[0]
        observed = recorded(row.episode)[1].astype(float)
        p = [row[f"end_p{j}"] for j in range(1, 5)]
        e = (replay(row.episode, observed[0], lambda s, dv, v: newell(s, v, p))[1] - observed)[2:]
        self.assertAlmostEqual(row.end_error, math.sqrt(np.mean(e * e)), places=6)

    def test_the_best_fit_of_a_made_follower_is_the_rule_that_made_it(self):
        episodes, runs, _ = self.tables
        table = analysis.with_errors(episodes, runs)
        lowest = table[table.method == "lbfgs"].groupby(["episode", "model"])
        lowest = table.loc[lowest.end_objective.idxmin()].set_index(["episode", "model"])
        for episode, (_, _, parameters) in MADE.items():
            if parameters is None:
                continue
            fit = lowest.loc[(episode, "newell")]
            self.assertLess(fit.end_error, 0.06)
            self.assertAlmostEqual(fit.end_p3, parameters[2], delta=0.1)

    def test_the_sudden_push_does_not_move(self):
        runs = self.tables[1]
        part = runs[(runs.model == "sudden_push") & (runs.method == "lbfgs")]
        np.testing.assert_array_equal(part[["start_p1", "start_p2", "start_p3"]], part[["end_p1", "end_p2", "end_p3"]])
        self.assertTrue((part.end_p4 != part.start_p4).any())

    def test_the_analysis_holds_its_checks(self):
        self.assertEqual(self.report_code, 0)
        report = (self.root / "report" / "report.txt").read_text()
        self.assertIn("Checks: all hold", report)
        self.assertIn("4 episodes in 4 clusters", report)
        self.assertNotIn("nan", report)
        values = pd.read_csv(self.root / "report" / "by_episode.csv")
        self.assertEqual(len(values), len(MADE) * len(experiment.MODELS))
        self.assertEqual(self.analysis("one", "wrong_clusters", clusters=5), 1)

    def test_a_damaged_table_fails_the_checks(self):
        names = ("episodes", "runs", "box")
        tables = dict(zip(names, self.tables))

        def faults(name=None, table=None, ids=tuple(MADE)):
            return len(analysis.checks(*({**tables, name: table} if name else tables).values(), ids))

        self.assertEqual(faults(), 0)
        self.assertGreater(faults(ids=(3, 7)), 0)
        for name, table in tables.items():
            twice = table.copy()
            twice.iloc[1] = twice.iloc[0]
            for damaged in (table.iloc[1:], table.iloc[:-1], table.iloc[::-1], twice):
                self.assertGreater(faults(name, damaged), 0, name)
        runs = tables["runs"]
        simplex = runs.index[runs.method == "nelder_mead"][0]
        sudden = runs.index[(runs.model == "sudden_push") & (runs.method == "lbfgs")][0]
        other = runs.index[runs.model == experiment.IDM][0]
        for row, column, value in ((0, "model", "typo"), (0, "start_p1", 1.5), (0, "start_p3", 0.5), (0, "end_p3", 9.0),
                                   (0, "end_p3", np.nan), (0, "end_p5", 1.0), (0, "end_objective", np.nan),
                                   (0, "smallest_gap", np.nan), (0, "failed", 2), (0, "start_objective", 1.0),
                                   (0, "end_objective", 1e9), (0, "evaluations", 0), (0, "frames_beyond", FRAMES + 1),
                                   (0, "start_zeros", "000"), (other, "end_zeros", "0000"),
                                   (other, "end_p5", np.nan), (other, "frames_below", 1.0),
                                   (simplex, "lowest_met", -1e9), (sudden, "end_p1", 1.0 + 1e-12)):
            damaged = runs.copy()
            damaged.loc[row, column] = value
            self.assertGreater(faults("runs", damaged), 0, (row, column, value))

    def test_a_run_at_the_limit_may_have_met_a_lower_value(self):
        episodes, runs, box = self.tables
        row = runs.index[(runs.method == "nelder_mead") & (runs.capped == 0)][0]
        changed = runs.copy()
        changed.loc[row, "lowest_met"] -= 1e-8
        self.assertEqual(len(analysis.checks(episodes, changed, box, None)), 1)
        changed.loc[row, "capped"] = 1
        self.assertEqual(analysis.checks(episodes, changed, box, None), [])

    def test_exchanged_starts_and_episodes_fail_the_checks(self):
        episodes, runs, box = self.tables
        keys = ["episode", "model", "method", "start"]
        for column, one, other in (("start", 0, 3), ("episode", 3, 7)):
            changed = runs.copy()
            changed[column] = changed[column].replace({one: other, other: one})
            changed = changed.set_index(keys).loc[pd.MultiIndex.from_frame(runs[keys])].reset_index()
            self.assertIn("the starts are not those of the seed", analysis.checks(episodes, changed, box, None))

    def test_a_failed_run_is_left_out(self):
        episodes, runs, box = self.tables
        damaged = runs.copy()
        damaged.loc[0, "failed"] = 1
        table = analysis.with_errors(episodes, damaged)
        self.assertEqual(len(table), len(runs) - 1)
        self.assertEqual(analysis.wide(table, "lbfgs", "loss").isna().sum().sum(), 1)
        self.assertEqual(analysis.build(episodes, damaged, box, None, "follower", None, True)[1], [])

    def test_the_zero_gradients(self):
        runs = self.tables[1]
        sudden = runs[runs.model == "sudden_push"]
        self.assertEqual(set(sudden.start_zeros.str[:3]), {"111"})
        smooth = runs[runs.model.isin(["newell", "newell_jump", "gradual_push"])]
        never = smooth[smooth.start_beyond == 0]
        self.assertTrue((never.start_zeros.str[2] == "1").all())

    def test_the_readings_recomputed(self):
        episodes, runs, box = self.tables
        table = analysis.with_errors(episodes, runs)
        fits = analysis.best_fits(table)
        away = analysis.with_distances(table, fits, box)
        episode = 7
        losses = {}
        for rule in ("newell", "newell_jump"):
            mine = runs[(runs.episode == episode) & (runs.model == rule)]
            lowest = mine.end_objective.min()
            gradient = mine[mine.method == "lbfgs"].sort_values("start")
            losses[rule] = [100.0 * (math.exp((f - lowest) / (FRAMES - 2)) - 1.0) for f in gradient.end_objective]
            best = mine.loc[mine.end_objective.idxmin()]
            row = away[(away.episode == episode) & (away.model == rule) & (away.method == "lbfgs")
                       & (away.start == 2)].iloc[0]
            run = gradient[gradient.start == 2].iloc[0]
            self.assertAlmostEqual(row.w_end, abs(run.end_p3 - best.end_p3) / 1.3, places=10)
            self.assertAlmostEqual(row.sum_start, abs(run.start_p2 + run.start_p3 - best.end_p2 - best.end_p3) / 2.8,
                                   places=10)
        found = analysis.wide(table, "lbfgs", "loss")
        difference = analysis.differences(found)["newell_jump less newell"]
        expected = np.median(np.subtract(losses["newell_jump"], losses["newell"]))
        self.assertAlmostEqual(analysis.by_episode(difference)[episode], expected, places=8)
        readings = pd.read_csv(self.root / "report" / "readings.csv").set_index("reading").value
        self.assertAlmostEqual(readings["lbfgs, newell_jump less newell, loss"],
                               np.median(analysis.by_episode(difference)), places=8)

    def test_the_readings_of_the_two_methods(self):
        episodes, runs, _ = self.tables
        table = analysis.with_errors(episodes, runs)
        report = analysis.Report(analysis.Resampler(episodes, ["follower"]))
        analysis.loss_lines(report, table, 0.0)
        found = {r[0]: r[1] for r in report.rows}
        errors = table.set_index(["episode", "start", "model", "method"]).end_error
        for a, b in (("newell_jump", "newell"), ("gradual_push", "newell")):
            medians, logs = [], []
            for episode in episodes.episode:
                each = [[errors[episode, k, m, "lbfgs"] / errors[episode, k, m, "nelder_mead"] for m in (a, b)]
                        for k in range(experiment.RANDOM_STARTS)]
                medians.append(np.median([100.0 * (x - y) for x, y in each]))
                logs.append(np.mean([100.0 * math.log(x / y) for x, y in each]))
            name = f"{a} less {b}, L-BFGS over Nelder-Mead"
            self.assertAlmostEqual(found[name], np.median(medians), places=9)
            self.assertAlmostEqual(found[f"{name}, share of episodes above zero"], np.mean(np.array(medians) > 0))
            self.assertAlmostEqual(found[f"{name}, share of episodes below zero"], np.mean(np.array(medians) < 0))
            self.assertAlmostEqual(found[f"{a} less {b}, 100 times the logarithm of L-BFGS over Nelder-Mead"],
                                   np.mean(logs), places=9)
            lanes = analysis.Report(analysis.Resampler(episodes, ["follower"]))
            analysis.lane_lines(lanes, episodes, table, analysis.with_distances(table, analysis.best_fits(table),
                                                                                self.tables[2]), 0.0)
            by_lane = {r[0]: r for r in lanes.rows}
            for by in ("lanes", "lanes and clusters together"):
                row = by_lane[f"resampled by {by}, {a} less {b}, 100 times the logarithm of L-BFGS over Nelder-Mead"]
                self.assertAlmostEqual(row[1], np.mean(logs), places=9)
                self.assertTrue(row[2] <= row[1] <= row[3])
            # The interval by lanes is that of the lanes drawn alone.
            series = pd.Series(logs, index=episodes.episode)
            row = by_lane[f"resampled by lanes, {a} less {b}, 100 times the logarithm of L-BFGS over Nelder-Mead"]
            np.testing.assert_allclose(row[2:4], analysis.Resampler(episodes, ["lane"]).mean(series)[1:3], atol=1e-9)
            # The medians in the lanes and the interval of the median that draws lanes and clusters together.
            series = pd.Series(medians, index=episodes.episode)
            stem = f"{a} less {b}, L-BFGS over Nelder-Mead in percentage points"
            by_hand = {lane: np.median([m for m, one in zip(medians, episodes.lane) if one == lane])
                       for lane in sorted(set(episodes.lane))}
            for lane, value in by_hand.items():
                self.assertAlmostEqual(by_lane[f"lane {lane}, {stem}"][1], value, places=9)
                self.assertEqual(by_lane[f"lane {lane}, {stem}"][4], sum(episodes.lane == lane))
            both = analysis.Resampler(episodes, ["follower"]).crossed_with(analysis.Resampler(episodes, ["lane"]))
            for by, resampler in (("lanes", both.crossed), ("lanes and clusters together", both)):
                np.testing.assert_allclose(by_lane[f"resampled by {by}, {stem}"][1:4], resampler.median(series)[:3],
                                           atol=1e-9)
            above, below = (sum(side * v > 0.0 for v in by_hand.values()) for side in (1, -1))
            line = next(x for x in lanes.lines if x.startswith(f"  {stem}: "))
            self.assertIn(f"of {len(by_hand)}, {above} above 0 and {below} below -0", line)

    def test_the_shares_at_a_bound(self):
        episodes, runs, box = (t.copy() for t in self.tables)
        row = box[(box.model == "newell") & (box.place == 1)].iloc[0]
        fits = analysis.best_fits(analysis.with_errors(episodes, runs))
        fits.loc[(slice(None), "newell"), "end_p1"] = [row.upper, row.upper, row.lower] + [
            0.5 * (row.lower + row.upper)] * (len(episodes) - 3)
        other = box[(box.model == "gradual_push") & (box.place == 1)].iloc[0]
        fits.loc[(slice(None), "gradual_push"), "end_p1"] = other.lower
        report = analysis.Report(analysis.Resampler(episodes, ["follower"]))
        analysis.bound_lines(report, fits, box)
        found = {r[0]: r[1] for r in report.rows}
        self.assertAlmostEqual(found["newell, parameter 1 (s0), share at its upper bound"], 2 / len(episodes))
        self.assertAlmostEqual(found["newell, parameter 1 (s0), share at its lower bound"], 1 / len(episodes))
        self.assertAlmostEqual(found["gradual_push, parameter 1 (s0), share at its lower bound"], 1.0)
        self.assertAlmostEqual(found["gradual_push, parameter 1 (s0), share at its upper bound"], 0.0)

    def test_the_size_of_no_difference_bounds_the_rounding(self):
        episodes, runs, _ = self.tables
        fits = analysis.best_fits(analysis.with_errors(episodes, runs))
        size = analysis.smallest_difference(fits)
        errors = fits.xs("newell", level="model").end_error
        self.assertAlmostEqual(size, 100.0 * 2.0 ** -20 / errors.median(), places=15)
        speeds = np.random.default_rng(8).uniform(0.0, 30.0, 100000)
        self.assertLessEqual(np.max(np.abs(speeds.astype(np.float32).astype(float) - speeds)), 2.0 ** -20)

    def test_the_differences_from_the_intelligent_driver_model_are_those_of_the_medians(self):
        episodes, runs, _ = self.tables
        table = analysis.with_errors(episodes, runs)
        readings = pd.read_csv(self.root / "report" / "readings.csv").set_index("reading").value
        part = table[table.method == "lbfgs"].groupby(["model", "episode"]).loss.median()
        self.assertAlmostEqual(readings["lbfgs, newell less idm, loss"],
                               np.median(part["newell"] - part[experiment.IDM]), places=9)
        kept = table[(table.method == "lbfgs") & (table.start_zeros.str[2] != "1")]
        kept = kept.groupby(["model", "episode"]).loss.median()["gradual_push"]
        name = "gradual_push less idm, loss of L-BFGS, the rule from the starts without a zero gradient along w"
        self.assertAlmostEqual(readings[name], (kept - part[experiment.IDM]).median(), places=9)

    def test_the_shares_of_episodes_with_a_larger_and_a_smaller_loss(self):
        episodes, runs, _ = self.tables
        table = analysis.with_errors(episodes, runs)
        size = analysis.smallest_difference(analysis.best_fits(table))
        losses = analysis.wide(table, "lbfgs", "loss")
        values = (losses["newell_jump"] - losses["newell"]).groupby(level="episode").median()
        readings = pd.read_csv(self.root / "report" / "readings.csv").set_index("reading").value
        stem = "lbfgs, newell_jump less newell, share of episodes with a "
        self.assertAlmostEqual(readings[stem + "larger loss"], np.mean(values > size), places=12)
        self.assertAlmostEqual(readings[stem + "smaller loss"], np.mean(values < -size), places=12)

    def test_the_starts_do_not_depend_on_the_other_episodes(self):
        (self.root / "few").mkdir()
        (self.root / "few" / "episode_0007.bin").write_bytes((self.root / "episodes" / "episode_0007.bin").read_bytes())
        (self.root / "few.txt").write_text("7\n", encoding="ascii", newline="\n")
        self.assertEqual(self.experiment("few_out", "few", "few.txt"), 0)
        few, full = (analysis.read(self.root / name)[1] for name in ("few_out", "one"))
        pd.testing.assert_frame_equal(few, full[full.episode == 7].reset_index(drop=True))

    def test_refusals(self):
        self.assertEqual(self.experiment("one"), 2)
        (self.root / "short.txt").write_text("3\n7\n", encoding="ascii", newline="\n")
        # A folder may hold more episodes than the list, and must hold every one that the list names.
        self.assertEqual(self.experiment("short", ids="short.txt"), 0)
        some = analysis.read(self.root / "short")
        self.assertEqual(sorted(some[0].episode), [3, 7])
        whole = self.tables[1][self.tables[1].episode.isin([3, 7])].reset_index(drop=True)
        pd.testing.assert_frame_equal(some[1].reset_index(drop=True), whole)
        (self.root / "more.txt").write_text("3\n7\n99\n", encoding="ascii", newline="\n")
        self.assertEqual(self.experiment("more", ids="more.txt"), 2)
        self.assertFalse((self.root / "more").exists())
        write_episodes(self.root / "fast", start_speed=31.0)
        self.assertEqual(self.experiment("fast_out", "fast"), 2)
        self.assertFalse((self.root / "fast_out").exists())


class ResamplerTests(unittest.TestCase):
    def test_the_resamples_by_two_groupings_together(self):
        episodes = pd.DataFrame([(10 * f + g, f, g) for f in range(6) for g in range(5)],
                                columns=["episode", "follower", "lane"])
        one, two = (analysis.Resampler(episodes, [name]) for name in ("follower", "lane"))
        both = one.crossed_with(two)
        values = pd.Series(np.random.default_rng(3).normal(size=30), index=episodes.episode)
        _, counts = both._of(values)
        for k in (0, 7, 1999):
            made = [one.counts[k, f] * two.counts[-1 - k, g] for f in range(6) for g in range(5)]
            np.testing.assert_array_equal(counts[k], made)
        # With an effect of each follower and of each lane the interval is wider than either one alone.
        effects = np.random.default_rng(4).normal(size=(2, 6))
        values = pd.Series([effects[0, f] + effects[1, g] for f in range(6) for g in range(5)], index=episodes.episode)
        widths = [np.diff(r.mean(values)[1:3])[0] for r in (one, two, both)]
        self.assertGreater(widths[2], max(widths[:2]))
        self.assertEqual(one.mean(values)[0], both.mean(values)[0])

    def test_the_weighted_median_is_the_median_of_the_resample(self):
        rng = np.random.default_rng(5)
        episodes = pd.DataFrame({"episode": np.arange(40), "follower": rng.integers(0, 9, 40), "lane": 1})
        resampler = analysis.Resampler(episodes, ["follower"])
        values = pd.Series(rng.normal(size=40), index=episodes.episode).drop([4, 17])
        code = resampler.code[values.index].to_numpy()
        medians = [np.median(np.repeat(values.to_numpy(), counts[code])) for counts in resampler.counts]
        means = [np.mean(np.repeat(values.to_numpy(), counts[code])) for counts in resampler.counts]
        np.testing.assert_allclose(resampler.median(values)[1:3], np.quantile(medians, [0.025, 0.975]))
        np.testing.assert_allclose(resampler.mean(values)[1:3], np.quantile(means, [0.025, 0.975]))

    def test_coverage_with_clusters(self):
        # Episodes of one cluster share a large part of their value, so an interval that ignored it would be too narrow.
        rng = np.random.default_rng(6)
        inside = []
        kept, analysis.RESAMPLES = analysis.RESAMPLES, 400
        try:
            for _ in range(300):
                follower = np.repeat(np.arange(60), 5)
                episodes = pd.DataFrame({"episode": np.arange(300), "follower": follower})
                values = pd.Series(rng.normal(size=60)[follower] + 0.3 * rng.normal(size=300), index=episodes.episode)
                _, low, high, _ = analysis.Resampler(episodes, ["follower"]).median(values)
                inside.append(low <= 0.0 <= high)
        finally:
            analysis.RESAMPLES = kept
        self.assertGreater(np.mean(inside), 0.9)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        LIBRARIES = [pathlib.Path(sys.argv.pop(1)).resolve() for _ in range(2)]
    outcome = unittest.main(exit=False).result
    sys.exit(0 if outcome.wasSuccessful() else 1)
