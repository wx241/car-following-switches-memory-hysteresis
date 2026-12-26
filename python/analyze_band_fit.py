"""The analysis of the calibration on recorded speeds, from the files of band_fit_experiment.py.

Run it from any folder with
    python -I analyze_band_fit.py --input-dir FOLDER --out-dir FOLDER --cluster-by follower|lane+follower
                                  [--clusters N] [--by-lane] [--data-name TEXT] [--episode-ids FILE]

The speed error of a run is the root of the mean squared difference between the simulated and the recorded speeds, in
m/s. It is exp(f / M) for the objective f over M scored frames. The best fit of a model on an episode is the lowest
speed error at the end of any of its runs, from both methods and all starts. The readings of the run are these.
- The loss of a run is its speed error over that of the best fit, less one, in percent. It is given for each method.
- The loss of the rule with a jump less that of the rule of the same pair without a jump, in percentage points, for the
  same method and start. The main reading is that of L-BFGS. That of the Nelder-Mead method, which uses no gradient,
  shows how much the jump hinders any search. The share of the episodes in which the rule with the jump loses more, and
  the share in which it loses less, are given beside it, and the difference of the means over the starts.
- The loss of each rule without a jump less that of the intelligent driver model, which has no threshold. The starts of
  that model are other points, so this is the difference of the two medians over the starts of an episode.
- The same losses for the best of the 10 starts of each method, and for L-BFGS at the lowest value that a run met, which
  can lie below its end.
- The speed error of L-BFGS over that of the Nelder-Mead method from the same start, less one, in percent. The value of
  a rule with a jump less that of its partner decides whether the jump costs L-BFGS more than the other method. The
  share of episodes on each side and the mean over the starts are given beside it. So is the mean of the same difference
  for 100 times the logarithm of the two speed errors' ratio, which a few large ratios move less. The difference between
  the two rules without a jump is given as a control.
- The share of runs of L-BFGS that start where the gradient along w is exactly zero, and the losses of the others.
- The distance of w from that of the best fit, as a share of the range of w, at the start and at the end of a run, and
  the change between them. The same is given for T1 + w, over the sum of the two ranges, since a follower that never
  comes below the near edge fixes only that sum. The readings are repeated for the episodes whose best fit crosses both
  edges and for those whose best fit has w inside its range.
- The share of the best fits of each model that have a parameter at the lower or the upper bound of its range.
- The speed error of the best fit of each model, and that of each rule over that of the intelligent driver model, less
  one, in percent.

Two runs that reach the same low point differ by a small amount whose sign means nothing. A difference is therefore
compared with a size that follows from the data. The files hold speeds in single precision, and the rounding of a speed
of up to 30 m/s, at most 9.5e-7 m/s, can change a speed error by no more than that. The size is this amount as a share
of the median speed error of the best fits of the first rule, in percent. A smaller difference is none.

A quantity of the runs is reduced to one value for each episode, the median over its starts, or for a yes or no the
share. A reading is the median of these values over the episodes, or the mean of the shares. Its 95 percent interval
comes from 2,000 resamples of whole clusters of episodes, by the percentile method. A cluster holds the episodes of
one follower, or of one follower in one lane. Followers that drove at the same time and place are not independent, so
these intervals may be too narrow. With --by-lane the report also gives the main readings for each lane apart, and the
smallest and the largest of the lanes. For 8 independent lanes that range covers the median of all such lanes with a
probability of 1 - 2 / 2^8, or 99.2 percent. The main readings also get two more intervals there. One comes from 2,000
resamples of whole lanes. The other draws the clusters and the lanes together, and counts an episode as often as its
cluster was drawn times as often as its lane was. It serves where the same followers drive in many lanes, so that an
episode depends on both.

The program checks that the rows are exactly those that the episodes, the models, the methods and the starts give, in
their order, that the starts are those of the seed, that every number is finite, that no run ends above its start, that
the Nelder-Mead method ends at the lowest value it met unless it reached its limit of evaluations, and that L-BFGS
leaves s0, T1 and w of the sudden push at their start bit for bit. With --clusters it checks the number of clusters. A
run that failed is left out and counted. The program writes report.txt, readings.csv and by_episode.csv into the output
folder, which must not exist. The last holds the medians of each episode. The readings are medians of paired
differences, so they are made again only from the table of the runs.

Exit codes: 0 when the report was written and every check holds, 1 when a check failed, which the report names, and 2
for bad arguments or files that cannot be read.
"""
import argparse
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import band_fit_experiment as experiment  # noqa: E402
import bandlib  # noqa: E402
import episode_list  # noqa: E402
import gradlib  # noqa: E402

RESAMPLES = 2000
RESAMPLE_SEED = 2026122502
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
GRADIENT, SIMPLEX = experiment.METHODS
IDM = experiment.IDM
# The rule without a jump and the rule with one.
PAIRS = (("newell", "newell_jump"), ("gradual_push", "sudden_push"))
CLUSTERS = {"follower": ["follower"], "lane+follower": ["lane", "follower"]}
KEY = ["episode", "model", "start"]
PLACES = [f"p{j}" for j in range(1, experiment.WIDTH + 1)]
STARTS = [f"start_{p}" for p in PLACES]
ENDS = [f"end_{p}" for p in PLACES]
FOLLOWER = ["start_beyond", "start_below", "smallest_gap", "frames_beyond", "frames_below"]
# Convention: an end within this share of the range from a bound is counted as an end at the bound.
AT_BOUND = 1e-3
# The largest speed of the rules in m/s, which no recorded follower's start exceeds. It bounds the rounding of a speed.
SPEED_CAP = 30.0


def read(folder):
    folder = pathlib.Path(folder)
    keep = {"keep_default_na": False, "na_values": ["", "nan"], "float_precision": "round_trip"}
    episodes = pd.read_csv(folder / experiment.EPISODES_FILE, **keep)
    runs = pd.read_csv(folder / experiment.RUNS_FILE, dtype={"start_zeros": str, "end_zeros": str}, **keep)
    box = pd.read_csv(folder / experiment.BOX_FILE, **keep)
    for name, table, header in (("episodes", episodes, experiment.EPISODES_HEADER),
                                ("runs", runs, experiment.RUNS_HEADER), ("box", box, experiment.BOX_HEADER)):
        if list(table.columns) != header:
            raise ValueError(f"the table of {name} does not have the expected columns")
    return episodes, runs, box


def expected_starts(episodes, box):
    """The starts that the seed and the ranges give, in the order of the rows, with nothing where there is no fifth
    parameter. A start is moved off a bound as the search moves it."""
    ranges = {m: (part.lower.to_numpy(), part.upper.to_numpy()) for m, part in box.groupby("model")}
    rows = []
    for episode in episodes.episode:
        starts = experiment.starts_of(int(episode), ranges)
        for model in experiment.MODELS:
            lo, hi = ranges[model]
            seen = np.full((experiment.RANDOM_STARTS, experiment.WIDTH), np.nan)
            seen[:, :len(lo)] = gradlib.to_box(lo, hi, gradlib.from_box(lo, hi, starts[model]))
            rows += [seen] * len(experiment.METHODS)
    return np.concatenate(rows)


def checks(episodes, runs, box, ids):
    """The checks that failed, as texts."""
    failed = []
    if ids is not None and tuple(episodes.episode) != tuple(ids):
        failed.append("the episodes are not those of the list")
    if len(episodes) == 0 or not episodes.episode.is_monotonic_increasing or episodes.episode.duplicated().any():
        failed.append("the episodes are not in increasing order")
    if not np.all(np.isfinite(episodes.to_numpy(dtype=float))) or not (episodes.n_frames > 2).all():
        failed.append("a value of an episode is missing or too small")
    expected_box = [(m, j + 1, name) for m in experiment.MODELS for j, name in enumerate(experiment.names(m))]
    if (list(zip(box.model, box.place, box.parameter)) != expected_box
            or not np.all(np.isfinite(box[["lower", "upper"]].to_numpy(dtype=float)))
            or not (box.lower < box.upper).all()):
        failed.append("the table of the ranges is not the expected one")
    if failed:
        return failed
    expected = list(itertools.product(episodes.episode, experiment.MODELS, experiment.METHODS,
                                      range(experiment.RANDOM_STARTS)))
    if list(zip(runs.episode, runs.model, runs.method, runs.start)) != expected:
        return ["the runs are not exactly the expected ones in their order"]
    is_idm = (runs.model == IDM).to_numpy()
    for columns, where, what in ((["start_p5", "end_p5"], is_idm, "a fifth parameter"),
                                 (FOLLOWER, ~is_idm, "a value of the simulated follower")):
        present = runs[columns].notna().to_numpy()
        if not np.array_equal(present.all(axis=1), where) or not np.array_equal(present.any(axis=1), where):
            failed.append(f"{what} is missing or stands where there is none")
    for column in ("start_zeros", "end_zeros"):
        digits = runs[column].fillna("")
        if not (digits.str.fullmatch("[01]+") & (digits.str.len() == np.where(is_idm, 5, 4))).all():
            failed.append(f"{column} does not hold one digit for each parameter")
    if not np.allclose(runs[STARTS].to_numpy(dtype=float), expected_starts(episodes, box), rtol=1e-12, atol=0.0,
                       equal_nan=True):
        failed.append("the starts are not those of the seed")
    for column in ("capped", "line_search", "failed"):
        if not runs[column].isin([0, 1]).all():
            failed.append(f"the flag {column} is not 0 or 1")
    good = runs[runs.failed == 0]
    always = STARTS[:4] + ENDS[:4] + ["start_objective", "end_objective", "evaluations", "lowest_met", "end_gradient"]
    if len(good) == 0 or not np.all(np.isfinite(good[always].to_numpy(dtype=float))):
        failed.append("a number of a run that did not fail is not finite")
    for place in range(1, experiment.WIDTH + 1):
        limits = box[box.place == place].set_index("model")
        some = runs[runs.model.isin(limits.index)]
        low, high = some.model.map(limits.lower), some.model.map(limits.upper)
        if not ((some[f"end_p{place}"] >= low) & (some[f"end_p{place}"] <= high)).all():
            failed.append(f"a value of end_p{place} is outside its range")
    first, second = (runs[runs.method == m].set_index(KEY)[STARTS + ["start_objective", "start_zeros"]]
                     for m in experiment.METHODS)
    if not first.equals(second):
        failed.append("the two methods do not share their starts")
    rules = runs[~is_idm]
    frames = rules.episode.map(episodes.set_index("episode").n_frames)
    for when in (["start_beyond", "start_below"], ["frames_beyond", "frames_below"]):
        if not ((rules[when] >= 0).all(axis=1) & (rules[when].sum(axis=1) <= frames)).all():
            failed.append(f"{' and '.join(when)} do not fit into the frames")
    if not (good.evaluations > 0).all() or not (good.end_objective <= good.start_objective).all():
        failed.append("a run made no evaluation or ends above its start")
    # At its limit of evaluations the method returns without the last points that it tried.
    simplex = good[(good.method == SIMPLEX) & (good.capped == 0)]
    if not (simplex.end_objective == simplex.lowest_met).all():
        failed.append("a run of the Nelder-Mead method does not end at the lowest value it met")
    if not (good.lowest_met <= good.end_objective).all():
        failed.append("a run ends below the lowest value it met")
    sudden = runs[(runs.model == "sudden_push") & (runs.method == GRADIENT)]
    if not np.array_equal(sudden[STARTS[:3]].to_numpy(), sudden[ENDS[:3]].to_numpy()):
        failed.append("L-BFGS moved s0, T1 or w of the sudden push")
    return failed


class Resampler:
    """The resamples of whole clusters: for each resample, how often each episode is counted."""

    def __init__(self, episodes, columns):
        self.code = pd.Series(episodes.groupby(columns, sort=True).ngroup().to_numpy(), index=episodes.episode)
        self.clusters = int(self.code.max()) + 1
        rng = np.random.default_rng(RESAMPLE_SEED)
        self.counts = rng.multinomial(self.clusters, np.full(self.clusters, 1.0 / self.clusters), size=RESAMPLES)
        self.crossed = None

    def crossed_with(self, other):
        """The resamples that draw the clusters of this one and those of another together."""
        both = object.__new__(Resampler)
        both.code, both.clusters, both.counts, both.crossed = self.code, self.clusters, self.counts, other
        return both

    def _of(self, values):
        # An episode that is not known raises a KeyError here.
        counts = self.counts[:, self.code.loc[values.index].to_numpy()]
        if self.crossed is not None:
            # The rows are drawn from one seed, so the other's are taken in reverse to be independent of these.
            counts = counts * self.crossed.counts[::-1, self.crossed.code.loc[values.index].to_numpy()]
        return values.to_numpy(dtype=float), counts

    def median(self, values):
        """The median of the values, a series by episode, its interval, and the number of episodes."""
        values = values.dropna()
        if len(values) == 0:
            return np.nan, np.nan, np.nan, 0
        x, weights = self._of(values)
        order = np.argsort(x, kind="stable")
        x, total = x[order], np.cumsum(weights[:, order], axis=1)
        total = total[total[:, -1] > 0]
        n = total[:, -1:]
        # The two middle values of a resample are the ones of rank (n + 1) // 2 and n // 2 + 1.
        low = np.argmax(total >= (n + 1) // 2, axis=1)
        high = np.argmax(total >= n // 2 + 1, axis=1)
        return (float(np.median(x)), *self._interval(0.5 * (x[low] + x[high])), len(x))

    def mean(self, values):
        values = values.dropna()
        if len(values) == 0:
            return np.nan, np.nan, np.nan, 0
        x, weights = self._of(values)
        total = weights.sum(axis=1)
        made = total > 0
        return (float(np.mean(x)), *self._interval(weights[made] @ x / total[made]), len(x))

    @staticmethod
    def _interval(statistics):
        return tuple(float(v) for v in np.quantile(statistics, [0.025, 0.975]))


class Report:
    def __init__(self, resampler):
        self.lines, self.rows, self.resampler = [], [], resampler

    def line(self, line=""):
        self.lines.append(line)

    def title(self, line):
        self.lines += ["", line]

    def reading(self, what, values, unit=""):
        value, low, high, n = self.resampler.median(values)
        self.rows.append((what, value, low, high, n))
        self.line(f"  {what}: " + (f"{value:.5g}{unit} [{low:.5g}, {high:.5g}], {n} episodes" if n else "no episode"))

    def share(self, what, values):
        value, low, high, n = self.resampler.mean(values.astype(float))
        self.rows.append((what, value, low, high, n))
        self.line(f"  {what}: " + (f"{value:.5g} [{low:.5g}, {high:.5g}], mean of {n} episodes" if n
                                   else "no episode"))

    def spread(self, what, values, unit=""):
        """The quantiles of the episodes' values."""
        x = values.dropna().to_numpy()
        if len(x) == 0:
            return
        found = np.quantile(x, QUANTILES)
        for q, value in zip(QUANTILES, found):
            self.rows.append((f"{what}, quantile {q:g} of the episodes", value, np.nan, np.nan, len(x)))
        self.line(f"  {what}, quantiles {', '.join(f'{q:g}' for q in QUANTILES)} of the episodes: "
                  + ", ".join(f"{v:.4g}" for v in found) + unit)

    def both(self, what, values, unit=""):
        self.reading(what, values, unit)
        self.spread(what, values, unit)


def excess(first, second):
    """How much larger the first error is than the second, in percent."""
    return 100.0 * (first / second - 1.0)


def with_errors(episodes, runs):
    """The runs that did not fail, with their speed errors in m/s and their losses in percent."""
    table = runs[runs.failed == 0].merge(episodes[["episode", "n_frames"]], on="episode", validate="many_to_one")
    scored = table.n_frames - experiment.FIRST_SCORED_FRAME
    for name, column in (("start_error", "start_objective"), ("end_error", "end_objective"),
                         ("lowest_error", "lowest_met")):
        table[name] = np.exp(table[column] / scored)
    lowest = table.groupby(["episode", "model"]).end_error.transform("min")
    table["loss"] = excess(table.end_error, lowest)
    table["loss_at_lowest_met"] = excess(table.lowest_error, lowest)
    return table


def best_fits(table):
    """The run with the lowest end of each episode and model, over both methods and all starts."""
    ordered = table.sort_values("end_objective", kind="stable")
    return ordered.drop_duplicates(["episode", "model"]).set_index(["episode", "model"]).sort_index()


def wide(table, method, column):
    """One column for each model, one row for each episode and start, for the runs of one method."""
    part = table[table.method == method]
    return part.pivot(index=["episode", "start"], columns="model", values=column).reindex(columns=experiment.MODELS)


def by_episode(values):
    return values.groupby(level="episode").median()


def with_distances(table, fits, box):
    """The runs of the rules with the distances of w and of T1 + w from the best fit, as shares of their ranges."""
    rules = table[table.model != IDM].copy()
    at = pd.MultiIndex.from_frame(rules[["episode", "model"]])
    ranges = box[box.model == bandlib.RULES[0]].set_index("place")
    span = ranges.upper - ranges.lower
    t1, w = (fits[f"end_p{j}"].reindex(at).to_numpy() for j in (2, 3))
    for when in ("start", "end"):
        rules[f"w_{when}"] = np.abs(rules[f"{when}_p3"] - w) / span[3]
        rules[f"sum_{when}"] = np.abs(rules[f"{when}_p2"] + rules[f"{when}_p3"] - t1 - w) / (span[2] + span[3])
    for name in ("w", "sum"):
        rules[f"{name}_change"] = rules[f"{name}_end"] - rules[f"{name}_start"]
    return rules


def differences(losses):
    """The loss of each rule with a jump less that of its partner, by name, from one column for each model."""
    return {f"{jump} less {smooth}": losses[jump] - losses[smooth] for smooth, jump in PAIRS}


def of_the_methods(values):
    """The differences of each pair, and as a control that between the two rules without a jump."""
    first, second = (smooth for smooth, _ in PAIRS)
    return differences(values) | {f"{second} less {first}": values[second] - values[first]}


def logs_of_the_methods(table):
    """100 times the logarithm of the speed error of L-BFGS over that of the Nelder-Mead method."""
    return 100.0 * np.log(wide(table, GRADIENT, "end_error") / wide(table, SIMPLEX, "end_error"))


def against_idm(medians):
    """The value of each rule without a jump less that of the intelligent driver model, by name, from the values of the
    episodes. The starts of that model are other points, so runs are not paired by their start."""
    return {f"{smooth} less {IDM}": medians[smooth] - medians[IDM] for smooth, _ in PAIRS}


def smallest_difference(fits):
    """The largest change of a speed error that the rounding of the recorded speeds can make, in percent of the median
    speed error of the best fits of the first rule."""
    rounding = 0.5 * float(np.spacing(np.float32(np.nextafter(np.float32(SPEED_CAP), np.float32(0.0)))))
    return 100.0 * rounding / float(fits.xs(bandlib.RULES[0], level="model").end_error.median())


def loss_lines(report, table, size):
    points = " percentage points"
    for method, about in ((GRADIENT, "The main reading: the loss of L-BFGS, which follows the gradient"),
                          (SIMPLEX, "The loss of the Nelder-Mead method, which uses no gradient")):
        report.title(about)
        losses = wide(table, method, "loss")
        for model in experiment.MODELS:
            report.both(f"{method}, {model}, loss", by_episode(losses[model]), " percent")
        for name, values in differences(losses).items():
            report.both(f"{method}, {name}, loss", by_episode(values), points)
            report.share(f"{method}, {name}, share of episodes with a larger loss", by_episode(values) > size)
            report.share(f"{method}, {name}, share of episodes with a smaller loss", by_episode(values) < -size)
            report.both(f"{method}, {name}, mean loss over the starts", values.groupby(level="episode").mean(), points)
        for name, values in against_idm(losses.groupby(level="episode").median()).items():
            report.both(f"{method}, {name}, loss", values, points)
        report.title(f"The loss of the best of the starts, {method}")
        lowest = losses.groupby(level="episode").min()
        for model in experiment.MODELS:
            report.both(f"{method}, {model}, loss of the best start", lowest[model], " percent")
        for name, values in (differences(lowest) | against_idm(lowest)).items():
            report.both(f"{method}, {name}, loss of the best start", values, points)
    report.title("The loss of L-BFGS at the lowest value that a run met")
    losses = wide(table, GRADIENT, "loss_at_lowest_met")
    for model in experiment.MODELS:
        report.reading(f"{model}, loss at the lowest value met", by_episode(losses[model]), " percent")
    for name, values in differences(losses).items():
        report.reading(f"{name}, loss at the lowest value met", by_episode(values), points)
    for name, values in against_idm(losses.groupby(level="episode").median()).items():
        report.reading(f"{name}, loss at the lowest value met", values, points)
    report.title("The speed error of L-BFGS over that of the Nelder-Mead method from the same start")
    ratio = excess(wide(table, GRADIENT, "end_error"), wide(table, SIMPLEX, "end_error"))
    for model in experiment.MODELS:
        report.both(f"{model}, L-BFGS over Nelder-Mead", by_episode(ratio[model]), " percent")
    of_logs = of_the_methods(logs_of_the_methods(table))
    for name, values in of_the_methods(ratio).items():
        report.both(f"{name}, L-BFGS over Nelder-Mead", by_episode(values), points)
        report.share(f"{name}, L-BFGS over Nelder-Mead, share of episodes above zero", by_episode(values) > size)
        report.share(f"{name}, L-BFGS over Nelder-Mead, share of episodes below zero", by_episode(values) < -size)
        report.both(f"{name}, L-BFGS over Nelder-Mead, mean over the starts",
                    values.groupby(level="episode").mean(), points)
        report.share(f"{name}, 100 times the logarithm of L-BFGS over Nelder-Mead",
                     of_logs[name].groupby(level="episode").mean())


def zero_lines(report, table):
    report.title("The runs of L-BFGS that start where a gradient is exactly zero")
    part = table[(table.method == GRADIENT) & (table.model != IDM)].copy()
    part["zero_w"] = part.start_zeros.str[bandlib.W] == "1"
    part["zero_w_end"] = part.end_zeros.str[bandlib.W] == "1"
    part["never_beyond"] = part.start_beyond == 0
    part["never_out"] = (part.start_beyond == 0) & (part.start_below == 0)
    for rule in bandlib.RULES:
        mine = part[part.model == rule]
        groups = mine.groupby("episode")
        report.share(f"{rule}, share of starts with a zero gradient along w", groups.zero_w.mean())
        report.share(f"{rule}, share of ends with a zero gradient along w", groups.zero_w_end.mean())
        report.share(f"{rule}, share of starts whose follower never goes beyond the far edge",
                     groups.never_beyond.mean())
        report.share(f"{rule}, share of starts whose follower never leaves the band", groups.never_out.mean())
        for zero, what in ((True, "with"), (False, "without")):
            report.reading(f"{rule}, loss of L-BFGS from the starts {what} a zero gradient along w",
                           mine[mine.zero_w == zero].groupby("episode").loss.median(), " percent")
    losses = wide(part[~part.zero_w], GRADIENT, "loss")
    smooth, jump = PAIRS[0]
    report.reading(f"{jump} less {smooth}, loss of L-BFGS from the starts without a zero gradient along w in either",
                   by_episode((losses[jump] - losses[smooth]).dropna()), " percentage points")
    others = wide(table, GRADIENT, "loss")[IDM].groupby(level="episode").median()
    for rule, _ in PAIRS:
        report.reading(f"{rule} less {IDM}, loss of L-BFGS, the rule from the starts without a zero gradient along w",
                       losses[rule].groupby(level="episode").median() - others, " percentage points")


def width_lines(report, away, fits, box):
    limits = box[box.place == bandlib.W + 1].set_index("model")
    report.title("The best fit of each rule")
    crosses, inside = {}, {}
    for rule in bandlib.RULES:
        fit = fits.xs(rule, level="model")
        low, high = limits.lower[rule], limits.upper[rule]
        margin = AT_BOUND * (high - low)
        w = fit[f"end_p{bandlib.W + 1}"]
        beyond, below = fit.frames_beyond > 0, fit.frames_below > 0
        crosses[rule], inside[rule] = beyond & below, (w > low + margin) & (w < high - margin)
        report.spread(f"{rule}, w of the best fit", w, " s")
        for what, values in (("w at its lower bound", w <= low + margin), ("w at its upper bound", w >= high - margin),
                             ("a follower that crosses both edges", beyond & below),
                             ("a follower that crosses only the far edge", beyond & ~below),
                             ("a follower that crosses only the near edge", ~beyond & below),
                             ("a follower that stays in the band", ~beyond & ~below),
                             ("a follower that meets the leader", fit.smallest_gap <= 0.0),
                             ("an end of L-BFGS", fit.method == GRADIENT)):
            report.share(f"{rule}, share of best fits with {what}", values)
    report.title("The distance of w and of T1 + w from the best fit of the same rule")
    for rule in bandlib.RULES:
        everywhere = pd.Series(True, index=crosses[rule].index)
        for where, chosen in (("", everywhere), (", best fit crosses both edges", crosses[rule]),
                              (", best fit has w inside its range", inside[rule])):
            for method in experiment.METHODS:
                part = away[(away.model == rule) & (away.method == method) & away.episode.map(chosen)]
                groups = part.groupby("episode")
                for name, what in (("w", "w"), ("sum", "T1 + w")):
                    for when, words in (("start", "distance at the start"), ("end", "distance at the end"),
                                        ("change", "change of the distance within a run")):
                        report.reading(f"{rule}, {method}, {what}, {words}{where}", groups[f"{name}_{when}"].median())


def bound_lines(report, fits, box):
    report.title("The best fits with a parameter at a bound of its range")
    for model in experiment.MODELS:
        fit = fits.xs(model, level="model")
        for row in box[box.model == model].itertuples():
            margin = AT_BOUND * (row.upper - row.lower)
            end = fit[f"end_p{row.place}"]
            for side, values in (("lower", end <= row.lower + margin), ("upper", end >= row.upper - margin)):
                report.share(f"{model}, parameter {row.place} ({row.parameter}), share at its {side} bound", values)


def realism_lines(report, table, fits):
    report.title("The speed error")
    for model in experiment.MODELS:
        part = table[table.model == model]
        for method in experiment.METHODS:
            groups = part[part.method == method].groupby("episode")
            report.reading(f"{model}, {method}, speed error at the start", groups.start_error.median(), " m/s")
            report.reading(f"{model}, {method}, speed error at the end", groups.end_error.median(), " m/s")
        report.reading(f"{model}, speed error of the best fit", fits.xs(model, level="model").end_error, " m/s")
    errors = fits.end_error.unstack("model")
    for rule in bandlib.RULES:
        report.both(f"{rule} over the intelligent driver model, speed error of the best fit",
                    excess(errors[rule], errors[IDM]), " percent")


def count_lines(report, runs):
    report.title("The runs by how they ended")
    for (model, method), part in runs.groupby(["model", "method"], sort=False):
        lower = (part.end_objective - part.lowest_met).where(part.failed == 0)
        report.line(f"  {model}, {method}: {len(part)} runs, {int(part.line_search.sum())} found no lower point, "
                    f"{int(part.capped.sum())} reached the limit, {int(part.failed.sum())} failed, "
                    f"{int((lower > 0).sum())} met a lower value than their end, by at most {lower.max():.3g} nats, "
                    f"{int((part.smallest_gap <= 0).sum())} ended with a follower that meets the leader")
        groups = part[part.failed == 0].groupby("episode")
        report.reading(f"{model}, {method}, evaluations", groups.evaluations.median())
        report.reading(f"{model}, {method}, largest component of the gradient at the end",
                       groups.end_gradient.median())


def lane_lines(report, episodes, table, away, size):
    whole_lanes = Resampler(episodes, ["lane"])
    together = report.resampler.crossed_with(whole_lanes)
    report.title("The main readings in each lane, medians over its episodes")
    lane = episodes.set_index("episode").lane
    values = {}
    for method in experiment.METHODS:
        losses = wide(table, method, "loss")
        made = {name: by_episode(difference) for name, difference in differences(losses).items()}
        for name, difference in (made | against_idm(losses.groupby(level="episode").median())).items():
            values[f"{method}, {name}, loss in percentage points"] = difference
    losses = wide(table, GRADIENT, "loss")
    ratio = excess(wide(table, GRADIENT, "end_error"), wide(table, SIMPLEX, "end_error"))
    for name, difference in of_the_methods(ratio).items():
        values[f"{name}, L-BFGS over Nelder-Mead in percentage points"] = by_episode(difference)
    for name, difference in of_the_methods(logs_of_the_methods(table)).items():
        series = difference.groupby(level="episode").mean()
        for by, resampler in (("lanes", whole_lanes), ("lanes and clusters together", together)):
            value, low, high, n = resampler.mean(series)
            what = f"resampled by {by}, {name}, 100 times the logarithm of L-BFGS over Nelder-Mead"
            report.rows.append((what, value, low, high, n))
            report.line(f"  {what}: {value:.5g} [{low:.5g}, {high:.5g}], mean of {n} episodes")
    for model in experiment.MODELS:
        values[f"{GRADIENT}, {model}, loss in percent"] = by_episode(losses[model])
    for rule in bandlib.RULES:
        groups = away[(away.model == rule) & (away.method == GRADIENT)].groupby("episode")
        values[f"{GRADIENT}, {rule}, change of the distance of w within a run"] = groups.w_change.median()
    numbers = sorted(lane.unique())
    report.line("  episodes in lanes " + ", ".join(f"{n}: {int((lane == n).sum())}" for n in numbers))
    for name, series in values.items():
        medians = series.groupby(lane.reindex(series.index)).median().reindex(numbers)
        for number, value in medians.items():
            report.rows.append((f"lane {number}, {name}", value, np.nan, np.nan, int((lane == number).sum())))
        report.rows.append((f"smallest and largest of the lanes, {name}", medians.median(), medians.min(),
                            medians.max(), len(series)))
        for by, resampler in (("lanes", whole_lanes), ("lanes and clusters together", together)):
            value, low, high, n = resampler.median(series)
            report.rows.append((f"resampled by {by}, {name}", value, low, high, n))
            report.line(f"  {name}, resampled by {by}: {value:.5g} [{low:.5g}, {high:.5g}], {n} episodes")
        report.line(f"  {name}: " + ", ".join(f"{v:.4g}" for v in medians)
                    + f"; from {medians.min():.4g} to {medians.max():.4g}"
                    + (f"; of {int(medians.notna().sum())}, {int((medians > size).sum())} above {size:.2g} and "
                       f"{int((medians < -size).sum())} below -{size:.2g}" if "percent" in name else ""))


def episode_table(episodes, table, away, fits):
    """The values of each episode and model from which the readings are made."""
    groups = {m: table[table.method == m].groupby(["episode", "model"]) for m in experiment.METHODS}
    moved = away[away.method == GRADIENT].groupby(["episode", "model"])
    out = pd.DataFrame({
        "best_method": fits.method, "best_error": fits.end_error, "best_w": fits.end_p3.where(
            fits.index.get_level_values("model") != IDM),
        "best_frames_beyond": fits.frames_beyond, "best_frames_below": fits.frames_below,
        **{f"{m}_loss": g.loss.median() for m, g in groups.items()},
        **{f"{m}_loss_best_start": g.loss.min() for m, g in groups.items()},
        "w_distance_start": moved.w_start.median(), "w_distance_end": moved.w_end.median(),
        "w_distance_change": moved.w_change.median()})
    ratio = excess(wide(table, GRADIENT, "end_error"), wide(table, SIMPLEX, "end_error"))
    out["lbfgs_over_nelder_mead"] = by_episode(ratio).stack().reindex(out.index)
    order = pd.MultiIndex.from_product([episodes.episode, experiment.MODELS], names=["episode", "model"])
    return out.reindex(order).reset_index()


def build(episodes, runs, box, ids, cluster_by, clusters, by_lane, data_name=None):
    """The report, the checks that failed and the table of the episodes, which is missing after a failed check."""
    failed = checks(episodes, runs, box, ids)
    resampler = None if failed else Resampler(episodes, CLUSTERS[cluster_by])
    if resampler is not None and clusters is not None and resampler.clusters != clusters:
        failed.append(f"the episodes make {resampler.clusters} clusters and not {clusters}")
    report = Report(resampler)
    report.line("The calibration of the rules with hysteresis on recorded speeds" + (f", {data_name}" if data_name
                                                                                     else ""))
    if failed:
        report.line("Checks: FAILED: " + "; ".join(failed))
        return report, failed, None
    report.line("Checks: all hold")
    report.line(f"numpy {np.__version__}, pandas {pd.__version__}")
    report.line(f"{len(episodes)} episodes in {resampler.clusters} clusters by {cluster_by}. {RESAMPLES} resamples of "
                f"the clusters, seed {RESAMPLE_SEED}.")
    report.line("A reading is a median over the episodes with its 95 percent interval, unless it says mean.")
    report.line("Followers that drove at the same time and place are not independent, so the intervals may be too "
                "narrow.")
    table = with_errors(episodes, runs)
    fits = best_fits(table)
    size = smallest_difference(fits)
    report.rows.append(("the size below which a difference of losses is none", size, np.nan, np.nan, len(episodes)))
    report.line(f"The rounding of the recorded speeds can change a speed error by {size:.2g} percent. A smaller "
                "difference of losses is none.")
    away = with_distances(table, fits, box)
    loss_lines(report, table, size)
    zero_lines(report, table)
    width_lines(report, away, fits, box)
    bound_lines(report, fits, box)
    realism_lines(report, table, fits)
    count_lines(report, runs)
    if by_lane:
        lane_lines(report, episodes, table, away, size)
    return report, failed, episode_table(episodes, table, away, fits)


def main(argv=None):
    parser = argparse.ArgumentParser(description="The analysis of the calibration on recorded speeds.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cluster-by", required=True, choices=sorted(CLUSTERS))
    parser.add_argument("--clusters", type=int, help="the number of clusters that the episodes must make")
    parser.add_argument("--by-lane", action="store_true")
    parser.add_argument("--data-name", help="the data set in words, for the title of the report")
    parser.add_argument("--episode-ids")
    args = parser.parse_args(argv)
    out = pathlib.Path(args.out_dir).resolve()
    if out.exists():
        print(f"{out} already exists. Nothing was written.", file=sys.stderr)
        return 2
    try:
        ids = episode_list.check_ids_read(args.episode_ids, args.input_dir) if args.episode_ids else None
        tables = read(args.input_dir)
    except (episode_list.ListError, ValueError, OSError) as error:
        print(f"{error}. Nothing was written.", file=sys.stderr)
        return 2
    report, failed, episode_values = build(*tables, ids, args.cluster_by, args.clusters, args.by_lane,
                                           args.data_name)
    out.mkdir(parents=True)
    (out / "report.txt").write_text("\n".join(report.lines) + "\n", encoding="ascii", newline="\n")
    readings = pd.DataFrame(report.rows, columns=["reading", "value", "lower", "upper", "episodes"])
    readings.to_csv(out / "readings.csv", index=False, lineterminator="\n")
    if episode_values is not None:
        episode_values.to_csv(out / "by_episode.csv", index=False, lineterminator="\n")
    print(report.lines[1])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
