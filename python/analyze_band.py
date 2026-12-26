"""The analysis of the experiment on hysteresis and learning by gradient, from the files of band_experiment.py.

Run it from any folder with
    python -I analyze_band.py --input-dir FOLDER --out-dir FOLDER [--episode-ids FILE]

The error of a parameter is the distance from its true value, as a share of the parameter's range. For T1 + w it is the
distance of the sums over the sum of the two ranges. A quantity of the runs is reduced in two steps. Each recorded
episode gives one value, the median, or for a yes or no the share, over its runs from random starts. The report gives
the median of the medians over the recorded episodes with the 95 percent interval from their ranks, and the mean of the
shares with the 95 percent interval of the normal approximation. For the share of the sets of true values whose best
random start fits as well as the truth, an episode's value is the share of its sets. The intervals treat the recorded episodes as
independent; episodes that share a vehicle make them too narrow. The runs from the true values are reduced in the same
way and are reported apart. They show what the noise allows only in the rules without a jump. With jumps the search
mostly stops where it began, so the report counts how these runs ended.

The program checks that the rows of every file are exactly those that the list of episodes and the constants of the
experiment give, in their order, that the rules share what they must share, that every number is finite, and that the
sudden push leaves s0, T1 and w at their start bit for bit under L-BFGS. A failed run is counted and left out of the
errors. It writes report.txt and readings.csv into the output folder, which must not exist. With --episode-ids it also
checks the identifiers.

Exit codes: 0 when the report was written and every check holds, 1 when a check failed, which the report names, and 2
for bad arguments or files that cannot be read.
"""
import argparse
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.stats

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import band_experiment as experiment  # noqa: E402
import bandlib  # noqa: E402
import episode_list  # noqa: E402

KEY = ["episode", "set", "rule"]
PLACES = [1, 2, 3, 4]
PAIRS = (("newell", "newell_jump"), ("gradual_push", "sudden_push"))
CLASSES = ("both edges", "far edge only", "near edge only", "neither edge")
# Convention: an end within this share of the range from a bound is counted as an end at the bound.
AT_BOUND = 1e-3


def median_interval(values):
    """The median, the 95 percent interval from the ranks, and the number of values. The interval is the narrowest
    symmetric pair of ranks whose coverage is at least 95 percent; with fewer than six values there is none."""
    x = np.sort(np.asarray(values, dtype=float))
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    k = int(scipy.stats.binom.ppf(0.025, n, 0.5))
    if scipy.stats.binom.cdf(k - 1, n, 0.5) > 0.025:
        k -= 1
    if k < 1:
        return float(np.median(x)), np.nan, np.nan, n
    return float(np.median(x)), float(x[k - 1]), float(x[n - k]), n


def read(folder):
    folder = pathlib.Path(folder)
    keep = {"keep_default_na": False, "na_values": ["", "nan"], "float_precision": "round_trip"}
    truth = pd.read_csv(folder / experiment.TRUTH_FILE, **keep)
    runs = pd.read_csv(folder / experiment.RUNS_FILE, dtype={"start": str}, **keep)
    slopes = pd.read_csv(folder / experiment.SLOPES_FILE, **keep)
    loops = pd.read_csv(folder / experiment.LOOPS_FILE, **keep)
    box = pd.read_csv(folder / experiment.BOX_FILE, **keep)
    for name, table, header in (("truth", truth, experiment.TRUTH_HEADER), ("runs", runs, experiment.RUNS_HEADER),
                                ("slopes", slopes, experiment.SLOPES_HEADER),
                                ("loops", loops, experiment.LOOPS_HEADER)):
        if list(table.columns) != header:
            raise ValueError(f"the table of {name} does not have the expected columns")
    return truth, runs, slopes, loops, box


def class_of(truth):
    beyond, below = truth.frames_beyond > 0, truth.frames_below > 0
    return np.select([beyond & below, beyond, below], CLASSES[:3], CLASSES[3])


def with_errors(truth, runs, box):
    """The runs with the errors at the start and the end, as shares of the range, and the objective less the truth's."""
    entering = truth[truth.status == experiment.ENTERS].copy()
    entering["edges"] = class_of(entering)
    table = runs.merge(entering[KEY + ["p1", "p2", "p3", "p4", "objective_at_truth", "edges"]], on=KEY,
                       validate="many_to_one")
    limits = box.set_index(["rule", "place"])
    lower = {j: table.rule.map(limits.lower.xs(j, level="place")) for j in PLACES}
    span = {j: table.rule.map((limits.upper - limits.lower).xs(j, level="place")) for j in PLACES}
    for side in ("start", "end"):
        for j in PLACES:
            table[f"{side}_error_{j}"] = (table[f"{side}_p{j}"] - table[f"p{j}"]).abs() / span[j]
        table[f"{side}_error_sum"] = ((table[f"{side}_p2"] + table[f"{side}_p3"] - table.p2 - table.p3).abs()
                                      / (span[2] + span[3]))
    for side, name in (("start", "began_at_bound"), ("end", "at_bound")):
        places = [(table[f"{side}_p{j}"] - lower[j]) / span[j] for j in PLACES]
        table[name] = np.logical_or.reduce([(x < AT_BOUND) | (x > 1.0 - AT_BOUND) for x in places])
    table["above_truth"] = table.end_objective - table.objective_at_truth
    table["reaches_truth"] = table.above_truth <= 0.0
    table["met_truth"] = table.lowest_met <= table.objective_at_truth
    for q in PLACES + ["sum"]:
        table[f"change_{q}"] = table[f"end_error_{q}"] - table[f"start_error_{q}"]
    return table


def rows_are(table, columns, expected):
    """Whether the key columns of a table hold exactly the expected rows, in their order."""
    return list(table[columns].itertuples(index=False, name=None)) == list(expected)


def shared(table, by, columns):
    """Whether each of the columns has one value within every group."""
    return bool((table.groupby(by)[columns].nunique(dropna=False) == 1).all().all())


def finite(table, columns):
    return bool(np.isfinite(table[columns].to_numpy(dtype=float)).all())


def checks(truth, runs, slopes, loops, box, ids):
    """The names of the checks that fail. Without a list, the episodes are those of the table of the truth."""
    failed = []

    def check(holds, text):
        if not holds:
            failed.append(text)

    episodes = list(ids) if ids is not None else sorted(truth.episode.unique().tolist())
    points = [f"p{j}" for j in PLACES]
    starts = [str(s) for s in range(experiment.RANDOM_STARTS)] + [experiment.TRUTH_START]
    entering = truth[truth.status == experiment.ENTERS]
    sets = list(entering[KEY].itertuples(index=False, name=None))
    check(rows_are(truth, KEY, itertools.product(episodes, range(experiment.SETS_PER_EPISODE), bandlib.RULES)),
          "the rows of the truth are not those expected")
    check(truth.status.isin([experiment.ENTERS, experiment.LEFT_OUT_COLLISION, experiment.LEFT_OUT_SPEED]).all()
          and shared(truth, ["episode", "set"], ["status", "draws"]),
          "a set of true values has an unknown status, or the rules differ in the status or the draws")
    check(rows_are(runs, KEY + ["method", "start"],
                   ((*key, method, start) for key in sets for method in experiment.METHODS for start in starts)),
          "the rows of the runs are not those expected")
    check(rows_are(slopes, ["episode", "rule", "point", "parameter", "window"],
                   ((episode, rule, *rest) for episode, number, rule in sets if number == 0
                    for rest in itertools.product(range(experiment.SLOPE_POINTS), PLACES, experiment.WINDOWS))),
          "the rows of the slope test are not those expected")
    check(rows_are(loops, ["loop_set", "rule", "period", "step"],
                   itertools.product(range(experiment.LOOP_SETS), bandlib.RULES, experiment.LOOP_PERIODS,
                                     experiment.LOOP_STEPS)),
          "the rows of the loops are not those expected")
    check(rows_are(box, ["rule", "place", "parameter"],
                   ((rule, j, name) for rule in bandlib.RULES for j, name in enumerate(bandlib.names(rule), 1))),
          "the rows of the ranges are not those expected")
    check(shared(entering, ["episode", "set"], points[:3])
          and shared(runs, ["episode", "set", "start"], [f"start_{p}" for p in points[:3]]),
          "the rules do not share the true values or the starts of s0, T1 and w")
    good = runs[runs.failed == 0]
    check(finite(entering, points + ["smallest_gap", "objective_at_truth"])
          and finite(runs, [f"start_{p}" for p in points])
          and finite(good, [f"end_{p}" for p in points] + ["end_objective"])
          and finite(slopes, ["from", "to", "change", "integral_11", "integral_21", "largest_gradient"])
          and finite(loops, ["ratio"]) and finite(box, ["lower", "upper"]),
          "a number that must be finite is not")
    sudden = runs[(runs.rule == "sudden_push") & (runs.method == "lbfgs")]
    check(all((sudden[f"start_{p}"] == sudden[f"end_{p}"]).all() for p in points[:3]),
          "L-BFGS moved s0, T1 or w of the sudden push")
    zero = slopes[(slopes.rule == "sudden_push") & (slopes.parameter <= 3)]
    check((zero.largest_gradient == 0.0).all(),
          "the sudden push has a gradient along s0, T1 or w that is not zero")
    return failed


class Report:
    """The lines of the report and the rows of the table of readings."""

    def __init__(self):
        self.lines, self.rows = [], []

    def line(self, text=""):
        self.lines.append(text)

    def reading(self, what, values, unit=""):
        middle, low, high, n = median_interval(values)
        self.rows.append((what, middle, low, high, n))
        self.line(f"  {what}: {middle:.5g} [{low:.5g}, {high:.5g}]{unit}, {n} episodes")

    def share(self, what, values):
        """The mean of one share per episode, with the interval of the normal approximation."""
        x = np.asarray(values, dtype=float)
        n = len(x)
        half = 1.959964 * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        mean = x.mean() if n else np.nan
        self.rows.append((what, mean, mean - half, mean + half, n))
        self.line(f"  {what}: {mean:.5g} [{mean - half:.5g}, {mean + half:.5g}], mean of {n} episodes")

    def quartiles(self, what, values):
        """The quartiles of all runs together."""
        low, middle, high = np.quantile(values, [0.25, 0.5, 0.75]) if len(values) else [np.nan] * 3
        self.rows.append((f"{what}, quartiles of all runs", middle, low, high, np.nan))
        self.line(f"  {what}, quartiles of all runs: {low:.5g}, {middle:.5g}, {high:.5g}")


def name_of(rule, q):
    return "T1 + w" if q == "sum" else bandlib.names(rule)[q - 1]


def run_lines(report, table):
    good = table[table.failed == 0]
    random = good[good.start != experiment.TRUTH_START]
    from_truth = good[good.start == experiment.TRUTH_START]
    for rule in bandlib.RULES:
        for method in experiment.METHODS:
            part = random[(random.rule == rule) & (random.method == method)]
            known = from_truth[(from_truth.rule == rule) & (from_truth.method == method)]
            label = f"{rule}, {method}"
            report.line()
            report.line(f"{label}: {len(part)} runs from random starts and {len(known)} from the truth")
            by_episode = part.groupby("episode")
            for q in PLACES + ["sum"]:
                name = name_of(rule, q)
                for column, when in (("start_error", "at the start"), ("end_error", "at the end")):
                    report.quartiles(f"{label}, error in {name} {when}", part[f"{column}_{q}"])
                report.quartiles(f"{label}, change of the error in {name}", part[f"change_{q}"])
                report.reading(f"{label}, error in {name} at the start", by_episode[f"start_error_{q}"].median())
                report.reading(f"{label}, error in {name} at the end", by_episode[f"end_error_{q}"].median())
                report.reading(f"{label}, change of the error in {name} within a run",
                               by_episode[f"change_{q}"].median())
                report.reading(f"{label}, error in {name} from the truth",
                               known.groupby("episode")[f"end_error_{q}"].median())
            best = part.sort_values("end_objective", kind="stable").groupby(["episode", "set"]).first()
            for q in (3, "sum"):
                report.reading(f"{label}, error in {name_of(rule, q)} at the lowest end of the random starts of a set",
                               best.groupby(level="episode")[f"end_error_{q}"].median())
            report.share(f"{label}, share of runs no higher than the truth", by_episode.reaches_truth.mean())
            report.share(f"{label}, share of sets whose lowest end of the random starts is no higher than the truth",
                         best.groupby(level="episode").reaches_truth.mean())
            report.share(f"{label}, share of runs whose lowest value met is no higher than the truth",
                         by_episode.met_truth.mean())
            report.reading(f"{label}, objective at the end less the truth's", by_episode.above_truth.median(), " nats")
            report.reading(f"{label}, evaluations", by_episode.evaluations.median())
            report.reading(f"{label}, largest component of the gradient at the end, in the coordinates of the search",
                           by_episode.end_gradient.median())
            for edges in CLASSES:
                some, some_known = part[part.edges == edges], known[known.edges == edges]
                if not len(some):
                    continue
                for q in (3, "sum"):
                    where = f"{label}, {edges}, error in {name_of(rule, q)}"
                    report.reading(f"{where} at the start", some.groupby("episode")[f"start_error_{q}"].median())
                    report.reading(f"{where} at the end", some.groupby("episode")[f"end_error_{q}"].median())
                    report.reading(f"{where} from the truth",
                                   some_known.groupby("episode")[f"end_error_{q}"].median())


def count_lines(report, table):
    for title, some in (("random starts", table[table.start != experiment.TRUTH_START]),
                        ("the truth", table[table.start == experiment.TRUTH_START])):
        report.line()
        report.line(f"Runs from {title} by how they ended")
        for (rule, method), part in some.groupby(["rule", "method"], sort=False):
            lower = (part.end_objective - part.lowest_met).where(part.failed == 0)
            report.line(f"  {rule}, {method}: {len(part)} runs, {int(part.line_search.sum())} found no lower point, "
                        f"{int(part.capped.sum())} reached the limit, {int(part.failed.sum())} failed, "
                        f"{int(part.at_bound.sum())} ended at a bound, {int(part.began_at_bound.sum())} began at one, "
                        f"{int(part.zero_w_gradient_at_start.sum())} started where the gradient along w is zero, "
                        f"{int((lower > 0).sum())} met a lower value than their end, by at most {lower.max():.3g} nats")


def pair_lines(report, table):
    report.line()
    report.line("The two rules of each pair, on the same set and start: the second less the first")
    good = table[(table.failed == 0) & (table.start != experiment.TRUTH_START)]
    for method in experiment.METHODS:
        part = good[good.method == method].set_index(["episode", "set", "start"])
        for first, second in PAIRS:
            a, b = part[part.rule == first], part[part.rule == second]
            for column, what in (("end_error_3", "error in w at the end"),
                                 ("reaches_truth", "share reaching the truth")):
                difference = (b[column].astype(float) - a[column].astype(float)).dropna()
                grouped = difference.groupby(level="episode")
                label = f"{method}, {second} less {first}, {what}"
                if column == "reaches_truth":
                    report.share(label, grouped.mean())
                else:
                    report.reading(label, grouped.median())


def truth_lines(report, truth):
    entering = truth[truth.status == experiment.ENTERS]
    report.line("The true parameter sets")
    sets = truth[truth.rule == bandlib.RULES[0]]
    report.line(f"  {len(sets)} sets, {(sets.status == experiment.ENTERS).sum()} enter, "
                f"{(sets.status == experiment.LEFT_OUT_COLLISION).sum()} left out for collisions, "
                f"{(sets.status == experiment.LEFT_OUT_SPEED).sum()} left out for the speed at the start")
    kept = sets[sets.status == experiment.ENTERS]
    report.line(f"  drawn again at least once: {(kept.draws > 1).sum()} sets; "
                f"most draws of one set: {kept.draws.max()}; draws in all: {sets.draws.sum()}")
    for rule in bandlib.RULES:
        part = entering[entering.rule == rule]
        counts = pd.Series(class_of(part)).value_counts()
        collided = truth[truth.rule == rule].collisions.sum()
        report.line(f"  {rule}, draws in which it collided: {collided}")
        report.line(f"  {rule}, the true follower crosses: "
                    + ", ".join(f"{edges} {counts.get(edges, 0)}" for edges in CLASSES)
                    + f"; median frames beyond {part.frames_beyond.median():g}, below {part.frames_below.median():g}")


def slope_lines(report, slopes):
    report.line()
    report.line("The slope test: the size of the change of the objective that the integral of the gradient misses, "
                "over the size of the change")
    moved = slopes[slopes.change != 0.0].copy()
    moved["missed_11"] = ((moved.change - moved.integral_11) / moved.change).abs()
    moved["missed_21"] = ((moved.change - moved.integral_21) / moved.change).abs()
    miss_11, miss_21 = (moved.change - moved.integral_11).abs(), (moved.change - moved.integral_21).abs()
    moved["ratio"] = miss_21 / miss_11.where(miss_11 > 0.0)
    opposite = np.sign(moved.integral_21) * np.sign(moved.change) < 0
    moved["opposite"] = opposite
    for (rule, parameter, window), part in moved.groupby(["rule", "parameter", "window"], sort=False):
        label = f"{rule}, {bandlib.names(rule)[parameter - 1]}, window {window:g}"
        by_episode = part.groupby("episode")
        report.reading(f"{label}, missed share", by_episode.missed_21.median())
        report.reading(f"{label}, missed with 21 points over missed with 11", by_episode.ratio.median())
        report.share(f"{label}, share with the opposite sign", by_episode.opposite.mean())
    still = slopes[slopes.change == 0.0].groupby("rule", sort=False).size()
    report.line("  windows without a change of the objective, left out: "
                + (", ".join(f"{rule} {n}" for rule, n in still.items()) if len(still) else "none"))


def loop_lines(report, loops):
    report.line()
    report.line("The loop test: the area over the area of the theory, the median and the smallest and largest of the "
                "sets")
    for (rule, period, step), part in loops.groupby(["rule", "period", "step"], sort=False):
        report.line(f"  {rule}, period {period:g} s, step {step:g} s: {part.ratio.median():.5f} "
                    f"[{part.ratio.min():.5f}, {part.ratio.max():.5f}]")


def build(truth, runs, slopes, loops, box, ids):
    report = Report()
    failed = checks(truth, runs, slopes, loops, box, ids)
    report.line("The experiment on hysteresis and learning by gradient")
    report.line("Checks: " + ("all hold" if not failed else "FAILED: " + "; ".join(failed)))
    report.line(f"numpy {np.__version__}, scipy {scipy.__version__}, pandas {pd.__version__}")
    report.line("A reading is a median over the recorded episodes with its 95 percent interval, unless it says mean.")
    report.line("The intervals treat the episodes as independent. Some share a vehicle, so the intervals may be too "
                "narrow.")
    report.line("Runs from the truth show what the noise allows only in newell and gradual_push, which have no jump.")
    report.line()
    table = with_errors(truth, runs, box)
    truth_lines(report, truth)
    run_lines(report, table)
    count_lines(report, table)
    pair_lines(report, table)
    slope_lines(report, slopes)
    loop_lines(report, loops)
    return report, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description="The analysis of the experiment on hysteresis and learning.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out-dir", required=True)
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
    report, failed = build(*tables, ids)
    out.mkdir(parents=True)
    (out / "report.txt").write_text("\n".join(report.lines) + "\n", encoding="ascii", newline="\n")
    readings = pd.DataFrame(report.rows, columns=["reading", "value", "lower", "upper", "episodes"])
    readings.to_csv(out / "readings.csv", index=False, lineterminator="\n")
    print(report.lines[1])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
