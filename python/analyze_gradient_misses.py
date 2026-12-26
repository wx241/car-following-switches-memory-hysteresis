"""Reports, window by window, how much of the change of the score the gradient misses in the gradient experiment, and
whether more gradient points reduce the miss.

Run it from any folder with
    python -I analyze_gradient_misses.py EXPERIMENT_FOLDER OUTPUT_FOLDER

EXPERIMENT_FOLDER holds the window files that gradient_experiment.py writes: gradient_sumo_windows_0.001.csv,
gradient_sumo_windows_0.01.csv and gradient_sumo_windows_0.1.csv for the SUMO formulation of Wiedemann 99, and
gradient_idm_windows.csv for the intelligent driver model. Each row is one window along one parameter around one point:
its width, the score at its two ends, low_value and high_value, and the mean of the gradient at 11 and at 21 evenly
spaced points in it. The script writes gradient_misses_report.txt into OUTPUT_FOLDER, and refuses if that file exists.

For each window, the slope is (high_value - low_value) / width. The miss with n gradient points is |slope - mean at n|,
and the missed share is the miss divided by |slope|. The ratio of the misses is the miss at 21 points over the miss at
11. If the miss is the error of averaging the gradient, doubling the points halves it and the ratio is near 0.5; if the
miss is a change of the score that no gradient sees, the ratio is near 1.

For the SUMO formulation, along cc0 and cc1 and at each of the three widths, a window is left out if a value or a mean
gradient is not finite, if any gradient in it is not finite, or if its slope is exactly zero. analyze_gradient.py
leaves out every window of a point that failed; this script judges each window by its own row, which gives the same
windows when no point failed. The report gives, for each cutoff of the missed share with 11 points, the share of each
episode's windows above it, as the median over episodes with its interval and quartiles; the quantiles of the ratio of
the misses over the windows whose missed share is above 0.1 and over those below 0.001, with the shares of those
windows whose ratio lies from 0.45 to 0.6 and from 0.9 to 1.1; and the share of windows whose mean gradient has the
sign strictly opposite to the slope, a mean of exactly zero counting as neither, over all windows and over those whose
missed share is above 1. A window whose miss is exactly zero has no ratio and is left out of the ratios.

For the intelligent driver model, on its one width, the slope and the means are taken in double precision, and a window
is left out if a value or a gradient is not finite, if the follower's speed comes within 0.01 m/s of zero, or if the
slope and the mean gradient are both at most 0.001 nats per unit in size, the last two in the order that
analyze_gradient.py applies them. The report gives the quantiles of the ratio of the misses.

The interval for a median is the distribution-free interval from the binomial distribution of the ranks, with a
coverage of at least 0.95, over the episodes, which it treats as independent.
"""
import argparse
import collections
import csv
import math
import os
import statistics
import sys
from math import comb

SUMO_WIDTHS = ("0.001", "0.01", "0.1")
SUMO_PARAMETERS = ("cc0", "cc1")
CUTOFFS = (0.001, 0.01, 0.1, 0.5, 0.9)
LARGE_MISS = 0.1
SMALL_MISS = 0.001
FLOOR_LIMIT = 0.01
SMALL_SLOPE = 0.001
COVERAGE = 0.95
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
REPORT_NAME = "gradient_misses_report.txt"


def median_interval(values, coverage=COVERAGE):
    v = sorted(values)
    n = len(v)
    for low in range(n // 2, -1, -1):
        high = n - 1 - low
        reached = sum(comb(n, i) for i in range(low + 1, high + 1)) / 2 ** n
        if reached >= coverage:
            return v[low], v[high], reached
    return v[0], v[-1], 1.0


def quantile(sorted_values, q):
    """The value at rank ceil(q n), a convention."""
    n = len(sorted_values)
    return sorted_values[max(0, math.ceil(q * n) - 1)]


def describe(values):
    if not values:
        return "no windows"
    v = sorted(values)
    parts = ", ".join(f"{q:g}: {quantile(v, q):.4g}" for q in QUANTILES)
    near_half = sum(0.45 <= x <= 0.6 for x in v) / len(v)
    near_one = sum(0.9 <= x <= 1.1 for x in v) / len(v)
    return (f"{len(v)} windows; quantiles {parts}; share from 0.45 to 0.6 {near_half:.4f}; share from 0.9 to 1.1 "
            f"{near_one:.4f}")


def finite(*values):
    return all(math.isfinite(x) for x in values)


def sumo_rows(path, parameter):
    """Yields (episode, slope, mean at 11, mean at 21) for the windows of one parameter that enter."""
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["parameter"] != parameter:
                continue
            if row["gradients_not_finite"] != "0" or row["gradients_not_finite_21"] != "0":
                continue
            low, high, width = float(row["low_value"]), float(row["high_value"]), float(row["width"])
            mean_11, mean_21 = float(row["mean_gradient"]), float(row["mean_gradient_21"])
            if not finite(low, high, width, mean_11, mean_21) or width <= 0:
                continue
            slope = (high - low) / width
            if slope == 0.0 or not math.isfinite(slope):
                continue
            yield row["episode"], slope, mean_11, mean_21


def sumo_section(path, parameter, width, lines):
    windows_by_episode = collections.Counter()
    above_by_episode = collections.defaultdict(lambda: [0] * len(CUTOFFS))
    ratios_large, ratios_small = [], []
    opposite, opposite_large, count_large = 0, 0, 0
    total = 0
    for episode, slope, mean_11, mean_21 in sumo_rows(path, parameter):
        total += 1
        miss_11 = abs(slope - mean_11)
        miss_21 = abs(slope - mean_21)
        share = miss_11 / abs(slope)
        windows_by_episode[episode] += 1
        above = above_by_episode[episode]
        for i, cut in enumerate(CUTOFFS):
            if share > cut:
                above[i] += 1
        if miss_11 > 0:
            if share > LARGE_MISS:
                ratios_large.append(miss_21 / miss_11)
            elif share < SMALL_MISS:
                ratios_small.append(miss_21 / miss_11)
        if slope * mean_11 < 0:
            opposite += 1
            if share > 1:
                opposite_large += 1
        if share > 1:
            count_large += 1
    if total == 0:
        lines.append(f"-- {parameter}, window of {float(width) * 100:g} percent of the range: no window enters")
        return
    lines.append(f"-- {parameter}, window of {float(width) * 100:g} percent of the range: {total} windows enter, over "
                 f"{len(windows_by_episode)} episodes")
    for i, cut in enumerate(CUTOFFS):
        per_episode = [above_by_episode[e][i] / n for e, n in windows_by_episode.items()]
        low, high, reached = median_interval(per_episode)
        s = sorted(per_episode)
        lines.append(f"  share of an episode's windows with a missed share above {cut:g}: median "
                     f"{statistics.median(per_episode):.4f}, interval {low:.4f} to {high:.4f} (coverage {reached:.4f}); "
                     f"quartiles {quantile(s, 0.25):.4f} and {quantile(s, 0.75):.4f}")
    lines.append(f"  ratio of the misses, 21 points over 11, windows with a missed share above {LARGE_MISS:g}: "
                 f"{describe(ratios_large)}")
    lines.append(f"  ratio of the misses, 21 points over 11, windows with a missed share below {SMALL_MISS:g}: "
                 f"{describe(ratios_small)}")
    lines.append(f"  mean gradient of the sign opposite to the slope: {opposite / total:.4f} of all windows; "
                 f"{(opposite_large / count_large) if count_large else float('nan'):.4f} of the {count_large} windows "
                 f"with a missed share above 1")


def idm_section(path, lines):
    ratios = []
    total, left_out = 0, 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            total += 1
            if row["gradients_not_finite_double"] != "0":
                left_out += 1
                continue
            low, high, width = float(row["low_value"]), float(row["high_value"]), float(row["width"])
            mean_11, mean_21 = float(row["mean_gradient_double"]), float(row["mean_gradient_double_21"])
            floor = float(row["lowest_floor_argument"])
            if not finite(low, high, width, mean_11, mean_21, floor) or width <= 0 or floor < FLOOR_LIMIT:
                left_out += 1
                continue
            slope = (high - low) / width
            if abs(slope) <= SMALL_SLOPE and abs(mean_11) <= SMALL_SLOPE:
                left_out += 1
                continue
            miss_11 = abs(slope - mean_11)
            if miss_11 > 0:
                ratios.append(abs(slope - mean_21) / miss_11)
    lines.append(f"-- the intelligent driver model, double precision: {total} windows, {left_out} left out")
    lines.append(f"  ratio of the misses, 21 points over 11: {describe(ratios)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reports how much of the change of the score the gradient misses, "
                                                 "window by window, in the gradient experiment.")
    parser.add_argument("experiment_folder")
    parser.add_argument("output_folder")
    args = parser.parse_args(argv)
    path = os.path.join(args.output_folder, REPORT_NAME)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; the script does not overwrite a report")
    lines = ["How much of the change of the score the gradient misses, window by window, written by "
             "analyze_gradient_misses.py", ""]
    for width in SUMO_WIDTHS:
        window_file = os.path.join(args.experiment_folder, f"gradient_sumo_windows_{width}.csv")
        for parameter in SUMO_PARAMETERS:
            sumo_section(window_file, parameter, width, lines)
        lines.append("")
    idm_section(os.path.join(args.experiment_folder, "gradient_idm_windows.csv"), lines)
    os.makedirs(args.output_folder, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
