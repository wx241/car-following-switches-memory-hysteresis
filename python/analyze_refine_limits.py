"""Rebuilds the curves of the refinement test from its file of changes and reports how they behave as the step shrinks.

Run it from any folder with
    python -I analyze_refine_limits.py RUN_FOLDER OUTPUT_FOLDER [--parameter cc4] [--arm main] [--score speed]

RUN_FOLDER is the folder of one run of the refinement test in one part. It holds test/refine_changes.csv, which the
program refine_test writes, and analysis/refine_curve_statistics.csv and analysis/refine_exponents.csv, which
analyze_refine.py writes. The script reads them and writes into OUTPUT_FOLDER only.

The file of changes has one row per recorded point of a curve. A curve's first row is its first point, at index 0, and
every later row is a point whose score differs from that of the point before it on the grid, so the score at any index
equals the score of the last row at or before that index. At k steps per frame a curve has 8,000 k + 1 points, and the
point of index j k at k steps lies at the same value of the parameter as the point of index j at one step. The 8,001
points of index j k, for j from 0 to 8,000, are the shared points, which every step count has.

For each episode, each setting of the memory and the step counts 1, 2, 4, 8 and 16, the script does four things.
1. It rebuilds the curve and recomputes three statistics over the full grid: the number of nonzero changes, their sum
   and the largest. A change is formed only between neighbouring points that are both not failures, as in
   analyze_refine.py. It checks them against refine_curve_statistics.csv and stops if any differs.
2. It computes the sum of the absolute changes between neighbouring shared points, so that the sum is taken over the
   same points at every step count.
3. For each step count k up to 8, it compares the curve at k with the curve at 2 k on the shared points, skipping a
   point where either curve is a failure, and records the mean absolute difference and the largest.
4. It fits a straight line to the logarithm of each of these quantities against the logarithm of k, whose slope is
   the exponent, over the episodes that enter the parameter and arm in refine_exponents.csv.

The script reads runs at 10 frames per second only, and refuses any other rate. Like analyze_refine.py, it stops if a
curve's first row is not at index 0, if its indices do not increase, or if a failure flag disagrees with its score.

The report gives, for each setting of the memory, the median exponent with its interval; the exponent of the sum on
the full grid minus that on the shared points, on the same episode; the medians of the differences at each pair of
step counts; the local exponents between neighbouring step counts; and the paired difference of the exponent of the
sum on the shared points, memory on minus memory off, on the same episode. The interval for a median is the distribution-free interval from the
binomial distribution of the ranks, with a coverage of at least 0.95, as in analyze_refine.py.
"""
import argparse
import csv
import math
import os
import statistics
import struct
import sys
from math import comb

STEP_COUNTS = (1, 2, 4, 8, 16)
SHARED_INTERVALS = 8000
COVERAGE = 0.95
RATE = "10"
RELATIVE_AGREEMENT = 1e-6
LARGEST_SINGLE = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]


def to_single(value):
    """Rounds a double to the nearest single-precision number, as a C++ cast from double to float does."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def is_failure(objective):
    """True for the failure value, as the program defines it: not finite, or the largest single-precision number."""
    return not (-LARGEST_SINGLE <= objective < LARGEST_SINGLE)


def median_interval(values, coverage=COVERAGE):
    """The distribution-free interval for the median: the narrowest symmetric pair of ranks whose coverage reaches the
    level, from the binomial distribution with probability one half."""
    v = sorted(values)
    n = len(v)
    for low in range(n // 2, -1, -1):
        high = n - 1 - low
        reached = sum(comb(n, i) for i in range(low + 1, high + 1)) / 2 ** n
        if reached >= coverage:
            return v[low], v[high], reached
    return v[0], v[-1], 1.0


def slope(xs, ys):
    """The least-squares slope of log y against log x."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = statistics.mean(lx)
    my = statistics.mean(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def full_grid_statistics(rows):
    """The number, the sum and the largest of the nonzero changes between neighbouring recorded points, where neither
    point is a failure. Rows are (index, score, failure) in the order of the grid."""
    count = 0
    total = 0.0
    largest = 0.0
    for before, after in zip(rows, rows[1:]):
        if before[2] or after[2]:
            continue
        change = abs(after[1] - before[1])
        if change > 0:
            count += 1
            total += change
            largest = max(largest, change)
    return count, total, largest


def on_shared_points(rows, k):
    """The score and the failure flag at each shared point, the points of index j k for j from 0 to 8,000."""
    values = []
    position = 0
    for j in range(SHARED_INTERVALS + 1):
        index = j * k
        while position + 1 < len(rows) and rows[position + 1][0] <= index:
            position += 1
        values.append((rows[position][1], rows[position][2]))
    return values


def shared_sum(points):
    """The sum of the absolute changes between neighbouring shared points that are both not failures."""
    total = 0.0
    for before, after in zip(points, points[1:]):
        if not before[1] and not after[1]:
            total += abs(after[0] - before[0])
    return total


def distance(points_a, points_b):
    """The mean and the largest absolute difference of two curves on the shared points where neither is a failure."""
    differences = [abs(a[0] - b[0]) for a, b in zip(points_a, points_b) if not a[1] and not b[1]]
    if not differences:
        return math.nan, math.nan
    return sum(differences) / len(differences), max(differences)


def read_reference(path, parameter, arm, score):
    reference = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["parameter"] == parameter and r["arm"] == arm and r["score"] == score:
                reference[(int(r["episode"]), r["memory"], int(r["k"]))] = r
    return reference


def read_entering(path, parameter, arm, score):
    """The episodes that enter the parameter and arm, from the rows of the number of changes with the memory on."""
    entering = set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if (r["parameter"] == parameter and r["arm"] == arm and r["score"] == score and r["statistic"] == "C"
                    and r["memory"] == "on" and r["enters"] == "yes"):
                entering.add(int(r["episode"]))
    return entering


def agrees(mine, theirs):
    return abs(mine - theirs) <= RELATIVE_AGREEMENT * max(1.0, abs(theirs))


def episode_readings(episode, curves, reference):
    """The readings of one episode for each setting of the memory, after checking the rebuilt curves."""
    readings = {}
    for memory in ("on", "off"):
        if not all((memory, k) in curves for k in STEP_COUNTS):
            raise SystemExit(f"episode {episode}, memory {memory}: a step count is missing from the file of changes")
        shared = {}
        for k in STEP_COUNTS:
            rows = curves[(memory, k)]
            count, total, largest = full_grid_statistics(rows)
            r = reference[(episode, memory, k)]
            their_total = float(r["T"]) if r["T"] else 0.0
            their_largest = float(r["X"]) if r["X"] else 0.0
            if count != int(r["C"]) or not agrees(total, their_total) or not agrees(largest, their_largest):
                raise SystemExit(f"episode {episode}, memory {memory}, k {k}: the rebuilt curve gives "
                                 f"{(count, total, largest)} where refine_curve_statistics.csv gives "
                                 f"{(r['C'], r['T'], r['X'])}")
            shared[k] = on_shared_points(rows, k)
        pairs = [distance(shared[k], shared[2 * k]) for k in STEP_COUNTS[:-1]]
        readings[memory] = {
            "shared_sum": [shared_sum(shared[k]) for k in STEP_COUNTS],
            "mean_distance": [p[0] for p in pairs],
            "largest_distance": [p[1] for p in pairs],
        }
    return readings


def read_curves(path, parameter, arm, score, reference):
    """Yields each episode's readings, reading the file of changes once, in the order of its episodes."""
    seen = set()
    current = None
    curves = {}
    with open(path, newline="") as f:
        header = f.readline().rstrip("\r\n").split(",")
        column = {name: i for i, name in enumerate(header)}
        for line in f:
            p = line.rstrip("\r\n").split(",")
            if p[column["parameter"]] != parameter or p[column["arm"]] != arm or p[column["score"]] != score:
                continue
            episode = int(p[column["episode"]])
            if episode != current:
                if current is not None:
                    yield current, episode_readings(current, curves, reference)
                if episode in seen:
                    raise SystemExit(f"episode {episode} appears in two separate places of the file of changes")
                seen.add(episode)
                current = episode
                curves = {}
            where = f"{os.path.basename(path)}, episode {episode}"
            if p[column["rate"]] != RATE:
                raise SystemExit(f"{where}: the rate {p[column['rate']]} is not {RATE} frames per second, which is "
                                 "the only rate this script reads")
            key = (p[column["memory"]], int(p[column["k"]]))
            index = int(p[column["index"]])
            objective = float(p[column["objective"]])
            failure = p[column["failure"]] == "1"
            if failure != is_failure(to_single(objective)):
                raise SystemExit(f"{where}, {key}: the failure flag disagrees with the objective {objective!r}")
            rows = curves.setdefault(key, [])
            if not rows and index != 0:
                raise SystemExit(f"{where}, {key}: the first row has index {index}, not 0")
            if rows and index <= rows[-1][0]:
                raise SystemExit(f"{where}, {key}: the index {index} does not increase on {rows[-1][0]}")
            rows.append((index, objective, failure))
    if current is not None:
        yield current, episode_readings(current, curves, reference)


def summary_line(name, values):
    low, high, reached = median_interval(values)
    return (f"{name}: {len(values)} episodes, median {statistics.median(values):+.4f}, "
            f"95% interval {low:+.4f} to {high:+.4f} (coverage {reached:.4f})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuilds the curves of the refinement test and reports how they "
                                                 "behave as the step shrinks.")
    parser.add_argument("run_folder", help="the folder of one run of the refinement test in one part")
    parser.add_argument("output_folder", help="the folder to write the table and the report into")
    parser.add_argument("--parameter", default="cc4")
    parser.add_argument("--arm", default="main")
    parser.add_argument("--score", default="speed")
    args = parser.parse_args(argv)

    reference = read_reference(os.path.join(args.run_folder, "analysis", "refine_curve_statistics.csv"),
                               args.parameter, args.arm, args.score)
    entering = read_entering(os.path.join(args.run_folder, "analysis", "refine_exponents.csv"),
                             args.parameter, args.arm, args.score)
    os.makedirs(args.output_folder, exist_ok=True)
    table_path = os.path.join(args.output_folder, "refine_limits_episodes.csv")
    readings = {}
    with open(table_path, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["episode", "memory"] + [f"shared_sum_k{k}" for k in STEP_COUNTS]
                   + [f"mean_distance_k{k}_k{2 * k}" for k in STEP_COUNTS[:-1]]
                   + [f"largest_distance_k{k}_k{2 * k}" for k in STEP_COUNTS[:-1]])
        for episode, by_memory in read_curves(os.path.join(args.run_folder, "test", "refine_changes.csv"),
                                              args.parameter, args.arm, args.score, reference):
            readings[episode] = by_memory
            for memory in ("on", "off"):
                r = by_memory[memory]
                w.writerow([episode, memory] + r["shared_sum"] + r["mean_distance"] + r["largest_distance"])
    checked = len(readings) * 2 * len(STEP_COUNTS)
    for episode in sorted(entering):
        for memory in ("on", "off"):
            r = readings[episode][memory]
            if any(math.isnan(x) for x in r["mean_distance"] + r["largest_distance"]):
                raise SystemExit(f"episode {episode}, memory {memory}: two curves share no point where neither is a "
                                 "failure, so their difference is undefined")

    lines = [f"How the curves of the refinement test behave as the step shrinks, written by analyze_refine_limits.py",
             f"parameter {args.parameter}, arm {args.arm}, score {args.score}",
             f"curves rebuilt and checked against refine_curve_statistics.csv: {checked}; the number of changes "
             f"equal, their sum and the largest equal within a relative {RELATIVE_AGREEMENT:g}",
             f"episodes that enter, from refine_exponents.csv: {len(entering)}",
             "The local exponent between two neighbouring step counts is the base-2 logarithm of the ratio of the "
             "quantity at the finer to the coarser, given as a median over the episodes that enter.", ""]
    exponents = {}
    for memory in ("on", "off"):
        lines.append(f"-- memory {memory}")
        per_episode = {"shared_sum": {}, "mean_distance": {}, "largest_distance": {}}
        for episode in sorted(entering):
            r = readings[episode][memory]
            if min(r["shared_sum"]) > 0:
                per_episode["shared_sum"][episode] = slope(STEP_COUNTS, r["shared_sum"])
            for name in ("mean_distance", "largest_distance"):
                if min(r[name]) > 0:
                    per_episode[name][episode] = slope(STEP_COUNTS[:-1], r[name])
        exponents[memory] = per_episode["shared_sum"]
        lines.append(summary_line("exponent of the sum of the changes on the shared points",
                                  list(per_episode["shared_sum"].values())))
        grid_part = []
        for episode, shared_exponent in per_episode["shared_sum"].items():
            full = [float(reference[(episode, memory, k)]["T"] or 0.0) for k in STEP_COUNTS]
            if min(full) > 0:
                grid_part.append(slope(STEP_COUNTS, full) - shared_exponent)
        lines.append(summary_line("exponent of the sum on the full grid minus that on the shared points, same episode",
                                  grid_part))
        lines.append(f"  above zero on {sum(x > 0 for x in grid_part)} episodes, below zero on "
                     f"{sum(x < 0 for x in grid_part)}")
        lines.append(summary_line("exponent of the mean difference between the curves at k and 2 k",
                                  list(per_episode["mean_distance"].values())))
        lines.append(summary_line("exponent of the largest difference between the curves at k and 2 k",
                                  list(per_episode["largest_distance"].values())))
        for i, k in enumerate(STEP_COUNTS[:-1]):
            mean_d = [readings[e][memory]["mean_distance"][i] for e in sorted(entering)]
            largest_d = [readings[e][memory]["largest_distance"][i] for e in sorted(entering)]
            lines.append(f"  k {k} against {2 * k}: median of the mean difference {statistics.median(mean_d):.4f} "
                         f"in the units of the score, median of the largest difference {statistics.median(largest_d):.4f}")
        for name, label, counts in (("shared_sum", "the sum on the shared points", STEP_COUNTS),
                                    ("mean_distance", "the mean difference", STEP_COUNTS[:-1]),
                                    ("largest_distance", "the largest difference", STEP_COUNTS[:-1])):
            local = []
            for i in range(len(counts) - 1):
                values = [math.log2(readings[e][memory][name][i + 1] / readings[e][memory][name][i])
                          for e in sorted(entering)
                          if readings[e][memory][name][i] > 0 and readings[e][memory][name][i + 1] > 0]
                local.append(f"{statistics.median(values):+.3f}")
            lines.append(f"  local exponents of {label}, from the coarsest pair to the finest: {', '.join(local)}")
        lines.append("")
    paired = [exponents["on"][e] - exponents["off"][e] for e in exponents["on"] if e in exponents["off"]]
    lines.append(summary_line("exponent of the sum on the shared points, memory on minus memory off, same episode",
                              paired))
    lines.append(f"  above zero on {sum(x > 0 for x in paired)} episodes, below zero on {sum(x < 0 for x in paired)}, "
                 f"exactly zero on {sum(x == 0 for x in paired)}")
    report_path = os.path.join(args.output_folder, "refine_limits_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {table_path}")
    print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
