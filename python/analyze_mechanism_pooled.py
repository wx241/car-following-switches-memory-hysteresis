"""Reports two readings of the mechanism experiment that pool the jumps of all episodes.

Run it from any folder with
    python -I analyze_mechanism_pooled.py JUMPS_FILE OUTPUT_FOLDER

JUMPS_FILE is mechanism_jumps.csv, which the program mechanism_test writes. Each row is one jump of a curve, with the
step count k, the scores on its two sides, objective_lo and objective_hi, its class (visit, retiming or other), and for
a visit whether it has a reset, its remaining steps and the side on which it lies, visit_side. For a restored replay
the row also holds restored_objective, the score of the side with the visit replayed again with the stored
acceleration put back to its value before the visit. The script writes mechanism_pooled_report.txt into OUTPUT_FOLDER,
and refuses if that file exists.

1. The restored jumps. The signed ratio is the restored score less the score of the side without the visit, over the
   score of the side with the visit less the same. It is 0 when putting the stored acceleration back removes the jump,
   and 1 when it changes nothing. A restored replay whose score is not finite or is the largest single-precision number
   is a failure; failures are counted and left out of the median, and the median of the unsigned ratios with each
   failure counted as 1 is given beside it. The ratios of all episodes are pooled, and the median of each episode's
   median is given beside the pooled median, since replays from one episode are not independent. A restored row must
   be a visit with a reset at the largest step count; any other row with a restored score is refused.
2. The groups of jumps. At each step count, every jump is put in one group: a visit with a reset and some remaining
   time, a visit with a reset and none, a visit without a reset, a re-timing by its kind, or other. For each group the
   report gives its share of the sum of the jumps, the number of curves whose largest jump is in it, and the median of
   those largest jumps. A curve is one episode at one step count.

The interval for a median is the distribution-free interval from the binomial distribution of the ranks, with a
coverage of at least 0.95.
"""
import argparse
import collections
import csv
import os
import statistics
import struct
import sys
from math import comb

LARGEST_SINGLE = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]
COVERAGE = 0.95
REPORT_NAME = "mechanism_pooled_report.txt"


def is_failure(score):
    return not (-LARGEST_SINGLE <= score < LARGEST_SINGLE)


def median_interval(values, coverage=COVERAGE):
    v = sorted(values)
    n = len(v)
    for low in range(n // 2, -1, -1):
        high = n - 1 - low
        reached = sum(comb(n, i) for i in range(low + 1, high + 1)) / 2 ** n
        if reached >= coverage:
            return v[low], v[high], reached
    return v[0], v[-1], 1.0


def group_of(row):
    if row["class"] == "visit":
        if row["reset"] == "1":
            remaining = int(row["remaining_steps"] or 0)
            return "visit with a reset and some remaining time" if remaining > 0 else \
                "visit with a reset and no remaining time"
        return "visit without a reset"
    if row["class"] == "retiming":
        return f"re-timing of the {'start' if row['retiming_kind'] == 'entry' else 'end'} of a stay in following"
    return "other"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pools the restored jumps and the groups of jumps of the mechanism "
                                                 "experiment over all episodes.")
    parser.add_argument("jumps_file")
    parser.add_argument("output_folder")
    args = parser.parse_args(argv)
    path = os.path.join(args.output_folder, REPORT_NAME)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; the script does not overwrite a report")

    restored_rows = []
    sums = collections.defaultdict(float)
    totals = collections.defaultdict(float)
    largest = {}
    step_counts = set()
    with open(args.jumps_file, newline="") as f:
        for row in csv.DictReader(f):
            k = int(row["k"])
            step_counts.add(k)
            jump = abs(float(row["objective_hi"]) - float(row["objective_lo"]))
            group = group_of(row)
            sums[(k, group)] += jump
            totals[k] += jump
            curve = (row["episode"], k)
            if curve not in largest or jump > largest[curve][0]:
                largest[curve] = (jump, group)
            if row["restored_objective"] != "":
                restored_rows.append(row)
    finest = max(step_counts)

    ratios = []
    unsigned_with_failures = []
    by_episode = collections.defaultdict(list)
    failed = 0
    for row in restored_rows:
        where = f"episode {row['episode']}, k {row['k']}, index {row['index']}"
        if int(row["k"]) != finest or row["class"] != "visit" or row["reset"] != "1":
            raise SystemExit(f"{where}: a restored score on a row that is not a visit with a reset at k {finest}")
        restored = float(row["restored_objective"])
        if is_failure(restored):
            failed += 1
            unsigned_with_failures.append(1.0)
            continue
        low_side = float(row["objective_lo"])
        high_side = float(row["objective_hi"])
        if row["visit_side"] == "hi":
            visited, other = high_side, low_side
        elif row["visit_side"] == "lo":
            visited, other = low_side, high_side
        else:
            raise SystemExit(f"{where}: the visit side {row['visit_side']!r} is neither lo nor hi")
        ratio = (restored - other) / (visited - other)
        ratios.append(ratio)
        unsigned_with_failures.append(abs(ratio))
        by_episode[row["episode"]].append(ratio)
    if not ratios:
        raise SystemExit("no restored replay that is not a failure")

    lines = ["Two readings of the mechanism experiment pooled over all episodes, written by analyze_mechanism_pooled.py",
             "", f"1. The restored jumps, at k {finest}"]
    v = sorted(ratios)
    n = len(v)
    low, high, reached = median_interval(v)
    lines.append(f"restored replays: {n + failed}, in {len(by_episode)} episodes, at most "
                 f"{max(len(r) for r in by_episode.values())} from one episode; failures {failed}")
    lines.append(f"signed ratio, pooled: median {statistics.median(v):.4f}, interval {low:.4f} to {high:.4f} "
                 f"(coverage {reached:.4f}); quartiles {v[n // 4]:.4f} and {v[3 * n // 4]:.4f}; extremes "
                 f"{v[0]:.4f} and {v[-1]:.4f}")
    episode_medians = [statistics.median(r) for r in by_episode.values()]
    elow, ehigh, ereached = median_interval(episode_medians)
    lines.append(f"signed ratio, one median per episode: median {statistics.median(episode_medians):.4f}, interval "
                 f"{elow:.4f} to {ehigh:.4f} (coverage {ereached:.4f}) over {len(episode_medians)} episodes")
    lines.append(f"unsigned ratio with each failure counted as 1: median {statistics.median(unsigned_with_failures):.4f}")
    lines.append(f"unsigned ratio: 0.1 or more on {sum(abs(x) >= 0.1 for x in v)} of {n}; above 0.5 on "
                 f"{sum(abs(x) > 0.5 for x in v)} of {n}")
    lines.append(f"the pooled interval contains 0, the value if the reset causes the jump: "
                 f"{'yes' if low <= 0 <= high else 'no'}; it contains 1, the value if the reset does not: "
                 f"{'yes' if low <= 1 <= high else 'no'}")
    lines.append("")
    lines.append("2. The groups of jumps")
    groups = sorted({g for (_, g) in sums})
    for k in sorted(step_counts):
        lines.append(f"k {k}: the sum of all jumps {totals[k]:.6g} nats")
        for g in groups:
            tops = [j for (_, kk), (j, gg) in largest.items() if kk == k and gg == g]
            median_top = f"{statistics.median(tops):.2f} nats" if tops else "none"
            lines.append(f"  {g}: {100 * sums[(k, g)] / totals[k]:.2f} percent of the sum; the largest jump of "
                         f"{len(tops)} curves, whose median is {median_top}")
    os.makedirs(args.output_folder, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
