"""Reports two rows of the second part of the test of equilibria and hysteresis at every step count.

Run it from any folder with
    python -I analyze_rate_steps.py PART2_FOLDER OUTPUT_FOLDER

PART2_FOLDER holds rate_part2_fits.csv and rate_part2_band.csv, which analyze_rate_test.py writes for the second part.
The script reads them and writes one report into OUTPUT_FOLDER.

The arm is w99_sumo_memoryless, behind the cosine leaders, over the drawn vectors, slots 1 to 100; the midpoint, slot
0, is left out, as in the report of the second part. A0 is the first form of the fit, a0_form1. The band's value and
cc2/cc1 come from rate_part2_band.csv at the period of 320 s.

1. R is A0 over the band's value of the same vector, for the leader of 10 to 20 m/s. A vector enters if cc2/cc1 is
   below the size of 10 m/s and the four conditions of the band hold at the period of 320 s at the finest step count.
   For each step count the report gives the median of R and of its gap from 1, with the interval for the median, the
   extremes, the number of vectors above 1, and the ratio of the gaps at neighbouring step counts.
2. The size at which the loop starts is the size D at which a straight line of A0 against D, fitted over the sizes of
   2, 4, 6, 8 and 10 m/s that lie above cc2/cc1, crosses zero, over cc2/cc1. A vector enters if at least two sizes lie
   above cc2/cc1. The report gives its median and the interval at each step count.

For R the report also gives two estimates of its value at a step of zero: (4 R64 - R16)/3, which assumes an error of
first order in the step, and the three-point estimate from 4, 16 and 64 steps, which assumes that the differences
shrink by a steady ratio of any size.

The interval for a median is the distribution-free interval from the binomial distribution of the ranks, with a
coverage of at least 0.95, over the vectors' values at one step count. It shows the spread over the vectors only. It
is not the interval of the report of the second part, which is formed from each vector's own range. The vectors that
enter are fixed at the finest step count, so at a coarser step a vector may enter whose conditions do not hold there.
"""
import argparse
import csv
import os
import statistics
import sys
from math import comb

ARM = "w99_sumo_memoryless"
STEP_COUNTS = (1, 4, 16, 64)
SIZES = (2.0, 4.0, 6.0, 8.0, 10.0)
V_MAX = 20.0
PERIOD = "320.0"
DRAWN_SLOTS = range(1, 101)
COVERAGE = 0.95


def median_interval(values, coverage=COVERAGE):
    v = sorted(values)
    n = len(v)
    for low in range(n // 2, -1, -1):
        high = n - 1 - low
        reached = sum(comb(n, i) for i in range(low + 1, high + 1)) / 2 ** n
        if reached >= coverage:
            return v[low], v[high], reached
    return v[0], v[-1], 1.0


def read_band(path):
    band = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["period"] == PERIOD:
                band[(int(r["slot"]), float(r["v_min"]), int(r["k"]))] = r
    return band


def read_a0(path):
    a0 = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] == ARM and r["kind"] == "cosine" and float(r["v_max"]) == V_MAX:
                a0[(int(r["slot"]), V_MAX - float(r["v_min"]), int(r["k"]))] = float(r["a0_form1"])
    return a0


def band_row(band, a0, lines):
    finest = STEP_COUNTS[-1]
    entering = []
    for slot in DRAWN_SLOTS:
        b = band[(slot, V_MAX - 10.0, finest)]
        meets = all(b[f"condition{i}"] == "1" for i in range(1, 5))
        if float(b["cc2_over_cc1"]) < 10.0 and meets:
            entering.append(slot)
    lines.append(f"R, the band's row at 10 to 20 m/s: {len(entering)} drawn vectors enter")
    r = {k: [a0[(s, 10.0, k)] / float(band[(s, V_MAX - 10.0, k)]["band_value"]) for s in entering]
         for k in STEP_COUNTS}
    for k in STEP_COUNTS:
        gaps = [1.0 - x for x in r[k]]
        low, high, reached = median_interval(r[k])
        glow, ghigh, _ = median_interval(gaps)
        lines.append(f"  k {k}: median R {statistics.median(r[k]):.6f}, interval {low:.6f} to {high:.6f} "
                     f"(coverage {reached:.4f}); extremes {min(r[k]):.6f} and {max(r[k]):.6f}; above 1: "
                     f"{sum(x > 1 for x in r[k])}; median gap from 1 {statistics.median(gaps):.5f}, interval "
                     f"{glow:.5f} to {ghigh:.5f}")
    for coarse, fine in zip(STEP_COUNTS, STEP_COUNTS[1:]):
        ratios = sorted((1.0 - a) / (1.0 - b) for a, b in zip(r[coarse], r[fine]) if b != 1.0)
        low, high, reached = median_interval(ratios)
        lines.append(f"  gap at k {coarse} over gap at k {fine}: median {statistics.median(ratios):.3f}, interval "
                     f"{low:.3f} to {high:.3f}; quartiles {ratios[len(ratios) // 4]:.3f} and "
                     f"{ratios[3 * len(ratios) // 4]:.3f}; {sum(x < 0 for x in ratios)} of {len(ratios)} change sign")
    first_order = [(4.0 * b - a) / 3.0 for a, b in zip(r[16], r[64])]
    low, high, reached = median_interval(first_order)
    lines.append(f"  limit for an error of first order, (4 R at k 64 - R at k 16)/3: median "
                 f"{statistics.median(first_order):.5f}, interval {low:.5f} to {high:.5f}")
    three_point = []
    for a, b, c in zip(r[4], r[16], r[64]):
        d1, d2 = b - a, c - b
        if d1 != 0 and 0 < d2 / d1 < 1:
            three_point.append(c - d2 * d2 / (d2 - d1))
    low, high, reached = median_interval(three_point)
    lines.append(f"  limit for a steady decrease of any ratio, from k 4, 16 and 64: {len(three_point)} vectors, the "
                 f"others' differences not shrinking in one direction; median {statistics.median(three_point):.5f}, "
                 f"interval {low:.5f} to {high:.5f}")
    lines.append("")


def crossing_row(band, a0, lines):
    lines.append("The size at which the loop starts, over cc2/cc1")
    for k in STEP_COUNTS:
        values = []
        for slot in DRAWN_SLOTS:
            ratio = float(band[(slot, V_MAX - 10.0, k)]["cc2_over_cc1"])
            points = [(d, a0[(slot, d, k)]) for d in SIZES if d > ratio and (slot, d, k) in a0]
            if len(points) < 2:
                continue
            mx = statistics.mean(p[0] for p in points)
            my = statistics.mean(p[1] for p in points)
            slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
            values.append((mx - my / slope) / ratio)
        low, high, reached = median_interval(values)
        lines.append(f"  k {k}: {len(values)} drawn vectors, median {statistics.median(values):.5f}, interval "
                     f"{low:.5f} to {high:.5f} (coverage {reached:.4f})")
    lines.append("")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reports R and the size at which the loop starts at every step "
                                                 "count of the second part.")
    parser.add_argument("part2_folder")
    parser.add_argument("output_folder")
    args = parser.parse_args(argv)
    band = read_band(os.path.join(args.part2_folder, "rate_part2_band.csv"))
    a0 = read_a0(os.path.join(args.part2_folder, "rate_part2_fits.csv"))
    lines = ["Two rows of the second part at every step count, written by analyze_rate_steps.py",
             f"arm {ARM}, drawn vectors only, first form of the fit, band's value at the period of {PERIOD} s", ""]
    band_row(band, a0, lines)
    crossing_row(band, a0, lines)
    os.makedirs(args.output_folder, exist_ok=True)
    path = os.path.join(args.output_folder, "rate_steps_report.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
