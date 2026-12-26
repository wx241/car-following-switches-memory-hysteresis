"""Computes readings of a run of the refinement test beside the report of analyze_refine.py.

The script reads two kinds of file of one run of the refinement design: RUN_FOLDER/analysis/refine_exponents.csv,
which analyze_refine.py writes, and the files of changes that the program refine_test writes, RUN_FOLDER/test/
refine_changes.csv unless --changes names them, once for each part of a run made in parts. It writes the readings to
OUTPUT_FILE. Run it from any folder with
    python -I summarize_refine.py RUN_FOLDER OUTPUT_FILE [--changes FILE ...]

The readings are these.
- The medians of the fitted exponents and of the exponents from the two ends alone, for each parameter, arm, memory
  and statistic, over the episodes that enter. Each median is also given with every episode left out placed below all
  others and placed above all others.
- The median size of the largest change at one and at sixteen steps per frame, along cc4 in the main computation,
  with the memory on and off, and the number of episodes on which the largest change with the memory on is the larger.
  The denominator of that count is every episode of the run, and an episode left out is counted as showing neither.
- The number of changes seen on every second point of the grid against the number on every point, along cc4 in the
  main computation, totalled over the episodes that enter.
- The number of changes at each step count along cc3 in the main computation with the memory on, for every episode
  that has any.
A change is formed only between two neighbouring rows of a curve that are both not failures, as analyze_refine.py
forms it, and on every second point only between two neighbouring points of that grid that are both not failures.

The script refuses an output file that exists, and then reads and writes nothing. Exit codes: 0 when the readings
were written, and 2 when the output file exists, an input is missing or malformed, or the arguments are wrong.
"""
import argparse
import collections
import csv
import importlib.util
import pathlib
import struct
import sys

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("analyze_refine",
                                               pathlib.Path(__file__).resolve().parent / "analyze_refine.py")
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)

STEP_COUNTS = analysis.STEP_COUNTS
SCORE = analysis.SCORE_SPEED


class InputError(Exception):
    """An input is missing or malformed."""


def single(x):
    """Rounds a double to the nearest single-precision value, as the program computed it."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def read_exponents(path):
    """Returns {(episode, parameter, arm, memory, statistic): row} for the rows of the score on the speed."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return {(int(r["episode"]), r["parameter"], r["arm"], r["memory"], r["statistic"]): r
                    for r in csv.DictReader(f) if r["score"] == SCORE}
    except (OSError, KeyError, ValueError) as error:
        raise InputError(f"{path} cannot be read as a table of exponents: {error!r}") from None


def entering(rows, parameter, arm):
    return sorted(e for (e, p, a, m, s), r in rows.items()
                  if p == parameter and a == arm and m == "on" and s == "C" and r["enters"] == "yes")


def three_medians(values, n_total):
    """The median over the values, and with the episodes left out placed below and above all others."""
    ordered = sorted(values)
    left_out = n_total - len(ordered)
    medians = [analysis.median_of(ordered) if ordered else None,
               analysis.median_of([float("-inf")] * left_out + ordered) if n_total else None,
               analysis.median_of(ordered + [float("inf")] * left_out) if n_total else None]
    return ", ".join(analysis.number(m) for m in medians)


def exponent_medians(lines, rows, episodes):
    lines.append("== Medians of the exponents over the episodes that enter, then with the episodes left out placed "
                 "below and above all others; fitted, then from the two ends alone")
    for parameter in analysis.REFINEMENT.parameters:
        for arm in analysis.REFINEMENT.arms:
            enter = entering(rows, parameter, arm)
            for memory in analysis.MEMORIES:
                for stat in analysis.STATISTICS:
                    fit = [float(rows[(e, parameter, arm, memory, stat)]["exponent_fit"]) for e in enter]
                    ends = [float(rows[(e, parameter, arm, memory, stat)]["exponent_ends"]) for e in enter]
                    lines.append(f"{parameter} {arm} memory {memory:3s} {stat}: {len(enter)} of {len(episodes)} "
                                 f"enter; fitted {three_medians(fit, len(episodes))}; from the ends "
                                 f"{three_medians(ends, len(episodes))}")


def largest_sizes(lines, rows, episodes):
    enter = entering(rows, "cc4", "main")
    lines.append("== The size of the largest change, along cc4 in the main computation, medians over the "
                 f"{len(enter)} episodes that enter")
    for k in (1, 16):
        on = [float(rows[(e, "cc4", "main", "on", "X")][f"value_k{k}"]) for e in enter]
        off = [float(rows[(e, "cc4", "main", "off", "X")][f"value_k{k}"]) for e in enter]
        larger = sum(a > b for a, b in zip(on, off))
        on_text = analysis.median_of(sorted(on)) if on else float("nan")
        off_text = analysis.median_of(sorted(off)) if off else float("nan")
        lines.append(f"k {k:2d}: memory on {on_text:.6g}, memory off {off_text:.6g}; the largest change with the "
                     f"memory on is the larger on {larger} of {len(episodes)} episodes, with "
                     f"{len(episodes) - len(enter)} left out counted as neither")


def read_curves(paths, parameters):
    """Returns {(episode, parameter, arm, memory, k): [(index, value, failure), ...]} for the rows of the score on the
    speed in the files of changes of every part. The rows of failure points are kept, so that no change is formed
    across them. A curve found in two files is refused."""
    curves = collections.defaultdict(list)
    for path in paths:
        part = collections.defaultdict(list)
        try:
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["parameter"] in parameters and r["score"] == SCORE:
                        key = (int(r["episode"]), r["parameter"], r["arm"], r["memory"], int(r["k"]))
                        part[key].append((int(r["index"]), single(float(r["objective"])), r["failure"] != "0"))
        except (OSError, KeyError, ValueError) as error:
            raise InputError(f"{path} cannot be read as a table of changes: {error!r}") from None
        twice = [key for key in part if key in curves]
        if twice:
            raise InputError(f"{path} holds {len(twice)} curves that another part holds, for example {twice[0]}")
        curves.update(part)
    return curves


def changed(a, b):
    """True if two neighbouring points, each (value, failure), are both not failures and differ."""
    return not a[1] and not b[1] and a[0] != b[0]


def jumps(points):
    """The sizes of the changes between neighbouring rows that are both not failures."""
    return [abs(b[1] - a[1]) for a, b in zip(points, points[1:]) if changed(a[1:], b[1:])]


def coarse_count(points):
    """The number of changes seen on every second point of the grid, from the rows of a curve with flat treads.

    A change is counted only between two neighbouring points of that coarser grid that are both not failures.
    """
    count, before, last_bucket, current = 0, points[0][1:], None, points[0][1:]
    for index, value, failure in points[1:]:
        bucket = (index + 1) // 2
        if last_bucket is not None and bucket != last_bucket:
            count += changed(before, current)
            before = current
        current, last_bucket = (value, failure), bucket
    if last_bucket is not None:
        count += changed(before, current)
    return count


def merging(lines, curves, episodes):
    lines.append("== Changes on every second point of the grid against changes on every point, along cc4 in the main "
                 f"computation, totals over the {len(episodes)} episodes that enter")
    for memory in analysis.MEMORIES:
        for k in STEP_COUNTS:
            full = sum(len(jumps(curves[(e, "cc4", "main", memory, k)])) for e in episodes)
            coarse = sum(coarse_count(curves[(e, "cc4", "main", memory, k)]) for e in episodes)
            ratio = f"{coarse / full:.4f}" if full else "undefined"
            lines.append(f"memory {memory:3s} k {k:2d}: every point {full:6d}, every second point {coarse:6d}, ratio "
                         f"{ratio}")


def cc3_counts(lines, curves):
    lines.append("== cc3, main computation, memory on: the number of changes at each step count, for every episode "
                 "with any")
    for e in sorted({key[0] for key in curves if key[1] == "cc3"}):
        counts = [len(jumps(curves[(e, "cc3", "main", "on", k)])) for k in STEP_COUNTS]
        if any(counts):
            lines.append(f"episode {e:4d}: {counts}")


def readings(run, changes=None):
    """The lines of the readings of a run, from its exponents and from its files of changes."""
    changes = [run / "test" / analysis.CHANGES_FILE_NAME] if not changes else changes
    rows = read_exponents(run / "analysis" / analysis.EXPONENTS_FILE_NAME)
    episodes = sorted({key[0] for key in rows})
    lines = [f"Readings of the refinement test in {run}, written by summarize_refine.py.",
             f"Episodes of the run: {len(episodes)}."]
    exponent_medians(lines, rows, episodes)
    largest_sizes(lines, rows, episodes)
    curves = read_curves(changes, {"cc3", "cc4"})
    lacking = [e for e in episodes if (e, "cc4", "main", analysis.MEMORY_ON, STEP_COUNTS[0]) not in curves]
    if lacking:
        raise InputError(f"the files of changes hold no curve of {len(lacking)} episodes of the run, first "
                         f"{lacking[:5]}; every part's file must be given")
    merging(lines, curves, entering(rows, "cc4", "main"))
    cc3_counts(lines, curves)
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Computes readings of a run of the refinement test.")
    parser.add_argument("run_folder", help="the run's folder, holding analysis/refine_exponents.csv and "
                                           "test/refine_changes.csv")
    parser.add_argument("output_file", help="the file to write the readings into")
    parser.add_argument("--changes", action="append", type=pathlib.Path, default=None,
                        help="a file of changes of the run, once for each part; RUN_FOLDER/test/refine_changes.csv "
                             "unless given")
    args = parser.parse_args(argv)
    run = pathlib.Path(args.run_folder)
    out = pathlib.Path(args.output_file)
    if out.exists():
        print(f"{out} exists, and the readings are never written over it. Nothing was written.", file=sys.stderr)
        return 2
    try:
        lines = readings(run, args.changes)
    except InputError as error:
        print(f"summarize_refine.py: error: {error}", file=sys.stderr)
        return 2
    # The mode "x" also refuses a file that appeared after the check above.
    with open(out, "x", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
