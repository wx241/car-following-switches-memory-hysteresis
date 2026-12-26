"""Reads the outputs of the program rate_test, one part at a time, and writes the report of each part.

Run it from any folder with
    python -I analyze_rate_test.py PART INPUT_FOLDER OUTPUT_FOLDER [--vectors FILE] [--part1 FOLDER]
                                   [--episodes FOLDER] [--ids FILE] [--noisy-replays FOLDER --noisy-episodes FOLDER
                                   --control-replays FOLDER --control-episodes FOLDER]
                                   [--synthetic FILE] [--synthetic-exact FILE]

PART is 1 to 6. INPUT_FOLDER has the files that rate_test writes for that part. --vectors names the file of vectors,
which the first and second parts need. --part1 names the folder of the first part's outputs, without which the second
part does not start. --episodes names the folder of the episodes, which the third to sixth parts need, and --ids the
list of identifiers of the fourth part's episodes. --noisy-episodes names the folder of the episodes with a noisy
leader that rate_test_noisy_leaders.py writes from the other followers of the run, and --noisy-replays the folder of
the third part's outputs behind them; --control-episodes and --control-replays name the same for the noise from the
replayed positions of those followers, the control. With all four, the third part compares each replay's areas
behind the noisy leaders with its areas behind the recorded leaders. --synthetic and --synthetic-exact name the files
of shares that rate_test_synthetic_check.py writes with --shares-out, on the continuous form and on the exact binning;
the reports print their ranges beside every interval of an area and the share read as no persistent part seen, and
"not given" without them. Every output is written into OUTPUT_FOLDER, and
the script refuses to overwrite any. The exit status is 0 when the report is written, 2 for
malformed input, wrong arguments or an existing output, and 3 when the outputs are not complete or not consistent with
the program's list of jobs. In the last two cases nothing is written.

The binary files are mapped from disk with a dtype built from their text headers, and no file is read whole into
Python objects. Before any number is formed, the list of jobs is compared with the records: every job is present,
in its place, with its count of records, and in the second part with its number of bins and no empty bin in a kept
replicate.

The first part. For every start and k the amplitude is the range of the speed difference over the window. The level
of rest of a quantity at a leader speed and k is its largest size over the starts of the optimal velocity model and of
the intelligent driver model at the vector of idm_screened; at 32 m/s the levels of 20 m/s apply. A run is described
by its amplitude (lib.describe_amplitudes) and by its gap, steady or moving, and the runs of an arm and vector at a
speed are given one class. The rows of the patterns are medians over the drawn vectors with distribution-free
intervals, each value carrying its range, in three versions: over what enters, with what is left out placed below,
and with it placed above.

The second part. For every arm, vector, range or size and k, the areas at the five longest periods are fitted in the
four forms. An arm's replicates count as identical at a leader if the spread of their own areas, the largest less the
smallest, is at or below the larger of the spreads of the optimal velocity model and of the intelligent driver model
at idm_screened at the same leader and k, and a fit counts them as identical if they are so at all five leaders. Then
A0 comes from the fourth form, with the span over the four forms as its range. Otherwise the reported interval joins
the intervals of the first three forms, each made by resampling the replicates with lib.resample_counts, keyed by the
block, the slot and the leader and not by the arm. At k = 64 no control runs, so every fit there counts its
replicates as differing.

Ni's longitudinal control model runs in the first and second parts only, at its published values, ni_published, and
at the drawn vectors of ni_10_20. Its gap is the test's gap, and its equilibrium spacing less the leader's length of
lib.NI_LEADER_LENGTH is the gap in equilibrium. In the first part its rows are, over the drawn vectors, the share of
each vector's starts at rest at k = 16, at the speeds from 6 to 20 m/s at which its equilibrium is stable by the
rightmost root of lib.ni_relaxation_times, judged by the amplitude, by the gap and by the distance from the equilibrium
spacing, and the rate of its gap behind the leader at 32 m/s over the model's own rate. In the second part they are A0
over the area at 1,280 s at each size and A1 over the lag integral times P at each k. The published vector is shown
beside each row and enters no interval.

The third and sixth parts read the replays and the episodes, the fourth the rings and the episodes, and the fifth the
replays of the starts of each group.
"""
import argparse
import csv
import functools
import hashlib
import io
import json
import math
import pathlib
import sys

import numpy as np

# Run with -I, the script's own folder is not on the path, so the shared module is found through it.
HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE))
import rate_test_lib as lib  # noqa: E402
from rate_test_lib import CompletenessError, InputError  # noqa: E402

ARMS = ("ovm", "matching_band", "coasting_band", "laval_leclercq", "idm", "w99_sumo", "w99_sumo_memoryless",
        "w99_sumo_sign", "w99_chaudhari", "w99_chaudhari_rule", "ni", "ni_double")
CONTROL_ARMS = ARMS[:4]
W99_ARMS = ARMS[5:10]
MEMORY_ARMS = ("w99_sumo", "w99_sumo_sign", "w99_chaudhari")
BLOCKS = ("control", "w99_sumo", "w99_chaudhari", "idm_10_20", "idm_2_8", "idm_box", "idm_screened", "ni_published",
          "ni_10_20")
BLOCK_CODES = {b: i for i, b in enumerate(BLOCKS)}
IDM_BLOCKS = ("idm_10_20", "idm_2_8", "idm_box", "idm_screened")
NI_BLOCKS = ("ni_published", "ni_10_20")
NI_ARMS = ("ni", "ni_double")
REST_CONTROLS = (("ovm", "control", 0), ("idm", "idm_screened", 0))
REGIMES = ("emergency", "closing", "following", "free", "none")

# The range over the cases of the synthetic check of the three shares of the interval in use, those that contain the
# truth, lie wholly above it and lie wholly below it, as {"contains": (lowest, highest), "above": ..., "below": ...},
# from the files of shares that rate_test_synthetic_check.py writes and --synthetic and --synthetic-exact name: on the
# continuous form, and on the exact binning. None when no file is given.
SYNTHETIC_SHARES = None
SYNTHETIC_EXACT_SHARES = None
# The synthetic check's share of vectors without a persistent part that read as "no persistent part seen" over the
# five sizes, from the file that --synthetic names; None when none is given.
NONE_SEEN_SHARE = None
# What a file of shares must say it holds: the way of drawing the phases of the program's warm-ups, and the interval
# in use, which INTERVAL_CANDIDATE names.
SYNTHETIC_SPAN = "extra over 600 s"
SYNTHETIC_INTERVAL = ["resampling", "joined"]
# The candidate interval of an area of an arm whose replicates differ: "resample" or "jackknife".
INTERVAL_CANDIDATE = "resample"

# The first part.
STATEMENT_FIRST = lib.PART1_SPEEDS.index(6.0)
NEAR_LEVEL_FACTOR = 10.0
CLASSES = ("single-valued", "interval-valued", "at rest in the limit of the step", "self-oscillation",
           "a gap that still grows", "mixed", "every run collided", "every run on the divide")
FAST = lib.PART1_SPEEDS.index(32.0)

# The second part.
LONG = tuple(range(13 - 5, 13))
SIZES = tuple((lib.SIZE_V_MAX, v) for v in lib.SIZE_V_MINS)
CONFIGS = tuple(lib.PERIOD_RANGES) + SIZES[:-1]
STEADY_PERIOD = LONG[-1]
STEADY_MIDDLE = 15.0

# The third to sixth parts, in seconds, converted to frames with the rate of each episode.
SMOOTH_SECONDS = 1.1
MAX_WINDOW_SECONDS = 5.0
CYCLE_DEPTHS = (0.5, 1.0, 2.0)
CYCLE_DEPTH = 1.0
RESIDUAL_FIT_SECONDS = 5.1
NOISE_BLOCK_SECONDS = 5.0
GAP_LIMIT = 200.0
NOISE_ENTROPY = 20261123
FINAL_SECONDS = 10.0
RING_LENGTH, EDIE_SECONDS, EDIE_METRES, LAST_SECONDS = 260.0, 20.0, 65.0, 300.0

OUTPUTS = {1: ("rate_part1_report.txt", "rate_part1_classes.csv", "rate_part1_rows.csv", "rate_part1_levels.csv",
               "rate_part1_controls.csv", "rate_part1_listed.csv"),
           2: ("rate_part2_report.txt", "rate_part2_fits.csv", "rate_part2_areas.csv", "rate_part2_band.csv",
               "rate_part2_rows.csv", "rate_part2_readings.csv", "rate_part2_steady.csv"),
           3: ("rate_part3_report.txt", "rate_part3_cycles.csv", "rate_part3_replays.csv", "rate_part3_fits.csv",
               "rate_part3_vehicles.csv", "rate_part3_leader_noise.csv"),
           4: ("rate_part4_report.txt", "rate_part4_recorded_cars.csv", "rate_part4_recorded_edie.csv",
               "rate_part4_summary.csv"),
           5: ("rate_part5_report.txt", "rate_part5_groups.csv"),
           6: ("rate_part6_report.txt", "rate_part6_cycles.csv", "rate_part6_replays.csv", "rate_part6_fits.csv",
               "rate_part6_vehicles.csv")}


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------

def csv_text(header, rows):
    """The table as CSV text, a cell with a comma or a quote quoted."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([cell_text(x) for x in row])
    return out.getvalue()


def csv_columns(header, columns):
    """A table given as columns of numpy arrays as CSV text; a float that is not a number is an empty cell."""
    texts = []
    for column in columns:
        if column.dtype.kind == "f":
            text = np.array([repr(x) for x in column.astype(float).tolist()], dtype=object)
            text[~np.isfinite(column)] = ""
        else:
            text = column.astype(str).astype(object)
        texts.append(text)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    if texts:
        writer.writerows(np.column_stack(texts).tolist())
    return out.getvalue()


def cell_text(x):
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "1" if x else "0"
    if isinstance(x, (float, np.floating)):
        return "" if math.isnan(x) else repr(float(x))
    if isinstance(x, np.integer):
        return str(int(x))
    return str(x)


def fmt(x):
    if x is None:
        return "none"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    x = float(x)
    return "none" if math.isnan(x) else f"{x:.6g}"


def expect_complete(condition, what):
    if not condition:
        raise CompletenessError(what)


def known(values, allowed, path, what):
    bad = sorted(set(values.tolist()) - set(allowed))
    if bad:
        raise InputError(f"{path}: unknown {what} {', '.join(bad)}")


def median_or_nan(x):
    x = np.asarray(x, dtype=float)
    return float(np.median(x)) if x.size else math.nan


def interval_text(iv):
    if iv is None:
        return "none, too few values"
    text = f"[{fmt(iv[0])}, {fmt(iv[1])}]"
    return text + (f" with a coverage of {iv[2]:.3f}" if len(iv) > 2 else "")


def synthetic_line():
    if SYNTHETIC_SHARES is None:
        return "the range of the synthetic check's shares over its cases: not given"
    line = "the range of the synthetic check's shares over its cases: " + "; ".join(
        f"{name} {SYNTHETIC_SHARES[name][0]:.4f} to {SYNTHETIC_SHARES[name][1]:.4f}"
        for name in ("contains", "above", "below"))
    if SYNTHETIC_EXACT_SHARES is not None:
        line += "; on the exact binning, " + "; ".join(
            f"{name} {SYNTHETIC_EXACT_SHARES[name][0]:.4f} to {SYNTHETIC_EXACT_SHARES[name][1]:.4f}"
            for name in ("contains", "above", "below"))
    return line


def read_shares(path, form):
    """The file of shares of the synthetic check, checked to be of the form named, of the program's way of drawing the
    phases and of the interval in use."""
    try:
        shares = json.loads(pathlib.Path(path).read_text(encoding="ascii"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InputError(f"{path} is not a file of shares: {exc}") from exc
    if not isinstance(shares, dict) or (shares.get("form"), shares.get("span"), shares.get("interval")) != (
            form, SYNTHETIC_SPAN, SYNTHETIC_INTERVAL):
        raise InputError(f"{path} is not a file of shares of the {form} form for {SYNTHETIC_SPAN} and the interval "
                         f"{' '.join(SYNTHETIC_INTERVAL)}")
    if INTERVAL_CANDIDATE != "resample":
        raise InputError("the file of shares is of the resampling interval, which is not the interval in use")
    return shares


def set_synthetic(args):
    """Takes the synthetic check's shares from the files that the options name."""
    global SYNTHETIC_SHARES, SYNTHETIC_EXACT_SHARES, NONE_SEEN_SHARE
    SYNTHETIC_SHARES = SYNTHETIC_EXACT_SHARES = NONE_SEEN_SHARE = None
    if args.synthetic is not None:
        shares = read_shares(args.synthetic, "continuous")
        SYNTHETIC_SHARES = {name: tuple(shares["range"][name]) for name in ("contains", "above", "below")}
        NONE_SEEN_SHARE = shares["none_seen"]
    if args.synthetic_exact is not None:
        shares = read_shares(args.synthetic_exact, "exact")
        SYNTHETIC_EXACT_SHARES = {name: tuple(shares["range"][name]) for name in ("contains", "above", "below")}


def facts_text(iv, theory, rival):
    if iv is None:
        return "no interval"
    has_theory, has_rival = lib.two_facts(iv, theory, rival)
    parts = []
    for name, value, has in (("theory's", theory, has_theory), ("rival's", rival, has_rival)):
        if value is None:
            parts.append(f"no {name} value")
        else:
            parts.append(f"contains the {name} value {fmt(value)}: {fmt(has)}")
    return "; ".join(parts)


class Report:
    """The lines of a report, and the number of intervals in it, which it prints at its top."""

    def __init__(self, title):
        self.title, self.lines, self.intervals = title, [], 0

    def add(self, *lines):
        self.lines.extend(lines)

    def interval(self, label, iv, theory=None, rival=None, differ=False):
        self.intervals += iv is not None
        self.lines.append(f"{label}: {interval_text(iv)}; {facts_text(iv, theory, rival)}")
        if differ:
            self.lines.append("  " + synthetic_line())

    def text(self):
        head = [self.title, "", f"Intervals in this report: {self.intervals}", ""]
        return "\n".join(head + self.lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# Values of vectors and the rows over them
# ---------------------------------------------------------------------------------------------------------------------

def vector_value(points, lows, highs, left_out):
    """A vector's value: the medians of its runs' values and of the ends of their ranges, also with the runs left out
    placed below and above all others."""
    below, above = np.full(left_out, -np.inf), np.full(left_out, np.inf)
    return {"point": median_or_nan(points), "low": median_or_nan(lows), "high": median_or_nan(highs),
            "low_below": median_or_nan(np.concatenate([below, lows])),
            "high_below": median_or_nan(np.concatenate([below, highs])),
            "low_above": median_or_nan(np.concatenate([lows, above])),
            "high_above": median_or_nan(np.concatenate([highs, above])),
            "entering": len(points), "left_out": left_out}


def plain_value(point, low=None, high=None):
    """A vector's value with its range; a value or an end that is not finite leaves the vector out."""
    low = point if low is None else low
    high = point if high is None else high
    if not all(np.isfinite(x) for x in (point, low, high)):
        return left_value()
    return {"point": point, "low": low, "high": high, "low_below": low, "high_below": high, "low_above": low,
            "high_above": high, "entering": 1, "left_out": 0}


def left_value():
    return {"point": math.nan, "low": math.nan, "high": math.nan, "low_below": -math.inf, "high_below": -math.inf,
            "low_above": math.inf, "high_above": math.inf, "entering": 0, "left_out": 1}


def finite_pairs(lows, highs):
    lows, highs = np.asarray(lows, dtype=float), np.asarray(highs, dtype=float)
    keep = np.isfinite(lows) & np.isfinite(highs)
    return lows[keep], highs[keep]


def row_over_vectors(values):
    """The median over the drawn vectors (slots above 0) with its interval in three versions, from a dictionary of
    slot to vector value."""
    drawn = [values[s] for s in sorted(values) if s > 0]
    points = np.array([v["point"] for v in drawn], dtype=float)
    finite = points[np.isfinite(points)]
    lows, highs = finite_pairs([v["low"] for v in drawn], [v["high"] for v in drawn])
    return {"vectors": len(drawn), "entering": int(lows.size), "median": median_or_nan(finite),
            "interval": lib.median_interval_of_ranges(lows, highs) if lows.size else None,
            "below": lib.median_interval_of_ranges([v["low_below"] for v in drawn], [v["high_below"] for v in drawn])
            if drawn else None,
            "above": lib.median_interval_of_ranges([v["low_above"] for v in drawn], [v["high_above"] for v in drawn])
            if drawn else None,
            "midpoint": values[0]["point"] if 0 in values else None,
            "quartiles": tuple(np.quantile(finite, (0.25, 0.75))) if finite.size else (math.nan, math.nan),
            "extremes": (float(finite.min()), float(finite.max())) if finite.size else (math.nan, math.nan),
            "points": finite, "lows": lows, "highs": highs}


CARRYING = "  this interval was named before the run"


def report_row(report, table, name, row, theory, rival, standing, differ=False, carrying=False, compact=False):
    """Prints one row of the table of patterns with its three intervals and adds it to the table of rows; compact
    prints it on one line."""
    if compact:
        compact_row(report, name, row, theory, rival)
    else:
        full_row(report, name, row, theory, rival, standing, differ, carrying)
    iv = row["interval"]
    facts = lib.two_facts(iv, theory, rival) if iv is not None else (None, None)
    table.append((name, standing, row["vectors"], row["entering"], row["median"],
                  iv[0] if iv else None, iv[1] if iv else None, iv[2] if iv else None,
                  row["below"][0] if row["below"] else None, row["below"][1] if row["below"] else None,
                  row["above"][0] if row["above"] else None, row["above"][1] if row["above"] else None,
                  row["midpoint"], theory, rival, facts[0], facts[1]))


def compact_row(report, name, row, theory, rival):
    report.intervals += sum(row[x] is not None for x in ("interval", "below", "above"))
    report.add(f"  {name}: median {fmt(row['median'])} over {row['entering']} of {row['vectors']}; "
               f"{interval_text(row['interval'])}; left out below {interval_text(row['below'])}, above "
               f"{interval_text(row['above'])}; {facts_text(row['interval'], theory, rival)}")


def full_row(report, name, row, theory, rival, standing, differ, carrying):
    report.add("", f"{name} ({standing})", *((CARRYING,) if carrying else ()),
               f"  median over {row['entering']} of {row['vectors']} drawn vectors: {fmt(row['median'])}; midpoint "
               f"{fmt(row['midpoint'])}; quartiles {fmt(row['quartiles'][0])} and {fmt(row['quartiles'][1])}; "
               f"extremes {fmt(row['extremes'][0])} and {fmt(row['extremes'][1])}")
    report.interval("  interval over what enters", row["interval"], theory, rival, differ)
    report.interval("  with what is left out placed below", row["below"], theory, rival)
    report.interval("  with what is left out placed above", row["above"], theory, rival)
    contain = int(np.count_nonzero((row["lows"] <= theory) & (theory <= row["highs"]))) if theory is not None else None
    if contain is not None:
        report.add(f"  vectors whose own range contains the theory's value: {contain} of {row['entering']}")
    if rival is not None:
        p = row["points"]
        report.add(f"  vectors above, below and at the rival's value: {int(np.sum(p > rival))}, "
                   f"{int(np.sum(p < rival))}, {int(np.sum(p == rival))}")


ROW_COLUMNS = ("row", "standing", "vectors", "entering", "median", "low", "high", "coverage", "low_left_out_below",
               "high_left_out_below", "low_left_out_above", "high_left_out_above", "midpoint", "theory", "rival",
               "contains_theory", "contains_rival")


# ---------------------------------------------------------------------------------------------------------------------
# The first part: reading and checking
# ---------------------------------------------------------------------------------------------------------------------

def read_run_record(folder):
    """From the run's record: the blocks it was restricted to (None for every block), the kept cycles, and the
    values of every vector it read, by block and slot."""
    path = folder / "rate_test_record.txt"
    if not path.is_file():
        raise InputError(f"{path} is missing; the program writes it when a run ends")
    out, section = {"blocks": None, "kept_cycles": None, "vectors": {}}, None
    for line in path.read_text().splitlines():
        if line.startswith("Blocks:"):
            words = line.split()[1:]
            out["blocks"] = None if words == ["every", "block"] else set(words)
        elif line.startswith("Kept cycles:"):
            out["kept_cycles"] = int(line.split()[-1])
        elif line.startswith("Vectors read:"):
            section = "vectors"
        elif section == "vectors" and line.startswith("  "):
            record_vector(out["vectors"], line, path)
        else:
            section = None
    return out


def record_vector(table, line, path):
    head, _, values = line.strip().partition(":")
    words = head.split()
    try:
        table[(words[0], int(words[2]))] = tuple(float(np.float32(x.split("=")[1])) for x in values.split())
    except (IndexError, ValueError) as exc:
        raise InputError(f"{path}: a line of the vectors read does not parse: {line}") from exc


def tie_vectors(record, vectors):
    """Refuses a file of vectors whose values differ from those the run read."""
    for key, values in record["vectors"].items():
        if vectors.get(key) != values:
            raise InputError(f"the file of vectors differs from the vectors the run read at {key[0]} slot {key[1]}")


def read_part1(folder, vectors):
    record = read_run_record(folder)
    tie_vectors(record, vectors)
    path = folder / "part1_jobs.csv"
    jobs = lib.read_columns(path, ints=("job", "slot", "speed_index", "first_record", "records"), floats=("speed",),
                            texts=("arm", "block"))
    known(jobs["arm"], ARMS, path, "arm")
    known(jobs["block"], BLOCKS, path, "block")
    speeds = np.array(lib.PART1_SPEEDS)
    index = jobs["speed_index"]
    if np.any((index < 0) | (index >= speeds.size)) or not np.array_equal(speeds[index % speeds.size], jobs["speed"]):
        raise InputError(f"{path}: a speed does not match its index")
    info, rec = lib.read_records(folder / "part1_starts.bin", "part1_starts")
    check_part1(jobs, info, rec, record["blocks"])
    return jobs, rec


def check_part1(jobs, info, rec, ran):
    n, per = len(jobs["job"]), len(lib.PART1_KS)
    expect_complete(np.array_equal(jobs["job"], np.arange(n)), "part1_jobs.csv: the jobs are not numbered 0 to n - 1")
    starts = np.where(np.isin(jobs["arm"], MEMORY_ARMS), 2, 1) * lib.STARTS_PER_MEMORY
    expect_complete(np.array_equal(jobs["records"], starts * per), "part1_jobs.csv: a job does not own five records "
                    "for each of its starts")
    first = np.concatenate([[0], np.cumsum(jobs["records"])[:-1]]).astype(np.int64)
    expect_complete(np.array_equal(jobs["first_record"], first), "part1_jobs.csv: a job's first record is not where "
                    "the records of the jobs before it end")
    expect_complete(info["records"] == int(jobs["records"].sum()), "part1_starts.bin has another number of records "
                    "than the jobs own")
    expect_complete(np.array_equal(np.asarray(rec["job"]), np.repeat(jobs["job"], jobs["records"])),
                    "part1_starts.bin: a record's job differs from the job that owns its place, or a job wrote none")
    ks = np.asarray(rec["k"]).reshape(-1, per)
    expect_complete(bool(np.all(ks == np.array(lib.PART1_KS))), "part1_starts.bin: the steps of a start are not "
                    "1, 2, 4, 8 and 16 in order")
    start = np.asarray(rec["start"][::per])
    expect_complete(bool(np.all((start >= 0) & (start < lib.STARTS_PER_MEMORY))), "part1_starts.bin: a start index "
                    "lies outside 0 to 119")
    check_part1_grid(jobs, ran)


def check_part1_grid(jobs, ran=None):
    """Every vector of a block that ran has every leader speed, the two controls of the level of rest are there,
    and the intelligent driver model has every block the run was not restricted from."""
    speeds, blocks = {}, {}
    for arm, block, slot, v in zip(jobs["arm"], jobs["block"], jobs["slot"], jobs["speed_index"]):
        speeds.setdefault((arm, block, int(slot)), []).append(int(v))
        blocks.setdefault(arm, set()).add(block)
    for (arm, block, slot), got in speeds.items():
        want = len(lib.PART1_SPEEDS) if arm in lib.FAST_LEADER_ARMS else lib.COMMON_SPEEDS
        expect_complete(sorted(got) == list(range(want)), f"part 1: {arm} at {block} {slot} lacks a leader speed or "
                        "has one twice")
    for arm, block, slot in REST_CONTROLS:
        expect_complete((arm, block, slot) in speeds, f"part 1 has no runs of {arm} at {block} {slot}, which the "
                        "level of rest needs")
    for arm, got in blocks.items():
        want = set(IDM_BLOCKS) if arm == "idm" else (set(NI_BLOCKS) if arm in NI_ARMS else got)
        want = want if ran is None else want & (set(ran) | {"control"})
        expect_complete(want <= got, f"part 1 runs {arm} without the blocks {', '.join(sorted(want - got))}")


# ---------------------------------------------------------------------------------------------------------------------
# The first part: the starts as arrays
# ---------------------------------------------------------------------------------------------------------------------

K_FIELDS = ("dv_range", "gap_slope", "mean_spacing", "final_spacing", "collided", "period", "mean_speed")
HALF_FIELDS = ("slope_first_half", "slope_second_half", "spacing_low_first_half", "spacing_high_first_half",
               "spacing_low_second_half", "spacing_high_second_half")


def part1_starts(jobs, rec):
    """One row per start: its job's codes, its own numbers, and arrays of shape (starts, 5) over the steps."""
    per = len(lib.PART1_KS)
    counts = jobs["records"] // per
    job = np.repeat(np.arange(len(counts)), counts)
    s = {"job": job, "offsets": (jobs["first_record"] // per).astype(np.int64)}
    s["arm"] = np.array([ARMS.index(a) for a in jobs["arm"]], dtype=np.int64)[job]
    s["block"] = np.array([BLOCK_CODES[b] for b in jobs["block"]], dtype=np.int64)[job]
    s["slot"], s["speed_index"] = jobs["slot"][job], jobs["speed_index"][job]
    for name in ("start", "memory", "start_spacing", "start_speed", "leader_speed"):
        s[name] = np.asarray(rec[name][::per])
    for name in K_FIELDS:
        s[name] = np.asarray(rec[name]).reshape(-1, per)
    for name in HALF_FIELDS:
        s[name] = np.asarray(rec[name][per - 1::per])
    expect_complete(np.array_equal(s["leader_speed"], np.array(lib.PART1_SPEEDS)[s["speed_index"]]),
                    "part1_starts.bin: a start's leader speed differs from its job's")
    add_regimes(s, rec, per)
    s["collided_any"] = np.any(s["collided"] != 0.0, axis=1)
    return s


def add_regimes(s, rec, per):
    counts = {r: np.asarray(rec[f"window_{r}"]).reshape(-1, per) for r in REGIMES}
    total = sum(counts.values())
    s["band_regimes"] = (counts["closing"] == 0) & (counts["none"] == 0)
    s["following_only"] = counts["following"] == total
    s["with_closing"] = counts["closing"] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        s["shares16"] = np.column_stack([counts[r][:, -1] / total[:, -1] for r in REGIMES])


def start_mask(s, arm, block=None, slot=None):
    mask = s["arm"] == ARMS.index(arm)
    if block is not None:
        mask &= s["block"] == BLOCK_CODES[block]
    if slot is not None:
        mask &= s["slot"] == slot
    return mask


def vector_column(s, vectors, index):
    """A parameter of each start's vector, by its index in the vector, or NaN for the controls."""
    keys, inverse = np.unique(s["block"] * 100000 + s["slot"], return_inverse=True)
    values = []
    for key in keys:
        p = vectors.get((BLOCKS[int(key // 100000)], int(key % 100000)))
        values.append(p[index] if p is not None and index < len(p) else math.nan)
    return np.array(values, dtype=float)[inverse]


def equilibrium(arm, p, v):
    """The closed-form equilibrium gap of a control, of the intelligent driver model or of Ni's model at the leader
    speeds v, NaN where it has none. For Ni's model it is the spacing in equilibrium less the leader's length."""
    v = np.asarray(v, dtype=float)
    if arm == "ovm":
        return np.where(v <= lib.SPEED_CAP, lib.OVM_S0 + lib.OVM_T * v, np.nan)
    if p is None:
        raise InputError(f"the file of vectors lacks a vector of {arm} that the analysis needs")
    if arm in NI_ARMS:
        below = v < p[1]
        return np.where(below, lib.ni_equilibrium_spacing(np.where(below, v, 0.0), p) - lib.NI_LEADER_LENGTH, np.nan)
    out = np.full(v.shape, np.nan)
    for i, x in enumerate(v.flat):
        if x < p[0]:
            out.flat[i] = lib.idm_equilibrium_spacing(float(x), p)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The first part: the levels of rest, the descriptions and the classes
# ---------------------------------------------------------------------------------------------------------------------

LEVELS = ("amplitude", "growth", "distance", "spread")


def rest_values(s, mask, eq):
    """The quantities of the level of rest of each start; the spread is formed over the starts of a speed."""
    return {"amplitude": s["dv_range"][mask], "growth": np.abs(s["gap_slope"][mask]),
            "distance": np.abs(s["mean_spacing"][mask] - eq[:, None]), "spread": s["mean_spacing"][mask]}


def levels_of_rest(s, vectors):
    """The levels of rest at each leader speed and k, and each control's own largest values."""
    speeds = np.array(lib.PART1_SPEEDS)
    own = {}
    for arm, block, slot in REST_CONTROLS:
        mask = start_mask(s, arm, block, slot)
        index = s["speed_index"][mask]
        values = rest_values(s, mask, equilibrium(arm, vectors.get((block, slot)), speeds[index]))
        for name, x in values.items():
            table = np.zeros((speeds.size, len(lib.PART1_KS)))
            for i in range(lib.COMMON_SPEEDS):
                chosen = x[index == i]
                chosen = chosen[np.all(np.isfinite(chosen), axis=1)]
                if chosen.size:
                    table[i] = np.ptp(chosen, axis=0) if name == "spread" else chosen.max(axis=0)
            own[(arm, name)] = table
    level = {name: np.maximum(own[("ovm", name)], own[("idm", name)]) for name in LEVELS}
    for table in level.values():
        table[lib.COMMON_SPEEDS:] = table[lib.COMMON_SPEEDS - 1]
    return level, own


def describe_starts(s, level):
    s["desc"] = lib.describe_amplitudes(s["dv_range"], level["amplitude"][s["speed_index"]])
    s["e1"], s["e2"] = lib.exponent_arrays(s["dv_range"])
    s["outward"] = s["spacing_low_second_half"] > s["spacing_high_first_half"]
    s["moving"] = s["outward"] | (s["spacing_high_second_half"] < s["spacing_low_first_half"])
    rest = np.abs(s["gap_slope"][:, -1]) <= level["growth"][s["speed_index"], -1]
    s["steady"] = ~s["moving"] | rest


def job_count(s, mask):
    return np.add.reduceat(mask.astype(np.int64), s["offsets"])


def job_spread(s, values, mask):
    x = np.where(mask[:, None], values, np.nan)
    with np.errstate(invalid="ignore"):
        return np.fmax.reduceat(x, s["offsets"], axis=0) - np.fmin.reduceat(x, s["offsets"], axis=0)


def job_classes(s, jobs, level):
    """The counts of each job's runs by description, and its class, as arrays over the jobs."""
    ok = ~s["collided_any"]
    c = {d: job_count(s, ok & (s["desc"] == i)) for i, d in enumerate(lib.DESCRIPTIONS)}
    c["entering"], c["collided"] = job_count(s, ok), job_count(s, ~ok)
    c["steady"], c["outward"] = job_count(s, ok & s["steady"]), job_count(s, ok & s["outward"])
    c["spread"] = job_spread(s, s["mean_spacing"], ok)
    c["spread_at_leader"] = job_spread(s, s["mean_spacing"], ok & (s["start"] < lib.STARTS_AT_LEADER_SPEED))
    drift = np.fmax.reduceat(np.where(ok[:, None], np.abs(s["gap_slope"]), np.nan), s["offsets"], axis=0)
    c["drift"] = lib.describe_amplitudes(np.nan_to_num(drift), level["growth"][jobs["speed_index"]])
    c["violation"] = interval_violations(s, c["spread"], ok, level) > 0
    c["class"] = class_codes(c, level["spread"][jobs["speed_index"], -1])
    for name, mask in (("following_only", s["following_only"][:, -1]), ("band_regimes", s["band_regimes"][:, -1]),
                       ("with_closing", s["with_closing"][:, -1])):
        c[name] = job_count(s, ok & mask)
    c["near_below"], c["near_above"] = nearest_exponents(s, ok)
    return c


def interval_violations(s, spread, ok, level):
    """For each job, the starts at the leader's speed that began between the smallest and largest mean spacing and
    moved by more than the level of rest."""
    ms = np.where(ok[:, None], s["mean_spacing"], np.nan)
    with np.errstate(invalid="ignore"):
        lo = np.fmin.reduceat(ms, s["offsets"], axis=0)[s["job"], -1]
    hi = lo + spread[s["job"], -1]
    between = ok & (s["start"] < lib.STARTS_AT_LEADER_SPEED) & (s["start_spacing"] >= lo) & (s["start_spacing"] <= hi)
    moved = np.abs(s["final_spacing"][:, -1] - s["start_spacing"]) > level["distance"][s["speed_index"], -1]
    return job_count(s, between & moved)


def class_codes(c, spread_level):
    """The class of each job. A run on the divide is counted on its own and does not decide the class, which is
    that of the other runs. The spread of the mean spacings is compared with the controls' own largest spread."""
    runs = c["entering"]
    others = runs - c["on the divide"]
    rest_steady = (c["at rest"] == others) & (c["steady"] == runs)
    single = rest_steady & (c["spread"][:, -1] <= spread_level)
    interval = rest_steady & ~single & ~c["violation"]
    limit = (c["at rest"] + c["of the size of the step"] == others) & ((c["drift"] == 2) | (c["steady"] == runs))
    own = (c["keeps its size"] == others) & (c["steady"] == runs)
    grows = (c["outward"] == runs) & (c["drift"] == 3)
    return np.select([runs == 0, others == 0, single, interval, limit, own, grows], [6, 7, 0, 1, 2, 3, 4],
                     default=5)


def nearest_exponents(s, ok):
    has = (ok & (s["desc"] >= 2) & (s["desc"] != lib.ON_THE_DIVIDE))[:, None]
    both = np.column_stack([s["e1"], s["e2"]])
    below = np.where(has & (both < lib.EXPONENT_DIVIDE), both, -np.inf).max(axis=1)
    above = np.where(has & (both >= lib.EXPONENT_DIVIDE), both, np.inf).min(axis=1)
    return np.maximum.reduceat(below, s["offsets"]), np.minimum.reduceat(above, s["offsets"])


def classes_rows(jobs, c, level):
    rows = []
    for j in range(len(jobs["job"])):
        v = jobs["speed_index"][j]
        rows.append((jobs["arm"][j], jobs["block"][j], jobs["slot"][j], jobs["speed"][j], c["entering"][j],
                     c["collided"][j], *(c[d][j] for d in lib.DESCRIPTIONS), c["steady"][j],
                     c["entering"][j] - c["steady"][j], CLASSES[c["class"][j]], lib.DESCRIPTIONS[c["drift"][j]],
                     level["amplitude"][v, -1], level["growth"][v, -1], level["distance"][v, -1],
                     level["spread"][v, -1],
                     *c["spread"][j], c["near_below"][j], c["near_above"][j],
                     c["at rest"][j] + c["no exponent"][j], c["following_only"][j], c["band_regimes"][j],
                     c["with_closing"][j]))
    return rows


CLASS_COLUMNS = ("arm", "block", "slot", "speed", "runs", "collided") + tuple(
    d.replace(" ", "_") for d in lib.DESCRIPTIONS) + (
    "steady", "moving", "class", "drift", "level_amplitude_k16", "level_growth_k16", "level_distance_k16",
    "level_spread_k16") + tuple(
    f"spread_mean_spacing_k{k}" for k in lib.PART1_KS) + (
    "exponent_nearest_below", "exponent_nearest_above", "without_step_ratio", "window_following_only",
    "window_band_regimes", "window_with_closing")


# ---------------------------------------------------------------------------------------------------------------------
# The first part: the rows of the patterns
# ---------------------------------------------------------------------------------------------------------------------

def q_ratio(s):
    """q at k = 16 over q at k = 1 of each run, 16 times its step ratio, the ends of its range, the runs that enter
    and the runs left out. A run at rest has no step ratio and is neither: it is counted in a row of its own. A run
    without an exponent for another reason, or that collided, is left out."""
    a = s["dv_range"]
    i1, i4, i16 = (lib.PART1_KS.index(k) for k in (1, 4, 16))
    with np.errstate(divide="ignore", invalid="ignore"):
        point = 16.0 * a[:, i16] / a[:, i1]
        other = 16.0 * (a[:, i16] / a[:, i4]) ** 2
    entering = (s["desc"] >= 2) & ~s["collided_any"]
    left = (s["desc"] == 1) | s["collided_any"]
    return point, np.fmin(point, other), np.fmax(point, other), entering, left


def values_by_vector(s, mask, points, lows, highs, entering, left):
    return paired_values(s["slot"][mask], points[mask], lows[mask], highs[mask], entering[mask], left[mask])


def paired_values(slots, x, lows, highs, entering, left):
    """Each vector's value from its runs: those that enter, with those left out placed below and above."""
    values = {}
    for slot in np.unique(slots):
        sel = slots == slot
        e = sel & entering
        values[int(slot)] = vector_value(x[e], lows[e], highs[e], int(np.count_nonzero(sel & left)))
    return values


def speed_mask(speed_index, speeds):
    """The runs at the speeds of the statements, 6 to 20 m/s, for speeds None, and otherwise at the given indices."""
    if speeds is None:
        return (speed_index >= STATEMENT_FIRST) & (speed_index < lib.COMMON_SPEEDS)
    return np.isin(speed_index, speeds)


def statement_mask(s, arm, block, speeds=None):
    return start_mask(s, arm, block) & speed_mask(s["speed_index"], speeds)


def each_speed(report, table, name, standing, theory, rival, make, carrying=False):
    """A row at 6 to 20 m/s in full, and the same row at each of the 13 speeds on one line each. make(speeds) gives
    the vectors' values."""
    report_row(report, table, f"{name}, at 6 to 20 m/s", row_over_vectors(make(None)), theory, rival, standing,
               carrying=carrying)
    for i in range(lib.COMMON_SPEEDS):
        values = make((i,))
        if values:
            report_row(report, table, f"{name}, at {lib.PART1_SPEEDS[i]:g} m/s", row_over_vectors(values), theory,
                       rival, standing, compact=True)


STEP_RATIO_ROWS = (("w99_sumo_memoryless", "w99_sumo", 1.0, 16.0, "implied by the code"),
                   ("w99_sumo", "w99_sumo", 16.0, 1.0, "implied under the assumption that the follower leaves the "
                    "following regime across a threshold"),
                   ("w99_sumo_sign", "w99_sumo", 16.0, 1.0, "implied under the same assumption"),
                   ("w99_chaudhari", "w99_chaudhari", None, None, "reading with the known rivals 1 and 16"),
                   ("w99_chaudhari_rule", "w99_chaudhari", None, None, "reading with the known rivals 1 and 16"))


def step_ratio_rows(s, report, table):
    q = q_ratio(s)
    for arm, block, theory, rival, standing in STEP_RATIO_ROWS:
        if not start_mask(s, arm, block).any():
            continue

        def make(speeds, arm=arm, block=block):
            return values_by_vector(s, statement_mask(s, arm, block, speeds), *q)

        each_speed(report, table, f"q at k = 16 over q at k = 1, {arm}, median over its runs", standing, theory,
                   rival, make, carrying=arm in ("w99_sumo", "w99_sumo_memoryless"))
        if theory is None:
            row = row_over_vectors(make(None))
            facts = lib.two_facts(row["interval"], 1.0, 16.0) if row["interval"] else (None, None)
            report.add(f"  at 6 to 20 m/s, contains 1: {fmt(facts[0])}; contains 16: {fmt(facts[1])}")


def paired_starts(s, mask_a, mask_b, with_memory):
    """The starts of b paired with each start of a by vector, speed and start, and by memory state if asked."""
    def keys(mask):
        k = (s["slot"][mask] * 16 + s["speed_index"][mask]) * lib.STARTS_PER_MEMORY + s["start"][mask]
        return k * 3 + (s["memory"][mask] + 1) if with_memory else k
    ia, ib = np.flatnonzero(mask_a), np.flatnonzero(mask_b)
    ka, kb = keys(mask_a), keys(mask_b)
    order = np.argsort(kb, kind="stable")
    pos = np.clip(np.searchsorted(kb[order], ka), 0, max(kb.size - 1, 0))
    found = (kb[order][pos] == ka) if kb.size else np.zeros(ka.size, dtype=bool)
    return ia[found], ib[order[pos[found]]]


def contrast_row(s, report, table):
    """The step ratio with the memory on over the same with the memory off, same vector, speed and start."""
    point, low, high, entering, left = q_ratio(s)

    def make(speeds):
        ia, ib = paired_starts(s, statement_mask(s, "w99_sumo", "w99_sumo", speeds),
                               statement_mask(s, "w99_sumo_memoryless", "w99_sumo", speeds), False)
        with np.errstate(divide="ignore", invalid="ignore"):
            p, lo, hi = point[ia] / point[ib], low[ia] / high[ib], high[ia] / low[ib]
        return paired_values(s["slot"][ia], p, lo, hi, entering[ia] & entering[ib], left[ia] | left[ib])

    if make(None):
        each_speed(report, table, "the step ratio with the memory on over the same with it off, w99_sumo, paired "
                   "runs", "implied under the same assumption", 16.0, 1.0, make)


SIGN_ONLY = (("amplitude", "dv_range", 1.0), ("period", "period", 1.0), ("mean spacing", "mean_spacing", 0.0))


def sign_only_rows(s, report, table):
    """The sign only against the full memory: the amplitude, the period and the mean spacing, at k = 16."""
    for name, field, rival in SIGN_ONLY:
        def make(speeds, field=field, rival=rival):
            ia, ib = paired_starts(s, statement_mask(s, "w99_sumo_sign", "w99_sumo", speeds),
                                   statement_mask(s, "w99_sumo", "w99_sumo", speeds), True)
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = s[field][ia, -1], s[field][ib, -1]
                x = a - b if rival == 0.0 else a / b
            ok = ~s["collided_any"][ia] & ~s["collided_any"][ib] & (s["desc"][ia] > 0) & (s["desc"][ib] > 0)
            e = ok & np.isfinite(x)
            return paired_values(s["slot"][ia], x, x, x, e, ~e)

        if make(None):
            what = "difference" if rival == 0.0 else "ratio"
            each_speed(report, table, f"{name} {what}, the sign only less or over the full memory, paired runs at "
                       "k = 16", "reading with a known rival", None, rival, make)


def bound_cells(s, mask, cc7, cc8):
    cells = []
    for i, k in enumerate(lib.PART1_KS):
        step = 1.0 / (lib.FRAMES_PER_SECOND * k)
        band = mask & s["band_regimes"][:, i]
        q = s["dv_range"][band, i] / (cc7[band] * step) / (1.0 + cc8[band] / cc7[band])
        following = mask & s["following_only"][:, i]
        g = np.abs(s["gap_slope"][following, i]) / (cc7[following] * step / 2.0)
        cells.append(f"k = {k}: {q.size} runs, {int(np.sum(q > 1.0))} above, largest "
                     f"{fmt(q.max() if q.size else None)}; {g.size} runs, {int(np.sum(g > 1.0))} above, largest "
                     f"{fmt(g.max() if g.size else None)}")
    return cells


def bound_rows(s, vectors, report):
    """q at each k within the band's regimes against 1 + cc8/cc7, and the rate of the gap against cc7 dt / 2."""
    cc7, cc8 = vector_column(s, vectors, 7), vector_column(s, vectors, 8)
    report.add("", "The bounds of the code for w99_sumo_memoryless (implied by the code; exact bounds, up to "
               "rounding): at each k, the runs whose window lies in the three regimes of the band with q over "
               "1 + cc8/cc7 above 1 and the largest, then the runs wholly in the following regime with the rate of "
               "the gap over cc7 dt / 2 above 1 and the largest:")
    for speeds in [None] + [(i,) for i in range(lib.COMMON_SPEEDS)]:
        mask = statement_mask(s, "w99_sumo_memoryless", "w99_sumo", speeds) & ~s["collided_any"]
        label = "6 to 20 m/s" if speeds is None else f"{lib.PART1_SPEEDS[speeds[0]]:g} m/s"
        report.add(f"  at {label}: " + "; ".join(bound_cells(s, mask, cc7, cc8)))


def rest_count_rows(s, vectors, report):
    cc5 = vector_column(s, vectors, 5)
    report.add("", "Runs at rest behind a leader faster than cc5 (implied by the code; theory's value 0, exactly):")
    for arm in ("w99_sumo", "w99_sumo_memoryless", "w99_sumo_sign"):
        mask = start_mask(s, arm, "w99_sumo") & (s["leader_speed"] > cc5) & ~s["collided_any"]
        rest = mask & (s["desc"] == 0)
        by_speed = " ".join(f"{lib.PART1_SPEEDS[i]:g} m/s {int(np.sum(rest & (s['speed_index'] == i)))}"
                            for i in range(lib.COMMON_SPEEDS))
        report.add(f"  {arm}: {int(rest.sum())} of {int(mask.sum())} runs, at {len(np.unique(s['slot'][rest]))} "
                   f"vectors; by speed: {by_speed}")


def spread_rows(s, jobs, c, vectors, report, table):
    """The spread of the mean spacing over the starts at the leader's speed without memory, as a share of cc2, and
    over all runs with the memory on."""
    cc7 = [v[7] for key, v in vectors.items() if key[0] == "w99_sumo" and key[1] > 0]
    for i, k in enumerate(lib.PART1_KS):
        def make(speeds, i=i):
            return job_values(jobs, speeds, "w99_sumo_memoryless",
                              lambda j: c["spread_at_leader"][j, i] / vectors[("w99_sumo", int(jobs["slot"][j]))][2])

        if make(None):
            each_speed(report, table, f"spread of the mean spacing over the starts at the leader's speed over cc2, "
                       f"w99_sumo_memoryless, k = {k}", "reading with a known limit of 1 in the limit of the step",
                       None, 0.0, make)
            report.add(f"  the most a gap can move in a run, cc7 dt / 2 times 3,600 s, at the median cc7: "
                       f"{fmt(np.median(cc7) * 0.5 / (lib.FRAMES_PER_SECOND * k) * 3600.0 if cc7 else None)} m")

    def make_on(speeds):
        return job_values(jobs, speeds, "w99_sumo", lambda j: c["spread"][j, -1])

    if make_on(None):
        each_speed(report, table, "spread of the mean spacing over the runs, w99_sumo, k = 16",
                   "reading with a known rival", None, 0.0, make_on)


def job_values(jobs, speeds, arm, value):
    """The median over a vector's jobs at the given speeds of a value of each job, by slot; a value that is not
    finite is left out and placed below and above."""
    per = {}
    for j in np.flatnonzero(speed_mask(jobs["speed_index"], speeds) & (jobs["arm"] == arm)):
        per.setdefault(int(jobs["slot"][j]), []).append(value(j))
    out = {}
    for slot, xs in per.items():
        x = np.array(xs, dtype=float)
        fine = x[np.isfinite(x)]
        out[slot] = vector_value(fine, fine, fine, int(x.size - fine.size))
    return out


def idm_fast_rows(s, vectors, report, table):
    """The rate of the gap of the intelligent driver model behind a leader at 32 m/s in each half of the window at
    k = 16, over the code's own rate at the half's mean gap, taken as the middle of the half's range of spacing. A
    run that collided, or whose ratio is not finite, is left out and placed below and above."""
    v_l = lib.PART1_SPEEDS[FAST]
    for block in ("idm_10_20", "idm_2_8", "idm_box"):
        mask = start_mask(s, "idm", block) & (s["speed_index"] == FAST)
        if not mask.any():
            continue
        p = [vector_column(s, vectors, i)[mask] for i in range(5)]
        v = s["mean_speed"][mask, -1]
        star = p[1] + v * p[2] + v * (v - v_l) / (2.0 * np.sqrt(p[3] * p[4]))
        for half, low, high in (("first", "spacing_low_first_half", "spacing_high_first_half"),
                                ("second", "spacing_low_second_half", "spacing_high_second_half")):
            gap = 0.5 * (s[low][mask] + s[high][mask])
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = s[f"slope_{half}_half"][mask] / (v_l - p[0] + p[0] * (star / gap) ** 2 / 4.0)
            enter = np.isfinite(ratio) & ~s["collided_any"][mask]
            values = paired_values(s["slot"][mask], ratio, ratio, ratio, enter, ~enter)
            report_row(report, table, f"rate of the gap in the {half} half over the code's own rate, idm {block}, "
                       "32 m/s, k = 16", row_over_vectors(values), 1.0, 0.0, "implied by the code")


# ---------------------------------------------------------------------------------------------------------------------
# The first part: Ni's longitudinal control model
# ---------------------------------------------------------------------------------------------------------------------

NI_REST = ("with an amplitude at or below the level of rest", "with a gap that is steady",
           "with a mean spacing within the level of rest of the equilibrium spacing")


def ni_stable_speeds(p):
    """Whether the equilibrium of Ni's model at vector p is stable at each of the common leader speeds, by the rightmost
    root with the delay, and the relaxation time at each; a speed at or above the desired speed has no equilibrium and
    counts as not stable."""
    speeds = np.array(lib.PART1_SPEEDS[:lib.COMMON_SPEEDS])
    below = speeds < p[1]
    times = np.full(speeds.size, math.inf)
    if below.any():
        times[below] = lib.ni_relaxation_times(speeds[below], p)
    return np.isfinite(times), times


def ni_rest_masks(s, vectors, level, arm):
    """For each start of a form of Ni's arm: whether its vector's equilibrium is stable at its leader speed, the
    relaxation time there, and at k = 16 the three tests of rest of NI_REST, by the amplitude, the gap and the distance
    from the equilibrium."""
    n = s["job"].size
    stable, times, eq = np.zeros(n, dtype=bool), np.full(n, math.nan), np.full(n, math.nan)
    for block in NI_BLOCKS:
        for slot in np.unique(s["slot"][start_mask(s, arm, block)]):
            p = vectors[(block, int(slot))]
            ok, t = ni_stable_speeds(p)
            sel = start_mask(s, arm, block, int(slot)) & (s["speed_index"] < lib.COMMON_SPEEDS)
            stable[sel], times[sel] = ok[s["speed_index"][sel]], t[s["speed_index"][sel]]
            eq[sel] = equilibrium(arm, p, s["leader_speed"][sel])
    i = s["speed_index"]
    rest = dict(zip(NI_REST, (s["dv_range"][:, -1] <= level["amplitude"][i, -1], s["steady"],
                              np.abs(s["mean_spacing"][:, -1] - eq) <= level["distance"][i, -1])))
    return stable, times, rest


def ni_share_values(s, mask, at_rest):
    """Each vector's share of its starts in the mask that are at rest. A start that collided is left out, and the
    share's range runs from counting it as not at rest to counting it as at rest."""
    values = {}
    for slot in np.unique(s["slot"][mask]):
        sel = mask & (s["slot"] == slot)
        ok = sel & ~s["collided_any"]
        entering, left = int(ok.sum()), int((sel & s["collided_any"]).sum())
        rest = int((ok & at_rest).sum())
        total = entering + left
        values[int(slot)] = (plain_value(rest / entering, rest / total, (rest + left) / total) if entering
                             else left_value())
    return values


NI_STANDING = {"ni": "reading: the same model with its kernel in single precision, whose rounding the level of rest "
                     "does not cover",
               "ni_double": "implied under the assumption that every start is attracted to the equilibrium"}


def ni_part1_rows(s, jobs, c, vectors, level, report, table):
    """The rows of the two forms of Ni's arm at k = 16 over the drawn vectors of ni_10_20, at the speeds from 6 to
    20 m/s at which a vector's equilibrium is stable: the share of its starts at rest by the amplitude, which carries a
    statement for the form in double precision, by the gap and by the distance from the equilibrium spacing, with the
    published vector beside each. For each form, the counts at each speed, the starts at a speed of stable equilibrium,
    from 1 to 20 m/s, that do not rest by the amplitude, which are listed, and the classes at the speeds at which the
    equilibrium is not stable. Then the two forms' starts paired. Returns the rows of the list."""
    listed, rests, facts = [], {}, {}
    for arm in NI_ARMS:
        if not start_mask(s, arm).any():
            continue
        stable, _, rest = ni_rest_masks(s, vectors, level, arm)
        rests[arm] = (stable, rest)
        statement = speed_mask(s["speed_index"], None) & stable
        for n, name in enumerate(NI_REST):
            mask = start_mask(s, arm, "ni_10_20") & statement
            row = row_over_vectors(ni_share_values(s, mask, rest[name]))
            report_row(report, table, f"share of the starts {name}, {arm}, ni_10_20, at the speeds from 6 to 20 m/s "
                       "of stable equilibrium, k = 16", row, 1.0, 0.0, NI_STANDING[arm],
                       carrying=n == 0 and arm == "ni_double")
            facts[(arm, name)] = ni_verdict(row)
            published = ni_share_values(s, start_mask(s, arm, "ni_published", 0) & statement, rest[name]).get(0)
            report.add("  ni_published: " + (f"{fmt(published['point'])}, from {fmt(published['low'])} to "
                                             f"{fmt(published['high'])}" if published else "no runs"))
        ni_rest_counts(s, stable, rest, report, arm)
        listed.extend(ni_restless(s, vectors, level, stable, rest, report, arm))
        ni_unstable_classes(jobs, c, vectors, report, arm)
    if len(rests) == len(NI_ARMS):
        ni_paired_rest(s, rests, report)
        report.add("", "The readings of the rows of ni_double, by the rules fixed before the runs:")
        for name in NI_REST:
            report.add(f"  the shares of the starts {name}: " + ni_reading(facts.get(("ni_double", name))))
    return listed


def ni_verdict(row):
    """What a row's three intervals, over what enters and with what is left out placed below and above, say about the
    theory's value 1 and the rival's value 0: "theory" if all three contain 1 and none contains 0, "rival" if all
    three contain 0 and none contains 1, "neither" if none contains either, "undecided" otherwise, and "missing" if an
    interval is missing."""
    intervals = [row[x] for x in ("interval", "below", "above")]
    if any(iv is None for iv in intervals):
        return "missing"
    facts = {lib.two_facts(iv, 1.0, 0.0) for iv in intervals}
    if facts == {(True, False)}:
        return "theory"
    if facts == {(False, True)}:
        return "rival"
    if facts == {(False, False)}:
        return "neither"
    return "undecided"


def ni_reading(double):
    """Which of the rules fixed before the runs applies to a row of ni_double, from its verdict by ni_verdict: the
    theory's pattern holds if its intervals contain 1 and not 0, and is contradicted if they contain 0 and not 1, under
    the assumption that every start is attracted; otherwise the row is not classed. The rows of ni are readings."""
    if double in (None, "missing"):
        return "none, since an interval is missing"
    if double == "theory":
        return "the intervals contain 1 and not 0, which agrees with the theory"
    if double == "rival":
        return ("the intervals contain 0 and not 1, which contradicts the theory under the assumption that every start "
                "is attracted")
    return ("the intervals do not decide between 1 and 0, so the row is not classed; the starts that do not rest are "
            "listed")


def ni_restless(s, vectors, level, stable, rest, report, arm):
    """The starts of a form of Ni's arm at a speed of stable equilibrium, 1 to 20 m/s, that collided or do not rest by
    the amplitude at k = 16, printed with the rightmost root, and returned as rows of the list."""
    listed = []
    restless = start_mask(s, arm) & stable & (s["collided_any"] | ~rest[NI_REST[0]])
    report.add("", f"Starts of {arm} at a speed of stable equilibrium, 1 to 20 m/s, that collided or do not come to "
               f"rest by the amplitude at k = 16, which the assumption of attraction covers: {int(restless.sum())}. "
               "The root is the rightmost root with the delay; a root of none means that none lies to the right of "
               "-1 per second.")
    for i in np.flatnonzero(restless):
        block, v = BLOCKS[s["block"][i]], lib.PART1_SPEEDS[s["speed_index"][i]]
        lv = level["amplitude"][s["speed_index"][i], -1]
        f_s, _, f_v, _, _ = lib.ni_partials(v, vectors[(block, int(s["slot"][i]))])
        root = lib.ni_rightmost_root(float(f_s), float(f_v), float(vectors[(block, int(s["slot"][i]))][4]))
        what = "collided" if s["collided_any"][i] else f"amplitude {fmt(s['dv_range'][i, -1])}, level {fmt(lv)}"
        report.add(f"  {block} slot {s['slot'][i]}, {v:g} m/s, start {s['start'][i]}: {what}, root "
                   f"{'none' if root is None else f'{root.real:.6g} {root.imag:+.6g}i'} per second")
        listed.append((f"{arm} start not at rest at a speed of stable equilibrium", arm, block, s["slot"][i], v,
                       s["start"][i], s["memory"][i], 16, s["dv_range"][i, -1], lv))
    return listed


def ni_start_keys(s, mask):
    """A key of each start in the mask that is the same for the same start of either form of Ni's arm: its block,
    slot, leader speed and start."""
    return (s["block"][mask].astype(np.int64) * 10**9 + s["slot"][mask].astype(np.int64) * 10**6
            + s["speed_index"][mask].astype(np.int64) * 10**3 + s["start"][mask].astype(np.int64))


def ni_paired_rest(s, rests, report):
    """The starts of the two forms of Ni's arm paired, at the speeds from 6 to 20 m/s of stable equilibrium, by block:
    among the pairs in which neither form collided, how many come to rest by the amplitude at k = 16 in both forms, in
    the single form only, in the double form only and in neither; how many pairs collided in either form; and how many
    starts have no pair."""
    report.add("", "The starts of ni and ni_double paired, at the speeds from 6 to 20 m/s of stable equilibrium, by "
               "the amplitude at k = 16 (a reading: whether the shortfall of ni is rounding in single precision):")
    for block in NI_BLOCKS:
        found = {}
        for arm in NI_ARMS:
            stable, rest = rests[arm]
            mask = start_mask(s, arm, block) & stable & speed_mask(s["speed_index"], None)
            found[arm] = (ni_start_keys(s, mask), np.flatnonzero(mask), rest[NI_REST[0]])
        keys, a, b = np.intersect1d(found["ni"][0], found["ni_double"][0], assume_unique=True, return_indices=True)
        i, j = found["ni"][1][a], found["ni_double"][1][b]
        whole = ~(s["collided_any"][i] | s["collided_any"][j])
        single, double = found["ni"][2][i], found["ni_double"][2][j]
        unpaired = found["ni"][0].size + found["ni_double"][0].size - 2 * keys.size
        report.add(f"  {block}: {keys.size} pairs; at rest in both {int((whole & single & double).sum())}, in ni only "
                   f"{int((whole & single & ~double).sum())}, in ni_double only "
                   f"{int((whole & ~single & double).sum())}, in neither {int((whole & ~single & ~double).sum())}; "
                   f"collided in either {int((~whole).sum())}; starts without a pair {unpaired}")


def ni_rest_counts(s, stable, rest, report, arm):
    """At each speed of stable equilibrium from 1 to 20 m/s, by block, the starts of a form of Ni's arm that did not
    collide and those of them that pass each test of rest at k = 16. A gap counts as steady when its two halves do not
    move apart, or when its rate of change is within the level of rest of the rate."""
    report.add("", f"Starts of {arm} at each speed of stable equilibrium, by block: those that did not collide, and "
               "of them those " + ", those ".join(NI_REST) + " (a gap is steady when the ranges of its two halves "
               "overlap or its rate is within the level of rest of the rate):")
    for block in NI_BLOCKS:
        for i in range(lib.COMMON_SPEEDS):
            mask = start_mask(s, arm, block) & stable & (s["speed_index"] == i) & ~s["collided_any"]
            if mask.any():
                counts = ", ".join(str(int((mask & rest[name]).sum())) for name in NI_REST)
                report.add(f"  {block}, {lib.PART1_SPEEDS[i]:g} m/s: {int(mask.sum())}; {counts}")


def ni_unstable_classes(jobs, c, vectors, report, arm):
    """The classes of the jobs of a form of Ni's arm at the common speeds at which the equilibrium is not stable (a
    reading)."""
    counts = {}
    for j in np.flatnonzero((jobs["arm"] == arm) & (jobs["speed_index"] < lib.COMMON_SPEEDS)):
        ok, _ = ni_stable_speeds(vectors[(jobs["block"][j], int(jobs["slot"][j]))])
        if not ok[jobs["speed_index"][j]]:
            key = (jobs["block"][j], CLASSES[c["class"][j]])
            counts[key] = counts.get(key, 0) + 1
    report.add("", f"Classes of {arm} at the speeds at which its equilibrium is not stable, by block (reading): "
               + ("; ".join(f"{b} {name} {n}" for (b, name), n in sorted(counts.items())) if counts else "none"))


def ni_fast_rows(s, vectors, report, table):
    """The rate of the gap of each form of Ni's model behind a leader at 32 m/s in each half of the window at k = 16,
    over the model's own rate 32 - v_g, v_g being the speed at which its acceleration is zero at the half's mean gap,
    taken as the middle of the half's range of spacing. It is formed over the vectors whose desired speed is below
    32 m/s, over the drawn vectors of ni_10_20 with the published vector beside. A run that collided, or whose ratio is
    not finite, is left out and placed below and above. The rows of the form in double precision are readings."""
    v_l = lib.PART1_SPEEDS[FAST]
    v_desired = vector_column(s, vectors, 1)
    for arm in NI_ARMS:
        for half, low, high in (("first", "spacing_low_first_half", "spacing_high_first_half"),
                                ("second", "spacing_low_second_half", "spacing_high_second_half")):
            for block in ("ni_10_20", "ni_published"):
                mask = start_mask(s, arm, block) & (s["speed_index"] == FAST) & (v_desired < v_l)
                if not mask.any():
                    continue
                gap = 0.5 * (s[low][mask] + s[high][mask])
                own = np.array([v_l - lib.ni_settled_speed(g, v_l, vectors[(block, int(x))]) if np.isfinite(g)
                                else np.nan for g, x in zip(gap, s["slot"][mask])])
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = s[f"slope_{half}_half"][mask] / own
                enter = np.isfinite(ratio) & ~s["collided_any"][mask]
                values = paired_values(s["slot"][mask], ratio, ratio, ratio, enter, ~enter)
                name = f"rate of the gap in the {half} half over the model's own rate, {arm}, {block}, 32 m/s, k = 16"
                if block == "ni_10_20":
                    standing = ("implied by the formula: the follower cannot exceed its desired speed" if arm == "ni"
                                else "reading")
                    report_row(report, table, name, row_over_vectors(values), 1.0, 0.0, standing)
                else:
                    report.add(f"  {name}: {fmt(values[0]['point'])}")


# ---------------------------------------------------------------------------------------------------------------------
# The first part: the controls and the lists
# ---------------------------------------------------------------------------------------------------------------------

def control_rows(s, vectors):
    """The largest distance of each control from its known answer, at each speed and k."""
    rows = []
    speeds = np.array(lib.PART1_SPEEDS)
    for arm, block in (("ovm", "control"), ("idm", "idm_10_20"), ("idm", "idm_2_8"), ("idm", "idm_box"),
                       ("idm", "idm_screened"), ("ni", "ni_published"), ("ni", "ni_10_20"),
                       ("ni_double", "ni_published"), ("ni_double", "ni_10_20")):
        rows.extend(distance_rows(s, vectors, arm, block, speeds))
    rows.extend(matching_rows(s, speeds))
    mask = start_mask(s, "ovm", "control") & (s["speed_index"] == FAST)
    for i, k in enumerate(lib.PART1_KS):
        rows.append(("ovm", "control", "growth rate less 2 m/s behind 32 m/s", 32.0, k,
                     float(np.max(np.abs(s["gap_slope"][mask, i] - 2.0))) if mask.any() else None))
    for half in ("first", "second"):
        rows.append(("ovm", "control", f"growth rate less 2 m/s in the {half} half behind 32 m/s", 32.0, 16,
                     float(np.max(np.abs(s[f"slope_{half}_half"][mask] - 2.0))) if mask.any() else None))
    return rows


def distance_rows(s, vectors, arm, block, speeds):
    rows = []
    mask = start_mask(s, arm, block) & ~s["collided_any"]
    for i in range(lib.COMMON_SPEEDS):
        chosen = mask & (s["speed_index"] == i)
        if not chosen.any():
            continue
        slots = s["slot"][chosen]
        eq = np.array([equilibrium(arm, vectors.get((block, int(x))), [speeds[i]])[0] for x in np.unique(slots)])
        eq = eq[np.searchsorted(np.unique(slots), slots)]
        d = np.abs(s["mean_spacing"][chosen] - eq[:, None])
        for j, k in enumerate(lib.PART1_KS):
            rows.append((arm, block, "largest distance of the mean spacing from the equilibrium spacing", speeds[i], k,
                         float(np.nanmax(d[:, j])) if np.isfinite(d[:, j]).any() else None))
    return rows


def matching_rows(s, speeds):
    rows = []
    for i in range(lib.COMMON_SPEEDS):
        mask = start_mask(s, "matching_band", "control") & (s["speed_index"] == i)
        if not mask.any():
            continue
        lo, hi = lib.BAND_S0 + lib.BAND_T1 * speeds[i], lib.BAND_S0 + lib.BAND_T2 * speeds[i]
        start = s["start_spacing"][mask]
        inside = (s["start"][mask] < lib.STARTS_AT_LEADER_SPEED) & (start >= lo) & (start <= hi)
        final = s["final_spacing"][mask]
        for j, k in enumerate(lib.PART1_KS):
            moved = np.abs(final[inside, j] - start[inside])
            outside = np.maximum(np.maximum(lo - final[~inside, j], final[~inside, j] - hi), 0.0)
            rows.append(("matching_band", "control", "largest movement of a start inside the band", speeds[i], k,
                         float(moved.max()) if moved.size else None))
            rows.append(("matching_band", "control", "largest distance outside the band of another start", speeds[i],
                         k, float(outside.max()) if outside.size else None))
    return rows


def listed_rows(s, level):
    """The amplitudes above the level of rest by at most a factor of 10, and the control starts still moving."""
    rows = []
    lv = level["amplitude"][s["speed_index"]]
    near = (s["dv_range"] > lv) & (s["dv_range"] <= NEAR_LEVEL_FACTOR * lv)
    for i, j in zip(*np.nonzero(near)):
        rows.append(("amplitude near the level of rest", ARMS[s["arm"][i]], BLOCKS[s["block"][i]], s["slot"][i],
                     lib.PART1_SPEEDS[s["speed_index"][i]], s["start"][i], s["memory"][i], lib.PART1_KS[j],
                     s["dv_range"][i, j], lv[i, j]))
    for arm, block, slot in REST_CONTROLS:
        for i in np.flatnonzero(start_mask(s, arm, block, slot) & s["moving"] & (s["speed_index"] < lib.COMMON_SPEEDS)):
            rows.append(("control start still moving at k = 16", arm, block, slot,
                         lib.PART1_SPEEDS[s["speed_index"][i]], s["start"][i], s["memory"][i], 16,
                         s["gap_slope"][i, -1], level["growth"][s["speed_index"][i], -1]))
    return rows


def level_rows(level, own):
    rows = []
    for i, v in enumerate(lib.PART1_SPEEDS):
        for j, k in enumerate(lib.PART1_KS):
            rows.append((v, k, *(level[n][i, j] for n in LEVELS), *(own[(a, n)][i, j] for a, _, _ in REST_CONTROLS
                                                                     for n in LEVELS),
                         0.1 / (lib.FRAMES_PER_SECOND * k)))
    return rows


LEVEL_COLUMNS = (("speed", "k") + tuple(f"level_{n}" for n in LEVELS)
                 + tuple(f"{a}_{n}" for a, _, _ in REST_CONTROLS for n in LEVELS) + ("cc7_dt_at_cc7_of_0_1",))


# ---------------------------------------------------------------------------------------------------------------------
# The first part: the analysis and the report
# ---------------------------------------------------------------------------------------------------------------------

def analyse_part1(folder, vectors):
    jobs, rec = read_part1(folder, vectors)
    s = part1_starts(jobs, rec)
    level, own = levels_of_rest(s, vectors)
    describe_starts(s, level)
    c = job_classes(s, jobs, level)
    return {"jobs": jobs, "starts": s, "level": level, "own": own, "classes": c}


def part1(folder, args):
    vectors = need_vectors(args)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = analyse_part1(folder, vectors)
        s, jobs, c, level = a["starts"], a["jobs"], a["classes"], a["level"]
        report = Report("The test of equilibria and hysteresis, first part")
        report.add(f"{len(jobs['job'])} jobs and {s['job'].size} starts, each run at k of "
                   f"{', '.join(str(k) for k in lib.PART1_KS)}.")
        level_lines(report, level, a["own"], s)
        class_lines(report, jobs, c)
        table = []
        step_ratio_rows(s, report, table)
        contrast_row(s, report, table)
        sign_only_rows(s, report, table)
        bound_rows(s, vectors, report)
        rest_count_rows(s, vectors, report)
        spread_rows(s, jobs, c, vectors, report, table)
        idm_fast_rows(s, vectors, report, table)
        ni_listed = ni_part1_rows(s, jobs, c, vectors, level, report, table)
        ni_fast_rows(s, vectors, report, table)
        controls = control_rows(s, vectors)
        listed = listed_rows(s, level) + ni_listed
    report.add("", f"Control distances are in rate_part1_controls.csv ({len(controls)} rows); {len(listed)} runs are "
               "listed in rate_part1_listed.csv.")
    tables = {"rate_part1_classes.csv": csv_text(CLASS_COLUMNS, classes_rows(jobs, c, level)),
              "rate_part1_rows.csv": csv_text(ROW_COLUMNS, table),
              "rate_part1_levels.csv": csv_text(LEVEL_COLUMNS, level_rows(level, a["own"])),
              "rate_part1_controls.csv": csv_text(("arm", "block", "quantity", "speed", "k", "value"), controls),
              "rate_part1_listed.csv": csv_text(("list", "arm", "block", "slot", "speed", "start", "memory", "k",
                                                 "value", "level"), listed)}
    return report.text(), tables


def level_lines(report, level, own, s):
    report.add("", "The level of rest of the amplitude at k = 1 and k = 16, beside cc7 dt at the smallest cc7 of the "
               "box, 0.1 m/s^2, and each control's own largest value:")
    for i in range(lib.COMMON_SPEEDS):
        report.add(f"  {lib.PART1_SPEEDS[i]:g} m/s: {fmt(level['amplitude'][i, 0])} and "
                   f"{fmt(level['amplitude'][i, -1])}; cc7 dt {fmt(0.01)} and {fmt(0.01 / 16)}; ovm "
                   f"{fmt(own[('ovm', 'amplitude')][i, -1])}, idm {fmt(own[('idm', 'amplitude')][i, -1])} at k = 16")
    common = s["speed_index"] < lib.COMMON_SPEEDS
    moving = sum(int(np.count_nonzero(start_mask(s, a, b, x) & s["moving"] & common)) for a, b, x in REST_CONTROLS)
    report.add(f"Starts of the two controls whose gap is still moving at k = 16 behind the 13 common speeds: {moving}, "
               "listed.")


def class_lines(report, jobs, c):
    report.add("", "Classes by arm, over every vector and speed:")
    for arm in ARMS:
        mask = jobs["arm"] == arm
        if mask.any():
            counts = np.bincount(c["class"][mask], minlength=len(CLASSES))
            report.add(f"  {arm}: " + "; ".join(f"{name} {n}" for name, n in zip(CLASSES, counts) if n)
                       + f"; runs collided {int(c['collided'][mask].sum())}; runs on the divide, counted apart "
                       f"from the class {int(c['on the divide'][mask].sum())}")


def need_vectors(args):
    if args.vectors is None:
        raise InputError("this part needs --vectors")
    return lib.read_vectors(args.vectors)


# ---------------------------------------------------------------------------------------------------------------------
# The second part: reading and checking
# ---------------------------------------------------------------------------------------------------------------------

def read_part2(folder, vectors):
    tie_vectors(read_run_record(folder), vectors)
    path = folder / "part2_jobs.csv"
    jobs = lib.read_columns(path, ints=("job", "slot", "period_index", "k", "repeat", "record"),
                            floats=("v_max", "v_min", "period"), texts=("arm", "block", "kind"))
    known(jobs["arm"], ARMS, path, "arm")
    known(jobs["block"], BLOCKS, path, "block")
    known(jobs["kind"], ("cosine", "steady"), path, "kind")
    index = jobs["period_index"]
    periods = np.array(lib.PERIODS)
    if np.any((index < 0) | (index >= periods.size)) or not np.array_equal(periods[index % periods.size],
                                                                            jobs["period"]):
        raise InputError(f"{path}: a period is not the period of its index")
    info, rec = lib.read_loops(folder / "part2_loops.bin")
    spread = check_part2(jobs, info, rec)
    return jobs, info, rec, spread


def check_part2(jobs, info, rec):
    n = len(jobs["job"])
    expect_complete(np.array_equal(jobs["job"], np.arange(n)), "part2_jobs.csv: the jobs are not numbered 0 to n - 1")
    expect_complete(np.array_equal(jobs["record"], jobs["job"]), "part2_jobs.csv: a job's record is not its number")
    expect_complete(info["records"] == n, "part2_loops.bin has another number of records than there are jobs")
    expect_complete(np.array_equal(np.asarray(rec["job"]), jobs["job"]), "part2_loops.bin: a record's job differs "
                    "from the job that owns its place, or a job wrote none")
    expect_complete(bool(np.all(np.asarray(rec["replicates"]) == info["replicates"])), "part2_loops.bin: a record's "
                    "replicates differ from the header's")
    bins = np.minimum(lib.MOST_BINS, np.floor(jobs["period"] * lib.FRAMES_PER_SECOND * jobs["k"]) // 4)
    expect_complete(np.array_equal(np.asarray(rec["bins"]), bins), "part2_loops.bin: a record's bins differ from "
                    "those its period and k imply")
    kept, collided = np.asarray(rec["replicates_kept"]), np.asarray(rec["replicates_collided"])
    expect_complete(bool(np.all(kept + collided == info["replicates"])), "part2_loops.bin: kept and collided "
                    "replicates do not add up")
    check_part2_grid(jobs)
    return scan_replicates(rec, collided)


def scan_replicates(rec, collided, chunk=20000):
    """The spread of the own areas of each record's kept replicates; checks the empty bins and collided flags."""
    spread = np.full(rec.shape[0], np.nan)
    for a in range(0, rec.shape[0], chunk):
        part = rec[a:a + chunk]
        flags = np.asarray(part["replicate_collided"])
        expect_complete(bool(np.all(np.isin(flags, (0.0, 1.0)))), "part2_loops.bin: a collided flag is not 0 or 1")
        expect_complete(np.array_equal(flags.sum(axis=1), collided[a:a + chunk]), "part2_loops.bin: the collided "
                        "flags disagree with the count of collided replicates")
        empty = np.asarray(part["empty_bins"])
        expect_complete(not np.any((flags == 0.0) & (empty != 0.0)), "part2_loops.bin: a kept replicate has an empty "
                        "bin")
        own = np.where(flags == 0.0, np.asarray(part["own"]), np.nan)
        any_kept = np.any(flags == 0.0, axis=1)
        high = np.max(np.where(np.isnan(own), -np.inf, own), axis=1)
        low = np.min(np.where(np.isnan(own), np.inf, own), axis=1)
        spread[a:a + chunk] = np.where(any_kept, high - low, np.nan)
    return spread


def runs_at(block, v_top):
    """Whether a block runs behind a cosine leader whose top speed is v_top in the second part."""
    if block == "idm_2_8":
        return v_top < 10.0
    if block in ("idm_10_20", "idm_box") + NI_BLOCKS:
        return v_top >= 10.0
    return True


def steady_runs_at(block, v):
    """Whether a block runs behind the steady leader at the middle speed v: as behind the cosine leaders of that range,
    except that of Ni's blocks only the published values run there."""
    return block != "ni_10_20" and runs_at(block, v)


def cosine_leaders():
    out = [(v_max, v_min, p) for v_max, v_min in lib.PERIOD_RANGES for p in range(13)]
    return out + [(lib.SIZE_V_MAX, v_min, p) for v_min in lib.SIZE_V_MINS[:-1] for p in LONG]


def cosine_steps(arm, block, p):
    """The steps behind a cosine leader: the part's own, and the step of the limit at the five longest periods for
    the arm without memory and for the two controls whose replicates are identical by construction."""
    limit = arm == lib.LIMIT_ARM or (arm, block, 0) in REST_CONTROLS
    return lib.PART2_STEPS + ((lib.LIMIT_STEP,) if limit and p in LONG else ())


def expected_keys(arm, block):
    keys = set()
    for v_max, v_min, p in cosine_leaders():
        if runs_at(block, v_max):
            keys.update(("cosine", v_max, v_min, p, k, 0) for k in cosine_steps(arm, block, p))
    for v in lib.STEADY_SPEEDS:
        if steady_runs_at(block, v):
            keys.update(("steady", v, v, p, k, r) for p in LONG for k in lib.PART2_STEPS
                        for r in range(1, lib.STEADY_REPEATS + 1))
    return keys


def part2_keys(jobs):
    return list(zip(jobs["arm"].tolist(), jobs["block"].tolist(), jobs["slot"].tolist(), jobs["kind"].tolist(),
                    jobs["v_max"].tolist(), jobs["v_min"].tolist(), jobs["period_index"].tolist(), jobs["k"].tolist(),
                    jobs["repeat"].tolist()))


def check_part2_grid(jobs):
    got = {}
    for arm, block, slot, *rest in part2_keys(jobs):
        got.setdefault((arm, block, slot), set()).add(tuple(rest))
    for (arm, block, slot), keys in got.items():
        want = expected_keys(arm, block)
        missing, extra = want - keys, keys - want
        expect_complete(not missing, f"part 2: {arm} at {block} {slot} lacks {len(missing)} jobs, among them "
                        f"{sorted(missing)[0] if missing else ''}")
        expect_complete(not extra, f"part 2: {arm} at {block} {slot} has {len(extra)} jobs outside the program's grid")
    expect_complete(len(set(part2_keys(jobs))) == len(jobs["job"]), "part2_jobs.csv: a job appears twice")
    for arm, block, slot in REST_CONTROLS:
        expect_complete((arm, block, slot) in got, f"part 2 has no runs of {arm} at {block} {slot}, which the rule "
                        "for identical replicates needs")


# ---------------------------------------------------------------------------------------------------------------------
# The second part: the fits
# ---------------------------------------------------------------------------------------------------------------------

def leader_index(v_max, v_min, p):
    """The leader's place in the program's list of the 46 leaders."""
    for i, leader in enumerate(cosine_leaders()):
        if leader == (v_max, v_min, p):
            return i
    raise InputError(f"no leader of {v_max} to {v_min} m/s at the period index {p}")


def resample_key(block, slot, kind, v_max, p, repeat, v_min):
    """The key of a leader's draws: the vector and the leader, without the arm."""
    if kind == "cosine":
        return BLOCK_CODES[block], int(slot), 0, leader_index(v_max, v_min, p)
    return BLOCK_CODES[block], int(slot), 1, lib.STEADY_SPEEDS.index(v_max), p, int(repeat)


@functools.lru_cache(maxsize=320)
def counts_for(key, n):
    return lib.resample_counts(key, n)


class Part2:
    """The second part's jobs, records, spreads and the lookups built on them."""

    def __init__(self, folder, vectors):
        self.jobs, self.info, self.rec, self.spread = read_part2(folder, vectors)
        self.index = {key: j for j, key in enumerate(part2_keys(self.jobs))}
        self.control, self.rest_range = self.control_spreads()

    def control_spreads(self):
        """The larger of the two controls' spreads at each leader and k, and, at each middle speed of the steady
        leader and k = 16, the level of rest of the range of the spacing: the largest range of the two controls over
        the five periods and the eight repeats."""
        out, rest = {}, {}
        for (arm, block, slot, *key), j in self.index.items():
            if (arm, block, slot) in REST_CONTROLS:
                out[tuple(key)] = max(out.get(tuple(key), -math.inf), self.spread[j])
                if key[0] == "steady" and key[4] == 16:
                    rest[key[1]] = max(rest.get(key[1], -math.inf), float(self.rec[j]["own_range_spacing"]))
        return out, rest

    def job(self, arm, block, slot, kind, v_max, v_min, p, k, repeat):
        return self.index.get((arm, block, slot, kind, v_max, v_min, p, k, repeat))


def finite_interval(draws):
    """The percentile interval of the draws that hold a pair of different replicates; a draw of one replicate alone
    has no pair and no value."""
    draws = np.asarray(draws, dtype=float)
    return lib.percentile_interval(draws[np.isfinite(draws)])


def a0_intervals(ms, draws):
    """For each form, A0's weights, its interval by the chosen candidate, and the draws of A0."""
    out = {}
    for form in lib.FIT_FORMS:
        w = lib.a0_weights(lib.LONGEST_PERIODS, form)
        if INTERVAL_CANDIDATE == "jackknife":
            iv = lib.a0_jackknife_interval(ms, w)[1:]
        else:
            iv = finite_interval(w @ draws)
        out[form] = (w, iv, w @ draws)
    return out


def b_term(areas, ms):
    """B times 1,280 s, its standard error by the jackknife, and what such a term adds to A0 in the first form."""
    w = lib.growth_weights(lib.LONGEST_PERIODS)
    b = float(w @ areas)
    variance = sum(x * x * lib.jackknife_variance(lib.jackknife_values(m)) for x, m in zip(w, ms))
    effect = float(lib.a0_weights(lib.LONGEST_PERIODS, 1) @ np.array(lib.LONGEST_PERIODS))
    return b * 1280.0, math.sqrt(max(variance, 0.0)) * 1280.0, b * effect


def fit_of(d, arm, block, slot, kind, v_max, v_min, k, repeat):
    """The fit of one arm, vector, leader and k over the five longest periods, or a lost fit with its counts."""
    jobs = [d.job(arm, block, slot, kind, v_max, v_min, p, k, repeat) for p in LONG]
    recs = [d.rec[j] for j in jobs]
    f = {"key": (arm, block, slot, kind, v_max, v_min, k, repeat), "jobs": jobs,
         "kept": [int(r["replicates_kept"]) for r in recs], "collided": [int(r["replicates_collided"]) for r in recs],
         "areas": np.array([float(r["area"]) for r in recs]), "raw_median": [float(r["raw_median_area"]) for r in recs],
         "raw_mean": [float(r["raw_mean_area"]) for r in recs], "scatter": float(recs[-1]["scatter_spacing"])}
    f["lost"] = sum(f["collided"]) > 0 or min(f["kept"]) < 3
    if f["lost"]:
        return f
    ms = [lib.pair_matrix_of(r) for r in recs]
    keys = [resample_key(block, slot, kind, v_max, p, repeat, v_min) for p in LONG]
    draws = np.array([lib.weighted_pair_draws(m, counts_for(key, m.shape[0])) for m, key in zip(ms, keys)])
    f["area_intervals"] = [finite_interval(x) for x in draws]
    forms = a0_intervals(ms, draws)
    f["a0"] = {form: float(w @ f["areas"]) for form, (w, _, _) in forms.items()}
    f["intervals"] = {form: iv for form, (_, iv, _) in forms.items()}
    f["draws1"] = forms[1][2] if kind == "cosine" else None
    f["joined"] = lib.joined_interval([f["intervals"][x] for x in lib.JOINED_FORMS])
    f["span"] = lib.a0_span(lib.LONGEST_PERIODS, f["areas"])
    f["a1_form4"] = float(lib.fit_coefficients(lib.LONGEST_PERIODS, f["areas"], lib.IDENTICAL_FORM)[1])
    f["b1280"], f["b_se"], f["b_effect"] = b_term(f["areas"], ms)
    identical_rule(d, f, kind, v_max, v_min, k, repeat)
    return f


def identical_rule(d, f, kind, v_max, v_min, k, repeat):
    """Whether the replicates count as identical at all five leaders, by the spreads of the two controls."""
    controls = [d.control.get((kind, v_max, v_min, p, k, repeat)) for p in LONG]
    spreads = [float(d.spread[j]) for j in f["jobs"]]
    f["spread"] = max(spreads)
    f["control_spread"] = None if any(x is None for x in controls) else min(controls)
    f["identical"] = f["control_spread"] is not None and all(x <= c for x, c in zip(spreads, controls))
    f["point"] = f["a0"][lib.IDENTICAL_FORM] if f["identical"] else f["a0"][1]
    f["reported"] = f["span"] if f["identical"] else f["joined"]


def vectors_of(d, kind):
    out = set()
    for arm, block, slot, k_, *_ in d.index:
        if k_ == kind:
            out.add((block, slot, arm))
    return sorted(out, key=lambda x: (BLOCK_CODES[x[0]], x[1], ARMS.index(x[2])))


def all_fits(d):
    """Every fit behind the cosine leaders and behind the steady leader."""
    fits = {}
    for block, slot, arm in vectors_of(d, "cosine"):
        for v_max, v_min in CONFIGS:
            if not runs_at(block, v_max):
                continue
            for k in cosine_steps(arm, block, LONG[0]):
                fits[(arm, block, slot, "cosine", v_max, v_min, k, 0)] = fit_of(d, arm, block, slot, "cosine", v_max,
                                                                                v_min, k, 0)
    for block, slot, arm in vectors_of(d, "steady"):
        for v in lib.STEADY_SPEEDS:
            if steady_runs_at(block, v):
                for k in lib.PART2_STEPS:
                    for r in range(1, lib.STEADY_REPEATS + 1):
                        fits[(arm, block, slot, "steady", v, v, k, r)] = fit_of(d, arm, block, slot, "steady", v, v,
                                                                                k, r)
    return fits


def cosine_fit(fits, arm, block, slot, v_max, v_min, k):
    """The fit of a cosine leader; the size of 10 to 20 m/s is the range's own."""
    return fits.get((arm, block, slot, "cosine", v_max, v_min, k, 0))


FIT_COLUMNS = ("arm", "block", "slot", "kind", "v_max", "v_min", "k", "repeat", "lost", "kept", "collided") + tuple(
    f"area_{p:.0f}" for p in lib.LONGEST_PERIODS) + tuple(
    f"area_{p:.0f}_{e}" for p in lib.LONGEST_PERIODS for e in ("low", "high")) + tuple(
    f"a0_form{x}" for x in lib.FIT_FORMS) + tuple(f"a0_form{x}_{e}" for x in lib.FIT_FORMS for e in ("low", "high")) + (
    "identical", "spread", "control_spread", "a0", "reported_low", "reported_high", "b_1280", "b_1280_se",
    "b_added_to_a0", "a1_form4", "raw_median_1280", "raw_mean_1280", "scatter_1280")


def fit_rows(fits):
    rows = []
    for f in fits.values():
        head = (*f["key"], f["lost"], min(f["kept"]), sum(f["collided"]), *f["areas"])
        if f["lost"]:
            rows.append(head + (None,) * (len(FIT_COLUMNS) - len(head) - 3) + (f["raw_median"][-1], f["raw_mean"][-1],
                                                                                f["scatter"]))
            continue
        rows.append(head + tuple(x for iv in f["area_intervals"] for x in iv) + tuple(f["a0"].values())
                    + tuple(x for iv in f["intervals"].values() for x in iv)
                    + (f["identical"], f["spread"], f["control_spread"], f["point"], *f["reported"], f["b1280"],
                       f["b_se"], f["b_effect"], f["a1_form4"], f["raw_median"][-1], f["raw_mean"][-1], f["scatter"]))
    return rows


def area_rows(d):
    """The area of every cosine job, at all 13 periods, for the sweep of period."""
    j = d.jobs
    cosine = np.flatnonzero(j["kind"] == "cosine")
    numbers = [np.asarray(d.rec[name])[cosine] for name in ("area", "replicates_kept", "replicates_collided",
                                                            "raw_median_area", "raw_mean_area", "scatter_spacing")]
    heads = [j[name][cosine] for name in ("arm", "block", "slot", "v_max", "v_min", "period", "k")]
    return list(zip(*heads, *numbers))


AREA_COLUMNS = ("arm", "block", "slot", "v_max", "v_min", "period", "k", "area", "kept", "collided", "raw_median",
                "raw_mean", "scatter_spacing")


# ---------------------------------------------------------------------------------------------------------------------
# The second part: the band of the arm without memory
# ---------------------------------------------------------------------------------------------------------------------

def band_inputs(vectors, slot):
    cc = vectors[("w99_sumo", slot)]
    return cc, cc[2] / cc[1]


def meets_conditions(cc, v_max, v_min, ks=(16, lib.LIMIT_STEP)):
    """The third condition at 320 s, and the fourth at 320 s at each of the steps."""
    period = lib.LONGEST_PERIODS[0]
    out = []
    for k in ks:
        truths, _, _ = lib.band_conditions(cc, v_max, v_min, period, 1.0 / (lib.FRAMES_PER_SECOND * k))
        out.append(truths[2] and truths[3])
    return all(out)


def limit_fits(fits, slot, v_max, v_min):
    """The fits of the arm without memory at k = 16 and k = 64, or None if one is lost."""
    fs = [cosine_fit(fits, lib.LIMIT_ARM, "w99_sumo", slot, v_max, v_min, k) for k in (16, lib.LIMIT_STEP)]
    return None if any(f is None or f["lost"] for f in fs) else fs


def r_value(fits, slot, cc, v_max, v_min):
    """R at k = 64 with its range: R64, the limit of the step from 16 and 64, both in the first form of the fit, and
    the reported interval of A0 at 64 over the band's value; None if a fit is lost."""
    fs = limit_fits(fits, slot, v_max, v_min)
    if fs is None:
        return None
    band = lib.band_value(cc[1], cc[2], v_max - v_min)
    r16, r64 = fs[0]["a0"][1] / band, fs[1]["a0"][1] / band
    ends = (fs[1]["reported"][1] / band, fs[1]["reported"][0] / band)
    lim = lib.step_limit(r16, r64)
    return {"point": r64, "low": min(r64, lim, *ends), "high": max(r64, lim, *ends), "r16": r16, "band": band}


def band_rows(fits, vectors, report, table):
    """The rows of the band: R at each size, the line of A0 against D, the sizes below cc2/cc1 and the fourth row."""
    slots = sorted(s for b, s in vectors if b == "w99_sumo")
    same = sum(1 for s in slots if s > 0 for v_max, v_min in SIZES
               for f in [cosine_fit(fits, lib.LIMIT_ARM, "w99_sumo", s, v_max, v_min, 16)]
               if f is not None and not f["lost"] and f["identical"])
    report.add("", f"Fits of {lib.LIMIT_ARM} at k = 16 whose replicates count as identical, over the drawn vectors and "
               f"the five sizes: {same}. R takes the first form of the fit at k = 16 and at k = 64.")
    for v_max, v_min in SIZES:
        values, left, partition = {}, 0, 0
        for slot in slots:
            cc, width = band_inputs(vectors, slot)
            if v_max - v_min <= width:
                partition += slot > 0
                continue
            r = r_value(fits, slot, cc, v_max, v_min) if meets_conditions(cc, v_max, v_min) else None
            values[slot] = plain_value(r["point"], r["low"], r["high"]) if r else left_value()
            left += r is None and slot > 0
        name = f"R at k = 64, D = {v_max - v_min:g} m/s"
        report_row(report, table, name, row_over_vectors(values), 1.0, 0.0, "implied under the assumption that the "
                   "follower stays in the three regimes on the edges", differ=True, carrying=v_min == 10.0)
        report.add(f"  vectors left out (lost fit or outside the conditions at 320 s): {left}; vectors with cc2/cc1 at "
                   f"or above D, in the row of the sizes below the band: {partition}")
    line_rows(fits, vectors, slots, report, table)
    share_rows(fits, vectors, slots, report, table)


def line_through(d, a, width, cc2):
    """The size at which the least-squares line of A0 against D crosses zero, over cc2/cc1, and its slope over
    minus cc2, for each column of a, whose rows are the sizes d."""
    dc = d - d.mean()
    slope = dc @ a / (dc @ dc)
    intercept = a.mean(axis=0) - slope * d.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        return -intercept / slope / width, slope / -cc2


def line_values(fits, slot, cc, width):
    """The crossing and the slope of one vector, each as (point, low, high): the point from A0 at k = 64 in the first
    form, the range from the line through the limits of the step and from the percentiles of the same line formed in
    each resampled draw; None if the vector does not enter."""
    sizes = [(v_max, v_min) for v_max, v_min in SIZES if v_max - v_min > width]
    if len(sizes) < 2 or not all(meets_conditions(cc, *s) for s in sizes):
        return None
    fs = [limit_fits(fits, slot, *s) for s in sizes]
    if any(f is None for f in fs):
        return None
    d = np.array([v_max - v_min for v_max, v_min in sizes])
    a64 = np.array([f[1]["a0"][1] for f in fs])
    lim = np.array([lib.step_limit(f[0]["a0"][1], f[1]["a0"][1]) for f in fs])
    draws = np.array([f[1]["draws1"] for f in fs])
    point, limit, drawn = (line_through(d, a, width, cc[2]) for a in (a64[:, None], lim[:, None], draws))
    out = []
    for i in range(2):
        ends = finite_interval(drawn[i])
        values = (point[i][0], limit[i][0], *ends)
        out.append((point[i][0], min(values), max(values)))
    return out


def line_rows(fits, vectors, slots, report, table):
    crossing, slope = {}, {}
    for slot in slots:
        cc, width = band_inputs(vectors, slot)
        lines = line_values(fits, slot, cc, width)
        crossing[slot] = plain_value(*lines[0]) if lines else left_value()
        slope[slot] = plain_value(*lines[1]) if lines else left_value()
    standing = "implied under the same assumption"
    report_row(report, table, "the size at which the line of A0 against D crosses zero, over cc2/cc1, k = 64",
               row_over_vectors(crossing), 1.0, 0.0, standing, differ=True, carrying=True)
    report_row(report, table, "the slope of that line over minus cc2, k = 64", row_over_vectors(slope), 1.0, 0.0,
               standing, differ=True)


def share_values(fits, vectors, slot, v_max, v_min):
    """A vector's values in the row of the sizes below the band, the fourth row and the row of R16 less R64; a lost
    fit is left out of every row the vector belongs to."""
    cc, width = band_inputs(vectors, slot)
    d = v_max - v_min
    f = cosine_fit(fits, lib.LIMIT_ARM, "w99_sumo", slot, v_max, v_min, lib.LIMIT_STEP)
    lost = f is None or f["lost"]
    scale = cc[2] * d
    band = lib.band_value(cc[1], cc[2], d)
    fourth = left_value() if lost else plain_value((f["point"] - band) / scale, (f["reported"][0] - band) / scale,
                                                   (f["reported"][1] - band) / scale)
    below = None
    if d <= width:
        below = left_value() if lost else plain_value(f["point"] / scale, f["reported"][0] / scale,
                                                      f["reported"][1] / scale)
    step = None
    if d > width:
        r = r_value(fits, slot, cc, v_max, v_min)
        step = plain_value(r["r16"] - r["point"]) if r else left_value()
    return below, fourth, step


def share_rows(fits, vectors, slots, report, table):
    standing = "implied under the same assumption"
    for v_max, v_min in SIZES:
        d = v_max - v_min
        rows = {"below": {}, "fourth": {}, "step": {}}
        for slot in slots:
            for name, value in zip(rows, share_values(fits, vectors, slot, v_max, v_min)):
                if value is not None:
                    rows[name][slot] = value
        if rows["below"]:
            report_row(report, table, f"A0 over cc2 D, D = {d:g} m/s at or below cc2/cc1, k = 64",
                       row_over_vectors(rows["below"]), 0.0, None, standing, differ=True)
        report_row(report, table, f"A0 less the band's value over cc2 D, D = {d:g} m/s, k = 64",
                   row_over_vectors(rows["fourth"]), 0.0, None, standing, differ=True)
        if rows["step"]:
            report_row(report, table, f"R at k = 16 less R at k = 64, D = {d:g} m/s", row_over_vectors(rows["step"]),
                       None, 0.0, "reading", differ=True)
            report.add(f"  the theory's first correction of R from k = 16 to 64 at the midpoint: "
                       f"{fmt(first_correction(vectors, d))}")


def first_correction(vectors, d):
    cc = vectors.get(("w99_sumo", 0))
    if cc is None or d <= cc[2] / cc[1]:
        return None
    band = lib.band_value(cc[1], cc[2], d)
    r = [lib.band_value_first_correction(cc[1], cc[2], d, 1.0 / (lib.FRAMES_PER_SECOND * k)) / band
         for k in (16, lib.LIMIT_STEP)]
    return r[0] - r[1]


def band_table(fits, d, vectors):
    """For the arm without memory: R, the band's value, cc2/cc1, the inequalities, the shares and the gap's change."""
    rows = []
    for (arm, block, slot, kind, v_max, v_min, k, _), f in fits.items():
        if arm != lib.LIMIT_ARM or kind != "cosine":
            continue
        cc, width = band_inputs(vectors, slot)
        band = lib.band_value(cc[1], cc[2], v_max - v_min)
        r = None if f["lost"] or band == 0.0 else f["point"] / band
        for p, j in zip(lib.LONGEST_PERIODS, f["jobs"]):
            truths, third, fourth = lib.band_conditions(cc, v_max, v_min, p, 1.0 / (lib.FRAMES_PER_SECOND * k))
            rec = d.rec[j]
            rows.append((slot, v_max, v_min, k, p, band, width, r, *truths, third, fourth, *regime_shares(rec),
                         float(rec["gap_change_per_cycle"])))
    return rows


BAND_COLUMNS = ("slot", "v_max", "v_min", "k", "period", "band_value", "cc2_over_cc1", "r", "condition1",
                "condition2", "condition3", "condition4", "margin3", "margin4") + tuple(
    f"share_{r}" for r in REGIMES) + ("gap_change_per_cycle",)


def regime_shares(r):
    x = np.array([r[f"kept_{name}"] for name in REGIMES], dtype=float)
    return tuple(x / x.sum()) if x.sum() > 0 else (None,) * len(REGIMES)


# ---------------------------------------------------------------------------------------------------------------------
# The second part: the rows of the intelligent driver model and of the controls
# ---------------------------------------------------------------------------------------------------------------------

def idm_rows(fits, vectors, report, table):
    """A0 over the area at 1,280 s, and A1 over the lag integral times P, at k = 16, in each range."""
    for (v_max, v_min), blocks in (((20.0, 10.0), ("idm_10_20", "idm_box")), ((8.0, 2.0), ("idm_2_8",))):
        for block in blocks:
            share, ratio, differ = {}, {}, 0
            for slot in sorted(s for b, s in vectors if b == block):
                f = cosine_fit(fits, "idm", block, slot, v_max, v_min, 16)
                if f is None or f["lost"]:
                    share[slot] = ratio[slot] = left_value()
                    continue
                share[slot] = a0_share(f)
                differ += slot > 0 and not f["identical"]
                lag = lib.idm_lag_area(vectors[(block, slot)], v_max, v_min, 1280.0) * 1280.0
                ratio[slot] = plain_value(f["a1_form4"] / lag)
            label = f"{block}, {v_min:g} to {v_max:g} m/s, k = 16"
            report_row(report, table, f"A0 of idm over its area at 1,280 s, {label}", row_over_vectors(share), 0.0,
                       1.0, "implied", carrying=block == "idm_10_20")
            report.add(f"  drawn vectors whose replicates differ, whose range also takes in the resampling interval of "
                       f"the fourth form: {differ}")
            report_row(report, table, f"A1 of idm over its lag integral times P, {label}", row_over_vectors(ratio),
                       1.0, None, "reading")


def a0_share(f):
    """A0 of the fourth form over the area at 1,280 s, with the ends of the span over the four forms, and where the
    replicates differ also of the resampling interval of the fourth form; a fit missing or lost is left out."""
    if f is None or f["lost"]:
        return left_value()
    last = f["areas"][-1]
    ends = f["span"] + (() if f["identical"] else f["intervals"][lib.IDENTICAL_FORM])
    ends = [x / last for x in ends]
    return plain_value(f["a0"][lib.IDENTICAL_FORM] / last, min(ends), max(ends))


def value_text(value):
    return f"{fmt(value['point'])}, range {fmt(value['low'])} to {fmt(value['high'])}"


def ni_rows(fits, d, vectors, report, table):
    """The rows of Ni's arm over the drawn vectors of ni_10_20, with the published values beside each: A0 over the area
    at 1,280 s at k = 16 in the range 10 to 20 m/s, which carries a statement, and at each smaller size; A1 over the lag
    integral times P at each k; and the sign of the area at each period against the sign of c."""
    slots = sorted(x for b, x in vectors if b == "ni_10_20")
    if not any(cosine_fit(fits, "ni", "ni_10_20", x, 20.0, 10.0, 16) for x in slots):
        return
    signs = {x: ni_sign_of_c(vectors[("ni_10_20", x)]) for x in slots}
    drawn = [signs[x] for x in slots if x > 0]
    report.add("", f"Ni's arm. Drawn vectors of ni_10_20 whose c is positive over 10 to 20 m/s: {drawn.count(1)}; "
               f"negative: {drawn.count(-1)}; of neither sign: {drawn.count(0)}. Slot 0, the midpoint of the box, "
               "lies outside the screen and is a reading.")
    for v_max, v_min in (SIZES[-1],) + SIZES[:-1]:
        main = v_min == 10.0
        found = {x: cosine_fit(fits, "ni", "ni_10_20", x, v_max, v_min, 16) for x in slots}
        values = {x: a0_share(f) for x, f in found.items()}
        report_row(report, table, f"A0 of ni over its area at 1,280 s, ni_10_20, {v_min:g} to {v_max:g} m/s, k = 16",
                   row_over_vectors(values), 0.0, 1.0, "implied; a check, since the model has no mechanism for the "
                   "rival", carrying=main, compact=not main)
        published = cosine_fit(fits, "ni", "ni_published", 0, v_max, v_min, 16)
        differ = sum(1 for x, f in found.items() if x > 0 and f is not None and not f["lost"] and not f["identical"])
        spread = "none" if published is None or published["lost"] else fmt(published["spread"])
        report.add(f"  ni_published: {value_text(a0_share(published))}; spread of its replicates' own areas "
                   f"{spread}; drawn vectors whose replicates differ: {differ}")
    for k in lib.PART2_STEPS:
        ratio = {}
        for block, slot in [("ni_10_20", x) for x in slots] + [("ni_published", 0)]:
            f = cosine_fit(fits, "ni", block, slot, 20.0, 10.0, k)
            lag = lib.ni_lag_area(vectors[(block, slot)], 20.0, 10.0, 1280.0) * 1280.0
            ratio[(block, slot)] = left_value() if f is None or f["lost"] else plain_value(f["a1_form4"] / lag)
        drawn_ratio = {x: v for (b, x), v in ratio.items() if b == "ni_10_20"}
        report_row(report, table, f"A1 of ni over its lag integral times P, ni_10_20, 10 to 20 m/s, k = {k}",
                   row_over_vectors(drawn_ratio), 1.0, None, "reading")
        report.add(f"  ni_published: {value_text(ratio[('ni_published', 0)])}")
    ni_sign_lines(d, signs, report)


def ni_sign_of_c(p):
    """+1 or -1 if c keeps that sign over the screen's grid of 10 to 20 m/s, and 0 otherwise."""
    if p[1] <= 20.0:
        return 0
    c = lib.ni_c(np.linspace(10.0, 20.0, lib.SCREEN_GRID_POINTS), p)
    return 1 if np.all(c > 0.0) else (-1 if np.all(c < 0.0) else 0)


def ni_sign_lines(d, signs, report):
    """At each period, at k = 16 in the range 10 to 20 m/s, the drawn vectors whose area has the sign of c, the
    opposite sign, or no sign or none, a reading."""
    report.add("", "The sign of the area of ni at each period against the sign of c, drawn vectors of ni_10_20, 10 to "
               "20 m/s, k = 16 (reading): same, opposite, zero or not a number")
    for p in range(len(lib.PERIODS)):
        same = opposite = other = 0
        for slot, sign in ((x, y) for x, y in signs.items() if x > 0):
            j = d.job("ni", "ni_10_20", slot, "cosine", 20.0, 10.0, p, 16, 0)
            area = float(d.rec[j]["area"]) if j is not None else math.nan
            if not np.isfinite(area) or area == 0.0 or sign == 0:
                other += 1
            elif np.sign(area) == sign:
                same += 1
            else:
                opposite += 1
        report.add(f"  {lib.PERIODS[p]:.4g} s: {same}, {opposite}, {other}")


def control_known(arm, v_max, v_min):
    if arm == "ovm":
        return 0.0, lib.coasting_band_area(v_max, v_min)
    if arm == "matching_band":
        return lib.matching_band_area(v_max, v_min), 1.0
    if arm == "coasting_band":
        return lib.coasting_band_area(v_max, v_min), 1.0
    return None, None


def control_rows2(fits, report, table):
    """The controls: their measured A0 and areas against the known answers, at each k."""
    rows = []
    report.add("", "The controls, A0 against the known answer at each k; for identical replicates the range is the "
               "span over the four forms:")
    for arm in ("ovm", "matching_band", "coasting_band"):
        for v_max, v_min in SIZES + (lib.PERIOD_RANGES[1],):
            for k in lib.PART2_STEPS:
                f = cosine_fit(fits, arm, "control", 0, v_max, v_min, k)
                if f is None:
                    continue
                rows.extend(control_line(report, f, arm, v_max, v_min, k))
    ll_rows(fits, report, rows)
    table.extend(rows)
    return rows


def control_line(report, f, arm, v_max, v_min, k):
    known_value, scale = control_known(arm, v_max, v_min)
    label = f"  {arm}, {v_min:g} to {v_max:g} m/s, k = {k}"
    if f["lost"]:
        report.add(label + f": the fit is lost, {sum(f['collided'])} replicates collided")
        return []
    if arm in ("ovm", "coasting_band") and (v_max, v_min) == lib.PERIOD_RANGES[0] and k == 16:
        report.add(CARRYING)
    if arm == "ovm":
        theory, rival = 0.0, 1.0
        iv = (f["reported"][0] / scale, f["reported"][1] / scale)
        report.interval(label + ", A0 over the coasting band's closed form", iv, theory, rival, not f["identical"])
        for p, a in zip(lib.LONGEST_PERIODS, f["areas"]):
            report.add(f"    A P over tau T 2 pi^2 r^2 at {p:.0f} s: {fmt(a / lib.ovm_lag_area(v_max, v_min, p))}")
    elif known_value == 0.0:
        iv, theory, rival = f["reported"], 0.0, None
        report.interval(label + ", A0", iv, theory, rival, not f["identical"])
    else:
        iv = tuple(sorted((f["reported"][0] / known_value, f["reported"][1] / known_value)))
        theory, rival = 1.0, 0.0
        report.interval(label + ", A0 over its closed form", iv, theory, rival, not f["identical"])
    return [(f"control {arm}, {v_min:g} to {v_max:g} m/s, k = {k}", "control", 1, 1, f["point"], iv[0], iv[1], None,
             None, None, None, None, None, theory, rival, *lib.two_facts(iv, theory, rival))]


def ll_rows(fits, report, rows):
    """Laval and Leclercq's model: A over the exact area at each period, and A0 from the largest to the smallest size
    against the same from the quadrature."""
    for k in lib.PART2_STEPS:
        a0 = {}
        for v_max, v_min in SIZES + (lib.PERIOD_RANGES[1],):
            f = cosine_fit(fits, "laval_leclercq", "control", 0, v_max, v_min, k)
            if f is None or f["lost"]:
                continue
            exact = [lib.laval_leclercq_area(v_max, v_min, p) for p in lib.LONGEST_PERIODS]
            ratios = " ".join(fmt(a / e) for a, e in zip(f["areas"], exact))
            report.add(f"  laval_leclercq, {v_min:g} to {v_max:g} m/s, k = {k}: A over the exact area at the five "
                       f"periods {ratios}")
            a0[(v_max, v_min)] = (f, lib.fit_a0(lib.LONGEST_PERIODS, exact, 1))
        if SIZES[0] in a0 and SIZES[-1] in a0:
            fa, fb = a0[SIZES[-1]][0], a0[SIZES[0]][0]
            value, iv, differ = change_less_known(fa, fb, SIZES[-1], SIZES[0])
            label = "interval" if differ else "span over the four forms, not an interval"
            report.interval(f"  laval_leclercq, k = {k}, A0 of the largest size less the smallest, less the same from "
                            f"the quadrature ({label})", iv, 0.0, None, differ)
            rows.append((f"control laval_leclercq change with size, k = {k}", "control", 1, 1, value, iv[0], iv[1],
                         None, None, None, None, None, None, 0.0, None, *lib.two_facts(iv, 0.0, None)))


def steady_rows(fits, d, report):
    """The control behind a steady leader: the shares of its intervals that contain zero, pooled and by the measured
    period of the follower's own oscillation."""
    rows, groups = [], {}
    for key, f in fits.items():
        if key[3] != "steady":
            continue
        arm, block, slot, _, v, _, k, repeat = key
        rec = d.rec[f["jobs"][-1]]
        own_t = float(rec["own_period"])
        if f["lost"]:
            rows.append((arm, block, slot, v, k, repeat, True, None, None, None, None, own_t,
                         float(rec["own_orbit_area"]), float(rec["own_range_spacing"])))
            continue
        lo, hi = f["reported"]
        rows.append((arm, block, slot, v, k, repeat, False, f["identical"], f["point"], lo, hi, own_t,
                     float(rec["own_orbit_area"]), float(rec["own_range_spacing"])))
        group = groups.setdefault((arm, v, k, f["identical"], period_group(own_t)), [0, 0, 0])
        group[0 if lo <= 0.0 <= hi else (1 if lo > 0.0 else 2)] += 1
    report.add("", "The control behind a steady leader (known answer A0 = 0): intervals that contain 0, lie wholly "
               "above and wholly below it, by arm, middle speed, k, identical replicates (listed apart, a point or a "
               "span in place of an interval) and the measured period T of the follower's own oscillation:")
    pooled = {}
    for (arm, v, k, identical, _), counts in groups.items():
        total = pooled.setdefault((arm, k, identical), [0, 0, 0])
        for i in range(3):
            total[i] += counts[i]
    for (arm, k, identical), (inside, above, below) in sorted(pooled.items(), key=str):
        report.add(f"  {arm}, every middle speed, k = {k}, {'identical' if identical else 'differing'} replicates: "
                   f"{inside} contain 0, {above} above, {below} below")
    for (arm, v, k, identical, t_group), (inside, above, below) in sorted(groups.items(), key=str):
        report.add(f"  {arm}, {v:g} m/s, k = {k}, {'identical' if identical else 'differing'} replicates, T "
                   f"{t_group}: {inside} contain 0, {above} above, {below} below")
    return rows


def period_group(t):
    if not np.isfinite(t):
        return "not measured"
    for edge in (10.0, 30.0, 100.0):
        if t < edge:
            return f"below {edge:g} s"
    return "100 s or more"


STEADY_COLUMNS = ("arm", "block", "slot", "speed", "k", "repeat", "lost", "identical", "a0", "low", "high",
                  "own_period_1280", "own_orbit_area_1280", "own_range_spacing_1280")


# ---------------------------------------------------------------------------------------------------------------------
# The second part: the arms with memory and the readings
# ---------------------------------------------------------------------------------------------------------------------

def memory_rows(fits, vectors, report, table):
    for arm in MEMORY_ARMS:
        block = "w99_sumo" if arm.startswith("w99_sumo") else "w99_chaudhari"
        slots = sorted(s for b, s in vectors if b == block)
        for v_max, v_min in SIZES:
            values = {s: fit_value(cosine_fit(fits, arm, block, s, v_max, v_min, 16)) for s in slots}
            report_row(report, table, f"A0 of {arm}, D = {v_max - v_min:g} m/s, k = 16", row_over_vectors(values),
                       None, 0.0, "reading with a known rival", differ=True)
        change = {s: difference_value(cosine_fit(fits, arm, block, s, *SIZES[-1], 16),
                                      cosine_fit(fits, arm, block, s, *SIZES[0], 16)) for s in slots}
        report_row(report, table, f"A0 of {arm}, largest size less smallest, k = 16", row_over_vectors(change), None,
                   0.0, "reading with a known rival", differ=True)
    slots = sorted(s for b, s in vectors if b == "w99_sumo")
    for v_max, v_min in SIZES:
        diff = {s: difference_value(cosine_fit(fits, "w99_sumo", "w99_sumo", s, v_max, v_min, 16),
                                    cosine_fit(fits, lib.LIMIT_ARM, "w99_sumo", s, v_max, v_min, 16)) for s in slots}
        report_row(report, table, f"A0 of w99_sumo less w99_sumo_memoryless, D = {v_max - v_min:g} m/s, k = 16",
                   row_over_vectors(diff), None, 0.0, "reading with a known rival", differ=True)


def fit_value(f):
    if f is None or f["lost"]:
        return left_value()
    return plain_value(f["point"], *f["reported"])


def difference_value(fa, fb):
    """A difference of A0 in the first form between two fits, with the interval of the difference of their draws."""
    if fa is None or fb is None or fa["lost"] or fb["lost"]:
        return left_value()
    return plain_value(fa["a0"][1] - fb["a0"][1], *finite_interval(fa["draws1"] - fb["draws1"]))


def scatter_rows(fits, d, vectors, report, table):
    for arm in MEMORY_ARMS:
        block = "w99_sumo" if arm.startswith("w99_sumo") else "w99_chaudhari"
        values = {}
        for slot in sorted(s for b, s in vectors if b == block):
            cos = d.job(arm, block, slot, "cosine", 20.0, 10.0, STEADY_PERIOD, 16, 0)
            st = d.job(arm, block, slot, "steady", STEADY_MIDDLE, STEADY_MIDDLE, STEADY_PERIOD, 16, 1)
            if cos is None or st is None or d.rec[cos]["replicates_collided"] or d.rec[st]["replicates_collided"]:
                values[slot] = left_value()
                continue
            below = float(d.rec[st]["scatter_spacing"])
            values[slot] = plain_value(float(d.rec[cos]["scatter_spacing"]) / below) if below > 0.0 else left_value()
        report_row(report, table, f"scatter behind the cosine leader over that behind the steady leader, {arm}, 10 to "
                   "20 m/s and 15 m/s, 1,280 s, k = 16", row_over_vectors(values), None, 1.0,
                   "reading with a known rival")


def reading_levels(fits, vectors, lag_contradicts):
    """The level of a zero A0 for identical replicates at each size and k: the largest size of A0 in the fourth form
    over the optimal velocity model and the screened vectors of idm, and the same without the optimal velocity
    model, for its own reading. None if the carrying interval on lag contradicts the theory."""
    if lag_contradicts:
        return None
    out = {}
    for v_max, v_min in SIZES:
        for k in lib.PART2_STEPS:
            idm = [abs(f["a0"][lib.IDENTICAL_FORM]) for s in sorted(x for b, x in vectors if b == "idm_10_20")
                   if s > 0 for f in [cosine_fit(fits, "idm", "idm_10_20", s, v_max, v_min, k)]
                   if f is not None and not f["lost"]]
            ovm = cosine_fit(fits, "ovm", "control", 0, v_max, v_min, k)
            ovm_level = abs(ovm["a0"][lib.IDENTICAL_FORM]) if ovm is not None and not ovm["lost"] else 0.0
            out[(v_max, v_min, k)] = (max(idm + [ovm_level]), max(idm + [0.0]))
    return out


def sign_and_change(fs, levels, own, k, arm):
    """The sign of A0 at each size and of the change from the smallest to the largest size. A size whose replicates
    count as identical is read against the level, and one whose replicates differ by its reported interval. For
    Laval and Leclercq's model the change is read after the quadrature's own change is taken off."""
    if any(f is None or f["lost"] for f in fs):
        return [None] * len(fs), None
    level = None if levels is None else [levels[(v_max, v_min, k)][1 if own else 0] for v_max, v_min in SIZES]
    signs = [size_sign(f, None if level is None else lv) for f, lv in zip(fs, level or [None] * len(fs))]
    value, iv, differ = change_less_known(fs[-1], fs[0], SIZES[-1], SIZES[0], arm == "laval_leclercq")
    if differ:
        return signs, lib.sign_by_interval(iv)
    return signs, None if level is None else lib.sign_by_level(value, max(level))


def size_sign(f, level):
    if not f["identical"]:
        return lib.sign_by_interval(f["joined"])
    return None if level is None else lib.sign_by_level(f["a0"][lib.IDENTICAL_FORM], level)


def change_less_known(fa, fb, size_a, size_b, known=True):
    """The change of A0 from size b to size a, less the quadrature's change for Laval and Leclercq's model if known:
    its value, its interval or span, and whether the replicates differ at either size. Where they differ the first
    form and the difference of the draws are used, and otherwise the fourth form and the spans over the four forms."""
    differ = not (fa["identical"] and fb["identical"])
    form = 1 if differ else lib.IDENTICAL_FORM
    exact = 0.0
    if known and fa["key"][0] == "laval_leclercq":
        exact = (lib.fit_a0(lib.LONGEST_PERIODS, [lib.laval_leclercq_area(*size_a, p) for p in lib.LONGEST_PERIODS],
                            form)
                 - lib.fit_a0(lib.LONGEST_PERIODS, [lib.laval_leclercq_area(*size_b, p) for p in lib.LONGEST_PERIODS],
                              form))
    value = fa["a0"][form] - fb["a0"][form] - exact
    if differ:
        lo, hi = finite_interval(fa["draws1"] - fb["draws1"])
    else:
        lo, hi = fa["span"][0] - fb["span"][1], fa["span"][1] - fb["span"][0]
    return value, (lo - exact, hi - exact), differ


NOT_MADE = "not made: the pair of controls does not separate lag from memory"


def reading_rows(fits, d, vectors, levels, part1_info, separate=True):
    """The readings over the five sizes; none is made if the pair of controls does not separate the two origins."""
    rows = []
    targets = [(a, "control", 0) for a in CONTROL_ARMS]
    targets += [(a, "w99_sumo" if a.startswith("w99_sumo") else "w99_chaudhari", s) for a in MEMORY_ARMS
                for b, s in sorted(vectors) if b == ("w99_sumo" if a.startswith("w99_sumo") else "w99_chaudhari")]
    for arm, block, slot in targets:
        fs = [cosine_fit(fits, arm, block, slot, v_max, v_min, 16) for v_max, v_min in SIZES]
        if any(f is None for f in fs):
            continue
        signs, change = sign_and_change(fs, levels, arm == "ovm", 16, arm)
        line = lib.reading_of_vector(signs, change) if separate else NOT_MADE
        split = cycle_split(d, arm, block, slot) if line == lib.READING_CYCLE else ""
        rows.append(reading_row(fs, arm, block, slot, signs, change, line, split, vectors, d, part1_info))
    return rows


def cycle_split(d, arm, block, slot):
    """The split of the cycle's line by the arm's own range of spacing behind the steady leader at 15 m/s, 1,280 s,
    k = 16 and the first repeat, against the level of rest of that range."""
    j = d.job(arm, block, slot, "steady", STEADY_MIDDLE, STEADY_MIDDLE, STEADY_PERIOD, 16, 1)
    cos = d.job(arm, block, slot, "cosine", 20.0, 10.0, STEADY_PERIOD, 16, 0)
    ratio = None
    if j is not None and cos is not None and float(d.rec[j]["scatter_spacing"]) > 0.0:
        ratio = float(d.rec[cos]["scatter_spacing"]) / float(d.rec[j]["scatter_spacing"])
    own = float(d.rec[j]["own_range_spacing"]) if j is not None else None
    return lib.split_cycle_reading(own, d.rest_range.get(STEADY_MIDDLE), ratio)


def reading_row(fs, arm, block, slot, signs, change, line, split, vectors, d, part1_info):
    cc = vectors.get((block, slot), ())
    coasting = [lib.coasting_band_area(v_max, v_min) for v_max, v_min in SIZES]
    half = [None if f["lost"] else (f["reported"][1] - f["reported"][0]) / 2.0 / c for f, c in zip(fs, coasting)]
    f = fs[-1]
    j = d.job(arm, block, slot, "steady", STEADY_MIDDLE, STEADY_MIDDLE, STEADY_PERIOD, 16, 1)
    residue = None
    if j is not None:
        t, o = float(d.rec[j]["own_period"]), float(d.rec[j]["own_orbit_area"])
        if np.isfinite(t) and np.isfinite(o):
            effect = float(lib.a0_weights(lib.LONGEST_PERIODS, 1) @ np.array(lib.LONGEST_PERIODS)) / 1280.0
            residue = lib.residue_estimate(1280.0, t, o, lib.WARM_UP_EXTRA) * effect
    raw = None if f["lost"] or f["areas"][-1] == 0.0 else f["raw_mean"][-1] / f["areas"][-1]
    return (arm, block, slot, line, split, " ".join(str(x) for x in signs), change,
            " ".join(fmt(None if x["lost"] else x["point"]) for x in fs), " ".join(fmt(x) for x in half),
            raw, residue, *part1_info.get((arm, block, slot), ("", None)), " ".join(fmt(x) for x in cc))


READING_COLUMNS = ("arm", "block", "slot", "reading", "split", "signs_by_size", "change", "a0_by_size_k16",
                   "half_width_over_coasting_by_size", "raw_mean_over_area_1280", "residue_estimate",
                   "part1_class_at_v_max", "part1_spread_of_mean_spacing_at_v_max_k16", "vector")


# ---------------------------------------------------------------------------------------------------------------------
# The second part: the analysis and the report
# ---------------------------------------------------------------------------------------------------------------------

def part1_summary(args, vectors):
    """The first part's class of every arm and vector at v_max of 20 m/s, and the spread of its mean spacing over
    the runs there at k = 16, for the readings."""
    if args.part1 is None:
        raise InputError("the second part needs --part1, the folder of the first part's outputs")
    a = analyse_part1(args.part1, vectors)
    jobs, c = a["jobs"], a["classes"]
    out = {}
    for j in np.flatnonzero(jobs["speed"] == lib.SIZE_V_MAX):
        out[(jobs["arm"][j], jobs["block"][j], int(jobs["slot"][j]))] = (CLASSES[c["class"][j]], c["spread"][j, -1])
    return out, a


def part2(folder, args):
    vectors = need_vectors(args)
    with np.errstate(divide="ignore", invalid="ignore"):
        part1_info, _ = part1_summary(args, vectors)
        d = Part2(folder, vectors)
        fits = all_fits(d)
        report = Report("The test of equilibria and hysteresis, second part")
        report.add(f"Kept cycles of the run, from its record: {read_run_record(folder)['kept_cycles']}.",
                   f"{len(d.jobs['job'])} jobs, {d.info['replicates']} replicates each; {INTERVAL_CANDIDATE} intervals;"
                   " the two controls of the rule for identical replicates run at every step, k = 64 included.",
                   f"Fits lost to a collided replicate: {sum(1 for f in fits.values() if f['lost'])} of {len(fits)}.",
                   "The level of rest of the range of the spacing behind the steady leader, at k = 16: the largest "
                   "range of ovm and of idm at idm_screened over the five periods and the eight repeats at each middle "
                   "speed. Both controls start on their equilibrium spacing, so the level is of the size of rounding: "
                   + "; ".join(f"{v:g} m/s {fmt(x)} m" for v, x in sorted(d.rest_range.items())) + ".")
        table = []
        band_rows(fits, vectors, report, table)
        idm_rows(fits, vectors, report, table)
        ni_rows(fits, d, vectors, report, table)
        lag_contradicts = lag_check(table)
        control_rows2(fits, report, table)
        memory_rows(fits, vectors, report, table)
        scatter_rows(fits, d, vectors, report, table)
        steady = steady_rows(fits, d, report)
        levels = reading_levels(fits, vectors, lag_contradicts)
        separate = controls_separate(table)
        if not separate:
            report.add("", "The interval of ovm contains 1, or that of the coasting band contains 0, in the range "
                       "10 to 20 m/s at k = 16, so the measure does not separate lag from memory, and no reading is "
                       "made.")
        readings = reading_rows(fits, d, vectors, levels, part1_info, separate)
        reading_lines(report, readings, levels)
        tables = {"rate_part2_fits.csv": csv_text(FIT_COLUMNS, fit_rows(fits)),
                  "rate_part2_areas.csv": csv_text(AREA_COLUMNS, area_rows(d)),
                  "rate_part2_band.csv": csv_text(BAND_COLUMNS, band_table(fits, d, vectors)),
                  "rate_part2_rows.csv": csv_text(ROW_COLUMNS, table),
                  "rate_part2_readings.csv": csv_text(READING_COLUMNS, readings),
                  "rate_part2_steady.csv": csv_text(STEADY_COLUMNS, steady)}
    return report.text(), tables


def controls_separate(table):
    """Whether neither interval of the pair of controls, ovm and the coasting band in the range 10 to 20 m/s at
    k = 16, contains its rival's value. A pair that is missing does not separate."""
    found = {}
    for row in table:
        for arm in ("ovm", "coasting_band"):
            if row[0] == f"control {arm}, 10 to 20 m/s, k = 16":
                found[arm] = row[16]
    return len(found) == 2 and not any(found.values())


def lag_check(table):
    """Whether the carrying interval on lag, idm_10_20 in the range 10 to 20 m/s, contains 1 and not 0."""
    for row in table:
        if row[0] == "A0 of idm over its area at 1,280 s, idm_10_20, 10 to 20 m/s, k = 16":
            return bool(row[16]) and not bool(row[15])
    return False


def reading_lines(report, readings, levels):
    report.add("", "The readings of the arms with memory and of the controls over the five sizes, at k = 16:")
    if levels is None:
        report.add("  the carrying interval on lag contradicts the theory, so the level for identical replicates is "
                   "not used, and such readings are unknown")
    for arm in CONTROL_ARMS + MEMORY_ARMS:
        mine = [r for r in readings if r[0] == arm]
        counts = {}
        for r in mine:
            counts[r[3]] = counts.get(r[3], 0) + 1
        if mine:
            report.add(f"  {arm}: " + "; ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    expected = "not given" if NONE_SEEN_SHARE is None else f"{NONE_SEEN_SHARE:.3f} of the vectors without one"
    report.add(f"  the expected share of vectors without a persistent part that read as no persistent part seen: "
               f"{expected}")
    want = {"ovm": lib.READING_NONE_SEEN, "matching_band": lib.READING_MATCHING, "coasting_band": lib.READING_COASTING,
            "laval_leclercq": lib.READING_CYCLE}
    for r in readings:
        if r[0] in want:
            report.add(f"  control {r[0]}: its own line is '{want[r[0]]}'; it reads '{r[3]}'; its own line: "
                       f"{fmt(r[3] == want[r[0]])}")


# ---------------------------------------------------------------------------------------------------------------------
# The parts on recorded episodes: reading
# ---------------------------------------------------------------------------------------------------------------------

def frames_of(seconds, rate):
    return int(round(seconds * rate))


def read_test_episode(folder, episode_id):
    """An episode at the test's frame rate, with its header; another rate is refused by name."""
    head, frames, rate, version = lib.read_episode(lib.episode_path(folder, episode_id))
    if rate != lib.FRAMES_PER_SECOND:
        raise InputError(f"episode {episode_id} is sampled at {rate} frames per second, and the test runs at "
                         f"{lib.FRAMES_PER_SECOND}")
    if head["episode_id"] != episode_id:
        raise InputError(f"episode {episode_id} carries the identifier {head['episode_id']}")
    return {"header": head, "frames": frames, "rate": rate, "version": version}


JIANG_RUN = ("experiment", "set", "run", "pass_number")
JIANG_PAIR = ("experiment", "set", "follower_id", "leader_id")


def read_replays(folder, name, episodes_folder):
    """The jobs, the replays mapped from disk and the flags of the third or sixth part, checked against each other and
    against the episodes' headers. Each episode gets its run and pair: from the header's lane in the third part, and
    from the reader's table episodes.csv in the episodes' folder in the sixth."""
    path = folder / f"{name}_jobs.csv"
    jobs = lib.read_columns(path, ints=("job", "episode", "run", "follower", "leader", "slot", "first_record",
                                        "frames"), texts=("arm", "block"))
    known(jobs["arm"], ARMS, path, "arm")
    known(jobs["block"], BLOCKS, path, "block")
    info, frames = lib.read_records(folder / f"{name}_replays.bin", f"{name}_replays.bin")
    flags = lib.read_columns(folder / f"{name}_flags.csv", ints=("job", "collided", "gap_exceeded", "clamped_start",
                                                                 "emergency_steps"))
    check_replay_jobs(path, name, jobs, info, flags)
    episodes = {int(e): read_test_episode(episodes_folder, int(e)) for e in np.unique(jobs["episode"])}
    for j in range(len(jobs["job"])):
        h = episodes[int(jobs["episode"][j])]["header"]
        expect_complete((h["lane"], h["follower_id"], h["leader_id"], h["n_frames"]) ==
                        (jobs["run"][j], jobs["follower"][j], jobs["leader"][j], jobs["frames"][j]),
                        f"{path}: job {j} disagrees with the header of episode {jobs['episode'][j]}")
    if name == "part6":
        add_reader_runs(episodes, episodes_folder)
    else:
        for ep in episodes.values():
            h = ep["header"]
            ep["run"], ep["run_code"], ep["pair"] = str(h["lane"]), int(h["lane"]), (h["follower_id"], h["leader_id"])
    return jobs, frames, flags, episodes


def check_replay_jobs(path, name, jobs, info, flags):
    n = len(jobs["job"])
    expect_complete(np.array_equal(jobs["job"], np.arange(n)), f"{path}: the jobs are not numbered 0 to n - 1")
    first = np.concatenate([[0], np.cumsum(jobs["frames"])[:-1]]).astype(np.int64)
    expect_complete(np.array_equal(jobs["first_record"], first), f"{path}: a job's first record is not where the "
                    "records of the jobs before it end")
    expect_complete(info["records"] == int(jobs["frames"].sum()), f"{name}_replays.bin has another number of frames "
                    "than the jobs own")
    expect_complete(np.array_equal(flags["job"], np.arange(n)), f"{name}_flags.csv does not hold every job once")


def add_reader_runs(episodes, folder):
    """The run and the pair of each episode from the reader's table: the run is the experiment, the set, the run and
    the pass, and the pair the experiment, the set and the two cars."""
    table = lib.read_columns(pathlib.Path(folder) / "episodes.csv", ints=("episode_id",),
                             texts=tuple(dict.fromkeys(JIANG_RUN + JIANG_PAIR)))
    rows = {int(e): i for i, e in enumerate(table["episode_id"])}
    runs = sorted({tuple(table[c][i] for c in JIANG_RUN) for i in rows.values()})
    for e, ep in episodes.items():
        if e not in rows:
            raise InputError(f"episodes.csv has no row of episode {e}")
        i = rows[e]
        run = tuple(table[c][i] for c in JIANG_RUN)
        ep["run"], ep["run_code"] = "/".join(run), runs.index(run)
        ep["pair"] = tuple(table[c][i] for c in JIANG_PAIR)


# ---------------------------------------------------------------------------------------------------------------------
# The parts on recorded episodes: series, cycles and areas
# ---------------------------------------------------------------------------------------------------------------------

def centred_average(x, frames):
    """The centred moving average over an odd number of frames, with the frames at either end unused (NaN)."""
    x = np.asarray(x, dtype=float)
    half = frames // 2
    out = np.full(x.size, np.nan)
    if x.size >= frames:
        out[half:x.size - half] = np.convolve(x, np.ones(frames) / frames, mode="valid")
    return out


def local_maxima(v, window):
    """The local maxima of a smoothed series: the highest point within window frames on either side, the first of
    equal points, none within that distance of either end of the defined part."""
    defined = np.flatnonzero(~np.isnan(v))
    if defined.size == 0:
        return []
    first, last = int(defined[0]), int(defined[-1])
    out = []
    for i in range(first + window, last - window + 1):
        if np.all(v[i] > v[i - window:i]) and np.all(v[i] >= v[i + 1:i + window + 1]):
            out.append(i)
    return out


def cycles_of(v_leader, rate, depth=min(CYCLE_DEPTHS)):
    """The cycles (start, end, depth) between consecutive local maxima whose depth is at least depth."""
    peaks = local_maxima(v_leader, frames_of(MAX_WINDOW_SECONDS, rate))
    out = []
    for i, j in zip(peaks, peaks[1:]):
        d = min(v_leader[i], v_leader[j]) - float(np.min(v_leader[i:j + 1]))
        if d >= depth:
            out.append((i, j, float(d)))
    return out


def path_area(v, s, start, end):
    vv, ss = v[start:end + 1], s[start:end + 1]
    return lib.loop_area(vv, ss), lib.closing_contribution(vv, ss)


def cycle_terms(v_leader, start, end, rate):
    """The lag term, the band term and the terms of the depth's fit of one cycle of the smoothed leader. The lag term
    sums the squared acceleration over the cycle's frames from its start up to, and not including, its end."""
    dt = 1.0 / rate
    v = v_leader[start:end + 1]
    accel = np.gradient(v, dt)
    lag = float(np.sum(accel[:-1] ** 2) * dt)
    band = 0.5 * (v[0] ** 2 + v[-1] ** 2) - float(np.min(v)) ** 2
    depth = min(v[0], v[-1]) - float(np.min(v))
    period = (end - start) * dt
    return lag, band, depth ** 2 / period, depth ** 2


def residual_series(x, rate):
    """The residuals of a position about a local fit of third order over RESIDUAL_FIT_SECONDS, NaN at the ends."""
    n = frames_of(RESIDUAL_FIT_SECONDS, rate) | 1
    half = n // 2
    x = np.asarray(x, dtype=float)
    out = np.full(x.size, np.nan)
    if x.size < n:
        return out
    t = np.arange(-half, half + 1, dtype=float)
    centre = np.linalg.pinv(np.vander(t, 4))[-1]
    out[half:x.size - half] = x[half:x.size - half] - np.convolve(x, centre[::-1], mode="valid")
    return out


def noise_seed(run, follower, episode, arm, block, slot):
    return np.random.SeedSequence(entropy=NOISE_ENTROPY, spawn_key=(int(run), int(follower), int(episode),
                                                                     ARMS.index(arm), BLOCK_CODES[block], int(slot)))


def resampled_noise(donors, n, block, rng, fade=0):
    """n values of noise from blocks drawn from the donors' residual series, or None if none can give a block. Two
    blocks in a row overlap by fade frames, over which the first fades out and the second in with weights whose
    squares add to one, so that a joint is not a jump and the variance of independent blocks is kept."""
    usable = []
    for r in donors:
        valid = np.flatnonzero(~np.isnan(r))
        if valid.size >= block:
            usable.append(r[valid[0]:valid[-1] + 1])
    if not usable:
        return None
    theta = 0.5 * np.pi * (np.arange(fade) + 0.5) / fade if fade else np.zeros(0)
    out = np.zeros(0)
    while out.size < n + fade:
        donor = usable[int(rng.integers(len(usable)))]
        start = int(rng.integers(donor.size - block + 1))
        piece = donor[start:start + block]
        if out.size and fade:
            joint = out[-fade:] * np.cos(theta) + piece[:fade] * np.sin(theta)
            out = np.concatenate([out[:-fade], joint, piece[fade:]])
        else:
            out = np.concatenate([out, piece])
    return out[:n]


def recorded_series(episode):
    f, rate = episode["frames"], episode["rate"]
    n = frames_of(SMOOTH_SECONDS, rate)
    return {"v_leader": centred_average(f["v_leader"], n), "v": centred_average(f["v_follower"], n),
            "s": centred_average(f["s_obs"], n), "residual": residual_series(f["x_follower"], rate), "rate": rate}


def donors_of(e, episodes, series):
    """The residuals of the other followers of the same run; the other segments of the same follower are not
    donors."""
    run, follower = episodes[e]["run"], episodes[e]["header"]["follower_id"]
    return [series[d]["residual"] for d, ep in episodes.items()
            if ep["run"] == run and ep["header"]["follower_id"] != follower]


def all_donors(episodes, series):
    """The donors of every episode, formed once per run and follower."""
    by_key = {}
    for e, ep in episodes.items():
        key = (ep["run"], ep["header"]["follower_id"])
        if key not in by_key:
            by_key[key] = donors_of(e, episodes, series)
    return {e: by_key[(ep["run"], ep["header"]["follower_id"])] for e, ep in episodes.items()}


# ---------------------------------------------------------------------------------------------------------------------
# The parts on recorded episodes: the replays and the estimate of the bias
# ---------------------------------------------------------------------------------------------------------------------

NOISE_FADE_SECONDS = 1.0


def replay_cycle_areas(j, jobs, frames, episode, cycles, donors):
    """The areas of one replay over the cycles: as replayed; with the speed and gap derived from its position as the
    data derive theirs; the same with resampled residuals of the other followers added to the position; and, as the
    control, with resampled residuals of the replay's own position added."""
    start, n = int(jobs["first_record"][j]), int(jobs["frames"][j])
    piece = frames[start:start + n]
    v, gap = np.asarray(piece["speed"], dtype=float), np.asarray(piece["gap"], dtype=float)
    rate, f, h = episode["rate"], episode["frames"], episode["header"]
    x = f["x_leader"].astype(float) - gap - h["L_leader"]
    rng = np.random.Generator(np.random.PCG64(noise_seed(episode["run_code"], jobs["follower"][j], jobs["episode"][j],
                                                         jobs["arm"][j], jobs["block"][j], jobs["slot"][j])))
    block, fade = frames_of(NOISE_BLOCK_SECONDS, rate), frames_of(NOISE_FADE_SECONDS, rate)
    noise = resampled_noise(donors, n, block, rng, fade)
    own = resampled_noise([residual_series(x, rate)], n, block, rng, fade)
    smooth = frames_of(SMOOTH_SECONDS, rate)
    series = [(centred_average(v, smooth), centred_average(gap, smooth)), derived_series(x, f, h, rate, smooth)]
    series += [None if z is None else derived_series(x + z, f, h, rate, smooth) for z in (noise, own)]
    out = [tuple(math.nan if p is None else path_area(*p, i, k)[0] for p in series) for i, k, _ in cycles]
    return out, float(np.max(gap)) > GAP_LIMIT


def derived_series(x, f, h, rate, smooth):
    """The speed and gap derived from a follower's position as the data derive theirs, then smoothed."""
    v = np.gradient(x, 1.0 / rate)
    gap = f["x_leader"].astype(float) - x - h["L_leader"]
    return centred_average(v, smooth), centred_average(gap, smooth)


def episode_cycles(e, episode, rec):
    out = []
    rate = episode["rate"]
    for c, (i, k, depth) in enumerate(cycles_of(rec["v_leader"], rate)):
        area, closing = path_area(rec["v"], rec["s"], i, k)
        out.append({"episode": e, "run": episode["run"], "follower": episode["header"]["follower_id"],
                    "cycle": c, "start": i, "end": k, "duration": (k - i) / rate, "depth": depth, "area": area,
                    "closing": closing, "terms": cycle_terms(rec["v_leader"], i, k, rate)})
    return out


def leader_changes(episode):
    f, dt = episode["frames"], 1.0 / episode["rate"]
    moved = np.diff(f["x_leader"].astype(np.float32))
    expected = np.float32(0.5) * (f["v_leader"][1:] + f["v_leader"][:-1]) * np.float32(dt)
    return int(np.count_nonzero(np.abs(moved - expected) > 1.0))


def replays_of_part(jobs, frames, flags, episodes):
    """Every cycle of the recorded followers, and every replay's areas over them."""
    series = {e: recorded_series(ep) for e, ep in episodes.items()}
    cycles = {e: episode_cycles(e, ep, series[e]) for e, ep in episodes.items()}
    donors = all_donors(episodes, series)
    replays = []
    for j in range(len(jobs["job"])):
        e = int(jobs["episode"][j])
        if not cycles[e] or flags["collided"][j]:
            replays.append((j, None, bool(flags["collided"][j])))
            continue
        spans = [(c["start"], c["end"], 0) for c in cycles[e]]
        areas, exceeded = replay_cycle_areas(j, jobs, frames, episodes[e], spans, donors[e])
        replays.append((j, areas, exceeded or bool(flags["gap_exceeded"][j])))
    return cycles, replays


def bias_by_run(cycles, replays, jobs, keep_exceeded):
    """The estimate of the bias per second of cycle, per run: the median over replays and cycles of the area with the
    other followers' residuals less the derived area, and the control, the same with the replay's own residuals."""
    noisy, control = {}, {}
    for j, areas, exceeded in replays:
        if areas is None or (exceeded and not keep_exceeded):
            continue
        e = int(jobs["episode"][j])
        for c, (_, derived, noise, own) in zip(cycles[e], areas):
            if np.isfinite(noise):
                noisy.setdefault(c["run"], []).append((noise - derived) / c["duration"])
            if np.isfinite(own):
                control.setdefault(c["run"], []).append((own - derived) / c["duration"])
    return ({r: median_or_nan(x) for r, x in noisy.items()}, {r: median_or_nan(x) for r, x in control.items()})


# ---------------------------------------------------------------------------------------------------------------------
# The parts on recorded episodes: the fits over cycles and the report
# ---------------------------------------------------------------------------------------------------------------------

def fit_terms(terms, areas):
    """The coefficients of area = c_lag lag + c_band band + c0, and of area = a depth^2 / period + b depth^2."""
    t = np.asarray(terms, dtype=float)
    a = np.asarray(areas, dtype=float)
    if t.shape[0] < 4:
        return (math.nan,) * 5
    new = np.linalg.lstsq(np.column_stack([t[:, 0], t[:, 1], np.ones(len(a))]), a, rcond=None)[0]
    old = np.linalg.lstsq(t[:, 2:4], a, rcond=None)[0]
    return (*new, *old)


def term_correlations(terms):
    """The correlation of the lag term with the band term, and that of the two terms of the depth's fit."""
    t = np.asarray(terms, dtype=float)
    if t.shape[0] < 3:
        return math.nan, math.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.corrcoef(t[:, 0], t[:, 1])[0, 1]), float(np.corrcoef(t[:, 2], t[:, 3])[0, 1])


def part_fits(cycles, replays, jobs, bias, depth, keep_exceeded):
    """The fits per run of the recorded followers, with and without the correction, and of each arm and vector. A run
    without an estimate of the bias has no corrected fit."""
    rows = []
    by_run = {}
    for cs in cycles.values():
        for c in cs:
            if c["depth"] >= depth:
                by_run.setdefault(c["run"], []).append(c)
    for run, cs in sorted(by_run.items()):
        terms = [c["terms"] for c in cs]
        rows.append((depth, keep_exceeded, run, "recorded", "", "", len(cs),
                     *fit_terms(terms, [c["area"] for c in cs]), *term_correlations(terms)))
        estimate = bias.get(run, math.nan)
        if np.isfinite(estimate):
            corrected = [c["area"] - estimate * c["duration"] for c in cs]
            rows.append((depth, keep_exceeded, run, "recorded, less the estimate of the bias", "", "", len(cs),
                         *fit_terms(terms, corrected), *term_correlations(terms)))
    rows.extend(replay_fits(cycles, replays, jobs, depth, keep_exceeded))
    return rows


def replay_fits(cycles, replays, jobs, depth, keep_exceeded):
    groups = {}
    for j, areas, exceeded in replays:
        if areas is None or (exceeded and not keep_exceeded):
            continue
        e = int(jobs["episode"][j])
        key = (cycles[e][0]["run"] if cycles[e] else None, jobs["arm"][j], jobs["block"][j], int(jobs["slot"][j]))
        for c, a in zip(cycles[e], areas):
            if c["depth"] >= depth:
                groups.setdefault(key, ([], []))[0].append(c["terms"])
                groups[key][1].append(a[0])
    return [(depth, keep_exceeded, run, arm, block, slot, len(t), *fit_terms(t, a), *term_correlations(t))
            for (run, arm, block, slot), (t, a) in sorted(groups.items(), key=str)]


FITS3_COLUMNS = ("depth", "gap_exceeded_kept", "run", "series", "block", "slot", "cycles", "lag_term", "band_term",
                 "constant", "depth2_over_period", "depth2", "correlation_lag_band", "correlation_depth_terms")


def control_reading(report, fits, depth):
    """The controls of the fits, read from their per-run values at the main depth, and the median over the vectors
    of each arm per run."""
    rows = [r[:1] + r[2:] for r in fits if r[0] == depth and not r[1]]
    for arm, column, scale, theory, rival, name in (("coasting_band", 7, 0.25, 1.0, 0.0, "band term over 0.25 s"),
                                                     ("ovm", 7, 0.25, 0.0, 1.0, "band term over 0.25 s"),
                                                     ("ovm", 6, lib.OVM_TAU * lib.OVM_T, 1.0, None,
                                                      "lag term over tau T")):
        values = [r[column] / scale for r in rows if r[2] == arm and r[4] == 0 and np.isfinite(r[column])]
        iv = (min(values), max(values)) if values else None
        report.interval(f"{arm}, {name}, smallest to largest over {len(values)} runs "
                        f"({' '.join(fmt(x) for x in values)})", iv, theory, rival)
    for label, column in (("band term", 7), ("constant", 8)):
        values = [r[column] for r in rows if r[2] == "recorded"]
        report.add(f"recorded followers, {label}, per run: {' '.join(fmt(x) for x in values)}; median "
                   f"{fmt(median_or_nan(values))}")
    for arm in sorted({r[2] for r in rows if r[3]}):
        for run in sorted({r[1] for r in rows if r[2] == arm}):
            mine = [r for r in rows if r[2] == arm and r[1] == run]
            medians = [fmt(median_or_nan([r[i] for r in mine])) for i in (6, 7, 8)]
            report.add(f"{arm}, run {run}, median over {len(mine)} vectors: lag term {medians[0]}, band term "
                       f"{medians[1]}, constant {medians[2]}")


def replay_table(cycles, replays, jobs, bias):
    """The table of replays and cycles as columns of arrays, one entry per replay and cycle."""
    parts = []
    for j, areas, exceeded in replays:
        e = int(jobs["episode"][j])
        cs = cycles[e]
        if not cs:
            continue
        a = np.full((len(cs), 4), math.nan) if areas is None else np.array(areas, dtype=float)
        recorded = np.array([c["area"] for c in cs])
        est = np.array([bias.get(c["run"], math.nan) * c["duration"] for c in cs])
        diff = recorded - a[:, 0]
        parts.append((np.full(len(cs), e), np.arange(len(cs)), np.full(len(cs), jobs["arm"][j]),
                      np.full(len(cs), jobs["block"][j]), np.full(len(cs), jobs["slot"][j]),
                      np.full(len(cs), int(exceeded)), a[:, 0], a[:, 1], a[:, 2], a[:, 3], diff, diff - est))
    return [np.concatenate(column) for column in zip(*parts)] if parts else [np.zeros(0)] * 12


REPLAY_COLUMNS = ("episode", "cycle", "arm", "block", "slot", "gap_exceeded", "area", "derived_area", "noisy_area",
                  "own_noise_area", "recorded_less_replayed", "recorded_less_replayed_less_bias")


def vehicle_rows(cycles):
    groups = {}
    for cs in cycles.values():
        for c in cs:
            if c["depth"] >= CYCLE_DEPTH:
                groups.setdefault((c["run"], c["follower"]), []).append(c["area"])
    return [(run, car, len(a), median_or_nan(a)) for (run, car), a in sorted(groups.items())]


def expected_shares(episodes):
    """The expected share of cycles of each period that the cut into episodes keeps: the span left once the smoothing
    and the window of a maximum are taken from both ends, less the period, over the episode's length."""
    lengths = [ep["header"]["n_frames"] for ep in episodes.values()]
    rate = next(iter(episodes.values()))["rate"] if episodes else lib.FRAMES_PER_SECOND
    frames = median_or_nan(lengths)
    unused = 2.0 * ((frames_of(SMOOTH_SECONDS, rate) // 2) / rate + MAX_WINDOW_SECONDS)
    usable = (frames - 1) / rate - unused
    return [(p, max(0.0, (usable - p) / (frames / rate))) for p in (10.0, 15.0, 20.0, 25.0, 30.0, 35.0)]


def replay_part(folder, args, name, number):
    if args.episodes is None:
        raise InputError(f"the {name} analysis needs --episodes")
    jobs, frames, flags, episodes = read_replays(folder, name, args.episodes)
    with np.errstate(divide="ignore", invalid="ignore"):
        cycles, replays = replays_of_part(jobs, frames, flags, episodes)
        bias, control = bias_by_run(cycles, replays, jobs, False)
        fits = [r for depth in CYCLE_DEPTHS for keep in (False, True)
                for r in part_fits(cycles, replays, jobs, bias, depth, keep)
                if not keep or not r[3].startswith("recorded")]
    report = Report(f"The test of equilibria and hysteresis, {'third' if number == 3 else 'sixth'} part")
    report_replays(report, cycles, replays, jobs, episodes, bias, control)
    control_reading(report, fits, CYCLE_DEPTH)
    cycle_rows = [(c["episode"], c["run"], c["follower"], c["cycle"], c["start"], c["end"], c["duration"], c["depth"],
                   c["area"], c["closing"], *c["terms"]) for cs in cycles.values() for c in cs]
    tables = {f"rate_part{number}_cycles.csv": csv_text(("episode", "run", "follower", "cycle", "start_frame",
                                                          "end_frame", "duration", "depth", "recorded_area",
                                                          "closing_contribution", "lag_term", "band_term",
                                                          "depth2_over_period", "depth2"), cycle_rows),
              f"rate_part{number}_replays.csv": csv_columns(REPLAY_COLUMNS, replay_table(cycles, replays, jobs, bias)),
              f"rate_part{number}_fits.csv": csv_text(FITS3_COLUMNS, fits),
              f"rate_part{number}_vehicles.csv": csv_text(("run", "follower", "cycles", "median_area"),
                                                          vehicle_rows(cycles))}
    if number == 3:
        noise_rows = leader_noise_part(report, cycles, replays, jobs, episodes, args)
        tables["rate_part3_leader_noise.csv"] = csv_text(LEADER_NOISE_COLUMNS, noise_rows)
    return report.text(), tables


def noisy_table(folder, source, episodes):
    """The table that rate_test_noisy_leaders.py wrote into the folder of copies, checked: one row per episode of the
    third part, from the source named, each file of the checksum the row gives. Returns the episodes written
    unchanged, for want of a donor, and the median root mean square of the noise added, by run."""
    path = pathlib.Path(folder) / "noisy_leaders.csv"
    rows = lib.read_columns(path, ints=("episode", "run", "leader", "donors"), texts=("source", "noise_rms", "sha256"))
    expect_complete(sorted(int(e) for e in rows["episode"]) == sorted(episodes), f"{path} lists other episodes than "
                    "the third part's")
    unchanged = set()
    for e, kind, rms, digest in zip(rows["episode"], rows["source"], rows["noise_rms"], rows["sha256"]):
        expect_complete(str(kind) == source, f"{path} holds noise from the source {kind}, where {source} is needed")
        data = lib.episode_path(folder, int(e)).read_bytes()
        expect_complete(hashlib.sha256(data).hexdigest() == str(digest), f"the copy of episode {e} in {folder} has "
                        f"another checksum than {path} gives")
        if str(rms) == "none":
            unchanged.add(int(e))
    sizes = {}
    for run, rms in zip(rows["run"], rows["noise_rms"]):
        if str(rms) != "none":
            sizes.setdefault(str(run), []).append(float(rms))
    return unchanged, {run: median_or_nan(values) for run, values in sizes.items()}


def leader_noise_cycles(cycles, replays, jobs, episodes, other):
    """Every cycle of depth at least the smallest of CYCLE_DEPTHS of every replay compared, as (arm, run, depth, over
    the limit, the area behind the noisy leader less the area behind the recorded leader per second of cycle, the
    recorded area less the area behind the recorded leader per second of cycle), and the counts of replays left out
    by arm and run. Both areas are of the replay's smoothed speed and gap, over the cycles of the recorded leader.
    other is (jobs, frames, flags, episodes, unchanged) of the replays behind the noisy leaders, whose jobs and
    headers must be the third part's."""
    n_jobs, n_frames, n_flags, n_episodes, unchanged = other
    for column in ("job", "episode", "run", "follower", "leader", "arm", "block", "slot", "first_record", "frames"):
        expect_complete(np.array_equal(jobs[column], n_jobs[column]),
                        f"the replays behind the copies differ from the third part's in the column {column}")
    for e, ep in episodes.items():
        expect_complete(n_episodes[e]["header"] == ep["header"], f"the copy of episode {e} has another header")
    found, counts = [], {}
    for j, areas, exceeded in replays:
        key = (str(jobs["arm"][j]), str(jobs["run"][j]))
        count = counts.setdefault(key, {"collided": 0, "unchanged": 0})
        e = int(jobs["episode"][j])
        if e in unchanged:
            count["unchanged"] += 1
            continue
        if areas is None or n_flags["collided"][j]:
            # A replay that collided behind either leader is left out and counted; a replay of an episode without a
            # cycle has nothing to compare.
            count["collided"] += int(bool(n_flags["collided"][j]) or (areas is None and bool(exceeded)))
            continue
        start, n = int(n_jobs["first_record"][j]), int(n_jobs["frames"][j])
        piece = n_frames[start:start + n]
        gap = np.asarray(piece["gap"], dtype=float)
        over = bool(exceeded or n_flags["gap_exceeded"][j] or float(np.max(gap)) > GAP_LIMIT)
        smooth = frames_of(SMOOTH_SECONDS, episodes[e]["rate"])
        v_s, gap_s = centred_average(np.asarray(piece["speed"], dtype=float), smooth), centred_average(gap, smooth)
        for c, area in zip(cycles[e], areas):
            if c["depth"] < min(CYCLE_DEPTHS):
                continue
            behind_noisy = path_area(v_s, gap_s, c["start"], c["end"])[0]
            found.append((key[0], key[1], c["depth"], over, (behind_noisy - area[0]) / c["duration"],
                          (c["area"] - area[0]) / c["duration"]))
    return found, counts


LEADER_NOISE_COLUMNS = ("source", "depth", "kept_over_limit", "arm", "run", "cycles", "collided", "unchanged",
                        "median_difference_per_second", "median_recorded_less_replayed_per_second")
NOISE_SOURCES = (("noisy", "donors", "resampled residuals of the recorded positions of the other followers of the run"),
                 ("control", "replayed", "resampled residuals of the replayed positions of the other followers of the "
                  "run, which hold a model's motion and no error of measurement, the control"))


def leader_noise_rows(found, counts, source):
    """The rows of the table for one source, at each depth of CYCLE_DEPTHS, with and without the replays whose gap
    exceeded the limit."""
    rows = []
    for depth in CYCLE_DEPTHS:
        for keep in (False, True):
            for key in sorted(counts):
                chosen = [f for f in found if (f[0], f[1]) == key and f[2] >= depth and (keep or not f[3])]
                rows.append((source, depth, int(keep), *key, len(chosen), counts[key]["collided"],
                             counts[key]["unchanged"], median_or_nan([f[4] for f in chosen]),
                             median_or_nan([f[5] for f in chosen])))
    return rows


def leader_noise_part(report, cycles, replays, jobs, episodes, args):
    """The comparison of the replays behind the noisy leaders, and behind the leaders with the control's noise added,
    with the replays behind the recorded leaders; no rows unless all four folders are given."""
    given = (args.noisy_replays, args.noisy_episodes, args.control_replays, args.control_episodes)
    if any(g is None for g in given):
        report.add("The replays behind the leader with resampled noise added were not given, and no number is printed "
                   "for them.")
        return []
    rows = []
    report.add("The replays behind the leader with resampled noise added. Each copy of an episode carries noise on its "
               "leader's position, and the leader's speed carries the noise's difference over the episode's frames. "
               "The noise is drawn from the residuals of the other followers of the run, about a local fit, in two "
               "ways: of their recorded positions, which hold their error of measurement and the real motion that "
               "the fit leaves, and, as the control, of their replayed positions behind their recorded leaders, "
               "which hold the replayed model's motion and no error of measurement. The control's number is the part "
               "of the first that real motion gives only as far as the model's motion left by the fit is of the size "
               "of the drivers'; the median size of each noise, by run, is printed so that the two can be compared. "
               "The number is the area of a "
               "replay behind the noisy leader less its area behind the recorded leader, per second of cycle, over "
               "the cycles of the recorded leader. The "
               "recorded leader already carries its own error, so the first number is what a second error of the "
               "same kind "
               "adds. A positive number raises the replayed area, and so lowers the recorded area less the replayed "
               "area, which is printed beside it in the same unit. The number is a reading and is subtracted from "
               "nothing.")
    for name, source, words in NOISE_SOURCES:
        folder = args.noisy_episodes if name == "noisy" else args.control_episodes
        n_jobs, n_frames, n_flags, n_episodes = read_replays(args.noisy_replays if name == "noisy" else
                                                             args.control_replays, "part3", folder)
        unchanged, sizes = noisy_table(folder, source, episodes)
        found, counts = leader_noise_cycles(cycles, replays, jobs, episodes,
                                            (n_jobs, n_frames, n_flags, n_episodes, unchanged))
        mine = leader_noise_rows(found, counts, name)
        rows += mine
        report.add(f"Behind the leader with {words}: {len(unchanged)} episodes without a donor, whose replays are "
                   f"left out and counted in the table's column unchanged; frames at "
                   f"which a copied leader's movement departs from its speeds by more than 1 m: "
                   f"{sum(leader_changes(ep) for ep in n_episodes.values())}; the median root mean square of the "
                   "noise added, by run: " + "; ".join(f"{run} {fmt(size)} m" for run, size in sorted(sizes.items()))
                   + f". Over the cycles of depth at least "
                   f"{CYCLE_DEPTH:g} m/s, without the replays whose gap exceeded {GAP_LIMIT:g} m, for each arm: the "
                   "cycles, the replays that collided, the median over replays and cycles of the number and of the "
                   "recorded area less the replayed area, both per second of cycle, and the smallest and largest of "
                   "the medians of the runs. The table gives every depth and both versions.")
        for arm in sorted({key[0] for key in counts}):
            chosen = [f for f in found if f[0] == arm and f[2] >= CYCLE_DEPTH and not f[3]]
            medians = [r[8] for r in mine if r[3] == arm and r[1] == CYCLE_DEPTH and not r[2] and np.isfinite(r[8])]
            collided = sum(c["collided"] for key, c in counts.items() if key[0] == arm)
            report.add(f"  {arm}: {len(chosen)} cycles, {collided} replays that collided; the number "
                       f"{fmt(median_or_nan([f[4] for f in chosen]))}, the recorded area less the replayed area "
                       f"{fmt(median_or_nan([f[5] for f in chosen]))}; the medians of the runs from "
                       f"{fmt(min(medians)) if medians else 'none'} to {fmt(max(medians)) if medians else 'none'}.")
    return rows


def report_replays(report, cycles, replays, jobs, episodes, bias, control):
    count = {d: sum(1 for cs in cycles.values() for c in cs if c["depth"] >= d) for d in CYCLE_DEPTHS}
    runs = sorted({c["run"] for cs in cycles.values() for c in cs})
    report.add(f"{len(episodes)} episodes in {len({ep['run'] for ep in episodes.values()})} runs and "
               f"{len(jobs['job'])} replays; cycles at depths of 0.5, 1 and 2 m/s: {count[0.5]}, {count[1.0]} and "
               f"{count[2.0]}.",
               f"Replays left out: {sum(1 for r in replays if r[2] is True and r[1] is None)} that collided, "
               f"{sum(1 for r in replays if r[1] is not None and r[2])} whose gap exceeded {GAP_LIMIT:g} m (also kept "
               "in the second version of every fit).",
               f"Frames at which the leader's movement departs from its speeds by more than 1 m: "
               f"{sum(leader_changes(ep) for ep in episodes.values())}.",
               "The expected share of cycles of each period that the cut into episodes keeps: "
               + "; ".join(f"{p:g} s {s:.3f}" for p, s in expected_shares(episodes)) + ".",
               "The estimate of the bias per second of cycle adds resampled residuals of the other followers of the "
               "run to each replay's position; its control adds the replay's own residuals, which hold real motion "
               "only.")
    for run in runs:
        report.add(f"Run {run}: the estimate of the bias per second of cycle {fmt(bias.get(run))}; the control "
                   f"{fmt(control.get(run))}.")
    missing = [run for run in runs if not np.isfinite(bias.get(run, math.nan))]
    report.add(f"Runs without an estimate of the bias, whose recorded fit has no corrected version: "
               f"{', '.join(missing) if missing else 'none'}.")


def part3(folder, args):
    return replay_part(folder, args, "part3", 3)


def part6(folder, args):
    return replay_part(folder, args, "part6", 6)


# ---------------------------------------------------------------------------------------------------------------------
# The fourth part
# ---------------------------------------------------------------------------------------------------------------------

def edie(series, t_windows, ring=RING_LENGTH, x_window=EDIE_METRES, t_window=EDIE_SECONDS):
    """Edie's flow and density in each window of t_window by x_window, for cars given as (times, positions).

    Positions are unwrapped distances along the ring; each sample-to-sample piece moves at constant speed. Returns a
    dictionary from (t_start, x_start) to (flow, density)."""
    n_x = int(round(ring / x_window))
    distance = np.zeros((len(t_windows), n_x))
    time = np.zeros((len(t_windows), n_x))
    for times, positions in series:
        for w, t0 in enumerate(t_windows):
            t1 = t0 + t_window
            first = max(int(np.searchsorted(times, t0, side="right")) - 1, 0)
            last = min(int(np.searchsorted(times, t1, side="left")), len(times) - 1)
            for a in range(first, last):
                ta, tb = max(times[a], t0), min(times[a + 1], t1)
                if tb <= ta:
                    continue
                rate = (positions[a + 1] - positions[a]) / (times[a + 1] - times[a])
                xa = positions[a] + rate * (ta - times[a])
                xb = positions[a] + rate * (tb - times[a])
                add_piece(distance[w], time[w], xa, xb, tb - ta, ring, x_window)
    area = x_window * t_window
    return {(t0, x * x_window): (distance[w, x] / area, time[w, x] / area)
            for w, t0 in enumerate(t_windows) for x in range(n_x)}


def add_piece(distance, time, xa, xb, duration, ring, x_window):
    """Adds a piece moving from xa to xb in duration, split at the boundaries of the space windows."""
    lo, hi = min(xa, xb), max(xa, xb)
    if hi == lo:
        cell = int((lo % ring) // x_window) % distance.size
        time[cell] += duration
        return
    cuts = [lo] + [b * x_window for b in range(int(math.floor(lo / x_window)) + 1,
                                              int(math.ceil(hi / x_window)))] + [hi]
    for p, q in zip(cuts, cuts[1:]):
        if q <= p:
            continue
        cell = int(((0.5 * (p + q)) % ring) // x_window) % distance.size
        distance[cell] += q - p
        time[cell] += duration * (q - p) / (hi - lo)


def read_ids(path):
    if path is None:
        raise InputError("the fourth part needs --ids, the list of its episodes' identifiers")
    path = pathlib.Path(path)
    if not path.is_file():
        raise InputError(f"{path} is missing")
    out = []
    for line in path.read_text().splitlines():
        cell = line.split(",")[0].strip()
        if cell and not cell.startswith("#"):
            if not cell.lstrip("-").isdigit():
                raise InputError(f"{path}: the identifier {cell!r} is not a number")
            out.append(int(cell))
    return out


def car_positions(episodes):
    """Each car's positions by frame, per run, from the headers: a follower's own frames, and for a car that no
    episode follows, the leader's fields of its followers' episodes."""
    runs = {}
    for ep in episodes.values():
        h, f = ep["header"], ep["frames"]
        cars = runs.setdefault(h["lane"], {"own": {}, "led": {}, "rate": ep["rate"]})
        cars["own"].setdefault(h["follower_id"], {}).update(zip(f["frame_id"].tolist(), f["x_follower"].tolist()))
        cars["led"].setdefault(h["leader_id"], {}).update(zip(f["frame_id"].tolist(), f["x_leader"].tolist()))
    out = {}
    for run, cars in runs.items():
        positions = dict(cars["own"])
        for car, frames in cars["led"].items():
            positions.setdefault(car, frames)
        out[run] = (positions, cars["rate"])
    return out


def common_span(positions):
    """The longest stretch of consecutive frames that every car of a run covers, and each car's holes."""
    common = set.intersection(*(set(p) for p in positions.values()))
    holes = {car: int(max(p) - min(p) + 1 - len(p)) for car, p in positions.items()}
    best, start, prev = (0, -1), None, None
    for frame in sorted(common):
        start = frame if prev is None or frame != prev + 1 else start
        prev = frame
        if frame - start > best[1] - best[0]:
            best = (start, frame)
    return best, holes


def part4_recorded(episodes):
    car_rows, edie_rows, span_lines = [], [], []
    for run, (positions, rate) in sorted(car_positions(episodes).items()):
        (first, last), holes = common_span(positions)
        span_lines.append(f"run {run}: frames {first} to {last}; holes " + ", ".join(
            f"car {c} {n}" for c, n in sorted(holes.items()) if n) + ("" if any(holes.values()) else "none"))
        t0 = max(first / rate, last / rate - LAST_SECONDS)
        series = []
        for car, p in sorted(positions.items()):
            frames = np.arange(first, last + 1)
            t = frames / rate
            x = np.array([p[f] for f in frames], dtype=float)
            keep = t >= t0 - 1e-9
            series.append((t[keep], x[keep]))
            v = np.gradient(x[keep], 1.0 / rate) if keep.sum() > 1 else np.zeros(1)
            car_rows.append((run, car, float(np.mean(v)), float(np.std(v))))
        windows = [t0 + i * EDIE_SECONDS for i in range(int((last / rate - t0) // EDIE_SECONDS + 1e-9))]
        for (ts, xs), (q, k) in sorted(edie(series, windows).items()):
            edie_rows.append((run, ts, xs, q, k, q / k if k > 0 else None))
    return car_rows, edie_rows, span_lines


def part4(folder, args):
    if args.episodes is None:
        raise InputError("the fourth part needs --episodes")
    episodes = {e: read_test_episode(args.episodes, e) for e in read_ids(args.ids)}
    cars = lib.read_columns(folder / "part4_cars.csv", ints=("run", "slot", "car", "collided"),
                            floats=("length", "mean_speed", "speed_std"), texts=("arm", "block"))
    # The column speed is not read: the program leaves it empty for a cell that no car entered, and the summary uses
    # only flow and density.
    edie_cells = lib.read_columns(folder / "part4_edie.csv", ints=("run", "slot"),
                                  floats=("t_start", "x_start", "flow", "density"), texts=("arm", "block"))
    rec_cars, rec_edie, spans = part4_recorded(episodes)
    summary = part4_summary(cars, edie_cells, rec_cars, rec_edie)
    report = Report("The test of equilibria and hysteresis, fourth part")
    report.add(f"{len(rec_cars)} recorded cars and {len(cars['car'])} simulated cars. This part has no pattern from "
               "the theory; the eight runs are the units.", "The span every car of a run covers, and the holes:",
               *spans, "The rings that collided, whose spread of speed, flow and density the summary leaves empty:",
               *part4_collided_lines(summary))
    tables = {"rate_part4_recorded_cars.csv": csv_text(("run", "car", "mean_speed", "speed_std"), rec_cars),
              "rate_part4_recorded_edie.csv": csv_text(("run", "t_start", "x_start", "flow", "density", "speed"),
                                                       rec_edie),
              "rate_part4_summary.csv": csv_text(("run", "arm", "block", "slot", "median_speed_std", "mean_flow",
                                                  "mean_density", "collided"), summary)}
    return report.text(), tables


def part4_summary(cars, edie_cells, rec_cars, rec_edie):
    summary = []
    for run in sorted({r[0] for r in rec_cars}):
        stds = [r[3] for r in rec_cars if r[0] == run]
        qs = [r[3] for r in rec_edie if r[0] == run]
        ks = [r[4] for r in rec_edie if r[0] == run]
        summary.append((run, "recorded", "", "", median_or_nan(stds), float(np.mean(qs)) if qs else None,
                        float(np.mean(ks)) if ks else None, False))
    keys = sorted(set(zip(cars["run"].tolist(), cars["arm"].tolist(), cars["block"].tolist(), cars["slot"].tolist())))
    for run, arm, block, slot in keys:
        mine = (cars["run"] == run) & (cars["arm"] == arm) & (cars["block"] == block) & (cars["slot"] == slot)
        cells = (edie_cells["run"] == run) & (edie_cells["arm"] == arm) & (edie_cells["block"] == block) & (
            edie_cells["slot"] == slot)
        collided = bool(np.any(cars["collided"][mine]))
        # A ring that collided stopped before the end of the 300 s, but the program writes all its cells, those after
        # the stop with no flow and no density, and a ring that collided before 300 s gets a spread of speed of 0. Its
        # statistics would describe windows it did not run, so they are left empty, and the report counts such rings.
        if collided:
            summary.append((run, arm, block, slot, None, None, None, True))
            continue
        summary.append((run, arm, block, slot, median_or_nan(cars["speed_std"][mine]),
                        float(np.mean(edie_cells["flow"][cells])) if cells.any() else None,
                        float(np.mean(edie_cells["density"][cells])) if cells.any() else None, False))
    return summary


def part4_collided_lines(summary):
    """The number of simulated rings and of those that collided, by arm."""
    counts = {}
    for _, arm, _, _, _, _, _, collided in summary:
        if arm == "recorded":
            continue
        total, hit = counts.get(arm, (0, 0))
        counts[arm] = (total + 1, hit + int(collided))
    return [f"  {arm}: {hit} of {total} rings collided" for arm, (total, hit) in sorted(counts.items())]


# ---------------------------------------------------------------------------------------------------------------------
# The fifth part
# ---------------------------------------------------------------------------------------------------------------------

def part5(folder, args):
    if args.episodes is None:
        raise InputError("the fifth part needs --episodes")
    t = lib.read_columns(folder / "part5_replays.csv", ints=("slot", "start_episode", "collided"),
                         floats=("start_gap", "start_speed", "leader_mean_speed", "final_gap"),
                         texts=("group", "arm", "block", "leader_episode"))
    known(t["arm"], ARMS, "part5_replays.csv", "arm")
    episodes = {e: read_test_episode(args.episodes, e) for e in np.unique(t["start_episode"]).tolist()}
    rows = []
    for key in sorted(set(zip(t["arm"].tolist(), t["block"].tolist(), t["slot"].tolist(), t["group"].tolist()))):
        mask = (t["arm"] == key[0]) & (t["block"] == key[1]) & (t["slot"] == key[2]) & (t["group"] == key[3])
        rows.append(key + group_ranges(t, mask, episodes, key[0]))
    report = Report("The test of equilibria and hysteresis, fifth part")
    report.add(f"{len(rows)} arms, vectors and groups. Replays that collided, left out: "
               f"{int(t['collided'].sum())}. Pairs of a start and a leader missing from the table: "
               f"{sum(r[-1] for r in rows)}.")
    for arm, theory, rival in (("matching_band", 1.0, 0.0), ("coasting_band", None, None)):
        group_interval(report, [r[9] for r in rows if r[0] == arm and r[2] == 0], arm, theory, rival)
    columns = ("arm", "block", "slot", "group", "starts", "leaders", "range_over_starts", "range_over_leaders",
               "settled_range", "clipped_ratio", "settled_ratio", "closed_form", "ovm_distance", "collided",
               "recorded_final_gap_range", "missing_pairs")
    return report.text(), {"rate_part5_groups.csv": csv_text(columns, rows)}


def group_interval(report, ratios, arm, theory, rival):
    """The median over the groups of the first row with its interval, over the groups that enter and with the groups
    left out, those whose clipped range is zero, placed below and above."""
    entering = sorted(x for x in ratios if np.isfinite(x))
    left = len(ratios) - len(entering)
    for label, values in (("over the groups that enter", entering),
                          ("with the groups left out placed below", [-math.inf] * left + entering),
                          ("with the groups left out placed above", entering + [math.inf] * left)):
        ranks = lib.median_interval_ranks(len(values))
        iv = None if ranks is None else (values[ranks[0] - 1], values[ranks[1] - 1], ranks[2])
        report.interval(f"{arm}: range over the starts behind the real leader over the range of the settled gaps "
                        f"clipped to the part no edge sweeps, median {label} ({len(entering)} enter, {left} left "
                        f"out)", iv, theory, rival)


def group_ranges(t, mask, episodes, arm):
    """The two ranges of one arm, vector and group, each the mean over the leaders or the starts, the ratios of the
    matching band's rule and its closed form, and the control of the optimal velocity model. A replay that collided
    is left out and counted, and so is a pair of a start and a leader that the table lacks."""
    starts = sorted(set(t["start_episode"][mask].tolist()))
    leaders = sorted(set(x for x in t["leader_episode"][mask].tolist() if x != "steady"))
    kept = mask & (t["collided"] == 0)
    gap = {(s, l): g for s, l, g in zip(t["start_episode"][kept].tolist(), t["leader_episode"][kept].tolist(),
                                        t["final_gap"][kept].tolist())}
    missing = len(starts) * (len(leaders) + 1) - int(mask.sum())
    over_starts = [np.ptp(x) for x in ([gap[(s, l)] for s in starts if (s, l) in gap] for l in leaders) if x]
    over_leaders = [np.ptp(x) for x in ([gap[(s, l)] for l in leaders if (s, l) in gap] for s in starts) if x]
    settled = np.array([gap.get((s, "steady"), math.nan) for s in starts])
    ratios, closed = clipped_ratios(leaders, over_starts, settled, episodes)
    settled_range = float(np.ptp(settled)) if settled.size and np.isfinite(settled).all() else math.nan
    ovm = [g - (lib.OVM_S0 + lib.OVM_T * m) for g, m, l in zip(t["final_gap"][kept], t["leader_mean_speed"][kept],
                                                                t["leader_episode"][kept]) if l != "steady"]
    recorded = [final_recorded(episodes[s]) for s in starts]
    mean_starts = float(np.mean(over_starts)) if over_starts else math.nan
    return (len(starts), len(leaders), mean_starts, float(np.mean(over_leaders)) if over_leaders else math.nan,
            settled_range, float(np.mean(ratios)) if ratios and np.all(np.isfinite(ratios)) else math.nan,
            mean_starts / settled_range if settled_range else math.nan, float(np.mean(closed)) if closed else math.nan,
            float(np.max(np.abs(ovm))) if arm == "ovm" and ovm else None, int((mask & (t["collided"] != 0)).sum()),
            float(np.ptp(recorded)) if recorded else None, missing)


def clipped_ratios(leaders, over_starts, settled, episodes):
    """For each leader, the range over the starts behind it over the range of the settled gaps clipped to the part of
    the band that no edge sweeps, from the leader's smallest and largest speed; and the closed form."""
    ratios, closed = [], []
    for l, r in zip(leaders, over_starts):
        v = episodes[int(l)]["frames"]["v_leader"].astype(float)
        lo, hi = lib.BAND_S0 + lib.BAND_T1 * v.max(), lib.BAND_S0 + lib.BAND_T2 * v.min()
        clipped = np.ptp(np.clip(settled, lo, hi)) if hi > lo and np.isfinite(settled).all() else 0.0
        ratios.append(r / clipped if clipped > 0.0 else math.nan)
        closed.append(max(0.0, (lib.BAND_T2 * v.min() - lib.BAND_T1 * v.max()) /
                          ((lib.BAND_T2 - lib.BAND_T1) * v.mean())))
    return ratios, closed


def final_recorded(episode):
    f, n = episode["frames"], frames_of(FINAL_SECONDS, episode["rate"])
    return float(np.median(f["s_obs"][-n:].astype(float)))


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

PARTS = {1: part1, 2: part2, 3: part3, 4: part4, 5: part5, 6: part6}


def run(part, input_folder, output_folder, args):
    outputs = [output_folder / name for name in OUTPUTS[part]]
    if output_folder.exists() and not output_folder.is_dir():
        raise InputError(f"{output_folder} exists and is not a folder")
    lib.refuse_existing(outputs)
    report, tables = PARTS[part](input_folder, args)
    output_folder.mkdir(parents=True, exist_ok=True)
    (output_folder / OUTPUTS[part][0]).write_text(report, newline="\n")
    for name, text in tables.items():
        (output_folder / name).write_text(text, newline="\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read the outputs of the test of equilibria and hysteresis.")
    parser.add_argument("part", type=int, choices=sorted(PARTS))
    parser.add_argument("input_folder", type=pathlib.Path)
    parser.add_argument("output_folder", type=pathlib.Path)
    parser.add_argument("--vectors", type=pathlib.Path)
    parser.add_argument("--part1", type=pathlib.Path)
    parser.add_argument("--episodes", type=pathlib.Path)
    parser.add_argument("--ids", type=pathlib.Path)
    parser.add_argument("--noisy-replays", type=pathlib.Path)
    parser.add_argument("--noisy-episodes", type=pathlib.Path)
    parser.add_argument("--control-replays", type=pathlib.Path)
    parser.add_argument("--control-episodes", type=pathlib.Path)
    parser.add_argument("--synthetic", type=pathlib.Path)
    parser.add_argument("--synthetic-exact", type=pathlib.Path)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        set_synthetic(args)
        report = run(args.part, args.input_folder, args.output_folder, args)
    except CompletenessError as exc:
        print(f"the outputs are not complete or not consistent: {exc}", file=sys.stderr)
        return 3
    except (InputError, OSError) as exc:
        print(f"malformed input or refused output: {exc}", file=sys.stderr)
        return 2
    print(report, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
