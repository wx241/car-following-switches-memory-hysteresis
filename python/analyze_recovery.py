"""Computes the numbers of the recovery experiment and reports them beside the theory's values.

Run it from any folder with
    python -I analyze_recovery.py INPUT_FOLDER TRUTH_FILE OUTPUT_FOLDER

INPUT_FOLDER holds the files that recovery_experiment.py writes, whose names and columns are that program's
constants. TRUTH_FILE is synthetic_truth.csv, which the generator of synthetic episodes, synth_episodes, writes.
OUTPUT_FOLDER receives recovery_report.txt and recovery_errors.csv, and the script refuses to overwrite either.

The numbers. The error of a parameter in a run is the distance of its end value from the true value, as a share of
the parameter's range. The distance moved is the distance of the end value from the start, as a share of the range.
The ranges are those of the box that the program wrote, recovery_box.csv, which are the library's bounds. For each
real episode and method, the error from random starts is the median over the runs from random starts of the
episode's synthetic episodes, so the five synthetic episodes of one leader count once, and the error from the truth
is the median over the runs from the truth. A run that failed is left out of these medians and counted; beside each
median from random starts of a method with a failed run, the report gives the median with each failure counted as
an error of 1. The summaries over the real episodes follow the rules of analyze_refine.py, whose functions this
script uses: the median with its distribution-free interval, and the bound from the episodes left out.

The paired rows. Within each run, the error and the distance moved in cc3 and in cc4 less the median of those in the
seven other parameters; each real episode's median over its runs from random starts, summarized over the episodes.
They are readings: the theory gives no value for the Nelder-Mead method or for the smoothed model.

The checks. Each can disagree only through a defect in the code, and a disagreement gives the exit code 3.
    Under L-BFGS on the hard model cc3 and cc4 end exactly at their starting values, in every run.
    Every recorded start equals the start that the seed gives, mapped into the coordinates of the search and back,
        bit for bit, and every start from the truth equals the truth mapped the same way.
    For each real episode, the median error in cc4 of L-BFGS on the hard model from random starts equals the same
        median computed from the seeds and the truth alone. Over the episodes its median lies near 1 - 1/sqrt(2),
        about 0.293, the median distance between two independent uniform draws. It is a control and not a finding.

The readings beside them: the share of the 201 values of cc4 within 1.92 nats of the smallest, which says how well the
data fix cc4, and the median error in cc4 in each quarter of the real episodes ordered by it; the counts of runs that
failed, that ended on the cap and that ended on the line search; the synthetic episodes that the check against the
generator left out; and the range of the objective along cc4 through the end points of L-BFGS on the hard model from
random starts, over the grid of cc4, with the number and the share whose range exceeds 1.92 nats, a labelled
convention, since along cc4 the score is a
staircase and 1.92 has no meaning of a chi-squared variable.

The check of the starts is exact on the machine that ran recovery_experiment.py;
numpy may compute the map of the box through other instructions on another machine, and a later analysis there could
differ in the last bit. A run in which nothing was calibrated gives the exit code 3 as well. The settings of the run,
from the driver's record recovery_record.txt, are printed; the limits of L-BFGS on the gradient and of the
Nelder-Mead method on the score are in nats, and so are flagged, since the score at every frame is about ten times
the score at every tenth frame.

The exit status is 0 when the outputs are written and every check agrees, 3 when the outputs are written and a check
disagrees, and the report must not be cited until it is explained, and 2 when the input is malformed, an output
exists, or the arguments are wrong, and then nothing is written.
"""
import argparse
import csv
import hashlib
import importlib.util
import math
import pathlib
import statistics
import sys

import numpy as np

# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the place
# of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import gradlib  # noqa: E402

# The names of the input files and the methods, as recovery_experiment.py writes them.
SCREENING_FILE = "recovery_screening.csv"
RUNS_FILE = "recovery_runs.csv"
SCAN_FILE = "recovery_cc4_scans.csv"
BOX_FILE = "recovery_box.csv"
RECORD_FILE = "recovery_record.txt"
REPORT_FILE = "recovery_report.txt"
ERRORS_FILE = "recovery_errors.csv"
REFINE_SCRIPT = pathlib.Path(__file__).resolve().parent / "analyze_refine.py"

NAMES = ("cc0", "cc1", "cc2", "cc3", "cc4", "cc5", "cc6", "cc7", "cc8")
SWITCH = ("cc3", "cc4")
METHODS = ("lbfgs_hard", "lbfgs_smoothed", "nelder_mead")
METHOD_TEXT = {"lbfgs_hard": "L-BFGS on the hard model", "lbfgs_smoothed": "L-BFGS on the smoothed model",
               "nelder_mead": "the Nelder-Mead method"}
TRUTH_START = "truth"
RANDOM_STARTS = 10
# The seed of the starts, as recovery_experiment.py draws them.
START_SEED = 2026111921
GRID_VALUES = 201
# Convention: the change of 1.92 nats along cc4, labelled and not given a meaning of a chi-squared variable.
LARGE_CHANGE = 1.92
FAILED_ERROR = 1.0
# The driver's tolerance between the generator's objective at the truth and the library's, a check of consistency.
GENERATOR_TOLERANCE = 1e-5
UNIFORM_MEDIAN_DISTANCE = 1 - 1 / math.sqrt(2)

ar = None


class InputError(Exception):
    """The input is malformed, or an output exists."""


def load_refine_script():
    global ar
    spec = importlib.util.spec_from_file_location("analyze_refine", REFINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise InputError(f"cannot load {REFINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ar = module


# ---------------------------------------------------------------------------------------------------------------------
# Reading the input
# ---------------------------------------------------------------------------------------------------------------------

def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_table(path, required):
    """Reads a comma-separated file with a header row into a list of rows, each a dictionary of texts."""
    try:
        with open(path, newline="", encoding="ascii") as f:
            reader = csv.DictReader(f)
            missing = [c for c in required if c not in (reader.fieldnames or [])]
            if missing:
                raise InputError(f"{path} lacks the columns {', '.join(missing)}")
            return list(reader)
    except OSError as error:
        raise InputError(f"{path} cannot be read: {error}") from None
    except (UnicodeDecodeError, csv.Error) as error:
        raise InputError(f"{path} is not a valid comma-separated file: {error}") from None


def number(row, column):
    try:
        return float(row[column])
    except (TypeError, ValueError):
        raise InputError(f"the column {column} holds {row[column]!r}, which is not a number") from None


def flag(row, column):
    if row[column] not in ("0", "1"):
        raise InputError(f"the column {column} holds {row[column]!r}, which is neither 0 nor 1")
    return row[column] == "1"


def read_box(path):
    rows = read_table(path, ["parameter", "lower", "upper"])
    if tuple(r["parameter"] for r in rows) != NAMES:
        raise InputError(f"{path} does not give the nine parameters in order")
    lo = np.array([number(r, "lower") for r in rows])
    hi = np.array([number(r, "upper") for r in rows])
    if not np.all(hi > lo):
        raise InputError(f"{path} has a range that is not positive")
    return lo, hi


def read_inputs(folder, truth_file):
    folder = pathlib.Path(folder)
    lo, hi = read_box(folder / BOX_FILE)
    screening = read_table(folder / SCREENING_FILE, ["synthetic_id", "real_id", "grid_values_within_1.92_nats",
                                                     "objective_at_truth", "generator_objective_at_truth",
                                                     "agrees_with_generator", "enters"])
    run_columns = (["synthetic_id", "real_id", "method", "start", "end_objective", "capped", "line_search", "failed"]
                   + [f"start_{n}" for n in NAMES] + [f"end_{n}" for n in NAMES])
    runs = read_table(folder / RUNS_FILE, run_columns)
    scans = read_table(folder / SCAN_FILE, ["synthetic_id", "start", "end_objective", "smallest_objective_along_cc4",
                                            "largest_objective_along_cc4"])
    try:
        record = (folder / RECORD_FILE).read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise InputError(f"{folder / RECORD_FILE} cannot be read: {error}") from None
    truth_rows = read_table(truth_file, ["synthetic_id", "real_id"] + list(NAMES))
    truths = {r["synthetic_id"]: np.array([number(r, n) for n in NAMES]) for r in truth_rows}
    real_of = {r["synthetic_id"]: r["real_id"] for r in truth_rows}
    if len(truths) != len(truth_rows):
        raise InputError(f"{truth_file} repeats a synthetic episode")
    for row in screening:
        if real_of.get(row["synthetic_id"]) != row["real_id"]:
            raise InputError(f"the synthetic episode {row['synthetic_id']} does not match the file of the truth")
        if flag(row, "enters") != flag(row, "agrees_with_generator"):
            raise InputError(f"the synthetic episode {row['synthetic_id']} enters against the rule of the screening")
    if len({r["synthetic_id"] for r in screening}) != len(screening) or len(screening) != len(truth_rows):
        raise InputError("the screening does not hold every synthetic episode of the truth exactly once")
    return {"box": (lo, hi), "screening": screening, "runs": runs, "scans": scans, "truths": truths,
            "real_of": real_of, "record": record}


# ---------------------------------------------------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------------------------------------------------

def group_runs(runs, entering):
    """The runs of each method on each real episode, split into those from random starts and those from the truth.
    Every entering synthetic episode must have its 10 runs from random starts and its one run from the truth under
    every method, each once, and no other synthetic episode may have a run."""
    seen = set()
    groups = {m: {} for m in METHODS}
    starts = {str(s) for s in range(RANDOM_STARTS)} | {TRUTH_START}
    for run in runs:
        key = (run["synthetic_id"], run["method"], run["start"])
        if run["method"] not in METHODS or run["synthetic_id"] not in entering or key in seen \
                or run["start"] not in starts:
            raise InputError(f"the run {key} is repeated, or its method, its start or its episode is not expected")
        seen.add(key)
        arms = groups[run["method"]].setdefault(entering[run["synthetic_id"]], {"random": [], "oracle": []})
        arms["oracle" if run["start"] == TRUTH_START else "random"].append(run)
    expected = len(entering) * len(METHODS) * (RANDOM_STARTS + 1)
    if len(seen) != expected:
        raise InputError(f"there are {len(seen)} runs, and the entering episodes need {expected}")
    return groups


def shares(run, reference, lo, hi, column):
    """|value - reference| / range for each parameter, with the value from the column end_ or start_ of the run."""
    values = np.array([number(run, f"{column}_{n}") for n in NAMES])
    return np.abs(values - reference) / (hi - lo)


def run_numbers(run, truth, box):
    """The errors and the distances moved of one run, or None for a failed run."""
    if flag(run, "failed"):
        return None
    lo, hi = box
    start = np.array([number(run, f"start_{n}") for n in NAMES])
    return {"error": shares(run, truth, lo, hi, "end"), "moved": shares(run, start, lo, hi, "end")}


def paired(values):
    """cc3 and cc4 less the median of the seven other parameters, within one run."""
    others = statistics.median(v for n, v in zip(NAMES, values) if n not in SWITCH)
    return {s: values[NAMES.index(s)] - others for s in SWITCH}


def per_episode(groups, truths, box):
    """For each method and real episode: the medians over its runs of each error and distance from random starts and
    from the truth, without the failed runs and with each failed run at an error of 1, and the paired rows."""
    out = {m: {} for m in METHODS}
    for method, episodes in groups.items():
        for real_id, arms in episodes.items():
            entry = {"failed": {arm: sum(flag(r, "failed") for r in rows) for arm, rows in arms.items()}}
            for arm, rows in arms.items():
                numbers = [run_numbers(r, truths[r["synthetic_id"]], box) for r in rows]
                good = [n for n in numbers if n is not None]
                for kind in ("error", "moved"):
                    entry[(arm, kind)] = ([statistics.median(n[kind][j] for n in good) for j in range(len(NAMES))]
                                          if good else None)
                entry[(arm, "error_failed_at_1")] = [statistics.median(
                    [n["error"][j] for n in good] + [FAILED_ERROR] * (len(numbers) - len(good)))
                    for j in range(len(NAMES))]
                if arm == "random":
                    for kind in ("error", "moved"):
                        entry[("paired", kind)] = ({s: statistics.median(paired(n[kind])[s] for n in good)
                                                    for s in SWITCH} if good else None)
            out[method][real_id] = entry
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------------------------------

def seed_starts(synthetic_id, box):
    """The 10 starts of one synthetic episode as recovery_experiment.py draws them, mapped into the coordinates of the
    search and back, as the program records them."""
    lo, hi = box
    rng = np.random.default_rng([START_SEED, int(synthetic_id)])
    drawn = lo + (hi - lo) * rng.random((RANDOM_STARTS, len(lo)))
    return [gradlib.to_box(lo, hi, gradlib.from_box(lo, hi, x)) for x in drawn]


def check_starts(runs, truths, box):
    """The runs whose recorded start differs from the one the seed or the truth gives, bit for bit."""
    lo, hi = box
    cache, differ = {}, []
    for run in runs:
        sid = run["synthetic_id"]
        if run["start"] == TRUTH_START:
            expected = gradlib.to_box(lo, hi, gradlib.from_box(lo, hi, truths[sid]))
        else:
            expected = cache.setdefault(sid, seed_starts(sid, box))[int(run["start"])]
        recorded = np.array([number(run, f"start_{n}") for n in NAMES])
        if recorded.tobytes() != np.asarray(expected, dtype=float).tobytes():
            differ.append(f"{sid} {run['method']} start {run['start']}")
    return differ


def check_hard_lbfgs(runs):
    """The runs of L-BFGS on the hard model in which cc3 or cc4 moved."""
    total, moved = 0, []
    for run in runs:
        if run["method"] != "lbfgs_hard":
            continue
        total += 1
        if any(number(run, f"start_{n}") != number(run, f"end_{n}") for n in SWITCH):
            moved.append(f"{run['synthetic_id']} start {run['start']}")
    return total, moved


def seed_control(groups, numbers, truths, box):
    """For each real episode, the median error in cc4 of L-BFGS on the hard model from random starts, as the report
    gives it, and the same median from the seeds and the truth alone, over the same runs."""
    lo, hi = box
    j = NAMES.index("cc4")
    out = {}
    for real_id, arms in groups["lbfgs_hard"].items():
        rows = [r for r in arms["random"] if not flag(r, "failed")]
        if not rows:
            continue
        from_runs = numbers["lbfgs_hard"][real_id][("random", "error")][j]
        from_seeds = statistics.median(abs(seed_starts(r["synthetic_id"], box)[int(r["start"])][j]
                                           - truths[r["synthetic_id"]][j]) / (hi[j] - lo[j]) for r in rows)
        out[real_id] = (from_runs, from_seeds)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------------------------------------------------

def screening_shares(screening):
    """Each real episode's median, over its synthetic episodes, of the share of the 201 values of cc4 within 1.92 nats
    of the smallest, over the synthetic episodes that enter."""
    by_real = {}
    for row in (r for r in screening if flag(r, "enters")):
        by_real.setdefault(row["real_id"], []).append(int(row["grid_values_within_1.92_nats"]) / GRID_VALUES)
    return {real: statistics.median(v) for real, v in by_real.items()}


def generator_left_out(screening):
    """The synthetic episodes that the check against the generator left out, with the two values it saw, and the
    largest difference of those that agree, in units of the larger of the generator's size and 1."""
    out, largest = [], 0.0
    for row in screening:
        library, generator = number(row, "objective_at_truth"), number(row, "generator_objective_at_truth")
        finite = math.isfinite(library) and math.isfinite(generator)
        if flag(row, "agrees_with_generator"):
            largest = max(largest, abs(library - generator) / max(abs(generator), 1.0))
        else:
            out.append((row["synthetic_id"], library, generator, finite))
    return {"rows": out, "largest": largest}


def analyze(inputs):
    screening = inputs["screening"]
    entering = {r["synthetic_id"]: r["real_id"] for r in screening if flag(r, "enters")}
    groups = group_runs(inputs["runs"], entering)
    numbers = per_episode(groups, inputs["truths"], inputs["box"])
    total, moved = check_hard_lbfgs(inputs["runs"])
    differ = check_starts(inputs["runs"], inputs["truths"], inputs["box"])
    control = seed_control(groups, numbers, inputs["truths"], inputs["box"])
    unequal = [real for real, (a, b) in control.items() if a != b]
    problems = []
    if moved:
        problems.append(f"cc3 or cc4 moved in {len(moved)} runs of L-BFGS on the hard model, the first {moved[0]}")
    if differ:
        problems.append(f"{len(differ)} recorded starts differ from the seeds' or the truth's, the first {differ[0]}")
    if unequal:
        problems.append(f"the error in cc4 from the runs and from the seeds differ on {len(unequal)} real episodes")
    if total == 0:
        problems.append("no synthetic episode was calibrated, so no check has anything to check")
    counts = {m: {k: sum(1 for r in inputs["runs"] if r["method"] == m and flag(r, k))
                  for k in ("failed", "capped", "line_search")} for m in METHODS}
    for m in METHODS:
        counts[m]["runs"] = sum(1 for r in inputs["runs"] if r["method"] == m)
        for k in ("capped", "line_search"):
            counts[m][f"{k}_random"] = sum(1 for r in inputs["runs"] if r["method"] == m and r["start"] != TRUTH_START
                                           and flag(r, k))
    reals = sorted({r["real_id"] for r in screening}, key=int)
    return {"record": inputs["record"], "reals": reals, "synthetic": len(screening), "entering": len(entering),
            "groups": groups,
            "numbers": numbers, "hard_runs": total, "moved": moved, "differ": differ, "control": control,
            "problems": problems, "counts": counts, "screening_shares": screening_shares(screening),
            "left_out": generator_left_out(screening),
            "scans": inputs["scans"]}


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------

def compact(report, values, n_total):
    """One line of a summary: the median, its interval, the numbers entering and left out, and the bound."""
    result = ar.summarize(values, n_total)
    if result["n"] == 0:
        return f"no episode enters; {result['left_out']} left out"
    interval = result["interval"]
    if interval is None:
        within = f"no interval with {result['n']} values"
    else:
        report.intervals += 1
        within = f"95% interval {interval[3]:.4g} to {interval[4]:.4g} (coverage {float(interval[2]):.4f})"
    text = f"median {result['median']:.4g}, {within}, over {result['n']}"
    bound = ar.bound_of(result) if result["left_out"] else None
    if result["left_out"]:
        text += f"; {result['left_out']} left out"
        if bound is not None:
            text += f", bound {end_text(bound[3])} to {end_text(bound[4])}"
    return text


def end_text(value):
    if math.isinf(value):
        return "below all" if value < 0 else "above all"
    return f"{value:.4g}"


def values_of(numbers, method, key, j=None, switch=None):
    out = []
    for entry in numbers[method].values():
        v = entry.get(key)
        if v is None:
            continue
        out.append(v[switch] if switch is not None else v[j])
    return out


def method_lines(report, a, method, n_total):
    numbers = a["numbers"][method]
    failed_random = sum(e["failed"]["random"] for e in numbers.values())
    c = a["counts"][method]
    report.add("", f"== {METHOD_TEXT[method]}",
               f"  Runs {c['runs']}: failed {c['failed']}, of which {failed_random} from random starts; ended on the "
               f"cap {c['capped']}, of which {c['capped_random']} from random starts; ended on the line search "
               f"{c['line_search']}, of which {c['line_search_random']} from random starts. A failed run is left out "
               "of the medians.")
    if method == "nelder_mead":
        report.add("  The Nelder-Mead method is given a value that is not finite as plus infinity and goes on, so "
                   "such a "
                   "value is not counted; a run is a failure only if its end value is not finite.")
    if method == "lbfgs_hard":
        report.add("  The runs from the truth are an empty control in cc3 and cc4, since this method never moves "
                   "them.")
    without = [r for r in a["reals"] if r not in numbers]
    if without:
        report.add(f"  Real episodes left out because none of their synthetic episodes agrees with the generator: "
                   + ", ".join(without))
    for arm, arm_text in (("random", "from random starts"), ("oracle", "from the truth")):
        every = [r for r, e in numbers.items() if e[(arm, "error")] is None]
        if every:
            report.add(f"  Real episodes left out {arm_text} because every run failed: " + ", ".join(every))
    for arm, arm_text in (("random", "from random starts"), ("oracle", "from the truth")):
        for kind, kind_text in (("error", "error"), ("moved", "distance moved")):
            report.add(f"  The {kind_text} {arm_text}, each parameter, as a share of its range:")
            for j, name in enumerate(NAMES):
                report.add(f"    {name}: " + compact(report, values_of(a["numbers"], method, (arm, kind), j), n_total))
        if arm == "random" and failed_random:
            report.add("  Beside it, the error from random starts with each failed run at an error of 1:")
            for j, name in enumerate(NAMES):
                report.add(f"    {name}: " + compact(report, values_of(a["numbers"], method,
                                                                        ("random", "error_failed_at_1"), j), n_total))
    report.add("  The paired rows from random starts, cc3 and cc4 less the median of the seven other parameters within "
               "each run, each episode's median; readings:")
    for kind, kind_text in (("error", "error"), ("moved", "distance moved")):
        for s in SWITCH:
            values = values_of(a["numbers"], method, ("paired", kind), switch=s)
            report.add(f"    {kind_text}, {s}: " + compact(report, values, n_total) + "; "
                       + ar.paired_counts(values, n_total))


def check_lines(report, a):
    starts = sum(len(arms["random"]) + len(arms["oracle"]) for m in METHODS for arms in a["groups"][m].values())
    report.add("", "== The checks",
               f"  Under L-BFGS on the hard model, cc3 and cc4 end at their starts, an exact check: runs in which one "
               f"moved {len(a['moved'])} of {a['hard_runs']}.",
               f"  The recorded starts against the seeds and the truth, bit for bit: starts that differ "
               f"{len(a['differ'])} of {starts}.")
    control = a["control"]
    from_runs = [v[0] for v in control.values()]
    from_seeds = [v[1] for v in control.values()]
    report.add(f"  The control: the median error in cc4 of L-BFGS on the hard model from random starts, over the real "
               f"episodes, {statistics.median(from_runs) if from_runs else 'none'}; the same from the seeds alone "
               f"{statistics.median(from_seeds) if from_seeds else 'none'}; real episodes on which the two differ "
               f"{sum(1 for x, y in control.values() if x != y)} of {len(control)}. Two independent uniform draws lie "
               f"a median of {UNIFORM_MEDIAN_DISTANCE:.4f} of the range apart.")


def reading_lines(report, a):
    left = a["left_out"]
    report.add("", "== Readings",
               f"  Synthetic episodes {a['synthetic']}; calibrated {a['entering']}; left out by the check against the "
               f"generator, within {GENERATOR_TOLERANCE:g} times the larger of the generator's size and 1, "
               f"{len(left['rows'])}, of which {sum(1 for r in left['rows'] if not r[3])} with a value that is not "
               f"finite. The largest difference of those that agree, in those units: {left['largest']:.3g}.")
    for sid, library, generator, _ in left["rows"]:
        report.add(f"    synthetic episode {sid}: the library {library!r}, the generator {generator!r}")
    quarter_lines(report, a)
    objective_lines(report, a)
    scan_lines(report, a)


def quarter_lines(report, a):
    shares = a["screening_shares"]
    ordered = sorted(shares, key=lambda r: (shares[r], int(r)))
    quarters = [ordered[i * len(ordered) // 4:(i + 1) * len(ordered) // 4] for i in range(4)]
    report.add("  Each real episode's median, over its calibrated synthetic episodes, of the share of the 201 values "
               "of "
               "cc4 within 1.92 nats of the smallest, which says how well the data fix cc4, and the median error in "
               "cc4 from random starts in each quarter of the real episodes ordered by it, ties by identifier:")
    j = NAMES.index("cc4")
    for i, quarter in enumerate(quarters):
        if not quarter:
            continue
        cells = []
        for method in METHODS:
            errors = [a["numbers"][method][r][("random", "error")][j] for r in quarter
                      if r in a["numbers"][method] and a["numbers"][method][r][("random", "error")] is not None]
            cells.append(f"{METHOD_TEXT[method]} {statistics.median(errors):.4g} over {len(errors)}" if errors else
                         f"{METHOD_TEXT[method]} none")
        report.add(f"    quarter {i + 1}, shares {shares[quarter[0]]:.4g} to {shares[quarter[-1]]:.4g}: "
                   + "; ".join(cells))


def objective_lines(report, a):
    report.add("  The hard model's objective at the end points that are finite, each real episode's median, a reading:")
    for method in METHODS:
        for arm, arm_text in (("random", "from random starts"), ("oracle", "from the truth")):
            values = []
            for arms in a["groups"][method].values():
                ends = [number(r, "end_objective") for r in arms[arm] if not flag(r, "failed")]
                ends = [v for v in ends if math.isfinite(v)]
                if ends:
                    values.append(statistics.median(ends))
            report.add(f"    {METHOD_TEXT[method]}, {arm_text}: "
                       + (f"median {statistics.median(values):.6g} over {len(values)} episodes" if values else "none"))


def scan_lines(report, a):
    ranges, behind = [], []
    for row in a["scans"]:
        if row["start"] == TRUTH_START:
            continue
        end, low, high = (number(row, c) for c in ("end_objective", "smallest_objective_along_cc4",
                                                   "largest_objective_along_cc4"))
        if math.isfinite(end) and math.isfinite(low) and math.isfinite(high):
            ranges.append(high - low)
            behind.append(end - low)
    wide = sum(1 for r in ranges if r > LARGE_CHANGE)
    report.add(f"  Through the {len(ranges)} end points of L-BFGS on the hard model from random starts, on the grid of "
               f"201 values of cc4: the range of the objective, {quantile_text(ranges)}; above {LARGE_CHANGE} nats, a "
               f"labelled convention, at {wide} ({100.0 * wide / len(ranges) if ranges else 0.0:.1f} percent). The end "
               "point's objective less the grid's smallest, which can be below zero since the grid does not hold the "
               f"end point's own cc4: {quantile_text(behind)}.")


def quantile_text(values):
    ordered = sorted(values)
    if not ordered:
        return "no value"
    n = len(ordered)
    return "quantiles " + ", ".join(f"{q:g}: {ordered[max(math.ceil(q * n), 1) - 1]:.4g}"
                                    for q in (0.05, 0.25, 0.5, 0.75, 0.95))


def build_report(a, files):
    n_total = len(a["reals"])
    report = ar.Report()
    check_lines(report, a)
    for method in METHODS:
        method_lines(report, a, method, n_total)
    reading_lines(report, a)
    head = ["Report of the recovery experiment, written by analyze_recovery.py",
            f"This report prints {report.intervals} intervals.",
            f"Real episodes {n_total}. The synthetic data come from the hard model itself, with one level of noise and "
            "one width of smoothing, and the search is in nine dimensions; the result shows what the methods do when "
            "the model is right."]
    if a["problems"]:
        head.append("A check disagrees, and the script exits with status 3: " + "; ".join(a["problems"])
                    + ". This report is not to be cited until it is explained.")
    else:
        head.append("The checks agree, and the script exits with status 0.")
    head.append("Each interval misses its true value about 5 times in 100. No interval here is named in advance.")
    head += ["", "== The settings of the run, from the driver's record",
             "  The limits of L-BFGS on the gradient and of the Nelder-Mead method on the score are in nats, flagged, "
             "since the score at every frame is about ten times the score at every tenth frame. The generator's noise "
             "is in its own record."]
    head += [f"  {line}" for line in a["record"]]
    head += ["", "== Files"]
    for label, path, digest in files:
        head += [f"{label}: {path}", f"  SHA-256 {digest}"]
    return head + report.lines


def error_rows(a):
    rows = [["real_id", "method", "arm", "kind", "synthetic_episodes", "runs", "failed_runs", "capped_runs",
             "line_search_runs", "screening_share"] + list(NAMES)]
    for method in METHODS:
        for real_id in sorted(a["numbers"][method], key=int):
            entry = a["numbers"][method][real_id]
            arms = a["groups"][method][real_id]
            share = a["screening_shares"].get(real_id)
            for arm in ("random", "oracle"):
                runs = arms[arm]
                cells = [real_id, method, arm, None, len(arms["oracle"]), len(runs), entry["failed"][arm],
                         sum(flag(r, "capped") for r in runs), sum(flag(r, "line_search") for r in runs),
                         "" if share is None else repr(share)]
                kinds = ["error", "moved", "error_failed_at_1"] + (["paired_error", "paired_moved"]
                                                                   if arm == "random" else [])
                for kind in kinds:
                    v = entry[(arm, kind)] if not kind.startswith("paired") else entry[("paired", kind[7:])]
                    if v is None:
                        values = ["" for _ in NAMES]
                    elif kind.startswith("paired"):
                        values = [repr(float(v[n])) if n in SWITCH else "" for n in NAMES]
                    else:
                        values = [repr(float(x)) for x in v]
                    rows.append(cells[:3] + [kind] + cells[4:] + values)
            if method == "lbfgs_hard" and real_id in a["control"]:
                from_runs, from_seeds = a["control"][real_id]
                rows.append([real_id, method, "random", "error_cc4_from_seeds"] + cells[4:]
                            + [repr(float(from_seeds)) if n == "cc4" else "" for n in NAMES])
    return rows


def run(input_folder, truth_file, output_folder):
    output_folder = pathlib.Path(output_folder)
    outputs = [output_folder / REPORT_FILE, output_folder / ERRORS_FILE]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise InputError("refusing to overwrite " + ", ".join(existing))
    load_refine_script()
    a = analyze(read_inputs(input_folder, truth_file))
    script = pathlib.Path(__file__).resolve()
    input_folder = pathlib.Path(input_folder)
    files = [("this script", script, sha256_of(script)),
             ("analyze_refine.py, whose rules it uses", REFINE_SCRIPT, sha256_of(REFINE_SCRIPT)),
             ("gradlib.py, whose map of the box it uses", pathlib.Path(gradlib.__file__).resolve(),
              sha256_of(gradlib.__file__))]
    files += [(name, (input_folder / name).resolve(), sha256_of(input_folder / name))
              for name in (SCREENING_FILE, RUNS_FILE, SCAN_FILE, BOX_FILE, RECORD_FILE)]
    files.append(("the truth", pathlib.Path(truth_file).resolve(), sha256_of(truth_file)))
    lines = build_report(a, files)
    output_folder.mkdir(parents=True, exist_ok=True)
    try:
        with open(outputs[0], "x", encoding="ascii", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        with open(outputs[1], "x", encoding="ascii", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(error_rows(a))
    except FileExistsError as error:
        raise InputError(f"refusing to overwrite {error.filename}") from None
    for path in outputs:
        print("wrote", path)
    if a["problems"]:
        print("a check disagrees: " + "; ".join(a["problems"]), file=sys.stderr)
        return 3
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Computes the numbers of the recovery experiment.")
    parser.add_argument("input_folder")
    parser.add_argument("truth_file")
    parser.add_argument("output_folder")
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return 2 if stop.code else 0
    try:
        return run(args.input_folder, args.truth_file, args.output_folder)
    except InputError as error:
        print(f"analyze_recovery.py: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
