"""Computes the checks and the numbers of the gradient experiment, what the gradient carries, and reports them beside
the theory's values.

Run it from any folder with
    python -I analyze_gradient.py INPUT_FOLDER OUTPUT_FOLDER --episode-ids IDS_FILE

INPUT_FOLDER holds the files that gradient_experiment.py writes, whose names and columns are that program's
constants. IDS_FILE is the list of identifiers of the run, and the program's episode_ids_read.txt must hold exactly its
identifiers. Every table is read one row at a time, so none is held whole in memory.

A point of the SUMO formulation is a failure in three cases. Its value by gl_value is not finite, or its value is
finite and its gradient at the point is not, or both are finite and a gradient at a point inside one of its windows
is not. A failure enters no check and no number, and each kind of failure is counted.

The checks. Each can disagree only through a defect in the code, and a disagreement gives the exit code 3.
    The gradient along cc3 and along cc4 is exactly zero. Every gradient that the program computed at a point that is
        not a failure, at the point and inside its windows, enters, and the report gives their number and the number
        that are not zero. It is an exact check.
    gl_value agrees with gl_reference to within 1e-5 times the larger of the reference's size and half the
        episode's number of frames, at every point that is not a failure. It is a check of consistency between two
        code paths that round differently. The two sum the squared errors in single precision in different orders, so
        their values differ by about half the number of scored frames times a relative rounding of the sum, whatever
        the size of the value; half the number of frames bounds that factor.
    The program's own replay of the intelligent driver model agrees with gl_value_double to within 1e-9 times the
        larger of the library's value's size and 1, at the eleven points of every window whose values and gradients
        are finite. It is a check of consistency of the same kind.
The report prints the largest difference of each beside its tolerance.

The numbers, by the rules of analyze_refine.py, whose functions this script uses: each quantity per episode,
summarized over the episodes by the median with its distribution-free interval, the quartiles and the extremes, with
the three versions for the episodes left out, and paired differences with the counts above, below and at zero over
every episode of the run. The 1,000 points of one episode are not independent, so no interval is formed over points.
The windows of 0.1, 1 and 10 percent of the range, the 11 and 21 gradient points, the paired row as each episode's
median of its windows' differences, and the quantiles at rank ceil(q n) are conventions. Every point with a finite
value must have one window along each parameter in each file of windows, or the input is refused.
    Along cc3 and cc4, for each window, each episode's share of its points at which the value differs across the
        window, a description, with the quantiles of the size of the change pooled over the points.
    Along cc0 and cc1, for each window, the missed share of a window is the change across it divided by its width,
        less the mean gradient, divided by the former. Its size is its absolute value. Each episode's median size at
        11 and at 21 gradient points is a reading, and the paired row is each episode's median, over its windows, of
        the size at 21 points minus the size at 11 on the same window. The theory's value is 0, and the rival's is any
        value below 0, the error of the average shrinking with more points. The report gives whether the interval
        contains 0 and whether it contains a value below 0, and, beside them, whether it lies wholly below 0. A
        window across which the value does not change has no missed share and is counted.
    The control, the intelligent driver model on the 0.1 percent window, compares the mean of the eleven gradients
        with the change across the window, by gl_value_double, divided by its width, as the relative difference
        |mean - slope| / max(|mean|, |slope|), with the gradients from single-precision and from double-precision dual
        numbers. The report gives its quantiles in each precision and the paired counts of single minus double over
        the windows. A window is left out, and counted, when a value or a gradient in it is not finite, when the speed
        floor's argument fell below 0.01 m/s at a step of one of its evaluation points, an inclusion rule that keeps
        the kink out of the control, or when the slope and the mean gradient are both at most 1e-3 nats per unit, an
        inclusion rule flagged because the limit is in nats.

OUTPUT_FOLDER receives gradient_report.txt and gradient_episodes.csv, which has one row per episode, parameter and
window with the numbers above, every episode included. The script refuses to overwrite either.

The exit status is 0 when the outputs are written and every check agrees, 3 when the outputs are written and a check
disagrees, and the report must not be cited until it is explained, and 2 when the input is malformed, an output
exists, or the arguments are wrong, and then nothing is written.
"""
import argparse
import array
import csv
import hashlib
import importlib.util
import math
import pathlib
import sys

# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the place
# of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import episode_list  # noqa: E402

# The names of the input files, as gradient_experiment.py writes them.
SUMO_POINTS_FILE = "gradient_sumo_points.csv"
WINDOW_SHARES = (0.001, 0.01, 0.1)
SUMO_WINDOWS_FILES = tuple(f"gradient_sumo_windows_{share:g}.csv" for share in WINDOW_SHARES)
IDM_POINTS_FILE = "gradient_idm_points.csv"
IDM_WINDOWS_FILE = "gradient_idm_windows.csv"
REPORT_FILE = "gradient_report.txt"
EPISODES_FILE = "gradient_episodes.csv"
REFINE_SCRIPT = pathlib.Path(__file__).resolve().parent / "analyze_refine.py"

SUMO_NAMES = ("cc0", "cc1", "cc2", "cc3", "cc4", "cc5", "cc6", "cc7", "cc8")
IDM_NAMES = ("v0", "s0", "T", "a", "b")
SWITCH_PARAMETERS = ("cc3", "cc4")
MIXED_PARAMETERS = ("cc0", "cc1")
WINDOW_FAILURE_COLUMN = "window_gradients_not_finite"

# Checks of consistency, with their tolerances.
REFERENCE_TOLERANCE = 1e-5
OWN_REPLAY_TOLERANCE = 1e-9
# Inclusion rules of the control.
FLOOR_THRESHOLD = 0.01
IDM_SMALLEST_SLOPE = 1e-3
# Convention: the quantiles printed, each taken as the value at rank ceil(q n).
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)

SUMO_POINT_COLUMNS = (("episode", "point", "n_frames", "value", "reference", "scalar_replay", "largest_gradient_cc3",
                       "largest_gradient_cc4", WINDOW_FAILURE_COLUMN, "gradients_computed", "nonzero_gradients_cc3",
                       "nonzero_gradients_cc4") + tuple(f"gradient_{n}" for n in SUMO_NAMES))
WINDOW_COLUMNS = ("episode", "point", "parameter", "width", "low_value", "high_value", "mean_gradient",
                  "gradients_not_finite")
SUMO_WINDOW_COLUMNS = WINDOW_COLUMNS + ("mean_gradient_21", "gradients_not_finite_21")
IDM_POINT_COLUMNS = ("episode", "point", "value") + tuple(f"gradient_{n}" for n in IDM_NAMES)
IDM_WINDOW_COLUMNS = WINDOW_COLUMNS + ("mean_gradient_double", "gradients_not_finite_double", "low_value_single",
                                       "high_value_single", "mean_gradient_21", "mean_gradient_double_21",
                                       "lowest_floor_argument",
                                       "largest_difference_of_single_from_double_at_the_ends",
                                       "largest_scaled_difference_of_own_replay")

EXPECTED_EPISODES = None
ar = None


class InputError(Exception):
    """The input is malformed, or an output exists."""


def load_refine_script():
    """Loads analyze_refine.py from its path, without writing a cache of compiled code into its folder, and keeps it as
    ar."""
    global ar
    spec = importlib.util.spec_from_file_location("analyze_refine", REFINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise InputError(f"cannot load {REFINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ar = module
    return module


# ---------------------------------------------------------------------------------------------------------------------
# Reading the input
# ---------------------------------------------------------------------------------------------------------------------

def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path, required):
    """Yields (line number, dictionary of the required columns) for each row of a comma-separated file, one at a
    time."""
    if not path.is_file():
        raise InputError(f"the input file {path} does not exist")
    try:
        with open(path, newline="", encoding="ascii") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                raise InputError(f"{path} is empty")
            missing = [c for c in required if c not in header]
            if missing:
                raise InputError(f"{path} lacks the columns {', '.join(missing)}")
            positions = {c: header.index(c) for c in required}
            for row in reader:
                if len(row) != len(header):
                    raise InputError(f"{path} line {reader.line_num} has {len(row)} fields, and the header "
                                     f"{len(header)}")
                yield reader.line_num, {c: row[i] for c, i in positions.items()}
    except UnicodeDecodeError as error:
        raise InputError(f"{path} is not ASCII text: {error}") from None
    except csv.Error as error:
        raise InputError(f"{path} is not a valid comma-separated file: {error}") from None


def number(row, column, where):
    try:
        return float(row[column])
    except ValueError:
        raise InputError(f"{where}: the column {column} holds {row[column]!r}, which is not a number") from None


def count(row, column, where, below=None):
    try:
        value = int(row[column])
    except ValueError:
        raise InputError(f"{where}: the column {column} holds {row[column]!r}, which is not a count") from None
    if value < 0 or (below is not None and value >= below):
        raise InputError(f"{where}: the column {column} holds {value}, which is outside 0 to {below}")
    return value


def episode_of(row, where):
    episode = count(row, "episode", where)
    if episode not in EXPECTED_EPISODES:
        raise InputError(f"{where}: the episode {episode} is not one of the {len(EXPECTED_EPISODES)} listed episodes")
    return episode


def key_of(row, where):
    """The key of a point, its episode and its number, as one integer, so that a set of a million keys stays small."""
    return episode_of(row, where) * POINT_KEY_BASE + count(row, "point", where, below=POINT_KEY_BASE)


# The points of one episode are numbered below this, so that the episode and the point make one integer key.
POINT_KEY_BASE = 1_000_000


class Order:
    """The check that the rows of a file come in the order the program writes them: by the episodes in the order of
    the list, then by point, then, in a file of windows, by the parameters in their order. A repeated row breaks the
    order, so the check also finds it, without holding the rows."""

    def __init__(self, names=None):
        self.position = {e: i for i, e in enumerate(EXPECTED_EPISODES)}
        self.names = None if names is None else {n: i for i, n in enumerate(names)}
        self.last = None

    def check(self, row, where):
        place = (self.position[episode_of(row, where)], count(row, "point", where))
        if self.names is not None:
            if row["parameter"] not in self.names:
                raise InputError(f"{where}: the parameter {row['parameter']!r} is not one of {', '.join(self.names)}")
            place += (self.names[row["parameter"]],)
        if self.last is not None and place <= self.last:
            raise InputError(f"{where}: the row repeats an earlier one or is out of the program's order")
        self.last = place


def within(value, reference, tolerance, floor=1.0):
    """Whether a value agrees with a reference to within the tolerance times the larger of the reference's size and
    the floor."""
    if not (math.isfinite(value) and math.isfinite(reference)):
        return False
    return abs(value - reference) <= tolerance * max(abs(reference), floor)


class WindowCount:
    """The check that every point with a finite value has one window along each parameter, and no other point has
    any. The rows of one point are consecutive, since the order is checked first."""

    def __init__(self, with_windows, per_point, path):
        self.with_windows, self.per_point, self.path = with_windows, per_point, path
        self.key, self.rows, self.points = None, 0, 0

    def add(self, key, where):
        if key != self.key:
            self.close()
            if key not in self.with_windows:
                raise InputError(f"{where}: the point has windows, but its value is not finite")
            self.key, self.rows, self.points = key, 0, self.points + 1
        self.rows += 1

    def close(self):
        if self.key is not None and self.rows != self.per_point:
            raise InputError(f"{self.path}: a point has {self.rows} windows, where it needs {self.per_point}")

    def finish(self):
        self.close()
        if self.points != len(self.with_windows):
            raise InputError(f"{self.path} has the windows of {self.points} points, where {len(self.with_windows)} "
                             "points have a finite value")


def point_failure(row, names, where, window_column=None):
    """The kind of failure of a point, or None if the point is not a failure."""
    if not math.isfinite(number(row, "value", where)):
        return "value"
    if not all(math.isfinite(number(row, f"gradient_{n}", where)) for n in names):
        return "gradient"
    if window_column is not None and count(row, window_column, where) != 0:
        return "window_gradient"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# The SUMO formulation
# ---------------------------------------------------------------------------------------------------------------------

def sumo_points(path):
    """The failures, the check of the zero gradient, the check against the reference and the reading against the
    scalar replay, from the file of points, and the set of points that enter."""
    r = {"points": 0, "value": 0, "gradient": 0, "window_gradient": 0, "entering": set(), "with_windows": set(),
         "computed": 0, "nonzero": {p: 0 for p in SWITCH_PARAMETERS}, "points_nonzero": 0,
         "failures_nonzero": 0, "reference_disagreements": 0, "worst_reference": 0.0, "worst_reference_nats": 0.0,
         "scalar_differences": 0}
    order = Order()
    for line, row in read_rows(path, SUMO_POINT_COLUMNS):
        where = f"{path} line {line}"
        order.check(row, where)
        key = key_of(row, where)
        r["points"] += 1
        # The finite gradients along cc3 and cc4 enter the exact check at every point, a failure included, since a
        # finite gradient that is not zero is a defect wherever it is.
        nonzero = {p: count(row, f"nonzero_gradients_{p}", where) for p in SWITCH_PARAMETERS}
        largest = [number(row, f"largest_gradient_{p}", where) for p in SWITCH_PARAMETERS]
        shows = any(nonzero.values()) or any(v != 0.0 for v in largest)
        if math.isfinite(number(row, "value", where)):
            r["with_windows"].add(key)
        failure = point_failure(row, SUMO_NAMES, where, WINDOW_FAILURE_COLUMN)
        if failure is not None:
            r[failure] += 1
            r["failures_nonzero"] += shows
            continue
        r["entering"].add(key)
        r["computed"] += count(row, "gradients_computed", where)
        for p in SWITCH_PARAMETERS:
            r["nonzero"][p] += nonzero[p]
        r["points_nonzero"] += shows
        value, reference = number(row, "value", where), number(row, "reference", where)
        half_frames = 0.5 * count(row, "n_frames", where)
        if not within(value, reference, REFERENCE_TOLERANCE, half_frames):
            r["reference_disagreements"] += 1
        if math.isfinite(reference):
            r["worst_reference"] = max(r["worst_reference"],
                                       abs(value - reference) / max(abs(reference), half_frames))
            r["worst_reference_nats"] = max(r["worst_reference_nats"], abs(value - reference))
        if not within(value, number(row, "scalar_replay", where), REFERENCE_TOLERANCE, half_frames):
            r["scalar_differences"] += 1
    return r


def missed_size(low, high, mean, width):
    """The size of the missed share of a window, or None when the value does not change across it."""
    slope = (high - low) / width
    if slope == 0.0:
        return None
    return abs((slope - mean) / slope)


class WindowDigest:
    """The numbers of one file of windows of the SUMO formulation, gathered one row at a time."""

    def __init__(self):
        self.used = {(p, e): 0 for p in SWITCH_PARAMETERS for e in EXPECTED_EPISODES}
        self.changed = {(p, e): 0 for p in SWITCH_PARAMETERS for e in EXPECTED_EPISODES}
        self.changes = {p: array.array("d") for p in SWITCH_PARAMETERS}
        self.switch_not_finite = {p: 0 for p in SWITCH_PARAMETERS}
        self.sizes = {(p, n, e): array.array("d") for p in MIXED_PARAMETERS for n in (11, 21)
                      for e in EXPECTED_EPISODES}
        self.differences = {(p, e): array.array("d") for p in MIXED_PARAMETERS for e in EXPECTED_EPISODES}
        self.flat = {p: 0 for p in MIXED_PARAMETERS}
        self.mixed_not_finite = {p: 0 for p in MIXED_PARAMETERS}
        self.flat_by_episode = {(p, e): 0 for p in MIXED_PARAMETERS for e in EXPECTED_EPISODES}
        self.not_finite_by_episode = {(p, e): 0 for p in MIXED_PARAMETERS for e in EXPECTED_EPISODES}
        self.order = Order(SUMO_NAMES)

    def add(self, row, where, entering):
        self.order.check(row, where)
        key = key_of(row, where)
        self.count.add(key, where)
        if key not in entering:
            return
        episode = key // POINT_KEY_BASE
        parameter = row["parameter"]
        low, high = number(row, "low_value", where), number(row, "high_value", where)
        if parameter in SWITCH_PARAMETERS:
            self.add_switch(parameter, episode, low, high)
        elif parameter in MIXED_PARAMETERS:
            self.add_mixed(row, where, parameter, episode, low, high)

    def add_switch(self, parameter, episode, low, high):
        if not (math.isfinite(low) and math.isfinite(high)):
            self.switch_not_finite[parameter] += 1
            return
        self.used[(parameter, episode)] += 1
        self.changed[(parameter, episode)] += high != low
        self.changes[parameter].append(abs(high - low))

    def add_mixed(self, row, where, parameter, episode, low, high):
        width = number(row, "width", where)
        means = (number(row, "mean_gradient", where), number(row, "mean_gradient_21", where))
        if width <= 0.0:
            raise InputError(f"{where}: the width {width} is not positive")
        if not all(math.isfinite(v) for v in (low, high) + means):
            self.mixed_not_finite[parameter] += 1
            self.not_finite_by_episode[(parameter, episode)] += 1
            return
        sizes = [missed_size(low, high, mean, width) for mean in means]
        if sizes[0] is None:
            self.flat[parameter] += 1
            self.flat_by_episode[(parameter, episode)] += 1
            return
        self.sizes[(parameter, 11, episode)].append(sizes[0])
        self.sizes[(parameter, 21, episode)].append(sizes[1])
        self.differences[(parameter, episode)].append(sizes[1] - sizes[0])


def sumo_windows(path, sumo):
    digest = WindowDigest()
    digest.count = WindowCount(sumo["with_windows"], len(SUMO_NAMES), path)
    for line, row in read_rows(path, SUMO_WINDOW_COLUMNS):
        digest.add(row, f"{path} line {line}", sumo["entering"])
    digest.count.finish()
    return digest


# ---------------------------------------------------------------------------------------------------------------------
# The control
# ---------------------------------------------------------------------------------------------------------------------

def idm_entering(path):
    r = {"points": 0, "value": 0, "gradient": 0, "entering": set(), "with_windows": set()}
    order = Order()
    for line, row in read_rows(path, IDM_POINT_COLUMNS):
        where = f"{path} line {line}"
        order.check(row, where)
        key = key_of(row, where)
        r["points"] += 1
        if math.isfinite(number(row, "value", where)):
            r["with_windows"].add(key)
        failure = point_failure(row, IDM_NAMES, where)
        if failure is None:
            r["entering"].add(key)
        else:
            r[failure] += 1
    return r


def relative_difference(mean, slope):
    return abs(mean - slope) / max(abs(mean), abs(slope))


def add_missed(r, row, where, low, high, width):
    """The control of the paired row: on this model, which has no switch, the size of the missed share at 21 points less
    the size at 11, on the same window, in single and in double precision."""
    means = {"single": (number(row, "mean_gradient", where), number(row, "mean_gradient_21", where)),
             "double": (number(row, "mean_gradient_double", where), number(row, "mean_gradient_double_21", where))}
    episode = key_of(row, where) // POINT_KEY_BASE
    if abs((high - low) / width) <= IDM_SMALLEST_SLOPE:
        # A slope near zero makes the missed share a ratio of two small numbers, so the window is left out and counted.
        r["missed_small" if high != low else "missed_flat"] += 1
        return
    for name, (coarse, fine) in means.items():
        if not (math.isfinite(coarse) and math.isfinite(fine)):
            r["missed_not_finite"] += 1
            continue
        sizes = [missed_size(low, high, mean, width) for mean in (coarse, fine)]
        r["missed"][name][episode].append(sizes[1] - sizes[0])


def idm_windows(path, idm_points):
    """The control's relative differences in each precision, with the counts of what was left out and why, and the
    check of the program's own replay."""
    r = {"not finite": 0, "floor": 0, "small": {"single": 0, "double": 0},
         "relative": {"single": array.array("d"), "double": array.array("d")}, "paired": array.array("d"),
         "own_disagreements": 0, "worst_own": 0.0, "rounding": array.array("d"), "windows": 0, "one_precision": 0,
         "missed": {name: {e: array.array("d") for e in EXPECTED_EPISODES} for name in ("single", "double")},
         "missed_flat": 0, "missed_small": 0, "missed_not_finite": 0}
    order = Order(IDM_NAMES)
    windows = WindowCount(idm_points["with_windows"], len(IDM_NAMES), path)
    for line, row in read_rows(path, IDM_WINDOW_COLUMNS):
        where = f"{path} line {line}"
        order.check(row, where)
        windows.add(key_of(row, where), where)
        if key_of(row, where) not in idm_points["entering"]:
            continue
        r["windows"] += 1
        values = [number(row, c, where) for c in ("low_value", "high_value", "mean_gradient", "mean_gradient_double",
                                                   "width")]
        if not all(math.isfinite(v) for v in values) or values[4] <= 0.0:
            r["not finite"] += 1
            continue
        own = number(row, "largest_scaled_difference_of_own_replay", where)
        r["worst_own"] = max(r["worst_own"], own) if math.isfinite(own) else math.inf
        r["own_disagreements"] += not own <= OWN_REPLAY_TOLERANCE
        r["rounding"].append(number(row, "largest_difference_of_single_from_double_at_the_ends", where))
        if not number(row, "lowest_floor_argument", where) >= FLOOR_THRESHOLD:
            r["floor"] += 1
            continue
        low, high, mean_single, mean_double, width = values
        slope = (high - low) / width
        add_missed(r, row, where, low, high, width)
        found = {}
        for name, mean in (("single", mean_single), ("double", mean_double)):
            if abs(slope) <= IDM_SMALLEST_SLOPE and abs(mean) <= IDM_SMALLEST_SLOPE:
                r["small"][name] += 1
                continue
            found[name] = relative_difference(mean, slope)
            r["relative"][name].append(found[name])
        if len(found) == 2:
            r["paired"].append(found["single"] - found["double"])
        elif len(found) == 1:
            r["one_precision"] += 1
    windows.finish()
    return r


# ---------------------------------------------------------------------------------------------------------------------
# The quantities per episode
# ---------------------------------------------------------------------------------------------------------------------

def median_of(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    middle = n // 2
    return ordered[middle] if n % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def switch_shares(digest, parameter):
    """Each episode's share of points with a change across the window, or None where no point enters."""
    return {e: (digest.changed[(parameter, e)] / digest.used[(parameter, e)] if digest.used[(parameter, e)] else None)
            for e in EXPECTED_EPISODES}


def mixed_medians(digest, parameter):
    """Each episode's median size at 11 and at 21 points and median paired difference, or None where no window has a
    missed share."""
    return {e: (median_of(digest.sizes[(parameter, 11, e)]), median_of(digest.sizes[(parameter, 21, e)]),
                median_of(digest.differences[(parameter, e)]), len(digest.differences[(parameter, e)]))
            for e in EXPECTED_EPISODES}


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------

def plain(value, digits=4):
    return "none" if value is None else f"{value:.{digits}g}"


def share_text(part, whole):
    return f"{part} of {whole}" + (f" ({100.0 * part / whole:.2f} percent)" if whole else "")


def quantiles_text(values):
    ordered = sorted(values)
    if not ordered:
        return "no value"
    n = len(ordered)
    cuts = ", ".join(f"{q:g}: {plain(ordered[max(math.ceil(q * n), 1) - 1])}" for q in QUANTILES)
    return f"{n} values; quantiles {cuts}; largest {plain(ordered[-1])}"


def left_out_lines(report, values, reason):
    missing = [e for e in EXPECTED_EPISODES if values[e] is None]
    report.add(f"    episodes left out: {len(missing)} of {len(EXPECTED_EPISODES)}, {reason}")
    if missing:
        report.add("      " + ", ".join(str(e) for e in missing))


def below_zero_text(interval):
    if interval is None:
        return "with no interval, the values are given and not compared with the theory's value or the rival's"
    contains = interval[3] <= 0.0 <= interval[4]
    return (f"the interval contains the theory's value 0: {'yes' if contains else 'no'}; it contains a value below 0, "
            f"the rival's: {'yes' if interval[3] < 0.0 else 'no'}; it lies wholly below 0: "
            f"{'yes' if interval[4] < 0.0 else 'no'}")


def full_text(result):
    """The median and the ends of the interval with six significant digits, since the summary prints four decimals
    and a small value would print as zero."""
    if result["n"] == 0:
        return "no value"
    text = f"in full, median {result['median']:.6g}"
    if result["interval"] is not None:
        text += f", interval {result['interval'][3]:.6g} to {result['interval'][4]:.6g}"
    return text


def check_lines(report, sumo, idm):
    report.add("", "== The checks")
    report.add(f"  The gradient along cc3 and cc4 is exactly zero, an exact check. Gradients computed at the points "
               f"that enter: {sumo['computed']}; with a component along cc3 that is not zero: "
               f"{sumo['nonzero']['cc3']}; along cc4: {sumo['nonzero']['cc4']}; points with either: "
               f"{sumo['points_nonzero']}; points that are failures with a finite one that is not zero: "
               f"{sumo['failures_nonzero']}.")
    report.add(f"  gl_value against gl_reference, within {REFERENCE_TOLERANCE:g} times the larger of the reference's "
               f"size and half the episode's number of frames: points that differ by more "
               f"{sumo['reference_disagreements']}; the largest difference in those units "
               f"{sumo['worst_reference']:.3g}, and in nats {sumo['worst_reference_nats']:.3g}.")
    report.add(f"  The program's own replay of the intelligent driver model against gl_value_double, within "
               f"{OWN_REPLAY_TOLERANCE:g} times the larger of the library's value's size and 1: windows that differ "
               f"by more {idm['own_disagreements']}; the largest difference in those units {idm['worst_own']:.3g}.")


def sumo_head_lines(report, sumo):
    entering = len(sumo["entering"])
    report.add("", "== The SUMO formulation at width zero",
               f"  Points: {sumo['points']}. Failures with a value that is not finite: {sumo['value']}; with a finite "
               f"value and a gradient that is not finite: {sumo['gradient']}; with a gradient that is not finite "
               f"inside a window: {sumo['window_gradient']}. Points that enter: {entering}.",
               f"  A reading: points at which gl_value and the scalar replay differ by more than "
               f"{REFERENCE_TOLERANCE:g} in the units above: {share_text(sumo['scalar_differences'], entering)}.")


def switch_lines(report, digests, n_total):
    report.add("", "== Along cc3 and cc4: the share of points at which the value differs across the window",
               "  A description; the share grows with the width once jumps exist.")
    for share, digest in zip(WINDOW_SHARES, digests):
        for parameter in SWITCH_PARAMETERS:
            values = switch_shares(digest, parameter)
            report.add(f"  {parameter}, window of {100 * share:g} percent of the range:")
            report.summary(ar.summarize([v for v in values.values() if v is not None], n_total), None)
            left_out_lines(report, values, "since none of their points enters")
            report.add("    the size of the change, pooled over the points: "
                       f"{quantiles_text(digest.changes[parameter])}"
                       f"; windows with an end that is not finite: {digest.switch_not_finite[parameter]}")


def mixed_lines(report, digests, n_total):
    report.add("", "== Along cc0 and cc1: the size of the missed share at 11 and at 21 gradient points",
               "  The theory's value of the paired row is 0, and the rival's is any value below 0, the error of the "
               "average shrinking with more points; standing: implied. No interval here is named in advance.")
    for share, digest in zip(WINDOW_SHARES, digests):
        for parameter in MIXED_PARAMETERS:
            medians = mixed_medians(digest, parameter)
            report.add(f"  {parameter}, window of {100 * share:g} percent of the range: windows across which the value "
                       f"does not change {digest.flat[parameter]}; with a value or a mean gradient that is not finite "
                       f"{digest.mixed_not_finite[parameter]}")
            for label, index in (("at 11 points", 0), ("at 21 points", 1)):
                report.add(f"    each episode's median size {label}, a reading:")
                sizes = ar.summarize([m[index] for m in medians.values() if m[index] is not None], n_total)
                report.summary(sizes, None, indent=6)
                report.add("      " + full_text(sizes))
            differences = [m[2] for m in medians.values() if m[2] is not None]
            result = ar.summarize(differences, n_total)
            report.add("    the paired row, each episode's median of the size at 21 points minus the size at 11:")
            report.summary(result, None, indent=6)
            report.add("      " + full_text(result))
            report.add("      " + below_zero_text(result["interval"]))
            bound = ar.bound_of(result) if result["left_out"] else None
            if bound is not None:
                report.add("      for the bound: " + below_zero_text(bound))
            report.add("      " + ar.paired_counts(differences, n_total))
            missing = [e for e in EXPECTED_EPISODES if medians[e][2] is None]
            report.add(f"    episodes left out: {len(missing)} of {len(EXPECTED_EPISODES)}, since no window of theirs "
                       "has a missed share" + ("; for each, its windows across which the value does not change and "
                                               "with a value that is not finite:" if missing else ""))
            for e in missing:
                report.add(f"      episode {e}: {digest.flat_by_episode[(parameter, e)]} and "
                           f"{digest.not_finite_by_episode[(parameter, e)]}")


def control_lines(report, idm_points, idm):
    compared = {name: len(idm["relative"][name]) for name in ("single", "double")}
    report.add("", "== The control: the intelligent driver model on the 0.1 percent window",
               f"  Points: {idm_points['points']}. Failures with a value that is not finite: {idm_points['value']}; "
               f"with a finite value and a gradient that is not finite: {idm_points['gradient']}. Windows of the "
               f"points that enter: {idm['windows']}.",
               f"  Windows left out: {idm['not finite']} with a value or a gradient that is not finite; "
               f"{idm['floor']} because the speed floor's argument fell below {FLOOR_THRESHOLD:g} m/s; and, because "
               f"the slope and the mean gradient are both at most {IDM_SMALLEST_SLOPE:g} nats per unit, an inclusion "
               f"rule flagged because the limit is in nats, {idm['small']['single']} in single precision and "
               f"{idm['small']['double']} in double.",
               f"  The relative difference |mean - slope| / max(|mean|, |slope|), the slope from gl_value_double:",
               f"    gradients in single precision: {quantiles_text(idm['relative']['single'])}",
               f"    gradients in double precision, the reference: {quantiles_text(idm['relative']['double'])}",
               f"  Windows compared in single precision {compared['single']} and in double {compared['double']}. "
               "Single minus double on the same window: " + paired_window_counts(idm["paired"])
               + f"; windows compared in one precision only: {idm['one_precision']}",
               f"  A reading: the larger difference of gl_value from gl_value_double at the two ends of a window, in "
               f"nats: {quantiles_text(idm['rounding'])}")
    report.add("  The control of the paired row of the missed share: on this model, which has no switch, each "
               "episode's median of the size at 21 points less the size at 11 on the same window. The row in double "
               "precision shows the error of the average alone, and the two rows side by side show the rounding. It "
               "is on the 0.1 percent window only, so it is matched to the SUMO rows of that window; the SUMO rows of "
               "the 1 and 10 percent windows have no matched control. Windows left out: across which the value does "
               f"not change {idm['missed_flat']}; with a slope of at most {IDM_SMALLEST_SLOPE:g} nats per unit "
               f"{idm['missed_small']}; with a mean that is not finite, counted once for each precision, "
               f"{idm['missed_not_finite']}.")
    for name in ("single", "double"):
        values = [median_of(v) for v in idm["missed"][name].values() if len(v)]
        result = ar.summarize(values, len(EXPECTED_EPISODES))
        report.add(f"    gradients in {name} precision:")
        report.summary(result, None, indent=6)
        report.add("      " + full_text(result))
        report.add("      " + ar.paired_counts(values, len(EXPECTED_EPISODES)))


def paired_window_counts(differences):
    above = sum(1 for d in differences if d > 0)
    below = sum(1 for d in differences if d < 0)
    return f"above zero on {above} of {len(differences)} windows, below zero on {below}, exactly zero on " \
           f"{len(differences) - above - below}"


def build_report(analysis, files):
    n_total = len(EXPECTED_EPISODES)
    report = ar.Report()
    check_lines(report, analysis["sumo"], analysis["idm"])
    sumo_head_lines(report, analysis["sumo"])
    switch_lines(report, analysis["digests"], n_total)
    mixed_lines(report, analysis["digests"], n_total)
    control_lines(report, analysis["idm_points"], analysis["idm"])
    agree = not analysis["problems"]
    head = ["Report of the gradient experiment, written by analyze_gradient.py",
            f"This report prints {report.intervals} intervals.",
            f"Episodes of the run: {n_total}."]
    if agree:
        head.append("The checks agree, and the script exits with status 0.")
    else:
        head.append("A check disagrees, and the script exits with status 3: " + "; ".join(analysis["problems"])
                    + ". This report is not to be cited until it is explained.")
    head.append("Each interval misses its true value about 5 times in 100.")
    head += ["", "== Files"]
    for label, path, digest in files:
        head += [f"{label}: {path}", f"  SHA-256 {digest}"]
    return head + report.lines, agree


def episode_rows(analysis):
    out = [["episode", "parameter", "window", "points_used", "points_changed", "share_changed", "windows_defined",
            "median_size_11", "median_size_21", "median_difference", "windows_flat", "windows_not_finite"]]
    for share, digest in zip(WINDOW_SHARES, analysis["digests"]):
        for parameter in SWITCH_PARAMETERS:
            shares = switch_shares(digest, parameter)
            for e in EXPECTED_EPISODES:
                out.append([e, parameter, f"{share:g}", digest.used[(parameter, e)], digest.changed[(parameter, e)],
                            "" if shares[e] is None else repr(shares[e]), "", "", "", "", "", ""])
        for parameter in MIXED_PARAMETERS:
            medians = mixed_medians(digest, parameter)
            for e in EXPECTED_EPISODES:
                m = medians[e]
                out.append([e, parameter, f"{share:g}", "", "", "", m[3]]
                           + ["" if v is None else repr(v) for v in m[:3]]
                           + [digest.flat_by_episode[(parameter, e)], digest.not_finite_by_episode[(parameter, e)]])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------

def analyze(folder):
    sumo = sumo_points(folder / SUMO_POINTS_FILE)
    digests = [sumo_windows(folder / name, sumo) for name in SUMO_WINDOWS_FILES]
    idm_points = idm_entering(folder / IDM_POINTS_FILE)
    idm = idm_windows(folder / IDM_WINDOWS_FILE, idm_points)
    problems = []
    if sumo["points_nonzero"] or sumo["failures_nonzero"]:
        problems.append(f"{sumo['points_nonzero'] + sumo['failures_nonzero']} points have a finite gradient along cc3 "
                        "or cc4 that is not zero")
    if sumo["reference_disagreements"]:
        problems.append(f"gl_value and gl_reference differ beyond the tolerance at {sumo['reference_disagreements']} "
                        "points")
    if idm["own_disagreements"]:
        problems.append(f"the program's own replay and gl_value_double differ beyond the tolerance in "
                        f"{idm['own_disagreements']} windows")
    return {"sumo": sumo, "digests": digests, "idm_points": idm_points, "idm": idm, "problems": problems}


def run(input_folder, output_folder, ids_file):
    input_folder, output_folder, ids_file = map(pathlib.Path, (input_folder, output_folder, ids_file))
    outputs = [output_folder / REPORT_FILE, output_folder / EPISODES_FILE]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise InputError("refusing to overwrite " + ", ".join(existing))
    load_refine_script()
    global EXPECTED_EPISODES
    try:
        EXPECTED_EPISODES = tuple(episode_list.check_ids_read(ids_file, input_folder))
    except episode_list.ListError as error:
        raise InputError(str(error)) from None
    analysis = analyze(input_folder)
    script = pathlib.Path(__file__).resolve()
    names = (SUMO_POINTS_FILE,) + SUMO_WINDOWS_FILES + (IDM_POINTS_FILE, IDM_WINDOWS_FILE)
    files = [("this script", script, sha256_of(script)),
             ("analyze_refine.py, whose rules it uses", REFINE_SCRIPT, sha256_of(REFINE_SCRIPT))]
    files += [(name, (input_folder / name).resolve(), sha256_of(input_folder / name)) for name in names]
    files.append(("list of identifiers", ids_file.resolve(), sha256_of(ids_file)))
    lines, agree = build_report(analysis, files)
    output_folder.mkdir(parents=True, exist_ok=True)
    try:
        with open(outputs[0], "x", encoding="ascii", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        with open(outputs[1], "x", encoding="ascii", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(episode_rows(analysis))
    except FileExistsError as error:
        raise InputError(f"refusing to overwrite {error.filename}") from None
    for path in outputs:
        print("wrote", path)
    if not agree:
        print("a check disagrees: " + "; ".join(analysis["problems"]), file=sys.stderr)
        return 3
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Computes the checks and the numbers of the gradient experiment.")
    parser.add_argument("input_folder")
    parser.add_argument("output_folder")
    parser.add_argument("--episode-ids", required=True, help="the list of identifiers of the run")
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return 2 if stop.code else 0
    try:
        return run(args.input_folder, args.output_folder, args.episode_ids)
    except InputError as error:
        print(f"analyze_gradient.py: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
