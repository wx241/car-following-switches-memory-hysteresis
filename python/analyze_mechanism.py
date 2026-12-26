"""Computes the numbers of the mechanism experiment and reports them beside the theory's values.

Run it from any folder with
    python -I analyze_mechanism.py INPUT_FOLDER OUTPUT_FOLDER --episode-ids IDS_FILE

INPUT_FOLDER holds the files that the program mechanism_test writes. IDS_FILE is the list of identifiers of the run,
and the program's episode_ids_read.txt must hold exactly its identifiers. The names of the files and of their columns
are the constants below, which match the program's.

The file of jumps, JUMPS_FILE_NAME, is a comma-separated file with a header row. Each row is one jump of the
objective of one episode along cc4 at one step count k: a nonzero change between two neighbouring points of the
grid, neither of which is a failure. The columns are these. A cell that does not apply to the row's class is empty.
    episode            the episode identifier, an integer.
    k                  the number of steps per frame, one of 1, 2, 4, 8 and 16.
    index              the index on the grid of the upper of the two points, from 1 to 8,000 k.
    value_lo, value_hi the two values of cc4. They are read and checked to be numbers, and no statistic uses them.
    objective_lo, objective_hi
                       the objective at the two points in nats, single-precision numbers printed so that Python's
                       float() reads them exactly. The size of the jump is the absolute value of their difference.
    class              visit, retiming or other.
    detail             for the class other, why: no_difference, no_following, shape, sign or frame.
    first_step         the first sub-step at which the two replays take different regimes.
    visit_side         for a visit, lo or hi: the point whose replay makes the visit.
    visit_steps        for a visit, its length in sub-steps.
    held_before, stored_output, held_after, held_change
                       for a visit, the held value h before it, the stored output b at its last step, the held value
                       latch(b) after it, and |latch(b) - h|. h is the hold of the output stored at the step before the
                       visit, after the bounds.
    reset              for a visit, 1 if the change of the held value is at least cc7, and 0 otherwise.
    sign               for a visit, opposite or same: whether b and h differ in sign, zero counting as negative.
    remaining_steps    for a visit, the sub-steps from the first step after the visit to the earlier end of the two
                       stays in following.
    floor_binds        for a visit, 1 if the speed floor binds at a remaining step on either replay, and 0 otherwise.
    retiming_kind      for a re-timing, entry or exit.
    moved_steps        for a re-timing, the number of sub-steps by which the stay's first or last step moves.
    departing_regime   for a re-timing, the regime other than following at the moved steps.
    restored_objective for a jump of the restoring set below, the objective of the replay that puts the stored
                       acceleration back after the visit. The program writes a failure as the largest
                       single-precision number, PROGRAM_FAILURE_TEXT below. This script also takes a value that is
                       not finite as a failure.
Within one episode and step count the rows appear in increasing order of index, and the rows of one episode and step
count are consecutive. The file is read one row at a time, and each curve is reduced to a few numbers as soon as its
rows end, so the file is never held whole in memory.

The summary file, SUMMARY_FILE_NAME, has one row for each episode and step count, with the number of jumps, the
number of changes to or from a failure, and the number of jumps of each class. The input must hold the episodes of
the list at the five step counts, each once in the summary file.

The sets of jumps.
    re-timings         the jumps of the class retiming.
    the reset set      visits with a reset, at least 1 s of remaining time, and no remaining sub-step at which the
                       speed floor binds.
    the restoring set  the jumps of the reset set at 16 steps per frame whose visit lasts exactly one sub-step. The
                       program replays the side with the visit again with the stored acceleration put back to its value
                       before the visit. The signed ratio is the restored objective less the objective of the side
                       without the visit, divided by the visited side's objective less it; the unsigned ratio is the
                       size of the restored jump over the size of the original.

The quantities, per episode, summarized over the episodes by the rules of analyze_refine.py, whose functions this
script uses: the median with its distribution-free interval, the quartiles and the extremes, beside the theory's value
and the rival's, with the facts of whether the interval contains each, and the three versions for the episodes that an
inclusion rule leaves out.
    the exponent of the median jump of re-timings, fitted over 2, 4, 8 and 16 steps per frame, and beside it the fit
        over all five step counts;
    the exponent of the median jump of the reset set, fitted over all five step counts;
    the median signed ratio over the restoring set at 16 steps per frame, over the restored replays that are not
        failures, and beside it the median unsigned ratio and the median unsigned ratio with each failure counted as
        1.
An episode enters a fit if the set has at least MIN_JUMPS_TO_ENTER jumps at every step count fitted, and the ratio if
the restoring set has at least that many jumps and some restored replay is not a failure.

At each step count the report gives, pooled over the episodes, each class's share of the number of jumps and of their
sum, with the visits split by the reset into a partition of four classes, and the number of curves whose largest jump
is of each class; the distribution of the change of the held value over all visits; the median jump of the visits
with a reset and no floor in bands of the remaining time; and the median jump of the visits with remaining time with
and without a reset, a description that the definition of a reset partly builds in.

OUTPUT_FOLDER receives four files, and the script refuses to overwrite any of them.
    mechanism_report.txt    the plain-text report.
    mechanism_episodes.csv  one row per episode and quantity, every episode included, with whether it enters, why not,
                            the counts and the medians at each step count, and the fit or the median ratio.
    mechanism_curves.csv    one row per episode and step count, with the number and the sum of the jumps of each
                            class of the partition, the class of the largest jump, the sizes of the three sets, and
                            the number of visits with remaining time and no reset.
    mechanism_held_change.csv
                            the change of the held value over all visits at each step count, at every hundredth, so
                            that the cut of a reset can be moved.

The exit status is 0 when the outputs are written and every check of consistency agrees. It is 3 when the outputs are
written but a check disagrees: the summary file against the file of jumps, or a reset that a single cut of the change
of the held value does not separate; the report lists where, and it must not be cited until the disagreement is
explained. It is 2 when the input is malformed, when an output file already exists, or when the arguments are wrong,
and then nothing is written.
"""
import argparse
import array
import csv
import hashlib
import importlib.util
import math
import pathlib
import struct
import sys

# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the place
# of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import episode_list  # noqa: E402

# The names of the input files and of their columns, as the program writes them.
JUMPS_FILE_NAME = "mechanism_jumps.csv"
SUMMARY_FILE_NAME = "mechanism_summary.csv"
COLUMN_EPISODE = "episode"
COLUMN_STEP_COUNT = "k"
COLUMN_INDEX = "index"
COLUMN_VALUE_LO = "value_lo"
COLUMN_VALUE_HI = "value_hi"
COLUMN_OBJECTIVE_LO = "objective_lo"
COLUMN_OBJECTIVE_HI = "objective_hi"
COLUMN_CLASS = "class"
COLUMN_DETAIL = "detail"
COLUMN_FIRST_STEP = "first_step"
COLUMN_VISIT_SIDE = "visit_side"
COLUMN_VISIT_STEPS = "visit_steps"
COLUMN_HELD_BEFORE = "held_before"
COLUMN_STORED_OUTPUT = "stored_output"
COLUMN_HELD_AFTER = "held_after"
COLUMN_HELD_CHANGE = "held_change"
COLUMN_RESET = "reset"
COLUMN_SIGN = "sign"
COLUMN_REMAINING_STEPS = "remaining_steps"
COLUMN_FLOOR_BINDS = "floor_binds"
COLUMN_RETIMING_KIND = "retiming_kind"
COLUMN_MOVED_STEPS = "moved_steps"
COLUMN_DEPARTING_REGIME = "departing_regime"
COLUMN_RESTORED_OBJECTIVE = "restored_objective"
JUMPS_COLUMNS = (COLUMN_EPISODE, COLUMN_STEP_COUNT, COLUMN_INDEX, COLUMN_VALUE_LO, COLUMN_VALUE_HI,
                 COLUMN_OBJECTIVE_LO, COLUMN_OBJECTIVE_HI, COLUMN_CLASS, COLUMN_DETAIL, COLUMN_FIRST_STEP,
                 COLUMN_VISIT_SIDE, COLUMN_VISIT_STEPS, COLUMN_HELD_BEFORE, COLUMN_STORED_OUTPUT, COLUMN_HELD_AFTER,
                 COLUMN_HELD_CHANGE, COLUMN_RESET, COLUMN_SIGN, COLUMN_REMAINING_STEPS, COLUMN_FLOOR_BINDS,
                 COLUMN_RETIMING_KIND, COLUMN_MOVED_STEPS, COLUMN_DEPARTING_REGIME, COLUMN_RESTORED_OBJECTIVE)
COLUMN_JUMPS = "jumps"
COLUMN_FAILURE_CHANGES = "failure_changes"
COLUMN_VISITS = "visits"
COLUMN_RETIMINGS = "retimings"
COLUMN_OTHERS = "others"
SUMMARY_COLUMNS = (COLUMN_EPISODE, COLUMN_STEP_COUNT, COLUMN_JUMPS, COLUMN_FAILURE_CHANGES, COLUMN_VISITS,
                   COLUMN_RETIMINGS, COLUMN_OTHERS)

CLASS_VISIT = "visit"
CLASS_RETIMING = "retiming"
CLASS_OTHER = "other"
CLASSES = (CLASS_VISIT, CLASS_RETIMING, CLASS_OTHER)
DETAILS = ("no_difference", "no_following", "shape", "sign", "frame")
SIDES = ("lo", "hi")
SIGN_OPPOSITE = "opposite"
SIGN_SAME = "same"
RETIMING_KINDS = ("entry", "exit")
REGIMES = ("emergency", "closing", "following", "free")

# The partition of the jumps into four classes, for the shares of step 7 of the design: the visits are split by the
# reset.
PART_RESET = "visit with a reset"
PART_NO_RESET = "visit without a reset"
PART_RETIMING = "re-timing"
PART_OTHER = "other"
PARTS = (PART_RESET, PART_NO_RESET, PART_RETIMING, PART_OTHER)
PART_COLUMNS = {PART_RESET: "visit_reset", PART_NO_RESET: "visit_no_reset", PART_RETIMING: "retiming",
                PART_OTHER: "other"}

# The largest single-precision number, the objective's value for failure.
LARGEST_SINGLE = struct.unpack("<f", bytes.fromhex("ffff7f7f"))[0]
# The text the program writes for a restored objective that is a failure: the largest single-precision number as the
# program prints it. The program's self-test checks the same text, and this script's test reads it as a failure.
PROGRAM_FAILURE_TEXT = "3.4028234663852886e+38"

REPORT_FILE_NAME = "mechanism_report.txt"
EPISODES_FILE_NAME = "mechanism_episodes.csv"
CURVES_FILE_NAME = "mechanism_curves.csv"
HELD_CHANGE_FILE_NAME = "mechanism_held_change.csv"
REFINE_SCRIPT = pathlib.Path(__file__).resolve().parent / "analyze_refine.py"

# The procedure. The episodes are those of the list of the run, which set_expected_episodes sets before any input is
# read. The frame rate of the episodes the program read is 10 frames per second; the step counts, the grid and the
# frames below are counted at this rate, and the program refuses an episode at any other rate.
EXPECTED_EPISODES = None
FRAME_RATE = 10
STEP_COUNTS = (1, 2, 4, 8, 16)
GRID_INTERVALS_PER_STEP = 8000

# Inclusion rule, flagged: an episode enters a fit if its set has at least 10 jumps at every step count fitted, and the
# ratio if the restoring set has at least 10 jumps. A set that empties as the step shrinks is a finding that this rule
# hides, so the numbers of episodes with no jump and with fewer than 10 are printed at every step count.
MIN_JUMPS_TO_ENTER = 10
# Inclusion rule: the re-timings are fitted over 2 to 16 steps per frame; the fit over all five is given beside it.
RETIMING_STEP_COUNTS = (2, 4, 8, 16)
RESET_STEP_COUNTS = STEP_COUNTS
# Inclusion rule, flagged: at least 1 s of remaining time, which is 10 frames, so 10 k sub-steps.
REMAINING_FRAMES = FRAME_RATE
# Inclusion rule: the restoring set is at 16 steps per frame, with visits of exactly one sub-step.
CAUSAL_STEP_COUNT = 16
CAUSAL_VISIT_STEPS = 1
# Convention: the bands of the remaining time in seconds, as the lower end of each band. A visit with no remaining time
# has a band of its own.
REMAINING_BANDS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
# Convention: the quantiles of the distribution of the change of the held value.
HELD_CHANGE_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)

# The quantities and their names in the outputs.
Q_RETIMING = "retiming_2_to_16"
Q_RETIMING_ALL = "retiming_1_to_16"
Q_RESET = "reset_set"
Q_RATIO_SIGNED = "ratio_signed"
Q_RATIO = "ratio"
Q_RATIO_FAILED_AT_ONE = "ratio_failures_at_1"
QUANTITIES = (Q_RETIMING, Q_RETIMING_ALL, Q_RESET, Q_RATIO_SIGNED, Q_RATIO, Q_RATIO_FAILED_AT_ONE)


class InputError(Exception):
    """The input is malformed, or an output file already exists."""


ar = None


def load_refine_script():
    """Loads analyze_refine.py from its path, without writing a cache of compiled code into its folder, and keeps it as
    ar."""
    global ar
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("analyze_refine", REFINE_SCRIPT)
    if spec is None or spec.loader is None:
        raise InputError(f"cannot load {REFINE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ar = module
    return module


def patterns():
    """The theory's value, the rival's value and its mechanism, and the standing of each quantity, as the table of
    patterns gives them."""
    pattern = ar.Pattern
    return {
        Q_RETIMING: pattern(-1.0, 0.0, "the jumps do not shrink", "implied"),
        Q_RETIMING_ALL: pattern(None, None, None, "reading; at one step per frame every moved step lies in another "
                                                  "frame, where the leader's acceleration changes too"),
        Q_RESET: pattern(0.0, -1.0, "the reset changes nothing, so the jump shrinks as a re-timing's does",
                         "reading; the selection of these visits builds part of the value in"),
        Q_RATIO_SIGNED: pattern(0.0, 1.0, "the reset does not cause the jump", "implied"),
        Q_RATIO: pattern(None, None, None, "reading; the unsigned ratio, never below 0, beside the signed one"),
        Q_RATIO_FAILED_AT_ONE: pattern(None, None, None, "reading; a failure of the restored replay counted as a "
                                                         "ratio of 1"),
    }


# The quantities whose interval a statement rests on. All are on the SUMO formulation along cc4 in the main
# computation, on the episodes of the run.
NAMED_QUANTITIES = (Q_RETIMING, Q_RATIO_SIGNED)


# ---------------------------------------------------------------------------------------------------------------------
# Reading the input
# ---------------------------------------------------------------------------------------------------------------------

def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def set_expected_episodes(ids):
    """Sets the identifiers of the episodes that the input must hold, from the list of the run. Every function that
    reads or checks an input uses them, so this is called before any input is read."""
    global EXPECTED_EPISODES
    EXPECTED_EPISODES = tuple(ids)


def read_table(path, required_columns):
    """Yields (line number, dictionary of the required columns) for each row of a comma-separated file."""
    if not path.is_file():
        raise InputError(f"the input file {path} does not exist")
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                raise InputError(f"{path} is empty; it has no header row")
            header = [name.strip() for name in header]
            missing = [name for name in required_columns if name not in header]
            if missing:
                raise InputError(f"{path} lacks the column(s) {', '.join(missing)}; its header is {header}")
            if len(set(header)) != len(header):
                raise InputError(f"{path} repeats a column name in its header {header}")
            positions = {name: header.index(name) for name in required_columns}
            for row in reader:
                line = reader.line_num
                if not row or all(not cell.strip() for cell in row):
                    raise InputError(f"{path} line {line} is empty")
                if len(row) != len(header):
                    raise InputError(f"{path} line {line} has {len(row)} fields, but the header has {len(header)}")
                yield line, {name: row[position].strip() for name, position in positions.items()}
    except UnicodeDecodeError as error:
        raise InputError(f"{path} is not text in UTF-8 or ASCII: {error}") from None
    except csv.Error as error:
        raise InputError(f"{path} is not a valid comma-separated file: {error}") from None


def parse_int(text, what, where, minimum=None):
    try:
        value = int(text)
    except ValueError:
        raise InputError(f"{where}: the {what} {text!r} is not an integer") from None
    if minimum is not None and value < minimum:
        raise InputError(f"{where}: the {what} {value} is below {minimum}")
    return value


def parse_float(text, what, where):
    try:
        return float(text)
    except ValueError:
        raise InputError(f"{where}: the {what} {text!r} is not a number") from None


def parse_choice(text, choices, what, where):
    if text not in choices:
        raise InputError(f"{where}: the {what} {text!r} is not one of {', '.join(choices)}")
    return text


def parse_flag(text, what, where):
    return parse_choice(text, ("0", "1"), what, where) == "1"


def to_single(value):
    """Rounds a double to the nearest single-precision number, as a C++ cast from double to float does."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def is_failure(objective):
    """True for the objective's value for failure, as the programs define it: not finite, or the largest."""
    return not (-LARGEST_SINGLE <= objective < LARGEST_SINGLE)


def parse_key(row, where):
    episode = parse_int(row[COLUMN_EPISODE], "episode", where)
    k = parse_int(row[COLUMN_STEP_COUNT], "step count", where)
    if episode not in EXPECTED_EPISODES:
        raise InputError(f"{where}: the episode {episode} is not one of the {len(EXPECTED_EPISODES)} listed episodes")
    if k not in STEP_COUNTS:
        raise InputError(f"{where}: the step count {k} is not one of {STEP_COUNTS}")
    return episode, k


def require_empty(row, columns, where, why):
    filled = [name for name in columns if row[name] != ""]
    if filled:
        raise InputError(f"{where}: the column(s) {', '.join(filled)} must be empty {why}")


VISIT_COLUMNS = (COLUMN_VISIT_SIDE, COLUMN_VISIT_STEPS, COLUMN_HELD_BEFORE, COLUMN_STORED_OUTPUT, COLUMN_HELD_AFTER,
                 COLUMN_HELD_CHANGE, COLUMN_RESET, COLUMN_SIGN, COLUMN_REMAINING_STEPS, COLUMN_FLOOR_BINDS)
RETIMING_COLUMNS = (COLUMN_RETIMING_KIND, COLUMN_MOVED_STEPS, COLUMN_DEPARTING_REGIME)


def parse_visit(row, k, where):
    visit = {
        "side": parse_choice(row[COLUMN_VISIT_SIDE], SIDES, "side of the visit", where),
        "steps": parse_int(row[COLUMN_VISIT_STEPS], "length of the visit", where, minimum=1),
        "held_before": parse_float(row[COLUMN_HELD_BEFORE], "held value before", where),
        "stored": parse_float(row[COLUMN_STORED_OUTPUT], "stored output", where),
        "held_after": parse_float(row[COLUMN_HELD_AFTER], "held value after", where),
        "held_change": parse_float(row[COLUMN_HELD_CHANGE], "held-value change", where),
        "reset": parse_flag(row[COLUMN_RESET], "reset flag", where),
        "opposite": parse_choice(row[COLUMN_SIGN], (SIGN_OPPOSITE, SIGN_SAME), "sign", where) == SIGN_OPPOSITE,
        "remaining_steps": parse_int(row[COLUMN_REMAINING_STEPS], "remaining steps", where, minimum=0),
        "floor_binds": parse_flag(row[COLUMN_FLOOR_BINDS], "floor flag", where),
    }
    if visit["steps"] > k:
        raise InputError(f"{where}: a visit of {visit['steps']} steps lasts more than one frame at k {k}")
    # The held values are single-precision numbers, so their difference is exact in double precision.
    if visit["held_change"] != abs(visit["held_after"] - visit["held_before"]):
        raise InputError(f"{where}: the held-value change {visit['held_change']} is not the difference of "
                         f"{visit['held_after']} and {visit['held_before']}")
    return visit


def parse_jump(row, where):
    """Parses one row of the file of jumps into a dictionary, and checks every cell the row's class needs."""
    episode, k = parse_key(row, where)
    index = parse_int(row[COLUMN_INDEX], "index", where, minimum=1)
    if index > GRID_INTERVALS_PER_STEP * k:
        raise InputError(f"{where}: the index {index} is beyond the grid of {GRID_INTERVALS_PER_STEP * k} intervals")
    parse_float(row[COLUMN_VALUE_LO], "lower value", where)
    parse_float(row[COLUMN_VALUE_HI], "upper value", where)
    lo = to_single(parse_float(row[COLUMN_OBJECTIVE_LO], "lower objective", where))
    hi = to_single(parse_float(row[COLUMN_OBJECTIVE_HI], "upper objective", where))
    if is_failure(lo) or is_failure(hi) or lo == hi:
        raise InputError(f"{where}: the objectives {lo} and {hi} do not form a jump")
    jump = {"episode": episode, "k": k, "index": index, "objective_lo": lo, "objective_hi": hi, "size": abs(hi - lo),
            "class": parse_choice(row[COLUMN_CLASS], CLASSES, "class", where), "detail": row[COLUMN_DETAIL],
            "visit": None, "retiming": None, "restored": None}
    if jump["class"] == CLASS_OTHER:
        parse_choice(jump["detail"], DETAILS, "detail", where)
    else:
        require_empty(row, (COLUMN_DETAIL,), where, "for a visit and for a re-timing")
    if jump["detail"] != "no_difference":
        parse_int(row[COLUMN_FIRST_STEP], "first step", where, minimum=0)
    if jump["class"] == CLASS_VISIT:
        jump["visit"] = parse_visit(row, k, where)
    else:
        require_empty(row, VISIT_COLUMNS, where, "for a jump that is not a visit")
    if jump["class"] == CLASS_RETIMING:
        jump["retiming"] = {
            "kind": parse_choice(row[COLUMN_RETIMING_KIND], RETIMING_KINDS, "kind of re-timing", where),
            "moved_steps": parse_int(row[COLUMN_MOVED_STEPS], "moved steps", where, minimum=1),
            "departing": parse_choice(row[COLUMN_DEPARTING_REGIME], REGIMES, "departing regime", where),
        }
    else:
        require_empty(row, RETIMING_COLUMNS, where, "for a jump that is not a re-timing")
    if in_causal_set(jump):
        jump["restored"] = to_single(parse_float(row[COLUMN_RESTORED_OBJECTIVE], "restored objective", where))
    else:
        require_empty(row, (COLUMN_RESTORED_OBJECTIVE,), where, "for a jump outside the restoring set")
    return jump


def read_summary(path):
    """Returns {(episode, k): dictionary of the five counts}. Every episode and step count must appear once."""
    summary = {}
    for line, row in read_table(path, SUMMARY_COLUMNS):
        where = f"{path} line {line}"
        key = parse_key(row, where)
        if key in summary:
            raise InputError(f"{where}: episode {key[0]} at k {key[1]} appears twice")
        summary[key] = {name: parse_int(row[name], name, where, minimum=0) for name in SUMMARY_COLUMNS[2:]}
    missing = [(e, k) for e in EXPECTED_EPISODES for k in STEP_COUNTS if (e, k) not in summary]
    if missing:
        raise InputError(f"{path} lacks {len(missing)} of the {len(EXPECTED_EPISODES) * len(STEP_COUNTS)} curves, "
                         f"the first being episode {missing[0][0]} at k {missing[0][1]}")
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# The sets of jumps
# ---------------------------------------------------------------------------------------------------------------------

def is_retiming(jump):
    return jump["class"] == CLASS_RETIMING


def in_reset_set(jump):
    """The reset set: a visit with a reset, at least 1 s of remaining time, and no floor in the remaining time."""
    visit = jump["visit"]
    return (visit is not None and visit["reset"] and visit["remaining_steps"] >= REMAINING_FRAMES * jump["k"]
            and not visit["floor_binds"])


def in_causal_set(jump):
    """The restoring set: the reset set at 16 steps per frame, with a visit of exactly one step."""
    return jump["k"] == CAUSAL_STEP_COUNT and in_reset_set(jump) and jump["visit"]["steps"] == CAUSAL_VISIT_STEPS


def part_of(jump):
    """The class of a jump in the partition of four."""
    if jump["class"] == CLASS_VISIT:
        return PART_RESET if jump["visit"]["reset"] else PART_NO_RESET
    return PART_RETIMING if jump["class"] == CLASS_RETIMING else PART_OTHER


def restored_ratio(jump):
    """The signed and the unsigned ratio of the restored jump to the original jump, or None when the restored objective
    is a failure. The signed ratio is the restored objective less the objective of the side without the visit, over the
    visited side's objective less it: 0 when the restoring removes the jump, 1 when it changes nothing, and below 0 or
    above 1 when it overshoots. The unsigned ratio is the size of the restored jump over the size of the original."""
    if is_failure(jump["restored"]):
        return None
    visited_hi = jump["visit"]["side"] == "hi"
    stay = jump["objective_lo"] if visited_hi else jump["objective_hi"]
    visited = jump["objective_hi"] if visited_hi else jump["objective_lo"]
    return (jump["restored"] - stay) / (visited - stay), abs(jump["restored"] - stay) / jump["size"]


def remaining_band(jump):
    """The index of the band of the remaining time of a visit, with -1 for a visit with no remaining time."""
    steps = jump["visit"]["remaining_steps"]
    if steps == 0:
        return -1
    seconds = steps / (FRAME_RATE * jump["k"])
    return max(i for i, low in enumerate(REMAINING_BANDS) if seconds >= low)


# ---------------------------------------------------------------------------------------------------------------------
# The reduction of each curve, and of each step count over the episodes
# ---------------------------------------------------------------------------------------------------------------------

def median_of(values):
    """The median, taken as the mean of the two middle values when the count is even, or None for no value."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    middle = n // 2
    if n % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def reduce_curve(rows):
    """The few numbers that the analysis keeps of one curve, from its jumps."""
    sizes = {part: [j["size"] for j in rows if part_of(j) == part] for part in PARTS}
    largest = None
    for j in rows:
        if largest is None or j["size"] > largest[0]:
            largest = (j["size"], part_of(j))
    retimings = [j["size"] for j in rows if is_retiming(j)]
    reset_set = [j["size"] for j in rows if in_reset_set(j)]
    restoring = [j for j in rows if j["restored"] is not None]
    no_reset = [j["size"] for j in rows if has_remaining_time(j) and not j["visit"]["reset"]]
    return {"jumps": len(rows),
            "classes": {c: sum(1 for j in rows if j["class"] == c) for c in CLASSES},
            "part_counts": {part: len(sizes[part]) for part in PARTS},
            "part_sums": {part: math.fsum(sizes[part]) for part in PARTS},
            "largest": None if largest is None else largest[1],
            "retimings": len(retimings), "retiming_median": median_of(retimings),
            "reset_set": len(reset_set), "reset_median": median_of(reset_set),
            "no_reset": len(no_reset), "no_reset_median": median_of(no_reset),
            "restoring": len(restoring), "restoring_median": median_of(j["size"] for j in restoring),
            "ratios": [restored_ratio(j) for j in restoring]}


def has_remaining_time(jump):
    """True for a visit with some time left in the stay after it, which the readings on the reset use."""
    return jump["visit"] is not None and jump["visit"]["remaining_steps"] > 0


class Pooled:
    """The numbers of one step count pooled over the episodes, gathered one jump at a time. The changes of the held
    value and the jumps by band are kept in arrays of doubles, eight bytes each."""

    def __init__(self):
        self.counts = {}
        self.details = {d: 0 for d in DETAILS}
        self.held_changes = array.array("d")
        self.held_zero = 0
        self.resets = 0
        self.largest_no_reset = None
        self.smallest_reset = None
        self.bands = {band: array.array("d") for band in range(-1, len(REMAINING_BANDS))}
        self.retiming_sizes = array.array("d")
        self.no_reset_sizes = array.array("d")
        self.reset_staying_sizes = array.array("d")

    def bump(self, name, by=1):
        self.counts[name] = self.counts.get(name, 0) + by

    def add(self, j):
        if j["class"] == CLASS_OTHER:
            self.details[j["detail"]] += 1
        if j["class"] == CLASS_RETIMING:
            self.retiming_sizes.append(j["size"])
            self.bump("retimings_entry", j["retiming"]["kind"] == "entry")
            self.bump("retimings_one_step", j["retiming"]["moved_steps"] == 1)
        if j["visit"] is not None:
            self.add_visit(j)

    def add_visit(self, j):
        v = j["visit"]
        change = v["held_change"]
        self.held_changes.append(change)
        self.held_zero += change == 0
        self.resets += v["reset"]
        if v["reset"]:
            self.smallest_reset = change if self.smallest_reset is None else min(self.smallest_reset, change)
        else:
            self.largest_no_reset = change if self.largest_no_reset is None else max(self.largest_no_reset, change)
        self.bump("visits")
        self.bump("visits_one_step", v["steps"] == 1)
        self.bump("visits_no_remaining", v["remaining_steps"] == 0)
        self.bump("visits_long_remaining", v["remaining_steps"] >= REMAINING_FRAMES * j["k"])
        self.bump("visits_floor", v["floor_binds"])
        staying = v["remaining_steps"] > 0
        self.bump("visits_with_remaining", staying)
        self.bump("resets_with_remaining", staying and v["reset"])
        self.bump("resets_with_remaining_opposite", staying and v["reset"] and v["opposite"])
        long_reset = v["reset"] and v["remaining_steps"] >= REMAINING_FRAMES * j["k"]
        self.bump("long_resets", long_reset)
        self.bump("long_resets_floor", long_reset and v["floor_binds"])
        self.bump("reset_set_opposite", in_reset_set(j) and v["opposite"])
        if v["reset"] and not v["floor_binds"]:
            self.bands[remaining_band(j)].append(j["size"])
        if staying:
            (self.reset_staying_sizes if v["reset"] else self.no_reset_sizes).append(j["size"])


def read_jumps(path):
    """Reads the file of jumps one row at a time. Returns ({(episode, k): reduction of the curve}, {k: Pooled}), with
    every listed episode and step count in the first. The rows of one curve must be consecutive and in increasing order
    of index."""
    curves = {}
    pooled = {k: Pooled() for k in STEP_COUNTS}
    key, rows = None, []
    for line, row in read_table(path, JUMPS_COLUMNS):
        where = f"{path} line {line}"
        jump = parse_jump(row, where)
        this = (jump["episode"], jump["k"])
        if this != key:
            if key is not None:
                curves[key] = reduce_curve(rows)
            if this in curves:
                raise InputError(f"{where}: the rows of episode {this[0]} at k {this[1]} are not consecutive")
            key, rows = this, []
        elif jump["index"] <= rows[-1]["index"]:
            raise InputError(f"{where}: the index {jump['index']} does not follow {rows[-1]['index']}")
        rows.append(jump)
        pooled[jump["k"]].add(jump)
    if key is not None:
        curves[key] = reduce_curve(rows)
    empty = reduce_curve([])
    return {(e, k): curves.get((e, k), empty) for e in EXPECTED_EPISODES for k in STEP_COUNTS}, pooled


# ---------------------------------------------------------------------------------------------------------------------
# The quantities per episode
# ---------------------------------------------------------------------------------------------------------------------

def fit_power_law(step_counts, values):
    """Fits log S = a + b log k by least squares over the step counts given, for positive values S in their order, as
    analyze_refine.py fits over all five. Returns the slope b, the exponent from the ends, the ratios between
    consecutive step counts, the largest absolute residual in natural logarithms, and whether it exceeds the refinement
    test's mark, log 1.5."""
    xs = [math.log(k) for k in step_counts]
    ys = [math.log(value) for value in values]
    x_mean = math.fsum(xs) / len(xs)
    y_mean = math.fsum(ys) / len(ys)
    sxx = math.fsum((x - x_mean) ** 2 for x in xs)
    sxy = math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    largest_residual = max(abs(y - (intercept + slope * x)) for x, y in zip(xs, ys))
    ends = math.log(values[-1] / values[0]) / math.log(step_counts[-1] / step_counts[0])
    ratios = [later / earlier for earlier, later in zip(values, values[1:])]
    return {"slope": slope, "ends": ends, "ratios": ratios, "largest_residual": largest_residual,
            "flagged": largest_residual > ar.RESIDUAL_FLAG}


def fit_row(curves, episode, step_counts, count_name, median_name):
    """One episode's fit of the median jump of a set over the step counts given, or the reason it is left out."""
    counts = {k: curves[(episode, k)][count_name] for k in STEP_COUNTS}
    medians = {k: curves[(episode, k)][median_name] for k in STEP_COUNTS}
    short = [k for k in step_counts if counts[k] < MIN_JUMPS_TO_ENTER]
    row = {"episode": episode, "counts": counts, "medians": medians, "fit": None, "value": None, "reason": None}
    if short:
        row["reason"] = (f"fewer than {MIN_JUMPS_TO_ENTER} jumps at "
                         + ", ".join(f"k {k} ({counts[k]})" for k in short))
        return row
    row["fit"] = fit_power_law(step_counts, [medians[k] for k in step_counts])
    row["value"] = row["fit"]["slope"]
    return row


def ratio_rows(curves, episode):
    """One episode's median signed ratio and median unsigned ratio over the restoring set without the failures, and its
    median unsigned ratio with each failure counted as 1."""
    curve = curves[(episode, CAUSAL_STEP_COUNT)]
    ratios = curve["ratios"]
    good = [r for r in ratios if r is not None]
    failed = len(ratios) - len(good)
    counts = {k: (len(ratios) if k == CAUSAL_STEP_COUNT else None) for k in STEP_COUNTS}
    medians = {k: (curve["restoring_median"] if k == CAUSAL_STEP_COUNT else None) for k in STEP_COUNTS}
    base = {"episode": episode, "counts": counts, "medians": medians, "fit": None, "failed": failed}
    signed = dict(base, value=None, reason=None, ratios=[r[0] for r in good])
    without = dict(base, value=None, reason=None, ratios=[r[1] for r in good])
    with_one = dict(base, value=None, reason=None, ratios=[r[1] for r in good])
    if len(ratios) < MIN_JUMPS_TO_ENTER:
        reason = f"fewer than {MIN_JUMPS_TO_ENTER} jumps in the restoring set ({len(ratios)})"
        signed["reason"] = without["reason"] = with_one["reason"] = reason
    else:
        with_one["value"] = median_of([r[1] for r in good] + [1.0] * failed)
        if good:
            signed["value"] = median_of(r[0] for r in good)
            without["value"] = median_of(r[1] for r in good)
        else:
            signed["reason"] = without["reason"] = f"every one of the {len(ratios)} restored replays is a failure"
    return signed, without, with_one


def per_episode(curves):
    """The rows of each quantity, one per episode of the run."""
    rows = {q: [] for q in QUANTITIES}
    for e in EXPECTED_EPISODES:
        rows[Q_RETIMING].append(fit_row(curves, e, RETIMING_STEP_COUNTS, "retimings", "retiming_median"))
        rows[Q_RETIMING_ALL].append(fit_row(curves, e, STEP_COUNTS, "retimings", "retiming_median"))
        rows[Q_RESET].append(fit_row(curves, e, RESET_STEP_COUNTS, "reset_set", "reset_median"))
        signed, without, with_one = ratio_rows(curves, e)
        rows[Q_RATIO_SIGNED].append(signed)
        rows[Q_RATIO].append(without)
        rows[Q_RATIO_FAILED_AT_ONE].append(with_one)
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# The checks of consistency
# ---------------------------------------------------------------------------------------------------------------------

def recount(curves, summary):
    """The places where the summary file disagrees with the file of jumps. Both files hold only listed episodes at the
    five step counts, which the readers check, and the summary file holds every one of them."""
    disagreements = []
    for key in sorted(summary):
        curve = curves[key]
        found = {COLUMN_JUMPS: curve["jumps"], COLUMN_VISITS: curve["classes"][CLASS_VISIT],
                 COLUMN_RETIMINGS: curve["classes"][CLASS_RETIMING], COLUMN_OTHERS: curve["classes"][CLASS_OTHER]}
        for name, count in found.items():
            if summary[key][name] != count:
                disagreements.append(f"episode {key[0]} at k {key[1]}: the summary file gives {summary[key][name]} "
                                     f"{name}, and the file of jumps has {count}")
    return disagreements


def reset_cut(pooled):
    """The places where no single cut of the change of the held value separates the visits with a reset from those
    without, as the program's rule, a change of at least cc7, must."""
    problems = []
    for k in STEP_COUNTS:
        p = pooled[k]
        if p.largest_no_reset is not None and p.smallest_reset is not None and p.largest_no_reset >= p.smallest_reset:
            problems.append(f"k {k}: a visit without a reset has a change of the held value of {p.largest_no_reset!r}, "
                            f"and a visit with a reset one of {p.smallest_reset!r}")
    return problems


def analyze(curves, pooled, summary):
    return {"curves": curves, "pooled": pooled, "rows": per_episode(curves),
            "problems": recount(curves, summary) + reset_cut(pooled), "summary": summary}


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------

def plain(value, digits=4):
    if value is None:
        return "none"
    return f"{value:.{digits}g}"


def share(part, whole):
    if whole == 0:
        return f"{part} of 0"
    return f"{part} of {whole} ({100.0 * part / whole:.1f} percent)"


def pattern_text(pattern):
    """The theory's value, the rival's value with its mechanism where the table names one, and the standing."""
    theory = "none" if pattern.theory is None else f"{pattern.theory:g}"
    if pattern.rival is None:
        rival = "none"
    elif pattern.mechanism is None:
        rival = f"{pattern.rival:g}; the table names no mechanism"
    else:
        rival = f"{pattern.rival:g}, if {pattern.mechanism}"
    return f"the theory's value {theory}; the rival's value {rival}; standing: {pattern.standing}"


def summary_lines(report, values, n_total, pattern, named):
    """The summary of a quantity over the episodes that enter, with the facts of its pattern and the bound from the
    episodes left out."""
    result = ar.summarize(values, n_total)
    report.add("    " + pattern_text(pattern) + ("; the interval named in advance" if named else ""))
    report.summary(result, None)
    if pattern.theory is None and pattern.rival is None:
        return result
    if result["n"]:
        report.add("    " + ar.facts_text(result["interval"], pattern))
    bound = ar.bound_of(result) if result["left_out"] else None
    if bound is not None:
        report.add("    " + ar.facts_text(bound, pattern, "the bound"))
    return result


def entry_lines(report, rows, step_counts, count_name):
    """The numbers of episodes with no jump and with fewer than the rule's number at each step count, and the episodes
    left out with the numbers the rule saw."""
    if count_name is not None:
        for k in step_counts:
            counts = [row["counts"][k] for row in rows]
            report.add(f"    at k {k}: {sum(1 for c in counts if c == 0)} episodes with no jump of the set, "
                       f"{sum(1 for c in counts if c < MIN_JUMPS_TO_ENTER)} with fewer than {MIN_JUMPS_TO_ENTER}; "
                       f"{sum(counts)} jumps of the set in all")
    left_out = [row for row in rows if row["value"] is None]
    report.add(f"    episodes left out: {len(left_out)} of {len(rows)}")
    for row in left_out:
        report.add(f"      episode {row['episode']}: {row['reason']}")


def fit_quantity_lines(report, rows, quantity, step_counts, table, n_total):
    entering = [row for row in rows if row["value"] is not None]
    summary_lines(report, [row["value"] for row in entering], n_total, table[quantity], quantity in NAMED_QUANTITIES)
    report.add("    the exponent from the ends, over the episodes that enter:")
    report.summary(ar.summarize([row["fit"]["ends"] for row in entering], n_total), None, indent=6)
    marked = sum(1 for row in entering if row["fit"]["flagged"])
    report.add(f"    fits marked because their largest residual exceeds log 1.5, a convention that removes nothing: "
               f"{marked} of {len(entering)}")
    for k in step_counts:
        report.add(f"    at k {k}, the median of each episode's median jump: "
                   + lost_medians_text([row["medians"][k] for row in entering], len(rows) - len(entering)))
    entry_lines(report, rows, step_counts, "counts")


def lost_medians_text(values, left_out):
    """The median of the values of the episodes that enter, and the medians with the episodes left out placed below
    all others and above all others, as the rule for lost episodes asks."""
    if not values:
        return f"none, since none of the {left_out} episodes enters"
    text = f"{plain(median_of(values))} nats over the {len(values)} episodes that enter"
    if not left_out:
        return text
    below = sorted([-math.inf] * left_out + list(values))
    above = sorted(list(values) + [math.inf] * left_out)
    return (text + f"; with the {left_out} left out placed below all others {plain_or_end(rank_median(below))}, "
            f"placed above all others {plain_or_end(rank_median(above))}")


def rank_median(ordered):
    """The median of sorted values that may hold infinities: the middle value, or the mean of the two middle values
    when the count is even and neither is infinite, else the lower of the two."""
    n = len(ordered)
    low, high = ordered[(n - 1) // 2], ordered[n // 2]
    if math.isinf(low) or math.isinf(high):
        return low if math.isinf(low) else high
    return (low + high) / 2


def plain_or_end(value):
    if value == math.inf:
        return "above all"
    if value == -math.inf:
        return "below all"
    return plain(value)


def ratio_lines(report, analysis, table, n_total):
    rows = analysis["rows"]
    without = rows[Q_RATIO]
    with_one = rows[Q_RATIO_FAILED_AT_ONE]
    signed = rows[Q_RATIO_SIGNED]
    report.add("", f"== The ratio of the restored jump to the original jump, at k {CAUSAL_STEP_COUNT}",
               f"  The restoring set: the reset set at k {CAUSAL_STEP_COUNT} with visits of exactly "
               f"{CAUSAL_VISIT_STEPS} sub-step. An episode enters if its set has at least {MIN_JUMPS_TO_ENTER} jumps "
               "and some restored replay is not a failure.",
               "  The signed ratio, the restored objective less the side without the visit over the visited side less "
               "it, 0 when the restoring removes the jump and 1 when it changes nothing; the median over the restored "
               "replays that are not failures:")
    summary_lines(report, [row["value"] for row in signed if row["value"] is not None], n_total,
                  table[Q_RATIO_SIGNED], True)
    entry_lines(report, signed, (), None)
    report.add("  Beside it, the unsigned ratio, the size of the restored jump over the size of the original, which is "
               "never below 0, over the same replays:")
    summary_lines(report, [row["value"] for row in without if row["value"] is not None], n_total, table[Q_RATIO],
                  False)
    report.add("  Beside it, the median with each failure counted as a ratio of 1:")
    summary_lines(report, [row["value"] for row in with_one if row["value"] is not None], n_total,
                  table[Q_RATIO_FAILED_AT_ONE], False)
    entering = [row for row in without if row["value"] is not None]
    ratios = sorted(r for row in entering for r in row["ratios"])
    failed = sum(row["failed"] for row in entering)
    every = sum(len(analysis["curves"][(e, CAUSAL_STEP_COUNT)]["ratios"]) for e in EXPECTED_EPISODES)
    every_failed = sum(row["failed"] for row in with_one)
    good_counts = [len(row["ratios"]) for row in entering]
    report.add(f"  The restoring set of every episode: {every} jumps, of which {every_failed} restored replays are "
               f"failures. In the {len(entering)} episodes that enter the first median: {len(ratios) + failed} "
               f"replays, of which {failed} are failures and are left out of it.",
               f"  Of these {len(entering)} episodes, {sum(1 for n in good_counts if n < MIN_JUMPS_TO_ENTER)} have "
               f"fewer than {MIN_JUMPS_TO_ENTER} ratios that are not failures; the smallest number is "
               f"{min(good_counts) if good_counts else 'none'}.",
               f"  Of the {len(ratios)} unsigned ratios of these episodes, exactly 0: "
               f"{share(sum(1 for r in ratios if r == 0), len(ratios))}; their quantiles 0.05, 0.25, 0.5, 0.75 and "
               f"0.95, a description over the episodes that enter: {quantiles_text(ratios)}")


def quantiles_text(ordered):
    """The quantiles of HELD_CHANGE_QUANTILES of sorted values, each taken as the value at rank ceil(q n), so that
    every printed number is one of the values."""
    if not ordered:
        return "none"
    n = len(ordered)
    return ", ".join(plain(ordered[max(math.ceil(q * n), 1) - 1]) for q in HELD_CHANGE_QUANTILES)


def class_lines(report, analysis):
    """Step 7 of the design: each class's share of the number and of the sum of the jumps, and the class of the
    largest jump of each curve, at each step count, pooled over the episodes."""
    curves = analysis["curves"]
    report.add("", "== The classes at each step count, pooled over the episodes",
               "  The visits are split by the reset, so the four classes are a partition and their shares add up to "
               "the whole. A tie for the largest jump of a curve goes to the jump of the smaller index.")
    for k in STEP_COUNTS:
        mine = [curves[(e, k)] for e in EXPECTED_EPISODES]
        n = sum(c["jumps"] for c in mine)
        total = math.fsum(c["part_sums"][part] for c in mine for part in PARTS)
        report.add(f"  k {k}: {n} jumps, their sum {plain(total, 6)} nats; changes to or from a failure, which are not "
                   f"jumps: {sum(analysis['summary'][(e, k)][COLUMN_FAILURE_CHANGES] for e in EXPECTED_EPISODES)}")
        for part in PARTS:
            count = sum(c["part_counts"][part] for c in mine)
            part_sum = math.fsum(c["part_sums"][part] for c in mine)
            largest = sum(1 for c in mine if c["largest"] == part)
            sum_share = f"{100.0 * part_sum / total:.1f} percent" if total > 0 else "none"
            report.add(f"    {part}: {share(count, n)} of the number; {sum_share} of the sum; the largest jump of "
                       f"{largest} of {len(mine)} curves")
        report.add(f"    curves with no jump: {sum(1 for c in mine if c['largest'] is None)}")
        if k == CAUSAL_STEP_COUNT:
            report.add(f"    the restoring set: {sum(c['restoring'] for c in mine)} jumps")
        details = analysis["pooled"][k].details
        report.add("    the class other by reason: " + ", ".join(f"{d} {details[d]}" for d in DETAILS))


def held_change_lines(report, analysis):
    report.add("", "== The change of the held value over all visits, pooled over the episodes",
               "  A visit has a reset if the change is at least cc7, whose value is in the program's record; the "
               "largest change without a reset and the smallest with one bracket it. The quantiles are taken as "
               f"values at rank ceil(q n), a convention. {HELD_CHANGE_FILE_NAME} gives the quantiles at every "
               "hundredth.")
    for k in STEP_COUNTS:
        p = analysis["pooled"][k]
        changes = sorted(p.held_changes)
        report.add(f"  k {k}: {len(changes)} visits; change exactly 0 on {share(p.held_zero, len(changes))}; "
                   f"quantiles 0.05, 0.25, 0.5, 0.75 and 0.95: {quantiles_text(changes)}; largest change without a "
                   f"reset {plain(p.largest_no_reset, 6)}, smallest with one {plain(p.smallest_reset, 6)}")


def band_name(band):
    if band == -1:
        return "no remaining time"
    low = REMAINING_BANDS[band]
    if band == 0:
        return f"above 0 s and below {REMAINING_BANDS[1]:g} s"
    if band + 1 < len(REMAINING_BANDS):
        return f"from {low:g} s to below {REMAINING_BANDS[band + 1]:g} s"
    return f"{low:g} s or more"


def median_nats(sizes):
    """The median of sizes in nats, or none when there is no size."""
    return "none" if len(sizes) == 0 else f"{plain(median_of(sizes))} nats"


def band_text(sizes):
    if not sizes:
        return "no visit"
    return f"{len(sizes)} visits, median {plain(median_of(sizes))} nats"


def band_lines(report, analysis):
    report.add("", "== The median jump of the visits with a reset and no floor, by the remaining time",
               "  The bands are a convention. The reset set takes the visits with at least "
               f"{REMAINING_FRAMES / FRAME_RATE:g} s.")
    for k in STEP_COUNTS:
        bands = analysis["pooled"][k].bands
        report.add(f"  k {k}: " + "; ".join(f"{band_name(b)}: {band_text(bands[b])}" for b in sorted(bands)))


def reading_lines(report, analysis):
    """The readings on the visits and the re-timings, pooled over the episodes."""
    report.add("", "== Readings on the visits and the re-timings, pooled over the episodes",
               "  A visit with no remaining time is a regime change that moves by one sub-step; the readings on the "
               "reset and its sign use only the visits with some remaining time.")
    for k in STEP_COUNTS:
        p = analysis["pooled"][k]
        c = p.counts
        visits = c.get("visits", 0)
        staying = c.get("visits_with_remaining", 0)
        resets = c.get("resets_with_remaining", 0)
        opposite = c.get("resets_with_remaining_opposite", 0)
        reset_set = sum(analysis["curves"][(e, k)]["reset_set"] for e in EXPECTED_EPISODES)
        retimings = len(p.retiming_sizes)
        no_reset_medians = [analysis["curves"][(e, k)]["no_reset_median"] for e in EXPECTED_EPISODES]
        no_reset_entering = [m for m in no_reset_medians if m is not None]
        report.add(f"  k {k}: {visits} visits; of one sub-step {share(c.get('visits_one_step', 0), visits)}; with no "
                   f"remaining time {share(c.get('visits_no_remaining', 0), visits)}; with at least 1 s of it "
                   f"{share(c.get('visits_long_remaining', 0), visits)}; with a floor in it "
                   f"{share(c.get('visits_floor', 0), visits)}",
                   f"    visits with remaining time that have a reset: {share(resets, staying)}; of those, opposite "
                   f"sign {share(opposite, resets)}, same sign {share(resets - opposite, resets)}; median jump "
                   f"{median_nats(p.reset_staying_sizes)}",
                   f"    visits with remaining time that have no reset, a description that the definition of a reset "
                   f"partly builds in: {len(p.no_reset_sizes)}, median jump {median_nats(p.no_reset_sizes)}; "
                   "the median of each episode's median, over the episodes with such a visit: "
                   + lost_medians_text(no_reset_entering, len(no_reset_medians) - len(no_reset_entering)),
                   f"    visits with a reset and at least 1 s of remaining time left out of the reset set by the "
                   f"floor: {share(c.get('long_resets_floor', 0), c.get('long_resets', 0))}; of the reset set, "
                   f"opposite sign {share(c.get('reset_set_opposite', 0), reset_set)}",
                   f"    re-timings: {retimings}, median jump {median_nats(p.retiming_sizes)}; entries "
                   f"{share(c.get('retimings_entry', 0), retimings)}; moved by one sub-step "
                   f"{share(c.get('retimings_one_step', 0), retimings)}")


def consistency_lines(report, analysis):
    report.add("", "== Checks of consistency")
    if analysis["problems"]:
        report.add(f"  {len(analysis['problems'])} check(s) disagree. This report is not to be cited until each is "
                   "explained.")
        report.add(*(f"  {text}" for text in analysis["problems"]))
    else:
        report.add("  The summary file agrees with the file of jumps on the number of jumps and of each class for "
                   "every episode and step count, and at every step count a single cut of the change of the held value "
                   "separates the visits with a reset from those without.")


def build_report(analysis, files):
    n_total = len(EXPECTED_EPISODES)
    table = patterns()
    report = ar.Report()
    rows = analysis["rows"]
    report.add("", f"== The median jump of re-timings, fitted over k {', '.join(map(str, RETIMING_STEP_COUNTS))}")
    fit_quantity_lines(report, rows[Q_RETIMING], Q_RETIMING, RETIMING_STEP_COUNTS, table, n_total)
    report.add("", "== Beside it, the median jump of re-timings fitted over all five step counts",
               f"  re-timings at k 1, pooled: {len(analysis['pooled'][1].retiming_sizes)}")
    fit_quantity_lines(report, rows[Q_RETIMING_ALL], Q_RETIMING_ALL, STEP_COUNTS, table, n_total)
    report.add("", "== The median jump of the reset set, fitted over all five step counts",
               f"  The reset set: visits with a reset, at least {REMAINING_FRAMES / FRAME_RATE:g} s of remaining time "
               "and no remaining sub-step at which the speed floor binds. Their selection bounds the jump from below "
               "at every step count.")
    fit_quantity_lines(report, rows[Q_RESET], Q_RESET, RESET_STEP_COUNTS, table, n_total)
    ratio_lines(report, analysis, table, n_total)
    class_lines(report, analysis)
    held_change_lines(report, analysis)
    band_lines(report, analysis)
    reading_lines(report, analysis)
    consistency_lines(report, analysis)
    agree = not analysis["problems"]
    head = ["Report of the mechanism experiment, written by analyze_mechanism.py",
            f"This report prints {report.intervals} intervals.",
            f"Episodes of the run: {n_total}, at {FRAME_RATE} frames per second; the SUMO formulation with the memory "
            f"on, along cc4, in the main computation; step counts {', '.join(map(str, STEP_COUNTS))}."]
    if agree:
        head.append("The checks of consistency agree, and the script exits with status 0.")
    else:
        head.append("A check of consistency disagrees, and the script exits with status 3. The disagreement is listed "
                    "below, and this report is not to be cited until it is explained.")
    head.append("Each statement rests on the interval named in advance of its row; the other intervals are shown "
                "beside it. Each interval misses its true value about 5 times in 100.")
    head += ["", "== Files"]
    for label, path, digest in files:
        head += [f"{label}: {path}", f"  SHA-256 {digest}"]
    return head + report.lines, agree


# ---------------------------------------------------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------------------------------------------------

def cell(value):
    return "" if value is None else repr(value)


def episode_rows(analysis):
    header = (["episode", "quantity", "enters", "reason", "value", "ends", "largest_residual", "flagged",
               "failed_restores"] + [f"count_k{k}" for k in STEP_COUNTS] + [f"median_k{k}" for k in STEP_COUNTS])
    out = [header]
    for quantity in QUANTITIES:
        for row in analysis["rows"][quantity]:
            fit = row["fit"]
            out.append([row["episode"], quantity, int(row["value"] is not None), row["reason"] or "",
                        cell(row["value"]), "" if fit is None else repr(fit["ends"]),
                        "" if fit is None else repr(fit["largest_residual"]),
                        "" if fit is None else int(fit["flagged"]),
                        row.get("failed", "")]
                       + ["" if row["counts"][k] is None else row["counts"][k] for k in STEP_COUNTS]
                       + [cell(row["medians"][k]) for k in STEP_COUNTS])
    return out


def held_change_rows(analysis):
    """The change of the held value over all visits at each step count, at every hundredth, each taken as the value at
    rank ceil(q n), with the number of visits and of those with a reset."""
    out = [["k", "visits", "resets", "quantile", "held_change"]]
    for k in STEP_COUNTS:
        p = analysis["pooled"][k]
        changes = sorted(p.held_changes)
        n = len(changes)
        for q in range(0, 101):
            value = "" if n == 0 else repr(changes[max(-(-q * n // 100), 1) - 1])
            out.append([k, n, p.resets, f"{q / 100:.2f}", value])
    return out


def curve_rows(analysis):
    header = (["episode", "k", "jumps"] + [f"count_{PART_COLUMNS[p]}" for p in PARTS]
              + [f"sum_{PART_COLUMNS[p]}" for p in PARTS]
              + ["largest_class", "retimings", "reset_set", "restoring", "no_reset_with_remaining"])
    out = [header]
    for e in EXPECTED_EPISODES:
        for k in STEP_COUNTS:
            c = analysis["curves"][(e, k)]
            out.append([e, k, c["jumps"]] + [c["part_counts"][p] for p in PARTS]
                       + [repr(c["part_sums"][p]) for p in PARTS]
                       + ["" if c["largest"] is None else PART_COLUMNS[c["largest"]], c["retimings"], c["reset_set"],
                          c["restoring"], c["no_reset"]])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------

def run(input_folder, output_folder, ids_file):
    input_folder = pathlib.Path(input_folder)
    output_folder = pathlib.Path(output_folder)
    ids_file = pathlib.Path(ids_file)
    outputs = [output_folder / name
               for name in (REPORT_FILE_NAME, EPISODES_FILE_NAME, CURVES_FILE_NAME, HELD_CHANGE_FILE_NAME)]
    if output_folder.exists() and not output_folder.is_dir():
        raise InputError(f"the output folder {output_folder} exists and is not a folder")
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise InputError("refusing to overwrite the existing output file(s) " + ", ".join(existing))
    load_refine_script()
    try:
        set_expected_episodes(episode_list.check_ids_read(ids_file, input_folder))
    except episode_list.ListError as error:
        raise InputError(str(error)) from None
    jumps_path = input_folder / JUMPS_FILE_NAME
    summary_path = input_folder / SUMMARY_FILE_NAME
    summary = read_summary(summary_path)
    curves, pooled = read_jumps(jumps_path)
    analysis = analyze(curves, pooled, summary)

    script = pathlib.Path(__file__).resolve()
    files = [("this script", script, sha256_of(script)),
             ("analyze_refine.py, whose rules it uses", REFINE_SCRIPT, sha256_of(REFINE_SCRIPT)),
             ("file of jumps", jumps_path.resolve(), sha256_of(jumps_path)),
             ("summary file", summary_path.resolve(), sha256_of(summary_path)),
             ("list of identifiers", ids_file.resolve(), sha256_of(ids_file))]
    lines, agree = build_report(analysis, files)

    output_folder.mkdir(parents=True, exist_ok=True)
    # The mode "x" fails if a file appeared since the check above, so nothing is ever overwritten.
    try:
        with open(outputs[0], "x", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        tables = (episode_rows(analysis), curve_rows(analysis), held_change_rows(analysis))
        for path, rows in zip(outputs[1:], tables):
            with open(path, "x", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(rows)
    except FileExistsError as error:
        raise InputError(f"refusing to overwrite the existing output file {error.filename}") from None

    for path in outputs:
        print("wrote", path)
    if not agree:
        print(f"{len(analysis['problems'])} check(s) of consistency disagree; see the report, which is not to be cited "
              "until the disagreement is explained", file=sys.stderr)
        return 3
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Computes the numbers of the mechanism experiment.")
    parser.add_argument("input_folder", help=f"the folder holding {JUMPS_FILE_NAME} and {SUMMARY_FILE_NAME}")
    parser.add_argument("output_folder", help="the folder to write the report and the tables into")
    parser.add_argument("--episode-ids", required=True,
                        help="the list of identifiers of the run, which the program's episode_ids_read.txt must "
                             "hold exactly")
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return 2 if stop.code else 0
    try:
        return run(args.input_folder, args.output_folder, args.episode_ids)
    except InputError as error:
        print(f"analyze_mechanism.py: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
