"""Computes the exponents of the transversality test and reports them beside the theory's values.

The script has two modes.

1. Before the run, it writes the list of straddling values from the refinement test's file of changes:
       python -I analyze_second.py --extract-straddle REFINE_TEST_FOLDER LIST_FILE --episode-ids IDS_FILE
   REFINE_TEST_FOLDER is the output folder of the refinement test on the same episodes, which holds
   refine_changes.csv, refine_summary.csv and episode_ids_read.txt. IDS_FILE is the list of identifiers of that run.
   For each episode that entered the refinement test along cc4 in the main computation, however many enter, the list
   gives the two neighbouring grid points of the curve of the SUMO formulation with the memory off at sixteen steps
   per frame between which the largest absolute change lies, among changes between points that are not failures, with
   a tie broken by the smaller index. The entry is taken from analyze_refine.py in this script's folder, which is
   loaded from its path, so that it is exactly the refinement test's rule. The objective at each of the two points is
   rebuilt from the rows, as the refinement test program rebuilds a curve from its changes: the objective of the last
   row at or before the index. The list has the columns of STRADDLE_LIST_COLUMNS. Before it reads anything else, this
   mode reads run_record.txt in the folder above REFINE_TEST_FOLDER, which the refinement run's script wrote, and
   refuses unless the SHA-256 checksums of analyze_refine.py, refine_changes.csv and refine_summary.csv equal the ones
   recorded there, and unless the record says that the refinement analysis exited with code 0. In the record, a line
   "SHA256 hash of <path>:" stands before each checksum, which is alone on the next line, as certutil prints it, and a
   line that starts with "The analysis exit code: 0," says that the analysis succeeded. It refuses as well
   unless the record gives the checksum of IDS_FILE, the test's episode_ids_read.txt holds exactly the identifiers of
   IDS_FILE, the run is at 10 frames per second, and the refinement test's two checks of consistency, recomputed
   here, agree.

2. After the run, it analyses the program's output:
       python -I analyze_second.py INPUT_FOLDER OUTPUT_FOLDER --episode-ids IDS_FILE --refine-exponents EXPONENTS
   INPUT_FOLDER holds the files that the transversality test program writes. IDS_FILE is the list of identifiers of
   the run, and the program's episode_ids_read.txt must hold exactly its identifiers. EXPONENTS is
   refine_exponents.csv of the refinement run on the same episodes, from which the relation between the jumps and the
   crossings takes the exponents of the number of jumps. It is verified, with the line that says that the refinement
   analysis exited with code 0, against run_record.txt two folders above it, as the first mode verifies its files.

The input files of the second mode are these. Every float the program wrote is a single-precision number printed as
the shortest text of the double that equals it, so Python's float() reads it exactly.
    second_curve_changes.csv   part one: the first point of each curve of Chaudhari's formulation along cc4 and every
                               point whose objective differs in its bits from the one before.
    second_curve_summary.csv   part one: the counts of each curve.
    second_replays.csv         part two: one row per set, episode, step count and value, with the counts of crossings
                               by class, the near misses, the margin, the rates of the transversal crossings, the last
                               event, the regime changes and the counts of the floor and the clamp. It is read one row
                               at a time and is never held whole in memory.
    second_transversality.csv  part two: one row per set, episode and step count, with the sums over the 401 values and
                               the 5th percentile and the median of the rates pooled over them.
    second_regime_changes.csv  the regime changes by ordered pair, summed over the values and at the midpoint.
    second_following.csv       part three: one row per set of part three, episode and step count, at the midpoint.
    second_stays.csv           part three: one row per following stay at the midpoint, read one row at a time.
    second_straddle.csv        the straddling pairs: one row per pair.
    second_record.txt          the program's record, whose line "Straddling values: N pairs" gives the number of
                               pairs of the list that the program read.

OUTPUT_FOLDER receives four files, and the script refuses to overwrite any of them.
    second_report.txt            the plain-text report.
    second_exponents.csv         one row per fitted statistic, with its values at each step count, the fitted
                                 exponent, the exponent from the ends, the four consecutive ratios and the mark.
    second_curve_statistics.csv  part one: one row per curve with its statistics.
    second_relation.csv          one row per episode, parameter and memory, with the exponent of the number of jumps,
                                 the exponent of the number of crossings and their difference.

The report follows the rules of analyze_refine.py, whose functions it uses: each quantity per episode, summarized by
the median with its distribution-free interval, the quartiles and the extremes, beside the theory's value and the
rival's, with the facts of whether the interval contains each; the three versions for the episodes that an inclusion
rule leaves out; and paired differences with the counts above, below and at zero over every episode of the run.

The exit status is 0 when the outputs are written and every check of consistency agrees; 3 when the outputs are
written but a check disagrees, and then the report lists where and must not be cited until the difference is
explained; and 2 when the input is malformed, an output file exists, or the arguments are wrong, and then nothing is
written.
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
from typing import Any

# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the place
# of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import episode_list  # noqa: E402

# The names of the input files and of their columns, as the transversality test program writes them.
CURVE_CHANGES_FILE_NAME = "second_curve_changes.csv"
CURVE_SUMMARY_FILE_NAME = "second_curve_summary.csv"
REPLAYS_FILE_NAME = "second_replays.csv"
TRANSVERSALITY_FILE_NAME = "second_transversality.csv"
REGIME_CHANGES_FILE_NAME = "second_regime_changes.csv"
FOLLOWING_FILE_NAME = "second_following.csv"
STAYS_FILE_NAME = "second_stays.csv"
STRADDLE_FILE_NAME = "second_straddle.csv"
PROGRAM_RECORD_FILE_NAME = "second_record.txt"
PROGRAM_RECORD_PAIRS = "Straddling values: "

CURVE_KEY_COLUMNS = ("episode", "model", "parameter", "memory", "k")
CURVE_CHANGES_COLUMNS = CURVE_KEY_COLUMNS + ("index", "value", "objective", "failure")
CURVE_SUMMARY_COUNTS = ("points", "changes_full", "changes_subgrid", "failure_points", "failure_runs",
                        "failure_changes", "rows")
SET_COLUMNS = ("model", "memory", "parameter")
REPLAY_COUNTS = ("substeps", "sided_steps", "no_flip_steps", "crossings", "transversal", "pushed_back", "returning",
                 "unclassified", "crossings_gap_part", "near_misses", "rate_count", "regime_changes", "floor_binds",
                 "floor_binds_zero_speed", "clamp_binds", "unreadable_steps")
REPLAYS_COLUMNS = SET_COLUMNS + ("episode", "k", "value_index", "value", "objective") + REPLAY_COUNTS + (
    "margin", "rate_p5", "rate_median", "last_event_substep")
TRANSVERSALITY_COLUMNS = SET_COLUMNS + ("episode", "k", "values") + REPLAY_COUNTS + (
    "smallest_margin", "rate_p5", "rate_median")
REGIME_CHANGES_COLUMNS = SET_COLUMNS + ("episode", "k", "scope", "from", "to", "count")
FOLLOWING_COUNTS = ("substeps", "regime_changes", "following_substeps", "following_pairs", "sign_changes", "stays",
                    "stays_one_frame", "settled_substeps", "unconditioned_substeps", "fast_leader_following_substeps",
                    "stays_with_settled")
FOLLOWING_VALUES = ("value", "median_stay_seconds", "settled_amplitude", "unconditioned_amplitude", "settled_peak")
FOLLOWING_COLUMNS = SET_COLUMNS + ("episode", "k") + FOLLOWING_COUNTS + FOLLOWING_VALUES
STAYS_COLUMNS = SET_COLUMNS + ("episode", "k", "stay", "start", "length", "seconds", "sign_changes",
                               "settled_substeps", "settled_peak", "unconditioned_substeps", "unconditioned_peak")
STRADDLE_SIDE_COUNTS = ("crossings", "transversal", "pushed_back", "returning", "unclassified", "near_misses",
                        "last_event")
STRADDLE_COLUMNS = ("episode", "index_lo", "index_hi", "value_lo", "value_hi", "refine_objective_lo",
                    "refine_objective_hi", "objective_lo", "objective_hi", "matches_lo", "matches_hi",
                    "flip_substep") + tuple(f"{name}_{side}" for side in ("lo", "hi") for name in STRADDLE_SIDE_COUNTS)

# The columns of the list of straddling values, which the transversality test program reads.
STRADDLE_LIST_COLUMNS = ("episode", "index_lo", "index_hi", "objective_lo", "objective_hi")

# The names of the output files.
REPORT_FILE_NAME = "second_report.txt"
EXPONENTS_FILE_NAME = "second_exponents.csv"
CURVES_FILE_NAME = "second_curve_statistics.csv"
RELATION_FILE_NAME = "second_relation.csv"

# The procedure: the episodes, the rate, the step counts, the grid of values and the straddling pairs. The episodes are
# those of the list of the run, which set_expected_episodes sets before any input is read.
EXPECTED_EPISODES = None
RUN_RATE = 10
STEP_COUNTS = (1, 2, 4, 8, 16)
GRID_INTERVALS_PER_STEP = 8000
VALUE_COUNT = 401
VALUE_STRIDE = GRID_INTERVALS_PER_STEP // (VALUE_COUNT - 1)
MIDPOINT_VALUE = (VALUE_COUNT - 1) // 2
STRADDLE_K = 16
FAILURE_YES = "1"
FAILURE_NO = "0"
LARGEST_SINGLE = struct.unpack("<f", bytes.fromhex("ffff7f7f"))[0]

# Part one: the curves of Chaudhari's formulation along cc4, under the keys of analyze_refine.py, with the one arm
# main. The formulation takes no time step, so it runs as the held computation of the refinement test does.
CURVE_MODEL = "w99_chaudhari"
CURVE_PARAMETER = "cc4"
CURVE_ARM = "main"
MEMORY_ON = "on"
MEMORY_OFF = "off"
MEMORIES = (MEMORY_ON, MEMORY_OFF)

# The seven sets of parts two and three, in the order in which the program writes them.
SUMO_ON_CC3 = ("w99_sumo", "on", "cc3")
SUMO_ON_CC4 = ("w99_sumo", "on", "cc4")
SUMO_OFF_CC3 = ("w99_sumo", "off", "cc3")
SUMO_OFF_CC4 = ("w99_sumo", "off", "cc4")
CHAUDHARI_ON = ("w99_chaudhari", "on", "cc4")
CHAUDHARI_OFF = ("w99_chaudhari", "off", "cc4")
THRESHOLD = ("idm_step", "none", "s0")
SETS = (SUMO_ON_CC3, SUMO_ON_CC4, SUMO_OFF_CC3, SUMO_OFF_CC4, CHAUDHARI_ON, CHAUDHARI_OFF, THRESHOLD)
FOLLOWING_SETS = (SUMO_ON_CC4, SUMO_OFF_CC4, CHAUDHARI_ON, CHAUDHARI_OFF, THRESHOLD)
STRADDLE_SET = SUMO_OFF_CC4
# The two formulations of part three, each as (memory on, memory off). The SUMO formulation carries the interval named
# in advance.
FORMULATIONS = {"SUMO": (SUMO_ON_CC4, SUMO_OFF_CC4), "Chaudhari": (CHAUDHARI_ON, CHAUDHARI_OFF)}
NAMED_FORMULATION = "SUMO"
FORMULATION_NAMES = {"SUMO": "the SUMO formulation", "Chaudhari": "Chaudhari's formulation"}
# The sets of the relation between the jumps and the crossings, by parameter and memory: the SUMO formulation in the
# main computation, whose jumps the refinement test counts.
RELATION_SETS = {("cc3", MEMORY_ON): SUMO_ON_CC3, ("cc4", MEMORY_ON): SUMO_ON_CC4,
                 ("cc3", MEMORY_OFF): SUMO_OFF_CC3, ("cc4", MEMORY_OFF): SUMO_OFF_CC4}
REGIME_NAMES = {"w99_sumo": ("emergency", "closing", "following", "free"),
                "w99_chaudhari": ("emergency", "closing", "following", "free"),
                "idm_step": ("above", "below", "unreadable")}

# Inclusion rules. Each leaves out episodes, which the rule for episodes left out still counts.
# A set enters with at least 40 crossings over the 401 values at one step per frame. Flagged: an episode with few
# crossings at one step and many at sixteen speaks against a fixed number of crossings and is left out.
MIN_CROSSINGS_TO_ENTER = 40
# A formulation enters part three with at least 10 following stays of at least one frame at one step per frame, in
# both versions.
MIN_STAYS_TO_ENTER = 10
# The model with one threshold enters with at least 20 changes of side at one step per frame.
MIN_THRESHOLD_CHANGES_TO_ENTER = 20

# The record of the refinement run, in the folder above its output folder. It gives the SHA-256 checksum of each file
# on the line after a line "SHA256 hash of <path>:", as certutil prints it.
REFINE_RECORD_FILE_NAME = "run_record.txt"
RECORD_CHECKSUM_PREFIX = "SHA256 hash of "
RECORD_ANALYSIS_PASSED = "The analysis exit code: 0,"
REFINE_SCRIPT = pathlib.Path(__file__).resolve().parent / "analyze_refine.py"

# analyze_refine.py, loaded by load_refine_script from its path. Its rules of entry, its statistics of a curve, its fit,
# its summaries and its report are used here, so that both tests follow one set of rules.
ar: Any = None


class InputError(Exception):
    """The input is malformed, or an output file already exists."""


def load_refine_script():
    """Loads analyze_refine.py from its path, without writing a cache of compiled code into its folder, sets its rate
    to the run's, and keeps it as ar."""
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
    """The theory's value, the rival's value and its mechanism, and the standing of each quantity of parts two and
    three, as the table of patterns gives them."""
    pattern = ar.Pattern
    reading = ar.NO_PATTERN
    return {
        "crossings cc4": pattern(0.0, 1.0, "the trajectory chatters at the surface", "assumption, measured"),
        "crossings cc3": pattern(None, None, None, "reading; along cc3 the design does not claim transversal "
                                                   "crossings, and the theory says only the relation below"),
        "crossings threshold": reading,
        "rate_p5 cc4": pattern(0.0, -1.0, "crossings become tangential", "assumption, measured"),
        "rate_p5 cc3": reading, "rate_p5 threshold": reading,
        "relation": pattern(1.0, None, None, "implied by statement 2 alone"),
        ("sign_share", MEMORY_OFF): pattern(0.0, -1.0, "the sign changes a fixed number of times per second",
                                            "implied by the code of the following regime"),
        ("sign_share", MEMORY_ON): pattern(-1.0, 0.0, "the held value does not stop the alternation",
                                           "implied by the code"),
        ("amplitude", MEMORY_OFF): pattern(-1.0, 0.0, "the amplitude keeps its size", "implied by the code"),
        ("amplitude", MEMORY_ON): pattern(0.0, -1.0, "the amplitude shrinks with the step", "implied by the code"),
        "regime_share": pattern(-1.0, 0.0, "the trajectory chatters at a boundary of a regime", "assumption, measured"),
        "regime_share threshold": pattern(0.0, -1.0, "its surface is crossed transversally",
                                          "implied by its code, where both sides push toward the surface"),
        # The paired rows of part three, memory on minus off. The theory's value of each is the difference of the
        # theory's values of the two single rows above, and the rival is that the memory changes nothing.
        ("sign_share", "paired"): pattern(-1.0, 0.0, "the memory changes nothing", "implied by the code"),
        ("amplitude", "paired"): pattern(1.0, 0.0, "the memory changes nothing", "implied by the code"),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Reading the input
# ---------------------------------------------------------------------------------------------------------------------

def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_table(path, required_columns):
    """Yields (line number, list of the required columns' texts in their order) for each row of a CSV file."""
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
            positions = [header.index(name) for name in required_columns]
            for row in reader:
                if not row or all(not cell.strip() for cell in row):
                    raise InputError(f"{path} line {reader.line_num} is empty")
                if len(row) != len(header):
                    raise InputError(f"{path} line {reader.line_num} has {len(row)} fields, but the header has "
                                     f"{len(header)}")
                yield reader.line_num, [row[position].strip() for position in positions]
    except UnicodeDecodeError as error:
        raise InputError(f"{path} is not text in UTF-8 or ASCII: {error}") from None
    except csv.Error as error:
        raise InputError(f"{path} is not a valid comma-separated file: {error}") from None


def parse_int(text, what, where):
    try:
        return int(text)
    except ValueError:
        raise InputError(f"{where}: the {what} {text!r} is not an integer") from None


def parse_count(text, what, where):
    value = parse_int(text, what, where)
    if value < 0:
        raise InputError(f"{where}: the {what} {value} is negative")
    return value


def parse_float(text, what, where):
    try:
        return float(text)
    except ValueError:
        raise InputError(f"{where}: the {what} {text!r} is not a number") from None


def parse_optional(text, what, where):
    """An empty field is a value that does not exist."""
    return None if text == "" else parse_float(text, what, where)


def to_single(value):
    """Rounds a double to the nearest single-precision number, as a C++ cast from double to float does."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def single_bits(value):
    return struct.pack("<f", value)


def is_failure(objective):
    """True for the function's value for failure: not finite, or the largest single-precision number."""
    return not (-LARGEST_SINGLE <= objective < LARGEST_SINGLE)


def parse_objective(text, where):
    value = parse_float(text, "objective", where)
    try:
        return to_single(value)
    except OverflowError:
        raise InputError(f"{where}: the objective {text!r} is beyond the range of single precision") from None


def parse_episode(text, where):
    episode = parse_int(text, "episode", where)
    if episode not in EXPECTED_SET:
        raise InputError(f"{where}: episode {episode} is not one of the {len(EXPECTED_EPISODES)} listed episodes")
    return episode


def parse_k(text, where):
    k = parse_int(text, "step count", where)
    if k not in STEP_COUNTS:
        raise InputError(f"{where}: the step count {k} is not one of {STEP_COUNTS}")
    return k


def parse_set(fields, where, allowed=SETS):
    key = tuple(fields[:3])
    if key not in allowed:
        raise InputError(f"{where}: the set {', '.join(key)} is not one of the sets of the test")
    return key


def check_complete(found, expected, path):
    missing = [key for key in expected if key not in found]
    if missing:
        raise InputError(f"{path} lacks {len(missing)} row(s) of the test, for example {missing[:3]}")


EXPECTED_SET = frozenset()


def set_expected_episodes(ids):
    """Sets the identifiers of the episodes that the input must hold, from the list of the run. Every function that
    reads or checks an input uses them, so this is called before any input is read."""
    global EXPECTED_EPISODES, EXPECTED_SET
    EXPECTED_EPISODES = tuple(ids)
    EXPECTED_SET = frozenset(ids)


def key_sets(sets):
    return [(s, e, k) for s in sets for e in EXPECTED_EPISODES for k in STEP_COUNTS]


# ---------------------------------------------------------------------------------------------------------------------
# Part one: the curves of Chaudhari's formulation along cc4, by the refinement test's rules
# ---------------------------------------------------------------------------------------------------------------------

CHAUDHARI_DESIGN_NAME = "Chaudhari's formulation"


def chaudhari_design():
    return ar.Design(CHAUDHARI_DESIGN_NAME, (CURVE_PARAMETER,), (CURVE_ARM,), (ar.SCORE_SPEED,))


def parse_curve_key(fields, where):
    """Returns the key of analyze_refine.py, (episode, cc4, main, memory, k)."""
    episode = parse_episode(fields[0], where)
    if fields[1] != CURVE_MODEL or fields[2] != CURVE_PARAMETER:
        raise InputError(f"{where}: the curve is of {fields[1]} along {fields[2]}, not {CURVE_MODEL} along "
                         f"{CURVE_PARAMETER}")
    if fields[3] not in MEMORIES:
        raise InputError(f"{where}: the memory {fields[3]!r} is not one of {MEMORIES}")
    return episode, CURVE_PARAMETER, CURVE_ARM, fields[3], parse_k(fields[4], where)


def curve_keys():
    return ar.all_curve_keys(chaudhari_design(), EXPECTED_EPISODES)


def read_curve_changes(path):
    """Returns a dictionary from the key of analyze_refine.py to the curve's points, kept as analyze_refine.Points."""
    curves = {}
    for line, fields in read_table(path, CURVE_CHANGES_COLUMNS):
        where = f"{path.name} line {line}"
        key = parse_curve_key(fields, where)
        k = key[4]
        index = parse_int(fields[5], "index", where)
        if index < 0 or index > GRID_INTERVALS_PER_STEP * k:
            raise InputError(f"{where}: the index {index} lies outside 0 to {GRID_INTERVALS_PER_STEP * k} for k {k}")
        parse_float(fields[6], "value", where)
        if fields[8] not in (FAILURE_YES, FAILURE_NO):
            raise InputError(f"{where}: the failure flag {fields[8]!r} is neither {FAILURE_YES} nor {FAILURE_NO}")
        failure = fields[8] == FAILURE_YES
        objective = parse_objective(fields[7], where)
        if failure != is_failure(objective):
            raise InputError(f"{where}: the failure flag {fields[8]} disagrees with the objective {fields[7]!r}")
        points = curves.setdefault(key, ar.Points())
        if not len(points) and index != 0:
            raise InputError(f"{where}: the first row of the curve {key} has index {index}, not 0")
        if len(points) and index <= points.indices[-1]:
            raise InputError(f"{where}: the index {index} of the curve {key} does not increase")
        points.append((index, objective, failure))
    check_complete(curves, curve_keys(), path)
    return curves


def read_curve_summary(path):
    summary = {}
    for line, fields in read_table(path, CURVE_KEY_COLUMNS + CURVE_SUMMARY_COUNTS):
        where = f"{path.name} line {line}"
        key = parse_curve_key(fields, where)
        if key in summary:
            raise InputError(f"{where}: the curve {key} appears a second time")
        summary[key] = {column: parse_count(text, column, where)
                        for column, text in zip(CURVE_SUMMARY_COUNTS, fields[5:])}
    check_complete(summary, curve_keys(), path)
    return summary


def objective_at(points, index):
    """The objective at a grid index, rebuilt from the rows: the objective of the last row at or before it."""
    low, high = 0, len(points)
    while high - low > 1:
        middle = (low + high) // 2
        if points.indices[middle] <= index:
            low = middle
        else:
            high = middle
    return points.values[low]


# ---------------------------------------------------------------------------------------------------------------------
# Part two: the replays, read one row at a time
# ---------------------------------------------------------------------------------------------------------------------

class ReplayDigest:
    """What the analysis needs from the table of replays, gathered one row at a time: by set, episode and step count,
    the sums of the counts over the values, the smallest margin, which values were seen, and the row of the midpoint;
    the sub-steps by episode and step count; the values at which part one's curves and the replays of Chaudhari's
    formulation differ; and the last event of every value of the set of the straddling pairs at sixteen steps."""

    def __init__(self, curves):
        self.curves = curves
        self.sums = {}
        self.margin = {}
        self.seen = {}
        self.midpoint = {}
        self.substeps = {}
        self.substep_differences = []
        self.substep_reported = set()
        self.shared_differences = {}
        self.last_events = {}

    def add(self, key, row):
        s, e, k, j = key
        group = (s, e, k)
        seen = self.seen.setdefault(group, bytearray(VALUE_COUNT))
        if seen[j]:
            raise InputError(f"the replay {key} appears a second time")
        seen[j] = 1
        sums = self.sums.setdefault(group, [0] * len(REPLAY_COUNTS))
        for position, column in enumerate(REPLAY_COUNTS):
            sums[position] += row[column]
        if row["margin"] is not None:
            old = self.margin.get(group)
            self.margin[group] = row["margin"] if old is None else min(old, row["margin"])
        if j == MIDPOINT_VALUE:
            self.midpoint[group] = row
        first = self.substeps.setdefault((e, k), row["substeps"])
        if row["substeps"] != first and (e, k) not in self.substep_reported:
            self.substep_reported.add((e, k))
            self.substep_differences.append((f"{' '.join(s)} episode {e} k {k} value {j}",
                                             f"{row['substeps']} sub-steps, where another row of the episode at "
                                             f"this step count has {first}"))
        memory = {CHAUDHARI_ON: MEMORY_ON, CHAUDHARI_OFF: MEMORY_OFF}.get(s)
        if memory is not None:
            points = self.curves[(e, CURVE_PARAMETER, CURVE_ARM, memory, k)]
            if single_bits(objective_at(points, VALUE_STRIDE * j * k)) != single_bits(row["objective"]):
                self.shared_differences.setdefault(group, []).append(j)
        if s == STRADDLE_SET and k == STRADDLE_K:
            self.last_events.setdefault(e, array.array("q", [-1] * VALUE_COUNT))[j] = row["last_event"]

    def total(self, group, column):
        return self.sums[group][REPLAY_COUNTS.index(column)]


def parse_replay(fields, where):
    key = (parse_set(fields, where), parse_episode(fields[3], where), parse_k(fields[4], where),
           parse_int(fields[5], "value index", where))
    if not 0 <= key[3] < VALUE_COUNT:
        raise InputError(f"{where}: the value index {key[3]} lies outside 0 to {VALUE_COUNT - 1}")
    row = {"value": parse_float(fields[6], "value", where), "objective": parse_objective(fields[7], where)}
    counts = fields[8:8 + len(REPLAY_COUNTS)]
    row.update({column: parse_count(text, column, where) for column, text in zip(REPLAY_COUNTS, counts)})
    rest = fields[8 + len(REPLAY_COUNTS):]
    row.update(margin=parse_optional(rest[0], "margin", where), rate_p5=parse_optional(rest[1], "rate", where),
               rate_median=parse_optional(rest[2], "rate", where), last_event=parse_int(rest[3], "last event", where))
    check_classes(row, where)
    return key, row


def check_classes(row, where):
    classes = row["transversal"] + row["pushed_back"] + row["returning"] + row["unclassified"]
    if classes != row["crossings"] or row["sided_steps"] + row["no_flip_steps"] != row["substeps"]:
        raise InputError(f"{where}: the classes do not add up to the crossings, or the steps with and without a side "
                         "do not add up to the sub-steps")
    if row["rate_count"] != row["transversal"]:
        raise InputError(f"{where}: the count of rates differs from the count of transversal crossings")


def read_replays(path, curves):
    """Reads the table of replays one row at a time into a ReplayDigest, and refuses a table that lacks a row."""
    digest = ReplayDigest(curves)
    for line, fields in read_table(path, REPLAYS_COLUMNS):
        where = f"{path.name} line {line}"
        key, row = parse_replay(fields, where)
        try:
            digest.add(key, row)
        except InputError as error:
            raise InputError(f"{where}: {error}") from None
    incomplete = [group for group in key_sets(SETS) if group not in digest.seen or not all(digest.seen[group])]
    if incomplete:
        raise InputError(f"{path} lacks rows of {len(incomplete)} set(s), episode(s) and step count(s), for example "
                         f"{incomplete[:3]}")
    return digest


def read_transversality(path):
    rows = {}
    for line, fields in read_table(path, TRANSVERSALITY_COLUMNS):
        where = f"{path.name} line {line}"
        key = (parse_set(fields, where), parse_episode(fields[3], where), parse_k(fields[4], where))
        if key in rows:
            raise InputError(f"{where}: the row {key} appears a second time")
        row = {"values": parse_count(fields[5], "values", where)}
        counts = fields[6:6 + len(REPLAY_COUNTS)]
        row.update({column: parse_count(text, column, where) for column, text in zip(REPLAY_COUNTS, counts)})
        rest = fields[6 + len(REPLAY_COUNTS):]
        row.update(smallest_margin=parse_optional(rest[0], "margin", where),
                   rate_p5=parse_optional(rest[1], "rate", where), rate_median=parse_optional(rest[2], "rate", where))
        rows[key] = row
    check_complete(rows, key_sets(SETS), path)
    return rows


def read_regime_changes(path):
    """Returns a dictionary from (set, episode, k, scope) to a dictionary from (from, to) to the count."""
    changes = {}
    for line, fields in read_table(path, REGIME_CHANGES_COLUMNS):
        where = f"{path.name} line {line}"
        key = (parse_set(fields, where), parse_episode(fields[3], where), parse_k(fields[4], where), fields[5])
        if key[3] not in ("all", "midpoint"):
            raise InputError(f"{where}: the scope {key[3]!r} is neither all nor midpoint")
        names = REGIME_NAMES[key[0][0]]
        pair = (fields[6], fields[7])
        if pair[0] not in names or pair[1] not in names or pair[0] == pair[1]:
            raise InputError(f"{where}: the pair of regimes {pair} is not a change between regimes of {key[0][0]}")
        by_pair = changes.setdefault(key, {})
        if pair in by_pair:
            raise InputError(f"{where}: the pair {pair} appears a second time")
        by_pair[pair] = parse_count(fields[8], "count", where)
    return changes


def read_following(path):
    rows = {}
    for line, fields in read_table(path, FOLLOWING_COLUMNS):
        where = f"{path.name} line {line}"
        key = (parse_set(fields, where, FOLLOWING_SETS), parse_episode(fields[3], where), parse_k(fields[4], where))
        if key in rows:
            raise InputError(f"{where}: the row {key} appears a second time")
        counts = fields[5:5 + len(FOLLOWING_COUNTS)]
        row = {column: parse_count(text, column, where) for column, text in zip(FOLLOWING_COUNTS, counts)}
        values = fields[5 + len(FOLLOWING_COUNTS):]
        row.update({column: parse_optional(text, column, where) for column, text in zip(FOLLOWING_VALUES, values)})
        rows[key] = row
    check_complete(rows, key_sets(FOLLOWING_SETS), path)
    return rows


class StaysDigest:
    """The quantities of the following rows that the stays determine, gathered one stay at a time, by set, episode and
    step count."""

    def __init__(self):
        self.groups = {}

    def add(self, key, number, stay, where):
        group = self.groups.setdefault(key, {"stays": 0, "stays_one_frame": 0, "settled_substeps": 0,
                                             "unconditioned_substeps": 0, "following_substeps": 0,
                                             "peaks": array.array("d"), "seconds": array.array("d")})
        if number != group["stays"]:
            raise InputError(f"{where}: stay {number} of {key} is out of order")
        group["stays"] += 1
        group["stays_one_frame"] += 1 if stay["length"] >= key[2] else 0
        group["settled_substeps"] += stay["settled"]
        group["unconditioned_substeps"] += stay["unconditioned"]
        group["following_substeps"] += stay["length"]
        if stay["settled_peak"] is not None:
            group["peaks"].append(stay["settled_peak"])
        group["seconds"].append(stay["seconds"])

    def recomputed(self, key):
        group = self.groups.get(key)
        if group is None:
            return {"stays": 0, "stays_one_frame": 0, "settled_substeps": 0, "unconditioned_substeps": 0,
                    "stays_with_settled": 0, "settled_peak": None, "median_stay_seconds": None,
                    "following_substeps": 0}
        peaks = sorted(group["peaks"])
        seconds = sorted(group["seconds"])
        return {"stays": group["stays"], "stays_one_frame": group["stays_one_frame"],
                "settled_substeps": group["settled_substeps"],
                "unconditioned_substeps": group["unconditioned_substeps"], "stays_with_settled": len(peaks),
                "settled_peak": ar.median_of(peaks) if peaks else None,
                "median_stay_seconds": ar.median_of(seconds) if seconds else None,
                "following_substeps": group["following_substeps"]}


def read_stays(path):
    """Reads the stays one row at a time into a StaysDigest."""
    stays = StaysDigest()
    for line, fields in read_table(path, STAYS_COLUMNS):
        where = f"{path.name} line {line}"
        key = (parse_set(fields, where, FOLLOWING_SETS), parse_episode(fields[3], where), parse_k(fields[4], where))
        number = parse_count(fields[5], "stay", where)
        stay = {"start": parse_count(fields[6], "start", where), "length": parse_count(fields[7], "length", where),
                "seconds": parse_float(fields[8], "seconds", where),
                "sign_changes": parse_count(fields[9], "sign changes", where),
                "settled": parse_count(fields[10], "settled", where),
                "settled_peak": parse_optional(fields[11], "settled peak", where),
                "unconditioned": parse_count(fields[12], "unconditioned", where),
                "unconditioned_peak": parse_optional(fields[13], "unconditioned peak", where)}
        stays.add(key, number, stay, where)
    return stays


def read_straddle(path):
    rows = {}
    for line, fields in read_table(path, STRADDLE_COLUMNS):
        where = f"{path.name} line {line}"
        episode = parse_episode(fields[0], where)
        if episode in rows:
            raise InputError(f"{where}: episode {episode} appears a second time")
        row = {"index_lo": parse_count(fields[1], "index", where), "index_hi": parse_count(fields[2], "index", where),
               "value_lo": parse_float(fields[3], "value", where), "value_hi": parse_float(fields[4], "value", where),
               "refine_lo": parse_objective(fields[5], where), "refine_hi": parse_objective(fields[6], where),
               "objective_lo": parse_objective(fields[7], where), "objective_hi": parse_objective(fields[8], where),
               "matches_lo": fields[9], "matches_hi": fields[10],
               "flip": parse_int(fields[11], "flip step", where)}
        for position, column in enumerate(STRADDLE_COLUMNS[12:]):
            text = fields[12 + position]
            row[column] = parse_int(text, column, where) if column.startswith("last_event") else parse_count(
                text, column, where)
        if row["matches_lo"] not in ("0", "1") or row["matches_hi"] not in ("0", "1"):
            raise InputError(f"{where}: a match flag is neither 0 nor 1")
        if row["index_hi"] != row["index_lo"] + 1 or row["index_hi"] > GRID_INTERVALS_PER_STEP * STRADDLE_K:
            raise InputError(f"{where}: the indices are not neighbouring points of the grid at k {STRADDLE_K}")
        if row["flip"] < -1:
            raise InputError(f"{where}: the first sub-step with different regimes {row['flip']} is below -1, which "
                             "means that the regimes never differ")
        rows[episode] = row
    return rows


def read_program_pairs(path):
    """The number of straddling pairs that the program's record says it read."""
    if not path.is_file():
        raise InputError(f"the program's record {path} does not exist")
    found = [line.strip()[len(PROGRAM_RECORD_PAIRS):] for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip().startswith(PROGRAM_RECORD_PAIRS)]
    if len(found) != 1:
        raise InputError(f"{path} has {len(found)} lines that start with {PROGRAM_RECORD_PAIRS!r}, where one is needed")
    return parse_count(found[0].split(" ", 1)[0], "number of straddling pairs", path.name)


# ---------------------------------------------------------------------------------------------------------------------
# The exponents of the number of jumps from the refinement run
# ---------------------------------------------------------------------------------------------------------------------

REFINE_EXPONENT_COLUMNS = ("episode", "parameter", "arm", "memory", "score", "rate", "statistic", "exponent_fit")


def read_refine_exponents(path):
    """The exponent of the number of jumps of the SUMO formulation in the main computation, by (episode, parameter,
    memory), from the refinement run's refine_exponents.csv, or None where the fit is undefined. The file must hold
    every episode of this run, and only those, at 10 frames per second."""
    found = {}
    for line, fields in read_table(path, REFINE_EXPONENT_COLUMNS):
        where = f"{path.name} line {line}"
        episode, parameter, arm, memory, score, rate, statistic, slope = fields
        if arm != CURVE_ARM or score != "speed" or statistic != "C" or parameter not in ("cc3", "cc4"):
            continue
        if parse_int(rate, "rate", where) != RUN_RATE:
            raise InputError(f"{where}: the rate {rate} is not {RUN_RATE} frames per second")
        if memory not in MEMORIES:
            raise InputError(f"{where}: the memory {memory!r} is not one of {MEMORIES}")
        key = (parse_episode(episode, where), parameter, memory)
        if key in found:
            raise InputError(f"{where}: the exponent of {key} appears a second time")
        found[key] = parse_optional(slope, "exponent", where)
    expected = [(e, parameter, memory)
                for e in EXPECTED_EPISODES for parameter in ("cc3", "cc4") for memory in MEMORIES]
    check_complete(found, expected, path)
    return found


# ---------------------------------------------------------------------------------------------------------------------
# The checks of consistency, each an exact check whose failure only a defect of the code can cause
# ---------------------------------------------------------------------------------------------------------------------

def check_part_one(one):
    return [(f"curve episode {key[0]} memory {key[3]} k {key[4]}",
             f"{column} is {theirs} in the summary file and {mine} recomputed")
            for key, column, theirs, mine in one["disagreements"]]


def check_part_two(digest, aggregates, regime_changes):
    """Every disagreement between the files of part two, and with part one, as (where, text)."""
    problems = list(digest.substep_differences)
    for group in key_sets(SETS):
        s, e, k = group
        where = f"{' '.join(s)} episode {e} k {k}"
        aggregate = aggregates[group]
        if aggregate["values"] != VALUE_COUNT:
            problems.append((where, f"the aggregate counts {aggregate['values']} values"))
        for column in REPLAY_COUNTS:
            total = digest.total(group, column)
            if total != aggregate[column]:
                problems.append((where, f"{column} sums to {total} over the replays and is {aggregate[column]} in "
                                        "the aggregate"))
        if digest.margin.get(group) != aggregate["smallest_margin"]:
            problems.append((where, f"the smallest margin is {digest.margin.get(group)} over the replays and "
                                    f"{aggregate['smallest_margin']} in the aggregate"))
        expected = {"all": digest.total(group, "regime_changes"),
                    "midpoint": digest.midpoint[group]["regime_changes"]}
        for scope, total in expected.items():
            listed = sum(regime_changes.get((s, e, k, scope), {}).values())
            if listed != total:
                problems.append((where, f"the regime changes by pair at scope {scope} sum to {listed}, and the "
                                        f"replays give {total}"))
        bad = digest.shared_differences.get(group)
        if bad:
            problems.append((where, f"part one's curve and part two's replays differ at {len(bad)} shared values, the "
                                    f"first at value {min(bad)}"))
    for e in EXPECTED_EPISODES:
        for k in STEP_COUNTS:
            for on_cc3, on_cc4 in ((SUMO_ON_CC3, SUMO_ON_CC4), (SUMO_OFF_CC3, SUMO_OFF_CC4)):
                a = digest.midpoint[(on_cc3, e, k)]
                b = digest.midpoint[(on_cc4, e, k)]
                same = single_bits(a["objective"]) == single_bits(b["objective"])
                if not same or a["regime_changes"] != b["regime_changes"]:
                    problems.append((f"{on_cc3[0]} memory {on_cc3[1]} episode {e} k {k}",
                                     "the midpoint trajectory along cc3 differs from the one along cc4"))
    return problems


def check_straddle(straddle, listed):
    """The number of rows of straddling pairs against the number of pairs that the program read, and the objectives of
    each pair here against the refinement run's at the same points, bit for bit."""
    problems = []
    if len(straddle) != listed:
        problems.append(("straddling pairs", f"the table holds {len(straddle)} pairs, and the program's record says it "
                                             f"read {listed}"))
    for e, row in sorted(straddle.items()):
        for side in ("lo", "hi"):
            same = single_bits(row[f"objective_{side}"]) == single_bits(row[f"refine_{side}"])
            if not same or row[f"matches_{side}"] != "1":
                problems.append((f"straddling pair of episode {e}",
                                 f"the objective at index {row['index_' + side]} is {row['objective_' + side]!r} "
                                 f"here and {row['refine_' + side]!r} in the refinement run"))
    return problems


def check_part_three(following, stays, digest):
    problems = []
    for group in key_sets(FOLLOWING_SETS):
        s, e, k = group
        where = f"{' '.join(s)} episode {e} k {k}"
        row = following[group]
        replay = digest.midpoint[group]
        if row["regime_changes"] != replay["regime_changes"] or row["substeps"] != replay["substeps"]:
            problems.append((where, "the regime changes or the sub-steps differ from the midpoint replay's"))
        if row["value"] != replay["value"]:
            problems.append((where, "the value differs from the midpoint replay's"))
        for column, value in stays.recomputed(group).items():
            if row[column] != value:
                problems.append((where, f"{column} is {row[column]} in the following file and {value} from the "
                                        "stays"))
    unknown = [key for key in stays.groups if key not in following]
    problems += [(f"{' '.join(s)} episode {e} k {k}", "the stays name a row that the following file lacks")
                 for s, e, k in unknown]
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# The statistics, the fits and the entry
# ---------------------------------------------------------------------------------------------------------------------

def fit_if_defined(values):
    """The fit of analyze_refine.py, or None when some value is missing or not positive, so that the logarithm is
    undefined."""
    if all(value is not None and value > 0 for value in values):
        return ar.fit_power_law([float(value) for value in values])
    return None


TWO_STATISTICS = ("crossings", "rate_p5", "rate_median", "margin")
TWO_SHORT_NAMES = {"crossings": "number of crossings", "rate_p5": "5th percentile of the rate",
                   "rate_median": "median of the rate", "margin": "margin"}


def part_two(digest, aggregates):
    """The statistics of each set on each episode at each step count, over the 401 values, their fits, and the entry."""
    stats = {}
    for group in key_sets(SETS):
        crossings = digest.total(group, "crossings")
        stats[group] = {"crossings": crossings, "rate_p5": aggregates[group]["rate_p5"],
                        "rate_median": aggregates[group]["rate_median"], "margin": digest.margin.get(group),
                        "classes": {c: digest.total(group, c)
                                    for c in ("transversal", "pushed_back", "returning", "unclassified")},
                        "gap_part": digest.total(group, "crossings_gap_part"),
                        "other": {c: digest.total(group, c) for c in ("no_flip_steps", "unreadable_steps",
                                                                      "floor_binds", "clamp_binds")},
                        "near_misses": digest.total(group, "near_misses")}
    fits = {}
    for s in SETS:
        for e in EXPECTED_EPISODES:
            for statistic in TWO_STATISTICS:
                values = [stats[(s, e, k)][statistic] for k in STEP_COUNTS]
                fits[("part two", s, e, statistic)] = {"values": values, "fit": fit_if_defined(values)}
    entry = {}
    for s in SETS:
        for statistic in TWO_STATISTICS:
            entering, excluded = [], []
            for e in EXPECTED_EPISODES:
                first = stats[(s, e, STEP_COUNTS[0])]["crossings"]
                reasons = []
                if first < MIN_CROSSINGS_TO_ENTER:
                    reasons.append(f"{first} crossings at k {STEP_COUNTS[0]}, fewer than {MIN_CROSSINGS_TO_ENTER}")
                record = fits[("part two", s, e, statistic)]
                if record["fit"] is None:
                    reasons.append(f"the {TWO_SHORT_NAMES[statistic]} is zero or missing at some step count "
                                   f"({values_text(record['values'])})")
                if reasons:
                    excluded.append((e, reasons))
                else:
                    entering.append(e)
            entry[(s, statistic)] = {"entering": entering, "excluded": excluded}
    return {"stats": stats, "fits": fits, "entry": entry}


def values_text(values):
    """The values of a statistic at the step counts, for the list of episodes left out."""
    return ", ".join(f"k {k} {'missing' if v is None else f'{v:.6g}'}" for k, v in zip(STEP_COUNTS, values))


def relation(two, refine_exponents):
    """By parameter and memory, for every episode, the exponent of the number of jumps from the refinement run, the
    exponent of the number of crossings of the same set, and their difference, each None where a fit is undefined.
    No inclusion rule applies, so that no episode is chosen by a result."""
    rows = {}
    for (parameter, memory), s in RELATION_SETS.items():
        for e in EXPECTED_EPISODES:
            jumps = refine_exponents[(e, parameter, memory)]
            fit = two["fits"][("part two", s, e, "crossings")]["fit"]
            crossings = None if fit is None else fit["slope"]
            difference = None if jumps is None or crossings is None else jumps - crossings
            rows[(parameter, memory, e)] = (jumps, crossings, difference)
    return rows


def straddle_bracket(straddle, digest):
    """The straddling pairs: for each, whether either trajectory shows an event at or after the first sub-step at which
    their regimes differ, and the share p of the 401 regular values, at the memory off and 16 steps, whose trajectory
    shows an event at or after the start of the same frame. A pair whose regimes never differ has no such sub-step and
    enters neither the count nor the bracket. The bracket is the sum of p, as if the two trajectories were one, and the
    sum of 1 - (1 - p)^2, as if they were independent, each with the spread sqrt(sum q (1 - q)) of a sum of
    independent trials of probabilities q."""
    rows = []
    for e in sorted(straddle):
        row = straddle[e]
        flip = row["flip"]
        if flip < 0:
            rows.append({"episode": e, "flip": flip, "shown": None, "p": None, "independent": None})
            continue
        frame_start = (flip // STRADDLE_K) * STRADDLE_K
        events = digest.last_events[e]
        p = sum(1 for j in range(VALUE_COUNT) if events[j] >= frame_start) / VALUE_COUNT
        shown = row["last_event_lo"] >= flip or row["last_event_hi"] >= flip
        rows.append({"episode": e, "flip": flip, "shown": shown, "p": p, "independent": 1 - (1 - p) ** 2})
    compared = [r for r in rows if r["shown"] is not None]

    def total_and_spread(column):
        values = [r[column] for r in compared]
        return math.fsum(values), math.sqrt(math.fsum(q * (1 - q) for q in values))

    return {"rows": rows, "compared": len(compared), "shown": sum(1 for r in compared if r["shown"]),
            "same": total_and_spread("p"), "independent": total_and_spread("independent")}


THREE_STATISTICS = ("sign_share", "amplitude", "regime_share", "unconditioned", "peak")


def following_statistics(row):
    """The statistics of part three of one row, at the midpoint of the box."""
    pairs = row["following_pairs"]
    return {"sign_share": row["sign_changes"] / pairs if pairs else None,
            "amplitude": row["settled_amplitude"],
            "regime_share": row["regime_changes"] / row["substeps"] if row["substeps"] else None,
            "unconditioned": row["unconditioned_amplitude"], "peak": row["settled_peak"]}


def part_three(following):
    stats = {key: following_statistics(row) for key, row in following.items()}
    fits = {}
    for s in FOLLOWING_SETS:
        for e in EXPECTED_EPISODES:
            for statistic in THREE_STATISTICS:
                values = [stats[(s, e, k)][statistic] for k in STEP_COUNTS]
                fits[("part three", s, e, statistic)] = {"values": values, "fit": fit_if_defined(values)}
    entry = {name: stays_entry(following, sets) for name, sets in FORMULATIONS.items()}
    entry["threshold"] = threshold_entry(following)
    return {"stats": stats, "fits": fits, "entry": entry, "following": following}


def stays_entry(following, sets):
    """The episodes with at least ten following stays of at least one frame at one step per frame in both versions."""
    entering, excluded = [], []
    for e in EXPECTED_EPISODES:
        counts = [following[(s, e, STEP_COUNTS[0])]["stays_one_frame"] for s in sets]
        if all(count >= MIN_STAYS_TO_ENTER for count in counts):
            entering.append(e)
        else:
            excluded.append((e, [f"following stays of at least one frame at k {STEP_COUNTS[0]}: {counts[0]} with the "
                                 f"memory on, {counts[1]} with it off, fewer than {MIN_STAYS_TO_ENTER} in one"]))
    return {"entering": entering, "excluded": excluded}


def threshold_entry(following):
    entering, excluded = [], []
    for e in EXPECTED_EPISODES:
        changes = following[(THRESHOLD, e, STEP_COUNTS[0])]["regime_changes"]
        if changes >= MIN_THRESHOLD_CHANGES_TO_ENTER:
            entering.append(e)
        else:
            excluded.append((e, [f"{changes} changes of side at k {STEP_COUNTS[0]}, fewer than "
                                 f"{MIN_THRESHOLD_CHANGES_TO_ENTER}"]))
    return {"entering": entering, "excluded": excluded}


def analyze(inputs):
    """Everything the outputs report, and every disagreement of the checks of consistency."""
    one = inputs["one"]
    two = part_two(inputs["replays"], inputs["aggregates"])
    three = part_three(inputs["following"])
    problems = check_part_one(one)
    problems += check_part_two(inputs["replays"], inputs["aggregates"], inputs["regime_changes"])
    problems += check_straddle(inputs["straddle"], inputs["listed_pairs"])
    problems += check_part_three(inputs["following"], inputs["stays"], inputs["replays"])
    return {"one": one, "two": two, "three": three, "problems": problems,
            "relation": relation(two, inputs["refine_exponents"]),
            "straddle": straddle_bracket(inputs["straddle"], inputs["replays"]),
            "pairs": pair_totals(inputs["regime_changes"])}


def pair_totals(regime_changes):
    """The regime changes by ordered pair, summed over the episodes, by set, step count and scope."""
    totals = {}
    for (s, _, k, scope), by_pair in regime_changes.items():
        target = totals.setdefault((s, k, scope), {})
        for pair, count in by_pair.items():
            target[pair] = target.get(pair, 0) + count
    return totals


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------

def set_name(s):
    model, memory, parameter = s
    names = {"w99_sumo": "the SUMO formulation", "w99_chaudhari": "Chaudhari's formulation",
             "idm_step": "the model with one threshold"}
    memory_text = "" if memory == "none" else f", memory {memory}"
    return f"{names[model]}{memory_text}, along {parameter}"


def entry_text(report, entry, n_total, what, indent=0):
    pad = " " * indent
    report.add(f"{pad}{what}: {len(entry['entering'])} of {n_total} episodes enter")
    for e, reasons in entry["excluded"]:
        report.add(f"{pad}  episode {e} is left out: " + "; ".join(reasons))


def slopes_of(fits, part, s, statistic, episodes):
    return [fits[(part, s, e, statistic)]["fit"]["slope"] for e in episodes]


def marked_text(fits, part, s, statistic, episodes):
    marked = [e for e in episodes if fits[(part, s, e, statistic)]["fit"]["flagged"]]
    return (f"    fits marked because their largest residual exceeds log 1.5, a convention that removes nothing: "
            f"{len(marked)} of {len(episodes)}")


def part_one_lines(report, one, n_total):
    report.add("", "== Part one: the refinement test's exponents on Chaudhari's formulation along cc4",
               "The rules are those of analyze_refine.py. The version with the memory on is the model as written, "
               "which stores the sign of its last acceleration; with the memory off, its following regime returns "
               "plus cc7 when the leader is faster and minus cc7 otherwise. The formulation takes no time step, so it "
               "runs as the held computation of the refinement test does.")
    entry = one["entry"][(CURVE_PARAMETER, CURVE_ARM)]
    report.add(f"An episode enters only if its curves at k {STEP_COUNTS[0]}, memory on and off, each have at least "
               f"{ar.MIN_CHANGES_TO_ENTER} nonzero changes, and every curve has a nonzero change at every step count. "
               "Both inclusion rules are those of the refinement test, and the second is flagged there. "
               f"{len(entry['entering'])} of {n_total} episodes enter.")
    for episode, reasons, _ in entry["excluded"]:
        report.add(f"  episode {episode} is left out: " + "; ".join(reasons))
    entering = entry["entering"]
    for memory in MEMORIES:
        for statistic in ar.STATISTICS:
            report.add("", f"-- memory {memory}: exponent of the {ar.STATISTIC_NAMES[statistic]} ({statistic})")
            values = ar.slopes(one, CURVE_PARAMETER, CURVE_ARM, memory, statistic, entering)
            report.summary(ar.summarize(values, n_total), ar.pattern_for(CURVE_PARAMETER, memory, statistic))
            if entering:
                fits = [one["fits"][(e, CURVE_PARAMETER, CURVE_ARM, memory, statistic)]["fit"] for e in entering]
                ends = sorted(fit["ends"] for fit in fits)
                ratios = [sorted(fit["ratios"][i] for fit in fits) for i in range(len(STEP_COUNTS) - 1)]
                marked = [e for e, fit in zip(entering, fits) if fit["flagged"]]
                report.add(f"    median of the exponent from the two ends alone {ar.number(ar.median_of(ends))}; "
                           "medians of the ratios between neighbouring step counts "
                           + ", ".join(f"{ar.median_of(r):.4f}" for r in ratios),
                           "    fits marked because their largest residual exceeds log 1.5, a convention that "
                           f"removes nothing: {len(marked)} of {len(entering)}"
                           + (": " + ", ".join(map(str, marked)) if marked else ""))
    for statistic, pattern in ar.MEMORY_PAIRED_PATTERNS.items():
        differences = [on - off for on, off in zip(
            ar.slopes(one, CURVE_PARAMETER, CURVE_ARM, MEMORY_ON, statistic, entering),
            ar.slopes(one, CURVE_PARAMETER, CURVE_ARM, MEMORY_OFF, statistic, entering))]
        report.add("", f"-- exponent of the {ar.STATISTIC_NAMES[statistic]} ({statistic}), memory on minus memory "
                       "off, same episode")
        report.summary(ar.summarize(differences, n_total), pattern)
        report.add("    " + ar.paired_counts(differences, n_total))
    report.add("", "== Part one: the grid and the last place, as in the refinement test. The main computation named "
                   "below is the one computation of Chaudhari's formulation.")
    ar.grid_rows(report, one, ar.SCORE_SPEED)
    ar.flagged_and_failure_lines(report, one, ar.SCORE_SPEED)


def two_pattern(s, statistic, table):
    if statistic in ("crossings", "rate_p5"):
        where = "threshold" if s == THRESHOLD else s[2]
        return table[f"{statistic} {where}"]
    return ar.NO_PATTERN


TWO_NAMES = {"crossings": "number of crossings of the scanned comparison, summed over the 401 values",
             "rate_p5": "5th percentile of the rate at transversal crossings, pooled over the 401 values",
             "rate_median": "median of the rate at transversal crossings, pooled over the 401 values",
             "margin": "smallest margin over the 401 values"}


def part_two_lines(report, two, n_total, table):
    report.add("", "== Part two: how the trajectory crosses the surface of the scanned comparison",
               f"An episode enters a set and a statistic only if it has at least {MIN_CROSSINGS_TO_ENTER} crossings at "
               f"k {STEP_COUNTS[0]}, summed over the 401 values, and the statistic is above zero at every step count. "
               "Both inclusion rules are flagged. An episode with few crossings at one step and many at sixteen "
               "speaks against a fixed number of crossings, and the first rule leaves it out; a statistic that is "
               "zero at some step count cannot be fitted, and the second rule leaves it out. The rule for episodes "
               "left out counts both.")
    for s in SETS:
        for statistic in TWO_STATISTICS:
            entry = two["entry"][(s, statistic)]
            named = "; the interval named in advance" if s == SUMO_ON_CC4 and statistic == "crossings" else ""
            report.add("", f"-- {set_name(s)}: exponent of the {TWO_NAMES[statistic]}{named}")
            entry_text(report, entry, n_total, "entry", 4)
            values = slopes_of(two["fits"], "part two", s, statistic, entry["entering"])
            report.summary(ar.summarize(values, n_total), two_pattern(s, statistic, table))
            if entry["entering"]:
                report.add(marked_text(two["fits"], "part two", s, statistic, entry["entering"]))
    report.add("", "== The classes of crossing, totals over the episodes, a reading",
               "A crossing is transversal, pushed back, returning or unclassified. A crossing across which the change "
               "of the gated quantity is exactly zero is unclassified. The changes of regime by ordered pair, at the "
               "end of the report, count the changes that every comparison causes. The crossings at which the gap "
               "part of the SUMO formulation's closing test binds are found by a probe, a convention: cc3 is moved by "
               "one part in a thousand, and the gap part binds if that moves the flip value along cc4. A sub-step "
               "whose acceleration is 1e6 m/s^2 or more in size is unreadable and has no side; this inclusion rule is "
               "set by single precision. At k 1 the sub-steps next to a crossing lie one frame from it, so they "
               "enter the margin and can be near misses; at larger k they do not.")
    for s in SETS:
        for k in STEP_COUNTS:
            by_e = [two["stats"][(s, e, k)] for e in EXPECTED_EPISODES]
            total = sum(r["crossings"] for r in by_e)
            classes = {c: sum(r["classes"][c] for r in by_e) for c in by_e[0]["classes"]}
            shares = ", ".join(f"{c.replace('_', ' ')} {classes[c] / total:.4f}" if total else f"{c} undefined"
                               for c in classes)
            other = {c: sum(r["other"][c] for r in by_e) for c in by_e[0]["other"]}
            report.add(f"  {set_name(s)}, k {k:2d}: crossings {total} ({shares}); crossings at which the gap part "
                       f"binds {sum(r['gap_part'] for r in by_e)}; near misses {sum(r['near_misses'] for r in by_e)}; "
                       f"sub-steps without a flip value {other['no_flip_steps']}, unreadable "
                       f"{other['unreadable_steps']}; the floor binds {other['floor_binds']}, the clamp binds "
                       f"{other['clamp_binds']}")


def relation_lines(report, rows, crossing_values, n_total, table):
    report.add("", "== The relation between the jumps and the crossings",
               "For each episode, the exponent of the number of jumps of the SUMO formulation in the main computation, "
               "from the refinement run, less the exponent of the number of crossings of the same set here. Each "
               "sub-step has its own flip value at each crossing, so the number of jumps is about k times the number "
               "of crossings, whatever the second does. No inclusion rule applies; an episode is left out only where "
               f"a fit is undefined. Every episode's values are in {RELATION_FILE_NAME}.")
    for parameter in ("cc3", "cc4"):
        for memory in MEMORIES:
            differences = [rows[(parameter, memory, e)][2] for e in EXPECTED_EPISODES
                           if rows[(parameter, memory, e)][2] is not None]
            named = "; the interval named in advance" if parameter == "cc4" and memory == MEMORY_ON else ""
            report.add("", f"-- along {parameter}, memory {memory}: exponent of the jumps less exponent of the "
                           f"crossings{named}")
            for e in EXPECTED_EPISODES:
                jumps, crossings, difference = rows[(parameter, memory, e)]
                if difference is None:
                    reasons = (["the refinement run's fit of the number of jumps is undefined"] if jumps is None
                               else [])
                    if crossings is None:
                        values = crossing_values[(RELATION_SETS[(parameter, memory)], e)]
                        reasons.append(f"the number of crossings is zero at some step count ({values_text(values)})")
                    report.add(f"    episode {e} is left out: " + "; ".join(reasons))
            report.summary(ar.summarize(differences, n_total), table["relation"])


def straddle_lines(report, bracket, n_total):
    rows = bracket["rows"]
    same_total, same_spread = bracket["same"]
    independent_total, independent_spread = bracket["independent"]
    report.add("", "== The straddling pairs, a reading",
               "For each episode that entered the refinement test along cc4 in the main computation, the pair is the "
               "two neighbouring grid points across the largest jump of the curve with the memory off at 16 steps per "
               "frame. An event is a crossing that is pushed back or returns, or a near miss, at or after the first "
               "sub-step at which the two trajectories' regimes differ. The reference is a bracket. If the two "
               "trajectories were one, the expected number of pairs with an event would be the sum of p; if they "
               "were independent, the sum of 1 - (1 - p)^2. The spread of each is that of a sum of independent "
               "trials with those probabilities. The pair's event counts from the first sub-step at which the "
               "regimes differ, and p counts a regular value's event from the start of that sub-step's frame, as "
               "the procedure says. A pair whose regimes never differ has no such sub-step, so it enters neither the "
               "count nor the bracket; this is an inclusion rule. The theory gives no value, so the number is a "
               "reading.",
               f"  pairs: {len(rows)}, for {n_total} episodes of the run; {n_total - len(rows)} episodes have no pair",
               f"  pairs whose regimes never differ: {len(rows) - bracket['compared']}",
               f"  pairs with an event: {bracket['shown']} of the {bracket['compared']} pairs whose regimes differ; "
               f"{bracket['shown']} of the {n_total} episodes of the run, where an episode without a pair or whose "
               "pair's regimes never differ counts as showing no event",
               f"  as if one trajectory, the sum of p: {same_total:.4f}, spread {same_spread:.4f}",
               f"  as if independent, the sum of 1 - (1 - p)^2: {independent_total:.4f}, spread "
               f"{independent_spread:.4f}")
    paired = {r["episode"] for r in rows}
    for e in EXPECTED_EPISODES:
        if e not in paired:
            report.add(f"    episode {e} has no pair: it did not enter the refinement test along cc4 in the main "
                       "computation")
    for r in rows:
        if r["shown"] is None:
            report.add(f"    episode {r['episode']}: the regimes never differ")
        else:
            report.add(f"    episode {r['episode']}: first sub-step with different regimes {r['flip']}, event "
                       f"{ar.yes_no(r['shown'])}, p {r['p']:.4f}")


def undefined_fit_lines(report, fits, sets, statistic, candidates):
    """Lists each candidate episode that a row leaves out because a fit of one of the sets is undefined, with the
    values the rule saw."""
    for e in candidates:
        for s in sets:
            record = fits[("part three", s, e, statistic)]
            if record["fit"] is None:
                report.add(f"    episode {e} is left out: the statistic of {set_name(s)} is zero or missing at some "
                           f"step count ({values_text(record['values'])})")


def three_pattern(s, statistic, table):
    if statistic == "regime_share":
        return table["regime_share threshold"] if s == THRESHOLD else table["regime_share"]
    if statistic in ("sign_share", "amplitude"):
        return table[(statistic, s[1])]
    return ar.NO_PATTERN


THREE_NAMES = {"sign_share": "sign-change share in following",
               "amplitude": "settled amplitude, in frames where the leader's speed changes more slowly than cc7",
               "regime_share": "regime-change share",
               "unconditioned": "settled amplitude without the condition on the frames",
               "peak": "median settled peak"}


def part_three_lines(report, three, n_total, table):
    report.add("", "== Part three: chattering in the following regime, at the midpoint value of each set",
               f"A formulation's episode enters only if it has at least {MIN_STAYS_TO_ENTER} following stays of at "
               f"least one frame at k {STEP_COUNTS[0]} in both versions, and the statistic is above zero at every step "
               "count, a rule flagged as in part two; a paired row needs both versions' fits. The model with one "
               "threshold enters with at least "
               f"{MIN_THRESHOLD_CHANGES_TO_ENTER} changes of side at k {STEP_COUNTS[0]}. The condition of the settled "
               "amplitude on the frames is flagged, since it comes from the reading of the code and favours its "
               "pattern; the amplitude without it is reported beside it. With the memory off the following regime "
               "chatters on the sign of the speed difference, which is the surface of another comparison and does not "
               "touch the assumption on the scanned comparison.")
    fits = three["fits"]
    for name, sets in FORMULATIONS.items():
        entry = three["entry"][name]
        report.add("")
        entry_text(report, entry, n_total, f"{FORMULATION_NAMES[name]}")
        for s in sets:
            for statistic in ("sign_share", "amplitude", "regime_share", "unconditioned", "peak"):
                episodes = [e for e in entry["entering"] if fits[("part three", s, e, statistic)]["fit"]]
                named = ("; the interval named in advance" if name == NAMED_FORMULATION and s == sets[0]
                         and statistic == "regime_share" else "")
                report.add("", f"-- {set_name(s)}: exponent of the {THREE_NAMES[statistic]}{named}")
                undefined_fit_lines(report, fits, (s,), statistic, entry["entering"])
                report.summary(ar.summarize(slopes_of(fits, "part three", s, statistic, episodes), n_total),
                               three_pattern(s, statistic, table))
        on, off = sets
        for statistic in ("sign_share", "amplitude", "regime_share"):
            episodes = [e for e in entry["entering"]
                        if all(fits[("part three", t, e, statistic)]["fit"] for t in sets)]
            differences = [a - b for a, b in zip(slopes_of(fits, "part three", on, statistic, episodes),
                                                 slopes_of(fits, "part three", off, statistic, episodes))]
            pattern = table.get((statistic, "paired"), ar.NO_PATTERN)
            named = ("; the interval named in advance" if name == NAMED_FORMULATION and statistic == "sign_share"
                     else "")
            report.add("", f"-- {FORMULATION_NAMES[name]}: exponent of the {THREE_NAMES[statistic]}, memory on "
                           f"minus memory off, same episode{named}")
            undefined_fit_lines(report, fits, sets, statistic, entry["entering"])
            report.summary(ar.summarize(differences, n_total), pattern)
            report.add("    " + ar.paired_counts(differences, n_total))
    entry = three["entry"]["threshold"]
    episodes = [e for e in entry["entering"] if fits[("part three", THRESHOLD, e, "regime_share")]["fit"]]
    report.add("", f"-- {set_name(THRESHOLD)}: exponent of the regime-change share, the control whose answer the code "
                   "reading gives")
    entry_text(report, entry, n_total, "entry", 4)
    undefined_fit_lines(report, fits, (THRESHOLD,), "regime_share", entry["entering"])
    report.summary(ar.summarize(slopes_of(fits, "part three", THRESHOLD, "regime_share", episodes), n_total),
                   table["regime_share threshold"])
    following_reading_lines(report, three["following"])


def following_reading_lines(report, following):
    report.add("", "== Readings of the following regime at the midpoint, medians over every episode: the number of "
                   "following stays, the median stay in seconds, the settled amplitude, the same without the condition "
                   "on the frames, and the share of following sub-steps in frames whose leader's slope is at or above "
                   "cc7 in size.")

    def median_text(values):
        present = sorted(v for v in values if v is not None)
        return f"{ar.median_of(present):.6g}" if present else "undefined"

    for s in FOLLOWING_SETS[:-1]:
        for k in STEP_COUNTS:
            rows = [following[(s, e, k)] for e in EXPECTED_EPISODES]
            fast = [r["fast_leader_following_substeps"] / r["following_substeps"] if r["following_substeps"] else None
                    for r in rows]
            report.add(f"  {set_name(s)}, k {k:2d}: stays {median_text([r['stays'] for r in rows])}, stay seconds "
                       f"{median_text([r['median_stay_seconds'] for r in rows])}, settled amplitude "
                       f"{median_text([r['settled_amplitude'] for r in rows])}, without the condition "
                       f"{median_text([r['unconditioned_amplitude'] for r in rows])}, fast-leader share "
                       f"{median_text(fast)}")


def pair_lines(report, pairs):
    report.add("", "== Regime changes by ordered pair, summed over the episodes, a reading of which boundary of a "
                   "regime the changes cross")
    for scope in ("midpoint", "all"):
        for s in SETS:
            for k in STEP_COUNTS:
                by_pair = pairs.get((s, k, scope), {})
                text = ", ".join(f"{a} to {b} {n}" for (a, b), n in sorted(by_pair.items())) or "none"
                report.add(f"  {scope}, {set_name(s)}, k {k:2d}: {text}")


def consistency_lines(report, analysis):
    problems = analysis["problems"]
    report.add("", "== Checks of consistency",
               "Each is exact. The summary of part one against its rows; each aggregate of part two against the sum of "
               "its 401 replays; the regime changes by pair against the replays; the sub-steps of every replay of an "
               "episode at a step count, which must be equal; the midpoint trajectories along cc3 and cc4 of the SUMO "
               "formulation, which must be the same; part one's curves against part two's replays of Chaudhari's "
               "formulation at the values they share; the straddling pairs' objectives against the refinement run's "
               "at the same points, bit for bit; and part three's rows against the midpoint replays and the stays. "
               f"{len(problems)} disagreement(s).")
    report.add(*[f"  {where}: {text}" for where, text in problems[:300]])
    if len(problems) > 300:
        report.add(f"  and {len(problems) - 300} more")


def build_report(analysis, files):
    n_total = len(EXPECTED_EPISODES)
    table = patterns()
    report = ar.Report()
    consistency_lines(report, analysis)
    part_one_lines(report, analysis["one"], n_total)
    part_two_lines(report, analysis["two"], n_total, table)
    crossing_values = {(s, e): analysis["two"]["fits"][("part two", s, e, "crossings")]["values"]
                       for s in RELATION_SETS.values() for e in EXPECTED_EPISODES}
    relation_lines(report, analysis["relation"], crossing_values, n_total, table)
    straddle_lines(report, analysis["straddle"], n_total)
    part_three_lines(report, analysis["three"], n_total, table)
    pair_lines(report, analysis["pairs"])
    agree = not analysis["problems"]
    head = ["Report of the transversality test, written by analyze_second.py",
            f"This report prints {report.intervals} intervals.",
            f"Episodes of the run: {n_total}, at {RUN_RATE} frames per second; step counts "
            f"{', '.join(map(str, STEP_COUNTS))}; {VALUE_COUNT} values per set."]
    if agree:
        head.append("The checks of consistency agree, and the script exits with status 0.")
    else:
        head.append("A check of consistency disagrees, and the script exits with status 3. The disagreement is listed "
                    "below, and this report is not to be cited until it is explained.")
    head.append("Four intervals are named before the run, each for one statement, all of the SUMO formulation in the "
                "main computation: the exponent of the number of crossings along cc4 and the relation along cc4, with "
                "the memory on; the exponent of the regime-change share, with the memory on; and the paired row of the "
                "sign-change share, memory on minus memory off. "
                "The other intervals are shown beside them. Each interval misses its true value about 5 times in "
                "100.")
    head += ["", "== Files"]
    for label, path, digest in files:
        head += [f"{label}: {path}", f"  SHA-256 {digest}"]
    return head + report.lines, agree


# ---------------------------------------------------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------------------------------------------------

def fit_columns(record):
    fit = record["fit"]
    row = ["" if value is None else repr(value) for value in record["values"]]
    if fit is None:
        return row + [""] * (2 + len(STEP_COUNTS) - 1 + 2)
    return row + [repr(fit["slope"]), repr(fit["ends"])] + [repr(r) for r in fit["ratios"]] + [
        repr(fit["largest_residual"]), ar.yes_no(fit["flagged"])]


def exponent_rows(analysis):
    header = ["part", "model", "memory", "parameter", "episode", "statistic"]
    header += [f"value_k{k}" for k in STEP_COUNTS] + ["exponent_fit", "exponent_ends"]
    header += [f"ratio_k{later}_to_k{earlier}" for earlier, later in zip(STEP_COUNTS, STEP_COUNTS[1:])]
    header += ["largest_residual", "flagged"]
    rows: list[list[Any]] = [header]
    one = analysis["one"]["fits"]
    for e in EXPECTED_EPISODES:
        for memory in MEMORIES:
            for statistic in ar.STATISTICS:
                record = one[(e, CURVE_PARAMETER, CURVE_ARM, memory, statistic)]
                rows.append(["part one", CURVE_MODEL, memory, CURVE_PARAMETER, e, statistic] + fit_columns(record))
    for fits in (analysis["two"]["fits"], analysis["three"]["fits"]):
        for (part, s, episode, statistic), record in fits.items():
            rows.append([part, *s, episode, statistic] + fit_columns(record))
    return rows


def curve_rows(analysis):
    header = ["episode", "memory", "k", "rows", "C", "M", "Q", "X", "T", "changes_subgrid", "share_filled",
              "smallest_ulps", "failure_points", "failure_runs", "changes_to_or_from_failure",
              "equal_neighbouring_rows"]
    rows: list[list[Any]] = [header]
    for key in curve_keys():
        r = analysis["one"]["curves"][key]
        rows.append([key[0], key[3], key[4], r["rows"]] + ["" if r[s] is None else repr(r[s]) for s in "CMQXT"]
                    + [r["subgrid_count"], repr(r["share_filled"]),
                       "" if r["smallest_ulps"] is None else repr(r["smallest_ulps"]), r["failure_points"],
                       r["failure_runs"], r["to_or_from_failure"], r["repeated"]])
    return rows


def relation_rows(analysis):
    rows: list[list[Any]] = [["episode", "parameter", "memory", "jumps_exponent", "crossings_exponent", "difference"]]
    for (parameter, memory, e), values in sorted(analysis["relation"].items(), key=lambda item: (item[0][2],
                                                                                                item[0][:2])):
        rows.append([e, parameter, memory] + ["" if v is None else repr(v) for v in values])
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# The record of the refinement run
# ---------------------------------------------------------------------------------------------------------------------

def read_refine_record(path):
    """Returns the lines of the refinement run's record and a dictionary from a file's name to the checksums recorded
    for files of that name."""
    if not path.is_file():
        raise InputError(f"the refinement run's record {path} does not exist, so its files cannot be verified")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    checksums = {}
    for line, following in zip(lines, lines[1:]):
        line = line.strip()
        value = following.strip().lower()
        if (line.startswith(RECORD_CHECKSUM_PREFIX) and line.endswith(":") and len(value) == 64
                and all(character in "0123456789abcdef" for character in value)):
            name = line[len(RECORD_CHECKSUM_PREFIX):-1].replace("\\", "/").rsplit("/", 1)[-1]
            checksums.setdefault(name, []).append(value)
    return lines, checksums


def verify_against_record(path, checksums, record_path):
    """Refuses unless the file's SHA-256 checksum is the single one that the record gives for a file of its name."""
    recorded = checksums.get(path.name, [])
    if len(recorded) != 1:
        raise InputError(f"{record_path} records {len(recorded)} checksums for {path.name}, where exactly one is "
                         "needed")
    if not path.is_file():
        raise InputError(f"the file {path} does not exist")
    actual = sha256_of(path)
    if actual != recorded[0]:
        raise InputError(f"the SHA-256 checksum of {path} is {actual}, but {record_path} records {recorded[0]}; the "
                         "file is not the one of the refinement run, and it was not used")


def refine_record(record_path):
    """The checksums of the refinement run's record, after checking that its analysis exited with code 0."""
    record_lines, checksums = read_refine_record(record_path)
    if not any(line.startswith(RECORD_ANALYSIS_PASSED) for line in record_lines):
        raise InputError(f"{record_path} does not say that the refinement analysis exited with code 0, so its checks "
                         "of consistency disagreed or it did not run")
    return checksums


# ---------------------------------------------------------------------------------------------------------------------
# The two modes
# ---------------------------------------------------------------------------------------------------------------------

INPUT_FILE_NAMES = (CURVE_CHANGES_FILE_NAME, CURVE_SUMMARY_FILE_NAME, REPLAYS_FILE_NAME, TRANSVERSALITY_FILE_NAME,
                    REGIME_CHANGES_FILE_NAME, FOLLOWING_FILE_NAME, STAYS_FILE_NAME, STRADDLE_FILE_NAME)


def read_inputs(folder, refine_exponents):
    curves = read_curve_changes(folder / CURVE_CHANGES_FILE_NAME)
    summary = read_curve_summary(folder / CURVE_SUMMARY_FILE_NAME)
    one = ar.analyze(curves, summary, chaudhari_design(), EXPECTED_EPISODES)
    inputs = {"one": one, "aggregates": read_transversality(folder / TRANSVERSALITY_FILE_NAME),
              "regime_changes": read_regime_changes(folder / REGIME_CHANGES_FILE_NAME),
              "replays": read_replays(folder / REPLAYS_FILE_NAME, curves),
              "following": read_following(folder / FOLLOWING_FILE_NAME),
              "stays": read_stays(folder / STAYS_FILE_NAME),
              "straddle": read_straddle(folder / STRADDLE_FILE_NAME),
              "listed_pairs": read_program_pairs(folder / PROGRAM_RECORD_FILE_NAME),
              "refine_exponents": read_refine_exponents(refine_exponents)}
    return inputs


def run(input_folder, output_folder, ids_file, refine_exponents):
    input_folder = pathlib.Path(input_folder)
    output_folder = pathlib.Path(output_folder)
    ids_file = pathlib.Path(ids_file)
    refine_exponents = pathlib.Path(refine_exponents)
    names = (REPORT_FILE_NAME, EXPONENTS_FILE_NAME, CURVES_FILE_NAME, RELATION_FILE_NAME)
    outputs = [output_folder / name for name in names]
    if output_folder.exists() and not output_folder.is_dir():
        raise InputError(f"the output folder {output_folder} exists and is not a folder")
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise InputError("refusing to overwrite the existing output file(s) " + ", ".join(existing))
    record_path = refine_exponents.resolve().parent.parent / REFINE_RECORD_FILE_NAME
    verify_against_record(refine_exponents, refine_record(record_path), record_path)
    load_refine_script()
    ar.set_rate(RUN_RATE)
    try:
        ids = episode_list.check_ids_read(ids_file, input_folder)
    except episode_list.ListError as error:
        raise InputError(str(error)) from None
    set_expected_episodes(ids)
    ar.set_expected_episodes(ids)
    try:
        analysis = analyze(read_inputs(input_folder, refine_exponents))
    except ar.InputError as error:
        raise InputError(str(error)) from None
    script = pathlib.Path(__file__).resolve()
    files = [("this script", script, sha256_of(script)), ("analyze_refine.py, whose rules it uses", REFINE_SCRIPT,
                                                           sha256_of(REFINE_SCRIPT))]
    files += [(name, (input_folder / name).resolve(), sha256_of(input_folder / name))
              for name in INPUT_FILE_NAMES + (PROGRAM_RECORD_FILE_NAME,)]
    files += [("list of identifiers", ids_file.resolve(), sha256_of(ids_file)),
              ("the refinement run's exponents", refine_exponents.resolve(), sha256_of(refine_exponents))]
    lines, agree = build_report(analysis, files)
    output_folder.mkdir(parents=True, exist_ok=True)
    try:
        with open(outputs[0], "x", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        for path, rows in zip(outputs[1:], (exponent_rows(analysis), curve_rows(analysis), relation_rows(analysis))):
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


def largest_jump(points):
    """The neighbouring grid points between which the largest absolute change lies, among changes between points that
    are not failures, with a tie broken by the smaller index. Returns (index_lo, index_hi, objective_lo, objective_hi),
    or None if the curve has no nonzero change. A change between rows is a change between the grid point before the
    later row's index and that index, because the curve is flat between rows."""
    best = None
    for previous, current in zip(points, points[1:]):
        if previous[2] or current[2]:
            continue
        change = abs(current[1] - previous[1])
        if change > 0 and (best is None or change > best[0]):
            best = (change, current[0] - 1, current[0], previous[1], current[1])
    return None if best is None else best[1:]


def extract_straddle(refine_folder, list_file, ids_file):
    refine_folder = pathlib.Path(refine_folder)
    list_file = pathlib.Path(list_file)
    ids_file = pathlib.Path(ids_file)
    if list_file.exists():
        raise InputError(f"refusing to overwrite the existing file {list_file}")
    # The refinement test's script and its two files are verified against its record before the script is loaded and
    # before the files are read, so that a file changed since that run is not used.
    record_path = refine_folder.resolve().parent / REFINE_RECORD_FILE_NAME
    checksums = refine_record(record_path)
    verify_against_record(REFINE_SCRIPT, checksums, record_path)
    load_refine_script()
    verify_against_record(ids_file, checksums, record_path)
    try:
        ar.set_expected_episodes(episode_list.check_ids_read(ids_file, refine_folder))
    except episode_list.ListError as error:
        raise InputError(str(error)) from None
    verify_against_record(refine_folder / ar.CHANGES_FILE_NAME, checksums, record_path)
    verify_against_record(refine_folder / ar.SUMMARY_FILE_NAME, checksums, record_path)
    try:
        curves = ar.read_changes(refine_folder / ar.CHANGES_FILE_NAME)
        summary = ar.read_summary(refine_folder / ar.SUMMARY_FILE_NAME)
    except ar.InputError as error:
        raise InputError(f"the refinement test's output is malformed: {error}") from None
    if ar.RUN_RATE != RUN_RATE:
        raise InputError(f"the refinement run is at {ar.RUN_RATE} frames per second, where this test reads one at "
                         f"{RUN_RATE}")
    refine_analysis = ar.analyze(curves, summary)
    # The refinement test's two checks of consistency, recomputed here by its own script: the summary file against the
    # file of changes, and the main computation against the held computation at one step per frame.
    if refine_analysis["disagreements"] or refine_analysis["arm_differences"]:
        raise InputError(f"the refinement test's checks of consistency disagree: "
                         f"{len(refine_analysis['disagreements'])} disagreement(s) with its summary file and "
                         f"{len(refine_analysis['arm_differences'])} difference(s) between its computations at one "
                         "step per frame")
    entering = refine_analysis["entry"][("cc4", "main")]["entering"]
    rows = [list(STRADDLE_LIST_COLUMNS)]
    for episode in entering:
        found = largest_jump(curves[(episode, "cc4", "main", "off", STRADDLE_K)])
        if found is None:
            raise InputError(f"episode {episode} has no jump at k {STRADDLE_K} with the memory off")
        index_lo, index_hi, objective_lo, objective_hi = found
        rows.append([episode, index_lo, index_hi, repr(objective_lo), repr(objective_hi)])
    with open(list_file, "x", encoding="ascii", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    print(f"wrote {len(rows) - 1} straddling pairs, one for each of the {len(entering)} episodes of "
          f"{len(ar.EXPECTED_EPISODES)} that entered the refinement test along cc4, to {list_file}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Computes the exponents of the transversality test and reports them "
                                                 "beside the theory's values, or extracts its list of straddling "
                                                 "values with --extract-straddle.")
    parser.add_argument("--extract-straddle", action="store_true",
                        help="read the refinement test's output folder and write the list of straddling values")
    parser.add_argument("input_folder", help="the program's output folder, or the refinement test's with "
                                             "--extract-straddle")
    parser.add_argument("output", help="the folder for the report, or the list file with --extract-straddle")
    parser.add_argument("--episode-ids", required=True,
                        help="the list of identifiers of the run whose output folder is read")
    parser.add_argument("--refine-exponents", help="the refinement run's refine_exponents.csv; needed without "
                                                   "--extract-straddle")
    args = parser.parse_args(argv)
    try:
        if args.extract_straddle:
            if args.refine_exponents is not None:
                parser.error("--refine-exponents is not used with --extract-straddle")
            return extract_straddle(args.input_folder, args.output, args.episode_ids)
        if args.refine_exponents is None:
            parser.error("--refine-exponents is needed to analyse the program's output")
        return run(args.input_folder, args.output, args.episode_ids, args.refine_exponents)
    except InputError as error:
        print(f"analyze_second.py: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
