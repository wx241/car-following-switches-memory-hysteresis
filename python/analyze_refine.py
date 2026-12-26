"""Computes the exponents of the refinement test and reports them beside the theory's values and the controls.

Run it from any folder with
    python -I analyze_refine.py INPUT_FOLDER [INPUT_FOLDER ...] OUTPUT_FOLDER --episode-ids IDS_FILE
        [--design refinement|second-score]

Each INPUT_FOLDER holds the files that the program refine_test writes for the design given, which is the refinement
design unless --design says otherwise. A run is made in one part or in several, one folder each. IDS_FILE is the list
of identifiers of the run. With one part, the program's episode_ids_read.txt must hold exactly its identifiers. With
several, each part's episode_ids_read.txt must hold some of them, no identifier may be in two parts, and together the
parts must hold them all. The two files of the controls must be the same, byte for byte, in every part, since each
part computes the same controls; the script reads them from the first. Every episode that the parts read, as each
part's episodes_read.txt lists it, must lie in one and the same folder, so that parts of two runs on different files
of episodes are not joined.

The rate and the step counts. The script reads runs at 10 or 30 frames per second with the step counts 1, 2, 4, 8 and
16, so that the first step count is one step per frame. A run of the step counts 3 to 48 has no curve at one step per
frame and is refused. The rate comes from the column rate of the summary file, which must be one of RUN_RATES and the
same on every row of every part, and the column h of each row must be the step the program uses, the single-precision
frame interval divided by k. At k steps per frame and r frames per second a curve's grid has 8,000 k r / 10
intervals.

The designs. A curve is one score of one episode along one parameter, at one step count k, in one arm and with one
setting of the memory. The refinement design has the parameters cc3 and cc4, the arms main and held, and the score on
the speed. The second-score design has the parameter cc4, the arm main, and two scores of one replay, speed and
spacing. Both have the memory on and off and the step counts 1, 2, 4, 8 and 16. The controls are a made-up model on
the eight made-up episodes 0 to 7, along cc4 in the arm main, with the design's scores. The input must hold every
curve of the design exactly once, and the control files every curve of the controls; anything else is malformed.

The file of changes, CHANGES_FILE_NAME, and the controls' CONTROL_CHANGES_FILE_NAME, have one row per recorded point of
a curve. A curve's first row is its first point, at index 0, and every later row is a point whose score differs in its
bits from that of the point before it on the grid. So the score at any index equals the score of the last row at or
before that index. The columns are these.
    episode    the episode identifier, an integer.
    parameter  cc3 or cc4.
    arm        main or held.
    memory     on or off.
    k          the number of steps per frame, one of 1, 2, 4, 8 and 16.
    rate       the frame rate of the run's episodes, 10 or 30.
    h          the replay's step in seconds, checked in the summary file.
    score      speed or spacing.
    index      the index of the point on the grid, from 0 to 8,000 k r / 10.
    value      the parameter's value at the point. It is read and checked to be a number.
    objective  the curve's value under its score, a single-precision number printed as the shortest text of the
               double that equals it. The script rounds it to single precision, which changes nothing for such text
               and recovers the value from the shortest text of the single-precision number. A change is then the
               difference of two single-precision numbers, which a double holds exactly.
    failure    1 if the value is the failure value, a value that is not finite or that equals the largest
               single-precision number, and 0 otherwise. The script checks the flag against the value.
Within a curve the rows must increase in index. Other columns are ignored. Two neighbouring rows may hold zero and
negative zero, which are equal; such a pair forms a zero change, which enters no statistic, and the report counts it.

The summary files, SUMMARY_FILE_NAME and CONTROL_SUMMARY_FILE_NAME, have one row per curve, keyed by the first six
columns above, with the counts of SUMMARY_COUNT_COLUMNS. The script recomputes every count from the file of changes
and reports each disagreement.

What the script computes, for each curve: the absolute values of the nonzero changes between neighbouring points that
are both not failures, and from them five statistics, their number C, their median M, their 90th percentile Q, their
largest X and their sum T; the number of nonzero changes on the common points, the points of the grid at one step per
frame at 10 frames per second, which every grid shares, every (k r / 10)-th point; the share of the grid's intervals
that hold a nonzero change; and the smallest nonzero change in units of the last place of a single-precision number at
the larger of its two ends. For each episode, parameter, arm, memory, score and statistic it fits a straight line to the
logarithm of the statistic against the logarithm of k. The slope is the exponent. Beside it are the exponent from the
two ends alone and the four ratios between neighbouring step counts.

Which episodes enter. An episode enters a parameter, arm and score only if its curves at k 1, with the memory on and
with it off, each have at least MIN_CHANGES_TO_ENTER nonzero changes, and every one of its curves there has a nonzero
change at every step count. Every other episode is left out of that entry and is listed with the rule and the numbers
the rule saw. A median over episodes is reported three times: over the episodes that enter, with every episode left out
placed below all others, and with every episode left out placed above all others. A count of episodes has every
episode of the run as its denominator, and an episode left out is counted as showing no ordering.

How results are reported. Each median has an interval from the binomial distribution of the ranks, the widest whose
coverage is at least MEDIAN_INTERVAL_COVERAGE. Beside each interval the report prints the theory's value and the rival's
value of PATTERNS, where the table gives them, and whether the interval contains each. A paired quantity is a
difference per episode; the report gives its median with the interval and the numbers of episodes on which it is above
zero, below zero and exactly zero. The controls' exponents are printed beside the episodes' with the values known from
the controls' construction. The report states at its top how many intervals it holds.

OUTPUT_FOLDER receives the files below, and the script refuses to overwrite any of them.
    refine_report.txt             the report.
    refine_exponents.csv          one row per episode, parameter, arm, memory, score and statistic, with the rate.
    refine_curve_statistics.csv   one row per curve, with the rate and the step h.
    refine_control_exponents.csv  the same as refine_exponents.csv for the controls.

The exit status is 0 when the outputs are written and the checks of consistency agree: each summary file with its file
of changes, and, in the refinement design at 10 frames per second, the arms main and held at k 1, row for row, which
must be identical because there the held arm calls the kernel with the same step of 0.1 s. At 30 frames per second the
replay's step at k 1 is 1/30 s and the held arm's 0.1 s, so the arms are not compared. It is 3 when the outputs are
written and a check disagrees; the report lists where. It is 2 when the input is malformed, when an output file exists,
or when the arguments are wrong, and then nothing is written.
"""
import argparse
import array
import collections
import csv
import functools
import hashlib
import math
import pathlib
import statistics
import struct
import sys
from fractions import Fraction
from typing import Any

# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the place
# of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import episode_list  # noqa: E402

# The names of the input files and of their columns, as refine_test writes them.
CHANGES_FILE_NAME = "refine_changes.csv"
SUMMARY_FILE_NAME = "refine_summary.csv"
CONTROL_CHANGES_FILE_NAME = "refine_control_changes.csv"
CONTROL_SUMMARY_FILE_NAME = "refine_control_summary.csv"
COLUMN_EPISODE = "episode"
COLUMN_PARAMETER = "parameter"
COLUMN_ARM = "arm"
COLUMN_MEMORY = "memory"
COLUMN_STEP_COUNT = "k"
COLUMN_RATE = "rate"
COLUMN_STEP = "h"
COLUMN_SCORE = "score"
COLUMN_INDEX = "index"
COLUMN_VALUE = "value"
COLUMN_OBJECTIVE = "objective"
COLUMN_FAILURE = "failure"
COLUMN_POINTS = "points"
COLUMN_CHANGES_FULL = "changes_full"
COLUMN_CHANGES_SUBGRID = "changes_subgrid"
COLUMN_FAILURE_POINTS = "failure_points"
COLUMN_FAILURE_RUNS = "failure_runs"
COLUMN_FAILURE_CHANGES = "failure_changes"
COLUMN_ROWS = "rows"
KEY_COLUMNS = (COLUMN_EPISODE, COLUMN_PARAMETER, COLUMN_ARM, COLUMN_MEMORY, COLUMN_STEP_COUNT, COLUMN_SCORE)
SUMMARY_COUNT_COLUMNS = (COLUMN_POINTS, COLUMN_CHANGES_FULL, COLUMN_CHANGES_SUBGRID, COLUMN_FAILURE_POINTS,
                         COLUMN_FAILURE_RUNS, COLUMN_FAILURE_CHANGES, COLUMN_ROWS)

FAILURE_YES = "1"
FAILURE_NO = "0"
# The failure value, the largest single-precision number, as the program defines a failure.
LARGEST_SINGLE = struct.unpack("<f", bytes.fromhex("ffff7f7f"))[0]

# The names of the output files.
REPORT_FILE_NAME = "refine_report.txt"
EXPONENTS_FILE_NAME = "refine_exponents.csv"
CURVES_FILE_NAME = "refine_curve_statistics.csv"
CONTROL_EXPONENTS_FILE_NAME = "refine_control_exponents.csv"

# The designs, as refine_test names them.
Design = collections.namedtuple("Design", "name parameters arms scores")
REFINEMENT = Design("refinement", ("cc3", "cc4"), ("main", "held"), ("speed",))
SECOND_SCORE = Design("second-score", ("cc4",), ("main",), ("speed", "spacing"))
DESIGNS = {design.name: design for design in (REFINEMENT, SECOND_SCORE)}
SCORE_SPEED = "speed"
SCORE_SPACING = "spacing"


def control_design(design):
    """The controls of a design: cc4 in the arm main, with the design's scores."""
    return Design("control", ("cc4",), ("main",), design.scores)


# The made-up episodes of the controls, as refine_test builds them.
CONTROL_EPISODES = tuple(range(8))

# The episodes of the run, which set_expected_episodes sets from the run's list before any input is read.
EXPECTED_EPISODES = None
MEMORY_ON = "on"
MEMORY_OFF = "off"
MEMORIES = (MEMORY_ON, MEMORY_OFF)
STEP_COUNTS = (1, 2, 4, 8, 16)
# At k steps per frame and r frames per second a curve has 8,000 k r / 10 + 1 points, with indices 0 to 8,000 k r / 10.
GRID_INTERVALS_PER_STEP = 8000
# The frame rates of the runs the script reads, and the rate of the scoring, one instant every 0.1 s.
RUN_RATES = (10, 30)
SCORING_RATE = 10
# The rate of the run, which set_rate sets from the summary file before the curves are read.
RUN_RATE = None
ARM_NAMES = {"main": "main computation", "held": "held computation"}

STATISTICS = ("C", "M", "Q", "X", "T")
STATISTIC_NAMES = {
    "C": "number of nonzero changes",
    "M": "median change",
    "Q": "90th percentile of the changes",
    "X": "largest change",
    "T": "sum of the changes",
}

# The inclusion rule, the conventions and the interval named in advance.
# Inclusion rule: an episode enters only if its curves at k 1, memory on and off, have at least this many nonzero
# changes. It keeps the episodes on which the comparison is crossed often, so every episode it leaves out is counted
# by the rule for episodes left out.
MIN_CHANGES_TO_ENTER = 20
# Convention: a fit whose largest residual exceeds log 1.5 is marked. It removes nothing.
RESIDUAL_FLAG = math.log(1.5)
# Convention: the coverage of the interval for a median.
MEDIAN_INTERVAL_COVERAGE = Fraction(95, 100)
# Each statement rests on the interval of this parameter and arm, named before the run.
NAMED_PARAMETER = "cc4"
NAMED_ARM = "main"

# The words that no report prints.
FORBIDDEN_WORDS = ("holds", "fails", "passes", "verdict")

# The theory's value, the rival's value and the rival's mechanism, and the standing of each quantity.
Pattern = collections.namedtuple("Pattern", "theory rival mechanism standing")
NO_PATTERN = Pattern(None, None, None, "reading; the theory gives no value")

# Exponents of one statistic, by statistic and memory. The number of jumps depends on the parameter, below.
PATTERNS = {
    ("M", MEMORY_OFF): Pattern(-1.0, 0.0, "the jumps do not shrink", "implied"),
    ("M", MEMORY_ON): NO_PATTERN,
    ("X", MEMORY_ON): Pattern(0.0, None, None, "implied; the rival is read in the paired row of the memory"),
    ("X", MEMORY_OFF): Pattern(None, None, None, "reading; where a flip changes a later choice of regime, the theory "
                                                 "does not say that the jump shrinks"),
    ("T", MEMORY_OFF): Pattern(0.0, None, None, "implied under the assumption that the jumps that do not shrink are "
                                                "a vanishing share of the sum"),
    ("T", MEMORY_ON): Pattern(1.0, None, None, "implied under the assumption that the share of flips that change a "
                                               "held value does not fall with k"),
    ("Q", MEMORY_ON): Pattern(None, None, None, "reading; a convention, reported and not compared"),
    ("Q", MEMORY_OFF): Pattern(None, None, None, "reading; a convention, reported and not compared"),
}
COUNT_PATTERNS = {
    "cc4": Pattern(1.0, 0.0, "refining adds no flips", "implied"),
    "cc3": Pattern(1.0, 2.0, "the crossings themselves multiply with k", "implied under the assumption of transversal "
                                                                          "crossings, which is not claimed along cc3"),
}
# Paired rows: the memory on minus off, the held minus the main computation, and the spacing minus the speed.
MEMORY_PAIRED_PATTERNS = {
    "X": Pattern(None, 0.0, "the memory changes nothing", "reading with a known rival"),
    "T": Pattern(1.0, 0.0, "the memory changes nothing", "implied under the two assumptions of the sums"),
}
HELD_PAIRED_PATTERN = Pattern(0.0, None, None, "reading; 0 at first order in the step")
SCORE_PAIRED_PATTERN = Pattern(0.0, None, None, "reading; about 0")

# The controls' exponents, known from their construction, by score, memory and statistic; refine_test's self-test checks
# each. Under the score on the spacing, a sum in single precision, the jumps with the memory off come within a few units
# of its last place at 16 steps per frame, so only their number has a known exponent there.
CONTROL_KNOWN = {
    (SCORE_SPEED, MEMORY_OFF, "C"): 1.0, (SCORE_SPEED, MEMORY_OFF, "M"): -1.0, (SCORE_SPEED, MEMORY_OFF, "Q"): -1.0,
    (SCORE_SPEED, MEMORY_OFF, "X"): -1.0, (SCORE_SPEED, MEMORY_OFF, "T"): 0.0,
    (SCORE_SPEED, MEMORY_ON, "C"): 1.0, (SCORE_SPEED, MEMORY_ON, "M"): 0.0, (SCORE_SPEED, MEMORY_ON, "Q"): 0.0,
    (SCORE_SPEED, MEMORY_ON, "X"): 0.0, (SCORE_SPEED, MEMORY_ON, "T"): 1.0,
    (SCORE_SPACING, MEMORY_OFF, "C"): 1.0,
    (SCORE_SPACING, MEMORY_ON, "C"): 1.0, (SCORE_SPACING, MEMORY_ON, "M"): 0.0, (SCORE_SPACING, MEMORY_ON, "Q"): 0.0,
    (SCORE_SPACING, MEMORY_ON, "X"): 0.0, (SCORE_SPACING, MEMORY_ON, "T"): 1.0,
}


def pattern_for(parameter, memory, statistic):
    if statistic == "C":
        return COUNT_PATTERNS[parameter]
    return PATTERNS[(statistic, memory)]


class InputError(Exception):
    """The input is malformed, or an output file exists."""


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


def parse_int(text, what, where):
    try:
        return int(text)
    except ValueError:
        raise InputError(f"{where}: the {what} {text!r} is not an integer") from None


def parse_float(text, what, where):
    try:
        return float(text)
    except ValueError:
        raise InputError(f"{where}: the {what} {text!r} is not a number") from None


def to_single(value):
    """Rounds a double to the nearest single-precision number, as a C++ cast from double to float does."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def is_failure(objective):
    """True for the failure value, as the program defines it: not finite, or the largest single-precision number."""
    return not (-LARGEST_SINGLE <= objective < LARGEST_SINGLE)


def set_expected_episodes(ids):
    """Sets the identifiers of the episodes that the input must hold, from the list of the run."""
    global EXPECTED_EPISODES
    EXPECTED_EPISODES = tuple(ids)


def set_rate(rate):
    """Sets the frame rate of the run, which the grid and the common points follow."""
    global RUN_RATE
    if rate not in RUN_RATES:
        raise InputError(f"the run's rate {rate} is not one of {RUN_RATES}")
    RUN_RATE = rate


def grid_intervals(k):
    """The number of intervals of a curve at k steps per frame at the run's rate, 8,000 k r / 10."""
    return GRID_INTERVALS_PER_STEP * k * RUN_RATE // SCORING_RATE


def common_stride(k):
    """The distance between neighbouring common points of a curve at k steps per frame, k r / 10."""
    return k * RUN_RATE // SCORING_RATE


def expected_step(k):
    """The step h of the program at k steps per frame: the single-precision frame interval divided by k, rounded to
    single precision."""
    return to_single(to_single(1.0 / RUN_RATE) / k)


def read_rate(path):
    """The one rate of the rows of a table that the program wrote, from its column rate, before anything else is
    read."""
    rates = set()
    for line, row in read_table(path, (COLUMN_RATE,)):
        rates.add(parse_int(row[COLUMN_RATE], "rate", f"{path.name} line {line}"))
    if len(rates) != 1:
        raise InputError(f"{path} holds the rates {sorted(rates)}, where a run has one")
    return rates.pop()


class Points:
    """The recorded points of one curve, each (index, value, failure), kept in compact arrays. It is read like a list
    of tuples: by position, by slice, and in order."""

    def __init__(self):
        self.indices = array.array("q")
        self.values = array.array("d")
        self.failures = bytearray()

    def append(self, point):
        index, value, failure = point
        self.indices.append(index)
        self.values.append(value)
        self.failures.append(1 if failure else 0)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        if isinstance(position, slice):
            return [self[i] for i in range(*position.indices(len(self)))]
        return self.indices[position], self.values[position], bool(self.failures[position])

    def __iter__(self):
        return zip(self.indices, self.values, map(bool, self.failures))


def parse_curve_key(row, where, design, episodes):
    """Returns (episode, parameter, arm, memory, k, score) after checking each against the design."""
    episode = parse_int(row[COLUMN_EPISODE], "episode", where)
    if episode not in episodes:
        raise InputError(f"{where}: episode {episode} is not one of the {len(episodes)} listed episodes")
    for column, allowed in ((COLUMN_PARAMETER, design.parameters), (COLUMN_ARM, design.arms),
                            (COLUMN_MEMORY, MEMORIES), (COLUMN_SCORE, design.scores)):
        if row[column] not in allowed:
            raise InputError(f"{where}: the {column} {row[column]!r} is not one of {allowed}")
    k = parse_int(row[COLUMN_STEP_COUNT], "step count", where)
    if k not in STEP_COUNTS:
        raise InputError(f"{where}: the step count {k} is not one of {STEP_COUNTS}; this script reads the runs whose "
                         "first step count is one step per frame")
    if parse_int(row[COLUMN_RATE], "rate", where) != RUN_RATE:
        raise InputError(f"{where}: the rate {row[COLUMN_RATE]} is not the run's rate {RUN_RATE}")
    return episode, row[COLUMN_PARAMETER], row[COLUMN_ARM], row[COLUMN_MEMORY], k, row[COLUMN_SCORE]


def all_curve_keys(design=REFINEMENT, episodes=None):
    """Every curve of the design, as (episode, parameter, arm, memory, k)."""
    episodes = EXPECTED_EPISODES if episodes is None else episodes
    return [(episode, parameter, arm, memory, k)
            for episode in episodes for parameter in design.parameters for arm in design.arms
            for memory in MEMORIES for k in STEP_COUNTS]


def describe_key(key):
    episode, parameter, arm, memory, k = key
    return f"episode {episode} {parameter} arm {arm} memory {memory} k {k}"


def check_complete(by_score, path, design, episodes):
    """Checks that the file holds every curve of the design under every score."""
    for score in design.scores:
        found = by_score.get(score, {})
        missing = [key for key in all_curve_keys(design, episodes) if key not in found]
        if missing:
            shown = ", ".join(describe_key(key) for key in missing[:5])
            raise InputError(f"{path} lacks {len(missing)} curve(s) of the design under the score {score}, for "
                             f"example {shown}")


def read_changes_by_score(path, design, episodes):
    """Returns {score: {(episode, parameter, arm, memory, k): Points}}."""
    columns = KEY_COLUMNS + (COLUMN_RATE, COLUMN_INDEX, COLUMN_VALUE, COLUMN_OBJECTIVE, COLUMN_FAILURE)
    by_score = {score: {} for score in design.scores}
    for line, row in read_table(path, columns):
        where = f"{path.name} line {line}"
        *key, score = parse_curve_key(row, where, design, episodes)
        key = tuple(key)
        k = key[4]
        index = parse_int(row[COLUMN_INDEX], "index", where)
        if index < 0 or index > grid_intervals(k):
            raise InputError(f"{where}: the index {index} lies outside 0 to {grid_intervals(k)} for k {k}")
        parse_float(row[COLUMN_VALUE], "value", where)
        flag = row[COLUMN_FAILURE]
        if flag not in (FAILURE_YES, FAILURE_NO):
            raise InputError(f"{where}: the failure flag {flag!r} is neither {FAILURE_YES} nor {FAILURE_NO}")
        try:
            objective = to_single(parse_float(row[COLUMN_OBJECTIVE], "objective", where))
        except OverflowError:
            raise InputError(f"{where}: the objective {row[COLUMN_OBJECTIVE]!r} is beyond the range of single "
                             "precision") from None
        if (flag == FAILURE_YES) != is_failure(objective):
            raise InputError(f"{where}: the failure flag {flag} disagrees with the objective "
                             f"{row[COLUMN_OBJECTIVE]!r}")
        points = by_score[score].setdefault(key, Points())
        if not len(points) and index != 0:
            raise InputError(f"{where}: the first row of the curve {describe_key(key)} has index {index}, not 0")
        if len(points) and index <= points.indices[-1]:
            raise InputError(f"{where}: the index {index} of the curve {describe_key(key)} does not increase on the "
                             f"index {points.indices[-1]} before it")
        points.append((index, objective, flag == FAILURE_YES))
    check_complete(by_score, path, design, episodes)
    return by_score


def read_summary_by_score(path, design, episodes):
    """Returns {score: {(episode, parameter, arm, memory, k): {column: count}}}."""
    by_score = {score: {} for score in design.scores}
    for line, row in read_table(path, KEY_COLUMNS + (COLUMN_RATE, COLUMN_STEP) + SUMMARY_COUNT_COLUMNS):
        where = f"{path.name} line {line}"
        *key, score = parse_curve_key(row, where, design, episodes)
        key = tuple(key)
        if parse_float(row[COLUMN_STEP], "step", where) != expected_step(key[4]):
            raise InputError(f"{where}: the step h {row[COLUMN_STEP]} is not the program's step "
                             f"{expected_step(key[4])!r} at {RUN_RATE} frames per second and k {key[4]}")
        if key in by_score[score]:
            raise InputError(f"{where}: the curve {describe_key(key)} under the score {score} appears a second time")
        counts = {}
        for column in SUMMARY_COUNT_COLUMNS:
            counts[column] = parse_int(row[column], column, where)
            if counts[column] < 0:
                raise InputError(f"{where}: the count {column} is negative")
        by_score[score][key] = counts
    check_complete(by_score, path, design, episodes)
    return by_score


def ensure_rate(path):
    """Sets the run's rate from the column rate of a table, unless it is set already."""
    if RUN_RATE is None:
        set_rate(read_rate(path))


def read_changes(path):
    """The curves of the refinement design under the score on the speed, for the episodes of the run, at the rate of
    the run, which the file gives if it is not set."""
    ensure_rate(path)
    return read_changes_by_score(path, REFINEMENT, EXPECTED_EPISODES)[SCORE_SPEED]


def read_summary(path):
    """The summary of the refinement design under the score on the speed, for the episodes of the run, at the rate of
    the run, which the file gives if it is not set."""
    ensure_rate(path)
    return read_summary_by_score(path, REFINEMENT, EXPECTED_EPISODES)[SCORE_SPEED]


# ---------------------------------------------------------------------------------------------------------------------
# The statistics of one curve
# ---------------------------------------------------------------------------------------------------------------------

def single_ulp(value):
    """The distance from |value|, a single-precision number, to the next larger single-precision number."""
    magnitude = abs(value)
    bits = struct.unpack("<I", struct.pack("<f", magnitude))[0]
    return struct.unpack("<f", struct.pack("<I", bits + 1))[0] - magnitude


def walk_points(points):
    """Forms the changes of a sequence of recorded points.

    A change is formed only between two neighbouring recorded points that are both not failures, so no change is
    formed across a run of failure points, and a change to or from the failure value is counted apart. Returns the
    absolute values of the nonzero changes, the number of changes to or from a failure, the number of runs of failure
    points, the number of neighbouring rows that are not failures and whose values are equal, such as zero and negative
    zero, and the smallest nonzero change in units of the last place at the larger of its two ends, or None.
    """
    changes = []
    to_or_from_failure = 0
    failure_runs = 0
    repeated = 0
    smallest_ulps = None
    previous = None
    for _, objective, failure in points:
        if previous is not None and previous[1] != failure:
            to_or_from_failure += 1
        if failure and (previous is None or not previous[1]):
            failure_runs += 1
        if previous is not None and not failure and not previous[1]:
            change = abs(objective - previous[0])
            if change > 0:
                changes.append(change)
                ulps = change / single_ulp(max(abs(objective), abs(previous[0])))
                smallest_ulps = ulps if smallest_ulps is None else min(smallest_ulps, ulps)
            else:
                repeated += 1
        previous = (objective, failure)
    return changes, to_or_from_failure, failure_runs, repeated, smallest_ulps


def subgrid_points(points, k):
    """The recorded points that the common points see, the indices that are multiples of the common stride k r / 10.

    A recorded point holds its value from its index up to the index before the next recorded point, or to the end of
    the grid. It is seen on the common points if a multiple of the common stride lies in that stretch.
    """
    last_index = grid_intervals(k)
    stride = common_stride(k)
    seen = []
    for position in range(len(points)):
        index = points[position][0]
        end = points[position + 1][0] - 1 if position + 1 < len(points) else last_index
        if -(-index // stride) * stride <= end:
            seen.append(points[position])
    return seen


def median_of(sorted_values):
    """The median, taken as the mean of the two middle values when the count is even, or the lower of them when they
    are infinite with opposite signs, whose mean has no value."""
    n = len(sorted_values)
    middle = n // 2
    if n % 2:
        return sorted_values[middle]
    low, high = sorted_values[middle - 1], sorted_values[middle]
    if math.isinf(low) and math.isinf(high) and low != high:
        return low
    return (low + high) / 2


def curve_statistics(changes):
    """C, M, Q, X and T of the absolute values of the nonzero changes. Q is the value of rank ceil(0.9 C) in
    increasing order. M, Q, X and T are None when C is 0."""
    values = sorted(changes)
    count = len(values)
    if count == 0:
        return {"C": 0, "M": None, "Q": None, "X": None, "T": None}
    rank = (9 * count + 9) // 10
    return {"C": count, "M": median_of(values), "Q": values[rank - 1], "X": values[-1], "T": math.fsum(values)}


def count_failure_points(points, k):
    """The number of grid points with the failure value. A failure row holds up to the next row or the grid's end."""
    ends = [point[0] for point in points[1:]] + [grid_intervals(k) + 1]
    return sum(end - point[0] for point, end in zip(points, ends) if point[2])


def analyze_curve(points, k):
    changes, to_or_from_failure, failure_runs, repeated, smallest_ulps = walk_points(points)
    subgrid_changes = walk_points(subgrid_points(points, k))[0]
    result = curve_statistics(changes)
    result.update(rows=len(points), to_or_from_failure=to_or_from_failure, failure_runs=failure_runs,
                  failure_points=count_failure_points(points, k), repeated=repeated,
                  subgrid_count=len(subgrid_changes), smallest_ulps=smallest_ulps,
                  share_filled=result["C"] / grid_intervals(k))
    return result


def recomputed_counts(result, k):
    """The counts of a curve under the names of the summary file's columns."""
    return {COLUMN_POINTS: grid_intervals(k) + 1, COLUMN_CHANGES_FULL: result["C"],
            COLUMN_CHANGES_SUBGRID: result["subgrid_count"], COLUMN_FAILURE_POINTS: result["failure_points"],
            COLUMN_FAILURE_RUNS: result["failure_runs"], COLUMN_FAILURE_CHANGES: result["to_or_from_failure"],
            COLUMN_ROWS: result["rows"]}


# ---------------------------------------------------------------------------------------------------------------------
# The fit, the interval and the summaries over episodes
# ---------------------------------------------------------------------------------------------------------------------

def fit_power_law(values):
    """Fits log S = a + b log k by least squares over the step counts, for positive values S in their order.

    Returns the slope b, the exponent from the ends, log(S16 / S1) / log 16, the four ratios between consecutive step
    counts, the largest absolute residual of the fit in natural logarithms, and whether it exceeds RESIDUAL_FLAG.
    """
    xs = [math.log(k) for k in STEP_COUNTS]
    ys = [math.log(value) for value in values]
    x_mean = math.fsum(xs) / len(xs)
    y_mean = math.fsum(ys) / len(ys)
    sxx = math.fsum((x - x_mean) ** 2 for x in xs)
    sxy = math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    largest_residual = max(abs(y - (intercept + slope * x)) for x, y in zip(xs, ys))
    ends = math.log(values[-1] / values[0]) / math.log(STEP_COUNTS[-1] / STEP_COUNTS[0])
    ratios = [later / earlier for earlier, later in zip(values, values[1:])]
    return {"slope": slope, "ends": ends, "ratios": ratios, "largest_residual": largest_residual,
            "flagged": largest_residual > RESIDUAL_FLAG}


@functools.cache
def median_interval_ranks(n):
    """The ranks (l, n - l + 1) of the distribution-free interval for the median of n values, and its coverage.

    The interval runs from the l-th to the (n - l + 1)-th value in increasing order. Its coverage is 1 - 2 P(B <= l - 1)
    for B binomial with n trials and probability one half, computed exactly. The rank l is the largest whose coverage
    is at least MEDIAN_INTERVAL_COVERAGE. This gives the 19th to the 34th of 52. Returns None when no interval reaches
    the coverage, which happens for n of 5 or fewer.
    """
    best = None
    total = 2 ** n
    below = 0
    term = 1
    for low in range(1, (n + 1) // 2 + 1):
        below += term
        term = term * (n - low + 1) // low
        coverage = 1 - Fraction(2 * below, total)
        if coverage < MEDIAN_INTERVAL_COVERAGE:
            break
        best = (low, n - low + 1, coverage)
    return best


def median_and_interval(ordered):
    """The median of sorted values and its interval (low rank, high rank, coverage, low value, high value), or None
    for the interval."""
    ranks = median_interval_ranks(len(ordered)) if ordered else None
    if ranks is None:
        return (median_of(ordered) if ordered else None), None
    low, high, coverage = ranks
    return median_of(ordered), (low, high, coverage, ordered[low - 1], ordered[high - 1])


def summarize(values, n_total):
    """The summary of the values of the episodes that enter, out of n_total episodes of the run.

    Returns the number entering and left out, the median, the quartiles, the extremes and the interval of the median,
    and the median and interval with the episodes left out placed below all others and placed above all others. The
    quartiles are those of statistics.quantiles with the inclusive method.
    """
    ordered = sorted(values)
    n = len(ordered)
    left_out = n_total - n
    result: dict[str, Any] = {"n": n, "left_out": left_out, "values": ordered}
    if n == 0:
        result.update(median=None, interval=None, quartiles=None, extremes=None)
    else:
        result["median"], result["interval"] = median_and_interval(ordered)
        if any(math.isinf(value) for value in ordered):
            # With an infinite value the quartiles are taken by rank, since an interpolation has no value.
            result["quartiles"] = (ordered[(n - 1) // 4], ordered[(3 * (n - 1)) // 4])
        else:
            cuts = statistics.quantiles(ordered, n=4, method="inclusive") if n > 1 else [ordered[0]] * 3
            result["quartiles"] = (cuts[0], cuts[2])
        result["extremes"] = (ordered[0], ordered[-1])
    result["below"] = median_and_interval([-math.inf] * left_out + ordered)
    result["above"] = median_and_interval(ordered + [math.inf] * left_out)
    return result


def interval_contains(interval, value):
    return interval is not None and value is not None and interval[3] <= value <= interval[4]


# ---------------------------------------------------------------------------------------------------------------------
# The analysis of one score
# ---------------------------------------------------------------------------------------------------------------------

def entry_of(curve_results, design, episodes):
    """For each parameter and arm, the episodes that enter and those left out with the rule and the numbers it saw."""
    entry = {}
    for parameter in design.parameters:
        for arm in design.arms:
            entering, excluded = [], []
            for episode in episodes:
                reasons = []
                first = {memory: curve_results[(episode, parameter, arm, memory, STEP_COUNTS[0])]["C"]
                         for memory in MEMORIES}
                if any(first[memory] < MIN_CHANGES_TO_ENTER for memory in MEMORIES):
                    reasons.append(f"fewer than {MIN_CHANGES_TO_ENTER} nonzero changes at k {STEP_COUNTS[0]} "
                                   f"(memory on {first[MEMORY_ON]}, memory off {first[MEMORY_OFF]})")
                empty = [f"memory {memory} k {k}" for memory in MEMORIES for k in STEP_COUNTS
                         if curve_results[(episode, parameter, arm, memory, k)]["C"] == 0]
                if empty:
                    reasons.append("no nonzero change at " + ", ".join(empty))
                if reasons:
                    excluded.append((episode, reasons, bool(empty)))
                else:
                    entering.append(episode)
            entry[(parameter, arm)] = {"entering": entering, "excluded": excluded}
    return entry


def fits_of(curve_results, design, episodes):
    """The fit of each statistic of each episode, parameter, arm and memory; None where a value is not positive."""
    fits = {}
    for episode in episodes:
        for parameter in design.parameters:
            for arm in design.arms:
                for memory in MEMORIES:
                    for statistic in STATISTICS:
                        values = [curve_results[(episode, parameter, arm, memory, k)][statistic] for k in STEP_COUNTS]
                        defined = all(value is not None and value > 0 for value in values)
                        fit = fit_power_law([float(value) for value in values]) if defined else None
                        fits[(episode, parameter, arm, memory, statistic)] = {"values": values, "fit": fit}
    return fits


def objective_bits(objective):
    """The bits of a value, so that zero and negative zero differ, as they do in the program's comparison."""
    return struct.pack("<d", objective)


def arms_compared():
    """Whether the arms main and held are compared at one step per frame: only at 10 frames per second, where that step
    is the held arm's 0.1 s."""
    return RUN_RATE == SCORING_RATE


def compare_arms_at_one_step(curves, episodes):
    """The pairs of curves at one step per frame on which the arms main and held differ, as (episode, parameter, memory,
    description). At 10 frames per second the held arm calls the kernel there with the same step, so the rows must be
    identical."""
    differences = []
    k = STEP_COUNTS[0]
    for episode in episodes:
        for parameter in REFINEMENT.parameters:
            for memory in MEMORIES:
                main_rows = list(curves[(episode, parameter, "main", memory, k)])
                held_rows = list(curves[(episode, parameter, "held", memory, k)])
                text = None
                for position, (first, second) in enumerate(zip(main_rows, held_rows)):
                    if (first[0] != second[0] or objective_bits(first[1]) != objective_bits(second[1])
                            or first[2] != second[2]):
                        text = (f"row {position + 1} differs: index {first[0]}, value {first[1]!r} in the main arm; "
                                f"index {second[0]}, value {second[1]!r} in the held arm")
                        break
                if text is None and len(main_rows) != len(held_rows):
                    text = f"the main arm has {len(main_rows)} rows and the held arm {len(held_rows)}"
                if text is not None:
                    differences.append((episode, parameter, memory, text))
    return differences


def analyze(curves, summary, design=REFINEMENT, episodes=None):
    """Computes everything that the outputs report for one score. Returns a dictionary with the curves' results, the
    fits, the entry, the disagreements with the summary file and, for the refinement design, the differences of the
    arms at one step per frame."""
    episodes = EXPECTED_EPISODES if episodes is None else episodes
    curve_results = {key: analyze_curve(curves[key], key[4]) for key in all_curve_keys(design, episodes)}
    disagreements = []
    for key in all_curve_keys(design, episodes):
        mine = recomputed_counts(curve_results[key], key[4])
        for column in SUMMARY_COUNT_COLUMNS:
            if summary[key][column] != mine[column]:
                disagreements.append((key, column, summary[key][column], mine[column]))
    compared = design.arms == REFINEMENT.arms and arms_compared()
    arm_differences = compare_arms_at_one_step(curves, episodes) if compared else []
    return {"design": design, "episodes": tuple(episodes), "curves": curve_results,
            "fits": fits_of(curve_results, design, episodes), "entry": entry_of(curve_results, design, episodes),
            "disagreements": disagreements, "arm_differences": arm_differences}


def slopes(analysis, parameter, arm, memory, statistic, episodes, field="slope"):
    return [analysis["fits"][(episode, parameter, arm, memory, statistic)]["fit"][field] for episode in episodes]


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------

def number(value, digits=4):
    if value is None:
        return "undefined"
    if value == math.inf:
        return "above all"
    if value == -math.inf:
        return "below all"
    return f"{value:+.{digits}f}"


def yes_no(flag):
    return "yes" if flag else "no"


class Report:
    """The lines of a report and the number of intervals it prints."""

    def __init__(self):
        self.lines = []
        self.intervals = 0

    def add(self, *lines):
        self.lines.extend(lines)

    def interval_text(self, interval, n):
        if interval is None:
            return f"no interval reaches {float(MEDIAN_INTERVAL_COVERAGE):.0%} with {noun_count(n, 'value')}"
        self.intervals += 1
        low, high, coverage, low_value, high_value = interval
        return (f"{float(MEDIAN_INTERVAL_COVERAGE):.0%} interval {number(low_value)} to {number(high_value)} "
                f"(values {low} to {high} in order, coverage {float(coverage):.4f})")

    def summary(self, result, pattern, indent=4, noun="episodes"):
        """The lines of a summary from summarize, with the facts of the pattern."""
        pad = " " * indent
        if pattern is not None:
            self.add(pad + pattern_text(pattern))
        if result["n"] == 0:
            self.add(pad + f"no {noun} enter; {result['left_out']} left out")
            return
        entering = f"the {result['n']} {noun} that enter" if result["n"] != 1 else f"the 1 {noun[:-1]} that enters"
        self.add(pad + f"over {entering}: median {number(result['median'])}, "
                 f"{self.interval_text(result['interval'], result['n'])}; quartiles "
                 f"{number(result['quartiles'][0])} and {number(result['quartiles'][1])}; extremes "
                 f"{number(result['extremes'][0])} and {number(result['extremes'][1])}")
        if result["interval"] is None and result["n"] < 6:
            self.add(pad + "the values: " + ", ".join(number(value) for value in result["values"]))
        if pattern is not None:
            self.add(pad + facts_text(result["interval"], pattern))
        if result["left_out"]:
            self.add(pad + self.lost_text(result))
            bound = bound_of(result)
            if pattern is not None and bound is not None:
                self.add(pad + facts_text(bound, pattern, "the bound"))

    def lost_text(self, result):
        below_median, below = result["below"]
        above_median, above = result["above"]
        n_total = result["n"] + result["left_out"]
        below_text = self.interval_text(below, n_total)
        above_text = self.interval_text(above, n_total)
        bound = (f"; the bound from the {noun_count(result['left_out'], 'episode')} left out runs from "
                 f"{number(below[3])} to {number(above[4])}" if below and above else "")
        return (f"with the {noun_count(result['left_out'], 'episode')} left out placed below all others: median "
                f"{number(below_median)}, {below_text}; placed above all others: median {number(above_median)}, "
                f"{above_text}{bound}")


def noun_count(n, noun):
    return f"{n} {noun}" + ("" if n == 1 else "s")


def pattern_text(pattern):
    theory = "none" if pattern.theory is None else f"{pattern.theory:g}"
    rival = "none" if pattern.rival is None else f"{pattern.rival:g}, if {pattern.mechanism}"
    return f"the theory's value {theory}; the rival's value {rival}; standing: {pattern.standing}"


def bound_of(result):
    """The bound on what the episodes left out could do to the interval of the median: the lower end with them placed
    below all others and the upper end with them placed above, in the form of an interval, or None."""
    below, above = result["below"][1], result["above"][1]
    if below is None or above is None:
        return None
    return (below[0], above[1], min(below[2], above[2]), below[3], above[4])


def facts_text(interval, pattern, what="the interval"):
    """The facts of the definition of a contradiction: whether the interval contains the theory's value and whether it
    contains the rival's. Without an interval no fact is given."""
    if interval is None and (pattern.theory is not None or pattern.rival is not None):
        return "with no interval, the values are given and not compared with the theory's or the rival's value"
    facts = []
    if pattern.theory is not None:
        facts.append(f"{what} contains the theory's value: {yes_no(interval_contains(interval, pattern.theory))}")
    if pattern.rival is not None:
        facts.append(f"{what} contains the rival's value: {yes_no(interval_contains(interval, pattern.rival))}")
    return "; ".join(facts) if facts else "the theory and the table give no value to compare"


def paired_counts(differences, n_total):
    above = sum(1 for d in differences if d > 0)
    below = sum(1 for d in differences if d < 0)
    zero = len(differences) - above - below
    left_out = n_total - len(differences)
    return (f"above zero on {above} of {n_total} episodes, below zero on {below}, exactly zero on {zero}; "
            f"{noun_count(left_out, 'episode')} left out, counted as neither above nor below")


def control_line(control, score, memory, statistic):
    """The controls' median exponent beside the value known from their construction."""
    if control is None:
        return None
    analysis = control[score]
    entering = analysis["entry"][("cc4", "main")]["entering"]
    values = sorted(slopes(analysis, "cc4", "main", memory, statistic, entering))
    known = CONTROL_KNOWN.get((score, memory, statistic))
    median = number(median_of(values)) if values else "undefined"
    known_text = (f"the value known from the construction {known:g}" if known is not None else
                  "no value is known here, since the jumps come near the last place of the score")
    return (f"controls, the made-up model with known exponents: median {median} over {len(values)} of "
            f"{len(CONTROL_EPISODES)} control episodes; {known_text}")


def exponent_rows(report, analysis, control, score, n_total):
    """The rows of the table of patterns, for each parameter, arm, memory and statistic."""
    design = analysis["design"]
    for parameter in design.parameters:
        for arm in design.arms:
            entering = analysis["entry"][(parameter, arm)]["entering"]
            for memory in MEMORIES:
                for statistic in STATISTICS:
                    is_named = (parameter, arm) == (NAMED_PARAMETER, NAMED_ARM)
                    named = "; the interval named in advance" if is_named else ""
                    report.add("", f"-- {parameter}, {ARM_NAMES[arm]}, memory {memory}, score {score}: exponent of "
                                   f"the {STATISTIC_NAMES[statistic]} ({statistic}){named}")
                    report.summary(summarize(slopes(analysis, parameter, arm, memory, statistic, entering), n_total),
                                   pattern_for(parameter, memory, statistic))
                    ends = sorted(slopes(analysis, parameter, arm, memory, statistic, entering, "ends"))
                    if ends:
                        ratios = [sorted(analysis["fits"][(e, parameter, arm, memory, statistic)]["fit"]["ratios"][i]
                                         for e in entering) for i in range(len(STEP_COUNTS) - 1)]
                        report.add(f"    median of the exponent from the two ends alone {number(median_of(ends))}; "
                                   "medians of the ratios between neighbouring step counts "
                                   + ", ".join(f"{median_of(r):.4f}" for r in ratios))
                    line = control_line(control, score, memory, statistic) if parameter == "cc4" else None
                    if line:
                        report.add("    " + line)


def memory_paired_rows(report, analysis, score, n_total):
    """The differences of the exponents, memory on minus memory off, on the same episode."""
    design = analysis["design"]
    for parameter in design.parameters:
        for arm in design.arms:
            entering = analysis["entry"][(parameter, arm)]["entering"]
            for statistic, pattern in MEMORY_PAIRED_PATTERNS.items():
                differences = [on - off for on, off in zip(
                    slopes(analysis, parameter, arm, MEMORY_ON, statistic, entering),
                    slopes(analysis, parameter, arm, MEMORY_OFF, statistic, entering))]
                report.add("", f"-- {parameter}, {ARM_NAMES[arm]}, score {score}: exponent of the "
                               f"{STATISTIC_NAMES[statistic]} ({statistic}), memory on minus memory off, same episode")
                report.summary(summarize(differences, n_total), pattern)
                report.add("    " + paired_counts(differences, n_total))


def held_paired_rows(report, analysis, n_total):
    """The differences of each exponent, held minus main computation, on the episodes that enter both."""
    for parameter in REFINEMENT.parameters:
        main_in = set(analysis["entry"][(parameter, "main")]["entering"])
        both = [e for e in analysis["entry"][(parameter, "held")]["entering"] if e in main_in]
        for memory in MEMORIES:
            for statistic in STATISTICS:
                differences = [held - main for held, main in zip(
                    slopes(analysis, parameter, "held", memory, statistic, both),
                    slopes(analysis, parameter, "main", memory, statistic, both))]
                report.add("", f"-- {parameter}, memory {memory}: exponent of the {STATISTIC_NAMES[statistic]} "
                               f"({statistic}), held minus main computation, same episode")
                report.summary(summarize(differences, n_total), HELD_PAIRED_PATTERN)
                report.add("    " + paired_counts(differences, n_total))


def grid_rows(report, analysis, score):
    """The guards of the number of jumps: the changes on the points every grid shares, the share of the grid's
    intervals that hold a change, and the smallest change in units of the last place."""
    design = analysis["design"]
    curves = analysis["curves"]
    episodes = analysis["episodes"]
    for parameter in design.parameters:
        for arm in design.arms:
            for memory in MEMORIES:
                for k in STEP_COUNTS:
                    results = [curves[(e, parameter, arm, memory, k)] for e in episodes]
                    full = sorted(r["C"] for r in results)
                    shared = sorted(r["subgrid_count"] for r in results)
                    share = sorted(r["share_filled"] for r in results)
                    ulps = sorted(r["smallest_ulps"] for r in results if r["smallest_ulps"] is not None)
                    ulps_text = f"{median_of(ulps):.1f}" if ulps else "undefined"
                    report.add(f"{parameter} {ARM_NAMES[arm]} memory {memory} score {score} k {k:2d}: medians over "
                               f"{len(results)} episodes: nonzero changes {median_of(full):g}, of them on the shared "
                               f"points {median_of(shared):g}, share of intervals with a change "
                               f"{median_of(share):.5f}; "
                               f"smallest change {ulps_text} units of the last place, over the "
                               f"{len(ulps)} episodes with a change")


def consistency_lines(report, named_analyses):
    """The checks of consistency of every analysis. Returns whether all agree."""
    agree = True
    for name, analysis in named_analyses:
        disagreements = analysis["disagreements"]
        agree = agree and not disagreements and not analysis["arm_differences"]
        report.add(f"{name}: the summary file disagrees with the file of changes in {len(disagreements)} place(s).")
        for key, column, theirs, mine in disagreements[:200]:
            report.add(f"  {describe_key(key)}: {column} is {theirs} in the summary file and {mine} recomputed")
        repeated = sum(1 for result in analysis["curves"].values() if result["repeated"])
        report.add(f"  Neighbouring rows that are not failures and whose values are equal occur in {repeated} "
                   "curve(s); they form zero changes, which enter no statistic.")
        if analysis["design"].arms == REFINEMENT.arms and not arms_compared():
            report.add(f"{name}: the main and the held computation are not compared, since at {RUN_RATE} frames per "
                       f"second the replay's step at k {STEP_COUNTS[0]} is not the held arm's 0.1 s.")
        elif analysis["design"].arms == REFINEMENT.arms:
            differences = analysis["arm_differences"]
            report.add(f"{name}: the main and the held computation differ at k {STEP_COUNTS[0]} on "
                       f"{len(differences)} of {len(analysis['episodes']) * len(REFINEMENT.parameters) * 2} pairs "
                       "of curves, where they must be identical.")
            for episode, parameter, memory, text in differences[:200]:
                report.add(f"  episode {episode} {parameter} memory {memory}: {text}")
    return agree


def entry_lines(report, analysis, score):
    report.add(f"An episode enters a parameter and an arm only if its curves at k {STEP_COUNTS[0]}, memory on and off, "
               f"each have at least {MIN_CHANGES_TO_ENTER} nonzero changes, and every curve of it has a nonzero "
               "change at every step count. This is an inclusion rule, and the episodes it leaves out are counted by "
               "the rule for episodes left out.")
    for (parameter, arm), record in analysis["entry"].items():
        report.add(f"{parameter}, {ARM_NAMES[arm]}, score {score}: {len(record['entering'])} of "
                   f"{len(analysis['episodes'])} enter")
        for episode, reasons, _ in record["excluded"]:
            report.add(f"  episode {episode} is left out: " + "; ".join(reasons))


def flagged_and_failure_lines(report, analysis, score):
    design = analysis["design"]
    report.add("", f"== Fits marked because their largest residual exceeds log 1.5, a convention that removes nothing "
                   f"(score {score})")
    for parameter in design.parameters:
        for arm in design.arms:
            entering = analysis["entry"][(parameter, arm)]["entering"]
            for memory in MEMORIES:
                for statistic in STATISTICS:
                    marked = [e for e in entering
                              if analysis["fits"][(e, parameter, arm, memory, statistic)]["fit"]["flagged"]]
                    report.add(f"{parameter}, {ARM_NAMES[arm]}, memory {memory}, {statistic}: {len(marked)} of "
                               f"{len(entering)} entering episodes marked" + (": " + ", ".join(map(str, marked))
                                                                              if marked else ""))
    report.add("", f"== Failure points, totals over all episodes (score {score}). A change to or from the failure "
                   "value is not a jump, and no change is formed across a run of failure points.")
    for parameter in design.parameters:
        for arm in design.arms:
            for memory in MEMORIES:
                for k in STEP_COUNTS:
                    results = [analysis["curves"][(e, parameter, arm, memory, k)] for e in analysis["episodes"]]
                    report.add(f"{parameter} {ARM_NAMES[arm]} memory {memory} k {k:2d}: runs of failure points "
                               f"{sum(r['failure_runs'] for r in results)}, changes to or from a failure "
                               f"{sum(r['to_or_from_failure'] for r in results)}, curves with a failure run "
                               f"{sum(1 for r in results if r['failure_runs'])}")


def score_paired_rows(report, analyses, n_total):
    """The differences of each exponent, spacing minus speed, on the episodes that enter under both scores, and the
    curves on which the two scores have different numbers of jumps."""
    speed, spacing = analyses[SCORE_SPEED], analyses[SCORE_SPACING]
    speed_in = set(speed["entry"][("cc4", "main")]["entering"])
    both = [e for e in spacing["entry"][("cc4", "main")]["entering"] if e in speed_in]
    report.add(f"{len(both)} of {n_total} episodes enter under both scores and are compared.")
    for memory in MEMORIES:
        for statistic in STATISTICS:
            differences = [b - a for a, b in zip(slopes(speed, "cc4", "main", memory, statistic, both),
                                                 slopes(spacing, "cc4", "main", memory, statistic, both))]
            report.add("", f"-- cc4, main computation, memory {memory}: exponent of the {STATISTIC_NAMES[statistic]} "
                           f"({statistic}), score spacing minus score speed, same episode")
            report.summary(summarize(differences, n_total), SCORE_PAIRED_PATTERN)
            report.add("    " + paired_counts(differences, n_total))
    report.add("", "== The number of jumps under the two scores. The positions of the jumps belong to the model, so "
                   "the numbers are equal except where a flip's effect on one score is exactly zero.")
    for memory in MEMORIES:
        for k in STEP_COUNTS:
            gaps = [spacing["curves"][(e, "cc4", "main", memory, k)]["C"]
                    - speed["curves"][(e, "cc4", "main", memory, k)]["C"] for e in speed["episodes"]]
            differ = [g for g in gaps if g]
            largest = max((abs(g) for g in differ), default=0)
            report.add(f"memory {memory} k {k:2d}: the numbers differ on {len(differ)} of {len(gaps)} curves; the "
                       f"largest difference is {largest}, and the sum of the differences, spacing minus speed, is "
                       f"{sum(gaps)}")


# ---------------------------------------------------------------------------------------------------------------------
# The two reports
# ---------------------------------------------------------------------------------------------------------------------

def report_head(design, agree, inputs, n_total, n_parts):
    head = [f"Report of the refinement test, design {design.name}, written by analyze_refine.py",
            f"Episodes of the run: {n_total}, at {RUN_RATE} frames per second, in {n_parts} part(s). At k steps per "
            f"frame a curve has {GRID_INTERVALS_PER_STEP} k {RUN_RATE} / {SCORING_RATE} intervals, and the step h is "
            f"1 / ({RUN_RATE} k) s in single precision."]
    if agree:
        head.append("The checks of consistency agree, and the script exits with status 0.")
    else:
        head.append("A check of consistency disagrees, and the script exits with status 3. The disagreement is "
                    "listed below, and this report is not to be cited until it is explained.")
    head.append("Each statement rests on the interval of cc4 in the main computation, named before the run; the "
                "other intervals are shown beside it. Each interval misses its true value about 5 times in 100.")
    head += ["", "== Files"]
    for label, path, digest in inputs:
        head += [f"{label}: {path}", f"  SHA-256 {digest}"]
    return head


def build_report(design, analyses, controls, inputs, n_parts=1):
    """The report's lines and whether every check agrees. analyses and controls map each score to its analysis."""
    n_total = len(EXPECTED_EPISODES)
    report = Report()
    report.add("", "== Checks of consistency")
    agree = consistency_lines(report, [(f"Score {s}", analyses[s]) for s in design.scores]
                              + [(f"Controls, score {s}", controls[s]) for s in design.scores])
    for score in design.scores:
        report.add("", f"== Entry of the episodes, score {score}")
        entry_lines(report, analyses[score], score)
    for score in design.scores:
        report.add("", f"== Exponents beside the theory's values and the controls, score {score}")
        exponent_rows(report, analyses[score], controls, score, n_total)
        report.add("", f"== Paired rows of the memory, score {score}")
        memory_paired_rows(report, analyses[score], score, n_total)
    if design.arms == REFINEMENT.arms:
        report.add("", "== Paired rows of the computations")
        held_paired_rows(report, analyses[SCORE_SPEED], n_total)
    if SCORE_SPACING in design.scores:
        report.add("", "== Paired rows of the scores")
        score_paired_rows(report, analyses, n_total)
    for score in design.scores:
        report.add("", f"== The grid and the last place, score {score}")
        grid_rows(report, analyses[score], score)
        flagged_and_failure_lines(report, analyses[score], score)
    head = report_head(design, agree, inputs, n_total, n_parts)
    head.insert(1, f"This report prints {report.intervals} intervals.")
    return head + report.lines, agree


# ---------------------------------------------------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------------------------------------------------

def exponent_table(analyses, design):
    header = ["episode", "parameter", "arm", "memory", "score", "rate", "statistic", "enters"]
    header += [f"value_k{k}" for k in STEP_COUNTS]
    header += ["exponent_fit", "exponent_ends"]
    header += [f"ratio_k{later}_to_k{earlier}" for earlier, later in zip(STEP_COUNTS, STEP_COUNTS[1:])]
    header += ["largest_residual", "flagged"]
    rows: list[list[Any]] = [header]
    for score in design.scores:
        analysis = analyses[score]
        for episode in analysis["episodes"]:
            for parameter in design.parameters:
                for arm in design.arms:
                    enters = episode in analysis["entry"][(parameter, arm)]["entering"]
                    for memory in MEMORIES:
                        for statistic in STATISTICS:
                            record = analysis["fits"][(episode, parameter, arm, memory, statistic)]
                            fit = record["fit"]
                            row: list[Any] = [episode, parameter, arm, memory, score, RUN_RATE, statistic,
                                              yes_no(enters)]
                            row += ["" if value is None else repr(value) for value in record["values"]]
                            if fit is None:
                                row += [""] * (2 + len(STEP_COUNTS) - 1 + 2)
                            else:
                                row += [repr(fit["slope"]), repr(fit["ends"])] + [repr(r) for r in fit["ratios"]]
                                row += [repr(fit["largest_residual"]), yes_no(fit["flagged"])]
                            rows.append(row)
    return rows


def curve_table(analyses, design):
    header = ["episode", "parameter", "arm", "memory", "k", "rate", "h", "score", "rows", "C", "M", "Q", "X", "T",
              "changes_subgrid", "share_filled", "smallest_ulps", "failure_points", "failure_runs",
              "changes_to_or_from_failure", "equal_neighbouring_rows"]
    rows: list[list[Any]] = [header]
    for score in design.scores:
        analysis = analyses[score]
        for key in all_curve_keys(design, analysis["episodes"]):
            r = analysis["curves"][key]
            rows.append(list(key) + [RUN_RATE, repr(expected_step(key[4])), score, r["rows"]]
                        + ["" if r[s] is None else repr(r[s]) for s in STATISTICS]
                        + [r["subgrid_count"], repr(r["share_filled"]),
                           "" if r["smallest_ulps"] is None else repr(r["smallest_ulps"]), r["failure_points"],
                           r["failure_runs"], r["to_or_from_failure"], r["repeated"]])
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------

CONTROL_FILE_NAMES = (CONTROL_CHANGES_FILE_NAME, CONTROL_SUMMARY_FILE_NAME)
RUN_FILE_NAMES = (CHANGES_FILE_NAME, SUMMARY_FILE_NAME)


def part_episodes(input_folders, ids_file):
    """The identifiers of the run and of each part, after checking that the parts hold the run's identifiers, each in
    one part only. With one part, its episode_ids_read.txt must hold exactly the bytes of the list."""
    try:
        if len(input_folders) == 1:
            ids = episode_list.check_ids_read(ids_file, input_folders[0])
            return ids, [tuple(ids)]
        ids = episode_list.read_episode_ids(ids_file)
        parts = [tuple(episode_list.read_episode_ids(folder / episode_list.IDS_READ_FILE))
                 for folder in input_folders]
    except episode_list.ListError as error:
        raise InputError(str(error)) from None
    seen = collections.Counter(episode for part in parts for episode in part)
    twice = sorted(episode for episode, n in seen.items() if n > 1)
    missing = sorted(set(ids) - set(seen))
    extra = sorted(set(seen) - set(ids))
    if twice or missing or extra:
        raise InputError(f"the {len(parts)} parts do not divide the list {ids_file}: {len(twice)} identifiers are in "
                         f"two parts (first {twice[:5]}), {len(missing)} listed identifiers are in no part (first "
                         f"{missing[:5]}), and {len(extra)} identifiers of a part are not listed (first {extra[:5]})")
    return ids, parts


EPISODES_READ_FILE_NAME = "episodes_read.txt"


def episodes_folder(input_folders):
    """The one folder that holds every episode the parts read, from each part's episodes_read.txt, which lists the
    path of every episode file the program opened."""
    folders = set()
    for folder in input_folders:
        path = folder / EPISODES_READ_FILE_NAME
        if not path.is_file():
            raise InputError(f"the part {folder} lacks the file {EPISODES_READ_FILE_NAME}")
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise InputError(f"{path} names no episode")
        folders |= {str(pathlib.PureWindowsPath(line).parent).lower() for line in lines}
    if len(folders) != 1:
        raise InputError(f"the episodes of the parts lie in {len(folders)} folders, {sorted(folders)[:3]}, where a run "
                         "reads one folder of episodes")
    return folders.pop()


def check_same_controls(input_folders):
    """Checks that the files of the controls are the same, byte for byte, in every part."""
    for name in CONTROL_FILE_NAMES:
        digests = {folder: sha256_of(folder / name) for folder in input_folders if (folder / name).is_file()}
        if len(digests) != len(input_folders):
            raise InputError(f"a part lacks the file {name}")
        if len(set(digests.values())) != 1:
            raise InputError(f"the file {name} differs between the parts, where each part computes the same controls")


def run_rate(input_folders):
    """The one rate of every part, from the summary files."""
    rates = {read_rate(folder / SUMMARY_FILE_NAME) for folder in input_folders}
    if len(rates) != 1:
        raise InputError(f"the parts hold the rates {sorted(rates)}, where a run has one")
    return rates.pop()


def read_inputs(input_folders, design, parts):
    """The analyses of every score of the design and of its controls, and the input files with their checksums. The
    curves of each part are read with that part's episodes and joined; the controls are read from the first part."""
    changes = {score: {} for score in design.scores}
    summary = {score: {} for score in design.scores}
    paths = []
    for folder, episodes in zip(input_folders, parts):
        for name in (episode_list.IDS_READ_FILE, EPISODES_READ_FILE_NAME):
            paths.append((f"{name}, part {len(paths) // 6 + 1}" if len(parts) > 1 else name, folder / name))
        part_changes = read_changes_by_score(folder / CHANGES_FILE_NAME, design, episodes)
        part_summary = read_summary_by_score(folder / SUMMARY_FILE_NAME, design, episodes)
        for score in design.scores:
            changes[score].update(part_changes[score])
            summary[score].update(part_summary[score])
        part = len(paths) // 6 + 1
        paths += [(f"{name}, part {part}" if len(parts) > 1 else name, folder / name)
                  for name in RUN_FILE_NAMES + CONTROL_FILE_NAMES]
    controls_design = control_design(design)
    first = input_folders[0]
    control_changes = read_changes_by_score(first / CONTROL_CHANGES_FILE_NAME, controls_design, CONTROL_EPISODES)
    control_summary = read_summary_by_score(first / CONTROL_SUMMARY_FILE_NAME, controls_design, CONTROL_EPISODES)
    analyses = {s: analyze(changes[s], summary[s], design, EXPECTED_EPISODES) for s in design.scores}
    controls = {s: analyze(control_changes[s], control_summary[s], controls_design, CONTROL_EPISODES)
                for s in design.scores}
    return analyses, controls, paths


def run(input_folders, output_folder, ids_file, design_name=REFINEMENT.name):
    if isinstance(input_folders, (str, pathlib.Path)):
        input_folders = [input_folders]
    input_folders = [pathlib.Path(folder) for folder in input_folders]
    output_folder = pathlib.Path(output_folder)
    ids_file = pathlib.Path(ids_file)
    design = DESIGNS[design_name]
    names = (REPORT_FILE_NAME, EXPONENTS_FILE_NAME, CURVES_FILE_NAME, CONTROL_EXPONENTS_FILE_NAME)
    outputs = [output_folder / name for name in names]
    if output_folder.exists() and not output_folder.is_dir():
        raise InputError(f"the output folder {output_folder} exists and is not a folder")
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise InputError("refusing to overwrite the existing output file(s) " + ", ".join(existing))
    if len({folder.resolve() for folder in input_folders}) != len(input_folders):
        raise InputError("a part is given twice")
    ids, parts = part_episodes(input_folders, ids_file)
    set_expected_episodes(ids)
    check_same_controls(input_folders)
    episodes_folder(input_folders)
    set_rate(run_rate(input_folders))
    analyses, controls, paths = read_inputs(input_folders, design, parts)
    script = pathlib.Path(__file__).resolve()
    inputs = [("this script", script, sha256_of(script)),
              ("list of identifiers", ids_file.resolve(), sha256_of(ids_file))]
    inputs += [(name, path.resolve(), sha256_of(path)) for name, path in paths]
    lines, agree = build_report(design, analyses, controls, inputs, len(parts))
    output_folder.mkdir(parents=True, exist_ok=True)
    # The mode "x" fails if a file appeared since the check above, so nothing is ever overwritten.
    try:
        with open(outputs[0], "x", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        tables = (exponent_table(analyses, design), curve_table(analyses, design),
                  exponent_table(controls, control_design(design)))
        for path, rows in zip(outputs[1:], tables):
            with open(path, "x", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(rows)
    except FileExistsError as error:
        raise InputError(f"refusing to overwrite the existing output file {error.filename}") from None
    for path in outputs:
        print("wrote", path)
    if not agree:
        print("a check of consistency disagrees; see the report, which is not to be cited until the disagreement is "
              "explained", file=sys.stderr)
        return 3
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Computes the exponents of the refinement test and reports them "
                                                 "beside the theory's values and the controls.")
    parser.add_argument("input_folders", nargs="+", metavar="input_folder",
                        help="the folder of the files that refine_test wrote, one for each part of the run")
    parser.add_argument("output_folder", help="the folder to write the report and the tables into")
    parser.add_argument("--episode-ids", required=True,
                        help="the list of identifiers of the run, which the program's episode_ids_read.txt must hold "
                             "exactly")
    parser.add_argument("--design", choices=sorted(DESIGNS), default=REFINEMENT.name,
                        help="the design that refine_test ran, refinement unless given")
    args = parser.parse_args(argv)
    try:
        return run(args.input_folders, args.output_folder, args.episode_ids, args.design)
    except InputError as error:
        print(f"analyze_refine.py: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
