"""Reads the seven runs of the experiment at 30 frames per second and reports the chain from the 10 Hz record to the
real 30 Hz record, beside the theory's values and the controls.

Run it from any folder with
    python -I analyze_frame_rate.py OUTPUT_FOLDER --episode-ids IDS_FILE --run NAME PART [PART ...] (once per run)

The runs. Each --run names one of the seven runs of RUNS and the folders of its parts, which refine_test wrote. Each run
is made in parts, one folder for each ring experiment, and the last letter of a part's folder, A to H, names its
experiment; every run must give its parts in the same order of experiments. The parts of every run must hold the same
episodes in the same order, and together the identifiers of IDS_FILE, each in one part only. A part's record,
refine_record.txt, must state the run's frame rate, its step counts and a scoring stride of rate / 10 frames. The two
files of the controls must be the same, byte for byte, in every part of a run. Every episode a run reads must lie in one
folder; the two runs of the 10 Hz record read one and the same folder, and every other run reads a folder of its own.
Each part's summary must agree with its file of changes, and at one step per frame of 0.1 s, the runs at 10 Hz with the
step counts 1 to 16, the main and the held arm must give the same rows; a disagreement gives exit status 3.

What is computed, for every curve of every run: from the absolute values of its nonzero changes, their number C, median
M, largest X and sum T, and their 90th percentile Q; the same four on the common points, the points of the grid at one
step per frame at 10 Hz, which every run's grid contains; the share of the grid's intervals that hold a change; and the
smallest nonzero change in units of the last place. For every episode, run, parameter, arm and setting of the memory,
the rate of each statistic, the least-squares slope of its logarithm on the logarithm of k over the run's five step
counts, on the run's own grid and on the common points, rounded to RATE_DIGITS decimal places so that a rate of exact
powers is exactly that power; the rate from the two end steps and the four ratios between consecutive step counts beside
it, in the table of fits; and four contrasts: the rate of T with the memory on less that with it off, the same of X, the
rate of X with the memory on less that of M with it off, and the rate of X less that of M, both with the memory off. A
curve without a change has a sum of zero and no median or largest change.

Which episodes enter the rates, for a run, parameter and arm. By the main rule, an episode enters if its curves at
one step per frame of its file, with the memory on and off, each have at least MIN_CHANGES_TO_ENTER nonzero changes, and
none of the run's ten curves is without one. The 10 Hz record at 3 to 48 steps has no curve at one step per frame and
takes that of the 10 Hz record at 1 to 16. By the rule at equal h, the 10 Hz record at 3 to 48 enters by its own curve
at k = 3; every other run enters as by the main rule. The main tables are those of the main rule.

The tables of the runs. For each run, rule, parameter and arm, each rate and contrast over the episodes that enter, with
the number of episodes that the 10 Hz record at 1 to 16 admits and the run does not, counted as not showing an ordering.

The comparisons. Six comparisons of two runs, COMPARISONS: the three steps of the chain, the second and the third
together, the whole chain, and the control with a coarser leader. For each, the paired difference of every rate and
contrast is the later run's value less the earlier's, over the episodes both admit, and the episodes that only one
admits, lost or gained, are listed and placed below and then above all the pairs, which gives the bound; this is made
under the main rule and, for the two comparisons with the 10 Hz record at 3 to 48, also under the rule at equal h.
The paired difference of the counts and the sizes, for every episode, every step that the two runs share, every
statistic and setting of the memory, is the logarithm of the later run's statistic less that of the earlier's, reported
at each step h and as an episode's level, the median of its five, each with its bound and as a ratio. A count or a sum
of zero has a logarithm of minus infinity, which is placed below every finite value, and both zero gives a difference of
zero; a median or a largest change has no value on a curve without changes, and such an episode is left out and placed
below and above, as a lost episode is.

The reading of whether the step or the frame rate governs, for each 30 Hz file, rate and arm, over the episodes that the
file and both runs of the 10 Hz record admit: a is the distance of the file's rate from that of the 10 Hz record at 3 to
48, which shares its step h, and b its distance from that of the 10 Hz record at 1 to 16, which shares its number of
steps per frame; once on each run's own grid and once on the common points, with the number of episodes that have no
rate on that grid. It is a description.

Beside the quantities it concerns, the report states what the objection that the jumps come from the corners would show,
and judges nothing. The table by ring experiment gives the median of every rate, contrast, paired difference and level
over each experiment's own episodes.

Each median has the interval of the ranks of analyze_refine.py. Beside each interval the report prints the theory's
value and the rival's value where they are named, and whether the interval contains each. The intervals named before the
runs, NAMED, carry the statements, and the report states their number; beside each it prints the medians of the ring
experiments and how many lie on each side of the theory's value and of the rival's, or of zero. Every paired difference
says whether its interval and its bound contain zero, the value if the comparison changes nothing. Every interval over
episodes is nominal, since the episodes come from eight ring experiments, which are the independent units.

OUTPUT_FOLDER receives REPORT_FILE_NAME and the tables of TABLE_FILE_NAMES, and the script refuses to overwrite any of
them. The exit status is 0 when the outputs are written and every check of consistency agrees, 3 when they are written
and a check disagrees, and 2 when an input is refused or an output exists, and then nothing is written.
"""
import argparse
import collections
import csv
import math
import pathlib
import re
import statistics
import sys

sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import analyze_refine as ar  # noqa: E402
import episode_list  # noqa: E402

InputError = ar.InputError
REPORT_FILE_NAME = "frame_rate_report.txt"
TABLE_FILE_NAMES = {"curves": "frame_rate_curves.csv", "fits": "frame_rate_fits.csv", "rates": "frame_rate_rates.csv",
                    "paired": "frame_rate_paired.csv", "experiments": "frame_rate_experiments.csv"}
RECORD_FILE_NAME = "refine_record.txt"
STEP_LISTS = {"1-16": (1, 2, 4, 8, 16), "3-48": (3, 6, 12, 24, 48)}
# The seven runs: name, frame rate, list of step counts, and what the run is.
RUNS = (("tenhz_1_16", 10, "1-16", "the 10 Hz record at 1 to 16 steps per frame"),
        ("tenhz_3_48", 10, "3-48", "the 10 Hz record at 3 to 48 steps per frame"),
        ("straight", 30, "1-16", "the file on straight lines"),
        ("smooth", 30, "1-16", "the file on a smooth curve"),
        ("recorded", 30, "1-16", "the real 30 Hz record"),
        ("coarse", 10, "1-16", "the file with a coarser leader"),
        ("constant", 10, "1-16", "the file with a constant leader"))
RUN_NAMES = tuple(r[0] for r in RUNS)
RUN_OF = {r[0]: r for r in RUNS}
TEN_HZ = ("tenhz_1_16", "tenhz_3_48")
THIRTY_HZ = ("straight", "smooth", "recorded")
COMPARISONS = (("the first step of the chain", "tenhz_3_48", "straight"),
               ("the second step of the chain", "straight", "smooth"),
               ("the third step of the chain", "smooth", "recorded"),
               ("the second and the third step together", "straight", "recorded"),
               ("the whole chain", "tenhz_3_48", "recorded"),
               ("the control with a coarser leader", "coarse", "tenhz_1_16"))
RULES = ("author", "equal h")
GRIDS = ("own", "common")
STATS = ("C", "M", "X", "T")
MEMORIES = ar.MEMORIES
PARAMETERS = ar.REFINEMENT.parameters
ARMS = ar.REFINEMENT.arms
MIN_CHANGES_TO_ENTER = ar.MIN_CHANGES_TO_ENTER
EXPERIMENT_LETTERS = "ABCDEFGH"

# The eight rates and the four contrasts.
RATES = tuple(("rate", s, m) for m in MEMORIES for s in STATS)
CONTRASTS = (("contrast", "T on less T off"), ("contrast", "X on less X off"), ("contrast", "X on less M off"),
             ("contrast", "X off less M off"))
QUANTITIES = RATES + CONTRASTS
NO_PATTERN = ar.NO_PATTERN
# A rate is rounded to RATE_DIGITS decimal places, so that a rate fitted to exact powers is exactly that power and the
# counts on each side of a value are not split by rounding.
RATE_DIGITS = 12
# What the objection that the jumps come from the corners of the leader's speed would show, printed beside the
# quantities it concerns, without a judgement.
OBJECTION = {
    "sums": "   The objection that the jumps come from the corners expects the level of the sum to lie below zero "
            "here.",
    "coarse": "   The objection expects the level of the sum to lie below zero here, the 10 Hz record having the "
              "smaller corners.",
    "rates": "   The objection expects the rate of the largest jump with the memory on to fall along the chain.",
    "entry": "   The objection expects more such episodes on the files with smaller corners than on the 10 Hz record.",
    "constant": "   The objection expects the pattern of the table of values to be absent on this file, which has no "
                "corner.",
}
LEVEL_PATTERN = ar.Pattern(None, None, None, "reading; the theory implies nothing about the counts and the sizes")


def quantity_name(q):
    return f"rate of {q[1]}, memory {q[2]}" if q[0] == "rate" else f"contrast {q[1]}"


def pattern_of(q, parameter):
    if q[0] == "rate":
        return ar.pattern_for(parameter, q[2], q[1])
    if q[1] == "T on less T off":
        return ar.MEMORY_PAIRED_PATTERNS["T"]
    if q[1] == "X on less X off":
        return ar.MEMORY_PAIRED_PATTERNS["X"]
    return ar.Pattern(None, None, None, "description; a largest value and a median differ in rate in any growing "
                                        "population")


# The intervals named before the runs, in the main arm along cc4 under the main rule.
NAMED_PATTERN_RUNS = ("tenhz_1_16", "tenhz_3_48", "straight", "smooth", "recorded", "constant")
NAMED_QUANTITIES = (("rate", "C", "on"), ("rate", "C", "off"), ("rate", "M", "off"),
                    ("contrast", "T on less T off"), ("contrast", "X on less X off"))
NAMED_LEVEL_COMPARISONS = (0, 1, 2, 3, 5)
NAMED_RATE_COMPARISONS = (0, 1, 2, 3)


# ---------------------------------------------------------------------------------------------------------------------
# Reading the runs
# ---------------------------------------------------------------------------------------------------------------------

def configure(rate, steps, episodes):
    """Sets the reader of analyze_refine.py to a run's frame rate, its step counts and the episodes it reads."""
    ar.RUN_RATE = None
    ar.set_rate(rate)
    ar.STEP_COUNTS = steps
    ar.set_expected_episodes(episodes)


def read_record(folder, rate, steps_name):
    """Checks that a part's record states the run's frame rate, its step counts and a stride of rate / 10."""
    path = folder / RECORD_FILE_NAME
    if not path.is_file():
        raise InputError(f"the part {folder} lacks {RECORD_FILE_NAME}")
    text = path.read_text(encoding="utf-8")
    found_rate = re.search(r"^  Frame rate: (\d+) frames per second\.$", text, re.MULTILINE)
    found_steps = re.search(r"^  Step counts: (\S+) \(", text, re.MULTILINE)
    try:
        stride = episode_list.parse_scoring_stride(text)
    except episode_list.ListError as error:
        raise InputError(f"{path}: {error}") from None
    if (not found_rate or int(found_rate.group(1)) != rate or not found_steps or found_steps.group(1) != steps_name
            or stride != rate // ar.SCORING_RATE):
        raise InputError(f"{path} does not state the frame rate {rate}, the step counts {steps_name} and the stride "
                         f"{rate // ar.SCORING_RATE}")
    return ar.sha256_of(path)


def curve_numbers(points, k):
    """The statistics of one curve on its own grid and on the common points, the share filled and the smallest change
    in units of the last place, and the counts of the summary's columns."""
    result = ar.analyze_curve(points, k)
    common = ar.curve_statistics(ar.walk_points(ar.subgrid_points(points, k))[0])
    numbers = {("own", s): result[s] for s in STATS + ("Q",)}
    numbers.update({("common", s): common[s] for s in STATS})
    # A curve without a change has a sum of zero, whose logarithm is minus infinity, and no median or largest change.
    for grid in GRIDS:
        if numbers[(grid, "C")] == 0:
            numbers[(grid, "T")] = 0.0
    numbers["share_filled"], numbers["smallest_ulps"] = result["share_filled"], result["smallest_ulps"]
    return numbers, ar.recomputed_counts(result, k)


def read_run(name, folders, ids, ids_file):
    """Every curve's numbers of a run, its parts' episodes, the folder of its episodes, the checksums of its inputs and
    its disagreements."""
    _, rate, steps_name, _ = RUN_OF[name]
    steps = STEP_LISTS[steps_name]
    _, parts = ar.part_episodes(folders, ids_file)
    ar.check_same_controls(folders)
    episodes_folder = ar.episodes_folder(folders)
    if ar.run_rate(folders) != rate:
        raise InputError(f"the run {name} holds episodes at another rate than {rate}")
    configure(rate, steps, ids)
    numbers, disagreements, arm_differences, inputs = {}, [], [], []
    for folder, episodes in zip(folders, parts):
        inputs.append((f"{name}, {folder.name}, {RECORD_FILE_NAME}", folder / RECORD_FILE_NAME,
                       read_record(folder, rate, steps_name)))
        changes = ar.read_changes_by_score(folder / ar.CHANGES_FILE_NAME, ar.REFINEMENT, episodes)[ar.SCORE_SPEED]
        summary = ar.read_summary_by_score(folder / ar.SUMMARY_FILE_NAME, ar.REFINEMENT, episodes)[ar.SCORE_SPEED]
        for file_name in (ar.CHANGES_FILE_NAME, ar.SUMMARY_FILE_NAME, ar.EPISODES_READ_FILE_NAME):
            inputs.append((f"{name}, {folder.name}, {file_name}", folder / file_name, ar.sha256_of(folder / file_name)))
        for key, points in changes.items():
            numbers[key], counts = curve_numbers(points, key[4])
            for column in ar.SUMMARY_COUNT_COLUMNS:
                if summary[key][column] != counts[column]:
                    disagreements.append(f"{name}: {ar.describe_key(key)}: {column} is {summary[key][column]} in the "
                                         f"summary and {counts[column]} recomputed")
        if rate == ar.SCORING_RATE and steps[0] == 1:
            arm_differences += [f"{name}: episode {e} {p} memory {m}: {text}"
                                for e, p, m, text in ar.compare_arms_at_one_step(changes, episodes)]
        del changes
    return {"numbers": numbers, "parts": parts, "folder": episodes_folder, "inputs": inputs, "steps": steps,
            "folders": folders,
            "disagreements": disagreements, "arm_differences": arm_differences}


def check_runs(runs):
    """Checks that every run has the parts of the first, in order, and the rule of the folders of episodes."""
    first = runs[RUN_NAMES[0]]["parts"]
    for name in RUN_NAMES[1:]:
        if runs[name]["parts"] != first:
            raise InputError(f"the parts of the run {name} do not hold the episodes of the parts of {RUN_NAMES[0]}, "
                             "in the same order")
    folders = {name: runs[name]["folder"] for name in RUN_NAMES}
    if folders["tenhz_1_16"] != folders["tenhz_3_48"]:
        raise InputError("the two runs of the 10 Hz record read episodes from different folders")
    others = [folders[n] for n in RUN_NAMES if n not in TEN_HZ] + [folders["tenhz_1_16"]]
    if len(set(others)) != len(others):
        raise InputError("two runs that must read different files of episodes read the same folder")


# ---------------------------------------------------------------------------------------------------------------------
# Entry, rates and contrasts
# ---------------------------------------------------------------------------------------------------------------------

def entry(runs, ids):
    """For each run, rule, parameter and arm, the set of episodes that enter."""
    out = {}
    for name in RUN_NAMES:
        numbers = runs[name]["numbers"]
        for rule in RULES:
            source = "tenhz_1_16" if name == "tenhz_3_48" and rule == "author" else name
            for parameter in PARAMETERS:
                for arm in ARMS:
                    entering = set()
                    for e in ids:
                        first = [runs[source]["numbers"][(e, parameter, arm, m, runs[source]["steps"][0])][("own", "C")]
                                 for m in MEMORIES]
                        empty = any(numbers[(e, parameter, arm, m, k)][("own", "C")] == 0
                                    for m in MEMORIES for k in runs[name]["steps"])
                        if min(first) >= MIN_CHANGES_TO_ENTER and not empty:
                            entering.add(e)
                    out[(name, rule, parameter, arm)] = entering
    return out


def fit(values):
    """The fit of positive values over the step counts: the least-squares slope of their logarithm on the logarithm of
    1 to 16, which is the slope over 3 to 48 too, rounded to RATE_DIGITS places, with the rate from the two end steps
    and the four ratios; or None."""
    if any(v is None or v <= 0 for v in values):
        return None
    result = ar.fit_power_law([float(v) for v in values])
    result["slope"] = round(result["slope"], RATE_DIGITS)
    return result


def rates(runs, ids):
    """The rate of every statistic, by run, episode, parameter, arm, memory, statistic and grid, and every fit."""
    out, fits = {}, {}
    for name in RUN_NAMES:
        numbers, steps = runs[name]["numbers"], runs[name]["steps"]
        for e in ids:
            for parameter in PARAMETERS:
                for arm in ARMS:
                    for m in MEMORIES:
                        for s in STATS:
                            for grid in GRIDS:
                                values = [numbers[(e, parameter, arm, m, k)][(grid, s)] for k in steps]
                                key = (name, e, parameter, arm, m, s, grid)
                                fits[key] = fit(values)
                                out[key] = None if fits[key] is None else fits[key]["slope"]
    return out, fits


def quantity(rate_of, name, e, parameter, arm, q, grid):
    """The value of a rate or contrast for one episode, rounded to RATE_DIGITS places, or None."""
    def r(s, m):
        return rate_of[(name, e, parameter, arm, m, s, grid)]
    if q[0] == "rate":
        return r(q[1], q[2])
    pairs = {"T on less T off": (("T", "on"), ("T", "off")), "X on less X off": (("X", "on"), ("X", "off")),
             "X on less M off": (("X", "on"), ("M", "off")), "X off less M off": (("X", "off"), ("M", "off"))}
    (s1, m1), (s2, m2) = pairs[q[1]]
    a, b = r(s1, m1), r(s2, m2)
    return None if a is None or b is None else round(a - b, RATE_DIGITS)


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------

def experiment_of(runs):
    """The ring experiment of every episode, from the last letter of the name of its part's folder, which must be one
    of A to H and the same in every run, so that a part given in the wrong place is refused and not mislabelled."""
    letters = []
    for name in RUN_NAMES:
        names = [folder.name[-1:].upper() for folder in runs[name]["folders"]]
        if any(letter not in EXPERIMENT_LETTERS for letter in names) or len(set(names)) != len(names):
            raise InputError(f"the parts of the run {name} are not named by the letters of their ring experiments")
        letters.append(names)
    if any(names != letters[0] for names in letters):
        raise InputError("the runs do not give their parts in the same order of ring experiments")
    return {e: letter for letter, part in zip(letters[0], runs[RUN_NAMES[0]]["parts"]) for e in part}


def experiment_medians(values_by_episode, experiment):
    by = collections.defaultdict(list)
    for e, v in values_by_episode.items():
        if v is not None:
            by[experiment[e]].append(v)
    return {x: ar.median_of(sorted(v)) for x, v in sorted(by.items()) if v}


def experiment_lines(report, values_by_episode, experiment, sides):
    """The medians of the ring experiments of the values of the episodes that enter, and how many lie on each side of
    each value of sides, a list of (name, value)."""
    medians = experiment_medians(values_by_episode, experiment)
    report.add("      medians of the ring experiments, over the episodes that enter: "
               + ", ".join(f"{x} {ar.number(v)}" for x, v in medians.items()))
    for word, value in sides:
        if value is not None:
            above = sum(v > value for v in medians.values())
            below = sum(v < value for v in medians.values())
            report.add(f"      experiments whose median lies above {word} {value:g}: {above}; below it: {below}; at "
                       f"it: {len(medians) - above - below}")


def pattern_sides(pattern):
    return [("the theory's value", pattern.theory), ("the rival's value", pattern.rival)]


def zero_facts(summary):
    """Whether the interval and the bound contain zero, the value if the comparison changes nothing."""
    parts = []
    if summary["interval"] is not None:
        parts.append(f"the interval contains zero: {ar.yes_no(summary['interval'][3] <= 0 <= summary['interval'][4])}")
    bound = ar.bound_of(summary) if summary["left_out"] else None
    if bound is not None:
        parts.append(f"the bound contains zero: {ar.yes_no(bound[3] <= 0 <= bound[4])}")
    return "; ".join(parts) if parts else "with no interval, zero is not compared"


def interval_ends(summary):
    return summary["interval"][3:5] if summary["interval"] else ("", "")


def run_tables(report, rows, entries, rate_of, ids, experiment):
    """Step 7: the table of each run, each rule, parameter and arm, and the named intervals. An interval is over the
    episodes that enter, and the number that the 10 Hz record at 1 to 16 admits and this run does not is beside it."""
    for name, _, _, what in RUNS:
        for rule in RULES:
            if rule == "equal h" and name != "tenhz_3_48":
                continue
            report.add("", f"== {what}, under the main rule" if rule == "author"
                       else f"== {what}, under the rule at equal h")
            if name == "constant":
                report.add(OBJECTION["constant"])
            for parameter in PARAMETERS:
                for arm in ARMS:
                    admitted = entries[(name, rule, parameter, arm)]
                    reference = entries[("tenhz_1_16", "author", parameter, arm)]
                    report.add(f"-- {parameter}, {ar.ARM_NAMES[arm]}: {len(admitted)} of {len(ids)} episodes enter; "
                               f"{len(reference - admitted)} that the 10 Hz record at 1 to 16 admits do not, and are "
                               "counted as not showing an ordering")
                    for q in QUANTITIES:
                        values = {e: quantity(rate_of, name, e, parameter, arm, q, "own") for e in sorted(admitted)}
                        values = {e: v for e, v in values.items() if v is not None}
                        summary = ar.summarize(list(values.values()), len(values))
                        named = (rule == "author" and name in NAMED_PATTERN_RUNS and parameter == ar.NAMED_PARAMETER
                                 and arm == ar.NAMED_ARM and q in NAMED_QUANTITIES)
                        report.add(f"   {quantity_name(q)}" + ("; the interval named in advance" if named else ""))
                        report.summary(summary, pattern_of(q, parameter), indent=6)
                        if q[0] == "contrast":
                            report.add("      " + ar.paired_counts(list(values.values()), len(ids)))
                        if named:
                            experiment_lines(report, values, experiment, pattern_sides(pattern_of(q, parameter)))
                        rows.append([name, rule, parameter, arm, quantity_name(q), summary["n"], summary["median"],
                                     *interval_ends(summary)])


def comparison_pattern(index, q):
    """The standing of a paired difference of a rate or contrast over a comparison."""
    if q in (CONTRASTS[2], CONTRASTS[3]):
        return ar.Pattern(None, None, None, "description")
    if index == 0:
        return ar.Pattern(None, None, None, "reading; the first step measures what the program's reading of the "
                                            "leader's acceleration changes, and concerns neither the theory nor the "
                                            "objection")
    if index == 5:
        return ar.Pattern(None, None, None, "reading; a control for sensitivity, which has no known answer")
    return ar.Pattern(None, None, None, "implied: zero at first order in the step; the theory gives no size for the "
                                        "correction")


def paired_rates(report, rows, entries, rate_of, experiment):
    """Step 8: the paired differences of the rates and the contrasts over each comparison, with the bound, under the
    main rule and, for the comparisons with the 10 Hz record at 3 to 48, under the rule at equal h."""
    for index, (what, earlier, later) in enumerate(COMPARISONS):
        for rule in RULES:
            if rule == "equal h" and "tenhz_3_48" not in (earlier, later):
                continue
            report.add("", f"== Paired differences of the rates, {what}: {RUN_OF[later][3]} less {RUN_OF[earlier][3]}, "
                       f"under {'the main rule' if rule == 'author' else 'the rule at equal h'}")
            if index in (1, 2, 3):
                report.add(OBJECTION["rates"])
            for parameter in PARAMETERS:
                for arm in ARMS:
                    a, b = entries[(earlier, rule, parameter, arm)], entries[(later, rule, parameter, arm)]
                    pairs = sorted(a & b)
                    lost, gained = sorted(a - b), sorted(b - a)
                    report.add(f"-- {parameter}, {ar.ARM_NAMES[arm]}: {len(pairs)} pairs; lost {len(lost)} {lost}; "
                               f"gained {len(gained)} {gained}")
                    for q in QUANTITIES:
                        diffs = {}
                        for e in pairs:
                            x, y = (quantity(rate_of, r, e, parameter, arm, q, "own") for r in (earlier, later))
                            if x is not None and y is not None:
                                diffs[e] = y - x
                        summary = ar.summarize(list(diffs.values()), len(diffs) + len(lost) + len(gained))
                        named = (rule == "author" and index in NAMED_RATE_COMPARISONS
                                 and parameter == ar.NAMED_PARAMETER and arm == ar.NAMED_ARM
                                 and q == ("rate", "X", "on"))
                        report.add(f"   {quantity_name(q)}" + ("; the interval named in advance" if named else ""))
                        report.summary(summary, comparison_pattern(index, q), indent=6)
                        report.add("      " + zero_facts(summary))
                        if named:
                            experiment_lines(report, diffs, experiment, [("the value", 0.0)])
                        rows.append([what, f"rates, {rule}", parameter, arm, quantity_name(q), "", summary["n"],
                                     summary["median"], *interval_ends(summary)])


def log_difference(x, y):
    """The logarithm of y less that of x for a count or a sum, with a zero placed at minus infinity in y and at plus
    infinity in x, both zero giving zero, or None where a median or a largest change has no value."""
    if x is None or y is None:
        return None
    if x == 0 and y == 0:
        return 0.0
    if y == 0:
        return -math.inf
    if x == 0:
        return math.inf
    return math.log(y) - math.log(x)


def step_label(runs, name, slot):
    _, rate, _, _ = RUN_OF[name]
    return f"h = 1/{rate * runs[name]['steps'][slot]} s"


def summary_lines(report, summary, ratio=True):
    """The lines of a summary of differences of logarithms: the summary and its bound, the facts of zero, and the
    median and the interval as ratios."""
    report.summary(summary, LEVEL_PATTERN, indent=6)
    report.add("      " + zero_facts(summary))
    if ratio and summary["interval"]:
        low, high = summary["interval"][3:5]
        report.add(f"      as a ratio: median {ar.number(math.exp(summary['median']))}, interval "
                   f"{ar.number(math.exp(low))} to {ar.number(math.exp(high))}")


def paired_counts_and_sizes(report, rows, runs, ids, experiment):
    """Step 9: the paired differences of the logarithms of the counts and the sizes over each comparison, at each
    shared step and as the level of each episode. Every episode enters; one whose median or largest change has no
    value in a run is left out and placed below and above."""
    levels_of = {}
    for index, (what, earlier, later) in enumerate(COMPARISONS):
        report.add("", f"== Paired differences of the counts and the sizes, {what}: {RUN_OF[later][3]} less "
                   f"{RUN_OF[earlier][3]}, as differences of natural logarithms")
        if index in (1, 2, 3, 5):
            report.add(OBJECTION["coarse" if index == 5 else "sums"])
        xs, ys = runs[earlier], runs[later]
        for parameter in PARAMETERS:
            for arm in ARMS:
                for m in MEMORIES:
                    for s in STATS:
                        levels, per_step = {}, [[] for _ in xs["steps"]]
                        for e in ids:
                            diffs = [log_difference(xs["numbers"][(e, parameter, arm, m, k1)][("own", s)],
                                                    ys["numbers"][(e, parameter, arm, m, k2)][("own", s)])
                                     for k1, k2 in zip(xs["steps"], ys["steps"])]
                            for slot, d in enumerate(diffs):
                                if d is not None:
                                    per_step[slot].append(d)
                            if all(d is not None for d in diffs):
                                levels[e] = sorted(diffs)[2]
                        levels_of[(what, parameter, arm, m, s)] = levels
                        summary = ar.summarize(list(levels.values()), len(ids))
                        named = (index in NAMED_LEVEL_COMPARISONS and parameter == ar.NAMED_PARAMETER
                                 and arm == ar.NAMED_ARM and m == "on" and s == "T")
                        report.add(f"   {parameter}, {ar.ARM_NAMES[arm]}, memory {m}, {s}: the level"
                                   + ("; the interval named in advance" if named else ""))
                        summary_lines(report, summary)
                        if named:
                            experiment_lines(report, levels, experiment, [("the value", 0.0)])
                        rows.append([what, f"{s} level", parameter, arm, f"memory {m}", "", summary["n"],
                                     summary["median"], *interval_ends(summary)])
                        for slot, values in enumerate(per_step):
                            step = ar.summarize(values, len(ids))
                            label = step_label(runs, later, slot)
                            report.add(f"     at {label}:")
                            summary_lines(report, step)
                            rows.append([what, f"{s} at {label}", parameter, arm, f"memory {m}", "", step["n"],
                                         step["median"], *interval_ends(step)])
    return levels_of


def lost_like_for_like(report, runs, ids):
    """Step 10: the number of episodes with fewer than MIN_CHANGES_TO_ENTER changes at the step of 1/30 s, in each run
    that has that step."""
    report.add("", f"== Episodes with fewer than {MIN_CHANGES_TO_ENTER} nonzero changes at the step of 1/30 s, out of "
               f"{len(ids)}", OBJECTION["entry"])
    for name in ("tenhz_3_48",) + THIRTY_HZ:
        k = runs[name]["steps"][0]
        for parameter in PARAMETERS:
            for arm in ARMS:
                counts = [sum(runs[name]["numbers"][(e, parameter, arm, m, k)][("own", "C")] < MIN_CHANGES_TO_ENTER
                              for e in ids) for m in MEMORIES]
                report.add(f"   {RUN_OF[name][3]}, {parameter}, {ar.ARM_NAMES[arm]}: memory on {counts[0]}, memory "
                           f"off {counts[1]}")


def step_or_rate(report, entries, rate_of):
    """Step 11: the reading of whether the step or the frame rate governs, in the held arm and then in the main."""
    report.add("", "== The reading of whether the step or the frame rate governs (a description). a is the distance "
               "of a 30 Hz file's rate from that of the 10 Hz record at 3 to 48, which shares its step; b its distance "
               "from that of the 10 Hz record at 1 to 16, which shares its steps per frame. The reading on the common "
               "points is the one to be read, since there the three runs scan the same values. Both readings keep a "
               "confound: the rates behind b are fitted over the steps 1/10 to 1/160 s and the others over 1/30 to "
               "1/480 s, so a bend of a statistic against the step also makes a the smaller.")
    for arm in ("held", "main"):
        for grid in ("common", "own"):
            for name in THIRTY_HZ:
                for parameter in PARAMETERS:
                    admitted = (entries[(name, "author", parameter, arm)]
                                & entries[("tenhz_1_16", "author", parameter, arm)]
                                & entries[("tenhz_3_48", "author", parameter, arm)])
                    for q in RATES:
                        a_, b_, ten = [], [], []
                        for e in sorted(admitted):
                            r30, r348, r116 = (quantity(rate_of, n, e, parameter, arm, q, grid)
                                               for n in (name, "tenhz_3_48", "tenhz_1_16"))
                            if None in (r30, r348, r116):
                                continue
                            a_.append(round(abs(r30 - r348), RATE_DIGITS))
                            b_.append(round(abs(r30 - r116), RATE_DIGITS))
                            ten.append(abs(r348 - r116))
                        if not a_:
                            continue
                        both = [b - a for a, b in zip(a_, b_)]
                        summary = ar.summarize(both, len(both))
                        a_below = sum(a < b for a, b in zip(a_, b_))
                        b_below = sum(b < a for a, b in zip(a_, b_))
                        interval = report.interval_text(summary["interval"], len(both))
                        report.add(f"   {ar.ARM_NAMES[arm]}, {grid} grid, {RUN_OF[name][3]}, {parameter}, "
                                   f"{quantity_name(q)}: {len(both)} of the {len(admitted)} episodes that the three "
                                   f"runs admit have the rate on this grid; a below b {a_below}, b below a {b_below}, "
                                   f"equal {len(both) - a_below - b_below}; median a "
                                   f"{ar.number(statistics.median(a_))}, median b "
                                   f"{ar.number(statistics.median(b_))}; b less a: median "
                                   f"{ar.number(summary['median'])}, {interval}; median distance of the two runs of "
                                   f"the 10 Hz record {ar.number(statistics.median(ten))}")


def experiment_table(rows, entries, rate_of, levels_of, experiment):
    """Step 12: by ring experiment, the median of every rate and contrast of every run, of every paired difference of
    the rates, and of every level, with its interval over the experiment's own episodes."""
    letters = sorted(set(experiment.values()))
    for name in RUN_NAMES:
        for parameter in PARAMETERS:
            for arm in ARMS:
                admitted = entries[(name, "author", parameter, arm)]
                for q in QUANTITIES:
                    values = {e: quantity(rate_of, name, e, parameter, arm, q, "own") for e in admitted}
                    add_experiment_rows(rows, name, parameter, arm, quantity_name(q), values, experiment, letters)
    for what, earlier, later in COMPARISONS:
        for parameter in PARAMETERS:
            for arm in ARMS:
                pairs = entries[(earlier, "author", parameter, arm)] & entries[(later, "author", parameter, arm)]
                for q in QUANTITIES:
                    values = {}
                    for e in pairs:
                        x, y = (quantity(rate_of, r, e, parameter, arm, q, "own") for r in (earlier, later))
                        values[e] = None if x is None or y is None else y - x
                    add_experiment_rows(rows, what, parameter, arm, quantity_name(q), values, experiment, letters)
                for m in MEMORIES:
                    for s in STATS:
                        add_experiment_rows(rows, what, parameter, arm, f"level of {s}, memory {m}",
                                            levels_of[(what, parameter, arm, m, s)], experiment, letters)


def add_experiment_rows(rows, name, parameter, arm, label, values, experiment, letters):
    medians = []
    for x in letters:
        chosen = sorted(v for e, v in values.items() if v is not None and experiment[e] == x)
        median, interval = ar.median_and_interval(chosen) if chosen else (None, None)
        if median is not None:
            medians.append(median)
        rows.append([name, parameter, arm, label, x, len(chosen), "" if median is None else median,
                     *(interval[3:5] if interval else ("", ""))])
    if medians:
        rows.append([name, parameter, arm, label, "all", len(medians), "", min(medians), max(medians),
                     f"above zero {sum(m > 0 for m in medians)}, below zero {sum(m < 0 for m in medians)}"])


def curve_rows(runs):
    rows = [["run", "episode", "parameter", "arm", "memory", "k", "C", "M", "Q", "X", "T", "common_C", "common_M",
             "common_X", "common_T", "share_filled", "smallest_ulps"]]
    for name in RUN_NAMES:
        for key, n in sorted(runs[name]["numbers"].items()):
            rows.append([name, *key] + ["" if n[("own", s)] is None else repr(n[("own", s)]) for s in
                                        ("C", "M", "Q", "X", "T")]
                        + ["" if n[("common", s)] is None else repr(n[("common", s)]) for s in STATS]
                        + [repr(n["share_filled"]), "" if n["smallest_ulps"] is None else repr(n["smallest_ulps"])])
    return rows


def fit_rows(fits):
    """Every fit: the rate, the rate from the two end steps and the four ratios between consecutive step counts."""
    rows = [["run", "episode", "parameter", "arm", "memory", "statistic", "grid", "rate", "rate_from_ends", "ratio_1",
             "ratio_2", "ratio_3", "ratio_4"]]
    for key, fit in sorted(fits.items(), key=lambda item: tuple(str(x) for x in item[0])):
        rows.append(list(key) + (["", "", "", "", "", ""] if fit is None else
                                 [repr(fit["slope"]), repr(fit["ends"])] + [repr(r) for r in fit["ratios"]]))
    return rows


def run(output_folder, ids_file, run_folders):
    output_folder, ids_file = pathlib.Path(output_folder), pathlib.Path(ids_file)
    outputs = [output_folder / REPORT_FILE_NAME] + [output_folder / n for n in TABLE_FILE_NAMES.values()]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise InputError("refusing to overwrite the existing output file(s) " + ", ".join(existing))
    if sorted(run_folders) != sorted(RUN_NAMES):
        raise InputError(f"the runs given are {sorted(run_folders)}, where all of {list(RUN_NAMES)} are needed")
    try:
        ids = episode_list.read_episode_ids(ids_file)
    except episode_list.ListError as error:
        raise InputError(str(error)) from None
    runs = {name: read_run(name, [pathlib.Path(f) for f in run_folders[name]], ids, ids_file) for name in RUN_NAMES}
    configure(ar.SCORING_RATE, STEP_LISTS["1-16"], ids)
    check_runs(runs)
    experiment = experiment_of(runs)
    entries = entry(runs, ids)
    rate_of, fits = rates(runs, ids)
    report = ar.Report()
    disagreements = [d for name in RUN_NAMES for d in runs[name]["disagreements"] + runs[name]["arm_differences"]]
    report.add("", "== Checks of consistency",
               f"The summaries disagree with the files of changes, or the arms at one step of 0.1 s with each other, "
               f"in {len(disagreements)} place(s).", *[f"  {d}" for d in disagreements[:200]])
    rate_rows = [["run", "rule", "parameter", "arm", "quantity", "episodes", "median", "low", "high"]]
    paired_rows = [["comparison", "kind", "parameter", "arm", "quantity", "", "episodes", "median", "low", "high"]]
    experiment_rows = [["run or comparison", "parameter", "arm", "quantity", "experiment", "episodes", "median", "low",
                        "high", "signs"]]
    lost_like_for_like(report, runs, ids)
    run_tables(report, rate_rows, entries, rate_of, ids, experiment)
    paired_rates(report, paired_rows, entries, rate_of, experiment)
    levels_of = paired_counts_and_sizes(report, paired_rows, runs, ids, experiment)
    step_or_rate(report, entries, rate_of)
    experiment_table(experiment_rows, entries, rate_of, levels_of, experiment)
    n_named = sum("the interval named in advance" in line for line in report.lines)
    head = ["Report of the experiment at 30 frames per second, written by analyze_frame_rate.py",
            f"This report prints {report.intervals} intervals. Every interval over episodes is nominal: the episodes "
            f"come from {len(set(experiment.values()))} ring experiments, which are the independent units.",
            f"Episodes: {len(ids)}, in {len(runs[RUN_NAMES[0]]['parts'])} parts.",
            f"Each statement rests on one of the {n_named} intervals named in advance, in the main computation along "
            "cc4 under the main rule; the other intervals are descriptions.",
            ("The checks of consistency agree, and the script exits with status 0." if not disagreements else
             "A check of consistency disagrees, and the script exits with status 3; this report is not to be cited "
             "until the disagreement is explained."), "", "== Files"]
    script = pathlib.Path(__file__).resolve()
    inputs = [("this script", script, ar.sha256_of(script)), ("analyze_refine.py", pathlib.Path(ar.__file__).resolve(),
                                                              ar.sha256_of(pathlib.Path(ar.__file__).resolve())),
              ("list of identifiers", ids_file.resolve(), ar.sha256_of(ids_file))]
    inputs += [item for name in RUN_NAMES for item in runs[name]["inputs"]]
    for label, path, digest in inputs:
        head += [f"{label}: {path}", f"  SHA-256 {digest}"]
    lines = head + report.lines
    for word in ar.FORBIDDEN_WORDS:
        if re.search(rf"\b{word}\b", "\n".join(lines), re.IGNORECASE):
            raise InputError(f"the report would print the word {word}")
    output_folder.mkdir(parents=True, exist_ok=True)
    try:
        with open(outputs[0], "x", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        for path, rows in zip(outputs[1:], (curve_rows(runs), fit_rows(fits), rate_rows, paired_rows,
                                            experiment_rows)):
            with open(path, "x", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(rows)
    except FileExistsError as error:
        raise InputError(f"refusing to overwrite the existing output file {error.filename}") from None
    for path in outputs:
        print("wrote", path)
    return 3 if disagreements else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reports the experiment at 30 frames per second from its seven runs.")
    parser.add_argument("output_folder", help="the folder to write the report and the tables into")
    parser.add_argument("--episode-ids", required=True, help="the list of identifiers of the runs")
    parser.add_argument("--run", action="append", nargs="+", required=True, metavar=("NAME", "PART"),
                        help="a run's name and the folders of its parts, in the order of the ring experiments")
    args = parser.parse_args(argv)
    run_folders = {}
    for item in args.run:
        if len(item) < 2 or item[0] in run_folders:
            print("analyze_frame_rate.py: error: each --run needs a new name and at least one folder", file=sys.stderr)
            return 2
        run_folders[item[0]] = item[1:]
    try:
        return run(args.output_folder, args.episode_ids, run_folders)
    except InputError as error:
        print(f"analyze_frame_rate.py: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
