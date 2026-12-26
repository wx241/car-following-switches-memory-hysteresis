"""The program of the recovery experiment: recovery of known parameters.

This program checks the synthetic episodes against the generator and calibrates every one that agrees. The numbers
are computed by analyze_recovery.py from the files written here.

Run it from any folder with
    python -I recovery_experiment.py --grad-library FILE --synthetic-dir FOLDER --episode-ids FILE --out-dir FOLDER
                                     [--processes N]
    python -I recovery_experiment.py --grad-library FILE --scoring-stride

The option --grad-library gives the path of grad_lib.dll. The folder of synthetic episodes is the one that the
generator synth_episodes writes. It holds the episodes, synthetic_truth.csv, the true parameters of each, and
synthetic_ids.txt, the list of their identifiers. The file given by --episode-ids is that list, in the form that
episode_list.py describes. The program refuses to start unless synthetic_truth.csv and the episodes that the library
reads from the folder carry exactly the listed identifiers. It calibrates every synthetic episode in that file. The
option --scoring-stride prints the line "Scoring stride in frames: N" with the stride that the library reports for
the objective, and stops.

Screening. On a grid of 201 values of cc4 across its range, with the other parameters at the truth, the hard
model's objective is computed, and the file of the screening gives the number of the 201 values within 1.92 nats of
the grid's smallest value, which says how well the data fix cc4. It decides nothing. The episode must be the one the
generator made: the generator's objective at the true parameters, which synthetic_truth.csv holds, and the library's
value there must agree to within 1e-5 times the larger of the generator's size and 1, a check of consistency between
two code paths. An episode enters if they agree, and every episode that enters is calibrated.

Calibration. Each entering episode is calibrated from 10 starting points drawn uniformly from the box, the same
10 for every method, and once from the truth. There are three methods: L-BFGS on the hard model, L-BFGS on the model
smoothed at a width of 0.3, and the Nelder-Mead method of scipy on the hard model's value. All search the nine
parameters through the map to_box, with z1 and z2 at zero. Every end point is scored on the hard model.

The program writes six files into the output folder and nothing anywhere else, among them recovery_box.csv, the
library's bounds of the nine parameters, from which the analysis computes the ranges and the starts again. It
refuses an output folder that exists. Each run records its parameters at the start and at the end, the hard model's
objective at the end, and whether it ended on a cap, ended because scipy's line search found no lower point, or
failed, and nothing else. A third file holds, for each end point of L-BFGS on the hard model from a random start,
the smallest and the largest objective along cc4 through it, which is one of the readings of the experiment. No file
holds a time, a count of evaluations or a count of iterations, and the rows are written in the order of the
episodes, the methods and the starts, not in the order in which the processes finished.

Before it starts any process, the program loads the library itself and checks that the folder holds exactly the
listed synthetic episodes. A process that cannot start or that stops while it works ends the run with an error.

Exit codes: 0 when every file was written, and 2 for bad arguments, a refused output folder or a failure.
"""
import argparse
import csv
import math
import pathlib
import sys
import warnings

import numpy as np
import scipy
import scipy.optimize

HERE = pathlib.Path(__file__).resolve().parent
# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the
# place of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import episode_list  # noqa: E402
import gradlib  # noqa: E402

TRUTH_FILE = "synthetic_truth.csv"
# The column of that file with the generator's objective of the synthetic episode at its true parameters.
GENERATOR_COLUMN = "objective_at_truth"

SCREENING_FILE = "recovery_screening.csv"
RUNS_FILE = "recovery_runs.csv"
SCAN_FILE = "recovery_cc4_scans.csv"
BOX_FILE = "recovery_box.csv"
RECORD_FILE = "recovery_record.txt"

# The constants of the experiment.
CC4 = 4
GRID_VALUES = 201
# Convention: the share of the grid within 1.92 nats of its smallest value is a reading and decides nothing.
WITHIN_NATS = 1.92
RANDOM_STARTS = 10
START_SEED = 2026111921
SMOOTHING_WIDTH = 0.3
LBFGS_OBJECTIVE_TOLERANCE = 1e-12
LBFGS_GRADIENT_TOLERANCE = 1e-8
LBFGS_CAP = 20000
SIMPLEX_OFFSET = 0.5
SIMPLEX_PARAMETER_TOLERANCE = 1e-4
SIMPLEX_OBJECTIVE_TOLERANCE = 1e-6
SIMPLEX_CAP = 20000
# The generator's objective at the truth and the library's must agree to within this, times the larger of the
# generator's size and 1.
GENERATOR_TOLERANCE = 1e-5
# The values of scipy's status for L-BFGS-B: 1 when a cap ended the run, and 2 when the method ended it because
# its line search found no lower point, which scipy calls an abnormal end.
LBFGS_STATUS_CAP = 1
LBFGS_STATUS_LINE_SEARCH = 2

METHODS = ("lbfgs_hard", "lbfgs_smoothed", "nelder_mead")
TRUTH_START = "truth"


class NotFinite(Exception):
    """The objective or its gradient is not finite at a point that L-BFGS evaluated."""


def lbfgs(value_grad, lo, hi, u_start):
    """L-BFGS in the unbounded coordinates u.

    Returns the end point and three flags: whether the run ended on a cap, whether it ended because the line
    search found no lower point, and whether it failed.

    The method is scipy's minimize with the method L-BFGS-B and no bounds. It stops on scipy's own tests, a
    relative reduction of the objective below 1e-12 or a largest gradient component below 1e-8, or at a cap of
    20,000 iterations and 20,000 evaluations. scipy can also stop because its line search finds no lower point,
    which happens on an objective with jumps. Such a run has its own flag and is scored at its end point, and the
    analysis counts it. The run fails if the objective or its gradient is not finite at any point the method
    evaluates, and the end point of a failed run is its start. The Nelder-Mead method does not fail on such a
    value, as its own function says, and the report gives each method's number of failures. The method's own
    counts of iterations and evaluations are not read.
    """
    def objective(u):
        f, gradient = value_grad(gradlib.to_box(lo, hi, u))
        if not math.isfinite(f) or not np.all(np.isfinite(gradient)):
            raise NotFinite
        with np.errstate(over="ignore"):
            sigmoid = 1.0 / (1.0 + np.exp(-u))
        # The chain rule through to_box, whose derivative is the range times the logistic function's derivative.
        return f, gradient * (hi - lo) * sigmoid * (1.0 - sigmoid)

    u_start = np.array(u_start, dtype=float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = scipy.optimize.minimize(
                objective, u_start, jac=True, method="L-BFGS-B",
                options={"ftol": LBFGS_OBJECTIVE_TOLERANCE, "gtol": LBFGS_GRADIENT_TOLERANCE,
                         "maxiter": LBFGS_CAP, "maxfun": LBFGS_CAP})
    except NotFinite:
        return u_start, False, False, True
    return (np.array(result.x, dtype=float), result.status == LBFGS_STATUS_CAP,
            result.status == LBFGS_STATUS_LINE_SEARCH, False)


def nelder_mead(value, lo, hi, u_start):
    """The Nelder-Mead method of scipy in the coordinates u. Returns the same four things as lbfgs.

    The initial simplex is the start and the nine points offset from it by 0.5 in one coordinate each. A value
    that is not finite is given to the method as plus infinity, so that it moves away from it and continues. The
    method has no line search, so that flag is always false. Whether the method ended on a cap is read from
    scipy's status, and its counts of iterations and evaluations are not read.
    """
    def objective(u):
        f = value(gradlib.to_box(lo, hi, u))
        return f if math.isfinite(f) else math.inf

    u_start = np.array(u_start, dtype=float)
    simplex = np.vstack([u_start] + [u_start + SIMPLEX_OFFSET * row for row in np.eye(len(u_start))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = scipy.optimize.minimize(
            objective, u_start, method="Nelder-Mead",
            options={"initial_simplex": simplex, "xatol": SIMPLEX_PARAMETER_TOLERANCE,
                     "fatol": SIMPLEX_OBJECTIVE_TOLERANCE, "maxiter": SIMPLEX_CAP, "maxfev": SIMPLEX_CAP})
    # scipy's status is 1 when the cap on evaluations ended the run and 2 when the cap on iterations did.
    return np.array(result.x, dtype=float), result.status in (1, 2), False, False


def screen(values):
    """The reading of one synthetic episode from the objective on the grid of cc4: the number of grid values within
    1.92 nats of the smallest, and the smallest. Values that are not finite are within nothing, and with no finite
    value the number is 0 and the smallest is not a number."""
    finite = [f for f in values if math.isfinite(f)]
    if not finite:
        return 0, math.nan
    smallest = min(finite)
    return sum(1 for f in finite if f <= smallest + WITHIN_NATS), smallest


def agrees_with_generator(library_value, generator_value):
    """Whether the library's objective at the truth agrees with the generator's.

    They agree if both are finite and differ by at most 1e-5 times the larger of the generator's size and 1.
    """
    if not (math.isfinite(library_value) and math.isfinite(generator_value)):
        return False
    return abs(library_value - generator_value) <= GENERATOR_TOLERANCE * max(abs(generator_value), 1.0)


def draw_starts(synthetic_id, lo, hi):
    """The 10 random starting points of one synthetic episode, the same for every method."""
    rng = np.random.default_rng([START_SEED, synthetic_id])
    return lo + (hi - lo) * rng.random((RANDOM_STARTS, len(lo)))


def text(value):
    """The shortest text that reads back to the same double."""
    return repr(float(value))


# The state of one process: its copy of the library.
_state = {}


def initialize(synthetic_folder, grad_library):
    """Loads this process's copy of the library from the path given on the command line."""
    _state["grad"] = gradlib.GradientLibrary(grad_library, synthetic_folder)


def cc4_values(lib, i, x):
    """The hard model's objective on the grid of 201 values of cc4, with the other parameters as in x."""
    point = np.array(x, dtype=float)
    values = []
    for value in np.linspace(lib.lo[CC4], lib.hi[CC4], GRID_VALUES):
        point[CC4] = value
        values.append(lib.value(i, point))
    return values


def run_method(lib, i, method, u_start):
    """One calibration. Returns the end point in the box, the hard model's objective there, and the three flags."""
    if method == "lbfgs_hard":
        lib.configure(gradlib.MODEL_SUMO, 0.0)
        u_end, capped, line_search, failed = lbfgs(lambda x: lib.value_grad(i, x), lib.lo, lib.hi, u_start)
    elif method == "lbfgs_smoothed":
        lib.configure(gradlib.MODEL_SUMO, SMOOTHING_WIDTH)
        u_end, capped, line_search, failed = lbfgs(lambda x: lib.value_grad(i, x), lib.lo, lib.hi, u_start)
    else:
        lib.configure(gradlib.MODEL_SUMO, 0.0)
        u_end, capped, line_search, failed = nelder_mead(lambda x: lib.value(i, x), lib.lo, lib.hi, u_start)
    # Every end point is scored on the hard model. A run whose end value is not finite is a failure.
    lib.configure(gradlib.MODEL_SUMO, 0.0)
    x_end = gradlib.to_box(lib.lo, lib.hi, u_end)
    f_end = lib.value(i, x_end)
    return x_end, f_end, capped, line_search, failed or not math.isfinite(f_end)


def calibrate_episode(task):
    """The screening row of one synthetic episode and, if it enters, the rows of its runs and of its scans."""
    synthetic_id, real_id, truth, generator_value = task
    lib = _state["grad"]
    lib.configure(gradlib.MODEL_SUMO, 0.0)
    i = lib.index(synthetic_id)
    truth = np.array(truth, dtype=float)
    within, smallest = screen(cc4_values(lib, i, truth))
    at_truth = lib.value(i, truth)
    enters = agrees_with_generator(at_truth, generator_value)
    screening = ",".join([str(synthetic_id), str(real_id), str(within), text(smallest), text(at_truth),
                          text(generator_value), "1" if enters else "0", "1" if enters else "0"])
    runs, scans = [], []
    if not enters:
        return screening, runs, scans
    starts = [(str(s), x) for s, x in enumerate(draw_starts(synthetic_id, lib.lo, lib.hi))] + [(TRUTH_START, truth)]
    for method in METHODS:
        for name, x_given in starts:
            u_start = gradlib.from_box(lib.lo, lib.hi, x_given)
            # The start that is recorded is the one the method sees, after the map into u and back.
            x_start = gradlib.to_box(lib.lo, lib.hi, u_start)
            x_end, f_end, capped, line_search, failed = run_method(lib, i, method, u_start)
            key = [str(synthetic_id), str(real_id), method, name]
            runs.append(",".join(key + [text(v) for v in x_start] + [text(v) for v in x_end]
                                 + [text(f_end)] + ["1" if b else "0" for b in (capped, line_search, failed)]))
            # The reading along cc4 uses the runs from random starts only.
            if method == "lbfgs_hard" and name != TRUTH_START and not failed:
                finite = [f for f in cc4_values(lib, i, x_end) if math.isfinite(f)]
                scans.append(",".join(key + [text(f_end), text(min(finite, default=math.nan)),
                                             text(max(finite, default=math.nan))]))
    return screening, runs, scans


def read_truth(folder):
    """The tasks, one for each row of synthetic_truth.csv, in increasing order of the synthetic identifier."""
    path = pathlib.Path(folder) / TRUTH_FILE
    with open(path, newline="", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    tasks = [(int(r["synthetic_id"]), int(r["real_id"]), tuple(float(r[n]) for n in gradlib.SUMO_NAMES),
              float(r[GENERATOR_COLUMN])) for r in rows]
    if not tasks or len({t[0] for t in tasks}) != len(tasks):
        raise ValueError(f"{path} is empty or repeats an identifier")
    return sorted(tasks)


def write_table(path, header, groups):
    """Writes a header row and then the rows of every group, in order. The file must not exist."""
    with open(path, "x", encoding="ascii", newline="\n") as f:
        f.write(",".join(header) + "\n")
        for rows in groups:
            for row in rows:
                f.write(row + "\n")


def headers():
    names = gradlib.SUMO_NAMES
    screening = ["synthetic_id", "real_id", "grid_values_within_1.92_nats", "smallest_objective_on_grid",
                 "objective_at_truth", "generator_objective_at_truth", "agrees_with_generator", "enters"]
    runs = (["synthetic_id", "real_id", "method", "start"] + [f"start_{n}" for n in names]
            + [f"end_{n}" for n in names] + ["end_objective", "capped", "line_search", "failed"])
    scans = ["synthetic_id", "real_id", "method", "start", "end_objective", "smallest_objective_along_cc4",
             "largest_objective_along_cc4"]
    return screening, runs, scans


def print_progress(done, total):
    """Prints how many synthetic episodes are done, at every hundredth of the run and at its end, with no time."""
    if done == total or done % max(total // 100, 1) == 0:
        print(f"{done} of {total} synthetic episodes done", flush=True)


def box_rows(args):
    """The rows of the library's box of the SUMO formulation, the bounds that the calibration maps into."""
    lib = gradlib.GradientLibrary(args.grad_library, args.synthetic_dir)
    lib.configure(gradlib.MODEL_SUMO, 0.0)
    return [",".join([name, text(lo), text(hi)]) for name, lo, hi in zip(gradlib.SUMO_NAMES, lib.lo, lib.hi)]


def record_text(args, tasks, results, stride):
    # An episode has rows of runs only if it enters.
    entering = sum(1 for r in results if r[1])
    lines = [
        "The record of recovery_experiment.py, the third experiment.",
        "This record holds no time, no count of evaluations and no count of iterations.",
        f"Folder of synthetic episodes: {pathlib.Path(args.synthetic_dir).resolve()}",
        f"List of identifiers: {pathlib.Path(args.episode_ids).resolve()}",
        episode_list.scoring_stride_line(stride),
        f"Synthetic episodes: {len(tasks)}. Entering after the screening: {entering}.",
        f"Random starts on each entering episode: {RANDOM_STARTS}, and one start at the truth.",
        f"Methods: {', '.join(METHODS)}",
        f"Seed of the starts: {START_SEED}",
        f"Width of the smoothed model: {SMOOTHING_WIDTH}",
        f"Tolerance between the generator's objective at the truth and the library's: {GENERATOR_TOLERANCE:g}",
        f"L-BFGS: relative reduction below {LBFGS_OBJECTIVE_TOLERANCE:g}, largest gradient component below "
        f"{LBFGS_GRADIENT_TOLERANCE:g} nats per unit of u, or {LBFGS_CAP} iterations and evaluations",
        f"Nelder-Mead: {SIMPLEX_PARAMETER_TOLERANCE:g} in the parameters and {SIMPLEX_OBJECTIVE_TOLERANCE:g} nats in "
        f"the score, or {SIMPLEX_CAP} iterations and evaluations; simplex offset {SIMPLEX_OFFSET}",
        f"A start at an edge of the box is moved inward by {gradlib.EDGE_MARGIN:g} of the range",
        f"Processes: {args.processes}",
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}",
    ]
    return "\n".join(lines) + "\n"


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="The third experiment: recovery of known parameters.")
    parser.add_argument("--grad-library", required=True, help="the path of grad_lib.dll")
    parser.add_argument("--scoring-stride", action="store_true",
                        help="print the scoring stride that the library reports, and stop")
    parser.add_argument("--synthetic-dir")
    parser.add_argument("--episode-ids", help="the file that lists the identifiers of the synthetic episodes")
    parser.add_argument("--out-dir")
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args(argv)
    run_options = (args.synthetic_dir, args.episode_ids, args.out_dir)
    if args.scoring_stride and any(o is not None for o in run_options):
        parser.error("--scoring-stride takes only the path of the library")
    if not args.scoring_stride and any(o is None for o in run_options):
        parser.error("--synthetic-dir, --episode-ids and --out-dir are required")
    return args


def listed_tasks(args):
    """The tasks of synthetic_truth.csv, after checking that they carry exactly the listed identifiers."""
    ids = episode_list.read_episode_ids(args.episode_ids)
    tasks = read_truth(args.synthetic_dir)
    if tuple(t[0] for t in tasks) != ids:
        raise ValueError(f"{TRUTH_FILE} holds {len(tasks)} synthetic episodes, and the list {args.episode_ids} holds "
                         f"{len(ids)}; the two do not carry the same identifiers")
    return tasks


def main(argv=None):
    args = parse_arguments(argv)
    if args.scoring_stride:
        try:
            stride = gradlib.common_stride(gradlib.reported_strides(args.grad_library))
        except gradlib.LibraryError as error:
            print(f"{error}.", file=sys.stderr)
            return 2
        print(episode_list.scoring_stride_line(stride))
        return 0
    out = pathlib.Path(args.out_dir).resolve()
    if out.exists():
        print(f"{out} already exists, and the experiment runs once. Nothing was run.", file=sys.stderr)
        return 2
    if args.processes < 1:
        print("The number of processes must be positive.", file=sys.stderr)
        return 2
    try:
        tasks = listed_tasks(args)
        # The parent checks the library and the folder itself, so that a bad folder is reported here once and no
        # process is started on it.
        stride = gradlib.check_episodes(args.grad_library, args.synthetic_dir, [t[0] for t in tasks])
        # The box is read before the work, so that a failure to read it loses nothing.
        box = box_rows(args)
        # Each process loads the library from this path, passed to it through the pool's initializer.
        results = gradlib.run_in_processes(calibrate_episode, tasks, args.processes, initialize,
                                           (args.synthetic_dir, args.grad_library), progress=print_progress)
    except (gradlib.LibraryError, episode_list.ListError, ValueError, KeyError, OSError) as error:
        print(f"{error}. Nothing was written.", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    screening, runs, scans = headers()
    write_table(out / SCREENING_FILE, screening, [[r[0]] for r in results])
    write_table(out / RUNS_FILE, runs, [r[1] for r in results])
    write_table(out / SCAN_FILE, scans, [r[2] for r in results])
    write_table(out / BOX_FILE, ["parameter", "lower", "upper"], [box])
    (out / RECORD_FILE).write_text(record_text(args, tasks, results, stride), encoding="ascii", newline="\n")
    (out / episode_list.IDS_READ_FILE).write_text(episode_list.episode_ids_text(t[0] for t in tasks), encoding="ascii",
                                                  newline="\n")
    print(f"Wrote the files of the recovery experiment into {out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
