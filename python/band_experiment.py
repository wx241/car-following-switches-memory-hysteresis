"""The program of the experiment on hysteresis and learning by gradient.

Four rules share one band of equilibrium spacings and one hysteresis loop behind a slow leader. They differ in the
acceleration outside the band; include/car_following/models/spacing_band.hpp describes them. The program calibrates
each rule on episodes that the same rule made, so that the true parameters are known.

Run it from any folder with
    python -I band_experiment.py --library FILE --episodes-dir FOLDER --episode-ids FILE --out-dir FOLDER
                                 [--processes N]

True values. For each listed episode the program draws five sets of numbers uniformly: s0, T1 and w, which the four
rules share, and tau and b. It simulates each rule behind the recorded leader, from the recorded follower's first
frame. If the gap of any rule falls to zero or below, or a value is not finite, it draws the whole set again, and it
counts the draws in which each rule failed. A set that still fails after 1,000 draws is left out, and so is an episode
whose follower starts above the speed up to which the rules adapted from Newell have no jump. The file truth.csv holds
the number of draws and the reason of every set left out.

Synthetic speeds. Independent Gaussian noise of standard deviation 0.2 m/s is added to the simulated speeds, and a
negative speed is set to zero. The noise is the same for the four rules. The objective scores the frames from the third
on.

Calibration. Each synthetic episode is calibrated from 10 random starts and once from the true values, by L-BFGS, which
follows the gradient, and by the Nelder-Mead method, which uses only values. Both are those of recovery_experiment.py.
The starts are the same for the four rules and the two methods. For each run the program records the number of
evaluations, the lowest value it met, and the largest component of the gradient at the end, in the coordinates in which
the methods search. A run is scored at the point that its method returns, which for L-BFGS need not be the lowest it
met.

Slope test. On the first set of each episode, the program takes 10 random points and, at each, a window of 0.1, 1 and
10 percent of the range of every parameter, cut where it would leave the range. It records the ends of the window, the
change of the objective across the window and the integral of the gradient over it by the trapezoid rule, from 11 and
from 21 points.

Loop test. For 100 random sets of parameters, each rule follows a leader whose speed swings between 10 and 20 m/s, with
periods of 300, 1,200 and 4,800 s and steps of 0.1, 0.025 and 0.00625 s. The program records the area of the loop over
the area that the theory gives.

The program writes eight files into the output folder, which must not exist, and nothing anywhere else. No file holds a
time, and the rows are in the order of the episodes. The random numbers depend only on the fixed seeds, the identifier
and the number of the set, so two runs give the same files.

Exit codes: 0 when every file was written, and 2 for bad arguments, a refused output folder or a failure.
"""
import argparse
import math
import os
import pathlib
import sys

# The problems have four unknowns, so linear algebra on one thread is enough. Its library would otherwise reserve about
# 1.5 GB in every process. The variable must be set before numpy is loaded.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import scipy  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the
# place of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import bandlib  # noqa: E402
import episode_list  # noqa: E402
import gradlib  # noqa: E402
import recovery_experiment as calibration  # noqa: E402

SETS_PER_EPISODE = 5
MAX_DRAWS = 1000
NOISE_SD = 0.2
RANDOM_STARTS = 10
TRUTH_START = "truth"
METHODS = ("lbfgs", "nelder_mead")
SLOPE_POINTS = 10
WINDOWS = (0.001, 0.01, 0.1)
GRADIENT_POINTS = 21
LOOP_SETS = 100
LOOP_SPEEDS = (10.0, 20.0)
LOOP_PERIODS = (300.0, 1200.0, 4800.0)
LOOP_STEPS = (0.1, 0.025, 0.00625)
# The seeds of the four kinds of random numbers.
TRUTH_SEED, NOISE_SEED, START_SEED, SLOPE_SEED, LOOP_SEED = (2026122201, 2026122202, 2026122203, 2026122204, 2026122205)

TRUTH_FILE = "truth.csv"
RUNS_FILE = "runs.csv"
SLOPES_FILE = "slopes.csv"
LOOPS_FILE = "loops.csv"
BOX_FILE = "box.csv"
RECORD_FILE = "record.txt"
EPISODES_READ_FILE = "episodes_read.txt"

TRUTH_HEADER = ["episode", "set", "rule", "p1", "p2", "p3", "p4", "n_frames", "smallest_gap", "frames_beyond",
                "frames_below", "objective_at_truth", "draws", "collisions", "status"]
RUNS_HEADER = (["episode", "set", "rule", "method", "start"] + [f"start_p{j}" for j in range(1, 5)]
               + [f"end_p{j}" for j in range(1, 5)]
               + ["end_objective", "capped", "line_search", "failed", "zero_w_gradient_at_start", "evaluations",
                  "lowest_met", "end_gradient"])
SLOPES_HEADER = ["episode", "rule", "point", "parameter", "window", "from", "to", "change", "integral_11",
                 "integral_21", "largest_gradient"]
LOOPS_HEADER = ["loop_set", "rule", "period", "step", "ratio"]

ENTERS = "enters"
LEFT_OUT_COLLISION = "no set without a collision"
LEFT_OUT_SPEED = "starts above the speed cap"

_state = {}


def text(value):
    """The shortest text that reads back to the same double."""
    return repr(float(value))


def point_of(box, rule, unit):
    """The parameter vector of a rule at five numbers from 0 to 1, for s0, T1, w, tau and b."""
    lo, hi = box[rule]
    own = np.array([unit[0], unit[1], unit[2], unit[3] if bandlib.names(rule)[3] == "tau" else unit[4]])
    return lo + (hi - lo) * own


def initialize(library, folder, ids):
    lib = bandlib.BandLibrary(library, folder, ids)
    _state["lib"] = lib
    _state["box"] = {rule: lib.bounds(rule) for rule in bandlib.RULES}


def draw_truth(lib, box, i, episode, number):
    """One set of true values that no rule collides with: the simulation of each rule, or None if no such set was
    found, then the number of draws and, for each rule, the number of draws in which it collided."""
    rng = np.random.default_rng([TRUTH_SEED, episode, number])
    collisions = dict.fromkeys(bandlib.RULES, 0)
    for draws in range(1, MAX_DRAWS + 1):
        unit = rng.random(5)
        made = {}
        for rule in bandlib.RULES:
            p = point_of(box, rule, unit)
            made[rule] = (p, *lib.simulate(rule, i, p))
        failed = [rule for rule in bandlib.RULES if not made[rule][2] > 0.0]
        if not failed:
            return made, draws, collisions
        for rule in failed:
            collisions[rule] += 1
    return None, MAX_DRAWS, collisions


class Watched:
    """An objective that counts its evaluations and keeps the lowest value it gave."""

    def __init__(self, value, value_grad):
        self._value, self._value_grad = value, value_grad
        self.evaluations, self.lowest = 0, math.inf

    def _note(self, f):
        self.evaluations += 1
        if f < self.lowest:
            self.lowest = f

    def value(self, p):
        f = self._value(p)
        self._note(f)
        return f

    def value_grad(self, p):
        f, g = self._value_grad(p)
        self._note(f)
        return f, g


def largest_search_gradient(gradient, lo, hi, x):
    """The largest component of the gradient in the coordinates u of the search, where x = to_box(u)."""
    share = (x - lo) / (hi - lo)
    return float(np.max(np.abs(gradient * (hi - lo) * share * (1.0 - share))))


def calibrate(value, value_grad, lo, hi, method, x_given):
    """One run: the start as the method sees it, the end, the objective there, the flags and the watched objective."""
    watched = Watched(value, value_grad)
    u = gradlib.from_box(lo, hi, x_given)
    x_start = gradlib.to_box(lo, hi, u)
    if method == "lbfgs":
        u_end, capped, line_search, failed = calibration.lbfgs(watched.value_grad, lo, hi, u)
    else:
        u_end, capped, line_search, failed = calibration.nelder_mead(watched.value, lo, hi, u)
    x_end = gradlib.to_box(lo, hi, u_end)
    f_end = value(x_end)
    return x_start, x_end, f_end, (capped, line_search, failed or not math.isfinite(f_end)), watched


def slope_rows(episode, rule, value, value_grad, lo, hi, points):
    """The rows of the slope test of one rule on one episode, at points given in units of the range."""
    rows = []
    for k, unit in enumerate(points):
        x = lo + (hi - lo) * unit
        for j in range(bandlib.DIMENSION):
            for window in WINDOWS:
                half = 0.5 * window * (hi[j] - lo[j])
                a, b = max(lo[j], x[j] - half), min(hi[j], x[j] + half)
                places = np.linspace(a, b, GRADIENT_POINTS)
                along = np.tile(x, (GRADIENT_POINTS, 1))
                along[:, j] = places
                gradient = np.array([value_grad(q)[1][j] for q in along])
                fine = np.trapezoid(gradient, places)
                coarse = np.trapezoid(gradient[::2], places[::2])
                rows.append(",".join([str(episode), rule, str(k), str(j + 1), text(window), text(a), text(b),
                                      text(value(along[-1]) - value(along[0])), text(coarse), text(fine),
                                      text(np.max(np.abs(gradient)))]))
    return rows


def left_out_rows(episode, number, draws, collisions, reason):
    blank = [""] * (len(TRUTH_HEADER) - 6)
    return [",".join([str(episode), str(number), rule] + blank + [str(draws), str(collisions[rule]), reason])
            for rule in bandlib.RULES]


def work_on_episode(i):
    """The rows of the truth, of the runs and of the slope test of one recorded episode."""
    lib, box = _state["lib"], _state["box"]
    episode = lib.ids[i]
    truth, runs, slopes = [], [], []
    if lib.start_speed(i) > lib.speed_cap:
        for number in range(SETS_PER_EPISODE):
            truth += left_out_rows(episode, number, 0, dict.fromkeys(bandlib.RULES, 0), LEFT_OUT_SPEED)
        return truth, runs, slopes
    for number in range(SETS_PER_EPISODE):
        made, draws, collisions = draw_truth(lib, box, i, episode, number)
        if made is None:
            truth += left_out_rows(episode, number, draws, collisions, LEFT_OUT_COLLISION)
            continue
        noise = np.random.default_rng([NOISE_SEED, episode, number]).normal(0.0, NOISE_SD, lib.n_frames(i))
        starts = np.random.default_rng([START_SEED, episode, number]).random((RANDOM_STARTS, bandlib.DIMENSION))
        points = np.random.default_rng([SLOPE_SEED, episode]).random((SLOPE_POINTS, bandlib.DIMENSION))
        for rule in bandlib.RULES:
            lo, hi = box[rule]
            p, speeds, gap, beyond, below = made[rule]
            value, value_grad = lib.objective(rule, i, np.maximum(speeds + noise, 0.0))
            truth.append(",".join([str(episode), str(number), rule] + [text(x) for x in p]
                                  + [str(len(speeds)), text(gap), str(beyond), str(below), text(value(p)), str(draws),
                                     str(collisions[rule]), ENTERS]))
            given = [(str(s), lo + (hi - lo) * u) for s, u in enumerate(starts)] + [(TRUTH_START, p)]
            for method in METHODS:
                for name, x in given:
                    x_start, x_end, f_end, flags, watched = calibrate(value, value_grad, lo, hi, method, x)
                    flags = (*flags, value_grad(x_start)[1][bandlib.W] == 0.0)
                    end_gradient = largest_search_gradient(value_grad(x_end)[1], lo, hi, x_end)
                    runs.append(",".join([str(episode), str(number), rule, method, name] + [text(v) for v in x_start]
                                         + [text(v) for v in x_end] + [text(f_end)]
                                         + ["1" if flag else "0" for flag in flags]
                                         + [str(watched.evaluations), text(watched.lowest), text(end_gradient)]))
            if number == 0:
                slopes += slope_rows(episode, rule, value, value_grad, lo, hi, points)
    return truth, runs, slopes


def work_on_loop(number):
    """The rows of the loop test of one set of parameters."""
    lib, box = _state["lib"], _state["box"]
    unit = np.random.default_rng([LOOP_SEED, number]).random(5)
    rows = []
    for rule in bandlib.RULES:
        p = point_of(box, rule, unit)
        for period in LOOP_PERIODS:
            for step in LOOP_STEPS:
                ratio = lib.loop_area(rule, p, *LOOP_SPEEDS, period, step) / bandlib.expected_loop_area(p, *LOOP_SPEEDS)
                rows.append(",".join([str(number), rule, text(period), text(step), text(ratio)]))
    return rows


def work(task):
    kind, number = task
    return work_on_loop(number) if kind == "loop" else work_on_episode(number)


def print_progress(done, total):
    """Prints how much is done, at every hundredth of the run and at its end, with no time."""
    if done == total or done % max(total // 100, 1) == 0:
        print(f"{done} of {total} tasks done", flush=True)


def box_rows(library):
    lib = bandlib.BandLibrary(library)
    rows = []
    for rule in bandlib.RULES:
        lo, hi = lib.bounds(rule)
        rows += [",".join([rule, str(j + 1), name, text(lo[j]), text(hi[j])])
                 for j, name in enumerate(bandlib.names(rule))]
    return rows


def record_text(args, ids):
    lines = [
        "The record of band_experiment.py.",
        "This record holds no time.",
        f"Folder of the recorded episodes: {pathlib.Path(args.episodes_dir).resolve()}",
        f"List of identifiers: {pathlib.Path(args.episode_ids).resolve()}",
        f"Recorded episodes: {len(ids)}. Sets of true values for each: {SETS_PER_EPISODE}.",
        f"Noise: standard deviation {NOISE_SD} m/s. Random starts: {RANDOM_STARTS}, and one start at the truth.",
        f"Seeds of the truth, the noise, the starts, the slope test and the loops: {TRUTH_SEED}, {NOISE_SEED}, "
        f"{START_SEED}, {SLOPE_SEED}, {LOOP_SEED}",
        f"Slope test: {SLOPE_POINTS} points, windows {WINDOWS} of the range, {GRADIENT_POINTS} gradients in each",
        f"Loop test: {LOOP_SETS} sets, speeds {LOOP_SPEEDS} m/s, periods {LOOP_PERIODS} s, steps {LOOP_STEPS} s",
        f"Processes: {args.processes}",
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}",
    ]
    return "\n".join(lines) + "\n"


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="The experiment on hysteresis and learning by gradient.")
    parser.add_argument("--library", required=True, help="the path of band_lib.dll")
    parser.add_argument("--episodes-dir", required=True)
    parser.add_argument("--episode-ids", required=True, help="the file that lists the identifiers of the episodes")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--processes", type=int, default=8)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_arguments(argv)
    out = pathlib.Path(args.out_dir).resolve()
    if out.exists():
        print(f"{out} already exists. Nothing was run.", file=sys.stderr)
        return 2
    if args.processes < 1:
        print("The number of processes must be positive.", file=sys.stderr)
        return 2
    try:
        ids = episode_list.read_episode_ids(args.episode_ids)
        # The parent reads every episode once, so that a bad folder is reported here and no process is started on it.
        bandlib.BandLibrary(args.library, args.episodes_dir, ids)
        box = box_rows(args.library)
        tasks = [("loop", n) for n in range(LOOP_SETS)] + [("episode", i) for i in range(len(ids))]
        results = gradlib.run_in_processes(work, tasks, args.processes, initialize,
                                           (args.library, args.episodes_dir, ids), progress=print_progress)
    except (gradlib.LibraryError, episode_list.ListError, ValueError, OSError) as error:
        print(f"{error}. Nothing was written.", file=sys.stderr)
        return 2
    loops, episodes = results[:LOOP_SETS], results[LOOP_SETS:]
    out.mkdir(parents=True)
    calibration.write_table(out / TRUTH_FILE, TRUTH_HEADER, [r[0] for r in episodes])
    calibration.write_table(out / RUNS_FILE, RUNS_HEADER, [r[1] for r in episodes])
    calibration.write_table(out / SLOPES_FILE, SLOPES_HEADER, [r[2] for r in episodes])
    calibration.write_table(out / LOOPS_FILE, LOOPS_HEADER, loops)
    calibration.write_table(out / BOX_FILE, ["rule", "place", "parameter", "lower", "upper"], [box])
    (out / RECORD_FILE).write_text(record_text(args, ids), encoding="ascii", newline="\n")
    (out / episode_list.IDS_READ_FILE).write_text(episode_list.episode_ids_text(ids), encoding="ascii", newline="\n")
    folder = pathlib.Path(args.episodes_dir).resolve()
    (out / EPISODES_READ_FILE).write_text("".join(f"{folder / f'episode_{e:04d}.bin'}\n" for e in ids),
                                          encoding="utf-8", newline="\n")
    print(f"Wrote the files of the experiment into {out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
