"""The program that calibrates the rules with hysteresis on the recorded speeds.

The four rules share one band of equilibrium spacings and one hysteresis loop behind a slow leader. They differ in the
acceleration outside the band; include/car_following/models/spacing_band.hpp describes them. The program calibrates
each rule on the recorded speeds of each follower, once with the gradient and once without it, from the same starts.
The intelligent driver model, which has no threshold, is calibrated in the same way for comparison.

Run it from any folder with
    python -I band_fit_experiment.py --band-library FILE --gradient-library FILE --episodes-dir FOLDER
                                     --episode-ids FILE --out-dir FOLDER [--processes N]

Objective. The simulated follower starts from the recorded follower's first frame and follows the recorded leader. The
objective is (M / 2) ln(S / M), where S is the sum of the squared differences between the simulated and the recorded
speeds over the M frames from the third on. Both libraries compute it, in double precision.

Calibration. Each model is calibrated on each episode from 10 random starts, by L-BFGS, which follows the gradient, and
by the Nelder-Mead method, which uses only values. Both are those of recovery_experiment.py. The starts are the same
for the two methods. The four rules share the numbers from which s0, T1 and w start. For each run the program records
the start and the end, the objective at both, the number of evaluations, the lowest value the run met and, at the end,
the largest component of the gradient in the coordinates of the search. A run is scored at the point that its method
returns, which for L-BFGS need not be the lowest it met. For the rules it also records, at the start and at the end, the
number of frames in which the spacing of the simulated follower lay beyond the far edge of the band and below the near
edge, and at the end its smallest gap. For the start and the end it records the parameters along which the gradient is
exactly zero, as one digit for each parameter, 1 where it is zero. Within the band no rule accelerates, so a parameter
that acts only beyond an edge has a zero gradient if the follower never goes there.

The program writes six files into the output folder, which must not exist, and nothing anywhere else. No file holds a
time, and the rows are in the order of the episodes. The random numbers depend only on the fixed seed and the
identifier, so two runs give the same files.

Exit codes: 0 when every file was written, and 2 for bad arguments, a refused output folder or a failure.
"""
import argparse
import os
import pathlib
import struct
import sys

# The problems have four or five unknowns, so linear algebra on one thread is enough. The variable must be set before
# numpy is loaded.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import scipy  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the
# place of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import band_experiment as band  # noqa: E402
import bandlib  # noqa: E402
import episode_list  # noqa: E402
import gradlib  # noqa: E402
import recovery_experiment as calibration  # noqa: E402

IDM = "idm"
MODELS = (*bandlib.RULES, IDM)
METHODS = band.METHODS
RANDOM_STARTS = 10
START_SEED = 2026122501
# The largest number of parameters of a model, and so the number of parameter columns.
WIDTH = 5
# The first scored frame, counted from zero.
FIRST_SCORED_FRAME = 2

RUNS_FILE = "fits.csv"
EPISODES_FILE = "episodes_fitted.csv"
BOX_FILE = "fit_box.csv"
RECORD_FILE = "record.txt"
EPISODES_READ_FILE = "episodes_read.txt"

EPISODES_HEADER = ["episode", "follower", "leader", "lane", "start_frame", "n_frames", "start_speed"]
RUNS_HEADER = (["episode", "model", "method", "start"] + [f"start_p{j}" for j in range(1, WIDTH + 1)]
               + [f"end_p{j}" for j in range(1, WIDTH + 1)]
               + ["start_objective", "end_objective", "capped", "line_search", "failed", "evaluations", "lowest_met",
                  "end_gradient", "start_zeros", "end_zeros", "start_beyond", "start_below", "smallest_gap",
                  "frames_beyond", "frames_below"])
BOX_HEADER = ["model", "place", "parameter", "lower", "upper"]

# An episode file holds a header of 32 bytes and then 28 bytes for each frame, all in little-endian order.
FILE_HEADER = struct.Struct("<6i2f")
FRAME = np.dtype([("frame", "<i4"), ("x_leader", "<f4"), ("v_leader", "<f4"), ("x_follower", "<f4"),
                  ("v_follower", "<f4"), ("spacing", "<f4"), ("speed_difference", "<f4")])

text = band.text
_state = {}


def read_recorded(folder, episode):
    """The header's first six numbers and the recorded speeds of the follower, in double precision."""
    path = gradlib.episode_path(folder, episode)
    data = path.read_bytes()
    if len(data) < FILE_HEADER.size:
        raise ValueError(f"{path} is too short to be an episode")
    header = FILE_HEADER.unpack_from(data)[:6]
    n_frames = header[5]
    size = FILE_HEADER.size + n_frames * FRAME.itemsize
    if header[0] != episode or n_frames <= FIRST_SCORED_FRAME or len(data) != size:
        raise ValueError(f"{path} is not episode {episode} at 10 frames per second with its frames complete")
    speeds = np.frombuffer(data, FRAME, offset=FILE_HEADER.size)["v_follower"].astype(float)
    if not np.all(np.isfinite(speeds)):
        raise ValueError(f"{path} holds a speed that is not finite")
    return header, speeds


def initialize(band_library, gradient_library, folder, ids):
    lib = bandlib.BandLibrary(band_library, folder, ids)
    idm = gradlib.GradientLibrary(gradient_library, folder)
    idm.configure(gradlib.MODEL_IDM)
    _state.update(folder=folder, lib=lib, idm=idm, box=boxes(lib, idm))


def boxes(lib, idm):
    return {**{rule: lib.bounds(rule) for rule in bandlib.RULES}, IDM: (idm.lo, idm.hi)}


def names(model):
    return gradlib.IDM_NAMES if model == IDM else bandlib.names(model)


def starts_of(episode, box):
    """The starts of every model on one episode: for each model, one row for each start."""
    unit = np.random.default_rng([START_SEED, episode]).random((RANDOM_STARTS, 2 * WIDTH))
    made = {rule: np.array([band.point_of(box, rule, u[:WIDTH]) for u in unit]) for rule in bandlib.RULES}
    lo, hi = box[IDM]
    made[IDM] = lo + (hi - lo) * unit[:, WIDTH:WIDTH + len(lo)]
    return made


def padded(values):
    return [text(v) for v in values] + [""] * (WIDTH - len(values))


def zeros(gradient):
    """One digit for each parameter, 1 where the gradient is exactly zero."""
    return "".join("1" if g == 0.0 else "0" for g in gradient)


def objectives_of(model, i, episode, speeds):
    """The objective of a model on one episode, and the objective with its gradient."""
    if model != IDM:
        return _state["lib"].objective(model, i, speeds)
    idm = _state["idm"]
    place = idm.index(episode)
    return (lambda p: idm.value_double(place, p)), (lambda p: idm.value_grad_double(place, p))


def work(i):
    """The row of one recorded episode, and the rows of its runs."""
    lib, box = _state["lib"], _state["box"]
    episode = lib.ids[i]
    header, speeds = read_recorded(_state["folder"], episode)
    if len(speeds) != lib.n_frames(i) or speeds[0] != lib.start_speed(i):
        raise ValueError(f"episode {episode} read here differs from the one that the library holds")
    row = ",".join([str(h) for h in header] + [text(speeds[0])])
    starts = starts_of(episode, box)
    rows = []
    for model in MODELS:
        lo, hi = box[model]
        value, value_grad = objectives_of(model, i, episode, speeds)
        for method in METHODS:
            for number, x in enumerate(starts[model]):
                x_start, x_end, f_end, flags, watched = band.calibrate(value, value_grad, lo, hi, method, x)
                gradient = value_grad(x_end)[1]
                end_gradient = band.largest_search_gradient(gradient, lo, hi, x_end)
                if model == IDM:
                    follower = [""] * 5
                else:
                    _, _, start_beyond, start_below = lib.simulate(model, i, x_start)
                    _, gap, beyond, below = lib.simulate(model, i, x_end)
                    follower = [str(start_beyond), str(start_below), text(gap), str(beyond), str(below)]
                rows.append(",".join([str(episode), model, method, str(number)] + padded(x_start) + padded(x_end)
                                     + [text(value(x_start)), text(f_end)] + ["1" if flag else "0" for flag in flags]
                                     + [str(watched.evaluations), text(watched.lowest), text(end_gradient),
                                        zeros(value_grad(x_start)[1]), zeros(gradient)]
                                     + follower))
    return row, rows


def box_rows(box):
    return [",".join([model, str(j + 1), name, text(box[model][0][j]), text(box[model][1][j])])
            for model in MODELS for j, name in enumerate(names(model))]


def record_text(args, ids):
    lines = [
        "The record of band_fit_experiment.py.",
        "This record holds no time.",
        f"Folder of the recorded episodes: {pathlib.Path(args.episodes_dir).resolve()}",
        f"List of identifiers: {pathlib.Path(args.episode_ids).resolve()}",
        f"Recorded episodes: {len(ids)}. Models: {', '.join(MODELS)}. Methods: {', '.join(METHODS)}.",
        f"Random starts: {RANDOM_STARTS}. Seed of the starts: {START_SEED}.",
        "The speeds are the recorded ones. The objective scores the frames from the third on.",
        f"Processes: {args.processes}",
        f"Python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}",
    ]
    return "\n".join(lines) + "\n"


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="The calibration of the rules with hysteresis on recorded speeds.")
    parser.add_argument("--band-library", required=True, help="the path of band_lib.dll")
    parser.add_argument("--gradient-library", required=True, help="the path of grad_lib.dll")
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
        # The parent reads every episode once with each library and once here, so that a bad folder is reported once and
        # no process is started on it.
        stride = gradlib.check_episodes(args.gradient_library, args.episodes_dir, ids, others_allowed=True)
        if stride != gradlib.STRIDE:
            raise gradlib.LibraryError(f"the gradient library scores every {stride} frames")
        lib = bandlib.BandLibrary(args.band_library, args.episodes_dir, ids)
        idm = gradlib.GradientLibrary(args.gradient_library, args.episodes_dir)
        idm.configure(gradlib.MODEL_IDM)
        box = box_rows(boxes(lib, idm))
        for episode in ids:
            _, speeds = read_recorded(args.episodes_dir, episode)
            if speeds[0] > lib.speed_cap:
                raise ValueError(f"the follower of episode {episode} starts above {lib.speed_cap:g} m/s, where the "
                                 "rules adapted from Newell have a jump")
        results = gradlib.run_in_processes(work, range(len(ids)), args.processes, initialize,
                                           (args.band_library, args.gradient_library, args.episodes_dir, ids),
                                           progress=band.print_progress)
    except (gradlib.LibraryError, episode_list.ListError, ValueError, OSError) as error:
        print(f"{error}. Nothing was written.", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    calibration.write_table(out / EPISODES_FILE, EPISODES_HEADER, [[r[0]] for r in results])
    calibration.write_table(out / RUNS_FILE, RUNS_HEADER, [r[1] for r in results])
    calibration.write_table(out / BOX_FILE, BOX_HEADER, [box])
    (out / RECORD_FILE).write_text(record_text(args, ids), encoding="ascii", newline="\n")
    (out / episode_list.IDS_READ_FILE).write_text(episode_list.episode_ids_text(ids), encoding="ascii", newline="\n")
    folder = pathlib.Path(args.episodes_dir).resolve()
    (out / EPISODES_READ_FILE).write_text("".join(f"{gradlib.episode_path(folder, e)}\n" for e in ids),
                                          encoding="utf-8", newline="\n")
    print(f"Wrote the files of the experiment into {out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
