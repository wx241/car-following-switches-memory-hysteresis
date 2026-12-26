"""The program of the gradient experiment: what the gradient carries.

This program only computes and records. The checks and the readings are judged by analyze_gradient.py from the
files written here.

Run it from any folder with
    python -I gradient_experiment.py --grad-library FILE --scalar-library FILE --episodes-dir FOLDER
                                     --episode-ids FILE --out-dir FOLDER [--processes N] [--points N]
    python -I gradient_experiment.py --grad-library FILE --scalar-library FILE --scoring-stride

The options --grad-library and --scalar-library give the paths of grad_lib.dll and scalar_replay_lib.dll. The file
given by --episode-ids lists the identifiers of the episodes, in the form that episode_list.py describes. The
gradient library reads every episode file in the folder, and the program refuses to start unless the episodes it
read carry exactly the listed identifiers. The program takes 1,000 points on each listed episode. The option
--points exists for a smoke test, which runs a few points on each episode.

Both libraries report their scoring stride, and the program refuses to start unless the two agree with each other
and with the stride of the program's own replay below. The option --scoring-stride prints the line "Scoring stride
in frames: N" with that stride and stops.

For the SUMO formulation at width zero, at each point drawn uniformly from the box, the program records the value
by gl_value, the production value by gl_reference, the value of the scalar replay library, the gradient, and the
episode's number of frames, which scales the analysis's check of the value against the production value. For each
of the nine parameters and each of three windows, of 0.1, 1 and 10 percent of the parameter's range, centred on the
point and clipped to the box, with one file for each window, it records the value at the two ends by
gl_value_double and the mean, over eleven equally spaced points of the window, of the gradient along that parameter.
Along cc0 and cc1 it also records the mean over 21 points: the eleven and the ten midpoints between them, so that the
two means share the eleven evaluations. It also records, at each point, the number of gradients it
computed, the number of those whose component along cc3 and along cc4 is finite and not zero, the largest size of the
gradient along cc3 and along cc4 over every finite gradient it computed, and the number of the gradients it computed
inside the point's windows that have a component that is not finite. The analysis counts a point with such a
gradient as a failure.

For the intelligent driver model, at each point drawn uniformly from its box, it records the same for each of the
five parameters and the 0.1 percent window only, which is the window of the control. It records the mean of the
eleven gradients from double-precision dual numbers, gl_value_grad_double, beside the mean of the eleven from
single-precision ones, and the values at the two ends by gl_value, in single precision, beside those by
gl_value_double. It records the means over 21 points too, in both precisions, which the analysis uses as the control
of the paired row of the missed share, since this model has no switch. It also replays the model itself in double
precision, in the function idm_replay below, at the eleven points of each window. From that replay it records the
smallest value over all steps of the speed floor's argument, the speed plus the acceleration times the step, and the
largest difference between its own value and
gl_value_double, both as a share of the library's value and in units of the larger of the library's value's size
and 1. It also records the larger of the two differences, at the two ends of the window, between gl_value and
gl_value_double.

The program writes nine files into the output folder and nothing anywhere else. It refuses an output folder
that exists. It records no time and no count of evaluations, and it writes its rows in the order of the episodes
and the points, not in the order in which the processes finished.

Before it starts any process, the program loads the gradient library itself and checks that the folder holds
every episode it will compute on. A process that cannot start or that stops while it works ends the run with an
error.

If the scalar replay library reports a failure at a point, the episode stops at that point, and the program names
the episode and the point and writes nothing. No episode starts after that. The episodes that other processes are
already computing finish first, and their rows are discarded.

Exit codes: 0 when every file was written, 2 for bad arguments, a refused output folder or a failure, and 4 when
the scalar replay library reported a failure at a point.
"""
import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the
# place of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import episode_list  # noqa: E402
import gradlib  # noqa: E402

# The constants of the experiment.
POINTS_PER_EPISODE = 1000
WINDOW_SHARES = (0.001, 0.01, 0.1)
IDM_WINDOW_SHARE = 0.001
GRADIENT_POINTS = 11
# Along cc0 and cc1 the mean is also taken over 21 points, the eleven and the ten midpoints between them.
FINE_GRADIENT_POINTS = 2 * GRADIENT_POINTS - 1
FINE_PARAMETERS = ("cc0", "cc1")
# The seeds of the points. Each episode has its own generator, seeded by a seed below and the episode's
# identifier, so that an episode's points do not depend on which other episodes are run.
SUMO_SEED = 2026111911
IDM_SEED = 2026111912

SUMO_POINTS_FILE = "gradient_sumo_points.csv"
# One file of windows for each window.
SUMO_WINDOWS_FILES = tuple(f"gradient_sumo_windows_{share:g}.csv" for share in WINDOW_SHARES)
IDM_POINTS_FILE = "gradient_idm_points.csv"
IDM_WINDOWS_FILE = "gradient_idm_windows.csv"
RECORD_FILE = "gradient_record.txt"
EPISODES_READ_FILE = "episodes_read.txt"

CC3, CC4 = 3, 4

# The layout of an episode file: a header of eight 4-byte fields, then the frames, of seven 4-byte fields each. In a
# file of version 2 the header's count of frames holds -2, and three 4-byte integers follow the header: the version, 2,
# the number of frames, and the frame rate in frames per second, one of 10, 25 and 30. A file of version 1 is at 10
# frames per second. The program takes only episodes at 10 frames per second, gradlib.FRAME_RATE, since the library's
# stride and the replay below count frames at that rate.
HEADER_TYPE = np.dtype([("episode_id", "<i4"), ("follower_id", "<i4"), ("leader_id", "<i4"), ("lane", "<i4"),
                        ("start_frame", "<i4"), ("n_frames", "<i4"), ("L_leader", "<f4"), ("L_follower", "<f4")])
FRAME_TYPE = np.dtype([("frame_id", "<i4"), ("x_leader", "<f4"), ("v_leader", "<f4"), ("x_follower", "<f4"),
                       ("v_follower", "<f4"), ("s_obs", "<f4"), ("dv_obs", "<f4")])
EXTENSION_TYPE = np.dtype([("version", "<i4"), ("n_frames", "<i4"), ("frame_rate", "<i4")])
assert HEADER_TYPE.itemsize == 32 and FRAME_TYPE.itemsize == 28 and EXTENSION_TYPE.itemsize == 12
VERSION_2_MARKER = -2
FRAME_RATES = (10, 25, 30)
VERSION_1_FRAME_RATE = 10


def frame_step(rate):
    """The step of the replay at the frame rate: the frame interval 1 / rate in single precision, which the library's
    double-precision objective reads as a double. At 10 frames per second it is the double of 0.1 in single
    precision."""
    return float(np.float32(1) / np.float32(rate))


def read_extension(path, data, offset):
    """The number of frames and the frame rate of a file of version 2, from the extension at the offset, checked."""
    if len(data) < offset + EXTENSION_TYPE.itemsize:
        raise ValueError(f"{path} is shorter than a version 2 header")
    extension = np.frombuffer(data, dtype=EXTENSION_TYPE, offset=offset, count=1)[0]
    if int(extension["version"]) != 2:
        raise ValueError(f"{path}: the header marks version 2, but the version field holds {int(extension['version'])}")
    if int(extension["frame_rate"]) not in FRAME_RATES:
        raise ValueError(f"{path}: the frame rate {int(extension['frame_rate'])} is not one of 10, 25 and 30")
    return int(extension["n_frames"]), int(extension["frame_rate"])


def read_episode(path, episode_id):
    """Reads an episode file of either version into a header, an array of frames and the replay's step, and checks
    its size, its identifier and its frame rate. The header holds the true number of frames for either version. An
    episode at a rate other than gradlib.FRAME_RATE is refused with a ValueError."""
    data = pathlib.Path(path).read_bytes()
    if len(data) < HEADER_TYPE.itemsize:
        raise ValueError(f"{path} is shorter than an episode header")
    header = np.frombuffer(data, dtype=HEADER_TYPE, count=1).copy()[0]
    offset, rate = HEADER_TYPE.itemsize, VERSION_1_FRAME_RATE
    if int(header["n_frames"]) == VERSION_2_MARKER:
        header["n_frames"], rate = read_extension(path, data, offset)
        offset += EXTENSION_TYPE.itemsize
    body = len(data) - offset
    n = int(header["n_frames"])
    if n < 2 or body != n * FRAME_TYPE.itemsize:
        raise ValueError(f"{path}: the header gives {n} frames, but the file holds {body} bytes after it")
    if int(header["episode_id"]) != episode_id:
        raise ValueError(f"{path}: its header gives the identifier {int(header['episode_id'])}")
    if rate != gradlib.FRAME_RATE:
        raise ValueError(f"{path}: it is sampled at {rate} frames per second, and the program takes only "
                         f"{gradlib.FRAME_RATE}")
    return header, np.frombuffer(data, dtype=FRAME_TYPE, offset=offset, count=n), frame_step(rate)


def idm_replay(header, frames, params, step):
    """Replays the intelligent driver model in double precision at many parameter vectors at once.

    params has one row per vector and the columns v0, s0, T, a and b. The function returns the objective of each
    row and the smallest value over the steps of the speed floor's argument, v + a times the step. It follows
    the library's double-precision objective operation for operation, with z1 and z2 at zero, so that the two
    should agree closely. It is written apart from the library, so that the agreement is a check of both. It
    scores every gradlib.STRIDE frames, which counts frames at gradlib.FRAME_RATE, so it takes only an episode that
    read_episode has read, since read_episode refuses any other rate.
    """
    v0, s0, headway, a_max, b = (params[:, j] for j in range(5))
    length = float(header["L_leader"])
    x_leader = frames["x_leader"].astype(np.float64)
    v_leader = frames["v_leader"].astype(np.float64)
    v_follower = frames["v_follower"].astype(np.float64)
    rows = params.shape[0]
    x = np.full(rows, float(frames["x_follower"][0]))
    v = np.full(rows, float(v_follower[0]))
    total = np.zeros(rows)
    lowest = np.full(rows, np.inf)
    used = 0
    root = 2.0 * np.sqrt(a_max * b)
    with np.errstate(all="ignore"):
        for k in range(len(frames) - 1):
            gap = x_leader[k] - x - length
            dv = v - v_leader[k]
            s_star = s0 + v * headway + v * dv / root
            ratio = v / v0
            v_term = ratio * ratio * ratio * ratio
            s_term = (s_star / gap) * (s_star / gap)
            acceleration = a_max * (1.0 - v_term - s_term)
            argument = v + acceleration * step
            # A value that is not a number counts as below every threshold, so it is kept as minus infinity.
            lowest = np.minimum(lowest, np.where(np.isnan(argument), -np.inf, argument))
            x = x + v * step
            # The library's maximum returns zero when the argument is not a number.
            v = np.where(argument > 0.0, argument, 0.0)
            if (k + 1) % gradlib.STRIDE != 0:
                continue
            # With z1 and z2 at zero the error sequence has no memory, and the whitened error is the error.
            if (k + 1) // gradlib.STRIDE >= gradlib.ERROR_PARAMETERS:
                error = v - v_follower[k + 1]
                total = total + error * error
                used += 1
        m = float(used)
        value = 0.5 * m * np.log(total / m) if used > 0 else np.full(rows, np.nan)
    return value, lowest


def window_of(lo, hi, centre, share):
    """The ends of a window of the given share of the range, centred on a value and clipped to the box."""
    half = 0.5 * share * (hi - lo)
    return max(lo, centre - half), min(hi, centre + half)


def draw_points(seed, episode_id, lo, hi, count):
    """The points of one episode, drawn uniformly from the box by a generator of its own."""
    rng = np.random.default_rng([seed, episode_id])
    return lo + (hi - lo) * rng.random((count, len(lo)))


def text(value):
    """The shortest text that reads back to the same double."""
    return repr(float(value))


# The state of one process: its copies of the two libraries, and the episode folder.
_state = {}


def initialize(episodes_folder, grad_library, scalar_library):
    """Loads this process's copies of the two libraries from the paths given on the command line."""
    _state["folder"] = pathlib.Path(episodes_folder)
    _state["grad"] = gradlib.GradientLibrary(grad_library, episodes_folder)
    _state["scalar"] = gradlib.ScalarReplay(scalar_library)


def window_points(lo_q, hi_q, fine):
    """The points of a window at which the gradient is taken: eleven equally spaced, and with fine also the ten
    midpoints between them, in increasing order, so that the eleven are the points of even index."""
    coarse = np.linspace(lo_q, hi_q, GRADIENT_POINTS)
    if not fine:
        return coarse
    points = np.empty(FINE_GRADIENT_POINTS)
    points[0::2] = coarse
    points[1::2] = 0.5 * (coarse[:-1] + coarse[1:])
    return points


def mean_if_finite(values):
    """The mean of the values, or a value that is not a number if one of them is not finite, and the number that are
    not finite."""
    finite = np.isfinite(values)
    return (float(np.mean(values)) if finite.all() else float("nan")), int((~finite).sum())


def scan_window(lib, i, x, q, lo_q, hi_q, tracked, fine=False, gradient=None):
    """The values at the two ends of a window along parameter q, and the gradients inside it.

    The gradient is taken by gradient, lib.value_grad unless another is given. Returns a dictionary: the value at each
    end by gl_value_double, the mean over the eleven points of the gradient along q and the number of those that are
    not finite, with fine the same over 21 points, the number of gradients computed, and, for each tracked parameter,
    the largest size over the finite values and the number of finite values that are not zero, and the number of
    gradients that have any component that is not finite. A gradient that is not finite is counted and is not a size,
    so that it makes the point a counted failure in the analysis and does not look like a gradient that is not zero.
    """
    gradient = lib.value_grad if gradient is None else gradient
    point = x.copy()
    point[q] = lo_q
    f_lo = lib.value_double(i, point)
    point[q] = hi_q
    f_hi = lib.value_double(i, point)
    along, largest, nonzero, not_finite = [], [0.0] * len(tracked), [0] * len(tracked), 0
    points = window_points(lo_q, hi_q, fine)
    for value in points:
        point[q] = value
        _, g = gradient(i, point)
        along.append(g[q])
        not_finite += 0 if np.all(np.isfinite(g)) else 1
        for j, t in enumerate(tracked):
            if np.isfinite(g[t]):
                largest[j] = max(largest[j], abs(g[t]))
                nonzero[j] += g[t] != 0.0
    along = np.array(along)
    mean, bad = mean_if_finite(along[0::2] if fine else along)
    mean_fine, bad_fine = mean_if_finite(along) if fine else (None, None)
    return {"f_lo": f_lo, "f_hi": f_hi, "mean": mean, "bad": bad, "mean_fine": mean_fine, "bad_fine": bad_fine,
            "computed": len(points), "largest": largest, "nonzero": nonzero, "not_finite": not_finite}


def scalar_replay_value(scalar, episode_id, point, x):
    """The value of the scalar replay library at one point, the only place this program calls it.

    The library's C interface, and how it reports a failure, are held in gradlib.bind_sr_value alone. A failure
    raises gradlib.ScalarReplayFailure there, and this function names the episode and the point in it. The program
    then stops with the exit code 4 and writes nothing.
    """
    try:
        return scalar.value(x)
    except gradlib.ScalarReplayFailure as failure:
        raise gradlib.ScalarReplayFailure(
            f"the scalar replay library reported a failure on episode {episode_id} at point {point}: {failure}"
        ) from None


def sumo_episode(task):
    """The rows of one episode for the SUMO formulation at width zero."""
    episode_id, count = task
    lib, scalar = _state["grad"], _state["scalar"]
    lib.configure(gradlib.MODEL_SUMO, 0.0)
    i = lib.index(episode_id)
    scalar.load(gradlib.episode_path(_state["folder"], episode_id), episode_id)
    point_rows, window_rows = [], [[] for _ in WINDOW_SHARES]
    for p, x in enumerate(draw_points(SUMO_SEED, episode_id, lib.lo, lib.hi, count)):
        value = lib.value(i, x)
        reference = lib.reference(i, x)
        replayed = scalar_replay_value(scalar, episode_id, p, x)
        _, g = lib.value_grad(i, x)
        # The gradient at the point itself is recorded in full, and the analysis makes the point a failure if it
        # is not finite. The largest size is taken over the finite values only.
        largest = [abs(g[t]) if np.isfinite(g[t]) else 0.0 for t in (CC3, CC4)]
        nonzero = [int(bool(np.isfinite(g[t]) and g[t] != 0.0)) for t in (CC3, CC4)]
        computed, window_gradients_not_finite = 1, 0
        # A point whose value is not finite is a failure and gets no windows.
        if np.isfinite(value):
            for q, name in enumerate(gradlib.SUMO_NAMES):
                for w, share in enumerate(WINDOW_SHARES):
                    lo_q, hi_q = window_of(lib.lo[q], lib.hi[q], x[q], share)
                    r = scan_window(lib, i, x, q, lo_q, hi_q, (CC3, CC4), fine=name in FINE_PARAMETERS)
                    largest = [max(a, b) for a, b in zip(largest, r["largest"])]
                    nonzero = [a + b for a, b in zip(nonzero, r["nonzero"])]
                    computed += r["computed"]
                    window_gradients_not_finite += r["not_finite"]
                    fine = [] if r["mean_fine"] is None else [text(r["mean_fine"]), str(r["bad_fine"])]
                    window_rows[w].append(",".join([str(episode_id), str(p), name, text(hi_q - lo_q), text(r["f_lo"]),
                                                    text(r["f_hi"]), text(r["mean"]), str(r["bad"])]
                                                   + (fine or ["", ""])))
        point_rows.append(",".join([str(episode_id), str(p), str(lib.n_frames(i))] + [text(v) for v in x]
                                   + [text(value), text(reference), text(replayed)] + [text(v) for v in g]
                                   + [text(largest[0]), text(largest[1]), str(window_gradients_not_finite),
                                      str(computed), str(nonzero[0]), str(nonzero[1])]))
    return point_rows, window_rows


def idm_episode(task):
    """The rows of one episode for the intelligent driver model."""
    episode_id, count = task
    lib = _state["grad"]
    lib.configure(gradlib.MODEL_IDM, 0.0)
    i = lib.index(episode_id)
    header, frames, step = read_episode(gradlib.episode_path(_state["folder"], episode_id), episode_id)
    points = draw_points(IDM_SEED, episode_id, lib.lo, lib.hi, count)
    point_rows, pending, vectors, library_values, single_values = [], [], [], [], []
    for p, x in enumerate(points):
        value = lib.value(i, x)
        _, g = lib.value_grad(i, x)
        point_rows.append(",".join([str(episode_id), str(p)] + [text(v) for v in x] + [text(value)]
                                   + [text(v) for v in g]))
        if not np.isfinite(value):
            continue
        for q, name in enumerate(gradlib.IDM_NAMES):
            lo_q, hi_q = window_of(lib.lo[q], lib.hi[q], x[q], IDM_WINDOW_SHARE)
            # The control of the paired row of the missed share: the means over 21 points beside those over 11, from
            # single-precision and double-precision dual numbers.
            r = scan_window(lib, i, x, q, lo_q, hi_q, (), fine=True)
            d = scan_window(lib, i, x, q, lo_q, hi_q, (), fine=True, gradient=lib.value_grad_double)
            for value_q in window_points(lo_q, hi_q, False):
                vector = x.copy()
                vector[q] = value_q
                vectors.append(vector)
                library_values.append(lib.value_double(i, vector))
                single_values.append(lib.value(i, vector))
            pending.append([str(episode_id), str(p), name, text(hi_q - lo_q), text(r["f_lo"]), text(r["f_hi"]),
                            text(r["mean"]), str(r["bad"]), text(d["mean"]), str(d["bad"]),
                            text(single_values[-GRADIENT_POINTS]), text(single_values[-1]), text(r["mean_fine"]),
                            text(d["mean_fine"])])
    return point_rows, finish_idm_windows(header, frames, step, pending, vectors, library_values, single_values)


def finish_idm_windows(header, frames, step, pending, vectors, library_values, single_values):
    """Adds this program's own replay to the rows of the windows of one episode.

    It also adds the larger of the two differences, at the two ends of a window, between the library's value in
    single precision and its value in double precision. The gradient is that of the single-precision model and
    the slope across the window that of the double-precision one, so the analysis leaves out a window in which
    the two differ by more than 1e-3 nats at either end.
    """
    if not pending:
        return []
    own, lowest = idm_replay(header, frames, np.array(vectors), step)
    library = np.array(library_values)
    with np.errstate(all="ignore"):
        relative = np.abs(own - library) / np.abs(library)
        scaled = np.abs(own - library) / np.maximum(np.abs(library), 1.0)
    # A pair of equal values agrees, also where both are zero. A pair that cannot be compared does not agree.
    relative = np.where(own == library, 0.0, np.where(np.isfinite(relative), relative, np.inf))
    scaled = np.where(own == library, 0.0, np.where(np.isfinite(scaled), scaled, np.inf))
    rounding = np.abs(np.array(single_values) - library)
    rounding = np.where(np.isfinite(rounding), rounding, np.inf)
    rows = []
    for w, cells in enumerate(pending):
        part = slice(w * GRADIENT_POINTS, (w + 1) * GRADIENT_POINTS)
        rows.append(",".join(cells + [text(lowest[part].min()), text(relative[part].max()),
                                      text(max(rounding[part][0], rounding[part][-1])), text(scaled[part].max())]))
    return rows


def progress_of(phase):
    """A printer of how many episodes of a phase are done, at every hundredth of it and at its end, with no time."""
    def report(done, total):
        if done == total or done % max(total // 100, 1) == 0:
            print(f"{phase}: {done} of {total} episodes done", flush=True)
    return report


def sumo_headers():
    points = (["episode", "point", "n_frames"] + list(gradlib.SUMO_NAMES) + ["value", "reference", "scalar_replay"]
              + [f"gradient_{n}" for n in gradlib.SUMO_NAMES]
              + ["largest_gradient_cc3", "largest_gradient_cc4", "window_gradients_not_finite", "gradients_computed",
                 "nonzero_gradients_cc3", "nonzero_gradients_cc4"])
    windows = ["episode", "point", "parameter", "width", "low_value", "high_value", "mean_gradient",
               "gradients_not_finite", "mean_gradient_21", "gradients_not_finite_21"]
    return points, windows


def idm_headers():
    points = (["episode", "point"] + list(gradlib.IDM_NAMES) + ["value"]
              + [f"gradient_{n}" for n in gradlib.IDM_NAMES])
    windows = ["episode", "point", "parameter", "width", "low_value", "high_value", "mean_gradient",
               "gradients_not_finite", "mean_gradient_double", "gradients_not_finite_double", "low_value_single",
               "high_value_single", "mean_gradient_21", "mean_gradient_double_21", "lowest_floor_argument",
               "largest_relative_difference_of_own_replay",
               "largest_difference_of_single_from_double_at_the_ends", "largest_scaled_difference_of_own_replay"]
    return points, windows


def write_table(path, header, groups):
    """Writes a header row and then the rows of every group, in order. The file must not exist."""
    with open(path, "x", encoding="ascii", newline="\n") as f:
        f.write(",".join(header) + "\n")
        for rows in groups:
            for row in rows:
                f.write(row + "\n")


def record_text(args, episode_ids, counts, strides):
    lines = [
        "The record of gradient_experiment.py, the second experiment.",
        f"Episode folder: {pathlib.Path(args.episodes_dir).resolve()}",
        f"List of identifiers: {pathlib.Path(args.episode_ids).resolve()}",
        f"Episodes: {len(episode_ids)}, identifiers {episode_ids[0]} to {episode_ids[-1]}",
        *(f"Scoring stride of {name} in frames: {value}" for name, value in strides.items()),
        episode_list.scoring_stride_line(gradlib.common_stride(strides)),
        f"Points on each episode: {args.points}",
        f"Windows, as shares of each parameter's range: {', '.join(f'{s:g}' for s in WINDOW_SHARES)}",
        f"Gradient points in each window: {GRADIENT_POINTS}, and {FINE_GRADIENT_POINTS} along "
        f"{' and '.join(FINE_PARAMETERS)} of the SUMO formulation and along every parameter of the intelligent driver "
        "model",
        f"Seed of the points of the SUMO formulation: {SUMO_SEED}",
        f"Seed of the points of the intelligent driver model: {IDM_SEED}",
        f"Processes: {args.processes}",
        f"Python {sys.version.split()[0]}, numpy {np.__version__}",
        f"Rows of points of the SUMO formulation: {counts[0]}",
        f"Rows of windows of the SUMO formulation, in each of its files: {counts[1]}",
        f"Rows of points of the intelligent driver model: {counts[2]}",
        f"Rows of windows of the intelligent driver model: {counts[3]}",
    ]
    return "\n".join(lines) + "\n"


def episodes_read_text(args, episode_ids):
    """The path of every episode file the program read by name, one on a line, for the run script to hash.

    The gradient library reads every episode file in the folder, because its gl_load lists the folder. The
    program computes on the files listed here only.
    """
    folder = pathlib.Path(args.episodes_dir).resolve()
    return "".join(f"{gradlib.episode_path(folder, e)}\n" for e in episode_ids)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="The second experiment: what the gradient carries.")
    parser.add_argument("--grad-library", required=True, help="the path of grad_lib.dll")
    parser.add_argument("--scalar-library", required=True, help="the path of scalar_replay_lib.dll")
    parser.add_argument("--scoring-stride", action="store_true",
                        help="print the scoring stride that both libraries report, and stop")
    parser.add_argument("--episodes-dir")
    parser.add_argument("--episode-ids", help="the file that lists the identifiers of the episodes")
    parser.add_argument("--out-dir")
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--points", type=int, default=POINTS_PER_EPISODE)
    args = parser.parse_args(argv)
    run_options = (args.episodes_dir, args.episode_ids, args.out_dir)
    if args.scoring_stride and any(o is not None for o in run_options):
        parser.error("--scoring-stride takes only the paths of the two libraries")
    if not args.scoring_stride and any(o is None for o in run_options):
        parser.error("--episodes-dir, --episode-ids and --out-dir are required")
    return args


def all_strides(args):
    """The scoring strides of the two libraries and of the program's own replay of the intelligent driver model, by
    name."""
    return {**gradlib.reported_strides(args.grad_library, args.scalar_library), "idm_replay": gradlib.STRIDE}


def print_stride(args):
    """Prints the line that reports the scoring stride that both libraries report. Returns the exit code."""
    try:
        stride = gradlib.common_stride(all_strides(args))
    except gradlib.LibraryError as error:
        print(f"{error}.", file=sys.stderr)
        return 2
    print(episode_list.scoring_stride_line(stride))
    return 0


def main(argv=None):
    args = parse_arguments(argv)
    if args.scoring_stride:
        return print_stride(args)
    out = pathlib.Path(args.out_dir).resolve()
    if out.exists():
        print(f"{out} already exists, and the experiment runs once. Nothing was run.", file=sys.stderr)
        return 2
    if args.points < 1 or args.processes < 1:
        print("The numbers of points and of processes must be positive.", file=sys.stderr)
        return 2
    try:
        ids = episode_list.read_episode_ids(args.episode_ids)
    except episode_list.ListError as error:
        print(f"{error}. Nothing was run.", file=sys.stderr)
        return 2
    tasks = [(e, args.points) for e in ids]
    # Each process loads the libraries from these paths, passed to it through the pool's initializer.
    initargs = (args.episodes_dir, args.grad_library, args.scalar_library)
    try:
        # The parent checks the libraries, their strides and the folder itself, so that a bad folder is reported here
        # once and no process is started on it.
        strides = all_strides(args)
        gradlib.common_stride(strides)
        gradlib.check_episodes(args.grad_library, args.episodes_dir, ids)
        for episode_id in ids:
            read_episode(gradlib.episode_path(args.episodes_dir, episode_id), episode_id)
        sumo = gradlib.run_in_processes(sumo_episode, tasks, args.processes, initialize, initargs,
                                        progress=progress_of("the SUMO formulation"))
        idm = gradlib.run_in_processes(idm_episode, tasks, args.processes, initialize, initargs,
                                       progress=progress_of("the intelligent driver model"))
    except gradlib.ScalarReplayFailure as error:
        print(f"{error}. The run stopped there. Nothing was written.", file=sys.stderr)
        return 4
    except (gradlib.LibraryError, ValueError, OSError) as error:
        print(f"{error}. Nothing was written.", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    sumo_points, sumo_windows = sumo_headers()
    idm_points, idm_windows = idm_headers()
    write_table(out / SUMO_POINTS_FILE, sumo_points, [r[0] for r in sumo])
    for w, name in enumerate(SUMO_WINDOWS_FILES):
        write_table(out / name, sumo_windows, [r[1][w] for r in sumo])
    write_table(out / IDM_POINTS_FILE, idm_points, [r[0] for r in idm])
    write_table(out / IDM_WINDOWS_FILE, idm_windows, [r[1] for r in idm])
    counts = [sum(len(r[0]) for r in sumo), sum(len(r[1][0]) for r in sumo),
              sum(len(r[0]) for r in idm), sum(len(r[1]) for r in idm)]
    (out / RECORD_FILE).write_text(record_text(args, ids, counts, strides), encoding="ascii", newline="\n")
    (out / EPISODES_READ_FILE).write_text(episodes_read_text(args, ids), encoding="ascii", newline="\n")
    (out / episode_list.IDS_READ_FILE).write_text(episode_list.episode_ids_text(ids), encoding="ascii", newline="\n")
    print(f"Wrote the files of the second experiment into {out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
