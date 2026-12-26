"""Loads the gradient library and the scalar replay library for the gradient and recovery experiments.

The gradient library, grad_lib.dll, is built from src/grad_lib.cpp, and the scalar replay library,
scalar_replay_lib.dll, from src/scalar_replay_lib/. The caller passes the path of each library, which the programs
take on the command line.

The objective is always the noise-free likelihood on the speed, scored at every frame, which the library calls
objective 1 with a stride of 1. The stride counts frames at 10 frames per second, so the library refuses a folder
that holds an episode at any other rate, and this module then raises a LibraryError that says so. The library then
takes the model's parameters followed by z1 and
z2, the two parameters of the error sequence. This module holds z1 and z2 at zero. Its callers pass and receive the
model's parameters only.

Each library reports the scoring stride it uses, gl_stride after gl_set and sr_stride, so that a program can check
that the two agree and record the value.

The library keeps its episodes and its settings in variables that are global to the process. So work in parallel
uses processes, never threads, and each process loads its own copy and calls it from one thread. The function
run_in_processes below does that. A process that cannot start, or that stops while it works, ends the whole run
with an error. The function check_episodes lets the parent process find a bad folder before any process starts.

Programs here are run with Python's option -I, which keeps the script's folder off the search path. A program
that imports this module therefore adds this folder to the end of the search path first, so that a file here
cannot take the place of a module of the standard library.
"""
import concurrent.futures
import concurrent.futures.process
import ctypes
import math
import multiprocessing
import pathlib

import numpy as np

# The codes of the model and the objective that gl_set takes.
MODEL_IDM = 0
MODEL_SUMO = 2
OBJECTIVE_LIKELIHOOD = 1
# The frame rate of the episodes the library takes, in frames per second. STRIDE counts frames at this rate.
FRAME_RATE = 10
STRIDE = 1
# The status the library returns, negated, from gl_load when an episode is sampled at a rate other than FRAME_RATE.
STATUS_WRONG_FRAME_RATE = 8
# The number of parameters of the error sequence, z1 and z2, which follow the model's parameters.
ERROR_PARAMETERS = 2

SUMO_NAMES = ("cc0", "cc1", "cc2", "cc3", "cc4", "cc5", "cc6", "cc7", "cc8")
IDM_NAMES = ("v0", "s0", "T", "a", "b")

# A parameter at an edge of the box is moved inward by this share of its range before the inverse of to_box is
# taken.
EDGE_MARGIN = 1e-6

_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)


class LibraryError(Exception):
    """The library could not be loaded, or it holds no episode with the identifier asked for."""


class ScalarReplayFailure(Exception):
    """The scalar replay library reported that sr_value failed at a point."""


def to_box(lo, hi, u):
    """Maps unbounded coordinates u into the box by the logistic function."""
    with np.errstate(over="ignore"):
        return lo + (hi - lo) / (1.0 + np.exp(-u))


def from_box(lo, hi, x):
    """The inverse of to_box. A value within EDGE_MARGIN of an edge is first moved inward to that margin."""
    span = hi - lo
    inside = np.clip(x, lo + EDGE_MARGIN * span, hi - EDGE_MARGIN * span)
    return np.log((inside - lo) / (hi - inside))


class GradientLibrary:
    """One loaded copy of grad_lib.dll with the episodes of one folder, used from one thread of one process."""

    def __init__(self, library_path, episodes_folder):
        library_path = pathlib.Path(library_path)
        episodes_folder = pathlib.Path(episodes_folder)
        if not library_path.is_file():
            raise LibraryError(f"{library_path} was not found")
        # gl_load lists the folder with an iterator that throws on a missing folder, and an exception
        # must not cross into Python, so the folder is checked here first.
        if not episodes_folder.is_dir():
            raise LibraryError(f"the episode folder {episodes_folder} was not found")
        self.lib = ctypes.CDLL(str(library_path))
        self.lib.gl_load.argtypes = [ctypes.c_char_p]
        self.lib.gl_load.restype = ctypes.c_int
        self.lib.gl_episode_id.argtypes = [ctypes.c_int]
        self.lib.gl_episode_id.restype = ctypes.c_int
        self.lib.gl_n_frames.argtypes = [ctypes.c_int]
        self.lib.gl_n_frames.restype = ctypes.c_int
        self.lib.gl_set.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int]
        self.lib.gl_set.restype = None
        self.lib.gl_dim.restype = ctypes.c_int
        self.lib.gl_stride.argtypes = []
        self.lib.gl_stride.restype = ctypes.c_int
        self.lib.gl_bounds.argtypes = [_DOUBLE_POINTER, _DOUBLE_POINTER]
        self.lib.gl_bounds.restype = None
        for name in ("gl_value_grad", "gl_value_grad_double"):
            getattr(self.lib, name).argtypes = [ctypes.c_int, _DOUBLE_POINTER, _DOUBLE_POINTER]
            getattr(self.lib, name).restype = ctypes.c_double
        for name in ("gl_value", "gl_value_double", "gl_reference"):
            getattr(self.lib, name).argtypes = [ctypes.c_int, _DOUBLE_POINTER]
            getattr(self.lib, name).restype = ctypes.c_double
        count = self.lib.gl_load(str(episodes_folder).encode())
        if count == -STATUS_WRONG_FRAME_RATE:
            raise LibraryError(f"{episodes_folder} holds an episode sampled at a rate other than {FRAME_RATE} frames "
                               f"per second, and the gradient library takes only episodes at {FRAME_RATE}")
        if count <= 0:
            raise LibraryError(f"the library read no episode from {episodes_folder}")
        # The library sorts its episodes by identifier. The index of each is looked up by gl_episode_id.
        self.index_of = {self.lib.gl_episode_id(i): i for i in range(count)}
        if len(self.index_of) != count:
            raise LibraryError(f"two episodes in {episodes_folder} carry the same identifier")
        self.model = None

    def configure(self, model, width=0.0):
        """Sets the model and the width of its smoothed switches. A width of zero gives the hard model."""
        self.lib.gl_set(model, width, OBJECTIVE_LIKELIHOOD, STRIDE)
        self.model = model
        self.width = width
        d = self.lib.gl_dim()
        lo = (ctypes.c_double * d)()
        hi = (ctypes.c_double * d)()
        self.lib.gl_bounds(lo, hi)
        self.n = d - ERROR_PARAMETERS
        self.lo = np.array(lo[:self.n])
        self.hi = np.array(hi[:self.n])
        # The buffers the library reads and writes. Their trailing entries, z1 and z2, stay zero.
        self._x = np.zeros(d)
        self._g = np.zeros(d)
        self._x_pointer = self._x.ctypes.data_as(_DOUBLE_POINTER)
        self._g_pointer = self._g.ctypes.data_as(_DOUBLE_POINTER)

    def stride(self):
        """The scoring stride of the configured objective, in frames, as the library reports it."""
        return self.lib.gl_stride()

    def ids(self):
        """The identifiers of the episodes the library read, in increasing order."""
        return tuple(sorted(self.index_of))

    def index(self, episode_id):
        try:
            return self.index_of[episode_id]
        except KeyError:
            raise LibraryError(f"the library holds no episode with the identifier {episode_id}") from None

    def n_frames(self, i):
        return self.lib.gl_n_frames(i)

    def _set(self, x):
        self._x[:self.n] = x

    def value(self, i, x):
        """The objective in single precision, as the dual numbers compute it."""
        self._set(x)
        return self.lib.gl_value(i, self._x_pointer)

    def value_double(self, i, x):
        """The same objective in double precision."""
        self._set(x)
        return self.lib.gl_value_double(i, self._x_pointer)

    def reference(self, i, x):
        """The production value of the objective, which the library computes by the vector replay."""
        self._set(x)
        return self.lib.gl_reference(i, self._x_pointer)

    def value_grad(self, i, x):
        """The objective and its gradient with respect to the model's parameters."""
        self._set(x)
        f = self.lib.gl_value_grad(i, self._x_pointer, self._g_pointer)
        return f, self._g[:self.n].copy()

    def value_grad_double(self, i, x):
        """The objective and its gradient from double-precision dual numbers."""
        self._set(x)
        f = self.lib.gl_value_grad_double(i, self._x_pointer, self._g_pointer)
        return f, self._g[:self.n].copy()


class ScalarReplay:
    """One loaded copy of scalar_replay_lib.dll, which holds one episode at a time."""

    def __init__(self, library_path):
        library_path = pathlib.Path(library_path)
        if not library_path.is_file():
            raise LibraryError(f"{library_path} was not found")
        self.lib = ctypes.CDLL(str(library_path))
        self.lib.sr_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.sr_load.restype = ctypes.c_int
        self.lib.sr_stride.argtypes = []
        self.lib.sr_stride.restype = ctypes.c_int
        self._x = np.zeros(len(SUMO_NAMES) + ERROR_PARAMETERS)
        self._x_pointer = self._x.ctypes.data_as(_DOUBLE_POINTER)
        self._sr_value = bind_sr_value(self.lib)

    def load(self, path, episode_id):
        if self.lib.sr_load(str(path).encode(), episode_id) <= 0:
            raise LibraryError(f"the scalar replay library could not read episode {episode_id} from {path}")

    def stride(self):
        """The scoring stride of the objective, in frames, as the library reports it."""
        return self.lib.sr_stride()

    def value(self, x):
        """The objective at the point x. Raises ScalarReplayFailure if the library reports a failure."""
        self._x[:len(SUMO_NAMES)] = x
        return self._sr_value(self._x_pointer)


# THE C INTERFACE OF sr_value IS HELD HERE AND NOWHERE ELSE.
# This function declares sr_value's arguments and result, calls it, and reads its failure status. If the library's
# interface for that status changes, this function alone changes. Its contract with the callers stays the same: the
# function it returns takes the pointer to the eleven values and returns the objective as a float, or raises
# ScalarReplayFailure if the library reports a failure.
def bind_sr_value(lib):
    lib.sr_value.argtypes = [_DOUBLE_POINTER]
    lib.sr_value.restype = ctypes.c_double
    lib.sr_last_error.argtypes = []
    lib.sr_last_error.restype = ctypes.c_int

    def call(x_pointer):
        value = lib.sr_value(x_pointer)
        # sr_last_error holds the status of the last call: 0 when it succeeded, so that a value that is not a
        # number with status 0 is the objective's own value; otherwise 1 for an exception, 2 for no episode
        # loaded, 6 for a null pointer.
        status = lib.sr_last_error()
        if status != 0:
            raise ScalarReplayFailure(f"the scalar replay library reported failure status {status}")
        return value

    return call


def episode_path(folder, episode_id):
    """The path of a recorded episode, named episode_NNNN.bin by its identifier."""
    return pathlib.Path(folder) / f"episode_{episode_id:04d}.bin"


def is_finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def check_episodes(library_path, episodes_folder, episode_ids, others_allowed=False):
    """Loads the gradient library in this process and checks that the episodes it read from the folder carry exactly
    the identifiers given, no more and no fewer. With others_allowed the folder may hold episodes that are not given.
    Returns the stride that the library reports for the objective of the experiments.

    The library reads every file named *.bin in the folder. The parent process calls this before it starts any other
    process. A missing library, a missing folder, a missing episode or an episode that is not listed is then reported
    once, by a LibraryError, and no process is started.
    """
    lib = GradientLibrary(library_path, episodes_folder)
    wanted = tuple(sorted(episode_ids))
    missing = sorted(set(wanted) - set(lib.ids()))
    extra = sorted(set(lib.ids()) - set(wanted))
    if len(set(wanted)) != len(wanted) or missing or (extra and not others_allowed):
        raise LibraryError(f"the library read {len(lib.ids())} episodes from {episodes_folder}, where the list holds "
                           f"{len(wanted)}; {len(missing)} listed identifiers are missing (first {missing[:5]}) and "
                           f"{len(extra)} identifiers are not listed (first {extra[:5]})")
    lib.configure(MODEL_SUMO)
    return lib.stride()


def reported_strides(grad_library, scalar_library=None):
    """The scoring strides that the libraries report, by the name of each library file: the gradient library's after
    gl_set has configured the objective of the experiments, and the scalar replay library's if its path is given."""
    grad_path = pathlib.Path(grad_library)
    if not grad_path.is_file():
        raise LibraryError(f"{grad_path} was not found")
    grad = ctypes.CDLL(str(grad_path))
    grad.gl_set.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int]
    grad.gl_set.restype = None
    grad.gl_stride.argtypes = []
    grad.gl_stride.restype = ctypes.c_int
    grad.gl_set(MODEL_SUMO, 0.0, OBJECTIVE_LIKELIHOOD, STRIDE)
    strides = {grad_path.name: grad.gl_stride()}
    if scalar_library is not None:
        strides[pathlib.Path(scalar_library).name] = ScalarReplay(scalar_library).stride()
    return strides


def common_stride(strides):
    """The one stride that every library reports. Raises LibraryError if they differ or one is not positive."""
    values = set(strides.values())
    if len(values) != 1 or min(values) < 1:
        raise LibraryError("the libraries report different or invalid scoring strides: "
                           + ", ".join(f"{name} {value}" for name, value in strides.items()))
    return values.pop()


def run_in_processes(worker, tasks, processes, initializer, initargs, progress=None):
    """Runs worker on every task and returns the results in the order of the tasks.

    Each process calls initializer once, which loads the process's own copy of the library. The results are
    returned in the order of the tasks, not in the order in which they finished, so that nothing written from
    them shows how long a task took. With one process the work runs in this process.

    The pool is that of concurrent.futures. If a process fails in its initializer, or stops while it works, that
    pool raises an error, where the pool of multiprocessing would start the process again without end. The error
    is passed on as a LibraryError. An exception that worker raises is passed on as it is, and the tasks that have
    not started are then cancelled, so that the run stops without starting any more of them. The tasks already
    running finish first, and their results are discarded.

    If progress is given, it is called with the number of results gathered and the number of tasks after each result,
    in the order of the tasks, so that a long run can print how far it has come. It is given no time.
    """
    tasks = list(tasks)
    report = progress if progress is not None else (lambda done, total: None)
    if processes <= 1:
        initializer(*initargs)
        results = []
        for task in tasks:
            results.append(worker(task))
            report(len(results), len(tasks))
        return results
    context = multiprocessing.get_context("spawn")
    try:
        with concurrent.futures.ProcessPoolExecutor(processes, mp_context=context, initializer=initializer,
                                                    initargs=initargs) as pool:
            try:
                results = []
                for result in pool.map(worker, tasks, chunksize=1):
                    results.append(result)
                    report(len(results), len(tasks))
                return results
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
    except concurrent.futures.process.BrokenProcessPool:
        raise LibraryError("a worker process could not start or stopped while it worked") from None
