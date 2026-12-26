"""Loads band_lib.dll, the library of the four rules that share one band of spacings.

The library is built from src/band_rules/. The rules and their parameters are described at the head of
include/car_following/models/spacing_band.hpp. The library keeps its episodes in variables that are global to the
process, so work in parallel uses processes, and each process loads its own copy and calls it from one thread.
"""
import ctypes
import pathlib

import numpy as np

import gradlib

# The rules in the order of their codes.
RULES = ("newell", "newell_jump", "gradual_push", "sudden_push")
SHARED = ("s0", "T1", "w")
DIMENSION = 4
W = SHARED.index("w")


def names(rule):
    """The names of a rule's four parameters."""
    return SHARED + (("tau",) if rule in ("newell", "newell_jump") else ("b",))


class BandLibrary:
    """One loaded copy of the library with the listed episodes of one folder."""

    def __init__(self, library_path, episodes_folder=None, episode_ids=()):
        double, integer = ctypes.c_double, ctypes.c_int
        doubles, integers = ctypes.POINTER(double), ctypes.POINTER(integer)
        try:
            lib = ctypes.CDLL(str(pathlib.Path(library_path).resolve()))
        except OSError as error:
            raise gradlib.LibraryError(f"{library_path} cannot be loaded: {error}") from None
        signatures = {
            "bl_load": (integer, [ctypes.c_char_p, integers, integer]),
            "bl_n_frames": (integer, [integer]),
            "bl_start_speed": (double, [integer]),
            "bl_speed_cap": (double, []),
            "bl_bounds": (double, [integer, doubles, doubles]),
            "bl_acceleration": (double, [integer, double, double, doubles]),
            "bl_simulate": (double, [integer, integer, doubles, doubles, integers, integers]),
            "bl_value": (double, [integer, integer, doubles, doubles]),
            "bl_value_grad": (double, [integer, integer, doubles, doubles, doubles]),
            "bl_loop_area": (double, [integer, doubles, double, double, double, double]),
            "bl_last_error": (integer, []),
        }
        for name, (result, arguments) in signatures.items():
            function = getattr(lib, name)
            function.restype, function.argtypes = result, arguments
        self._lib = lib
        self._doubles = doubles
        self.speed_cap = lib.bl_speed_cap()
        self.ids = tuple(episode_ids)
        if self.ids:
            listed = (integer * len(self.ids))(*self.ids)
            lib.bl_load(str(pathlib.Path(episodes_folder).resolve()).encode("utf-8"), listed, len(self.ids))
            self._check("bl_load")

    def _check(self, name):
        code = self._lib.bl_last_error()
        if code != 0:
            raise gradlib.LibraryError(f"{name} failed with code {code}")

    def _pointer(self, values):
        return values.ctypes.data_as(self._doubles)

    @staticmethod
    def _vector(values):
        out = np.ascontiguousarray(values, dtype=float)
        if out.shape != (DIMENSION,):
            raise ValueError("a parameter vector holds four numbers")
        return out

    def n_frames(self, i):
        n = self._lib.bl_n_frames(i)
        self._check("bl_n_frames")
        return n

    def start_speed(self, i):
        v = self._lib.bl_start_speed(i)
        self._check("bl_start_speed")
        return v

    def bounds(self, rule):
        lo, hi = np.empty(DIMENSION), np.empty(DIMENSION)
        self._lib.bl_bounds(RULES.index(rule), self._pointer(lo), self._pointer(hi))
        self._check("bl_bounds")
        return lo, hi

    def acceleration(self, rule, gap, speed, p):
        a = self._lib.bl_acceleration(RULES.index(rule), gap, speed, self._pointer(self._vector(p)))
        self._check("bl_acceleration")
        return a

    def simulate(self, rule, i, p):
        """The speeds at every frame, the smallest gap, and the frames beyond the far and below the near edge."""
        speeds = np.empty(self.n_frames(i))
        beyond, below = ctypes.c_int(), ctypes.c_int()
        gap = self._lib.bl_simulate(RULES.index(rule), i, self._pointer(self._vector(p)), self._pointer(speeds),
                                    ctypes.byref(beyond), ctypes.byref(below))
        self._check("bl_simulate")
        return speeds, gap, beyond.value, below.value

    def _observed(self, i, observed):
        out = np.ascontiguousarray(observed, dtype=float)
        if out.shape != (self.n_frames(i),):
            raise ValueError("the speeds do not have the length of the episode")
        return out

    def objective(self, rule, i, observed):
        """The objective and the objective with its gradient, as two functions of the parameters."""
        code = RULES.index(rule)
        speeds = self._observed(i, observed)

        def value(p):
            f = self._lib.bl_value(code, i, self._pointer(speeds), self._pointer(self._vector(p)))
            self._check("bl_value")
            return f

        def value_grad(p):
            g = np.empty(DIMENSION)
            f = self._lib.bl_value_grad(code, i, self._pointer(speeds), self._pointer(self._vector(p)),
                                        self._pointer(g))
            self._check("bl_value_grad")
            return f, g

        return value, value_grad

    def loop_area(self, rule, p, slowest, fastest, period, step):
        area = self._lib.bl_loop_area(RULES.index(rule), self._pointer(self._vector(p)), slowest, fastest, period,
                                      step)
        self._check("bl_loop_area")
        return area


def expected_loop_area(p, slowest, fastest):
    """The area in the limit of a slow leader and a small step, w (fastest^2 - slowest^2) / 2."""
    return p[W] * (fastest * fastest - slowest * slowest) / 2.0
