"""Writes car-following episodes from the experiment of Jiang and others with a platoon of 25 cars.

Run it from any folder with
    python -I jiang_reader.py --data-dir FOLDER --nominal-length METRES --check-only --report FILE
    python -I jiang_reader.py --data-dir FOLDER --nominal-length METRES --out-root FOLDER

The experiment. Twenty-five cars drove in single file along a road, each with a satellite receiver that logged its
position ten times a second. The first car held a set speed. At the end of the road each car made a U-turn and stopped,
and the next run went the other way. The papers are Jiang and others, PLOS ONE 9(4), e94351 (2014), and Transportation
Research Part B 80, 338 to 354 (2015), whose Table 1 gives the two orders of the cars and the set speeds. FOLDER after
--data-dir holds the three spreadsheets FILES, which must have the checksums given there. Each sheet is one run. For
each car it holds the position X and Y in metres, a distance S and the recorded speed V in km/h. The data may not be
redistributed, and this file holds none of them. The episodes that it writes are derived from them and fall under the
same restriction.

A pair is a car and the car directly ahead of it. A pair is not formed across a car without a record. All steps below
are made for each run apart, in double precision.

1. Faults. A car cannot accelerate at more than about 9.81 m/s^2 in any direction, so the second difference of its
   position over two frames cannot exceed 0.0981 m. A fix where it does is a position fault. So is one where the speed
   from the three positions around it departs by more than 1 m/s from the recorded speed, since a receiver that finds
   its place again after a fault can move the position smoothly. This second rule leaves out the cars whose recorded
   speed is late or missing. A car without any recorded speed in a run cannot be checked in this way, so it counts as
   a car without a record in that run if its position has a fault of the first kind.
2. Turning. The axis of a run is the straight line along which the positions of the first car spread the most, pointing
   the way that car went. A car is driving back or turning where the straight line from its position to the one 2 m
   later, or from the one 2 m earlier, makes more than 30 degrees with the axis. A car is on the road after the last
   such frame in the near half of the run's length and before the first such frame in the far half. Only positions at
   which the recorded speed is above 0.2 m/s are used, because the position of a car at rest can wander. Where the
   recorded speed is missing, the net distance over the 5 s around the frame gives the speed for this purpose.
   The report gives the largest angle of the road itself, which must stay below 30 degrees.
3. The road. Its centreline is a smooth curve through the median distance of the cars from the axis, taken every 50 m
   over all cars on the road. Every fix is projected onto the nearest point of the curve, and its place is the length of
   the curve up to that point. No centreline is stored.
4. The end of the road. The kept road ends 100 m before the place where the first car begins its turn.
5. Speed. The speed at a frame is the slope of the straight line fitted to the places at the 3 frames around it, which
   is the central difference. The recorded speed is not used, since one receiver reports it seconds late. Nothing is
   smoothed. --window takes 5 or 11 frames instead.
6. Episodes. An episode is an unbroken stretch in which both cars have a fix without a fault and are on the kept road.
   It starts no earlier than 10 s before the leader first moves. The first car of the run departs after the last frame
   at which its speed is 0.2 m/s or less before it first reaches half of its median speed. A leader first moves at the
   first frame from then on from which its speed stays above 0.2 m/s for 5 s. Cars that roll into their places before
   the first car departs thus do not count as moving. A car that rolls and stops again after that does. A stretch
   shorter than 10 s is not written.
7. The cruise part. Its two marks are the first frame at which the first car's speed rises through its own median and
   the last at which it falls through it. The median is taken over the frames in which that car moves on the kept road.
   The runs in which the first car drove at three speeds have no marks.

The length of a car is not recorded. The spacing in the files, s_obs, is the distance between the two receivers less one
length, the same for every car, which --nominal-length gives. A receiver's position is accurate to about 1 m, so a
length that suits most pairs can exceed the recorded distance of a pair that stood close. The report therefore counts,
for several lengths, the episodes whose first gap would be zero or less and those with such a gap at any frame. A pair
stands when both speeds stay below 0.2 m/s for 5 s, and its standing spacing is the median over that spell. With
--check-only the program makes every step and every check, writes the report into FILE and writes no episode.

The wander of a receiver is how far the positions of a car spread while its recorded speed stays below 0.2 m/s for 10 s
or more, the last 5 s left out. The table gives the largest wander of the two cars of an episode, over the rests that
begin before the end of the kept road. The papers state an accuracy of 1 m, so a receiver that wanders farther was
outside it. Such an episode is written and marked, and whoever uses it decides.

The output. The folder after --out-root, which must not exist, gets eight folders. Four hold the whole episodes and
four their cruise parts, each at the nominal length, at 0.5 m less, at 0.5 m more, and with a length for each pair, its
own smallest standing spacing less 0.5 m, or the nominal length if it never stands. The last is a bound and not an
estimate. Each folder holds one file for each episode, in version 1 of the format, whose frames are 0.1 s apart, the
table episodes.csv, and SHA256SUMS.txt. The lane is the number of the run, from 1 to 12 in the first set and from 13 to
36 in the second. The program also writes jiang-reader-report.txt and PROVENANCE.md there.

The report counts what each rule removed, and gives four tests of the spacing's error, none of which removes anything.

The exit status is 0 when everything was written, 1 when a check failed and nothing was written, 2 for a wrong argument,
a wrong input or an output that exists, and 3 when the writing failed part of the way. The folder after --out-root must
then be removed before the program runs again, as after a run that was stopped by hand.
"""
import argparse
import concurrent.futures
import csv
import dataclasses
import datetime
import hashlib
import io
import math
import pathlib
import struct
import sys

import numpy as np
import scipy
from scipy.interpolate import CubicSpline

RATE = 10
FRAME_TIME = 0.1
CARS = 25
FILES = {
    "25_car_P1.xls": (1, "e900717f837f9fbc74f27b8376c2c2042410da3afe9db44fcdfaa450469bc95c"),
    "25_car_P2.xls": (2, "960ba4abfe95e53931e6f04ea4ee0eabdae7257a63df2b25afa2c627344a6aae"),
    "25_car_P3.xls": (2, "14486fae35d2afcb803ee1d1b8714cb2a75a5202a2c94e44729f2a34c755fe7d"),
}
SHEETS = 12
# The order of the cars in each set, the first car first, and the set speeds of the runs in km/h, both from Table 1 of
# the paper of 2015. The first run of the first set was a test. The table has no speed for the last sheet of the second.
ORDER = {1: (22, *range(1, 22), 23, 24, 25),
         2: (22, 11, 12, 13, *range(15, 22), 23, 25, *range(1, 11), 14, 24)}
TEST, SLOW, UNLISTED = "test", "15-7-20", "unlisted"
SET_SPEEDS = {1: (TEST, 20, 45, 30, 55, 40, 55, 35, 60, 25, 45, 30),
              2: (50, SLOW, 55, 40, 60, 35, 45, 30, 50, 25, 55, 40, 50, SLOW, 55, 40, 60, 35, 45, 30, 50, 25, 55,
                  UNLISTED)}
# The car whose recorded speed lags its position by about 4 s in every run.
LAGGING = 17

GRAVITY = 9.81
FAULT = GRAVITY * FRAME_TIME ** 2
# The largest departure in m/s of the speed from position from the recorded speed. In the data 99.9 percent of the
# frames lie below 0.3 m/s.
SPEED_FAULT = 1.0
CHORD = 2.0
VERTEX = 0.5
TURN_ANGLE = 30.0
KNOT = 50.0
MARGIN = 100.0
STANDING_SPEED = 0.2
STANDING_FRAMES = 50
LEAD_IN_FRAMES = 100
# The accuracy of a position that the papers state, in metres.
STATED_ACCURACY = 1.0
# The width of one lane. The report lists the cars farther than this from the centreline.
WIDE = 3.5
SHORTEST = 100
WINDOWS = (3, 5, 11)
LENGTH_STEP = 0.5
COUNTED_LENGTHS = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5)

HEADER = struct.Struct("<6i2f")
FRAME = np.dtype([("frame_id", "<i4"), ("x_leader", "<f4"), ("v_leader", "<f4"), ("x_follower", "<f4"),
                  ("v_follower", "<f4"), ("s_obs", "<f4"), ("dv_obs", "<f4")])
PARTS = ("whole", "cruise")
LENGTHS = ("nominal", "minus-half-metre", "plus-half-metre", "pair-longest")
SUMS_FILE = "SHA256SUMS.txt"
TABLE_FILE = "episodes.csv"
REPORT_FILE = "jiang-reader-report.txt"
PROVENANCE_FILE = "PROVENANCE.md"

# What became of a frame of a pair. The first that applies counts.
KEPT, NO_RECORD, NO_FIX, FAULTY, OFF_ROAD, WAITING, SPEED_END, SHORT = range(8)
FATES = ("kept in an episode", "a car without a record in the run", "a missing fix", "a position fault",
         "turning, driving back or past the kept road", "standing, more than 10 s before the leader first moves",
         "no speed at the end of a stretch", "in a stretch shorter than 10 s")
RESAMPLES = 2000
RESAMPLING_SEED = 2026122502


class Refusal(Exception):
    """An argument or an input is wrong, or an output exists."""


class CheckFailed(Exception):
    """A check of what was computed fails."""


# ---------------------------------------------------------------------------------------------------------------------
# The spreadsheets
# ---------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Run:
    """One run: the arrays have one row for each frame and one column for each car, the first car first."""
    set: int
    number: int
    cars: tuple
    frame: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    S: np.ndarray
    V: np.ndarray
    file: str = ""
    sheet: str = ""

    @property
    def set_speed(self):
        return SET_SPEEDS[self.set][self.number - 1]

    @property
    def lane(self):
        return self.number + (len(SET_SPEEDS[1]) if self.set == 2 else 0)

    @property
    def name(self):
        return f"set {self.set} run {self.number}"


def run_of_rows(rows, set_number, number, file="", sheet=""):
    """The run that the rows of a sheet hold, the first of which is the header. A blank cell is a missing value."""
    where = f"sheet {sheet} of {file}"
    cars = ORDER[set_number]
    header = [str(h).strip() for h in rows[0]]
    if len(header) != 2 + 4 * CARS or header[2:] != [f"{c}#{q}" for c in cars for q in "XYSV"]:
        raise Refusal(f"the header of {where} is not that of the cars of set {set_number} in their order")
    try:
        values = np.array([[np.nan if v == "" else float(v) for v in row[1:]] for row in rows[1:]])
    except ValueError as error:
        raise Refusal(f"{where} holds a cell that is not a number: {error}") from None
    if values.ndim != 2 or len(values) < 3 or not np.array_equal(np.diff(values[:, 0]), np.ones(len(values) - 1)):
        raise Refusal(f"the frame counter of {where} does not step by one")
    X, Y, S, V = (values[:, 1 + j::4].copy() for j in range(4))
    if not np.array_equal(np.isnan(X), np.isnan(Y)):
        raise Refusal(f"{where} holds a fix with one coordinate")
    return Run(set_number, number, cars, values[:, 0].astype(np.int64), X, Y, S, V, file, sheet)


def read_file(path, first_number):
    """The runs of one spreadsheet."""
    import xlrd
    path = pathlib.Path(path)
    set_number, expected = FILES[path.name]
    if not path.is_file():
        raise Refusal(f"{path} was not found")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise Refusal(f"{path} does not have the checksum {expected}")
    book = xlrd.open_workbook(file_contents=data)
    if book.nsheets != SHEETS:
        raise Refusal(f"{path} holds {book.nsheets} sheets and not {SHEETS}")
    return [run_of_rows([sheet.row_values(r) for r in range(sheet.nrows)], set_number, first_number + i, path.name,
                        sheet.name) for i, sheet in enumerate(book.sheets())]


def read_runs(folder):
    """Every run, in the order of the sets and their runs."""
    paths, firsts, counts = [], [], {1: 0, 2: 0}
    for name, (set_number, _) in FILES.items():
        paths.append(pathlib.Path(folder) / name)
        firsts.append(1 + counts[set_number])
        counts[set_number] += SHEETS
    with concurrent.futures.ProcessPoolExecutor(len(paths)) as pool:
        runs = [run for part in pool.map(read_file, paths, firsts) for run in part]
    if [(r.set, r.number) for r in runs] != [(s, n + 1) for s in (1, 2) for n in range(len(SET_SPEEDS[s]))]:
        raise Refusal("the spreadsheets do not hold the runs of the two sets")
    return runs


# ---------------------------------------------------------------------------------------------------------------------
# From fixes to places along the road
# ---------------------------------------------------------------------------------------------------------------------

def stretches(mask):
    """The unbroken stretches of a mask, as pairs of the first index and the index after the last."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def second_difference(X, Y):
    """The size of the second difference of position at every frame, missing where one of the three fixes is."""
    size = np.full(X.shape, np.nan)
    size[1:-1] = np.hypot(np.diff(X, 2, axis=0), np.diff(Y, 2, axis=0))
    return size


def speed_fault(run):
    """The frames at which the speed from the positions one frame before and after departs from the recorded one."""
    speed = np.full(run.X.shape, np.nan)
    speed[1:-1] = np.hypot(run.X[2:] - run.X[:-2], run.Y[2:] - run.Y[:-2]) / (2 * FRAME_TIME)
    away = np.nan_to_num(np.abs(speed - run.V / 3.6)) > SPEED_FAULT
    away[:, [car == LAGGING for car in run.cars]] = False
    return away


def known_speed(run):
    """The recorded speed in m/s. Where it is missing, the net distance over the 5 s around the frame gives the speed.
    A slow wander of a position at rest gives such a speed below the standing speed."""
    half = STANDING_FRAMES // 2
    net = np.full(run.X.shape, np.nan)
    net[half:-half] = np.hypot(run.X[2 * half:] - run.X[:-2 * half], run.Y[2 * half:] - run.Y[:-2 * half])
    # The first and the last frames take the value of the nearest frame that has one.
    net[:half], net[-half:] = net[half], net[-half - 1]
    return np.where(np.isnan(run.V), net / (2 * half * FRAME_TIME), run.V / 3.6)


def wander(run, car, before):
    """The largest spread of the positions of a car, given by its column, over its rests that begin before a frame. The
    last 5 s of a rest are left out, since a recorded speed can be late by that much."""
    resting = ~np.isnan(run.X[:, car]) & (np.nan_to_num(known_speed(run)[:, car], nan=np.inf) < STANDING_SPEED)
    spreads = [math.hypot(np.ptp(run.X[u:w - STANDING_FRAMES, car]), np.ptp(run.Y[u:w - STANDING_FRAMES, car]))
               for u, w in stretches(resting) if w - u >= 2 * STANDING_FRAMES and u < before]
    return max(spreads, default=0.0)


def axis_of(x, y):
    """The origin and the direction of the line along which the positions of one car spread the most, pointing from its
    first position to its last."""
    known = ~np.isnan(x)
    if known.sum() < 2:
        raise CheckFailed("the first car of a run has no record")
    points = np.column_stack([x[known], y[known]])
    origin = points.mean(axis=0)
    direction = np.linalg.svd(points - origin, full_matrices=False)[2][0]
    return origin, direction if np.dot(points[-1] - points[0], direction) >= 0 else -direction


def travel_angles(a, q, usable, moving):
    """The larger of two angles in degrees with the axis at every frame with a usable fix: that of the straight line to
    the first later position 2 m away, and that of the line from the last earlier position 2 m away. Both stay within
    an unbroken stretch in which the car moves. A frame at rest, or in a stretch that does not cover 2 m, takes the
    angle of the last stretch before it that does or, failing that, of the first one after."""
    angles = np.full(len(a), np.nan)
    for u, w in stretches(usable & moving):
        vertices = [u]
        for k in range(u + 1, w):
            if math.hypot(a[k] - a[vertices[-1]], q[k] - q[vertices[-1]]) >= VERTEX:
                vertices.append(k)
        found = np.full(len(vertices), np.nan)
        for i, k in enumerate(vertices):
            for others, sign in ((vertices[i + 1:], 1.0), (vertices[:i][::-1], -1.0)):
                for m in others:
                    if math.hypot(a[m] - a[k], q[m] - q[k]) >= CHORD:
                        angle = abs(math.degrees(math.atan2(sign * (q[m] - q[k]), sign * (a[m] - a[k]))))
                        found[i] = np.fmax(found[i], angle)
                        break
        if np.isnan(found).any():
            # A vertex has neither line only where the whole stretch stays within about 2 m.
            continue
        for i, k in enumerate(vertices):
            angles[k:(vertices[i + 1] if i + 1 < len(vertices) else w)] = found[i]
    known = np.flatnonzero(~np.isnan(angles))
    if len(known):
        before = np.searchsorted(known, np.arange(len(a)), side="right") - 1
        angles = np.where(np.isnan(angles), angles[known[np.maximum(before, 0)]], angles)
    angles[~usable] = np.nan
    return angles


def on_road(a, angles, middle):
    """The frames in which a car is on the road: after its last turning frame in the near half, before its first in the
    far half."""
    turning = angles > TURN_ANGLE
    near, far = np.flatnonzero(turning & (a < middle)), np.flatnonzero(turning & (a >= middle))
    mask = np.zeros(len(a), dtype=bool)
    mask[(near[-1] + 1 if len(near) else 0):(far[0] if len(far) else len(a))] = True
    return mask & ~np.isnan(angles), (int(far[0]) if len(far) else None)


class Road:
    """The centreline of a run: a smooth curve q = c(a) in the coordinates along and across the axis."""

    def __init__(self, a, q, mask):
        low, high = np.min(a[mask]), np.max(a[mask])
        count = max(int(np.ceil((high - low) / KNOT)), 4)
        edges = np.linspace(low, high, count + 1)
        middles = (edges[:-1] + edges[1:]) / 2
        medians = np.full((count, a.shape[1]), np.nan)
        for car in range(a.shape[1]):
            place, across = a[mask[:, car], car], q[mask[:, car], car]
            bins = np.clip(np.searchsorted(edges, place, side="right") - 1, 0, count - 1)
            for b in np.unique(bins):
                medians[b, car] = np.median(across[bins == b])
        known = ~np.isnan(medians).all(axis=1)
        middle = np.array([np.nanmedian(row) for row in medians[known]])
        at, across = middles[known], middle
        if len(at) < 4:
            raise CheckFailed("the cars cover too little of the road to draw it")
        first = across[0] + (across[1] - across[0]) / (at[1] - at[0]) * (low - at[0])
        final = across[-1] + (across[-1] - across[-2]) / (at[-1] - at[-2]) * (high - at[-1])
        self.curve = CubicSpline(np.r_[low, at, high], np.r_[first, across, final], bc_type="natural")
        self.slope, self.bend = self.curve.derivative(1), self.curve.derivative(2)
        grid = np.linspace(low, high, int(np.ceil(high - low)) + 1)
        self.length = CubicSpline(grid, np.sqrt(1.0 + self.slope(grid) ** 2)).antiderivative()
        self.steepest = float(np.degrees(np.arctan(np.max(np.abs(self.slope(grid))))))

    def project(self, a, q):
        """The place along the centreline of the nearest point to each position, and the distance from it."""
        t = np.array(a, dtype=float)
        for _ in range(8):
            away, slope = self.curve(t) - q, self.slope(t)
            t = t - (t - a + away * slope) / (1.0 + slope ** 2 + away * self.bend(t))
        left = np.abs(t - a + (self.curve(t) - q) * self.slope(t))
        if np.any(left > 1e-6):
            raise CheckFailed("the projection onto the road did not settle")
        return self.length(t), np.hypot(t - a, self.curve(t) - q)


def slope_over(x, window):
    """The slope, per second, of the straight line fitted to the values at the window of frames around each frame."""
    half = window // 2
    steps = np.arange(-half, half + 1)
    out = np.full(len(x), np.nan)
    if len(x) >= window:
        total = np.zeros(len(x) - 2 * half)
        for j in range(1, half + 1):
            total = total + j * (x[half + j:len(x) - half + j] - x[half - j:len(x) - half - j])
        out[half:len(x) - half] = total / (FRAME_TIME * float(np.sum(steps ** 2)))
    return out


def first_move(speed, departure):
    """The first frame, no earlier than the departure of the run's first car, from which the speed stays above the
    standing speed for 5 s, or the number of frames."""
    moving = np.nan_to_num(speed) > STANDING_SPEED
    moving[:departure] = False
    for u, w in stretches(moving):
        if w - u >= STANDING_FRAMES:
            return u
    return len(speed)


def departure_of(speed):
    """The frame after the last one at which the first car stands before it first reaches half its median speed."""
    known = np.nan_to_num(speed)
    fast = np.flatnonzero(known >= np.median(known[known > STANDING_SPEED]) / 2)
    still = np.flatnonzero(~np.isnan(speed[:fast[0]]) & (known[:fast[0]] <= STANDING_SPEED))
    return int(still[-1]) + 1 if len(still) else 0


@dataclasses.dataclass
class Placed:
    """A run whose cars have places along the road."""
    run: Run
    place: np.ndarray
    speed: np.ndarray
    fault: np.ndarray
    second: np.ndarray
    kept_road: np.ndarray
    away: np.ndarray
    end: float
    turned: bool
    steepest: float
    direction: int
    marks: tuple | None
    departure: int
    wander: np.ndarray


def cruise_marks(speed, kept):
    """The first frame at which the speed rises through its median over the moving frames of the kept road, the last at
    which it falls through it, and that median. None if it does not cross it both ways in this order."""
    moving = kept & (np.nan_to_num(speed) >= STANDING_SPEED)
    if not moving.any():
        return None
    middle = float(np.median(speed[moving]))
    here = np.where(kept, speed, np.nan)
    with np.errstate(invalid="ignore"):
        rises = np.flatnonzero((here[:-1] < middle) & (here[1:] >= middle)) + 1
        falls = np.flatnonzero((here[:-1] >= middle) & (here[1:] < middle))
    if len(rises) == 0 or len(falls) == 0 or falls[-1] <= rises[0]:
        return None
    return int(rises[0]), int(falls[-1]), middle


def without_unchecked(run):
    """The run without the positions of the cars that have no recorded speed and a fault of the second difference."""
    faulty = (np.nan_to_num(second_difference(run.X, run.Y)) > FAULT).any(axis=0)
    unchecked = faulty & np.isnan(run.V).all(axis=0) & ~np.isnan(run.X).all(axis=0)
    if not unchecked.any():
        return run
    X, Y = run.X.copy(), run.Y.copy()
    X[:, unchecked] = Y[:, unchecked] = np.nan
    return dataclasses.replace(run, X=X, Y=Y)


def place_run(run, window=3):
    """The places and the speeds of all cars of a run along its road."""
    run = without_unchecked(run)
    second = second_difference(run.X, run.Y)
    fault = (np.nan_to_num(second) > FAULT) | speed_fault(run)
    moving = ~(known_speed(run) < STANDING_SPEED)
    usable = ~np.isnan(run.X) & ~fault
    origin, axis = axis_of(run.X[:, 0], run.Y[:, 0])
    dx, dy = run.X - origin[0], run.Y - origin[1]
    a, q = dx * axis[0] + dy * axis[1], dy * axis[0] - dx * axis[1]
    middle = (np.nanmin(a[:, 0]) + np.nanmax(a[:, 0])) / 2
    road_mask, turns = np.zeros(a.shape, dtype=bool), []
    for car in range(a.shape[1]):
        road_mask[:, car], turn = on_road(a[:, car], travel_angles(a[:, car], q[:, car], usable[:, car],
                                                                          moving[:, car]), middle)
        turns.append(turn)
    road_mask &= usable
    road = Road(a, q, road_mask)
    if road.steepest >= TURN_ANGLE:
        raise CheckFailed(f"the road of {run.name} makes {road.steepest:.0f} degrees with its axis, so a bend "
                          "cannot be told from a turn")
    place, away = np.full(a.shape, np.nan), np.full(a.shape, np.nan)
    place[road_mask], away[road_mask] = road.project(a[road_mask], q[road_mask])
    end = float(np.nanmax(place[:, 0])) - MARGIN
    speed = np.column_stack([slope_over(place[:, car], window) for car in range(a.shape[1])])
    kept_road = road_mask & (np.nan_to_num(place, nan=np.inf) <= end)
    marks = None if run.set_speed == SLOW else cruise_marks(speed[:, 0], kept_road[:, 0])
    lasts = [np.flatnonzero(kept_road[:, car])[-1] if kept_road[:, car].any() else 0 for car in range(a.shape[1])]
    wanders = np.array([wander(run, car, last) for car, last in enumerate(lasts)])
    return Placed(run, place, speed, fault, second, kept_road, away, end, turns[0] is not None, road.steepest,
                  1 if axis[1] > 0 else -1, marks, departure_of(speed[:, 0]), wanders)


# ---------------------------------------------------------------------------------------------------------------------
# The episodes
# ---------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Episode:
    """One pair over the frames first to last - 1 of a run."""
    placed: Placed
    position: int
    first: int
    last: int
    ended_by: str
    leader_moves: int
    number: int = -1

    @property
    def pair(self):
        cars = self.placed.run.cars
        return cars[self.position - 1], cars[self.position]

    def columns(self, first=None, last=None):
        """The places of the leader and of the follower, and their speeds."""
        frames = slice(self.first if first is None else first, self.last if last is None else last)
        leader, follower = self.position - 1, self.position
        return (self.placed.place[frames, leader], self.placed.place[frames, follower],
                self.placed.speed[frames, leader], self.placed.speed[frames, follower])

    def cruise(self):
        """The frames of the episode between the marks, or None if they last less than 10 s."""
        if self.placed.marks is None:
            return None
        first, last = max(self.first, self.placed.marks[0]), min(self.last, self.placed.marks[1] + 1)
        return (first, last) if last - first >= SHORTEST else None


def episodes_of(placed, window=3):
    """The episodes of a run, and for each pair what became of every frame."""
    run, half = placed.run, window // 2
    n = len(run.frame)
    missing = np.isnan(run.X)
    found, fates = [], np.zeros((n, len(run.cars) - 1), dtype=np.int8)
    for follower in range(1, len(run.cars)):
        leader, fate = follower - 1, np.zeros(n, dtype=np.int8)
        moves = first_move(placed.speed[:, leader], placed.departure)
        fate[:max(moves - LEAD_IN_FRAMES, 0)] = WAITING
        fate[~(placed.kept_road[:, leader] & placed.kept_road[:, follower])] = OFF_ROAD
        fate[placed.fault[:, leader] | placed.fault[:, follower]] = FAULTY
        fate[missing[:, leader] | missing[:, follower]] = NO_FIX
        if missing[:, leader].all() or missing[:, follower].all():
            fate[:] = NO_RECORD
        for u, w in stretches(fate == KEPT):
            ended_by = FATES[fate[w]] if w < n else "the end of the run"
            # A speed at the edge of a stretch may reach over it into frames that were left out only for waiting, but
            # not into a frame without a place. The first and the last frames of every stretch are left out alike.
            first, last = u + half, w - half
            if last - first < SHORTEST:
                fate[u:w] = SHORT
                continue
            fate[u:first] = SPEED_END
            fate[last:w] = SPEED_END
            found.append(Episode(placed, follower, first, last, ended_by, moves))
        fates[:, follower - 1] = fate
    return found, fates


@dataclasses.dataclass
class Spell:
    """A spell in which a pair stands on the kept road."""
    placed: Placed
    position: int
    first: int
    last: int
    spacing: float
    apart: float
    at_start: bool

    @property
    def pair(self):
        cars = self.placed.run.cars
        return cars[self.position - 1], cars[self.position]


def standing_spells(placed):
    run, found = placed.run, []
    for follower in range(1, len(run.cars)):
        leader = follower - 1
        good = placed.kept_road[:, leader] & placed.kept_road[:, follower]
        still = (np.abs(np.nan_to_num(placed.speed[:, [leader, follower]], nan=np.inf)) < STANDING_SPEED).all(axis=1)
        moves = first_move(placed.speed[:, leader], placed.departure)
        rests = [(u, w) for u, w in stretches(good & still) if w - u >= STANDING_FRAMES]
        # The spell at the start is the last one that begins before the leader moves.
        start = max((u for u, _ in rests if u < moves), default=None)
        for u, w in rests:
            spacing = placed.place[u:w, leader] - placed.place[u:w, follower]
            apart = np.hypot(run.X[u:w, leader] - run.X[u:w, follower], run.Y[u:w, leader] - run.Y[u:w, follower])
            found.append(Spell(placed, follower, u, w, float(np.median(spacing)), float(np.median(apart)),
                               u == start))
    return found


def lengths_of_pairs(spells, pairs, nominal):
    """The length of each pair in the set of the longest: its smallest standing spacing less 0.5 m, or the nominal
    length for a pair that never stands."""
    smallest = {}
    for spell in spells:
        smallest[spell.pair] = min(spell.spacing, smallest.get(spell.pair, np.inf))
    return smallest, {pair: smallest[pair] - LENGTH_STEP if pair in smallest else nominal for pair in pairs}


# ---------------------------------------------------------------------------------------------------------------------
# The files
# ---------------------------------------------------------------------------------------------------------------------

def frames_of(episode, length):
    """The frames of an episode at a length, rounded to single precision only here."""
    xl, xf, vl, vf = episode.columns()
    frames = np.zeros(len(xl), dtype=FRAME)
    origin = xf[0]
    frames["frame_id"] = episode.placed.run.frame[episode.first:episode.last]
    frames["x_leader"], frames["x_follower"] = xl - origin, xf - origin
    frames["v_leader"], frames["v_follower"] = vl, vf
    frames["s_obs"], frames["dv_obs"] = xl - xf - float(np.float32(length)), vf - vl
    return frames


def episode_bytes(number, follower, leader, lane, frames, length):
    """The bytes of an episode file of version 1, whose frames are 0.1 s apart."""
    return HEADER.pack(number, follower, leader, lane, int(frames["frame_id"][0]), len(frames), length,
                       length) + frames.tobytes()


def check_frames(frames, length, window, name):
    """The checks of the stored frames of one whole episode."""
    values = np.column_stack([frames[f].astype(float) for f in FRAME.names[1:]])
    xl, vl, xf, vf, gap, dv = values.T
    rounding = 4 * np.spacing(np.float32(max(np.max(np.abs(xl)), np.max(np.abs(xf)), 1.0)))
    if not np.all(np.isfinite(values)):
        raise CheckFailed(f"{name} holds a value that is not finite")
    if not np.all(np.diff(frames["frame_id"]) == 1):
        raise CheckFailed(f"the frames of {name} are not consecutive")
    if np.any(np.abs(gap + float(np.float32(length)) - (xl - xf)) > rounding):
        raise CheckFailed(f"the gap of {name} is not the distance less the length")
    if np.any(np.abs(dv - (vf - vl)) > 1e-5):
        raise CheckFailed(f"the speed difference of {name} is not the follower's speed less the leader's")
    for x, v in ((xl, vl), (xf, vf)):
        inner = slope_over(x, window)[window // 2:len(x) - window // 2]
        if np.any(np.abs(inner - v[window // 2:len(x) - window // 2]) * 2 * FRAME_TIME > 2 * rounding):
            raise CheckFailed(f"a speed of {name} is not the slope of its places")
    # A leader has changed if its movement over a frame departs by more than 1 m from what its speeds imply.
    if np.any(np.abs(np.diff(xl) - FRAME_TIME * (vl[:-1] + vl[1:]) / 2) > 1.0):
        raise CheckFailed(f"the leader of {name} seems to change")


def largest_acceleration(v):
    return float(np.max(np.abs(np.diff(v)))) / FRAME_TIME


def spread(values):
    values = values[~np.isnan(values)]
    return (float(np.std(values)), float(np.ptp(values))) if len(values) else (None, None)


def table_rows(episodes, smallest, lengths, part, name):
    """The rows of episodes.csv for one folder. lengths maps each folder of lengths to the length of each pair."""
    rows = []
    for e in episodes:
        run, placed = e.placed.run, e.placed
        first, last = (e.first, e.last) if part == "whole" else e.cruise()
        xl, xf, vl, vf = e.columns(first, last)
        measured, here = xl - xf, lengths[name][e.pair]
        marks = placed.marks
        between = slice(max(e.first, marks[0]), max(min(e.last, marks[1] + 1), marks[0])) if marks else slice(0, 0)
        leader_sd, leader_range = spread(placed.speed[between, e.position - 1])
        first_sd, first_range = spread(placed.speed[between, 0])
        extreme = max(largest_acceleration(vl), largest_acceleration(vf)) > GRAVITY
        row = {
            "episode_id": e.number, "follower_id": e.pair[1], "leader_id": e.pair[0], "lane": run.lane,
            "start_frame": int(run.frame[first]), "n_frames": last - first,
            "duration_s": f"{(last - first) * FRAME_TIME:.1f}", "mean_speed": f"{np.mean(vf):.5f}",
            "mean_spacing": f"{np.mean(measured - here):.5f}", "has_extreme_accel": int(extreme),
            "set": run.set, "run": run.number, "file": run.file, "sheet": run.sheet, "position": e.position + 1,
            "direction": placed.direction, "set_speed_kmh": run.set_speed,
            "first_car_median_speed": f"{marks[2]:.5f}" if marks else "",
            "mark_first_frame": int(run.frame[marks[0]]) if marks else "",
            "mark_last_frame": int(run.frame[marks[1]]) if marks else "",
            "leader_moves_frame": int(run.frame[e.leader_moves]) if e.leader_moves < len(run.frame) else "",
            "leader_speed_sd": leader_sd, "leader_speed_range": leader_range, "first_car_speed_sd": first_sd,
            "first_car_speed_range": first_range,
        }
        for other in LENGTHS:
            row["first_gap_" + other.replace("-", "_")] = f"{measured[0] - lengths[other][e.pair]:.5f}"
        row |= {
            "ended_by": e.ended_by, "test_run": int(run.set_speed == TEST),
            "unlisted_run": int(run.set_speed == UNLISTED), "three_speed_run": int(run.set_speed == SLOW),
            "smallest_spacing": f"{np.min(measured):.5f}",
            "smallest_spacing_frame": int(run.frame[first + int(np.argmin(measured))]),
            "frames_spacing_not_positive": int(np.sum(measured <= 0)), "length": f"{here:.5f}",
            "smallest_gap": f"{np.min(measured - here):.5f}",
            "frames_gap_not_positive": int(np.sum(measured - here <= 0)),
            "largest_wander": float(np.max(placed.wander[[e.position - 1, e.position]])),
            "largest_offset": float(np.max(placed.away[first:last, [e.position - 1, e.position]])),
            "pair_smallest_standing_spacing": smallest.get(e.pair),
        }
        rows.append({k: "" if v is None else (f"{v:.5f}" if isinstance(v, float) else v) for k, v in row.items()})
    return rows


def folder_name(part, name):
    return f"platoon-25-{part}-{name}"


def folder_files(episodes, smallest, lengths, part, name, window):
    """The bytes of every file of one folder but its checksums, after the checks of the frames."""
    files, kept = {}, [e for e in episodes if part == "whole" or e.cruise()]
    for e in kept:
        length = lengths[name][e.pair]
        frames = frames_of(e, length)
        label = f"episode {e.number} at the length {name}"
        check_frames(frames, length, window, label)
        if part == "cruise":
            first, last = e.cruise()
            frames = frames[first - e.first:last - e.first]
        files[f"episode_{e.number:04d}.bin"] = episode_bytes(e.number, e.pair[1], e.pair[0], e.placed.run.lane, frames,
                                                             length)
    rows = table_rows(kept, smallest, lengths, part, name)
    text = io.StringIO()
    if rows:
        writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    files[TABLE_FILE] = text.getvalue().encode("ascii")
    return files


def write_folder(folder, files):
    """Writes the files, reads each back, and writes their checksums last. Returns the checksum of that list."""
    folder.mkdir(parents=True)
    lines = []
    for name in sorted(files):
        (folder / name).write_bytes(files[name])
        back = (folder / name).read_bytes()
        if back != files[name]:
            raise OSError(f"{folder / name} does not hold what was written")
        lines.append(f"{hashlib.sha256(back).hexdigest()}  {name}\n")
    (folder / SUMS_FILE).write_bytes("".join(lines).encode("ascii"))
    return hashlib.sha256((folder / SUMS_FILE).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------

def quantiles(values, at=(50, 90, 99, 99.9, 100), digits=4):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return "none"
    return ", ".join(f"{'largest' if p == 100 else f'{p:g}%'} {np.percentile(values, p):.{digits}f}" for p in at)


def alternating_sign(spells):
    """For each set and pair that stood at the start of runs of both directions: half the difference of the mean
    standing spacings of the two directions, its standard error, and the numbers of runs."""
    groups = {}
    for spell in spells:
        if spell.at_start:
            run = spell.placed.run
            groups.setdefault((run.set, spell.pair), {}).setdefault((spell.placed.direction, run.number), spell.spacing)
    out = {}
    for key, values in groups.items():
        sides = [np.array([v for (d, _), v in values.items() if d == direction]) for direction in (1, -1)]
        counts = [len(s) for s in sides]
        if min(counts) >= 1 and sum(counts) >= 3:
            pooled = math.sqrt(sum(np.sum((s - s.mean()) ** 2) for s in sides) / (sum(counts) - 2))
            out[key] = ((sides[0].mean() - sides[1].mean()) / 2, pooled / 2 * math.sqrt(sum(1 / c for c in counts)),
                        *counts)
    return out


def shared_receivers(spells, apart=1):
    """The covariance, over runs, of the standing spacings at the start of two pairs that lie some places apart in the
    platoon, each less its own mean over the runs of the same direction, with an interval from resampling the runs, and
    the number of products. Adjacent pairs share a receiver, and others share none."""
    values = {}
    for spell in spells:
        if spell.at_start:
            run = spell.placed.run
            values.setdefault((run.set, spell.placed.direction, spell.position), {})[run.number] = spell.spacing
    products = {}
    for (set_number, direction, position), mine in values.items():
        other = values.get((set_number, direction, position + apart), {})
        both = sorted(set(mine) & set(other))
        if len(both) >= 3:
            m, o = np.array([mine[r] for r in both]), np.array([other[r] for r in both])
            scale = len(both) / (len(both) - 1)
            for r, value in zip(both, (m - m.mean()) * (o - o.mean()) * scale):
                products.setdefault((set_number, r), []).append(value)
    if len(products) < 2:
        return None
    sums = np.array([[np.sum(p), len(p)] for p in products.values()])
    draws = np.random.default_rng(RESAMPLING_SEED).integers(0, len(sums), (RESAMPLES, len(sums)))
    totals = sums[draws].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return sums[:, 0].sum() / sums[:, 1].sum(), low, high, int(sums[:, 1].sum())


def integrated_speed(episode):
    """The recorded speeds of the two cars, summed over the frames in which both move, less the movement along the
    road: the difference of the follower's and the leader's, with a straight line removed. None if a recorded speed
    lags or is missing. Returns its standard deviation and its largest size."""
    run = episode.placed.run
    if LAGGING in episode.pair:
        return None
    _, _, vl, vf = episode.columns()
    recorded = run.V[episode.first:episode.last, episode.position - 1:episode.position + 1] / 3.6
    moving = (np.abs(vl) >= STANDING_SPEED) & (np.abs(vf) >= STANDING_SPEED)
    if moving.sum() < SHORTEST or np.isnan(recorded[moving]).any():
        return None
    steps = ((recorded[:, 1] - vf) - (recorded[:, 0] - vl))[moving] * FRAME_TIME
    total, time = np.cumsum(steps), np.arange(len(steps), dtype=float)
    rest = total - np.polyval(np.polyfit(time, total, 1), time)
    return float(np.std(rest)), float(np.max(np.abs(rest)))


def noise_lines(placed_runs):
    """The spread of the first car's one-frame acceleration between the marks under four ways to take the speed."""
    lines = []
    for name, window in (("the difference over one frame", 2), *((f"the line through {w} frames", w) for w in WINDOWS)):
        squares, count, products = 0.0, 0, 0.0
        for p in placed_runs:
            if p.marks is None:
                continue
            x = p.place[p.marks[0]:p.marks[1] + 1, 0]
            v = np.diff(x) / FRAME_TIME if window == 2 else slope_over(x, window)
            acceleration = np.diff(v) / FRAME_TIME
            products += np.nansum(acceleration[2:] * acceleration[:-2])
            squares, count = squares + np.nansum(acceleration ** 2), count + int(np.sum(~np.isnan(acceleration)))
        if count:
            lines.append(f"  {name}: root mean square {math.sqrt(squares / count):.3f} m/s^2, correlation two frames "
                         f"apart {products / squares:.2f}")
    return lines


def report_lines(placed_runs, episodes, fates, spells, smallest, nominal, window):
    lines = ["The report of jiang_reader.py. It is derived from restricted data and is not to be redistributed.", "",
             f"Speeds are taken over {window} frames. Runs {len(placed_runs)}, whole episodes {len(episodes)}, cruise "
             f"parts {sum(e.cruise() is not None for e in episodes)}.", "", "What became of the frames of the pairs"]
    codes = np.concatenate([f.ravel() for f in fates])
    for code, name in enumerate(FATES):
        n = int(np.sum(codes == code))
        lines.append(f"  {name}: {n} frames, {n * FRAME_TIME:.0f} s, {100 * n / len(codes):.2f} percent")
    lengths = [e.last - e.first for e in episodes]
    lines += ["  the lengths of the episodes in s: "
              f"{quantiles(np.array(lengths) * FRAME_TIME, (0, 10, 50, 90, 100), 1)}",
              "", "The runs: the set speed, frames, direction, whole episodes, the share of the frames of the "
              "pairs kept,",
              "the largest distance of a car from the centreline in m, the largest angle of the road to its "
              "axis, the end"]
    for p, f in zip(placed_runs, fates):
        mine = [e for e in episodes if e.placed is p]
        marks = "no marks"
        if p.marks:
            between = p.speed[p.marks[0]:p.marks[1] + 1, 0]
            moving = p.kept_road[:, 0] & (np.nan_to_num(p.speed[:, 0]) >= STANDING_SPEED)
            sd, extent = spread(between)
            marks = (f"marks hold {100 * moving[p.marks[0]:p.marks[1] + 1].sum() / moving.sum():.0f} percent of "
                     "the first "
                     f"car's moving frames, its speed there has median {p.marks[2]:.2f}, deviation {sd:.2f}, range "
                     f"{extent:.2f}")
        lines.append(f"  {p.run.name}: {p.run.set_speed}, {len(p.run.frame)}, {p.direction:+d}, {len(mine)}, "
                     f"{np.mean(f == KEPT):.3f}, {np.nanmax(p.away):.2f}, {p.steepest:.1f}, "
                     f"{'the first car turned' if p.turned else 'the first car did not turn in the record'}; {marks}")
    lines += ["", "Missing fixes, by the length of the gap in frames, and what filling gaps of one frame would gain"]
    gaps = [(p.run.name, car, u, w - u) for p in placed_runs for j, car in enumerate(p.run.cars)
            for u, w in stretches(np.isnan(p.run.X[:, j]))]
    for low, high in ((1, 1), (2, 5), (6, 10), (11, 100), (101, 10 ** 9)):
        n = [g[3] for g in gaps if low <= g[3] <= high]
        lines.append(f"  {low} to {high if high < 10 ** 9 else 'more'}: {len(n)} gaps, {sum(n)} frames")
    lines += [f"  {run}, car {car}, from row {u}: {n} frames" for run, car, u, n in gaps if n == 1]
    lines += [f"  no record at all: {run}, car {car}" for run, car, _, n in gaps
              if n == next(len(p.run.frame) for p in placed_runs if p.run.name == run)]
    second = np.concatenate([p.second.ravel() for p in placed_runs])
    lines += ["", f"The second difference of position in m, whose bound is {FAULT:.4f}: {quantiles(second)}",
              "  share between half the bound and the bound: "
              f"{np.nanmean((second > FAULT / 2) & (second <= FAULT)):.6f}"]
    for p in placed_runs:
        for j, car in enumerate(p.run.cars):
            at = np.flatnonzero(p.fault[:, j])
            if len(at):
                lines.append(f"  {p.run.name}, car {car}: {len(at)} faults at rows {at[0]} to {at[-1]}, largest "
                             f"{np.nanmax(p.second[:, j]):.2f} m")
    away, planar = [], []
    for p in placed_runs:
        x, y = p.run.X, p.run.Y
        flat = np.full(x.shape, np.nan)
        flat[1:-1] = np.hypot(x[2:] - x[:-2], y[2:] - y[:-2]) / (2 * FRAME_TIME)
        k = p.kept_road & (np.nan_to_num(p.speed) > 1.0)
        planar.append((p.speed - flat)[k])
        s = np.where(p.kept_road, p.run.S, np.nan)
        sign = np.sign(np.nanmedian(np.diff(s[:, 0])))
        away.append(((p.place[:, :-1] - p.place[:, 1:]) - sign * (s[:, :-1] - s[:, 1:])).ravel())
    away, planar = np.concatenate(away), np.concatenate(planar)
    lines += ["", f"The speed along the road less the speed in the plane, in m/s, sizes: {quantiles(np.abs(planar))}",
              "The spacing along the road less that along the sheet's S, in m: "
              f"{quantiles(away, (0, 1, 50, 99, 100), 3)}",
              "", "The first car's acceleration over one frame, between the marks"] + noise_lines(placed_runs)
    lines += ["",
              f"The smallest standing spacings of {len(spells)} spells: run, pair, rows, along the road, in the plane"]
    for s in sorted(spells, key=lambda s: s.spacing)[:10]:
        lines.append(f"  {s.placed.run.name}, {s.pair[0]} to {s.pair[1]}, {s.first} to {s.last - 1}, "
                     f"{s.spacing:.2f} m, "
                     f"{s.apart:.2f} m")
    lines += ["",
              f"The nominal length is {nominal} m. For other lengths: the episodes whose first gap is zero or less, "
              "and those with such a gap at any frame, of all episodes"]
    measured = [np.subtract(*e.columns()[:2]) for e in episodes]
    for length in COUNTED_LENGTHS:
        lines.append(f"  {length} m: {sum(m[0] <= length for m in measured)}, "
                     f"{sum(bool(np.any(m <= length)) for m in measured)}, of {len(measured)}")
    lines += ["",
              "Cars more than 3.5 m from the centreline, by the first and the last such row, the frames, the largest"]
    for p in placed_runs:
        for j, car in enumerate(p.run.cars):
            at = np.flatnonzero(np.where(p.kept_road[:, j], p.away[:, j], 0.0) > WIDE)
            if len(at):
                lines.append(f"  {p.run.name}, car {car}: rows {at[0]} to {at[-1]}, {len(at)} frames, "
                             f"{np.max(p.away[at, j]):.1f} m")
    lines += ["",
              f"Receivers that wander by more than {STATED_ACCURACY:g} m while the car rests, before the end of the "
                  "road"]
    for p in placed_runs:
        for car, value in zip(p.run.cars, p.wander):
            if value > STATED_ACCURACY:
                lines.append(f"  {p.run.name}, car {car}: {value:.1f} m")
    lines += ["",
              "Test 1, of an error that turns its sign with the direction of travel. Half the difference of the mean",
              "standing spacings at the start of runs in the two directions, its standard error and the runs. The two",
              "directions start at different ends of the road, so a difference of the ends would look the same."]
    signs = alternating_sign(spells)
    for (set_number, pair), (half, error, up, down) in sorted(signs.items()):
        lines.append(f"  set {set_number}, {pair[0]} to {pair[1]}: {half:+.2f} m, {error:.2f}, {up} and {down} runs")
    if signs:
        for set_number in (1, 2):
            halves = np.array([v[0] for (s, _), v in signs.items() if s == set_number])
            if len(halves) > 1:
                lines.append(f"  set {set_number}: mean over the pairs {halves.mean():+.2f} m, standard error "
                             f"{halves.std(ddof=1) / math.sqrt(len(halves)):.2f}")
        table = np.array([v[:2] for v in signs.values()])
        lines.append(f"  root mean square {np.sqrt(np.mean(table[:, 0] ** 2)):.2f} m, that of the standard errors "
                     f"{np.sqrt(np.mean(table[:, 1] ** 2)):.2f} m")
    lines += ["",
              "Test 2, of errors of single receivers. The covariance over runs of the standing spacings of two pairs,",
              "each less its mean over the runs of its direction. For adjacent pairs it is minus the variance of one",
              "receiver's error, if drivers choose their gaps independently. Pairs farther apart share no receiver, so",
              "their covariance should be zero, and shows whether that holds. The interval resamples the runs."]
    for apart in range(1, 5):
        shared = shared_receivers(spells, apart)
        lines.append(f"  {apart} apart: " + ("too few runs" if shared is None else f"{shared[0]:+.3f} m^2, from "
                     f"{shared[1]:+.3f} to {shared[2]:+.3f}, {shared[3]} products"))
    lines += ["",
              "Test 3, of steps and bends of the error within an episode, from the recorded speed. A straight line is",
              "removed, so a steady drift does not show. The recorded speed's own noise is part of the figure."]
    summed = [(integrated_speed(e), e) for e in episodes]
    summed = [(v, e) for v, e in summed if v is not None]
    if summed:
        lines += [f"  {len(summed)} episodes, standard deviation in m: "
                  f"{quantiles([v[0] for v, _ in summed], digits=2)}",
                  f"  largest size in m: {quantiles([v[1] for v, _ in summed], digits=2)}"]
        for v, e in sorted(summed, key=lambda t: -t[0][1])[:10]:
            lines.append(f"  episode {e.number}, {e.placed.run.name}, {e.pair[0]} to {e.pair[1]}: {v[1]:.2f} m")
    lines += ["", "Test 4. The smallest spacing of each pair, standing and moving, in m, with the run and the row"]
    moving = {}
    for e in episodes:
        xl, xf, vl, vf = e.columns()
        spacing = np.where(np.maximum(np.abs(vl), np.abs(vf)) >= STANDING_SPEED, xl - xf, np.inf)
        k = int(np.argmin(spacing))
        moving[e.pair] = min(moving.get(e.pair, (np.inf, "", 0)), (float(spacing[k]), e.placed.run.name, e.first + k))
    for pair, (value, run, row) in sorted(moving.items()):
        stood = f"{smallest[pair]:.2f}" if pair in smallest else "never stood"
        lines.append(f"  {pair[0]} to {pair[1]}: {stood}, {value:.2f} in {run} at row {row}")
    return lines


# ---------------------------------------------------------------------------------------------------------------------
# The program
# ---------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Result:
    placed: list
    episodes: list
    fates: list
    spells: list
    smallest: dict
    lengths: dict
    nominal: float


def compute(runs, nominal, window=3):
    """Every step from the runs to the episodes and the lengths."""
    placed, episodes, fates, spells = [], [], [], []
    for run in runs:
        p = place_run(run, window)
        found, fate = episodes_of(p, window)
        placed.append(p)
        episodes += found
        fates.append(fate)
        spells += standing_spells(p)
    for number, e in enumerate(episodes):
        e.number = number
    if not episodes or not spells:
        raise CheckFailed("no episode was found, or no pair ever stands")
    if sum(int(np.sum(f == KEPT)) for f in fates) != sum(e.last - e.first for e in episodes):
        raise CheckFailed("the frames kept are not those of the episodes")
    pairs = {e.pair for e in episodes}
    smallest, longest = lengths_of_pairs(spells, pairs, nominal)
    lengths = {name: {pair: nominal + step for pair in pairs}
               for name, step in zip(LENGTHS, (0.0, -LENGTH_STEP, LENGTH_STEP))}
    lengths[LENGTHS[3]] = longest
    return Result(placed, episodes, fates, spells, smallest, lengths, nominal)


def provenance_text(args, checksums, result, report_checksum):
    source = pathlib.Path(__file__).resolve()
    lines = ["# The platoon of 25 cars", "", f"Written on {datetime.date.today().isoformat()}.", "",
             "Episodes of one car behind another from the experiment of Jiang and others with 25 cars, made by",
             f"`{source.name}`, whose SHA-256 checksum is `{hashlib.sha256(source.read_bytes()).hexdigest()}`, with",
             f"--window {args.window} and --nominal-length {result.nominal}. Python {sys.version.split()[0]}, numpy "
             f"{np.__version__}, scipy {scipy.__version__}.", "",
             "The spreadsheets, with their SHA-256 checksums:", ""]
    lines += [f"- `{name}`, `{checksum}`" for name, (_, checksum) in FILES.items()]
    lines += ["", "The data may not be redistributed. These files are derived from them and fall under the same",
              "restriction. Nothing here goes into a public repository.", "",
              f"The report is `{REPORT_FILE}`, with the checksum `{report_checksum}`. The checksums of the "
              f"{SUMS_FILE} of",
              "each folder:", ""]
    lines += [f"- `{name}`: `{checksum}`" for name, checksum in checksums.items()]
    return "\n".join(lines) + "\n"


def write_all(args, result, report):
    """Writes the eight folders, the report and the provenance. Every byte is made before the first is written."""
    root = pathlib.Path(args.out_root).resolve()
    made = {folder_name(part, name): folder_files(result.episodes, result.smallest, result.lengths, part, name,
                                                  args.window) for part in PARTS for name in LENGTHS}
    try:
        root.mkdir(parents=True)
        checksums = {}
        for name, files in made.items():
            checksums[name] = write_folder(root / name, files)
        (root / REPORT_FILE).write_bytes(report)
        text = provenance_text(args, checksums, result, hashlib.sha256(report).hexdigest())
        (root / PROVENANCE_FILE).write_bytes(text.encode("utf-8"))
    except OSError as error:
        print(f"{error}. The writing stopped. Remove {root} before another try.", file=sys.stderr)
        return 3
    for name, checksum in checksums.items():
        print(f"{name}: {len(made[name]) - 1} episodes, checksum of {SUMS_FILE} {checksum}")
    return 0


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="Car-following episodes from the experiment with 25 cars.")
    parser.add_argument("--data-dir", required=True, help="the folder of the three spreadsheets")
    parser.add_argument("--window", type=int, choices=WINDOWS, default=3, help="the frames over which speed is taken")
    parser.add_argument("--check-only", action="store_true", help="write only the report, into the file of --report")
    parser.add_argument("--report", help="with --check-only: a file that does not exist")
    parser.add_argument("--nominal-length", type=float, required=True, help="the length of every car, in metres")
    parser.add_argument("--out-root", help="the folder to make for the folders of episodes")
    args = parser.parse_args(argv)
    if args.check_only != (args.report is not None) or args.check_only == (args.out_root is not None):
        parser.error("give either --check-only with --report, or --out-root")
    if not (math.isfinite(args.nominal_length) and args.nominal_length > LENGTH_STEP):
        parser.error(f"the nominal length must be more than {LENGTH_STEP} m")
    return args


def main(argv=None):
    args = parse_arguments(argv)
    if args.check_only:
        outputs = [pathlib.Path(args.report)]
    else:
        outputs = [pathlib.Path(args.out_root)]
    try:
        for path in outputs:
            if path.exists():
                raise Refusal(f"{path} already exists")
        result = compute(read_runs(args.data_dir), args.nominal_length, args.window)
        report = ("\n".join(report_lines(result.placed, result.episodes, result.fates, result.spells, result.smallest,
                                         result.nominal, args.window)) + "\n").encode("ascii")
        if args.check_only:
            for part in PARTS:
                for name in LENGTHS:
                    folder_files(result.episodes, result.smallest, result.lengths, part, name, args.window)
            outputs[0].write_bytes(report)
            print(f"Every check holds. The report is in {outputs[0]}. No episode was written.")
            return 0
        return write_all(args, result, report)
    except (Refusal, OSError) as error:
        print(f"{error}. Nothing was written.", file=sys.stderr)
        return 2
    except CheckFailed as error:
        print(f"A check failed: {error}. Nothing was written.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
