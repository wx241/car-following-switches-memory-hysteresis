"""Writes the file of parameter vectors of the test of equilibria and hysteresis.

Run it from any folder with
    python -I rate_test_vectors.py OUT_FILE

Each model has its own vectors, drawn from its own box with all its parameters,
since the standard libraries' random distributions differ between compilers and the C++ program must read the same
values on every build. The file holds eight blocks, in this order:
    w99_sumo        the nine parameters cc0 to cc8 of SUMO's Wiedemann 99, shared by its three arms
    w99_chaudhari   the ten parameters cc0 to cc9 of Chaudhari's equations, shared by their two arms
    idm_10_20       the five parameters v0, s0, T, a, b of the intelligent driver model, screened for 10 to 20 m/s
    idm_2_8         the same, screened for 2 to 8 m/s
    idm_box         the same, drawn from the whole box with no screen
    ni_10_20        the six parameters A, V, b, B, tau, m of Ni's longitudinal control model, screened for 10 to 20 m/s
    idm_screened    the vector of the intelligent driver model found by a fixed grid search
    ni_published    the values Ni and colleagues published, NI_PUBLISHED of rate_test_lib, as its one slot
Each of the first six blocks has 101 slots. Slot 0 is the midpoint of the box, lower + (upper - lower) / 2 computed
in double and rounded once to single precision. The block idm_screened holds the first vector of a grid of 5 points
per parameter, ordered outward from the midpoint (see grid below), that passes the whole screen as idm_screen of
rate_test_lib codes it, in both ranges of speed, as its one slot. If no vector passes both, it holds the first that
passes 10 to 20 m/s as slot 0 and the first that passes 2 to 8 m/s as slot 1. Slots 1 to 100 of the first six blocks
are drawn uniformly from the box: each value is lower + (upper - lower) u in double, with u from numpy's PCG64
generator, then rounded to single precision and clipped into the single-precision bounds. The generator of a block is
seeded by np.random.SeedSequence(entropy=SEED_ENTROPY, spawn_key=(code,)) with the block's code below, and draws the
parameters of a vector in member order. For the three screened blocks the drawn vectors are taken against the screen
of the block's model for the block's range of speeds, in the order drawn, and the script fails if 100 vectors are not
found within MAX_DRAWS draws. The screen of Ni's model is lib.ni_screen. A drawn vector of Ni's model that passes it
is also checked at the ends of the range and at the speed of its largest relaxation time by lib.ni_stability_check,
which steps the linear delay equation. Agreement of the two methods is a condition of the screen. A vector on which they
disagree gets a second look at each speed of disagreement, by lib.ni_settle_disagreement: a finer search for the root
and a longer run. If the finer search finds a root to the right of the first search's, the first search has missed a
root, and the script stops with exit status 3. If at every such speed the finer search finds the same root as the first
and the longer run agrees with it, by lib.ni_settled, the vector is kept; otherwise it is left out and replaced by the
next draw. Every such vector is printed with its second look, and the counts kept and left out. The midpoint is not
screened. The script prints, for every vector of the intelligent driver model and for each range of speeds, the three
quantities of the screen: the desired speed less the top of the range, the smallest size of c over the largest with
whether c keeps one sign, and the largest relaxation time. For every vector of Ni's model it prints the same for 10 to
20 m/s, with the speed at which the floor of s* starts to bind and the sign of c, and its relaxation time at each speed
of the first part below its desired speed. For the draws of ni_10_20 it prints the share that passes each condition of
the screen, each condition being evaluated on every draw on its own (the conditions on c and on the relaxation time
count as not met where the desired speed is at or below the top of the range, since they are not defined there), the
speeds and the tolerance of the check by stepping, and the counts of the kept vectors by the sign of c. A relaxation
time printed as "at most 1" means that no root lies to the right of -1 per second.

The output is a CSV file with the header block,slot,index,name,value and one row per parameter, in order of block,
slot and index, each value printed with nine significant digits so that it reads back as the same single-precision
number. The script refuses to overwrite an existing file. numpy's version is printed on the console. The exit status
is 0 when the file is written, 1 when a block cannot be filled, 2 for bad arguments or an existing file, and 3 when
the search for the rightmost root of Ni's model has missed a root.
"""
import argparse
import itertools
import math
import pathlib
import sys

import numpy as np

# Run with -I, the script's own folder is not on the path, so the shared module is found through it.
HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE))
import rate_test_lib as lib  # noqa: E402

SEED_ENTROPY = 20261123
DRAWN = 100
MAX_DRAWS = 1_000_000
GRID_POINTS = 5
SCREENED_BLOCK = "idm_screened"

W99_NAMES = tuple(f"cc{i}" for i in range(10))
W99_BOUNDS = ((0.5, 3.0), (0.5, 3.0), (1.0, 8.0), (-20.0, -2.0), (-1.0, -0.1), (0.1, 1.0), (0.0, 20.0), (0.1, 1.0),
              (1.0, 5.0), (0.5, 3.0))
IDM_NAMES = ("v0", "s0", "T", "a", "b")
IDM_BOUNDS = ((21.7, 30.7), (0.1, 3.0), (0.1, 3.0), (0.5, 4.0), (0.5, 2.5))
NI_NAMES = tuple(name for name, _, _ in lib.NI_BOX)
NI_BOUNDS = tuple((lo, hi) for _, lo, hi in lib.NI_BOX)
NI_RANGE = (10.0, 20.0)
PUBLISHED_BLOCK = "ni_published"

# Each block: its name, its code for the seed, its parameters' names and bounds, and the range of speeds of its screen
# (None for no screen).
BLOCKS = (
    ("w99_sumo", 1, W99_NAMES[:9], W99_BOUNDS[:9], None),
    ("w99_chaudhari", 2, W99_NAMES, W99_BOUNDS, None),
    ("idm_10_20", 3, IDM_NAMES, IDM_BOUNDS, (10.0, 20.0)),
    ("idm_2_8", 4, IDM_NAMES, IDM_BOUNDS, (2.0, 8.0)),
    ("idm_box", 5, IDM_NAMES, IDM_BOUNDS, None),
    ("ni_10_20", 6, NI_NAMES, NI_BOUNDS, NI_RANGE),
)
SCREEN_RANGES = ((10.0, 20.0), (2.0, 8.0))


def to_float32(x):
    return float(np.float32(x))


def midpoint(bounds):
    return tuple(to_float32(lo + (hi - lo) / 2.0) for lo, hi in bounds)


def draw(rng, bounds):
    """One vector uniform on the box, in member order, rounded to single precision within the bounds."""
    out = []
    for lo, hi in bounds:
        value = to_float32(lo + (hi - lo) * rng.random())
        out.append(min(max(value, to_float32(lo)), to_float32(hi)))
    return tuple(out)


def grid_distance(indices):
    """The distance of a point of the grid from the box's midpoint: the Euclidean norm of the indices' offsets from the
    middle index, which is the distance in the box scaled to a width of GRID_POINTS - 1 in every parameter."""
    middle = (GRID_POINTS - 1) // 2
    return sum((i - middle) ** 2 for i in indices)


def grid(bounds):
    """The grid over the box in its fixed order. Each parameter takes GRID_POINTS points, lower + (upper - lower) i / 4
    for i = 0 to 4 in double, rounded once to single precision, so that i = 2 is the midpoint. The points are ordered
    outward from the midpoint by grid_distance, and points at the same distance lexicographically by their indices in
    member order, the first parameter varying slowest."""
    axes = [[to_float32(lo + (hi - lo) * i / (GRID_POINTS - 1)) for i in range(GRID_POINTS)] for lo, hi in bounds]
    order = sorted(itertools.product(range(GRID_POINTS), repeat=len(bounds)), key=lambda ix: (grid_distance(ix), ix))
    return (tuple(axes[p][i] for p, i in enumerate(ix)) for ix in order)


def grid_choice(bounds, ranges):
    """The vector of the intelligent driver model that the block idm_screened holds: the first of the grid
    that passes the screen in every range of speeds, if one does, and otherwise the first that passes in
    each range on its own. Returns a map from range to vector, and whether one vector serves all ranges."""
    for vector in grid(bounds):
        if all(lib.idm_screen(vector, lo, hi)[0] for lo, hi in ranges):
            return {r: vector for r in ranges}, True
    chosen = {}
    for lo, hi in ranges:
        chosen[(lo, hi)] = next((v for v in grid(bounds) if lib.idm_screen(v, lo, hi)[0]), None)
    return chosen, False


def screened_vectors(chosen, shared, ranges):
    """The slots of the block idm_screened: the one vector that passes both ranges, or one per range in the order of
    the ranges."""
    if shared:
        return [chosen[ranges[0]]]
    return [chosen[r] for r in ranges]


def ni_stable_by_both(p, v_min, v_max):
    """Whether the rightmost root and the stepping of the linear delay equation agree at the ends of the range and at
    the speed of the largest relaxation time on the screen's grid, and the speeds at which they do not."""
    speeds = np.linspace(v_min, v_max, lib.SCREEN_GRID_POINTS)
    slowest = float(speeds[int(np.argmax(lib.ni_relaxation_times(speeds, p)))])
    disagree = [v for v in sorted({v_min, v_max, slowest}) if not lib.ni_stability_check(v, p)[2]]
    return not disagree, disagree


class MissedRoot(Exception):
    """The finer search for the rightmost root of Ni's model found a root that the first search missed."""


class NiTally:
    """The draws of Ni's model: how many pass each condition of the screen, how many pass all, and the vectors that
    passed the screen but on which the two methods of stability disagree, each with the second look of
    lib.ni_settle_disagreement at each speed of disagreement and whether the second look settled it, so that the
    vector was kept."""

    def __init__(self):
        self.draws = 0
        self.passing = dict.fromkeys(lib.NI_SCREEN_CONDITIONS, 0)
        self.screened = 0
        self.disagreeing = []

    def accepts(self, p, v_min, v_max):
        conditions = lib.ni_screen_conditions(p, v_min, v_max)
        self.draws += 1
        for name, ok in conditions.items():
            self.passing[name] += int(ok)
        if not all(conditions.values()):
            return False
        self.screened += 1
        agree, speeds = ni_stable_by_both(p, v_min, v_max)
        if agree:
            return True
        looks = [(v, lib.ni_settle_disagreement(v, p)) for v in speeds]
        for v, (first, finer, _, _, missed) in looks:
            if missed:
                raise MissedRoot(f"at {', '.join(f'{x:.9g}' for x in p)} and {v:.4g} m/s the finer search found "
                                 f"the root {finer} to the right of the first search's {first}")
        settled = all(lib.ni_settled(first, finer, ok, missed) for _, (first, finer, _, ok, missed) in looks)
        self.disagreeing.append((p, looks, settled))
        return settled


def accepts(screen, candidate, tally):
    """Whether a drawn vector enters its block: always with no screen, by the screen of the intelligent driver model
    for its blocks, and by the screen of Ni's model and the agreement of its two methods of stability for Ni's."""
    if screen is None:
        return True
    if len(candidate) == len(NI_NAMES):
        return tally.accepts(candidate, screen[0], screen[1])
    return lib.idm_screen(candidate, screen[0], screen[1])[0]


def block_vectors(code, bounds, screen, first, tally=None):
    """Slot 0 and the drawn vectors of one block, and the number of draws they took. For a block of Ni's model the
    tally counts the draws by condition."""
    tally = NiTally() if tally is None else tally
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=SEED_ENTROPY, spawn_key=(code,))))
    vectors, draws = [first], 0
    while len(vectors) < 1 + DRAWN:
        if draws >= MAX_DRAWS:
            return None, draws
        candidate = draw(rng, bounds)
        draws += 1
        if accepts(screen, candidate, tally):
            vectors.append(candidate)
    return vectors, draws


def screen_quantities(p, v_min, v_max):
    """The three quantities of the screen for a vector and a range of speeds."""
    speeds = np.linspace(v_min, v_max, lib.SCREEN_GRID_POINTS)
    c = lib.idm_c(speeds, p)
    one_sign = bool(np.all(c > 0.0) or np.all(c < 0.0))
    ratio = float(np.min(np.abs(c)) / np.max(np.abs(c)))
    relaxation = max(lib.idm_relaxation_time(v, p) for v in speeds)
    return p[0] - v_max, ratio, one_sign, relaxation


def print_screen(name, vectors):
    for slot, p in enumerate(vectors):
        cells = []
        for v_min, v_max in SCREEN_RANGES:
            margin, ratio, one_sign, relaxation = screen_quantities(p, v_min, v_max)
            cells.append(f"{v_min:g} to {v_max:g} m/s: v0 less top {margin:.4g}, c ratio {ratio:.4g}, one sign "
                         f"{'yes' if one_sign else 'no'}, relaxation {relaxation:.4g} s")
        print(f"screen {name} slot {slot}: " + "; ".join(cells))


def ni_quantities(p, v_min, v_max):
    """The quantities of the screen of Ni's model for a vector: the desired speed less the top of the range, the speed
    at which the floor of s* starts to bind, and where the desired speed exceeds the top, the smallest size of c over
    the largest, whether c keeps one sign, the sign of c at the middle of the range, and the largest relaxation time."""
    margin, kink = p[1] - v_max, lib.ni_kink_speed(p)
    if margin <= 0.0:
        return margin, kink, math.nan, False, 0, math.nan
    speeds = np.linspace(v_min, v_max, lib.SCREEN_GRID_POINTS)
    c = lib.ni_c(speeds, p)
    one_sign = bool(np.all(c > 0.0) or np.all(c < 0.0))
    ratio = float(np.min(np.abs(c)) / np.max(np.abs(c)))
    relaxation = float(np.max(lib.ni_relaxation_times(speeds, p)))
    return margin, kink, ratio, one_sign, int(np.sign(c[len(c) // 2])), relaxation


def relaxation_text(t):
    """A relaxation time as printed: "at most 1" for the bound given where no root lies to the right of -1 per
    second."""
    return f"at most {1.0 / lib.NI_ROOT_FLOOR:g}" if t == 1.0 / lib.NI_ROOT_FLOOR else f"{t:.4g}"


def print_ni_screen(name, vectors):
    v_min, v_max = NI_RANGE
    for slot, p in enumerate(vectors):
        margin, kink, ratio, one_sign, sign, relaxation = ni_quantities(p, v_min, v_max)
        kink_text = "none" if kink is None else f"{kink:.4g} m/s"
        speeds = [v for v in lib.PART1_SPEEDS if v < p[1]]
        times = ", ".join(f"{v:g}: {relaxation_text(t)}"
                          for v, t in zip(speeds, lib.ni_relaxation_times(np.array(speeds), p)))
        print(f"screen {name} slot {slot}: {v_min:g} to {v_max:g} m/s: V less top {margin:.4g}, floor binds from "
              f"{kink_text}, c ratio {ratio:.4g}, one sign {'yes' if one_sign else 'no'}, sign of c {sign:+d}, "
              f"relaxation {relaxation_text(relaxation)} s; relaxation by speed of the first part, s: {times}")


def print_ni_tally(name, vectors, tally):
    shares = ", ".join(f"{condition} {count / tally.draws:.4g}" for condition, count in tally.passing.items())
    print(f"{name}: {tally.draws} draws; share passing each condition: {shares}; "
          f"all {tally.screened / tally.draws:.4g}")
    kept = sum(1 for *_, settled in tally.disagreeing if settled)
    print(f"{name}: {len(tally.disagreeing)} vectors met the five conditions of the screen with the root and the "
          f"stepping disagreeing; {kept} of them were kept because the second look settled every disagreement, and "
          f"{len(tally.disagreeing) - kept} were left out; the two are compared at the ends of the range and at the "
          f"speed of the largest relaxation time, and agree where the rates differ by at most "
          f"{lib.NI_ROOT_AGREEMENT:g} of the root's real part, a numerical convention")
    for p, looks, settled in tally.disagreeing:
        print(f"  {'kept' if settled else 'left out'}: {', '.join(f'{x:.9g}' for x in p)}")
        for v, (first, finer, rate, agree, _) in looks:
            print(f"    at {v:.4g} m/s: root {first}, finer root {finer}, rate of the longer run {rate:.6g}, "
                  f"{'agreeing' if agree else 'still disagreeing'} with the finer root")
    signs = [ni_quantities(p, *NI_RANGE)[4] for p in vectors[1:]]
    print(f"{name}: drawn vectors with c positive {signs.count(1)}, negative {signs.count(-1)}")


def rows_of_block(name, names, vectors):
    for slot, vector in enumerate(vectors):
        for index, (parameter, value) in enumerate(zip(names, vector)):
            yield f"{name},{slot},{index},{parameter},{format(value, '.9g')}\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the file of parameter vectors.")
    parser.add_argument("out_file", type=pathlib.Path)
    args = parser.parse_args(argv)
    if args.out_file.exists():
        print(f"refusing to overwrite {args.out_file}", file=sys.stderr)
        return 2
    print(f"numpy {np.__version__}")
    ranges = tuple(screen for *_, screen in BLOCKS if screen is not None)
    chosen, shared = grid_choice(IDM_BOUNDS, ranges)
    if any(v is None for v in chosen.values()):
        print("no vector of the grid passes the screen in some range of speeds", file=sys.stderr)
        return 1
    screened = screened_vectors(chosen, shared, ranges)
    for slot, v in enumerate(screened):
        print(f"idm_screened slot {slot}: " + ", ".join(f"{n} = {x:.9g}" for n, x in zip(IDM_NAMES, v))
              + (" (one vector passes both ranges)" if shared else " (no vector passes both ranges)"))
    lines = ["block,slot,index,name,value\n"]
    for name, code, names, bounds, screen in BLOCKS:
        tally = NiTally()
        try:
            vectors, draws = block_vectors(code, bounds, screen, midpoint(bounds), tally)
        except MissedRoot as missed:
            print(f"{name}: {missed}", file=sys.stderr)
            return 3
        if vectors is None:
            print(f"{name}: fewer than {DRAWN} vectors pass the screen in {MAX_DRAWS} draws", file=sys.stderr)
            return 1
        print(f"{name}: slot 0 and {DRAWN} drawn vectors")
        if names == IDM_NAMES:
            print_screen(name, vectors)
        if names == NI_NAMES:
            print_ni_tally(name, vectors, tally)
            print_ni_screen(name, vectors)
        lines.extend(rows_of_block(name, names, vectors))
    print_screen(SCREENED_BLOCK, screened)
    lines.extend(rows_of_block(SCREENED_BLOCK, IDM_NAMES, screened))
    published = [tuple(to_float32(x) for x in lib.NI_PUBLISHED)]
    print_ni_screen(PUBLISHED_BLOCK, published)
    lines.extend(rows_of_block(PUBLISHED_BLOCK, NI_NAMES, published))
    args.out_file.write_text("".join(lines), newline="\n")
    print(f"wrote {args.out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
