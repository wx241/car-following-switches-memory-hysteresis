"""Tests of the Python side of the test of equilibria and hysteresis, on synthetic inputs only.

Run it from any folder with
    python -I test_rate_test.py SCRATCH_FOLDER [PROGRAM]

PROGRAM is the path of rate_test.exe, by default the one in the folder build next to this folder. SCRATCH_FOLDER must
not exist; the tests build their synthetic vectors, episodes and program outputs in it and leave them there for
inspection. Each test prints PASS or FAIL, and the exit status is the number of tests that failed. No test reads
a recorded trajectory or an output of a run. One test runs the program's mode that writes its constants, which reads no
data.
"""
import csv
import hashlib
import itertools
import json
import math
import pathlib
import re
import subprocess
import sys
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import analyze_rate_test as analysis  # noqa: E402
import rate_test_noisy_leaders as noisy_leaders  # noqa: E402
import rate_test_lib as lib  # noqa: E402
import rate_test_vectors as vectors_script  # noqa: E402

PROGRAM = HERE.parent / "build" / "rate_test.exe"
TESTS = []


def test(function):
    TESTS.append(function)
    return function


def near(a, b, tolerance):
    return abs(a - b) <= tolerance


class Failed(Exception):
    pass


def expect(condition, what):
    if not condition:
        raise Failed(what)


def rows_of(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


BANNED = re.compile(r"\b(holds|fails|passes|verdict)\b", re.IGNORECASE)


def expect_no_banned_words(folder):
    for path in folder.iterdir():
        found = BANNED.search(path.read_text())
        expect(found is None, f"{path.name} prints the word {found.group(0) if found else ''}")


# ---------------------------------------------------------------------------------------------------------------------
# Closed forms, the shoelace, the fit and the intelligent driver model
# ---------------------------------------------------------------------------------------------------------------------

@test
def closed_forms(scratch):
    expect(near(lib.ovm_lag_area(20, 10, 1.0), 197.4, 0.05), "optimal velocity, 10 to 20")
    expect(near(lib.ovm_lag_area(8, 2, 1.0), 71.1, 0.05), "optimal velocity, 2 to 8")
    for (v_max, v_min), want in zip(((20, 10), (8, 2), (20, 12), (20, 14), (20, 16), (20, 18)),
                                    (-29.2, -9.2, -12.7, 0.0, 0.0, 0.0)):
        expect(near(lib.matching_band_area(v_max, v_min), want, 0.05), f"matching band {v_max} {v_min}")
    for (v_max, v_min), want in zip(((20, 10), (8, 2), (20, 12), (20, 14), (20, 16), (20, 18)),
                                    (75, 15, 64, 51, 36, 19)):
        expect(near(lib.coasting_band_area(v_max, v_min), want, 1e-9), f"coasting band {v_max} {v_min}")
    expect(near(lib.laval_leclercq_first_term(20.0), 8.75, 0.005), "Laval and Leclercq's first term")
    expect(near(lib.laval_leclercq_area(20.0, 10.0, 1280.0), 8.7, 0.1), "Laval and Leclercq's area at 1,280 s")


@test
def shoelace_sign(scratch):
    # s is larger while v rises: up at s = 2, down at s = 1, so the closed integral of s dv is 2 - 1 = 1.
    v = [0.0, 1.0, 1.0, 0.0]
    s = [2.0, 2.0, 1.0, 1.0]
    expect(near(lib.loop_area(v, s), 1.0, 1e-12), "the drawn rectangle's area is +1")
    expect(near(lib.loop_area(v[::-1], s[::-1]), -1.0, 1e-12), "reversed, -1")


@test
def fit_on_exact_data(scratch):
    areas = [3.0 + 50.0 / p + 1000.0 / p ** 2 for p in lib.LONGEST_PERIODS]
    a0, a1, a2 = lib.fit_inverse_period(lib.LONGEST_PERIODS, areas)
    expect(near(a0, 3.0, 1e-9) and near(a1, 50.0, 1e-6) and near(a2, 1000.0, 1e-3), f"fit {a0} {a1} {a2}")
    cubic = [3.0 + 50.0 / p + 1000.0 / p ** 2 - 2e5 / p ** 3 for p in lib.LONGEST_PERIODS]
    expect(near(lib.fit_inverse_period(lib.LONGEST_PERIODS, cubic, 4)[0], 3.0, 1e-8),
           "the fourth form is exact to 1/P^3")


@test
def idm_partials_by_differences(scratch):
    p = (26.0, 1.5, 1.2, 1.5, 1.8)
    h = 1e-5
    for v in (3.0, 10.0, 18.0):
        a_s, a_dv, a_v, s_e, s_e_prime = lib.idm_partials(v, p)
        f = lib.idm_acceleration
        expect(near(f(s_e, v, v, p), 0.0, 1e-9), "equilibrium")
        expect(near((f(s_e + h, v, v, p) - f(s_e - h, v, v, p)) / (2 * h), a_s, 1e-6), "a_s")
        expect(near((f(s_e, v, v + h, p) - f(s_e, v, v - h, p)) / (2 * h), a_dv, 1e-6), "a_dv")
        expect(near((f(s_e, v + h, v + h, p) - f(s_e, v - h, v - h, p)) / (2 * h), a_v, 1e-6), "a_v")
        numeric = (lib.idm_equilibrium_spacing(v + h, p) - lib.idm_equilibrium_spacing(v - h, p)) / (2 * h)
        expect(near(numeric, s_e_prime, 1e-5), "s_e'")
        expect(near(a_s * s_e_prime + a_v, 0.0, 1e-9), "a_s s_e' + a_v = 0 on the curve")


@test
def idm_screen(scratch):
    ok, why = lib.idm_screen((22.0, 1.5, 1.5, 1.5, 1.5), 10.0, 20.0)
    expect(not ok and why == "desired speed", "a desired speed of 22 is outside the screen of 10 to 20")
    out = scratch / "vectors.csv"
    expect(vectors_script.main([str(out)]) == 0, "the vectors are written")
    vectors = lib.read_vectors(out)
    drawn = vectors_script.DRAWN
    expect(len(vectors) == len(vectors_script.BLOCKS) * (drawn + 1) + 2,
           f"six blocks of {drawn + 1} slots, the one screened vector and the published values of Ni's model")
    expect(not lib.ni_screen(vectors[("ni_10_20", 0)], 10.0, 20.0)[0], "ni_10_20: slot 0, the midpoint, fails")
    for slot in range(1, drawn + 1):
        expect(lib.ni_screen(vectors[("ni_10_20", slot)], 10.0, 20.0)[0], f"ni_10_20 {slot} is inside its screen")
    expect(vectors[(vectors_script.PUBLISHED_BLOCK, 0)] == tuple(float(np.float32(x)) for x in lib.NI_PUBLISHED),
           "the block ni_published holds the published values")
    for block, (lo, hi) in (("idm_10_20", (10.0, 20.0)), ("idm_2_8", (2.0, 8.0))):
        expect(not lib.idm_screen(vectors[(block, 0)], lo, hi)[0],
               f"{block}: slot 0, the midpoint, is outside its screen")
        for slot in range(1, drawn + 1):
            expect(lib.idm_screen(vectors[(block, slot)], lo, hi)[0], f"{block} {slot} is inside its screen")
    for value, (lo, hi) in zip(vectors[("w99_chaudhari", 3)], vectors_script.W99_BOUNDS):
        expect(np.float32(lo) <= value <= np.float32(hi), "drawn within the box")
    expect(vectors[("w99_sumo", 0)][3] == float(np.float32(-11.0)), "the midpoint of cc3")
    expect(vectors_script.main([str(out)]) == 2, "an existing file is refused")
    ranges = ((10.0, 20.0), (2.0, 8.0))
    chosen, shared = vectors_script.grid_choice(vectors_script.IDM_BOUNDS, ranges)
    grid = list(vectors_script.grid(vectors_script.IDM_BOUNDS))
    expect(len(grid) == 5 ** 5 and grid[0] == vectors_script.midpoint(vectors_script.IDM_BOUNDS),
           "the grid starts at the midpoint and holds 5^5 vectors")
    first = grid.index(chosen[ranges[0]])
    expect(shared and all(not all(lib.idm_screen(v, lo, hi)[0] for lo, hi in ranges) for v in grid[:first]),
           "the chosen vector is the first of the grid inside both screens")
    indices = sorted(itertools.product(range(5), repeat=5), key=lambda ix: (sum((i - 2) ** 2 for i in ix), ix))
    distances = [sum((i - 2) ** 2 for i in ix) for ix in indices]
    expect(distances == sorted(distances) and indices[1] == (1, 2, 2, 2, 2), "the order is outward, ties lexicographic")
    expect(vectors[(vectors_script.SCREENED_BLOCK, 0)] == chosen[ranges[0]]
           and (vectors_script.SCREENED_BLOCK, 1) not in vectors,
           "the block idm_screened holds the chosen vector as its one slot")
    for name, code, _, bounds, screen in vectors_script.BLOCKS:
        drawn_vectors, _ = vectors_script.block_vectors(code, bounds, screen, vectors_script.midpoint(bounds))
        expect(all(vectors[(name, slot)] == v for slot, v in enumerate(drawn_vectors)),
               f"{name}: the printed values read back as the same single-precision numbers")


@test
def descriptions_and_draws(scratch):
    """The vectorized descriptions agree with describe_amplitude run by run, and the fast weighted draws with
    weighted_pair_areas."""
    rng = np.random.default_rng(5)
    amplitudes = np.exp(rng.uniform(-12, 0, size=(400, 5)))
    amplitudes[:5] = [[1.0 / k for k in lib.PART1_KS]] * 5
    # q of 1, 1, 1, 1 and 2, and of 1, 1, 1, 2 and 2: a run in the band and then on the lower edge.
    amplitudes[5] = [1.0 / k for k in lib.PART1_KS[:4]] + [2.0 / 16]
    amplitudes[6] = [1.0, 0.5, 0.25, 0.25, 2.0 / 16]
    level = np.full((400, 5), 1e-4)
    expect(lib.DESCRIPTIONS[lib.describe_amplitudes(amplitudes[5:7], level[5:7])[0]] == "on the divide"
           and lib.DESCRIPTIONS[lib.describe_amplitudes(amplitudes[5:7], level[5:7])[1]] == "on the divide",
           "an exponent of exactly -1/2 lies on the divide")
    codes = lib.describe_amplitudes(amplitudes, level)
    for row, code in zip(amplitudes, codes):
        want = lib.describe_amplitude(dict(zip(lib.PART1_KS, row)), dict(zip(lib.PART1_KS, [1e-4] * 5)))
        expect(lib.DESCRIPTIONS[code] == want, f"{lib.DESCRIPTIONS[code]} against {want}")
    paths = rng.normal(size=(2, 7, 40))
    m = lib.pair_matrix(paths[0], paths[1])
    counts = lib.resample_counts((1, 2, 3), 7)
    expect(np.allclose(lib.weighted_pair_draws(m, counts), lib.weighted_pair_areas(m, counts), rtol=1e-12,
                       atol=1e-12), "the two ways of forming the weighted draws agree")
    expect(np.array_equal(lib.resample_counts((1, 2, 3), 7), counts), "the draws depend on the key alone")


# ---------------------------------------------------------------------------------------------------------------------
# Files of records, written as the program writes them
# ---------------------------------------------------------------------------------------------------------------------

INT_FIELDS = ("job", "start", "memory", "k")
PART1_FLOATS = ("leader_speed", "start_speed", "start_spacing", "end_time", "collided", "steps", "stop_residues",
                "guards", "window_guards", "window_emergency", "window_closing", "window_following", "window_free",
                "window_none", "mean_speed", "mean_leader_speed", "gap_slope", "detrended_spacing_range",
                "speed_range", "dv_range", "final_spacing", "mean_spacing", "spacing_std", "slope_first_half",
                "slope_second_half",
                "spacing_low_first_half", "spacing_high_first_half", "spacing_low_second_half",
                "spacing_high_second_half", "crossings", "periods", "period")
PART2_INTS = ("job", "replicates", "replicates_kept", "replicates_collided")
PART2_FLOATS = ("bins", "area", "mean_path_area", "raw_median_area", "raw_mean_area", "raw_cycles", "scatter_spacing",
                "scatter_speed", "own_std_spacing", "own_range_spacing", "kept_emergency", "kept_closing",
                "kept_following", "kept_free", "kept_none", "kept_guards", "gap_change_per_cycle", "own_period",
                "own_orbit_area", "own_periods")


def layout(ints, floats, permuted=False):
    """(name, type, offset) of every field: the int32 fields first and then the float64 fields, or, permuted, the
    float64 fields in reverse order before the int32 fields."""
    out = []
    if permuted:
        for i, name in enumerate(reversed(floats)):
            out.append((name, "float64", 8 * i))
        base = 8 * len(floats)
        out += [(name, "int32", base + 4 * i) for i, name in enumerate(ints)]
    else:
        out += [(name, "int32", 4 * i) for i, name in enumerate(ints)]
        base = 4 * len(ints)
        out += [(name, "float64", base + 8 * i) for i, name in enumerate(floats)]
    return out


def header_text(kind, record_bytes, records, extra, fields):
    text = (f"rate_test records\nkind {kind}\nheader_bytes 8192\nrecord_bytes {record_bytes}\nrecords {records}\n"
            + extra + "".join(f"field {n} {t} {o} {8 if t == 'float64' else 4}\n" for n, t, o in fields))
    return (text.ljust(8191) + "\n").encode("ascii")


def record_dtype(fields, itemsize, extra=()):
    names = [n for n, _, _ in fields] + [n for n, _, _ in extra]
    formats = [("<i4" if t == "int32" else "<f8") for _, t, _ in fields] + [f for _, f, _ in extra]
    offsets = [o for _, _, o in fields] + [o for _, _, o in extra]
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": itemsize})


def write_records(path, kind, fields, records, extra_text="", extra_fields=()):
    path.write_bytes(header_text(kind, records.dtype.itemsize, len(records), extra_text, fields) + records.tobytes())


def write_csv(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


@test
def record_reader(scratch):
    """The reader follows the header's offsets, and refuses a file whose size disagrees with its header."""
    for permuted in (False, True):
        fields = layout(INT_FIELDS, PART1_FLOATS, permuted)
        dt = record_dtype(fields, 272)
        rec = np.zeros(3, dtype=dt)
        rec["job"], rec["dv_range"], rec["period"] = (7, 8, 9), (0.5, 1.5, 2.5), (30.0, 31.0, 32.0)
        path = scratch / f"r{int(permuted)}.bin"
        write_records(path, "part1_starts", fields, rec)
        info, got = lib.read_records(path, "part1_starts")
        expect(list(got["job"]) == [7, 8, 9] and list(got["dv_range"]) == [0.5, 1.5, 2.5]
               and list(got["period"]) == [30.0, 31.0, 32.0], f"the fields read back, permuted {permuted}")
        del got
    path.write_bytes(path.read_bytes()[:-8])
    try:
        lib.read_records(path, "part1_starts")
        expect(False, "a short file is refused")
    except lib.InputError:
        pass


# ---------------------------------------------------------------------------------------------------------------------
# The synthetic vectors and the first part's outputs
# ---------------------------------------------------------------------------------------------------------------------

W99_SLOTS = range(8)
IDM_SLOTS = {"idm_10_20": range(8), "idm_2_8": range(3), "idm_box": range(3), "idm_screened": range(1)}
IDM_VECTOR = (26.2, 1.55, 1.55, 2.25, 1.5)
NI_SLOTS = {"ni_published": range(1), "ni_10_20": range(8)}


def sumo_vector(slot):
    return (1.75, 1.75 + 0.02 * slot, 4.5 - 0.1 * slot, -11.0, -0.55, 0.9, 10.0, 0.55 + 0.01 * slot, 3.0)


def idm_vector(block, slot):
    return tuple(x * (1.0 + 0.01 * slot) if i else x for i, x in enumerate(IDM_VECTOR))


def ni_vector(block, slot):
    """The published values, and for the drawn block the same with every value but the desired speed scaled a little
    by the slot."""
    if block == "ni_published":
        return lib.NI_PUBLISHED
    return tuple(x if i == 1 else x * (1.0 + 0.01 * slot) for i, x in enumerate(lib.NI_PUBLISHED))


def write_vectors(path):
    rows = []
    for slot in W99_SLOTS:
        rows += [("w99_sumo", slot, i, f"cc{i}", format(np.float32(x), ".9g")) for i, x in enumerate(sumo_vector(slot))]
    for block, slots in IDM_SLOTS.items():
        for slot in slots:
            rows += [(block, slot, i, n, format(np.float32(x), ".9g"))
                     for i, (n, x) in enumerate(zip(vectors_script.IDM_NAMES, idm_vector(block, slot)))]
    for block, slots in NI_SLOTS.items():
        for slot in slots:
            rows += [(block, slot, i, n, format(np.float32(x), ".9g"))
                     for i, (n, x) in enumerate(zip(vectors_script.NI_NAMES, ni_vector(block, slot)))]
    write_csv(path, ("block", "slot", "index", "name", "value"), rows)
    return lib.read_vectors(path)


def part1_jobs():
    jobs = [("ovm", "control", 0, i) for i in range(14)]
    jobs += [("matching_band", "control", 0, i) for i in range(13)]
    jobs += [("idm", b, s, i) for b, slots in IDM_SLOTS.items() for s in slots for i in range(14)]
    jobs += [(a, b, s, i) for a in ("ni", "ni_double") for b, slots in NI_SLOTS.items() for s in slots
             for i in range(14)]
    jobs += [(a, "w99_sumo", s, i) for a in ("w99_sumo", "w99_sumo_memoryless") for s in W99_SLOTS for i in range(13)]
    return jobs


def start_grid(v):
    spacing = np.array([0.5 * (2.0 + v) * 6.0 ** (j / 39.0) for j in range(40)] * 3)
    speed = np.array([v] * 40 + [v + 1.0] * 40 + [max(0.0, v - 1.0)] * 40)
    return spacing, speed


def fill_rest(r, arm, p, v, spacing):
    """A follower at rest at its equilibrium spacing, or for the matching band at its start clipped into the band."""
    if arm == "matching_band":
        lo, hi = 2.0 + v, 2.0 + 1.5 * v
        inside = (np.arange(120) < 40) & (spacing >= lo) & (spacing <= hi)
        final = np.where(inside, spacing, np.clip(spacing, lo, hi))
    elif arm == "ovm":
        final = np.full(120, 2.0 + min(v, 30.0))
    elif arm in ("ni", "ni_double"):
        final = np.full(120, float(lib.ni_equilibrium_spacing(v, p)) - lib.NI_LEADER_LENGTH)
    else:
        final = np.full(120, lib.idm_equilibrium_spacing(v, p))
    r["dv_range"] = 1e-9
    for name in ("final_spacing", "mean_spacing", "spacing_low_first_half", "spacing_high_first_half",
                 "spacing_low_second_half", "spacing_high_second_half"):
        r[name] = np.repeat(final, 5).reshape(-1, 5)


def fill_fast(r, arm, p):
    """A follower that falls back behind a leader at 32 m/s at the code's own rate."""
    v = 30.0 if arm == "ovm" else (p[1] if arm in ("ni", "ni_double") else p[0]) - 0.5
    gaps = (150.0, 350.0)
    rates = []
    for g in gaps:
        if arm == "ovm":
            rates.append(2.0)
        elif arm in ("ni", "ni_double"):
            rates.append(32.0 - lib.ni_settled_speed(g, 32.0, p))
        else:
            star = p[1] + v * p[2] + v * (v - 32.0) / (2.0 * math.sqrt(p[3] * p[4]))
            rates.append(32.0 - p[0] + p[0] * (star / g) ** 2 / 4.0)
    r["mean_speed"], r["gap_slope"] = v, rates[0]
    r["slope_first_half"], r["slope_second_half"] = rates
    r["spacing_low_first_half"], r["spacing_high_first_half"] = 100.0, 200.0
    r["spacing_low_second_half"], r["spacing_high_second_half"] = 300.0, 400.0
    r["dv_range"] = 1e-9


def fill_w99(r, arm, cc, v, spacing, ks):
    r["window_following"] = 1000.0
    if arm == "w99_sumo_memoryless":
        r["dv_range"] = cc[7] / (10.0 * ks)
    else:
        r["dv_range"] = 2.0
        r["window_emergency"] = 50.0
    final = np.repeat(spacing, 5).reshape(-1, 5)
    for name in ("final_spacing", "mean_spacing", "spacing_low_first_half", "spacing_high_first_half",
                 "spacing_low_second_half", "spacing_high_second_half"):
        r[name] = final
    r["period"] = 30.0


def job_records(dt, job, arm, block, slot, i, vectors):
    v = lib.PART1_SPEEDS[i]
    memories = (-1, 1) if arm in analysis.MEMORY_ARMS else (0,)
    spacing, speed = start_grid(v)
    ks = np.array(lib.PART1_KS, dtype=float)
    out = []
    for m in memories:
        r = {name: np.zeros((120, 5)) for name in PART1_FLOATS}
        if arm.startswith("w99"):
            fill_w99(r, arm, vectors[(block, slot)], v, spacing, ks)
        elif i == 13:
            fill_fast(r, arm, vectors.get((block, slot)))
        else:
            fill_rest(r, arm, vectors.get((block, slot)), v, spacing)
        rec = np.zeros(600, dtype=dt)
        rec["job"], rec["memory"], rec["k"] = job, m, np.tile(lib.PART1_KS, 120)
        rec["start"] = np.repeat(np.arange(120), 5)
        for name in PART1_FLOATS:
            rec[name] = np.broadcast_to(r[name], (120, 5)).reshape(-1)
        rec["leader_speed"], rec["start_spacing"], rec["start_speed"] = v, np.repeat(spacing, 5), np.repeat(speed, 5)
        out.append(rec)
    return out


def write_record(folder, vectors, blocks=None):
    """The run's record as the program writes it: the blocks it was restricted to, the kept cycles and the values of
    every vector it read."""
    lines = ["rate_test record", "", "Mode: part", "Replicates: 8", "Kept cycles: 6",
             "Blocks: " + ("every block" if blocks is None else " ".join(blocks)), "Control values:",
             "  ovm: s0=2 T=1 tau=0.4 v_cap=30", "Vectors read:"]
    for (block, slot), values in sorted(vectors.items()):
        if blocks is None or block in blocks:
            lines.append(f"  {block} slot {slot}:" + "".join(f" p{i}={np.float32(x)}" for i, x in enumerate(values)))
    lines += ["Grids:", "  first part: speeds", "Counts:", "  0 jobs"]
    (folder / "rate_test_record.txt").write_text("\n".join(lines) + "\n")


def write_part1(folder, vectors, permuted=False, jobs=None, blocks=None):
    folder.mkdir(parents=True)
    write_record(folder, vectors, blocks)
    fields = layout(INT_FIELDS, PART1_FLOATS, permuted)
    dt = record_dtype(fields, 272)
    rows, pieces, first = [], [], 0
    for job, (arm, block, slot, i) in enumerate(jobs or part1_jobs()):
        recs = job_records(dt, job, arm, block, slot, i, vectors)
        n = sum(len(x) for x in recs)
        rows.append((job, arm, block, slot, i, repr(lib.PART1_SPEEDS[i]), first, n))
        pieces += recs
        first += n
    write_csv(folder / "part1_jobs.csv", ("job", "arm", "block", "slot", "speed_index", "speed", "first_record",
                                          "records"), rows)
    write_records(folder / "part1_starts.bin", "part1_starts", fields, np.concatenate(pieces))


def scratch_vectors(scratch):
    return write_vectors(scratch / "vectors.csv"), scratch / "vectors.csv"


def row_named(rows, start):
    found = [r for r in rows if r["row"].startswith(start)]
    expect(found, f"no row named {start}")
    return found[0]


@test
def part1_analysis(scratch):
    vectors, vectors_file = scratch_vectors(scratch)
    folder, out = scratch / "part1-in", scratch / "part1-out"
    write_part1(folder, vectors)
    expect(analysis.main(["1", str(folder), str(out), "--vectors", str(vectors_file)]) == 0, "the first part runs")
    report = (out / "rate_part1_report.txt").read_text()
    expect(report.splitlines()[2].startswith("Intervals in this report: "), "the count of intervals is at the top")
    rows = rows_of(out / "rate_part1_rows.csv")
    off = row_named(rows, "q at k = 16 over q at k = 1, w99_sumo_memoryless")
    expect(near(float(off["median"]), 1.0, 1e-9) and off["contains_theory"] == "1" and off["contains_rival"] == "0",
           f"without memory q keeps 1: {off}")
    on = row_named(rows, "q at k = 16 over q at k = 1, w99_sumo,")
    expect(near(float(on["median"]), 16.0, 1e-9) and on["contains_theory"] == "1" and on["contains_rival"] == "0",
           f"with memory q grows as k: {on}")
    pair = row_named(rows, "the step ratio with the memory on over the same with it off")
    expect(near(float(pair["median"]), 16.0, 1e-9), "the paired ratio is 16")
    fast = row_named(rows, "rate of the gap in the first half over the code's own rate, idm idm_10_20")
    expect(near(float(fast["median"]), 1.0, 1e-9), "the falling back of idm at 32 m/s is the code's own rate")
    for name in analysis.NI_REST:
        rest = row_named(rows, f"share of the starts {name}, ni, ni_10_20")
        expect(near(float(rest["median"]), 1.0, 1e-12) and rest["contains_theory"] == "1"
               and rest["contains_rival"] == "0", f"Ni's starts all rest, {name}: {rest}")
    ni_fast = row_named(rows, "rate of the gap in the second half over the model's own rate, ni, ni_10_20")
    expect(near(float(ni_fast["median"]), 1.0, 1e-9), "the falling back of ni at 32 m/s is the model's own rate")
    classes = {(r["arm"], r["slot"], r["speed"]): r["class"] for r in rows_of(out / "rate_part1_classes.csv")}
    expect(classes[("ovm", "0", "10.0")] == "single-valued", "the optimal velocity model rests at one spacing")
    expect(classes[("matching_band", "0", "10.0")] == "interval-valued", "the matching band rests over an interval")
    expect(classes[("w99_sumo_memoryless", "1", "10.0")] == "at rest in the limit of the step", "without memory")
    expect(classes[("w99_sumo", "1", "10.0")] == "self-oscillation", "with memory")
    expect(classes[("ovm", "0", "32.0")] == "a gap that still grows", "the control behind 32 m/s")
    report = (out / "rate_part1_report.txt").read_text()
    expect("that collided or do not come to rest by the amplitude at k = 16, which the assumption of attraction "
           "covers: 0." in report, "every start of ni rests")
    expect("  ni_10_20, 10 m/s: 960; 960, 960, 960" in report, "and the 960 starts of its eight vectors pass each test "
           "of rest, speed by speed")
    expect_no_banned_words(out)
    expect(analysis.main(["1", str(folder), str(out), "--vectors", str(vectors_file)]) == 2,
           "existing outputs are refused")
    permuted, out2 = scratch / "part1-permuted", scratch / "part1-permuted-out"
    write_part1(permuted, vectors, permuted=True)
    expect(analysis.main(["1", str(permuted), str(out2), "--vectors", str(vectors_file)]) == 0, "permuted offsets")
    expect((out2 / "rate_part1_rows.csv").read_text() == (out / "rate_part1_rows.csv").read_text(),
           "the same rows from a file whose fields lie at other offsets")


@test
def part1_checks(scratch):
    vectors, vectors_file = scratch_vectors(scratch)
    folder = scratch / "in"
    write_part1(folder, vectors)
    data = bytearray((folder / "part1_starts.bin").read_bytes())
    # A job that never wrote its records leaves zeros in their place.
    info, _ = lib.read_record_header(folder / "part1_starts.bin")
    at = info["header_bytes"] + info["record_bytes"] * 50000
    data[at:at + info["record_bytes"] * 600] = bytes(info["record_bytes"] * 600)
    (folder / "zeroed.bin").write_bytes(bytes(data))
    (folder / "part1_starts.bin").rename(folder / "good.bin")
    (folder / "zeroed.bin").replace(folder / "part1_starts.bin")
    expect(analysis.main(["1", str(folder), str(scratch / "o1"), "--vectors", str(vectors_file)]) == 3,
           "a job without its records stops with 3")
    expect(not (scratch / "o1").exists(), "nothing is written")
    (folder / "part1_starts.bin").write_bytes(bytes(data[:-16]))
    expect(analysis.main(["1", str(folder), str(scratch / "o2"), "--vectors", str(vectors_file)]) == 2,
           "a file shorter than its header says stops with 2")
    (folder / "good.bin").replace(folder / "part1_starts.bin")
    jobs = (folder / "part1_jobs.csv").read_text().splitlines()
    (folder / "part1_jobs.csv").write_text("\n".join(jobs[:-1]) + "\n")
    expect(analysis.main(["1", str(folder), str(scratch / "o3"), "--vectors", str(vectors_file)]) == 3,
           "a missing job stops with 3")


@test
def part1_record(scratch):
    """The run's record ties the file of vectors to the run, and names the blocks a restricted run ran."""
    vectors, vectors_file = scratch_vectors(scratch)
    controls = [j for j in part1_jobs() if j[0] in ("ovm", "matching_band") or j[1] == "idm_screened"]
    folder = scratch / "controls"
    write_part1(folder, vectors, jobs=controls, blocks=["idm_screened"])
    expect(analysis.main(["1", str(folder), str(scratch / "o1"), "--vectors", str(vectors_file)]) == 0,
           "a run restricted to idm_screened is read")
    write_record(folder, vectors)
    expect(analysis.main(["1", str(folder), str(scratch / "o2"), "--vectors", str(vectors_file)]) == 3,
           "the same run with a record of every block lacks blocks")
    (folder / "rate_test_record.txt").unlink()
    expect(analysis.main(["1", str(folder), str(scratch / "o3"), "--vectors", str(vectors_file)]) == 2,
           "a run without its record is refused")
    write_record(folder, vectors, ["idm_screened"])
    text = vectors_file.read_text().replace("idm_screened,0,1,s0,", "idm_screened,0,1,s0,9")
    other = scratch / "other-vectors.csv"
    other.write_text(text)
    expect(analysis.main(["1", str(folder), str(scratch / "o4"), "--vectors", str(other)]) == 2,
           "a file of vectors other than the run's is refused")


# ---------------------------------------------------------------------------------------------------------------------
# The second part's outputs
# ---------------------------------------------------------------------------------------------------------------------

REPLICATES = 8
PART2_VECTORS = ([("ovm", "control", 0), ("matching_band", "control", 0), ("coasting_band", "control", 0),
                  ("laval_leclercq", "control", 0), ("idm", "idm_screened", 0)]
                 + [("idm", "idm_10_20", s) for s in IDM_SLOTS["idm_10_20"]]
                 + [("ni", b, s) for b, slots in NI_SLOTS.items() for s in slots]
                 + [(a, "w99_sumo", s) for a in ("w99_sumo_memoryless", "w99_sumo") for s in W99_SLOTS])


def part2_jobs():
    jobs = []
    for arm, block, slot in PART2_VECTORS:
        for v_max, v_min, p in analysis.cosine_leaders():
            if analysis.runs_at(block, v_max):
                jobs += [(arm, block, slot, "cosine", v_max, v_min, p, k, 0)
                         for k in analysis.cosine_steps(arm, block, p)]
    for arm, block, slot in PART2_VECTORS:
        for v in lib.STEADY_SPEEDS:
            if analysis.steady_runs_at(block, v):
                jobs += [(arm, block, slot, "steady", v, v, p, k, r) for k in lib.PART2_STEPS
                         for r in range(1, lib.STEADY_REPEATS + 1) for p in analysis.LONG]
    return jobs


def target_area(arm, block, slot, kind, v_max, v_min, p, vectors):
    period = lib.PERIODS[p]
    if kind == "steady":
        return 0.0
    if arm == "ovm":
        return lib.ovm_lag_area(v_max, v_min, period)
    if arm == "matching_band":
        return lib.matching_band_area(v_max, v_min)
    if arm == "coasting_band":
        return lib.coasting_band_area(v_max, v_min)
    if arm == "laval_leclercq":
        return lib.laval_leclercq_area(v_max, v_min, period) if p in analysis.LONG else 8.7
    if arm in ("idm", "ni"):
        lag_area = lib.idm_lag_area if arm == "idm" else lib.ni_lag_area
        lag = lag_area(vectors[(block, slot)], v_max, v_min, 1280.0) * 1280.0
        return lag / period + 1e8 / period ** 5
    cc = vectors[(block, slot)]
    if arm == "w99_sumo_memoryless":
        return lib.band_value(cc[1], cc[2], v_max - v_min)
    return 3.0 + 40.0 / period


def pair_values(arm, kind, area, job):
    """Pair areas whose mean is the area; equal for the controls, and spread for the arms of Wiedemann 99."""
    n = REPLICATES * (REPLICATES - 1) // 2
    differ = arm.startswith("w99")
    noise = 0.05 * np.sin(np.arange(n) * 1.7 + job) if differ else np.zeros(n)
    pairs = (area + noise - noise.mean()).astype(np.float32)
    own = area + (0.3 * np.cos(np.arange(REPLICATES) + job) if differ else np.zeros(REPLICATES))
    return pairs, own


def part2_record_dtype():
    fields = layout(PART2_INTS, PART2_FLOATS)
    fixed = 16 + 8 * len(PART2_FLOATS)
    n, m = REPLICATES, REPLICATES * (REPLICATES - 1) // 2
    extra = [(name, ("<f8", (n,)), fixed + 8 * n * i)
             for i, name in enumerate(("own", "pair_sums", "empty_bins", "replicate_collided"))]
    extra.append(("pairs", ("<f4", (m,)), fixed + 32 * n))
    return fields, record_dtype(fields, (fixed + 32 * n + 4 * m + 7) // 8 * 8, extra)


def write_part2(folder, vectors, change=None, area_of=target_area):
    folder.mkdir(parents=True)
    write_record(folder, vectors)
    fields, dt = part2_record_dtype()
    jobs = part2_jobs()
    rec = np.zeros(len(jobs), dtype=dt)
    rows = []
    for j, (arm, block, slot, kind, v_max, v_min, p, k, repeat) in enumerate(jobs):
        area = area_of(arm, block, slot, kind, v_max, v_min, p, vectors)
        pairs, own = pair_values(arm, kind, area, j)
        r = rec[j:j + 1]
        r["job"], r["replicates"], r["replicates_kept"] = j, REPLICATES, REPLICATES
        r["bins"] = lib.bins_for(lib.PERIODS[p], k)
        r["area"] = float(np.mean(pairs.astype(np.float64)))
        r["pairs"], r["own"] = pairs, own
        r["raw_mean_area"] = r["raw_median_area"] = area
        r["scatter_spacing"] = 1.0
        r["own_range_spacing"] = 2.0 if arm.startswith("w99") else 1e-6
        r["own_period"], r["own_orbit_area"] = 30.0, 1.0
        r["kept_following"] = 1000.0
        rows.append((j, arm, block, slot, kind, repr(v_max), repr(v_min), p, repr(lib.PERIODS[p]), k, repeat, j))
    if change:
        change(rec, rows)
    write_csv(folder / "part2_jobs.csv", ("job", "arm", "block", "slot", "kind", "v_max", "v_min", "period_index",
                                          "period", "k", "repeat", "record"), rows)
    write_records(folder / "part2_loops.bin", "part2_loops", fields, rec,
                  f"replicates {REPLICATES}\npairs {REPLICATES * (REPLICATES - 1) // 2}\n")


@test
def pair_matrix_round_trip(scratch):
    fields, dt = part2_record_dtype()
    rng = np.random.default_rng(3)
    m = lib.pair_matrix(rng.normal(size=(REPLICATES, 30)), rng.normal(size=(REPLICATES, 30)))
    rec = np.zeros(1, dtype=dt)
    rec["replicates"], rec["replicates_kept"] = REPLICATES, REPLICATES
    rec["own"] = np.diag(m)
    rec["pairs"] = m[np.triu_indices(REPLICATES, 1)].astype(np.float32)
    path = scratch / "loops.bin"
    pairs = REPLICATES * (REPLICATES - 1) // 2
    write_records(path, "part2_loops", fields, rec, f"replicates {REPLICATES}\npairs {pairs}\n")
    _, got = lib.read_loops(path)
    back = lib.pair_matrix_of(got[0])
    expect(np.allclose(back, m, atol=1e-6), "the matrix of pair areas reads back from the record")
    expect(near(lib.area_from_pairs(back), lib.area_from_pairs(m), 1e-6), "and so does the area")


def part2_setup(scratch):
    vectors, vectors_file = scratch_vectors(scratch)
    write_part1(scratch / "part1-in", vectors)
    return vectors, vectors_file


def part2_args(folder, out, vectors_file, scratch):
    return ["2", str(folder), str(out), "--vectors", str(vectors_file), "--part1", str(scratch / "part1-in")]


COLLIDED = ("w99_sumo", "w99_sumo", 2, "cosine", repr(20.0), repr(10.0), 10, 16)


def collide(rec, rows):
    """One leader of one vector at which the last replicate collided: its own area is not a number, its empty bins
    are not counted, and the pairs of the kept replicates are followed by not-a-number."""
    j = next(r[0] for r in rows if (r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[9]) == COLLIDED)
    kept = REPLICATES - 1
    rec["replicates_kept"][j], rec["replicates_collided"][j] = kept, 1
    rec["replicate_collided"][j, -1], rec["own"][j, -1], rec["empty_bins"][j, -1] = 1.0, math.nan, 7.0
    rec["pairs"][j, kept * (kept - 1) // 2:] = math.nan
    rec["area"][j] = float(np.mean(rec["pairs"][j, :kept * (kept - 1) // 2].astype(np.float64)))


@test
def part2_analysis(scratch):
    vectors, vectors_file = part2_setup(scratch)
    folder, out = scratch / "part2-in", scratch / "part2-out"
    write_part2(folder, vectors, collide)
    expect(analysis.main(["2", str(folder), str(out), "--vectors", str(vectors_file)]) == 2,
           "the second part refuses to start without the first part's folder")
    expect(analysis.main(part2_args(folder, out, vectors_file, scratch)) == 0, "the second part runs")
    rows = rows_of(out / "rate_part2_rows.csv")
    r = row_named(rows, "R at k = 64, D = 10 m/s")
    expect(r["contains_theory"] == "1" and r["contains_rival"] == "0", f"R of the band is 1: {r}")
    lag = row_named(rows, "A0 of idm over its area at 1,280 s, idm_10_20")
    expect(lag["contains_theory"] == "1" and lag["contains_rival"] == "0", f"the loop of lag vanishes: {lag}")
    ni = row_named(rows, "A0 of ni over its area at 1,280 s, ni_10_20, 10 to 20 m/s, k = 16")
    expect(ni["contains_theory"] == "1" and ni["contains_rival"] == "0", f"the loop of lag of ni vanishes: {ni}")
    ni_a1 = row_named(rows, "A1 of ni over its lag integral times P, ni_10_20, 10 to 20 m/s, k = 16")
    expect(near(float(ni_a1["median"]), 1.0, 1e-2), f"its first term is the lag integral: {ni_a1}")
    coasting = [x for x in rows if x["row"].startswith("control coasting_band,")]
    expect(coasting and all(x["contains_theory"] == "1" for x in coasting), "the coasting band's A0 is its closed form")
    fits = rows_of(out / "rate_part2_fits.csv")
    identical = {(f["arm"], f["kind"], f["k"]): f["identical"] for f in fits if f["slot"] == "1" or f["block"] in
                 ("control", "idm_screened")}
    expect(identical[("ovm", "cosine", "16")] == "1" and identical[("w99_sumo", "cosine", "16")] == "0"
           and identical[("ovm", "cosine", "64")] == "1"
           and identical[("w99_sumo_memoryless", "cosine", "64")] == "0", "the rule of identical replicates")
    line = row_named(rows, "the size at which the line of A0 against D crosses zero")
    expect(line["contains_theory"] == "1" and line["contains_rival"] == "0",
           f"the band's loop starts at cc2/cc1: {line}")
    readings = {(x["arm"], x["slot"]): x["reading"] for x in rows_of(out / "rate_part2_readings.csv")}
    expect(readings[("ovm", "0")] == lib.READING_NONE_SEEN, f"the optimal velocity model: {readings[('ovm', '0')]}")
    expect(readings[("matching_band", "0")] == lib.READING_MATCHING, "the matching band")
    expect(readings[("coasting_band", "0")] == lib.READING_COASTING, "the coasting band")
    expect(readings[("laval_leclercq", "0")] == lib.READING_CYCLE,
           f"Laval and Leclercq's model, its change less the quadrature's: {readings[('laval_leclercq', '0')]}")
    expect(readings[("w99_sumo", "1")] == lib.READING_CYCLE, f"a constant A0: {readings[('w99_sumo', '1')]}")
    expect(readings[("w99_sumo", "2")] == lib.READING_UNKNOWN, "a vector with a lost fit reads as unknown")
    lost = [f for f in fits if (f["arm"], f["slot"], f["kind"], f["v_min"], f["k"]) ==
            ("w99_sumo", "2", "cosine", "10.0", "16")]
    expect(len(lost) == 1 and lost[0]["lost"] == "1" and lost[0]["collided"] == "1",
           f"a leader with a collided replicate loses its fit and counts it: {lost}")
    a0 = row_named(rows, "A0 of w99_sumo, D = 10 m/s, k = 16")
    expect(a0["vectors"] == "7" and a0["entering"] == "6", f"the vector with a lost fit is left out: {a0}")
    report = (out / "rate_part2_report.txt").read_text()
    expect("shares over its cases: not given" in report, "without the check's files the shares are not given")
    expect_no_banned_words(out)
    files = []
    for form, low in (("continuous", 0.95), ("exact", 0.97)):
        path = scratch / f"shares-{form}.json"
        path.write_text(json.dumps({"form": form, "repeats": 5, "span": analysis.SYNTHETIC_SPAN,
                                    "interval": analysis.SYNTHETIC_INTERVAL, "cases": {},
                                    "range": {"contains": [low, 0.99], "above": [0.0, 0.03], "below": [0.0, 0.02]},
                                    "none_seen": 0.81}))
        files.append(path)
    given = part2_args(folder, scratch / "part2-out-shares", vectors_file, scratch)
    expect(analysis.main(given + ["--synthetic", str(files[0]), "--synthetic-exact", str(files[1])]) == 0,
           "the second part runs with the check's files")
    report = (scratch / "part2-out-shares" / "rate_part2_report.txt").read_text()
    expect("contains 0.9500 to 0.9900" in report and "on the exact binning, contains 0.9700 to 0.9900" in report
           and "0.810 of the vectors without one" in report, "the shares of both files are printed")
    swapped = part2_args(folder, scratch / "part2-out-swapped", vectors_file, scratch)
    expect(analysis.main(swapped + ["--synthetic", str(files[1])]) == 2, "a file of the other form is refused")


@test
def part2_pair_of_controls(scratch):
    """A coasting band without a loop: its interval contains its rival's value, and no reading is made."""
    vectors, vectors_file = part2_setup(scratch)

    def flat_coasting(arm, *rest):
        return 0.0 if arm == "coasting_band" else target_area(arm, *rest)

    folder, out = scratch / "in", scratch / "out"
    write_part2(folder, vectors, area_of=flat_coasting)
    expect(analysis.main(part2_args(folder, out, vectors_file, scratch)) == 0, "the second part runs")
    readings = {x["reading"] for x in rows_of(out / "rate_part2_readings.csv")}
    expect(readings == {analysis.NOT_MADE}, f"no reading is made: {readings}")


@test
def part2_checks(scratch):
    vectors, vectors_file = part2_setup(scratch)

    def bins(rec, rows):
        rec["bins"][10] += 1.0

    def empty(rec, rows):
        rec["empty_bins"][20, 1] = 3.0

    def unwritten(rec, rows):
        rec[30] = np.zeros(1, dtype=rec.dtype)[0]

    def missing(rec, rows):
        rows.pop()

    for name, change in (("bins", bins), ("empty", empty), ("unwritten", unwritten)):
        folder = scratch / f"{name}-in"
        write_part2(folder, vectors, change)
        expect(analysis.main(part2_args(folder, scratch / f"{name}-out", vectors_file, scratch)) == 3,
               f"{name}: stops with 3")
    folder = scratch / "missing-in"
    write_part2(folder, vectors, missing)
    expect(analysis.main(part2_args(folder, scratch / "missing-out", vectors_file, scratch)) == 3,
           "a job missing from the list stops with 3")


# ---------------------------------------------------------------------------------------------------------------------
# Episodes and the third part
# ---------------------------------------------------------------------------------------------------------------------

def write_episode(path, episode_id, frames, follower, leader, run, version=1, rate=10, lengths=(5.0, 5.0)):
    head = np.zeros(1, dtype=lib.EPISODE_HEADER)
    head["episode_id"], head["follower_id"], head["leader_id"], head["lane"] = episode_id, follower, leader, run
    head["L_leader"], head["L_follower"] = lengths
    if version == 1:
        head["n_frames"] = frames.size
        path.write_bytes(head.tobytes() + frames.tobytes())
        return
    head["n_frames"] = lib.VERSION_2_MARKER
    ext = np.array([(version, frames.size, rate)], dtype=lib.EPISODE_EXTENSION)
    path.write_bytes(head.tobytes() + ext.tobytes() + frames.tobytes())


def episode_frames(v_l, v, gap, dt=0.1, start=0, x0=0.0):
    f = np.zeros(v.size, dtype=lib.FRAME)
    f["frame_id"] = np.arange(start, start + v.size)
    f["v_follower"], f["v_leader"], f["s_obs"] = v, v_l, gap
    f["x_follower"] = x0 + np.concatenate([[0.0], np.cumsum(v[:-1]) * dt])
    f["x_leader"] = f["x_follower"] + gap + 5.0
    f["dv_obs"] = v - v_l
    return f


@test
def episode_versions(scratch):
    folder = scratch / "episodes"
    folder.mkdir()
    f = episode_frames(np.full(30, 4.0), np.full(30, 4.0), np.full(30, 9.0))
    write_episode(folder / "episode_0001.bin", 1, f, 1, 2, 3)
    write_episode(folder / "episode_0002.bin", 2, f, 1, 2, 3, version=2, rate=10)
    write_episode(folder / "episode_0003.bin", 3, f, 1, 2, 3, version=2, rate=25)
    write_episode(folder / "episode_0004.bin", 4, f, 1, 2, 3, version=3, rate=10)
    one, two = analysis.read_test_episode(folder, 1), analysis.read_test_episode(folder, 2)
    expect(one["version"] == 1 and two["version"] == 2 and two["header"]["n_frames"] == 30
           and np.array_equal(one["frames"], two["frames"]), "both versions read the same frames")
    for e, word in ((3, "25 frames per second"), (4, "version 3")):
        try:
            analysis.read_test_episode(folder, e)
            expect(False, f"episode {e} is refused")
        except lib.InputError as exc:
            expect(word in str(exc), f"the refusal names {word}: {exc}")


@test
def smoothing_and_cycles(scratch):
    t = np.arange(1201) * 0.1
    v = 4.0 + 2.0 * np.cos(2.0 * math.pi * t / 30.0)
    smoothed = analysis.centred_average(v, 11)
    expect(np.isnan(smoothed[:5]).all() and np.isnan(smoothed[-5:]).all() and not np.isnan(smoothed[5:-5]).any(),
           "the first and last 5 frames are unused")
    expect(near(analysis.centred_average(np.arange(20.0), 11)[10], 10.0, 1e-12), "a centred average")
    cycles = analysis.cycles_of(smoothed, 10)
    expect([(i, j) for i, j, _ in cycles] == [(300, 600), (600, 900)], f"cycles {cycles}")
    expect(analysis.cycles_of(np.full(400, 3.0), 10) == [], "a flat leader has no cycle")
    shallow = 4.0 + 0.2 * np.cos(2.0 * math.pi * t / 30.0)
    expect(analysis.cycles_of(analysis.centred_average(shallow, 11), 10) == [], "a dip under 0.5 m/s is not a cycle")
    x = 3.0 * t + 0.1 * t ** 2 - 0.001 * t ** 3
    expect(np.nanmax(np.abs(analysis.residual_series(x, 10))) < 1e-9, "a cubic leaves no residual")


@test
def noise_donors_and_seeds(scratch):
    donors = [np.concatenate([np.full(25, np.nan), np.random.default_rng(i).normal(size=200), np.full(25, np.nan)])
              for i in range(3)]
    keys = [(1, 5, 11, "idm", "idm_2_8", 3), (1, 5, 12, "idm", "idm_2_8", 3)]
    first = [analysis.resampled_noise(donors, 120, 50, np.random.Generator(np.random.PCG64(analysis.noise_seed(*k))))
             for k in keys]
    rng = np.random.Generator(np.random.PCG64(analysis.noise_seed(*keys[0])))
    again = analysis.resampled_noise(donors, 120, 50, rng)
    expect(np.array_equal(first[0], again), "the noise depends on its key alone")
    expect(not np.array_equal(first[0], first[1]), "two segments of one follower get different noise")
    episodes = {e: {"run": "1", "header": {"lane": 1, "follower_id": car}} for e, car in ((1, 7), (2, 7), (3, 8),
                                                                                         (4, 9))}
    episodes[5] = {"run": "2", "header": {"lane": 2, "follower_id": 8}}
    series = {e: {"residual": np.full(3, float(e))} for e in episodes}
    got = sorted(float(r[0]) for r in analysis.donors_of(1, episodes, series))
    expect(got == [3.0, 4.0], f"the donors are the other followers of the same run: {got}")


@test
def noise_joints(scratch):
    """Blocks of a smooth residual joined with a fade keep its derivative; joined end to end they do not."""
    t = np.arange(2000) * 0.1
    donor = 0.1 * np.sin(2.0 * math.pi * t / 3.0)
    own = np.mean(np.diff(donor) ** 2)
    ratios = []
    for fade in (10, 0):
        rng = np.random.default_rng(7)
        noise = analysis.resampled_noise([donor], 1500, 50, rng, fade)
        ratios.append(np.mean(np.diff(noise) ** 2) / own)
    expect(ratios[0] < 1.2 and ratios[1] > 1.5 * ratios[0], f"the joints with and without a fade: {ratios}")


@test
def fit_over_cycles(scratch):
    """The terms of a cosine cycle, and the fit over cycles of a made coasting loop, have known answers."""
    rate, period, r = 10, 30.0, 2.0
    t = np.arange(int(3 * period * rate) + 1) / rate
    v = 5.0 + r * np.cos(2.0 * math.pi * t / period)
    lag, band, _, _ = analysis.cycle_terms(v, 0, int(period * rate), rate)
    expect(near(lag, 2.0 * math.pi ** 2 * r ** 2 / period, 1e-3), f"the lag term of a cosine: {lag}")
    expect(near(band, (5.0 + r) ** 2 - (5.0 - r) ** 2, 1e-9), f"the band term of a cosine: {band}")
    rng = np.random.default_rng(2)
    terms = [(rng.uniform(0.1, 1.0), rng.uniform(5.0, 50.0), rng.uniform(0.1, 1.0), rng.uniform(1.0, 9.0))
             for _ in range(12)]
    cycles = {0: [{"run": "1", "depth": 2.0, "terms": x, "area": 0.25 * x[1], "duration": 20.0} for x in terms]}
    replays = [(0, [(0.25 * x[1] + 0.4 * x[0], 0.0, 0.0, 0.0) for x in terms], False)]
    jobs = {"episode": np.array([0]), "arm": np.array(["coasting_band"]), "block": np.array(["control"]),
            "slot": np.array([0])}
    rows = analysis.part_fits(cycles, replays, jobs, {}, 1.0, False)
    recorded = [x for x in rows if x[3] == "recorded"][0]
    coasting = [x for x in rows if x[3] == "coasting_band"][0]
    expect(near(recorded[8], 0.25, 1e-9) and near(recorded[7], 0.0, 1e-9) and near(recorded[9], 0.0, 1e-9),
           f"a made coasting loop has a band term of 0.25 s: {recorded}")
    expect(near(coasting[7], 0.4, 1e-9) and near(coasting[8], 0.25, 1e-9), f"and a lag term of its own: {coasting}")
    expect(not [x for x in rows if x[3].startswith("recorded, less")], "a run without an estimate is not corrected")


def write_part3(folder, name="part3"):
    episodes = folder / "episodes"
    episodes.mkdir(parents=True)
    t = np.arange(468) * 0.1
    jobs, frames, flags, first = [], [], [], 0
    for e in range(4):
        follower = 10 + e // 2
        v_l = 4.0 + 2.0 * np.cos(2.0 * math.pi * (t - 3.0 * e) / 15.0)
        v = 4.0 + 2.0 * np.cos(2.0 * math.pi * (t - 3.0 * e - 1.0) / 15.0)
        gap = 8.0 + 1.5 * np.sin(2.0 * math.pi * (t - 3.0 * e) / 15.0) + 0.05 * np.sin(1.3 * t + e)
        f = episode_frames(v_l, v, gap.astype(np.float32))
        write_episode(episodes / f"episode_{e:04d}.bin", e, f, follower, 20 + e, 1)
        for arm, block, slot in [("ovm", "control", 0), ("coasting_band", "control", 0)] + [
                ("idm", "idm_2_8", s) for s in range(2)]:
            job = len(jobs)
            jobs.append((job, e, 1, follower, 20 + e, arm, block, slot, first, t.size))
            pair = np.zeros(t.size, dtype=[("speed", "<f4"), ("gap", "<f4")])
            pair["speed"], pair["gap"] = f["v_follower"], f["s_obs"] + 0.1 * slot
            frames.append(pair)
            flags.append((job, 1 if (e == 3 and slot == 1) else 0, 0, 0, 0))
            first += t.size
    write_csv(folder / f"{name}_jobs.csv", ("job", "episode", "run", "follower", "leader", "arm", "block", "slot",
                                            "first_record", "frames"), jobs)
    write_csv(folder / f"{name}_flags.csv", ("job", "collided", "gap_exceeded", "clamped_start", "emergency_steps"),
              flags)
    data = np.concatenate(frames)
    fields = [("speed", "float32", 0), ("gap", "float32", 4)]
    table = [(e, 10 + e // 2, 20 + e, "jiang", "platoon-25", "AB"[e // 2], 1) for e in range(4)]
    write_csv(episodes / "episodes.csv", ("episode_id", "follower_id", "leader_id", "experiment", "set", "run",
                                          "pass_number"), table)
    write_records(folder / f"{name}_replays.bin", f"{name}_replays.bin", fields, data)
    return episodes


@test
def part3_analysis(scratch):
    folder = scratch / "part3-in"
    episodes = write_part3(folder)
    out = scratch / "part3-out"
    expect(analysis.main(["3", str(folder), str(out), "--episodes", str(episodes)]) == 0, "the third part runs")
    cycles = rows_of(out / "rate_part3_cycles.csv")
    expect(len(cycles) >= 4, f"cycles found: {len(cycles)}")
    replays = rows_of(out / "rate_part3_replays.csv")
    same = [r for r in replays if r["arm"] == "idm" and r["slot"] == "0"]
    expect(same and all(abs(float(r["recorded_less_replayed"])) < 1e-3 for r in same),
           "a replay equal to the record differs by nothing")
    left = [r for r in replays if r["episode"] == "3" and r["arm"] == "idm" and r["slot"] == "1"]
    expect(left and all(r["area"] == "" for r in left), "a replay that collided is left out")
    expect(all(r["noisy_area"] != "" and r["own_noise_area"] != "" for r in same),
           "noise from the other followers of the run, and the control from the replay's own residuals")
    expect_no_banned_words(out)
    jobs = (folder / "part3_jobs.csv").read_text().replace(",1,10,20,", ",2,10,20,", 1)
    (folder / "part3_jobs.csv").write_text(jobs)
    expect(analysis.main(["3", str(folder), str(scratch / "o"), "--episodes", str(episodes)]) == 3,
           "a job whose run differs from its episode's header stops with 3")


@test
def noisy_leaders_are_written(scratch):
    """The copies with a noisy leader keep the header and the follower, take their noise from the other followers of
    the run, recorded or replayed, add the noise's difference to the leader's recorded speed, form
    the spacing from the noisy position, and do not depend on the run."""
    folder = scratch / "part3-in"
    episodes = write_part3(folder)
    ids = scratch / "ids.txt"
    ids.write_text("0\n1\n2\n3\n")
    out, again, own = scratch / "noisy", scratch / "noisy-again", scratch / "control"
    expect(noisy_leaders.main([str(episodes), str(ids), str(out), "--source", "donors"]) == 0, "the copies are written")
    expect(noisy_leaders.main([str(episodes), str(ids), str(again), "--source", "donors"]) == 0, "and written again")
    expect(noisy_leaders.main([str(episodes), str(ids), str(own), "--source", "replayed"]) == 2,
           "the control needs the replays")
    expect(noisy_leaders.main([str(episodes), str(ids), str(own), "--source", "replayed", "--replays",
                               str(folder)]) == 0, "and the control is written from them")
    expect(noisy_leaders.main([str(episodes), str(ids), str(out), "--source", "donors"]) == 3,
           "an output folder that exists is refused")
    rows = rows_of(out / noisy_leaders.TABLE)
    expect([r["donors"] for r in rows] == ["2", "2", "2", "2"], f"the donors leave out the follower: {rows}")
    expect([r["donors"] for r in rows_of(own / noisy_leaders.TABLE)] == ["2"] * 4, "the control has the same donors")
    read = {e: (lib.episode_path(episodes, e), *lib.read_episode(lib.episode_path(episodes, e))) for e in range(4)}
    positions = noisy_leaders.replayed_positions(folder, read)
    expect(all(np.allclose(positions[e], read[e][2]["x_follower"], atol=1e-3) for e in range(4)),
           "the replayed positions of a replay whose gap is the recorded one are the recorded follower's")
    for e in range(4):
        name = f"episode_{e:04d}.bin"
        expect((out / name).read_bytes() == (again / name).read_bytes(), "the noise depends on its key alone")
        expect((out / name).read_bytes() != (own / name).read_bytes(), "the two sources give different noise")
        h0, f0, rate, _ = lib.read_episode(episodes / name)
        h1, f1, _, _ = lib.read_episode(out / name)
        expect(h0 == h1 and np.array_equal(f0["frame_id"], f1["frame_id"]) and np.array_equal(
            f0["x_follower"], f1["x_follower"]) and np.array_equal(f0["v_follower"], f1["v_follower"]),
            "the header and the follower are kept")
        noise = f1["x_leader"].astype(float) - f0["x_leader"].astype(float)
        expect(float(np.sqrt(np.mean(noise ** 2))) > 1e-4, "noise is added to the leader's position")
        expect(np.allclose(f1["v_leader"] - f0["v_leader"], np.gradient(noise, 1.0 / rate), atol=1e-3),
               "the leader's speed is its recorded speed plus the central difference of the noise")
        expect(np.allclose(f1["s_obs"], f1["x_leader"] - f1["x_follower"] - h1["L_leader"], atol=1e-3)
               and np.allclose(f1["dv_obs"], f1["v_follower"] - f1["v_leader"], atol=1e-5),
               "the spacing and the difference of speeds follow the noisy leader")
    frames = lib.read_episode(episodes / "episode_0000.bin")[1]
    header = lib.read_episode(episodes / "episode_0000.bin")[0]
    same = noisy_leaders.noisy_frames(frames, header, 10, np.zeros(frames.size))
    expect(np.array_equal(same["x_leader"], frames["x_leader"]) and np.array_equal(same["v_leader"],
                                                                                  frames["v_leader"]),
           "a copy with no noise is the episode itself")


def noisy_folders(scratch, folder, shift=0.0, wave=0.0):
    """Replays behind copies of the episodes that equal the recorded replays, with the gap moved by shift and by a
    wave of the given size in quadrature with the cycles, and the tables of their copies, for both sources."""
    out = []
    for name, source in (("noisy", "donors"), ("control", "replayed")):
        replays = scratch / f"{name}-in"
        copies = write_part3(replays)
        _, records = lib.read_records(replays / "part3_replays.bin", "part3_replays.bin")
        moved = np.array(records).copy()
        # The records are mapped from the file, which is written again only once the mapping is released.
        del records
        t = np.tile(np.arange(468) * 0.1, len(moved) // 468)
        wave_gap = (wave * np.cos(2.0 * math.pi * t / 15.0)).astype(np.float32)
        moved["gap"] = moved["gap"] + np.float32(shift) + wave_gap
        write_records(replays / "part3_replays.bin", "part3_replays.bin", [("speed", "float32", 0),
                                                                           ("gap", "float32", 4)], moved)
        rows = [(e, 1, 20 + e, source, 2, "0.01", hashlib.sha256(lib.episode_path(copies, e).read_bytes()).hexdigest())
                for e in range(4)]
        write_csv(copies / noisy_leaders.TABLE, noisy_leaders.TABLE_COLUMNS, rows)
        out += [f"--{name}-replays", str(replays), f"--{name}-episodes", str(copies)]
    return out


def known_differences(folder, episodes, noisy):
    """The median over the replays of ovm and their cycles of depth at least 1 m/s of the area behind the copies less
    the area behind the recorded leaders, per second of cycle, formed here from the files with the analysis's own
    functions of smoothing, cycles and area, so that the test checks which replays, cycles and rows are compared, the
    order of the subtraction, the unit and the median, and not those functions, which other tests check."""
    _, rec = lib.read_records(folder / "part3_replays.bin", "part3_replays.bin")
    _, moved = lib.read_records(noisy / "part3_replays.bin", "part3_replays.bin")
    jobs = lib.read_columns(folder / "part3_jobs.csv", ints=("episode", "first_record", "frames", "slot"),
                            texts=("arm",))
    values = []
    for e, arm, first, n in zip(jobs["episode"], jobs["arm"], jobs["first_record"], jobs["frames"]):
        if str(arm) != "ovm":
            continue
        ep = analysis.read_test_episode(episodes, int(e))
        ep["run"] = str(ep["header"]["lane"])
        series = analysis.recorded_series(ep)
        smooth = analysis.frames_of(analysis.SMOOTH_SECONDS, ep["rate"])
        pieces = [(analysis.centred_average(np.asarray(x[first:first + n]["speed"], dtype=float), smooth),
                   analysis.centred_average(np.asarray(x[first:first + n]["gap"], dtype=float), smooth))
                  for x in (rec, moved)]
        for c in analysis.episode_cycles(int(e), ep, series):
            if c["depth"] >= 1.0:
                a = [analysis.path_area(v, g, c["start"], c["end"])[0] for v, g in pieces]
                values.append((a[1] - a[0]) / c["duration"])
    return float(np.median(values))


@test
def part3_behind_noisy_leaders(scratch):
    """Replays behind the noisy leaders equal to those behind the recorded leaders differ by nothing, and so do replays
    whose gap is larger by a constant, since a constant shift of the gap encloses no area; jobs that differ, or a copy
    whose checksum is not its table's, stop the analysis; an episode written unchanged is left out and counted."""
    folder = scratch / "part3-in"
    episodes = write_part3(folder)
    for shift, label in ((0.0, "equal"), (0.7, "shifted")):
        work = scratch / label
        work.mkdir()
        args = ["3", str(folder), str(work / "out"), "--episodes", str(episodes), *noisy_folders(work, folder, shift)]
        expect(analysis.main(args) == 0, f"the third part runs with the {label} replays")
        rows = rows_of(work / "out" / "rate_part3_leader_noise.csv")
        compared = [r for r in rows if int(r["cycles"]) > 0]
        expect(compared and all(abs(float(r["median_difference_per_second"])) < 1e-6 for r in compared),
               f"{label} replays differ by nothing: {compared[:2]}")
        depths = {float(r["depth"]) for r in rows}
        expect({r["source"] for r in rows} == {"noisy", "control"} and depths == {0.5, 1.0, 2.0},
               "both sources and every depth")
        expect(any(r["arm"] == "idm" and r["collided"] == "1" for r in rows), "the replay that collided is counted")
    report = (scratch / "equal" / "out" / "rate_part3_report.txt").read_text(encoding="utf-8")
    expect("is a reading and is subtracted from nothing" in report, "the report says what the number is")
    expect_no_banned_words(scratch / "equal" / "out")
    work = scratch / "known"
    work.mkdir()
    extra = noisy_folders(work, folder, wave=0.5)
    expect(analysis.main(["3", str(folder), str(work / "out"), "--episodes", str(episodes), *extra]) == 0,
           "the third part runs with replays whose gap carries a wave")
    rows = [r for r in rows_of(work / "out" / "rate_part3_leader_noise.csv") if r["source"] == "noisy"
            and r["arm"] == "ovm" and float(r["depth"]) == 1.0 and r["kept_over_limit"] == "0"]
    expected = known_differences(folder, episodes, pathlib.Path(extra[1]))
    expect(len(rows) == 1 and abs(float(rows[0]["median_difference_per_second"]) - expected) < 1e-9 and
           abs(expected) > 1e-3, f"a known difference is found with its sign: {rows} against {expected}")
    work = scratch / "unchanged"
    work.mkdir()
    extra = noisy_folders(work, folder)
    table = pathlib.Path(extra[3]) / noisy_leaders.TABLE
    table.write_text(table.read_text().replace(",2,0.01,", ",0,none,", 1))
    expect(analysis.main(["3", str(folder), str(work / "out"), "--episodes", str(episodes), *extra]) == 0,
           "an episode without a donor does not stop the analysis")
    rows = rows_of(work / "out" / "rate_part3_leader_noise.csv")
    expect(any(r["source"] == "noisy" and int(r["unchanged"]) > 0 for r in rows), "and is left out and counted")
    work = scratch / "jobs"
    work.mkdir()
    extra = noisy_folders(work, folder)
    jobs = pathlib.Path(extra[1]) / "part3_jobs.csv"
    jobs.write_text(jobs.read_text().replace(",ovm,control,0,", ",ovm,control,1,", 1))
    expect(analysis.main(["3", str(folder), str(work / "out"), "--episodes", str(episodes), *extra]) == 3,
           "replays behind the noisy leaders with other jobs stop with 3")
    work = scratch / "checksum"
    work.mkdir()
    extra = noisy_folders(work, folder)
    copy = lib.episode_path(extra[3], 0)
    copy.write_bytes(copy.read_bytes()[:-4] + b"\0\0\0\0")
    expect(analysis.main(["3", str(folder), str(work / "out"), "--episodes", str(episodes), *extra]) in (2, 3),
           "a copy whose checksum is not its table's stops the analysis")


# ---------------------------------------------------------------------------------------------------------------------
# The fourth part, and the edges of the ring
# ---------------------------------------------------------------------------------------------------------------------

@test
def part6_analysis(scratch):
    folder = scratch / "part6-in"
    episodes = write_part3(folder, "part6")
    out = scratch / "part6-out"
    expect(analysis.main(["6", str(folder), str(out), "--episodes", str(episodes)]) == 0, "the sixth part runs")
    cycles = rows_of(out / "rate_part6_cycles.csv")
    expect({r["run"] for r in cycles} == {"jiang/platoon-25/A/1", "jiang/platoon-25/B/1"},
           f"the runs come from the reader's table: {sorted({r['run'] for r in cycles})}")
    expect_no_banned_words(out)


@test
def part5_analysis(scratch):
    """Three runs of a group; the matching band keeps each start's settled gap behind every leader."""
    folder = scratch / "part5-in"
    episodes = folder / "episodes"
    episodes.mkdir(parents=True)
    t = np.arange(300) * 0.1
    for e in range(3):
        v_l = 10.0 + 0.2 * np.sin(0.3 * t + e)
        f = episode_frames(v_l, v_l, np.full(t.size, 14.0 + e, dtype=np.float32))
        write_episode(episodes / f"episode_{e:04d}.bin", e, f, 1, 2, 1)
    rows = []
    for arm in ("matching_band", "ovm"):
        for s in range(3):
            settled = 13.0 + 1.5 * s
            for leader in ("0", "1", "2", "steady"):
                gap = settled if arm == "matching_band" else 12.0
                rows.append(("g", arm, "control", 0, s, leader, 14.0 + s, 10.0, 10.0, gap, 0))
    rows.append(("g", "matching_band", "control", 0, 1, "1", 15.0, 10.0, 10.0, 99.0, 1))
    rows = [r for r in rows if not (r[1] == "matching_band" and r[4] == 1 and r[5] == "1" and r[10] == 0)]
    rows = [r for r in rows if not (r[1] == "ovm" and r[4] == 2 and r[5] == "0")]
    write_csv(folder / "part5_replays.csv", ("group", "arm", "block", "slot", "start_episode", "leader_episode",
                                             "start_gap", "start_speed", "leader_mean_speed", "final_gap", "collided"),
              rows)
    out = scratch / "part5-out"
    expect(analysis.main(["5", str(folder), str(out), "--episodes", str(episodes)]) == 0, "the fifth part runs")
    groups = {r["arm"]: r for r in rows_of(out / "rate_part5_groups.csv")}
    expect(near(float(groups["matching_band"]["clipped_ratio"]), 1.0, 1e-9), "the band keeps its starts")
    expect(near(float(groups["ovm"]["ovm_distance"]), 0.0, 1e-9), "the optimal velocity model ends at s0 + T v")
    expect(groups["matching_band"]["collided"] == "1" and groups["ovm"]["missing_pairs"] == "1",
           "a collided replay is left out and counted, and so is a missing pair")
    expect_no_banned_words(out)


@test
def edie_uniform_ring(scratch):
    n, u = 4, 3.0
    times = np.arange(0.0, 400.0 + 1e-9, 0.1)
    series = [(times, 65.0 * i + u * times) for i in range(n)]
    windows = [300.0 + 20.0 * w for w in range(5)]
    cells = analysis.edie(series, windows)
    expect(len(cells) == 20, "five windows of time by four of space")
    for (t0, x0), (q, k) in cells.items():
        expect(near(k, n / 260.0, 1e-9) and near(q, n * u / 260.0, 1e-9), f"cell {t0} {x0}: {q} {k}")


@test
def part4_analysis(scratch):
    folder = scratch / "part4-in"
    episodes = folder / "episodes"
    episodes.mkdir(parents=True)
    t = np.arange(4001) * 0.1
    ids = []
    for car in range(3):
        f = episode_frames(np.full(t.size, 3.0), np.full(t.size, 3.0), np.full(t.size, 60.0, dtype=np.float32),
                           x0=65.0 * car)
        write_episode(episodes / f"episode_{car:04d}.bin", car, f, car, car + 1, 1)
        ids.append(car)
    (folder / "ids.txt").write_text("".join(f"{i}\n" for i in ids))
    write_csv(folder / "part4_cars.csv", ("run", "arm", "block", "slot", "car", "length", "mean_speed", "speed_std",
                                          "collided"), [(1, "ovm", "control", 0, c, 5.0, 3.0, 0.1 * c, 0)
                                                        for c in range(4)] +
              [(1, "matching_band", "control", 0, c, 5.0, "-nan", 0.0, 1) for c in range(4)])
    write_csv(folder / "part4_edie.csv", ("run", "arm", "block", "slot", "t_start", "x_start", "flow", "density",
                                          "speed"), [(1, "ovm", "control", 0, 300.0, 0.0, 0.05, 0.016, 3.1),
                                                     (1, "ovm", "control", 0, 320.0, 0.0, 0.0, 0.0, ""),
                                                     (1, "matching_band", "control", 0, 300.0, 0.0, 0.0, 0.0, "")])
    out = scratch / "part4-out"
    (folder / "bad-ids.txt").write_text("0\nx1\n")
    expect(analysis.main(["4", str(folder), str(scratch / "o"), "--episodes", str(episodes), "--ids",
                          str(folder / "bad-ids.txt")]) == 2, "an identifier that is not a number is refused")
    expect(analysis.main(["4", str(folder), str(out), "--episodes", str(episodes), "--ids",
                          str(folder / "ids.txt")]) == 0, "the fourth part runs")
    cars = rows_of(out / "rate_part4_recorded_cars.csv")
    expect(len(cars) == 4, f"the car without an episode of its own is placed from its follower's: {len(cars)}")
    edie = rows_of(out / "rate_part4_recorded_edie.csv")
    expect(len(edie) == 60, f"15 windows of time by 4 of space: {len(edie)}")
    expect(all(near(float(r["density"]), 4.0 / 260.0, 1e-6) and near(float(r["flow"]), 12.0 / 260.0, 1e-5)
               for r in edie), "the uniform ring's flow and density")
    simulated = [r for r in rows_of(out / "rate_part4_summary.csv") if r["arm"] == "ovm"]
    expect(len(simulated) == 1 and near(float(simulated[0]["mean_flow"]), 0.025, 1e-12),
           "a cell that no car entered, whose speed the program leaves empty, is read and enters the mean flow")
    hit = [r for r in rows_of(out / "rate_part4_summary.csv") if r["arm"] == "matching_band"]
    expect(len(hit) == 1 and hit[0]["collided"] in ("True", "1") and
           all(hit[0][c] == "" for c in ("median_speed_std", "mean_flow", "mean_density")),
           "a ring that collided gets no spread of speed, flow or density")
    report = (out / "rate_part4_report.txt").read_text()
    expect("matching_band: 1 of 1 rings collided" in report and "ovm: 0 of 1 rings collided" in report,
           "the report counts the rings that collided, by arm")
    expect_no_banned_words(out)


# ---------------------------------------------------------------------------------------------------------------------
# Ni's longitudinal control model
# ---------------------------------------------------------------------------------------------------------------------

NI_FLOOR_BINDING = (4.0, 30.0, 12.0, 1.0, 0.2, 2.5)


@test
def ni_partials_by_differences(scratch):
    """The partial derivatives at equilibrium against centred differences of the acceleration, with s_star above its
    floor at the published values and on its floor for a driver with b > B and a short reaction time."""
    h = 1e-5
    f = lib.ni_acceleration
    for p, floor in ((lib.NI_PUBLISHED, False), (NI_FLOOR_BINDING, True)):
        for v in (5.0, 12.0, 19.0):
            f_s, f_u, f_v, s_e, s_e_prime = (float(x) for x in lib.ni_partials(v, p))
            expect(near(f(s_e, v, v, p), 0.0, 1e-9), f"equilibrium at {v}")
            expect(near((f(s_e + h, v, v, p) - f(s_e - h, v, v, p)) / (2 * h), f_s, 1e-6), f"f_s at {v}")
            expect(near((f(s_e, v, v + h, p) - f(s_e, v, v - h, p)) / (2 * h), f_u, 1e-6), f"f_u at {v}")
            expect(near((f(s_e, v + h, v, p) - f(s_e, v - h, v, p)) / (2 * h), f_v, 1e-6), f"f_v at {v}")
            numeric = (float(lib.ni_equilibrium_spacing(v + h, p))
                       - float(lib.ni_equilibrium_spacing(v - h, p))) / (2 * h)
            expect(near(numeric, s_e_prime, 1e-5), f"s_e' at {v}")
            expect(near(f_s * s_e_prime + f_v + f_u, 0.0, 1e-12), "f_s s_e' + f_v + f_u = 0 along the equilibrium")
            if floor:
                expect(f_u == 0.0 and near(f_v, -p[0] / p[1], 1e-15), "on the floor, f_u = 0 and f_v = -A / V")
    expect(lib.ni_kink_speed(lib.NI_PUBLISHED) == 36.0 and lib.ni_kink_speed((4.0, 30.0, 6.0, 9.0, 1.0, 2.5)) is None,
           "the floor binds from -tau / gamma = 36 m/s at the published values, and never where b < B")


@test
def ni_rightmost_root(scratch):
    """The rightmost root with the delay: at tau = 0 the larger root of the quadratic, a root of the equation within
    the bound otherwise, and the rate of the stepped linear delay equation at stable and unstable speeds."""
    for v in (5.0, 12.0, 19.0):
        f_s, _, f_v, _, _ = (float(x) for x in lib.ni_partials(v, lib.NI_PUBLISHED))
        closed = max(np.roots([1.0, -f_v, f_s]), key=lambda z: z.real)
        root = lib.ni_rightmost_root(f_s, f_v, 0.0)
        expect(root is not None and near(root.real, closed.real, 1e-10) and near(abs(root.imag), abs(closed.imag),
                                                                                1e-10), f"tau = 0 at {v}: {root}")
        for tau in (0.4, 1.0, 1.9):
            root = lib.ni_rightmost_root(f_s, f_v, tau)
            value = root * root * np.exp(root * tau) - f_v * root + f_s
            expect(abs(value) < 1e-9 and abs(root) <= lib.ni_root_bound(f_s, f_v, tau), f"a root at tau = {tau}")
    for v in (0.5, 1.0, 10.0, 20.0):
        root, rate, agree = lib.ni_stability_check(v, lib.NI_PUBLISHED)
        expect(agree, f"the root {root} and the stepping {rate} agree at {v} m/s")
    expect(math.isinf(lib.ni_relaxation_time(0.5, lib.NI_PUBLISHED)), "the published values are unstable at 0.5 m/s")
    expect(lib.ni_screen(lib.NI_PUBLISHED, 10.0, 20.0) == (True, ""), "the published values pass the screen")
    middle = tuple(float(np.float32(lo + (hi - lo) / 2.0)) for _, lo, hi in lib.NI_BOX)
    expect(lib.ni_screen(middle, 10.0, 20.0) == (False, "sign of c"), "the midpoint of the box fails on the sign of c")
    expect(lib.ni_screen((4.0, 22.0, 9.0, 6.0, 1.0, 2.5), 10.0, 20.0) == (False, "desired speed"), "V of 22 fails")
    kinked = (4.0, 40.0, 12.0, 3.0, 2.0, 2.5)
    expect(10.0 <= lib.ni_kink_speed(kinked) <= 20.0 and lib.ni_screen_conditions(kinked, 10.0, 20.0)["kink"] is False,
           "a vector whose floor starts to bind inside the range fails on the kink")
    # With tau = 0 the roots are sigma +- i omega for f_v = 2 sigma and f_s = sigma^2 + omega^2. A slow, strongly
    # damped pair decays by about 10^756 over the run, which the stepping must carry without underflow.
    for omega in (0.013, 0.02, 0.5):
        rate = lib.ni_rate_by_stepping(0.81 + omega * omega, -1.8, 0.0, omega, 66.7)
        expect(near(rate, -0.9, 0.9 * lib.NI_ROOT_AGREEMENT), f"the stepping finds -0.9 at omega = {omega}: {rate}")
    rate = lib.ni_rate_by_stepping(0.25 + 0.01, 1.0, 0.0, 0.1, 2000.0)
    expect(near(rate, 0.5, 0.5 * lib.NI_ROOT_AGREEMENT), f"the stepping finds a growth of 0.5 without overflow: {rate}")
    readings = {"theory": "agrees with the theory", "rival": "contradicts the theory", "neither": "not classed",
                "undecided": "not classed", "missing": "missing"}
    for verdict, words in readings.items():
        expect(words in analysis.ni_reading(verdict), f"the reading of a row of ni_double whose verdict is {verdict}")
    row = {"interval": (0.9, 1.0, 0.95), "below": (0.85, 1.0, 0.95), "above": (0.9, 1.0, 0.95)}
    expect(analysis.ni_verdict(row) == "theory", "three intervals at 1 and above 0 side with the theory")
    row["below"] = (0.0, 1.0, 0.95)
    expect(analysis.ni_verdict(row) == "undecided", "an interval of the left-out placed below that reaches 0 decides "
           "nothing")
    row = {"interval": (0.4, 0.6, 0.95), "below": (0.3, 0.6, 0.95), "above": (0.4, 0.7, 0.95)}
    expect(analysis.ni_verdict(row) == "neither", "intervals between 0 and 1 contain neither")
    row = {"interval": (0.0, 0.2, 0.95), "below": (0.0, 0.1, 0.95), "above": (0.0, 0.3, 0.95)}
    expect(analysis.ni_verdict(row) == "rival", "three intervals at 0 and below 1 side with the rival")
    row["above"] = None
    expect(analysis.ni_verdict(row) == "missing", "a missing interval gives no verdict")
    expect(lib.ni_settled(-0.2 + 0.3j, -0.2 + 0.3j, True, False), "the same root and an agreeing run settle it")
    expect(not lib.ni_settled(-0.2 + 0.3j, -0.3 + 0.3j, True, False), "a different finer root does not")
    expect(not lib.ni_settled(-0.2 + 0.3j, -0.2 + 0.3j, False, False), "a run still disagreeing does not")
    expect(not lib.ni_settled(-0.2, -0.1, True, True), "a missed root does not")
    expect(lib.ni_settled(None, None, True, False) and not lib.ni_settled(None, -0.5, True, False),
           "no root in either search settles it, a root found by the finer search alone does not")
    ni_tally_keeps_settled_vectors()
    first, finer, rate, agree, missed = lib.ni_settle_disagreement(20.0, lib.NI_PUBLISHED)
    expect(not missed and agree and near(finer.real, first.real, 1e-9),
           f"the second look at the published values finds the same root and agrees: {first}, {finer}, {rate}")


def ni_tally_keeps_settled_vectors():
    """The tally of the vectors script keeps a vector whose disagreement the second look settles and leaves out one it
    does not, with the stability checks replaced for the test."""
    saved = (vectors_script.ni_stable_by_both, lib.ni_settle_disagreement)
    try:
        vectors_script.ni_stable_by_both = lambda p, v_min, v_max: (False, [20.0])
        for look, keep in (((-0.2 + 0.3j, -0.2 + 0.3j, -0.2, True, False), True),
                           ((-0.2 + 0.3j, -0.4 + 0.3j, -0.4, True, False), False)):
            lib.ni_settle_disagreement = lambda v, p, look=look: look
            tally = vectors_script.NiTally()
            kept = tally.accepts(lib.NI_PUBLISHED, 10.0, 20.0)
            expect(kept == keep and tally.disagreeing[0][2] == keep,
                   f"a disagreement with the second look {look} is {'kept' if keep else 'left out'}")
    finally:
        vectors_script.ni_stable_by_both, lib.ni_settle_disagreement = saved


def ni_simulated_area(p, v_max, v_min, period, k):
    """The loop area of Ni's model over the second cycle behind the cosine leader, stepped as the program steps it at
    k steps per frame: the stimulus a reaction time back by linear interpolation in a history whose past before the
    start is the start, the position by the old speed, and the speed floored at zero, in double precision."""
    dt = 0.1 / k
    t_w = 300.0
    leader = lambda t: (v_max if t < t_w else 0.5 * (v_max + v_min) + 0.5 * (v_max - v_min)
                        * math.cos(2.0 * math.pi * (t - t_w) / period))
    n = int(round((t_w + 2.0 * period) / dt))
    delay = p[4] / dt
    x_l, v = float(lib.ni_equilibrium_spacing(v_max, p)) - lib.NI_LEADER_LENGTH, v_max
    x = 0.0
    history = []
    first = int(round((t_w + period) / dt))
    speeds, spacings = [], []
    for i in range(n):
        t = i * dt
        u = leader(t)
        history.append((x_l - x, v, u))
        j = int(delay)
        w = delay - j
        a_ = history[max(len(history) - 1 - j, 0)]
        b_ = history[max(len(history) - 2 - j, 0)]
        gap, sv, su = (a_[m] + (b_[m] - a_[m]) * w for m in range(3))
        accel = lib.ni_acceleration(gap + lib.NI_LEADER_LENGTH, sv, su, p)
        x += v * dt
        v = max(0.0, v + accel * dt)
        x_l += 0.5 * (u + leader(t + dt)) * dt
        if i >= first:
            speeds.append(v)
            spacings.append(x_l - x)
    return lib.loop_area(np.array(speeds), np.array(spacings))


@test
def ni_lag_by_simulation(scratch):
    """The loop area of a direct simulation at a coarse step against the lag integral, at the published values behind
    the cosine leader of 10 to 20 m/s with a period of 640 s."""
    area = ni_simulated_area(lib.NI_PUBLISHED, 20.0, 10.0, 640.0, 2)
    lag = lib.ni_lag_area(lib.NI_PUBLISHED, 20.0, 10.0, 640.0)
    expect(lag > 0.0 and abs(area / lag - 1.0) < 0.05, f"the area {area} over the lag integral {lag} is near 1")
    v_g = lib.ni_settled_speed(100.0, 32.0, lib.NI_PUBLISHED)
    expect(0.0 < v_g < lib.NI_PUBLISHED[1]
           and near(lib.ni_acceleration(105.0, v_g, 32.0, lib.NI_PUBLISHED), 0.0, 1e-9),
           f"the speed {v_g} at which the acceleration is zero at a gap of 100 m behind 32 m/s")


# ---------------------------------------------------------------------------------------------------------------------
# The constants of the program
# ---------------------------------------------------------------------------------------------------------------------

def python_constants():
    out = {("grid", "part2", "period", str(i)): p for i, p in enumerate(lib.PERIODS)}
    out.update({("grid", "part2", "size_v_min", str(i)): v for i, v in enumerate(lib.SIZE_V_MINS)})
    out.update({("grid", "part2", "steady_speed", str(i)): v for i, v in enumerate(lib.STEADY_SPEEDS)})
    out.update({("grid", "part1", "speed", str(i)): v for i, v in enumerate(lib.PART1_SPEEDS)})
    out[("grid", "part2", "warm_up", "0")] = lib.WARM_UP
    out[("grid", "part2", "warm_up_extra", "0")] = lib.WARM_UP_EXTRA
    out[("grid", "part2", "most_bins", "0")] = lib.MOST_BINS
    out.update({("grid", "part2", "bins", f"{i}_{k}"): lib.bins_for(p, k) for i, p in enumerate(lib.PERIODS)
                for k in lib.PART2_STEPS + (lib.LIMIT_STEP,)})
    out[("arm", "ni", "leader_length", "0")] = lib.NI_LEADER_LENGTH
    out[("arm", "ni_double", "leader_length", "0")] = lib.NI_LEADER_LENGTH
    for family, box in (("w99", lib.W99_BOX), ("idm", lib.IDM_BOX), ("ni", lib.NI_BOX)):
        for name, lo, hi in box:
            out[("box", family, name, "lower")] = lo
            out[("box", family, name, "upper")] = hi
    for arm, values in lib.CONTROL_VALUES.items():
        out.update({("control", arm, name, "0"): v for name, v in values.items()})
    return out


@test
def constants_of_the_program(scratch):
    expect(PROGRAM.is_file(), f"{PROGRAM} is missing")
    folder = scratch / "constants"
    done = subprocess.run([str(PROGRAM), "--constants", "--out-dir", str(folder)], capture_output=True, text=True,
                          check=False)
    expect(done.returncode == 0, f"the program's constants mode exits with {done.returncode}: {done.stderr}")
    table = {(r["kind"], r["owner"], r["name"], r["index"]): float(r["value"])
             for r in rows_of(folder / "constants.csv")}
    mine = python_constants()
    expect(set(table) == set(mine), f"the same names: only the program {sorted(set(table) - set(mine))[:5]}, only "
           f"Python {sorted(set(mine) - set(table))[:5]}")
    differ = [k for k in mine if table[k] != mine[k]]
    expect(not differ, f"the same values, to the bit: {differ[:5]}")
    bounds = tuple((lo, hi) for _, lo, hi in lib.W99_BOX)
    expect(bounds == vectors_script.W99_BOUNDS and tuple((lo, hi) for _, lo, hi in lib.IDM_BOX) ==
           vectors_script.IDM_BOUNDS, "the script of the vectors draws from the same boxes")


def main(argv=None):
    global PROGRAM
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (1, 2):
        print(__doc__)
        return 2
    if len(argv) == 2:
        PROGRAM = pathlib.Path(argv[1])
    scratch = pathlib.Path(argv[0])
    if scratch.exists():
        print(f"{scratch} exists; give a folder that does not", file=sys.stderr)
        return 2
    scratch.mkdir(parents=True)
    failed = 0
    for function in TESTS:
        folder = scratch / function.__name__
        folder.mkdir()
        try:
            function(folder)
            print(f"PASS {function.__name__}")
        except Exception as exc:  # noqa: BLE001, a failed test of any kind is reported and counted
            failed += 1
            print(f"FAIL {function.__name__}: {exc}")
            if not isinstance(exc, Failed):
                traceback.print_exc()
    print(f"{len(TESTS) - failed} of {len(TESTS)} tests passed")
    return failed


if __name__ == "__main__":
    sys.exit(main())
