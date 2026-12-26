"""The synthetic check of the second part's measure of the loop, on made-up paths with known answers.

Run it from any folder with
    python -I rate_test_synthetic_check.py [--repeats R] [--full-binnings F] [--short-model all|steady|cosine|none]
        [--sections all|statistics|short|exact]
        [--exact-repeats R] [--workers W]

It runs no model of the library and reads no file. It makes paths whose answers are known, puts them through the
pair areas, the forms of the fit, the two candidate intervals and the reading of rate_test_lib, and prints what it
finds beside the known answers. The defaults are those of the experiment: 128 replicates, 6 kept cycles of 8, 5,000
repeats and 300 full binnings. The output is text on the console, section by section.

The paths. A base path is the lag loop of the optimal velocity model behind a cosine leader of the second part:
    v(t) = vbar + r cos(W (t - t_w)),   s(t) = s0 + T v(t) + tau T a(t),   W = 2 pi / P,
with s0 = 2 m, T = 1 s and tau = 0.4 s, a the leader's acceleration and t_w the replicate's warm-up. Its area is
tau T 2 pi^2 r^2 / P. An oscillation of period T_o and orbit area O = 1 m^2/s is added to every replicate, as
0.5 cos(w t + phi0) m/s in speed and -(1 / (0.5 pi)) sin(w t + phi0) m in spacing, w = 2 pi / T_o. Its phase at the start
of the leader's cycles is psi = w t_w + phi0. The phases are drawn in three ways: psi uniform on the circle, and t_w =
300 s plus an extra uniform over 60 s or over 600 s, with phi0 drawn once per repeat.

The binning is that of the C++ program: samples at t = n dt with dt = 0.1 / 16 s, the phase tau = (t - t_w) / P,
cycles 2 to 7 kept, the bin floor((tau - floor(tau)) nb), and nb = min(25,000, floor(10 k P) / 4) bins. The mean path
of a replicate is, in each bin, the mean over the kept cycles of the mean of the cycle's samples in the bin, each
cycle with equal weight.

The closed form. The mean over a bin and over the kept cycles of a sinusoid is a geometric sum over the samples in
the bin, which the script computes from the first and last sample of every bin without the samples. That is the
exact closed form, and the full binning must equal it to rounding. The many repeats use a second form, the
continuous one, in which a bin's mean is the mean of the sinusoid over the bin's interval of phase and the samples'
offsets are left out. In it the mean path of replicate i is
    path_i = base + cos(psi_i) X_c + sin(psi_i) X_s,
with base, X_c and X_s fixed vectors over the bins, so the pair area of replicates i and j is e_i' H e_j with
e_i = (1, cos psi_i, sin psi_i) and H the 3 x 3 matrix of the pair areas of the three vectors. A repeat then costs a
few operations per replicate, and a resample of the replicates costs a few per draw. The script prints how far the
continuous form lies from the full binning.

The cases of T_o: drawn in each repeat uniformly in its logarithm from 5 to 120 s; the fixed values 5, 7.3, 30, 31.7
and 97 s; the T_o of the scan below for each span of the extra; and one case in which the oscillation is present
at the longest period only, with T_o = P / 40, so that g = 1 there.

The scan: over T_o from 5 to 120 s, the size of the residue that reaches A0 of the first form through the mean of
the replicates' remainders, sum_p w_p share(U, T_o)^2 g_p^2 O (P/T_o - sin(2 pi P / T_o) / (2 pi)), for U of 60 and
600 s; share is |sin(pi U / T_o)| / (pi U / T_o) and g_p the size of the mean over the kept cycles.

The two candidate intervals of A0, for each form of the fit: the jackknife, which leaves out one replicate at a time
and takes A0 plus and minus 1.96 times its standard error; and the resampling of the replicates with replacement,
1,000 draws per period, with pair areas only between different original replicates weighted by how often each was
drawn, and the 2.5th to the 97.5th percentile. The joined interval runs from the lowest to the highest end of the
intervals of the forms 1, 2 and 3. The truth is A0 of the base path, computed exactly from H.

The short model of the regime, the four series of amplitudes and the paths of steps 9 and 10 are described where
the script makes them. The script prints counts of operations and no time. The exit status is 0 when it finishes,
2 for bad arguments, and 3 when the full binning does not equal the exact closed form, in which case nothing
else of the check is run and no file of shares is written.
"""
import argparse
import json
import math
import os
import pathlib
import sys

# One thread of linear algebra per process, set before numpy loads, so that the processes of the run on the exact
# binning do not each start a thread per core.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

# Run with -I, the script's own folder is not on the path, so the shared module is found through it.
HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE))
import rate_test_lib as lib  # noqa: E402

N_REPLICATES = 128
KEPT_FIRST, KEPT_LAST = lib.DROPPED_CYCLES, lib.CYCLES
K_BIN = 16
DT_BIN = 0.1 / K_BIN
MOST_BINS = 25000
ORBIT = 1.0
AMP_V = 0.5
AMP_S = ORBIT / (math.pi * AMP_V)
WARM = lib.WARM_UP
SPANS = (("uniform", None), ("extra over 60 s", 60.0), ("extra over 600 s", 600.0))
FIXED_T = (5.0, 7.3, 30.0, 31.7, 97.0)
T_LOW, T_HIGH = 5.0, 120.0
ONE_PERIOD_DIVISOR = 40
SEED_ENTROPY = 20261124
PERIODS = np.array(lib.LONGEST_PERIODS)
SIZES = tuple((lib.SIZE_V_MAX, v_min) for v_min in lib.SIZE_V_MINS)
RANGE_10_20 = (20.0, 10.0)
T_BINS = ((5.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0), (80.0, 120.0))


def rng_of(*key):
    return np.random.default_rng(np.random.SeedSequence(entropy=SEED_ENTROPY, spawn_key=tuple(key)))


def bins_for(period, k=K_BIN):
    return min(MOST_BINS, int(math.floor(period * 10.0 * k)) // 4)


def kept_mean(frequency_cycles):
    """The mean over the kept cycles of exp(i 2 pi f c), whose size is g."""
    c = np.arange(KEPT_FIRST, KEPT_LAST)
    return complex(np.mean(np.exp(2j * math.pi * frequency_cycles * c)))


def bin_factor(frequency_cycles, nb):
    """The mean of exp(i 2 pi f u) over a bin of width 1/nb, over its value at the bin's start."""
    x = 2.0 * math.pi * frequency_cycles / nb
    return 1.0 if x == 0.0 else (np.exp(1j * x) - 1.0) / (1j * x)


# ---------------------------------------------------------------------------------------------------------------------
# The continuous closed form: three vectors over the bins and their matrix of pair areas
# ---------------------------------------------------------------------------------------------------------------------

def basis_paths(period, osc_period, base, nb):
    """The spacing and speed of the three vectors base, X_c and X_s, as arrays of shape (3, nb).

    base is (v_max, v_min) of a cosine leader, ('steady', v) for a leader at a constant speed, or ('band', v_max,
    v_min) for the loop of a band behind the cosine leader, which has corners and so higher harmonics."""
    u = np.arange(nb) / nb
    if base[0] == "steady":
        v_b = np.full(nb, base[1])
        s_b = lib.OVM_S0 + lib.OVM_T * v_b
    elif base[0] == "band":
        v_b, s_b = band_path(base[1], base[2], nb)
    else:
        vbar, r = 0.5 * (base[0] + base[1]), 0.5 * (base[0] - base[1])
        beta = np.exp(2j * math.pi * u) * bin_factor(1.0, nb)
        omega = 2.0 * math.pi / period
        v_b = vbar + r * beta.real
        s_b = lib.OVM_S0 + lib.OVM_T * v_b - lib.OVM_TAU * lib.OVM_T * r * omega * beta.imag
    if osc_period is None:
        zero = np.zeros(nb)
        return np.array([s_b, zero, zero]), np.array([v_b, zero, zero])
    f = period / osc_period
    z = kept_mean(f) * np.exp(2j * math.pi * f * u) * bin_factor(f, nb)
    speeds = np.array([v_b, AMP_V * z.real, -AMP_V * z.imag])
    spacings = np.array([s_b, -AMP_S * z.imag, -AMP_S * z.real])
    return spacings, speeds


# The band of the base path with corners: the spacing stays where it is between BAND_CC0 + BAND_CC1 v and that plus
# BAND_CC2, and is pushed along an edge that reaches it.
BAND_CC0, BAND_CC1, BAND_CC2 = 1.75, 1.75, 4.5
BAND_BASE = ("band", 20.0, 10.0)


def band_path(v_max, v_min, nb):
    """The speed and the spacing of the band's loop over one cycle, from two passes of the rule."""
    vbar, r = 0.5 * (v_max + v_min), 0.5 * (v_max - v_min)
    v = vbar + r * np.cos(2.0 * math.pi * np.arange(nb) / nb)
    s = np.empty(nb)
    gap = BAND_CC0 + BAND_CC1 * v_max + 0.5 * BAND_CC2
    for _ in range(2):
        for i in range(nb):
            lower = BAND_CC0 + BAND_CC1 * v[i]
            gap = min(max(gap, lower), lower + BAND_CC2)
            s[i] = gap
    return v, s


def h_matrix(period, osc_period, base):
    spacings, speeds = basis_paths(period, osc_period, base, bins_for(period))
    return lib.pair_matrix(spacings, speeds)


# ---------------------------------------------------------------------------------------------------------------------
# The full binning and the exact closed form, for the gate
# ---------------------------------------------------------------------------------------------------------------------

def bin_key(n, tw, period, nb):
    """The binner's own rule for samples n: cycle * nb + bin, or -1 before the kept cycles and a large key after."""
    t = n.astype(float) * DT_BIN
    tau = (t - tw) / period
    cycle = np.floor(tau)
    phase = tau - cycle
    b = np.minimum(nb - 1, np.floor(phase * nb)).astype(np.int64)
    key = cycle.astype(np.int64) * nb + b
    key = np.where(tau < KEPT_FIRST, -1, key)
    return np.where(tau >= KEPT_LAST, np.iinfo(np.int64).max, key)


def path_values(t, tw, period, base, osc_period, phi0):
    vbar, r = 0.5 * (base[0] + base[1]), 0.5 * (base[0] - base[1])
    omega = 2.0 * math.pi / period
    v = vbar + r * np.cos(omega * (t - tw))
    a = -r * omega * np.sin(omega * (t - tw))
    s = lib.OVM_S0 + lib.OVM_T * v + lib.OVM_TAU * lib.OVM_T * a
    if osc_period is None:
        return s, v
    w = 2.0 * math.pi / osc_period
    return s - AMP_S * np.sin(w * t + phi0), v + AMP_V * np.cos(w * t + phi0)


def full_binning(tw, period, base, osc_period, phi0):
    """The mean path of one replicate from every sample, as the C++ binner forms it, and the counts per bin."""
    nb = bins_for(period)
    first = int(math.floor((tw + KEPT_FIRST * period) / DT_BIN)) - 2
    last = int(math.ceil((tw + KEPT_LAST * period) / DT_BIN)) + 2
    n = np.arange(first, last + 1, dtype=np.int64)
    key = bin_key(n, tw, period, nb)
    inside = (key >= 0) & (key < np.iinfo(np.int64).max)
    n, cell = n[inside], key[inside] - KEPT_FIRST * nb
    s, v = path_values(n.astype(float) * DT_BIN, tw, period, base, osc_period, phi0)
    cells = (KEPT_LAST - KEPT_FIRST) * nb
    count = np.bincount(cell, minlength=cells).astype(float)
    shape = (KEPT_LAST - KEPT_FIRST, nb)
    mean_s = (np.bincount(cell, s, cells) / count).reshape(shape).mean(axis=0)
    mean_v = (np.bincount(cell, v, cells) / count).reshape(shape).mean(axis=0)
    return mean_s, mean_v, count.reshape(shape).sum(axis=0)


def bin_starts(tw, period, nb):
    """The first sample of every kept (cycle, bin), and one past the last sample, by the binner's own rule."""
    cycles = np.arange(KEPT_FIRST, KEPT_LAST)
    keys = (cycles[:, None] * nb + np.arange(nb)[None, :]).ravel()
    edges = tw + (cycles[:, None] + np.arange(nb)[None, :] / nb).ravel() * period
    start = np.ceil(edges / DT_BIN).astype(np.int64)
    for _ in range(3):
        start = np.where(bin_key(start - 1, tw, period, nb) >= keys, start - 1, start)
        start = np.where(bin_key(start, tw, period, nb) < keys, start + 1, start)
    end_time = tw + KEPT_LAST * period
    stop = int(math.ceil(end_time / DT_BIN))
    while bin_key(np.array([stop - 1]), tw, period, nb)[0] == np.iinfo(np.int64).max:
        stop -= 1
    while bin_key(np.array([stop]), tw, period, nb)[0] != np.iinfo(np.int64).max:
        stop += 1
    return start, np.append(start[1:], stop)


def geometric(theta, start, count):
    """The sum of exp(i theta n) for n from start to start + count - 1."""
    head = np.exp(1j * theta * start.astype(float))
    return head * (1.0 - np.exp(1j * theta * count)) / (1.0 - np.exp(1j * theta))


def exact_binning(tw, period, base, osc_period, phi0):
    """The same mean path, from the geometric sums over the samples of each bin, without the samples."""
    nb = bins_for(period)
    start, stop = bin_starts(tw, period, nb)
    count = (stop - start).astype(float)
    vbar, r = 0.5 * (base[0] + base[1]), 0.5 * (base[0] - base[1])
    omega = 2.0 * math.pi / period
    lead = np.exp(-1j * omega * tw) * geometric(omega * DT_BIN, start, count)
    amp = 0.0 if osc_period is None else 1.0
    w = 2.0 * math.pi / (1.0 if osc_period is None else osc_period)
    osc = amp * np.exp(1j * phi0) * geometric(w * DT_BIN, start, count)
    v_sum = vbar * count + r * lead.real + AMP_V * osc.real
    s_sum = ((lib.OVM_S0 + lib.OVM_T * vbar) * count + lib.OVM_T * r * lead.real
             - lib.OVM_TAU * lib.OVM_T * r * omega * lead.imag - AMP_S * osc.imag)
    shape = (KEPT_LAST - KEPT_FIRST, nb)
    cells = count.reshape(shape)
    mean_s = (s_sum.reshape(shape) / cells).mean(axis=0)
    mean_v = (v_sum.reshape(shape) / cells).mean(axis=0)
    return mean_s, mean_v, cells.sum(axis=0)


def gate(full_binnings):
    """Full binning against the exact and the continuous closed forms, in groups of one period and one oscillation."""
    print("== The full binning against the closed forms")
    per_group = max(2, full_binnings // len(PERIODS))
    worst_exact, worst_cont, worst_pair, worst_identity, count_mismatch = 0.0, 0.0, 0.0, 0.0, 0
    operations = 0
    for gi, period in enumerate(PERIODS):
        rng = rng_of(1, gi)
        osc_period = float(math.exp(rng.uniform(math.log(T_LOW), math.log(T_HIGH))))
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        tws = WARM + 600.0 * rng.random(per_group)
        full_s, full_v = [], []
        for tw in tws:
            s, v, count = full_binning(tw, period, RANGE_10_20, osc_period, phi0)
            es, ev, ecount = exact_binning(tw, period, RANGE_10_20, osc_period, phi0)
            count_mismatch += int(np.sum(count != ecount))
            worst_exact = max(worst_exact, float(np.max(np.abs(s - es))), float(np.max(np.abs(v - ev))))
            operations += int(count.sum())
            full_s.append(s)
            full_v.append(v)
        m_full = lib.pair_matrix(np.array(full_s), np.array(full_v))
        h = h_matrix(period, osc_period, RANGE_10_20)
        psi = 2.0 * math.pi / osc_period * tws + phi0
        e = np.column_stack([np.ones_like(psi), np.cos(psi), np.sin(psi)])
        m_cont = e @ h @ e.T
        spacings, speeds = basis_paths(period, osc_period, RANGE_10_20, bins_for(period))
        cont_s, cont_v = e @ spacings, e @ speeds
        worst_cont = max(worst_cont, float(np.max(np.abs(cont_s - np.array(full_s)))),
                         float(np.max(np.abs(cont_v - np.array(full_v)))))
        worst_pair = max(worst_pair, float(np.max(np.abs(m_full - m_cont))))
        mean_area = lib.loop_area(np.mean(full_v, axis=0), np.mean(full_s, axis=0))
        identity = lib.area_from_mean_path(mean_area, np.diag(m_full)) - lib.area_from_pairs(m_full)
        worst_identity = max(worst_identity, abs(identity))
        print(f"  P = {period:8.2f} s, T_o = {osc_period:7.3f} s, {per_group} replicates, {bins_for(period)} bins:"
              f" mean pair area {lib.area_from_pairs(m_full):+.6e} (full) and {lib.area_from_pairs(m_cont):+.6e}"
              f" (continuous form)")
    print(f"  full binnings: {per_group * len(PERIODS)}, samples binned: {operations}")
    print(f"  bins whose count of samples differs between the full binning and the exact form: {count_mismatch}")
    print(f"  largest difference of a bin's mean, full binning less exact form: {worst_exact:.3e}"
          f"  (known answer: equal to rounding)")
    print(f"  largest difference of a bin's mean, full binning less continuous form: {worst_cont:.3e}")
    print(f"  largest difference of a pair area, full binning less continuous form: {worst_pair:.3e} m^2/s")
    print(f"  the mean over pairs against (N^2 A_mean - sum own) / (N (N - 1)): {worst_identity:.3e}")
    return count_mismatch == 0 and worst_exact < 1e-9


# ---------------------------------------------------------------------------------------------------------------------
# The weights and factors, the scan of T, and the exact biases
# ---------------------------------------------------------------------------------------------------------------------

def print_numbers():
    print("== The weights of the forms of the fit, and the factors")
    for form, powers in lib.FIT_FORMS.items():
        w = lib.a0_weights(PERIODS, form)
        print(f"  form {form}, powers of 1/P {powers}: weights {np.array2string(w, precision=3)}, sum {w.sum():.6f},"
              f" noise magnified {math.sqrt(float(np.sum(w * w))):.3f} times")
    w1 = lib.a0_weights(PERIODS, 1)
    wp = w1 * PERIODS
    print(f"  products of weight and period, form 1: {np.array2string(wp, precision=0)}")
    print(f"  a term B P reaches A0 at {wp.sum() / PERIODS[-1]:.3f} times its size at 1,280 s;"
          f" upward {wp[wp > 0].sum() / PERIODS[-1]:.3f}, downward {-wp[wp < 0].sum() / PERIODS[-1]:.3f}")
    g = lib.growth_weights(PERIODS)
    print(f"  noise magnified in B times 1,280 s: {math.sqrt(float(np.sum(g * g))) * PERIODS[-1]:.2f} times")
    a5 = PERIODS ** -5.0
    print(f"  form 4 on a pure term in 1/P^5, as a share of its size at 320 s: {lib.fit_a0(PERIODS, a5, 4) / a5[0]:.4f}")
    for n in (100, 97, 10):
        lo, hi, cov = lib.median_interval_ranks(n)
        print(f"  interval of a median of {n} values: the {lo}th to the {hi}th, coverage {cov:.3f}")


def residue_in_a0(osc_period, span):
    w = lib.a0_weights(PERIODS, 1)
    share = lib.surviving_share(span, osc_period)
    return sum(wi * share ** 2 * lib.own_term(lib.kept_cycle_share(osc_period, p), ORBIT, p, osc_period)
               for wi, p in zip(w, PERIODS))


def scan_t():
    print("== The scan of T_o from 5 to 120 s for the largest residue in A0")
    grid = np.arange(T_LOW, T_HIGH + 1e-9, 0.01)
    found = {}
    for name, span in SPANS[1:]:
        values = np.array([residue_in_a0(t, span) for t in grid])
        i = int(np.argmax(np.abs(values)))
        found[span] = float(grid[i])
        print(f"  {name}: largest size {abs(values[i]):.4g} O at T_o = {grid[i]:.2f} s"
              f"  (expected: {'8.0 O at 116.4 s' if span == 60.0 else '0.056 O at 106.7 s'})")
    return found


def expected_phase(osc_period, span, phi0):
    """E exp(i psi) for t_w = 300 s plus an extra uniform over the span, and psi = w t_w + phi0."""
    w = 2.0 * math.pi / osc_period
    x = w * span / 2.0
    return np.exp(1j * (w * WARM + phi0)) * np.exp(1j * x) * math.sin(x) / x


def exact_biases(found):
    print("== The biases computed without sampling")
    print("  the area of the mean path, evenly spread phases, at each period: exact (H11 + H22) / (2 N) against"
          " g^2 O (P/T_o - sin(2 pi P/T_o) / (2 pi)) / N")
    for t in FIXED_T + tuple(found.values()):
        rows = []
        for p in PERIODS:
            h = h_matrix(p, t, RANGE_10_20)
            exact = (h[1, 1] + h[2, 2]) / (2 * N_REPLICATES)
            known = lib.own_term(lib.kept_cycle_share(t, p), ORBIT, p, t) / N_REPLICATES
            rows.append(f"{exact:+.4e}/{known:+.4e}")
        print(f"    T_o = {t:7.2f} s: " + "  ".join(rows))
    print("  the mean of the pair areas, evenly spread phases: E e = (1, 0, 0), so its bias is exactly 0 at every period")
    w = lib.a0_weights(PERIODS, 1)
    for span, t in found.items():
        second, first_worst = 0.0, 0.0
        for wi, p in zip(w, PERIODS):
            h = h_matrix(p, t, RANGE_10_20)
            mean = expected_phase(t, span, 0.0)
            m = np.array([mean.real, mean.imag])
            second += wi * float(m @ h[1:, 1:] @ m)
        for phi0 in np.linspace(0.0, 2.0 * math.pi, 73):
            first = 0.0
            for wi, p in zip(w, PERIODS):
                h = h_matrix(p, t, RANGE_10_20)
                mean = expected_phase(t, span, phi0)
                first += wi * 2.0 * float(h[0, 1] * mean.real + h[0, 2] * mean.imag)
            first_worst = max(first_worst, abs(first))
        print(f"  the pair areas' bias in A0, extra over {span:.0f} s at T_o = {t:.2f} s: second-order term"
              f" {second:+.4g} O; first-order term against the base loop, largest over phi0, {first_worst:.4g} O"
              f"  (expected: {'8.0 O' if span == 60.0 else '0.056 O'} without the first-order term)")


# ---------------------------------------------------------------------------------------------------------------------
# The repeats, by the continuous form
# ---------------------------------------------------------------------------------------------------------------------

class Period:
    """One period's quantities in one repeat, from the factor matrix e of shape (N, 3) and H."""

    def __init__(self, e, h, counts, counts_sq, weight_sum):
        eh = e @ h
        diag = np.einsum("ij,ij->i", eh, e)
        col = e.sum(axis=0)
        rows = eh @ col
        total = float(col @ h @ col)
        n = e.shape[0]
        self.pairs = (total - diag.sum()) / (n * (n - 1))
        self.mean_path = total / (n * n)
        loo = (total - 2.0 * rows + 2.0 * diag - diag.sum()) / ((n - 1) * (n - 2))
        self.jack_var = lib.jackknife_variance(loo)
        we = counts @ e
        quad = np.einsum("bi,ij,bj->b", we, h, we)
        self.draws = (quad - counts_sq @ diag) / weight_sum


def draw_phases(rng, span, osc_period, phi0, n):
    if span is None:
        return rng.uniform(0.0, 2.0 * math.pi, n)
    tw = WARM + span * rng.random(n)
    return 2.0 * math.pi / osc_period * tw + phi0


def factor(psi):
    return np.column_stack([np.ones_like(psi), np.cos(psi), np.sin(psi)])


def a0_of(periods_data, truth):
    """The estimates, intervals and their positions about the truth, per form and for the joined interval."""
    out = {}
    intervals = {"jackknife": [], "resampling": []}
    for form in lib.JOINED_FORMS:
        w = lib.a0_weights(PERIODS, form)
        est = sum(wi * d.pairs for wi, d in zip(w, periods_data))
        var = sum(wi * wi * d.jack_var for wi, d in zip(w, periods_data))
        jack = lib.jackknife_interval(est, var)
        res = lib.percentile_interval(sum(wi * d.draws for wi, d in zip(w, periods_data)))
        out[("jackknife", form)] = jack
        out[("resampling", form)] = res
        intervals["jackknife"].append(jack)
        intervals["resampling"].append(res)
        out[("estimate", form)] = est
    for name in ("jackknife", "resampling"):
        out[(name, "joined")] = lib.joined_interval(intervals[name])
    out["mean path"] = sum(wi * d.mean_path for wi, d in zip(lib.a0_weights(PERIODS, 1), periods_data))
    out["truth"] = truth
    return out


def position(interval, truth):
    lo, hi = interval
    if lo > truth:
        return "above"
    if hi < truth:
        return "below"
    return "contains"


def t_cases(found):
    cases = [("drawn", None)] + [(f"{t:g} s", t) for t in FIXED_T]
    cases += [(f"scan {span:.0f} s: {t:.2f} s", t) for span, t in found.items()]
    cases.append(("one period", "one period"))
    return cases


def periods_of_case(case_t, drawn_t):
    """The oscillation's period at each of the five leader periods, None where there is none."""
    if case_t is None:
        return [drawn_t] * len(PERIODS)
    if case_t == "one period":
        return [None] * (len(PERIODS) - 1) + [PERIODS[-1] / ONE_PERIOD_DIVISOR]
    return [case_t] * len(PERIODS)


def base_truth(base, osc_periods, form=1):
    w = lib.a0_weights(PERIODS, form)
    return sum(wi * h_matrix(p, None, base)[0, 0] for wi, p in zip(w, PERIODS))


class Cache:
    def __init__(self):
        self.h = {}

    def get(self, period, osc_period, base):
        key = (float(period), None if osc_period is None else float(osc_period), base)
        if key not in self.h:
            self.h[key] = h_matrix(period, osc_period, base)
        return self.h[key]


def one_repeat(rep, cases, cache, records, sizes_records):
    rng = rng_of(2, rep)
    counts = [rng.multinomial(N_REPLICATES, np.full(N_REPLICATES, 1.0 / N_REPLICATES), size=lib.RESAMPLES)
              .astype(float) for _ in PERIODS]
    counts_sq = [c * c for c in counts]
    weight_sum = [c.sum(axis=1) ** 2 - cs.sum(axis=1) for c, cs in zip(counts, counts_sq)]
    drawn_t = float(math.exp(rng.uniform(math.log(T_LOW), math.log(T_HIGH))))
    for span_name, span in SPANS:
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        for case_name, case_t in cases:
            osc = periods_of_case(case_t, drawn_t)
            data = []
            for i, (p, t) in enumerate(zip(PERIODS, osc)):
                psi = draw_phases(rng, span, t if t is not None else 1.0, phi0, N_REPLICATES)
                data.append(Period(factor(psi), cache.get(p, t, RANGE_10_20), counts[i], counts_sq[i], weight_sum[i]))
            records.append((span_name, case_name, drawn_t, a0_of(data, cache.truth[RANGE_10_20])))
        data = []
        for i, p in enumerate(PERIODS):
            psi = draw_phases(rng, span, drawn_t, phi0, N_REPLICATES)
            data.append(Period(factor(psi), cache.get(p, drawn_t, BAND_BASE), counts[i], counts_sq[i], weight_sum[i]))
        records.append((span_name, "band base, drawn", drawn_t, a0_of(data, cache.truth[BAND_BASE])))
        sizes = []
        for base in SIZES:
            data = []
            for i, p in enumerate(PERIODS):
                psi = draw_phases(rng, span, drawn_t, phi0, N_REPLICATES)
                c = rng.multinomial(N_REPLICATES, np.full(N_REPLICATES, 1.0 / N_REPLICATES), size=lib.RESAMPLES)
                c = c.astype(float)
                cs = c * c
                data.append(Period(factor(psi), cache.get(p, drawn_t, base), c, cs, c.sum(axis=1) ** 2 - cs.sum(axis=1)))
            sizes.append(a0_of(data, cache.truth[base]))
        sizes_records.append((span_name, drawn_t, sizes))


def coverage_line(rows, names):
    shares = {}
    for n in names:
        pos = [position(r[3][n], r[3]["truth"]) for r in rows]
        shares[n] = (pos.count("above") / len(pos), pos.count("below") / len(pos))
    text = [f"{n[0][:4]} {n[1]}: {1 - a - b:.3f}/{a:.3f}/{b:.3f}" for n, (a, b) in shares.items()]
    return shares, text


def spans_in(records):
    """The ways of drawing the phases that the records hold, in the order of SPANS. The run on the exact binning holds
    two of the three."""
    held = {r[0] for r in records}
    return [name for name, _ in SPANS if name in held]


def report_coverage(records):
    print("== The shares of intervals of A0 that contain the truth / lie wholly above it / lie wholly below it")
    names = [(c, f) for c in ("jackknife", "resampling") for f in (1, 2, 3, "joined")]
    worst, per_case = {}, {}
    for span_name in spans_in(records):
        worst[span_name] = {n: 0.0 for n in names}
        cases = list(dict.fromkeys(r[1] for r in records if r[0] == span_name))
        groups = [(c, [r for r in records if r[0] == span_name and r[1] == c]) for c in cases]
        for lo, hi in T_BINS:
            groups.append((f"drawn in [{lo:g}, {hi:g}) s",
                           [r for r in records if r[0] == span_name and r[1] == "drawn" and lo <= r[2] < hi]))
        for case_name, rows in groups:
            if not rows:
                continue
            shares, text = coverage_line(rows, names)
            per_case.setdefault(span_name, {})[case_name] = {n: (1 - a - b, a, b) for n, (a, b) in shares.items()}
            for n, (a, b) in shares.items():
                worst[span_name][n] = max(worst[span_name][n], a, b)
            print(f"  {span_name:17s} {case_name:24s} ({len(rows)} repeats)")
            print("     " + "  ".join(text[:4]))
            print("     " + "  ".join(text[4:]))
    print("  the worst one-sided share over the cases, for each way of drawing the phases, candidate and form:")
    for span_name in worst:
        for n in names:
            print(f"    {span_name:17s} {n[0]}, form {n[1]}: {worst[span_name][n]:.4f}")
        for form in (1, "joined"):
            j, r = worst[span_name][("jackknife", form)], worst[span_name][("resampling", form)]
            smaller = "resampling" if r < j else "jackknife" if j < r else "neither: the two are equal"
            print(f"    {span_name:17s} form {form}: the candidate with the smaller worst one-sided share is {smaller}")
    return per_case


def report_precision(records):
    print("== The mean and the spread of A0 over the repeats, evenly spread phases, form 1")
    w = lib.a0_weights(PERIODS, 1)
    skipped = ("drawn", "one period", "band base, drawn")
    for case_name in [c for c in dict.fromkeys(r[1] for r in records) if c not in skipped]:
        rows = [r for r in records if r[0] == "uniform" and r[1] == case_name]
        est = np.array([r[3][("estimate", 1)] for r in rows])
        truth = rows[0][3]["truth"]
        n = len(est)
        mean, sd = float(est.mean()), float(est.std(ddof=1))
        half = lib.NORMAL_975 * sd / math.sqrt(n)
        t = float(case_name.split(": ")[-1].split(" ")[0]) if ":" in case_name else float(case_name.split(" ")[0])
        pair_terms = [(wi * lib.kept_cycle_share(t, p) ** 2 * (p / t) * ORBIT) ** 2 / (N_REPLICATES * (N_REPLICATES - 1))
                      for wi, p in zip(w, PERIODS)]
        hs = [h_matrix(p, t, RANGE_10_20) for p in PERIODS]
        linear_terms = [wi * wi * 2.0 * (h[0, 1] ** 2 + h[0, 2] ** 2) / N_REPLICATES for wi, h in zip(w, hs)]
        formula = math.sqrt(sum(pair_terms) + sum(linear_terms))
        pairs_only = math.sqrt(sum(pair_terms))
        ratio = sd / formula if formula > 0 else math.nan
        ratio_half = lib.NORMAL_975 * ratio / math.sqrt(2.0 * (n - 1))
        halves = {c: np.median([0.5 * (r[3][(c, 1)][1] - r[3][(c, 1)][0]) for r in rows]) / sd
                  for c in ("jackknife", "resampling")}
        print(f"  T_o = {case_name}: mean less truth {mean - truth:+.4e}, its interval half-width {half:.4e}"
              f" (known answer: contains 0); sd {sd:.4e} against the formula {formula:.4e} (pairs only {pairs_only:.4e}),"
              f" ratio {ratio:.4f}"
              f" +- {ratio_half:.4f} (known answer: contains 1); median half-width over sd: jackknife"
              f" {halves['jackknife']:.3f}, resampling {halves['resampling']:.3f}")


def report_sizes(sizes_records):
    print("== The share of repeats in which all five sizes read as 'no persistent part seen' (T_o drawn)")
    out = {}
    for span_name in spans_in(sizes_records):
        rows = [r for r in sizes_records if r[0] == span_name]
        for c in ("jackknife", "resampling"):
            for form in (1, "joined"):
                seen = [all(lib.sign_by_interval(s[(c, form)]) == "zero" for s in r[2]) for r in rows]
                out[(span_name, c, form)] = float(np.mean(seen))
                print(f"  {span_name:17s} {c}, form {form}: {np.mean(seen):.4f} of {len(rows)}")
    print("  (no known answer; about 0.77 for five independent intervals of 95 percent)")
    return out


def steady_control(repeats, found):
    """Step 8: A0 behind a steady leader, from one path binned at the five periods and from five separate paths."""
    print("== The steady-leader control: one path binned five ways against five separate paths, extra over 600 s")
    w = lib.a0_weights(PERIODS, 1)
    base = ("steady", 15.0)
    for t in FIXED_T + tuple(found.values()):
        hs = [h_matrix(p, t, base) for p in PERIODS]
        one, separate = [], []
        for rep in range(repeats):
            rng = rng_of(3, rep, int(t * 100))
            phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
            shared = draw_phases(rng, 600.0, t, phi0, N_REPLICATES)
            one.append(sum(wi * Period(factor(shared), h, np.ones((1, N_REPLICATES)), np.ones((1, N_REPLICATES)),
                                       np.ones(1)).pairs for wi, h in zip(w, hs)))
            separate.append(sum(wi * Period(factor(draw_phases(rng, 600.0, t, phi0, N_REPLICATES)), h,
                                            np.ones((1, N_REPLICATES)), np.ones((1, N_REPLICATES)), np.ones(1)).pairs
                                for wi, h in zip(w, hs)))
        ratio = float(np.std(separate, ddof=1) / np.std(one, ddof=1))
        print(f"  T_o = {t:7.2f} s: sd of A0 from five separate paths over that from one path: {ratio:.4f}")


# ---------------------------------------------------------------------------------------------------------------------
# Steps 9 and 10: paths with identical replicates, and the reading
# ---------------------------------------------------------------------------------------------------------------------

def identical_paths():
    print("== Paths with identical replicates")
    lag = lib.ovm_lag_area(*RANGE_10_20, PERIODS)
    terms = {2: 400.0, 3: 2.0e5, 4: 5.0e7, 5: 2.0e10}
    contained, total = 0, 0
    for constant in (0.0, 8.75):
        for powers in [(2,), (3,), (4,), (5,), (2, 3), (2, 3, 4, 5)]:
            for sign in (1.0, -1.0):
                areas = constant + lag + sum(sign * terms[k] * PERIODS ** -float(k) for k in powers)
                a0 = lib.fit_a0(PERIODS, areas, 4)
                lo, hi = lib.a0_span(PERIODS, areas)
                total += 1
                contained += int(lo <= constant <= hi)
                exact = max(powers) <= 3
                print(f"  constant {constant:5.2f}, terms {powers}, sign {sign:+.0f}: A0 of form 4 {a0:+.6f}"
                      f"{' (known answer: the constant)' if exact else ''}; span [{lo:+.4f}, {hi:+.4f}]")
    print(f"  the span over the four forms contains the true constant on {contained} of {total} paths")


def lag_paths(seed=5):
    """One hundred lag paths with terms in 1/P^3 and 1/P^5 of one sign and a small term in 1/P^2, at each size.

    The first term is a1 / P with a1 the lag area of the optimal velocity model times a factor from 0.25 to 2. The
    relaxation time tau_r is drawn from 0.5 to 10 s, the screen's limit, and the terms are a1 (2 pi tau_r)^2 / P^3
    and a1 (2 pi tau_r)^4 / P^5, both positive. The term in 1/P^2 is a1 times 0.01 times 320 s, a correction of one
    percent at 320 s of the size that the step could add. Every term scales with the square of the size."""
    rng = rng_of(4, seed)
    out = []
    for _ in range(100):
        scale = rng.uniform(0.25, 2.0)
        tau_r = rng.uniform(0.5, 10.0)
        per_size = []
        for base in SIZES:
            a1 = scale * lib.ovm_lag_area(*base, 1.0)
            per_size.append(a1 / PERIODS + a1 * 0.01 * 320.0 / PERIODS ** 2
                            + a1 * (2 * math.pi * tau_r) ** 2 / PERIODS ** 3
                            + a1 * (2 * math.pi * tau_r) ** 4 / PERIODS ** 5)
        out.append(per_size)
    return out


def control_areas():
    """The exact areas of the four controls at each size and period."""
    out = {"optimal velocity model": [lib.ovm_lag_area(*b, PERIODS) for b in SIZES],
           "matching band": [np.full(len(PERIODS), lib.matching_band_area(*b)) for b in SIZES],
           "coasting band": [np.full(len(PERIODS), lib.coasting_band_area(*b)) for b in SIZES],
           "Laval and Leclercq's model": [np.array([lib.laval_leclercq_area(b[0], b[1], float(p)) for p in PERIODS])
                                          for b in SIZES]}
    return out


def read_identical(per_size, level, known_change=0.0):
    """The reading of identical replicates; the change with size is read after subtracting a known change."""
    a0 = [lib.fit_a0(PERIODS, a, lib.IDENTICAL_FORM) for a in per_size]
    signs = [lib.sign_by_level(x, lv) for x, lv in zip(a0, level)]
    change = lib.sign_by_level(a0[-1] - a0[0] - known_change, max(level))
    return lib.reading_of_vector(signs, change), a0


def step10():
    print("== Lag paths and the four controls through the reading for identical replicates")
    paths = lag_paths()
    controls = control_areas()
    a0 = np.array([[lib.fit_a0(PERIODS, a, lib.IDENTICAL_FORM) for a in p] for p in paths])
    ovm_a0 = np.array([lib.fit_a0(PERIODS, a, lib.IDENTICAL_FORM) for a in controls["optimal velocity model"]])
    readings = {}
    for i, p in enumerate(paths):
        others = np.delete(np.abs(a0), i, axis=0)
        level = np.maximum(others.max(axis=0), np.abs(ovm_a0))
        r, _ = read_identical(p, level)
        readings[r] = readings.get(r, 0) + 1
    print(f"  the lag paths, each read against a level that leaves it out: {readings}"
          f"  (known answer: '{lib.READING_NONE_SEEN}' for 99 of 100, since the path with the largest A0 exceeds the"
          f" largest of the others by construction)")
    level_all = np.maximum(np.abs(a0).max(axis=0), np.abs(ovm_a0))
    print(f"  the level at each size: {np.array2string(level_all, precision=4)}")
    for name, per_size in controls.items():
        level = np.abs(a0).max(axis=0) if name == "optimal velocity model" else level_all
        known = 0.0
        if name == "Laval and Leclercq's model":
            exact = [lib.fit_a0(PERIODS, a, lib.IDENTICAL_FORM) for a in per_size]
            known = exact[-1] - exact[0]
        r, values = read_identical(per_size, level, known)
        print(f"  {name}: A0 over the sizes {np.array2string(np.array(values), precision=4)}; reading: {r}")
    ratios_lo, ratios_hi = [], []
    for p in paths:
        lo, hi = lib.a0_span(PERIODS, p[-1])
        ratios_lo.append(lo / p[-1][-1])
        ratios_hi.append(hi / p[-1][-1])
    interval = lib.median_interval_of_ranges(ratios_lo, ratios_hi)
    print(f"  the carrying interval of the row on lag, A0 over the area at 1,280 s, range 10 to 20 m/s:"
          f" [{interval[0]:+.5f}, {interval[1]:+.5f}], coverage {interval[2]:.3f}; contains 0:"
          f" {interval[0] <= 0.0 <= interval[1]}; contains 1: {interval[0] <= 1.0 <= interval[1]}")
    own = sum(lo <= 0.0 <= hi for lo, hi in zip(ratios_lo, ratios_hi))
    print(f"  lag paths whose own span contains 0: {own} of {len(paths)}")


# ---------------------------------------------------------------------------------------------------------------------
# Step 11: the short model of the regime
# ---------------------------------------------------------------------------------------------------------------------

SHORT_CC0 = 1.75
SHORT_MID = {"cc1": 1.75, "cc2": 4.5, "cc7": 0.55, "cc8": 3.0}
SHORT_BOX = {"cc1": (0.5, 3.0), "cc2": (1.0, 8.0), "cc7": (0.1, 1.0), "cc8": (1.0, 5.0)}
STEADY_SPEEDS = (6.0, 12.0, 20.0)


def short_vectors():
    names = list(SHORT_BOX)
    out = [("midpoint", SHORT_MID)]
    for i in range(16):
        corner = {n: SHORT_BOX[n][(i >> j) & 1] for j, n in enumerate(names)}
        out.append((f"corner {i:2d}", corner))
    return out


def part1_starts(v):
    s_ref = 2.0 + v
    spacings = 0.5 * s_ref * (6.0 ** (np.arange(40) / 39.0))
    speeds = (v, v + 1.0, max(v - 1.0, 0.0))
    return [(s, u) for u in speeds for s in spacings]


def short_steady(dtype):
    """Every vector behind steady leaders from the first part's 120 starts, at k of 1, 2, 4, 8 and 16, for 3,600 s."""
    vectors = short_vectors()
    lanes = [(vi, v, s, u) for vi in range(len(vectors)) for v in STEADY_SPEEDS for s, u in part1_starts(v)]
    params = {n: np.array([vectors[vi][1][n] for vi, *_ in lanes], dtype=dtype) for n in SHORT_MID}
    cc = (dtype(SHORT_CC0), params["cc1"], params["cc2"], params["cc7"], params["cc8"])
    v_l = np.array([lane[1] for lane in lanes])
    results = {}
    for k in lib.PART1_KS:
        dt = 0.1 / k
        steps = 36000 * k
        window_first = 24000 * k
        x = -np.array([lane[2] for lane in lanes])
        v = np.array([lane[3] for lane in lanes], dtype=dtype)
        acc = {"n": 0, "st": 0.0, "ss": 0.0, "stt": 0.0, "sts": 0.0, "dv_lo": np.full(len(lanes), np.inf),
               "dv_hi": np.full(len(lanes), -np.inf), "v_lo": np.full(len(lanes), np.inf),
               "regimes": np.zeros((3, len(lanes)))}
        for j in range(steps):
            t_next = (j + 1) * dt
            x, v, regime = lib.short_model_step(x, v, v_l * (j * dt), v_l, cc, dt, dtype)
            if j + 1 > window_first:
                s = v_l * t_next - x
                dv = v_l - v.astype(float)
                tt = t_next - 3000.0
                acc["n"] += 1
                acc["st"] += tt
                acc["stt"] += tt * tt
                acc["ss"] = acc["ss"] + s
                acc["sts"] = acc["sts"] + tt * s
                acc["dv_lo"] = np.minimum(acc["dv_lo"], dv)
                acc["dv_hi"] = np.maximum(acc["dv_hi"], dv)
                acc["v_lo"] = np.minimum(acc["v_lo"], v.astype(float))
                acc["regimes"][regime, np.arange(len(lanes))] += 1
        n = acc["n"]
        slope = (n * acc["sts"] - acc["st"] * acc["ss"]) / (n * acc["stt"] - acc["st"] ** 2)
        results[k] = {"slope": slope, "amplitude": acc["dv_hi"] - acc["dv_lo"], "r": v_l - acc["v_lo"],
                      "regimes": acc["regimes"] / n, "y": params["cc7"].astype(float) * dt}
    return vectors, lanes, params, results


def span_of(x):
    """The smallest and the largest value of an array, or 'none' for an empty one."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return "none"
    return f"{x.min():+.4g} to {x.max():+.4g} (median {np.median(x):+.4g}, {x.size} runs)"


def report_short_steady(dtype_name, vectors, lanes, params, results):
    print(f"  behind steady leaders, {dtype_name}: {len(lanes)} runs at each k")
    cc7, cc8 = params["cc7"].astype(float), params["cc8"].astype(float)
    for k, r in results.items():
        y = r["y"]
        reg = r["regimes"]
        band = reg[lib.SHORT_FOLLOWING] == 1.0
        lower = (reg[lib.SHORT_EMERGENCY] > 0) & (reg[lib.SHORT_FREE] == 0)
        upper = (reg[lib.SHORT_FREE] > 0) & (reg[lib.SHORT_EMERGENCY] == 0)
        other = ~(band | lower | upper)
        q = r["amplitude"] / y
        known = r["r"] - y / 2.0
        drift = r["slope"] / (y / 2.0)
        speed_start = np.array([lane[3] for lane in lanes])
        v_l = np.array([lane[1] for lane in lanes])
        near = np.abs(speed_start - v_l) <= 1.0
        print(f"    k = {k:2d}: runs in the band {band.sum()}, on the lower edge {lower.sum()}, on the upper edge"
              f" {upper.sum()}, elsewhere {other.sum()}")
        upper_q = q / (1 + cc8 / cc7)
        print(f"      q in the band: {span_of(q[band])} (known 1); on the lower edge: {span_of(q[lower])} (known 2);"
              f" on the upper edge, q over 1 + cc8/cc7: {span_of(upper_q[upper])} (known at most 1)")
        print(f"      rate of the gap less (r - cc7 dt/2), in the band, size: {span_of(np.abs(r['slope'] - known)[band])}"
              f" m/s, against cc7 dt/2 of {span_of(y[band] / 2)} m/s")
        print(f"      rate over cc7 dt/2, in the band, starts at the leader's speed and 1 m/s to either side:"
              f" {span_of(drift[band & near])} (known: within -1 and 1); every run: {span_of(drift)}")
    return {k: (r["slope"], r["amplitude"]) for k, r in results.items()}


def cosine_lanes():
    vectors = short_vectors()
    return vectors, [(vi, p, b) for vi in range(len(vectors)) for p in PERIODS for b in SIZES]


def short_cosine(dtype, k):
    """Every vector behind the cosine leaders of the five periods and sizes at one k; the loop per cycle."""
    vectors, lanes = cosine_lanes()
    params = {n: np.array([vectors[vi][1][n] for vi, *_ in lanes], dtype=dtype) for n in SHORT_MID}
    cc = (dtype(SHORT_CC0), params["cc1"], params["cc2"], params["cc7"], params["cc8"])
    period = np.array([lane[1] for lane in lanes])
    v_max = np.array([lane[2][0] for lane in lanes])
    v_min = np.array([lane[2][1] for lane in lanes])
    vbar, r = 0.5 * (v_max + v_min), 0.5 * (v_max - v_min)
    omega = 2 * math.pi / period
    dt = 0.1 / k
    s_ref = 2.0 + v_max
    x = -1.5 * s_ref
    v = v_max.astype(dtype)
    steps = int(math.ceil((WARM + KEPT_LAST * period.max()) / dt)) + 1
    n = len(lanes)
    first_s, first_v = np.full(n, np.nan), np.full(n, np.nan)
    last_s, last_v = np.full(n, np.nan), np.full(n, np.nan)
    shoelace = np.zeros(n)
    regimes = np.zeros((3, n))
    band_stats = np.zeros((5, n))

    def leader(t):
        after = t - WARM
        if after < 0:
            return v_max * t, v_max
        return v_max * WARM + vbar * after + r / omega * np.sin(omega * after), vbar + r * np.cos(omega * after)

    x_l, v_l = leader(0.0)
    for j in range(steps):
        x, v, regime = lib.short_model_step(x, v, x_l, v_l, cc, dt, dtype)
        t = (j + 1) * dt
        x_l, v_l = leader(t)
        tau = (t - WARM) / period
        kept = (tau >= KEPT_FIRST) & (tau < KEPT_LAST)
        if not kept.any():
            continue
        s = x_l - x
        vf = v.astype(float)
        fresh = kept & np.isnan(first_s)
        first_s = np.where(fresh, s, first_s)
        first_v = np.where(fresh, vf, first_v)
        cont = kept & ~fresh
        shoelace += np.where(cont, last_v * s - vf * last_s, 0.0)
        last_s = np.where(kept, s, last_s)
        last_v = np.where(kept, vf, last_v)
        regimes[regime, np.arange(n)] += kept
        inside = kept & (regime == lib.SHORT_FOLLOWING)
        band_stats += np.where(inside, np.array([np.ones(n), v_l, s, v_l * v_l, v_l * s]), 0.0)
    cycles = KEPT_LAST - KEPT_FIRST
    area = -0.5 * (shoelace + last_v * first_s - first_v * last_s) / cycles
    m, sx, sy, sxx, sxy = band_stats
    slope = (m * sxy - sx * sy) / np.where(m * sxx - sx * sx > 0, m * sxx - sx * sx, np.nan)
    return {"area": area, "net": (last_s - first_s) / cycles, "regimes": regimes / regimes.sum(axis=0),
            "band_slope": slope / dt, "dt": dt, "steps": steps * n}


def report_short_cosine(dtype_name, by_k):
    vectors, lanes = cosine_lanes()
    print(f"  behind the cosine leaders, {dtype_name}: {len(lanes)} runs at each k;"
          f" steps taken: {sum(r['steps'] for r in by_k.values())}")
    index = {lane: i for i, lane in enumerate(lanes)}
    for vi, (name, p) in enumerate(vectors):
        width = p["cc2"] / p["cc1"]
        for base in SIZES:
            d = base[0] - base[1]
            idx = [index[(vi, period, base)] for period in PERIODS]
            a0 = {k: lib.fit_a0(PERIODS, r["area"][idx], 1) for k, r in by_k.items()}
            band = lib.band_value(p["cc1"], p["cc2"], d)
            net = max(abs(by_k[k]["net"][i]) for k in by_k for i in idx)
            if band != 0.0:
                rr = {k: a0[k] / band for k in a0}
                limit = lib.step_limit(rr[16], rr[64]) if 16 in rr and 64 in rr else math.nan
                first = {k: lib.band_value_first_correction(p["cc1"], p["cc2"], d, by_k[k]["dt"]) / band - 1
                         for k in a0}
                second = {k: lib.band_value_second_term(p["cc1"], p["cc2"], d, p["cc8"], by_k[k]["dt"]) / band - 1
                          for k in a0}
                print(f"    {name} D = {d:4.1f}, cc2/cc1 = {width:6.3f}: R - 1 at k = "
                      + ", ".join(f"{k}: {rr[k] - 1:+.5f}" for k in rr)
                      + f"; limit (4 R64 - R16)/3 - 1 = {limit - 1:+.5f}; first correction "
                      + ", ".join(f"{first[k]:+.5f}" for k in first) + "; second term "
                      + ", ".join(f"{second[k]:+.5f}" for k in second))
            else:
                print(f"    {name} D = {d:4.1f}, cc2/cc1 = {width:6.3f}: A0 over cc2 D at k = "
                      + ", ".join(f"{k}: {a0[k] / (p['cc2'] * d):+.3e}" for k in a0)
                      + f"; largest net change of the gap per cycle {net:.3e} m")
    slopes = np.concatenate([r["band_slope"][np.isfinite(r["band_slope"])
                                             & (r["regimes"][lib.SHORT_FOLLOWING] == 1.0)] for r in by_k.values()])
    if slopes.size:
        print(f"  the slope of the gap against the leader's speed over runs wholly in the band, over dt:"
              f" {span_of(slopes)} (known 1.5 in size)")


def short_model(which):
    print("== The short model of the regime: a vector that meets the four conditions")
    for dtype, dtype_name in ((np.float32, "single precision"), (np.float64, "double precision")):
        if which in ("all", "steady"):
            vectors, lanes, params, results = short_steady(dtype)
            report_short_steady(dtype_name, vectors, lanes, params, results)
        if which in ("all", "cosine"):
            by_k = {k: short_cosine(dtype, k) for k in (4, 16, 64)}
            report_short_cosine(dtype_name, by_k)


# ---------------------------------------------------------------------------------------------------------------------
# Step 12: four series of amplitudes
# ---------------------------------------------------------------------------------------------------------------------

def series():
    print("== Four series of amplitudes over k")
    a = 1.0
    level = {k: 0.0 for k in lib.PART1_KS}
    made = {"a (1 + 0.05/k)": {k: a * (1 + 0.05 / k) for k in lib.PART1_KS},
            "(a/k)(1 + 0.05/k)": {k: a / k * (1 + 0.05 / k) for k in lib.PART1_KS},
            "(a/k)(1 + 0.05 (-1)^j)": {k: a / k * (1 + 0.05 * (-1) ** j) for j, k in enumerate(lib.PART1_KS)}}
    for doubled in lib.PART1_KS:
        made[f"a/k, and 2a/k at k = {doubled}"] = {k: (2 if k == doubled else 1) * a / k for k in lib.PART1_KS}
    for name, amp in made.items():
        e = lib.run_exponents(amp)
        print(f"  {name}: exponents {e[0]:+.4f} and {e[1]:+.4f}, step ratio {amp[16] / amp[1]:.4f}:"
              f" {lib.describe_amplitude(amp, level)}")
    print("  (known answers: keeps its size; of the size of the step; recorded; of the size of the step, and on the"
          " divide where the doubled k is 16)")


# ---------------------------------------------------------------------------------------------------------------------
# The shares on the exact binning
# ---------------------------------------------------------------------------------------------------------------------

# The cases of the run on the exact binning: a drawn period, two fixed ones and one period carrying the oscillation.
EXACT_CASES = (("drawn", None), ("31.7 s", 31.7), ("97 s", 97.0), ("one period", "one period"))
EXACT_SPANS = (("uniform", None), ("extra over 600 s", 600.0))


def exact_matrix(period, osc_period, base, tws, phases):
    """The pair matrix of replicates binned by the exact closed form of the program's binning."""
    rows = [exact_binning(tw, period, base, osc_period, ph) for tw, ph in zip(tws, phases)]
    return lib.pair_matrix(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))


def exact_phases(rng, span, phi0):
    """The warm-ups and the oscillation's phases at time zero: drawn per replicate for evenly spread phases, and the
    one phase of the repeat with a warm-up extra over the span otherwise."""
    tws = WARM + 600.0 * rng.random(N_REPLICATES)
    if span is None:
        return tws, rng.uniform(0.0, 2.0 * math.pi, N_REPLICATES)
    return WARM + span * rng.random(N_REPLICATES), np.full(N_REPLICATES, phi0)


def exact_a0(matrices, counts, truth):
    """The intervals of A0 of each form and the joined ones, keyed as a0_of keys them."""
    out = {"truth": truth}
    joined = {"jackknife": [], "resampling": []}
    for form in lib.JOINED_FORMS:
        w = lib.a0_weights(PERIODS, form)
        est, *jack = lib.a0_jackknife_interval(matrices, w)
        _, *res = lib.a0_resample_interval(matrices, w, counts)
        out[("jackknife", form)] = tuple(jack)
        out[("resampling", form)] = tuple(res)
        out[("estimate", form)] = est
        joined["jackknife"].append(tuple(jack))
        joined["resampling"].append(tuple(res))
    for name in joined:
        out[(name, "joined")] = lib.joined_interval(joined[name])
    return out


def exact_task(job):
    """One repeat of one way of drawing the phases on the exact binning: every case, and the five sizes."""
    rep, span_index = job
    span_name, span = EXACT_SPANS[span_index]
    rng = rng_of(7, rep, span_index)
    drawn_t = float(math.exp(rng.uniform(math.log(T_LOW), math.log(T_HIGH))))
    phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
    counts = [rng.multinomial(N_REPLICATES, np.full(N_REPLICATES, 1.0 / N_REPLICATES), size=lib.RESAMPLES)
              for _ in PERIODS]
    truth = base_truth(RANGE_10_20, None)
    records = []
    for case_name, case_t in EXACT_CASES:
        osc = periods_of_case(case_t, drawn_t)
        matrices = []
        for p, t in zip(PERIODS, osc):
            tws, phases = exact_phases(rng, span, phi0)
            matrices.append(exact_matrix(p, t, RANGE_10_20, tws, phases))
        records.append((span_name, case_name, drawn_t, exact_a0(matrices, counts, truth)))
    sizes = []
    for base in SIZES:
        matrices = []
        for p in PERIODS:
            tws, phases = exact_phases(rng, span, phi0)
            matrices.append(exact_matrix(p, drawn_t, base, tws, phases))
        sizes.append(exact_a0(matrices, counts, base_truth(base, None)))
    return records, (span_name, drawn_t, sizes)


def exact_shares(repeats, workers):
    """The shares of the intervals on the exact binning, in parallel processes."""
    import concurrent.futures
    print(f"== The shares on the exact binning: {repeats} repeats for each way of drawing the phases, "
          f"{len(EXACT_CASES)} cases and the five sizes; binnings of one replicate and period: "
          f"{repeats * len(EXACT_SPANS) * (len(EXACT_CASES) + len(SIZES)) * len(PERIODS) * N_REPLICATES}")
    jobs = [(rep, s) for rep in range(repeats) for s in range(len(EXACT_SPANS))]
    records, sizes_records = [], []
    results = [None] * len(jobs)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(exact_task, job): i for i, job in enumerate(jobs)}
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            results[futures[future]] = future.result()
            if done % 20 == 0:
                print(f"  {done} of {len(jobs)} jobs done", flush=True)
    for rec, sizes in results:
        records.extend(rec)
        sizes_records.append(sizes)
    return report_coverage(records), report_sizes(sizes_records)


# The way of drawing the phases that the program's warm-ups give, 300 s plus a uniform extra over 600 s, and the
# interval of an area that the reports use, the resampling of replicates joined over the forms 1, 2 and 3.
PROGRAM_SPAN = "extra over 600 s"
INTERVAL_IN_USE = ("resampling", "joined")


def write_shares(path, form, repeats, per_case, sizes):
    """The shares that the reports of the second part print beside every interval and reading: for the program's way of
    drawing the phases and the interval in use, the shares of repeats in which the interval contains the truth, lies
    wholly above it and lies wholly below it, in every case of T_o and as their range over the cases, and the share
    of repeats in which all five sizes read as no persistent part seen."""
    cases = {name: list(by_name[INTERVAL_IN_USE]) for name, by_name in per_case[PROGRAM_SPAN].items()}
    # The range is over the cases of the oscillation's period alone: not over the groups of the drawn case by its
    # period, which are parts of a case, nor over the band's base path, which is another path than the cases'.
    of_period = {name: v for name, v in cases.items() if name != "band base, drawn" and not name.startswith("drawn in")}
    names = ("contains", "above", "below")
    shares = {"form": form, "repeats": repeats, "span": PROGRAM_SPAN, "interval": list(INTERVAL_IN_USE),
              "cases": cases, "range_over": sorted(of_period),
              "range": {n: [min(v[i] for v in of_period.values()), max(v[i] for v in of_period.values())]
                        for i, n in enumerate(names)},
              "none_seen": sizes.get((PROGRAM_SPAN, *INTERVAL_IN_USE))}
    pathlib.Path(path).write_text(json.dumps(shares, indent=2) + "\n", encoding="ascii", newline="\n")


# ---------------------------------------------------------------------------------------------------------------------

def parse(argv):
    p = argparse.ArgumentParser(description="The synthetic check of the second part's measure of the loop.")
    p.add_argument("--repeats", type=int, default=5000)
    p.add_argument("--full-binnings", type=int, default=300)
    p.add_argument("--short-model", choices=("all", "steady", "cosine", "none"), default="all")
    p.add_argument("--sections", choices=("all", "statistics", "short", "exact"), default="all",
                   help="statistics: everything but the short model; short: the short model alone; exact: the shares "
                        "on the exact binning alone")
    p.add_argument("--exact-repeats", type=int, default=300)
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--shares-out", type=pathlib.Path,
                   help="a file, which must not exist, for the shares that the reports print, with --sections all, "
                        "statistics or exact")
    args = p.parse_args(argv)
    if args.shares_out is not None and (args.shares_out.exists() or args.sections == "short"):
        p.error("--shares-out names a file that exists, or is given with --sections short")
    if args.repeats < 2 or args.full_binnings < 10:
        p.error("at least 2 repeats and 10 full binnings")
    return args


def main(argv):
    args = parse(argv)
    print(f"numpy {np.__version__}; {N_REPLICATES} replicates, cycles {KEPT_FIRST} to {KEPT_LAST - 1} kept,"
          f" {args.repeats} repeats, {lib.RESAMPLES} resamples")
    if args.sections == "short":
        short_model(args.short_model)
        return 0
    if args.sections == "exact":
        per_case, sizes = exact_shares(args.exact_repeats, args.workers)
        if args.shares_out is not None:
            write_shares(args.shares_out, "exact", args.exact_repeats, per_case, sizes)
        return 0
    print_numbers()
    if not gate(args.full_binnings):
        print("The full binning does not equal the exact closed form. Nothing else of the check is read.")
        return 3
    found = scan_t()
    exact_biases(found)
    cases = t_cases(found)
    cache = Cache()
    cache.truth = {b: base_truth(b, None) for b in SIZES + (BAND_BASE,)}
    records, sizes_records = [], []
    for rep in range(args.repeats):
        one_repeat(rep, cases, cache, records, sizes_records)
    evaluations = len(records) * len(PERIODS) + len(sizes_records) * len(SIZES) * len(PERIODS)
    print(f"== Repeats: {args.repeats}; evaluations of one period: {evaluations}; resampled draws of one period:"
          f" {evaluations * lib.RESAMPLES}")
    per_case = report_coverage(records)
    report_precision(records)
    sizes = report_sizes(sizes_records)
    if args.shares_out is not None:
        write_shares(args.shares_out, "continuous", args.repeats, per_case, sizes)
    steady_control(min(args.repeats, 2000), found)
    identical_paths()
    step10()
    series()
    if args.sections == "all" and args.short_model != "none":
        short_model(args.short_model)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
