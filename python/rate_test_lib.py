"""Shared pieces of the test of equilibria and hysteresis: closed forms, fits, intervals, readings and readers.

This module holds what the scripts of the test share and computes nothing on its own. It reads no file except
through the readers at the end.

The leader of the second part holds v_max until t_w = 300 s plus a random extra, and then its speed follows
    v_l(t) = vbar + r cos(2 pi (t - t_w) / P),   vbar = (v_max + v_min) / 2,   r = (v_max - v_min) / 2,
with the position its exact integral. The loop area is the closed integral of s dv over the follower's path in the
plane of speed and spacing. It is positive when the follower keeps a larger spacing while speeding up than while
slowing at the same speed. The usual shoelace sum, half the sum of v_i s_(i+1) - v_(i+1) s_i, equals minus that
integral, so `loop_area` takes its negative.

Closed forms, in m^2/s:
    optimal velocity model, lag      A = tau T 2 pi^2 r^2 / P
    matching band, slow limit        A = -(T2 - T1)(T1^2 v_max^2 - T2^2 v_min^2) / (2 T1 T2) if T1 v_max > T2 v_min,
                                     and zero otherwise
    coasting band, slow limit        A = (T2 - T1)(v_max^2 - v_min^2) / 2
    Laval and Leclercq's model       the exact area of the model's path behind the same leader, by quadrature
The first term of Laval and Leclercq's area, 2 alpha eps D^2 with D = d_N + tau_N v at the trigger, is given as
`laval_leclercq_first_term` for the test of the closed forms.

Laval and Leclercq's model. The follower's position is x_f(t) = x_l(t - eta tau_N) - eta d_N
and its speed v_f(t) = v_l(t - eta tau_N)(1 - etadot tau_N) - etadot d_N, with tau_N = 1 s, d_N = 7 m, alpha = 0.3
and eps = 0.02 per second. eta starts at 1. A driver at eta = 1 enters the mode when the leader's acceleration, its
change of speed over the previous step divided by the step and zero at the first step, is negative, and the driver
has seen an acceleration of zero or more while at eta = 1 since it last left the mode. In the mode eta rises at eps to
1 + alpha, clamped there, and then falls at eps back to 1, clamped there, after which the driver is idle and has not
yet seen such an acceleration. etadot is +eps while eta rises, -eps while it falls and zero when idle, taken after the
step's update. The quadrature evaluates the leader's position and speed exactly at the delayed times, from the same
formulas as the leader's, and steps eta on a fine grid of QUADRATURE_STEP seconds. The warm-up extra is taken as
zero, since the area of a cycle does not depend on where the cycle falls in time once the warm-up has passed.

The fit of the second part is A = A0 + A1 / P + ... by least squares over the five longest periods, in one of the
four forms of FIT_FORMS. The area of a leader is the mean of the pair areas of different replicates, and its interval
comes from the jackknife or from resampling the replicates, as the functions below describe.

The intelligent driver model, with Delta v = v_l - v:
    a = A (1 - (v / v0)^4 - (s* / s)^2),   s* = s0 + v T - v Delta v / (2 sqrt(A b)),
whose partial derivatives at equilibrium give c(v) = (1 - a_dv s_e') / a_s, and the lag area of one cycle is the
integral of c(v_l) v_l_dot^2 over it. Here a_s is the derivative in the spacing, a_dv in Delta v, a_v in the
follower's own speed with Delta v held, s_e(v) = (s0 + v T) / sqrt(1 - (v / v0)^4) the equilibrium spacing and s_e'
its derivative. The follower's equations linearized about equilibrium behind a leader at constant speed have the
matrix [[0, -1], [a_s, a_v - a_dv]] in the state (spacing, speed). The screen of a vector for a range of speeds: the
desired speed exceeds the top of the range by more than 5 m/s; c keeps one sign over the range and its smallest size
is at least a fifth of its largest; and the largest value of -1 / Re(lambda) over the eigenvalues is below 10 s at
every speed of the range. c and the eigenvalues are evaluated on SCREEN_GRID_POINTS speeds spread evenly over the
range, ends included.

Ni's longitudinal control model, with the parameters A, V, b, B, tau and m in member order, the leader's length L of
NI_LEADER_LENGTH and the effective length l = L + m, reads the state a reaction time tau back:
    a(t) = A (1 - v / V - exp(1 - s / s*)),   s* = max(l, v^2 / (2 b) - u^2 / (2 B) + v tau + l),
with s the spacing front to front, the gap plus L, and u the leader's speed. In equilibrium s_e(v) = s*_e (1 - ln(1 -
v / V)) with s*_e = max(l, gamma v^2 + v tau + l) and gamma = (1 / b - 1 / B) / 2. With E = 1 - v / V, its partial
derivatives at equilibrium are f_s = A E / s*, f_u = A E s u / (B s*^2) and f_v = -A / V - A E s (v / b + tau) / s*^2,
and where the floor binds f_u is zero and f_v is -A / V. s_e' = -(f_v + f_u) / f_s and c(v) = (1 - f_u s_e') / f_s, as
for the intelligent driver model with f_u in place of a_dv. The delay does not enter c. Behind a steady leader the
linearized follower has solutions exp(lambda t) where lambda^2 exp(lambda tau) - f_v lambda + f_s = 0, and its
relaxation time is -1 over the real part of the rightmost root. The screen of Ni's model adds to the screen above the
condition that the speed -tau / gamma at which the floor of s* starts to bind, where gamma is negative, is not in the
range, and takes the relaxation time from the rightmost root with the delay.
"""
import csv
import functools
import math
import pathlib
from fractions import Fraction

import numpy as np

# The second part's grids.
# Period i is 20 * 2^(i/2) s, computed as the program computes it, so that the two agree to the bit.
PERIODS = tuple(20.0 * 2.0 ** (i / 2.0) for i in range(13))
LONGEST_PERIODS = PERIODS[-5:]
PERIOD_RANGES = ((20.0, 10.0), (8.0, 2.0))
SIZE_V_MAX = 20.0
SIZE_V_MINS = (18.0, 16.0, 14.0, 12.0, 10.0)
STEADY_REPEATS = 8
STEADY_SPEEDS = (15.0, 5.0, 19.0, 18.0, 17.0, 16.0)
WARM_UP = 300.0
WARM_UP_EXTRA = 600.0
CYCLES = 8
DROPPED_CYCLES = 2
MOST_BINS = 25000
PART2_STEPS = (1, 4, 16)
LIMIT_STEP = 64
LIMIT_ARM = "w99_sumo_memoryless"
FRAMES_PER_SECOND = 10

# The first part's grid.
PART1_SPEEDS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 32.0)
COMMON_SPEEDS = 13
FAST_LEADER_ARMS = ("ovm", "idm", "ni", "ni_double")
STARTS_PER_MEMORY = 120
STARTS_AT_LEADER_SPEED = 40

# The boxes of the parameters, as the library's models allow them.
W99_BOX = (("cc0", 0.5, 3.0), ("cc1", 0.5, 3.0), ("cc2", 1.0, 8.0), ("cc3", -20.0, -2.0), ("cc4", -1.0, -0.1),
           ("cc5", 0.1, 1.0), ("cc6", 0.0, 20.0), ("cc7", 0.1, 1.0), ("cc8", 1.0, 5.0), ("cc9", 0.5, 3.0))
IDM_BOX = (("v0", 21.7, 30.7), ("s0", 0.1, 3.0), ("T", 0.1, 3.0), ("a", 0.5, 4.0), ("b", 0.5, 2.5))
NI_BOX = (("A", 0.5, 6.0), ("V", 10.0, 45.0), ("b", 1.0, 12.0), ("B", 1.0, 12.0), ("tau", 0.0, 2.0), ("m", 0.0, 5.0))
# The values Ni and colleagues published for their deterministic simulation, with l = 7.5 m split into the arm's leader
# of 5 m and a margin m = 2.5 m, in member order.
NI_PUBLISHED = (4.0, 30.0, 9.0, 6.0, 1.0, 2.5)
# The length of the leader that the arm of Ni's model gives its model.
NI_LEADER_LENGTH = 5.0

# The controls' values.
OVM_S0, OVM_T, OVM_TAU = 2.0, 1.0, 0.4
BAND_S0, BAND_T1, BAND_T2 = 2.0, 1.0, 1.5
MATCHING_A = 0.5
LL_TAU_N, LL_D_N, LL_ALPHA, LL_EPS = 1.0, 7.0, 0.3, 0.02
COASTING_TAU = 0.4
SPEED_CAP = 30.0
# The controls' values by arm and name, as the program names them.
CONTROL_VALUES = {
    "ovm": {"s0": OVM_S0, "T": OVM_T, "tau": OVM_TAU, "v_cap": SPEED_CAP},
    "matching_band": {"s0": BAND_S0, "T1": BAND_T1, "T2": BAND_T2, "a": MATCHING_A, "v_free": SPEED_CAP},
    "coasting_band": {"s0": BAND_S0, "T1": BAND_T1, "T2": BAND_T2, "tau": COASTING_TAU, "v_cap": SPEED_CAP},
    "laval_leclercq": {"tau_N": LL_TAU_N, "d_N": LL_D_N, "alpha": LL_ALPHA, "eps": LL_EPS},
}

# The quadrature of Laval and Leclercq's area.
QUADRATURE_STEP = 0.01

# The screen of a vector of the intelligent driver model.
SCREEN_MARGIN = 5.0
SCREEN_C_RATIO = 5.0
SCREEN_RELAXATION = 10.0
SCREEN_GRID_POINTS = 201

# The rightmost root of Ni's model with its delay: the roots are sought to the right of -NI_ROOT_FLOOR per second, by
# NI_NEWTON_STEPS steps of Newton's method from a grid of NI_ROOT_GRID by NI_ROOT_GRID points, and a point is a root if
# the equation's value is within NI_ROOT_TOLERANCE of the size of its terms. The check by stepping the linear delay
# equation uses a step near NI_STEPPING_STEP, runs for NI_STEPPING_DECAYS relaxation times, but at least
# NI_STEPPING_LEAST_SECONDS and at most NI_STEPPING_MOST_SECONDS, and at least NI_STEPPING_WINDOWS periods of the root,
# and agrees with the root if their rates differ by at most NI_ROOT_AGREEMENT of the root's. It rescales its state
# when the state's size leaves the range from NI_STEPPING_RESCALE_LOW to NI_STEPPING_RESCALE_HIGH. These are numerical
# settings of the two methods, not limits on a result.
NI_ROOT_FLOOR = 1.0
NI_NEWTON_STEPS = 40
NI_ROOT_GRID = 12
NI_ROOT_TOLERANCE = 1e-10
NI_STEPPING_STEP = 0.01
NI_STEPPING_DECAYS = 60.0
NI_STEPPING_LEAST_SECONDS = 60.0
NI_STEPPING_MOST_SECONDS = 2000.0
NI_STEPPING_WINDOWS = 4
NI_ROOT_AGREEMENT = 0.05
NI_STEPPING_RESCALE_LOW = 1e-100
NI_STEPPING_RESCALE_HIGH = 1e100

# Where the root and the stepping disagree, the vectors script looks again: by Newton's method from a grid of
# NI_SETTLE_GRID by NI_SETTLE_GRID points, and by a run NI_SETTLE_LONGER times as long. A root
# of the finer search whose real part exceeds that of the first search by more than NI_SETTLE_FURTHER per second is a
# root the first search missed.
NI_SETTLE_GRID = 48
NI_SETTLE_LONGER = 2.0
NI_SETTLE_FURTHER = 1e-6


# ---------------------------------------------------------------------------------------------------------------------
# The leader and the loop area
# ---------------------------------------------------------------------------------------------------------------------

def cosine_leader(t, v_max, v_min, period, t_w):
    """The cosine leader's position and speed at times t, with position zero at t = 0."""
    t = np.asarray(t, dtype=float)
    vbar, r = 0.5 * (v_max + v_min), 0.5 * (v_max - v_min)
    omega = 2.0 * math.pi / period
    after = t - t_w
    x_cos = v_max * t_w + vbar * after + r / omega * np.sin(omega * after)
    v_cos = vbar + r * np.cos(omega * after)
    x = np.where(after < 0.0, v_max * t, x_cos)
    v = np.where(after < 0.0, v_max, v_cos)
    return x, v


def loop_area(v, s):
    """The closed integral of s dv over the polygon of the points in order, closed from the last to the first."""
    v = np.asarray(v, dtype=float)
    s = np.asarray(s, dtype=float)
    v1, s1 = np.roll(v, -1), np.roll(s, -1)
    return -0.5 * float(np.sum(v * s1 - v1 * s))


def closing_contribution(v, s):
    """The share of `loop_area` that the straight closing segment from the last point to the first contributes."""
    return -0.5 * float(v[-1] * s[0] - v[0] * s[-1])


# ---------------------------------------------------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------------------------------------------------

def ovm_lag_area(v_max, v_min, period, tau=OVM_TAU, headway=OVM_T):
    r = 0.5 * (v_max - v_min)
    return tau * headway * 2.0 * math.pi ** 2 * r ** 2 / period


def matching_band_area(v_max, v_min, t1=BAND_T1, t2=BAND_T2):
    if t1 * v_max > t2 * v_min:
        return -(t2 - t1) * (t1 ** 2 * v_max ** 2 - t2 ** 2 * v_min ** 2) / (2.0 * t1 * t2)
    return 0.0


def coasting_band_area(v_max, v_min, t1=BAND_T1, t2=BAND_T2):
    return (t2 - t1) * (v_max ** 2 - v_min ** 2) / 2.0


def laval_leclercq_first_term(speed):
    d = LL_D_N + LL_TAU_N * speed
    return 2.0 * LL_ALPHA * LL_EPS * d ** 2


def _excursion_steps(eps_step):
    """The steps eta takes to rise from 1 to 1 + alpha, and as many to fall back, at a step of eps_step."""
    return int(math.ceil(LL_ALPHA / eps_step - 1e-9))


def laval_leclercq_eta(accel, dt):
    """eta and etadot at the grid's times t_1 to t_n, given the leader's acceleration at the steps 0 to n - 1."""
    n = len(accel)
    eta = np.ones(n + 1)
    etadot = np.zeros(n + 1)
    m = _excursion_steps(LL_EPS * dt)
    position, armed = 0, False
    while position < n:
        if not armed:
            seen = np.flatnonzero(accel[position:] >= 0.0)
            if seen.size == 0:
                break
            position += int(seen[0]) + 1
            armed = True
            continue
        fall = np.flatnonzero(accel[position:] < 0.0)
        if fall.size == 0:
            break
        j = position + int(fall[0])
        rise = np.minimum(1.0 + np.arange(1, m + 1) * LL_EPS * dt, 1.0 + LL_ALPHA)
        rise[-1] = 1.0 + LL_ALPHA
        down = np.maximum(1.0 + LL_ALPHA - np.arange(1, m + 1) * LL_EPS * dt, 1.0)
        down[-1] = 1.0
        path = np.concatenate([rise, down])
        rate = np.concatenate([np.full(m - 1, LL_EPS), np.full(m, -LL_EPS), [0.0]])
        end = min(j + 1 + 2 * m, n + 1)
        eta[j + 1:end] = path[:end - j - 1]
        etadot[j + 1:end] = rate[:end - j - 1]
        # The excursion's last step, j + 2m - 1, leaves the driver idle; the next step can arm it again.
        position, armed = j + 2 * m, False
    return eta, etadot


def laval_leclercq_path(v_max, v_min, period, dt=QUADRATURE_STEP, t_w=WARM_UP, cycles=CYCLES):
    """The model's path behind the cosine leader on the grid t_n = n dt: times, leader speed, speed and spacing."""
    n = int(round((t_w + cycles * period) / dt))
    t = np.arange(n + 1) * dt
    _, v_l = cosine_leader(t, v_max, v_min, period, t_w)
    accel = np.zeros(n)
    accel[1:] = (v_l[1:n] - v_l[0:n - 1]) / dt
    eta, etadot = laval_leclercq_eta(accel, dt)
    delayed = t - eta * LL_TAU_N
    x_d, v_d = cosine_leader(delayed, v_max, v_min, period, t_w)
    x_l, _ = cosine_leader(t, v_max, v_min, period, t_w)
    x_f = x_d - eta * LL_D_N
    v_f = v_d * (1.0 - etadot * LL_TAU_N) - etadot * LL_D_N
    return t, v_l, v_f, x_l - x_f


def cycle_areas(t, v, s, period, t_w=WARM_UP, cycles=CYCLES):
    """The loop area of each cycle's own path, closed by a straight segment, for cycles 0 to cycles - 1."""
    phase = (t - t_w) / period
    out = []
    for c in range(cycles):
        inside = (phase >= c) & (phase < c + 1)
        out.append(loop_area(v[inside], s[inside]))
    return out


@functools.lru_cache(maxsize=None)
def laval_leclercq_area(v_max, v_min, period, dt=QUADRATURE_STEP):
    """The exact area of Laval and Leclercq's model: the mean over the analysed cycles of each cycle's own area."""
    t, _, v_f, s = laval_leclercq_path(v_max, v_min, period, dt)
    areas = cycle_areas(t, v_f, s, period)
    return float(np.mean(areas[DROPPED_CYCLES:]))


# ---------------------------------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------------------------------

def fit_inverse_period(periods, areas, form=1):
    """Every coefficient of the form of the fit, in the order of its powers of 1 / P; A0 comes first."""
    return tuple(float(x) for x in fit_coefficients(periods, areas, form))


# ---------------------------------------------------------------------------------------------------------------------
# The forms of the fit over the five longest periods
# ---------------------------------------------------------------------------------------------------------------------

# Each form is a list of powers of 1/P. A0 is the coefficient of the power 0.
FIT_FORMS = {1: (0, 1, 2), 2: (0, 1, 3), 3: (0, 1), 4: (0, 1, 2, 3)}
# The forms whose intervals are joined for an arm whose replicates differ, and the form of an arm whose replicates
# are identical.
JOINED_FORMS = (1, 2, 3)
IDENTICAL_FORM = 4


def fit_design(periods, powers):
    p = np.asarray(periods, dtype=float)
    return np.column_stack([p ** -float(k) for k in powers])


def a0_weights(periods, form):
    """The weights w of the five areas in A0 = sum w_i A_i, for the least-squares fit of the form."""
    return np.linalg.pinv(fit_design(periods, FIT_FORMS[form]))[0]


def fit_a0(periods, areas, form):
    return float(a0_weights(periods, form) @ np.asarray(areas, dtype=float))


def fit_coefficients(periods, areas, form):
    """Every coefficient of the form, in the order of its powers."""
    return np.linalg.pinv(fit_design(periods, FIT_FORMS[form])) @ np.asarray(areas, dtype=float)


def growth_weights(periods):
    """The weights of B in A = A0 + A1 / P + A2 / P^2 + B P, by least squares."""
    p = np.asarray(periods, dtype=float)
    design = np.column_stack([np.ones_like(p), 1.0 / p, 1.0 / p ** 2, p])
    return np.linalg.pinv(design)[3]


def a0_span(periods, areas):
    """The smallest and largest A0 over the four forms, the sensitivity to the form for identical replicates."""
    values = [fit_a0(periods, areas, form) for form in FIT_FORMS]
    return min(values), max(values)


# ---------------------------------------------------------------------------------------------------------------------
# Pair areas and the area of a leader
# ---------------------------------------------------------------------------------------------------------------------

def cross_area(s_a, v_b):
    """The closed integral of the spacing s_a against the speed v_b, by the shoelace sum; loop_area(v, s) for one path."""
    return loop_area(v_b, s_a)


def pair_area(s_a, v_a, s_b, v_b):
    """The pair area of two paths: the mean of the spacing of each against the speed of the other."""
    return 0.5 * (cross_area(s_a, v_b) + cross_area(s_b, v_a))


def pair_matrix(spacings, speeds):
    """The matrix of the pair areas of N paths, given as arrays of shape (N, bins). Its diagonal holds the own areas."""
    s = np.asarray(spacings, dtype=float)
    v = np.asarray(speeds, dtype=float)
    s_next, v_next = np.roll(s, -1, axis=1), np.roll(v, -1, axis=1)
    cross = -0.5 * (s_next @ v.T - s @ v_next.T)
    return 0.5 * (cross + cross.T)


def area_from_pairs(m):
    """The mean of the pair areas over all pairs of two different replicates."""
    m = np.asarray(m, dtype=float)
    n = m.shape[0]
    return float((m.sum() - np.trace(m)) / (n * (n - 1)))


def area_from_mean_path(mean_path_area, own_areas):
    """The same mean from the area of the equal-weight mean path and the own areas:
    (N^2 A_mean - sum own) / (N (N - 1))."""
    n = len(own_areas)
    return (n * n * mean_path_area - float(np.sum(own_areas))) / (n * (n - 1))


def weighted_pair_areas(m, counts):
    """The weighted mean of the pair areas of different original replicates, for each row of counts of shape (B, N)."""
    m = np.asarray(m, dtype=float)
    w = np.asarray(counts, dtype=float)
    total = np.einsum("bi,ij,bj->b", w, m, w) - (w * w) @ np.diag(m)
    weight = w.sum(axis=1) ** 2 - (w * w).sum(axis=1)
    return total / weight


def jackknife_values(m):
    """The area of the leader with each replicate left out in turn."""
    m = np.asarray(m, dtype=float)
    n = m.shape[0]
    d = np.diag(m)
    rows = m.sum(axis=1)
    return (m.sum() - 2.0 * rows + 2.0 * d - d.sum()) / ((n - 1) * (n - 2))


def jackknife_variance(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    return float((n - 1) / n * np.sum((values - values.mean()) ** 2))


# The two-sided 95 percent point of the normal distribution, which the jackknife interval uses.
NORMAL_975 = 1.959963984540054
RESAMPLES = 1000
RESAMPLE_ENTROPY = 20261123


def resample_counts(key, n, draws=RESAMPLES):
    """The counts of each replicate in each of the draws with replacement, by a generator keyed by key."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy=RESAMPLE_ENTROPY, spawn_key=tuple(key)))
    return rng.multinomial(n, np.full(n, 1.0 / n), size=draws)


def jackknife_interval(estimate, variance):
    half = NORMAL_975 * math.sqrt(max(variance, 0.0))
    return estimate - half, estimate + half


def percentile_interval(draws):
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def a0_jackknife_interval(matrices, weights):
    """A0 and its interval by the jackknife, for the pair matrices of the periods, whose replicates are independent."""
    estimate = sum(w * area_from_pairs(m) for w, m in zip(weights, matrices))
    variance = sum(w * w * jackknife_variance(jackknife_values(m)) for w, m in zip(weights, matrices))
    return (estimate,) + jackknife_interval(estimate, variance)


def a0_resample_interval(matrices, weights, counts):
    """A0 and its interval by resampling the replicates, with the counts of each period's draws."""
    estimate = sum(w * area_from_pairs(m) for w, m in zip(weights, matrices))
    draws = sum(w * weighted_pair_areas(m, c) for w, m, c in zip(weights, matrices, counts))
    return (estimate,) + percentile_interval(draws)


def weighted_pair_draws(m, counts):
    """weighted_pair_areas computed by matrix products, which gives the same values for many draws at less cost."""
    m = np.asarray(m, dtype=float)
    w = np.asarray(counts, dtype=float)
    total = np.sum((w @ m) * w, axis=1) - (w * w) @ np.diag(m)
    weight = w.sum(axis=1) ** 2 - (w * w).sum(axis=1)
    return total / weight


def joined_interval(intervals):
    """The interval from the lowest lower end to the highest upper end of several intervals."""
    return min(lo for lo, _ in intervals), max(hi for _, hi in intervals)


# ---------------------------------------------------------------------------------------------------------------------
# The residue of an oscillation that is not locked to the leader
# ---------------------------------------------------------------------------------------------------------------------

def surviving_share(span, period):
    """The share of an oscillation of the period that survives the mean over phases spread uniformly over the span."""
    x = math.pi * span / period
    return 1.0 if x == 0.0 else abs(math.sin(x)) / x


def kept_cycle_share(osc_period, leader_period, first=DROPPED_CYCLES, last=CYCLES):
    """g: the size of the mean over the kept cycles of an oscillation of its own period, as a share of its size."""
    c = np.arange(first, last)
    return float(abs(np.mean(np.exp(2j * math.pi * c * leader_period / osc_period))))


def own_term(g, orbit, leader_period, osc_period):
    """The area of a mean path that holds g times an orbit over the leader's period, closed across the fraction."""
    ratio = leader_period / osc_period
    return g * g * orbit * (ratio - math.sin(2.0 * math.pi * ratio) / (2.0 * math.pi))


def residue_estimate(leader_period, osc_period, orbit, span):
    """P T O / (pi^2 U^2), the estimate of the residue in one area for phases spread over a span U."""
    return leader_period * osc_period * orbit / (math.pi ** 2 * span ** 2)


# ---------------------------------------------------------------------------------------------------------------------
# The band of the following regime without memory
# ---------------------------------------------------------------------------------------------------------------------

def band_value(cc1, cc2, d):
    """-cc2 (D - cc2 / cc1) if D exceeds cc2 / cc1, and zero otherwise: the loop of the band in the limit of the step."""
    return -cc2 * (d - cc2 / cc1) if d > cc2 / cc1 else 0.0


def band_value_first_correction(cc1, cc2, d, dt):
    """The band's value with cc2 / cc1 replaced by cc2 / (cc1 - 1.5 dt), the path across the band at a finite step."""
    width = cc2 / (cc1 - 1.5 * dt)
    return -cc2 * (d - width) if d > width else 0.0


def band_value_second_term(cc1, cc2, d, cc8, dt):
    """The band's value with the upper edge lowered by cc1 cc8 dt / 2, the kick on sdxo."""
    lowered = cc2 - cc1 * cc8 * dt / 2.0
    return -lowered * (d - lowered / cc1) if d > lowered / cc1 else 0.0


def band_conditions(cc, v_max, v_min, period, dt):
    """The four conditions under which the code gives the band's loop, for SUMO's cc0 to cc8.

    Returns the four truth values and the margins of the third and fourth, positive where the condition holds."""
    a_l = math.pi * (v_max - v_min) / period

    def q(s):
        return cc[6] * s * s / 10000.0

    third = cc[5] + q(cc[0] + cc[1] * v_min) - cc[1] * a_l
    fourth = abs(cc[4]) + q(cc[0] + cc[1] * v_min + cc[2]) - (cc[1] * a_l + cc[8] * dt)
    return (a_l < cc[7], a_l < 1.0, third > 0.0, fourth > 0.0), third, fourth


def step_limit(r16, r64):
    """(4 R64 - R16) / 3, the limit of the step for a correction of first order."""
    return (4.0 * r64 - r16) / 3.0


# ---------------------------------------------------------------------------------------------------------------------
# The first part: the exponent of a run and the descriptions
# ---------------------------------------------------------------------------------------------------------------------

PART1_KS = (1, 2, 4, 8, 16)
EXPONENT_DIVIDE = -0.5


def run_exponents(amplitude):
    """The exponent from k of 1 to 16 and from 4 to 16, for amplitudes keyed by k."""
    return (math.log2(amplitude[16] / amplitude[1]) / 4.0, math.log2(amplitude[16] / amplitude[4]) / 2.0)


def describe_exponents(exponents):
    """Which of the theory's two values the range of the exponents is nearer to: "of the size of the step" if it lies
    wholly below -1/2, "keeps its size" if wholly above, "on the divide" if an end lies exactly on -1/2 and the range
    does not reach across it, and "not told apart" if it reaches across."""
    lo, hi = min(exponents), max(exponents)
    if hi < EXPONENT_DIVIDE:
        return "of the size of the step"
    if lo > EXPONENT_DIVIDE:
        return "keeps its size"
    if lo == EXPONENT_DIVIDE or hi == EXPONENT_DIVIDE:
        return "on the divide"
    return "not told apart"


def describe_amplitude(amplitude, level):
    """The description of a run's amplitude, given amplitudes and levels of rest keyed by k."""
    if amplitude[16] <= level[16]:
        return "at rest"
    if any(amplitude[k] <= level[k] for k in (1, 4, 16)):
        return "no exponent"
    return describe_exponents(run_exponents(amplitude))


DESCRIPTIONS = ("at rest", "no exponent", "of the size of the step", "keeps its size", "not told apart",
                "on the divide")
ON_THE_DIVIDE = DESCRIPTIONS.index("on the divide")


def exponent_arrays(amplitude):
    """The exponents from k of 1 to 16 and from 4 to 16 of many runs, for amplitudes of shape (runs, 5) over
    PART1_KS."""
    a = np.asarray(amplitude, dtype=float)
    a1, a4, a16 = (a[:, PART1_KS.index(k)] for k in (1, 4, 16))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(a16 / a1) / 4.0, np.log2(a16 / a4) / 2.0


def describe_amplitudes(amplitude, level):
    """describe_amplitude for many runs at once, as indices into DESCRIPTIONS; both arrays have shape (runs, 5)."""
    a = np.asarray(amplitude, dtype=float)
    low = a <= np.asarray(level, dtype=float)
    i1, i4, i16 = (PART1_KS.index(k) for k in (1, 4, 16))
    e1, e2 = exponent_arrays(a)
    lo, hi = np.minimum(e1, e2), np.maximum(e1, e2)
    divide = (lo == EXPONENT_DIVIDE) | (hi == EXPONENT_DIVIDE)
    code = np.where(hi < EXPONENT_DIVIDE, 2, np.where(lo > EXPONENT_DIVIDE, 3, np.where(divide, ON_THE_DIVIDE, 4)))
    code = np.where(low[:, i1] | low[:, i4], 1, code)
    return np.where(low[:, i16], 0, code)


# ---------------------------------------------------------------------------------------------------------------------
# Intervals over vectors
# ---------------------------------------------------------------------------------------------------------------------

MEDIAN_COVERAGE = 0.95


def median_interval_ranks(n):
    """The ranks (l, n - l + 1) of the distribution-free interval for a median, and its coverage, or None for n <= 5.

    l is the largest rank whose coverage 1 - 2 P(B <= l - 1), B binomial with n trials and one half, is at least 95
    percent. For 100 values that is the 40th to the 61st, with a coverage of 0.965."""
    best = None
    for low in range(1, (n + 1) // 2 + 1):
        tail = Fraction(sum(math.comb(n, i) for i in range(low)), 2 ** n)
        coverage = 1 - 2 * tail
        if coverage >= MEDIAN_COVERAGE:
            best = (low, n - low + 1, float(coverage))
        else:
            break
    return best


def median_interval_of_ranges(lowers, uppers):
    """The interval of a median over values with ranges: the lower rank of the lower ends to the upper rank of the
    upper ends. Returns (low, high, coverage), or None when there are too few values."""
    ranks = median_interval_ranks(len(lowers))
    if ranks is None:
        return None
    low, high, coverage = ranks
    return float(np.sort(lowers)[low - 1]), float(np.sort(uppers)[high - 1]), coverage


def median_three_versions(lowers, uppers, left_out):
    """The interval over what enters, with everything left out placed below, and with it placed above."""
    lowers, uppers = list(lowers), list(uppers)
    below = [-math.inf] * left_out
    above = [math.inf] * left_out
    return (median_interval_of_ranges(lowers, uppers),
            median_interval_of_ranges(below + lowers, below + uppers),
            median_interval_of_ranges(lowers + above, uppers + above))


def two_facts(interval, theory, rival):
    """Whether the interval contains the theory's value, and whether it contains the rival's; None for no value."""
    lo, hi = interval[0], interval[1]

    def contains(x):
        return None if x is None else bool(lo <= x <= hi)

    return contains(theory), contains(rival)


# ---------------------------------------------------------------------------------------------------------------------
# The reading of a vector over the five sizes
# ---------------------------------------------------------------------------------------------------------------------

READING_NONE_SEEN = "no persistent part seen"
READING_COASTING = "the signature of a coasting band"
READING_MATCHING = "the signature of a matching band"
READING_CYCLE = "the signature of a cycle of the follower's own, or of an oscillation locked to the leader"
READING_OTHER = "no signature of the table"
READING_UNKNOWN = "unknown"


def sign_by_interval(interval):
    """'zero' if the interval contains zero, else 'positive' or 'negative'."""
    lo, hi = interval
    if lo <= 0.0 <= hi:
        return "zero"
    return "positive" if lo > 0.0 else "negative"


def sign_by_level(value, level):
    """'zero' if the size of the value is at or below the level, else 'positive' or 'negative'."""
    if abs(value) <= level:
        return "zero"
    return "positive" if value > 0.0 else "negative"


def reading_of_vector(signs, change):
    """The line of the table of readings, from the sign of A0 at each size, smallest size first, and the sign of the
    change from the smallest to the largest size. A sign of None marks a size whose fit is lost.

    The matching band's line takes zero at the smaller sizes and negative at the larger, with no zero size at all
    when the disturbance crosses the band at every size."""
    if any(x is None for x in signs) or change is None:
        return READING_UNKNOWN
    if all(x == "zero" for x in signs):
        return READING_NONE_SEEN
    if all(x == "positive" for x in signs) and change == "positive":
        return READING_COASTING
    if "negative" in signs and change == "negative":
        first = signs.index("negative")
        if all(x == "zero" for x in signs[:first]) and all(x == "negative" for x in signs[first:]):
            return READING_MATCHING
    if all(x != "zero" for x in signs) and change == "zero":
        return READING_CYCLE
    return READING_OTHER


def split_cycle_reading(rest_range, rest_level, scatter_ratio):
    """The split of the cycle's line by the control behind a steady leader."""
    if rest_range is None or rest_level is None:
        return "unknown: the steady leader's range or level is missing"
    if rest_range <= rest_level:
        return "the follower rests behind a steady leader: a cycle that the disturbance triggers"
    if scatter_ratio is None:
        return "the follower oscillates behind a steady leader; the ratio of the scatters is unknown"
    return f"the follower oscillates behind a steady leader; the ratio of the scatters is {scatter_ratio:.4g}"


# ---------------------------------------------------------------------------------------------------------------------
# The short model of the following regime without memory
# ---------------------------------------------------------------------------------------------------------------------

SHORT_EMERGENCY, SHORT_FOLLOWING, SHORT_FREE = 0, 1, 2


def short_model_acceleration(gap, v, v_leader, cc0, cc1, cc2, cc7, cc8):
    """The rule of the following regime without memory between sdxc = cc0 + cc1 v and sdxo = sdxc + cc2, with minus
    cc7 at or below sdxc and plus cc8 at or above sdxo. Returns the acceleration and the regime, elementwise."""
    sdxc = cc0 + cc1 * v
    sdxo = sdxc + cc2
    below = gap <= sdxc
    above = gap >= sdxo
    a = np.where(below, -cc7, np.where(above, cc8, np.where(v_leader > v, cc7, -cc7)))
    regime = np.where(below, SHORT_EMERGENCY, np.where(above, SHORT_FREE, SHORT_FOLLOWING))
    return a, regime


def short_model_step(x, v, x_leader, v_leader, cc, dt, dtype):
    """One step of the short model: the position with the old speed, then the speed, which never falls below zero.

    The positions are carried in double. The rule reads the gap and the two speeds in dtype, and the speed is carried
    in dtype, so that float32 gives the single-precision interface and float64 the double one. cc holds cc0, cc1,
    cc2, cc7 and cc8 as arrays of dtype."""
    gap = (x_leader - x).astype(dtype)
    a, regime = short_model_acceleration(gap, v, v_leader.astype(dtype), *cc)
    x_next = x + v.astype(np.float64) * float(dt)
    v_next = np.maximum(dtype(0), (v + a * dtype(dt)).astype(dtype))
    return x_next, v_next, regime


# ---------------------------------------------------------------------------------------------------------------------
# The intelligent driver model
# ---------------------------------------------------------------------------------------------------------------------

def idm_acceleration(s, v, v_l, p):
    """p holds v0, s0, T, a, b."""
    v0, s0, headway, a_max, b = p
    s_star = s0 + v * headway + v * (v - v_l) / (2.0 * math.sqrt(a_max * b))
    return a_max * (1.0 - (v / v0) ** 4 - (s_star / s) ** 2)


def idm_equilibrium_spacing(v, p):
    v0, s0, headway, _, _ = p
    return (s0 + v * headway) / math.sqrt(1.0 - (v / v0) ** 4)


def idm_partials(v, p):
    """a_s, a_dv, a_v, s_e and s_e' at equilibrium at speed v, a number or an array of numbers."""
    v0, s0, headway, a_max, b = p
    v = np.asarray(v, dtype=float)
    g = 1.0 - (v / v0) ** 4
    s_star = s0 + v * headway
    s_e = s_star / np.sqrt(g)
    s_e_prime = headway / np.sqrt(g) + s_star * 2.0 * v ** 3 / v0 ** 4 * g ** -1.5
    a_s = 2.0 * a_max * s_star ** 2 / s_e ** 3
    a_dv = a_max * s_star * v / (s_e ** 2 * math.sqrt(a_max * b))
    a_v = -4.0 * a_max * v ** 3 / v0 ** 4 - 2.0 * a_max * s_star * headway / s_e ** 2
    return a_s, a_dv, a_v, s_e, s_e_prime


def idm_c(v, p):
    a_s, a_dv, _, _, s_e_prime = idm_partials(v, p)
    return (1.0 - a_dv * s_e_prime) / a_s


def idm_relaxation_time(v, p):
    """The largest -1 / Re(lambda) over the eigenvalues of the linearized follower; infinity if one is not stable."""
    a_s, a_dv, a_v, _, _ = idm_partials(v, p)
    eigenvalues = np.linalg.eigvals(np.array([[0.0, -1.0], [a_s, a_v - a_dv]]))
    real = eigenvalues.real
    if np.any(real >= 0.0):
        return math.inf
    return float(np.max(-1.0 / real))


def idm_screen(p, v_min, v_max):
    """Whether a vector is inside the screen for the range of speeds, and if not, which condition it misses."""
    if not p[0] > v_max + SCREEN_MARGIN:
        return False, "desired speed"
    speeds = np.linspace(v_min, v_max, SCREEN_GRID_POINTS)
    c = idm_c(speeds, p)
    if not (np.all(c > 0.0) or np.all(c < 0.0)):
        return False, "sign of c"
    if np.min(np.abs(c)) < np.max(np.abs(c)) / SCREEN_C_RATIO:
        return False, "spread of c"
    if not all(idm_relaxation_time(v, p) < SCREEN_RELAXATION for v in speeds):
        return False, "relaxation time"
    return True, ""


def idm_lag_area(p, v_max, v_min, period, points=20000):
    """The integral of c(v_l) v_l_dot^2 over one cycle of the cosine leader, by the midpoint rule."""
    vbar, r = 0.5 * (v_max + v_min), 0.5 * (v_max - v_min)
    omega = 2.0 * math.pi / period
    t = (np.arange(points) + 0.5) * period / points
    v_l = vbar + r * np.cos(omega * t)
    v_dot = -r * omega * np.sin(omega * t)
    c = idm_c(v_l, p)
    return float(np.sum(c * v_dot ** 2) * period / points)


# ---------------------------------------------------------------------------------------------------------------------
# Ni's longitudinal control model
# ---------------------------------------------------------------------------------------------------------------------

def ni_parts(p):
    """A, V, b, B, tau and the effective length l = NI_LEADER_LENGTH + m of a vector in member order."""
    a_max, v_desired, b, b_leader, tau, margin = p
    return a_max, v_desired, b, b_leader, tau, NI_LEADER_LENGTH + margin


def ni_gamma(p):
    _, _, b, b_leader, _, _ = ni_parts(p)
    return 0.5 * (1.0 / b - 1.0 / b_leader)


def ni_acceleration(s, v, u, p):
    """The acceleration at spacing s, front to front, speed v and leader's speed u, all read a reaction time back."""
    a_max, v_desired, b, b_leader, tau, ell = ni_parts(p)
    s_star = max(ell, v * v / (2.0 * b) - u * u / (2.0 * b_leader) + v * tau + ell)
    return a_max * (1.0 - v / v_desired - math.exp(1.0 - s / s_star))


def ni_equilibrium_spacing(v, p):
    """The spacing in equilibrium at speed v, 0 <= v < V, front to front; a number or an array of numbers."""
    _, v_desired, _, _, tau, ell = ni_parts(p)
    v = np.asarray(v, dtype=float)
    s_star = np.maximum(ell, ni_gamma(p) * v * v + v * tau + ell)
    return s_star * (1.0 - np.log(1.0 - v / v_desired))


def ni_partials(v, p):
    """f_s, f_u, f_v, s_e and s_e' at equilibrium at speed v, a number or an array of numbers. Where the floor of
    s_star binds, s_star is l and does not depend on the speeds, so f_u is zero and f_v is -A / V."""
    a_max, v_desired, b, b_leader, tau, ell = ni_parts(p)
    v = np.asarray(v, dtype=float)
    raw = ni_gamma(p) * v * v + v * tau + ell
    floor = raw < ell
    s_star = np.where(floor, ell, raw)
    e = 1.0 - v / v_desired
    s_e = s_star * (1.0 - np.log(e))
    f_s = a_max * e / s_star
    f_u = np.where(floor, 0.0, a_max * e * s_e * v / (b_leader * s_star ** 2))
    f_v = -a_max / v_desired - np.where(floor, 0.0, a_max * e * s_e * (v / b + tau) / s_star ** 2)
    s_e_prime = -(f_v + f_u) / f_s
    return f_s, f_u, f_v, s_e, s_e_prime


def ni_c(v, p):
    f_s, f_u, _, _, s_e_prime = ni_partials(v, p)
    return (1.0 - f_u * s_e_prime) / f_s


def ni_lag_area(p, v_max, v_min, period, points=20000):
    """The integral of c(v_l) v_l_dot^2 over one cycle of the cosine leader, by the midpoint rule."""
    vbar, r = 0.5 * (v_max + v_min), 0.5 * (v_max - v_min)
    omega = 2.0 * math.pi / period
    t = (np.arange(points) + 0.5) * period / points
    v_l = vbar + r * np.cos(omega * t)
    v_dot = -r * omega * np.sin(omega * t)
    return float(np.sum(ni_c(v_l, p) * v_dot ** 2) * period / points)


def ni_kink_speed(p):
    """The speed -tau / gamma above which the floor of s_star binds in equilibrium, or None if it never binds."""
    gamma = ni_gamma(p)
    if gamma >= 0.0:
        return None
    return -p[4] / gamma


def _characteristic(lam, f_s, f_v, tau):
    """lambda^2 exp(lambda tau) - f_v lambda + f_s and its derivative in lambda."""
    g = np.exp(lam * tau)
    return lam * lam * g - f_v * lam + f_s, (2.0 * lam + tau * lam * lam) * g - f_v


def ni_root_bound(f_s, f_v, tau, floor=None):
    """The largest size of a root with a real part above -floor; f_s and f_v may be arrays. For such a root
    |exp(lambda tau)| exceeds exp(-floor tau), so |lambda|^2 exp(-floor tau) is at most |f_v| |lambda| + f_s, and
    |lambda| is at most the positive root of that quadratic."""
    floor = NI_ROOT_FLOOR if floor is None else floor
    shrink = math.exp(-floor * tau)
    return (np.abs(f_v) + np.sqrt(np.square(f_v) + 4.0 * shrink * f_s)) / (2.0 * shrink)


def ni_rightmost_roots(f_s, f_v, tau, floor=None, grid=None):
    """For each pair of f_s and f_v, arrays of one shape, the root of lambda^2 exp(lambda tau) - f_v lambda + f_s = 0
    with the largest real part among those with a real part above -floor, or not a number if there is none there.
    Newton's method starts from every point of a grid over the rectangle of real parts from -floor to the bound of
    ni_root_bound and imaginary parts from 0 to that bound, which holds every such root of the upper half plane; the
    other roots are their conjugates. A point where Newton's method ends is a root if the equation's value there is
    small beside its terms and the point lies within the bound, since far outside it the test of the value fails to
    tell a root from a point where the terms overflow. The grid has NI_ROOT_GRID points a side unless grid is
    given."""
    floor = NI_ROOT_FLOOR if floor is None else floor
    grid = NI_ROOT_GRID if grid is None else grid
    f_s = np.asarray(f_s, dtype=float).reshape(-1, 1)
    f_v = np.asarray(f_v, dtype=float).reshape(-1, 1)
    bound = ni_root_bound(f_s, f_v, tau, floor)
    u = np.linspace(0.0, 1.0, grid)
    re = (-floor + (bound + floor) * u[None, :])[:, :, None]
    im = (bound * u[None, :])[:, None, :]
    lam = (re + 1j * im).reshape(f_s.shape[0], -1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(NI_NEWTON_STEPS):
            value, slope = _characteristic(lam, f_s, f_v, tau)
            lam = lam - value / slope
        value, _ = _characteristic(lam, f_s, f_v, tau)
        scale = np.abs(lam) ** 2 * np.abs(np.exp(lam * tau)) + np.abs(f_v) * np.abs(lam) + f_s
        inside = (lam.real > -floor) & (np.abs(lam) <= bound * (1.0 + NI_ROOT_TOLERANCE))
        found = np.isfinite(lam) & (np.abs(value) <= NI_ROOT_TOLERANCE * scale) & inside
    real = np.where(found, lam.real, -np.inf)
    best = np.argmax(real, axis=1)
    roots = lam[np.arange(lam.shape[0]), best]
    return np.where(np.any(found, axis=1), roots, complex(math.nan, math.nan))


def ni_rightmost_root(f_s, f_v, tau, floor=None, grid=None):
    """The rightmost root of ni_rightmost_roots for one pair of f_s and f_v, or None if there is none to the right of
    -floor."""
    root = complex(ni_rightmost_roots(f_s, f_v, tau, floor, grid)[0])
    return None if math.isnan(root.real) else root


def ni_relaxation_times(v, p):
    """-1 over the real part of the rightmost root of the linearized follower with the delay, at each speed of v. It is
    infinity where that real part is zero or more, and 1 / NI_ROOT_FLOOR, an upper bound, where no root lies to the
    right of -NI_ROOT_FLOOR."""
    f_s, _, f_v, _, _ = ni_partials(np.atleast_1d(v), p)
    real = ni_rightmost_roots(f_s, f_v, float(p[4])).real
    with np.errstate(divide="ignore"):
        return np.where(np.isnan(real), 1.0 / NI_ROOT_FLOOR, np.where(real >= 0.0, math.inf, -1.0 / real))


def ni_relaxation_time(v, p):
    """ni_relaxation_times at one speed."""
    return float(ni_relaxation_times(v, p)[0])


def _heun_delay(f_s, f_v, tau, seconds):
    """e and w of e' = -w, w'(t) = f_s e(t - tau) + f_v w(t - tau), from e = 1 and w = 0 held before time zero, by
    Heun's method with a step that divides tau, the step, and the natural logarithm of each step's scale. The true
    values at step i are e[i] and w[i] times exp(scale[i]). The equation is linear, so when the size of the newest
    state leaves the range from NI_STEPPING_RESCALE_LOW to NI_STEPPING_RESCALE_HIGH, the steps that the delay can
    still read are divided by that size and their scale raised by its logarithm; a decay or a growth over a long run
    then neither underflows nor overflows."""
    delay_steps = max(1, round(tau / NI_STEPPING_STEP)) if tau > 0.0 else 0
    dt = tau / delay_steps if delay_steps > 0 else NI_STEPPING_STEP
    n = int(math.ceil(seconds / dt))
    e = np.empty(n + 1)
    w = np.empty(n + 1)
    scale = np.zeros(n + 1)
    e[0], w[0] = 1.0, 0.0
    for i in range(n):
        _heun_step(e, w, i, f_s, f_v, delay_steps, dt)
        scale[i + 1] = scale[i]
        size = abs(e[i + 1]) + abs(w[i + 1])
        if size > 0.0 and not NI_STEPPING_RESCALE_LOW <= size <= NI_STEPPING_RESCALE_HIGH:
            first = max(i + 1 - delay_steps, 0)
            e[first:i + 2] /= size
            w[first:i + 2] /= size
            scale[first:i + 2] += math.log(size)
    return e, w, dt, scale


def _heun_step(e, w, i, f_s, f_v, delay_steps, dt):
    """Writes step i + 1 of _heun_delay from the steps up to i."""
    e_dot = -w[i]
    w_dot = f_s * e[max(i - delay_steps, 0)] + f_v * w[max(i - delay_steps, 0)]
    e_end, w_end = e[i] + dt * e_dot, w[i] + dt * w_dot
    if delay_steps > 0:
        j = max(i + 1 - delay_steps, 0)
        w_dot_end = f_s * e[j] + f_v * w[j]
    else:
        w_dot_end = f_s * e_end + f_v * w_end
    e[i + 1] = e[i] + 0.5 * dt * (e_dot - w_end)
    w[i + 1] = w[i] + 0.5 * dt * (w_dot + w_dot_end)


def ni_rate_by_stepping(f_s, f_v, tau, frequency, seconds):
    """The rate of growth of the linear delay equation of _heun_delay, from the largest |e| over a window of one
    period of the given angular frequency, or of 1 s if NI_STEPPING_WINDOWS such periods do not fit in
    NI_STEPPING_MOST_SECONDS, at the end of the run and a whole number of windows earlier, the earlier window ending
    at or just after the middle of the run. The rate is the logarithm of their ratio over the time between them. For a
    solution made of one real root, or of one complex pair, the ratio is the exponential of the root's real part times
    that time, up to the rounding of a window to whole steps. Near a double root the solution grows as t exp(sigma t)
    and the rate is biased by about ln 2 over half the run, which a longer run makes smaller. The run lasts at least
    NI_STEPPING_WINDOWS windows. For a reaction time between zero and NI_STEPPING_STEP the step is the reaction time
    itself, so such a run takes many steps."""
    long_enough = frequency * NI_STEPPING_MOST_SECONDS > 2.0 * math.pi * NI_STEPPING_WINDOWS
    window = 2.0 * math.pi / frequency if long_enough else 1.0
    e, _, dt, scale = _heun_delay(f_s, f_v, tau, max(seconds, NI_STEPPING_WINDOWS * window))
    per = max(1, round(window / dt))
    n = len(e) - 1
    late = n
    early = n - (n // 2 // per) * per
    with np.errstate(divide="ignore"):
        size = np.log(np.abs(e)) + scale
    high = np.max(size[late - per:late + 1])
    low = np.max(size[early - per:early + 1])
    if math.isnan(high) or math.isnan(low) or low == -math.inf:
        return math.nan
    return (high - low) / ((late - early) * dt)


def ni_stability_check(v, p):
    """The rightmost root at speed v, the rate of growth found by stepping, and whether the two agree. They agree if
    both are at or above zero, or if they differ by at most NI_ROOT_AGREEMENT of the root's real part. With no root to
    the right of -NI_ROOT_FLOOR, the stepping must decay at least nearly that fast. The run lasts NI_STEPPING_DECAYS
    relaxation times, but at least NI_STEPPING_LEAST_SECONDS and at most NI_STEPPING_MOST_SECONDS."""
    f_s, f_v, tau = _ni_linear(v, p)
    root = ni_rightmost_root(f_s, f_v, tau)
    frequency = 0.0 if root is None else abs(root.imag)
    rate = ni_rate_by_stepping(f_s, f_v, tau, frequency, _ni_stepping_seconds(root))
    return root, rate, _ni_agree(root, rate)


def _ni_linear(v, p):
    """f_s, f_v and tau of the linearized follower at speed v, as floats."""
    f_s, _, f_v, _, _ = ni_partials(v, p)
    return float(f_s), float(f_v), float(p[4])


def _ni_stepping_seconds(root):
    """The run of the check by stepping for a root, or for no root to the right of -NI_ROOT_FLOOR: NI_STEPPING_DECAYS
    relaxation times, but at least NI_STEPPING_LEAST_SECONDS and at most NI_STEPPING_MOST_SECONDS."""
    sigma = -NI_ROOT_FLOOR if root is None else root.real
    seconds = NI_STEPPING_DECAYS / max(abs(sigma), 1e-9)
    return min(NI_STEPPING_MOST_SECONDS, max(NI_STEPPING_LEAST_SECONDS, seconds))


def _ni_agree(root, rate):
    """Whether a rate found by stepping agrees with a root, by the rule of ni_stability_check."""
    sigma = -NI_ROOT_FLOOR if root is None else root.real
    if math.isnan(rate):
        return False
    if root is None:
        return rate <= -NI_ROOT_FLOOR * (1.0 - NI_ROOT_AGREEMENT)
    if sigma >= 0.0:
        return rate >= -NI_ROOT_AGREEMENT * NI_ROOT_FLOOR
    return abs(rate - sigma) <= NI_ROOT_AGREEMENT * abs(sigma)


def ni_settle_disagreement(v, p):
    """The second look at a speed where ni_stability_check finds that the root and the stepping disagree: the root of
    the first search, the root of the finer search from NI_SETTLE_GRID by NI_SETTLE_GRID points, the rate of a run
    NI_SETTLE_LONGER times as long, with windows of one period of the finer root, whether that rate agrees with the
    finer root, and whether the finer search found a root that the first missed, one further right by more than
    NI_SETTLE_FURTHER per second."""
    f_s, f_v, tau = _ni_linear(v, p)
    first = ni_rightmost_root(f_s, f_v, tau)
    finer = ni_rightmost_root(f_s, f_v, tau, grid=NI_SETTLE_GRID)
    frequency = 0.0 if finer is None else abs(finer.imag)
    rate = ni_rate_by_stepping(f_s, f_v, tau, frequency, NI_SETTLE_LONGER * _ni_stepping_seconds(finer))
    missed = finer is not None and (first is None or finer.real > first.real + NI_SETTLE_FURTHER)
    return first, finer, rate, _ni_agree(finer, rate), missed


def ni_settled(first, finer, agree, missed):
    """Whether the second look of ni_settle_disagreement settles a disagreement in the vector's favour: the finer search
    missed nothing, found the same rightmost root as the first search, within NI_SETTLE_FURTHER per second in its real
    and its imaginary part, or found none where the first found none, and the longer run agrees with that root."""
    if missed or not agree:
        return False
    if first is None or finer is None:
        return first is None and finer is None
    return (abs(finer.real - first.real) <= NI_SETTLE_FURTHER
            and abs(abs(finer.imag) - abs(first.imag)) <= NI_SETTLE_FURTHER)


NI_SCREEN_CONDITIONS = ("desired speed", "kink", "sign of c", "spread of c", "relaxation time")


def ni_screen_conditions(p, v_min, v_max):
    """Each condition of the screen of Ni's model for a range of speeds, as a dictionary of booleans: the desired speed
    exceeds the top of the range by more than SCREEN_MARGIN; the speed at which the floor of s_star starts to bind in
    equilibrium does not lie in the range; c keeps one sign over the range; its smallest size is at least
    1 / SCREEN_C_RATIO of its largest; and the relaxation time with the delay is below SCREEN_RELAXATION at every
    speed. c and the relaxation time are evaluated on SCREEN_GRID_POINTS speeds spread evenly over the range, ends
    included. They are defined only where the desired speed exceeds the top of the range, and where it does not, the
    last three conditions count as not met. Each condition is evaluated on its own, so that the share of draws meeting
    it is its own share."""
    out = {"desired speed": bool(p[1] > v_max + SCREEN_MARGIN)}
    kink = ni_kink_speed(p)
    out["kink"] = kink is None or not v_min <= kink <= v_max
    if not p[1] > v_max:
        out.update({"sign of c": False, "spread of c": False, "relaxation time": False})
        return out
    speeds = np.linspace(v_min, v_max, SCREEN_GRID_POINTS)
    c = ni_c(speeds, p)
    out["sign of c"] = bool(np.all(c > 0.0) or np.all(c < 0.0))
    out["spread of c"] = bool(np.min(np.abs(c)) >= np.max(np.abs(c)) / SCREEN_C_RATIO)
    out["relaxation time"] = bool(np.all(ni_relaxation_times(speeds, p) < SCREEN_RELAXATION))
    return out


def ni_screen(p, v_min, v_max):
    """Whether a vector passes the screen of Ni's model, and if not, the first condition it misses."""
    conditions = ni_screen_conditions(p, v_min, v_max)
    for name in NI_SCREEN_CONDITIONS:
        if not conditions[name]:
            return False, name
    return True, ""


def ni_settled_speed(gap, v_leader, p):
    """The follower's speed v_g at which the acceleration is zero at the given gap behind a leader at v_leader, the
    root in [0, V) of 1 - v / V = exp(1 - (gap + NI_LEADER_LENGTH) / s_star(v, v_leader)), by bisection. It is zero if
    the acceleration at rest is not positive."""
    spacing = gap + NI_LEADER_LENGTH
    if ni_acceleration(spacing, 0.0, v_leader, p) <= 0.0:
        return 0.0
    low, high = 0.0, p[1]
    for _ in range(200):
        middle = 0.5 * (low + high)
        if ni_acceleration(spacing, middle, v_leader, p) > 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


# ---------------------------------------------------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------------------------------------------------

class InputError(Exception):
    """The input is malformed, or an output file already exists."""


def read_table(path, columns):
    """The rows of a CSV file with a header that holds every named column, as dictionaries of strings."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise InputError(f"{path} is missing")
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise InputError(f"{path} lacks the columns {', '.join(missing)}")
        return list(reader)


def number(row, column, path="input"):
    """A cell as a float, or None if it is empty."""
    text = row[column]
    if text == "":
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise InputError(f"{path}: the cell {column} = {text!r} is not a number") from exc


def read_vectors(path):
    """The file of vectors as a dictionary from (block, slot) to the tuple of values in member order.

    Each value is read as the single-precision number its text names, as the C++ program reads it."""
    rows = read_table(path, ("block", "slot", "index", "name", "value"))
    out = {}
    for row in rows:
        key = (row["block"], int(row["slot"]))
        out.setdefault(key, []).append((int(row["index"]), float(np.float32(row["value"]))))
    return {key: tuple(v for _, v in sorted(values)) for key, values in out.items()}


def refuse_existing(paths):
    existing = [str(p) for p in paths if pathlib.Path(p).exists()]
    if existing:
        raise InputError("refusing to overwrite " + ", ".join(existing))


class CompletenessError(Exception):
    """The program's outputs are not complete, or not consistent with its list of jobs."""


def bins_for(period, k):
    """The number of bins at period P and k steps per frame, as the program computes it."""
    return min(MOST_BINS, math.floor(period * FRAMES_PER_SECOND * k) // 4)


# ---------------------------------------------------------------------------------------------------------------------
# Readers into numpy arrays
# ---------------------------------------------------------------------------------------------------------------------

RECORDS_TITLE = "rate_test records"
FIELD_TYPES = {"int32": ("<i4", 4), "float32": ("<f4", 4), "float64": ("<f8", 8)}


def _header_lines(path):
    with path.open("rb") as f:
        start = f.read(256).decode("ascii", errors="replace").splitlines()
        sizes = [line.split() for line in start if line.startswith("header_bytes ")]
        if not start or start[0].strip() != RECORDS_TITLE or not sizes or not sizes[0][1].isdigit():
            raise InputError(f"{path} does not begin with the header of a file of records")
        size = int(sizes[0][1])
        f.seek(0)
        text = f.read(size).decode("ascii", errors="replace")
    if len(text) != size or not text.endswith("\n"):
        raise InputError(f"{path}: the header is shorter than it says")
    return size, [line.strip() for line in text.splitlines()[1:] if line.strip()]


def read_record_header(path):
    """The text header of a file of records: a dictionary of its numbers and its kind, and its fields as (name, type,
    offset, size)."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise InputError(f"{path} is missing")
    size, lines = _header_lines(path)
    info, fields = {"header_bytes": size}, []
    try:
        for line in lines:
            words = line.split()
            if words[0] == "field":
                fields.append((words[1], words[2], int(words[3]), int(words[4])))
            elif words[0] == "kind":
                info["kind"] = words[1]
            else:
                info[words[0]] = int(words[1])
    except (IndexError, ValueError) as exc:
        raise InputError(f"{path}: a line of the header does not parse") from exc
    for name in ("kind", "record_bytes", "records"):
        if name not in info:
            raise InputError(f"{path}: the header lacks {name}")
    return info, fields


def _field_dtype(path, fields, itemsize, extra=()):
    names, formats, offsets = [], [], []
    for name, kind, offset, size in fields:
        if kind not in FIELD_TYPES or FIELD_TYPES[kind][1] != size:
            raise InputError(f"{path}: the field {name} has the type {kind} of {size} bytes")
        names.append(name)
        formats.append(FIELD_TYPES[kind][0])
        offsets.append(offset)
    for name, form, offset in extra:
        names.append(name)
        formats.append(form)
        offsets.append(offset)
    try:
        return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": itemsize})
    except (TypeError, ValueError) as exc:
        raise InputError(f"{path}: the fields do not fit a record of {itemsize} bytes") from exc


def _mapped(path, info, dtype):
    path = pathlib.Path(path)
    expected = info["header_bytes"] + info["record_bytes"] * info["records"]
    if path.stat().st_size != expected:
        raise InputError(f"{path} has {path.stat().st_size} bytes, and its header says {expected}")
    if info["records"] == 0:
        return np.zeros(0, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=info["header_bytes"], shape=(info["records"],))


def read_records(path, kind):
    """The records of a file of fixed records, mapped from disk, with a dtype built from the header's field lines."""
    info, fields = read_record_header(path)
    if info["kind"] != kind:
        raise InputError(f"{path} is of the kind {info['kind']}, and {kind} was expected")
    return info, _mapped(path, info, _field_dtype(path, fields, info["record_bytes"]))


def _round8(n):
    return (n + 7) // 8 * 8


def read_loops(path):
    """The second part's records, mapped from disk: the fixed fields, then the arrays own, pair_sums, empty_bins and
    replicate_collided of one float64 per replicate, and pairs of one float32 per pair of replicates.

    The arrays begin where the fixed fields end, rounded up to 8 bytes, and the record must hold exactly them."""
    info, fields = read_record_header(path)
    if info["kind"] != "part2_loops" or "replicates" not in info or "pairs" not in info:
        raise InputError(f"{path} is not a file of the second part's loops with replicates and pairs")
    n, m = info["replicates"], info["pairs"]
    fixed = _round8(max((offset + size for _, _, offset, size in fields), default=0))
    if n < 2 or m != n * (n - 1) // 2 or _round8(fixed + 32 * n + 4 * m) != info["record_bytes"]:
        raise InputError(f"{path}: {n} replicates and {m} pairs do not fill records of {info['record_bytes']} bytes")
    extra = [(name, ("<f8", (n,)), fixed + 8 * n * i)
             for i, name in enumerate(("own", "pair_sums", "empty_bins", "replicate_collided"))]
    extra.append(("pairs", ("<f4", (m,)), fixed + 32 * n))
    return info, _mapped(path, info, _field_dtype(path, fields, info["record_bytes"], extra))


def pair_matrix_of(record):
    """The matrix of the pair areas of the kept replicates of one record of read_loops, own areas on its diagonal."""
    kept = record["replicate_collided"] == 0.0
    n = int(np.count_nonzero(kept))
    m = np.zeros((n, n))
    upper = np.triu_indices(n, 1)
    m[upper] = record["pairs"][:len(upper[0])]
    m = m + m.T
    m[np.diag_indices(n)] = record["own"][kept]
    return m


def read_columns(path, ints=(), floats=(), texts=()):
    """The named columns of a CSV file with a header row, as numpy arrays of int64, float64 and str."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise InputError(f"{path} is missing")
    wanted = tuple(ints) + tuple(floats) + tuple(texts)
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        missing = [c for c in wanted if c not in header]
        if missing:
            raise InputError(f"{path} lacks the columns {', '.join(missing)}")
        places = [header.index(c) for c in wanted]
        cells = [[] for _ in wanted]
        for line, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise InputError(f"{path}: line {line} has {len(row)} cells and the header {len(header)}")
            for column, place in zip(cells, places):
                column.append(row[place])
    out = {}
    try:
        for name, column in zip(wanted, cells):
            kind = np.int64 if name in ints else (np.float64 if name in floats else str)
            out[name] = np.array(column, dtype=kind) if column else np.zeros(0, dtype=kind)
    except ValueError as exc:
        raise InputError(f"{path}: a cell does not parse as its column's type") from exc
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------------------------------------------------

EPISODE_HEADER = np.dtype([("episode_id", "<i4"), ("follower_id", "<i4"), ("leader_id", "<i4"), ("lane", "<i4"),
                           ("start_frame", "<i4"), ("n_frames", "<i4"), ("L_leader", "<f4"), ("L_follower", "<f4")])
EPISODE_EXTENSION = np.dtype([("version", "<i4"), ("n_frames", "<i4"), ("frame_rate", "<i4")])
FRAME = np.dtype([("frame_id", "<i4"), ("x_leader", "<f4"), ("v_leader", "<f4"), ("x_follower", "<f4"),
                  ("v_follower", "<f4"), ("s_obs", "<f4"), ("dv_obs", "<f4")])
EPISODE_RATES = (10, 25, 30)
VERSION_1_RATE = 10
VERSION_2_MARKER = -2


def episode_path(folder, episode_id):
    return pathlib.Path(folder) / f"episode_{int(episode_id):04d}.bin"


def read_episode(path):
    """An episode file of version 1 or 2: its header as a dictionary, its frames, its frame rate and its version.

    In version 1 the frames follow the header at 10 frames per second. In version 2 the header's count of frames is
    -2, and three int32 follow it: the version, 2, the number of frames and the frame rate."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise InputError(f"{path} is missing")
    data = path.read_bytes()
    if len(data) < EPISODE_HEADER.itemsize:
        raise InputError(f"{path} is shorter than a header")
    header = np.frombuffer(data, dtype=EPISODE_HEADER, count=1)[0]
    head = {name: header[name].item() for name in EPISODE_HEADER.names}
    offset, version, rate, n = EPISODE_HEADER.itemsize, 1, VERSION_1_RATE, head["n_frames"]
    if n == VERSION_2_MARKER:
        if len(data) < offset + EPISODE_EXTENSION.itemsize:
            raise InputError(f"{path} is shorter than the header of version 2")
        ext = np.frombuffer(data, dtype=EPISODE_EXTENSION, count=1, offset=offset)[0]
        version, n, rate = int(ext["version"]), int(ext["n_frames"]), int(ext["frame_rate"])
        offset += EPISODE_EXTENSION.itemsize
        if version != 2:
            raise InputError(f"{path} names the version {version}, and versions 1 and 2 are read")
        if rate not in EPISODE_RATES:
            raise InputError(f"{path} names the frame rate {rate}, which no episode may carry")
    if n < 0 or len(data) != offset + n * FRAME.itemsize:
        raise InputError(f"{path} has a number of frames other than its header says")
    head["n_frames"] = n
    return head, np.frombuffer(data, dtype=FRAME, offset=offset), rate, version
