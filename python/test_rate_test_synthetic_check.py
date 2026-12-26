"""Tests of the pair areas, the intervals, the forms of the fit and the synthetic check, on made-up paths only.

Run it from any folder with
    python -I test_rate_test_synthetic_check.py

Each test prints PASS or FAIL, and the exit status is the number of tests that failed. No test reads a file.
"""
import math
import pathlib
import sys
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import rate_test_lib as lib  # noqa: E402
import rate_test_synthetic_check as check  # noqa: E402

TESTS = []


def test(function):
    TESTS.append(function)
    return function


def ellipse(n, centre_v, centre_s, a_v, a_s, phase, turns=1.0):
    """A path of n points around an ellipse, traversed turns times, starting at the phase."""
    theta = phase + 2.0 * math.pi * turns * np.arange(n) / n
    return centre_s - a_s * np.sin(theta), centre_v + a_v * np.cos(theta)


@test
def pair_area_of_two_ellipses():
    """The pair area of two whole ellipses with phases a and b is pi a_v a_s cos(a - b), and its own area pi a_v a_s."""
    n = 4000
    s1, v1 = ellipse(n, 10.0, 20.0, 0.5, 2.0, 0.3)
    s2, v2 = ellipse(n, 12.0, 25.0, 0.5, 2.0, 1.4)
    exact = math.pi * 0.5 * 2.0
    polygon = n / (2.0 * math.pi) * math.sin(2.0 * math.pi / n)
    assert abs(lib.loop_area(v1, s1) - exact * polygon) < 1e-9
    assert abs(lib.pair_area(s1, v1, s2, v2) - exact * polygon * math.cos(1.4 - 0.3)) < 1e-9
    assert lib.loop_area(v1, s1) > 0.0, "the spacing larger while speeding up gives a positive area"


@test
def pair_matrix_and_identity():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(7, 50)).cumsum(axis=1)
    v = rng.normal(size=(7, 50)).cumsum(axis=1)
    m = lib.pair_matrix(s, v)
    for i in range(7):
        assert abs(m[i, i] - lib.loop_area(v[i], s[i])) < 1e-9
        for j in range(7):
            assert abs(m[i, j] - lib.pair_area(s[i], v[i], s[j], v[j])) < 1e-9
    brute = np.mean([m[i, j] for i in range(7) for j in range(7) if i != j])
    assert abs(lib.area_from_pairs(m) - brute) < 1e-9
    mean_area = lib.loop_area(v.mean(axis=0), s.mean(axis=0))
    assert abs(lib.area_from_mean_path(mean_area, np.diag(m)) - brute) < 1e-9


@test
def jackknife_and_resampling_against_brute_force():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(9, 9))
    m = 0.5 * (x + x.T)
    loo = lib.jackknife_values(m)
    for i in range(9):
        keep = [j for j in range(9) if j != i]
        assert abs(loo[i] - lib.area_from_pairs(m[np.ix_(keep, keep)])) < 1e-12
    counts = rng.multinomial(9, np.full(9, 1 / 9), size=20)
    fast = lib.weighted_pair_areas(m, counts)
    for b, w in enumerate(counts):
        num = sum(w[i] * w[j] * m[i, j] for i in range(9) for j in range(9) if i != j)
        den = sum(w[i] * w[j] for i in range(9) for j in range(9) if i != j)
        assert abs(fast[b] - num / den) < 1e-12
    ones = np.ones((1, 9))
    assert abs(lib.weighted_pair_areas(m, ones)[0] - lib.area_from_pairs(m)) < 1e-12


@test
def forms_of_the_fit():
    p = np.array(lib.LONGEST_PERIODS)
    for form, powers in lib.FIT_FORMS.items():
        areas = 3.0 + sum(10.0 ** (k + 1) * p ** -float(k) for k in powers if k > 0)
        assert abs(lib.fit_a0(p, areas, form) - 3.0) < 1e-9, form
        assert abs(lib.a0_weights(p, form).sum() - 1.0) < 1e-12
    w = lib.a0_weights(p, 1)
    assert np.allclose(w, [0.695, -1.351, -0.831, 0.520, 1.967], atol=5e-4)
    assert abs(math.sqrt(float(np.sum(w * w))) - 2.67) < 5e-3
    assert abs(float(np.sum(w * p)) / 1280.0 - 1.62) < 1e-2
    g = lib.growth_weights(p)
    assert abs(float(g @ (5.0 * p + 2.0 + 30.0 / p)) - 5.0) < 1e-9


@test
def rank_intervals():
    assert lib.median_interval_ranks(100)[:2] == (40, 61)
    assert lib.median_interval_ranks(10)[:2] == (2, 9)
    assert lib.median_interval_ranks(97)[:2] == (39, 59)
    assert lib.median_interval_ranks(5) is None
    lo, hi, _ = lib.median_interval_of_ranges(np.arange(100.0), np.arange(100.0) + 0.5)
    assert lo == 39.0 and hi == 60.5
    _, below, above = lib.median_three_versions(np.arange(97.0), np.arange(97.0), 3)
    assert below[0] < lib.median_interval_of_ranges(np.arange(97.0), np.arange(97.0))[0] < above[0]


@test
def the_band_and_its_conditions():
    assert abs(lib.band_value(1.75, 4.5, 10.0) - (-33.43)) < 0.01
    assert lib.band_value(1.75, 4.5, 2.0) == 0.0
    mid = (1.75, 1.75, 4.5, -11.0, -0.55, 0.55, 10.0, 0.55, 3.0)
    flags, third, fourth = lib.band_conditions(mid, 20.0, 10.0, 320.0, 0.1 / 16)
    assert all(flags) and third > 0 and fourth > 0
    assert abs(lib.step_limit(1.04, 1.01) - 1.0) < 1e-12


@test
def descriptions_and_readings():
    level = {k: 0.0 for k in lib.PART1_KS}
    assert lib.describe_amplitude({k: 1.0 for k in lib.PART1_KS}, level) == "keeps its size"
    assert lib.describe_amplitude({k: 1.0 / k for k in lib.PART1_KS}, level) == "of the size of the step"
    assert lib.describe_amplitude({k: 0.0 for k in lib.PART1_KS}, level) == "at rest"
    z, p, n = "zero", "positive", "negative"
    assert lib.reading_of_vector([z] * 5, z) == lib.READING_NONE_SEEN
    assert lib.reading_of_vector([p] * 5, p) == lib.READING_COASTING
    assert lib.reading_of_vector([z, z, z, n, n], n) == lib.READING_MATCHING
    assert lib.reading_of_vector([n] * 5, n) == lib.READING_MATCHING
    assert lib.reading_of_vector([p] * 5, z) == lib.READING_CYCLE
    assert lib.reading_of_vector([z, p, z, p, z], z) == lib.READING_OTHER
    assert lib.reading_of_vector([z, None, z, z, z], z) == lib.READING_UNKNOWN
    assert lib.sign_by_interval((-1.0, 2.0)) == z and lib.sign_by_interval((0.5, 2.0)) == p


@test
def short_model_rule():
    cc = tuple(np.float64(x) for x in (1.75, 1.75, 4.5, 0.55, 3.0))
    v = np.array([10.0, 10.0, 10.0, 10.0])
    gap = np.array([19.0, 21.0, 21.0, 30.0])
    v_l = np.array([10.0, 10.0, 10.5, 10.0])
    a, regime = lib.short_model_acceleration(gap, v, v_l, *cc)
    assert list(a) == [-0.55, -0.55, 0.55, 3.0]
    assert list(regime) == [lib.SHORT_EMERGENCY, lib.SHORT_FOLLOWING, lib.SHORT_FOLLOWING, lib.SHORT_FREE]
    x, v2, _ = lib.short_model_step(np.zeros(4), v, gap, v_l, cc, 0.1, np.float64)
    assert np.allclose(x, 1.0) and np.allclose(v2, v + a * 0.1)


@test
def continuous_form_against_its_own_pair_matrix():
    """The factor form e' H e of the check equals the pair matrix of the paths it describes."""
    period, osc = float(lib.LONGEST_PERIODS[0]), 37.0
    spacings, speeds = check.basis_paths(period, osc, check.RANGE_10_20, 2000)
    h = lib.pair_matrix(spacings, speeds)
    psi = np.array([0.1, 1.7, 3.3, 5.0])
    e = check.factor(psi)
    m = lib.pair_matrix(e @ spacings, e @ speeds)
    assert np.allclose(m, e @ h @ e.T, atol=1e-9)
    per = check.Period(e, h, np.ones((1, 4)), np.ones((1, 4)), np.array([12.0]))
    assert abs(per.pairs - lib.area_from_pairs(m)) < 1e-9
    assert abs(per.jack_var - lib.jackknife_variance(lib.jackknife_values(m))) < 1e-9
    counts = np.random.default_rng(3).multinomial(4, np.full(4, 0.25), size=50).astype(float)
    counts = counts[(counts > 0).sum(axis=1) >= 2]
    weight = counts.sum(axis=1) ** 2 - (counts * counts).sum(axis=1)
    resampled = check.Period(e, h, counts, counts * counts, weight)
    assert np.allclose(resampled.draws, lib.weighted_pair_areas(m, counts), atol=1e-9)


@test
def exact_binning_equals_full_binning():
    for period in (lib.LONGEST_PERIODS[1], lib.LONGEST_PERIODS[3]):
        s, v, n = check.full_binning(733.37, period, check.RANGE_10_20, 23.0, 0.4)
        es, ev, en = check.exact_binning(733.37, period, check.RANGE_10_20, 23.0, 0.4)
        assert np.array_equal(n, en)
        assert np.max(np.abs(s - es)) < 1e-9 and np.max(np.abs(v - ev)) < 1e-9


@test
def own_term_matches_the_matrix():
    for t in (7.3, 31.7, 97.0):
        h = check.h_matrix(lib.LONGEST_PERIODS[2], t, check.RANGE_10_20)
        g = lib.kept_cycle_share(t, lib.LONGEST_PERIODS[2])
        known = lib.own_term(g, check.ORBIT, lib.LONGEST_PERIODS[2], t)
        assert abs((h[1, 1] + h[2, 2]) / 2.0 - known) < 1e-3 * max(1.0, abs(known))


@test
def band_base_has_the_band_area():
    """The base path with corners has the band's area, -cc2 (D - cc2 / cc1), to the bins' resolution."""
    v, s = check.band_path(20.0, 10.0, 20000)
    area = lib.loop_area(v, s)
    assert abs(area - lib.band_value(check.BAND_CC1, check.BAND_CC2, 10.0)) < 1e-2, area


@test
def reports_hold_only_the_spans_run():
    """The reports of coverage and of the five sizes print only the ways of drawing the phases that the records hold,
    as in the run on the exact binning, which holds two of the three."""
    import contextlib
    import io
    names = [(c, f) for c in ("jackknife", "resampling") for f in (1, 2, 3, "joined")]
    result = {n: (-1.0, 1.0) for n in names}
    result["truth"] = 0.0
    records = [(span, "31.7 s", 31.7, result) for span, _ in check.EXACT_SPANS]
    sizes = {(c, f): (-1.0, 1.0) for c in ("jackknife", "resampling") for f in (1, "joined")}
    sizes_records = [(span, 31.7, [sizes] * len(check.SIZES)) for span, _ in check.EXACT_SPANS]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        worst = check.report_coverage(records)
        check.report_sizes(sizes_records)
    text = out.getvalue()
    assert list(worst) == [span for span, _ in check.EXACT_SPANS], list(worst)
    assert "extra over 60 s" not in text, text
    assert "nan" not in text, text
    for span, _ in check.EXACT_SPANS:
        assert f"{span:17s} resampling, form joined: 1.0000 of 1" in text, text


@test
def shares_are_written_for_the_program_span():
    """The file of shares holds, for the program's way of drawing the phases and the interval in use, each case's
    shares, their range over the cases, and the share read as no persistent part seen."""
    import contextlib
    import io
    import json
    import tempfile
    names = [(c, f) for c in ("jackknife", "resampling") for f in (1, 2, 3, "joined")]
    inside = {n: (-1.0, 1.0) for n in names} | {"truth": 0.0}
    above = {n: (0.5, 1.0) for n in names} | {"truth": 0.0}
    records = [(check.PROGRAM_SPAN, "31.7 s", 31.7, inside)] * 3 + [(check.PROGRAM_SPAN, "31.7 s", 31.7, above)]
    records += [(check.PROGRAM_SPAN, "97 s", 97.0, inside)] * 2
    records += [(check.PROGRAM_SPAN, "band base, drawn", 40.0, above)]
    # A drawn case whose groups by period, from T_BINS, enter the cases of the file but not the range.
    records += [(check.PROGRAM_SPAN, "drawn", 15.0, inside), (check.PROGRAM_SPAN, "drawn", 90.0, above)]
    sizes = {(c, f): (-1.0, 1.0) for c in ("jackknife", "resampling") for f in (1, "joined")}
    sizes_records = [(check.PROGRAM_SPAN, 31.7, [sizes] * len(check.SIZES))]
    with contextlib.redirect_stdout(io.StringIO()):
        per_case, seen = check.report_coverage(records), check.report_sizes(sizes_records)
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "shares.json"
        check.write_shares(path, "continuous", 4, per_case, seen)
        shares = json.loads(path.read_text(encoding="ascii"))
    assert shares["cases"]["31.7 s"] == [0.75, 0.25, 0.0], shares
    assert shares["cases"]["97 s"] == [1.0, 0.0, 0.0], shares
    assert shares["cases"]["band base, drawn"] == [0.0, 1.0, 0.0], shares
    assert shares["cases"]["drawn in [80, 120) s"] == [0.0, 1.0, 0.0], shares
    assert shares["range"] == {"contains": [0.5, 1.0], "above": [0.0, 0.5], "below": [0.0, 0.0]}, shares
    assert shares["range_over"] == ["31.7 s", "97 s", "drawn"], shares
    assert shares["none_seen"] == 1.0 and shares["interval"] == ["resampling", "joined"], shares


@test
def a_failed_gate_exits_with_three():
    """When the full binning does not equal the exact closed form, the check stops with 3 and writes no file of
    shares."""
    import contextlib
    import io
    import tempfile
    saved = check.gate
    check.gate = lambda full_binnings: False
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "shares.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = check.main(["--sections", "statistics", "--repeats", "2", "--full-binnings", "10",
                                   "--shares-out", str(path)])
            assert code == 3 and not path.exists(), code
    finally:
        check.gate = saved


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failed} of {len(TESTS)} tests passed")
    return failed


if __name__ == "__main__":
    sys.exit(main())
