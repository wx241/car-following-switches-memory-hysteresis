"""The spectrum of the recorded speed and acceleration of a folder of episodes, and what share of their power lies at
the higher frequencies.

Run it from any folder with
    python -I spectrum_episodes.py --episodes-dir FOLDER --episode-ids FILE --out-dir FOLDER --label NAME
                                   [--frame-rate 10]

The file given by --episode-ids lists the identifiers of the episodes, in the form that episode_list.py describes. The
script opens only the files episode_NNNN.bin of those identifiers and refuses an episode at any frame rate but the one
given, 10 frames per second unless said otherwise. --label names the data set in the outputs.

For each episode and each series, the follower's recorded speed, its acceleration as the difference of consecutive
speeds divided by the frame interval, and the leader's recorded speed:
1. the series is cut into segments of 128 frames that overlap by half; each segment loses its mean and its straight-line
   trend, is multiplied by a Hann window, and gives a power spectrum; the spectra of an episode's segments are averaged;
2. the episode's share of power above 1 Hz and above 2.5 Hz is taken from its averaged spectrum, without the bin at
   zero frequency.
Over the episodes of the folder:
3. the logarithm of the episodes' spectra is averaged frequency by frequency, with its quartiles over the episodes;
4. a straight line is fitted by least squares with equal weights to the averaged logarithm against the logarithm of
   the frequency between 1 Hz and 5 Hz, and its slope is reported;
5. the episodes are drawn with replacement 1,000 times by a fixed seed, and steps 3 and 4 and the medians of the shares
   are computed again on each draw, which gives 95 percent intervals from the 2.5th and the 97.5th percentiles.
A difference of speeds raises the high frequencies by construction, so the shape that the same difference gives to
white noise, 4 sin^2(pi f / rate), is written beside the spectrum of the acceleration.

The controls are computed first, on made-up series whose answer is known. There are three. The first is noise with
a power law of slope -2 plus white noise of a known level. The second is white noise through a first-order low-pass
filter with a cut-off of 1 Hz. For each of these two, the expected slope between 1 Hz and 5 Hz and the expected shares
are computed from the constructed spectrum. The third is white noise of unit variance, whose spectrum has the known
level 1 / rate, which the slope and the shares cannot see, since they do not change when the whole spectrum is scaled.
The same procedure is run on 200 made-up series of 468 frames of each control. The report gives each expected value
beside the 2.5th and 97.5th percentiles of the 200 estimates, and beside their mean. An expected value outside its
percentiles means the procedure is wrong, which is a check of the code: the script then writes its outputs and exits
with code 3. The detrending and the window remove power at the lowest frequencies, so on a steep spectrum the mean of
the estimated shares lies above the expected share. For the power law at 200 series the difference is about 10
standard errors of the mean, while the percentiles contain the expected value; the mean shows the bias.

The frequencies of 1 Hz and 2.5 Hz, the fit between 1 Hz and 5 Hz, the segments of 128 frames with a Hann window and
half overlap, and the intervals from 1,000 draws are conventions; no frequency is a pass mark, and the whole averaged
spectrum is written. An episode shorter than one segment is left out and listed.

OUTPUT_FOLDER receives spectrum_report.txt, spectrum_episodes.csv (the shares of every episode and series),
spectrum_average.csv (the averaged logarithm of the power and its quartiles at every frequency of every series),
episodes_read.txt and episode_ids_read.txt. The script refuses an output folder that holds any of them.

Exit codes: 0 when the outputs are written and the controls agree, 2 for bad arguments, an episode that cannot be read
or an output folder refused, and 3 when the outputs are written and a control disagrees.
"""
import argparse
import csv
import hashlib
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import episode_list  # noqa: E402

SEGMENT = 128
LOW_CUT, HIGH_CUT = 1.0, 2.5
FIT_RANGE = (1.0, 5.0)
DRAWS = 1000
DRAW_SEED = 2026112601
CONTROL_SEED = 2026112602
CONTROL_SERIES = 200
CONTROL_FRAMES = 468
CONTROL_SLOPE = -2.0
CONTROL_WHITE = 1e-3
CONTROL_CUTOFF = 1.0
SERIES = ("follower_speed", "follower_acceleration", "leader_speed")
OUTPUTS = ("spectrum_report.txt", "spectrum_episodes.csv", "spectrum_average.csv", "episodes_read.txt",
           episode_list.IDS_READ_FILE)

HEADER_TYPE = np.dtype([("episode_id", "<i4"), ("follower_id", "<i4"), ("leader_id", "<i4"), ("lane", "<i4"),
                        ("start_frame", "<i4"), ("n_frames", "<i4"), ("L_leader", "<f4"), ("L_follower", "<f4")])
FRAME_TYPE = np.dtype([("frame_id", "<i4"), ("x_leader", "<f4"), ("v_leader", "<f4"), ("x_follower", "<f4"),
                       ("v_follower", "<f4"), ("s_obs", "<f4"), ("dv_obs", "<f4")])
EXTENSION_TYPE = np.dtype([("version", "<i4"), ("n_frames", "<i4"), ("frame_rate", "<i4")])
VERSION_2_MARKER = -2
VERSION_1_RATE = 10


class InputError(Exception):
    """An argument, an episode or the output folder is refused."""


# ---------------------------------------------------------------------------------------------------------------------
# Reading the episodes
# ---------------------------------------------------------------------------------------------------------------------

def read_episode(path, episode_id, rate):
    """The frames of an episode file of version 1 or 2, after checking its size, its identifier and its frame rate."""
    data = pathlib.Path(path).read_bytes()
    if len(data) < HEADER_TYPE.itemsize:
        raise InputError(f"{path} is shorter than an episode header")
    header = np.frombuffer(data, dtype=HEADER_TYPE, count=1)[0]
    offset, found, n = HEADER_TYPE.itemsize, VERSION_1_RATE, int(header["n_frames"])
    if n == VERSION_2_MARKER:
        if len(data) < offset + EXTENSION_TYPE.itemsize:
            raise InputError(f"{path} is shorter than a version 2 header")
        extension = np.frombuffer(data, dtype=EXTENSION_TYPE, offset=offset, count=1)[0]
        if int(extension["version"]) != 2:
            raise InputError(f"{path}: the header marks version 2, and the version field holds {extension['version']}")
        n, found = int(extension["n_frames"]), int(extension["frame_rate"])
        offset += EXTENSION_TYPE.itemsize
    if n < 2 or len(data) - offset != n * FRAME_TYPE.itemsize:
        raise InputError(f"{path}: the header gives {n} frames, which the file's size does not hold")
    if int(header["episode_id"]) != episode_id:
        raise InputError(f"{path}: its header gives the identifier {int(header['episode_id'])}")
    if found != rate:
        raise InputError(f"{path} is at {found} frames per second, and this run takes {rate}")
    return np.frombuffer(data, dtype=FRAME_TYPE, offset=offset, count=n)


def series_of(frames, rate):
    speed = frames["v_follower"].astype(np.float64)
    return {"follower_speed": speed, "follower_acceleration": np.diff(speed) * rate,
            "leader_speed": frames["v_leader"].astype(np.float64)}


# ---------------------------------------------------------------------------------------------------------------------
# The spectrum
# ---------------------------------------------------------------------------------------------------------------------

def frequencies(rate):
    return np.fft.rfftfreq(SEGMENT, d=1.0 / rate)


def episode_spectrum(x, rate):
    """The average of the power spectra of the half-overlapping segments of 128 frames, each without its mean and
    straight-line trend and with a Hann window, and the number of segments; None for a series shorter than one."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < SEGMENT:
        return None, 0
    starts = range(0, len(x) - SEGMENT + 1, SEGMENT // 2)
    window = np.hanning(SEGMENT)
    t = np.arange(SEGMENT, dtype=np.float64)
    power = []
    for s in starts:
        seg = x[s:s + SEGMENT]
        slope, intercept = np.polyfit(t, seg, 1)
        seg = (seg - (slope * t + intercept)) * window
        power.append(np.abs(np.fft.rfft(seg)) ** 2 / (rate * np.sum(window ** 2)))
    return np.mean(power, axis=0), len(power)


def shares(power, f):
    """The share of the power above 1 Hz and above 2.5 Hz, without the bin at zero frequency."""
    total = np.sum(power[1:])
    if not total > 0:
        return math.nan, math.nan
    return float(np.sum(power[f > LOW_CUT]) / total), float(np.sum(power[f > HIGH_CUT]) / total)


def fit_slope(mean_log_power, f):
    """The least-squares slope of the averaged log power against the log frequency between 1 Hz and 5 Hz."""
    keep = (f >= FIT_RANGE[0]) & (f <= FIT_RANGE[1])
    return float(np.polyfit(np.log(f[keep]), mean_log_power[keep], 1)[0])


def summarize(spectra, share_rows, f, rng):
    """The averaged log power with its quartiles, the slope and the medians of the shares, and their intervals from
    draws of the episodes with replacement."""
    logs = np.log(np.array(spectra))
    mean_log = logs.mean(axis=0)
    first = np.array([r[0] for r in share_rows])
    second = np.array([r[1] for r in share_rows])
    n = len(spectra)
    draws = {"slope": [], "share_1": [], "share_2_5": []}
    for _ in range(DRAWS):
        pick = rng.integers(0, n, n)
        draws["slope"].append(fit_slope(logs[pick].mean(axis=0), f))
        draws["share_1"].append(float(np.median(first[pick])))
        draws["share_2_5"].append(float(np.median(second[pick])))
    interval = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}
    return {"mean_log": mean_log, "q25": np.percentile(logs, 25, axis=0), "q75": np.percentile(logs, 75, axis=0),
            "slope": fit_slope(mean_log, f), "share_1": float(np.median(first)),
            "share_2_5": float(np.median(second)), "interval": interval, "n": n}


# ---------------------------------------------------------------------------------------------------------------------
# The controls
# ---------------------------------------------------------------------------------------------------------------------

def expected_of(spectrum, f):
    """The expected slope and shares of a constructed spectrum on the frequencies of a segment."""
    power = spectrum(f)
    keep = (f >= FIT_RANGE[0]) & (f <= FIT_RANGE[1])
    slope = float(np.polyfit(np.log(f[keep]), np.log(power[keep]), 1)[0])
    return slope, *shares(power, f)


def power_law_series(rng, n, rate):
    """Noise whose power falls as f^-2 above 0.1 Hz, plus white noise of variance CONTROL_WHITE."""
    f = np.fft.rfftfreq(n, d=1.0 / rate)
    amplitude = np.zeros_like(f)
    amplitude[1:] = np.maximum(f[1:], 0.1) ** (CONTROL_SLOPE / 2)
    spectrum = amplitude * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    x = np.fft.irfft(spectrum, n)
    return x / np.std(x) + math.sqrt(CONTROL_WHITE) * rng.standard_normal(n)


def low_pass_series(rng, n, rate):
    """White noise through the first-order low-pass filter y[k] = a y[k-1] + (1 - a) x[k], a = exp(-2 pi fc / rate)."""
    a = math.exp(-2 * math.pi * CONTROL_CUTOFF / rate)
    x = rng.standard_normal(n + 200)
    y = np.zeros_like(x)
    for k in range(1, len(x)):
        y[k] = a * y[k - 1] + (1 - a) * x[k]
    return y[200:]


def power_law_shape(f):
    return np.maximum(f, 0.1) ** CONTROL_SLOPE


def power_law_level(rate):
    """The level c of the power law's spectrum c f^-2 once its series of CONTROL_FRAMES frames has unit variance: the
    one-sided spectrum, without the factor 2 that this script's estimate leaves out, sums to the variance as
    2 sum S df over the frequencies between 0 and the Nyquist frequency."""
    f = np.fft.rfftfreq(CONTROL_FRAMES, d=1.0 / rate)
    df = rate / CONTROL_FRAMES
    g = power_law_shape(f[1:])
    weights = np.full(len(g), 2.0)
    if CONTROL_FRAMES % 2 == 0:
        weights[-1] = 1.0
    return 1.0 / float(np.sum(weights * g) * df)


def control_spectra(rate):
    """The two controls: how a made-up series is made, and its constructed spectrum in this script's units, in which
    white noise of variance w has the flat spectrum w / rate."""
    a = math.exp(-2 * math.pi * CONTROL_CUTOFF / rate)
    level = power_law_level(rate)

    def low_pass(f):
        w = 2 * math.pi * f / rate
        return (1 - a) ** 2 / (1 - 2 * a * np.cos(w) + a * a) / rate

    def power_law(f):
        return level * power_law_shape(f) + CONTROL_WHITE / rate

    return {"power law of slope -2 plus white noise": (power_law_series, power_law),
            "white noise through a first-order low-pass at 1 Hz": (low_pass_series, low_pass)}


def run_controls(rate):
    """For each control: the expected slope and shares from the constructed spectrum, beside the 2.5th and 97.5th
    percentiles of the estimates from 200 made-up series, and whether every expected value lies inside them."""
    rng = np.random.default_rng(CONTROL_SEED)
    f = frequencies(rate)
    out = []
    for name, (make, spectrum) in control_spectra(rate).items():
        estimates = []
        for _ in range(CONTROL_SERIES):
            power, _ = episode_spectrum(make(rng, CONTROL_FRAMES, rate), rate)
            estimates.append((fit_slope(np.log(power), f), *shares(power, f)))
        estimates = np.array(estimates)
        expected = np.array(expected_of(spectrum, f))
        low = np.percentile(estimates, 2.5, axis=0)
        high = np.percentile(estimates, 97.5, axis=0)
        inside = bool(np.all((low <= expected) & (expected <= high)))
        out.append({"name": name, "what": ("slope", "share above 1 Hz", "share above 2.5 Hz"), "expected": expected,
                    "low": low, "high": high, "mean": estimates.mean(axis=0), "inside": inside})
    out.append(level_control(rng, rate))
    return out


def level_control(rng, rate):
    """The control of the spectrum's units: white noise of unit variance has the flat spectrum 1 / rate in this
    script's units, whose level the mean power over the frequencies above zero estimates. The slope and the shares do
    not change when the whole spectrum is scaled, so this is the control that sees an error of the units."""
    estimates = np.array([np.mean(episode_spectrum(rng.standard_normal(CONTROL_FRAMES), rate)[0][1:])
                          for _ in range(CONTROL_SERIES)])
    expected = np.array([1.0 / rate])
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {"name": "white noise of unit variance, the level of its spectrum", "what": ("level",),
            "expected": expected, "low": np.array([low]), "high": np.array([high]),
            "mean": np.array([estimates.mean()]), "inside": bool(low <= expected[0] <= high)}


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------

def sha256_of(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def analyze(folder, ids, rate):
    f = frequencies(rate)
    spectra = {s: [] for s in SERIES}
    rows, left_out, paths = [], [], []
    for e in ids:
        path = pathlib.Path(folder) / f"episode_{e:04d}.bin"
        paths.append(path)
        frames = read_episode(path, e, rate)
        series = series_of(frames, rate)
        for name in SERIES:
            power, segments = episode_spectrum(series[name], rate)
            if power is None:
                left_out.append((e, name, f"{len(series[name])} values, shorter than one segment"))
                continue
            if not np.all(np.isfinite(power)) or np.any(power[1:] <= 0):
                left_out.append((e, name, "a power that is not finite or is zero at a frequency above zero"))
                continue
            spectra[name].append(power)
            rows.append((e, name, segments, *shares(power, f)))
    rng = np.random.default_rng(DRAW_SEED)
    results = {}
    for name in SERIES:
        own = [(r[3], r[4]) for r in rows if r[1] == name]
        results[name] = summarize(spectra[name], own, f, rng) if spectra[name] else None
    return {"f": f, "rows": rows, "left_out": left_out, "results": results, "paths": paths}


def report_lines(a, controls, label, rate, files):
    lines = [f"Report of the spectrum of the recorded speed and acceleration, {label}, written by spectrum_episodes.py",
             f"Frame rate {rate} frames per second; segments of {SEGMENT} frames with half overlap and a Hann window; "
             f"intervals of 95 percent from {DRAWS} draws of the episodes with replacement. The frequencies of 1 Hz "
             "and 2.5 Hz and the fit between 1 Hz and 5 Hz are conventions, and no frequency is a pass mark."]
    if "arizona" in label.lower():
        lines.append("The Arizona episodes are segments of the tracks of vehicles that share eight ring runs, so these "
                     "intervals are nominal and much narrower than the data support.")
    lines.append("The controls agree with their known values." if all(c["inside"] for c in controls) else
                 "A CONTROL DISAGREES with its known value; the script exits with code 3, and this report is not to be "
                 "cited until it is explained.")
    lines += ["", "== Files"] + [f"{name}: {path}\n  SHA-256 {digest}" for name, path, digest in files]
    lines += ["", "== The controls, each expected value beside the 2.5th and 97.5th percentiles of "
                  f"{CONTROL_SERIES} made-up series of {CONTROL_FRAMES} frames"]
    for c in controls:
        cells = [f"{what} expected {e:.4g}, made-up {lo:.4g} to {hi:.4g} with mean {m:.4g}" for what, e, lo, hi, m in
                 zip(c["what"], c["expected"], c["low"], c["high"], c["mean"])]
        lines.append(f"  {c['name']}: " + "; ".join(cells))
    for name in SERIES:
        r = a["results"][name]
        lines += ["", f"== {name.replace('_', ' ')}"]
        if r is None:
            lines.append("  no episode is as long as one segment")
            continue
        iv = r["interval"]
        lines.append(f"  episodes {r['n']}; slope of the averaged log power between 1 Hz and 5 Hz {r['slope']:.4g}, "
                     f"interval {iv['slope'][0]:.4g} to {iv['slope'][1]:.4g}")
        lines.append(f"  median share of the power above 1 Hz {r['share_1']:.4g}, interval {iv['share_1'][0]:.4g} to "
                     f"{iv['share_1'][1]:.4g}; above 2.5 Hz {r['share_2_5']:.4g}, interval {iv['share_2_5'][0]:.4g} "
                     f"to {iv['share_2_5'][1]:.4g}")
        if name == "follower_acceleration":
            lines.append("  a difference of speeds raises the high frequencies by construction; spectrum_average.csv "
                         "gives beside it the shape 4 sin^2(pi f / rate) that the difference gives to white noise")
    lines += ["", f"== Series of episodes left out: {len(a['left_out'])}"]
    lines += [f"  episode {e}, {name}: {why}" for e, name, why in a["left_out"]]
    return lines


def write_outputs(out, a, lines, ids, rate):
    with open(out / "spectrum_report.txt", "x", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(out / "spectrum_episodes.csv", "x", encoding="ascii", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["episode", "series", "segments", "share_above_1_hz", "share_above_2_5_hz"])
        writer.writerows([e, s, n, repr(p), repr(q)] for e, s, n, p, q in a["rows"])
    with open(out / "spectrum_average.csv", "x", encoding="ascii", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["series", "frequency_hz", "mean_log_power", "q25_log_power", "q75_log_power",
                         "white_noise_difference_shape"])
        for name in SERIES:
            r = a["results"][name]
            if r is None:
                continue
            for k, fk in enumerate(a["f"]):
                shape = repr(4 * math.sin(math.pi * fk / rate) ** 2) if name == "follower_acceleration" else ""
                writer.writerow([name, repr(float(fk)), repr(float(r["mean_log"][k])), repr(float(r["q25"][k])),
                                 repr(float(r["q75"][k])), shape])
    (out / "episodes_read.txt").write_text("".join(f"{p.resolve()}\n" for p in a["paths"]), encoding="ascii",
                                           newline="\n")
    (out / episode_list.IDS_READ_FILE).write_text(episode_list.episode_ids_text(ids), encoding="ascii", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="The spectrum of the recorded speed and acceleration.")
    parser.add_argument("--episodes-dir", required=True)
    parser.add_argument("--episode-ids", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--frame-rate", type=int, default=10)
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return 2 if stop.code else 0
    out = pathlib.Path(args.out_dir)
    try:
        if any((out / name).exists() for name in OUTPUTS):
            raise InputError(f"{out} holds an output already")
        ids = episode_list.read_episode_ids(args.episode_ids)
        controls = run_controls(args.frame_rate)
        a = analyze(args.episodes_dir, ids, args.frame_rate)
    except (InputError, episode_list.ListError, OSError) as error:
        print(f"spectrum_episodes.py: error: {error}", file=sys.stderr)
        return 2
    script = pathlib.Path(__file__).resolve()
    files = [("this script", script, sha256_of(script)),
             ("list of identifiers", pathlib.Path(args.episode_ids).resolve(), sha256_of(args.episode_ids))]
    lines = report_lines(a, controls, args.label, args.frame_rate, files)
    out.mkdir(parents=True, exist_ok=True)
    write_outputs(out, a, lines, ids, args.frame_rate)
    print("\n".join(lines))
    return 0 if all(c["inside"] for c in controls) else 3


if __name__ == "__main__":
    sys.exit(main())
