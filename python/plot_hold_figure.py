"""Draws the figure of the held acceleration: the hold of Wiedemann 99 applied alone, again and again.

Run it from any folder with
    python -I plot_hold_figure.py OUTPUT_FILE

OUTPUT_FILE gets the figure, in the format of its extension; .pdf gives a vector file. The script refuses if
OUTPUT_FILE exists.

The hold is the rule of the following regime of SUMO's formulation of Wiedemann 99 for the acceleration it keeps
from the previous step, a_prev. The hard rule, in include/car_following/models/w99_sumo.hpp, is min(a_prev, -cc7)
when a_prev <= 0 and max(a_prev, cc7) otherwise. The smoothed rule, in include/car_following/models/w99_sumo_blend.hpp,
replaces the choice by the sign with the weight g = 1 / (1 + exp(a_prev / s)) of the branch for a_prev <= 0, where s is
the width of the smoothing, and returns g min(a_prev, -cc7) + (1 - g) max(a_prev, cc7). The script evaluates that
formula in double precision. It leaves out everything else the model does in a step: the other regimes, their gates
and the clips. So the figure shows the hold as a recurrent network of one unit, not the model.

cc7 is set to 0.55 m/s^2, the middle of its range of 0.1 to 1.0 m/s^2. The widths are chosen so that the slope of the
smoothed rule at zero, cc7 / (2 s), is 0.8, 2 and 8. N is the number of times the rule is applied.

Panel (a) is the rule itself, the next held acceleration against the current one, with the diagonal. A crossing of
the diagonal with a slope below 1 is an attractor. Panel (b) is the held acceleration after N steps against the one
at the start. Panel (c) is the size of its derivative with respect to the one at the start, on a logarithmic scale,
which is the product of the slopes of the rule along the way. The hard rule has slope 0 inside the band from -cc7 to
cc7 and slope 1 outside it, so its derivative after N steps is 0 or 1 and is not drawn in panel (c). The vertical
axis of panel (c) is cut at -80, and the script prints the lowest value of each curve.
"""
import argparse
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CC7 = 0.55
SLOPES_AT_ZERO = (0.8, 2.0, 8.0)
N = 50
POINTS = 4001
A_MAX = 1.5 * CC7
WIDTH_IN = 6.3  # the text width of an A4 page with margins of 2.5 cm
HEIGHT_IN = 2.5
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e4e4e4"
LOG_FLOOR = -80.0  # panel (c) is cut here; the script prints the lowest value of each curve
COLORS = {0.8: "#9bb8e0", 2.0: "#257de0", 8.0: "#0b3d82"}


def weight_down(a, s):
    """The weight of the branch for a <= 0, a logistic function of -a / s, clipped as the code clips it."""
    z = np.clip(-a / s, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def smoothed(a, s):
    """The smoothed hold and its slope with respect to a."""
    g = weight_down(a, s)
    low = np.minimum(a, -CC7)
    high = np.maximum(a, CC7)
    value = g * low + (1.0 - g) * high
    z = -a / s
    dg = np.where(np.abs(z) < 30.0, -g * (1.0 - g) / s, 0.0)
    slope = dg * (low - high) + g * (a < -CC7) + (1.0 - g) * (a > CC7)
    return value, slope


def hard(a):
    """The hard hold."""
    return np.where(a <= 0.0, np.minimum(a, -CC7), np.maximum(a, CC7))


def iterate(a0, s):
    """The held acceleration after N steps and the base-10 logarithm of the size of its derivative."""
    a = a0.copy()
    log_derivative = np.zeros_like(a0)
    for _ in range(N):
        a, slope = smoothed(a, s)
        with np.errstate(divide="ignore"):
            log_derivative += np.log10(np.abs(slope))
    return a, log_derivative


def check(s):
    """Stops if the analytic slope disagrees with a central difference, away from the corners at +-cc7."""
    a = np.linspace(-A_MAX, A_MAX, 997)
    a = a[np.abs(np.abs(a) - CC7) > 1e-3]
    step = 1e-6
    numeric = (smoothed(a + step, s)[0] - smoothed(a - step, s)[0]) / (2.0 * step)
    analytic = smoothed(a, s)[1]
    worst = np.max(np.abs(numeric - analytic) / np.maximum(1.0, np.abs(analytic)))
    if worst > 1e-5:
        sys.exit(f"the slope of the smoothed rule disagrees with a central difference by {worst:.2e} at s = {s}")


def style(axis):
    axis.grid(True, color=GRID, linewidth=0.5)
    axis.tick_params(colors=INK_SECONDARY, labelsize=7, length=2)
    for spine in axis.spines.values():
        spine.set_color(INK_SECONDARY)
        spine.set_linewidth(0.5)


def main():
    parser = argparse.ArgumentParser(description="Draws the figure of the held acceleration.")
    parser.add_argument("output")
    args = parser.parse_args()
    if os.path.exists(args.output):
        sys.exit(f"{args.output} exists; the script does not overwrite it")

    a0 = np.linspace(-A_MAX, A_MAX, POINTS)
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, HEIGHT_IN), constrained_layout=True)

    axes[0].plot(a0, a0, color=INK_SECONDARY, linewidth=0.5, linestyle=":", label="diagonal")
    axes[0].plot(a0, hard(a0), color=INK, linewidth=1.0, label="hard rule")
    axes[1].plot(a0, hard(a0), color=INK, linewidth=1.0)
    for slope in SLOPES_AT_ZERO:
        s = CC7 / (2.0 * slope)
        check(s)
        label = f"slope {slope:g} at zero"
        axes[0].plot(a0, smoothed(a0, s)[0], color=COLORS[slope], linewidth=0.8, label=label)
        after, log_derivative = iterate(a0, s)
        axes[1].plot(a0, after, color=COLORS[slope], linewidth=0.8)
        axes[2].plot(a0, log_derivative, color=COLORS[slope], linewidth=0.8)
        print(f"slope {slope:g}: s = {s:.4f} m/s^2; after {N} steps the held value from a0 = 0.1 cc7 is "
              f"{iterate(np.array([0.1 * CC7]), s)[0][0]:.4f}; log10 |derivative| ranges from "
              f"{np.min(log_derivative[np.isfinite(log_derivative)]):.1f} to {np.max(log_derivative):.1f}")

    axes[0].set_xlabel("held acceleration now (m/s$^2$)", fontsize=7, color=INK)
    axes[0].set_ylabel("held acceleration next (m/s$^2$)", fontsize=7, color=INK)
    axes[1].set_xlabel("held acceleration at start (m/s$^2$)", fontsize=7, color=INK)
    axes[1].set_ylabel(f"held acceleration after {N} steps (m/s$^2$)", fontsize=7, color=INK)
    axes[2].set_xlabel("held acceleration at start (m/s$^2$)", fontsize=7, color=INK)
    axes[2].set_ylabel(f"log$_{{10}}$ |derivative|, {N} steps", fontsize=7, color=INK)
    axes[2].axhline(0.0, color=INK_SECONDARY, linewidth=0.5, linestyle=":")
    axes[2].set_ylim(LOG_FLOOR, 50.0)
    for axis, letter in zip(axes, "abc"):
        style(axis)
        axis.set_title(f"({letter})", fontsize=8, color=INK, loc="left")
    figure.legend(*axes[0].get_legend_handles_labels(), fontsize=6.5, frameon=False, loc="outside lower center", ncol=5)
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
