"""Draws the figure of the scans: the score of one episode along one parameter, in three panels.

Run it from any folder with
    python -I plot_scan_figure.py SCANS_FILE OUTPUT_FILE

SCANS_FILE is the scans.csv that scan_figure writes. Each row is one point of one curve: the episode, the model, the
memory (on, off, or na for a model without one), the parameter, the window (full or narrow), the steps per frame, the
index of the point, the value of the parameter, the score, whether the score is finite, and the number of scored
residuals m. The score is the calibration objective, (m/2) log(Q/m) in nats, where Q is the sum of the squared
residuals; smaller is better. OUTPUT_FILE gets the figure, in the format of its extension; .pdf gives a vector file.
The script refuses if OUTPUT_FILE exists.

The script reads only the narrow windows, which cover a tenth of the parameter's range each side of the centre of the
range, at 8,001 points. It stops if a score in a narrow window is not finite, or if a curve it draws is missing, has
another number of points, or has values that do not increase.

Panel (a) is the score of the SUMO formulation of Wiedemann 99 along cc4 with the memory off, at 1 and at 8 steps per
frame. Panel (b) is the same with the memory on. Panel (c) is the score of the intelligent driver model along its time
headway T at 1 step per frame. Each panel has its own vertical axis, because the curves of the three panels differ in
height by tens of nats.

Each curve is a line through all of its points, in order. Nothing is smoothed and no point is left out. Neighbouring
points are 1/8,000 of the panel's width apart, so a difference between two neighbouring scores shows as a vertical
stroke, and a run of equal scores as a flat tread. The curve at 1 step per frame is blue and the heavier. The curve at
8 steps per frame is orange and thin, so the two also differ without colour.
"""
import argparse
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POINTS = 8001
WIDTH_IN = 6.3  # the text width of an A4 page with margins of 2.5 cm
HEIGHT_IN = 1.72
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e4e4e4"
# One hue and one weight per number of steps per frame, the same in every panel.
STYLE = {
    1: {"color": "#257de0", "linewidth": 1.0, "zorder": 3, "label": "1 step per frame"},
    8: {"color": "#f47230", "linewidth": 0.5, "zorder": 4, "label": "8 steps per frame"},
}


def read_curves(path):
    """Returns the narrow-window curves, keyed by (model, memory, parameter, steps per frame), and the episodes."""
    curves = {}
    episodes = set()
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["window"] != "narrow":
                continue
            episodes.add(row["episode_id"])
            key = (row["model"], row["memory"], row["parameter"], int(row["n_sub"]))
            if row["finite"] != "1":
                sys.exit(f"a score is not finite in the curve {key}, at index {row['index']}")
            curves.setdefault(key, []).append((int(row["index"]), float(row["value"]), float(row["objective"])))
    if len(episodes) != 1:
        sys.exit(f"the narrow windows hold {len(episodes)} episodes; the figure is of one")
    return curves, episodes.pop()


def curve(curves, key):
    """Returns the values and the scores of one curve, in the order of the index, after checking the curve."""
    if key not in curves:
        sys.exit(f"the curve {key} is not in the scans file")
    points = sorted(curves[key])
    if [index for index, _, _ in points] != list(range(POINTS)):
        sys.exit(f"the curve {key} does not have the indices 0 to {POINTS - 1}, each once")
    values = [value for _, value, _ in points]
    scores = [score for _, _, score in points]
    if any(b <= a for a, b in zip(values, values[1:])):
        sys.exit(f"the values of the curve {key} do not increase")
    return values, scores


def draw(axes, values, scores, steps):
    """Draws one curve as a line through all of its points."""
    style = STYLE[steps]
    axes.plot(values, scores, color=style["color"], linewidth=style["linewidth"],
              zorder=style["zorder"], solid_joinstyle="round", solid_capstyle="butt")


def dress(axes, x_label, letter):
    """Sets the frame, the grid, the ticks and the labels of one panel."""
    axes.set_xlabel(x_label)
    axes.grid(True, color=GRID, linewidth=0.4, zorder=0)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(INK_SECONDARY)
        axes.spines[side].set_linewidth(0.5)
    axes.tick_params(colors=INK_SECONDARY, labelcolor=INK, width=0.5, length=2.5)
    axes.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
    axes.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
    axes.text(0.0, 1.03, letter, transform=axes.transAxes, ha="left", va="bottom", color=INK, fontsize=10)
    axes.margins(x=0.0)


def main():
    parser = argparse.ArgumentParser(description="Draws the figure of the scans.")
    parser.add_argument("scans_file")
    parser.add_argument("output_file")
    arguments = parser.parse_args()
    if os.path.exists(arguments.output_file):
        sys.exit(f"{arguments.output_file} exists; the script does not overwrite it")

    curves, episode = read_curves(arguments.scans_file)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
        "path.simplify": False,  # every point of every curve goes into the file
    })
    figure, (panel_a, panel_b, panel_c) = plt.subplots(1, 3, figsize=(WIDTH_IN, HEIGHT_IN))

    for panel, memory in ((panel_a, "off"), (panel_b, "on")):
        for steps in (1, 8):
            values, scores = curve(curves, ("W99Sumo", memory, "cc4", steps))
            draw(panel, values, scores, steps)
    dress(panel_a, "cc4 (m/s)", "(a) without memory")
    dress(panel_b, "cc4 (m/s)", "(b) with memory")
    panel_a.set_ylabel("objective (nats)")

    values, scores = curve(curves, ("IDM", "na", "T", 1))
    draw(panel_c, values, scores, 1)
    dress(panel_c, "T (s)", "(c) smooth control")

    # The legend's lines share one weight, so that the color of the thinner curve can be read.
    handles = [matplotlib.lines.Line2D([], [], color=STYLE[steps]["color"], linewidth=1.5,
                                       label=STYLE[steps]["label"]) for steps in (1, 8)]
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), w_pad=0.9)
    # The legend stands over the first two panels, since the third holds one curve only.
    middle = (panel_a.get_position().x0 + panel_b.get_position().x1) / 2
    figure.legend(handles=handles, loc="upper center", ncol=2, frameon=False, handlelength=2.2,
                  bbox_to_anchor=(middle, 1.0), columnspacing=2.0)
    figure.savefig(arguments.output_file, dpi=300, metadata={"Title": f"Scans of the score of episode {episode}"})


if __name__ == "__main__":
    main()
