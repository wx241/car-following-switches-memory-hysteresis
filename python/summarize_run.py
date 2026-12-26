"""Summarizes a run of the switch check and the scans.

It reads the outputs of the run, RUN_FOLDER/check/*.csv, which switch_check writes, and RUN_FOLDER/scan/scans.csv,
which scan_figure writes, and writes the summary to OUTPUT_FILE. Run it from any folder with
    python -I summarize_run.py RUN_FOLDER OUTPUT_FILE

It refuses an output file that exists, as every program of this code refuses to overwrite a result. It then reads
nothing and writes nothing.

Exit codes: 0 when the summary was written, and 2 when the output file exists or the arguments are wrong.
"""
import argparse
import collections
import csv
import pathlib
import statistics
import struct
import sys

# The fields that print a comparison's identifier, such as sumo.gap_le_sdxc, and a set of them joined by "+".
COMPARISON_WIDTH = 32
SET_WIDTH = 128


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def single(text):
    """A value that the programs wrote as the shortest text of a float, read back as that float, so that differences
    taken here equal the programs' own."""
    return struct.unpack("<f", struct.pack("<f", float(text)))[0]


def comparisons(lines, check):
    lines.append("== Comparisons: crossings, step-map jumps and their share, returned-only jumps, switch flag, the "
                 "median and largest jump of the next speed and of the stored acceleration, and the coordinates of the "
                 "jumps")
    for r in read(check / "check_comparisons.csv"):
        lines.append("{:16s} {:{w}s} crossings {:>7s} step-map jumps {:>7s} share {} returned-only {:>5s} switch {} "
                     "next speed median {} largest {} stored acceleration median {} largest {} coordinates {}".format(
                         r["model"], r["comparison"], r["crossings"], r["step_map_jumps"], r["share_step_map_jump"],
                         r["returned_only_jumps"], r["switch"], r["median_jump_next_speed"], r["max_jump_next_speed"],
                         r["median_jump_stored_accel"], r["max_jump_stored_accel"], r["step_map_jump_coordinates"],
                         w=COMPARISON_WIDTH))


def record_counts(lines, check):
    """The counts of events of each model and the controls' counts, from the record, which holds the true counts; the
    table of events holds at most 2,000 rows of each kind, and the record says how many it wrote. The count of
    crossings beyond the limit of 64 in one grid interval is among them, as too_many_crossings."""
    lines.append("== Counts of events by model, from the record, with the rows the table of events holds")
    model = None
    for line in (check / "check_record.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("model ") and " seed " in line:
            model = line.split()[1]
        elif line.strip().startswith(("events ", "control:", "controls:")):
            lines.append("{:16s} {}".format(model if not line.startswith("controls:") else "all", line.strip()))


def sets(lines, check):
    lines.append("== Sets of comparisons that change together, by model, most step-map jumps first")
    # All sets, those that jump first, so that a reader sees the sets in which a comparison never jumps too.
    rows = read(check / "check_sets.csv")
    rows.sort(key=lambda r: (r["model"], -int(r["step_map_jumps"]), -int(r["crossings"])))
    for r in rows:
        lines.append("{:16s} {:{w}s} crossings {:>6s} step-map jumps {:>6s}".format(
            r["model"], r["set"], r["crossings"], r["step_map_jumps"], w=SET_WIDTH))


def params(lines, check):
    lines.append("== Parameters: segments with a change between crossings")
    for r in read(check / "check_params.csv"):
        lines.append("{:16s} {:4s} {:>6s} of {:>6s}".format(
            r["model"], r["parameter"], r["segments_with_change_between_crossings"], r["segments"]))


def unexplained(lines, check):
    rows = [r for r in read(check / "check_events.csv") if r["kind"] == "unexplained"]
    lines.append("== Unexplained events by model: count, coordinates, largest change of next speed")
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        coords = collections.Counter(r["coordinate"] for r in sub).most_common()
        next_change = max(abs(float(r["change_next_speed"] or 0)) for r in sub)
        zero_next = sum(abs(float(r["change_next_speed"] or 0)) == 0 for r in sub)
        segments = {(r["point"], r["coordinate"], r["episode_id"], r["frame"]) for r in sub}
        frames = {(r["episode_id"], r["frame"]) for r in sub}
        lines.append("{:16s} {:5d} rows of the table, which holds at most 2,000; the record gives the count; "
                     "coordinates {} largest next-speed change {:.4g} with no next-speed change {}".format(
                         model, len(sub), coords, next_change, zero_next))
        lines.append("{:16s} those events lie on {} segments through {} frames: {}".format(
            model, len(segments), len(frames), sorted(frames)[:6]))


def surfaces(lines, check):
    """The count of switching surfaces of each model: the sets of comparisons that change together and show at least
    one jump of the step map, in the next speed or the stored acceleration. The paper's count comes from here."""
    rows = read(check / "check_sets.csv")
    models = sorted({r["model"] for r in read(check / "check_comparisons.csv")} | {r["model"] for r in rows})
    lines.append("== Switching surfaces by model: sets of comparisons with at least one step-map jump, of all sets of "
                 "comparisons seen; the set none, a crossing at which no comparison changed, is counted apart")
    for model in models:
        sub = [r for r in rows if r["model"] == model and r["set"] != "none"]
        none = [r for r in rows if r["model"] == model and r["set"] == "none"]
        jumping = sum(1 for r in sub if int(r["step_map_jumps"]) > 0)
        none_jumps = sum(int(r["step_map_jumps"]) for r in none)
        lines.append("{:16s} switching surfaces {:4d} of {:4d} sets; the set none: {} crossings, {} step-map jumps"
                     .format(model, jumping, len(sub), sum(int(r["crossings"]) for r in none), none_jumps))


def scans(lines, scan):
    """The five numbers of every curve of the chosen episode: the distinct scored values, the changes, and the median,
    the largest and the sum of the nonzero changes between scored points. No size of a change is a threshold."""
    curves = collections.defaultdict(list)
    for r in read(scan):
        key = (r["episode_id"], r["model"], r["parameter"], r["memory"], r["n_sub"], r["window"])
        curves[key].append((int(r["index"]), single(r["objective"]), r["finite"] == "1"))
    lines.append("== The curves of the scans: distinct scored values, changes, and the nonzero changes between scored "
                 "points")
    for key in sorted(curves):
        points = sorted(curves[key])
        scored = [y for _, y, ok in points if ok]
        changes = sum(1 for a, b in zip(points, points[1:]) if a[2] != b[2] or (a[2] and a[1] != b[1]))
        sizes = [abs(b[1] - a[1]) for a, b in zip(points, points[1:]) if a[2] and b[2] and a[1] != b[1]]
        episode, model, parameter, memory, n_sub, window = key
        head = "episode {} {} {} memory {} steps per frame {} window {}".format(episode, model, parameter, memory,
                                                                               n_sub, window)
        tail = ("median {:.6g} largest {:.6g} sum {:.6g}".format(statistics.median(sizes), max(sizes), sum(sizes))
                if sizes else "no nonzero change")
        lines.append("{}: {} points, {} distinct values, {} changes, {} nonzero changes between scored points, "
                     "{}".format(head, len(points), len(set(scored)), changes, len(sizes), tail))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarizes a run of the switch check and the scans.")
    parser.add_argument("run_folder", help="the folder holding check/ and scan/scans.csv")
    parser.add_argument("output_file", help="the file to write the summary into")
    args = parser.parse_args(argv)
    run = pathlib.Path(args.run_folder)
    check = run / "check"
    scan = run / "scan" / "scans.csv"
    out = pathlib.Path(args.output_file)
    if out.exists():
        print(f"{out} already exists, and a summary is never overwritten. Nothing was written.", file=sys.stderr)
        return 2
    lines = [f"Summary of the run in {run}, written by summarize_run.py"]
    for part in (comparisons, sets, surfaces, params, record_counts, unexplained):
        part(lines, check)
    scans(lines, scan)
    # The mode "x" also refuses a file that appeared after the check above.
    with open(out, "x", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
