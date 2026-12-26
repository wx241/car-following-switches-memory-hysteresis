"""Cuts the reconstructed Interstate 80 data, or the Arizona ring experiments, into the episodes of the study.

Run it from any folder with one of
    python -I make_episodes.py interstate-80 --source FILE --out-dir FOLDER [--expected SUMS]
    python -I make_episodes.py arizona --source ZIP --out-dir FOLDER [--expected SUMS]

An episode is one stretch of one follower behind one leader, at 10 frames per second, in the format of version 1 that
include/car_following/episode.hpp describes. Every number is read in double precision and rounded once to single
precision. The spacing is the leader's position less the follower's less the leader's length, and the speed difference
the follower's speed less the leader's, each formed in double precision and then rounded. The episodes are numbered
from 0 in the order of the follower and then of time, and for the ring experiments first of the experiment.

interstate-80. FILE is "DATA (NO MOTORCYCLES).txt" of the reconstructed Interstate 80 data of Montanino and Punzo: ten
columns between tabs, without a header, for the vehicle, the frame, the lane, the position, the speed, the acceleration,
the vehicle's length and class, the follower and the leader. An episode is a longest run of frames, with none missing,
in which the follower keeps its lane and its leader, the leader has a row at every frame, and the leader keeps its lane.
An episode is kept if it has MIN_FRAMES frames or more, does not lie on the on-ramp or the emergency lane,
EXCLUDED_LANES, and has a positive spacing at every frame. The header holds the episode's number, the two vehicles, the
lane, the first frame, the count of frames and the two lengths.

arizona. ZIP is the archive ARED.zip of the ring experiments, of which the script reads ARED/expA.csv to ARED/expH.csv
at 30 frames per second. Of each experiment's sorted time stamps it keeps every third, from the first, and numbers the
frames by the time stamp over 0.1 s, rounded. The vehicle whose leader lies one lap behind in the cumulative distance,
which is the one whose median spacing is below WRAPPED_SPACING, is left out. Every other vehicle's frames are cut into
segments of SEGMENT_FRAMES frames from its first, and a remainder is dropped. A segment is kept if all its numbers are
finite and its spacing is positive at every frame. The header's field for the lane holds the experiment, from 1 to 8.

The outputs. FOLDER receives the files episode_NNNN.bin, the list of their numbers episode_ids.txt, which the programs
read with --episode-ids, and SHA256SUMS.txt, written last, with the checksum of every episode. FOLDER must not exist.
With --expected, the checksums are compared, before anything is written, with those of the file SUMS, which has the form
of SHA256SUMS.txt. The files checksums/interstate-80.txt and checksums/arizona.txt hold those of the study.

The exit status is 0 when everything was written, 1 when the checksums differ from the expected ones, and then nothing
is written, 2 when an argument or an input is wrong, and then nothing is written, and 3 when the writing failed part of
the way. FOLDER then holds no SHA256SUMS.txt, and must be removed before the script is run again.
"""
import argparse
import hashlib
import io
import pathlib
import re
import struct
import sys
import zipfile

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import episode_list  # noqa: E402

FIELDS = ("x_leader", "v_leader", "x_follower", "v_follower", "s_obs", "dv_obs")
FRAME_DTYPE = np.dtype([("frame_id", "<i4")] + [(name, "<f4") for name in FIELDS])
HEADER = struct.Struct("<6i2f")
SUMS_FILE = "SHA256SUMS.txt"
IDS_FILE = "episode_ids.txt"

# The Interstate 80 data.
COLUMNS = ("vehicle", "frame", "lane", "position", "speed", "acceleration", "length", "class", "follower", "leader")
NO_LEADER = -1
MIN_FRAMES = 300
EXCLUDED_LANES = (7, 999)

# The ring experiments.
EXPERIMENTS = "ABCDEFGH"
RAW_ENTRY = "ARED/exp{}.csv"
DECIMATION = 3
FRAME_RATE = 10
WRAPPED_SPACING = -100.0
SEGMENT_FRAMES = 468


class InputError(Exception):
    """An argument or an input is wrong."""


def episode_name(number):
    return f"episode_{number:04d}.bin"


def episode_bytes(number, follower, leader, lane, rows):
    """The bytes of an episode file from its aligned rows, which hold the columns frame, FIELDS and the two lengths."""
    frames = np.zeros(len(rows), dtype=FRAME_DTYPE)
    frames["frame_id"] = rows["frame"].to_numpy()
    for name in FIELDS:
        frames[name] = rows[name].to_numpy().astype(np.float32)
    first = rows.iloc[0]
    header = HEADER.pack(number, int(follower), int(leader), int(lane), int(first["frame"]), len(rows),
                         float(first["length_leader"]), float(first["length_follower"]))
    return header + frames.tobytes()


def with_differences(rows):
    """The rows with the spacing and the speed difference, in double precision."""
    return rows.assign(s_obs=rows["x_leader"] - rows["x_follower"] - rows["length_leader"],
                       dv_obs=rows["v_follower"] - rows["v_leader"])


def positive_spacing(rows):
    """Whether the spacing is positive at every frame in the precision of the file."""
    return bool((rows["s_obs"].to_numpy().astype(np.float32) > 0).all())


# ---------------------------------------------------------------------------------------------------------------------
# The reconstructed Interstate 80 data
# ---------------------------------------------------------------------------------------------------------------------

def read_interstate_80(path):
    """Every row that has a leader with a row at the same frame, joined to it, in the order of follower and frame."""
    raw = pd.read_csv(path, sep="\t", header=None, names=COLUMNS, skipinitialspace=True, float_precision="round_trip")
    if raw.isna().to_numpy().any() or raw.duplicated(["vehicle", "frame"]).any():
        raise InputError(f"{path} has an empty field, or two rows of one vehicle at one frame")
    leaders = raw[["vehicle", "frame", "lane", "position", "speed", "length"]].rename(columns={
        "vehicle": "leader", "lane": "lane_leader", "position": "x_leader", "speed": "v_leader",
        "length": "length_leader"})
    followers = raw.loc[raw["leader"] != NO_LEADER, ["vehicle", "frame", "lane", "position", "speed", "length",
                                                    "leader"]].rename(columns={
        "position": "x_follower", "speed": "v_follower", "length": "length_follower"})
    joined = followers.merge(leaders, on=["leader", "frame"], how="inner", validate="many_to_one")
    return with_differences(joined.sort_values(["vehicle", "frame"], kind="stable").reset_index(drop=True))


def interstate_80_episodes(path):
    """Yields (follower, leader, lane, rows) of each episode kept."""
    rows = read_interstate_80(path)
    same = ["vehicle", "leader", "lane", "lane_leader"]
    breaks = (rows[same] != rows[same].shift()).any(axis=1) | (rows["frame"] != rows["frame"].shift() + 1)
    for _, run in rows.groupby(breaks.cumsum(), sort=True):
        first = run.iloc[0]
        if len(run) >= MIN_FRAMES and first["lane"] not in EXCLUDED_LANES and positive_spacing(run):
            yield first["vehicle"], first["leader"], first["lane"], run


# ---------------------------------------------------------------------------------------------------------------------
# The ring experiments
# ---------------------------------------------------------------------------------------------------------------------

def read_ring_experiment(archive, letter):
    """The rows of one experiment at 10 frames per second, each joined to its leader's, by vehicle and time."""
    entry = RAW_ENTRY.format(letter)
    if entry not in archive.namelist():
        raise InputError(f"the archive lacks the entry {entry}")
    raw = pd.read_csv(io.BytesIO(archive.read(entry)))
    raw = raw[raw["timestamp"].isin(np.sort(raw["timestamp"].unique())[::DECIMATION])]
    names = {"cam_distance": "x", "cam_velocity": "v", "length": "length"}
    leaders = raw[["veh_id", "timestamp", *names]].rename(
        columns={"veh_id": "leader_id", **{k: f"{v}_leader" for k, v in names.items()}})
    followers = raw[["veh_id", "timestamp", "leader_id", *names]].rename(
        columns={k: f"{v}_follower" for k, v in names.items()})
    joined = followers.merge(leaders, on=["leader_id", "timestamp"], how="inner", validate="many_to_one")
    joined = with_differences(joined.sort_values(["veh_id", "timestamp"], kind="stable").reset_index(drop=True))
    return joined.assign(frame=(joined["timestamp"] / (1.0 / FRAME_RATE)).round().astype(np.int32))


def arizona_episodes(path):
    """Yields (follower, leader, experiment, rows) of each episode kept."""
    with zipfile.ZipFile(path) as archive:
        for number, letter in enumerate(EXPERIMENTS, start=1):
            for vehicle, rows in read_ring_experiment(archive, letter).groupby("veh_id", sort=True):
                if rows["s_obs"].median() < WRAPPED_SPACING:
                    continue
                for start in range(0, len(rows) - SEGMENT_FRAMES + 1, SEGMENT_FRAMES):
                    segment = rows.iloc[start:start + SEGMENT_FRAMES]
                    if np.isfinite(segment[list(FIELDS)].to_numpy()).all() and positive_spacing(segment):
                        yield vehicle, segment["leader_id"].iloc[0], number, segment


SOURCES = {"interstate-80": interstate_80_episodes, "arizona": arizona_episodes}


# ---------------------------------------------------------------------------------------------------------------------
# The files
# ---------------------------------------------------------------------------------------------------------------------

def sums_text(files):
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items())


def read_sums(path):
    """The checksums of a file of the form of SHA256SUMS.txt, from each file name to its checksum."""
    sums = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        found = re.fullmatch(r"([0-9a-f]{64}) [ *](episode_[0-9]{4,}\.bin)", line)
        if not found or found.group(2) in sums:
            raise InputError(f"{path}, line {number}, is not a checksum and a new name of an episode")
        sums[found.group(2)] = found.group(1)
    return sums


def difference_from(files, expected):
    """What differs between the files and the expected checksums, in words, or None."""
    names = set(files) ^ set(expected)
    if names:
        return f"{len(files)} episodes were cut, {len(expected)} are expected, and {len(names)} names are in one only"
    differ = [n for n, data in files.items() if hashlib.sha256(data).hexdigest() != expected[n]]
    return f"{len(differ)} of {len(files)} episodes differ, first {differ[0]}" if differ else None


def write_folder(folder, files):
    folder.mkdir(parents=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / IDS_FILE).write_bytes(episode_list.episode_ids_text(range(len(files))).encode("ascii"))
    (folder / SUMS_FILE).write_bytes(sums_text(files).encode("ascii"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(SOURCES))
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument("--expected", type=pathlib.Path)
    args = parser.parse_args(argv)
    try:
        if args.out_dir.exists():
            raise InputError(f"{args.out_dir} exists")
        expected = read_sums(args.expected) if args.expected else None
        cut = SOURCES[args.dataset](args.source)
        files = {episode_name(i): episode_bytes(i, *episode) for i, episode in enumerate(cut)}
        if not files:
            raise InputError(f"{args.source} gives no episode")
        differs = difference_from(files, expected) if expected is not None else None
        if differs:
            print(f"The episodes are not the expected ones: {differs}. Nothing was written.")
            return 1
    except (InputError, OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 2
    try:
        write_folder(args.out_dir, files)
    except OSError as error:
        print(f"The writing failed, and {args.out_dir} must be removed: {error}", file=sys.stderr)
        return 3
    checked = ", each with its expected checksum" if expected is not None else ""
    print(f"{len(files)} episodes written to {args.out_dir}{checked}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
