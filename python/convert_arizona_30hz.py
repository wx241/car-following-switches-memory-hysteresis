"""Writes the episode files at 30 frames per second of the Arizona ring experiments, and two control files at 10.

Run it from any folder with
    python -I convert_arizona_30hz.py --raw-zip ZIP --raw-sha256 HEX --episodes-10hz FOLDER --episodes-10hz-sha256 HEX
        --out-root FOLDER [--check-only]

The inputs. ZIP is the archive of the ring experiments, whose SHA-256 checksum must be the HEX after --raw-sha256. The
script reads only its entries ARED/expA.csv to ARED/expH.csv, all eight of which must be present, with pandas'
read_csv and its default parser. FOLDER after --episodes-10hz holds the episodes at 10 frames per second that were
decimated from those files, episode_NNNN.bin, with SHA256SUMS.txt, whose own checksum must be the HEX after
--episodes-10hz-sha256. Every file that SHA256SUMS.txt names must have its checksum, the folder may hold no other
episode file, each episode must have two frames or more, and the identifiers must run from 0 with none missing. The
script takes its selection of drives from those episodes: each header names the experiment, by its number from 1 to 8
in the field for the lane, the follower, the leader and the frame_id of the first frame, and the script finds the same
stretch in the raw file. It adds no episode and drops none.

How a 10 Hz episode was decimated. The raw time stamps of an experiment step by 1/30 s. Every third of its sorted
time stamps, from the first, is a frame at 10 Hz, and that frame's frame_id is round(time stamp / 0.1). The positions
are the column cam_distance and the speeds the column cam_velocity, cast to single precision. The observed gap is the
leader's cam_distance less the follower's less the leader's length, and the observed speed difference the follower's
speed less the leader's, each formed in double precision from the raw columns and then cast.

The check of the phase. For every frame of every 10 Hz episode the script finds the raw time stamp of its frame_id,
forms the six fields other than frame_id as above, and requires them to equal the 10 Hz frame bit for bit. If any
differs, it writes nothing, prints for each field the number of frames that differ and the largest difference in units
of the last place, and exits with status 1. Each stretch it reads must have one raw row of the follower and one of the
leader at every time stamp of the experiment it spans.

The files. Each holds the episodes of every 10 Hz episode, with the same header except the count of frames. The first
three are at 30 frames per second, of version 2 of the episode format, with 3 (n - 1) + 1 frames for a 10 Hz episode of
n frames. Their frames 0, 3, 6 and so on are the 10 Hz frames, and their field frame_id is the index of the frame in
the file.
    RECORDED     the raw samples in between, formed as the 10 Hz frames are. A frame in between whose value is not
                 finite or whose gap is zero or less is counted in the report and written all the same.
    STRAIGHT     in between, the values on the straight line between the two neighbouring 10 Hz samples. A speed is
                 at_k + (at_k1 - at_k) (j / 3) for j of 1 and 2, in separate single-precision operations, which is the
                 replay's own expression for the leader's speed within a frame. A position is the replay's own
                 expression for the leader's position within a frame, in double precision from the single-precision
                 samples, rounded once to single precision; a file holds positions in single precision, so this is the
                 value nearest the replay's.
    SMOOTH       in between, the values on a smooth curve through the 10 Hz samples. The speed is the monotone cubic of
                 Fritsch and Carlson through the 10 Hz speeds, with the slopes of Fritsch and Butland: on each interval
                 of 0.1 s the cubic that takes the two speeds at its ends and the slopes at them, where the slope at a
                 sample is zero if the changes of speed on its two sides have opposite signs or either is zero, and
                 otherwise their harmonic mean, and the slope at an end is the change of the one interval there. The
                 position is the position at the start of the interval, plus the exact integral of the speed curve,
                 plus the fraction of the interval times a correction, the recorded movement over the interval less the
                 integral over the whole interval, so that it reaches the next sample. Each is computed in double
                 precision from the single-precision samples and rounded once. Every speed in between must lie between
                 its two neighbouring samples, both included.
The other two are at 10 frames per second, of version 2, with the 10 Hz episode's frames and frame_id.
    COARSE       the leader kept at frames 0, 3, 6 and so on and at the last frame; at the frames in between, the
                 leader's position and speed on the straight line between the two kept frames by the expressions of
                 STRAIGHT, at the fractions 1/3 and 2/3, or 1/2 for a single frame before the last.
    CONSTANT     the leader at one constant speed, the mean of the 10 Hz leader's speeds over the episode in double
                 precision, from its position at frame 0; the position at frame m is that position plus m times the
                 frame interval times the speed, in double precision, rounded once.
In the four files that are not the raw record, the observed gap and the observed speed difference are formed in
double precision from the frame's single-precision positions and speeds and the header's length of the leader, and
then cast. In both control files the follower's fields are the 10 Hz episode's.

The other checks, made on the files in memory before anything is written. In every file, the frames that the 10 Hz
episode also has are its frames, bit for bit, in the fields the file keeps from it. The follower's starting
acceleration, taken over 0.1 s at both rates, has the same bits in every file. No change of leader is recognized in any
file: the leader's movement over a frame never departs from what its speeds imply by more than 1 m. Every file is read
back after it is written and must equal what was written.

The report. With every check passed, the script writes a report on the leader of the files, by experiment and pooled,
and a table of the same numbers by episode. It records and does not judge. It gives how far the recorded leader departs
from STRAIGHT and from SMOOTH at the frames in between; the leader's jerk, the second difference of its speed over the
square of the frame interval, in every file, whose sizes depend on the rate and on how the frames in between are made
and so are not compared across rates; the share of frames at which its acceleration, as the replay estimates it, is at
or above 1 m/s^2, the constant with which the model of Wiedemann 99 in SUMO's formulation compares it; the follower's
starting acceleration over one frame of 1/30 s and over 0.1 s, and the number of episodes on which they have opposite
signs; the number of frames with a leader's speed at or below zero, and of frames with an observed gap at or below zero,
in every file; the correction of SMOOTH and the matching difference of STRAIGHT, the recorded movement less the movement
that the straight-line speeds imply; the largest position; and the number of episodes of each experiment. A median over
episodes is the median of the episodes' medians.

The outputs. Under the folder after --out-root the script writes the five folders FOLDERS, each with its episodes and a
SHA256SUMS.txt written last, the report REPORT_FILE_NAME and the table of episodes LEADER_TABLE_FILE_NAME, and it
appends what it did to PROVENANCE.md there, with the versions of Python, numpy and pandas and the checksums of the
report and the table. It refuses to start if any of the folders or the two files exists. With --check-only it makes
every check and prints the report, and writes nothing.

The exit status is 0 when everything was written, or with --check-only when every check agrees; 1 when a check
disagrees, and then nothing is written; 2 when an argument is wrong, an input's checksum differs, or an output exists;
and 3 when the writing failed part of the way, and then the folders already written are named, PROVENANCE.md is not
changed, and they must be removed before the script is run again.
"""
import argparse
import datetime
import hashlib
import io
import math
import pathlib
import re
import struct
import sys
import zipfile

import numpy as np
import pandas as pd

F = np.float32
EXPERIMENTS = "ABCDEFGH"
RAW_ENTRY = "ARED/exp{}.csv"
RAW_RATE = 30
EPISODE_RATE = 10
STEP = RAW_RATE // EPISODE_RATE
FRAME_TIME = 0.1
SUMS_FILE = "SHA256SUMS.txt"
PROVENANCE_FILE = "PROVENANCE.md"
REPORT_FILE_NAME = "arizona-30hz-converter-report.txt"
LEADER_TABLE_FILE_NAME = "arizona-30hz-leader-by-episode.csv"
FOLDERS = {
    "recorded": "arizona-30hz-recorded",
    "straight": "arizona-30hz-straight-lines",
    "smooth": "arizona-30hz-smooth-curve",
    "coarse": "arizona-10hz-coarse-leader",
    "constant": "arizona-10hz-constant-leader",
}
RATES = {"recorded": RAW_RATE, "straight": RAW_RATE, "smooth": RAW_RATE, "coarse": EPISODE_RATE,
         "constant": EPISODE_RATE}
FIELDS = ("x_leader", "v_leader", "x_follower", "v_follower", "s_obs", "dv_obs")
FRAME_DTYPE = np.dtype([("frame_id", "<i4")] + [(name, "<f4") for name in FIELDS])
HEADER = struct.Struct("<6i2f")
EXTENSION = struct.Struct("<3i")
VERSION_2_MARKER = -2
# The largest departure, in metres over one frame, of the leader's movement from its speeds that is not a change of
# leader, as the library recognizes one.
LEADER_CHANGE_JUMP = 1.0
ACCELERATION_THRESHOLD = 1.0


class Refusal(Exception):
    """An argument is wrong, an input's checksum differs, or an output exists."""


class Disagreement(Exception):
    """A check of the conversion disagrees."""


# ---------------------------------------------------------------------------------------------------------------------
# The episode format
# ---------------------------------------------------------------------------------------------------------------------

def read_episode(data):
    """The header, the format version, the frame rate and the frames of the bytes of an episode file."""
    if len(data) < HEADER.size:
        raise Refusal("an episode file is shorter than its header")
    header = list(HEADER.unpack_from(data, 0))
    offset, version, rate, n = HEADER.size, 1, EPISODE_RATE, header[5]
    if n == VERSION_2_MARKER:
        version, n, rate = EXTENSION.unpack_from(data, offset)
        offset += EXTENSION.size
        if version != 2:
            raise Refusal(f"an episode file has the version {version}")
    if n < 1 or len(data) - offset != n * FRAME_DTYPE.itemsize:
        raise Refusal(f"an episode file gives {n} frames and holds {len(data) - offset} bytes after its header")
    header[5] = n
    return tuple(header), version, rate, np.frombuffer(data, dtype=FRAME_DTYPE, count=n, offset=offset).copy()


def episode_bytes(header, rate, frames):
    """The bytes of an episode file of version 2 at the rate: the header with the marker, the extension, the frames."""
    marked = list(header)
    marked[5] = VERSION_2_MARKER
    return HEADER.pack(*marked) + EXTENSION.pack(2, len(frames), rate) + frames.astype(FRAME_DTYPE).tobytes()


def episode_name(episode_id):
    return f"episode_{episode_id:04d}.bin"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_sums(folder):
    """The checksums of the folder's SHA256SUMS.txt, from each file name to its checksum."""
    path = folder / SUMS_FILE
    if not path.is_file():
        raise Refusal(f"{path} does not exist")
    sums = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        found = re.fullmatch(r"([0-9a-f]{64}) [ *]?([^/\\]+)", line)
        if not found or found.group(2) in sums or found.group(2) == SUMS_FILE:
            raise Refusal(f"{path}, line {number}, is not a checksum and a new file name")
        sums[found.group(2)] = found.group(1)
    return sums


EPISODE_FILE = re.compile(r"episode_[0-9]+\.bin")


def read_10hz_episodes(folder, expected_sums_sha256):
    """The 10 Hz episodes of the folder, by identifier, after checking the checksum of its SHA256SUMS.txt, every file
    that it names, that the folder holds no other episode file, and that the identifiers run from 0 with none missing.
    Returns {identifier: (header, frames)}."""
    if not (folder / SUMS_FILE).is_file() or sha256_file(folder / SUMS_FILE) != expected_sums_sha256.lower():
        raise Refusal(f"{folder / SUMS_FILE} does not have the SHA-256 checksum {expected_sums_sha256}")
    sums = read_sums(folder)
    present = {p.name for p in folder.iterdir() if EPISODE_FILE.fullmatch(p.name)}
    unlisted = sorted(present - set(sums))
    if unlisted:
        raise Refusal(f"{folder} holds {len(unlisted)} episode files that {SUMS_FILE} does not name, first "
                      f"{unlisted[0]}")
    for name, digest in sums.items():
        if sha256_file(folder / name) != digest:
            raise Refusal(f"{folder / name} does not have the checksum that {SUMS_FILE} gives")
    ids = sorted(int(n[len("episode_"):-len(".bin")]) for n in sums if EPISODE_FILE.fullmatch(n))
    if not ids or ids != list(range(len(ids))) or any(n != episode_name(int(n[8:-4])) for n in present):
        raise Refusal(f"the episode files of {folder} are not episode_0000.bin onward with none missing")
    episodes = {}
    for episode_id in ids:
        header, _, rate, frames = read_episode((folder / episode_name(episode_id)).read_bytes())
        if rate != EPISODE_RATE or header[0] != episode_id or len(frames) < 2:
            raise Refusal(f"{episode_name(episode_id)} is at {rate} frames per second, carries the identifier "
                          f"{header[0]} or has fewer than two frames")
        episodes[episode_id] = (header, frames)
    return episodes


# ---------------------------------------------------------------------------------------------------------------------
# The raw files
# ---------------------------------------------------------------------------------------------------------------------

def read_raw(zip_path, expected_sha256):
    """The eight experiments of the archive as data frames, by experiment number from 1, after checking the archive's
    checksum."""
    if sha256_file(zip_path) != expected_sha256.lower():
        raise Refusal(f"{zip_path} does not have the SHA-256 checksum {expected_sha256}")
    experiments = {}
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        for number, letter in enumerate(EXPERIMENTS, start=1):
            entry = RAW_ENTRY.format(letter)
            if entry not in names:
                raise Refusal(f"{zip_path} lacks the entry {entry}")
            experiments[number] = pd.read_csv(io.BytesIO(archive.read(entry)))
    return experiments


class Experiment:
    """One raw experiment: its sorted time stamps, the index of each 10 Hz frame_id among them, and each vehicle's rows
    in the order of time."""

    def __init__(self, frame):
        stamps = np.sort(frame["timestamp"].unique())
        self.stamps = stamps
        decimated = stamps[::STEP]
        ids = np.rint(decimated / FRAME_TIME).astype(np.int64)
        if len(np.unique(ids)) != len(ids):
            raise Disagreement("two decimated time stamps of an experiment round to one frame_id")
        self.index_of_frame = {int(i): STEP * position for position, i in enumerate(ids)}
        self.vehicles = {int(v): rows.sort_values("timestamp", kind="stable")
                         for v, rows in frame.groupby("veh_id", sort=False)}

    def stretch(self, vehicle, first, count):
        """The rows of a vehicle at the time stamps of indices first to first + count - 1, one at each, or a
        disagreement."""
        rows = self.vehicles.get(vehicle)
        if rows is None:
            raise Disagreement(f"vehicle {vehicle} has no row")
        wanted = self.stamps[first:first + count]
        if len(wanted) != count:
            raise Disagreement(f"the stretch of vehicle {vehicle} runs past the experiment's last time stamp")
        times = rows["timestamp"].to_numpy()
        start = np.searchsorted(times, wanted[0])
        chosen = rows.iloc[start:start + count]
        if len(chosen) != count or not np.array_equal(chosen["timestamp"].to_numpy(), wanted):
            raise Disagreement(f"vehicle {vehicle} has no single row at some time stamp of its stretch")
        return chosen


def raw_frames(follower, leader):
    """The frames formed from aligned raw rows of the follower and the leader, as the 10 Hz episodes were formed."""
    xl, vl = leader["cam_distance"].to_numpy(), leader["cam_velocity"].to_numpy()
    xf, vf = follower["cam_distance"].to_numpy(), follower["cam_velocity"].to_numpy()
    length = leader["length"].to_numpy()
    frames = np.zeros(len(xl), dtype=FRAME_DTYPE)
    frames["x_leader"], frames["v_leader"] = xl.astype(F), vl.astype(F)
    frames["x_follower"], frames["v_follower"] = xf.astype(F), vf.astype(F)
    frames["s_obs"] = (xl - xf - length).astype(F)
    frames["dv_obs"] = (vf - vl).astype(F)
    return frames


def raw_stretch(experiments, header, frames_10hz):
    """The raw frames of an episode at 30 Hz, from its first frame to its last, after checking that its 10 Hz frames
    lie every third raw time stamp apart."""
    experiment = experiments.get(header[3])
    if experiment is None:
        raise Disagreement(f"episode {header[0]} names the experiment {header[3]}, which the archive lacks")
    ids = frames_10hz["frame_id"].astype(np.int64)
    if int(ids[0]) not in experiment.index_of_frame:
        raise Disagreement(f"the frame_id {int(ids[0])} of episode {header[0]} is not a decimated time stamp")
    first = experiment.index_of_frame[int(ids[0])]
    expected = [experiment.index_of_frame.get(int(i)) for i in ids]
    if expected != [first + STEP * j for j in range(len(ids))]:
        raise Disagreement(f"the frames of episode {header[0]} do not lie every third raw time stamp apart")
    count = STEP * (len(ids) - 1) + 1
    follower = experiment.stretch(header[1], first, count)
    leader = experiment.stretch(header[2], first, count)
    return raw_frames(follower, leader)


def ulps_apart(a, b):
    """The distance of two single-precision numbers in units of the last place, by their ordered bits."""
    def ordered(x):
        bits = np.asarray(x, dtype=F).view(np.int32).astype(np.int64)
        return np.where(bits < 0, -(bits & 0x7FFFFFFF), bits)
    return np.abs(ordered(a) - ordered(b))


def phase_mismatches(raw, frames_10hz):
    """For each field, the number of 10 Hz frames that the raw frames every third do not give bit for bit, and the
    largest distance in units of the last place."""
    kept = raw[::STEP]
    out = {}
    for name in FIELDS:
        differ = kept[name].view(np.uint32) != frames_10hz[name].view(np.uint32)
        out[name] = (int(differ.sum()), int(ulps_apart(kept[name], frames_10hz[name]).max()))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The files in between the samples
# ---------------------------------------------------------------------------------------------------------------------

def straight_speed(a, b, fraction_num, fraction_den):
    """The replay's expression for a speed within a frame, in single precision: a + (b - a) (j / n)."""
    frac = F(fraction_num) / F(fraction_den)
    return F(a) + (F(b) - F(a)) * frac


def straight_position(a, b, fraction_num, fraction_den):
    """The replay's expression for a position within a frame, in double precision from single-precision samples, a +
    (b - a) (j / n), rounded once to single precision."""
    a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return (a64 + (b64 - a64) * (float(fraction_num) / float(fraction_den))).astype(F)


def observed_differences(frames, leader_length):
    """The observed gap and speed difference of frames formed in double precision from their single-precision values
    and the leader's length, then cast."""
    xl, xf = frames["x_leader"].astype(np.float64), frames["x_follower"].astype(np.float64)
    vl, vf = frames["v_leader"].astype(np.float64), frames["v_follower"].astype(np.float64)
    frames["s_obs"] = (xl - xf - float(F(leader_length))).astype(F)
    frames["dv_obs"] = (vf - vl).astype(F)
    return frames


def straight_frames(frames_10hz, leader_length):
    """The file on straight lines: the 10 Hz frames every third, and between them the straight lines."""
    n = len(frames_10hz)
    out = np.zeros(STEP * (n - 1) + 1, dtype=FRAME_DTYPE)
    out[::STEP] = frames_10hz
    for j in range(1, STEP):
        place = slice(j, len(out), STEP)
        for name in ("v_leader", "v_follower"):
            out[name][place] = straight_speed(frames_10hz[name][:-1], frames_10hz[name][1:], j, STEP)
        for name in ("x_leader", "x_follower"):
            out[name][place] = straight_position(frames_10hz[name][:-1], frames_10hz[name][1:], j, STEP)
    out["frame_id"] = np.arange(len(out), dtype=np.int32)
    between = np.ones(len(out), dtype=bool)
    between[::STEP] = False
    derived = observed_differences(out.copy(), leader_length)
    out["s_obs"][between], out["dv_obs"][between] = derived["s_obs"][between], derived["dv_obs"][between]
    return out


def monotone_slopes(v, h):
    """The slopes of Fritsch and Butland at the samples v, spaced h apart: zero where the changes on the two sides have
    opposite signs or either is zero, their harmonic mean otherwise, and the one change at each end."""
    d = np.diff(v) / h
    slopes = np.empty(len(v))
    slopes[0], slopes[-1] = d[0], d[-1]
    left, right = d[:-1], d[1:]
    same = (left * right) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        harmonic = np.where(same, 2.0 * left * right / (left + right), 0.0)
    slopes[1:-1] = harmonic
    return slopes


def cubic_speed(v0, v1, m0, m1, h, s):
    """The cubic of an interval at the fraction s, written so that a flat interval with zero slopes gives v0 exactly."""
    return v0 + (v1 - v0) * (3.0 * s * s - 2.0 * s ** 3) + h * (m0 * (s ** 3 - 2.0 * s * s + s) + m1 * (s ** 3 - s * s))


def cubic_integral(v0, v1, m0, m1, h, s):
    """The integral of cubic_speed over the interval from 0 to the fraction s, in metres."""
    return h * (v0 * s + (v1 - v0) * (s ** 3 - 0.5 * s ** 4)
                + h * (m0 * (0.25 * s ** 4 - 2.0 * s ** 3 / 3.0 + 0.5 * s * s) + m1 * (0.25 * s ** 4 - s ** 3 / 3.0)))


def smooth_vehicle(x, v):
    """The positions and speeds of a vehicle at the frames in between, as arrays (positions, speeds) of shape
    (STEP - 1, intervals), and the correction of each interval in metres."""
    x64, v64 = x.astype(np.float64), v.astype(np.float64)
    m = monotone_slopes(v64, FRAME_TIME)
    v0, v1, m0, m1 = v64[:-1], v64[1:], m[:-1], m[1:]
    correction = (x64[1:] - x64[:-1]) - cubic_integral(v0, v1, m0, m1, FRAME_TIME, 1.0)
    speeds, positions = [], []
    for j in range(1, STEP):
        s = j / STEP
        speeds.append(cubic_speed(v0, v1, m0, m1, FRAME_TIME, s).astype(F))
        positions.append((x64[:-1] + cubic_integral(v0, v1, m0, m1, FRAME_TIME, s) + s * correction).astype(F))
    return np.array(positions), np.array(speeds), correction


def smooth_frames(frames_10hz, leader_length):
    """The file on a smooth curve, and the leader's corrections of its intervals."""
    n = len(frames_10hz)
    out = np.zeros(STEP * (n - 1) + 1, dtype=FRAME_DTYPE)
    out[::STEP] = frames_10hz
    corrections = None
    for x_name, v_name in (("x_leader", "v_leader"), ("x_follower", "v_follower")):
        positions, speeds, correction = smooth_vehicle(frames_10hz[x_name], frames_10hz[v_name])
        lo = np.minimum(frames_10hz[v_name][:-1], frames_10hz[v_name][1:])
        hi = np.maximum(frames_10hz[v_name][:-1], frames_10hz[v_name][1:])
        if np.any((speeds < lo) | (speeds > hi)):
            raise Disagreement("a speed of the smooth curve lies outside its two neighbouring samples")
        for j in range(1, STEP):
            out[x_name][j::STEP], out[v_name][j::STEP] = positions[j - 1], speeds[j - 1]
        if x_name == "x_leader":
            corrections = correction
    out["frame_id"] = np.arange(len(out), dtype=np.int32)
    between = np.ones(len(out), dtype=bool)
    between[::STEP] = False
    derived = observed_differences(out.copy(), leader_length)
    out["s_obs"][between], out["dv_obs"][between] = derived["s_obs"][between], derived["dv_obs"][between]
    return out, corrections


def coarse_frames(frames_10hz, leader_length):
    """The control file with a coarser leader: kept at frames 0, 3, 6 and so on and at the last frame, and on the
    straight line between two kept frames at the frames in between."""
    out = frames_10hz.copy()
    n = len(out)
    kept = sorted(set(range(0, n, STEP)) | {n - 1})
    for a, b in zip(kept, kept[1:]):
        for j in range(1, b - a):
            out["v_leader"][a + j] = straight_speed(out["v_leader"][a], out["v_leader"][b], j, b - a)
            out["x_leader"][a + j] = straight_position(out["x_leader"][a], out["x_leader"][b], j, b - a)
    return observed_differences(out, leader_length)


def constant_frames(frames_10hz, leader_length):
    """The control file with a constant leader: the mean of the leader's speeds over the episode, from its position at
    frame 0."""
    out = frames_10hz.copy()
    speed = math.fsum(float(v) for v in frames_10hz["v_leader"]) / len(frames_10hz)
    x0 = float(frames_10hz["x_leader"][0])
    out["x_leader"] = (x0 + np.arange(len(out), dtype=np.float64) * FRAME_TIME * speed).astype(F)
    out["v_leader"] = F(speed)
    return observed_differences(out, leader_length)


# ---------------------------------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------------------------------

def frame_interval(rate):
    return F(1.0) / F(rate)


def starting_acceleration(frames, rate):
    """The follower's starting acceleration over 0.1 s, as the library takes it at a rate that is a multiple of 10."""
    j = rate // EPISODE_RATE
    return (frames["v_follower"][j] - frames["v_follower"][0]) / frame_interval(EPISODE_RATE)


def leader_changes(frames, rate):
    """The frames k at which the library would recognize a change of leader between frames k - 1 and k."""
    moved = frames["x_leader"][1:] - frames["x_leader"][:-1]
    expected = F(0.5) * (frames["v_leader"][1:] + frames["v_leader"][:-1]) * frame_interval(rate)
    departure = moved - expected
    return np.flatnonzero((departure > F(LEADER_CHANGE_JUMP)) | (departure < -F(LEADER_CHANGE_JUMP))) + 1


def leader_accelerations(frames, rate):
    """The leader's acceleration at every frame as the library estimates it with no change of leader: the change of
    its speed over the frame before, and at frame 0 over the frame after."""
    v = frames["v_leader"]
    dt = frame_interval(rate)
    a = np.empty(len(v), dtype=F)
    a[1:] = (v[1:] - v[:-1]) / dt
    a[0] = a[1] if len(v) > 1 else F(0)
    return a


def same_bits(a, b):
    return np.array_equal(np.asarray(a, dtype=F).view(np.uint32), np.asarray(b, dtype=F).view(np.uint32))


def check_episode(episode_id, files, frames_10hz):
    """The checks of the files of one episode against its 10 Hz frames, as a list of what disagrees."""
    problems = []
    for name in ("recorded", "straight", "smooth"):
        kept = files[name][::STEP]
        for field in FIELDS:
            if not same_bits(kept[field], frames_10hz[field]):
                problems.append(f"episode {episode_id}: {name}, every third frame, {field} differs from the 10 Hz")
    for name in ("coarse", "constant"):
        for field in ("x_follower", "v_follower"):
            if not same_bits(files[name][field], frames_10hz[field]):
                problems.append(f"episode {episode_id}: {name}, {field} differs from the 10 Hz")
    kept = sorted(set(range(0, len(frames_10hz), STEP)) | {len(frames_10hz) - 1})
    for field in ("x_leader", "v_leader"):
        if not same_bits(files["coarse"][field][kept], frames_10hz[field][kept]):
            problems.append(f"episode {episode_id}: coarse, {field} differs from the 10 Hz at a kept frame")
    start = starting_acceleration(frames_10hz, EPISODE_RATE)
    for name, frames in files.items():
        if not same_bits([starting_acceleration(frames, RATES[name])], [start]):
            problems.append(f"episode {episode_id}: {name}, the starting acceleration differs from the 10 Hz")
        changes = leader_changes(frames, RATES[name])
        if len(changes):
            problems.append(f"episode {episode_id}: {name}, a change of leader is recognized at frame {changes[0]}")
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------

def jerk(frames, rate):
    """The leader's jerk, the second difference of its speed over the square of the frame interval, in double
    precision."""
    v = frames["v_leader"].astype(np.float64)
    return np.diff(v, 2) * float(rate) ** 2


def describe(values):
    """The quartiles, the 99th percentile and the largest of the sizes of the values, as text."""
    sizes = np.abs(np.asarray(values, dtype=np.float64))
    if not sizes.size:
        return "none"
    q1, q2, q3, q99 = np.percentile(sizes, [25, 50, 75, 99])
    return f"quartiles {q1:.6g}, {q2:.6g}, {q3:.6g}; 99th percentile {q99:.6g}; largest {sizes.max():.6g}"


def episode_row(episode_id, header, files, frames_10hz, corrections):
    """The numbers of one episode for the table of episodes and the report."""
    between = np.ones(len(files["recorded"]), dtype=bool)
    between[::STEP] = False
    row = {"episode": episode_id, "experiment": header[3]}
    for other in ("straight", "smooth"):
        for field, word in (("x_leader", "position"), ("v_leader", "speed")):
            gap = np.abs(files["recorded"][field][between].astype(np.float64)
                         - files[other][field][between].astype(np.float64))
            row[f"{word}_from_{other}_median"] = float(np.median(gap)) if gap.size else 0.0
            row[f"{word}_from_{other}_largest"] = float(gap.max()) if gap.size else 0.0
    x, v = frames_10hz["x_leader"].astype(np.float64), frames_10hz["v_leader"].astype(np.float64)
    straight_difference = np.abs((x[1:] - x[:-1]) - FRAME_TIME * 0.5 * (v[:-1] + v[1:]))
    row["smooth_correction_median"] = float(np.median(np.abs(corrections)))
    row["smooth_correction_largest"] = float(np.abs(corrections).max())
    row["straight_difference_median"] = float(np.median(straight_difference))
    row["straight_difference_largest"] = float(straight_difference.max())
    row["largest_position"] = float(np.abs(x).max())
    recorded = files["recorded"]
    over_frame = (recorded["v_follower"][1] - recorded["v_follower"][0]) / frame_interval(RAW_RATE)
    over_tenth = starting_acceleration(recorded, RAW_RATE)
    row["start_over_one_frame"], row["start_over_0.1_s"] = float(over_frame), float(over_tenth)
    row["start_signs_opposite"] = int(float(over_frame) * float(over_tenth) < 0)
    finite = np.all([np.isfinite(recorded[field][between]) for field in FIELDS], axis=0)
    no_gap = recorded["s_obs"][between] <= 0
    row["between_not_finite_or_no_gap"] = int(np.sum(~finite | no_gap))
    for name, frames in list(files.items()) + [("10hz", frames_10hz)]:
        rate = RATES.get(name, EPISODE_RATE)
        row[f"{name}_largest_jerk"] = float(np.abs(jerk(frames, rate)).max()) if len(frames) > 2 else 0.0
        row[f"{name}_share_acceleration_at_or_above_1"] = float(np.mean(leader_accelerations(frames, rate)
                                                                        >= ACCELERATION_THRESHOLD))
        row[f"{name}_frames_leader_speed_at_or_below_0"] = int((frames["v_leader"] <= 0).sum())
        row[f"{name}_frames_gap_at_or_below_0"] = int((frames["s_obs"] <= 0).sum())
    return row


def report_lines(rows, files_by_name):
    """The report on the leader, by experiment and pooled."""
    lines = ["Report on the leader of the files at 30 Hz and the two control files, written by "
             "convert_arizona_30hz.py. It records and does not judge. A median over episodes is the median of the "
             "episodes' medians. The sizes of the jerk depend on the rate and on how the frames in between are made, "
             "and are not compared across rates.", ""]
    letters = {number: letter for number, letter in enumerate(EXPERIMENTS, start=1)}
    numbers = sorted({r["experiment"] for r in rows})
    groups = [("pooled", rows)] + [(f"experiment {letters.get(e, e)}", [r for r in rows if r["experiment"] == e])
                                   for e in numbers]
    lines.append("Episodes by experiment: " + ", ".join(f"{letters.get(e, e)} {sum(r['experiment'] == e for r in rows)}"
                                                         for e in numbers) + ".")
    for title, group in groups:
        if not group:
            continue
        lines += ["", f"== {title}, {len(group)} episodes"]
        for key, unit in (("position_from_straight", "m"), ("speed_from_straight", "m/s"),
                          ("position_from_smooth", "m"), ("speed_from_smooth", "m/s")):
            medians = [r[f"{key}_median"] for r in group]
            largest = max(r[f"{key}_largest"] for r in group)
            lines.append(f"recorded leader's {key.replace('_', ' ')} at the frames in between, {unit}: median over "
                         f"episodes of the median {float(np.median(medians)):.6g}, largest {largest:.6g}")
        for key in ("smooth_correction", "straight_difference"):
            lines.append(f"{key.replace('_', ' ')} of the leader, metres: median over episodes of the median "
                         f"{float(np.median([r[key + '_median'] for r in group])):.6g}, largest "
                         f"{max(r[key + '_largest'] for r in group):.6g}")
        lines.append(f"largest position {max(r['largest_position'] for r in group):.6g} m")
        lines.append(f"episodes whose follower's starting acceleration over one frame of 1/30 s and over 0.1 s have "
                     f"opposite signs: {sum(r['start_signs_opposite'] for r in group)}")
        lines.append(f"frames in between of the recorded file with a value that is not finite or a gap of zero or "
                     f"less: {sum(r['between_not_finite_or_no_gap'] for r in group)}")
        ids = {r["episode"] for r in group}
        for name, frames_by_id in files_by_name.items():
            chosen = [frames_by_id[i] for i in sorted(ids)]
            rate = RATES.get(name, EPISODE_RATE)
            accel = np.concatenate([leader_accelerations(f, rate) for f in chosen])
            lines.append(f"{name} at {rate} frames per second: leader's jerk, m/s^3, "
                         f"{describe(np.concatenate([jerk(f, rate) for f in chosen]))}; share of frames with "
                         f"acceleration at or above the model's {ACCELERATION_THRESHOLD} m/s^2 "
                         f"{float(np.mean(accel >= ACCELERATION_THRESHOLD)):.6g}; frames with a leader's speed at or "
                         f"below zero {int(sum((f['v_leader'] <= 0).sum() for f in chosen))}; frames with an observed "
                         f"gap at or below zero {int(sum((f['s_obs'] <= 0).sum() for f in chosen))}")
    return lines


def table_text(rows):
    columns = list(rows[0])
    text = ",".join(columns) + "\n"
    for row in rows:
        text += ",".join(repr(row[c]) if isinstance(row[c], float) else str(row[c]) for c in columns) + "\n"
    return text


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------

def convert(experiments, episodes):
    """Every file of every episode in memory, the rows of the report, and every disagreement."""
    phase = {name: [0, 0] for name in FIELDS}
    raws, problems = {}, []
    for episode_id, (header, frames_10hz) in episodes.items():
        raw = raw_stretch(experiments, header, frames_10hz)
        for name, (count, ulps) in phase_mismatches(raw, frames_10hz).items():
            phase[name][0] += count
            phase[name][1] = max(phase[name][1], ulps)
        raws[episode_id] = raw
    if any(count for count, _ in phase.values()):
        detail = "; ".join(f"{name} {count} frames, largest {ulps} units of the last place"
                           for name, (count, ulps) in phase.items())
        raise Disagreement(f"the raw samples do not give the 10 Hz frames bit for bit: {detail}")
    files = {name: {} for name in FOLDERS}
    rows = []
    for episode_id, (header, frames_10hz) in episodes.items():
        # The phase check has shown that every third raw frame is the 10 Hz frame in its six fields.
        raw = raws[episode_id]
        raw["frame_id"] = np.arange(len(raw), dtype=np.int32)
        smooth, corrections = smooth_frames(frames_10hz, header[6])
        per_episode = {"recorded": raw, "straight": straight_frames(frames_10hz, header[6]), "smooth": smooth,
                       "coarse": coarse_frames(frames_10hz, header[6]),
                       "constant": constant_frames(frames_10hz, header[6])}
        problems += check_episode(episode_id, per_episode, frames_10hz)
        for name, frames in per_episode.items():
            files[name][episode_id] = frames
        rows.append(episode_row(episode_id, header, per_episode, frames_10hz, corrections))
    return files, rows, problems


class PartialOutput(Exception):
    """The writing failed part of the way."""


def write_folder(folder, name, files, episodes):
    """Writes one folder's episodes, reading each back, and then its SHA256SUMS.txt; returns the checksum of that."""
    folder.mkdir(parents=True)
    lines = []
    for episode_id, frames in files[name].items():
        data = episode_bytes(episodes[episode_id][0], RATES[name], frames)
        path = folder / episode_name(episode_id)
        with open(path, "xb") as f:
            f.write(data)
        back = path.read_bytes()
        if back != data or read_episode(back)[2] != RATES[name]:
            raise Disagreement(f"{path} does not read back as written")
        lines.append(f"{sha256_bytes(back)}  {path.name}")
    with open(folder / SUMS_FILE, "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return sha256_file(folder / SUMS_FILE)


def provenance_entry(inputs, sums_of, out_root):
    """The entry of PROVENANCE.md: the script, the versions it ran with, its inputs and the checksums of its outputs."""
    entry = ["", f"## The files at 30 Hz and the two control files, {datetime.date.today().isoformat()}", "",
             "Written by `convert_arizona_30hz.py`, whose SHA-256 checksum was "
             f"`{sha256_file(pathlib.Path(__file__).resolve())}`, with Python {sys.version.split()[0]}, numpy "
             f"{np.__version__} and pandas {pd.__version__}, from these inputs.", ""]
    entry += [f"- {label}: `{value}`" for label, value in inputs]
    entry += ["", "The checksum of the SHA256SUMS.txt of each folder, and of the report and the table:", ""]
    entry += [f"- `{folder}`: `{digest}`" for folder, digest in sums_of.items()]
    entry += [f"- `{name}`: `{sha256_file(out_root / name)}`" for name in (REPORT_FILE_NAME, LEADER_TABLE_FILE_NAME)]
    return entry


def write_outputs(out_root, files, episodes, report, table, inputs):
    """Writes every folder, then the report and the table, and last the entry of PROVENANCE.md. A failure on the way
    raises PartialOutput, naming what is on disk, and leaves PROVENANCE.md unchanged."""
    written = []
    try:
        sums_of = {}
        for name, folder_name in FOLDERS.items():
            written.append(folder_name)
            sums_of[folder_name] = write_folder(out_root / folder_name, name, files, episodes)
        for name, text in ((REPORT_FILE_NAME, "\n".join(report) + "\n"), (LEADER_TABLE_FILE_NAME, table)):
            written.append(name)
            with open(out_root / name, "x", encoding="utf-8", newline="\n") as f:
                f.write(text)
        entry = provenance_entry(inputs, sums_of, out_root)
    except (OSError, Disagreement) as error:
        raise PartialOutput(f"{error}; these were written in whole or in part under {out_root} and must be removed "
                            f"before the script is run again: {', '.join(written)}") from None
    with open(out_root / PROVENANCE_FILE, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(entry) + "\n")


def run(raw_zip, raw_sha256, episodes_10hz, episodes_10hz_sha256, out_root, check_only=False):
    raw_zip, episodes_10hz, out_root = pathlib.Path(raw_zip), pathlib.Path(episodes_10hz), pathlib.Path(out_root)
    for digest in (raw_sha256, episodes_10hz_sha256):
        if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise Refusal("an expected checksum is not 64 hexadecimal digits")
    if not check_only:
        existing = [str(out_root / n) for n in list(FOLDERS.values()) + [REPORT_FILE_NAME, LEADER_TABLE_FILE_NAME]
                    if (out_root / n).exists()]
        if existing:
            raise Refusal("refusing to write over " + ", ".join(existing))
    episodes = read_10hz_episodes(episodes_10hz, episodes_10hz_sha256)
    experiments = {number: Experiment(frame) for number, frame in read_raw(raw_zip, raw_sha256).items()}
    files, rows, problems = convert(experiments, episodes)
    if problems:
        raise Disagreement(f"{len(problems)} checks disagree, first: " + "; ".join(problems[:10]))
    frames_by_name = {name: files[name] for name in FOLDERS}
    frames_by_name["10hz"] = {i: episodes[i][1] for i in episodes}
    report = report_lines(rows, frames_by_name)
    if check_only:
        print("\n".join(report))
        print(f"every check of {len(episodes)} episodes agrees; nothing was written")
        return 0
    inputs = [("the archive", f"{raw_zip.name}, SHA-256 {raw_sha256.lower()}"),
              ("the 10 Hz episodes", f"{episodes_10hz.name}, SHA-256 of its {SUMS_FILE} "
                                     f"{episodes_10hz_sha256.lower()}")]
    write_outputs(out_root, files, episodes, report, table_text(rows), inputs)
    print(f"wrote {len(episodes)} episodes into each of {', '.join(FOLDERS.values())} under {out_root}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Writes the Arizona episode files at 30 Hz and two control files.")
    parser.add_argument("--raw-zip", required=True, help="the archive of the ring experiments")
    parser.add_argument("--raw-sha256", required=True, help="the SHA-256 checksum the archive must have")
    parser.add_argument("--episodes-10hz", required=True, help="the folder of the 10 Hz episodes and SHA256SUMS.txt")
    parser.add_argument("--episodes-10hz-sha256", required=True,
                        help="the SHA-256 checksum that the 10 Hz folder's SHA256SUMS.txt must have")
    parser.add_argument("--out-root", required=True, help="the folder to write the five folders and the report into")
    parser.add_argument("--check-only", action="store_true", help="make every check, print the report, write nothing")
    args = parser.parse_args(argv)
    try:
        return run(args.raw_zip, args.raw_sha256, args.episodes_10hz, args.episodes_10hz_sha256, args.out_root,
                   args.check_only)
    except PartialOutput as error:
        print(f"convert_arizona_30hz.py: the writing failed part of the way: {error}", file=sys.stderr)
        return 3
    except Refusal as error:
        print(f"convert_arizona_30hz.py: refused: {error}", file=sys.stderr)
        return 2
    except Disagreement as error:
        print(f"convert_arizona_30hz.py: a check disagrees, and nothing was written: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
