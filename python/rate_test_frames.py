"""Prints the frame numbers of a set of episodes: for each episode the set of differences of its consecutive frame
numbers, and for each car of each run the first frame of each of its episodes.

Run it from any folder with
    python -I rate_test_frames.py EPISODES_FOLDER IDS_FILE

IDS_FILE lists the episode identifiers to read, one per line; the folder is never listed. An episode is the file
episode_NNNN.bin of the folder, a header of six int32 (episode_id, follower_id, leader_id, lane, start_frame, n_frames)
and two float32 (the leader's and the follower's lengths), then, in version 2, three int32 (the version, the number of
frames and the frame rate) when n_frames holds -2, then the frames of an int32 frame_id and six float32. The run is the
header's lane. The script writes nothing. Its exit status is 0 when every episode was read, and 2 for a file that
does not parse or cannot be read.
"""
import argparse
import pathlib
import struct
import sys

import numpy as np

HEADER = struct.Struct("<6i2f")
EXTENSION = struct.Struct("<3i")
VERSION_2_MARK = -2
FRAME = np.dtype([("frame_id", "<i4"), ("x_leader", "<f4"), ("v_leader", "<f4"), ("x_follower", "<f4"),
                  ("v_follower", "<f4"), ("s_obs", "<f4"), ("dv_obs", "<f4")])


class InputError(Exception):
    """A file that does not parse."""


def read_episode(path):
    """The header as a tuple and the frames as an array."""
    data = path.read_bytes()
    if len(data) < HEADER.size:
        raise InputError(f"{path} is shorter than a header")
    header = HEADER.unpack_from(data)
    offset, n_frames = HEADER.size, header[5]
    if n_frames == VERSION_2_MARK:
        if len(data) < HEADER.size + EXTENSION.size:
            raise InputError(f"{path} is shorter than the header of version 2")
        _, n_frames, _ = EXTENSION.unpack_from(data, HEADER.size)
        offset += EXTENSION.size
    if n_frames < 0 or len(data) != offset + n_frames * FRAME.itemsize:
        raise InputError(f"{path} holds a number of frames other than its header says")
    return header, np.frombuffer(data, dtype=FRAME, offset=offset)


def read_ids(path):
    ids = []
    for line in path.read_text().splitlines():
        text = line.strip()
        if text:
            try:
                ids.append(int(text))
            except ValueError as exc:
                raise InputError(f"{path}: {text!r} is not an identifier") from exc
    return ids


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print the frame numbers of episodes.")
    parser.add_argument("episodes_folder", type=pathlib.Path)
    parser.add_argument("ids_file", type=pathlib.Path)
    args = parser.parse_args(argv)
    first_frames = {}
    try:
        for episode_id in read_ids(args.ids_file):
            header, frames = read_episode(args.episodes_folder / f"episode_{episode_id:04d}.bin")
            steps = sorted({int(x) for x in np.diff(frames["frame_id"])})
            print(f"episode {episode_id}: run {header[3]}, follower {header[1]}, leader {header[2]}, "
                  f"{len(frames)} frames, differences of frame numbers {steps}")
            first_frames.setdefault((header[3], header[1]), []).append(int(frames["frame_id"][0]))
    except (InputError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    for (run, car), firsts in sorted(first_frames.items()):
        print(f"run {run} car {car}: first frames {sorted(firsts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
