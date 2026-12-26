"""Writes copies of the episodes in which the leader's position carries resampled noise, for the replays of the third
part of the test of equilibria and hysteresis behind a noisy leader, and for their control.

Run it from any folder with
    python -I rate_test_noisy_leaders.py EPISODES_FOLDER IDS_FILE OUT_FOLDER --source donors
    python -I rate_test_noisy_leaders.py EPISODES_FOLDER IDS_FILE OUT_FOLDER --source replayed --replays FOLDER

IDS_FILE lists the episode identifiers to read, one per line; the folder is never listed. For each episode, the noise
is drawn as the analysis draws the noise of a follower's position (analyze_rate_test.resampled_noise): blocks of
NOISE_BLOCK_SECONDS from residuals of position about a local fit of third order, joined over NOISE_FADE_SECONDS. The
donors are the followers of the same run, with every episode of the episode's follower and of its leader left out.
With --source donors the residuals are those of the donors' recorded positions, which hold their error of measurement
and the real motion that the fit leaves. With --source replayed they are those of the donors' replayed positions behind
their recorded leaders, from the third part's outputs in the folder that --replays names, for the arm CONTROL_ARM at the
block of the controls: a replayed position has no error of measurement, so these residuals hold the replayed model's
motion that the fit leaves and no error, and the copies made from them are the control. The generator is seeded by
the source, the run, the leader and the episode, so every arm is replayed behind the same noisy leader of an episode.

The noise is added to the leader's position, and its difference over the episode's frames, central but at the two end
frames, to the leader's recorded speed, so a copy with no noise has the episode's leader. The spacing and the
difference of speeds are formed from them as the episodes form theirs: the leader's position less the follower's less
the leader's length, and the follower's speed less the leader's. The follower's columns, the frame numbers and the
header are those of the episode.

OUT_FOLDER, which must not exist, receives one file per episode, of the same name and version as the episode, and
noisy_leaders.csv, a row per episode with its run, leader, source, number of donors, the root mean square of the noise
added, and the SHA-256 of the file written. An episode with no donor that can give a block is written unchanged, and
its row says "none" for the noise. The exit status is 0 when every file was written, 2 for an input that cannot be
read, and 3 for an output folder that exists.
"""
import argparse
import hashlib
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import analyze_rate_test as analysis  # noqa: E402
import rate_test_lib as lib  # noqa: E402

# The first element of the key of the generator, one per source, apart from every key of the analysis's noise of a
# follower, which has six elements.
SOURCE_CODES = {"donors": 1000, "replayed": 1001}
# The arm, block and slot whose replayed positions give the control's residuals.
CONTROL_ARM, CONTROL_BLOCK, CONTROL_SLOT = "ovm", "control", 0
TABLE = "noisy_leaders.csv"
TABLE_COLUMNS = ("episode", "run", "leader", "source", "donors", "noise_rms", "sha256")


def read_ids(path):
    return [int(line) for line in pathlib.Path(path).read_text(encoding="ascii").split() if line.strip()]


def leader_noise_seed(source, run, leader, episode):
    return np.random.SeedSequence(entropy=analysis.NOISE_ENTROPY,
                                  spawn_key=(SOURCE_CODES[source], int(run), int(leader), int(episode)))


def noisy_frames(frames, header, rate, noise):
    """The frames with the noise added to the leader's position, its difference added to the leader's recorded speed,
    and the columns that depend on them formed again."""
    out = frames.copy()
    x = frames["x_leader"].astype(float) + noise
    v = frames["v_leader"].astype(float) + np.gradient(noise, 1.0 / rate)
    out["x_leader"] = x.astype(np.float32)
    out["v_leader"] = v.astype(np.float32)
    out["s_obs"] = (x - frames["x_follower"].astype(float) - header["L_leader"]).astype(np.float32)
    out["dv_obs"] = (frames["v_follower"].astype(float) - v).astype(np.float32)
    return out


def replayed_positions(folder, read):
    """For each episode, the replayed position of its follower behind its recorded leader, for the control's arm,
    block and slot: the leader's position less the replayed gap less the leader's length."""
    folder = pathlib.Path(folder)
    jobs = lib.read_columns(folder / "part3_jobs.csv", ints=("episode", "slot", "first_record", "frames"),
                            texts=("arm", "block"))
    _, records = lib.read_records(folder / "part3_replays.bin", "part3_replays.bin")
    out = {}
    for e, arm, block, slot, first, n in zip(jobs["episode"], jobs["arm"], jobs["block"], jobs["slot"],
                                             jobs["first_record"], jobs["frames"]):
        if (str(arm), str(block), int(slot)) != (CONTROL_ARM, CONTROL_BLOCK, CONTROL_SLOT) or int(e) not in read:
            continue
        _, header, frames, _, _ = read[int(e)]
        gap = np.asarray(records[int(first):int(first) + int(n)]["gap"], dtype=float)
        out[int(e)] = frames["x_leader"].astype(float) - gap - header["L_leader"]
    missing = sorted(set(read) - set(out))
    if missing:
        raise ValueError(f"{folder} holds no replay of {CONTROL_ARM} at {CONTROL_BLOCK} slot {CONTROL_SLOT} for the "
                         f"episodes {missing[:5]}")
    return out


def donors_of(read, residuals, e):
    """The residual series of the followers of episode e's run, without its follower and its leader."""
    _, header, *_ = read[e]
    run, follower, leader = header["lane"], header["follower_id"], header["leader_id"]
    return [residuals[d] for d, (_, h, *_) in read.items()
            if h["lane"] == run and h["follower_id"] not in (follower, leader)]


def write_all(episodes_folder, ids, out_folder, source, replays=None):
    read = {e: (lib.episode_path(episodes_folder, e), *lib.read_episode(lib.episode_path(episodes_folder, e)))
            for e in ids}
    if source == "replayed":
        positions = replayed_positions(replays, read)
    else:
        positions = {e: f["x_follower"] for e, (_, _, f, _, _) in read.items()}
    residuals = {e: analysis.residual_series(positions[e], r) for e, (_, _, _, r, _) in read.items()}
    rows = [",".join(TABLE_COLUMNS) + "\n"]
    for e, (path, header, frames, rate, _) in read.items():
        run, leader = header["lane"], header["leader_id"]
        donors = donors_of(read, residuals, e)
        rng = np.random.Generator(np.random.PCG64(leader_noise_seed(source, run, leader, e)))
        noise = analysis.resampled_noise(donors, len(frames), analysis.frames_of(analysis.NOISE_BLOCK_SECONDS, rate),
                                         rng, analysis.frames_of(analysis.NOISE_FADE_SECONDS, rate))
        data = path.read_bytes()
        head = data[:len(data) - frames.nbytes]
        body = frames.tobytes() if noise is None else noisy_frames(frames, header, rate, noise).tobytes()
        (out_folder / path.name).write_bytes(head + body)
        rms = "none" if noise is None else format(float(np.sqrt(np.mean(noise ** 2))), ".6g")
        rows.append(f"{e},{run},{leader},{source},{len(donors)},{rms},{hashlib.sha256(head + body).hexdigest()}\n")
    (out_folder / TABLE).write_text("".join(rows), encoding="ascii", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the episodes with a noisy leader.")
    parser.add_argument("episodes_folder", type=pathlib.Path)
    parser.add_argument("ids_file", type=pathlib.Path)
    parser.add_argument("out_folder", type=pathlib.Path)
    parser.add_argument("--source", choices=sorted(SOURCE_CODES), required=True)
    parser.add_argument("--replays", type=pathlib.Path)
    args = parser.parse_args(argv)
    if (args.source == "replayed") != (args.replays is not None):
        print("--replays is given with --source replayed and only then", file=sys.stderr)
        return 2
    if args.out_folder.exists():
        print(f"refusing the output folder {args.out_folder}, which exists", file=sys.stderr)
        return 3
    try:
        ids = read_ids(args.ids_file)
        args.out_folder.mkdir(parents=True)
        write_all(args.episodes_folder, ids, args.out_folder, args.source, args.replays)
    except (lib.InputError, OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"Wrote {len(ids)} episodes with a noisy leader, from the source {args.source}, and {TABLE} into "
          f"{args.out_folder}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
