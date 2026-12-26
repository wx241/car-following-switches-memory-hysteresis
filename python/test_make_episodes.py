"""Tests of make_episodes.py on made-up sources, which read no recorded data.

Run it from any folder with
    python -I test_make_episodes.py

The made-up Interstate 80 file holds pairs of vehicles, each built to be kept or to break one rule, so the episodes
expected are known by construction. The made-up archive holds eight ring experiments of three vehicles.
"""
import contextlib
import io
import pathlib
import struct
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
import make_episodes as cut  # noqa: E402

LEADER_LENGTH, FOLLOWER_LENGTH = 4.25, 5.5


def pair(follower, frames, lane=2, gap=10.0, leader_lane=None, leader_frames=None, leader_of=None):
    """The rows of a follower and of its leader, whose number is 1,000 more, at 10 and 11 m/s."""
    leader = follower + 1000
    rows = []
    for t in frames:
        named = leader_of(t) if leader_of else leader
        rows.append((follower, t, lane, 1.0 * t, 10.0, 0.0, FOLLOWER_LENGTH, 2, -1, named))
    for t in leader_frames if leader_frames is not None else frames:
        at = leader_lane(t) if leader_lane else lane
        rows.append((leader, t, at, 1.0 * t + gap + LEADER_LENGTH, 11.0, 0.0, LEADER_LENGTH, 2, follower, -1))
    return rows


def interstate_rows():
    full = range(100, 400)
    return [
        *pair(1, full),                                                               # kept: 300 frames
        *pair(2, range(100, 399)),                                                    # one frame too short
        *pair(3, full, lane=7),                                                       # the on-ramp
        *pair(4, full, gap=0.0),                                                      # no positive spacing
        *pair(5, range(0, 700), leader_lane=lambda t: 2 if t < 350 else 3),           # kept twice: the leader's lane
        *pair(6, [t for t in range(0, 700) if t != 350]),                             # kept twice: a missing frame
        *pair(7, range(0, 700), leader_frames=[t for t in range(0, 700) if t != 310]),  # kept twice: no leader's row
        *pair(8, range(0, 500), leader_of=lambda t: 1008 if t < 320 else -1),         # kept once: then no leader
    ]


KEPT = [(1, 100, 300), (5, 0, 350), (5, 350, 350), (6, 0, 350), (6, 351, 349), (7, 0, 310), (7, 311, 389), (8, 0, 320)]


def write_interstate(path, rows):
    path.write_text("".join("\t".join(f"{x:<10}" for x in row) + "\n" for row in rows), encoding="ascii")


def write_archive(path, stamps=3 * 2 * cut.SEGMENT_FRAMES + 30, spoil=None):
    """Eight experiments. Vehicle 1 follows 2 and 2 follows 3 at 10 m, and the leader of 3 is 1, one lap behind."""
    with zipfile.ZipFile(path, "w") as archive:
        for letter in cut.EXPERIMENTS:
            rows = [{"veh_id": v, "length": 4.0 + v, "timestamp": i / 30, "leader_id": v % 3 + 1,
                     "cam_distance": 20.0 * v + 0.1 * i, "cam_velocity": 3.0 + 0.25 * v}
                    for v in (1, 2, 3) for i in range(stamps)]
            table = pd.DataFrame(rows)
            if spoil and letter == "A":
                table.loc[(table["veh_id"] == 1) & (table["timestamp"] == spoil[0] / 30), "cam_velocity"] = spoil[1]
            archive.writestr(f"ARED/exp{letter}.csv", table.to_csv(index=False))


class MakeEpisodesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)

    def run_script(self, dataset, source, out="out", *more):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return cut.main([dataset, "--source", str(source), "--out-dir", str(self.root / out), *more])

    def episodes(self, out="out"):
        found = []
        for path in sorted((self.root / out).glob("episode_*.bin")):
            data = path.read_bytes()
            header = struct.unpack_from("<6i2f", data)
            frames = np.frombuffer(data, dtype=cut.FRAME_DTYPE, offset=32)
            self.assertEqual(header[5], len(frames))
            found.append((header, frames))
        return found

    def test_interstate_80_rules(self):
        write_interstate(self.root / "raw.txt", interstate_rows())
        self.assertEqual(self.run_script("interstate-80", self.root / "raw.txt"), 0)
        episodes = self.episodes()
        self.assertEqual([(h[1], h[4], h[5]) for h, _ in episodes], KEPT)
        self.assertEqual([h[0] for h, _ in episodes], list(range(len(KEPT))))
        header, frames = episodes[0]
        self.assertEqual(header, (0, 1, 1001, 2, 100, 300, LEADER_LENGTH, FOLLOWER_LENGTH))
        self.assertEqual(frames[0].tolist(), (100, 114.25, 11.0, 100.0, 10.0, 10.0, -1.0))
        self.assertEqual((self.root / "out" / cut.IDS_FILE).read_text(), "".join(f"{i}\n" for i in range(len(KEPT))))

    def test_arizona_rules(self):
        write_archive(self.root / "raw.zip")
        self.assertEqual(self.run_script("arizona", self.root / "raw.zip"), 0)
        episodes = self.episodes()
        self.assertEqual([(h[3], h[1], h[2], h[4]) for h, _ in episodes],
                         [(e, v, v + 1, s) for e in range(1, 9) for v in (1, 2) for s in (0, cut.SEGMENT_FRAMES)])
        header, frames = episodes[1]
        self.assertEqual(header[5:], (cut.SEGMENT_FRAMES, 6.0, 5.0))
        self.assertEqual(frames["frame_id"].tolist(), list(range(cut.SEGMENT_FRAMES, 2 * cut.SEGMENT_FRAMES)))
        self.assertTrue(np.allclose(frames["s_obs"], 14.0) and np.all(frames["dv_obs"] == -0.25))
        self.assertAlmostEqual(float(frames["x_follower"][0]), 20.0 + 0.3 * cut.SEGMENT_FRAMES, places=4)

    def test_a_segment_with_a_missing_number_is_dropped(self):
        write_archive(self.root / "raw.zip", spoil=(30, np.nan))
        self.assertEqual(self.run_script("arizona", self.root / "raw.zip"), 0)
        self.assertEqual(len(self.episodes()), 31)

    def test_expected_checksums(self):
        write_interstate(self.root / "raw.txt", interstate_rows())
        self.assertEqual(self.run_script("interstate-80", self.root / "raw.txt"), 0)
        sums = self.root / "out" / cut.SUMS_FILE
        self.assertEqual(self.run_script("interstate-80", self.root / "raw.txt", "again", "--expected", str(sums)), 0)
        changed = interstate_rows()
        changed[0] = (*changed[0][:4], 10.5, *changed[0][5:])
        for name, rows in (("changed", changed), ("fewer", interstate_rows()[600:])):
            write_interstate(self.root / f"{name}.txt", rows)
            code = self.run_script("interstate-80", self.root / f"{name}.txt", name, "--expected", str(sums))
            self.assertEqual(code, 1)
            self.assertFalse((self.root / name).exists())

    def test_refusals(self):
        write_interstate(self.root / "raw.txt", interstate_rows())
        (self.root / "out").mkdir()
        self.assertEqual(self.run_script("interstate-80", self.root / "raw.txt"), 2)
        write_interstate(self.root / "twice.txt", interstate_rows() + interstate_rows()[:1])
        self.assertEqual(self.run_script("interstate-80", self.root / "twice.txt", "a"), 2)
        self.assertEqual(self.run_script("interstate-80", self.root / "absent.txt", "b"), 2)
        write_interstate(self.root / "none.txt", pair(2, range(10)))
        self.assertEqual(self.run_script("interstate-80", self.root / "none.txt", "c"), 2)

    def test_a_failed_write_has_its_own_status(self):
        write_interstate(self.root / "raw.txt", interstate_rows())
        (self.root / "file").write_text("x", encoding="ascii")
        self.assertEqual(self.run_script("interstate-80", self.root / "raw.txt", "file/out"), 3)


if __name__ == "__main__":
    unittest.main()
