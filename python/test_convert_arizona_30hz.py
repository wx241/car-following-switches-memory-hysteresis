"""Tests of convert_arizona_30hz.py on a made-up archive of ring experiments, which reads no recorded data.

Run it from any folder with
    python -I test_convert_arizona_30hz.py

The made-up archive holds eight experiments of four vehicles on a ring, sampled every 1/30 s, with an entry of metadata
beside them that ends in .csv. Its episodes at 10 frames per second are written here by a writer that shares no code
with the converter: it decimates every third time stamp of an experiment from the first, drops the vehicle whose leader
lies across the wrap of the cumulative distance, cuts each other vehicle's frames into segments of SEGMENT frames, and
forms each field from the raw columns. The tests check the five files the converter writes, and each of its refusals.
"""
import contextlib
import io
import math
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE))
import convert_arizona_30hz as conv  # noqa: E402

SEGMENT = 6
STAMPS = 181
VEHICLES = 4
F = np.float32


def raw_table(letter, leader_jump=None, drop_row=None):
    """One made-up experiment: each vehicle at a slowly varying speed, its distance the exact integral of its speed,
    following the next vehicle, the last following the first one lap ahead. leader_jump moves the distance of vehicle
    2 by 5 m from that stamp on; drop_row removes the row of vehicle 1 at that stamp."""
    rows = []
    offset = 0.3 * "ABCDEFGH".index(letter)
    for v in range(1, VEHICLES + 1):
        w, phase = 0.7 + 0.1 * v, v + offset
        for i in range(STAMPS):
            t = i / 30
            speed = 3.0 + 0.5 * math.sin(w * t + phase)
            distance = -200.0 + 12.0 * v + 3.0 * t - 0.5 / w * (math.cos(w * t + phase) - math.cos(phase))
            if leader_jump is not None and v == 2 and i >= leader_jump:
                distance += 5.0
            if drop_row is not None and v == 1 and i == drop_row:
                continue
            rows.append({"exp_id": f"exp{letter}", "veh_id": f"{v:02d}", "length": 4.5 + 0.1 * v,
                         "timestamp": t, "cam_distance": distance, "cam_velocity": speed,
                         "leader_id": f"{v % VEHICLES + 1:02d}"})
    return pd.DataFrame(rows)


def write_archive(path, tables):
    with zipfile.ZipFile(path, "w") as archive:
        for letter, table in tables.items():
            archive.writestr(f"ARED/exp{letter}.csv", table.to_csv(index=False))
        archive.writestr("__MACOSX/ARED/._expA.csv", b"\x00\x05\x16\x07 metadata, not data")


def write_10hz(folder, tables, phase=0):
    """The episodes at 10 Hz of the made-up experiments, as the facts of the 10 Hz writer give them. phase starts the
    decimation at another stamp, to make a file whose phase is wrong."""
    folder.mkdir(parents=True)
    episode_id = 0
    sums = []
    for number, letter in enumerate("ABCDEFGH", start=1):
        if letter not in tables:
            continue
        raw = pd.read_csv(io.StringIO(tables[letter].to_csv(index=False)))
        kept = np.sort(raw["timestamp"].unique())[phase::3]
        raw = raw[raw["timestamp"].isin(kept)]
        leaders = raw[["veh_id", "timestamp", "cam_distance", "cam_velocity", "length"]].rename(
            columns={"veh_id": "leader_id", "cam_distance": "xl", "cam_velocity": "vl", "length": "ll"})
        joined = raw.merge(leaders, on=["leader_id", "timestamp"])
        joined["gap"] = joined["xl"] - joined["cam_distance"] - joined["ll"]
        wrapped = joined.groupby("veh_id")["gap"].median() < -100
        for vehicle in sorted(joined["veh_id"].unique()):
            if wrapped[vehicle]:
                continue
            rows = joined[joined["veh_id"] == vehicle].sort_values("timestamp")
            for start in range(0, len(rows) - SEGMENT + 1, SEGMENT):
                seg = rows.iloc[start:start + SEGMENT]
                frames = b"".join(struct.pack("<i6f", int(round(r.timestamp / 0.1)), r.xl, r.vl, r.cam_distance,
                                              r.cam_velocity, F(r.xl - r.cam_distance - r.ll),
                                              F(r.cam_velocity - r.vl))
                                  for r in seg.itertuples())
                header = struct.pack("<6i2f", episode_id, int(vehicle), int(seg["leader_id"].iloc[0]), number,
                                     int(round(seg["timestamp"].iloc[0] / 0.1)), SEGMENT, seg["ll"].iloc[0],
                                     seg["length"].iloc[0])
                data = header + frames
                (folder / f"episode_{episode_id:04d}.bin").write_bytes(data)
                sums.append(f"{conv.sha256_bytes(data)}  episode_{episode_id:04d}.bin")
                episode_id += 1
    (folder / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    return episode_id


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp())
        self.tables = {letter: raw_table(letter) for letter in "ABCDEFGH"}

    def tearDown(self):
        shutil.rmtree(self.root)

    def make(self, archive_tables=None, episode_tables=None, phase=0):
        """The archive of archive_tables and the 10 Hz episodes of episode_tables, both the made-up experiments unless
        given, so that the two can be made to differ."""
        archive_tables = self.tables if archive_tables is None else archive_tables
        episode_tables = self.tables if episode_tables is None else episode_tables
        archive = self.root / "raw.zip"
        write_archive(archive, archive_tables)
        folder = self.root / "ten"
        n = write_10hz(folder, episode_tables, phase)
        return archive, conv.sha256_file(archive), folder, n

    def convert(self, archive, digest, folder, out, check_only=False, sums_digest=None):
        sums_digest = conv.sha256_file(folder / conv.SUMS_FILE) if sums_digest is None else sums_digest
        args = ["--raw-zip", str(archive), "--raw-sha256", digest, "--episodes-10hz", str(folder),
                "--episodes-10hz-sha256", sums_digest, "--out-root", str(out)]
        args += ["--check-only"] if check_only else []
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = conv.main(args)
        return code, stdout.getvalue() + stderr.getvalue()

    def read(self, out, name, episode_id):
        return conv.read_episode((out / conv.FOLDERS[name] / conv.episode_name(episode_id)).read_bytes())

    def test_the_check_only_writes_nothing(self):
        archive, digest, folder, n = self.make()
        self.assertGreater(n, 10)
        code, output = self.convert(archive, digest, folder, self.root / "out", check_only=True)
        self.assertEqual(code, 0, output)
        self.assertIn(f"every check of {n} episodes agrees", output)
        self.assertFalse((self.root / "out").exists())

    def test_the_five_files(self):
        archive, digest, folder, n = self.make()
        out = self.root / "out"
        code, output = self.convert(archive, digest, folder, out)
        self.assertEqual(code, 0, output)
        for name, folder_name in conv.FOLDERS.items():
            sums = conv.read_sums(out / folder_name)
            self.assertEqual(len(sums), n, name)
        self.assertIn("The checksum of the SHA256SUMS.txt of each folder", (out / "PROVENANCE.md").read_text())
        for episode_id in range(n):
            header, _, _, ten = conv.read_episode((folder / conv.episode_name(episode_id)).read_bytes())
            files = {name: self.read(out, name, episode_id) for name in conv.FOLDERS}
            for name, (h, version, rate, frames) in files.items():
                self.assertEqual((version, rate), (2, conv.RATES[name]))
                self.assertEqual(h[:5] + h[6:], header[:5] + header[6:])
            recorded, straight, smooth = (files[name][3] for name in ("recorded", "straight", "smooth"))
            self.assertEqual(len(recorded), 3 * (SEGMENT - 1) + 1)
            self.assertTrue(np.array_equal(recorded["frame_id"], np.arange(len(recorded))))
            for frames in (recorded, straight, smooth):
                for field in conv.FIELDS:
                    self.assertTrue(conv.same_bits(frames[field][::3], ten[field]), field)
            # The straight line: the replay's expression for the speed in single precision.
            expected = ten["v_leader"][:-1] + (ten["v_leader"][1:] - ten["v_leader"][:-1]) * (F(1) / F(3))
            self.assertTrue(conv.same_bits(straight["v_leader"][1::3], expected))
            # The smooth curve stays between its samples.
            lo = np.minimum(ten["v_leader"][:-1], ten["v_leader"][1:])
            hi = np.maximum(ten["v_leader"][:-1], ten["v_leader"][1:])
            for j in (1, 2):
                self.assertTrue(np.all((smooth["v_leader"][j::3] >= lo) & (smooth["v_leader"][j::3] <= hi)))
            constant = files["constant"][3]
            self.assertEqual(len(set(constant["v_leader"].tolist())), 1)
            self.assertTrue(conv.same_bits(files["coarse"][3]["v_leader"][::3], ten["v_leader"][::3]))

    def test_the_recorded_file_holds_the_raw_samples_in_between(self):
        archive, digest, folder, n = self.make()
        out = self.root / "out"
        self.assertEqual(self.convert(archive, digest, folder, out)[0], 0)
        header, _, _, recorded = self.read(out, "recorded", 0)
        raw = self.tables["A"]
        leader = raw[raw["veh_id"] == f"{header[2]:02d}"].reset_index(drop=True)
        first = int(np.flatnonzero(np.isclose(leader["timestamp"], header[4] * 0.1))[0])
        self.assertTrue(conv.same_bits(recorded["v_leader"], leader["cam_velocity"][first:first + len(recorded)]))

    def test_a_wrong_checksum_and_an_existing_output_are_refused(self):
        archive, digest, folder, _ = self.make()
        code, output = self.convert(archive, "0" * 64, folder, self.root / "out")
        self.assertEqual(code, 2)
        self.assertIn("does not have the SHA-256 checksum", output)
        (self.root / "out" / conv.FOLDERS["smooth"]).mkdir(parents=True)
        code, output = self.convert(archive, digest, folder, self.root / "out")
        self.assertEqual(code, 2)
        self.assertIn("refusing to write over", output)

    def test_an_unlisted_file_a_wrong_list_and_a_missing_entry_are_refused(self):
        archive, digest, folder, n = self.make()
        sums = conv.sha256_file(folder / conv.SUMS_FILE)
        code, output = self.convert(archive, digest, folder, self.root / "out", sums_digest="0" * 64)
        self.assertEqual(code, 2)
        self.assertIn("SHA256SUMS.txt does not have the SHA-256 checksum", output)
        (folder / conv.episode_name(n)).write_bytes((folder / conv.episode_name(0)).read_bytes())
        code, output = self.convert(archive, digest, folder, self.root / "out", sums_digest=sums)
        self.assertEqual(code, 2)
        self.assertIn("does not name", output)
        (folder / conv.episode_name(n)).unlink()
        write_archive(archive, {k: v for k, v in self.tables.items() if k != "H"})
        code, output = self.convert(archive, conv.sha256_file(archive), folder, self.root / "out")
        self.assertEqual(code, 2)
        self.assertIn("lacks the entry ARED/expH.csv", output)

    def test_a_failure_part_of_the_way_is_reported(self):
        archive, digest, folder, _ = self.make()
        out = self.root / "out"
        calls = []
        original = conv.write_folder

        def failing(*args):
            calls.append(args)
            if len(calls) == 2:
                raise OSError("the disk is full")
            return original(*args)

        conv.write_folder = failing
        try:
            code, output = self.convert(archive, digest, folder, out)
        finally:
            conv.write_folder = original
        self.assertEqual(code, 3)
        self.assertIn("must be removed before the script is run again", output)
        self.assertIn(conv.FOLDERS["straight"], output)
        self.assertFalse((out / "PROVENANCE.md").exists())

    def test_a_wrong_phase_is_found(self):
        archive, digest, folder, _ = self.make(phase=1)
        code, output = self.convert(archive, digest, folder, self.root / "out")
        self.assertEqual(code, 1)
        self.assertIn("nothing was written", output)
        self.assertFalse((self.root / "out").exists())

    def test_a_missing_row_is_found(self):
        tables = dict(self.tables, A=raw_table("A", drop_row=40))
        archive, digest, folder, _ = self.make(archive_tables=tables)
        code, output = self.convert(archive, digest, folder, self.root / "out")
        self.assertEqual(code, 1, output)
        self.assertIn("no single row", output)

    def test_a_change_of_leader_is_found(self):
        tables = dict(self.tables, A=raw_table("A", leader_jump=91))
        archive, digest, folder, _ = self.make(archive_tables=tables, episode_tables=tables)
        code, output = self.convert(archive, digest, folder, self.root / "out")
        self.assertEqual(code, 1, output)
        self.assertIn("a change of leader is recognized", output)


def main():
    """Runs every test and prints each failure and the counts. It prints no time, which the runner of unittest
    would."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TestResult()
    suite.run(result)
    for test, trace in result.failures + result.errors:
        print(f"FAIL {test.id()}\n{trace}")
    failed = len(result.failures) + len(result.errors)
    print(f"{result.testsRun} tests, {failed} failed, {len(result.skipped)} skipped.")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
