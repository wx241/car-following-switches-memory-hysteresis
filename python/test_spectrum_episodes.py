"""Tests of spectrum_episodes.py on made-up series and episodes.

Run it from any folder with
    python -I test_spectrum_episodes.py

The tests build their episodes in temporary folders, which they remove. The program prints each failure and the
counts of tests, and its exit code is 0 if every test passed and 1 otherwise.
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

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import spectrum_episodes as spectrum  # noqa: E402


def write_episode(folder, eid, n, rate=None):
    """An episode of n frames whose follower and leader speeds hold a sine of 0.2 Hz, in version 1, or in version 2
    at the rate given."""
    frames = b"".join(struct.pack("<i6f", k, 30.0 + k, 10 + math.sin(0.4 * math.pi * k / 10), float(k),
                                  10 + math.sin(0.4 * math.pi * k / 10 - 0.5), 25.0, 0.0) for k in range(n))
    if rate is None:
        header = struct.pack("<6i2f", eid, 1, 2, 1, 0, n, 4.5, 4.5)
    else:
        header = struct.pack("<6i2f", eid, 1, 2, 1, 0, -2, 4.5, 4.5) + struct.pack("<3i", 2, n, rate)
    (folder / f"episode_{eid:04d}.bin").write_bytes(header + frames)


class SpectrumTests(unittest.TestCase):
    def test_segments(self):
        for n, expected in ((300, 3), (468, 6), (128, 1), (127, 0)):
            _, segments = spectrum.episode_spectrum(np.zeros(n) + np.arange(n) * 0.1, 10)
            self.assertEqual(segments, expected, n)

    def test_shares_of_a_sine_and_of_white_noise(self):
        f = spectrum.frequencies(10)
        sine, _ = spectrum.episode_spectrum(np.sin(2 * math.pi * 2.0 * np.arange(468) / 10), 10)
        above_1, above_2_5 = spectrum.shares(sine, f)
        self.assertGreater(above_1, 0.99)
        self.assertLess(above_2_5, 0.01)
        rng = np.random.default_rng(1)
        white = np.mean([spectrum.episode_spectrum(rng.standard_normal(468), 10)[0] for _ in range(200)], axis=0)
        above_1, above_2_5 = spectrum.shares(white, f)
        self.assertAlmostEqual(above_2_5, 0.5, delta=0.03)
        self.assertAlmostEqual(above_1, 0.8, delta=0.03)

    def test_the_controls_agree_with_their_known_values(self):
        for control in spectrum.run_controls(10):
            self.assertTrue(control["inside"], control["name"])

    def test_the_slope_of_a_known_power_law(self):
        f = spectrum.frequencies(10)
        self.assertAlmostEqual(spectrum.fit_slope(np.log(np.maximum(f, 1e-9) ** -3.0), f), -3.0, places=9)


class ProgramTests(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="test_spectrum_"))
        self.episodes = self.root / "episodes"
        self.episodes.mkdir()
        self.ids = self.root / "ids.txt"

    def tearDown(self):
        shutil.rmtree(self.root)

    def main(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = spectrum.main(["--episodes-dir", str(self.episodes), "--episode-ids", str(self.ids), "--out-dir",
                                  str(self.root / "out"), "--label", "made-up", *extra])
        return code, out.getvalue() + err.getvalue()

    def test_a_run_writes_every_output_and_refuses_to_overwrite(self):
        for eid, n in ((3, 300), (5, 468), (8, 100)):
            write_episode(self.episodes, eid, n)
        self.ids.write_text("3\n5\n8\n", newline="\n")
        code, text = self.main()
        self.assertEqual(code, 0, text)
        for name in spectrum.OUTPUTS:
            self.assertTrue((self.root / "out" / name).is_file(), name)
        report = (self.root / "out" / "spectrum_report.txt").read_text(encoding="ascii")
        self.assertIn("episode 8, follower_speed: 100 values, shorter than one segment", report)
        self.assertIn("white noise of unit variance, the level of its spectrum", report)
        self.assertIn("The controls agree with their known values.", report)
        self.assertEqual((self.root / "out" / "episode_ids_read.txt").read_text(), "3\n5\n8\n")
        self.assertEqual(self.main()[0], 2)

    def test_the_arizona_label_says_the_intervals_are_nominal(self):
        write_episode(self.episodes, 3, 300)
        self.ids.write_text("3\n", newline="\n")
        code, _ = self.main()
        self.assertEqual(code, 0)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            spectrum.main(["--episodes-dir", str(self.episodes), "--episode-ids", str(self.ids), "--out-dir",
                           str(self.root / "arizona"), "--label", "the Arizona rings"])
        report = (self.root / "arizona" / "spectrum_report.txt").read_text(encoding="ascii")
        self.assertIn("intervals are nominal", report)

    def test_another_frame_rate_is_refused(self):
        write_episode(self.episodes, 3, 300, rate=30)
        self.ids.write_text("3\n", newline="\n")
        code, text = self.main()
        self.assertEqual(code, 2)
        self.assertIn("at 30 frames per second", text)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    sys.exit(0 if result.wasSuccessful() else 1)
