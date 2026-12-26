"""Tests of the reading of episode files on the gradient path: the reader of gradient_experiment.py and the
gradient library through gradlib.py.

Run it from any folder with
    python -I test_gradient_episodes.py

The tests write their episode files into temporary folders and remove them. The tests of the library load
grad_lib.dll from the folder build next to this folder, and are skipped if it is not there. The program prints each
failure, each skip and the counts of tests, and its exit code is 0 if every test passed and 1 otherwise.
"""
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the
# place of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import gradient_experiment  # noqa: E402
import gradlib  # noqa: E402

GRAD_LIBRARY = HERE.parent / "build" / "grad_lib.dll"
EPISODE_ID = 7
FRAME_COUNT = 30


def frames(count):
    """Frames of a follower 20 m behind a leader, both at 10 m/s."""
    out = np.zeros(count, dtype=gradient_experiment.FRAME_TYPE)
    out["frame_id"] = np.arange(count)
    out["x_leader"] = 30.0 + np.arange(count, dtype=np.float32)
    out["v_leader"] = 10.0
    out["x_follower"] = 10.0 + np.arange(count, dtype=np.float32)
    out["v_follower"] = 10.0
    out["s_obs"] = 15.5
    return out


def header(n_frames):
    out = np.zeros(1, dtype=gradient_experiment.HEADER_TYPE)
    out["episode_id"] = EPISODE_ID
    out["n_frames"] = n_frames
    out["L_leader"] = 4.5
    out["L_follower"] = 4.5
    return out


def version_1_bytes(count=FRAME_COUNT):
    return header(count).tobytes() + frames(count).tobytes()


def version_2_bytes(rate, version=2, count=FRAME_COUNT, stated_count=None):
    """The bytes of a file of version 2. stated_count, if given, is the count the extension holds in place of the
    true one."""
    extension = np.zeros(1, dtype=gradient_experiment.EXTENSION_TYPE)
    extension["version"] = version
    extension["n_frames"] = count if stated_count is None else stated_count
    extension["frame_rate"] = rate
    return (header(gradient_experiment.VERSION_2_MARKER).tobytes() + extension.tobytes()
            + frames(count).tobytes())


class ReaderTests(unittest.TestCase):
    """The reader of gradient_experiment.py takes valid files at 10 frames per second and refuses every other."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.folder.name) / "episode_0007.bin"

    def tearDown(self):
        self.folder.cleanup()

    def read(self, data):
        self.path.write_bytes(data)
        return gradient_experiment.read_episode(self.path, EPISODE_ID)

    def refused(self, data, words):
        with self.assertRaises(ValueError) as caught:
            self.read(data)
        self.assertIn(words, str(caught.exception))

    def test_valid_files_at_ten_are_read(self):
        for data in (version_1_bytes(), version_2_bytes(10)):
            head, rows, step = self.read(data)
            self.assertEqual(int(head["n_frames"]), FRAME_COUNT)
            self.assertEqual(len(rows), FRAME_COUNT)
            self.assertEqual(step, float(np.float32(0.1)))

    def test_other_rates_are_refused(self):
        for rate in (25, 30):
            self.refused(version_2_bytes(rate), f"sampled at {rate} frames per second")

    def test_rate_outside_the_format_is_refused(self):
        self.refused(version_2_bytes(20), "is not one of 10, 25 and 30")

    def test_wrong_version_is_refused(self):
        self.refused(version_2_bytes(10, version=3), "the version field holds 3")

    def test_wrong_count_is_refused(self):
        self.refused(version_2_bytes(10, stated_count=FRAME_COUNT + 1), "frames, but the file holds")

    def test_part_of_a_frame_is_refused(self):
        trailing = version_2_bytes(10) + bytes(gradient_experiment.FRAME_TYPE.itemsize // 2)
        self.refused(trailing, "frames, but the file holds")


@unittest.skipUnless(GRAD_LIBRARY.is_file(), f"{GRAD_LIBRARY} does not exist")
class LibraryTests(unittest.TestCase):
    """The gradient library takes a folder of episodes at 10 frames per second and refuses one with any other rate,
    and gradlib.py reports the refusal as a LibraryError that names the rate."""

    def load(self, data):
        with tempfile.TemporaryDirectory() as folder:
            (pathlib.Path(folder) / "episode_0007.bin").write_bytes(data)
            lib = gradlib.GradientLibrary(GRAD_LIBRARY, folder)
            return lib.index(EPISODE_ID), lib.n_frames(lib.index(EPISODE_ID))

    def test_episode_at_ten_is_loaded(self):
        self.assertEqual(self.load(version_2_bytes(10)), (0, FRAME_COUNT))

    def test_other_rates_are_refused(self):
        for rate in (25, 30):
            with self.assertRaises(gradlib.LibraryError) as caught:
                self.load(version_2_bytes(rate))
            self.assertIn(f"rate other than {gradlib.FRAME_RATE} frames per second", str(caught.exception))

    def test_the_gradient_in_double_precision_gives_the_value_in_double_precision(self):
        """gl_value_grad_double's value equals gl_value_double's bit for bit, for both models, and its gradient is
        finite; along cc3 and cc4 of the SUMO formulation it is exactly zero."""
        with tempfile.TemporaryDirectory() as folder:
            (pathlib.Path(folder) / "episode_0007.bin").write_bytes(version_1_bytes())
            lib = gradlib.GradientLibrary(GRAD_LIBRARY, folder)
            i = lib.index(EPISODE_ID)
            for model in (gradlib.MODEL_SUMO, gradlib.MODEL_IDM):
                lib.configure(model, 0.0)
                for share in (0.25, 0.5, 0.75):
                    x = lib.lo + share * (lib.hi - lib.lo)
                    value, g = lib.value_grad_double(i, x)
                    self.assertEqual(np.float64(value).tobytes(), np.float64(lib.value_double(i, x)).tobytes())
                    self.assertTrue(np.all(np.isfinite(g)))
                    if model == gradlib.MODEL_SUMO:
                        self.assertEqual((g[3], g[4]), (0.0, 0.0))


class WindowPointTests(unittest.TestCase):
    """The 21 points of a window hold the 11 at their even places, bit for bit, so that the two means share them."""

    def test_the_eleven_are_the_even_places_of_the_twenty_one(self):
        for lo, hi in ((0.0, 1.0), (1.2345, 1.2345 + 1e-3), (-3.0, 7.5), (0.1, 0.30000000000000004)):
            fine = gradient_experiment.window_points(lo, hi, True)
            coarse = gradient_experiment.window_points(lo, hi, False)
            self.assertEqual(len(fine), gradient_experiment.FINE_GRADIENT_POINTS)
            self.assertEqual(fine[0::2].tobytes(), coarse.tobytes())
            self.assertEqual(coarse.tobytes(), np.linspace(lo, hi, gradient_experiment.GRADIENT_POINTS).tobytes())
            self.assertTrue(np.all(np.diff(fine) > 0))


def main():
    """Runs every test and prints each failure, each skip and the counts. It prints no time, which the runner of
    unittest would."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TestResult()
    suite.run(result)
    for test, trace in result.failures + result.errors:
        print(f"FAIL {test.id()}\n{trace}")
    for test, reason in result.skipped:
        print(f"SKIP {test.id()}: {reason}")
    failed = len(result.failures) + len(result.errors)
    print(f"{result.testsRun} tests, {failed} failed, {len(result.skipped)} skipped.")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
