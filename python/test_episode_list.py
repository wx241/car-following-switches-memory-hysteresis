"""Tests of episode_list.py: the parser and the writer of the list of identifiers, the check of the file of
identifiers that a program writes, and the line that reports a scoring stride.

Run it from any folder with
    python -I test_episode_list.py

The tests write their files into temporary folders and remove them. The program prints each failure and the counts
of tests, and its exit code is 0 if every test passed and 1 otherwise.
"""
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
# The option -I keeps this folder off the search path. It is added at the end, so that no file here can take the
# place of a module of the standard library, and no cache of compiled code is written into this folder.
sys.dont_write_bytecode = True
sys.path.append(str(HERE))
import episode_list  # noqa: E402


class ParseTests(unittest.TestCase):
    def test_round_trip(self):
        ids = (0, 26, 52, 1326, 9999, 13264, 99999)
        self.assertEqual(episode_list.parse_episode_ids(episode_list.episode_ids_text(ids)), ids)

    def test_refusals_name_their_line(self):
        cases = {
            "": "line 0:",
            "0\n1": "line 2:",
            "\n": "line 1:",
            "0\n\n1\n": "line 2:",
            "0\n\n": "line 2:",
            "0\r\n": "line 1:",
            " 1\n": "line 1:",
            "-1\n": "line 1:",
            "1\n026\n": "line 2:",
            "100000\n": "line 1:",
            "5\n5\n": "line 2:",
            "5\n4\n": "line 2:",
        }
        for text, where in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(episode_list.ListError) as caught:
                    episode_list.parse_episode_ids(text)
                self.assertTrue(str(caught.exception).startswith(where), str(caught.exception))

    def test_writer_refuses_what_the_form_does_not_allow(self):
        for ids in ([], [3, 2], [1, 1], [-1], [100000]):
            with self.subTest(ids=ids):
                with self.assertRaises(episode_list.ListError):
                    episode_list.episode_ids_text(ids)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_read_and_check(self):
        listed = self.path / "episode_ids.txt"
        listed.write_bytes(b"0\n26\n52\n")
        out = self.path / "out"
        out.mkdir()
        (out / episode_list.IDS_READ_FILE).write_bytes(b"0\n26\n52\n")
        self.assertEqual(episode_list.check_ids_read(listed, out), (0, 26, 52))

    def test_check_refuses_a_program_that_read_other_episodes(self):
        listed = self.path / "episode_ids.txt"
        listed.write_bytes(b"0\n26\n52\n")
        out = self.path / "out"
        out.mkdir()
        for read in (b"0\n26\n", b"0\n26\n52\n78\n", b"0\n27\n52\n"):
            with self.subTest(read=read):
                (out / episode_list.IDS_READ_FILE).write_bytes(read)
                with self.assertRaises(episode_list.ListError):
                    episode_list.check_ids_read(listed, out)

    def test_missing_large_and_non_ascii_files_are_refused(self):
        with self.assertRaises(episode_list.ListError):
            episode_list.read_episode_ids(self.path / "missing.txt")
        large = self.path / "large.txt"
        large.write_bytes(b"1" * (episode_list.MAX_LIST_BYTES + 1))
        with self.assertRaises(episode_list.ListError) as caught:
            episode_list.read_episode_ids(large)
        self.assertIn("more than a list can be", str(caught.exception))
        odd = self.path / "odd.txt"
        odd.write_bytes("1\né\n".encode("utf-8"))
        with self.assertRaises(episode_list.ListError):
            episode_list.read_episode_ids(odd)


class StrideTests(unittest.TestCase):
    def test_line_and_parse(self):
        self.assertEqual(episode_list.scoring_stride_line(10), "Scoring stride in frames: 10")
        self.assertEqual(episode_list.parse_scoring_stride("x\nScoring stride in frames: 10\ny\n"), 10)

    def test_parse_refuses_none_two_or_a_bad_value(self):
        for text in ("nothing\n", "Scoring stride in frames: 1\nScoring stride in frames: 1\n",
                     "Scoring stride in frames: 0\n", "Scoring stride in frames: ten\n"):
            with self.subTest(text=text):
                with self.assertRaises(episode_list.ListError):
                    episode_list.parse_scoring_stride(text)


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
