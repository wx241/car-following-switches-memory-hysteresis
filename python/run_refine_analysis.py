"""Runs the analysis of the refinement test and writes the record that analyze_second.py verifies its inputs against.

Run it from any folder with
    python -I run_refine_analysis.py RUN_FOLDER --episode-ids IDS_FILE

RUN_FOLDER/test holds the output of refine_test at 10 frames per second on the episodes of IDS_FILE. The script runs
analyze_refine.py, in this script's folder, on it, with its output into RUN_FOLDER/analysis. If the analysis exits with
code 0, the script writes RUN_FOLDER/run_record.txt. The record holds a line "SHA256 hash of <path>:" before the
checksum of each file: analyze_refine.py, IDS_FILE, and every file in the two folders. A line "The analysis exit code:
0, on DATE." follows. The script refuses to start if the folder analysis or the record exists, or if a file in
RUN_FOLDER/test has the name of IDS_FILE, since analyze_second.py takes one checksum for each name.

The exit status is 0 when the record was written, the analysis's own status if that is not 0, and then no record is
written, and 2 when the script refused.
"""
import argparse
import datetime
import hashlib
import pathlib
import subprocess
import sys

ANALYSIS_SCRIPT = pathlib.Path(__file__).resolve().parent / "analyze_refine.py"
RECORD_FILE = "run_record.txt"


def checksum_lines(path):
    """The two lines with which the record gives a file's checksum."""
    return [f"SHA256 hash of {path}:", hashlib.sha256(path.read_bytes()).hexdigest()]


def files_of(folder):
    return sorted(p for p in folder.iterdir() if p.is_file())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_folder", type=pathlib.Path)
    parser.add_argument("--episode-ids", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)
    test, analysis, record = (args.run_folder / name for name in ("test", "analysis", RECORD_FILE))
    if not test.is_dir() or not args.episode_ids.is_file():
        print(f"Refused: {test} is not a folder, or {args.episode_ids} is not a file", file=sys.stderr)
        return 2
    if analysis.exists() or record.exists():
        print(f"Refused: {analysis} or {record} exists", file=sys.stderr)
        return 2
    if args.episode_ids.name in {p.name for p in files_of(test)}:
        print(f"Refused: {test} holds a file with the name of {args.episode_ids}. Give the list another name",
              file=sys.stderr)
        return 2
    code = subprocess.run([sys.executable, "-I", str(ANALYSIS_SCRIPT), "--episode-ids", str(args.episode_ids),
                           str(test), str(analysis)], check=False).returncode
    if code != 0:
        print(f"The analysis exited with code {code}, so no record was written.", file=sys.stderr)
        return code
    lines = [line for path in (ANALYSIS_SCRIPT, args.episode_ids, *files_of(test), *files_of(analysis))
             for line in checksum_lines(path)]
    lines.append(f"The analysis exit code: 0, on {datetime.date.today().isoformat()}.")
    record.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"The record is {record}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
