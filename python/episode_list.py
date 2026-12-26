"""The list of episode identifiers that a program reads, and the line with which a program reports its scoring stride.

The form is the one that include/car_following/episode_list.hpp describes. A list is a text file with one identifier
on each line. An identifier is a decimal number from 0 to 99999, written without a sign and without leading zeros.
Every line ends with a line feed, the identifiers are strictly increasing, and the list holds at least one. No other
form is accepted, so two lists of the same identifiers have the same bytes. A program writes the identifiers it read
into episode_ids_read.txt in the same form, so that it can be compared with the list byte for byte.

The line that reports a scoring stride is "Scoring stride in frames: N". A run script reads it.
"""
import pathlib

MAX_LISTED_ID = 99999
MAX_LIST_BYTES = 1024 * 1024
IDS_READ_FILE = "episode_ids_read.txt"
SCORING_STRIDE_PREFIX = "Scoring stride in frames: "


class ListError(Exception):
    """A list of identifiers is refused."""


def parse_episode_ids(text):
    """The identifiers of a list's text, as a tuple. Raises ListError with the line of the first fault."""
    if text == "":
        raise ListError("line 0: the list is empty")
    if not text.endswith("\n"):
        raise ListError(f"line {text.count(chr(10)) + 1}: the last line does not end with a line feed")
    ids = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        if line == "" or not all("0" <= c <= "9" for c in line):
            raise ListError(f"line {number}: the line is not a number written in decimal digits")
        if len(line) > 1 and line[0] == "0":
            raise ListError(f"line {number}: the number has a leading zero")
        if len(line) > 5:
            raise ListError(f"line {number}: the number is larger than {MAX_LISTED_ID}")
        value = int(line)
        if ids and value <= ids[-1]:
            raise ListError(f"line {number}: the number is not larger than the one before it")
        ids.append(value)
    return tuple(ids)


def episode_ids_text(ids):
    """The text of a list of identifiers, in the form parse_episode_ids takes. Refuses identifiers that the form does
    not allow."""
    ids = list(ids)
    text = "".join(f"{i}\n" for i in ids)
    if not all(isinstance(i, int) and 0 <= i <= MAX_LISTED_ID for i in ids) or parse_episode_ids(text) != tuple(ids):
        raise ListError("the identifiers are not increasing numbers from 0 to 99999")
    return text


def read_episode_ids(path):
    """Reads a list file. Raises ListError for a missing file, a file larger than MAX_LIST_BYTES, or a text that
    parse_episode_ids refuses."""
    path = pathlib.Path(path)
    try:
        size = path.stat().st_size
        if size > MAX_LIST_BYTES:
            raise ListError(f"the list of identifiers {path} is {size} bytes, more than a list can be")
        data = path.read_bytes()
    except OSError as error:
        raise ListError(f"the list of identifiers {path} cannot be read: {error}") from None
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise ListError(f"the list of identifiers {path} holds a byte that is not a digit or a line feed") from None
    try:
        return parse_episode_ids(text)
    except ListError as error:
        raise ListError(f"the list of identifiers {path} is refused at {error}") from None


def check_ids_read(list_path, folder):
    """Returns the identifiers of the list after checking that the file of identifiers that a program wrote into the
    folder holds exactly the bytes of the list. Raises ListError otherwise."""
    expected = read_episode_ids(list_path)
    read_path = pathlib.Path(folder) / IDS_READ_FILE
    read = read_episode_ids(read_path)
    if read != expected:
        missing = sorted(set(expected) - set(read))
        extra = sorted(set(read) - set(expected))
        raise ListError(f"{read_path} holds {len(read)} identifiers, and the list {list_path} holds {len(expected)}; "
                        f"{len(missing)} listed identifiers were not read (first {missing[:5]}) and {len(extra)} read "
                        f"identifiers are not listed (first {extra[:5]})")
    return expected


def scoring_stride_line(stride):
    """The line that reports a scoring stride, without its line feed."""
    return f"{SCORING_STRIDE_PREFIX}{stride}"


def parse_scoring_stride(text):
    """The stride of the one line of the text that starts with SCORING_STRIDE_PREFIX. Raises ListError unless exactly
    one such line holds a positive whole number."""
    found = [line[len(SCORING_STRIDE_PREFIX):] for line in text.splitlines() if line.startswith(SCORING_STRIDE_PREFIX)]
    if len(found) != 1 or not found[0].isdigit() or int(found[0]) < 1:
        raise ListError(f"the text holds {len(found)} lines that report a scoring stride, where exactly one with a "
                        "positive whole number is needed")
    return int(found[0])
