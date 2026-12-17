"""A transcript as it was at one moment: its first lines only (plan 0015, slice 2b).

A PC says how many complete lines its file had when a hook ran. The server may hold more by
then, and a later line would change what the hook code decides, so every reader stops there.
"""

from dataclasses import dataclass
from pathlib import Path

from memjoin.core.errors import NotYet

_CHUNK = 1024 * 1024


class TranscriptBehind(NotYet):
    """The file lacks lines that the PC had."""

    def __init__(self, have: int, want: int) -> None:
        super().__init__(f"the transcript has {have} of {want} lines")
        self.have = have
        self.want = want


@dataclass(frozen=True)
class Upto:
    """The file's first `end` bytes; None: all of it. The offset holds only while nothing
    rewrites the file (`forget` blanks lines): whoever makes one holds the transcripts lock."""

    path: Path
    end: int | None = None


def end_after(path: Path, lines: int) -> int:
    """The byte offset after the first `lines` complete lines. Only `\\n` ends a line."""
    if lines < 0:
        raise ValueError(f"a number of lines is at least 0, got {lines}")
    have = offset = 0
    if lines == 0:
        return 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                found = chunk.count(b"\n")
                if have + found >= lines:
                    at = -1
                    for _ in range(lines - have):
                        at = chunk.index(b"\n", at + 1)
                    return offset + at + 1
                have += found
                offset += len(chunk)
    except FileNotFoundError:
        pass
    raise TranscriptBehind(have, lines)


def read_tail(upto: Upto, window: int) -> tuple[bytes, int] | None:
    """The last `window` bytes of what `upto` covers, and how much that is in all. A file that
    can't be read gives None, or raises when there is an `end`: then it is known to have been
    there, and taking it for empty would lose a task line for good."""
    path, end = upto.path, upto.end
    if end is None:
        try:
            if not path.is_file():  # never a FIFO or a device from the payload
                return None
            with path.open("rb") as handle:
                size = handle.seek(0, 2)
                handle.seek(max(0, size - window))
                return handle.read(window), size
        except OSError:
            return None
    if end == 0:
        return b"", 0
    try:
        with path.open("rb") as handle:
            start = max(0, end - window)
            handle.seek(start)
            data = handle.read(end - start)
    except FileNotFoundError as exc:
        raise NotYet("the transcript is gone") from exc
    if len(data) < end - start:
        raise NotYet("the transcript became shorter")
    return data, end
