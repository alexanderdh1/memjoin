"""A transcript on its way from the PC that writes it to the server's copy (plan 0015, 5).

The lines travel with the PC's items: each item brings its session's file up to where it was
when that hook ran. So the server's copy only grows, and it never holds more than the hooks it
has stored had seen.

- **PC:** `Source` reads Claude Code's file and gives its lines cleaned (`redact_line`).
- **Server:** `append` cleans them again and keeps forgotten ones blank. The caller holds the
  transcripts lock.
- **The same file?** `known` names the newest entry the server has by Claude Code's own uuid,
  and the PC looks for it at that line. Not a fingerprint of the text: a newer memjoin may
  clean it differently, and a forgotten line has no uuid and is passed over.
"""

import json
import os
import re
from bisect import bisect_right
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from memjoin.core.blanking import blank_text
from memjoin.core.errors import InvalidOperation
from memjoin.core.transcript_end import TranscriptBehind
from memjoin.core.transcripts import redact_line
from memjoin.core.turn_waits import entry_time

_CHUNK = 1024 * 1024
_TAIL = 1024 * 1024  # where `known` and `last_written` look
_UUID = re.compile(r"[A-Za-z0-9-]{1,64}")


@dataclass(frozen=True)
class Known:
    """What the server has of a session's file: `lines` complete ones, of which line `at`
    (from 0) is the entry `uuid`; both None: no entry to compare."""

    lines: int
    at: int | None = None
    uuid: str | None = None


class Source:
    """Claude Code's file of one session, as it is now. Raises FileNotFoundError."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():  # never a FIFO or a device named by a payload
            raise FileNotFoundError(str(path))
        self._data = path.read_bytes()
        self.size = len(self._data)
        self._ends: list[int] = []  # where each complete line's text ends, its "\n" left out
        at = -1
        while (at := self._data.find(b"\n", at + 1)) >= 0:
            self._ends.append(at)
        tail = self._data[self._start(len(self._ends)) :]
        if _is_object(tail):  # the newline is still to come
            self._ends.append(len(self._data))

    def count(self, size: int) -> int:
        """How many lines were complete when the file had `size` bytes. One whose newline
        hadn't come counts if it is an object, as in `copy_transcript`."""
        found = bisect_right(self._ends, size)
        if found and self._ends[found - 1] == size and not _is_object(self._line(found - 1)):
            return found - 1
        return found

    def cleaned(self, first: int, end: int) -> list[str]:
        """The lines `first` up to `end` (from 0, `end` left out), as they may leave the PC."""
        return [_cleaned(self._line(index)) for index in range(first, min(end, len(self._ends)))]

    def matches(self, known: Known) -> bool:
        """Whether the server's copy is the start of this file."""
        if known.lines > len(self._ends):
            return False
        if known.at is None:
            return True
        return _uuid(self._line(known.at)) == known.uuid

    def _start(self, index: int) -> int:
        return self._ends[index - 1] + 1 if index else 0

    def _line(self, index: int) -> bytes:
        return self._data[self._start(index) : self._ends[index]]


def known(path: Path) -> Known:
    """What is in the server's copy."""
    lines, tail = 0, b""
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                lines += chunk.count(b"\n")
                tail = (tail + chunk)[-_TAIL:]
    except FileNotFoundError:
        return Known(0)
    for back, line in enumerate(reversed(tail.split(b"\n")[:-1]), 1):
        uuid = _uuid(line)
        if uuid is not None:
            return Known(lines, lines - back, uuid)
    return Known(lines)


def append(
    path: Path,
    first: int,
    lines: Sequence[str],
    *,
    blank: Collection[int] = (),
    blank_uuids: Collection[str] = (),
) -> int:
    """Add the PC's `lines`, the first of which is number `first` (from 0) of its file; what is
    here already is skipped, and a file is made even for none. Returns the lines here now.
    `blank`, `blank_uuids`: as in `copy_transcript`, numbers counted from the file's start."""
    if first < 0 or any("\n" in line for line in lines):
        raise InvalidOperation("a transcript line is one line, numbered from 0")
    have, size = complete(path)
    if first > have:
        raise TranscriptBehind(have, first)
    new = lines[have - first :]
    if not new and size is not None:
        return have
    data = b"".join(redact_line(line).encode("utf-8", errors="replace") + b"\n" for line in new)
    here = [number - have for number in blank if number >= have]
    data, _ = blank_text(data, lines=here, uuids=blank_uuids)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("r+b" if size is not None else "wb") as handle:
        handle.truncate(size or 0)  # half a line, left by a crash
        handle.seek(0, os.SEEK_END)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())  # the database must not outlive what it was told is here
    return have + len(new)


def last_written(path: Path) -> datetime | None:
    """When the copy's newest line was written: its own time, since the file's is when the
    line arrived here. None: no file, or no line with a time near its end."""
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, handle.seek(0, os.SEEK_END) - _TAIL))
            tail = handle.read()
    except FileNotFoundError:
        return None
    for line in reversed(tail.split(b"\n")[:-1]):
        at = _time(line)
        if at is not None:
            return at
    return None


def complete(path: Path) -> tuple[int, int | None]:
    """The complete lines, and the bytes they take; None: no file."""
    lines = size = read = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                lines += chunk.count(b"\n")
                if (last := chunk.rfind(b"\n")) >= 0:
                    size = read + last + 1
                read += len(chunk)
    except FileNotFoundError:
        return 0, None
    return lines, size


def _cleaned(raw: bytes) -> str:
    line = redact_line(raw.decode("utf-8", errors="replace").removesuffix("\r"))
    return line.encode("utf-8", errors="replace").decode("utf-8")


def _object(raw: bytes) -> dict[str, object] | None:
    try:  # decoded as in the copy: bytes that are no UTF-8 don't hide the entry
        entry = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError, RecursionError:
        return None
    return entry if isinstance(entry, dict) else None


def _is_object(raw: bytes) -> bool:
    return bool(raw.strip()) and _object(raw) is not None


def _uuid(raw: bytes) -> str | None:
    if b'"uuid"' not in raw:
        return None
    value = (_object(raw) or {}).get("uuid")
    return value if isinstance(value, str) and _UUID.fullmatch(value) else None


def _time(raw: bytes) -> datetime | None:
    at = entry_time(_object(raw) or {})
    return None if at is None else at.astimezone(UTC)
