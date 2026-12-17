"""Where a hook's steps leave what doesn't belong in the database (plan 0015, slice 2b).

- `Local`: this machine's own hook. Logs, notice files and the sweep's stamp are written at
  once, and the transcript is the file the hook names.
- `OnServer`: another PC's hook, applied here as one item. The item may still be undone, so
  everything is collected: failed steps and notices go back to the PC in the item's answer,
  and `write_logs` is called once the item is stored. There is no notice file, and the PC's
  row (`devices.swept_at`) stands in for the stamp.

Stdlib and `memjoin.core` only.
"""

import contextlib
import sqlite3
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from memjoin.adapters.cli.common import log_error
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import swallowed
from memjoin.core.devices import Device
from memjoin.core.paths import (
    MARKER_LOG,
    SWEEP_STAMP,
    refused_end_file,
    refused_mode_file,
    untimed_turn_file,
)
from memjoin.core.sessions import Session, sweep_due
from memjoin.core.transcript_end import Upto

Jobs = list[list[str]]


class Notice(StrEnum):
    """Told to Claude at the session's next prompt."""

    REFUSED_END = "refused-end"
    REFUSED_MODE = "refused-mode"
    UNTIMED = "untimed"


_FILES = {
    Notice.REFUSED_END: refused_end_file,
    Notice.REFUSED_MODE: refused_mode_file,
    Notice.UNTIMED: untimed_turn_file,
}


class Place(Protocol):
    @property
    def device(self) -> int | None:
        """The PC whose hook this is; None: this machine's own."""

    @property
    def transcript(self) -> Upto | None:
        """With a `device`: the session's transcript here, as far as that PC had it."""

    def ends(self, ext_id: str) -> Mapping[str, int | None]:
        """Where `Tasks` stops reading each session's file."""

    def failed(self, event: str, step: str, exc: BaseException) -> None:
        """A step failed and the others go on."""

    def notice(self, notice: Notice, session_id: int) -> None: ...

    def clear_notices(self, session_id: int) -> None: ...

    def marker_notes(self, notes: list[str]) -> None:
        """First words and lengths of marker segments, never their text."""

    def daily_sweep(self, ext_id: str) -> Jobs: ...


class Local:
    device: int | None = None
    transcript: Upto | None = None

    def __init__(self, home: Path, clock: FixedClock) -> None:
        self._home = home
        self._clock = clock

    def ends(self, ext_id: str) -> Mapping[str, int | None]:
        return {}

    def failed(self, event: str, step: str, exc: BaseException) -> None:
        log_error(self._home, self._clock.now(), event, step, exc)

    def notice(self, notice: Notice, session_id: int) -> None:
        """A file, because no table holds it and it lives for one turn."""
        path = _FILES[notice](self._home, session_id)
        with contextlib.suppress(OSError):  # costs only the notice
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")

    def clear_notices(self, session_id: int) -> None:
        clear_notices(self._home, session_id)

    def marker_notes(self, notes: list[str]) -> None:
        write_marker_log(self._home, self._clock, notes)

    def daily_sweep(self, ext_id: str) -> Jobs:
        """The sweep's job when a day has passed: a session that never restarts still gets its
        backups, retention and unfinished `forget`. Stamps here too, so a second window's Stop
        in the moments before the job starts doesn't start another. A stamp that can't be read
        or written raises: the sweep couldn't repair it, and would run after every turn."""
        try:
            last = (self._home / SWEEP_STAMP).read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            last = None
        if not sweep_due(last, self._clock.now()):
            return []
        write_sweep_stamp(self._home, self._clock)
        return [["_sweep", ext_id]]


class OnServer:
    def __init__(
        self, conn: sqlite3.Connection, device: Device, transcript: Upto | None, at: datetime
    ) -> None:
        """`at`: when it happened there."""
        self.device: int | None = device.id
        self.transcript = transcript
        self._swept_at = device.swept_at
        self._at = at
        self._conn = conn
        self._failed: list[tuple[str, str, BaseException]] = []
        self._notices: list[Notice] = []
        self._notes: list[list[str]] = []
        self._swept: list[str] = []

    def ends(self, ext_id: str) -> Mapping[str, int | None]:
        return {ext_id: self.transcript.end if self.transcript is not None else None}

    def failed(self, event: str, step: str, exc: BaseException) -> None:
        """A temporary error undoes the whole item instead, and the PC sends it again."""
        swallowed(self._conn, exc)
        self._failed.append((event, step, exc))

    def notice(self, notice: Notice, session_id: int) -> None:
        if notice not in self._notices:
            self._notices.append(notice)

    def clear_notices(self, session_id: int) -> None:
        """The PC holds them, and clears them at its own SessionEnd."""

    def marker_notes(self, notes: list[str]) -> None:
        if notes:
            self._notes.append(notes)

    def daily_sweep(self, ext_id: str) -> Jobs:
        """The same rule as on one machine, for this PC's sessions."""
        last = None if self._swept_at is None else format_instant(self._swept_at)
        return [["_sweep", ext_id]] if sweep_due(last, self._at) else []

    def swept(self, session: Session) -> None:
        """A session that was left open has ended: the PC forgets its notices."""
        self._swept.append(session.ext_id)

    def result(self) -> dict[str, object]:
        """The item's answer: names of steps, error types, notices and session ids, no text."""
        found: dict[str, object] = {}
        if self._failed:
            found["errors"] = [[step, type(exc).__name__] for _, step, exc in self._failed]
        if self._notices:
            found["notices"] = [str(notice) for notice in self._notices]
        if self._swept:
            found["swept"] = self._swept
        return found

    def write_logs(self, home: Path, clock: FixedClock) -> None:
        """After the commit. A crash before it loses these lines, not the answer."""
        for event, step, exc in self._failed:
            log_error(home, clock.now(), event, step, exc)
        for notes in self._notes:
            write_marker_log(home, clock, notes)


def clear(path: Path) -> None:
    """A notice that Claude has been told."""
    with contextlib.suppress(OSError):  # at worst the notice shows once more
        path.unlink(missing_ok=True)


def clear_notices(home: Path, session_id: int) -> None:
    """The one-turn notices of a session that has no next prompt (ended, swept)."""
    for file in _FILES.values():
        clear(file(home, session_id))


def write_marker_log(home: Path, clock: FixedClock, notes: list[str]) -> None:
    """One `logs/markers.log` line of first words and lengths (never a segment's text)."""
    if not notes:
        return
    try:
        path = home / MARKER_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as f:
            f.write(f"{format_instant(clock.now())} {'; '.join(notes)}\n")
    except OSError:
        pass  # a log that can't be written must not undo what was applied


def write_sweep_stamp(home: Path, clock: FixedClock) -> None:
    path = home / SWEEP_STAMP
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_instant(clock.now()), encoding="utf-8", newline="")
