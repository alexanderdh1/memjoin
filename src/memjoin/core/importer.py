"""`memjoin import` (design chunk 10, "Setup and cold start"): queue the sessions Claude Code
still keeps on disk (docs/research/import.md).

- **Scan:** `<projects>/<folder>/<uuid>.jsonl`, one level deep: subagent folders, orphaned and
  superseded files are not sessions. The id is the file name (what the hooks see); `cwd` is
  the first entry's that has one (folder names are lossy); start and end are the earliest and
  latest zoned `timestamp`, in whole seconds. A file without both is `unusable`.
- **Run:** each found session lands in exactly one counter, in this order: `known` (a row
  exists: never touched), `active` (last entry under `ACTIVE` ago: maybe still open, import
  again later), `excluded` (exclude list: no row, no copy), `filtered` (`since`, a local date
  on the end; `project`), else it is copied (redacted, like the hooks) and queued as an
  `imported` session.
- Each session commits on its own, so a failure leaves the ones before it queued and a rerun
  finishes the rest. A hook that logs the session between the copy and the insert wins: the
  session counts as `known`, and the copy is the same source's, redacted.
- `tokens` estimates the batch text of the queued sessions with the batch builder's own
  rendering; the memory block and the pre-filter's skips are not counted.
"""

import json
import math
import re
import sqlite3
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Literal

from memjoin.core.backups import BackupBusyError, backup_lock
from memjoin.core.batch import BatchBuilder
from memjoin.core.clock import Clock, format_instant, local_date, parse_instant
from memjoin.core.errors import InvalidOperation
from memjoin.core.paths import path_within
from memjoin.core.sessions import ORPHAN_IDLE, Session, Sessions
from memjoin.core.tokens import TokenCounter
from memjoin.core.transcripts import TRANSCRIPT_LOCK, copy_transcript

ACTIVE = ORPHAN_IDLE
LOCK_WAIT_S = 10.0  # how long an import waits for a running forget's transcripts lock
LOCK_POLL_S = 0.1
_SESSION_FILE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.jsonl", re.IGNORECASE
)


@dataclass(frozen=True)
class Found:
    ext_id: str
    path: Path
    cwd: str
    started_at: datetime
    ended_at: datetime


@dataclass(frozen=True)
class ImportResult:
    queued: list[Session]
    known: int
    active: int
    excluded: int
    filtered: int
    unusable: int
    tokens: int


def scan(projects: Path) -> tuple[list[Found], int]:
    """The usable sessions under `projects`, oldest end first, and how many files weren't.

    A missing `projects` folder raises FileNotFoundError."""
    found: list[Found] = []
    unusable = 0
    for folder in sorted(projects.iterdir()):
        if not folder.is_dir():
            continue
        try:
            paths = sorted(folder.iterdir())
        except OSError:  # a folder that can't be listed is one unusable, not the end (A6.8)
            unusable += 1
            continue
        for path in paths:
            if not (_SESSION_FILE.fullmatch(path.name) and path.is_file()):
                continue
            session = _read(path)
            if session is None:
                unusable += 1
            else:
                found.append(session)
    found.sort(key=lambda f: (f.ended_at, f.ext_id))
    return found, unusable


def _read(path: Path) -> Found | None:
    try:
        return _read_lines(path)
    except OSError:
        return None


def _read_lines(path: Path) -> Found | None:
    """Streams the file: transcripts can be tens of MB."""
    cwd: str | None = None
    first: datetime | None = None
    last: datetime | None = None
    with path.open("rb") as handle:
        for raw in handle:  # split on b"\n" only, like the copier
            try:
                entry = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError, RecursionError:
                continue
            if not isinstance(entry, dict):
                continue
            if cwd is None and _usable_folder(entry.get("cwd")):
                cwd = entry["cwd"]
            instant = _instant(entry.get("timestamp"))
            if instant is not None:
                first = instant if first is None else min(first, instant)
                last = instant if last is None else max(last, instant)
    if cwd is None or first is None or last is None:
        return None
    return Found(path.stem, path, cwd, first, last)


def _instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    try:
        instant = parse_instant(format_instant(parsed))  # whole seconds, UTC
    except OverflowError:  # year 1 at +01:00 has no UTC: no time, like a bad one (A6.8)
        return None
    # A time the OS can't put on a local calendar (before 1970 on Windows, near year 1 or
    # 9999 in some zone) made `import` die after queuing and the row break the card: no real
    # transcript has one (wave 2, A6.R1).
    return instant if _EARLIEST <= instant <= _LATEST else None


_EARLIEST = datetime(1970, 1, 2, tzinfo=UTC)
_LATEST = datetime(9998, 12, 31, tzinfo=UTC)


def _usable_folder(value: object) -> bool:
    """Text that SQLite can store: a lone surrogate raised on every run (wave 2, A6.R1)."""
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


class Importer:
    def __init__(
        self,
        conn: sqlite3.Connection,
        clock: Clock,
        transcripts: Path,
        zone: tzinfo | None = None,  # None: the OS zone
        counter: TokenCounter | None = None,
        *,
        lock_wait_s: float | None = None,  # None: LOCK_WAIT_S
        sleep: Callable[[float], None] | None = None,  # None: time.sleep
    ) -> None:
        self._conn = conn
        self._clock = clock
        self._transcripts = transcripts
        self._lock_wait_s = LOCK_WAIT_S if lock_wait_s is None else lock_wait_s
        self._sleep = sleep or time.sleep
        self._zone = zone
        self._sessions = Sessions(conn, clock, zone)
        self._batches = BatchBuilder(conn, clock, transcripts, zone, counter)

    def run(
        self,
        projects: Path,
        *,
        exclude: Sequence[str],
        since: date | None = None,
        project: str | None = None,
        active: timedelta = ACTIVE,
    ) -> ImportResult:
        """Queue the new sessions under `projects`. See the module rules."""
        found, unusable = scan(projects)
        roots = [root for root in exclude if root.strip()]
        now = self._clock.now()
        counts = {"known": 0, "active": 0, "excluded": 0, "filtered": 0}
        queued: list[Session] = []
        for session in found:
            if self._known(session.ext_id):
                counts["known"] += 1
            elif now - session.ended_at < active:
                counts["active"] += 1
            elif any(path_within(session.cwd, root) for root in roots):
                counts["excluded"] += 1
            elif (since is not None and local_date(session.ended_at, self._zone) < since) or (
                project is not None and not path_within(session.cwd, project)
            ):
                counts["filtered"] += 1
            else:
                with self._transcripts_lock():
                    # under the lock `forget` holds while it blanks, as the hook's copy:
                    # beside a forget an import put the blanked lines back (wave 2, A1.10)
                    imported = self._import(session)
                if imported is None:
                    unusable += 1
                elif imported is False:
                    counts["known"] += 1  # a hook logged it meanwhile
                else:
                    queued.append(imported)
        tokens = sum(self._batches.session_tokens(session) for session in queued)
        return ImportResult(queued, unusable=unusable, tokens=tokens, **counts)

    def _import(self, session: Found) -> Session | Literal[False] | None:
        """Copy and record one session: the session, False when a hook logged it meanwhile,
        None when the copy failed. Forgotten entries are read here, under the lock."""
        copied = copy_transcript(
            session.path,
            self._transcripts,
            session.ext_id,
            blank_uuids=self._sessions.forgotten_entries(),
        )
        if copied.status != "copied":
            return None
        try:
            return self._sessions.imported(
                session.ext_id,
                cwd=session.cwd,
                started_at=session.started_at,
                ended_at=session.ended_at,
                transcript_src=str(session.path),
            )
        except InvalidOperation:
            return False

    def _transcripts_lock(self) -> ExitStack:
        """The transcripts lock, taken (waiting up to `lock_wait_s`) before the body runs;
        then BackupBusyError: a forget is running, the import stops, what it queued stays."""
        tries = 1 + max(0, math.ceil(self._lock_wait_s / LOCK_POLL_S))
        for attempt in range(tries):
            held = ExitStack()
            try:
                held.enter_context(backup_lock(self._transcripts.parent / TRANSCRIPT_LOCK))
                return held
            except BackupBusyError:
                if attempt == tries - 1:
                    raise
                self._sleep(LOCK_POLL_S)
        raise AssertionError("unreachable")  # the last try raises

    def _known(self, ext_id: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
        return row is not None
