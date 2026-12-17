"""Moving the whole memory to another machine, and back (plan 0015, slice 7b).

**There is never more than one live database.** The old one is marked as moved: its schema
number gets `db.MOVED` added, which every hook, command and older memjoin refuses. The mark is
set in a write transaction, and each later write transaction sees it (`db.check_live`). So what
was stored before it is in the copy, and nothing is stored after it.

The copy is a folder with `memory.db` and `transcripts/`, made under the transcripts lock and
given its name only when it is whole. What isn't in it: `config.toml`, the logs, and the older
copies in `backups/`.

Not guarded: a backup from before the move that is restored on the old machine. It has no mark.
"""

import contextlib
import os
import re
import shutil
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from memjoin.core.backups import BackupLock, backup_lock
from memjoin.core.clock import Clock, format_instant
from memjoin.core.db import MOVED, check_live
from memjoin.core.errors import InvalidOperation, MovedError
from memjoin.core.forget_flow import pending
from memjoin.core.migrate import schema_version
from memjoin.core.paths import COPY_FOR, DB_NAME, MOVED_TO
from memjoin.core.queue import LEASE
from memjoin.core.transcripts import TRANSCRIPT_LOCK

ACTIVE = timedelta(minutes=30)  # a session heard from since then may still be going
TRANSCRIPTS = "transcripts"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,120}")
_ROOM = 1.1  # the copy needs about the size of what is copied


@dataclass(frozen=True)
class Copied:
    sessions: int
    transcripts: int


def moved_to(home: Path) -> str | None:
    """Where the memory went, for a message; None: not known."""
    try:
        name = (home / MOVED_TO).read_text(encoding="utf-8").strip()
    except OSError, UnicodeDecodeError:
        return None
    return name if _NAME.fullmatch(name) else None


def active(conn: sqlite3.Connection, clock: Clock) -> bool:
    """Whether one of this machine's own sessions was heard from a short while ago and hasn't
    ended: what it does next would be stored nowhere."""
    since = format_instant(clock.now() - ACTIVE)
    row = conn.execute(
        "SELECT 1 FROM sessions s WHERE s.ended_at IS NULL AND s.device_id IS NULL AND "
        "(s.started_at >= ? OR EXISTS (SELECT 1 FROM time_events t "
        "WHERE t.session_id = s.id AND t.at >= ?)) LIMIT 1",
        (since, since),
    ).fetchone()
    return row is not None


def retire(conn: sqlite3.Connection, home: Path, to: str, folder: Path, clock: Clock) -> Copied:
    """Copy the memory to the new `folder` and mark it as moved here. If the copy fails, the
    mark is taken back. Raises `InvalidOperation`, `BackupBusyError` and what files raise."""
    if not _NAME.fullmatch(to):
        raise InvalidOperation("the new place's name is letters, digits and . _ @ -")
    part = folder.with_name(folder.name + ".part")
    if os.path.lexists(folder):
        raise InvalidOperation(f"{folder} exists already")
    if os.path.lexists(part):
        raise InvalidOperation(f"{part} is left by a try that was cut off: delete it first")
    if not folder.parent.is_dir():
        raise InvalidOperation(f"{folder.parent} is not a folder")
    check_live(conn)
    with backup_lock(home / TRANSCRIPT_LOCK) as lock:
        if pending(home) is not None:
            raise InvalidOperation("an unfinished forget is waiting: run `memjoin forget --finish`")
        files = _files(home / TRANSCRIPTS)
        size = sum(path.stat().st_size for path in [home / DB_NAME, *files])
        if shutil.disk_usage(folder.parent).free < size * _ROOM:
            raise InvalidOperation(f"there is too little room in {folder.parent}")
        (home / MOVED_TO).write_text(to + "\n", encoding="utf-8")
        try:
            _mark(conn, clock)
            part.mkdir(mode=0o700)
            sessions = _copy_database(conn, part / DB_NAME)
            _copy_files(files, part / TRANSCRIPTS, lock)
            (part / COPY_FOR).write_text(to + "\n", encoding="utf-8")
            part.rename(folder)
        except BaseException as exc:
            shutil.rmtree(part, ignore_errors=True)  # made here: it wasn't there before
            try:
                come_back(conn, home)
            except sqlite3.Error, OSError:
                raise InvalidOperation(
                    f"the copy failed ({type(exc).__name__}), and this memory is still marked as "
                    "moved: run `memjoin retire --undo --yes`"
                ) from exc
            raise
    return Copied(sessions, len(files))


def _mark(conn: sqlite3.Connection, clock: Clock) -> None:
    with _writing(conn):
        check_live(conn)
        cutoff = format_instant(clock.now() - LEASE)
        run = conn.execute(
            "SELECT id FROM consolidation_runs WHERE status = 'running' AND started_at >= ?",
            (cutoff,),
        ).fetchone()
        if run is not None:
            raise InvalidOperation(f"consolidation run r{run[0]} is running; wait for it")
        if active(conn, clock):
            raise InvalidOperation("a Claude Code session is open; close every one first")
        conn.execute(f"PRAGMA user_version = {MOVED + schema_version(conn):d}")


def come_back(conn: sqlite3.Connection, home: Path) -> bool:
    """Take the mark away; False when there is none."""
    with _writing(conn):
        marked = schema_version(conn)
        if marked >= MOVED:
            conn.execute(f"PRAGMA user_version = {marked - MOVED:d}")
    (home / MOVED_TO).unlink(missing_ok=True)
    return marked >= MOVED


@contextlib.contextmanager
def _writing(conn: sqlite3.Connection) -> Iterator[None]:
    """A write transaction that the mark doesn't stop."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _copy_database(conn: sqlite3.Connection, target: Path) -> int:
    """The marked database without its mark; how many sessions it has."""
    conn.execute("VACUUM INTO ?", (str(target),))
    with closing(sqlite3.connect(target, autocommit=True)) as copy:
        version = copy.execute("PRAGMA user_version").fetchone()[0]
        copy.execute(f"PRAGMA user_version = {version - MOVED:d}")
        _whole(copy)
        sessions = int(copy.execute("SELECT count(*) FROM sessions").fetchone()[0])
    _private(target)
    return sessions


def _whole(conn: sqlite3.Connection) -> None:
    if [row[0] for row in conn.execute("PRAGMA integrity_check")] != ["ok"]:
        raise sqlite3.DatabaseError("the copy is damaged")


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*.jsonl") if p.is_file()) if folder.is_dir() else []


def _copy_files(files: list[Path], target: Path, lock: BackupLock | None = None) -> None:
    target.mkdir(mode=0o700)
    for path in files:
        if lock is not None:
            lock.refresh()  # a long copy isn't a dead one
        shutil.copy2(path, target / path.name)
        _private(target / path.name)


def _private(path: Path) -> None:
    if sys.platform != "win32":
        path.chmod(0o600)


# --- back to a PC ---


@dataclass(frozen=True)
class Home:
    sessions: int
    transcripts: int
    aside: tuple[str, ...]  # what lay here before, under its new name


def bring_home(home: Path, folder: Path, outbox: str, answered: int, day: date) -> Home:
    """Put the copy that `retire` made on the server in this PC's data folder. `outbox`: this
    PC's id there, and `answered` its newest item that the server had taken. What lies here is
    put aside, never deleted. Run again after a crash, it starts over."""
    source = folder / DB_NAME
    made = [source.is_file(), (folder / COPY_FOR).is_file(), (folder / TRANSCRIPTS).is_dir()]
    if not all(made):  # a copy made by hand would leave the server's memory live too
        raise InvalidOperation(f"{folder} is not a folder that `memjoin retire` made")
    new, files = home / f"{DB_NAME}.new", home / f"{TRANSCRIPTS}.new"
    new.unlink(missing_ok=True)  # both left by a crash here
    if files.exists():
        shutil.rmtree(files)
    shutil.copyfile(source, new)
    _private(new)
    with closing(sqlite3.connect(new, autocommit=True)) as conn:
        if conn.execute("PRAGMA user_version").fetchone()[0] >= MOVED:
            raise MovedError
        _whole(conn)
        row = conn.execute(
            "SELECT name, last_seq FROM devices WHERE uuid = ?", (outbox,)
        ).fetchone()
        if row is None or row[1] < answered:
            raise InvalidOperation("the copy is older than this PC's last contact with the server")
        # its sessions are this machine's own again: their files are read where they lie
        conn.execute(
            "UPDATE sessions SET device_id = NULL "
            "WHERE device_id IN (SELECT id FROM devices WHERE name = ?)",
            (row[0],),
        )
        sessions = int(conn.execute("SELECT count(*) FROM sessions").fetchone()[0])
    found = _files(folder / TRANSCRIPTS)
    _copy_files(found, files)
    aside = _put_aside(home, day)
    files.rename(home / TRANSCRIPTS)
    new.rename(home / DB_NAME)
    return Home(sessions, len(found), aside)


def _put_aside(home: Path, day: date) -> tuple[str, ...]:
    """The memory that lay here before the move, under a name that says so."""
    old = home / DB_NAME
    if old.is_file():
        with closing(sqlite3.connect(old, autocommit=True)) as conn:
            busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
        if busy:  # its newest changes are in a second file
            raise InvalidOperation(f"{old} is in use; close every Claude Code session first")
    aside = []
    for name in (TRANSCRIPTS, DB_NAME):
        path = home / name
        if path.exists():
            stem, dot, end = name.partition(".")
            names = (
                f"{stem}-before-server-{day.isoformat()}{extra}{dot}{end}"
                for extra in ["", *(f"-{n}" for n in range(2, 1000))]
            )
            target = next(home / n for n in names if not (home / n).exists())
            path.rename(target)
            aside.append(target.name)
    return tuple(aside)
