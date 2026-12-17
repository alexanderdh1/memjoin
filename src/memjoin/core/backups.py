"""Rotating database backups (design chunk 10, "Backups").

One copy per local day the database changed, `backups/memory-YYYY-MM-DD.db`, made with
`VACUUM INTO` (a consistent, compacted copy without deleted content) into a temp file and then
renamed. Kept: the 7 newest copies plus the newest copy of each of the 4 newest ISO weeks that
have one. Pre-migration copies (`memory-v<N>-….db`, `migrate._backup`) and every other name are
never touched.

- **Changed** compares file times only (never the clock): the database or its `-wal` newer than
  the newest copy. A change in the same clock tick as the copy waits for the next write, and a
  change after today's copy waits for tomorrow (one copy per day).
- A copy dated in the future counts like any other copy.
- **The lock** (`backups/.lock`) is shared with `forget`, which must not race a new copy that
  still holds a forgotten record. A lock untouched for `STALE_AFTER_S` is stale; long holders
  call `refresh()`.
"""

import contextlib
import os
import re
import secrets
import sqlite3
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import date, tzinfo
from pathlib import Path
from typing import Literal

from memjoin.core.clock import Clock, local_date
from memjoin.core.errors import StorageError

DAILY = 7
WEEKLY = 4
STALE_AFTER_S = 600
LOCK_NAME = ".lock"
_COPY = re.compile(r"memory-(\d{4}-\d{2}-\d{2})\.db")

Status = Literal["made", "unchanged", "exists", "busy", "no-file"]


@dataclass(frozen=True)
class RotateResult:
    status: Status
    path: Path | None = None
    pruned: tuple[str, ...] = ()


class BackupBusyError(Exception):
    """Another process holds the backup lock."""


def keep(days: Iterable[date]) -> set[date]:
    """The copies to keep: the 7 newest days, plus each of the 4 newest ISO weeks' newest day."""
    unique = sorted(set(days), reverse=True)
    kept = set(unique[:DAILY])
    newest_per_week: dict[tuple[int, int], date] = {}
    for day in unique:  # newest first, so the first day seen per week is its newest
        newest_per_week.setdefault(day.isocalendar()[:2], day)
    for week in sorted(newest_per_week, reverse=True)[:WEEKLY]:
        kept.add(newest_per_week[week])
    return kept


class BackupLock:
    def __init__(self, path: Path, nonce: str) -> None:
        self.path = path
        self.nonce = nonce

    def held(self) -> bool:
        """The lock file is still ours (not taken over after going stale)."""
        try:
            return self.path.read_text(encoding="utf-8").split()[0] == self.nonce
        except OSError, IndexError:
            return False

    def refresh(self) -> None:
        """Mark the lock as alive (a holder that runs longer than `STALE_AFTER_S`)."""
        os.utime(self.path)


_TRIES, _TRY_S = 10, 0.02  # for a lock file that is just going


@contextlib.contextmanager
def backup_lock(backup_dir: Path) -> Iterator[BackupLock]:
    """Hold `backups/.lock`, or raise `BackupBusyError`. A stale lock is taken over atomically:
    only one process can rename it away, and the loser is busy. Release removes the file only
    while it still holds this holder's nonce."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    path = backup_dir / LOCK_NAME
    try:
        nonce = _create(path)
    except FileExistsError:
        try:
            stale = time.time() - _patiently(path.stat).st_mtime > STALE_AFTER_S
        except FileNotFoundError:
            stale = False  # released meanwhile; another process may be taking it
        if not stale:
            raise BackupBusyError(str(path)) from None
        aside = backup_dir / f"{LOCK_NAME}.stale-{os.getpid()}-{time.time_ns()}"
        try:
            path.rename(aside)
        except OSError:
            raise BackupBusyError(str(path)) from None
        aside.unlink(missing_ok=True)
        try:
            nonce = _create(path)
        except FileExistsError:
            raise BackupBusyError(str(path)) from None
    lock = BackupLock(path, nonce)
    try:
        yield lock
    finally:
        if lock.held():
            path.unlink(missing_ok=True)


def _patiently[T](use: Callable[[], T]) -> T:
    """Windows says "permission denied" of a file that another process is just deleting. A
    refusal that stays is raised."""
    left = _TRIES if sys.platform == "win32" else 1
    while True:
        try:
            return use()
        except PermissionError:
            left -= 1
            if not left:
                raise
            time.sleep(_TRY_S)


def _create(path: Path) -> str:
    nonce = secrets.token_hex(8)
    fd = _patiently(lambda: os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(f"{nonce} {os.getpid()} {time.time():.0f}\n")
    return nonce


def rotate(
    conn: sqlite3.Connection, backup_dir: Path, *, clock: Clock, zone: tzinfo | None
) -> RotateResult:
    """Make today's copy if the database changed since the newest one, then prune."""
    db = _main_file(conn)
    if db is None:
        return RotateResult("no-file")
    if conn.in_transaction:
        raise StorageError("a backup needs a connection with no open transaction")
    today = local_date(clock.now(), zone)
    try:
        with backup_lock(backup_dir):
            target = copy_file(backup_dir, today)
            if target.exists():
                return RotateResult("exists")
            copies = _copies(backup_dir)
            if copies and _changed_at(db) <= max(p.stat().st_mtime for p in copies.values()):
                return RotateResult("unchanged")
            _copy(conn, backup_dir, target, today)
            return RotateResult("made", target, _prune({**copies, today: target}))
    except BackupBusyError:
        return RotateResult("busy")


def _main_file(conn: sqlite3.Connection) -> Path | None:
    for row in conn.execute("PRAGMA database_list"):
        if row[1] == "main":
            return Path(row[2]) if row[2] else None
    return None


def _changed_at(db: Path) -> float:
    times = [db.stat().st_mtime]
    wal = db.with_name(db.name + "-wal")
    with contextlib.suppress(FileNotFoundError):
        times.append(wal.stat().st_mtime)
    return max(times)


def copy_file(backup_dir: Path, day: date) -> Path:
    """The rotating copy of `day` (it may not exist)."""
    return backup_dir / f"memory-{day.isoformat()}.db"


def copy_days(backup_dir: Path) -> list[date]:
    """The dates of the rotating copies in `backup_dir`, oldest first (pre-migration copies and
    other names left out); none when the folder is missing."""
    return sorted(_copies(backup_dir)) if backup_dir.is_dir() else []


def _copies(backup_dir: Path) -> dict[date, Path]:
    found: dict[date, Path] = {}
    for path in backup_dir.iterdir():
        match = _COPY.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        try:
            found[date.fromisoformat(match[1])] = path
        except ValueError:
            continue  # memory-2026-13-45.db: not ours
    return found


def _copy(conn: sqlite3.Connection, backup_dir: Path, target: Path, day: date) -> None:
    tmp = backup_dir / f".memory-{day.isoformat()}.tmp"
    tmp.unlink(missing_ok=True)  # left by a crash; VACUUM INTO needs a new file
    try:
        conn.execute("VACUUM INTO ?", (str(tmp),))
        plain = sqlite3.connect(tmp)
        try:
            # A plain rollback journal: opening a backup later makes no -wal/-shm files.
            plain.execute("PRAGMA journal_mode = DELETE")
        finally:
            plain.close()
        if sys.platform != "win32":
            tmp.chmod(0o600)  # the whole memory, sensitive records included
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def _prune(copies: dict[date, Path]) -> tuple[str, ...]:
    kept = keep(copies)
    removed = []
    for day, path in copies.items():
        if day in kept:
            continue
        try:
            path.unlink()
        except OSError:
            continue  # in use (Windows) or gone; retried at the next rotation
        removed.append(path.name)
    return tuple(sorted(removed))
