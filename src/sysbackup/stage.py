"""The consistent copy of one set: `staging/<set>/`, made fresh before each run.

A file that starts with SQLite's 16-byte header is copied with SQLite's backup API from a
read-only connection, in one step: a snapshot that holds what its `-wal` holds, even while
another process writes. The copy is then checked with `PRAGMA quick_check`. A database is
never copied as raw bytes (a raw copy of a live database can be corrupt); one that can't be
copied fails its set. Its `-wal`, `-shm` and `-journal` companions are left out, since the
snapshot holds them. Every other regular file is copied as a file.

Links inside the folder (symlinks, Windows junctions) and special files are skipped, not
followed; the set's folder itself may be a link, since the user named it. A file that is gone
by the time it is copied is skipped. `exclude` names are matched at the top level only.

Known limit (probed 2026-11-28): reading a WAL database that has no `-shm` makes SQLite leave
an empty `-wal` and a `-shm` beside it, as the owner's next open would. The database file is
not changed. A rollback database with a hot `-journal` (its writer crashed) can't be read
read-only, so its set fails (`database-unreadable`) until the owner's program opens it again.
"""

import contextlib
import os
import shutil
import sqlite3
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from sysbackup.config import BackupSet

SQLITE_HEADER = b"SQLite format 3\x00"
ERRORS = (
    "not-a-folder",
    "database-locked",
    "database-broken",
    "database-unreadable",
    "copy-failed",
)
_COMPANIONS = ("-wal", "-shm", "-journal")
_BUSY = (5, 6)  # SQLITE_BUSY, SQLITE_LOCKED (primary codes)
_BROKEN = (11, 26)  # SQLITE_CORRUPT, SQLITE_NOTADB
_FULL = 13  # SQLITE_FULL: the staging disk, not the database


@dataclass(frozen=True)
class StageResult:
    status: Literal["ok", "missing", "failed"]
    error: str | None  # one of ERRORS; never a file name
    files: int  # plain files copied
    databases: int  # databases copied through the backup API
    skipped: int  # links, special files, files gone before their copy


class _Failed(Exception):
    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.error = error


class _Deadline(Exception):
    pass


@dataclass
class _Counts:
    files: int = 0
    databases: int = 0
    skipped: int = 0
    _headers: dict[Path, bool] = field(default_factory=dict)


def stage(
    backup_set: BackupSet, staging: Path, *, retry_after: float = 1.0, lock_deadline: float = 10.0
) -> StageResult:
    """Copy the set's folder into `staging/<name>/`, replacing what was there. A locked
    database is tried again once after `retry_after` seconds; each try gives up after
    `lock_deadline` seconds of waiting for the lock."""
    source, target = backup_set.path, staging / backup_set.name
    try:
        remove_tree(target)
    except OSError:
        return StageResult("failed", "copy-failed", 0, 0, 0)
    if not source.exists():
        return StageResult("missing", None, 0, 0, 0)
    if not source.is_dir():
        return StageResult("failed", "not-a-folder", 0, 0, 0)
    counts = _Counts()
    try:
        target.mkdir(parents=True)
        _copy_folder(
            source, target, frozenset(backup_set.exclude), counts, retry_after, lock_deadline
        )
    except _Failed as exc:
        error = exc.error
    except OSError:
        error = "copy-failed"
    except BaseException:
        with contextlib.suppress(OSError):
            remove_tree(target)  # never a half copy left to back up
        raise
    else:
        return StageResult("ok", None, counts.files, counts.databases, counts.skipped)
    with contextlib.suppress(OSError):
        remove_tree(target)  # if this fails, the next run's first removal reports it
    return StageResult("failed", error, counts.files, counts.databases, counts.skipped)


def remove_tree(folder: Path) -> None:
    if folder.is_symlink() or folder.is_file():
        _writable_then(os.unlink, str(folder))
    elif folder.exists():
        shutil.rmtree(folder, onexc=_retry_writable)


def _writable_then(func: Callable[[str], object], path: str) -> None:
    try:
        func(path)
    except PermissionError as exc:
        _retry_writable(func, path, exc)


def _retry_writable(func: Callable[[str], object], path: str, exc: BaseException) -> None:
    """A copied read-only file (copy2 keeps the bit) can't be deleted on Windows: clear the
    bit and try once more."""
    if not isinstance(exc, PermissionError):
        raise exc
    Path(path).chmod(stat.S_IWRITE | stat.S_IREAD)
    func(path)


def _copy_folder(
    source: Path,
    target: Path,
    exclude: frozenset[str],
    counts: _Counts,
    retry_after: float,
    lock_deadline: float,
) -> None:
    with os.scandir(source) as listing:
        entries = sorted(listing, key=lambda e: e.name)
    for entry in entries:
        if entry.name in exclude:
            continue
        path = Path(entry.path)
        if entry.is_symlink() or entry.is_junction():
            counts.skipped += 1
        elif entry.is_dir(follow_symlinks=False):
            (target / entry.name).mkdir()
            _copy_folder(path, target / entry.name, frozenset(), counts, retry_after, lock_deadline)
        elif not entry.is_file(follow_symlinks=False):
            counts.skipped += 1  # a pipe, socket or device
        elif _is_companion(path, counts):
            continue
        else:
            try:
                if _is_database(path, counts):
                    _copy_database(path, target / entry.name, retry_after, lock_deadline)
                    counts.databases += 1
                else:
                    shutil.copy2(path, target / entry.name)
                    counts.files += 1
            except FileNotFoundError:
                counts.skipped += 1  # gone since the listing


def _is_database(path: Path, counts: _Counts) -> bool:
    if path not in counts._headers:
        with path.open("rb") as file:
            counts._headers[path] = file.read(len(SQLITE_HEADER)) == SQLITE_HEADER
    return counts._headers[path]


def _is_companion(path: Path, counts: _Counts) -> bool:
    """`x-wal`, `x-shm` or `x-journal` next to a database `x`; decided by name and the main
    file's header, so a locked `-shm` is never opened."""
    for suffix in _COMPANIONS:
        if path.name.endswith(suffix) and len(path.name) > len(suffix):
            main = path.with_name(path.name[: -len(suffix)])
            try:
                return main.is_file() and not main.is_symlink() and _is_database(main, counts)
            except FileNotFoundError:
                return False
    return False


def _copy_database(source: Path, target: Path, retry_after: float, lock_deadline: float) -> None:
    for attempt in (1, 2):
        target.unlink(missing_ok=True)
        try:
            _backup(source, target, lock_deadline)
            return
        except _Deadline:
            error = "database-locked"
        except sqlite3.Error as exc:
            code = getattr(exc, "sqlite_errorcode", None)
            primary = code & 0xFF if isinstance(code, int) else None
            if primary in _BROKEN:
                raise _Failed("database-broken") from None
            if primary == _FULL:
                raise _Failed("copy-failed") from None
            if primary not in _BUSY:
                raise _Failed("database-unreadable") from None
            error = "database-locked"
        target.unlink(missing_ok=True)
        if attempt == 1:
            time.sleep(retry_after)
    raise _Failed(error)


def _backup(source: Path, target: Path, lock_deadline: float) -> None:
    """One step under a read lock. Python's `backup` waits on a busy source for ever, so the
    progress callback gives up at the deadline."""
    give_up = time.monotonic() + lock_deadline

    def progress(status: int, remaining: int, total: int) -> None:
        if time.monotonic() > give_up:
            raise _Deadline

    uri = f"{source.absolute().as_uri()}?mode=ro"
    wait = min(lock_deadline, 1.0)
    with (
        contextlib.closing(sqlite3.connect(uri, uri=True, timeout=wait)) as src,
        contextlib.closing(sqlite3.connect(target)) as dst,
    ):
        src.backup(dst, progress=progress, sleep=0.05)
        if dst.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise _Failed("database-broken")
