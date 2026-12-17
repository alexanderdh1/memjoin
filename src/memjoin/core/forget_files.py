"""`forget`'s file steps: the transcript scan (design chunk 10 "forget", step 1; chunk 2
"Forgotten lines stay blank"; slice 6 cycle 11a) and the backup scrub (step 2; cycle 11b,
`scrub_backups`, rules in its docstring).

Every copy in `transcripts/` loses each whole line that holds a forgotten text, under the
transcripts lock the caller holds (copies take the same lock, so none can put a line back
meanwhile). In this order:

1. **Scan** (read-only). A line matches when one JSON string value (keys never; fields are
   never joined, so nothing matches across two of them) contains an anchor, both normalised
   (NFKC, casefold, whitespace runs to one space). A line that doesn't parse is matched on its
   literal text (escapes aren't decoded). A line also matches by its entry `uuid` (a forgotten
   session's entries in a resumed or imported copy), and a forgotten session's lines without a
   uuid match byte for byte elsewhere. Anchors under `MIN_ANCHOR` characters are never scanned.
   Claude Code's own file of every session whose copy may lag (going, never copied, or copied
   before its end) is scanned too, read only: text not yet in any copy is recorded, so the copy
   made later blanks it (wave 2, A1.1). Those files are never written, and one not written
   since its copy is skipped. A live line is recorded by its entry uuid; only a line without
   one is recorded by number, which a rewritten live file could shift onto another line.
2. **Record first**, in one transaction: `forgotten_lines` for each matched line of a copy
   with a session row, `forgotten_entries` for each matched line's uuid and the forgotten
   session's entries. A crash after this still leaves every later copy blanking them again.
3. **Blank** the matched lines (the rest stays byte-identical), remove a forgotten session's
   own copy, and remove temp leftovers of crashed copies (they may hold the text).
4. **Verify:** each changed copy is read and scanned again; a match left is a StorageError.

The lock is checked before every file and step (`LockLostError` once it was taken over) and
refreshed after every file. Running it again changes nothing.

Known limits: a copy with no session row (an orphan) records no line numbers, so if a row
for it appears later (an import), its matched lines without a uuid come back; a line that
doesn't parse matches literally only, and so does JSON text nested as a string inside a value
(tool output) beyond the first decoding; a forgotten session's uuid-less line also blanks an
identical line in another copy (copies aren't the store of record, so this errs on the side
of forgetting).
"""

import json
import re
import sqlite3
import unicodedata
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from memjoin.core.blanking import BLANK, blank_lines
from memjoin.core.clock import Clock, parse_instant
from memjoin.core.db import check_live
from memjoin.core.errors import StorageError
from memjoin.core.forget import FORGETTABLE, MIN_ANCHOR, RemovalSet, delete, scrub_file
from memjoin.core.forks import Forks
from memjoin.core.transcripts import BLOB_LINE, copy_path, strip_blobs

_BLANK = BLANK.encode()
_TRANSCRIPTS = "transcripts lock"
_BACKUPS = "backup lock"
_MAX_UUID = 100  # forgotten_entries' CHECK


class LockLostError(StorageError):
    """The lock the caller holds was taken over (it went stale); nothing more is changed."""


class HeldLock(Protocol):
    def held(self) -> bool: ...

    def refresh(self) -> None: ...


@dataclass(frozen=True)
class TranscriptScrub:
    files: tuple[str, ...] = ()  # copies changed (names only)
    lines: int = 0  # lines blanked
    entries: int = 0  # entry uuids newly recorded
    removed_copy: bool = False  # the forgotten session's own copy
    orphans: int = 0  # changed copies with no session row
    live: int = 0  # Claude Code files with a match, recorded for the copies to come (A1.1)


@dataclass(frozen=True)
class _Hit:
    path: Path
    session_id: int | None
    lines: tuple[int, ...]
    uuids: frozenset[str]


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def blank_transcripts(
    conn: sqlite3.Connection, rs: RemovalSet, *, transcripts: Path, lock: HeldLock
) -> TranscriptScrub:
    """Blank what `rs` forgets in every copy; see the module rules. The caller holds
    `locks/transcripts` as `lock`."""
    anchors = tuple(sorted({a for a in map(normalise, rs.texts) if len(a) >= MIN_ANCHOR}))
    uuids = set(rs.entry_uuids)
    if not anchors and not uuids and rs.session is None:
        return TranscriptScrub()
    own = _own_copy(conn, rs.session, transcripts)
    exact: set[bytes] = set()
    # a fork's lines it shares with its parent are the parent's: they stay (owner,
    # 2026-11-13, A1.R5); reading the fork's files again put them back (A.R2.1)
    inherited = _inherited(conn, rs.session, transcripts)
    for source in (own, _source(conn, rs.session)):
        if source is not None and source.is_file():
            _check(lock, _TRANSCRIPTS)
            seen, loose = _entries(source.read_bytes())
            uuids |= seen - inherited
            exact |= loose
    hits = []
    copies = _copies(transcripts)
    for path in copies:
        if path == own:
            continue
        _check(lock, _TRANSCRIPTS)
        # a copy made before blobs were dropped: its payload lines carry other sessions'
        # text without a uuid, which nothing below can match (owner, 2026-11-13, A2.R3)
        strip_blobs(path)
        found = _matches(path.read_bytes(), anchors, uuids, exact)
        if found:
            hits.append(
                _Hit(
                    path,
                    _session_id(conn, path.stem),
                    tuple(i for i, _ in found),
                    frozenset(u for _, u in found if u is not None),
                )
            )
        lock.refresh()
    live_hits = []
    for session_id, source, copied in _unsettled_sources(conn, rs.session):
        _check(lock, _TRANSCRIPTS)
        try:
            fresh = source.is_file() and (copied is None or _written_after(source, copied))
            data = source.read_bytes() if fresh else b""
        except OSError:
            data = b""  # unreadable here, unreadable to a copy too
        found = _matches(data, anchors, uuids, exact)
        if found:
            # by entry uuid where the line has one: a line number is kept only without a uuid,
            # since a rewritten live file could put that number on another line of the copy
            lines = tuple(i for i, u in found if u is None)
            found_uuids = frozenset(u for _, u in found if u is not None)
            live_hits.append(_Hit(source, session_id, lines, found_uuids))
        lock.refresh()
    _check(lock, _TRANSCRIPTS)
    entries = _record(conn, hits + live_hits, uuids)
    blanked = 0
    for hit in hits:
        _check(lock, _TRANSCRIPTS)
        blanked += len(blank_lines(hit.path, lines=hit.lines))
        lock.refresh()
    removed = False
    if own is not None and own.is_file():
        _check(lock, _TRANSCRIPTS)
        own.unlink()
        removed = True
    _check(lock, _TRANSCRIPTS)
    _remove_leftovers(transcripts)
    for hit in hits:
        _check(lock, _TRANSCRIPTS)
        if _matches(hit.path.read_bytes(), anchors, uuids, exact):
            raise StorageError(f"{hit.path.name} still holds forgotten text after blanking")
    return TranscriptScrub(
        files=tuple(h.path.name for h in hits),
        lines=blanked,
        entries=entries,
        removed_copy=removed,
        orphans=sum(1 for h in hits if h.session_id is None),
        live=len(live_hits),
    )


def _check(lock: HeldLock, name: str) -> None:
    if not lock.held():
        raise LockLostError(f"the {name} was taken over; run `memjoin forget --finish`")


def _copies(transcripts: Path) -> list[Path]:
    if not transcripts.is_dir():
        return []
    return sorted(
        p
        for p in transcripts.iterdir()
        if p.suffix == ".jsonl" and not p.name.startswith(".") and p.is_file()
    )


def _remove_leftovers(transcripts: Path) -> None:
    if not transcripts.is_dir():
        return
    for p in transcripts.iterdir():
        if p.name.startswith(".") and p.name.endswith(".tmp") and p.is_file():
            p.unlink(missing_ok=True)


def _own_copy(conn: sqlite3.Connection, session: int | None, transcripts: Path) -> Path | None:
    if session is None:
        return None
    row = conn.execute("SELECT ext_id FROM sessions WHERE id = ?", (session,)).fetchone()
    if row is None:
        return None
    try:
        return copy_path(transcripts, row[0])
    except ValueError:
        return None


def _unsettled_sources(
    conn: sqlite3.Connection, skip: int | None
) -> list[tuple[int, Path, datetime | None]]:
    """Claude Code's own files of sessions whose copy may lag: going, never copied, or copied
    before their end (wave 2, A1.1), with when they were copied. Only read, never written:
    their matches are recorded, so the copy made later blanks them. Those of another PC are no
    files of this machine: that PC sends its lines first (`sending.bring_lines`)."""
    rows = conn.execute(
        "SELECT id, transcript_src, copied_at FROM sessions WHERE transcript_src IS NOT NULL "
        "AND device_id IS NULL AND forgotten_at IS NULL AND id IS NOT ? "
        "AND (ended_at IS NULL OR copied_at IS NULL OR copied_at < ended_at) ORDER BY id",
        (skip,),
    ).fetchall()
    return [(int(r[0]), Path(r[1]), None if r[2] is None else parse_instant(r[2])) for r in rows]


def _written_after(path: Path, copied: datetime) -> bool:
    """Whether the file changed since its copy; one not written since holds nothing new."""
    return datetime.fromtimestamp(path.stat().st_mtime, UTC) > copied


def _source(conn: sqlite3.Connection, session: int | None) -> Path | None:
    if session is None:
        return None
    row = conn.execute(
        "SELECT transcript_src FROM sessions WHERE id = ? AND device_id IS NULL", (session,)
    ).fetchone()
    return Path(row[0]) if row is not None and row[0] else None


def _session_id(conn: sqlite3.Connection, ext_id: str) -> int | None:
    row = conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
    return None if row is None else int(row[0])


def _lines(data: bytes) -> Iterator[tuple[int, bytes]]:
    """(0-based number, body without `\\r`) of every complete or partial line but blanks."""
    parts = data.split(b"\n")
    for index, part in enumerate(parts):
        if index == len(parts) - 1 and not part:
            break
        body = part.removesuffix(b"\r")
        if body and body != _BLANK:
            yield index, body


def _inherited(conn: sqlite3.Connection, session_id: int | None, transcripts: Path) -> set[str]:
    """The uuids of a forgotten fork's parent's copy (its stored parent, or the one the link
    rule finds now); empty for any other forget."""
    if session_id is None:
        return set()
    forks = Forks(conn, transcripts)
    parent = forks.parent_of(session_id)
    return set(forks.copy_uuids(parent)) if parent is not None else set()


def _entries(data: bytes) -> tuple[set[str], set[bytes]]:
    """A forgotten session's entry uuids, and its lines without one (matched byte for byte).
    A payload placeholder holds no text and is the same line in every copy, so it never
    matches (second re-hunt, A.R2.2)."""
    uuids, loose = set(), set()
    for _, body in _lines(data):
        uuid = _uuid(_parse(body))
        if uuid is None:
            if body != BLOB_LINE.encode():
                loose.add(body)
        else:
            uuids.add(uuid)
    return uuids, loose


def _matches(
    data: bytes, anchors: tuple[str, ...], uuids: Collection[str], exact: Collection[bytes]
) -> list[tuple[int, str | None]]:
    found = []
    for index, body in _lines(data):
        entry = _parse(body)
        uuid = _uuid(entry)
        if body in exact or (uuid is not None and uuid in uuids):
            found.append((index, uuid))
            continue
        if entry is None:
            texts: Iterator[str] = iter((body.decode("utf-8", errors="replace"),))
        else:
            texts = _strings(entry)
        if anchors and any(_holds(normalise(t), anchors) for t in texts):
            found.append((index, uuid))
    return found


def _holds(text: str, anchors: tuple[str, ...]) -> bool:
    return any(a in text for a in anchors)


def _parse(body: bytes) -> Any:
    try:
        return json.loads(body)
    except ValueError, RecursionError:  # UnicodeDecodeError is a ValueError
        return None


def _uuid(entry: Any) -> str | None:
    value = entry.get("uuid") if isinstance(entry, dict) else None
    return value if isinstance(value, str) else None


def _strings(entry: Any) -> Iterator[str]:
    stack = [entry]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def _record(conn: sqlite3.Connection, hits: list[_Hit], uuids: set[str]) -> int:
    """Write the tombstones in one transaction; the number of entry uuids newly recorded."""
    wanted = set(uuids)
    for hit in hits:
        wanted |= hit.uuids
    stored = sorted(u for u in wanted if 0 < len(u) <= _MAX_UUID)
    new = 0
    conn.execute("BEGIN IMMEDIATE")
    try:
        check_live(conn)
        for hit in hits:
            if hit.session_id is not None:
                conn.executemany(
                    "INSERT OR IGNORE INTO forgotten_lines (session_id, line) VALUES (?, ?)",
                    [(hit.session_id, line) for line in hit.lines],
                )
        for uuid in stored:
            cur = conn.execute(
                "INSERT OR IGNORE INTO forgotten_entries (entry_uuid) VALUES (?)", (uuid,)
            )
            new += cur.rowcount
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return new


# --- the backup scrub (step 2) ---------------------------------------------------------------

_SIBLINGS = ("-journal", "-wal", "-shm")
# A crashed rotation's temp copy (`backups._copy`) or a killed pre-migration copy
# (`migrate._backup`, `memory-vN-….db.tmp`; wave 2, A1.R3), and their siblings.
_LEFTOVER = re.compile(r"(?:\.memory-.+|memory-v[0-9]+-.+\.db)\.tmp(-journal|-wal|-shm)?")


@dataclass(frozen=True)
class BackupScrub:
    cleaned: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()  # couldn't be cleaned, so removed with its siblings
    failed: tuple[str, ...] = ()  # couldn't be cleaned or removed (on Windows: in use)


def scrub_backups(rs: RemovalSet, *, backups: Path, clock: Clock, lock: HeldLock) -> BackupScrub:
    """Remove what `rs` forgets from every backup (design chunk 10 "forget", step 2; owner
    decision 2). The caller holds `backups/.lock` as `lock` (checked before every file and
    step, refreshed after each file).

    Every regular `*.db` in `backups/` (not symlinks or folders), in name order: `delete` with
    `live=False` (an older schema skips what it lacks), `scrub_file` (VACUUM; its checkpoints
    empty a WAL), then a check that no forgettable row holds a removed uuid. The journal mode is
    never changed. A file that isn't a memjoin database (`user_version` 0 or no `facts`), any
    error, a busy scrub or a failed check: the file is closed and removed with its
    `-journal`/`-wal`/`-shm`; one that can't be removed is `failed`. Siblings left next to a
    cleaned copy are stale (a crash; nothing else opens backups while the lock is held) and are
    removed, as are rotation leftovers (`.memory-*.tmp` and their siblings). An empty set opens
    and removes nothing.

    Events and task spans go by id. A backup is a copy of this database and ids were never
    reused (nothing was deleted before migration 0009), so they match; an event left pointing
    at a removed record would be a new broken reference, which `delete` refuses (the file is
    then removed)."""
    if not (rs.uuids or rs.events or rs.session is not None):
        return BackupScrub()
    if not backups.is_dir():
        return BackupScrub()
    cleaned, deleted, failed = [], [], []
    for path in sorted(
        (p for p in backups.iterdir() if p.suffix == ".db" and not p.is_symlink() and p.is_file()),
        key=lambda p: p.name,
    ):
        _check(lock, _BACKUPS)
        if _clean(path, rs, clock) and _remove_siblings(path):
            cleaned.append(path.name)
        elif _remove(path):
            deleted.append(path.name)
        else:
            failed.append(path.name)
        lock.refresh()
    _check(lock, _BACKUPS)
    for p in sorted(backups.iterdir(), key=lambda p: p.name):
        if _LEFTOVER.fullmatch(p.name) and not p.is_symlink() and p.is_file():
            try:
                p.unlink(missing_ok=True)
            except OSError:
                failed.append(p.name)
    return BackupScrub(tuple(cleaned), tuple(deleted), tuple(failed))


def _clean(path: Path, rs: RemovalSet, clock: Clock) -> bool:
    """True when the copy no longer holds the set. The connection is always closed before
    returning (Windows can't remove an open file); a close that fails counts as not clean."""
    try:
        conn = sqlite3.connect(path, autocommit=True, timeout=0)
    except sqlite3.Error:
        return False
    try:
        clean = _clean_open(conn, rs, clock)
    finally:
        try:
            conn.close()
        except sqlite3.Error:
            clean = False
    return clean


def _clean_open(conn: sqlite3.Connection, rs: RemovalSet, clock: Clock) -> bool:
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
            return False
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "facts" not in tables:
            return False
        delete(conn, rs, clock=clock, live=False)
        if not scrub_file(conn):
            return False
        return not _holds_uuids(conn, rs.uuids, tables)
    except sqlite3.Error, StorageError, OSError:
        return False


def _holds_uuids(conn: sqlite3.Connection, uuids: frozenset[str], tables: set[str]) -> bool:
    wanted = sorted(uuids)
    for table in (*FORGETTABLE, "sessions"):
        if table not in tables or not wanted:
            continue
        for start in range(0, len(wanted), 500):
            chunk = wanted[start : start + 500]
            marks = ",".join("?" * len(chunk))
            sql = f"SELECT 1 FROM {table} WHERE uuid IN ({marks}) LIMIT 1"
            if table == "sessions":  # a forgotten session stays as a tombstone row
                sql = f"SELECT 1 FROM sessions WHERE uuid IN ({marks}) AND summary IS NOT NULL"
            if conn.execute(sql, chunk).fetchone() is not None:
                return True
    return False


def _remove(path: Path) -> bool:
    """Remove the file and its siblings; False when any of them stays (it may hold the text)."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    return _remove_siblings(path)


def _remove_siblings(path: Path) -> bool:
    """Remove stale `-journal`/`-wal`/`-shm` files; False when one can't be removed."""
    ok = True
    for suffix in _SIBLINGS:
        try:
            path.with_name(path.name + suffix).unlink(missing_ok=True)
        except OSError:
            ok = False
    return ok
