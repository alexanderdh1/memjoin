"""`memjoin forget` as one resumable flow (design chunk 10 "forget"; slice 6 cycle 12a). The
CLI (cycle 12b) shows the list, asks y/N and renders the report; the steps live here.

**Order.** Both locks are taken first (`locks/transcripts`, then `backups/.lock`, polling up to
`wait_s`; nothing is written while one is busy). Under them, the refusals are checked (an
unfinished forget, a consolidation run started within `LEASE`), the removal set is gathered
and `forget-pending.json` is written (ids, uuids and kinds only), then the transcripts are
blanked, the backups scrubbed, the database rows deleted, `logs/forget.log` appended (kind and
uuid; a uuid already there is skipped), the step saved as DELETED, and `backups/` scrubbed
again (a copy that slipped in). The locks cover everything up to the delete, so no hook copy
can bring a line back before the session's tombstone exists. Then the forgotten tasks' blocks
leave `eval/hand-times.toml` (phase 5; at every step past the delete, by the stored uuids, so
`--finish` redoes it), and the file scrub
(`scrub_file`; busy while a Claude Code session reads the WAL) and the export run; the export
runs even when the scrub was busy, so the readable export never keeps the text. Done = the
pending file is removed.

**Resuming** (`finish`): at GATHERED the locked part runs again, with the removal set
recomputed (the texts are re-read while the rows exist; every step is idempotent). Whether
the delete already happened is judged by the stored uuids alone: a record is live while its
row exists, a session while it isn't a tombstone. None live → the delete happened before the
step was saved: log, save, scrub the backups by the stored uuids (event ids are lost then, so
a backup still holding events of those records is removed rather than cleaned). A recomputed
set with records the owner never saw is refused; `abort` drops a forget that hasn't deleted
anything yet (lines already blanked in transcript copies stay blank). At DELETED the scrub
and the export run again; at SCRUBBED the export.

Known gap: a consolidation run can start after the check (consolidation takes neither lock)
and write records worded from the text being forgotten; forget those again.
"""

import contextlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

from memjoin.core.backups import BackupBusyError, BackupLock, backup_lock
from memjoin.core.clock import Clock, format_instant
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.forget import RemovalSet, delete, removal_set, removed_refs, scrub_file
from memjoin.core.forget_files import (
    BackupScrub,
    TranscriptScrub,
    blank_transcripts,
    scrub_backups,
)
from memjoin.core.forgotten import back, read
from memjoin.core.hand_times import drop_hand_times
from memjoin.core.ids import RecordKind, parse_display_id
from memjoin.core.paths import FORGET_LOG
from memjoin.core.sessions import LEASE
from memjoin.core.transcripts import TRANSCRIPT_LOCK

PENDING_NAME = "forget-pending.json"
_VERSION = 1
_KEYS = frozenset({"version", "ref", "with_dependents", "step", "started_at", "records", "ids"})
_POLL_S = 0.2

# RemovalSet field → (table, kind written in the log and the pending file)
_FIELDS = (
    ("facts", "facts", "fact"),
    ("episodes", "episodes", "episode"),
    ("people", "people", "person"),
    ("tasks", "tasks", "task"),
    ("concepts", "concepts", "concept"),
    ("evidence", "concept_evidence", "evidence"),
    ("relations", "concept_relations", "relation"),
    ("domains", "domains", "domain"),
)
_TABLE = {kind: table for _, table, kind in _FIELDS}
_KINDS = frozenset({*_TABLE, "session"})


class Step(StrEnum):
    GATHERED = "gathered"
    DELETED = "deleted"
    SCRUBBED = "scrubbed"
    EXPORTED = "exported"  # reported only: the pending file is gone by then


@dataclass(frozen=True)
class Pending:
    ref: str
    with_dependents: bool
    step: Step
    started_at: str
    records: tuple[tuple[str, str], ...]  # (kind, uuid); no text
    ids: tuple[str, ...]  # display ids, for doctor


@dataclass(frozen=True)
class ForgetReport:
    done: bool
    step: Step
    transcripts: TranscriptScrub = field(default_factory=TranscriptScrub)
    backups: BackupScrub = field(default_factory=BackupScrub)
    scrub_busy: bool = False  # close Claude Code sessions, then `memjoin forget --finish`
    export_error: str | None = None  # the exception's type name only
    unscannable: int = 0
    has_folder: bool = False
    open_session: bool = False


Export = Callable[[], None]


def pending(home: Path) -> Pending | None:
    """The unfinished forget, if any; a damaged file is a StorageError naming it."""
    path = home / PENDING_NAME
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise StorageError(
            f"{PENDING_NAME} in the data dir can't be read ({type(exc).__name__})"
        ) from None
    try:
        return _decode(json.loads(raw))
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise StorageError(
            f"{PENDING_NAME} in the data dir is damaged ({type(exc).__name__}); check it, "
            "then remove it to drop the unfinished forget"
        ) from None


def forget(
    conn: sqlite3.Connection,
    home: Path,
    ref: str,
    *,
    with_dependents: bool,
    clock: Clock,
    export: Export,
    wait_s: float = 30.0,
    expected: tuple[str, ...] | None = None,
) -> ForgetReport:
    """Forget `ref` (`f13`, `e3`, `s41`, …) everywhere memjoin keeps it; see the module.
    `expected`: the records the user was shown (sorted display ids); a removal set that
    differs under the locks refuses before anything is written (wave 2, A1.5: a record added
    while the question waited was deleted unseen). Their events go with them, as shown."""
    _no_transaction(conn)
    _no_pending(home)
    with _locks(home, wait_s) as (tlock, block):
        _no_pending(home)
        _no_running_run(conn, clock)
        rs = removal_set(
            conn, ref, transcripts=home / "transcripts", with_dependents=with_dependents
        )
        now = tuple(sorted(removed_refs(rs)))
        if expected is not None and now != expected:
            raise InvalidOperation(
                f"the records changed since they were shown ({len(expected)} then, "
                f"{len(now)} now); run memjoin forget again"
            )
        state = Pending(
            ref,
            with_dependents,
            Step.GATHERED,
            format_instant(clock.now()),
            _records(conn, rs),
            tuple(sorted(removed_refs(rs))),
        )
        _save(home, state)
        state, scrubs = _locked(conn, home, rs, state, clock, tlock, block)
    return _after_delete(conn, home, state, clock, export, rs, *scrubs)


def finish(
    conn: sqlite3.Connection, home: Path, *, clock: Clock, export: Export, wait_s: float = 30.0
) -> ForgetReport:
    """Resume an unfinished forget from its pending file."""
    _no_transaction(conn)
    state = _required(home)
    rs = RemovalSet()
    scrubs = (TranscriptScrub(), BackupScrub())
    if state.step is Step.GATHERED:
        with _locks(home, wait_s) as (tlock, block):
            state = _required(home)
            if state.step is Step.GATHERED:
                _no_running_run(conn, clock)
                if _live(conn, state.records) == 0:
                    rs = _stored_set(state)
                    _log(home, state.records, clock)
                    state = replace(state, step=Step.DELETED)
                    _save(home, state)
                    second = scrub_backups(rs, backups=home / "backups", clock=clock, lock=block)
                    scrubs = (TranscriptScrub(), second)
                else:
                    rs = removal_set(
                        conn,
                        state.ref,
                        transcripts=home / "transcripts",
                        with_dependents=state.with_dependents,
                    )
                    unseen = {u for _, u in _records(conn, rs)} - {u for _, u in state.records}
                    if unseen:
                        raise InvalidOperation(
                            f"{state.ref} now takes {len(unseen)} more record(s) than the list "
                            "you confirmed; run `memjoin forget --abort`, then forget it again"
                        )
                    state, scrubs = _locked(conn, home, rs, state, clock, tlock, block)
    return _after_delete(conn, home, state, clock, export, rs, *scrubs)


def again(
    conn: sqlite3.Connection, home: Path, *, clock: Clock, export: Export, wait_s: float = 30.0
) -> None:
    """Forget what was forgotten before and is back: this database was restored from an older
    backup, and a PC told what it had missed. One that would now take a record the user never
    forgot stays, and `doctor` names it."""
    tried: set[str] = set()
    while pending(home) is None:
        ref = next((ref for ref in back(conn) if ref not in tried), None)
        if ref is None:
            return
        tried.add(ref)
        try:
            rs = removal_set(conn, ref, transcripts=home / "transcripts", with_dependents=True)
        except InvalidOperation, RecordNotFound:  # a domain still in use
            continue
        known = set(read(conn).records)
        if any(uuid not in known for _, uuid in _records(conn, rs)):
            continue
        forget(
            conn,
            home,
            ref,
            with_dependents=True,
            clock=clock,
            export=export,
            wait_s=wait_s,
            expected=tuple(sorted(removed_refs(rs))),
        )


def abort(conn: sqlite3.Connection, home: Path, *, wait_s: float = 30.0) -> Pending:
    """Drop a forget that hasn't deleted anything yet; returns what it held. Checked again
    under both locks, so a `finish` running meanwhile can't lose its pending file."""
    _required(home)
    with _locks(home, wait_s):
        state = _required(home)
        if state.step is not Step.GATHERED or _live(conn, state.records) < len(state.records):
            raise InvalidOperation(
                "this forget already deleted records; finish it with `memjoin forget --finish`"
            )
        (home / PENDING_NAME).unlink(missing_ok=True)
    return state


# --- the steps ---


def _locked(
    conn: sqlite3.Connection,
    home: Path,
    rs: RemovalSet,
    state: Pending,
    clock: Clock,
    tlock: BackupLock,
    block: BackupLock,
) -> tuple[Pending, tuple[TranscriptScrub, BackupScrub]]:
    copies = blank_transcripts(conn, rs, transcripts=home / "transcripts", lock=tlock)
    first = scrub_backups(rs, backups=home / "backups", clock=clock, lock=block)
    delete(conn, rs, clock=clock)
    _log(home, state.records, clock)
    state = replace(state, step=Step.DELETED)
    _save(home, state)
    second = scrub_backups(rs, backups=home / "backups", clock=clock, lock=block)
    return state, (copies, _merge(first, second))


def _after_delete(
    conn: sqlite3.Connection,
    home: Path,
    state: Pending,
    clock: Clock,
    export: Export,
    rs: RemovalSet,
    copies: TranscriptScrub,
    backups: BackupScrub,
) -> ForgetReport:
    # Hand times (phase 5) go by the stored uuids, on every path past the delete: a crash
    # between the delete and this line is finished by `--finish` (idempotent).
    drop_hand_times(home, {uuid for kind, uuid in state.records if kind == "task"})
    busy = False
    if state.step is Step.DELETED:
        if scrub_file(conn):
            state = replace(state, step=Step.SCRUBBED)
            _save(home, state)
        else:
            busy = True
    error = None
    try:
        export()
    except Exception as exc:  # the export's own failure must not undo a finished delete
        error = type(exc).__name__
    done = state.step is Step.SCRUBBED and error is None
    if done:
        (home / PENDING_NAME).unlink(missing_ok=True)
    return ForgetReport(
        done=done,
        step=Step.EXPORTED if done else state.step,
        transcripts=copies,
        backups=backups,
        scrub_busy=busy,
        export_error=error,
        unscannable=rs.unscannable,
        has_folder=rs.has_folder,
        open_session=rs.open_session,
    )


def _merge(first: BackupScrub, second: BackupScrub) -> BackupScrub:
    def both(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(set(a) | set(b)))

    return BackupScrub(
        both(first.cleaned, second.cleaned),
        both(first.deleted, second.deleted),
        both(first.failed, second.failed),
    )


# --- checks ---


def _no_transaction(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        raise StorageError("forget needs a connection with no open transaction")


def _no_pending(home: Path) -> None:
    if pending(home) is not None:
        raise InvalidOperation("an unfinished forget is waiting: run `memjoin forget --finish`")


def _required(home: Path) -> Pending:
    state = pending(home)
    if state is None:
        raise InvalidOperation("there is no unfinished forget")
    return state


def _no_running_run(conn: sqlite3.Connection, clock: Clock) -> None:
    cutoff = format_instant(clock.now() - LEASE)  # an older `running` run is a crash
    row = conn.execute(
        "SELECT id FROM consolidation_runs WHERE status = 'running' AND started_at >= ? LIMIT 1",
        (cutoff,),
    ).fetchone()
    if row is not None:
        raise InvalidOperation(f"consolidation run r{row[0]} is running; forget after it finishes")


def _live(conn: sqlite3.Connection, records: tuple[tuple[str, str], ...]) -> int:
    """How many stored records still exist (a session: until it is a tombstone)."""
    count = 0
    for kind, uuid in records:
        if kind == "session":
            sql = "SELECT 1 FROM sessions WHERE uuid = ? AND forgotten_at IS NULL"
        else:
            sql = f"SELECT 1 FROM {_TABLE[kind]} WHERE uuid = ?"
        if conn.execute(sql, (uuid,)).fetchone() is not None:
            count += 1
    return count


# --- the pending file and the log ---


def _records(conn: sqlite3.Connection, rs: RemovalSet) -> tuple[tuple[str, str], ...]:
    found: set[tuple[str, str]] = set()
    for attr, table, kind in _FIELDS:
        ids = sorted(getattr(rs, attr))
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            rows = conn.execute(f"SELECT uuid FROM {table} WHERE id IN ({marks})", chunk)
            found |= {(kind, r[0]) for r in rows}
    if rs.session is not None:
        row = conn.execute("SELECT uuid FROM sessions WHERE id = ?", (rs.session,)).fetchone()
        if row is not None:
            found.add(("session", row[0]))
    return tuple(sorted(found))


def _stored_set(state: Pending) -> RemovalSet:
    """What a backup can still be scrubbed by once the live rows are gone: uuids (and the
    session's id, for its tombstone)."""
    session = None
    for ref in state.ids:
        with contextlib.suppress(ValueError):
            kind, number = parse_display_id(ref)
            if kind is RecordKind.SESSION:
                session = number
    session_uuid = next((u for kind, u in state.records if kind == "session"), None)
    return RemovalSet(
        uuids=frozenset(u for _, u in state.records), session=session, session_uuid=session_uuid
    )


def _encode(state: Pending) -> bytes:
    data = {
        "version": _VERSION,
        "ref": state.ref,
        "with_dependents": state.with_dependents,
        "step": state.step.value,
        "started_at": state.started_at,
        "records": [list(r) for r in state.records],
        "ids": list(state.ids),
    }
    return json.dumps(data, indent=1).encode()


def _decode(data: object) -> Pending:
    if not isinstance(data, dict) or set(data) != _KEYS or data["version"] != _VERSION:
        raise ValueError("unexpected keys or version")
    step = Step(data["step"])
    if step is Step.EXPORTED:
        raise ValueError("a finished step")
    records = data["records"]
    ids = data["ids"]
    if not (
        isinstance(data["ref"], str)
        and isinstance(data["with_dependents"], bool)
        and isinstance(data["started_at"], str)
        and isinstance(records, list)
        and all(
            isinstance(r, list) and len(r) == 2 and r[0] in _KINDS and isinstance(r[1], str)
            for r in records
        )
        and isinstance(ids, list)
        and all(isinstance(i, str) for i in ids)
    ):
        raise TypeError("unexpected value types")
    return Pending(
        data["ref"],
        data["with_dependents"],
        step,
        data["started_at"],
        tuple((r[0], r[1]) for r in records),
        tuple(ids),
    )


def _save(home: Path, state: Pending) -> None:
    """Write the pending file atomically and durably (it exists for crash recovery)."""
    home.mkdir(parents=True, exist_ok=True)
    for left in home.glob(f".{PENDING_NAME}.*.tmp"):  # a crash between write and rename
        left.unlink(missing_ok=True)
    fd, name = tempfile.mkstemp(dir=home, prefix=f".{PENDING_NAME}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(_encode(state))
            handle.flush()
            os.fsync(handle.fileno())
        if sys.platform != "win32":
            tmp.chmod(0o600)
        tmp.replace(home / PENDING_NAME)
    finally:
        tmp.unlink(missing_ok=True)


def _log(home: Path, records: tuple[tuple[str, str], ...], clock: Clock) -> None:
    """Append `<time> forgotten <kind> <uuid>` for each record not logged yet."""
    path = home / FORGET_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        logged = {line.rsplit(" ", 1)[-1] for line in path.read_text("utf-8").splitlines()}
    except FileNotFoundError:
        logged = set()
    now = format_instant(clock.now())
    lines = [f"{now} forgotten {kind} {uuid}\n" for kind, uuid in records if uuid not in logged]
    if lines:
        with path.open("a", encoding="utf-8") as handle:
            handle.writelines(lines)


# --- locks ---


@contextmanager
def _locks(home: Path, wait_s: float) -> Iterator[tuple[BackupLock, BackupLock]]:
    with ExitStack() as stack:
        tlock = _wait(stack, home / TRANSCRIPT_LOCK, wait_s)
        block = _wait(stack, home / "backups", wait_s)
        yield tlock, block


def _wait(stack: ExitStack, folder: Path, wait_s: float) -> BackupLock:
    deadline = time.monotonic() + wait_s
    while True:
        try:
            return stack.enter_context(backup_lock(folder))
        except BackupBusyError:
            left = deadline - time.monotonic()
            if left <= 0:
                raise
            time.sleep(min(_POLL_S, left))
