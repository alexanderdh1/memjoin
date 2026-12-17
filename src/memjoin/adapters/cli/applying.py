"""Another PC's hook, applied to this database once (plan 0015, slices 2b and 3).

`apply_hook` runs `recording.record` on what that PC saw, as if it had happened here: at the
PC's own time, and on the session's transcript in this data folder, no further than the PC had
it. The item brings the transcript's lines up to there.

What a hook starts in the background on one machine is done here at once, at the same time: it
closes a session's task times, notes the copy, and looks for sessions this PC left open. All of
that PC's earlier work is stored by then, so nothing that waits in an offline PC is taken for
an abandoned session. All of it is one transaction with the item's row in `applied`
(`core.devices`).

The transcripts lock is held meanwhile: `forget` rewrites those files, which would move the
place where reading stops. A lock that stays busy, lines that haven't arrived and every other
temporary error store nothing, and the PC sends the item again. Lines that did arrive may
stay: they are counted, so they are never added twice.
"""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Literal

from memjoin.adapters.cli.ending import end_session, sweep
from memjoin.adapters.cli.places import OnServer
from memjoin.adapters.cli.recording import Seen, record
from memjoin.core import requests
from memjoin.core.backups import BackupBusyError, backup_lock
from memjoin.core.clock import Clock, FixedClock
from memjoin.core.db import check_live, is_temporary, transaction
from memjoin.core.devices import Answer, Device, Devices
from memjoin.core.errors import InvalidOperation, NotYet
from memjoin.core.folders import Checkout, keep_checkout
from memjoin.core.injections import record_size
from memjoin.core.sessions import Sessions
from memjoin.core.tasks import Tasks
from memjoin.core.transcript_end import Upto, end_after
from memjoin.core.transcript_lines import Known, append, complete, known, last_written
from memjoin.core.transcripts import TRANSCRIPT_LOCK, copy_path

_MAX_OFFSET = 14 * 60  # minutes; the widest in use
LOCK_WAIT_S = 10.0
_LOCK_POLL_S = 0.05


@dataclass(frozen=True)
class Lines:
    """Complete lines of a transcript, the first of them number `first` (from 0)."""

    first: int
    lines: tuple[str, ...]


@dataclass(frozen=True)
class HookItem:
    """One hook of a PC. `transcript_to`: the complete lines the session's transcript had then;
    None: there was no file yet. `offset_min`: the PC's UTC offset at `at`. `short`: why the
    PC can't send the lines any more; then what is here is all there is. `checkouts`: git repos
    of that PC (`core.folders`); None for one that can't be used."""

    at: datetime
    seen: Seen
    offset_min: int
    transcript_to: int | None
    lines: Lines | None = None
    short: Literal["missing", "rewritten"] | None = None
    checkouts: tuple[Checkout | None, ...] = ()


@dataclass(frozen=True)
class ShownItem:
    """What a hook of a PC put into a session's context (`core.injections`)."""

    at: datetime
    session: str
    source: str
    tokens: int
    chars: int
    refs: tuple[str, ...]
    truncated: bool


@dataclass(frozen=True)
class AskedItem:
    """What Claude asked for on a PC with an MCP tool (`core.requests`)."""

    at: datetime
    session: str | None
    tool: str
    asked: dict[str, object]
    offset_min: int


def apply_hook(
    conn: sqlite3.Connection,
    home: Path,
    uuid: str,
    seq: int,
    prev: int,
    item: HookItem,
    *,
    received: Clock,
    zone: tzinfo | None,
    wait_s: float = LOCK_WAIT_S,
) -> Answer:
    """Item `seq` of the outbox `uuid` (`Devices.apply`). `zone` is the configured one, which
    decides dates as on the PC; without it the PC's own offset does."""
    clock = FixedClock(item.at)
    devices = Devices(conn, received)
    place: OnServer | None = None

    def work(device: Device) -> dict[str, object]:
        nonlocal place
        whose = _claim(conn, device, item.seen.ext_id)
        if whose == "other":
            return {"errors": [["session", "OtherDevice"]]}
        until = min(item.at, received.now())  # a PC's clock far ahead is not believed
        with transaction(conn):
            devices.saw(device, until)
        transcript = None if whose == "forgotten" else _transcript(conn, home, item)
        place = OnServer(conn, device, transcript, until)
        local = zone or _offset(item)
        with transaction(conn):  # first: they decide which project the session is in
            for checkout in item.checkouts:
                if checkout is not None:
                    keep_checkout(conn, device.id, checkout)
        if None in item.checkouts:
            place.failed(item.seen.event, "checkout", InvalidOperation("not a git repo's place"))
        jobs = record(item.seen, conn, home, clock, local, place)
        for job, _ in jobs:
            at = FixedClock(until) if job == "_sweep" else clock
            _finish(job, item.seen.ext_id, conn, home, at, local, place, device, devices)
        found = place.result()
        return found if item.short is None else {**found, "transcript": item.short}

    with _transcripts_lock(home, wait_s):
        answer = devices.apply(uuid, seq, prev, work)
    if place is not None and answer.status == "applied":
        # `place` is this attempt's: while it holds the transcripts lock no other sender can
        # store the item between an undone attempt and its answer
        place.write_logs(home, clock)
    return answer


def apply_shown(
    conn: sqlite3.Connection,
    uuid: str,
    seq: int,
    prev: int,
    item: ShownItem | Exception,
    *,
    received: Clock,
) -> Answer:
    """One line of the injection log. It never fails: such items come with every prompt, and
    three failures in a row would hold back what matters. One that can't be read (`item` says
    why), or of a session that isn't here or is forgotten, is used up."""
    devices = Devices(conn, received)

    def work(device: Device) -> dict[str, object]:
        if isinstance(item, Exception):
            return {"errors": [["injected", type(item).__name__]]}
        with transaction(conn):
            devices.saw(device, min(item.at, received.now()))
        whose = _claim(conn, device, item.session)
        if whose != "ours":
            return {"errors": [["session", "OtherDevice"]]} if whose == "other" else {}
        try:
            record_size(
                conn,
                FixedClock(item.at),
                session_id=Sessions(conn, _NO_CLOCK).get(item.session).id,
                source=item.source,
                chars=item.chars,
                tokens=item.tokens,
                refs=list(item.refs),
                truncated=item.truncated,
            )
        except InvalidOperation as exc:  # an unknown source
            return {"errors": [["injected", type(exc).__name__]]}
        return {}

    return devices.apply(uuid, seq, prev, work)


def apply_asked(
    conn: sqlite3.Connection,
    home: Path,
    uuid: str,
    seq: int,
    prev: int,
    item: AskedItem | Exception,
    *,
    received: Clock,
    zone: tzinfo | None,
    languages: tuple[str, ...] = ("en",),
) -> tuple[Answer, str | None]:
    """Claude's `remember` or `fix`, at the time it was asked for; and the answer in words, None
    when the item was applied before. A refusal changes nothing and is an answer like any other:
    it says nothing about the server, so it never counts as a failure."""
    devices, said = Devices(conn, received), list[str]()

    def work(device: Device) -> dict[str, object]:
        if isinstance(item, Exception):
            return {"refused": type(item).__name__}
        clock = FixedClock(item.at)
        session = None
        with transaction(conn):
            devices.saw(device, min(item.at, received.now()))
        whose = _claim(conn, device, item.session) if item.session else "new"
        if item.session and whose == "ours":
            session = Sessions(conn, clock).open_id(item.session)
        if item.session and whose == "forgotten":
            at = Sessions(conn, clock).get(item.session).forgotten_at
            if at is not None and item.at < at:  # it waited on the PC; a later one counts
                said.append("that session was forgotten")
                return {"refused": "Forgotten"}
        try:
            local = zone or _offset(item)
            waited = received.now() - item.at > WAITED
            said_at = item.at if waited else None  # else as on one machine: the newest wins
            db = requests.Db(conn, clock, local, home, session, languages, said_at=said_at)
            answer = requests.run(item.tool, db, item.asked)  # one transaction of its own
        except requests.REFUSALS as exc:
            if is_temporary(exc):
                raise
            said.append(requests.message(exc))
            return {"refused": type(exc).__name__}
        said.append(answer.text)  # the PC cuts it, and logs that
        return {"refs": list(answer.refs)}

    done = devices.apply(uuid, seq, prev, work)
    return done, said[-1] if said and done.status == "applied" else None


def add_lines(
    conn: sqlite3.Connection,
    home: Path,
    uuid: str,
    ext_id: str,
    lines: Lines,
    *,
    wait_s: float = LOCK_WAIT_S,
) -> None:
    """Lines ahead of their item, when there are too many for one message. Nothing is kept of
    a session that takes none (`known_lines`)."""
    with _transcripts_lock(home, wait_s):
        check_live(conn)  # `memjoin retire` copies these files while it holds the lock
        if known_lines(conn, home, uuid, ext_id) is not None:
            _append(conn, copy_path(home / "transcripts", ext_id), ext_id, lines)


def known_lines(conn: sqlite3.Connection, home: Path, uuid: str, ext_id: str) -> Known | None:
    """What is here of the session's transcript. None: the PC needn't send any, since the
    session is forgotten or another PC's, or its id can't name a file."""
    if _whose(conn, Devices(conn, _NO_CLOCK).get(uuid), ext_id) in ("other", "forgotten"):
        return None
    try:
        return known(copy_path(home / "transcripts", ext_id))
    except ValueError:
        return None


# A word that took longer may be older than what another PC has said since. Less can be the
# PC's clock, which may be a little behind.
WAITED = timedelta(minutes=5)
_NO_CLOCK = FixedClock(datetime(2000, 1, 1, tzinfo=UTC))  # reading needs none


@contextmanager
def _transcripts_lock(home: Path, wait_s: float) -> Iterator[None]:
    """Waited for: two PCs may send at once, and `forget` or the clean-up may hold it."""
    until = time.monotonic() + wait_s
    while True:
        lock = backup_lock(home / TRANSCRIPT_LOCK)
        try:
            lock.__enter__()
            break
        except BackupBusyError as exc:
            if time.monotonic() >= until:
                raise NotYet("the transcripts are in use") from exc
            time.sleep(_LOCK_POLL_S)
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


Whose = Literal["new", "ours", "forgotten", "other"]


def _whose(conn: sqlite3.Connection, device: Device, ext_id: str) -> Whose:
    """Two PCs under one session id (a copied home folder) would mix their transcripts, so the
    first one keeps it. A session from before the move, or of an outbox that this one
    replaced, is the PC's."""
    row = conn.execute(
        "SELECT s.device_id, s.forgotten_at, d.name FROM sessions s "
        "LEFT JOIN devices d ON d.id = s.device_id WHERE s.ext_id = ?",
        (ext_id,),
    ).fetchone()
    if row is None:
        return "new"
    if row["device_id"] is not None and row["name"] != device.name:
        return "other"
    return "forgotten" if row["forgotten_at"] is not None else "ours"


def _claim(conn: sqlite3.Connection, device: Device, ext_id: str) -> Whose:
    with transaction(conn):
        whose = _whose(conn, device, ext_id)
        if whose in ("ours", "forgotten"):
            conn.execute("UPDATE sessions SET device_id = ? WHERE ext_id = ?", (device.id, ext_id))
        return whose


def _transcript(conn: sqlite3.Connection, home: Path, item: HookItem) -> Upto | None:
    """The session's file here, with the item's lines, as far as the PC had it."""
    try:
        path = copy_path(home / "transcripts", item.seen.ext_id)
    except ValueError:  # an id that is no file name has no file
        return None
    if item.short is not None:
        return Upto(path, complete(path)[1]) if path.is_file() else None
    if item.transcript_to is None:
        return None
    _append(conn, path, item.seen.ext_id, item.lines or Lines(0, ()))
    return Upto(path, end_after(path, item.transcript_to))


def _append(conn: sqlite3.Connection, path: Path, ext_id: str, lines: Lines) -> None:
    sessions = Sessions(conn, _NO_CLOCK)
    row = conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
    append(
        path,
        lines.first,
        lines.lines,
        blank=sessions.forgotten_lines(row["id"]) if row is not None else (),
        blank_uuids=sessions.forgotten_entries(),
    )


def _finish(
    job: str,
    ext_id: str,
    conn: sqlite3.Connection,
    home: Path,
    clock: FixedClock,
    zone: tzinfo,
    place: OnServer,
    device: Device,
    devices: Devices,
) -> None:
    """What a detached job does on one machine (`hook._job`)."""
    files = home / "transcripts"
    sessions = Sessions(conn, clock, zone, device=device.id)
    tasks = Tasks(conn, clock, zone, files, ends=place.ends(ext_id), device=device.id)

    def copy(session: str) -> None:
        """The lines are here already; from now on the consolidation may read them."""
        if _file(files, session) and sessions.get(session).forgotten_at is None:
            sessions.mark_copied(session)

    def failed(step: str, exc: BaseException) -> None:
        place.failed(job, step, exc)

    try:
        if job == "_copy":
            copy(ext_id)
        elif job == "_end":
            end_session(ext_id, sessions, tasks, copy=copy, failed=failed)
        elif job == "_sweep":
            with transaction(conn):
                devices.swept(device.id, clock.now())
            sweep(
                ext_id,
                sessions,
                tasks,
                last_write=lambda other: _last_write(files, other),
                copy=copy,
                swept=place.swept,
                failed=failed,
            )
    except Exception as exc:
        failed("job", exc)


def _file(files: Path, ext_id: str) -> Path | None:
    try:
        path = copy_path(files, ext_id)
    except ValueError:
        return None
    return path if path.is_file() else None


def _last_write(files: Path, ext_id: str) -> datetime | None:
    path = _file(files, ext_id)
    return None if path is None else last_written(path)


def _offset(item: HookItem | AskedItem) -> tzinfo:
    if not -_MAX_OFFSET <= item.offset_min <= _MAX_OFFSET:
        raise InvalidOperation("a UTC offset is at most 14 hours")
    return timezone(timedelta(minutes=item.offset_min))
