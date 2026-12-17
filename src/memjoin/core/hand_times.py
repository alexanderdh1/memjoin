"""Hand-timed tasks for the phase 5 time check (Decisions, "Coordinator notice: check measured
time against hand-timed tasks", owner 2026-11-14).

`memjoin timed t71 14:05 15:10 --breaks 15` appends one `[[timed]]` block to
`eval/hand-times.toml` in the data dir: the task's display id and uuid (never its title), the
day the work started, the start and end as the owner's clock showed them, the breaks in
minutes, an optional one-line note and when it was noted. Nothing goes into the database, and
these times never feed calibration, so the check stays independent of what it checks.

Rules:
- **Real time** is end - start - breaks; what the owner notes as start, end and breaks depends
  on the task's pace. At the user's pace (2026-11-14) it is the time out of the owner's day:
  watching or waiting for Claude counts, other work meanwhile is a break. At Claude's pace
  (2026-11-17) it runs from the owner's prompt that starts the task to the reply that ends it,
  and breaks are only the minutes a question of Claude's sat unanswered while the owner was
  away. An end before the start is the next day. Minutes are counted between real instants in
  the configured zone, so a DST night counts the hour it gains or loses.
- **Refused** (InvalidOperation): a clock that isn't `H:MM` / `HH:MM`, an end equal to the
  start, a span over 16 h, breaks not below the span, a day not `YYYY-MM-DD` or after today,
  a note over 200 characters or holding a control character, a ref that isn't a task's.
  An unknown or retracted task is RecordNotFound. A done and a running task are both taken.
- **A task noted twice** keeps both blocks; the later one in the file counts.
- **The file** must be valid TOML before an append (else a StorageError naming it, and it
  stays as it is); what the owner added by hand is kept. Every write goes through a temp file
  in the same folder and `os.replace`.
- **Forget** (`drop_hand_times`) removes every block whose `task_uuid` line names a forgotten
  task, keeping every other byte; such a line left outside a block is a StorageError, so
  forget stops loudly rather than leave it. A uuid inside a note is the owner's own text.

Known gap: `timed` and `forget` don't lock the file against each other. Both are the owner's
own commands, run by hand, so an append lost to a forget rewriting at the same instant is
accepted.
"""

import os
import re
import sqlite3
import tempfile
import tomllib
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path

from memjoin.core.clock import Clock, format_instant, local_date, parse_instant
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.ids import RecordKind, parse_display_id

HAND_TIMES = Path("eval") / "hand-times.toml"
MAX_SPAN = timedelta(hours=16)
MAX_NOTE = 200
HEADER = (
    "# memjoin hand times (phase 5 time check): one [[timed]] block per hand-timed task,\n"
    "# appended by `memjoin timed`. Edit by hand if needed; a task noted twice counts by\n"
    "# its last block. Eval data only: never read into calibration.\n"
)

_CLOCK = re.compile(r"([01]?[0-9]|2[0-3]):([0-5][0-9])", re.ASCII)
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_BLOCK = re.compile(r"[ \t]*\[\[[ \t]*timed[ \t]*\]\][ \t]*(?:#.*)?", re.ASCII)
# Any line starting with `[` ends a block: a hand-written multi-line array would end one
# early, which fails safe (a `task_uuid` line left over stops the forget loudly).
_TABLE = re.compile(r"[ \t]*\[")
_BOM = chr(0xFEFF)
_UUID = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", re.ASCII)
_TASK_UUID = re.compile(r"""[ \t]*task_uuid[ \t]*=[ \t]*(["'])([0-9a-fA-F-]{36})\1[ \t]*(?:#.*)?""")


@dataclass(frozen=True)
class Noted:
    task: str  # display id
    day: date
    start: time
    end: time
    breaks_min: int
    minutes: int  # end - start - breaks
    replaced: bool  # an earlier block of the same task exists (the new one counts)


def note_hand_time(
    conn: sqlite3.Connection,
    home: Path,
    ref: str,
    start: str,
    end: str,
    *,
    breaks_min: int = 0,
    day: str | None = None,
    note: str | None = None,
    clock: Clock,
    zone: tzinfo | None,
) -> Noted:
    """Append one hand time for task `ref` (`t71`); see the module rules. Reads the task only."""
    started, ended = parse_clock(start), parse_clock(end)
    if breaks_min < 0:
        raise InvalidOperation("breaks are minutes, 0 or more")
    if note is not None and (len(note) > MAX_NOTE or _CONTROL.search(note) or _unencodable(note)):
        raise InvalidOperation(f"a note is one line of at most {MAX_NOTE} characters")
    task_id = _task_id(ref)
    row = conn.execute(
        "SELECT uuid, started_at FROM tasks WHERE id = ? AND record_status = 'current'",
        (task_id,),
    ).fetchone()
    if row is None:
        raise RecordNotFound(f"no task {ref}")
    uuid, task_start = str(row[0]), parse_instant(str(row[1]))
    on = parse_day(day) if day is not None else local_date(task_start, zone)
    minutes = hand_minutes(on, started, ended, breaks_min, clock=clock, zone=zone)
    path = home / HAND_TIMES
    old = _read(path)
    try:
        text = old.decode("utf-8") if old is not None else ""
        data = tomllib.loads(text.removeprefix(_BOM))
    except tomllib.TOMLDecodeError, UnicodeDecodeError:
        raise StorageError(f"{HAND_TIMES} isn't valid TOML; fix it by hand first") from None
    blocks = data.get("timed")
    replaced = isinstance(blocks, list) and any(
        isinstance(b, dict) and b.get("task_uuid") == uuid for b in blocks
    )
    if not text.strip():
        text = HEADER
    elif not text.endswith("\n"):
        text += "\n"
    lines = [
        "[[timed]]",
        f'task = "{ref}"',
        f'task_uuid = "{uuid}"',
        f"day = {on.isoformat()}",
        f"start = {started.isoformat()}",
        f"end = {ended.isoformat()}",
        f"breaks_min = {breaks_min}",
        *([f"note = {_toml_string(note)}"] if note else []),
        f"noted_at = {format_instant(clock.now())}",
    ]
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _replace(path, (text + "\n" + "\n".join(lines) + "\n").encode())
    return Noted(ref, on, started, ended, breaks_min, minutes, replaced)


def drop_hand_times(home: Path, uuids: Collection[str]) -> int:
    """Remove every block of the tasks `uuids` (forget); returns how many went."""
    path = home / HAND_TIMES
    old = _read(path)
    if old is None or not uuids:
        return 0
    gone = {u.lower() for u in uuids}
    text = old.decode("utf-8", errors="surrogateescape")
    kept: list[str] = []
    block: list[str] | None = None
    dropped = 0

    def close() -> None:
        nonlocal dropped
        if block is None:
            return
        if any(_names(line, gone) for line in block):
            dropped += 1
        else:
            kept.extend(block)

    for line in _lines(text):
        body = line.rstrip("\r\n")
        if _TABLE.match(body):
            close()
            block = [line] if _BLOCK.fullmatch(body) else None
            if block is None:
                kept.append(line)
            continue
        if block is not None:
            block.append(line)
        else:
            kept.append(line)
    close()
    result = "".join(kept)
    if any(_names(line, gone) for line in _lines(result)) or _still_parsed(result, gone):
        raise StorageError(
            f"{HAND_TIMES} still names a forgotten task (a task_uuid line outside a "
            "[[timed]] block); remove it by hand, then run `memjoin forget --finish`"
        )
    if dropped:
        _replace(path, result.encode("utf-8", errors="surrogateescape"))
    return dropped


def hand_minutes(
    on: date, started: time, ended: time, breaks_min: int, *, clock: Clock, zone: tzinfo | None
) -> int:
    """The real time of one hand time (the module rules): `timed` and the reader share it."""
    if breaks_min < 0:
        raise InvalidOperation("breaks are minutes, 0 or more")
    if on > local_date(clock.now(), zone):
        raise InvalidOperation(f"{on} is after today")
    if ended == started:
        raise InvalidOperation("the end is the start: no time")
    span = _instant(on + timedelta(days=ended < started), ended, zone) - _instant(on, started, zone)
    if span > MAX_SPAN:
        raise InvalidOperation("over 16 h from start to end: check the times")
    minutes = round(span.total_seconds() / 60) - breaks_min
    if minutes < 1:
        raise InvalidOperation("the breaks take the whole time")
    return minutes


@dataclass(frozen=True)
class HandTime:
    task: str  # the display id the block names, as parsed (`t94`)
    task_uuid: str  # lowercase
    day: date
    minutes: int


@dataclass(frozen=True)
class HandTimes:
    times: dict[str, HandTime]  # by task uuid: each task's last block in the file
    bad: frozenset[str]  # uuids whose last block is unreadable or breaks a rule
    unnamed: int  # blocks with no readable task uuid at all


def read_hand_times(home: Path, *, clock: Clock, zone: tzinfo | None) -> HandTimes:
    """Every task's hand time, for `time-check`; reads the file only. A task's last block
    counts, so a bad last block makes the task bad even after a good one (the owner fixes
    the file). The note is never read."""
    raw = _read(home / HAND_TIMES)
    if raw is None:
        return HandTimes({}, frozenset(), 0)
    try:
        data = tomllib.loads(raw.decode("utf-8").removeprefix(_BOM))
    except tomllib.TOMLDecodeError, UnicodeDecodeError:
        raise StorageError(f"{HAND_TIMES} isn't valid TOML; fix it by hand first") from None
    blocks = data.get("timed", [])
    times: dict[str, HandTime] = {}
    bad: set[str] = set()
    unnamed = 0
    for block in blocks if isinstance(blocks, list) else [blocks]:
        uuid = block.get("task_uuid") if isinstance(block, dict) else None
        if not isinstance(uuid, str) or not _UUID.fullmatch(uuid):
            unnamed += 1
            continue
        uuid = uuid.lower()
        hand = _hand_time(block, uuid, clock=clock, zone=zone)
        times.pop(uuid, None)
        bad.discard(uuid)
        if hand is None:
            bad.add(uuid)
        else:
            times[uuid] = hand
    return HandTimes(times, frozenset(bad), unnamed)


def _hand_time(
    block: dict[str, object], uuid: str, *, clock: Clock, zone: tzinfo | None
) -> HandTime | None:
    task, day, start, end = (block.get(k) for k in ("task", "day", "start", "end"))
    breaks = block.get("breaks_min", 0)
    if not (
        isinstance(task, str)
        and type(day) is date
        and type(start) is time
        and type(end) is time
        and type(breaks) is int
    ):
        return None
    try:
        task_id = _task_id(task)
        minutes = hand_minutes(day, start, end, breaks, clock=clock, zone=zone)
    except InvalidOperation:
        return None
    return HandTime(f"t{task_id}", uuid, day, minutes)


def parse_clock(text: str) -> time:
    match = _CLOCK.fullmatch(text)
    if match is None:
        raise InvalidOperation(f"{text!r} is no clock time; use HH:MM, like 14:05")
    return time(int(match[1]), int(match[2]))


def parse_day(text: str) -> date:
    if not _DAY.fullmatch(text):
        raise InvalidOperation(f"{text!r} is no day; use YYYY-MM-DD")
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise InvalidOperation(f"{text!r} is no day; use YYYY-MM-DD") from None


def _task_id(ref: str) -> int:
    try:
        kind, record_id = parse_display_id(ref)
    except ValueError:
        kind, record_id = None, 0
    if kind is not RecordKind.TASK:
        raise InvalidOperation(f"{ref!r} is not a task id (like t71)")
    return record_id


def _instant(on: date, at: time, zone: tzinfo | None) -> datetime:
    """The real instant of a wall-clock time; None = the OS zone."""
    naive = datetime.combine(on, at)
    local = naive.replace(tzinfo=zone) if zone is not None else naive.astimezone()
    return local.astimezone(UTC)


def _toml_string(text: str) -> str:
    """A TOML basic string; control characters are refused before this."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _unencodable(text: str) -> bool:
    """A lone surrogate (Windows argv can hold one) can't be written as UTF-8."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _still_parsed(text: str, uuids: set[str]) -> bool:
    """Whether TOML still reads a forgotten task in what the line rules kept (a quoted key, an
    inline array, a BOM before a header: hand edits the line rules miss). A file that doesn't
    parse is judged by the line rules alone."""
    try:
        data = tomllib.loads(text.removeprefix(_BOM))
    except tomllib.TOMLDecodeError:
        return False
    blocks = data.get("timed")
    return isinstance(blocks, list) and any(
        isinstance(b, dict) and str(b.get("task_uuid", "")).lower() in uuids for b in blocks
    )


def _names(line: str, uuids: set[str]) -> bool:
    match = _TASK_UUID.fullmatch(line.rstrip("\r\n"))
    return match is not None and match[2].lower() in uuids


def _lines(text: str) -> list[str]:
    """Lines split at `\\n` only, each keeping its ending (`splitlines` also splits at a lone
    `\\r` and other breaks, which a hand-edited file may hold inside a value)."""
    parts = text.split("\n")
    out = [p + "\n" for p in parts[:-1]]
    return out + ([parts[-1]] if parts[-1] else [])


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _replace(path: Path, data: bytes) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".hand-times-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temp).replace(path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
