"""Marker reliability (phase 5 eval, part 6; owner, 2026-11-17): how often a task is opened by
a start line, by a last line, or not at all. Counts and fixed label words only, never text,
titles or times, so Claude may read it (`memjoin markers`).

- **Tasks** (current ones): a start line stores `declared_s = 0` (`Tasks.start(forecast=True)`),
  a last line the turn's seconds so far, so 0 means a start line. A last-line task from a
  zero-length turn also stores 0 and is counted as a start line (rare). Tasks from before the
  start line existed (2026-11-05) are all last-line ones: `since` keeps them out.
- **Start lines** in the transcript copies: per turn (split at `start_line.opens_turn`), every
  text whose first line opens a task (`start_line_tasks`) counts, and one whose last line does,
  the turn's last text aside (that is the reply's own last line). It was read when the Stop
  hook reads it, by position (`start_line.read_blocks`; plan 0012): the turn's start line, or
  a mid-turn task line, the first `MID_TURN_LINES` of the turn; or
  when it is the turn's last text and its last line also opens a task (taken in hindsight).
  Any other is **not read**: a text without a timestamp, one past the cap, as s77 once was
  (2026-11-16). Equal texts are told apart by position. A read one whose title no task holds
  (retracted ones included) is **read but no task**: the rule took it, but the hook lost it
  (its time guard, a hook error; A3.14), and replayed over transcripts from before plan 0012
  a lost mid-turn task shows here. It counts texts, not titles, and is a pointer, not an
  exact loss count: a task removed by `memjoin forget` shows here, and two tasks sharing a
  title hide a loss; the report reads whole files, while the hook reads a bounded tail
  (`TAIL_LIMIT`), so a turn past that shows as read though the hook lost it. A turn counts
  once, by its opener's uuid, though a fork's copy repeats its parent's turns. Sidechain,
  meta and synthetic lines don't count. A file is read line by line, one turn held at a
  time; one that can't be read is counted as unreadable, never named.
- **The marker log** (`logs/markers.log`, `<instant> <note>; <note>…`): a label is a note's
  head before `: `, plus the first word of each token for `refused`, `failed`, `ignored` and
  `skipped` (`refused task+`; a mode note counts once, `refused mode`). Only fixed words
  appear: any other word is `other`, as is a line without an instant or a note without `: `.
- **`since`**: a day in the configured zone. Tasks by `started_at`, turns by their opener's
  timestamp (an undated opener doesn't count), log lines by their instant (an undated one
  doesn't count).
"""

import json
import sqlite3
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, tzinfo
from pathlib import Path
from typing import Any

from memjoin.core.clock import format_instant, parse_instant
from memjoin.core.marker import TaskStart, parse_marker
from memjoin.core.paths import MARKER_LOG
from memjoin.core.start_line import (
    is_skipped,
    opens_turn,
    read_blocks,
    start_line_tasks,
    task_lines,
)
from memjoin.core.turn_waits import entry_time

TRANSCRIPTS = "transcripts"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# Only a mode's `until` date depends on today; a task start never does, so any fixed day gives
# the same counts.
_TODAY = date(2000, 1, 1)
_WHOLE = frozenset(
    {
        "unknown like",
        "unknown domain",
        "prediction failed",
        "ignored at start",
        "ignored caught up",
        "untimed turn",
    }
)
_PER_WORD = frozenset({"refused", "failed", "ignored", "skipped", "caught up"})
_WORDS = frozenset({"task", "task+", "mode", "wait"})


@dataclass(frozen=True)
class MarkerReport:
    tasks: int
    by_start_line: int
    by_last_line: int
    start_lines: int
    not_read: int
    transcripts: int  # read
    unreadable: int
    log: dict[str, int]
    no_task: int = 0  # start lines the rule takes, yet no task holds their title


def log_counts(text: str, *, since: datetime | None = None) -> dict[str, int]:
    """The marker log's labels and how often each appears (see the module rules)."""
    counts: dict[str, int] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        stamp, _, rest = line.partition(" ")
        try:
            instant: datetime | None = parse_instant(stamp)
        except ValueError:
            instant = None
        if since is not None and (instant is None or instant < since):
            continue
        labels = ["other"] if instant is None else [x for n in rest.split("; ") for x in _labels(n)]
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
    return counts


def _labels(note: str) -> list[str]:
    head, found, tail = note.partition(": ")
    if not found:
        return ["other"]
    if head in _WHOLE:
        return [head]
    if head not in _PER_WORD:
        return ["other"]
    if tail.startswith("mode "):
        return [f"{head} mode"]
    words = [token.split(":")[0] for token in tail.split()]
    return [f"{head} {word if word in _WORDS else 'other'}" for word in words] or ["other"]


def read_entries(path: Path) -> Iterator[object]:
    """A transcript's user and assistant lines, parsed one at a time (bad lines skipped). An
    OSError surfaces while reading."""
    with path.open("rb") as handle:
        for raw in handle:
            if b'"user"' not in raw and b'"assistant"' not in raw:
                continue  # progress, snapshots and the like: never a turn's line
            try:
                yield json.loads(raw)
            except ValueError, RecursionError:
                continue


def start_line_misses(
    entries: Iterable[object],
    *,
    since: datetime | None = None,
    seen: set[str] | None = None,
    titles: Collection[str] | None = None,
) -> tuple[int, int, int]:
    """(start lines, not read, read but no task) over a transcript's turns; lines before the
    first turn don't count. One turn is held at a time. `seen`: the openers' uuids already
    counted (a fork's copy repeats its parent's turns), updated in place. `titles`: every
    task's title, case-folded; None counts no read line as without its task."""
    found = lost = missing = 0
    turn: list[Mapping[str, Any]] | None = None  # one turn's lines; a huge turn is held whole
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if opens_turn(entry):
            if turn is not None:
                counted = _turn_misses(turn, since, seen, titles)
                found, lost, missing = found + counted[0], lost + counted[1], missing + counted[2]
            turn = [entry]
        elif turn is not None:
            turn.append(entry)
    if turn is not None:
        counted = _turn_misses(turn, since, seen, titles)
        found, lost, missing = found + counted[0], lost + counted[1], missing + counted[2]
    return found, lost, missing


def _turn_misses(
    turn: list[Mapping[str, Any]],
    since: datetime | None,
    seen: set[str] | None,
    titles: Collection[str] | None,
) -> tuple[int, int, int]:
    key = turn[0].get("uuid")
    if seen is not None and isinstance(key, str):
        if key in seen:
            return 0, 0, 0
        seen.add(key)
    if since is not None:
        opened = entry_time(turn[0])
        if opened is None or opened < since:
            return 0, 0, 0
    # by position, as the Stop hook reads them: the start line and the mid-turn lines it
    # applies (`last` unknown here: a single-line last text counts as a mid-turn line, which
    # the hindsight rule below would take anyway)
    start, mids = read_blocks(turn, since=_EPOCH)
    read = [b for b in (start, *mids) if b is not None]
    blocks = [
        block
        for entry in turn
        if entry.get("type") == "assistant" and not is_skipped(entry)
        for block in _blocks(entry)
        if block.get("type") == "text" and isinstance(block.get("text"), str)
    ]
    found = lost = missing = 0
    for index, block in enumerate(blocks):
        value = block["text"]
        lines = [value] if index == len(blocks) - 1 else task_lines(value)
        starts = [s for line in lines for s in start_line_tasks(line, today=_TODAY)[0]]
        if not starts:
            continue
        found += 1
        taken = any(block is b for b in read)
        if not taken and not (index == len(blocks) - 1 and _opens_a_task(value)):
            lost += 1  # no timestamp, past the cap: the hook never reads it
            continue
        if titles is not None and any(s.title.casefold() not in titles for s in starts):
            missing += 1  # read by the rule, yet no task holds its title: the hook lost it
    return found, lost, missing


def _opens_a_task(message: str) -> bool:
    marker = parse_marker(message, today=_TODAY)
    return marker is not None and any(isinstance(t, TaskStart) for t in marker.tasks)


def _blocks(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    message = entry.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, Mapping)]


def marker_report(
    conn: sqlite3.Connection, home: Path, *, since: date | None = None, zone: tzinfo | None
) -> MarkerReport:
    """The whole report from the database, the transcript copies and the marker log."""
    start = _day_start(since, zone) if since is not None else None
    query = (
        "SELECT count(*), coalesce(sum(declared_s = 0), 0) FROM tasks "
        "WHERE record_status = 'current'"
    )
    params: tuple[str, ...] = ()
    if start is not None:
        query += " AND started_at >= ?"
        params = (format_instant(start),)
    total, by_start = conn.execute(query, params).fetchone()
    # retracted too; case-folded, as the hook's own repeat check compares them
    titles = {str(row[0]).casefold() for row in conn.execute("SELECT title FROM tasks")}
    found = lost = missing = read = unreadable = 0
    seen: set[str] = set()
    folder = home / TRANSCRIPTS
    for path in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        if not path.is_file():
            unreadable += 1
            continue
        mine = set(seen)  # merged only when the whole file was read
        try:
            counted = start_line_misses(read_entries(path), since=start, seen=mine, titles=titles)
        except OSError:
            unreadable += 1
            continue
        seen = mine
        read += 1
        found, lost, missing = found + counted[0], lost + counted[1], missing + counted[2]
    try:
        log = (home / MARKER_LOG).read_text(encoding="utf-8", errors="replace")
    except OSError:  # missing or unusable: a read-only report, so no log lines
        log = ""
    counts = log_counts(log, since=start)
    return MarkerReport(
        total, by_start, total - by_start, found, lost, read, unreadable, counts, missing
    )


def _day_start(day: date, zone: tzinfo | None) -> datetime:
    """The day's first instant in `zone` (None = the OS zone)."""
    naive = datetime.combine(day, time())
    local = naive.replace(tzinfo=zone) if zone is not None else naive.astimezone()
    return local.astimezone(UTC)
