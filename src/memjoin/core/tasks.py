"""Tasks (slice 5 cycle 8; design chunk 5 "v1 as built"; plan "Decided by Claude").

A task is work Claude declared with a `task+` marker. It is timed by spans (when it was worked
on in which session) and the hook events inside them (`core.active_time`), minus the waits
inside a turn read from the transcript (`core.turn_waits`).

- **Start:** the kind must be one of `TASK_KINDS`; the title passes the write scan
  (`Field.TASK`). The span starts at the session's latest `prompt` (the declaring turn's work
  counts), else now. `declared_s` is that turn's active time so far (the hindsight guard).
  The project, the mode (learn or build, as the session's project has it) and the session's
  model are copied onto the task. `in:` names a current domain (`-` and `_` read as spaces);
  an unknown one is dropped and reported, the task stands. The pace is `by:`, else the kind's
  default, and is set once: nothing later changes it. `like:` is kept only if it names a
  calibration sample of that pace (checked in the insert's transaction); else it is dropped
  and reported, the task stands. What `core.predictors` says now is stored once in
  `task_predictions`; nothing later changes it.
- **done / dropped:** only an active task; every open span closes now; the time is
  recomputed. Without an id: the one task started this turn, else the only task open in this
  session (the event's reason says so); anything else is refused and reported to Claude.
  **continue:** a new span here (none if one is open here); an ended task is reopened.
  **retract** ("not a task"): spans close, nothing else may change it.
- **Time:** `active_s` is a cache, recomputed at every change, when a session ends
  (`close_spans`) and by `recompute_all` (a rule change). Events come in their written order;
  waits come from the transcript copy, else the live transcript; an unreadable one gives none.
- **Idle:** an active task with no work for 7 days is dropped (it never calibrates).
- Provenance: `record_events.task_id`, source `observed` (Claude's marker, not the user's
  statement), with the session.
"""

import json
import math
import re
import sqlite3
import stat
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

from memjoin.core.active_time import (
    CLAUDE,
    WINDOW,
    Event,
    Interval,
    K,
    Parts,
    Span,
    active_intervals,
    task_parts,
    task_seconds,
    turn_pieces,
)
from memjoin.core.calibration import MIN_ACTIVE_S, SAMPLE_WHERE, is_sample, samples
from memjoin.core.checks import Field, Refused, scan
from memjoin.core.clock import Clock, format_instant, parse_instant
from memjoin.core.db import savepoint, swallowed, transaction
from memjoin.core.devices import of_pc
from memjoin.core.durations import format_duration
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.ids import MAX_ID, new_uuid
from memjoin.core.injections import seen_refs
from memjoin.core.knowledge import Knowledge
from memjoin.core.learning import learning_settings
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.memory import Memory, Provenance, Source
from memjoin.core.predictors import Predictions, predict
from memjoin.core.render import project_here, task_text
from memjoin.core.sensitivity import Sensitivity
from memjoin.core.start_line import (
    MID_TURN_LINES,
    interrupted_start_texts,
    line_items,
    start_line_tasks,
    tail_entries,
    task_lines,
    turn_start_lines,
    turn_task_lines,
)
from memjoin.core.task_kinds import PACES, SPLIT_KINDS, TASK_KINDS, Pace, default_pace
from memjoin.core.task_size import Part, measure
from memjoin.core.transcripts import copy_path
from memjoin.core.turn_waits import HAND_BACK_TAGS, hand_back_times, transcript_waits

IDLE = timedelta(days=7)
# Bytes; a bigger transcript gives no waits and no size (fail open). 50 MB was too low: a chat
# outgrew it, and a recompute would have counted a 52 min question (2026-12-15). Reading 51 MB
# took 0.14 s; its tool lines, two thirds of it, are held parsed, which the limit bounds.
MAX_TRANSCRIPT = 200 * 1024 * 1024
HAND_BACK_SLACK = timedelta(seconds=3)  # from a hand-back's line to its prompt event (2 s seen)
KEPT_TRANSCRIPTS = 4  # parsed transcripts kept for reuse
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.ASCII)


@dataclass(frozen=True)
class Task:
    id: int
    uuid: str
    title: str
    kind: str
    domain_id: int | None
    mode: str
    pace: Pace
    model: str | None
    episode_id: int | None
    estimate_min: float | None
    declared_s: int
    status: str
    started_at: datetime
    ended_at: datetime | None
    active_s: int
    todo_uuid: str | None
    record_status: str
    recorded_at: datetime
    like_task_id: int | None


@dataclass(frozen=True)
class Started:
    task: Task
    domain_unknown: bool  # `in:` named no current domain; the task stands without one
    repeated: bool = False  # the same task+ again in its session: the existing task
    like_unknown: bool = False  # `like:` named no sample of the pace; the task stands
    prediction_failed: str | None = None  # why nothing was stored: a type name or `unusable`


def open_tasks(conn: sqlite3.Connection) -> list[Task]:
    """Active, current tasks, the newest first (the card's row 9); read-only."""
    rows = conn.execute(
        "SELECT * FROM tasks WHERE status = 'active' AND record_status = 'current' ORDER BY id DESC"
    ).fetchall()
    return [_task(r) for r in rows]


UNTIMED_TURN_S = 600  # a turn of this much work with no task of the session over it


def running_task_ids(conn: sqlite3.Connection) -> set[int]:
    """The open tasks that are counting time now: an open span in a session that isn't
    forgotten (any session: a compaction mid-task, a second live session). The card shows the
    rest as paused (owner, 2026-11-17). A crashed session's span stays open until the sweep,
    which runs after the card is built, so that card still says running; read-only."""
    rows = conn.execute(
        "SELECT DISTINCT sp.task_id FROM task_spans sp "
        "JOIN sessions s ON s.id = sp.session_id JOIN tasks t ON t.id = sp.task_id "
        "WHERE sp.ended_at IS NULL AND s.forgotten_at IS NULL "
        "AND t.status = 'active' AND t.record_status = 'current'"
    ).fetchall()
    return {int(r[0]) for r in rows}


def open_task_folders(conn: sqlite3.Connection) -> dict[int, str]:
    """Where each open task started: the folder of its first span's session, or no entry
    (no span, a forgotten session). Finds the project of a task started before its folder
    was one, without rewriting the task."""
    return _first_folders(conn, "status = 'active' AND record_status = 'current'", ())


def _first_folders(
    conn: sqlite3.Connection, where: str, params: tuple[object, ...]
) -> dict[int, str]:
    """The first span's folder of the tasks `where` selects (a condition on `tasks` alone)."""
    rows = conn.execute(
        "SELECT sp.task_id, s.cwd FROM task_spans sp JOIN sessions s ON s.id = sp.session_id "
        f"WHERE sp.task_id IN (SELECT id FROM tasks WHERE {where}) "
        "AND s.forgotten_at IS NULL AND s.cwd IS NOT NULL "
        "AND sp.id = (SELECT min(id) FROM task_spans WHERE task_id = sp.task_id)",
        params,
    ).fetchall()
    return {r["task_id"]: r["cwd"] for r in rows}


def past_samples(conn: sqlite3.Connection) -> list[Task]:
    """Every calibration sample of either pace, the newest first (the card's last row): all of
    them, because the card filters by project and only then cuts; read-only."""
    rows = conn.execute(
        f"SELECT * FROM tasks WHERE {SAMPLE_WHERE} ORDER BY id DESC", (MIN_ACTIVE_S,)
    ).fetchall()
    return [_task(r) for r in rows]


def sample_folders(conn: sqlite3.Connection) -> dict[int, str]:
    """Where each sample started, as `open_task_folders` finds it for an open task."""
    return _first_folders(conn, SAMPLE_WHERE, (MIN_ACTIVE_S,))


class NoSingleTask(InvalidOperation):
    """`task done` without an id, and no single task it can mean."""


def _open_here(conn: sqlite3.Connection, session_id: int) -> list[int]:
    """The active, current tasks with an open span in this session, oldest first."""
    rows = conn.execute(
        "SELECT DISTINCT t.id FROM tasks t JOIN task_spans s ON s.task_id = t.id "
        "WHERE s.session_id = ? AND s.ended_at IS NULL AND t.status = 'active' "
        "AND t.record_status = 'current' ORDER BY t.id",
        (session_id,),
    ).fetchall()
    return [int(r[0]) for r in rows]


def _ended_since(task: Task, when: datetime) -> bool:
    """Whether the task ended at or after `when`: a change at `when` was applied already."""
    return task.ended_at is not None and task.ended_at >= when


def _task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        uuid=row["uuid"],
        title=row["title"],
        kind=row["kind"],
        domain_id=row["domain_id"],
        mode=row["mode"],
        pace=row["pace"],
        model=row["model"],
        episode_id=row["episode_id"],
        estimate_min=row["estimate_min"],
        declared_s=row["declared_s"],
        status=row["status"],
        started_at=parse_instant(row["started_at"]),
        ended_at=parse_instant(row["ended_at"]) if row["ended_at"] else None,
        active_s=row["active_s"],
        todo_uuid=row["todo_uuid"],
        record_status=row["record_status"],
        recorded_at=parse_instant(row["recorded_at"]),
        like_task_id=row["like_task_id"],
    )


class Tasks:
    def __init__(
        self,
        conn: sqlite3.Connection,
        clock: Clock,
        zone: tzinfo | None,
        transcripts: Path,
        *,
        ends: Mapping[str, int | None] | None = None,
        device: int | None = None,
    ) -> None:
        """`ends`: how far each session's file is read. `device`: the PC whose sessions
        `ended_with_open_spans` is about; None: this machine's own."""
        self._conn = conn
        self._clock = clock
        self._zone = zone
        self._transcripts = transcripts
        self._ends = ends or {}
        self._device = device
        self._parsed: dict[Path, tuple[tuple[int, int], list[object]]] = {}

    def swallowed(self, exc: BaseException) -> None:
        """Called by code that goes on after an error (`db.swallowed`)."""
        swallowed(self._conn, exc)

    # --- writes ---

    def start(
        self,
        start: TaskStart,
        *,
        session_id: int,
        forecast: bool = False,
        began: datetime | None = None,
        earliest: datetime | None = None,
    ) -> Started:
        """A task from a marker. `forecast`: declared on the start line, before any work, so
        `declared_s` is 0 and the hindsight guard never drops it (cycle 18a). `began`: a
        mid-turn task line's instant (plan 0012), clamped to the turn; else the turn's prompt.
        `earliest`: an earlier floor for `began` than the turn's prompt (an Esc'd turn's start
        line, caught up at the next Stop; 2026-11-27).
        A task this session started at that instant with the same title, kind and estimate is
        that task (a Stop run twice), as is the same one still open here."""
        _check(start)
        session = self._session(session_id)
        now = self._now()
        began = self._within_turn(session_id, now, began, earliest=earliest)
        same = self._started_at(start, session_id, began) or self._same_open_task(start, session_id)
        if same is not None:
            return Started(same, False, repeated=True)
        memory = Memory(self._conn, self._clock, self._zone)
        here = project_here(memory.episodes(), session["cwd"], memory.places())
        mode = learning_settings(memory, project_id=here.id if here else None).mode.mode
        domain_id, unknown = None, False
        if start.domain is not None:
            knowledge = Knowledge(self._conn, self._clock)
            # as written first (`front-end`), then with `-`/`_` as spaces (`data_science`)
            domain = knowledge.domain_named(start.domain) or knowledge.domain_named(
                start.domain.replace("-", " ").replace("_", " ")
            )
            domain_id, unknown = (domain.id, False) if domain else (None, True)
        declared = self._seconds([Span(session_id, began, now)], until=now)
        pace = start.pace or default_pace(start.kind)
        with transaction(self._conn):
            like = start.like
            if like is not None and not is_sample(self._conn, like, pace):
                like = None
            cur = self._conn.execute(
                "INSERT INTO tasks (uuid, title, kind, domain_id, mode, pace, model, episode_id, "
                "estimate_min, declared_s, started_at, active_s, todo_uuid, recorded_at, "
                "like_task_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    new_uuid(),
                    start.title,
                    start.kind,
                    domain_id,
                    mode,
                    pace,
                    session["model"],
                    here.id if here else None,
                    float(start.minutes),
                    0 if forecast else declared,
                    format_instant(began),
                    declared,
                    start.todo,
                    format_instant(now),
                    like,
                ),
            )
            assert cur.lastrowid is not None
            task_id = cur.lastrowid
            self._open_span(task_id, session_id, began)
            self._pause_others(task_id, session_id, began)
            self._event(task_id, "created", session_id, None, now)
            failed = self._store_predictions(task_id, start, session["model"])
        like_unknown = start.like is not None and like is None
        return Started(
            self.task(task_id), unknown, like_unknown=like_unknown, prediction_failed=failed
        )

    def _store_predictions(self, task_id: int, start: TaskStart, model: str | None) -> str | None:
        """What is predicted now, once (phase 4 cycle 12c). A prediction must never cost the
        measured task: any failure, or a value the table can't hold, writes less, not an
        error, and is returned for the log as the exception's type name only (wave 2, 0.1;
        `unusable` for a value the table can't hold). Under 3 samples nothing is predicted,
        which is no failure."""
        try:
            predicted = predict_start(self._conn, start, model=model)
        except Exception as exc:  # a bug in a predictor too; BaseException still passes
            self.swallowed(exc)
            return type(exc).__name__
        if predicted.combined is None:
            return None
        combined = _usable(predicted.combined)
        if combined is None:
            return "unusable"
        try:
            with savepoint(self._conn):  # a failed insert must not roll the task back
                self._conn.execute(
                    "INSERT INTO task_predictions (task_id, kind_min, scaled_min, curve_min, "
                    "like_min, combined_min) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        task_id,
                        _usable(predicted.kind),
                        _usable(predicted.scaled),
                        _usable(predicted.curve),
                        _usable(predicted.like),
                        combined,
                    ),
                )
        except sqlite3.Error as exc:
            self.swallowed(exc)
            return type(exc).__name__
        return None

    def apply(self, change: TaskChange, *, session_id: int, at: datetime | None = None) -> Task:
        """A task change from a marker. `at`: a mid-turn task line's instant (plan 0012),
        clamped to the turn: the end (or a `continue`'s span) happens then, the event is
        recorded now, and a change already applied at or after it is a repeat, skipped."""
        self._session(session_id)
        now = self._now()
        when = now if at is None else self._within_turn(session_id, now, at)
        task_id, note = change.task_id, None
        if task_id is None and change.action == "pause":
            task_id = self._only_open_here(session_id)
        elif task_id is None:
            task_id, note = self._end_without_an_id(
                session_id, now, at=when if at is not None else None
            )
        task = self._live(task_id)
        if at is not None and task.status != "active" and _ended_since(task, when):
            return task  # applied already: a Stop run twice
        if at is not None:
            when = max(when, task.started_at)  # never an end before the task's own start
            if self._resumed_since(change.action, task.id, session_id, when):
                return task  # applied already: a Stop run twice
        with transaction(self._conn):
            if change.action in ("done", "dropped"):
                if task.status != "active":
                    raise InvalidOperation(f"t{task.id} is {task.status} already")
                self._end(task.id, change.action, when, session_id, note=note, recorded=now)
            elif change.action == "pause":
                if task.status != "active":
                    raise InvalidOperation(f"t{task.id} is {task.status} already")
                self._pause_here(task.id, session_id, when)
            else:
                if task.status != "active":
                    self._set(task.id, status="active", ended_at=None)
                    self._event(task.id, "reopened", session_id, "continue", now)
                if not self._has_open_span(task.id, session_id):
                    began = when if at is not None else self._turn_start(session_id, now)
                    self._open_span(task.id, session_id, began)
                    self._pause_others(task.id, session_id, began)
            self._store_seconds(task.id)
        return self.task(task.id)

    def retract(self, task_id: int, *, reason: str, provenance: Provenance) -> Task:
        if not reason.strip():
            raise InvalidOperation("a retraction needs a reason")
        self._live(task_id)  # a done task may be retracted too: it then never calibrates
        now = self._now()
        with transaction(self._conn):
            self._close_task_spans(task_id, now)
            self._set(task_id, record_status="retracted")
            self._event(task_id, "retracted", provenance.session_id, reason, now, provenance)
        return self.task(task_id)

    def finish(self, task_id: int, *, provenance: Provenance) -> Task:
        """The user says the task is done (`fix t7 end`): as `done`, from any session or none."""
        task = self._live(task_id)
        if task.status != "active":
            raise InvalidOperation(f"t{task_id} is {task.status} already")
        now = self._now()
        with transaction(self._conn):
            self._end(task_id, "done", now, provenance.session_id, provenance)
        return self.task(task_id)

    def _end(
        self,
        task_id: int,
        status: str,
        now: datetime,
        session_id: int | None,
        provenance: Provenance | None = None,
        note: str | None = None,
        recorded: datetime | None = None,
    ) -> None:
        """done or dropped: every open span closes now, the event, the time. `note` joins the
        event's reason, so an end that had to be inferred can be found again. `recorded`: when
        the event is written, if later than the end (a mid-turn line, applied at the Stop)."""
        self._close_task_spans(task_id, now)
        self._set(task_id, status=status, ended_at=format_instant(now))
        reason = f"{status}: {note}" if note else status
        self._event(task_id, "ended", session_id, reason, recorded or now, provenance)
        self._store_seconds(task_id)
        if status == "done":
            self._store_size(task_id)

    def link(self, task_id: int, todo_uuid: str, *, provenance: Provenance) -> Task:
        """Set the uuid of the to-do the task measures (whole-system item 2), trimmed and
        lowercased. The same link again writes nothing; a new one keeps the old in the event's
        reason. Logged as `confirmed` (the action list has nothing closer; tasks have no
        corrections)."""
        todo = todo_uuid.strip().lower()
        if not _UUID.fullmatch(todo):
            raise InvalidOperation(
                "a to-do link is a uuid like 0190f7e2-9c1a-7c3e-8f00-1a2b3c4d5e6f"
            )
        task = self._live(task_id)
        if task.todo_uuid == todo:
            return task
        reason = f"to-do relinked from {task.todo_uuid}" if task.todo_uuid else "to-do linked"
        now = self._now()
        with transaction(self._conn):
            self._set(task_id, todo_uuid=todo)
            self._event(task_id, "confirmed", provenance.session_id, reason, now, provenance)
        return self.task(task_id)

    def close_spans(self, session_id: int) -> list[int]:
        """At a session's end: its open spans end when it ended (else now), or at its last
        event when that is later: a session ended in the database can still get prompts (held
        by a revert, a failed resume hook), and its later spans then kept 0 s (wave 2, A3.6).
        Those tasks' time is recomputed."""
        session = self._session(session_id)
        at = session["ended_at"] or format_instant(self._now())
        if session["ended_at"] is not None:
            last = self._conn.execute(
                "SELECT max(at) FROM time_events WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            at = max(at, last or at)  # ISO instants in one format compare as text
        rows = self._conn.execute(
            "SELECT DISTINCT task_id FROM task_spans WHERE session_id = ? AND ended_at IS NULL "
            "ORDER BY task_id",
            (session_id,),
        ).fetchall()
        ids = [int(r[0]) for r in rows]
        with transaction(self._conn):
            self._conn.execute(
                "UPDATE task_spans SET ended_at = max(?, started_at) "
                "WHERE session_id = ? AND ended_at IS NULL",
                (at, session_id),
            )
            for task_id in ids:
                self._store_seconds(task_id)
        return ids + [t for t in self.settle_unclosed(session_id) if t not in ids]

    def ended_with_open_spans(self) -> list[int]:
        """Ended sessions that still hold open task spans: the session end's detached job
        closes them, and the sweep closes what it missed (wave 2, A2.5)."""
        own, whose = of_pc(self._device)
        rows = self._conn.execute(
            "SELECT DISTINCT sp.session_id FROM task_spans sp JOIN sessions s "
            "ON s.id = sp.session_id WHERE sp.ended_at IS NULL AND s.ended_at IS NOT NULL "
            f"AND {own} ORDER BY sp.session_id",
            whose,
        )
        return [int(r[0]) for r in rows]

    def drop_idle(self, idle: timedelta = IDLE) -> list[Task]:
        """Drop the tasks with no work for longer than `idle`, counted to `_known_until`."""
        now = self._now()
        dropped = []
        rows = self._conn.execute(
            "SELECT id FROM tasks WHERE status = 'active' AND record_status = 'current'"
        ).fetchall()
        for (task_id,) in rows:
            last = self._last_activity(task_id)
            if last is None or self._known_until(task_id, now) - last <= idle:
                continue
            with transaction(self._conn):
                self._close_task_spans(task_id, last)
                self._set(task_id, status="dropped", ended_at=format_instant(now))
                self._event(task_id, "ended", None, "no work for 7 days", now)
                self._store_seconds(task_id)
            dropped.append(self.task(task_id))
        return dropped

    def recompute(self, task_id: int) -> int:
        self.task(task_id)
        with transaction(self._conn):
            return self._store_seconds(task_id)

    def settle_turn(self, session_id: int) -> list[int]:
        """At a Stop: recompute the tasks of this session that ended during the turn just
        stopped. An end inside a turn (`fix t7 end`) stored the time without that turn, which
        only counts once its stop exists (wave 2, A3.3). The ids recomputed."""
        since = self.turn_prompt(session_id)
        if since is None:
            return []
        # ended after the turn's prompt and before its stop: an end at the stop itself (the
        # reply's `task done`) already counted the whole turn
        rows = self._conn.execute(
            "SELECT DISTINCT t.id FROM tasks t JOIN task_spans sp ON sp.task_id = t.id "
            "WHERE sp.session_id = ? AND t.status IN ('done', 'dropped') "
            "AND t.ended_at >= ? AND t.ended_at < (SELECT max(at) FROM time_events "
            "WHERE session_id = ? AND kind = 'stop') ORDER BY t.id",
            (session_id, format_instant(since), session_id),
        ).fetchall()
        ids = [int(r[0]) for r in rows]
        for task_id in ids:
            self.recompute(task_id)
        return ids

    def untimed_turn(self, session_id: int) -> bool:
        """At a Stop, after the task steps: whether Claude's untimed work in this session just
        crossed a multiple of `UNTIMED_TURN_S` (owner, 2026-11-17; summed 2026-11-18). The sum
        is Claude's own turn time (prompt → stop, waits out; never the user's gaps) over the
        consecutive turns back from this one that no current task of this session covers; a
        covered turn ends the walk. It fires when this turn is uncovered and takes the sum over
        10, 20, 30 … min. Stateless: earlier turns are re-measured at each Stop, so a fresher
        transcript can move a crossing (accepted). An interrupted turn (no Stop) is the user's
        and adds nothing; an `end` and resume don't reset the sum. A task of another session
        covers nothing here; one ended by a turn's prompt instant doesn't cover it (A3.8).
        False on a repeated Stop (no `turn_prompt`), with no stop, with a stop before the
        prompt, or when this turn has no Claude time. Under 10 raw minutes no transcript is
        read."""
        since = self.turn_prompt(session_id)
        row = self._conn.execute(
            "SELECT max(at) FROM time_events WHERE session_id = ? AND kind = 'stop'",
            (session_id,),
        ).fetchone()
        if since is None or row[0] is None:
            return False
        stop = parse_instant(row[0])
        events = self._events(session_id)
        claude = [(a, b) for kind, a, b, _ in turn_pieces(events) if kind == CLAUDE]
        if not claude or claude[-1] != (since, stop):
            return False
        summed: list[Interval] = []
        for a, b in reversed(claude):
            if self._covered(session_id, a, b):
                break
            summed.append((a, b))
        if not summed or summed[0] != (since, stop):
            return False  # this turn is covered
        if sum((b - a).total_seconds() for a, b in summed) < UNTIMED_TURN_S:
            return False  # the cheap guard: no transcript read
        counted = active_intervals(events, self._pauses(session_id))
        net = [_overlap(counted, turn) for turn in summed]
        after = sum(net)
        before = after - net[0]
        return before // UNTIMED_TURN_S < after // UNTIMED_TURN_S

    def _covered(self, session_id: int, prompt: datetime, stop: datetime) -> bool:
        """A current task of this session has a span over the turn, not ended by its prompt."""
        row = self._conn.execute(
            "SELECT 1 FROM task_spans sp JOIN tasks t ON t.id = sp.task_id "
            "WHERE sp.session_id = ? AND t.record_status = 'current' AND sp.started_at <= ? "
            "AND (sp.ended_at IS NULL OR sp.ended_at > ?) AND (t.ended_at IS NULL OR "
            "t.ended_at > ?) LIMIT 1",
            (session_id, format_instant(stop), format_instant(prompt), format_instant(prompt)),
        ).fetchone()
        return row is not None

    def settle_unclosed(self, session_id: int) -> list[int]:
        """Recompute this session's tasks that ended after its last Stop: a turn that got no
        Stop (an Esc, a session end) only gets its bound from the next prompt or the end, and
        a task ended inside it (`fix t7 end`) kept its time without that turn (wave 2, A3.R2).
        An end at a Stop (`task done`) is not after it, so it isn't recomputed again."""
        last = self._conn.execute(
            "SELECT max(at) FROM time_events WHERE session_id = ? AND kind = 'stop'",
            (session_id,),
        ).fetchone()[0]
        rows = self._conn.execute(
            "SELECT DISTINCT t.id FROM tasks t JOIN task_spans sp ON sp.task_id = t.id "
            "WHERE sp.session_id = ? AND t.status IN ('done', 'dropped') "
            "AND (? IS NULL OR t.ended_at > ?) ORDER BY t.id",
            (session_id, last, last),
        ).fetchall()
        ids = [int(r[0]) for r in rows]
        for task_id in ids:
            self.recompute(task_id)
        return ids

    def recompute_all(self) -> int:
        """Every task, retracted ones included (their time stays true history)."""
        ids = [int(r[0]) for r in self._conn.execute("SELECT id FROM tasks ORDER BY id")]
        cache: dict[int, tuple[list[Event], list[Interval]]] = {}
        with transaction(self._conn):
            for task_id in ids:
                self._store_seconds(task_id, cache)
        return len(ids)

    # --- reads ---

    def task(self, task_id: int) -> Task:
        row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise RecordNotFound(f"no task t{task_id}")
        return _task(row)

    # --- helpers ---

    def _same_open_task(self, start: TaskStart, session_id: int) -> Task | None:
        """Hooks retry and a marker line can repeat: the same title (case-folded), kind and
        estimate, active and current with an open span in this session, is that task. Hook
        calls for one session run one at a time, so the check and the insert need not share
        a transaction."""
        rows = self._conn.execute(
            "SELECT t.* FROM tasks t JOIN task_spans s ON s.task_id = t.id "
            "WHERE s.session_id = ? AND s.ended_at IS NULL AND t.status = 'active' "
            "AND t.record_status = 'current' AND t.kind = ? AND t.estimate_min = ?",
            (session_id, start.kind, float(start.minutes)),
        ).fetchall()
        title = start.title.casefold()
        return next((_task(r) for r in rows if r["title"].casefold() == title), None)

    def _now(self) -> datetime:
        return parse_instant(format_instant(self._clock.now()))

    def _session(self, session_id: int) -> sqlite3.Row:
        row: sqlite3.Row | None = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise RecordNotFound(f"no session s{session_id}")
        return row

    def _live(self, task_id: int) -> Task:
        task = self.task(task_id)
        if task.record_status != "current":
            raise InvalidOperation(f"t{task_id} is {task.record_status}")
        return task

    def turn_prompt(self, session_id: int) -> datetime | None:
        """This turn's prompt time, at its Stop: the latest prompt with exactly one stop after
        it (the one just written). None when the turn has no prompt event of its own."""
        row = self._conn.execute(
            "SELECT p.at, (SELECT count(*) FROM time_events s WHERE s.session_id = p.session_id "
            "AND s.kind = 'stop' AND s.id > p.id) FROM time_events p "
            "WHERE p.session_id = ? AND p.kind = 'prompt' ORDER BY p.id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        return parse_instant(row[0]) if row is not None and row[1] == 1 else None

    def last_stop(self, session_id: int) -> datetime | None:
        """The session's latest stop: at a Stop this one, whose event is written before any
        task line is read."""
        row = self._conn.execute(
            "SELECT max(at) FROM time_events WHERE session_id = ? AND kind = 'stop'",
            (session_id,),
        ).fetchone()
        return parse_instant(row[0]) if row[0] else None

    def interrupted_prompts(self, session_id: int) -> list[datetime]:
        """At a turn's Stop, the prompts of the turns before it that got no Stop (an Esc ends a
        turn without one; owner, 2026-11-27): those after the latest stop, start or end before
        this turn's prompt, oldest first. None when the turn has no prompt of its own
        (`turn_prompt`); a prompt before a start (a killed terminal, a resume) is not one."""
        if self.turn_prompt(session_id) is None:
            return []
        rows = self._conn.execute(
            "WITH p AS (SELECT max(id) AS id FROM time_events WHERE session_id = ? "
            "AND kind = 'prompt'), "
            "b AS (SELECT coalesce(max(e.id), 0) AS id FROM time_events e, p "
            "WHERE e.session_id = ? AND e.kind IN ('stop', 'start', 'end') AND e.id < p.id) "
            "SELECT e.at FROM time_events e, p, b WHERE e.session_id = ? AND e.kind = 'prompt' "
            "AND e.id > b.id AND e.id < p.id ORDER BY e.id",
            (session_id, session_id, session_id),
        ).fetchall()
        return [parse_instant(r[0]) for r in rows]

    def _end_without_an_id(
        self, session_id: int, now: datetime, *, at: datetime | None = None
    ) -> tuple[int, str | None]:
        """At the line's instant `at` (plan 0012, R1 and R2; the Stop's when None): among the
        tasks this session created this turn, the ones started before `at` that are still
        active or ended at or after it. One: that task (an ended one is a repeat: `apply`
        skips it on a mid-turn line and refuses it at the Stop). None, with some created this
        turn: refused, never a fall back to an older task. None created this turn: the only
        task open in this session. Two or more: refused."""
        when = format_instant(now if at is None else at)
        turn = format_instant(self._turn_start(session_id, now))
        # created this turn; one ended by the prompt's second is no task of this turn (A3.8)
        rows = self._conn.execute(
            "SELECT DISTINCT t.id, t.status, t.started_at, t.ended_at FROM tasks t "
            "JOIN record_events e ON e.task_id = t.id AND e.action = 'created' "
            "WHERE e.session_id = ? AND e.recorded_at >= ? AND t.record_status = 'current' "
            "AND (t.status = 'active' OR t.ended_at > ?) ORDER BY t.id",
            (session_id, turn, turn),
        ).fetchall()

        def before(started: str) -> bool:
            # mid-turn, strictly: a task started on this very line can't be the one ended;
            # at the Stop, one started in its second still counts (a turn under a second)
            return started < when if at is not None else started <= when

        def fit(candidates: list[sqlite3.Row]) -> list[int]:
            return [
                int(r["id"])
                for r in candidates
                if before(r["started_at"])
                and (
                    r["status"] == "active" or (r["ended_at"] is not None and r["ended_at"] >= when)
                )
            ]

        # a task caught up from an Esc'd turn (2026-11-27) was created this turn but began
        # before it: it counts only when no task that began in this turn fits
        fits = fit([r for r in rows if r["started_at"] >= turn]) or fit(rows)
        if len(fits) == 1:
            return fits[0], None
        if fits:
            raise NoSingleTask(f"{len(fits)} tasks started this turn; an end needs the id")
        if rows:
            raise NoSingleTask("no task of this turn is open here; an end needs the id")
        here = _open_here(self._conn, session_id)
        if len(here) != 1:
            found = "no task" if not here else f"{len(here)} tasks"
            raise NoSingleTask(f"{found} open in this session; an end needs the id")
        return here[0], "no id, the only open task"

    def _within_turn(
        self,
        session_id: int,
        now: datetime,
        at: datetime | None,
        *,
        earliest: datetime | None = None,
    ) -> datetime:
        """`at` (whole seconds) clamped to [the turn's prompt, now]; None is the prompt.
        `earliest` replaces the turn's prompt as the floor."""
        turn = self._turn_start(session_id, now)
        floor = turn if earliest is None else min(parse_instant(format_instant(earliest)), now)
        if at is None:
            return floor
        return min(max(parse_instant(format_instant(at)), floor), now)

    def _started_at(self, start: TaskStart, session_id: int, began: datetime) -> Task | None:
        """The current task this session started at `began` with the same title (case-folded),
        kind and estimate: a repeated task line (R3)."""
        rows = self._conn.execute(
            "SELECT DISTINCT t.* FROM tasks t JOIN record_events e ON e.task_id = t.id "
            "AND e.action = 'created' WHERE e.session_id = ? AND t.record_status = 'current' "
            "AND t.kind = ? AND t.estimate_min = ? AND t.started_at = ?",
            (session_id, start.kind, float(start.minutes), format_instant(began)),
        ).fetchall()
        title = start.title.casefold()
        return next((_task(r) for r in rows if r["title"].casefold() == title), None)

    def _turn_start(self, session_id: int, now: datetime) -> datetime:
        row = self._conn.execute(
            "SELECT max(at) FROM time_events WHERE session_id = ? AND kind = 'prompt' AND at <= ?",
            (session_id, format_instant(now)),
        ).fetchone()
        return parse_instant(row[0]) if row[0] else now

    def _set(self, task_id: int, **values: Any) -> None:
        assignments = ", ".join(f"{column} = ?" for column in values)
        self._conn.execute(
            f"UPDATE tasks SET {assignments} WHERE id = ?", [*values.values(), task_id]
        )

    def _open_span(self, task_id: int, session_id: int, began: datetime) -> None:
        self._conn.execute(
            "INSERT INTO task_spans (task_id, session_id, started_at) VALUES (?, ?, ?)",
            (task_id, session_id, format_instant(began)),
        )

    def _pause_others(self, keep: int, session_id: int, at: datetime) -> None:
        """One task counts at a time in a session (owner, 2026-11-18): opening a span for `keep`
        (a new task or a `continue`) ends every other open span of this session at `at`. The
        others stay active, shown as paused; their spans in other sessions stay open. No event:
        the span end is the record."""
        for other in _open_here(self._conn, session_id):
            if other != keep:
                self._pause_here(other, session_id, at)

    def _pause_here(self, task_id: int, session_id: int, at: datetime) -> None:
        """The task's open span in this session ends at `at` (never before it began), and its
        time is re-stored; no open span here changes nothing. The task stays active."""
        self._conn.execute(
            "UPDATE task_spans SET ended_at = max(?, started_at) "
            "WHERE task_id = ? AND session_id = ? AND ended_at IS NULL",
            (format_instant(at), task_id, session_id),
        )
        self._store_seconds(task_id)

    def _only_open_here(self, session_id: int) -> int:
        """A bare `task pause`: the one task open in this session (owner, 2026-12-01)."""
        here = _open_here(self._conn, session_id)
        if len(here) != 1:
            found = "no task" if not here else f"{len(here)} tasks"
            raise NoSingleTask(f"{found} open in this session; a pause needs the id")
        return here[0]

    def _resumed_since(self, action: str, task_id: int, session_id: int, when: datetime) -> bool:
        """A `continue` or `pause` at `when` met again: the task has a span in this session
        that began at or after it (a `continue`), or an open one that began after it (a
        `pause`; it would cut a later span short)."""
        if action not in ("continue", "pause"):
            return False
        later = "ended_at IS NULL AND started_at > ?" if action == "pause" else "started_at >= ?"
        row = self._conn.execute(
            f"SELECT 1 FROM task_spans WHERE task_id = ? AND session_id = ? AND {later}",
            (task_id, session_id, format_instant(when)),
        ).fetchone()
        return row is not None

    def _has_open_span(self, task_id: int, session_id: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM task_spans WHERE task_id = ? AND session_id = ? AND ended_at IS NULL",
            (task_id, session_id),
        ).fetchone()
        return row is not None

    def _close_task_spans(self, task_id: int, at: datetime) -> None:
        self._conn.execute(
            "UPDATE task_spans SET ended_at = max(?, started_at) "
            "WHERE task_id = ? AND ended_at IS NULL",
            (format_instant(at), task_id),
        )

    def _event(
        self,
        task_id: int,
        action: str,
        session_id: int | None,
        reason: str | None,
        now: datetime,
        provenance: Provenance | None = None,
    ) -> None:
        source = provenance.source if provenance is not None else Source.OBSERVED
        caller = provenance.caller if provenance is not None else None
        self._conn.execute(
            "INSERT INTO record_events (uuid, task_id, action, session_id, source, reason, "
            "recorded_at, caller) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (new_uuid(), task_id, action, session_id, source, reason, format_instant(now), caller),
        )

    def _last_activity(self, task_id: int) -> datetime | None:
        latest: datetime | None = None
        for span in self._spans(task_id):
            end = span.ended_at
            if end is None:
                row = self._conn.execute(
                    "SELECT max(at) FROM time_events WHERE session_id = ?", (span.session_id,)
                ).fetchone()
                end = parse_instant(row[0]) if row[0] else span.started_at
            latest = end if latest is None else max(latest, end)
        return latest

    def _known_until(self, task_id: int, now: datetime) -> datetime:
        """Until when everything done on the task is stored: `now`, or the newest item of a PC
        that worked on it, if that is earlier (a laptop may be offline with more). A PC that
        is gone for good, no outbox of its name in use, holds nothing back."""
        rows = self._conn.execute(
            "SELECT (SELECT last_at FROM devices n WHERE n.name = d.name AND n.last_at IS NOT NULL "
            "ORDER BY n.id DESC LIMIT 1) AS newest FROM task_spans sp "
            "JOIN sessions s ON s.id = sp.session_id JOIN devices d ON d.id = s.device_id "
            "WHERE sp.task_id = ? AND d.name IN "
            "(SELECT name FROM devices WHERE retired_at IS NULL)",
            (task_id,),
        ).fetchall()
        return min([now, *(parse_instant(r[0]) for r in rows if r[0] is not None)])

    def _spans(self, task_id: int) -> list[Span]:
        rows = self._conn.execute(
            "SELECT session_id, started_at, ended_at FROM task_spans WHERE task_id = ? ORDER BY id",
            (task_id,),
        )
        return [
            Span(
                r["session_id"],
                parse_instant(r["started_at"]),
                parse_instant(r["ended_at"]) if r["ended_at"] else None,
            )
            for r in rows
        ]

    def _store_seconds(
        self, task_id: int, cache: dict[int, tuple[list[Event], list[Interval]]] | None = None
    ) -> int:
        """`active_s`, and with it `alone_s` for a task the split covers (else NULL), in one
        UPDATE, so the column's `alone_s <= active_s` check always holds."""
        spans = self._spans(task_id)
        if not self._splits(task_id):
            seconds = self._seconds(spans, cache=cache, carry=self._carries(task_id))
            self._set(task_id, active_s=seconds, alone_s=None)
            return seconds
        events, pauses = self._session_times(spans, cache)
        parts = task_parts(spans, events, pauses=pauses, carry=True)
        self._set(task_id, active_s=parts.total_s, alone_s=parts.alone_s)
        return parts.total_s

    def parts(
        self,
        task_id: int,
        *,
        window: timedelta = WINDOW,
        k: int = K,
        cache: dict[int, tuple[list[Event], list[Interval]]] | None = None,
    ) -> Parts:
        """A task's time by kind under a reply window w and cap k, from the events and waits
        as they are now; stores nothing (`time-check`'s breakdown and what-if grid)."""
        spans = self._spans(task_id)
        events, pauses = self._session_times(spans, cache)
        carry = self._carries(task_id)
        return task_parts(spans, events, pauses=pauses, window=window, k=k, carry=carry)

    def seconds_now(self, task_id: int) -> int:
        """The task's time up to now, without storing it (an open span runs to now)."""
        spans = self._spans(task_id)
        return self._seconds(spans, until=self._now(), carry=self._carries(task_id))

    def _carries(self, task_id: int) -> bool:
        """A user-paced task carries a declared wait over its spans (owner, 2026-11-18)."""
        row = self._conn.execute("SELECT pace FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return row is not None and row[0] == "user"

    def _splits(self, task_id: int) -> bool:
        """The alone / with-Claude split covers reading and exercise at the user's pace."""
        row = self._conn.execute("SELECT kind, pace FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return row is not None and row[0] in SPLIT_KINDS and row[1] == "user"

    def _seconds(
        self,
        spans: Sequence[Span],
        until: datetime | None = None,
        cache: dict[int, tuple[list[Event], list[Interval]]] | None = None,
        carry: bool = False,
    ) -> int:
        events, pauses = self._session_times(spans, cache)
        return task_seconds(spans, events, until=until, pauses=pauses, carry=carry)

    def _session_times(
        self,
        spans: Sequence[Span],
        cache: dict[int, tuple[list[Event], list[Interval]]] | None,
    ) -> tuple[dict[int, list[Event]], dict[int, list[Interval]]]:
        """The events and waits of the spans' sessions, read once into `cache`."""
        cache = {} if cache is None else cache
        for sid in {span.session_id for span in spans}:
            if sid not in cache:
                lines = self._freshest_lines(self._session(sid)) or []
                events = _marked(self._events(sid), hand_back_times(lines))
                cache[sid] = (events, transcript_waits(lines))
        return {sid: cache[sid][0] for sid in cache}, {sid: cache[sid][1] for sid in cache}

    def _events(self, session_id: int) -> list[Event]:
        rows = self._conn.execute(
            "SELECT kind, at, window_s FROM time_events WHERE session_id = ? ORDER BY id",
            (session_id,),
        )
        return [Event(r["kind"], parse_instant(r["at"]), r["window_s"]) for r in rows]

    def _pauses(self, session_id: int) -> list[Interval]:
        lines = self._freshest_lines(self._session(session_id))
        return [] if lines is None else transcript_waits(lines)

    def _copy_of(self, session: sqlite3.Row) -> Path | None:
        if session["copied_at"] is None:
            return None
        try:
            return copy_path(self._transcripts, session["ext_id"])
        except ValueError:
            return None

    def _tool_lines(self, path: Path, end: int | None = None) -> list[object] | None:
        """The parsed lines of a transcript that can hold a tool use or a hand-back; None if it
        can't be read or is too big. A finish needs them twice inside its transaction, so an
        unchanged file is parsed once; a few files at most are kept, since `recompute_all`
        walks them all. `end`: only the file's first `end` bytes (`transcript_end`)."""
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                return None
            size = info.st_size if end is None else min(end, info.st_size)
            if size > MAX_TRANSCRIPT:
                return None
            stamp = (info.st_mtime_ns, size)
            kept = self._parsed.get(path)
            if kept is not None and kept[0] == stamp:
                return kept[1]
            with path.open("rb") as handle:  # skip the lines no reader needs unparsed
                parsed = [_json(raw) for raw in _first(handle, size) if _needed(raw)]
        except ValueError:  # a NUL in the path
            return None
        except OSError as exc:
            self.swallowed(exc)
            return None
        found = [line for line in parsed if line is not None]
        if len(self._parsed) >= KEPT_TRANSCRIPTS:
            self._parsed.clear()
        self._parsed[path] = (stamp, found)
        return found

    def _store_size(self, task_id: int) -> None:
        """How big a finished task of Claude's was (phase 4 cycle 12d). Replaces an earlier
        size, so it stays the partner of the real time. Unknown is not zero: if a transcript
        can't be read nothing is written, and no failure here ever costs the `done`."""
        if self.task(task_id).pace != "claude":
            return
        try:
            parts = self._size_parts(task_id)
            if parts is None:
                return
            size = measure(parts)
            self._conn.execute(
                "INSERT INTO task_sizes (task_id, files, lines, tool_calls, turns) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (task_id) DO UPDATE SET "
                "files = excluded.files, lines = excluded.lines, "
                "tool_calls = excluded.tool_calls, turns = excluded.turns",
                (task_id, size.files, size.lines, size.tool_calls, size.turns),
            )
        except (OSError, ValueError, ArithmeticError, sqlite3.Error) as exc:
            self.swallowed(exc)
            return

    def _size_parts(self, task_id: int) -> list[Part] | None:
        windows: dict[int, list[Interval]] = {}
        for span in self._spans(task_id):
            if span.ended_at is not None:  # always, here: `_end` has closed every span
                windows.setdefault(span.session_id, []).append((span.started_at, span.ended_at))
        parts = []
        for session_id, closed in windows.items():
            entries = self._freshest_lines(self._session(session_id))
            if entries is None:
                return None
            parts.append(Part(entries, self._events(session_id), closed))
        return parts

    def _freshest_lines(self, session: sqlite3.Row) -> list[object] | None:
        """The live transcript while it exists, else the copy, for waits and sizes alike: a
        copy can be older (one made at a compaction or checkpoint, and at a session's end the
        time is stored before its final copy lands; wave 2, A3.1), and transcripts only grow.
        Never whichever is larger, and a live file that can't be read or is too big is unknown
        (no waits, no size), not a reason to count from an older copy. Another PC's session
        has only the file here (`transcript_src` is a path on that PC), read no further than
        `ends` says for it (None: that PC had no file yet)."""
        if session["device_id"] is not None:
            return self._sent_lines(session["ext_id"])
        live = Path(session["transcript_src"]) if session["transcript_src"] else None
        if live is not None and live.is_file():
            return self._tool_lines(live)
        copy = self._copy_of(session)
        return self._tool_lines(copy) if copy is not None else None

    def _sent_lines(self, ext_id: str) -> list[object] | None:
        end = self._ends.get(ext_id)
        if ext_id in self._ends and end is None:
            return None
        try:
            return self._tool_lines(copy_path(self._transcripts, ext_id), end)
        except ValueError:
            return None


def predict_start(conn: sqlite3.Connection, start: TaskStart, *, model: str | None) -> Predictions:
    """What a task with this start would be predicted now: the one computation behind the
    stored row (`Tasks.start`) and the user's task line (cycle 13). `like` counts only when it
    names a sample of the task's pace, as `Tasks.start` checks it. Read-only."""
    pace = start.pace or default_pace(start.kind)
    like_min = None
    if start.like is not None and is_sample(conn, start.like, pace):
        row = conn.execute("SELECT active_s FROM tasks WHERE id = ?", (start.like,)).fetchone()
        like_min = float(row[0]) / 60
    return predict(
        samples(conn)[0], start.kind, start.minutes, pace=pace, model=model, like_min=like_min
    )


def _usable(minutes: float | None) -> float | None:
    """A value the predictions table can hold, else None."""
    return minutes if minutes is not None and 0 < minutes < math.inf else None


def start_refused(start: TaskStart) -> bool:
    """`Tasks.start` would refuse this start before storing anything (its title trips the
    write scan, …): the display then shows it as written (wave 2, A3.12). Pure."""
    try:
        _check(start)
    except InvalidOperation:  # `Refused` is one
        return True
    return False


def _check(start: TaskStart) -> None:
    """What the marker already bounds, checked again for any other caller."""
    if start.kind not in TASK_KINDS:
        raise InvalidOperation(f"unknown task kind {start.kind!r}")
    title = start.title.strip()
    if not title or title != start.title or not title.isprintable():
        raise InvalidOperation("a task title is 1 to 80 printable characters, trimmed")
    minutes = start.minutes
    if not isinstance(minutes, int) or isinstance(minutes, bool) or not 1 <= minutes <= 1440:
        raise InvalidOperation("a task estimate is 1 to 1440 whole minutes")
    if start.todo is not None and not _UUID.fullmatch(start.todo):
        raise InvalidOperation("a to-do link is a lowercase uuid")
    if start.pace is not None and start.pace not in PACES:
        raise InvalidOperation("a task's pace is claude or user")
    like = start.like
    if like is not None and (
        not isinstance(like, int) or isinstance(like, bool) or not 1 <= like <= MAX_ID
    ):
        raise InvalidOperation("a task's like is a task id")
    findings = scan(Field.TASK, title)
    if findings:
        raise Refused(findings)


def _first(lines: Iterable[bytes], size: int) -> Iterator[bytes]:
    """The lines that begin within the first `size` bytes."""
    for raw in lines:
        if size <= 0:
            return
        size -= len(raw)
        yield raw


def _needed(raw: bytes) -> bool:
    """A raw transcript line that can hold a tool use, its result or a hand-back (a copy has
    spaces after the colons, the live file hasn't)."""
    if b'"tool_' in raw:
        return True
    return b'"user"' in raw and any(tag in raw for tag in HAND_BACK_TAGS)


def _marked(events: list[Event], hand_backs: list[datetime]) -> list[Event]:
    """The events with each prompt that a hand-back wrote marked as one: its line is stamped up
    to `HAND_BACK_SLACK` before the prompt's event, or later within the event's own second (an
    event is cut to whole seconds). A line later than that came in the turn the user opened."""

    def wrote(at: datetime) -> bool:
        return any(timedelta(seconds=-1) < at - line <= HAND_BACK_SLACK for line in hand_backs)

    return [
        replace(event, hand_back=True) if event.kind == "prompt" and wrote(event.at) else event
        for event in events
    ]


def _json(raw: bytes) -> object | None:
    try:
        value: object = json.loads(raw.decode("utf-8", errors="replace"))
        return value
    except ValueError, RecursionError:
        return None


def apply_marker_tasks(
    tasks: Tasks,
    items: Sequence[TaskStart | TaskChange],
    *,
    session_id: int,
    forecast: bool = False,
    on_refused_end: Callable[[], None] | None = None,
    at: datetime | None = None,
    earliest: datetime | None = None,
    on_new: Callable[[], None] | None = None,
) -> list[str]:
    """The task segments of one reply's marker line, in order, each on its own: a refused one
    blocks no other. Only the first change to a task applies; later ones in the same line are
    ignored, and so is any id-less change after the first (each is resolved afresh, so a
    repeated `task done` would end another task; wave 2, A3.8). `at`: a mid-turn task line's
    instant (plan 0012): its starts begin and its changes happen then. `earliest`: the floor
    for a start's instant (`Tasks.start`). `on_new`: called for each start that made a task
    (not a repeat). Returns log notes made of first words and lengths only (titles never)."""
    notes: list[str] = []
    changed: dict[int, str] = {}  # task id → the change applied to it on this line
    id_less = False  # an id-less change was already met on this line
    for item in items:
        word = "task+" if isinstance(item, TaskStart) else "task"
        size = _segment_size(item)
        if isinstance(item, TaskChange) and item.task_id is None:
            if id_less:
                notes.append(f"ignored: {word}:{size}")
                continue
            id_less = True
        # an end may follow a `continue` (a task of an earlier session finished in one turn;
        # wave 2, A3.2); any other second change to a task on the line is ignored
        if (
            isinstance(item, TaskChange)
            and item.task_id in changed
            and not (changed[item.task_id] == "continue" and item.action != "continue")
        ):
            notes.append(f"ignored: {word}:{size}")
            continue
        try:
            if isinstance(item, TaskStart):
                started = tasks.start(
                    item, session_id=session_id, forecast=forecast, began=at, earliest=earliest
                )
                if on_new is not None and not started.repeated:
                    on_new()
                if started.domain_unknown:
                    notes.append(f"unknown domain: in:{len(item.domain or '')}")
                if started.like_unknown:
                    notes.append(f"unknown like: like:{len(f't{item.like}')}")
                if started.prediction_failed is not None:
                    notes.append(f"prediction failed: {started.prediction_failed}")
            else:
                changed[tasks.apply(item, session_id=session_id, at=at).id] = item.action
        except NoSingleTask:
            notes.append(f"refused: {word}:{size}")
            if on_refused_end is not None:
                on_refused_end()
        except InvalidOperation, RecordNotFound:
            notes.append(f"refused: {word}:{size}")
        except Exception as exc:  # one segment's failure must not cost the others
            tasks.swallowed(exc)
            notes.append(f"failed: {word}:{size}")
    return notes


def _start_line(
    tasks: Tasks,
    entries: list[object],
    since: datetime,
    *,
    session_id: int,
    today: date,
    last: str | None = None,
    stopped: datetime | None = None,
    on_refused_end: Callable[[], None] | None = None,
) -> list[str]:
    """The start text's task lines, starts and changes, at the turn's prompt `since`
    (2026-12-14, the t304 finding). When it is the reply's single line, only its
    starts: the Stop applies the rest as the last line, at the Stop, as before."""
    notes: list[str] = []
    for line, also_last in turn_start_lines(entries, since=since, last=last, stopped=stopped):
        items, ignored = line_items(line, today=today)
        if also_last:
            items = tuple(item for item in items if isinstance(item, TaskStart))
        if ignored:
            notes.append(f"ignored at start: {' '.join(ignored)}")
        notes += apply_marker_tasks(
            tasks,
            items,
            session_id=session_id,
            forecast=True,
            on_refused_end=on_refused_end,
            at=since,
        )
    return notes


def apply_turn_lines(
    tasks: Tasks,
    transcript: Path | None,
    *,
    session_id: int,
    today: date,
    last: str | None = None,
    on_refused_end: Callable[[], None] | None = None,
    end: int | None = None,
) -> list[str]:
    """At Stop, before the reply's last line (`last`, the payload's message): the start line,
    then each mid-turn task line at its own instant (plan 0012), from one read of the tail.
    Their starts are forecasts; a mode or a wait there is logged, never applied. Nothing
    without this turn's own prompt event or a readable transcript. The mid-turn part costs
    only itself. `end`: the transcript is its first `end` bytes (`transcript_end`). Returns
    log notes (first words and counts only)."""
    since = tasks.turn_prompt(session_id)
    if transcript is None or since is None:
        return []
    try:
        prompts = tasks.interrupted_prompts(session_id)
    except Exception as exc:
        tasks.swallowed(exc)
        prompts, notes = [], ["failed: catch-up"]
    else:
        notes = []
    entries = tail_entries(transcript, reach=prompts[0] if prompts else None, last=last, end=end)
    stopped = tasks.last_stop(session_id)
    if prompts:
        try:
            notes += _caught_up(tasks, entries, prompts, since, session_id=session_id, today=today)
        except Exception as exc:  # the current turn's lines still apply
            tasks.swallowed(exc)
            notes.append("failed: catch-up")
    notes += _start_line(
        tasks,
        entries,
        since,
        session_id=session_id,
        today=today,
        last=last,
        stopped=stopped,
        on_refused_end=on_refused_end,
    )
    try:
        lines = turn_task_lines(entries, since=since, last=last, stopped=stopped)
        if len(lines) > MID_TURN_LINES:
            notes.append(f"skipped mid-turn: {len(lines) - MID_TURN_LINES}")
        for at, line in lines[:MID_TURN_LINES]:
            items, ignored = line_items(line, today=today)
            if ignored:
                notes.append(f"ignored mid-turn: {' '.join(ignored)}")
            notes += apply_marker_tasks(
                tasks,
                items,
                session_id=session_id,
                forecast=True,
                on_refused_end=on_refused_end,
                at=at,
            )
    except Exception as exc:  # the start line's notes stay
        tasks.swallowed(exc)
        notes.append("failed: mid-turn")
    return notes


def _caught_up(
    tasks: Tasks,
    entries: list[object],
    prompts: list[datetime],
    until: datetime,
    *,
    session_id: int,
    today: date,
) -> list[str]:
    """The start lines of the turns an Esc ended since the previous Stop (owner, 2026-11-27;
    the s85 finding): their starts, as forecasts begun at their own turn's prompt (the latest
    of `prompts` at or before the line). Only starts count, as on any start line; the turns'
    mid-turn lines are not read."""
    notes: list[str] = []
    made: list[str] = []  # one note per start that made a task, after that line's own notes

    def new() -> None:
        made.append("caught up: task+")

    for at, text in interrupted_start_texts(entries, since=prompts[0], until=until):
        read = [start_line_tasks(line, today=today) for line in task_lines(text)]
        starts = [start for found, _ in read for start in found]
        ignored = [word for _, words in read for word in words]
        if ignored:
            notes.append(f"ignored caught up: {' '.join(ignored)}")
        began = max((p for p in prompts if p <= at), default=prompts[0])
        # starts only, so no end is refused here (no `on_refused_end`)
        notes += apply_marker_tasks(
            tasks,
            starts,
            session_id=session_id,
            forecast=True,
            at=began,
            earliest=prompts[0],
            on_new=new,
        )
        notes += made
        made.clear()
    return notes


def _segment_size(item: TaskStart | TaskChange) -> int:
    """The segment's length as Claude most likely wrote it (the log never holds its text)."""
    if isinstance(item, TaskChange):
        named = f" t{item.task_id}" if item.task_id is not None else ""
        return len(f"task{named} {item.action}")
    options = [f"in:{item.domain}"] if item.domain else []
    options += [f"todo:{item.todo}"] if item.todo else []
    options += [f"by:{item.pace}"] if item.pace else []
    options += [f"like:t{item.like}"] if item.like is not None else []
    parts = [f'task+ "{item.title}"', item.kind, format_duration(item.minutes), *options]
    return len(" ".join(parts))


MAX_NOTICES = 5  # `task started` lines per prompt; the rest are counted


def in_sensitive_project(
    memory: Memory,
    episode_id: int | None,
    folder: str | None = None,
    sensitive_folder: Callable[[str], bool] | None = None,
) -> bool:
    """A task of a sensitive project is sensitive itself (owner, 2026-11-05): its project's
    live version or an ancestor is sensitive. Shown only on a lookup by id. A task with no
    project (started before its folder was one) goes by `folder`, its first span's, as
    sessions do (owner, 2026-11-13, A5.R8): `sensitive_folder` decides, `Sensitivity.folder`
    by default."""
    if episode_id is None:
        if folder is None:
            return False
        if sensitive_folder is None:
            sensitive_folder = Sensitivity(memory).folder
        return sensitive_folder(folder)
    return any(e.sensitive for e in memory.episode_context(episode_id))


def task_folder(conn: sqlite3.Connection, task_id: int) -> str | None:
    """Where a task started: its first span's session folder (none: no span, forgotten)."""
    return _first_folders(conn, "id = ?", (task_id,)).get(task_id)


def projectless_task_folders(conn: sqlite3.Connection) -> dict[int, str]:
    """`task_folder` of every task with no project, in one query (recall's listings)."""
    return _first_folders(conn, "episode_id IS NULL", ())


def refused_end_notice(conn: sqlite3.Connection, session_id: int) -> tuple[str, tuple[str, ...]]:
    """The line that tells Claude its `task done` was not applied, and the ids it shows, as
    things stand when it is read. Ids only, so a sensitive project's title can't appear."""
    ids = _open_here(conn, session_id)
    if not ids:
        return "task end refused: no task open here", ()
    shown = [f"t{task_id}" for task_id in ids[:MAX_NOTICES]]
    more = [f"+{len(ids) - MAX_NOTICES}"] if len(ids) > MAX_NOTICES else []
    return (
        f"task end refused: open here {', '.join([*shown, *more])}; an end needs the id",
        tuple(shown),
    )


def started_notices(
    conn: sqlite3.Connection,
    session_id: int,
    memory: Memory,
    *,
    named: Collection[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """`task started: t7 CSV export (~45 min)` for each active, current task this session
    started that its context doesn't hold yet (the push's own rule: since the latest card, so
    a compaction shows it again and Claude keeps the id it needs). At most 5 lines, then
    `… +N more tasks started`. The raw estimate only: Claude never sees calibration. `named`:
    what the context holds, when the caller knows better than the log here."""
    if named is None:
        named = seen_refs(conn, session_id)
    tasks = conn.execute(
        "SELECT t.id, t.title, t.estimate_min, t.episode_id FROM tasks t JOIN record_events e "
        "ON e.task_id = t.id AND e.action = 'created' "
        "WHERE e.session_id = ? AND t.record_status = 'current' AND t.status = 'active' "
        "ORDER BY t.id",
        (session_id,),
    ).fetchall()
    fresh = [row for row in tasks if f"t{row['id']}" not in named]
    lines, refs = [], []
    sensitivity: Sensitivity | None = None  # built once, only for a task with no project
    for row in fresh[:MAX_NOTICES]:
        secret = in_sensitive_project(memory, row["episode_id"])
        folder = task_folder(conn, row["id"]) if row["episode_id"] is None else None
        if folder is not None:
            sensitivity = sensitivity or Sensitivity(memory)
            secret = sensitivity.folder(folder)
        if secret:
            # the id only: Claude needs it to end the task later, never the title
            lines.append(f"task started: t{row['id']} (sensitive project)")
        else:
            text = task_text(row["id"], row["title"], row["estimate_min"])
            lines.append(f"task started: {text}")
        refs.append(f"t{row['id']}")
    if len(fresh) > MAX_NOTICES:
        lines.append(f"… +{len(fresh) - MAX_NOTICES} more tasks started")
    return "\n".join(lines), tuple(refs)


# --- measured time per linked to-do (coordinator notice item 1; owner D-024, 2026-11-13) ---


@dataclass(frozen=True)
class LinkedTask:
    kind: str
    pace: Pace
    status: str  # active, done or dropped
    active_s: int


@dataclass(frozen=True)
class TodoTime:
    """What `tasks` reads in code, never Claude (design chunk 5, "Claude never sees
    calibration"; the Bash guard refuses Claude's own call)."""

    todo: str
    tasks: tuple[LinkedTask, ...]

    @property
    def active_s(self) -> int:
        return sum(t.active_s for t in self.tasks)

    @property
    def open(self) -> bool:
        return any(t.status == "active" for t in self.tasks)


def todo_time(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    todos: Sequence[str],
    *,
    transcripts: Path | None = None,
) -> list[TodoTime]:
    """Per to-do uuid (trimmed, lowercased, in the order asked): its current linked tasks,
    oldest first; a retracted task ("not a task") is left out, a dropped one counts. A done
    or dropped task gives its stored time; an open one is counted on read up to its latest
    event (a turn still running counts once it ends, as everywhere in the time model), since
    the stored value lags until its next change. Read-only. An unknown uuid has no tasks."""
    tasks = Tasks(conn, clock, zone, transcripts or Path("transcripts-unused"))
    found = []
    for raw in todos:
        todo = raw.strip().lower()
        rows = conn.execute(
            "SELECT id, kind, pace, status, active_s FROM tasks WHERE todo_uuid = ? "
            "AND record_status = 'current' ORDER BY id",
            (todo,),
        ).fetchall()
        linked = []
        for row in rows:
            seconds = row["active_s"]
            if row["status"] == "active":
                seconds = tasks.seconds_now(int(row["id"]))
            linked.append(LinkedTask(row["kind"], row["pace"], row["status"], int(seconds)))
        found.append(TodoTime(todo, tuple(linked)))
    return found


def _overlap(intervals: Sequence[Interval], turn: Interval) -> float:
    """Seconds of `intervals` (disjoint) inside `turn`."""
    a, b = turn
    return sum(max(0.0, (min(y, b) - max(x, a)).total_seconds()) for x, y in intervals)
