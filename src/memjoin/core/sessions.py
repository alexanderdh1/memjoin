"""Sessions and time events, as the hooks record them (design chunks 2 and 5).

A session is one Claude Code conversation. Hooks log it deterministically: the session row is
also the consolidation queue (`status`). Time events are raw and append-only; time per task
is computed from them later (slice 5). The filesystem stays outside: the orphan sweep gets
the transcripts' last-write times through a callback.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from enum import StrEnum
from pathlib import Path

from memjoin.core.clock import Clock, format_instant, local_date, parse_instant
from memjoin.core.db import transaction
from memjoin.core.devices import of_pc
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.ids import new_uuid
from memjoin.core.start_line import turn_over_after
from memjoin.core.transcript_end import Upto


class StartSource(StrEnum):
    STARTUP = "startup"
    RESUME = "resume"
    CLEAR = "clear"
    COMPACT = "compact"
    FORK = "fork"


class Client(StrEnum):
    CLAUDE_CODE = "claude-code"
    SDK = "sdk"


@dataclass(frozen=True)
class Session:
    id: int
    uuid: str
    ext_id: str
    client: Client
    parent_id: int | None
    cwd: str
    started_at: datetime
    ended_at: datetime | None
    end_reason: str | None
    transcript_src: str | None
    copied_at: datetime | None
    status: str
    read_upto: int
    attempts: int
    summary: str | None
    model: str | None = None  # from SessionStart, when Claude Code sends it
    forgotten_at: datetime | None = None  # `memjoin forget s…`: a tombstone
    device_id: int | None = None  # the PC that sent it here; None: this machine itself


@dataclass(frozen=True)
class QueueStatus:
    pending: int
    failed: int
    oldest_pending: date | None  # local date of the oldest waiting session's `QUEUE_KEY`


ORPHAN_IDLE = timedelta(hours=6)
# Which sessions the orphan sweep may close: read before the files are stat-ed and again under
# the lock, from this one text, so the two can't drift (wave 2, 0.5: a session forgotten in
# between was closed as lost and queued).
_SWEEPABLE = "s.ended_at IS NULL AND s.status <> 'running' AND s.forgotten_at IS NULL"
# The Stop hook's daily check (slice 6b, owner Q3): a going session that never compacts is
# checkpointed once its last checkpoint (or its start) is over this old.
DAILY_CHECKPOINT = timedelta(hours=24)
DAILY_SWEEP = timedelta(hours=24)  # a session that never restarts still gets the sweep
LEASE = timedelta(hours=1)  # a consolidation claim older than this is a crash (see queue)
# What ending a going session queues (slice 6b, design chunk 2): `failed` waits for a
# requeue, `pending` and `running` keep their state, and a revert's hold stays.
_QUEUED_AT_END = ("idle", "done", "skipped")
# A queued session waits since its end, or since its checkpoint while still going: the queue
# order and the card's "oldest" (slice 6b, design chunk 2).
QUEUE_KEY = "coalesce(ended_at, checkpoint_at)"


class Sessions:
    def __init__(
        self,
        conn: sqlite3.Connection,
        clock: Clock,
        zone: tzinfo | None = None,
        *,
        device: int | None = None,
        transcript: Upto | None = None,
    ) -> None:
        """`device`: the PC whose hook is being stored (plan 0015). New sessions are its own,
        and `transcript` is read in place of the `transcript_src` a hook names, which is a
        path on that PC."""
        self._conn = conn
        self._clock = clock
        self._zone = zone
        self._device = device
        self._transcript = transcript

    def start(
        self,
        ext_id: str,
        *,
        cwd: str,
        transcript_src: str | None,
        source: StartSource,
        client: Client = Client.CLAUDE_CODE,
        model: object = None,
    ) -> Session:
        """SessionStart. A known id is resumed (hooks may retry); compact records only the model.
        `model` is the payload's, untrusted: a usable one (a string, 1 to 100 printable
        characters once stripped) is stored by every start, compact included (a `/model`
        switch shows only at the next start); anything else keeps the old value. Storing it
        never reopens a session."""
        _require_id(ext_id)
        now = self._now()
        with transaction(self._conn):
            row = self._find(ext_id)
            if row is not None and row["forgotten_at"] is not None:
                return session_from_row(row)  # forgotten: nothing is stored again
            if row is None:
                session_id = self._insert(ext_id, cwd, transcript_src, client, now)
            else:
                session_id = row["id"]
                if source is not StartSource.COMPACT:
                    self._reopen(row, transcript_src)
            if source is not StartSource.COMPACT:
                self._event(session_id, "start", now)
            usable = _usable_model(model)
            if usable is not None:
                self._conn.execute(
                    "UPDATE sessions SET model = ? WHERE id = ?", (usable, session_id)
                )
        return self.get(ext_id)

    def prompt(
        self, ext_id: str, *, cwd: str, transcript_src: str | None, hand_back: bool = False
    ) -> None:
        """UserPromptSubmit; `hand_back`: `is_hand_back` of the prompt. Any prompt while the turn
        runs writes no event: Claude Code fires the hook for a hand-back or a message typed
        during the work, but the turn goes on to one Stop, and a second prompt would split it
        (wave 2, A3.14; owner, 2026-12-02). Unless the transcript shows that turn over without
        a Stop (an Esc, A3.R1, or the end of a reply: `turn_over_after`); then it opens a turn.
        With no readable transcript, only a hand-back is mid-turn."""
        # read before the write lock: a slow transcript path must not stall the other hooks
        over = self._turn_over(ext_id, transcript_src)
        # no transcript to read (None): only a hand-back is known to be mid-turn
        mid_turn = hand_back if over is None else not over
        self._activity(ext_id, "prompt", cwd, transcript_src, None, mid_turn_skip=mid_turn)

    def stop(
        self, ext_id: str, *, cwd: str, transcript_src: str | None, window_s: int | None = None
    ) -> None:
        """Stop; `window_s` is the reply window Claude declared (None = default)."""
        if window_s is not None and window_s <= 0:
            raise ValueError(f"a reply window must be positive, got {window_s}")
        self._activity(ext_id, "stop", cwd, transcript_src, window_s)

    def end(self, ext_id: str, *, reason: str, cwd: str, transcript_src: str | None) -> None:
        """SessionEnd: an open session is queued for consolidation; others stay as they are."""
        _require_id(ext_id)
        now = self._now()
        with transaction(self._conn):
            row = self._find(ext_id)
            if row is None:
                session_id = self._insert(ext_id, cwd, transcript_src, Client.CLAUDE_CODE, now)
                row = self._row(session_id)
            elif row["ended_at"] is not None or row["forgotten_at"] is not None:
                return  # ended already (going is `ended_at` empty, whatever the queue state)
            self._close(row, now, reason)

    def checkpoint(
        self,
        ext_id: str,
        *,
        cwd: str,
        transcript_src: str | None,
        older_than: timedelta | None = None,
    ) -> bool:
        """A checkpoint (slice 6b, design chunk 2): `PreCompact`, or the Stop hook's daily
        check with `older_than` (acts only when the last checkpoint, or the start if none, is
        strictly older). True when the session was queued now; the hook then copies.

        Queues a going session that is not held by a revert, in `idle`, `done` or `skipped`:
        → `pending`, `checkpoint_at` = now. `pending`, `running` and `failed` aren't stamped
        again; an ended session is left as it is, except a `lost` one, which every call
        reopens first, even one that then queues nothing (the sweep was wrong: a compaction
        or a Stop means the conversation goes on). An unknown
        id gets a row first, as other hooks do. A forgotten session is never touched;
        otherwise `transcript_src` is updated. Writes no time event: a checkpoint is not
        activity, so the sweep's idle clock doesn't move."""
        _require_id(ext_id)
        now = self._now()
        with transaction(self._conn):
            row = self._find(ext_id)
            if row is None:
                self._insert(ext_id, cwd, transcript_src, Client.CLAUDE_CODE, now)
                row = self._find(ext_id)
                assert row is not None
            if row["forgotten_at"] is not None:
                return False
            session_id = row["id"]
            if transcript_src is not None and transcript_src != row["transcript_src"]:
                # Only when it changed: the Stop hook calls this on every turn.
                self._set(session_id, transcript_src=transcript_src)
            if row["end_reason"] == "lost":
                self._reopen_ended(row)
                row = self._row(session_id)
            if row["ended_at"] is not None or row["status"] not in _QUEUED_AT_END:
                return False
            if older_than is not None:
                last = parse_instant(row["checkpoint_at"] or row["started_at"])
                if now - last <= older_than:
                    return False
            if self._held_by_revert(session_id):
                return False
            self._set(session_id, status="pending", checkpoint_at=format_instant(now))
            return True

    def imported(
        self,
        ext_id: str,
        *,
        cwd: str,
        started_at: datetime,
        ended_at: datetime,
        transcript_src: str | None,
    ) -> Session:
        """`memjoin import`: an ended session whose copy is made, queued; no time events.

        A known id raises InvalidOperation (a hook logged it meanwhile)."""
        _require_id(ext_id)
        now = self._now()
        with transaction(self._conn):
            if self._find(ext_id) is not None:
                raise InvalidOperation(f"session {ext_id!r} is already known")
            session_id = self._insert(ext_id, cwd, transcript_src, Client.CLAUDE_CODE, started_at)
            self._set(
                session_id,
                status="pending",
                ended_at=format_instant(ended_at),
                end_reason="imported",
                copied_at=format_instant(now),
            )
        return self.get(ext_id)

    def sweep_orphans(
        self,
        *,
        except_ext_id: str,
        last_write: Callable[[str], datetime | None],
        idle: timedelta = ORPHAN_IDLE,
    ) -> list[Session]:
        """Close open sessions with no activity for longer than `idle` (killed terminals).

        Last activity = the latest of start, last time event and transcript write, clamped
        to now. The session ends then, as `lost`, and is queued.

        Only this machine's own sessions, or those of the PC `device`: another PC may hold
        events of its own that haven't arrived. `last_write` gets the session's
        `transcript_src`, for a PC's session its id (that path is not here).
        """
        now = self._now()
        own, whose = of_pc(self._device)
        rows = self._conn.execute(
            "SELECT s.*, max(t.at) AS last_event FROM sessions s "
            "LEFT JOIN time_events t ON t.session_id = s.id "
            f"WHERE {_SWEEPABLE} AND s.ext_id <> ? AND {own} "
            "GROUP BY s.id ORDER BY s.id",
            (except_ext_id, *whose),
        ).fetchall()
        # Files are stat-ed before the write lock is taken, so slow disks don't block hooks.
        idle_since = {}
        for row in rows:
            activity = [parse_instant(row["started_at"])]
            if row["last_event"] is not None:
                activity.append(parse_instant(row["last_event"]))
            file = row["transcript_src"] if self._device is None else row["ext_id"]
            if file is not None:
                written = last_write(file)
                if written is not None:
                    activity.append(parse_instant(format_instant(written)))
            last = min(max(activity), now)
            if now - last > idle:
                idle_since[row["ext_id"]] = last
        swept = []
        with transaction(self._conn):
            for ext_id, last in idle_since.items():
                row = self._find(ext_id)
                assert row is not None  # sessions are never deleted
                newest = self._conn.execute(
                    "SELECT max(at) FROM time_events WHERE session_id = ?", (row["id"],)
                ).fetchone()[0]
                active = newest is not None and parse_instant(newest) > last
                still = self._conn.execute(
                    f"SELECT 1 FROM sessions s WHERE s.id = ? AND {_SWEEPABLE}", (row["id"],)
                ).fetchone()
                if still is not None and not active:  # nothing happened meanwhile
                    self._close(row, last, "lost")
                    swept.append(ext_id)
        return [self.get(ext_id) for ext_id in swept]

    def queue(self) -> QueueStatus:
        """Waiting and failed sessions, read-only. A session held by an expired claim counts
        as waiting: `Queue.expire()` frees it at the next batch (pending, or failed at its
        last attempt, so the count is an upper bound). Same `<` cutoff as `expire()`."""
        cutoff = format_instant(self._clock.now() - LEASE)
        waiting = "(status = 'pending' OR (status = 'running' AND claimed_at < :cutoff))"
        row = self._conn.execute(
            f"SELECT count(*) FILTER (WHERE {waiting}) AS pending, "
            "count(*) FILTER (WHERE status = 'failed') AS failed, "
            f"min({QUEUE_KEY}) FILTER (WHERE {waiting}) AS oldest FROM sessions",
            {"cutoff": cutoff},
        ).fetchone()
        oldest = None
        if row["oldest"] is not None:
            oldest = local_date(parse_instant(row["oldest"]), self._zone)
        return QueueStatus(row["pending"], row["failed"], oldest)

    def mark_copied(self, ext_id: str) -> None:
        """Record a successful transcript copy (call only after a "copied" result)."""
        _require_id(ext_id)
        now = self._now()
        with transaction(self._conn):
            row = self._find(ext_id)
            if row is None:
                raise RecordNotFound(f"no session {ext_id!r}")
            self._set(row["id"], copied_at=format_instant(now))

    def open_id(self, ext_id: str | None) -> int | None:
        """The row id of the session `ext_id` (whitespace stripped) if it is going (`ended_at`
        empty), else None.

        Read-only: the MCP server links its writes to the running session this way."""
        ext_id = (ext_id or "").strip()
        if not ext_id:
            return None
        row = self._find(ext_id)
        if row is None or row["ended_at"] is not None or row["forgotten_at"] is not None:
            return None
        return int(row["id"])

    def uncopied(self, *, limit: int) -> list[str]:
        """Ended sessions waiting for consolidation whose copy is missing or older than their
        end (a copy skipped on a busy lock), oldest first; forgotten ones never, nor another
        PC's: its lines arrive with its items."""
        rows = self._conn.execute(
            "SELECT ext_id FROM sessions WHERE status = 'pending' AND forgotten_at IS NULL "
            "AND transcript_src IS NOT NULL AND device_id IS NULL "
            "AND (copied_at IS NULL OR copied_at < coalesce(ended_at, checkpoint_at)) "
            "ORDER BY id LIMIT ?",
            (limit,),
        )
        return [r[0] for r in rows]

    def forgotten_lines(self, session_id: int) -> frozenset[int]:
        """The copy's lines `forget` blanked (each new copy blanks them again)."""
        rows = self._conn.execute(
            "SELECT line FROM forgotten_lines WHERE session_id = ?", (session_id,)
        )
        return frozenset(r[0] for r in rows)

    def forgotten_entries(self) -> frozenset[str]:
        """Claude Code entry uuids `forget` blanked, in every session's copy."""
        return frozenset(
            r[0] for r in self._conn.execute("SELECT entry_uuid FROM forgotten_entries")
        )

    def get(self, ext_id: str) -> Session:
        _require_id(ext_id)
        row = self._find(ext_id)
        if row is None:
            raise RecordNotFound(f"no session {ext_id!r}")
        return session_from_row(row)

    # --- helpers ---

    def _now(self) -> datetime:
        return parse_instant(format_instant(self._clock.now()))  # whole seconds, as stored

    def _activity(
        self,
        ext_id: str,
        kind: str,
        cwd: str,
        transcript_src: str | None,
        window_s: int | None,
        *,
        mid_turn_skip: bool = False,
    ) -> None:
        """An event; with `mid_turn_skip`, none while a turn runs (the latest event, after any
        reopen, is a prompt). Everything else still happens."""
        _require_id(ext_id)
        now = self._now()
        with transaction(self._conn):
            row = self._find(ext_id)
            if row is None:
                session_id = self._insert(ext_id, cwd, transcript_src, Client.CLAUDE_CODE, now)
            else:
                if row["forgotten_at"] is not None:
                    return  # forgotten: no time events, no reopen
                session_id = row["id"]
                # The sweep was wrong: the conversation is still going. A prompt after a real
                # end is a resume whose SessionStart failed open (wave 2, A2.12: its work was
                # never queued); a late Stop after SessionEnd is not.
                if row["end_reason"] == "lost" or (kind == "prompt" and row["ended_at"]):
                    self._reopen_ended(row)
                if transcript_src is not None:
                    self._set(session_id, transcript_src=transcript_src)
            if mid_turn_skip and self._latest_event(session_id) == "prompt":
                return
            self._event(session_id, kind, now, window_s)

    def _turn_over(self, ext_id: str, transcript_src: str | None) -> bool | None:
        """While a turn runs (the session's latest event is a prompt): whether the transcript
        shows it over though no Stop came (`turn_over_after`); None when unknown (no
        transcript, no such session, no prompt yet). Read-only, outside the write
        transaction."""
        row = self._conn.execute(
            "SELECT e.kind, e.at FROM time_events e JOIN sessions s ON s.id = e.session_id "
            "WHERE s.ext_id = ? ORDER BY e.id DESC LIMIT 1",
            (ext_id,),
        ).fetchone()
        transcript = self._transcript
        if self._device is None and transcript_src is not None:
            transcript = Upto(Path(transcript_src))
        if row is None or row[0] != "prompt" or transcript is None:
            return None
        return turn_over_after(transcript.path, parse_instant(row[1]), end=transcript.end)

    def _latest_event(self, session_id: int) -> str | None:
        row = self._conn.execute(
            "SELECT kind FROM time_events WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        return str(row[0]) if row is not None else None

    def _reopen(self, row: sqlite3.Row, transcript_src: str | None) -> None:
        """A resume: an ended session goes on (`_reopen_ended`); a going one stays as it is."""
        self._reopen_ended(row)
        if transcript_src is not None:
            self._set(row["id"], transcript_src=transcript_src)

    def _reopen_ended(self, row: sqlite3.Row) -> None:
        """An ended session goes on in its queue state (slice 6b cycle 4): a queued one stays
        queued and keeps its claim, `failed` waits for a requeue, consolidated lines aren't
        read again (`read_upto`). A queued one's end becomes its checkpoint (the later of the
        two), so its place in the queue doesn't move and a going queued session always has
        one. A session held by a revert stays ended until `memjoin requeue`. A `lost` one
        also loses the sweep's end event and gets back the spans it closed (`_undo_lost_end`)."""
        if row["ended_at"] is None or self._held_by_revert(row["id"]):
            return
        values: dict[str, object] = {"ended_at": None, "end_reason": None}
        if row["status"] in ("pending", "running"):
            values["checkpoint_at"] = max(
                t for t in (row["ended_at"], row["checkpoint_at"]) if t is not None
            )
        self._set(row["id"], **values)
        if row["end_reason"] == "lost":
            _undo_lost_end(self._conn, row["id"], row["ended_at"])

    def _held_by_revert(self, session_id: int) -> bool:
        """Skipped by a revert: `skipped`, and its newest run was reverted, so the undone lines
        are ahead of `read_upto` and reopening would consolidate them again without a requeue.
        Its new work waits for `memjoin requeue` too. A requeued session (pending, or failed
        after it) is no longer held. (A requeue later skipped by the prefilter before any run
        can't be told apart: it also counts as held, a rare edge.)"""
        row = self._conn.execute(
            "SELECT s.status, r.status FROM sessions s "
            "JOIN run_sessions rs ON rs.session_id = s.id "
            "JOIN consolidation_runs r ON r.id = rs.run_id "
            "WHERE s.id = ? ORDER BY rs.run_id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        return row is not None and row[0] == "skipped" and row[1] == "reverted"

    def _close(self, row: sqlite3.Row, at: datetime, reason: str) -> None:
        ended = max(at, parse_instant(row["started_at"]))
        status = row["status"]
        if status in _QUEUED_AT_END and not (
            status == "skipped" and self._held_by_revert(row["id"])
        ):
            status = "pending"
        self._set(row["id"], status=status, ended_at=format_instant(ended), end_reason=reason)
        self._event(row["id"], "end", ended)

    def _find(self, ext_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self._conn.execute(
            "SELECT * FROM sessions WHERE ext_id = ?", (ext_id,)
        ).fetchone()
        return row

    def _row(self, session_id: int) -> sqlite3.Row:
        row: sqlite3.Row = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return row

    def _insert(
        self, ext_id: str, cwd: str, transcript_src: str | None, client: Client, now: datetime
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, transcript_src, "
            "device_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (new_uuid(), ext_id, client, cwd, format_instant(now), transcript_src, self._device),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def _set(self, session_id: int, **values: object) -> None:
        unknown = values.keys() - _SETTABLE
        if unknown:
            raise ValueError(f"not a settable session column: {sorted(unknown)}")
        assignments = ", ".join(f"{column} = ?" for column in values)
        self._conn.execute(
            f"UPDATE sessions SET {assignments} WHERE id = ?", [*values.values(), session_id]
        )

    def _event(self, session_id: int, kind: str, at: datetime, window_s: int | None = None) -> None:
        self._conn.execute(
            "INSERT INTO time_events (uuid, session_id, kind, at, window_s) VALUES (?, ?, ?, ?, ?)",
            (new_uuid(), session_id, kind, format_instant(at), window_s),
        )


_SETTABLE = {"status", "ended_at", "end_reason", "transcript_src", "copied_at", "checkpoint_at"}


_HAND_BACK_STARTS = (
    "<agent-message from=",
    "<task-notification>",
    "Another Claude session sent a message:",
    # a message from another local Claude session (SendMessage between sessions); seen live
    # 2026-12-02 (s136): not recognised, it split the turn and lost its task start line
    "<cross-session-message from=",
    "[Cross-session idle notice]",  # reaches the hook as a prompt too; seen 2026-12-22
)


def is_hand_back(text: str) -> bool:
    """A prompt Claude Code made from another agent's message, not one the user typed: it
    starts (after blanks) with a hand-back, a task notification, their frame, or a message
    or idle notice from another local Claude session."""
    return text.lstrip().startswith(_HAND_BACK_STARTS)


def going_mark(going: bool) -> str:
    """The ` · going` marker that follows a session's queue state wherever it is shown."""
    return " · going" if going else ""


def sweep_due(last: str | None, now: datetime) -> bool:
    """Whether the daily sweep should run, from the stamp of the last one. No stamp: not due,
    since every non-compact start sweeps and stamps. A stamp that can't be read as a past
    time: due, because the sweep rewrites it."""
    if last is None:
        return False
    try:
        since = now - parse_instant(last.strip())
    except ValueError:
        return True
    return since > DAILY_SWEEP or since < timedelta(0)


def _require_id(ext_id: str) -> None:
    if not ext_id.strip():
        raise ValueError("a session id is required")


def _undo_lost_end(conn: sqlite3.Connection, session_id: int, ended_at: str) -> None:
    """The sweep was wrong (wave 2, A3.7), so its traces go: the `end` time event `_close`
    wrote at the lost end (an end cuts the reply window before it), and the spans
    `Tasks.close_spans` ended then open again, for tasks still active and current. The time
    then counts as if the session had never been swept. A span that ended at any other time
    (an end, a drop) stays closed; the stored `active_s` waits for the task's next end. The
    event is the sweep's own bookkeeping, not a record. Here, not in `tasks.py`, so all of it
    shares the reopen's transaction."""
    conn.execute(
        "DELETE FROM time_events WHERE session_id = ? AND kind = 'end' AND at = ?",
        (session_id, ended_at),
    )
    conn.execute(
        "UPDATE task_spans SET ended_at = NULL WHERE session_id = ? AND ended_at = ? "
        "AND task_id IN (SELECT id FROM tasks WHERE status = 'active' "
        "AND record_status = 'current')",
        (session_id, ended_at),
    )


def _optional_instant(text: str | None) -> datetime | None:
    return parse_instant(text) if text is not None else None


def _usable_model(model: object) -> str | None:
    if not isinstance(model, str):
        return None
    text = model.strip()
    if not 1 <= len(text) <= 100 or not text.isprintable():
        return None
    return text


def session_from_row(row: sqlite3.Row) -> Session:
    return Session(
        id=row["id"],
        uuid=row["uuid"],
        ext_id=row["ext_id"],
        client=Client(row["client"]),
        parent_id=row["parent_id"],
        cwd=row["cwd"],
        started_at=parse_instant(row["started_at"]),
        ended_at=_optional_instant(row["ended_at"]),
        end_reason=row["end_reason"],
        transcript_src=row["transcript_src"],
        copied_at=_optional_instant(row["copied_at"]),
        status=row["status"],
        read_upto=row["read_upto"],
        attempts=row["attempts"],
        summary=row["summary"],
        model=row["model"],
        forgotten_at=_optional_instant(row["forgotten_at"]),
        device_id=row["device_id"],
    )
