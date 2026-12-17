"""The consolidation queue (design chunk 2, "The queue"): the `sessions` rows are the queue.

- **Pre-filter** (code, no LLM): a `pending` session becomes `skipped` when its `cwd` is on the
  exclude list (nothing read, `read_upto` unchanged), or when its copy holds no prompt text
  from the user after `read_upto` (`read_upto` moves to the copy's end, so a resume reads only
  new lines). Prompt text means words: a prompt that is only `<private/>`, a paste or an image
  has none. Absence is never evidence: no copy, an unreadable copy, or unreadable lines that
  could hide a prompt (`bad_line`, `user:malformed`) leave the session pending.
- **Claim:** `pending` sessions with a copy become `running` with a lease (`claimed_at`),
  oldest first by `QUEUE_KEY`, going or not.
- **Release** (unused by the batch) → `pending`; **fail** → `pending` with one more attempt,
  `failed` at the third. A lease older than `LEASE` is a crash and counts as a failure, so a
  session that keeps crashing the consolidator ends `failed` instead of looping.
- **Start a run:** the batch builder's parts are claimed, the run and its `run_sessions` are
  created and the batch is rendered, all in one transaction (`start_run`).
- Finishing a session happens in apply's transaction.
"""

import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from memjoin.core.clock import Clock, format_instant, parse_instant
from memjoin.core.db import transaction
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.folders import places
from memjoin.core.forks import Forks
from memjoin.core.ids import new_uuid
from memjoin.core.paths import path_within

# LEASE lives in sessions (the card's queue count needs it; queue imports sessions), and is
# re-exported here, where tests and callers import it from.
from memjoin.core.sessions import LEASE as LEASE
from memjoin.core.sessions import QUEUE_KEY, Session, session_from_row
from memjoin.core.transcript_reader import read_transcript
from memjoin.core.transcripts import copy_path

MAX_ATTEMPTS = 3
PROVIDERS = ("cc-skill", "claude-p")
_PLACEHOLDERS = re.compile(r"<private/>|\[pasted: [0-9]+ chars\]|\[image\]")


COPY_WAIT = timedelta(days=7)  # how long an ended session waits for its end's copy


def _copy_to_come(row: sqlite3.Row, now: datetime) -> bool:
    """An ended session whose copy is missing or older than its end, while Claude Code's file
    still exists: the end's copy is still to come (a late or failed job, retried by the
    housekeeping), so the prefilter waits for it, for at most `COPY_WAIT` after the end. Once
    the file is gone, or the wait is over, the old rules apply: it never waits forever."""
    if row["ended_at"] is None:
        return False  # a going session: a later checkpoint or end queues it again
    if now - parse_instant(row["ended_at"]) > COPY_WAIT:
        return False
    if row["copied_at"] is not None and row["copied_at"] >= row["ended_at"]:
        return False
    if row["device_id"] is not None:
        return False  # its file is on another PC: nothing here can copy it
    src = row["transcript_src"]
    try:
        return bool(src) and Path(src).is_file()
    except OSError, ValueError:
        return False


def is_prompt_text(text: str) -> bool:
    """A user line says something once private, pasted and image placeholders are removed."""
    return bool(_PLACEHOLDERS.sub("", text).strip())


class Queue:
    def __init__(
        self,
        conn: sqlite3.Connection,
        clock: Clock,
        transcripts: Path,
        forks: Forks | None = None,
    ) -> None:
        self._conn = conn
        self._clock = clock
        self._transcripts = transcripts
        self._forks = forks or Forks(conn, transcripts)

    def prefilter(self, exclude: Sequence[str]) -> list[Session]:
        """Skip pending sessions that are excluded or hold no prompt text; return them. A
        folder is excluded on every PC (`folders.Places`)."""
        roots = [root for root in exclude if root.strip()]
        rows = self._conn.execute(
            "SELECT * FROM sessions WHERE status = 'pending' ORDER BY id"
        ).fetchall()
        now, where = self._clock.now(), places(self._conn)
        # Files are read before the write lock is taken.
        skips: list[tuple[int, int, int]] = []  # (id, old read_upto, new read_upto)
        for row in rows:
            if row["cwd"].strip() and any(
                path_within(spot, root) for spot in where.every(row["cwd"]) for root in roots
            ):
                skips.append((row["id"], row["read_upto"], row["read_upto"]))
            elif _copy_to_come(row, now):
                continue  # wave 2, A2.2: an ended session's copy older than its end may lack it
            elif row["copied_at"] is not None:
                end = self._end_if_no_prompt(session_from_row(row))
                if end is not None:
                    skips.append((row["id"], row["read_upto"], end))
            elif row["ended_at"] is not None and not self._has_copy_file(row["ext_id"]):
                # wave 2, A2.4: ended, never copied, no copy file and no live file to copy:
                # nothing can be read, and it was counted as waiting forever
                skips.append((row["id"], row["read_upto"], row["read_upto"]))
        skipped = []
        with transaction(self._conn):
            for session_id, old, new in skips:
                cur = self._conn.execute(
                    "UPDATE sessions SET status = 'skipped', read_upto = ? "
                    "WHERE id = ? AND status = 'pending' AND read_upto = ?",
                    (new, session_id, old),
                )
                if cur.rowcount:
                    skipped.append(session_id)
        return [self._get(session_id) for session_id in skipped]

    def candidates(self) -> list[Session]:
        """Pending sessions with a copy, oldest first: by their end, or by their checkpoint if
        still going (`QUEUE_KEY`). No budget here (batch builder)."""
        rows = self._conn.execute(
            "SELECT * FROM sessions WHERE status = 'pending' AND copied_at IS NOT NULL "
            f"ORDER BY {QUEUE_KEY}, id"
        ).fetchall()
        return [session_from_row(row) for row in rows]

    def claim(self, session_ids: Sequence[int]) -> list[Session]:
        """Lease the given sessions that are still pending with a copy; ignore the rest."""
        now = format_instant(self._clock.now())
        taken = []
        with transaction(self._conn):
            for session_id in dict.fromkeys(session_ids):
                cur = self._conn.execute(
                    "UPDATE sessions SET status = 'running', claimed_at = ? "
                    "WHERE id = ? AND status = 'pending' AND copied_at IS NOT NULL",
                    (now, session_id),
                )
                if cur.rowcount:
                    taken.append(session_id)
        return [self._get(session_id) for session_id in taken]

    def release(self, session_id: int) -> Session:
        """A claimed session the batch didn't use goes back to pending; no attempt counted."""
        with transaction(self._conn):
            self._running(session_id)
            self._conn.execute(
                "UPDATE sessions SET status = 'pending', claimed_at = NULL WHERE id = ?",
                (session_id,),
            )
        return self._get(session_id)

    def fail(self, session_id: int) -> Session:
        """One more failed attempt: back to pending, or `failed` at the third."""
        with transaction(self._conn):
            self._fail(self._running(session_id))
        return self._get(session_id)

    def start_run(
        self,
        parts: Sequence[RunPart],
        provider: str,
        render: Callable[[int, list[int]], tuple[str, dict[str, int]]],
        *,
        model: str | None = None,
    ) -> StartedRun | None:
        """Claim the parts' sessions and create the run, in one transaction.

        A part is claimed only if its session is still pending with a copy and hasn't moved
        (`from_line == read_upto`); the others are dropped. The claimed parts keep the given
        order in `run_sessions.position`, so `batch show` renders the same pages even if a
        session ends or resumes during the run. `render(run_id, claimed)` builds
        the batch text from the claimed parts and returns it with the run's stats; if it
        raises, nothing is claimed and no run exists. Nothing claimable → None.
        """
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        now = format_instant(self._clock.now())
        with transaction(self._conn):
            claimed = []
            for part in parts:
                cur = self._conn.execute(
                    "UPDATE sessions SET status = 'running', claimed_at = ? WHERE id = ? "
                    "AND status = 'pending' AND copied_at IS NOT NULL AND read_upto = ?",
                    (now, part.session_id, part.from_line),
                )
                if cur.rowcount:
                    claimed.append(part)
            if not claimed:
                return None
            cur = self._conn.execute(
                "INSERT INTO consolidation_runs (uuid, started_at, provider, model) "
                "VALUES (?, ?, ?, ?)",
                (new_uuid(), now, provider, model),
            )
            assert cur.lastrowid is not None
            run_id = cur.lastrowid
            self._conn.executemany(
                "INSERT INTO run_sessions (run_id, session_id, from_line, to_line, position) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (run_id, p.session_id, p.from_line, p.to_line, position)
                    for position, p in enumerate(claimed)
                ],
            )
            ids = [p.session_id for p in claimed]
            text, stats = render(run_id, ids)
            self._conn.execute(
                "UPDATE consolidation_runs SET stats = ? WHERE id = ?",
                (json.dumps(stats, sort_keys=True), run_id),
            )
        return StartedRun(run_id, ids, text)

    def abandon_run(self, run_id: int, *, count_attempt: bool, give_up: bool = False) -> None:
        """An unattended run gave up: it is `failed` and its sessions go back to the queue, with
        or without one more attempt; with `give_up` they are `failed` at once (a batch too big
        to send stays too big; wave 2, A4.8). Only a run still `running` counts: one that
        `expire` has already failed may have had its sessions claimed by another run since."""
        with transaction(self._conn):
            cur = self._conn.execute(
                "UPDATE consolidation_runs SET status = 'failed', finished_at = ? "
                "WHERE id = ? AND status = 'running'",
                (format_instant(self._clock.now()), run_id),
            )
            if not cur.rowcount:
                return
            rows = self._conn.execute(
                "SELECT s.* FROM sessions s JOIN run_sessions rs ON rs.session_id = s.id "
                "WHERE rs.run_id = ? AND s.status = 'running'",
                (run_id,),
            ).fetchall()
            for row in rows:
                if give_up:
                    self._conn.execute(
                        "UPDATE sessions SET status = 'failed', attempts = ?, claimed_at = NULL "
                        "WHERE id = ?",
                        (max(MAX_ATTEMPTS, row["attempts"] + 1), row["id"]),
                    )
                elif count_attempt:
                    self._fail(row)
                else:
                    self._conn.execute(
                        "UPDATE sessions SET status = 'pending', claimed_at = NULL WHERE id = ?",
                        (row["id"],),
                    )

    def last_session_id(self) -> int:
        row = self._conn.execute("SELECT coalesce(max(id), 0) FROM sessions").fetchone()
        return int(row[0])

    def quarantine_own(self, ext_id: str, *, after: int, cwd: str) -> int | None:
        """A session an unattended run logged for itself: the row with the call's id, or one
        newer than `after` in the run's folder (`cwd`). It can never reach a batch: `skipped`
        and closed, so a late `SessionEnd` or checkpoint leaves it alone. The first such id,
        or None."""
        now = format_instant(self._clock.now())
        with transaction(self._conn):
            rows = self._conn.execute(
                "SELECT id, ext_id, cwd FROM sessions WHERE ext_id = ? OR id > ? ORDER BY id",
                (ext_id, after),
            ).fetchall()
            own = [
                row["id"]
                for row in rows
                if row["ext_id"] == ext_id or (row["cwd"].strip() and path_within(row["cwd"], cwd))
            ]
            for session_id in own:
                self._conn.execute(
                    "UPDATE sessions SET status = 'skipped', claimed_at = NULL, "
                    "ended_at = coalesce(ended_at, ?), end_reason = coalesce(end_reason, ?) "
                    "WHERE id = ? AND status IN ('idle', 'pending')",
                    (now, "unattended-run", session_id),
                )
        return own[0] if own else None

    def expire(self) -> list[Session]:
        """A lease older than `LEASE` is a crash: its session counts a failed attempt, and a
        run still `running` after `LEASE` (runs start with their claims) is `failed`."""
        now = self._clock.now()
        cutoff = format_instant(now - LEASE)
        with transaction(self._conn):
            rows = self._conn.execute(
                "SELECT * FROM sessions WHERE status = 'running' AND claimed_at < ? ORDER BY id",
                (cutoff,),
            ).fetchall()
            for row in rows:
                self._fail(row)
            self._conn.execute(
                "UPDATE consolidation_runs SET status = 'failed', finished_at = ? "
                "WHERE status = 'running' AND started_at < ?",
                (format_instant(now), cutoff),
            )
        return [self._get(row["id"]) for row in rows]

    # --- helpers ---

    def _has_copy_file(self, ext_id: str) -> bool:
        """A copy written but not yet marked (the job stopped before `mark_copied`)."""
        try:
            return copy_path(self._transcripts, ext_id).is_file()
        except OSError, ValueError:
            return True  # can't tell: keep it

    def _end_if_no_prompt(self, session: Session) -> int | None:
        """The copy's end if it holds no prompt text after `read_upto`; None to keep it. A
        fork's inherited lines aren't its own (wave 2, A2.3)."""
        try:
            reading = read_transcript(
                copy_path(self._transcripts, session.ext_id),
                session.read_upto,
                skip_uuids=self._forks.inherited(session),
            )
        except OSError, ValueError:
            return None
        if reading.unreadable:
            return None
        for line in reading.lines:
            if line.role == "user" and is_prompt_text(line.text):
                return None
        return reading.end

    def _fail(self, row: sqlite3.Row) -> None:
        attempts = row["attempts"] + 1
        status = "failed" if attempts >= MAX_ATTEMPTS else "pending"
        self._conn.execute(
            "UPDATE sessions SET status = ?, attempts = ?, claimed_at = NULL WHERE id = ?",
            (status, attempts, row["id"]),
        )

    def _running(self, session_id: int) -> sqlite3.Row:
        row: sqlite3.Row | None = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise RecordNotFound(f"no session {session_id}")
        if row["status"] != "running":
            raise InvalidOperation(f"session {session_id} is {row['status']}, not running")
        return row

    def _get(self, session_id: int) -> Session:
        row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return session_from_row(row)


def check_running(conn: sqlite3.Connection, clock: Clock, run_id: int) -> None:
    """Refuse a run that is missing, no longer `running`, or past its lease (apply, show)."""
    row = conn.execute(
        "SELECT status, started_at FROM consolidation_runs WHERE id = ?", (run_id,)
    ).fetchone()
    if row is None:
        raise RecordNotFound(f"no run r{run_id}")
    if row["status"] != "running":
        raise InvalidOperation(f"r{run_id} is {row['status']}, not running")
    if clock.now() - parse_instant(row["started_at"]) > LEASE:
        raise InvalidOperation(f"r{run_id} is past its lease; start a new batch")


def run_parts(conn: sqlite3.Connection, run_id: int) -> list[RunPart]:
    """A run's parts, in session id order."""
    return [
        RunPart(r["session_id"], r["from_line"], r["to_line"])
        for r in conn.execute(
            "SELECT * FROM run_sessions WHERE run_id = ? ORDER BY session_id, from_line",
            (run_id,),
        )
    ]


@dataclass(frozen=True)
class RunPart:
    session_id: int
    from_line: int
    to_line: int


@dataclass(frozen=True)
class StartedRun:
    run_id: int
    claimed: list[int]
    text: str
