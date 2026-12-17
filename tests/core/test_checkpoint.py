"""The checkpoint (slice 6b cycle 6a, design chunk 2 "Checkpoint"; owner Q2, Q3).

A going session that is not forgotten and not held, in `idle`, `done` or `skipped`, becomes
`pending` with `checkpoint_at` = now, so a session that never ends is still consolidated.
`older_than` is the Stop hook's daily check. The hooks (cycle 6c) copy the transcript when
`checkpoint` returns True.
"""

import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from change_lists import summarised
from memjoin.core.apply import Applier
from memjoin.core.batch import BatchBuilder
from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.queue import Queue
from memjoin.core.sessions import DAILY_CHECKPOINT, Sessions, StartSource

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
SRC = "/home/example/.claude/projects/plot-app/a.jsonl"
ZONE = local_zone("Europe/Copenhagen")
FIELDS = ("status", "checkpoint_at", "ended_at", "transcript_src", "read_upto", "claimed_at")


def at(minutes: float) -> str:
    return format_instant(T0 + timedelta(minutes=minutes))


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0)


@pytest.fixture
def sessions(conn: sqlite3.Connection, clock: FixedClock) -> Sessions:
    return Sessions(conn, clock, ZONE)


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


def make(
    conn: sqlite3.Connection,
    status: str = "idle",
    *,
    started: datetime = T0 - timedelta(hours=3),
    **columns: object,
) -> int:
    Sessions(conn, FixedClock(started)).start(
        "a", cwd=CWD, transcript_src="/old/a.jsonl", source=StartSource.STARTUP
    )
    values: dict[str, object] = {"status": status} | columns
    if status in ("pending", "running") and values.get("ended_at") is None:
        values.setdefault("checkpoint_at", at(-120))
    if status == "running":
        values.setdefault("claimed_at", at(-5))
    sets = ", ".join(f"{k} = ?" for k in values)
    conn.execute(f"UPDATE sessions SET {sets} WHERE ext_id = 'a'", list(values.values()))
    return int(conn.execute("SELECT id FROM sessions WHERE ext_id = 'a'").fetchone()[0])


def row(conn: sqlite3.Connection) -> dict[str, object]:
    r = conn.execute("SELECT * FROM sessions WHERE ext_id = 'a'").fetchone()
    return {k: r[k] for k in FIELDS}


def checkpoint(sessions: Sessions, **kw: object) -> bool:
    return sessions.checkpoint("a", cwd=CWD, transcript_src=SRC, **kw)  # type: ignore[arg-type]


def events(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT count(*) FROM time_events").fetchone()[0])


def reverted_run(conn: sqlite3.Connection, session_id: int) -> None:
    """The session's newest run was reverted: with `skipped`, the hold."""
    cur = conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status) "
        "VALUES ('run-1', ?, ?, 'cc-skill', 'reverted')",
        (at(-60), at(-50)),
    )
    conn.execute(
        "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, 0, 2)",
        (cur.lastrowid, session_id),
    )


# --- C1, C2, C11: what a checkpoint queues ---


@pytest.mark.parametrize("status", ["idle", "done", "skipped"])
def test_a_checkpoint_queues_a_going_session(
    conn: sqlite3.Connection, sessions: Sessions, status: str
) -> None:
    make(conn, status)
    before = events(conn)
    assert checkpoint(sessions) is True
    r = row(conn)
    assert (r["status"], r["checkpoint_at"], r["ended_at"]) == ("pending", at(0), None)
    assert r["transcript_src"] == SRC
    assert events(conn) == before  # not activity: the sweep's idle clock doesn't move


# --- C3, C4, C5, C6: what it leaves alone ---


@pytest.mark.parametrize("status", ["pending", "running", "failed"])
def test_a_queued_or_failed_session_is_not_stamped_again(
    conn: sqlite3.Connection, sessions: Sessions, status: str
) -> None:
    make(conn, status)
    before = row(conn)
    assert checkpoint(sessions) is False
    assert row(conn) == before | {"transcript_src": SRC}


@pytest.mark.parametrize("older_than", [None, DAILY_CHECKPOINT])
def test_a_held_session_is_not_queued(
    conn: sqlite3.Connection, sessions: Sessions, older_than: timedelta | None
) -> None:
    reverted_run(conn, make(conn, "skipped", started=T0 - timedelta(days=5)))
    assert checkpoint(sessions, older_than=older_than) is False
    assert (row(conn)["status"], row(conn)["checkpoint_at"]) == ("skipped", None)
    assert row(conn)["transcript_src"] == SRC


def test_a_prefilter_skip_is_not_a_hold(conn: sqlite3.Connection, sessions: Sessions) -> None:
    sid = make(conn, "skipped")
    reverted_run(conn, sid)
    conn.execute(  # a newer run stands, so the session was requeued and read again since
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status) "
        "VALUES ('run-2', ?, ?, 'cc-skill', 'done')",
        (at(-40), at(-30)),
    )
    conn.execute(
        "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (2, ?, 0, 2)",
        (sid,),
    )
    assert checkpoint(sessions) is True


def test_a_forgotten_session_is_left_alone(conn: sqlite3.Connection, sessions: Sessions) -> None:
    make(conn, "done", forgotten_at=at(-30))
    before = row(conn)
    assert checkpoint(sessions) is False
    assert row(conn) == before  # not even the transcript path


@pytest.mark.parametrize("status", ["pending", "done", "skipped"])
def test_an_ended_session_is_left_alone(
    conn: sqlite3.Connection, sessions: Sessions, status: str
) -> None:
    make(conn, status, ended_at=at(-30), end_reason="logout")
    before = row(conn)
    assert checkpoint(sessions) is False
    assert row(conn) == before | {"transcript_src": SRC}


@pytest.mark.parametrize(
    ("status", "queued", "checkpointed"),
    [("done", True, at(0)), ("pending", False, at(-30)), ("failed", False, None)],
)
def test_a_lost_session_is_reopened_first(
    conn: sqlite3.Connection,
    sessions: Sessions,
    status: str,
    queued: bool,
    checkpointed: str | None,
) -> None:
    """The sweep was wrong: a compaction means the conversation goes on (as a prompt does).
    Reopened by the usual rule, then checkpointed if its state allows."""
    make(conn, status, ended_at=at(-30), end_reason="lost")
    assert checkpoint(sessions) is queued
    r = row(conn)
    assert (r["status"], r["ended_at"], r["checkpoint_at"]) == (
        "pending" if queued else status,
        None,
        checkpointed,
    )


def test_a_held_lost_session_stays_ended(conn: sqlite3.Connection, sessions: Sessions) -> None:
    reverted_run(conn, make(conn, "skipped", ended_at=at(-30), end_reason="lost"))
    assert checkpoint(sessions) is False
    assert (row(conn)["status"], row(conn)["ended_at"]) == ("skipped", at(-30))


# --- C7, C10 ---


def test_an_unknown_session_is_created_and_queued(
    conn: sqlite3.Connection, sessions: Sessions
) -> None:
    assert checkpoint(sessions) is True
    r = conn.execute("SELECT * FROM sessions WHERE ext_id = 'a'").fetchone()
    assert (r["status"], r["checkpoint_at"], r["started_at"], r["cwd"]) == (
        "pending",
        at(0),
        at(0),
        CWD,
    )


def test_the_daily_check_on_an_unknown_session_only_creates_it(
    conn: sqlite3.Connection, sessions: Sessions
) -> None:
    assert checkpoint(sessions, older_than=DAILY_CHECKPOINT) is False  # it starts now
    r = conn.execute("SELECT status, checkpoint_at FROM sessions WHERE ext_id = 'a'").fetchone()
    assert tuple(r) == ("idle", None)


def test_a_session_id_is_required(sessions: Sessions) -> None:
    with pytest.raises(ValueError, match="session id"):
        sessions.checkpoint("  ", cwd=CWD, transcript_src=SRC)


# --- C8: the daily check ---


@pytest.mark.parametrize(
    ("last", "started", "queued"),
    [
        (at(-24 * 60), None, False),  # exactly 24 h: not over
        (at(-24 * 60 - 1 / 60), None, True),  # 24 h and 1 s
        (None, T0 - timedelta(hours=25), True),  # no checkpoint yet: since the start
        (None, T0 - timedelta(hours=23), False),
        # accepted: a session resumed days later is queued at its first Stop (one cheap run)
        (None, T0 - timedelta(days=4), True),
        (at(-60), T0 - timedelta(hours=48), False),  # the checkpoint counts, not the start
    ],
)
def test_the_daily_check(
    conn: sqlite3.Connection,
    sessions: Sessions,
    last: str | None,
    started: datetime | None,
    queued: bool,
) -> None:
    make(conn, "done", started=started or T0 - timedelta(hours=30), checkpoint_at=last)
    assert checkpoint(sessions, older_than=DAILY_CHECKPOINT) is queued
    assert row(conn)["status"] == ("pending" if queued else "done")


def test_an_unchanged_transcript_path_is_not_written_again(
    conn: sqlite3.Connection, sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Stop hook asks on every turn: a no-op check writes nothing."""
    make(conn, "idle", transcript_src=SRC)
    writes: list[dict[str, object]] = []
    real = Sessions._set

    def counting(self: Sessions, session_id: int, **values: object) -> None:
        writes.append(values)
        real(self, session_id, **values)

    monkeypatch.setattr(Sessions, "_set", counting)
    assert checkpoint(sessions, older_than=DAILY_CHECKPOINT) is False
    assert writes == []
    assert checkpoint(sessions) is True
    assert [sorted(w) for w in writes] == [["checkpoint_at", "status"]]


def test_the_daily_check_leaves_an_old_pending_session(
    conn: sqlite3.Connection, sessions: Sessions
) -> None:
    make(conn, "pending", started=T0 - timedelta(hours=50), checkpoint_at=at(-48 * 60))
    assert checkpoint(sessions, older_than=DAILY_CHECKPOINT) is False
    assert row(conn)["checkpoint_at"] == at(-48 * 60)


def test_daily_is_24_hours() -> None:
    assert timedelta(hours=24) == DAILY_CHECKPOINT


# --- C9, C12: the round trip with the queue ---


def write_copy(transcripts: Path, lines: list[dict[str, object]], mode: str = "w") -> None:
    with (transcripts / "a.jsonl").open(mode, encoding="utf-8", newline="") as f:
        f.write("".join(json.dumps(line) + "\n" for line in lines))


def turn(text: str) -> list[dict[str, object]]:
    return [
        {"type": "user", "origin": {"kind": "human"}, "message": {"content": text}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}},
    ]


def test_a_checkpoint_feeds_the_queue_again_and_again(
    conn: sqlite3.Connection, sessions: Sessions, clock: FixedClock, transcripts: Path
) -> None:
    make(conn, "idle")
    write_copy(transcripts, turn("I use R now"))
    assert checkpoint(sessions) is True
    assert sessions.uncopied(limit=5) == ["a"]
    assert Queue(conn, clock, transcripts).candidates() == []  # no copy yet
    sessions.mark_copied("a")
    assert [s.ext_id for s in Queue(conn, clock, transcripts).candidates()] == ["a"]
    status = sessions.queue()
    assert (status.pending, status.oldest_pending) == (1, date(2026, 11, 1))

    def consolidate() -> tuple[int, int]:
        batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
        assert batch is not None
        doc = json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, [])})
        Applier(conn, clock, transcripts, ZONE).apply(batch.run_id, doc)
        return batch.parts[0].from_line, batch.parts[0].to_line

    assert consolidate() == (0, 2)
    assert row(conn)["status"] == "done"
    clock.advance(timedelta(hours=25))
    write_copy(transcripts, turn("and SQL"), mode="a")
    assert checkpoint(sessions, older_than=DAILY_CHECKPOINT) is True
    assert row(conn)["checkpoint_at"] == format_instant(clock.now())
    sessions.mark_copied("a")
    assert consolidate() == (2, 4)
    assert (row(conn)["status"], row(conn)["read_upto"], row(conn)["ended_at"]) == (
        "done",
        4,
        None,
    )


def test_a_checkpoint_during_a_run_leaves_the_new_lines_for_the_next_run(
    conn: sqlite3.Connection, sessions: Sessions, clock: FixedClock, transcripts: Path
) -> None:
    """Running: not restamped. The hook's copy brings the new lines anyway; apply then leaves
    the session pending (the copy grew) and the next run reads from `read_upto`."""
    make(conn, "idle")
    write_copy(transcripts, turn("I use R now"))
    checkpoint(sessions)
    sessions.mark_copied("a")
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert batch is not None
    clock.advance(timedelta(minutes=5))
    write_copy(transcripts, turn("and SQL"), mode="a")
    assert checkpoint(sessions) is False  # a compaction during the run
    assert row(conn)["checkpoint_at"] == at(0)
    sessions.mark_copied("a")  # the PreCompact copy
    doc = json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, [])})
    Applier(conn, clock, transcripts, ZONE).apply(batch.run_id, doc)
    assert (row(conn)["status"], row(conn)["read_upto"]) == ("pending", 2)
    again = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert again is not None
    assert [(p.from_line, p.to_line) for p in again.parts] == [(2, 4)]


def test_a_daily_checkpoint_with_nothing_new_is_skipped_without_a_batch(
    conn: sqlite3.Connection, sessions: Sessions, clock: FixedClock, transcripts: Path
) -> None:
    """Every day a quiet `done` session is queued again; the pre-filter marks it `skipped`
    (no prompt text after `read_upto`, here no lines at all), so no batch and no LLM."""
    make(conn, "done", started=T0 - timedelta(hours=30), read_upto=2)
    write_copy(transcripts, turn("I use R now"))
    assert checkpoint(sessions, older_than=DAILY_CHECKPOINT) is True
    sessions.mark_copied("a")
    assert BatchBuilder(conn, clock, transcripts, ZONE).next([]) is None
    assert (row(conn)["status"], row(conn)["read_upto"]) == ("skipped", 2)
    assert conn.execute("SELECT count(*) FROM consolidation_runs").fetchone()[0] == 0
