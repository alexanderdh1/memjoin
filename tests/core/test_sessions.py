"""Sessions and time events: what the hooks record, deterministically."""

import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from memjoin.core.active_time import Event, active_intervals
from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.db import TransactionActive, transaction
from memjoin.core.errors import RecordNotFound
from memjoin.core.queue import LEASE
from memjoin.core.sessions import QueueStatus, Sessions, StartSource, is_hand_back, sweep_due

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
SRC = "/home/example/.claude/projects/plot-app/abc.jsonl"
STARTUP, RESUME, CLEAR, COMPACT = (
    StartSource.STARTUP,
    StartSource.RESUME,
    StartSource.CLEAR,
    StartSource.COMPACT,
)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0)


@pytest.fixture
def s(conn: sqlite3.Connection, clock: FixedClock) -> Sessions:
    return Sessions(conn, clock, local_zone("Europe/Berlin"))


def events(conn: sqlite3.Connection, ext_id: str) -> list[tuple[str, str, int | None]]:
    rows = conn.execute(
        "SELECT kind, at, window_s FROM time_events JOIN sessions ON sessions.id = session_id "
        "WHERE ext_id = ? ORDER BY time_events.id",
        (ext_id,),
    )
    return [(r[0], r[1], r[2]) for r in rows]


def start(s: Sessions, ext_id: str = "a", source: StartSource = STARTUP) -> None:
    s.start(ext_id, cwd=CWD, transcript_src=SRC, source=source)


def set_status(conn: sqlite3.Connection, ext_id: str, status: str, **extra: object) -> None:
    sets = ", ".join(["status = ?", *(f"{k} = ?" for k in extra)])
    conn.execute(f"UPDATE sessions SET {sets} WHERE ext_id = ?", [status, *extra.values(), ext_id])


# --- start / prompt / stop / end ---


def test_startup_opens_a_session(s: Sessions, conn: sqlite3.Connection) -> None:
    start(s)
    row = s.get("a")
    assert (row.status, row.cwd, row.transcript_src, row.started_at, row.client) == (
        "idle",
        CWD,
        SRC,
        T0,
        "claude-code",
    )
    assert (row.ended_at, row.end_reason, row.parent_id, row.read_upto) == (None, None, None, 0)
    assert events(conn, "a") == [("start", "2026-11-01T09:00:00Z", None)]


def test_prompt_and_stop_events(s: Sessions, conn: sqlite3.Connection, clock: FixedClock) -> None:
    start(s)
    clock.advance(timedelta(minutes=1))
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    clock.advance(timedelta(minutes=4))
    s.stop("a", cwd=CWD, transcript_src=SRC, window_s=1200)
    clock.advance(timedelta(minutes=1))
    s.stop("a", cwd=CWD, transcript_src=SRC)
    assert events(conn, "a")[1:] == [
        ("prompt", "2026-11-01T09:01:00Z", None),
        ("stop", "2026-11-01T09:05:00Z", 1200),
        ("stop", "2026-11-01T09:06:00Z", None),
    ]


@pytest.mark.parametrize("window", [0, -1])
def test_bad_window_refused(s: Sessions, window: int) -> None:
    start(s)
    with pytest.raises(ValueError, match="window"):
        s.stop("a", cwd=CWD, transcript_src=SRC, window_s=window)
    s.stop("a", cwd=CWD, transcript_src=SRC, window_s=1)


def test_end_queues_the_session(s: Sessions, conn: sqlite3.Connection, clock: FixedClock) -> None:
    start(s)
    clock.advance(timedelta(hours=1))
    s.end("a", reason="prompt_input_exit", cwd=CWD, transcript_src=SRC)
    row = s.get("a")
    assert (row.status, row.ended_at, row.end_reason) == (
        "pending",
        T0 + timedelta(hours=1),
        "prompt_input_exit",
    )
    assert events(conn, "a")[-1] == ("end", "2026-11-01T10:00:00Z", None)


@pytest.mark.parametrize("status", ["pending", "running", "done", "skipped", "failed"])
def test_end_on_a_closed_session_changes_nothing(
    s: Sessions, conn: sqlite3.Connection, status: str
) -> None:
    start(s)
    set_status(conn, "a", status, ended_at=format_instant(T0))  # closed: ended
    before = s.get("a")
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    assert s.get("a") == before
    assert [e[0] for e in events(conn, "a")] == ["start"]


def test_end_clamps_to_the_start(s: Sessions, conn: sqlite3.Connection) -> None:
    late = FixedClock(T0 + timedelta(minutes=5))
    Sessions(conn, late, None).start("a", cwd=CWD, transcript_src=SRC, source=STARTUP)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)  # our clock is 5 min behind
    assert s.get("a").ended_at == T0 + timedelta(minutes=5)
    s.start("b", cwd=CWD, transcript_src=SRC, source=STARTUP)
    s.end("b", reason="other", cwd=CWD, transcript_src=SRC)  # same instant is fine
    assert s.get("b").ended_at == T0


# --- resume, compact, repeats, unknown ids ---


@pytest.mark.parametrize("status", ["pending", "done", "skipped", "failed"])
def test_resume_reopens(s: Sessions, conn: sqlite3.Connection, status: str) -> None:
    start(s)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    set_status(conn, "a", status, read_upto=40, attempts=2, summary="plot-app: CSV")
    s.start("a", cwd=CWD, transcript_src=SRC + ".2", source=RESUME)
    row = s.get("a")
    assert (row.status, row.ended_at, row.end_reason) == (status, None, None)  # queue state kept
    assert (row.read_upto, row.attempts, row.summary) == (40, 2, "plot-app: CSV")
    assert row.transcript_src == SRC + ".2"
    assert [e[0] for e in events(conn, "a")] == ["start", "end", "start"]


def test_resume_leaves_a_running_session_running(s: Sessions, conn: sqlite3.Connection) -> None:
    start(s)
    set_status(conn, "a", "running", ended_at="2026-11-01T09:00:00Z")
    start(s, source=RESUME)
    assert s.get("a").status == "running"
    assert [e[0] for e in events(conn, "a")] == ["start", "start"]


def test_resume_of_an_unknown_id_creates_a_row(s: Sessions) -> None:
    start(s, "new", RESUME)
    assert (s.get("new").status, s.get("new").parent_id) == ("idle", None)


def test_compact(s: Sessions, conn: sqlite3.Connection) -> None:
    start(s)
    before = s.get("a")
    start(s, source=COMPACT)
    assert s.get("a") == before
    assert len(events(conn, "a")) == 1
    start(s, "b", COMPACT)
    assert s.get("b").status == "idle"
    assert events(conn, "b") == []


@pytest.mark.parametrize("source", [STARTUP, CLEAR])
def test_repeated_start_adds_an_event_only(
    s: Sessions, conn: sqlite3.Connection, source: StartSource
) -> None:
    start(s)
    start(s, source=source)
    assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
    assert s.get("a").status == "idle"
    assert [e[0] for e in events(conn, "a")] == ["start", "start"]


@pytest.mark.parametrize("call", ["prompt", "stop", "end"])
def test_unknown_ids_get_a_row_first(s: Sessions, conn: sqlite3.Connection, call: str) -> None:
    if call == "prompt":
        s.prompt("x", cwd=CWD, transcript_src=None)
    elif call == "stop":
        s.stop("x", cwd=CWD, transcript_src=None)
    else:
        s.end("x", reason="other", cwd=CWD, transcript_src=None)
    row = s.get("x")
    assert (row.started_at, row.cwd, row.transcript_src) == (T0, CWD, None)
    assert [e[0] for e in events(conn, "x")] == [call]


def test_later_calls_update_the_transcript_path_not_the_cwd(s: Sessions) -> None:
    start(s)
    s.prompt("a", cwd="/elsewhere", transcript_src=SRC + ".moved")
    s.stop("a", cwd="/elsewhere", transcript_src=None)  # None keeps the known path
    assert (s.get("a").cwd, s.get("a").transcript_src) == (CWD, SRC + ".moved")


def test_activity_after_the_end(s: Sessions, conn: sqlite3.Connection) -> None:
    start(s)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    s.stop("a", cwd=CWD, transcript_src=SRC)  # a late Stop
    assert s.get("a").status == "pending"
    set_status(conn, "a", "pending", end_reason="lost")
    s.prompt("a", cwd=CWD, transcript_src=SRC)  # the sweep was wrong: it is alive
    row = s.get("a")
    assert (row.status, row.ended_at, row.end_reason) == ("pending", None, None)  # still queued
    set_status(conn, "a", "done")
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    assert s.get("a").status == "done"
    # the lost end's event went with the reopen (wave 2, A3.7): it would cut the reply window
    assert [e[0] for e in events(conn, "a")] == ["start", "stop", "prompt", "prompt"]


# --- a lost session reopens after consolidation (error review 2.1; owner 2026-11-04) ---


def run(conn: sqlite3.Connection, ext_id: str, status: str, from_line: int, to_line: int) -> int:
    """A consolidation run holding the session's lines `from_line`..`to_line`."""
    finished = None if status == "running" else "2026-11-01T09:30:00Z"
    cur = conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status) "
        "VALUES (?, '2026-11-01T09:20:00Z', ?, 'cc-skill', ?)",
        (f"run-{ext_id}-{status}-{from_line}-{to_line}-{conn.total_changes}", finished, status),
    )
    session = conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()[0]
    conn.execute(
        "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, ?, ?)",
        (cur.lastrowid, session, from_line, to_line),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def lost(conn: sqlite3.Connection, s: Sessions, status: str, read_upto: int = 4) -> None:
    start(s)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    set_status(
        conn,
        "a",
        status,
        end_reason="lost",
        read_upto=read_upto,
        summary="did things",
        copied_at="2026-11-01T09:10:00Z",
    )


@pytest.mark.parametrize("call", ["prompt", "stop"])
@pytest.mark.parametrize("status", ["done", "skipped"])
def test_activity_reopens_a_lost_session_after_consolidation(
    conn: sqlite3.Connection, s: Sessions, status: str, call: str
) -> None:
    lost(conn, s, status)
    getattr(s, call)("a", cwd=CWD, transcript_src=SRC)
    row = conn.execute("SELECT * FROM sessions WHERE ext_id = 'a'").fetchone()
    assert (row["status"], row["ended_at"], row["end_reason"]) == (status, None, None)
    assert (row["read_upto"], row["summary"], row["copied_at"]) == (
        4,
        "did things",
        "2026-11-01T09:10:00Z",
    )
    assert events(conn, "a")[-1][0] == call
    s.end("a", reason="logout", cwd=CWD, transcript_src=SRC)
    row = conn.execute("SELECT * FROM sessions WHERE ext_id = 'a'").fetchone()
    assert (row["status"], row["end_reason"], row["read_upto"]) == ("pending", "logout", 4)


@pytest.mark.parametrize("from_line", [0, 2])
def test_a_session_whose_run_was_reverted_stays_skipped(
    conn: sqlite3.Connection, s: Sessions, from_line: int
) -> None:
    lost(conn, s, "skipped", read_upto=from_line)
    if from_line:
        run(conn, "a", "done", 0, from_line)  # an earlier run still stands
    run(conn, "a", "reverted", from_line, 6)
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    assert s.get("a").status == "skipped"  # the undone lines wait for `memjoin requeue`
    assert events(conn, "a")[-1][0] == "prompt"


def test_a_resume_of_a_reverted_session_stays_skipped(
    conn: sqlite3.Connection, s: Sessions
) -> None:
    lost(conn, s, "skipped", read_upto=0)
    conn.execute("UPDATE sessions SET end_reason = 'other' WHERE ext_id = 'a'")
    run(conn, "a", "reverted", 0, 6)
    start(s, source=RESUME)
    assert s.get("a").status == "skipped"


@pytest.mark.parametrize("status", ["pending", "failed"])
def test_a_requeued_session_is_no_longer_held(
    conn: sqlite3.Connection, s: Sessions, status: str
) -> None:
    """Requeue keeps the reverted run's row; only a `skipped` session is held by it."""
    lost(conn, s, status, read_upto=0)
    run(conn, "a", "reverted", 0, 6)
    if status == "pending":
        s.prompt("a", cwd=CWD, transcript_src=SRC)  # the sweep was wrong: still going
    else:
        start(s, source=RESUME)
    assert (s.get("a").status, s.get("a").ended_at) == (status, None)


def test_a_newer_standing_run_lifts_the_revert(conn: sqlite3.Connection, s: Sessions) -> None:
    lost(conn, s, "done", read_upto=6)
    run(conn, "a", "reverted", 0, 3)
    run(conn, "a", "done", 0, 6)  # requeued and consolidated again
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    assert (s.get("a").status, s.get("a").ended_at) == ("done", None)


@pytest.mark.parametrize(
    ("status", "end_reason"),
    [("failed", "lost"), ("failed", "other"), ("running", "lost"), ("done", "other")],
)
def test_other_closed_sessions_keep_their_status(
    conn: sqlite3.Connection, s: Sessions, status: str, end_reason: str
) -> None:
    lost(conn, s, status)
    conn.execute(
        "UPDATE sessions SET end_reason = ?, claimed_at = ? WHERE ext_id = 'a'",
        (end_reason, "2026-10-01T00:00:00Z" if status == "running" else None),
    )  # a running claim long expired still holds
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    assert s.get("a").status == status


# --- a resume whose start hook failed (wave 2, A2.12) ---


def test_a_prompt_after_a_real_end_reopens_the_session(
    conn: sqlite3.Connection, s: Sessions, clock: FixedClock
) -> None:
    """The resume's SessionStart failed open, so only the prompt says the session goes on;
    its later work was never queued."""
    start(s)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    first_end = s.get("a").ended_at
    set_status(conn, "a", "done")  # consolidated up to the end
    clock.advance(timedelta(hours=1))
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    row = s.get("a")
    assert (row.ended_at, row.status) == (None, "done")
    s.stop("a", cwd=CWD, transcript_src=SRC)  # a stop now is a normal one
    clock.advance(timedelta(minutes=10))
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    row = s.get("a")
    assert row.status == "pending"  # the later work is queued
    assert row.ended_at is not None
    assert first_end is not None
    assert row.ended_at > first_end


def test_a_pending_session_reopened_by_a_prompt_keeps_its_place(
    conn: sqlite3.Connection, s: Sessions, clock: FixedClock
) -> None:
    start(s)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    first_end = conn.execute("SELECT ended_at FROM sessions WHERE ext_id = 'a'").fetchone()[0]
    clock.advance(timedelta(hours=1))
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    row = conn.execute(
        "SELECT status, ended_at, checkpoint_at FROM sessions WHERE ext_id = 'a'"
    ).fetchone()
    assert tuple(row) == ("pending", None, first_end)  # once in the queue, at its old end


def test_a_late_stop_after_a_real_end_doesnt_reopen(s: Sessions) -> None:
    start(s)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    s.stop("a", cwd=CWD, transcript_src=SRC)
    assert s.get("a").ended_at is not None


def test_a_prompt_on_an_unknown_session_still_makes_one(s: Sessions) -> None:
    s.prompt("new", cwd=CWD, transcript_src=SRC)
    assert s.get("new").ended_at is None


def test_a_reopened_session_can_be_swept_again(
    conn: sqlite3.Connection, s: Sessions, clock: FixedClock
) -> None:
    lost(conn, s, "done")
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    clock.advance(timedelta(hours=7))
    swept = s.sweep_orphans(except_ext_id="b", last_write=lambda _: None)
    assert [x.ext_id for x in swept] == ["a"]
    row = conn.execute("SELECT status, end_reason, read_upto FROM sessions").fetchone()
    assert tuple(row) == ("pending", "lost", 4)


def test_an_excluded_lost_session_reopens_harmlessly(conn: sqlite3.Connection, s: Sessions) -> None:
    """A lost session skipped for its folder reopens too; the next prefilter skips it again,
    which is fine (no special case needed)."""
    lost(conn, s, "skipped")
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    assert (s.get("a").status, s.get("a").ended_at) == ("skipped", None)


# --- the model (slice 5 cycle 3b): SessionStart may carry it, nothing else does ---


def stored_model(conn: sqlite3.Connection, ext_id: str = "a") -> object:
    return conn.execute("SELECT model FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()[0]


def test_a_start_stores_the_model_and_a_later_one_updates_it(
    conn: sqlite3.Connection, s: Sessions
) -> None:
    session = s.start("a", cwd=CWD, transcript_src=SRC, source=STARTUP, model="claude-opus-5-5")
    assert session.model == "claude-opus-5-5"
    s.start("a", cwd=CWD, transcript_src=SRC, source=RESUME, model=" claude-sonnet-5-5 ")
    assert stored_model(conn) == "claude-sonnet-5-5"
    for source in (RESUME, COMPACT, CLEAR):
        s.start("a", cwd=CWD, transcript_src=SRC, source=source)  # no model: kept
    assert s.get("a").model == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    "bad",
    [None, 42, True, "", "   ", "x" * 101, "a\nb", "a\x00b", "a" + chr(0x200B) + "b", ["m"]],
)
def test_an_unusable_model_is_ignored(conn: sqlite3.Connection, s: Sessions, bad: object) -> None:
    s.start("a", cwd=CWD, transcript_src=SRC, source=STARTUP, model=bad)
    assert stored_model(conn) is None
    s.start("a", cwd=CWD, transcript_src=SRC, source=RESUME, model="m1")
    s.start("a", cwd=CWD, transcript_src=SRC, source=RESUME, model=bad)
    assert stored_model(conn) == "m1"


def test_a_hundred_characters_is_the_limit(conn: sqlite3.Connection, s: Sessions) -> None:
    s.start("a", cwd=CWD, transcript_src=SRC, source=STARTUP, model="x" * 100)
    assert stored_model(conn) == "x" * 100
    s.start("a", cwd=CWD, transcript_src=SRC, source=RESUME, model=chr(0xE9) * 100)
    assert stored_model(conn) == chr(0xE9) * 100  # characters, as SQLite's length
    s.start("a", cwd=CWD, transcript_src=SRC, source=RESUME, model="\tm2 ")
    assert stored_model(conn) == "m2"


def test_compact_updates_the_model_without_a_start_event(
    conn: sqlite3.Connection, s: Sessions
) -> None:
    start(s)
    s.start("a", cwd=CWD, transcript_src=SRC, source=COMPACT, model="m3")
    s.start("a", cwd=CWD, transcript_src=SRC, source=COMPACT, model="m3")  # a retry
    assert stored_model(conn) == "m3"
    assert [e[0] for e in events(conn, "a")] == ["start"]


def test_a_session_first_seen_by_a_prompt_gets_its_model_at_start(
    conn: sqlite3.Connection, s: Sessions
) -> None:
    s.prompt("a", cwd=CWD, transcript_src=SRC)
    assert stored_model(conn) is None
    s.start("a", cwd=CWD, transcript_src=SRC, source=RESUME, model="m4")
    assert stored_model(conn) == "m4"


def test_the_model_is_stored_without_reopening_a_held_session(
    conn: sqlite3.Connection, s: Sessions
) -> None:
    lost(conn, s, "skipped", read_upto=0)
    run(conn, "a", "reverted", 0, 6)
    s.start("a", cwd=CWD, transcript_src=SRC, source=RESUME, model="m5")
    assert (s.get("a").status, stored_model(conn)) == ("skipped", "m5")


def test_empty_ext_id_refused(s: Sessions) -> None:
    with pytest.raises(ValueError, match="session id"):
        s.start("", cwd=CWD, transcript_src=SRC, source=STARTUP)
    with pytest.raises(ValueError, match="session id"):
        s.prompt(" ", cwd=CWD, transcript_src=SRC)


def test_get_unknown(s: Sessions) -> None:
    with pytest.raises(RecordNotFound):
        s.get("nope")


# --- orphan sweep ---


def writes(**ages: timedelta | None) -> Callable[[str], datetime | None]:
    stamps = {src: (None if age is None else T0 - age) for src, age in ages.items()}
    return lambda src: stamps.get(src)


def opened(s: Sessions, clock: FixedClock, ext_id: str, ago: timedelta) -> None:
    Sessions(s._conn, FixedClock(clock.now() - ago), None).start(
        ext_id, cwd=CWD, transcript_src=f"/t/{ext_id}", source=STARTUP
    )


def test_sweep_closes_idle_sessions(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    opened(s, clock, "old", timedelta(hours=8))
    opened(s, clock, "young", timedelta(hours=5))
    opened(s, clock, "edge", timedelta(hours=6))
    opened(s, clock, "me", timedelta(hours=9))
    swept = s.sweep_orphans(
        except_ext_id="me",
        last_write=writes(**{"/t/old": timedelta(hours=7), "/t/young": None, "/t/edge": None}),
    )
    assert [x.ext_id for x in swept] == ["old"]
    old = s.get("old")
    assert (old.status, old.end_reason, old.ended_at) == (
        "pending",
        "lost",
        T0 - timedelta(hours=7),
    )
    assert events(conn, "old")[-1] == ("end", "2026-11-01T02:00:00Z", None)
    for ext_id in ("young", "edge", "me"):
        assert s.get(ext_id).status == "idle"


def test_sweep_uses_the_latest_activity(s: Sessions, clock: FixedClock) -> None:
    opened(s, clock, "a", timedelta(hours=10))
    opened(s, clock, "b", timedelta(hours=10))
    opened(s, clock, "c", timedelta(hours=10))
    swept = s.sweep_orphans(
        except_ext_id="me",
        last_write=writes(
            **{
                "/t/a": timedelta(hours=1),  # transcript still growing: alive
                "/t/b": timedelta(hours=12),  # older than its start: start counts
                "/t/c": None,
            }
        ),
    )
    assert [x.ext_id for x in swept] == ["b", "c"]
    assert s.get("b").ended_at == T0 - timedelta(hours=10)
    assert s.get("a").status == "idle"


def test_sweep_normalises_and_clamps_last_write(s: Sessions, clock: FixedClock) -> None:
    opened(s, clock, "a", timedelta(hours=10))
    opened(s, clock, "b", timedelta(hours=10))
    plus_two = timezone(timedelta(hours=2))
    stamps = {
        "/t/a": (T0 - timedelta(hours=7, microseconds=-500_000)).astimezone(plus_two),
        "/t/b": T0 + timedelta(days=1),  # in the future: clamped to now, so alive
    }
    swept = s.sweep_orphans(except_ext_id="me", last_write=stamps.get)
    assert [x.ext_id for x in swept] == ["a"]
    assert s.get("a").ended_at == T0 - timedelta(hours=7)  # UTC, whole seconds


def test_sweep_rejects_naive_last_write(s: Sessions, clock: FixedClock) -> None:
    opened(s, clock, "a", timedelta(hours=10))
    with pytest.raises(ValueError, match="naive"):
        s.sweep_orphans(except_ext_id="me", last_write=lambda _: datetime(2026, 11, 1))
    assert s.get("a").status == "idle"


def test_failing_last_write_changes_nothing(s: Sessions, clock: FixedClock) -> None:
    opened(s, clock, "a", timedelta(hours=10))
    opened(s, clock, "b", timedelta(hours=10))

    def boom(src: str) -> datetime | None:
        if src == "/t/b":
            raise OSError("disk")
        return None

    with pytest.raises(OSError, match="disk"):
        s.sweep_orphans(except_ext_id="me", last_write=boom)
    assert {s.get("a").status, s.get("b").status} == {"idle"}


# --- queue ---


def test_queue_status(s: Sessions, conn: sqlite3.Connection, clock: FixedClock) -> None:
    assert s.queue() == QueueStatus(0, 0, None)
    late = Sessions(conn, FixedClock(datetime(2026, 10, 31, 23, 30, tzinfo=UTC)), None)
    late.start("a", cwd=CWD, transcript_src=SRC, source=STARTUP)
    late.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    start(s, "b")
    s.end("b", reason="other", cwd=CWD, transcript_src=SRC)
    start(s, "c")
    set_status(conn, "c", "failed")
    start(s, "d")
    assert s.queue() == QueueStatus(pending=2, failed=1, oldest_pending=date(2026, 11, 1))


def test_queue_counts_sessions_held_by_an_expired_claim(
    s: Sessions, conn: sqlite3.Connection
) -> None:
    """`expire()` frees them on the next `consolidate next` (pending, or failed at the third
    attempt), so the card counts them as waiting: an upper bound."""
    claimed, OLD = "2026-11-01T09:00:00Z", "2026-10-28T12:00:00Z"  # b: running, no claim
    start(s, "a")
    set_status(
        conn, "a", "running", started_at=OLD, ended_at="2026-10-30T12:00:00Z", claimed_at=claimed
    )
    start(s, "b")
    set_status(conn, "b", "running", started_at=OLD, ended_at="2026-10-29T12:00:00Z", attempts=2)
    start(s, "c")
    set_status(conn, "c", "pending", started_at=OLD, ended_at="2026-10-31T12:00:00Z")
    rows = conn.execute("SELECT count(*) FROM sessions").fetchone()[0]

    def at(delta: timedelta) -> QueueStatus:
        return Sessions(conn, FixedClock(T0 + delta), None).queue()

    assert at(LEASE + timedelta(seconds=1)) == QueueStatus(2, 0, date(2026, 10, 30))
    assert at(LEASE) == QueueStatus(1, 0, date(2026, 10, 31))  # same `<` as expire()
    assert at(timedelta(minutes=1)) == QueueStatus(1, 0, date(2026, 10, 31))
    conn.execute("UPDATE sessions SET attempts = 2 WHERE ext_id = 'a'")
    assert at(LEASE + timedelta(seconds=1)).pending == 2
    assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == rows
    assert conn.execute("SELECT status FROM sessions WHERE ext_id = 'a'").fetchone()[0] == "running"


# --- round trip and transactions ---


def test_full_path(s: Sessions, conn: sqlite3.Connection, clock: FixedClock) -> None:
    start(s)
    for kind in ("prompt", "stop"):
        clock.advance(timedelta(minutes=5))
        getattr(s, kind)("a", cwd=CWD, transcript_src=SRC)
    clock.advance(timedelta(minutes=5))
    s.end("a", reason="clear", cwd=CWD, transcript_src=SRC)
    set_status(conn, "a", "done", read_upto=12)
    clock.advance(timedelta(hours=1))
    start(s, source=RESUME)
    clock.advance(timedelta(minutes=5))
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    kinds = [e[0] for e in events(conn, "a")]
    assert kinds == ["start", "prompt", "stop", "end", "start", "end"]
    ats = [e[1] for e in events(conn, "a")]
    assert ats == sorted(ats)
    assert (s.get("a").status, s.get("a").read_upto) == ("pending", 12)


def test_failure_mid_call_leaves_nothing(s: Sessions, conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TEMP TRIGGER no_events BEFORE INSERT ON time_events "
        "BEGIN SELECT RAISE(ABORT, 'injected'); END"
    )
    with pytest.raises(sqlite3.IntegrityError):
        start(s)
    assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 0
    assert conn.in_transaction is False


def test_transaction_refuses_nesting(conn: sqlite3.Connection) -> None:
    with transaction(conn):
        conn.execute("CREATE TABLE t (x INTEGER) STRICT")
        with pytest.raises(TransactionActive), transaction(conn):
            pass
        conn.execute("INSERT INTO t VALUES (1)")  # the outer transaction is still usable
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1


def test_sweep_skips_a_session_that_woke_up_meanwhile(s: Sessions, clock: FixedClock) -> None:
    opened(s, clock, "a", timedelta(hours=10))

    def prompt_arrives(src: str) -> datetime | None:
        s.prompt("a", cwd=CWD, transcript_src=src)  # a hook runs while the sweep stats files
        return None

    assert s.sweep_orphans(except_ext_id="me", last_write=prompt_arrives) == []
    assert s.get("a").status == "idle"


@pytest.mark.parametrize(
    "meanwhile",
    [
        "UPDATE sessions SET forgotten_at = '2026-11-01T08:00:00Z' WHERE ext_id = 'a'",
        "UPDATE sessions SET status = 'running', claimed_at = '2026-11-01T08:00:00Z', "
        "checkpoint_at = '2026-11-01T08:00:00Z' WHERE ext_id = 'a'",
        "UPDATE sessions SET ended_at = '2026-11-01T08:00:00Z', end_reason = 'exit', "
        "status = 'pending' WHERE ext_id = 'a'",
    ],
    ids=["forgotten", "claimed", "ended"],
)
def test_sweep_rechecks_every_candidate_rule_under_the_lock(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, meanwhile: str
) -> None:
    """Wave 2, 0.5: files are stat-ed before the lock, so the session may change meanwhile; the
    recheck applies the same rule as the first read (a forgotten one was closed as lost)."""
    opened(s, clock, "a", timedelta(hours=10))
    before = dict(conn.execute("SELECT * FROM sessions WHERE ext_id = 'a'").fetchone())

    def changes_meanwhile(src: str) -> datetime | None:
        conn.execute(meanwhile)
        return None

    assert s.sweep_orphans(except_ext_id="me", last_write=changes_meanwhile) == []
    after = dict(conn.execute("SELECT * FROM sessions WHERE ext_id = 'a'").fetchone())
    changed = {k for k in after if after[k] != before[k]}
    assert changed <= {
        "forgotten_at",
        "status",
        "claimed_at",
        "checkpoint_at",
        "ended_at",
        "end_reason",
    }
    assert after["end_reason"] != "lost"


def test_sweep_still_closes_an_untouched_idle_session(s: Sessions, clock: FixedClock) -> None:
    opened(s, clock, "a", timedelta(hours=10))
    swept = s.sweep_orphans(except_ext_id="me", last_write=lambda _: None)
    assert [x.ext_id for x in swept] == ["a"]


# --- open_id: the MCP server's link to the running session ---


def test_open_id_of_an_open_session(s: Sessions) -> None:
    start(s, "a")
    start(s, "b")
    assert s.open_id("b") == s.get("b").id
    assert s.open_id("a") == s.get("a").id != s.open_id("b")


def test_open_id_strips_whitespace(s: Sessions) -> None:
    start(s, "a")
    assert s.open_id("  a\n") == s.get("a").id


@pytest.mark.parametrize("status", ["pending", "done", "failed", "skipped"])
def test_open_id_of_a_closed_session_is_none(
    s: Sessions, conn: sqlite3.Connection, status: str
) -> None:
    start(s, "a")
    set_status(conn, "a", status, ended_at="2026-11-01T09:00:00Z", end_reason="exit")
    assert s.open_id("a") is None


@pytest.mark.parametrize("ext_id", [None, "", "   ", "unknown"])
def test_open_id_without_a_known_session_is_none_and_creates_nothing(
    s: Sessions, conn: sqlite3.Connection, ext_id: str | None
) -> None:
    start(s, "a")
    assert s.open_id(ext_id) is None
    assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1


@pytest.mark.parametrize(
    ("last", "due"),
    [
        (None, False),
        (format_instant(T0 - timedelta(hours=23)), False),
        (format_instant(T0 - timedelta(hours=24)), False),
        (format_instant(T0 - timedelta(hours=24, seconds=1)), True),
        ("garbage", True),
        ("", True),
        (format_instant(T0 + timedelta(seconds=1)), True),
        (format_instant(T0 - timedelta(hours=25)) + "\n", True),
    ],
    ids=["no-stamp", "23h", "24h", "24h-1s", "garbage", "empty", "future", "newline"],
)
def test_sweep_due(last: str | None, due: bool) -> None:
    assert sweep_due(last, T0) is due


# --- a hand-back mid-turn is no prompt (wave 2, A3.14) ---

HAND_BACK = '<agent-message from="a1">\n[Subagent hand-back] The report follows:\n  done'
NOTIFICATION = "<task-notification>\n<task-id>a1</task-id>\n<status>completed</status>"
FRAMED = 'Another Claude session sent a message:\n<agent-message from="a1">\nhi'
# a message from another local session (seen live 2026-12-02, s136: it split the turn)
CROSS = (
    r'<cross-session-message from="uds:\\.\pipe\LOCAL\cc-msg-1" from-name="Assistant" '
    r'from-mode="prompting">' + "\nFrom the coordinator: hi"
)


def at(clock: FixedClock, minutes: float) -> None:
    clock.advance(T0 + timedelta(minutes=minutes) - clock.now())


def prompt(s: Sessions, clock: FixedClock, minutes: float, text: str | None) -> None:
    at(clock, minutes)
    s.prompt("a", cwd=CWD, transcript_src=SRC, hand_back=text is not None and is_hand_back(text))


def kinds(conn: sqlite3.Connection) -> list[str]:
    return [e[0] for e in events(conn, "a")]


@pytest.mark.parametrize(
    "text",
    [HAND_BACK, NOTIFICATION, FRAMED, "\n  " + HAND_BACK, CROSS, "\n\t" + CROSS],
    ids=[
        "agent-message",
        "task-notification",
        "framed",
        "leading-blank",
        "cross-session",
        "cross-session-blank",
    ],
)
def test_a_hand_back_while_the_turn_runs_writes_no_prompt(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, text: str
) -> None:
    start(s)
    prompt(s, clock, 0, "add a CSV export")
    prompt(s, clock, 2, text)
    assert kinds(conn) == ["start", "prompt"]
    assert events(conn, "a")[1][1] == format_instant(T0)


def test_a_mixed_run_of_deliveries_mid_turn_is_one_turn(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    start(s)
    prompt(s, clock, 0, "make the exception and start")
    prompt(s, clock, 2, CROSS)
    prompt(s, clock, 5, HAND_BACK)
    at(clock, 10)
    s.stop("a", cwd=CWD, transcript_src=SRC)
    assert kinds(conn) == ["start", "prompt", "stop"]


def test_hand_backs_mid_turn_leave_one_turn_from_prompt_to_stop(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    start(s)
    prompt(s, clock, 0, "review everything")
    prompt(s, clock, 2, HAND_BACK)
    prompt(s, clock, 30, NOTIFICATION)
    at(clock, 65)
    s.stop("a", cwd=CWD, transcript_src=SRC)
    assert kinds(conn) == ["start", "prompt", "stop"]


@pytest.mark.parametrize(
    "text",
    [
        "fix the test",  # typed after an Esc: no Stop came between
        None,  # a payload without a prompt
        "see <task-notification> here",  # a marker inside, not at the start
        "<agent-messages from=x>",
        '<agent-message>from="a1"',
        "<task-notification",
        "Another Claude session sent",
        "<cross-session-messages from=x>",
        '<cross-session-message>from="a"',
        'see <cross-session-message from="a"> here',
        "<cross-session-message",
    ],
    ids=[
        "typed",
        "none",
        "inside",
        "plural",
        "no-from",
        "unclosed",
        "half-frame",
        "cross-plural",
        "cross-no-from",
        "cross-inside",
        "cross-unclosed",
    ],
)
def test_other_prompts_while_the_turn_runs_are_written(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, text: str | None
) -> None:
    start(s)
    prompt(s, clock, 0, "add a CSV export")
    prompt(s, clock, 2, text)
    assert kinds(conn) == ["start", "prompt", "prompt"]


@pytest.mark.parametrize("text", [FRAMED, CROSS], ids=["framed", "cross-session"])
def test_a_hand_back_after_the_stop_opens_a_turn(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, text: str
) -> None:
    start(s)
    prompt(s, clock, 0, "add a CSV export")
    at(clock, 1)
    s.stop("a", cwd=CWD, transcript_src=SRC)
    prompt(s, clock, 5, text)
    assert kinds(conn) == ["start", "prompt", "stop", "prompt"]


def test_a_hand_back_right_after_a_start_is_a_prompt(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    start(s, source=RESUME)
    prompt(s, clock, 1, HAND_BACK)
    assert kinds(conn) == ["start", "prompt"]


def test_a_hand_back_that_creates_the_session_is_a_prompt(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    prompt(s, clock, 0, HAND_BACK)
    assert kinds(conn) == ["prompt"]


def test_a_hand_back_on_a_lost_swept_turn_reopens_and_writes_no_prompt(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    start(s)
    prompt(s, clock, 0, "review everything")
    at(clock, 7 * 60)  # a long turn with no hook: another session's sweep calls it lost
    assert [x.ext_id for x in s.sweep_orphans(except_ext_id="b", last_write=lambda _: None)] == [
        "a"
    ]
    prompt(s, clock, 7 * 60 + 1, HAND_BACK)
    assert kinds(conn) == ["start", "prompt"]  # the sweep's end went with the reopen
    assert (s.get("a").ended_at, s.get("a").end_reason) == (None, None)


def test_a_hand_back_after_a_real_end_reopens_with_a_prompt(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    start(s)
    prompt(s, clock, 0, "add a CSV export")
    at(clock, 1)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    prompt(s, clock, 2, HAND_BACK)
    assert kinds(conn) == ["start", "prompt", "end", "prompt"]
    assert s.get("a").ended_at is None


def test_a_hand_back_mid_turn_still_updates_the_transcript_path(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    start(s)
    prompt(s, clock, 0, "add a CSV export")
    at(clock, 2)
    s.prompt("a", cwd=CWD, transcript_src=SRC + ".moved", hand_back=is_hand_back(HAND_BACK))
    assert s.get("a").transcript_src == SRC + ".moved"
    assert kinds(conn) == ["start", "prompt"]


def test_a_hand_back_on_a_forgotten_session_writes_nothing(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    start(s)
    at(clock, 1)
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    conn.execute("UPDATE sessions SET forgotten_at = '2026-11-01T08:00:00Z' WHERE ext_id = 'a'")
    before = kinds(conn)
    prompt(s, clock, 2, HAND_BACK)
    assert kinds(conn) == before
    assert s.get("a").ended_at is not None  # not reopened


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (HAND_BACK, True),
        (CROSS, True),
        ("\n\t" + CROSS, True),
        ("<task-notification>done", True),  # no newline after the tag
        ("[Cross-session idle notice] b is idle", True),
        ("[Cross-session] notes, please", False),
        ("\t\n" + FRAMED, True),
        ("", False),
        ("   \n", False),
        ("﻿" + HAND_BACK, False),  # not whitespace: no match
        ("x" + NOTIFICATION, False),
    ],
)
def test_is_hand_back(text: str, expected: bool) -> None:
    assert is_hand_back(text) is expected


# --- a hand-back while idle after an Esc (wave 2, A3.R1; seen live in s69) ---


def interrupted_at(path: Path, minutes: float) -> None:
    stamp = (T0 + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    lines = [
        {
            "type": "user",
            "message": {"content": "add a CSV export"},
            "timestamp": format_instant(T0),
        },
        {
            "type": "user",
            "message": {"content": [{"type": "text", "text": "[Request interrupted by user]"}]},
            "timestamp": stamp,
        },
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")


def prompt_from(s: Sessions, clock: FixedClock, minutes: float, text: str, src: Path) -> None:
    at(clock, minutes)
    s.prompt(
        "a", cwd=CWD, transcript_src=str(src), hand_back=text is not None and is_hand_back(text)
    )


@pytest.mark.parametrize("text", [NOTIFICATION, CROSS], ids=["notification", "cross-session"])
def test_a_hand_back_after_an_interrupted_turn_opens_a_turn(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, tmp_path: Path, text: str
) -> None:
    src = tmp_path / "t.jsonl"
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    interrupted_at(src, 0.3)  # Esc: no Stop
    prompt_from(s, clock, 3, text, src)  # idle, minutes later
    assert kinds(conn) == ["start", "prompt", "prompt"]


def test_an_interrupt_before_the_turns_prompt_changes_nothing(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, tmp_path: Path
) -> None:
    src = tmp_path / "t.jsonl"
    start(s)
    interrupted_at(src, 0)  # an earlier turn's Esc, at the prompt's second
    prompt_from(s, clock, 1, "add a CSV export", src)
    prompt_from(s, clock, 3, HAND_BACK, src)  # mid-turn: still no prompt
    assert kinds(conn) == ["start", "prompt"]


def test_a_missing_transcript_keeps_the_mid_turn_rule(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, tmp_path: Path
) -> None:
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", tmp_path / "gone.jsonl")
    prompt_from(s, clock, 3, HAND_BACK, tmp_path / "gone.jsonl")
    assert kinds(conn) == ["start", "prompt"]


def test_an_interrupt_in_the_prompts_own_second_doesnt_count(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, tmp_path: Path
) -> None:
    src = tmp_path / "t.jsonl"
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    interrupted_at(src, 0.005)  # 0.3 s after the stored second: maybe an earlier turn's
    prompt_from(s, clock, 3, HAND_BACK, src)
    assert kinds(conn) == ["start", "prompt"]


@pytest.mark.parametrize(
    "content",
    [
        "[Request interrupted by user]",
        [{"type": "text", "text": "[Request interrupted by user for tool use]"}],
    ],
    ids=["plain-string", "for-tool-use"],
)
def test_both_interrupt_shapes_count(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, tmp_path: Path, content: object
) -> None:
    src = tmp_path / "t.jsonl"
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    line = {
        "type": "user",
        "message": {"content": content},
        "timestamp": "2026-11-01T09:00:20.000Z",
    }
    src.write_text(json.dumps(line) + "\n", encoding="utf-8")
    prompt_from(s, clock, 3, NOTIFICATION, src)
    assert kinds(conn) == ["start", "prompt", "prompt"]


def test_an_interrupt_in_claudes_text_doesnt_count(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, tmp_path: Path
) -> None:
    src = tmp_path / "t.jsonl"
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    reply = {
        "type": "assistant",
        "message": {"content": [{"type": "text", "text": "[Request interrupted by user] means…"}]},
        "timestamp": "2026-11-01T09:00:20.000Z",
    }
    src.write_text(json.dumps(reply) + "\n", encoding="utf-8")
    prompt_from(s, clock, 3, HAND_BACK, src)
    assert kinds(conn) == ["start", "prompt"]


# --- any prompt while the turn runs is mid-turn, read from the transcript (owner, 2026-12-02) ---
# Claude Code fires the prompt hook when a message typed during the work is queued and writes
# its line only when delivered, so the transcript shows the turn still running (s95, s136).


def line(minutes: float, kind: str, **message: object) -> dict[str, object]:
    stamp = (T0 + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return {"type": kind, "timestamp": stamp, "message": message}


TOOL_USE = line(1, "assistant", stop_reason="tool_use", content=[{"type": "tool_use"}])
TOOL_RESULT = line(1.5, "user", content=[{"type": "tool_result", "tool_use_id": "t1"}])


def transcript(path: Path, *after_prompt: dict[str, object]) -> Path:
    lines = [line(0, "user", content="add a CSV export"), *after_prompt]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return path


def reply_end(minutes: float, reason: str, model: str = "m") -> dict[str, object]:
    return line(minutes, "assistant", stop_reason=reason, model=model, content=[{"type": "text"}])


RUNNING = {"tool-use-last": (TOOL_USE,), "tool-result-last": (TOOL_USE, TOOL_RESULT)}


@pytest.mark.parametrize("last", RUNNING.values(), ids=RUNNING.keys())
@pytest.mark.parametrize("text", ["also handle the empty case", None], ids=["typed", "none"])
def test_a_prompt_while_the_transcript_shows_the_turn_running_writes_no_prompt(
    s: Sessions,
    conn: sqlite3.Connection,
    clock: FixedClock,
    tmp_path: Path,
    last: tuple[dict[str, object], ...],
    text: str | None,
) -> None:
    src = transcript(tmp_path / "t.jsonl", *last)
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    at(clock, 2)
    s.prompt(
        "a", cwd=CWD, transcript_src=str(src), hand_back=text is not None and is_hand_back(text)
    )
    assert kinds(conn) == ["start", "prompt"]


@pytest.mark.parametrize(
    "end",
    [
        reply_end(1, "end_turn"),
        reply_end(1, "stop_sequence"),
        reply_end(1, "refusal"),
        reply_end(1, "stop_sequence", model="<synthetic>"),  # after an API error: no Stop
    ],
    ids=["end_turn", "stop_sequence", "refusal", "synthetic"],
)
@pytest.mark.parametrize("text", ["fix the test", HAND_BACK, CROSS], ids=["typed", "hand", "cross"])
def test_a_prompt_after_a_reply_ended_without_a_stop_opens_a_turn(
    s: Sessions,
    conn: sqlite3.Connection,
    clock: FixedClock,
    tmp_path: Path,
    end: dict[str, object],
    text: str,
) -> None:
    src = transcript(tmp_path / "t.jsonl", TOOL_USE, end)  # the Stop never came
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    prompt_from(s, clock, 5, text, src)
    assert kinds(conn) == ["start", "prompt", "prompt"]


def test_a_typed_prompt_after_an_esc_opens_a_turn(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, tmp_path: Path
) -> None:
    src = tmp_path / "t.jsonl"
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    interrupted_at(src, 0.3)
    prompt_from(s, clock, 3, "fix the test instead", src)
    assert kinds(conn) == ["start", "prompt", "prompt"]


@pytest.mark.parametrize(
    ("text", "written"), [("fix the test", True), (HAND_BACK, False)], ids=["typed", "hand"]
)
def test_without_a_readable_transcript_only_a_hand_back_is_mid_turn(
    s: Sessions,
    conn: sqlite3.Connection,
    clock: FixedClock,
    tmp_path: Path,
    text: str,
    written: bool,
) -> None:
    missing = tmp_path / "none.jsonl"
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", missing)
    prompt_from(s, clock, 2, text, missing)
    assert kinds(conn) == ["start", "prompt", *(["prompt"] if written else [])]


def test_after_a_stop_the_transcript_is_not_read(
    s: Sessions,
    conn: sqlite3.Connection,
    clock: FixedClock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = transcript(tmp_path / "t.jsonl", TOOL_USE)  # would say "running"
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    at(clock, 1)
    s.stop("a", cwd=CWD, transcript_src=str(src))

    def no_read(path: Path, since: datetime) -> bool | None:
        raise AssertionError("read the transcript after a Stop")

    monkeypatch.setattr("memjoin.core.sessions.turn_over_after", no_read)
    prompt_from(s, clock, 5, "next step", src)
    assert kinds(conn) == ["start", "prompt", "stop", "prompt"]


def test_a_typed_prompt_mid_turn_leaves_one_stretch_of_claudes_work(
    s: Sessions, conn: sqlite3.Connection, clock: FixedClock, tmp_path: Path
) -> None:
    src = transcript(tmp_path / "t.jsonl", TOOL_USE)
    start(s)
    prompt_from(s, clock, 0, "add a CSV export", src)
    prompt_from(s, clock, 40, "also the empty case", src)  # typed while Claude works
    at(clock, 50)
    s.stop("a", cwd=CWD, transcript_src=str(src))
    timeline = [Event(k, datetime.fromisoformat(a), w) for k, a, w in events(conn, "a")]
    assert active_intervals(timeline) == [(T0, T0 + timedelta(minutes=50))]
