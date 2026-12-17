"""Going (`ended_at` empty) is separate from the queue state (slice 6b cycle 3, design chunk 2).

Checkpoints (cycle 6) make going sessions in every queue state; here they are built by hand.
"""

import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.sessions import Sessions, StartSource

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CP = format_instant(T0 - timedelta(hours=1))  # a checkpoint before now
CWD = "/home/example/plot-app"
SRC = "/home/example/.claude/projects/plot-app/abc.jsonl"


@pytest.fixture
def s(conn: sqlite3.Connection) -> Sessions:
    return Sessions(conn, FixedClock(T0), None)


def going(
    conn: sqlite3.Connection,
    ext_id: str,
    status: str,
    *,
    started: datetime = T0 - timedelta(hours=2),
    **extra: object,
) -> int:
    """A going session in `status`, as a checkpoint leaves it (queued ones get a checkpoint)."""
    values: dict[str, object] = {"status": status} | extra
    if status in ("pending", "running"):
        values.setdefault("checkpoint_at", CP)
    if status == "running":
        values.setdefault("claimed_at", CP)
    Sessions(conn, FixedClock(started), None).start(
        ext_id, cwd=CWD, transcript_src=f"/t/{ext_id}", source=StartSource.STARTUP
    )
    sets = ", ".join(f"{k} = ?" for k in values)
    conn.execute(f"UPDATE sessions SET {sets} WHERE ext_id = ?", [*values.values(), ext_id])
    row = conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
    return int(row[0])


def reverted(conn: sqlite3.Connection, session_id: int) -> None:
    """A reverted run that read the session: with `skipped`, the session is held."""
    cur = conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status) "
        "VALUES (?, ?, ?, 'cc-skill', 'reverted')",
        (f"run-{session_id}", CP, CP),
    )
    conn.execute(
        "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, 0, 4)",
        (cur.lastrowid, session_id),
    )


def row(conn: sqlite3.Connection, ext_id: str) -> sqlite3.Row:
    found: sqlite3.Row = conn.execute(
        "SELECT * FROM sessions WHERE ext_id = ?", (ext_id,)
    ).fetchone()
    return found


def end_events(conn: sqlite3.Connection, ext_id: str) -> int:
    return int(
        conn.execute(
            "SELECT count(*) FROM time_events JOIN sessions s ON s.id = session_id "
            "WHERE s.ext_id = ? AND kind = 'end'",
            (ext_id,),
        ).fetchone()[0]
    )


# --- S1: SessionEnd on a going session, per queue state ---


@pytest.mark.parametrize(
    ("status", "after"),
    [
        ("idle", "pending"),
        ("done", "pending"),  # read up to a checkpoint: the rest is queued
        ("skipped", "pending"),  # a pre-filter skip, not a revert: queued again
        ("failed", "failed"),  # waits for `memjoin requeue`
        ("pending", "pending"),  # already queued by a checkpoint
        ("running", "running"),  # a run holds it; apply decides from the copy
    ],
)
def test_end_of_a_going_session(
    s: Sessions, conn: sqlite3.Connection, status: str, after: str
) -> None:
    going(conn, "a", status)
    before = row(conn, "a")
    s.end("a", reason="prompt_input_exit", cwd=CWD, transcript_src=SRC)
    r = row(conn, "a")
    assert r["status"] == after
    assert (r["ended_at"], r["end_reason"]) == (format_instant(T0), "prompt_input_exit")
    assert (r["checkpoint_at"], r["claimed_at"]) == (before["checkpoint_at"], before["claimed_at"])
    assert end_events(conn, "a") == 1


def test_end_of_a_held_session_keeps_it_held(s: Sessions, conn: sqlite3.Connection) -> None:
    reverted(conn, going(conn, "a", "skipped"))
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    r = row(conn, "a")
    assert (r["status"], r["ended_at"]) == ("skipped", format_instant(T0))  # ended, not queued
    assert end_events(conn, "a") == 1


@pytest.mark.parametrize("status", ["idle", "pending", "running", "done", "skipped", "failed"])
def test_end_of_an_ended_session_changes_nothing(
    s: Sessions, conn: sqlite3.Connection, status: str
) -> None:
    going(conn, "a", status, ended_at=format_instant(T0 - timedelta(hours=1)))
    before = dict(row(conn, "a"))
    s.end("a", reason="other", cwd=CWD, transcript_src=SRC)
    assert dict(row(conn, "a")) == before
    assert end_events(conn, "a") == 0


# --- S5: the orphan sweep ---


@pytest.mark.parametrize(
    ("status", "after"),
    [
        ("idle", "pending"),
        ("done", "pending"),
        ("skipped", "pending"),
        ("failed", "failed"),
        ("pending", "pending"),
    ],
)
def test_the_sweep_ends_a_quiet_going_session(
    s: Sessions, conn: sqlite3.Connection, status: str, after: str
) -> None:
    going(conn, "a", status, started=T0 - timedelta(hours=8))
    swept = s.sweep_orphans(except_ext_id="me", last_write=lambda src: None)
    assert [x.ext_id for x in swept] == ["a"]
    r = row(conn, "a")
    assert (r["status"], r["end_reason"]) == (after, "lost")
    assert r["ended_at"] == format_instant(T0 - timedelta(hours=8))


def test_the_sweep_leaves_a_held_session_held(s: Sessions, conn: sqlite3.Connection) -> None:
    reverted(conn, going(conn, "a", "skipped", started=T0 - timedelta(hours=8)))
    assert [x.ext_id for x in s.sweep_orphans(except_ext_id="me", last_write=lambda _: None)] == [
        "a"
    ]
    assert (row(conn, "a")["status"], row(conn, "a")["end_reason"]) == ("skipped", "lost")


@pytest.mark.parametrize(
    ("status", "extra"),
    [
        ("running", {}),  # a claim holds it (an expired one is freed by the queue first)
        ("done", {"ended_at": format_instant(T0 - timedelta(hours=7))}),  # ended already
        ("idle", {"forgotten_at": format_instant(T0 - timedelta(hours=7))}),
    ],
)
def test_the_sweep_leaves_these_alone(
    s: Sessions, conn: sqlite3.Connection, status: str, extra: dict[str, object]
) -> None:
    going(conn, "a", status, started=T0 - timedelta(hours=8), **extra)
    before = dict(row(conn, "a"))
    assert s.sweep_orphans(except_ext_id="me", last_write=lambda _: None) == []
    assert dict(row(conn, "a")) == before


# --- S6: the MCP link ---


@pytest.mark.parametrize("status", ["idle", "done", "pending", "running", "skipped", "failed"])
def test_open_id_follows_going(s: Sessions, conn: sqlite3.Connection, status: str) -> None:
    sid = going(conn, "a", status)
    assert s.open_id("a") == sid
    conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (format_instant(T0), sid))
    assert s.open_id("a") is None


def test_open_id_of_a_forgotten_going_session_is_none(
    s: Sessions, conn: sqlite3.Connection
) -> None:
    """forget's tombstone leaves `ended_at` empty: the link must not come back."""
    going(conn, "a", "skipped", forgotten_at=format_instant(T0))
    assert s.open_id("a") is None


# --- S7: copies to retry ---


@pytest.mark.parametrize(
    ("status", "copied", "listed"),
    [
        ("pending", None, True),  # never copied
        ("pending", format_instant(T0 - timedelta(hours=2)), True),  # older than the checkpoint
        ("pending", CP, False),  # as new as the checkpoint
        ("pending", format_instant(T0), False),
        ("idle", None, False),  # not queued: copied at the next checkpoint or end
        ("done", None, False),
        ("running", None, False),
    ],
)
def test_uncopied_compares_a_going_session_with_its_checkpoint(
    s: Sessions, conn: sqlite3.Connection, status: str, copied: str | None, listed: bool
) -> None:
    going(conn, "a", status, copied_at=copied)
    assert s.uncopied(limit=10) == (["a"] if listed else [])


def test_uncopied_still_compares_an_ended_session_with_its_end(
    s: Sessions, conn: sqlite3.Connection
) -> None:
    going(conn, "a", "pending", ended_at=format_instant(T0), copied_at=CP)
    going(conn, "b", "pending", ended_at=CP, copied_at=format_instant(T0))
    going(conn, "c", "pending", forgotten_at=CP)
    assert s.uncopied(limit=10) == ["a"]


# --- S11: a resume reopens only an ended session ---


@pytest.mark.parametrize("status", ["idle", "done", "pending", "running", "skipped", "failed"])
def test_a_resume_of_a_going_session_changes_nothing(
    s: Sessions, conn: sqlite3.Connection, status: str
) -> None:
    going(conn, "a", status)
    before = {k: v for k, v in dict(row(conn, "a")).items() if k != "transcript_src"}
    s.start("a", cwd=CWD, transcript_src=SRC, source=StartSource.RESUME)
    after = dict(row(conn, "a"))
    assert after.pop("transcript_src") == SRC  # the path is still updated
    assert after == before


def test_a_resume_of_an_ended_running_session_keeps_its_claim(
    s: Sessions, conn: sqlite3.Connection
) -> None:
    """Going again, still claimed by its run (cycle 4); its end becomes its checkpoint."""
    ended = format_instant(T0 - timedelta(minutes=30))
    going(conn, "a", "running", ended_at=ended)
    s.start("a", cwd=CWD, transcript_src=SRC, source=StartSource.RESUME)
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["claimed_at"], r["checkpoint_at"]) == (
        "running",
        None,
        CP,
        ended,
    )


def test_a_reopened_pending_session_checkpoints_at_its_end(
    s: Sessions, conn: sqlite3.Connection
) -> None:
    """Ended pending after a checkpoint, then resumed: still queued, and its end (the later
    of the two) becomes its checkpoint, so its place in the queue doesn't move (cycle 4)."""
    ended = format_instant(T0 - timedelta(minutes=30))
    going(conn, "a", "pending", ended_at=ended)
    s.start("a", cwd=CWD, transcript_src=SRC, source=StartSource.RESUME)
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["checkpoint_at"]) == ("pending", None, ended)


def test_the_sweep_keeps_a_queued_sessions_checkpoint_and_copy(
    s: Sessions, conn: sqlite3.Connection
) -> None:
    going(conn, "a", "pending", started=T0 - timedelta(hours=8), copied_at=CP)
    s.sweep_orphans(except_ext_id="me", last_write=lambda _: None)
    r = row(conn, "a")
    assert (r["status"], r["checkpoint_at"], r["copied_at"]) == ("pending", CP, CP)
    assert r["ended_at"] is not None


def test_open_id_with_two_going_sessions(s: Sessions, conn: sqlite3.Connection) -> None:
    a, b = going(conn, "a", "done"), going(conn, "b", "pending")
    assert (s.open_id("a"), s.open_id("b")) == (a, b)
    going(conn, "c", "done", ended_at=CP, forgotten_at=CP)
    assert s.open_id("c") is None


@pytest.mark.parametrize("status", ["skipped", "failed"])
def test_uncopied_omits_other_going_states(
    s: Sessions, conn: sqlite3.Connection, status: str
) -> None:
    going(conn, "a", status)
    assert s.uncopied(limit=10) == []
