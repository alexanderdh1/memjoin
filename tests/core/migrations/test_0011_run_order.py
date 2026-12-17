"""Migration 0011: a run's parts keep their claim order in `run_sessions.position` (slice 6b
cycle 4), so a session that ends or resumes during the run can't reorder its pages."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

CLOCK = FixedClock(datetime(2026, 11, 7, 12, tzinfo=UTC))
T0 = "2026-11-01T09:00:00Z"
T1 = "2026-11-01T10:00:00Z"


@pytest.fixture
def v10(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:10], backup_dir=None, clock=CLOCK)
    return conn


def to_v11(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:11], backup_dir=None, clock=CLOCK)


def seed(conn: sqlite3.Connection) -> tuple[int, int]:
    """A done run holding one part of an ended session (a populated v10 database)."""
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, ended_at, status, read_upto) "
        "VALUES (?, 'a', 'claude-code', '/home/example/plot-app', ?, ?, 'done', 4)",
        (new_uuid(), T0, T1),
    )
    session_id = cur.lastrowid
    cur = conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status) "
        "VALUES (?, ?, ?, 'cc-skill', 'done')",
        (new_uuid(), T1, T1),
    )
    run_id = cur.lastrowid
    conn.execute(
        "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, 0, 4)",
        (run_id, session_id),
    )
    assert session_id is not None
    assert run_id is not None
    return run_id, session_id


def test_an_old_part_comes_through_without_a_position(v10: sqlite3.Connection) -> None:
    run_id, session_id = seed(v10)
    to_v11(v10)
    assert schema_version(v10) == 11
    row = v10.execute("SELECT * FROM run_sessions").fetchone()
    assert (row["run_id"], row["session_id"], row["from_line"], row["to_line"]) == (
        run_id,
        session_id,
        0,
        4,
    )
    assert row["position"] is None


def test_a_negative_position_is_refused(v10: sqlite3.Connection) -> None:
    run_id, session_id = seed(v10)
    to_v11(v10)
    with pytest.raises(sqlite3.IntegrityError):
        v10.execute(
            "INSERT INTO run_sessions (run_id, session_id, from_line, to_line, position) "
            "VALUES (?, ?, 4, 6, -1)",
            (run_id, session_id),
        )


def test_a_position_is_unique_within_a_run(v10: sqlite3.Connection) -> None:
    run_id, session_id = seed(v10)
    to_v11(v10)
    v10.execute("UPDATE run_sessions SET position = 0")
    with pytest.raises(sqlite3.IntegrityError):
        v10.execute(
            "INSERT INTO run_sessions (run_id, session_id, from_line, to_line, position) "
            "VALUES (?, ?, 4, 6, 0)",
            (run_id, session_id),
        )
    # NULLs (old runs) never collide, and another run may use the same position
    insert = (
        "INSERT INTO run_sessions (run_id, session_id, from_line, to_line, position) "
        "VALUES (?, ?, ?, ?, ?)"
    )
    v10.execute(insert, (run_id, session_id, 6, 8, None))
    v10.execute(insert, (run_id, session_id, 8, 9, None))
    other = v10.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status) "
        "VALUES (?, ?, ?, 'cc-skill', 'done')",
        (new_uuid(), T1, T1),
    ).lastrowid
    v10.execute(insert, (other, session_id, 9, 10, 0))


def test_a_position_must_be_an_integer(v10: sqlite3.Connection) -> None:
    run_id, session_id = seed(v10)
    to_v11(v10)
    with pytest.raises(sqlite3.Error):
        v10.execute(
            "INSERT INTO run_sessions (run_id, session_id, from_line, to_line, position) "
            "VALUES (?, ?, 4, 6, 'first')",
            (run_id, session_id),
        )
