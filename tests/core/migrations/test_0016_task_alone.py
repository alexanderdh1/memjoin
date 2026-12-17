"""Migration 0016: a task's alone time (the alone / with-Claude split, owner 2026-11-18)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

CLOCK = FixedClock(datetime(2026, 11, 18, 12, tzinfo=UTC))
AT = "2026-11-18T09:00:00Z"


@pytest.fixture
def v15(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:15], backup_dir=None, clock=CLOCK)
    return conn


def to_v16(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:16], backup_dir=None, clock=CLOCK)


def seed(conn: sqlite3.Connection, active_s: int = 1800) -> int:
    cur = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, status, started_at, ended_at, "
        "active_s, recorded_at, pace) VALUES (?, 'x', 'reading', 'build', 30.0, 'done', ?, ?, ?, "
        "?, 'user')",
        (new_uuid(), AT, AT, active_s, AT),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_old_tasks_get_no_alone_time(v15: sqlite3.Connection) -> None:
    seed(v15)
    before = [tuple(r) for r in v15.execute("SELECT * FROM tasks")]
    to_v16(v15)
    assert schema_version(v15) == 16
    after = [tuple(r) for r in v15.execute("SELECT * FROM tasks")]
    assert after == [(*row, None) for row in before]
    assert v15.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize(("alone", "ok"), [(None, True), (0, True), (1800, True), (-1, False)])
def test_alone_time_is_unknown_or_between_zero_and_the_active_time(
    v15: sqlite3.Connection, alone: int | None, ok: bool
) -> None:
    to_v16(v15)
    task_id = seed(v15)
    update = "UPDATE tasks SET alone_s = ? WHERE id = ?"
    if ok:
        v15.execute(update, (alone, task_id))
    else:
        with pytest.raises(sqlite3.IntegrityError):
            v15.execute(update, (alone, task_id))


def test_alone_time_never_exceeds_the_active_time(v15: sqlite3.Connection) -> None:
    to_v16(v15)
    task_id = seed(v15)
    with pytest.raises(sqlite3.IntegrityError):
        v15.execute("UPDATE tasks SET alone_s = 1801 WHERE id = ?", (task_id,))
    v15.execute("UPDATE tasks SET alone_s = 1800 WHERE id = ?", (task_id,))
    with pytest.raises(sqlite3.IntegrityError):
        v15.execute("UPDATE tasks SET active_s = 1799 WHERE id = ?", (task_id,))
    v15.execute("UPDATE tasks SET active_s = 1200, alone_s = 600 WHERE id = ?", (task_id,))


def test_the_full_chain_reaches_sixteen(tmp_path: Path) -> None:
    conn = connect(tmp_path / "fresh.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=CLOCK)
    assert schema_version(conn) >= 16
    columns = [r[1] for r in conn.execute("PRAGMA table_info(tasks)")]
    assert columns[-1] == "alone_s"
