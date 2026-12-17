"""Migration 0013: a task can name the past task it resembles (phase 4 cycle 12b)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

CLOCK = FixedClock(datetime(2026, 11, 10, 12, tzinfo=UTC))
AT = "2026-11-05T12:00:00Z"
STATES = [
    ("active", "current"),
    ("done", "current"),
    ("dropped", "current"),
    ("done", "retracted"),
]


@pytest.fixture
def v12(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:12], backup_dir=None, clock=CLOCK)
    return conn


def to_v13(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:13], backup_dir=None, clock=CLOCK)


def seed(
    conn: sqlite3.Connection,
    status: str = "done",
    record_status: str = "current",
    pace: str = "claude",
) -> int:
    cur = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, declared_s, status, "
        "started_at, ended_at, active_s, todo_uuid, record_status, recorded_at, pace) "
        "VALUES (?, 'x', 'feature', 'build', 45.0, 60, ?, ?, ?, 1800, ?, ?, ?, ?)",
        (
            new_uuid(),
            status,
            AT,
            None if status == "active" else AT,
            new_uuid(),
            record_status,
            AT,
            pace,
        ),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def row(conn: sqlite3.Connection, task_id: int) -> dict[str, Any]:
    found = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return {name: found[name] for name in found.keys()}  # noqa: SIM118


def test_every_row_keeps_its_columns_and_names_nothing(v12: sqlite3.Connection) -> None:
    ids = [
        seed(v12, status, record, pace) for status, record in STATES for pace in ("claude", "user")
    ]
    before = {task_id: row(v12, task_id) for task_id in ids}
    to_v13(v12)
    assert schema_version(v12) == 13
    for task_id in ids:
        after = row(v12, task_id)
        assert after.pop("like_task_id") is None
        assert after == before[task_id]
    assert v12.execute("PRAGMA foreign_key_check").fetchall() == []


def test_the_column_comes_last(v12: sqlite3.Connection) -> None:
    to_v13(v12)
    assert [r[1] for r in v12.execute("PRAGMA table_info(tasks)")][-1] == "like_task_id"


def test_an_empty_database_migrates(v12: sqlite3.Connection) -> None:
    to_v13(v12)
    assert schema_version(v12) == 13
    assert v12.execute("PRAGMA foreign_key_check").fetchall() == []


def test_a_like_must_name_a_task(v12: sqlite3.Connection) -> None:
    to_v13(v12)
    assert v12.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    task_id = seed(v12)
    with pytest.raises(sqlite3.IntegrityError):
        v12.execute("UPDATE tasks SET like_task_id = 999 WHERE id = ?", (task_id,))


def test_deleting_the_named_task_clears_the_like_and_nothing_else(
    v12: sqlite3.Connection,
) -> None:
    to_v13(v12)
    assert v12.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    named, other = seed(v12), seed(v12)
    v12.execute("UPDATE tasks SET like_task_id = ? WHERE id = ?", (named, other))
    before = row(v12, other)
    v12.execute("DELETE FROM tasks WHERE id = ?", (named,))
    after = row(v12, other)
    assert after.pop("like_task_id") is None
    before.pop("like_task_id")
    assert after == before
    assert v12.execute("PRAGMA foreign_key_check").fetchall() == []
