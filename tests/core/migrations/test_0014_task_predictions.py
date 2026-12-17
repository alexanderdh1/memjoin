"""Migration 0014: what was predicted for a task when it started (phase 4 cycle 12c)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

CLOCK = FixedClock(datetime(2026, 11, 10, 12, tzinfo=UTC))
AT = "2026-11-05T12:00:00Z"
COLUMNS = ("kind_min", "scaled_min", "curve_min", "like_min", "combined_min")


@pytest.fixture
def v13(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:13], backup_dir=None, clock=CLOCK)
    return conn


def to_v14(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:14], backup_dir=None, clock=CLOCK)


def seed(conn: sqlite3.Connection, status: str = "done") -> int:
    cur = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, status, started_at, ended_at, "
        "active_s, recorded_at) VALUES (?, 'x', 'feature', 'build', 45.0, ?, ?, ?, 1800, ?)",
        (new_uuid(), status, AT, None if status == "active" else AT, AT),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def insert(conn: sqlite3.Connection, task_id: int, **values: float | None) -> None:
    row: dict[str, float | None] = {"combined_min": 10.0}
    row.update(values)
    names = ", ".join(row)
    conn.execute(
        f"INSERT INTO task_predictions (task_id, {names}) VALUES (?, {', '.join('?' * len(row))})",
        [task_id, *row.values()],
    )


def test_old_tasks_get_no_row(v13: sqlite3.Connection) -> None:
    done, active = seed(v13), seed(v13, "active")
    before = [tuple(r) for r in v13.execute("SELECT * FROM tasks ORDER BY id")]
    to_v14(v13)
    assert schema_version(v13) == 14
    assert v13.execute("SELECT count(*) FROM task_predictions").fetchone()[0] == 0
    assert [tuple(r) for r in v13.execute("SELECT * FROM tasks ORDER BY id")] == before
    assert v13.execute("PRAGMA foreign_key_check").fetchall() == []
    assert done != active


def test_an_empty_database_migrates(v13: sqlite3.Connection) -> None:
    to_v14(v13)
    assert schema_version(v13) == 14


@pytest.mark.parametrize("column", COLUMNS)
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_a_value_must_be_positive(v13: sqlite3.Connection, column: str, value: float) -> None:
    to_v14(v13)
    with pytest.raises(sqlite3.IntegrityError):
        insert(v13, seed(v13), **{column: value})


def test_a_row_needs_a_combined_value(v13: sqlite3.Connection) -> None:
    to_v14(v13)
    with pytest.raises(sqlite3.IntegrityError):
        insert(v13, seed(v13), combined_min=None)


def test_the_predictors_may_be_absent(v13: sqlite3.Connection) -> None:
    to_v14(v13)
    insert(v13, seed(v13), kind_min=None, scaled_min=None, curve_min=None, like_min=None)
    assert v13.execute("SELECT count(*) FROM task_predictions").fetchone()[0] == 1


def test_one_row_per_task(v13: sqlite3.Connection) -> None:
    to_v14(v13)
    task_id = seed(v13)
    insert(v13, task_id)
    with pytest.raises(sqlite3.IntegrityError):
        insert(v13, task_id)


def test_a_row_needs_its_task(v13: sqlite3.Connection) -> None:
    to_v14(v13)
    assert v13.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        insert(v13, 999)


def test_deleting_the_task_takes_its_row(v13: sqlite3.Connection) -> None:
    to_v14(v13)
    assert v13.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    gone, kept = seed(v13), seed(v13)
    insert(v13, gone)
    insert(v13, kept)
    v13.execute("DELETE FROM tasks WHERE id = ?", (gone,))
    rows = v13.execute("SELECT task_id FROM task_predictions").fetchall()
    assert [r[0] for r in rows] == [kept]
    assert v13.execute("PRAGMA foreign_key_check").fetchall() == []
