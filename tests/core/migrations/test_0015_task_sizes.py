"""Migration 0015: a finished task's size (phase 4 cycle 12d)."""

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
COLUMNS = ("files", "lines", "tool_calls", "turns")


@pytest.fixture
def v14(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:14], backup_dir=None, clock=CLOCK)
    return conn


def to_v15(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:15], backup_dir=None, clock=CLOCK)


def seed(conn: sqlite3.Connection) -> int:
    cur = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, status, started_at, ended_at, "
        "active_s, recorded_at) VALUES (?, 'x', 'feature', 'build', 45.0, 'done', ?, ?, 1800, ?)",
        (new_uuid(), AT, AT, AT),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def insert(conn: sqlite3.Connection, task_id: int, **values: int | None) -> None:
    row: dict[str, int | None] = dict.fromkeys(COLUMNS, 1)
    row.update(values)
    conn.execute(
        f"INSERT INTO task_sizes (task_id, {', '.join(row)}) VALUES (?, ?, ?, ?, ?)",
        [task_id, *row.values()],
    )


def test_old_tasks_get_no_row(v14: sqlite3.Connection) -> None:
    seed(v14)
    before = [tuple(r) for r in v14.execute("SELECT * FROM tasks")]
    to_v15(v14)
    assert schema_version(v14) == 15
    assert v14.execute("SELECT count(*) FROM task_sizes").fetchone()[0] == 0
    assert [tuple(r) for r in v14.execute("SELECT * FROM tasks")] == before
    assert v14.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("column", COLUMNS)
@pytest.mark.parametrize("value", [-1, None])
def test_a_size_is_a_whole_number_of_zero_or_more(
    v14: sqlite3.Connection, column: str, value: int | None
) -> None:
    to_v15(v14)
    with pytest.raises(sqlite3.IntegrityError):
        insert(v14, seed(v14), **{column: value})


def test_zero_is_a_size(v14: sqlite3.Connection) -> None:
    to_v15(v14)
    insert(v14, seed(v14), files=0, lines=0, tool_calls=0, turns=0)
    assert v14.execute("SELECT count(*) FROM task_sizes").fetchone()[0] == 1


def test_one_row_per_task(v14: sqlite3.Connection) -> None:
    to_v15(v14)
    task_id = seed(v14)
    insert(v14, task_id)
    with pytest.raises(sqlite3.IntegrityError):
        insert(v14, task_id)


def test_a_row_needs_its_task(v14: sqlite3.Connection) -> None:
    to_v15(v14)
    assert v14.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        insert(v14, 999)


def test_deleting_the_task_takes_its_row(v14: sqlite3.Connection) -> None:
    to_v15(v14)
    assert v14.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    gone, kept = seed(v14), seed(v14)
    insert(v14, gone)
    insert(v14, kept)
    v14.execute("DELETE FROM tasks WHERE id = ?", (gone,))
    assert [r[0] for r in v14.execute("SELECT task_id FROM task_sizes")] == [kept]
