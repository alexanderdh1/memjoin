"""Migration 0012: a task records whose pace set its time (phase 4 cycle 11;
`docs/decisions.md`, "Calibration by pace")."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version
from memjoin.core.task_kinds import TASK_KINDS

CLOCK = FixedClock(datetime(2026, 11, 10, 12, tzinfo=UTC))
AT = "2026-11-05T12:00:00Z"
USERS = {"reading", "exercise"}
STATES = [
    ("active", "current"),
    ("done", "current"),
    ("dropped", "current"),
    ("done", "retracted"),
    ("dropped", "retracted"),
]


@pytest.fixture
def v11(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:11], backup_dir=None, clock=CLOCK)
    return conn


def to_v12(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:12], backup_dir=None, clock=CLOCK)


def seed(
    conn: sqlite3.Connection, kind: str, status: str = "done", record_status: str = "current"
) -> int:
    cur = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, declared_s, status, "
        "started_at, ended_at, active_s, todo_uuid, record_status, recorded_at) "
        "VALUES (?, ?, ?, 'build', 45.0, 60, ?, ?, ?, 1800, ?, ?, ?)",
        (
            new_uuid(),
            f"Plot {kind} {status} {record_status}",
            kind,
            status,
            AT,
            None if status == "active" else AT,
            new_uuid(),
            record_status,
            AT,
        ),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_every_kind_in_every_state_gets_its_pace(v11: sqlite3.Connection) -> None:
    ids = {
        (kind, status, record): seed(v11, kind, status, record)
        for kind in TASK_KINDS
        for status, record in STATES
    }
    to_v12(v11)
    assert schema_version(v11) == 12
    for (kind, status, record), task_id in ids.items():
        pace = v11.execute("SELECT pace FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]
        assert pace == ("user" if kind in USERS else "claude"), (kind, status, record)


def test_an_empty_database_migrates(v11: sqlite3.Connection) -> None:
    to_v12(v11)
    assert schema_version(v11) == 12
    assert v11.execute("SELECT count(*) FROM tasks").fetchone()[0] == 0


@pytest.mark.parametrize("value", ["both", "", None])
def test_a_pace_is_claude_or_user(v11: sqlite3.Connection, value: str | None) -> None:
    task_id = seed(v11, "feature")
    to_v12(v11)
    with pytest.raises(sqlite3.IntegrityError):
        v11.execute("UPDATE tasks SET pace = ? WHERE id = ?", (value, task_id))


def test_a_row_written_without_a_pace_is_claudes(v11: sqlite3.Connection) -> None:
    to_v12(v11)
    task_id = seed(v11, "feature")
    assert v11.execute("SELECT pace FROM tasks WHERE id = ?", (task_id,)).fetchone()[0] == "claude"


def old_columns(conn: sqlite3.Connection, task_id: int) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return {name: row[name] for name in row.keys() if name != "pace"}  # noqa: SIM118


def test_the_migration_changes_nothing_else(v11: sqlite3.Connection) -> None:
    task_id = seed(v11, "reading")
    session_id = v11.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, ended_at, status) "
        "VALUES (?, 'a', 'claude-code', '/home/example/plot-app', ?, ?, 'pending')",
        (new_uuid(), AT, AT),
    ).lastrowid
    v11.execute(
        "INSERT INTO task_spans (task_id, session_id, started_at, ended_at) VALUES (?, ?, ?, ?)",
        (task_id, session_id, AT, AT),
    )
    v11.execute(
        "INSERT INTO record_events (uuid, task_id, action, session_id, source, recorded_at) "
        "VALUES (?, ?, 'created', ?, 'observed', ?)",
        (new_uuid(), task_id, session_id, AT),
    )
    docs = "SELECT id, kind, ref_id, body, keywords FROM search_docs ORDER BY id"
    before = old_columns(v11, task_id)
    docs_before = [tuple(r) for r in v11.execute(docs)]
    to_v12(v11)
    assert old_columns(v11, task_id) == before
    assert [tuple(r) for r in v11.execute(docs)] == docs_before
    assert v11.execute("SELECT count(*) FROM task_spans").fetchone()[0] == 1
    assert v11.execute("SELECT count(*) FROM record_events").fetchone()[0] == 1
    found = v11.execute(
        "SELECT d.ref_id FROM search_words w JOIN search_docs d ON d.id = w.rowid "
        "WHERE search_words MATCH 'plot' AND d.kind = 'task'"
    ).fetchall()
    assert [r[0] for r in found] == [task_id]
    assert v11.execute("PRAGMA foreign_key_check").fetchall() == []
    assert v11.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
