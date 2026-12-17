"""Migration 0008: the forget tombstones (no content)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

NOW = datetime(2026, 11, 5, 12, tzinfo=UTC)
AT = "2026-11-05T12:00:00Z"


def migrated(path: Path, upto: int | None = None) -> sqlite3.Connection:
    conn = connect(path)
    steps = packaged_migrations() if upto is None else packaged_migrations()[:upto]
    migrate(conn, steps, backup_dir=None, clock=FixedClock(NOW))
    return conn


def session(conn: sqlite3.Connection) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) "
        "VALUES (?, ?, 'claude-code', '/w', ?)",
        (new_uuid(), new_uuid(), AT),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def schema(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return sorted(
        (r[0], r[1])
        for r in conn.execute("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL")
    )


def test_from_v7_with_data(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "old.db", 7)
    s = session(conn)
    migrate(conn, packaged_migrations()[:8], backup_dir=None, clock=FixedClock(NOW))
    assert schema_version(conn) == 8
    assert (
        conn.execute("SELECT forgotten_at FROM sessions WHERE id = ?", (s,)).fetchone()[0] is None
    )
    conn.execute("INSERT INTO forgotten_lines (session_id, line) VALUES (?, 0)", (s,))
    conn.execute("INSERT INTO forgotten_entries (entry_uuid) VALUES ('e-1')")
    conn.execute("UPDATE sessions SET forgotten_at = ? WHERE id = ?", (AT, s))
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    fresh = migrated(tmp_path / "fresh.db", 8)
    assert schema(conn) == schema(fresh)


@pytest.mark.parametrize(
    ("sql", "params"),
    [
        ("INSERT INTO forgotten_lines (session_id, line) VALUES (?, -1)", "session"),
        ("INSERT INTO forgotten_lines (session_id, line) VALUES (999, 1)", None),
        ("INSERT INTO forgotten_entries (entry_uuid) VALUES ('')", None),
        ("UPDATE sessions SET forgotten_at = '2026-11-05 12:00'", None),
    ],
)
def test_checks(tmp_path: Path, sql: str, params: str | None) -> None:
    conn = migrated(tmp_path / "memory.db", 8)
    s = session(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(sql, (s,) if params else ())
