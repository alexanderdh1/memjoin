"""Migration 0006: `corrects` on facts and episodes (error review 8.1; owner, 2026-11-05)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

NOW = datetime(2026, 11, 5, 12, tzinfo=UTC)
AT = "2026-11-05T12:00:00Z"


def migrated(path: Path, upto: int) -> sqlite3.Connection:
    conn = connect(path)
    migrate(conn, packaged_migrations()[:upto], backup_dir=None, clock=FixedClock(NOW))
    return conn


def add(conn: sqlite3.Connection, table: str, text: str) -> int:
    if table == "facts":
        sql = "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
        values: tuple[object, ...] = (new_uuid(), text, "tooling", 0.9, AT)
        cur = conn.execute(sql + "VALUES (?, ?, ?, ?, ?)", values)
    else:
        sql = "INSERT INTO episodes (uuid, title, kind, recorded_at) VALUES (?, ?, ?, ?)"
        cur = conn.execute(sql, (new_uuid(), text, "education", AT))
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_surviving_correction_links_are_backfilled(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "memory.db", 5)
    expected = {}
    for table in ("facts", "episodes"):
        old, new, other = add(conn, table, "old"), add(conn, table, "new"), add(conn, table, "x")
        conn.execute(
            f"UPDATE {table} SET record_status = 'corrected', corrected_by = ? WHERE id = ?",
            (new, old),
        )
        restored = add(conn, table, "restored earlier, its link already cleared")
        expected[table] = {old: None, new: old, other: None, restored: None}
    migrate(conn, packaged_migrations()[:6], backup_dir=None, clock=FixedClock(NOW))
    for table, links in expected.items():
        assert dict(conn.execute(f"SELECT id, corrects FROM {table}").fetchall()) == links
    assert schema_version(conn) == 6
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_a_fresh_and_a_migrated_database_have_the_same_columns(tmp_path: Path) -> None:
    fresh = migrated(tmp_path / "fresh.db", 6)
    old = migrated(tmp_path / "old.db", 5)
    migrate(old, packaged_migrations()[:6], backup_dir=None, clock=FixedClock(NOW))
    for table in ("facts", "episodes"):
        info = f"PRAGMA table_info({table})"
        assert fresh.execute(info).fetchall() == old.execute(info).fetchall()


def test_people_get_no_column(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "memory.db", 6)
    columns = {r[1] for r in conn.execute("PRAGMA table_info(people)")}
    assert "corrects" not in columns
