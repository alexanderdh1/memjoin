"""Migration 0020: until when a PC's work is known here (plan 0015, slice 3)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.migrate import migrate, packaged_migrations

CLOCK = FixedClock(datetime(2026, 12, 15, 12, tzinfo=UTC))
AT = "2026-12-15T09:00:00Z"


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:19], backup_dir=None, clock=CLOCK)
    conn.execute("INSERT INTO devices (uuid, name, added_at) VALUES ('o1', 'pc', ?)", (AT,))
    migrate(conn, packaged_migrations()[:20], backup_dir=None, clock=CLOCK)
    return conn


def test_a_known_device_stays_with_nothing_known_yet(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT uuid, last_at, swept_at, held FROM devices").fetchone()
    assert tuple(row) == ("o1", None, None, None)


@pytest.mark.parametrize("column", ["last_at", "swept_at"])
def test_times_are_instants(conn: sqlite3.Connection, column: str) -> None:
    conn.execute(f"UPDATE devices SET {column} = ?", (AT,))
    for wrong in ("2026-12-15", "2026-12-15T24:00:00Z", ""):
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(f"UPDATE devices SET {column} = ?", (wrong,))


def test_no_less_than_nothing_is_held(conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE devices SET held = 0")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE devices SET held = -1")
