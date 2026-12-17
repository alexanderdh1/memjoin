"""Migration 0022: what was forgotten, for every PC (plan 0015, slice 7a)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.migrate import migrate, packaged_migrations

CLOCK = FixedClock(datetime(2026, 12, 16, 12, tzinfo=UTC))
AT = "2026-12-15T09:00:00Z"
ADD = "INSERT INTO forgotten (uuid, at) VALUES (?, ?)"


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:21], backup_dir=None, clock=CLOCK)
    conn.execute("INSERT INTO devices (uuid, name, added_at, held) VALUES ('o', 'pc', ?, 2)", (AT,))
    migrate(conn, packaged_migrations()[:22], backup_dir=None, clock=CLOCK)
    return conn


def test_what_was_there_stays(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT name, held, forgot FROM devices").fetchone()
    assert tuple(row) == ("pc", 2, None)
    assert conn.execute("SELECT count(*) FROM forgotten").fetchone()[0] == 0


def test_good_and_bad_rows(conn: sqlite3.Connection) -> None:
    conn.execute(ADD, ("u1", AT))
    for row in (("u1", AT), ("", AT), ("u" * 101, AT), (None, AT), ("u2", "yesterday")):
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(ADD, row)
