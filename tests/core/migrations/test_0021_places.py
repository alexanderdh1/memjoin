"""Migration 0021: one project in several folders (plan 0015, slice 6)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.migrate import migrate, packaged_migrations

CLOCK = FixedClock(datetime(2026, 12, 16, 12, tzinfo=UTC))
AT = "2026-12-15T09:00:00Z"
CHECKOUT = "INSERT INTO checkouts (device_id, root, remote) VALUES (?, ?, ?)"
FOLDER = "INSERT INTO project_folders (episode_id, path, added_at, ended_at) VALUES (?, ?, ?, ?)"


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:20], backup_dir=None, clock=CLOCK)
    conn.execute("INSERT INTO devices (uuid, name, added_at) VALUES ('o1', 'pc', ?)", (AT,))
    conn.execute(
        "INSERT INTO episodes (uuid, kind, title, path, recorded_at) "
        "VALUES ('e', 'project', 'Plots', '/plots', ?)",
        (AT,),
    )
    migrate(conn, packaged_migrations()[:21], backup_dir=None, clock=CLOCK)
    return conn


def test_what_was_there_stays(conn: sqlite3.Connection) -> None:
    assert tuple(conn.execute("SELECT title, path FROM episodes").fetchone()) == ("Plots", "/plots")
    for table in ("checkouts", "project_folders"):
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_good_rows(conn: sqlite3.Connection) -> None:
    conn.execute(CHECKOUT, (1, "/code", "github.com/x/y"))
    conn.execute(CHECKOUT, (1, "/code2", "github.com/x/y"))
    conn.execute(FOLDER, (1, "/plots2", AT, None))
    conn.execute(FOLDER, (1, "/plots2", AT, AT))


@pytest.mark.parametrize(
    ("sql", "row"),
    [
        (CHECKOUT, (2, "/code", "github.com/x/y")),
        (CHECKOUT, (1, "", "github.com/x/y")),
        (CHECKOUT, (1, "/code", "tok3n@github.com/x/y")),
        (CHECKOUT, (1, "/code", "https://github.com/x/y")),
        (CHECKOUT, (1, "/code", "github.com")),
        (FOLDER, (2, "/plots2", AT, None)),
        (FOLDER, (1, "", AT, None)),
        (FOLDER, (1, "/plots2", "yesterday", None)),
        (FOLDER, (1, "/plots2", AT, "yesterday")),
    ],
)
def test_bad_rows(conn: sqlite3.Connection, sql: str, row: tuple[object, ...]) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(sql, row)


def test_one_row_per_folder_of_a_pc(conn: sqlite3.Connection) -> None:
    conn.execute(CHECKOUT, (1, "/code", "github.com/x/y"))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(CHECKOUT, (1, "/code", "github.com/x/z"))
