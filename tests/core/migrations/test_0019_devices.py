"""Migration 0019: the PCs that send their work here, and what was applied (plan 0015)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

CLOCK = FixedClock(datetime(2026, 12, 15, 12, tzinfo=UTC))
AT = "2026-12-15T09:00:00Z"


def up_to(conn: sqlite3.Connection, version: int) -> None:
    migrate(conn, packaged_migrations()[:version], backup_dir=None, clock=CLOCK)


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    up_to(conn, 19)
    device(conn, "o1", "pc")
    return conn


def device(
    conn: sqlite3.Connection, uuid: str, name: str, retired: str | None = None, at: str = AT
) -> None:
    conn.execute(
        "INSERT INTO devices (uuid, name, added_at, retired_at) VALUES (?, ?, ?, ?)",
        (uuid, name, at, retired),
    )


def applied(
    conn: sqlite3.Connection, seq: int, status: str = "applied", result: str = "{}", dev: int = 1
) -> None:
    conn.execute(
        "INSERT INTO applied (device_id, seq, status, at, result) VALUES (?, ?, ?, ?, ?)",
        (dev, seq, status, AT, result),
    )


def session(conn: sqlite3.Connection, ext_id: str, **more: object) -> None:
    values: dict[str, object] = {
        "uuid": ext_id,
        "ext_id": ext_id,
        "client": "claude-code",
        "cwd": "/p",
    }
    values |= {"started_at": AT} | more
    marks = ", ".join("?" * len(values))
    conn.execute(f"INSERT INTO sessions ({', '.join(values)}) VALUES ({marks})", [*values.values()])


def test_old_sessions_stay_and_belong_to_no_device(tmp_path: Path) -> None:
    conn = connect(tmp_path / "old.db")
    up_to(conn, 18)
    session(conn, "s-1", transcript_src="/p/s-1.jsonl")
    before = dict(conn.execute("SELECT * FROM sessions").fetchone())
    up_to(conn, 19)
    assert schema_version(conn) == 19
    after = dict(conn.execute("SELECT * FROM sessions").fetchone())
    assert after == before | {"device_id": None}
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_a_device_starts_at_zero(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT last_seq, heard_at, retired_at FROM devices").fetchone()
    assert tuple(row) == (0, None, None)


def test_a_retired_name_is_free(conn: sqlite3.Connection) -> None:
    device(conn, "o2", "laptop", retired=AT)
    device(conn, "o3", "laptop", retired=AT)
    device(conn, "o4", "laptop")
    with pytest.raises(sqlite3.IntegrityError):
        device(conn, "o5", "laptop")


@pytest.mark.parametrize(
    "name", ["", "a" * 33, "Laptop", "lap top", "laptop\n", "l\u0430ptop", "å"]
)
def test_bad_names_are_refused(conn: sqlite3.Connection, name: str) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        device(conn, "o2", name)


def test_bad_devices_are_refused(conn: sqlite3.Connection) -> None:
    for uuid, at in (("o1", AT), ("", AT), ("o2", "2026-12-15"), ("o2", "2026-12-15T24:00:00Z")):
        with pytest.raises(sqlite3.IntegrityError):
            device(conn, uuid, "laptop", at=at)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE devices SET last_seq = -1")


def test_applied_rows(conn: sqlite3.Connection) -> None:
    applied(conn, 1)
    applied(conn, 2, "failed", '{"error": "ValueError"}')
    for seq, status, result, dev in (
        (1, "applied", "{}", 1),
        (0, "applied", "{}", 1),
        (3, "gone", "{}", 1),
        (3, "applied", "[]", 1),
        (3, "applied", "no json", 1),
        (3, "applied", "{}", 99),
    ):
        with pytest.raises(sqlite3.IntegrityError):
            applied(conn, seq, status, result, dev)


def test_a_session_names_a_known_device(conn: sqlite3.Connection) -> None:
    session(conn, "s-1", device_id=1)
    with pytest.raises(sqlite3.IntegrityError):
        session(conn, "s-2", device_id=99)
