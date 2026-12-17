import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.db import connect, is_busy, savepoint, transaction
from memjoin.core.errors import StorageError


def pragma(conn: sqlite3.Connection, name: str) -> object:
    return conn.execute(f"PRAGMA {name}").fetchone()[0]


@pytest.mark.parametrize("as_str", [False, True])
def test_file_connection_settings(tmp_path: Path, as_str: bool) -> None:
    path = tmp_path / "memory.db"
    conn = connect(str(path) if as_str else path, busy_timeout_ms=1234)
    assert pragma(conn, "foreign_keys") == 1
    assert pragma(conn, "journal_mode") == "wal"
    assert pragma(conn, "busy_timeout") == 1234
    assert conn.autocommit is True
    assert conn.execute("SELECT 1 AS x").fetchone()["x"] == 1
    conn.close()


def test_default_busy_timeout_is_two_seconds(tmp_path: Path) -> None:
    assert pragma(connect(tmp_path / "m.db"), "busy_timeout") == 2000


def test_memory_connection(tmp_path: Path) -> None:
    conn = connect(":memory:")
    assert pragma(conn, "foreign_keys") == 1
    assert pragma(conn, "journal_mode") == "memory"


def test_foreign_keys_are_enforced() -> None:
    conn = connect(":memory:")
    conn.execute("CREATE TABLE a (id INTEGER PRIMARY KEY) STRICT")
    conn.execute("CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a(id)) STRICT")
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        conn.execute("INSERT INTO b (a_id) VALUES (99)")


def test_two_connections_share_a_file_under_wal(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    writer, reader = connect(path), connect(path)
    writer.execute("CREATE TABLE t (x INTEGER) STRICT")
    writer.execute("BEGIN")
    writer.execute("INSERT INTO t VALUES (1)")
    assert reader.execute("SELECT count(*) FROM t").fetchone()[0] == 0  # WAL: readers not blocked
    writer.execute("COMMIT")
    assert reader.execute("SELECT count(*) FROM t").fetchone()[0] == 1


def test_missing_parent_directory_is_not_created(tmp_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        connect(tmp_path / "missing" / "memory.db")
    assert not (tmp_path / "missing").exists()


def test_negative_busy_timeout_rejected() -> None:
    with pytest.raises(ValueError, match="busy_timeout"):
        connect(":memory:", busy_timeout_ms=-1)


def table(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.execute("CREATE TABLE t (x INTEGER) STRICT")
    return conn


def rows(conn: sqlite3.Connection) -> list[int]:
    return [r[0] for r in conn.execute("SELECT x FROM t ORDER BY x")]


def test_savepoint_needs_an_open_transaction() -> None:
    conn = table(connect(":memory:"))
    with pytest.raises(StorageError), savepoint(conn):
        pass


def insert_then_fail(conn: sqlite3.Connection, x: int, scope: Callable[..., Any]) -> None:
    with scope(conn):
        conn.execute("INSERT INTO t VALUES (?)", (x,))
        raise ValueError("boom")


def test_savepoint_rolls_back_only_its_own_writes() -> None:
    conn = table(connect(":memory:"))
    with transaction(conn):
        conn.execute("INSERT INTO t VALUES (1)")
        with pytest.raises(ValueError, match="boom"):
            insert_then_fail(conn, 2, savepoint)
        assert conn.in_transaction
        with savepoint(conn):
            conn.execute("INSERT INTO t VALUES (3)")
            with savepoint(conn):  # nested
                conn.execute("INSERT INTO t VALUES (4)")
    assert rows(conn) == [1, 3, 4]


def test_outer_rollback_undoes_released_savepoints() -> None:
    conn = table(connect(":memory:"))

    def release_then_fail() -> None:
        with transaction(conn):
            with savepoint(conn):
                conn.execute("INSERT INTO t VALUES (1)")
            raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        release_then_fail()
    assert rows(conn) == []
    assert not conn.in_transaction


@pytest.mark.parametrize(
    ("message", "busy"),
    [
        ("database is locked", True),
        ("database table is locked", True),
        ("DATABASE IS BUSY", True),
        ("disk I/O error", False),
        ("no such table: x", False),
    ],
)
def test_a_lock_or_busy_error_is_told_apart(message: str, busy: bool) -> None:
    assert is_busy(sqlite3.OperationalError(message)) is busy
