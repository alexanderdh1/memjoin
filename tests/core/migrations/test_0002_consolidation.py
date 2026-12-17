"""Migration 0002: consolidation runs, run sessions, run ids on events, the queue lease.

This file tests the schema at v2: it applies the first two migrations only.
"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

NOW = datetime(2026, 11, 1, 12, tzinfo=UTC)
AT = "2026-11-01T12:00:00Z"
NEW_TABLES = {"consolidation_runs", "run_sessions"}


def migrated(path: Path, upto: int = 2) -> sqlite3.Connection:
    conn = connect(path)
    migrate(conn, packaged_migrations()[:upto], backup_dir=None, clock=FixedClock(NOW))
    return conn


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return migrated(tmp_path / "memory.db")


def insert(conn: sqlite3.Connection, table: str, **values: Any) -> int:
    if table != "run_sessions":
        values.setdefault("uuid", new_uuid())
    cols = ", ".join(values)
    cur = conn.execute(
        f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def run(conn: sqlite3.Connection, **over: Any) -> int:
    return insert(conn, "consolidation_runs", **({"started_at": AT, "provider": "cc-skill"} | over))


def session(conn: sqlite3.Connection) -> int:
    return insert(
        conn, "sessions", ext_id=new_uuid(), client="claude-code", cwd="/x", started_at=AT
    )


def test_migrates_to_v2_with_strict_tables(db: sqlite3.Connection) -> None:
    assert schema_version(db) == 2
    rows = db.execute("SELECT name, strict FROM pragma_table_list WHERE schema = 'main'")
    strict = {r["name"]: r["strict"] for r in rows if not r["name"].startswith("sqlite_")}
    assert strict.keys() >= NEW_TABLES
    assert all(strict[t] == 1 for t in strict)


def test_upgrade_keeps_existing_rows(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "m.db", upto=1)
    s = session(conn)
    # v1 rows written as v1 SQL: today's Memory writes v2 columns (run_id).
    f = insert(conn, "facts", text="x", category="other", confidence=1.0, recorded_at=AT)
    insert(
        conn,
        "record_events",
        fact_id=f,
        action="created",
        session_id=s,
        source="stated",
        recorded_at=AT,
    )
    migrate(conn, packaged_migrations()[:2], backup_dir=None, clock=FixedClock(NOW))
    assert schema_version(conn) == 2
    assert conn.execute("SELECT run_id FROM record_events").fetchone()[0] is None
    assert conn.execute("SELECT claimed_at FROM sessions").fetchone()[0] is None
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert conn.execute("SELECT text FROM facts").fetchone()[0] == "x"
    assert conn.execute("SELECT action, session_id FROM record_events").fetchone()[:] == (
        "created",
        s,
    )


def v2_fact(db: sqlite3.Connection) -> int:
    """A fact and its `created` event as v2 SQL: today's Memory writes later columns."""
    f = insert(db, "facts", text="y", category="other", confidence=1.0, recorded_at=AT)
    insert(db, "record_events", fact_id=f, action="created", source="stated", recorded_at=AT)
    return f


def test_round_trip(db: sqlite3.Connection) -> None:
    s = session(db)
    r = run(db, model="claude-opus-5-5")
    insert(db, "run_sessions", run_id=r, session_id=s, from_line=0, to_line=120)
    insert(db, "run_sessions", run_id=r, session_id=s, from_line=120, to_line=200)
    db.execute(
        "UPDATE consolidation_runs SET status = 'done', finished_at = ?, stats = ? WHERE id = ?",
        ("2026-11-01T12:05:00Z", '{"added": 4, "batch_tokens": 38000}', r),
    )
    f = v2_fact(db)
    db.execute("UPDATE record_events SET run_id = ? WHERE fact_id = ?", (r, f))
    db.execute("UPDATE sessions SET status = 'running', claimed_at = ? WHERE id = ?", (AT, s))
    row = db.execute("SELECT status, stats, model FROM consolidation_runs").fetchone()
    assert tuple(row) == ("done", '{"added": 4, "batch_tokens": 38000}', "claude-opus-5-5")
    assert db.execute("SELECT count(*) FROM run_sessions").fetchone()[0] == 2


@pytest.mark.parametrize(
    "over",
    [
        {"provider": "web"},
        {"status": "paused"},
        {"status": "done"},  # done without finished_at
        {"finished_at": "2026-11-01T13:00:00Z"},  # running with finished_at
        {"status": "done", "finished_at": "2026-11-01T11:00:00Z"},  # before start
        {"stats": "[]"},
        {"stats": "x"},
        {"stats": '"x"'},
        {"stats": "null"},
        {"stats": "{bad"},
        {"rejections": "{}"},
        {"model": ""},
        {"status": "failed"},  # finished runs need finished_at
        {"status": "reverted"},
        {"started_at": "2026-11-01T24:00:00Z"},
        {"started_at": "2026-11-01 12:00:00"},
    ],
)
def test_run_rejections(db: sqlite3.Connection, over: dict[str, Any]) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        run(db, **over)


def test_run_session_rejections(db: sqlite3.Connection) -> None:
    s, r = session(db), run(db)
    insert(db, "run_sessions", run_id=r, session_id=s, from_line=0, to_line=10)
    for values in (
        {"run_id": r, "session_id": s, "from_line": 0, "to_line": 20},  # duplicate part
        {"run_id": r, "session_id": s, "from_line": 30, "to_line": 29},
        {"run_id": r, "session_id": s, "from_line": 30, "to_line": 30},  # empty range
        {"run_id": r, "session_id": s, "from_line": -1, "to_line": 5},
        {"run_id": 999, "session_id": s, "from_line": 40, "to_line": 50},
        {"run_id": r, "session_id": 999, "from_line": 40, "to_line": 50},
    ):
        with pytest.raises(sqlite3.IntegrityError):
            insert(db, "run_sessions", **values)


def test_event_run_must_exist(db: sqlite3.Connection) -> None:
    v2_fact(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE record_events SET run_id = 999")


@pytest.mark.parametrize("value", ["2026-11-01 12:00", "2026-11-01T24:00:00Z"])
def test_claimed_at_format(db: sqlite3.Connection, value: str) -> None:
    s = session(db)
    db.execute("UPDATE sessions SET status = 'running' WHERE id = ?", (s,))
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE sessions SET claimed_at = ? WHERE id = ?", (value, s))


def test_lease_only_while_running(db: sqlite3.Connection) -> None:
    s = session(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE sessions SET claimed_at = ? WHERE id = ?", (AT, s))
    db.execute("UPDATE sessions SET status = 'running', claimed_at = ? WHERE id = ?", (AT, s))
    with pytest.raises(sqlite3.IntegrityError):  # releasing must clear the lease
        db.execute("UPDATE sessions SET status = 'pending' WHERE id = ?", (s,))
    db.execute("UPDATE sessions SET status = 'pending', claimed_at = NULL WHERE id = ?", (s,))


def test_run_defaults(db: sqlite3.Connection) -> None:
    r = run(db)
    row = db.execute(
        "SELECT status, stats, rejections FROM consolidation_runs WHERE id = ?", (r,)
    ).fetchone()
    assert tuple(row) == ("running", "{}", "[]")


def test_finish_boundary_and_rejection_list(db: sqlite3.Connection) -> None:
    run(db, status="done", finished_at=AT)  # same instant is fine
    run(db, status="failed", finished_at=AT, rejections='[{"op": "add_fact", "rule": "cpr"}]')
    with pytest.raises(sqlite3.IntegrityError):
        run(db, status="done", finished_at="2026-11-01T11:59:59Z")


def test_split_session_parts(db: sqlite3.Connection) -> None:
    s, r = session(db), run(db)
    insert(db, "run_sessions", run_id=r, session_id=s, from_line=0, to_line=10)
    insert(db, "run_sessions", run_id=r, session_id=s, from_line=10, to_line=25)


def test_run_id_is_strict(db: sqlite3.Connection) -> None:
    v2_fact(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE record_events SET run_id = 'r1'")


def test_indexes_and_noop(db: sqlite3.Connection) -> None:
    names = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type = 'index'")}
    assert {"run_sessions_session", "record_events_run"} <= names
    result = migrate(db, packaged_migrations()[:2], backup_dir=None, clock=FixedClock(NOW))
    assert (result.from_version, result.to_version) == (2, 2)


def test_running_session_without_lease_migrates(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "m.db", upto=1)
    s = session(conn)
    conn.execute("UPDATE sessions SET status = 'running' WHERE id = ?", (s,))
    migrate(conn, packaged_migrations()[:2], backup_dir=None, clock=FixedClock(NOW))
    assert schema_version(conn) == 2
