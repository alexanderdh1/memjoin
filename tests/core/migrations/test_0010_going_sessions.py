"""Migration 0010: going or ended is `ended_at`, `status` is only the queue state (`open` →
`idle`), and `checkpoint_at` (slice 6b cycle 2, owner decision 1)."""

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.errors import MigrationError
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

CLOCK = FixedClock(datetime(2026, 11, 7, 12, tzinfo=UTC))
T0 = "2026-11-01T09:00:00Z"
T1 = "2026-11-01T10:00:00Z"
T2 = "2026-11-01T11:00:00Z"


@pytest.fixture
def v9(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:9], backup_dir=None, clock=CLOCK)
    return conn


def to_v10(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:10], backup_dir=None, clock=CLOCK)


def session(conn: sqlite3.Connection, **kw: Any) -> int:
    values = {
        "uuid": new_uuid(),
        "ext_id": new_uuid(),
        "client": "claude-code",
        "cwd": "/home/example/plot-app",
        "started_at": T0,
    } | kw
    cur = conn.execute(
        f"INSERT INTO sessions ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def rows(conn: sqlite3.Connection) -> dict[int, dict[str, Any]]:
    return {r["id"]: dict(r) for r in conn.execute("SELECT * FROM sessions ORDER BY id")}


def seed(conn: sqlite3.Connection) -> dict[str, int]:
    """One row per old state, as core writes them (open ⇔ ended_at empty)."""
    ids = {
        "open": session(conn, status="open", model="claude-opus-5-5"),
        "pending": session(conn, status="pending", ended_at=T1, end_reason="clear"),
        "running": session(conn, status="running", ended_at=T1, claimed_at=T2),
        "done": session(conn, status="done", ended_at=T1, read_upto=12, summary="plot-app CSV"),
        "skipped": session(conn, status="skipped", ended_at=T1, read_upto=3),
        "failed": session(conn, status="failed", ended_at=T1, attempts=3, copied_at=T2),
        "forgotten": session(conn, status="done", ended_at=T1, forgotten_at=T2),
        "long": session(conn, status="done", ended_at=T1, summary="x" * 300),
    }
    ids["child"] = session(conn, status="open", parent_id=ids["done"], transcript_src="/t/a")
    conn.execute(
        "INSERT INTO time_events (uuid, session_id, kind, at) VALUES (?, ?, 'start', ?)",
        (new_uuid(), ids["open"], T0),
    )
    return ids


# --- M1: every row comes through, only `open` changes ---


def test_every_row_and_column_comes_through(v9: sqlite3.Connection) -> None:
    ids = seed(v9)
    before = rows(v9)
    to_v10(v9)
    after = rows(v9)
    assert schema_version(v9) == 10
    assert after.keys() == before.keys()
    for sid, old in before.items():
        new = dict(after[sid])
        assert new.pop("checkpoint_at") is None
        expected = old | {"status": "idle"} if old["status"] == "open" else old
        assert new == expected, sid
    assert after[ids["child"]]["parent_id"] == ids["done"]
    assert v9.execute("SELECT name FROM sqlite_sequence WHERE name = 'sessions'").fetchall() == []


def test_an_open_row_with_an_end_becomes_idle(v9: sqlite3.Connection) -> None:
    """Never written by core, allowed by v9: mapped like any `open` row."""
    sid = session(v9, status="open", ended_at=T1)
    to_v10(v9)
    assert rows(v9)[sid]["status"] == "idle"
    assert rows(v9)[sid]["ended_at"] == T1


# --- M8: the defensive mapping for the invariant ---


@pytest.mark.parametrize(
    ("kw", "checkpoint"),
    [
        ({"status": "pending"}, T0),  # going and pending, by hand: gets started_at
        ({"status": "running", "claimed_at": T2}, T0),
        ({"status": "pending", "ended_at": T1}, None),  # ended: allowed without one
        ({"status": "running", "ended_at": T1, "claimed_at": T2}, None),
    ],
)
def test_a_going_queued_row_gets_a_checkpoint(
    v9: sqlite3.Connection, kw: dict[str, str], checkpoint: str | None
) -> None:
    sid = session(v9, **kw)
    to_v10(v9)
    assert rows(v9)[sid]["checkpoint_at"] == checkpoint


# --- M2-M5: the new schema ---


@pytest.fixture
def v10(v9: sqlite3.Connection) -> sqlite3.Connection:
    to_v10(v9)
    return v9


def test_idle_replaces_open(v10: sqlite3.Connection) -> None:
    sid = session(v10)
    assert rows(v10)[sid]["status"] == "idle"  # the default
    with pytest.raises(sqlite3.IntegrityError):
        session(v10, status="open")


def test_checkpoint_at_is_an_instant(v10: sqlite3.Connection) -> None:
    sid = session(v10, checkpoint_at=T1)
    assert rows(v10)[sid]["checkpoint_at"] == T1
    for bad in ("2026-11-01 10:00:00", "2026-11-01T24:00:00Z", "yesterday"):
        with pytest.raises(sqlite3.IntegrityError):
            session(v10, checkpoint_at=bad)


@pytest.mark.parametrize(
    ("kw", "ok"),
    [
        ({"status": "pending"}, False),  # going and queued: needs a checkpoint
        ({"status": "running", "claimed_at": T2}, False),
        ({"status": "pending", "checkpoint_at": T1}, True),
        ({"status": "running", "claimed_at": T2, "checkpoint_at": T1}, True),
        ({"status": "pending", "ended_at": T1}, True),  # ended: as before
        ({"status": "done"}, True),
        ({"status": "idle"}, True),
        ({"status": "skipped"}, True),
        ({"status": "failed"}, True),
    ],
)
def test_a_going_session_is_queued_only_with_a_checkpoint(
    v10: sqlite3.Connection, kw: dict[str, str], ok: bool
) -> None:
    if ok:
        session(v10, **kw)
    else:
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            session(v10, **kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"status": "done", "claimed_at": T2},  # a lease only while running
        {"ended_at": "2026-10-31T09:00:00Z"},  # ends before it started
        {"model": ""},
        {"model": "m" * 101},
        {"forgotten_at": "soon"},
        {"client": "browser"},
        {"started_at": "2026-11-01"},
        {"read_upto": -1},
        {"attempts": -1},
        {"summary": "x" * 301},
    ],
)
def test_the_old_checks_hold(v10: sqlite3.Connection, kw: dict[str, Any]) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        session(v10, **kw)


def test_ids_and_references_stay_checked(v10: sqlite3.Connection) -> None:
    sid = session(v10)
    with pytest.raises(sqlite3.IntegrityError):
        v10.execute("UPDATE sessions SET parent_id = id WHERE id = ?", (sid,))
    with pytest.raises(sqlite3.IntegrityError):
        session(v10, ext_id=rows(v10)[sid]["ext_id"])
    with pytest.raises(sqlite3.IntegrityError):  # foreign keys still point at sessions
        v10.execute(
            "INSERT INTO time_events (uuid, session_id, kind, at) VALUES (?, 999, 'start', ?)",
            (new_uuid(), T0),
        )
    with pytest.raises(sqlite3.IntegrityError):
        session(v10, parent_id=999)


# --- M6: index and search ---


def search_rows(conn: sqlite3.Connection) -> list[tuple[int, str]]:
    return [
        (r[0], r[1])
        for r in conn.execute(
            "SELECT ref_id, body FROM search_docs WHERE kind = 'session' ORDER BY ref_id"
        )
    ]


def matches(conn: sqlite3.Connection, word: str) -> int:
    return int(
        conn.execute(
            "SELECT count(*) FROM search_words WHERE search_words MATCH ?", (word,)
        ).fetchone()[0]
    )


def test_search_and_index_survive(v9: sqlite3.Connection) -> None:
    ids = seed(v9)
    before = search_rows(v9)
    to_v10(v9)
    assert search_rows(v9) == before  # the old docs stay, none added twice by the copy
    assert (ids["done"], "plot-app CSV") in before
    assert v9.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'sessions_status'"
    ).fetchone()
    triggers = {
        r[0]
        for r in v9.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = 'sessions'"
        )
    }
    assert triggers == {
        "sessions_search_ai",
        "sessions_search_au_set",
        "sessions_search_au_add",
        "sessions_search_au_clear",
        "sessions_search_ad",
    }
    new = session(v9, status="done", ended_at=T1, summary="zqxword notes")  # insert fires
    assert matches(v9, "zqxword") == 1
    v9.execute("UPDATE sessions SET summary = 'zqyword notes' WHERE id = ?", (new,))
    assert (matches(v9, "zqxword"), matches(v9, "zqyword")) == (0, 1)
    v9.execute("UPDATE sessions SET summary = NULL WHERE id = ?", (new,))
    assert matches(v9, "zqyword") == 0
    v9.execute("UPDATE sessions SET summary = 'zqzword' WHERE id = ?", (ids["skipped"],))
    assert matches(v9, "zqzword") == 1


# --- M7: references and a failed migration ---


def test_references_still_join(v9: sqlite3.Connection) -> None:
    ids = seed(v9)
    to_v10(v9)
    assert v9.execute("PRAGMA foreign_key_check").fetchall() == []
    joined = v9.execute(
        "SELECT s.id FROM time_events t JOIN sessions s ON s.id = t.session_id"
    ).fetchall()
    assert [tuple(r) for r in joined] == [(ids["open"],)]
    assert v9.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert v9.execute("PRAGMA defer_foreign_keys").fetchone()[0] == 0


def test_a_broken_reference_leaves_v9(v9: sqlite3.Connection) -> None:
    seed(v9)
    v9.execute("PRAGMA foreign_keys = OFF")
    session(v9, status="done", ended_at=T1, parent_id=999)
    v9.execute("PRAGMA foreign_keys = ON")
    before = rows(v9)
    with pytest.raises(MigrationError) as err:
        to_v10(v9)
    assert "0010_going_sessions.sql" in str(err.value)
    assert re.search(r"foreign_key_check", str(err.value))
    assert schema_version(v9) == 9
    assert rows(v9) == before
    assert v9.execute("SELECT name FROM sqlite_temp_master").fetchall() == []


def test_no_code_uses_the_old_status() -> None:
    """The rename is complete: `open` is no queue state any more (migrations keep history)."""
    src = Path(__file__).parents[3] / "src" / "memjoin"
    found = [
        f"{path.relative_to(src)}:{n}"
        for path in src.rglob("*.py")
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"""status\W{1,6}["']open["']|["']open["'],\s*["']running""", line)
    ]
    assert found == []
