"""Migration 0001: the schema enforces what it can, so bad rows never reach the database."""

import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import load_migrations, migrate, schema_version

TABLES = {
    "sessions",
    "episodes",
    "facts",
    "people",
    "record_events",
    "time_events",
    "injection_log",
}
AT = "2026-11-01T12:00:00Z"


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(
        conn,
        load_migrations(files("memjoin.core.migrations"))[:1],  # this file tests 0001 alone
        backup_dir=None,
        clock=FixedClock(datetime(2026, 11, 1, tzinfo=UTC)),
    )
    return conn


def insert(conn: sqlite3.Connection, table: str, **values: Any) -> int:
    values.setdefault("uuid", new_uuid())
    cols = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    cur = conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(values.values()))
    assert cur.lastrowid is not None
    return cur.lastrowid


def session(conn: sqlite3.Connection, **over: Any) -> int:
    values: dict[str, Any] = {
        "ext_id": new_uuid(),
        "client": "claude-code",
        "cwd": "/home/example/plot-app",
        "started_at": AT,
    }
    return insert(conn, "sessions", **(values | over))


def episode(conn: sqlite3.Connection, **over: Any) -> int:
    values: dict[str, Any] = {
        "kind": "education",
        "title": "BSc Biology, Example Univ.",
        "valid_from": "2025-09-01",
        "expected_end": "2028-06-30",
        "recorded_at": AT,
    }
    return insert(conn, "episodes", **(values | over))


def fact(conn: sqlite3.Connection, **over: Any) -> int:
    values: dict[str, Any] = {
        "text": "3rd sem",
        "category": "situation",
        "confidence": 0.9,
        "recorded_at": AT,
    }
    return insert(conn, "facts", **(values | over))


def person(conn: sqlite3.Connection, **over: Any) -> int:
    values: dict[str, Any] = {"name": "Kim", "role": "lecturer", "recorded_at": AT}
    if "episode_id" not in over:
        values["episode_id"] = episode(conn)
    return insert(conn, "people", **(values | over))


def event(conn: sqlite3.Connection, **over: Any) -> int:
    values: dict[str, Any] = {"action": "created", "source": "stated", "recorded_at": AT}
    if not {"fact_id", "episode_id", "person_id"} & over.keys():
        values["fact_id"] = fact(conn)
    return insert(conn, "record_events", **(values | over))


def time_event(conn: sqlite3.Connection, **over: Any) -> int:
    values: dict[str, Any] = {"kind": "prompt", "at": AT}
    if "session_id" not in over:
        values["session_id"] = session(conn)
    return insert(conn, "time_events", **(values | over))


def injection(conn: sqlite3.Connection, **over: Any) -> int:
    values: dict[str, Any] = {"source": "card", "at": AT, "tokens": 150, "chars": 480}
    if "session_id" not in over:
        values["session_id"] = session(conn)
    return insert(conn, "injection_log", **(values | over))


# --- shape ---


def test_migrates_to_v1_with_strict_tables(db: sqlite3.Connection) -> None:
    assert schema_version(db) == 1
    rows = db.execute("SELECT name, strict FROM pragma_table_list WHERE schema = 'main'")
    strict = {r["name"]: r["strict"] for r in rows if not r["name"].startswith("sqlite_")}
    assert strict == dict.fromkeys(TABLES, 1)


@pytest.mark.parametrize("table", sorted(TABLES))
def test_every_table_has_int_id_and_unique_uuid(db: sqlite3.Connection, table: str) -> None:
    cols = {r["name"]: r for r in db.execute(f"SELECT * FROM pragma_table_info('{table}')")}
    assert cols["id"]["type"] == "INTEGER"
    assert cols["id"]["pk"] == 1
    assert cols["uuid"]["notnull"] == 1
    unique = [
        r["name"]
        for r in db.execute(f"SELECT * FROM pragma_index_list('{table}')")
        if r["unique"]
        and [c["name"] for c in db.execute(f"SELECT name FROM pragma_index_info('{r['name']}')")]
        == ["uuid"]
    ]
    assert unique


def test_packaged_migrations() -> None:
    migrations = load_migrations(files("memjoin.core.migrations"))
    assert (migrations[0].version, migrations[0].name) == (1, "initial")


# --- round trip ---


def test_round_trip_linked_rows(db: sqlite3.Connection) -> None:
    s = session(db, transcript_src="/home/example/.claude/projects/x/abc.jsonl")
    e = episode(db)
    f = fact(db, episode_id=e, key="education.semester", valid_from="2026-09-01")
    p = person(db, episode_id=e)
    ev = event(db, fact_id=f, session_id=s, excerpt="user said: now in 3rd semester")
    time_event(db, session_id=s, kind="stop", window_s=1200)
    injection(db, session_id=s, refs='["f1", "e1"]', truncated=1)

    row = db.execute("SELECT * FROM facts WHERE id = ?", (f,)).fetchone()
    assert (row["text"], row["key"], row["episode_id"], row["confidence"]) == (
        "3rd sem",
        "education.semester",
        e,
        0.9,
    )
    assert row["record_status"] == "current"
    assert row["sensitive"] == 0
    assert db.execute("SELECT status, read_upto FROM sessions").fetchone()[:] == ("open", 0)
    assert db.execute("SELECT name, role FROM people WHERE id = ?", (p,)).fetchone()[:] == (
        "Kim",
        "lecturer",
    )
    assert db.execute("SELECT fact_id FROM record_events WHERE id = ?", (ev,)).fetchone()[0] == f
    assert db.execute("SELECT window_s FROM time_events").fetchone()[0] == 1200
    assert db.execute("SELECT refs FROM injection_log").fetchone()[0] == '["f1", "e1"]'


def test_injection_refs_default_to_empty_list(db: sqlite3.Connection) -> None:
    injection(db)
    assert db.execute("SELECT refs, truncated FROM injection_log").fetchone()[:] == ("[]", 0)


# --- rejections ---

Maker = Callable[..., int]
LONG = "x" * 201

REJECTED: list[tuple[str, Maker, dict[str, Any]]] = [
    # enums
    ("session client", session, {"client": "web"}),
    ("session status", session, {"status": "closed"}),
    ("episode kind", episode, {"kind": "hobby"}),
    ("fact category", fact, {"category": "health"}),
    ("record status", fact, {"record_status": "deleted"}),
    ("event action", event, {"action": "deleted"}),
    ("event source web", event, {"source": "web"}),
    ("time kind", time_event, {"kind": "idle"}),
    ("injection source", injection, {"source": "web"}),
    ("injection bare tool", injection, {"source": "tool:"}),
    # formats
    ("instant without Z", session, {"started_at": "2026-11-01T12:00:00"}),
    ("instant with offset", fact, {"recorded_at": "2026-11-01T12:00:00+01:00"}),
    ("date as instant", fact, {"valid_from": "2026-11-01T00:00:00Z"}),
    ("month only", episode, {"valid_from": "2025-09"}),
    ("bad key", fact, {"key": "Education.Semester"}),
    ("key without dot", fact, {"key": "semester"}),
    ("key with two dots", fact, {"key": "a.b.c"}),
    ("key with space", fact, {"key": "a.b c"}),
    ("key uppercase attribute", fact, {"key": "a.B"}),
    ("key starts with digit", fact, {"key": "1a.b"}),
    ("impossible date", fact, {"valid_from": "2026-02-30"}),
    ("no leap day in 2026", fact, {"valid_from": "2026-02-29"}),
    ("second 60", session, {"started_at": "2026-11-01T12:00:60Z"}),
    ("month 13", episode, {"expected_end": "2026-13-01"}),
    ("impossible instant", session, {"started_at": "2026-11-01T24:00:00Z"}),
    ("instant with fraction", session, {"started_at": "2026-11-01T12:00:00.5Z"}),
    ("instant with space", time_event, {"at": "2026-11-01 12:00:00Z"}),
    # ranges and lengths
    ("ends before start", fact, {"valid_from": "2026-09-01", "valid_to": "2026-08-31"}),
    ("session ends before start", session, {"ended_at": "2026-11-01T11:59:59Z"}),
    ("confidence > 1", fact, {"confidence": 1.01}),
    ("confidence < 0", fact, {"confidence": -0.01}),
    ("excerpt 201 chars", event, {"excerpt": LONG}),
    ("summary 301 chars", session, {"summary": "x" * 301}),
    ("empty title", episode, {"title": ""}),
    ("empty text", fact, {"text": ""}),
    ("negative read_upto", session, {"read_upto": -1}),
    ("negative attempts", session, {"attempts": -1}),
    ("negative tokens", injection, {"tokens": -1}),
    ("sensitive 2", fact, {"sensitive": 2}),
    ("person name too long", person, {"name": "x" * 61}),
    ("empty role", person, {"role": ""}),
    ("empty name", person, {"name": ""}),
    ("role too long", person, {"role": "x" * 41}),
    # cross-field rules
    ("corrected without successor", fact, {"record_status": "corrected"}),
    ("path on a non-project episode", episode, {"path": "/home/example/x"}),
    ("window on a prompt", time_event, {"kind": "prompt", "window_s": 600}),
    ("zero window", time_event, {"kind": "stop", "window_s": 0}),
    ("negative window", time_event, {"kind": "stop", "window_s": -1}),
    ("corrected without reason", event, {"action": "corrected"}),
    ("retracted without reason", event, {"action": "retracted"}),
    ("empty reason", event, {"action": "ended", "reason": ""}),
    ("refs object", injection, {"refs": "{}"}),
    ("refs not json", injection, {"refs": "x"}),
    # STRICT types and foreign keys
    ("text in integer", session, {"read_upto": "many"}),
    ("missing episode", fact, {"episode_id": 999}),
    ("missing session", time_event, {"session_id": 999}),
    ("person without episode", person, {"episode_id": None}),
]


@pytest.mark.parametrize(
    ("make", "over"), [(m, o) for _, m, o in REJECTED], ids=[n for n, _, _ in REJECTED]
)
def test_schema_rejects(db: sqlite3.Connection, make: Maker, over: dict[str, Any]) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        make(db, **over)


def test_successor_without_corrected_status_rejected(db: sqlite3.Connection) -> None:
    new = fact(db)
    with pytest.raises(sqlite3.IntegrityError):
        fact(db, corrected_by=new)
    fact(db, record_status="corrected", corrected_by=new)  # the valid pair


def test_event_needs_exactly_one_target(db: sqlite3.Connection) -> None:
    f, e = fact(db), episode(db)
    with pytest.raises(sqlite3.IntegrityError):
        insert(db, "record_events", action="created", source="stated", recorded_at=AT)
    with pytest.raises(sqlite3.IntegrityError):
        event(db, fact_id=f, episode_id=e)
    event(db, episode_id=e)
    event(db, person_id=person(db))


def test_project_episode_may_have_a_path(db: sqlite3.Connection) -> None:
    episode(db, kind="project", title="plot-app", path="/home/example/plot-app")


def test_tool_injection_source(db: sqlite3.Connection) -> None:
    injection(db, source="tool:recall")


def test_boundary_values_accepted(db: sqlite3.Connection) -> None:
    event(db, excerpt="x" * 200)
    event(db, action="ended")  # the reason is optional for `ended`
    session(db, summary="x" * 300)
    fact(db, confidence=1.0)
    fact(db, confidence=0.0)
    person(db, name="x" * 60, role="x" * 40)
    fact(db, key="learning.example_first2", category="learning")
    fact(db, valid_from="2026-09-01", valid_to="2026-09-01")  # empty interval
    fact(db, valid_from="2028-02-29")  # leap day


@pytest.mark.parametrize("table", ["facts", "episodes", "people"])
def test_record_cannot_correct_itself(db: sqlite3.Connection, table: str) -> None:
    make = {"facts": fact, "episodes": episode, "people": person}[table]
    rid = make(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            f"UPDATE {table} SET record_status = 'corrected', corrected_by = id WHERE id = ?",
            (rid,),
        )


def test_session_cannot_be_its_own_parent(db: sqlite3.Connection) -> None:
    s = session(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE sessions SET parent_id = id WHERE id = ?", (s,))


def test_correction_events_for_every_target(db: sqlite3.Connection) -> None:
    event(db, episode_id=episode(db), action="corrected", reason="wrong campus")
    event(db, person_id=person(db), action="retracted", reason="never said")


def test_episode_cannot_be_its_own_parent(db: sqlite3.Connection) -> None:
    e = episode(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE episodes SET parent_id = id WHERE id = ?", (e,))


# --- key slot ---


def test_key_slot_allows_one_open_holder_per_episode(db: sqlite3.Connection) -> None:
    e1, e2 = episode(db), episode(db)
    fact(db, key="education.semester", episode_id=e1)
    with pytest.raises(sqlite3.IntegrityError):
        fact(db, key="education.semester", episode_id=e1)
    fact(db, key="education.semester", episode_id=e2)


def test_key_slot_without_episode(db: sqlite3.Connection) -> None:
    fact(db, key="identity.timezone", category="identity")
    with pytest.raises(sqlite3.IntegrityError):
        fact(db, key="identity.timezone", category="identity")


def test_ended_or_replaced_holders_free_the_slot(db: sqlite3.Connection) -> None:
    fact(db, key="tooling.os", valid_from="2026-01-01", valid_to="2026-09-01")
    successor = fact(db, key="tooling.os", valid_from="2026-09-01")
    db.execute(
        "UPDATE facts SET record_status = 'corrected', corrected_by = ? WHERE id = ?",
        (fact(db), successor),
    )
    fact(db, key="tooling.os")  # the corrected holder no longer blocks
    db.execute(
        "UPDATE facts SET record_status = 'retracted' WHERE key = 'tooling.os' "
        "AND record_status = 'current' AND valid_to IS NULL"
    )
    fact(db, key="tooling.os")


def test_key_with_and_without_episode_coexist(db: sqlite3.Connection) -> None:
    e = episode(db)
    fact(db, key="work.role")
    fact(db, key="work.role", episode_id=e)
    with pytest.raises(sqlite3.IntegrityError):
        fact(db, key="work.role", episode_id=e)


def test_corrected_episode_holder_frees_the_slot(db: sqlite3.Connection) -> None:
    e = episode(db)
    old = fact(db, key="education.semester", episode_id=e)
    db.execute(
        "UPDATE facts SET record_status = 'corrected', corrected_by = ? WHERE id = ?",
        (fact(db), old),
    )
    fact(db, key="education.semester", episode_id=e)


def test_reopening_a_closed_holder_is_rejected(db: sqlite3.Connection) -> None:
    old = fact(db, key="tooling.os", valid_from="2026-01-01", valid_to="2026-09-01")
    fact(db, key="tooling.os", valid_from="2026-09-01")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE facts SET valid_to = NULL WHERE id = ?", (old,))


def test_similar_keys_do_not_collide(db: sqlite3.Connection) -> None:
    fact(db, key="a.b")
    fact(db, key="a.b2")
    fact(db, key="a_x.b")


def test_facts_without_key_never_collide(db: sqlite3.Connection) -> None:
    fact(db)
    fact(db)
