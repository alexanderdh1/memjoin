"""Migration 0009: the record tables get `AUTOINCREMENT`, so an id is never handed out again
after `forget` (slice 6 cycle 10b, owner decision 6)."""

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.errors import MigrationError, RecordNotFound
from memjoin.core.forget import delete, removal_set
from memjoin.core.ids import new_uuid
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

NOW = datetime(2026, 11, 6, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
AT = "2026-11-06T12:00:00Z"
REBUILT = (
    "facts",
    "episodes",
    "people",
    "tasks",
    "concepts",
    "concept_evidence",
    "concept_relations",
    "domains",
)


def migrated(path: Path, upto: int | None = None) -> sqlite3.Connection:
    conn = connect(path)
    steps = packaged_migrations() if upto is None else packaged_migrations()[:upto]
    migrate(conn, steps, backup_dir=None, clock=CLOCK)
    return conn


def to_v9(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:9], backup_dir=None, clock=CLOCK)


def insert(conn: sqlite3.Connection, table: str, values: dict[str, Any]) -> int:
    cols = ", ".join(values)
    cur = conn.execute(
        f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def base(**kw: Any) -> dict[str, Any]:
    return {"uuid": new_uuid(), "recorded_at": AT} | kw


# One row per rebuilt table, given only its parents; used for the per-table reuse checks.
def row(conn: sqlite3.Connection, table: str, parents: dict[str, int]) -> dict[str, Any]:
    n = new_uuid()[-8:]
    match table:
        case "domains":
            return base(name=f"d{n}")
        case "episodes":
            return base(kind="work", title=f"job {n}")
        case "people":
            return base(name="Example", role="lecturer", episode_id=parents["episodes"])
        case "facts":
            return base(text=f"fact {n}", category="other", confidence=0.9)
        case "concepts":
            return base(name=f"c{n}", domain_id=parents["domains"])
        case "concept_evidence":
            return base(
                concept_id=parents["concepts"],
                kind="said",
                level="heard_of",
                writer="user",
                note="said so",
            )
        case "concept_relations":
            return base(
                from_id=parents["concepts"],
                to_id=parents["concepts2"],
                kind="related_to",
                source="stated",
                record_status="retracted",  # outside the one-current-pair index
            )
        case "tasks":
            return base(title=f"task {n}", kind="feature", mode="build", started_at=AT)
    raise AssertionError(table)


def parents(conn: sqlite3.Connection) -> dict[str, int]:
    d = insert(conn, "domains", base(name="parents"))
    return {
        "domains": d,
        "episodes": insert(conn, "episodes", base(kind="work", title="parent job")),
        "concepts": insert(conn, "concepts", base(name="p one", domain_id=d)),
        "concepts2": insert(conn, "concepts", base(name="p two", domain_id=d)),
    }


def seed(conn: sqlite3.Connection) -> None:
    """One of everything at ids with gaps; children in the tables that are not rebuilt point
    into the rebuilt ones (that is where DROP's deferred counter matters)."""
    s = insert(
        conn,
        "sessions",
        {"uuid": new_uuid(), "ext_id": "s", "client": "claude-code", "cwd": "/w", "started_at": AT},
    )
    r = insert(
        conn, "consolidation_runs", {"uuid": new_uuid(), "started_at": AT, "provider": "cc-skill"}
    )
    insert(conn, "run_sessions", {"run_id": r, "session_id": s, "from_line": 0, "to_line": 5})
    insert(conn, "time_events", {"uuid": new_uuid(), "session_id": s, "kind": "start", "at": AT})
    d = insert(conn, "domains", base(id=4, name="python"))
    e = insert(conn, "episodes", base(id=7, kind="project", title="memjoin", path="/w"))
    sub = insert(conn, "episodes", base(id=9, kind="project", title="slice 6", parent_id=e))
    p = insert(conn, "people", base(id=12, name="Niels", role="lecturer", episode_id=e))
    f1 = insert(conn, "facts", base(id=20, text="uses uv", category="tooling", confidence=0.9))
    f2 = insert(
        conn,
        "facts",
        base(id=31, text="uses uv daily", category="tooling", confidence=0.9, corrects=f1),
    )
    conn.execute(
        "UPDATE facts SET record_status = 'corrected', corrected_by = ? WHERE id = ?", (f2, f1)
    )
    f3 = insert(
        conn,
        "facts",
        base(
            id=40,
            text="likes examples",
            category="learning",
            confidence=0.8,
            domain_id=d,
            episode_id=sub,
        ),
    )
    c1 = insert(conn, "concepts", base(id=15, name="closures", domain_id=d))
    c2 = insert(conn, "concepts", base(id=18, name="decorators", domain_id=d))
    c3 = insert(conn, "concepts", base(id=19, name="closure", domain_id=d))
    conn.execute(
        "UPDATE concepts SET record_status = 'corrected', corrected_by = ? WHERE id = ?", (c1, c3)
    )
    ev: dict[str, Any] = {
        "kind": "said",
        "level": "heard_of",
        "writer": "user",
        "note": "said so",
        "session_id": s,
        "run_id": r,
    }
    v1 = insert(conn, "concept_evidence", base(id=50, concept_id=c1, **ev))
    v2 = insert(conn, "concept_evidence", base(id=53, concept_id=c1, takes_place_of=v1, **ev))
    rel: dict[str, Any] = {"kind": "requires", "source": "model", "session_id": s, "run_id": r}
    l1 = insert(conn, "concept_relations", base(id=8, from_id=c2, to_id=c1, **rel))
    t = insert(
        conn,
        "tasks",
        base(
            id=6,
            title="CSV export",
            kind="feature",
            mode="build",
            started_at=AT,
            episode_id=e,
            domain_id=d,
        ),
    )
    insert(conn, "task_spans", {"task_id": t, "session_id": s, "started_at": AT})
    links = (
        ("fact_id", f2),
        ("episode_id", e),
        ("person_id", p),
        ("domain_id", d),
        ("concept_id", c1),
        ("evidence_id", v2),
        ("relation_id", l1),
        ("task_id", t),
    )
    for column, ref in links:
        insert(
            conn,
            "record_events",
            {
                "uuid": new_uuid(),
                column: ref,
                "action": "created",
                "source": "stated",
                "session_id": s,
                "run_id": r,
                "recorded_at": AT,
            },
        )
    insert(
        conn,
        "injection_log",
        {
            "uuid": new_uuid(),
            "session_id": s,
            "source": "card",
            "at": AT,
            "tokens": 9,
            "chars": 40,
            "refs": f'["f{f2}", "e{e}", "c{c1}", "t{t}"]',
        },
    )
    assert f3


def tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    return [r[0] for r in rows if r[0] != "sqlite_sequence"]


def dump(conn: sqlite3.Connection) -> dict[str, list[tuple[Any, ...]]]:
    out = {}
    for t in tables(conn):
        if t.startswith(("search_words", "search_trigrams")):
            continue  # the FTS tables; their integrity check covers them
        out[t] = sorted((tuple(r) for r in conn.execute(f"SELECT * FROM {t}")), key=repr)
    return out


def schema(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL")
    return {r[0]: " ".join(r[1].split()) for r in rows}


def fts_ok(conn: sqlite3.Connection) -> None:
    for table in ("search_words", "search_trigrams"):
        conn.execute(f"INSERT INTO {table} ({table}) VALUES ('integrity-check')")


def sequence(conn: sqlite3.Connection) -> dict[str, int]:
    return {r[0]: r[1] for r in conn.execute("SELECT name, seq FROM sqlite_sequence")}


def search_rows(conn: sqlite3.Connection, kind: str, ref: int) -> list[str]:
    rows = conn.execute("SELECT body FROM search_docs WHERE kind = ? AND ref_id = ?", (kind, ref))
    return [r[0] for r in rows]


def hits(conn: sqlite3.Connection, word: str) -> int:
    q = "SELECT count(*) FROM search_words WHERE search_words MATCH ?"
    return int(conn.execute(q, (word,)).fetchone()[0])


@pytest.fixture
def v8(tmp_path: Path) -> sqlite3.Connection:
    return migrated(tmp_path / "memory.db", 8)


# --- data and schema ---


def test_every_row_is_kept(v8: sqlite3.Connection) -> None:
    seed(v8)
    before = dump(v8)
    to_v9(v8)
    assert schema_version(v8) == 9
    assert dump(v8) == before
    assert v8.execute("PRAGMA foreign_key_check").fetchall() == []
    fts_ok(v8)
    assert v8.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert v8.execute("PRAGMA defer_foreign_keys").fetchone()[0] == 0


def test_the_counter_starts_at_each_tables_max_id(v8: sqlite3.Connection) -> None:
    seed(v8)
    to_v9(v8)
    assert sequence(v8) == {
        "facts": 40,
        "episodes": 9,
        "people": 12,
        "tasks": 6,
        "concepts": 19,
        "concept_evidence": 53,
        "concept_relations": 8,
        "domains": 4,
    }


def test_only_the_primary_keys_change(v8: sqlite3.Connection) -> None:
    seed(v8)
    old = schema(v8)
    columns = {t: v8.execute(f"PRAGMA table_xinfo({t})").fetchall() for t in REBUILT}
    to_v9(v8)
    new = schema(v8)
    expected = dict(old)
    for t in REBUILT:
        assert old[t].count("id INTEGER PRIMARY KEY,") == 1
        expected[t] = old[t].replace(
            "id INTEGER PRIMARY KEY,", "id INTEGER PRIMARY KEY AUTOINCREMENT,"
        )
    expected["sqlite_sequence"] = "CREATE TABLE sqlite_sequence(name,seq)"
    assert new == expected
    assert {t: v8.execute(f"PRAGMA table_xinfo({t})").fetchall() for t in REBUILT} == columns
    assert v8.execute("SELECT name FROM sqlite_temp_master").fetchall() == []


def test_fresh_matches_migrated(tmp_path: Path, v8: sqlite3.Connection) -> None:
    # Both run the same 0009 DDL, so this only guards against order effects; the v8 comparison
    # above is the real check.
    to_v9(v8)
    assert schema(v8) == schema(migrated(tmp_path / "fresh.db", 9))


def test_an_empty_database(v8: sqlite3.Connection) -> None:
    to_v9(v8)
    assert sequence(v8) == dict.fromkeys(REBUILT, 0)  # next id is 1
    assert insert(v8, "domains", base(name="first")) == 1


# --- no reuse ---


@pytest.mark.parametrize("table", REBUILT)
def test_a_deleted_newest_id_is_not_handed_out_again(v8: sqlite3.Connection, table: str) -> None:
    to_v9(v8)
    ps = parents(v8)
    insert(v8, table, row(v8, table, ps))
    newest = insert(v8, table, row(v8, table, ps))
    v8.execute(f"DELETE FROM {table} WHERE id = ?", (newest,))
    assert insert(v8, table, row(v8, table, ps)) > newest


def test_control_v8_reuses_a_deleted_newest_id(v8: sqlite3.Connection) -> None:
    ps = parents(v8)
    newest = insert(v8, "facts", row(v8, "facts", ps))
    v8.execute("DELETE FROM facts WHERE id = ?", (newest,))
    assert insert(v8, "facts", row(v8, "facts", ps)) == newest  # the test can fail


def test_known_limit_an_id_forgotten_before_0009_can_return(v8: sqlite3.Connection) -> None:
    # 0009 seeds from the ids still present: one deleted on v8 while it was the max is gone
    # without a trace, so it can be handed out once more (documented in 0009's header).
    ps = parents(v8)
    for _ in range(3):
        last = insert(v8, "facts", row(v8, "facts", ps))
    v8.execute("DELETE FROM facts WHERE id = ?", (last,))
    to_v9(v8)
    assert insert(v8, "facts", row(v8, "facts", ps)) == last


def test_forget_then_remember(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "memory.db")
    mem = Memory(conn, CLOCK, UTC)
    stated = Provenance(Source.STATED)
    mem.add_fact("uses uv", Category.TOOLING, confidence=0.9, provenance=stated)
    f2 = mem.add_fact("uses ruff", Category.TOOLING, confidence=0.9, provenance=stated).fact.id
    delete(conn, removal_set(conn, f"f{f2}", transcripts=tmp_path / "t"), clock=CLOCK)
    f3 = mem.add_fact("uses mypy", Category.TOOLING, confidence=0.9, provenance=stated).fact.id
    assert f3 == f2 + 1
    with pytest.raises(RecordNotFound):
        mem.fact(f2)


# --- the triggers came back once ---


def test_search_triggers_work_after_the_rebuild(v8: sqlite3.Connection) -> None:
    seed(v8)
    to_v9(v8)
    for kind, ref in (("fact", 31), ("concept", 15)):
        assert len(search_rows(v8, kind, ref)) == 1
    f = insert(v8, "facts", base(text="zqxalpha", category="other", confidence=0.5))
    assert search_rows(v8, "fact", f) == ["zqxalpha"]
    v8.execute("UPDATE facts SET confidence = 0.6 WHERE id = ?", (f,))  # not indexed
    assert search_rows(v8, "fact", f) == ["zqxalpha"]
    v8.execute("UPDATE facts SET text = 'zqxbeta' WHERE id = ?", (f,))
    assert (hits(v8, "zqxalpha"), hits(v8, "zqxbeta")) == (0, 1)
    v8.execute("UPDATE concepts SET name = 'zqxgamma' WHERE id = 18")
    assert search_rows(v8, "concept", 18) == ["zqxgamma"]
    v8.execute("DELETE FROM facts WHERE id = ?", (f,))
    assert search_rows(v8, "fact", f) == []
    assert hits(v8, "zqxbeta") == 0
    fts_ok(v8)
    dupes = (
        "SELECT count(*) FROM (SELECT 1 FROM search_docs GROUP BY kind, ref_id HAVING count(*) > 1)"
    )
    assert v8.execute(dupes).fetchone()[0] == 0


# --- a database that already breaks a reference ---


def test_an_orphan_refuses_the_migration_and_changes_nothing(v8: sqlite3.Connection) -> None:
    seed(v8)
    v8.execute("PRAGMA foreign_keys = OFF")
    insert(v8, "facts", base(id=60, text="orphan", category="other", confidence=0.5, episode_id=99))
    v8.execute("PRAGMA foreign_keys = ON")
    before = dump(v8)
    old = schema(v8)
    with pytest.raises(MigrationError) as err:
        to_v9(v8)
    message = str(err.value)
    assert "0009_no_id_reuse.sql" in message
    assert re.search(r"foreign_key_check", message)
    assert schema_version(v8) == 8
    assert not v8.in_transaction
    assert dump(v8) == before
    assert schema(v8) == old  # no sqlite_sequence, no AUTOINCREMENT
    assert v8.execute("SELECT name FROM sqlite_temp_master").fetchall() == []
    assert v8.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert v8.execute("PRAGMA defer_foreign_keys").fetchone()[0] == 0
