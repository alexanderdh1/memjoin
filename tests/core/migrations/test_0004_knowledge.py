"""Migration 0004: domains, concepts, evidence, relations; facts.domain_id; widened
`record_events` and `search_docs` (rebuilt with the same ids)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

NOW = datetime(2026, 11, 3, 12, tzinfo=UTC)
AT = "2026-11-03T12:00:00Z"
FTS = ("search_words", "search_trigrams")
NEW_TABLES = {"domains", "concepts", "concept_evidence", "concept_relations"}


def migrated(path: Path, upto: int = 4) -> sqlite3.Connection:
    conn = connect(path)
    migrate(conn, packaged_migrations()[:upto], backup_dir=None, clock=FixedClock(NOW))
    return conn


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return migrated(tmp_path / "memory.db")


def insert(conn: sqlite3.Connection, table: str, **values: Any) -> int:
    values.setdefault("uuid", new_uuid())
    cols = ", ".join(values)
    cur = conn.execute(
        f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def fact(conn: sqlite3.Connection, text: str = "uses R", **over: Any) -> int:
    values = {"text": text, "category": "other", "confidence": 0.9, "recorded_at": AT}
    return insert(conn, "facts", **(values | over))


def episode(conn: sqlite3.Connection, title: str = "BSc Biology") -> int:
    return insert(conn, "episodes", kind="education", title=title, recorded_at=AT)


def person(conn: sqlite3.Connection) -> int:
    return insert(
        conn, "people", name="Kim", role="lecturer", episode_id=episode(conn), recorded_at=AT
    )


def session(conn: sqlite3.Connection, summary: str | None = None) -> int:
    return insert(
        conn,
        "sessions",
        ext_id=new_uuid(),
        client="claude-code",
        cwd="/x",
        started_at=AT,
        summary=summary,
    )


def run(conn: sqlite3.Connection) -> int:
    return insert(conn, "consolidation_runs", started_at=AT, provider="cc-skill")


def event(conn: sqlite3.Connection, **target: Any) -> int:
    values = {"action": "created", "source": "observed", "recorded_at": AT}
    return insert(conn, "record_events", **(values | target))


def domain(conn: sqlite3.Connection, name: str = "statistics", **over: Any) -> int:
    return insert(conn, "domains", **({"name": name, "recorded_at": AT} | over))


def concept(conn: sqlite3.Connection, name: str = "t-test", **over: Any) -> int:
    if "domain_id" not in over:
        over["domain_id"] = domain(conn, f"d-{new_uuid()[-12:]}")
    return insert(conn, "concepts", **({"name": name, "recorded_at": AT} | over))


def evidence(conn: sqlite3.Connection, concept_id: int, **over: Any) -> int:
    values = {
        "concept_id": concept_id,
        "kind": "shown",
        "level": "can_apply",
        "writer": "consolidator",
        "note": "wrote a Welch t-test in R",
        "recorded_at": AT,
    }
    return insert(conn, "concept_evidence", **(values | over))


def relation(conn: sqlite3.Connection, a: int, b: int, **over: Any) -> int:
    values = {"from_id": a, "to_id": b, "kind": "requires", "source": "model", "recorded_at": AT}
    return insert(conn, "concept_relations", **(values | over))


def doc(conn: sqlite3.Connection, kind: str, ref_id: int) -> sqlite3.Row | None:
    row: sqlite3.Row | None = conn.execute(
        "SELECT * FROM search_docs WHERE kind = ? AND ref_id = ?", (kind, ref_id)
    ).fetchone()
    return row


def words(conn: sqlite3.Connection, query: str) -> set[tuple[str, int]]:
    rows = conn.execute(
        "SELECT d.kind, d.ref_id FROM search_words JOIN search_docs d "
        "ON d.id = search_words.rowid WHERE search_words MATCH ?",
        (query,),
    )
    return {(r[0], r[1]) for r in rows}


def healthy(conn: sqlite3.Connection) -> None:
    """FTS agrees with search_docs; SQLite integrity and foreign keys hold."""
    docs = conn.execute("SELECT count(*) FROM search_docs").fetchone()[0]
    for table in FTS:
        conn.execute(f"INSERT INTO {table} ({table}, rank) VALUES ('integrity-check', 1)")
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == docs
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def schema_names(conn: sqlite3.Connection, kind: str) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_schema WHERE type = ? AND name NOT LIKE 'sqlite_%'", (kind,)
    )
    return {r[0] for r in rows}


# --- shape ---


def test_migrates_to_v4(db: sqlite3.Connection) -> None:
    assert schema_version(db) == 4
    rows = db.execute("SELECT name, strict FROM pragma_table_list WHERE schema = 'main'")
    tables = {r["name"]: r["strict"] for r in rows}
    assert tables.keys() >= NEW_TABLES
    assert all(tables[t] == 1 for t in NEW_TABLES | {"record_events", "search_docs"})
    assert "domain_id" in {r["name"] for r in db.execute("PRAGMA table_info(facts)")}
    healthy(db)


def test_noop_on_second_run(db: sqlite3.Connection) -> None:
    result = migrate(db, packaged_migrations()[:4], backup_dir=None, clock=FixedClock(NOW))
    assert (result.from_version, result.to_version) == (4, 4)


def test_no_index_or_trigger_lost(tmp_path: Path) -> None:
    v3 = migrated(tmp_path / "a.db", upto=3)
    v4 = migrated(tmp_path / "b.db")
    for kind in ("index", "trigger"):
        assert schema_names(v3, kind) <= schema_names(v4, kind)
    assert {"record_events_run", "facts_open_key_slot", "search_docs_ai"} <= schema_names(
        v4, "index"
    ) | schema_names(v4, "trigger")


# --- upgrade from v3 ---


def test_upgrade_keeps_ids_rows_and_search(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "m.db", upto=3)
    f = fact(conn, "prefers RStudio", key="tooling.editor")
    s = session(conn, "fixed plotting bug")
    r = run(conn)
    event(conn, fact_id=f, session_id=s, run_id=r, excerpt="said so")
    event(conn, fact_id=f, action="retracted", reason="joke", source="stated")
    docs_before = conn.execute("SELECT * FROM search_docs ORDER BY id").fetchall()
    events_before = conn.execute("SELECT * FROM record_events ORDER BY id").fetchall()
    max_event = max(e["id"] for e in events_before)

    migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))

    assert [tuple(r) for r in conn.execute("SELECT * FROM search_docs ORDER BY id")] == [
        tuple(r) for r in docs_before
    ]
    after = conn.execute("SELECT * FROM record_events ORDER BY id").fetchall()
    assert [tuple(r)[:12] for r in after] == [tuple(r) for r in events_before]
    assert all(r["concept_id"] is None for r in after)
    assert words(conn, "RStudio") == {("fact", f)}
    assert words(conn, "plotting") == {("session", s)}
    healthy(conn)
    assert event(conn, fact_id=f, action="confirmed") > max_event


def test_old_triggers_still_feed_search_after_rebuild(db: sqlite3.Connection) -> None:
    f = fact(db, "plays chess")
    e = episode(db, "Genetics course")
    p = person(db)
    s = session(db)
    db.execute("UPDATE sessions SET summary = 'CSV export in R' WHERE id = ?", (s,))
    assert words(db, "chess") == {("fact", f)}
    assert ("episode", e) in words(db, "Genetics")
    assert words(db, "lecturer") == {("person", p)}
    assert words(db, "CSV") == {("session", s)}
    healthy(db)


# --- domains and concepts ---


def test_round_trip(db: sqlite3.Connection) -> None:
    d = domain(db, keywords="stats")
    c = concept(
        db,
        aliases='["student\'s t-test", "t-prøve"]',
        domain_id=d,
        level="can_apply",
        confidence=0.5,
        last_evidence_at=AT,
    )
    other = concept(db, "standard deviation", domain_id=d)
    s, r = session(db), run(db)
    ev = evidence(db, c, independence="hinted", session_id=s, run_id=r, level_after="can_apply")
    rel = relation(db, c, other, session_id=s, run_id=r)
    row = db.execute("SELECT * FROM concepts WHERE id = ?", (c,)).fetchone()
    assert (row["name"], row["domain_id"], row["level"], row["confidence"]) == (
        "t-test",
        d,
        "can_apply",
        0.5,
    )
    e = db.execute("SELECT * FROM concept_evidence WHERE id = ?", (ev,)).fetchone()
    assert (e["independence"], e["writer"], e["level_after"], e["record_status"]) == (
        "hinted",
        "consolidator",
        "can_apply",
        "current",
    )
    rr = db.execute("SELECT * FROM concept_relations WHERE id = ?", (rel,)).fetchone()
    assert (rr["from_id"], rr["to_id"], rr["kind"], rr["source"]) == (c, other, "requires", "model")
    healthy(db)


@pytest.mark.parametrize("name", ["Statistics", " stats", "stats ", ""])
def test_domain_name_must_be_normalised(db: sqlite3.Connection, name: str) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        domain(db, name)


def test_one_current_domain_per_name(db: sqlite3.Connection) -> None:
    old = domain(db, "stats")
    with pytest.raises(sqlite3.IntegrityError):
        domain(db, "stats")
    new = domain(db, "statistics")
    db.execute(
        "UPDATE domains SET record_status = 'corrected', corrected_by = ? WHERE id = ?", (new, old)
    )
    domain(db, "stats")


def test_concept_names_unique_per_domain_among_current(db: sqlite3.Connection) -> None:
    d1, d2 = domain(db, "statistics"), domain(db, "r")
    first = concept(db, "t-test", domain_id=d1)
    with pytest.raises(sqlite3.IntegrityError):
        concept(db, "t-test", domain_id=d1)
    with pytest.raises(sqlite3.IntegrityError):
        concept(db, "T-test", domain_id=d1)
    concept(db, "t-test", domain_id=d2)
    keeper = concept(db, "welch t-test", domain_id=d1)
    db.execute(
        "UPDATE concepts SET record_status = 'corrected', corrected_by = ? WHERE id = ?",
        (keeper, first),
    )
    concept(db, "t-test", domain_id=d1)


@pytest.mark.parametrize("aliases", ["not json", "{}", '"x"'])
def test_aliases_must_be_a_json_array(db: sqlite3.Connection, aliases: str) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        concept(db, aliases=aliases)


@pytest.mark.parametrize(
    "over",
    [
        {"level": "can_apply"},
        {"confidence": 0.5},
        {"level": "x", "confidence": 0.5},
        {"level": "can_apply", "confidence": 1.1},
    ],
)
def test_concept_cache_shape(db: sqlite3.Connection, over: dict[str, Any]) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        concept(db, **over)


def test_a_domain_with_concepts_cannot_be_deleted(db: sqlite3.Connection) -> None:
    d = domain(db)
    concept(db, domain_id=d)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM domains WHERE id = ?", (d,))


def test_missing_domain_is_refused(db: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        concept(db, domain_id=999)


# --- evidence ---


@pytest.mark.parametrize(
    "over",
    [
        {"kind": "misconception", "level": "understands"},
        {"kind": "said", "level": None},
        {"kind": "shown", "level": None},
        {"kind": "guessed"},
        {"independence": "mostly"},
        {"note": "x" * 201},
        {"note": ""},
        {"writer": ""},
        {"kind": "said", "level": "heard_of", "resolved_at": AT},
        {"level_after": "expert"},
        {"record_status": "corrected"},
    ],
)
def test_evidence_shape_is_checked(db: sqlite3.Connection, over: dict[str, Any]) -> None:
    c = concept(db)
    with pytest.raises(sqlite3.IntegrityError):
        evidence(db, c, **over)


def test_misconception_shape(db: sqlite3.Connection) -> None:
    c = concept(db)
    m = evidence(
        db,
        c,
        kind="misconception",
        level=None,
        note="p-value = P(H0 true)",
        level_after="understands",
    )
    db.execute("UPDATE concept_evidence SET resolved_at = ? WHERE id = ?", (AT, m))
    row = db.execute("SELECT independence FROM concept_evidence WHERE id = ?", (m,)).fetchone()
    assert row[0] == "unaided"


def test_evidence_on_a_retracted_concept_is_kept(db: sqlite3.Connection) -> None:
    c = concept(db)
    ev = evidence(db, c)
    db.execute("UPDATE concepts SET record_status = 'retracted' WHERE id = ?", (c,))
    db.execute("UPDATE concept_evidence SET record_status = 'retracted' WHERE id = ?", (ev,))
    healthy(db)


# --- relations ---


def test_relation_rules(db: sqlite3.Connection) -> None:
    d = domain(db)
    a, b = concept(db, "t-test", domain_id=d), concept(db, "standard deviation", domain_id=d)
    with pytest.raises(sqlite3.IntegrityError):
        relation(db, a, a)
    first = relation(db, a, b)
    with pytest.raises(sqlite3.IntegrityError):
        relation(db, a, b)
    relation(db, a, b, kind="related_to")
    db.execute("UPDATE concept_relations SET record_status = 'retracted' WHERE id = ?", (first,))
    relation(db, a, b)
    for over in ({"kind": "is_a"}, {"source": "web"}):
        with pytest.raises(sqlite3.IntegrityError):
            relation(db, b, a, **over)


# --- facts.domain_id and the key slot ---


def test_only_learning_facts_take_a_domain(db: sqlite3.Connection) -> None:
    d = domain(db)
    fact(db, "detailed in statistics", category="learning", domain_id=d)
    with pytest.raises(sqlite3.IntegrityError):
        fact(db, "bullet lists", category="preference", domain_id=d)
    with pytest.raises(sqlite3.IntegrityError):
        fact(db, "x", category="learning", domain_id=999)


def test_key_slot_is_per_domain(db: sqlite3.Connection) -> None:
    d1, d2 = domain(db, "statistics"), domain(db, "genetics")
    learning = {"category": "learning", "key": "learning.depth"}
    fact(db, "short", **learning)
    first = fact(db, "detailed", domain_id=d1, **learning)
    fact(db, "detailed", domain_id=d2, **learning)
    with pytest.raises(sqlite3.IntegrityError):
        fact(db, "short", domain_id=d1, **learning)
    db.execute("UPDATE facts SET valid_to = '2026-11-03' WHERE id = ?", (first,))
    fact(db, "short", domain_id=d1, **learning)


def test_key_slot_still_per_episode_and_frees_on_correction(db: sqlite3.Connection) -> None:
    e1, e2 = episode(db), episode(db, "Genetics")
    slot = {"category": "situation", "key": "education.semester"}
    first = fact(db, "2nd", episode_id=e1, **slot)
    fact(db, "1st", episode_id=e2, **slot)
    with pytest.raises(sqlite3.IntegrityError):
        fact(db, "3rd", episode_id=e1, **slot)
    keeper = fact(db, "2nd sem", category="other")
    db.execute(
        "UPDATE facts SET record_status = 'corrected', corrected_by = ? WHERE id = ?",
        (keeper, first),
    )
    fact(db, "3rd", episode_id=e1, **slot)


# --- record_events ---


def test_record_events_take_every_kind_exactly_once(db: sqlite3.Connection) -> None:
    d = domain(db)
    c = concept(db, domain_id=d)
    other = concept(db, "variance", domain_id=d)
    ev = evidence(db, c)
    rel = relation(db, c, other)
    for target in ({"domain_id": d}, {"concept_id": c}, {"evidence_id": ev}, {"relation_id": rel}):
        event(db, **target)
    with pytest.raises(sqlite3.IntegrityError):
        event(db, concept_id=c, fact_id=fact(db))
    with pytest.raises(sqlite3.IntegrityError):
        event(db)


def test_retracting_evidence_needs_a_reason(db: sqlite3.Connection) -> None:
    ev = evidence(db, concept(db))
    with pytest.raises(sqlite3.IntegrityError):
        event(db, evidence_id=ev, action="retracted")
    event(db, evidence_id=ev, action="retracted", reason="run r7 reverted")


# --- search ---


def test_domains_and_concepts_are_searchable(db: sqlite3.Connection) -> None:
    d = domain(db, "statistics", keywords="hypothesis testing")
    c = concept(
        db, "t-test", domain_id=d, aliases='["welch test", "t-prøve"]', keywords="compare means"
    )
    assert words(db, "statistics") == {("domain", d)}
    assert words(db, "hypothesis") == {("domain", d)}
    assert words(db, "welch") == {("concept", c)}
    assert words(db, '"t-prøve"') == {("concept", c)}
    assert words(db, "means") == {("concept", c)}
    healthy(db)


def test_concept_doc_follows_edits_but_not_status(db: sqlite3.Connection) -> None:
    d = domain(db)
    c = concept(db, "pca", domain_id=d)
    db.execute(
        "UPDATE concepts SET aliases = '[\"principal component analysis\"]', keywords = 'dims' "
        "WHERE id = ?",
        (c,),
    )
    assert words(db, "principal") == {("concept", c)}
    assert words(db, "dims") == {("concept", c)}
    before = tuple(doc(db, "concept", c) or ())
    keeper = concept(db, "principal component analysis", domain_id=d)
    db.execute(
        "UPDATE concepts SET record_status = 'corrected', corrected_by = ?, level = 'heard_of', "
        "confidence = 0.3 WHERE id = ?",
        (keeper, c),
    )
    assert tuple(doc(db, "concept", c) or ()) == before
    db.execute("UPDATE domains SET name = 'stats' WHERE id = ?", (d,))
    assert words(db, "stats") == {("domain", d)}
    healthy(db)
