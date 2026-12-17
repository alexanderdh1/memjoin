"""Migration 0003: the search index (`search_docs` + two FTS5 tables), kept in sync by triggers."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
AT = "2026-11-02T12:00:00Z"
FTS = ("search_words", "search_trigrams")


def migrated(path: Path, upto: int = 3) -> sqlite3.Connection:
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


def fact(conn: sqlite3.Connection, text: str, **over: Any) -> int:
    values = {"text": text, "category": "other", "confidence": 0.9, "recorded_at": AT}
    return insert(conn, "facts", **(values | over))


def episode(conn: sqlite3.Connection, title: str = "BSc Biology", **over: Any) -> int:
    return insert(
        conn, "episodes", **({"kind": "education", "title": title, "recorded_at": AT} | over)
    )


def person(conn: sqlite3.Connection, name: str = "Kim", role: str = "lecturer") -> int:
    return insert(conn, "people", name=name, role=role, episode_id=episode(conn), recorded_at=AT)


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


def doc(conn: sqlite3.Connection, kind: str, ref_id: int) -> sqlite3.Row | None:
    row: sqlite3.Row | None = conn.execute(
        "SELECT * FROM search_docs WHERE kind = ? AND ref_id = ?", (kind, ref_id)
    ).fetchone()
    return row


def hits(conn: sqlite3.Connection, table: str, query: str) -> set[tuple[str, int]]:
    rows = conn.execute(
        f"SELECT d.kind, d.ref_id FROM {table} JOIN search_docs d ON d.id = {table}.rowid "
        f"WHERE {table} MATCH ?",
        (query,),
    )
    return {(r[0], r[1]) for r in rows}


def words(conn: sqlite3.Connection, query: str) -> set[tuple[str, int]]:
    return hits(conn, "search_words", query)


def trigrams(conn: sqlite3.Connection, query: str) -> set[tuple[str, int]]:
    return hits(conn, "search_trigrams", query)


def index_ok(conn: sqlite3.Connection) -> None:
    """Both FTS tables agree with `search_docs` (raises SQLITE_CORRUPT_VTAB otherwise)."""
    docs = conn.execute("SELECT count(*) FROM search_docs").fetchone()[0]
    for table in FTS:
        conn.execute(f"INSERT INTO {table} ({table}, rank) VALUES ('integrity-check', 1)")
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == docs


# --- shape ---


def is_fts(name: str) -> bool:
    """FTS5 tables and their shadow tables (`<fts>_data`, `_idx`, `_docsize`, `_config`)."""
    return any(name == t or name.startswith(f"{t}_") for t in FTS)


def test_migrates_to_v3(db: sqlite3.Connection) -> None:
    assert schema_version(db) == 3
    rows = db.execute("SELECT name, strict FROM pragma_table_list WHERE schema = 'main'")
    tables = {r["name"]: r["strict"] for r in rows if not r["name"].startswith("sqlite_")}
    assert set(FTS) <= tables.keys()
    assert all(strict == 1 for name, strict in tables.items() if not is_fts(name))
    columns = {r["name"] for r in db.execute("PRAGMA table_info(episodes)")}
    assert "keywords" in columns


def test_noop_on_second_run(db: sqlite3.Connection) -> None:
    result = migrate(db, packaged_migrations()[:3], backup_dir=None, clock=FixedClock(NOW))
    assert (result.from_version, result.to_version) == (3, 3)


def test_search_docs_constraints(db: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO search_docs (kind, ref_id, body) VALUES ('concept', 1, 'x')")
    f = fact(db, "uses R")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO search_docs (kind, ref_id, body) VALUES ('fact', ?, 'x')", (f,))


# --- upgrade ---


def test_upgrade_backfills_every_kind(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "m.db", upto=2)
    f = fact(conn, "prefers RStudio", key="tooling.editor", keywords="IDE")
    e = episode(conn, "Genetics course")
    p = person(conn, "Niels", "supervisor")
    s = session(conn, "fixed plotting bug")
    session(conn)  # no summary: no doc
    migrate(conn, packaged_migrations()[:3], backup_dir=None, clock=FixedClock(NOW))
    assert schema_version(conn) == 3
    assert conn.execute("SELECT count(*) FROM search_docs").fetchone()[0] == 5  # + p's episode
    assert words(conn, '"ide"') == {("fact", f)}
    assert words(conn, '"genetics"') == {("episode", e)}
    assert words(conn, '"supervisor"') == {("person", p)}
    assert words(conn, '"plotting"') == {("session", s)}
    assert trigrams(conn, '"studi"') == {("fact", f)}
    assert trigrams(conn, '"netic"') == {("episode", e)}
    index_ok(conn)


# --- facts ---


def test_fact_insert_is_indexed_in_both_tables(db: sqlite3.Connection) -> None:
    f = fact(db, "t-test basics", keywords="hypothesis test")
    row = doc(db, "fact", f)
    assert row is not None
    assert (row["body"], row["keywords"]) == ("t-test basics", "hypothesis test")
    assert words(db, '"hypothesis"') == {("fact", f)}
    assert trigrams(db, '"pothe"') == trigrams(db, '"PothE"') == {("fact", f)}
    index_ok(db)


def test_fact_key_is_part_of_the_body(db: sqlite3.Connection) -> None:
    keyed = fact(db, "2nd semester", key="education.semester")
    plain = fact(db, "likes chess")
    assert doc(db, "fact", plain)["body"] == "likes chess"  # type: ignore[index]
    assert words(db, '"education"') == {("fact", keyed)}
    assert words(db, '"semester"') == {("fact", keyed)}


@pytest.mark.parametrize(
    ("change", "gone", "found"),
    [
        ({"text": "uses Python", "keywords": "programming"}, '"stats"', '"programming"'),
        ({"keywords": "programming"}, '"stats"', '"programming"'),
        ({"text": "uses Python"}, '"rlang"', '"python"'),
        ({"key": "tooling.ide"}, '"language"', '"ide"'),
    ],
)
def test_fact_update_reindexes(
    db: sqlite3.Connection, change: dict[str, str], gone: str, found: str
) -> None:
    f = fact(db, "uses rlang", key="tooling.language", keywords="stats")
    doc_id = doc(db, "fact", f)["id"]  # type: ignore[index]
    sets = ", ".join(f"{col} = ?" for col in change)
    db.execute(f"UPDATE facts SET {sets} WHERE id = ?", [*change.values(), f])
    assert words(db, gone) == set()
    assert words(db, found) == {("fact", f)}
    assert doc(db, "fact", f)["id"] == doc_id  # type: ignore[index]
    index_ok(db)


def test_status_and_period_changes_leave_the_doc_alone(db: sqlite3.Connection) -> None:
    f = fact(db, "lives in Berlin")
    before = tuple(doc(db, "fact", f))  # type: ignore[arg-type]
    db.execute(
        "UPDATE facts SET record_status = 'retracted', valid_to = '2026-11-01', "
        "confidence = 0.5 WHERE id = ?",
        (f,),
    )
    assert tuple(doc(db, "fact", f)) == before  # type: ignore[arg-type]
    assert words(db, '"berlin"') == {("fact", f)}  # every record stays indexed
    index_ok(db)


# --- episodes, people, sessions ---


def test_episode_keywords_and_title(db: sqlite3.Connection) -> None:
    e = episode(db, "Statistics course", keywords="Statistik")
    assert db.execute("SELECT keywords FROM episodes WHERE id = ?", (e,)).fetchone()[0] == (
        "Statistik"
    )
    assert words(db, '"statistik"') == {("episode", e)}
    db.execute("UPDATE episodes SET title = 'Probability course' WHERE id = ?", (e,))
    assert words(db, '"statistics"') == set()
    assert words(db, '"probability"') == {("episode", e)}
    db.execute("UPDATE episodes SET valid_to = '2026-11-01' WHERE id = ?", (e,))
    index_ok(db)


def test_person_update_reindexes(db: sqlite3.Connection) -> None:
    p = person(db, "Kim", "lecturer")
    db.execute("UPDATE people SET role = 'supervisor' WHERE id = ?", (p,))
    assert words(db, '"lecturer"') == set()
    assert words(db, '"supervisor"') == {("person", p)}
    assert words(db, '"kim"') == {("person", p)}
    index_ok(db)


def test_session_summary_life_cycle(db: sqlite3.Connection) -> None:
    s = session(db)
    assert doc(db, "session", s) is None
    db.execute("UPDATE sessions SET summary = 'wrote CSV export' WHERE id = ?", (s,))
    assert words(db, '"export"') == {("session", s)}
    doc_id = doc(db, "session", s)["id"]  # type: ignore[index]
    db.execute("UPDATE sessions SET status = 'pending', read_upto = 3 WHERE id = ?", (s,))
    assert doc(db, "session", s)["id"] == doc_id  # type: ignore[index]
    db.execute("UPDATE sessions SET summary = 'wrote JSON import' WHERE id = ?", (s,))
    assert words(db, '"export"') == set()
    assert words(db, '"json"') == {("session", s)}
    index_ok(db)
    db.execute("UPDATE sessions SET summary = NULL WHERE id = ?", (s,))
    assert doc(db, "session", s) is None
    assert words(db, '"json"') == set()
    index_ok(db)


# --- deletes (the later `forget`) ---


@pytest.mark.parametrize("kind", ["fact", "episode", "person", "session"])
def test_delete_removes_the_doc(db: sqlite3.Connection, kind: str) -> None:
    make = {
        "fact": lambda: fact(db, "zebra fact"),
        "episode": lambda: episode(db, "zebra episode"),
        "person": lambda: person(db, "Zebra", "tutor"),
        "session": lambda: session(db, "zebra session"),
    }
    ref = make[kind]()
    table = {"fact": "facts", "episode": "episodes", "person": "people", "session": "sessions"}
    db.execute(f"DELETE FROM {table[kind]} WHERE id = ?", (ref,))
    assert doc(db, kind, ref) is None
    assert words(db, '"zebra"') == set()
    index_ok(db)


def test_delete_then_insert_reuses_rowid_safely(db: sqlite3.Connection) -> None:
    old = fact(db, "old walrus")
    db.execute("DELETE FROM facts WHERE id = ?", (old,))
    new = fact(db, "new narwhal")
    assert words(db, '"walrus"') == set()
    assert words(db, '"narwhal"') == {("fact", new)}
    index_ok(db)


# --- tokenizers ---


def test_danish_words_and_compounds(db: sqlite3.Connection) -> None:
    city = fact(db, "bor i København")
    compound = fact(db, "læser sandsynlighedsregning")
    assert words(db, '"københavn"') == words(db, '"KØBENHAVN"') == {("fact", city)}
    assert words(db, '"kobenhavn"') == set()  # remove_diacritics 0
    assert words(db, '"sandsynlighed"') == set()  # no stemmer: the trigram table finds it
    assert trigrams(db, '"sandsynlighed"') == {("fact", compound)}


def test_trigram_query_under_three_chars_matches_nothing(db: sqlite3.Connection) -> None:
    fact(db, "uses R daily")
    assert trigrams(db, '"us"') == set()
