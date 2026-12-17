"""`forget`'s removal set 2: concepts, evidence, relations, tasks, domains, and the registries
that make a new migration fail until forget knows its references and text (slice 6 cycle 9)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core import forget
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.errors import InvalidOperation
from memjoin.core.forget import removal_set
from memjoin.core.ids import new_uuid
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
STATED = Provenance(Source.STATED)


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, FixedClock(NOW))


@pytest.fixture
def tdir(tmp_path: Path) -> Path:
    return tmp_path / "transcripts"


def session(conn: sqlite3.Connection, ext: str) -> int:
    return (
        Sessions(conn, FixedClock(NOW))
        .start(ext, cwd="/w", transcript_src=None, source=StartSource.STARTUP)
        .id
    )


def piece(kn: Knowledge, concept: int, note: str, prov: Provenance = STATED) -> int:
    return kn.add_evidence(
        concept, "said", "heard_of", note=note, writer="main", provenance=prov
    ).id


def test_a_concept_takes_its_merge_tree_evidence_and_relations(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    d = kn.find_or_add_domain("statistics", provenance=STATED)
    s1, s2 = session(conn, "a"), session(conn, "b")
    old = kn.find_or_add_concept("welch two sample test", d.id, provenance=STATED)
    head = kn.find_or_add_concept(
        "t-test", d.id, provenance=STATED, aliases=["student test of means"]
    )
    other = kn.find_or_add_concept("hypothesis testing", d.id, provenance=STATED)
    keep = kn.find_or_add_concept("anova", d.id, provenance=STATED)
    first = piece(
        kn,
        old.id,
        "knows the welch variant",
        Provenance(Source.STATED, session_id=s1, excerpt="I use the Welch test a lot"),
    )
    replaced = kn.replace_evidence(
        first,
        "understands",
        note="better",
        writer="main",
        provenance=STATED,
        reason=lambda _: "wrong",
    )
    out_rel = kn.relate(head.id, "requires", other.id, source="stated", provenance=STATED)
    in_rel = kn.relate(other.id, "related_to", old.id, source="stated", provenance=STATED)
    conn.execute("UPDATE concept_relations SET session_id = ? WHERE id = ?", (s2, in_rel.id))
    unrelated = kn.relate(other.id, "related_to", keep.id, source="stated", provenance=STATED)
    kn.merge(old.id, head.id, provenance=STATED)
    for ref in (f"c{old.id}", f"c{head.id}"):
        got = removal_set(conn, ref, transcripts=tdir)
        assert got.concepts == {old.id, head.id}
        assert got.evidence == {first, replaced.id}
        assert got.relations == {out_rel.id, in_rel.id}
        assert unrelated.id not in got.relations
        assert got.recompute == frozenset()
        assert {s1, s2} <= got.source_sessions
    got = removal_set(conn, f"c{old.id}", transcripts=tdir)
    assert "I use the Welch test a lot" in got.texts
    assert "student test of means" in got.texts
    assert "welch two sample test" in got.texts
    assert "knows the welch variant" not in got.texts  # notes are model-written
    assert got.unscannable == 1  # "t-test"
    assert any(f"c{old.id} was merged into c{head.id}" in line for line in got.display)


def test_evidence_takes_its_replacement_chain_and_recomputes_the_head(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    d = kn.find_or_add_domain("statistics", provenance=STATED)
    old = kn.find_or_add_concept("pvalues", d.id, provenance=STATED)
    head = kn.find_or_add_concept("p-values", d.id, provenance=STATED)
    first = piece(kn, old.id, "said it is a probability")
    kn.merge(old.id, head.id, provenance=STATED)
    second = kn.replace_evidence(
        first,
        "understands",
        note="explained",
        writer="main",
        provenance=STATED,
        reason=lambda _: "x",
    )
    other = piece(kn, head.id, "used it in a report")
    got = removal_set(conn, f"v{second.id}", transcripts=tdir)
    assert got.evidence == {first, second.id}
    assert other not in got.evidence
    assert got.recompute == {head.id}
    assert got.concepts == frozenset()


def test_a_relation_alone(conn: sqlite3.Connection, kn: Knowledge, tdir: Path) -> None:
    d = kn.find_or_add_domain("statistics", provenance=STATED)
    a = kn.find_or_add_concept("t-test", d.id, provenance=STATED)
    b = kn.find_or_add_concept("variance", d.id, provenance=STATED)
    rel = kn.relate(a.id, "requires", b.id, source="stated", provenance=STATED)
    got = removal_set(conn, f"l{rel.id}", transcripts=tdir)
    assert got.relations == {rel.id}
    assert got.concepts == frozenset()
    assert got.display == (f"l{rel.id} c{a.id} requires c{b.id}",)


def add_task(conn: sqlite3.Connection, title: str, **kw: object) -> int:
    values = {
        "uuid": new_uuid(),
        "title": title,
        "kind": "feature",
        "mode": "build",
        "status": "done",
        "started_at": format_instant(NOW),
        "ended_at": format_instant(NOW),
        "recorded_at": format_instant(NOW),
    } | kw
    cur = conn.execute(
        f"INSERT INTO tasks ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_a_task_takes_its_spans_and_events(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, "a")
    t = add_task(conn, "CSV export for the plot app")
    for _ in range(2):
        conn.execute(
            "INSERT INTO task_spans (task_id, session_id, started_at, ended_at) "
            "VALUES (?, ?, ?, ?)",
            (t, s, format_instant(NOW), format_instant(NOW)),
        )
    conn.execute(
        "INSERT INTO record_events (uuid, task_id, action, source, session_id, recorded_at) "
        "VALUES (?, ?, 'created', 'stated', ?, ?)",
        (new_uuid(), t, s, format_instant(NOW)),
    )
    got = removal_set(conn, f"t{t}", transcripts=tdir)
    assert got.tasks == {t}
    assert got.texts == ("CSV export for the plot app",)
    assert got.source_sessions == {s}
    assert len(got.events) == 1
    assert got.display == (f"t{t} CSV export for the plot app", "2 time spans of the tasks")
    assert got.recompute == frozenset()


def test_a_used_domain_is_refused_whatever_uses_it(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    mem = Memory(conn, FixedClock(NOW), UTC)
    d = kn.find_or_add_domain("statistics", provenance=STATED)
    c = kn.find_or_add_concept("t-test", d.id, provenance=STATED)
    kn.retract_concept(c.id, "not a concept", provenance=STATED)
    f = mem.add_fact(
        "prefers examples first",
        Category.LEARNING,
        provenance=STATED,
        confidence=0.9,
        key="learning.order",
        domain_id=d.id,
    ).fact.id
    newer = mem.correct_fact(f, provenance=STATED, reason="x", domain_id=None)
    t = add_task(conn, "Exercise set 3", domain_id=d.id)
    for with_dependents in (False, True):
        with pytest.raises(InvalidOperation) as refused:
            removal_set(conn, f"d{d.id}", transcripts=tdir, with_dependents=with_dependents)
        assert str(refused.value) == (
            f"d{d.id} is still used by c{c.id}, f{newer.id}, t{t}; forget these first"
        )


def test_an_unused_domain_takes_its_versions(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    old = kn.find_or_add_domain("stats", provenance=STATED)
    conn.execute(
        "INSERT INTO domains (uuid, name, recorded_at) VALUES (?, 'statistics', ?)",
        (new_uuid(), format_instant(NOW)),
    )
    new_id = conn.execute("SELECT id FROM domains WHERE name = 'statistics'").fetchone()[0]
    conn.execute(
        "UPDATE domains SET record_status = 'corrected', corrected_by = ? WHERE id = ?",
        (new_id, old.id),
    )
    got = removal_set(conn, f"d{old.id}", transcripts=tdir)
    assert got.domains == {old.id, new_id}
    assert got.unscannable == 2


def test_it_only_reads(conn: sqlite3.Connection, kn: Knowledge, tdir: Path) -> None:
    d = kn.find_or_add_domain("statistics", provenance=STATED)
    c = kn.find_or_add_concept("t-test", d.id, provenance=STATED)
    before = conn.total_changes
    removal_set(conn, f"c{c.id}", transcripts=tdir)
    assert conn.total_changes == before
    assert not conn.in_transaction


# --- registries -----------------------------------------------------------------------------


def tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    return [r[0] for r in rows]


def is_fts(name: str) -> bool:
    return name.startswith(("search_words", "search_trigrams"))


def test_every_reference_into_a_forgettable_table_is_handled(conn: sqlite3.Connection) -> None:
    found = set()
    for table in tables(conn):
        for fk in conn.execute(f"PRAGMA foreign_key_list({table})"):
            if fk[2] in forget.FORGETTABLE:
                found.add((table, fk[3]))
    assert found == set(forget.REFERENCES)


def test_every_text_column_is_classified(conn: sqlite3.Connection) -> None:
    unclassified = []
    known = set(forget.TEXT_COLUMNS)
    for table in tables(conn):
        if is_fts(table) or table in forget.FORGETTABLE:
            continue
        for column in conn.execute(f"PRAGMA table_info({table})"):
            if column[2].upper() == "TEXT" and (table, column[1]) not in known:
                unclassified.append((table, column[1]))
    assert unclassified == []
    stale = [
        key
        for key in known
        if key[0] not in tables(conn)
        or key[1] not in {c[1] for c in conn.execute(f"PRAGMA table_info({key[0]})")}
    ]
    assert stale == []


def test_the_registries_skip_what_an_old_backup_lacks(tmp_path: Path) -> None:
    old = connect(tmp_path / "old.db")
    migrate(old, packaged_migrations()[:4], backup_dir=None, clock=FixedClock(NOW))
    present = set(tables(old))
    usable = [key for key in forget.REFERENCES if key[0] in present]
    assert ("task_spans", "task_id") not in usable
    assert ("facts", "corrected_by") in usable


def test_every_record_kind_is_handled_or_refused(conn: sqlite3.Connection, tdir: Path) -> None:
    from memjoin.core.errors import RecordNotFound
    from memjoin.core.ids import RecordKind, display_id

    for kind in RecordKind:
        with pytest.raises((InvalidOperation, RecordNotFound)):
            removal_set(conn, display_id(kind, 999), transcripts=tdir)
