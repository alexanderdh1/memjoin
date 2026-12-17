"""`forget s41 --with-dependents`: the session and the records learned only from it (owner,
2026-11-18, use-case brainstorm finding 3: someone else used the machine). A record goes when
every event of its chain came from that session; another session or an in-chat write (no
session) keeps it. Tasks and domains never go."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation
from memjoin.core.forget import RemovalSet, delete, removal_set, removed_refs
from memjoin.core.ids import RecordKind
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
CLOCK = FixedClock(NOW)
IN_CHAT = Provenance(Source.STATED)  # `remember` / `fix`: no session


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, CLOCK, UTC)


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, CLOCK)


@pytest.fixture
def tdir(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


def session(conn: sqlite3.Connection, ext: str) -> int:
    sid = (
        Sessions(conn, CLOCK)
        .start(ext, cwd="/w", transcript_src=None, source=StartSource.STARTUP)
        .id
    )
    conn.execute(
        "UPDATE sessions SET status = 'done', ended_at = started_at, summary = ? WHERE id = ?",
        (f"summary of {ext}: plot app work", sid),
    )
    return sid


def said(sid: int, excerpt: str = "something the user said") -> Provenance:
    return Provenance(Source.STATED, session_id=sid, excerpt=excerpt)


def fact(mem: Memory, text: str, prov: Provenance, **kw: object) -> int:
    return mem.add_fact(
        text,
        Category.TOOLING,
        provenance=prov,
        confidence=0.9,
        **kw,  # type: ignore[arg-type]
    ).fact.id


def learned(conn: sqlite3.Connection, sid: int, tdir: Path) -> RemovalSet:
    return removal_set(conn, f"s{sid}", transcripts=tdir, with_dependents=True)


# --- facts and people ---------------------------------------------------------------------


def test_a_fact_only_from_the_session_goes_with_it(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    mine = fact(mem, "uses VS Code", said(s41, "I code in VS Code"))
    other = fact(mem, "uses git daily", said(s30))
    got = learned(conn, s41, tdir)
    assert got.facts == {mine}
    assert other not in got.facts
    assert got.session == s41
    assert "I code in VS Code" in got.texts
    assert any(line.startswith(f"f{mine} ") for line in got.display)


def test_a_fact_backed_by_another_session_or_an_in_chat_word_stays(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41, s50, s30 = session(conn, "s41"), session(conn, "s50"), session(conn, "s30")
    confirmed = fact(mem, "uses R for plots", said(s41))
    mem.confirm(RecordKind.FACT, confirmed, provenance=said(s50))
    fixed = fact(mem, "uses RStudio daily", said(s41))
    mem.correct_fact(fixed, provenance=IN_CHAT, reason="typo", text="uses RStudio a lot")
    older = fact(mem, "uses tidyverse", said(s30))
    mem.confirm(RecordKind.FACT, older, provenance=said(s41))
    got = learned(conn, s41, tdir)
    assert got.facts == frozenset()


def test_a_person_from_the_session_goes_in_a_kept_episode(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    course = mem.add_episode(EpisodeKind.EDUCATION, "BSc Biology", provenance=said(s30)).id
    person = mem.add_person("Kim", "lecturer", episode_id=course, provenance=said(s41)).id
    got = learned(conn, s41, tdir)
    assert got.people == {person}
    assert course not in got.episodes


# --- episodes -----------------------------------------------------------------------------


def test_an_episode_learned_whole_in_the_session_goes_whole(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41 = session(conn, "s41")
    job = mem.add_episode(EpisodeKind.WORK, "nurse at a city hospital", provenance=said(s41)).id
    shift = fact(mem, "works night shifts", said(s41), episode_id=job)
    boss = mem.add_person("Ana", "manager", episode_id=job, provenance=said(s41)).id
    got = learned(conn, s41, tdir)
    assert (set(got.episodes), set(got.facts), set(got.people)) == ({job}, {shift}, {boss})


def test_an_episode_with_something_from_elsewhere_stays(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    proj = mem.add_episode(EpisodeKind.PROJECT, "plot app", provenance=said(s41)).id
    mine = fact(mem, "plot app uses ggplot2", said(s41), episode_id=proj)
    fact(mem, "plot app exports CSV", said(s30), episode_id=proj)
    got = learned(conn, s41, tdir)
    assert proj not in got.episodes
    assert got.facts == {mine}


def test_an_episode_with_a_task_stays_and_the_task_too(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41 = session(conn, "s41")
    proj = mem.add_episode(EpisodeKind.PROJECT, "plot app", provenance=said(s41)).id
    conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, pace, episode_id, estimate_min, declared_s, "
        "started_at, active_s, recorded_at, status, ended_at) VALUES ('t-uuid', 'export', "
        "'feature', 'learn', 'claude', ?, 30, 0, '2026-11-18T10:00:00Z', 600, "
        "'2026-11-18T10:00:00Z', 'done', '2026-11-18T10:30:00Z')",
        (proj,),
    )
    got = learned(conn, s41, tdir)
    assert proj not in got.episodes
    assert got.tasks == frozenset()


# --- knowledge ----------------------------------------------------------------------------


def test_evidence_from_the_session_goes_and_the_level_is_recomputed(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    d = kn.find_or_add_domain("statistics", provenance=said(s30))
    test = kn.find_or_add_concept("t-test", d.id, provenance=said(s30))
    kept = kn.add_evidence(
        test.id, "said", "heard_of", note="a", writer="main", provenance=said(s30)
    )
    gone = kn.add_evidence(
        test.id, "shown", "can_apply", note="b", writer="main", provenance=said(s41)
    )
    got = learned(conn, s41, tdir)
    assert got.evidence == {gone.id}
    assert kept.id not in got.evidence
    assert test.id not in got.concepts
    assert got.recompute == {test.id}
    assert got.domains == frozenset()


def test_a_concept_learned_only_in_the_session_goes_with_its_pieces(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    d = kn.find_or_add_domain("nursing", provenance=said(s41))
    care = kn.find_or_add_concept("wound care", d.id, provenance=said(s41))
    other = kn.find_or_add_concept("triage", d.id, provenance=said(s30))
    piece = kn.add_evidence(
        care.id, "said", "understands", note="c", writer="main", provenance=said(s41)
    )
    rel = kn.relate(care.id, "related_to", other.id, source="stated", provenance=said(s41))
    got = learned(conn, s41, tdir)
    assert got.concepts == {care.id}
    assert got.evidence == {piece.id}
    assert got.relations == {rel.id}
    assert other.id not in got.concepts
    assert got.domains == frozenset()  # a domain is a label: never taken


def test_a_concept_with_a_relation_from_elsewhere_stays(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    d = kn.find_or_add_domain("statistics", provenance=said(s30))
    anova = kn.find_or_add_concept("anova", d.id, provenance=said(s41))
    other = kn.find_or_add_concept("t-test", d.id, provenance=said(s30))
    kn.relate(other.id, "related_to", anova.id, source="stated", provenance=said(s30))
    got = learned(conn, s41, tdir)
    assert anova.id not in got.concepts


# --- without the flag, nothing learned, refused -------------------------------------------


def test_without_the_flag_only_the_session_goes(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41 = session(conn, "s41")
    fact(mem, "uses VS Code", said(s41))
    plain = removal_set(conn, f"s{s41}", transcripts=tdir)
    assert (plain.facts, plain.session) == (frozenset(), s41)
    assert removed_refs(plain) == {f"s{s41}"}


def test_a_session_nothing_was_learned_from_is_the_plain_forget(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    s41 = session(conn, "s41")
    assert learned(conn, s41, tdir) == removal_set(conn, f"s{s41}", transcripts=tdir)


def test_a_running_session_is_still_refused(conn: sqlite3.Connection, tdir: Path) -> None:
    s41 = session(conn, "s41")
    conn.execute("UPDATE sessions SET status = 'running' WHERE id = ?", (s41,))
    with pytest.raises(InvalidOperation, match="being consolidated"):
        learned(conn, s41, tdir)


# --- delete -------------------------------------------------------------------------------


def test_delete_takes_the_records_and_leaves_the_tombstone(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    mine = fact(mem, "uses VS Code", said(s41))
    other = fact(mem, "uses git daily", said(s30))
    rs = learned(conn, s41, tdir)
    assert rs.session_uuid is not None
    delete(conn, rs, clock=CLOCK)
    assert [r[0] for r in conn.execute("SELECT id FROM facts")] == [other]
    row = conn.execute(
        "SELECT status, summary, forgotten_at FROM sessions WHERE id = ?", (s41,)
    ).fetchone()
    assert (row[0], row[1]) == ("skipped", None)
    assert row[2] is not None
    assert conn.execute("SELECT summary FROM sessions WHERE id = ?", (s30,)).fetchone()[0]
    assert mine not in {r[0] for r in conn.execute("SELECT fact_id FROM record_events")}
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


# --- review pass 1 additions ----------------------------------------------------------------


def test_an_in_chat_remember_in_the_session_goes_too(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    """Decided against the review's "stated keeps it": consolidation writes `stated` too, and in
    the not-me case the in-chat words in that session were the other person's as well. The
    owner sees every line before the y/N."""
    s41 = session(conn, "s41")
    asked = fact(mem, "nurse, moving to Berlin", Provenance(Source.STATED, session_id=s41))
    assert learned(conn, s41, tdir).facts == {asked}


def test_a_fact_chain_with_an_older_version_from_elsewhere_keeps_its_episode(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    proj = mem.add_episode(EpisodeKind.PROJECT, "plot app", provenance=said(s41)).id
    first = fact(mem, "plot app in base R", said(s30), episode_id=proj)
    mem.correct_fact(first, provenance=said(s41), reason="switched", text="plot app in ggplot2")
    got = learned(conn, s41, tdir)
    assert got.facts == frozenset()
    assert proj not in got.episodes


def test_a_mixed_evidence_chain_stays_whole(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    d = kn.find_or_add_domain("statistics", provenance=said(s30))
    test = kn.find_or_add_concept("t-test", d.id, provenance=said(s30))
    first = kn.add_evidence(
        test.id, "said", "heard_of", note="a", writer="main", provenance=said(s30)
    )
    kn.replace_evidence(
        first.id,
        "understands",
        note="b",
        writer="main",
        provenance=said(s41),
        reason=lambda _: "better",
    )
    assert learned(conn, s41, tdir).evidence == frozenset()


def test_a_relation_to_a_removed_concept_goes_and_nothing_dangles(
    conn: sqlite3.Connection, kn: Knowledge, mem: Memory, tdir: Path
) -> None:
    s41, s30 = session(conn, "s41"), session(conn, "s30")
    d = kn.find_or_add_domain("nursing", provenance=said(s30))
    kept = kn.find_or_add_concept("triage", d.id, provenance=said(s30))
    kn.add_evidence(kept.id, "said", "heard_of", note="a", writer="main", provenance=said(s30))
    care = kn.find_or_add_concept("wound care", d.id, provenance=said(s41))
    rel = kn.relate(kept.id, "related_to", care.id, source="stated", provenance=said(s41))
    rs = learned(conn, s41, tdir)
    assert (set(rs.concepts), set(rs.relations)) == ({care.id}, {rel.id})
    delete(conn, rs, clock=CLOCK)
    assert [r[0] for r in conn.execute("SELECT id FROM concepts")] == [kept.id]
    assert conn.execute("SELECT count(*) FROM concept_relations").fetchone()[0] == 0
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_the_set_holds_record_uuids_for_the_backup_scrub(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41 = session(conn, "s41")
    mine = fact(mem, "uses VS Code", said(s41))
    rs = learned(conn, s41, tdir)
    fact_uuid = conn.execute("SELECT uuid FROM facts WHERE id = ?", (mine,)).fetchone()[0]
    session_uuid = conn.execute("SELECT uuid FROM sessions WHERE id = ?", (s41,)).fetchone()[0]
    assert {fact_uuid, session_uuid} <= rs.uuids
    assert rs.session_uuid == session_uuid
    assert removed_refs(rs) >= {f"s{s41}", f"f{mine}"}


def test_a_forgotten_session_is_not_forgotten_twice(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s41 = session(conn, "s41")
    fact(mem, "uses VS Code", said(s41))
    delete(conn, learned(conn, s41, tdir), clock=CLOCK)
    with pytest.raises(InvalidOperation, match="already forgotten"):
        learned(conn, s41, tdir)
