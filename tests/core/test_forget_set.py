"""`forget`'s removal set 1: facts, people, episodes, sessions (slice 6 cycle 8)."""

import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.forget import HasDependentsError, _older_versions, removal_set
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
FACT, EPISODE, PERSON = RecordKind.FACT, RecordKind.EPISODE, RecordKind.PERSON


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), UTC)


@pytest.fixture
def tdir(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


def session_id(conn: sqlite3.Connection, ext: str = "a", cwd: str = "/w") -> int:
    return (
        Sessions(conn, FixedClock(NOW))
        .start(ext, cwd=cwd, transcript_src=None, source=StartSource.STARTUP)
        .id
    )


def said(session: int, excerpt: str) -> Provenance:
    return Provenance(Source.STATED, session_id=session, excerpt=excerpt)


def fact(mem: Memory, text: str, prov: Provenance | None = None, **kw: object) -> int:
    return mem.add_fact(
        text,
        Category.TOOLING,
        provenance=prov or Provenance(Source.STATED),
        confidence=0.9,
        **kw,  # type: ignore[arg-type]
    ).fact.id


def rs(conn: sqlite3.Connection, ref: str, tdir: Path, **kw: bool) -> object:
    return removal_set(conn, ref, transcripts=tdir, **kw)


def test_a_fact_takes_its_whole_chain(conn: sqlite3.Connection, mem: Memory, tdir: Path) -> None:
    s = session_id(conn)
    a = fact(mem, "uses Excel for statistics", said(s, "I do my stats in Excel"))
    b = mem.correct_fact(a, provenance=Provenance(Source.STATED), reason="moved", text="uses R")
    c = mem.correct_fact(
        b.id, provenance=Provenance(Source.STATED), reason="typo", text="uses R a lot"
    )
    other = fact(mem, "uses git daily")
    for ref in (f"f{a}", f"f{c.id}"):
        got = removal_set(conn, ref, transcripts=tdir)
        assert got.facts == {a, b.id, c.id}
        assert other not in got.facts
    got = removal_set(conn, f"f{a}", transcripts=tdir)
    assert got.texts == ("I do my stats in Excel", "uses Excel for statistics", "uses R a lot")
    assert "moved" not in got.texts
    assert "uses R" not in got.texts
    assert got.unscannable == 1  # "uses R" is under 12 characters
    assert got.source_sessions == {s}
    events = conn.execute(
        "SELECT id, uuid FROM record_events WHERE fact_id IN (?, ?, ?)", (a, b.id, c.id)
    ).fetchall()
    assert got.events == {r[0] for r in events}
    rows = conn.execute("SELECT uuid FROM facts WHERE id IN (?, ?, ?)", (a, b.id, c.id))
    assert got.uuids == {r[0] for r in rows} | {r[1] for r in events}
    assert got.display[0].startswith(f"f{c.id} uses R a lot")


def test_a_retracted_version_is_in_the_chain(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    a = fact(mem, "has a pet walrus at home")
    mem.retract(FACT, a, provenance=Provenance(Source.STATED), reason="not true")
    assert removal_set(conn, f"f{a}", transcripts=tdir).facts == {a}


@pytest.mark.parametrize(("text", "scanned"), [("x" * 12, True), ("x" * 11, False)])
def test_the_anchor_length_boundary(
    conn: sqlite3.Connection, mem: Memory, tdir: Path, text: str, scanned: bool
) -> None:
    a = fact(mem, text)
    got = removal_set(conn, f"f{a}", transcripts=tdir)
    assert (text in got.texts) is scanned
    assert got.unscannable == (0 if scanned else 1)


def test_a_short_excerpt_is_counted_not_scanned(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s = session_id(conn)
    a = fact(mem, "prefers dark mode everywhere", said(s, "yes!"))
    got = removal_set(conn, f"f{a}", transcripts=tdir)
    assert got.texts == ("prefers dark mode everywhere",)
    assert got.unscannable == 1


def test_a_person_chain(conn: sqlite3.Connection, mem: Memory, tdir: Path) -> None:
    e = mem.add_episode(EpisodeKind.EDUCATION, "Biology BSc", provenance=Provenance(Source.STATED))
    p = mem.add_person("Kim", "lecturer", episode_id=e.id, provenance=Provenance(Source.STATED))
    got = removal_set(conn, f"p{p.id}", transcripts=tdir)
    assert got.people == {p.id}
    assert got.episodes == frozenset()
    assert "Kim, lecturer" in got.display[0]


def test_an_episode_takes_its_people(conn: sqlite3.Connection, mem: Memory, tdir: Path) -> None:
    e = mem.add_episode(
        EpisodeKind.PROJECT,
        "Walrus diary app",
        provenance=Provenance(Source.STATED),
        path="/w/diary",
    )
    p = mem.add_person("Sam", "co-author", episode_id=e.id, provenance=Provenance(Source.STATED))
    newer = mem.correct_episode(
        e.id, provenance=Provenance(Source.STATED), reason="n", title="Walrus diary"
    )
    got = removal_set(conn, f"e{newer.id}", transcripts=tdir)
    assert got.episodes == {e.id, newer.id}
    assert got.people == {p.id}
    assert "/w/diary" not in got.texts
    assert got.has_folder


def test_an_episode_with_dependents_is_refused_then_taken_whole(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    prov = Provenance(Source.STATED)
    e = mem.add_episode(EpisodeKind.WORK, "Bakery job at the corner", provenance=prov)
    middle = mem.correct_episode(e.id, provenance=prov, reason="n", title="Bakery job")
    f1 = fact(mem, "works weekend shifts", episode_id=middle.id)
    f2 = fact(mem, "bakes sourdough bread", episode_id=middle.id)
    newest = mem.correct_episode(middle.id, provenance=prov, reason="n", title="Bakery")
    child = mem.add_episode(
        EpisodeKind.ACTIVITY, "Bread course", provenance=prov, parent_id=newest.id
    )
    grand = mem.add_episode(EpisodeKind.ACTIVITY, "Rye module", provenance=prov, parent_id=child.id)
    f3 = fact(mem, "learned rye starters", episode_id=grand.id)
    t = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, episode_id, status, started_at, ended_at, "
        "recorded_at) VALUES (?, 'Shift plan', 'admin', 'build', ?, 'done', ?, ?, ?)",
        (new_uuid(), newest.id, format_instant(NOW), format_instant(NOW), format_instant(NOW)),
    ).lastrowid
    with pytest.raises(HasDependentsError) as refused:
        removal_set(conn, f"e{newest.id}", transcripts=tdir)
    assert refused.value.dependents == tuple(
        sorted(
            [f"e{child.id}", f"e{grand.id}", f"f{f1}", f"f{f2}", f"f{f3}", f"t{t}"],
            key=lambda d: (d[0], int(d[1:])),
        )
    )
    got = removal_set(conn, f"e{e.id}", transcripts=tdir, with_dependents=True)
    assert got.episodes == {e.id, middle.id, newest.id, child.id, grand.id}
    assert got.facts == {f1, f2, f3}
    assert got.tasks == {t}


def test_only_a_child_episode_is_a_dependent(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    prov = Provenance(Source.STATED)
    e = mem.add_episode(EpisodeKind.WORK, "Bakery", provenance=prov)
    child = mem.add_episode(EpisodeKind.ACTIVITY, "Course", provenance=prov, parent_id=e.id)
    with pytest.raises(HasDependentsError) as refused:
        removal_set(conn, f"e{e.id}", transcripts=tdir)
    assert refused.value.dependents == (f"e{child.id}",)


def test_a_corrupt_chain_loop_terminates(conn: sqlite3.Connection, mem: Memory, tdir: Path) -> None:
    a = fact(mem, "loop fact number one")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("UPDATE facts SET corrects = id WHERE id = ?", (a,))
    assert removal_set(conn, f"f{a}", transcripts=tdir).facts == {a}


def write_copy(path: Path, *uuids: str) -> None:
    lines = [json.dumps({"type": "user", "uuid": u}) for u in uuids] + ["not json"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_session_takes_its_entry_uuids_and_summary(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session_id(conn, "sess-a")
    conn.execute(
        "UPDATE sessions SET status = 'done', ended_at = started_at, "
        "summary = 'plot app: CSV export done' WHERE id = ?",
        (s,),
    )
    write_copy(tdir / "sess-a.jsonl", "u1", "u2")
    got = removal_set(conn, f"s{s}", transcripts=tdir)
    assert got.session == s
    assert got.entry_uuids == {"u1", "u2"}
    assert got.texts == ("plot app: CSV export done",)
    assert not got.open_session


def test_a_session_without_a_copy_reads_claude_codes_file(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    s = session_id(conn, "sess-b")
    src = tmp_path / "claude.jsonl"
    write_copy(src, "u9")
    conn.execute("UPDATE sessions SET transcript_src = ? WHERE id = ?", (str(src), s))
    assert removal_set(conn, f"s{s}", transcripts=tdir).entry_uuids == {"u9"}
    src.unlink()
    assert removal_set(conn, f"s{s}", transcripts=tdir).entry_uuids == frozenset()


def test_an_open_session_is_allowed_and_flagged(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session_id(conn, "sess-c")
    assert removal_set(conn, f"s{s}", transcripts=tdir).open_session


@pytest.mark.parametrize(
    ("status", "ended", "flagged"),
    [
        ("done", None, True),  # going after a checkpoint run: still in use
        ("skipped", None, True),
        ("failed", None, True),
        ("idle", "2026-11-05T12:00:00Z", False),  # ended: not in use, whatever the state
        ("done", "2026-11-05T12:00:00Z", False),
    ],
)
def test_in_use_follows_going(
    conn: sqlite3.Connection, tdir: Path, status: str, ended: str | None, flagged: bool
) -> None:
    """Slice 6b cycle 3: going is `ended_at` empty, not a queue state."""
    s = session_id(conn, "sess-g")
    conn.execute("UPDATE sessions SET status = ?, ended_at = ? WHERE id = ?", (status, ended, s))
    assert removal_set(conn, f"s{s}", transcripts=tdir).open_session is flagged


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("status = 'running'", "being consolidated"),
        ("forgotten_at = '2026-11-05T12:00:00Z'", "already forgotten"),
    ],
)
def test_sessions_that_cannot_be_forgotten(
    conn: sqlite3.Connection, tdir: Path, change: str, message: str
) -> None:
    s = session_id(conn, "sess-d")
    if "running" in change:
        conn.execute(
            "UPDATE sessions SET status = 'running', claimed_at = ?1, ended_at = ?1 WHERE id = ?2",
            (format_instant(NOW), s),
        )
    else:
        conn.execute(f"UPDATE sessions SET {change} WHERE id = ?", (s,))
    with pytest.raises(InvalidOperation, match=message):
        removal_set(conn, f"s{s}", transcripts=tdir)


@pytest.mark.parametrize(
    ("ref", "error", "message"),
    [
        ("f99", RecordNotFound, "f99"),
        ("s99", RecordNotFound, "s99"),
        ("t1", RecordNotFound, "t1"),
        ("c1", RecordNotFound, "c1"),
        ("v1", RecordNotFound, "v1"),
        ("l1", RecordNotFound, "l1"),
        ("r1", InvalidOperation, "revert"),
        ("d1", RecordNotFound, "d1"),
        ("x9", InvalidOperation, "not a record id"),
        ("f0", InvalidOperation, "not a record id"),
        ("f-1", InvalidOperation, "not a record id"),
        ("f" + "9" * 30, InvalidOperation, "not a record id"),
        # a domain id past SQLite's INTEGER was an OverflowError (wave 2, A1.11)
        ("d9223372036854775807", RecordNotFound, "d9223372036854775807"),
        ("d9223372036854775808", InvalidOperation, "not a record id"),
        ("d9999999999999999999", InvalidOperation, "not a record id"),
        ("d0", InvalidOperation, "not a record id"),
        ("d01", InvalidOperation, "not a record id"),
    ],
)
def test_refs_it_cannot_take(
    conn: sqlite3.Connection, tdir: Path, ref: str, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        removal_set(conn, ref, transcripts=tdir)


def test_it_only_reads(conn: sqlite3.Connection, mem: Memory, tdir: Path) -> None:
    a = fact(mem, "uses R for statistics")
    before = conn.total_changes
    removal_set(conn, f"f{a}", transcripts=tdir)
    assert conn.total_changes == before
    assert not conn.in_transaction


def test_an_open_session_takes_entries_from_copy_and_live_file(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    s = session_id(conn, "sess-e")
    write_copy(tdir / "sess-e.jsonl", "u1", "u2", "u3")
    live = tmp_path / "live.jsonl"
    write_copy(live, "u1", "u2", "u3", "u4", "u5")
    conn.execute("UPDATE sessions SET transcript_src = ? WHERE id = ?", (str(live), s))
    got = removal_set(conn, f"s{s}", transcripts=tdir)
    assert got.entry_uuids == {"u1", "u2", "u3", "u4", "u5"}


def test_a_persons_name_and_role_are_separate_anchors(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    prov = Provenance(Source.STATED)
    e = mem.add_episode(EpisodeKind.EDUCATION, "Biology BSc", provenance=prov)
    long = mem.add_person("Maximiliane Example", "lab supervisor", episode_id=e.id, provenance=prov)
    short = mem.add_person("Kim", "lecturer", episode_id=e.id, provenance=prov)
    got = removal_set(conn, f"p{long.id}", transcripts=tdir)
    assert got.texts == ("Maximiliane Example", "lab supervisor")
    got = removal_set(conn, f"p{short.id}", transcripts=tdir)
    assert got.texts == ()
    assert got.unscannable == 2
    assert got.display == (f"p{short.id} Kim, lecturer",)


# --- the y/N list accounts for every version (slice 6 fix 17f) ---


def correct(mem: Memory, fact_id: int, text: str) -> int:
    return mem.correct_fact(
        fact_id, provenance=Provenance(Source.STATED), reason="typo", text=text
    ).id


@pytest.mark.parametrize(
    ("versions", "suffix"), [(1, ""), (2, " (+1 older version)"), (3, " (+2 older versions)")]
)
def test_the_list_names_older_versions(
    conn: sqlite3.Connection, mem: Memory, tdir: Path, versions: int, suffix: str
) -> None:
    f = fact(mem, "writes in LaTeX daily v1")
    for n in range(2, versions + 1):
        f = correct(mem, f, f"writes in LaTeX daily v{n}")
    got = removal_set(conn, f"f{f}", transcripts=tdir)
    assert got.display == (f"f{f} writes in LaTeX daily v{versions}{suffix}",)
    assert len(got.facts) == versions


def test_lines_and_older_versions_add_up_to_the_records(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    e = mem.add_episode(EpisodeKind.EDUCATION, "BSc Biology", provenance=Provenance(Source.STATED))
    sub = mem.add_episode(
        EpisodeKind.EDUCATION, "Genetics", provenance=Provenance(Source.STATED), parent_id=e.id
    )
    e2 = mem.correct_episode(
        e.id, provenance=Provenance(Source.STATED), reason="name", title="BSc Biology, Example U"
    )
    a = fact(mem, "2nd semester now", episode_id=e2.id)
    correct(mem, a, "3rd semester now")
    mem.add_person("Kim", "lecturer", episode_id=e2.id, provenance=Provenance(Source.STATED))
    got = removal_set(conn, f"e{e2.id}", transcripts=tdir, with_dependents=True)
    older = sum(
        int(m[1])
        for line in got.display
        for m in [re.search(r"\(\+(\d+) older version", line)]
        if m
    )
    records = len(got.facts) + len(got.episodes) + len(got.people)
    assert len(got.display) + older == records
    assert sub.id in got.episodes


@pytest.mark.parametrize(
    ("links", "expected"),
    [
        ([(1, 2), (2, 3), (3, None)], {3: 2}),  # a whole chain: its tip lists the rest
        ([(1, 2), (2, 9)], {2: 1}),  # the tip lies outside the set: the newest in it lists
        ([(1, 2), (2, 1)], {1: 1}),  # a cycle (never written): one row listed, none lost
        ([(5, None), (6, None)], {5: 0, 6: 0}),  # two chains of one
    ],
)
def test_older_versions_count_onto_the_newest_listed_row(
    conn: sqlite3.Connection, links: list[tuple[int, int | None]], expected: dict[int, int]
) -> None:
    sql = " UNION ALL ".join("SELECT ? AS id, ? AS corrected_by" for _ in links)
    rows = conn.execute(sql, [v for pair in links for v in pair]).fetchall()
    got = _older_versions("facts", rows)
    assert got == expected
    assert len(got) + sum(got.values()) == len(links)


# --- an undone correction (wave 2, A1.6; owner, 2026-11-12) -----------------------------


def undo(mem: Memory, original: int, *wrong: int, kind: RecordKind = FACT) -> None:
    """What a run revert does: retract the wrong versions, newest first, restore the original."""
    stated = Provenance(Source.STATED)
    for record_id in reversed(wrong):
        mem.retract(kind, record_id, provenance=stated, reason="run r1 reverted")
    mem.restore(kind, original, provenance=stated, reason="run r1 reverted")


def test_forgetting_an_undone_correction_keeps_the_restored_original(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    a = fact(mem, "4th semester BSc Biology")
    b = correct(mem, a, "5th semester BSc Biology")
    undo(mem, a, b)
    assert rs(conn, f"f{b}", tdir).facts == {b}  # type: ignore[attr-defined]
    assert rs(conn, f"f{a}", tdir).facts == {a, b}  # type: ignore[attr-defined]


def test_an_undone_correction_takes_the_versions_after_it(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    a = fact(mem, "4th semester BSc Biology")
    b = correct(mem, a, "5th semester BSc Biology")
    b2 = correct(mem, b, "5th semester BSc Biology, Berlin")
    undo(mem, a, b2)  # b stays corrected (by b2); only the current b2 is retracted
    for ref in (b, b2):
        assert rs(conn, f"f{ref}", tdir).facts == {b, b2}  # type: ignore[attr-defined]


def test_a_later_real_correction_still_takes_the_whole_chain(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    a = fact(mem, "4th semester BSc Biology")
    b = correct(mem, a, "5th semester BSc Biology")
    undo(mem, a, b)
    c = correct(mem, a, "4th semester BSc Biology, Berlin")
    assert rs(conn, f"f{b}", tdir).facts == {b}  # type: ignore[attr-defined]
    assert rs(conn, f"f{c}", tdir).facts == {a, b, c}  # type: ignore[attr-defined]


def test_an_undone_episode_correction_keeps_the_restored_original(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    stated = Provenance(Source.STATED)
    e = mem.add_episode(EpisodeKind.PROJECT, "plot app", provenance=stated).id
    wrong = mem.correct_episode(e, provenance=stated, reason="typo", title="plot ap").id
    undo(mem, e, wrong, kind=EPISODE)
    assert rs(conn, f"e{wrong}", tdir).episodes == {wrong}  # type: ignore[attr-defined]
    assert rs(conn, f"e{e}", tdir).episodes == {e, wrong}  # type: ignore[attr-defined]


def test_a_two_version_loop_both_ways_still_terminates(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    a = fact(mem, "loop fact number one")
    b = fact(mem, "loop fact number two")
    conn.execute("PRAGMA foreign_keys = OFF")
    for this, other in ((a, b), (b, a)):
        conn.execute(
            "UPDATE facts SET corrects = ?, corrected_by = ?, record_status = 'corrected' "
            "WHERE id = ?",
            (other, other, this),
        )
    assert rs(conn, f"f{a}", tdir).facts == {a, b}  # type: ignore[attr-defined]


# --- a fork's forget keeps the lines it shares with its parent (wave 2, A1.R5; owner) ---


def forked(conn: sqlite3.Connection, tdir: Path, *, link: bool) -> tuple[int, int]:
    parent = session_id(conn, "par")
    child = session_id(conn, "kid")
    conn.execute("UPDATE sessions SET started_at = '2026-11-01T08:00:00Z' WHERE id = ?", (parent,))
    write_copy(tdir / "par.jsonl", "u1", "u2", "u3")
    write_copy(tdir / "kid.jsonl", "u1", "u2", "k1", "k2")
    if link:
        conn.execute("UPDATE sessions SET parent_id = ? WHERE id = ?", (parent, child))
    return parent, child


@pytest.mark.parametrize("link", [True, False], ids=["linked", "not-linked-yet"])
def test_forgetting_a_fork_takes_only_its_own_entries(
    conn: sqlite3.Connection, tdir: Path, link: bool
) -> None:
    parent, child = forked(conn, tdir, link=link)
    got = removal_set(conn, f"s{child}", transcripts=tdir)
    assert got.entry_uuids == {"k1", "k2"}
    assert f"s{parent}" in " ".join(got.display)  # the y/N list says what stays


def test_forgetting_the_parent_takes_the_shared_entries(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    parent, _ = forked(conn, tdir, link=True)
    assert removal_set(conn, f"s{parent}", transcripts=tdir).entry_uuids == {"u1", "u2", "u3"}
