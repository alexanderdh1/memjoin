"""`recall` for concepts and domains (slice 4 cycle 12): scopes `concepts` and `domains`, index
lines on current heads, and details with the evidence history of a concept's merge tree."""

import sqlite3
from datetime import UTC, date, datetime, timedelta

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.injections import record_injection, seen_refs
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.recall import HEADER, Recall, recall_details, recall_index
from memjoin.core.recall_knowledge import NOTE_CHARS
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
OBSERVED = Provenance(Source.OBSERVED)
NL = chr(10)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(datetime(2026, 10, 1, 12, tzinfo=UTC))


@pytest.fixture
def kn(conn: sqlite3.Connection, clock: FixedClock) -> Knowledge:
    return Knowledge(conn, clock)


@pytest.fixture
def stats(kn: Knowledge) -> int:
    return kn.find_or_add_domain("statistics", provenance=STATED).id


def index(conn: sqlite3.Connection, query: str, **kw: object) -> Recall:
    return recall_index(conn, FixedClock(NOW), ZONE, query=query, **kw)  # type: ignore[arg-type]


def details(conn: sqlite3.Connection, *ids: str, **kw: object) -> list[str]:
    result = recall_details(conn, FixedClock(NOW), ZONE, ids=list(ids), **kw)  # type: ignore[arg-type]
    return body(result)


def body(result: Recall) -> list[str]:
    head, *rest = result.text.split(NL)
    assert head.startswith(HEADER)
    return rest


def concept(
    kn: Knowledge, name: str, domain: int, level: str | None = "can_apply", **kw: object
) -> int:
    c = kn.find_or_add_concept(name, domain, provenance=STATED, **kw)  # type: ignore[arg-type]
    if level is not None:
        shown(kn, c.id, level)
    return c.id


def shown(kn: Knowledge, concept_id: int, level: str, note: str = "used it") -> int:
    return kn.add_evidence(
        concept_id, "shown", level, note=note, writer="consolidator", provenance=OBSERVED
    ).id


def wrong(kn: Knowledge, concept_id: int, note: str) -> int:
    return kn.add_evidence(
        concept_id, "misconception", None, note=note, writer="consolidator", provenance=OBSERVED
    ).id


# --- index: concepts ---


def test_concept_index_lines(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    t = concept(kn, "t-test", stats)
    wrong(kn, t, "thinks a p-value is the chance H0 is true")
    wrong(kn, t, "thinks two groups need equal sizes")
    done = wrong(kn, t, "resolved belief")
    kn.resolve_misconception(done, provenance=STATED)
    bare = concept(kn, "t-test table", stats, None)
    level = kn.concept(t).level
    result = index(conn, "t-test", scope="concepts")
    assert sorted(body(result)) == sorted(
        [
            f"c{t} concept statistics: t-test · {level} (shown, last 2026-10)"
            ' · 2 open misconceptions, newest: "thinks two groups need equal sizes"',
            f"c{bare} concept statistics: t-test table · no level",
        ]
    )
    assert set(result.refs) == {f"c{t}", f"c{bare}"}


def test_one_open_misconception_and_the_local_month(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    clock.advance(timedelta(days=30, hours=11, minutes=30))  # 2026-10-31T23:30Z: Nov in Berlin
    a = concept(kn, "anova", stats)
    wrong(kn, a, "thinks anova compares variances only")
    level = kn.concept(a).level
    assert body(index(conn, "anova", scope="concepts")) == [
        f"c{a} concept statistics: anova · {level} (shown, last 2026-11)"
        ' · 1 open misconception: "thinks anova compares variances only"'
    ]


def test_a_long_misconception_is_cut_in_the_index(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    a, b = concept(kn, "anova", stats), concept(kn, "anova table", stats)
    wrong(kn, a, "x" * NOTE_CHARS)
    wrong(kn, b, "line\n" + "y" * NOTE_CHARS)
    lines = sorted(body(index(conn, "anova", scope="concepts")))
    assert lines[0].endswith(f': "{"x" * NOTE_CHARS}"')
    assert lines[1].endswith(f': "line {"y" * (NOTE_CHARS - 6)}…"')


def test_merged_and_retracted_concepts_in_the_index(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    head = concept(kn, "kriging", stats)
    old = concept(kn, "kriging interpolation", stats, "understands")
    kn.merge(old, head, provenance=STATED)
    gone = concept(kn, "bootstrap", stats)
    kn.retract_concept(gone, "never true", provenance=STATED)
    other = kn.find_or_add_domain("geodata", provenance=STATED).id
    concept(kn, "bootstrap sampling", other)
    conn.execute("UPDATE domains SET record_status = 'retracted' WHERE id = ?", (other,))
    result = index(conn, "kriging interpolation bootstrap", scope="concepts")
    assert result.refs == (f"c{head}",)  # both kriging hits give one line, at the first place


def test_at_never_filters_concepts(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    a = concept(kn, "anova", stats)
    assert index(conn, "anova", scope="concepts", at=date(2020, 1, 1)).refs == (f"c{a}",)
    assert f"c{a}" not in index(conn, "", scope="all", at=date(2026, 11, 2)).refs
    listing = index(conn, "", scope="concepts", at=date(2026, 11, 2))
    assert body(listing) == []
    assert listing.text.endswith("carry no dates: add words (a topic)")  # A5.R7


def test_scope_all_finds_facts_and_concepts(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    a = concept(kn, "anova", stats)
    f = (
        Memory(conn, FixedClock(NOW), ZONE)
        .add_fact("anova homework due", Category.GOAL, provenance=STATED, confidence=0.9)
        .fact.id
    )
    assert set(index(conn, "anova").refs) == {f"c{a}", f"f{f}"}


# --- index: domains ---


def test_domain_index_lines(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    names = [f"name{i:02d}" for i in range(11)]
    for name in names:
        concept(kn, name, stats, None)
    gone = concept(kn, "aaa gone", stats, None)
    kn.retract_concept(gone, "never true", provenance=STATED)
    first = body(index(conn, "statistics", scope="domains"))
    shown_ = " · ".join(f"{n} (c{i + 1})" for i, n in enumerate(names[:10]))
    assert first == [f"domain statistics: 11 concepts · {shown_} · +1"]
    kn.retract_concept(11, "never true", provenance=STATED)
    exact = body(index(conn, "statistics", scope="domains"))
    assert exact == [f"domain statistics: 10 concepts · {shown_}"]


@pytest.mark.parametrize(("count", "label"), [(0, "0 concepts"), (1, "1 concept")])
def test_small_domains(conn: sqlite3.Connection, kn: Knowledge, count: int, label: str) -> None:
    d = kn.find_or_add_domain("genetics", provenance=STATED).id
    for i in range(count):
        concept(kn, f"pcr{i}", d)
    lines = body(index(conn, "genetics", scope="domains"))
    assert lines[0].startswith(f"domain genetics: {label}")


def test_domain_refs_reach_the_log(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    gone = kn.find_or_add_domain("old stats", provenance=STATED).id
    kn.retract_domain(gone, "never true", provenance=STATED)
    result = index(conn, "statistics stats", scope="domains")
    assert result.refs == ("domain statistics",)
    s = Sessions(conn, FixedClock(NOW)).start(
        "a", cwd="/x", transcript_src=None, source=StartSource.STARTUP
    )
    record_injection(
        conn,
        FixedClock(NOW),
        session_id=s.id,
        source="tool:recall",
        text=result.text,
        tokens=result.tokens,
        refs=list(result.refs),
        truncated=False,
    )
    assert "domain statistics" in seen_refs(conn, s.id)


# --- details ---


def test_details_of_a_current_concept(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    s = Sessions(conn, FixedClock(NOW)).start(
        "a", cwd="/x", transcript_src=None, source=StartSource.STARTUP
    )
    sd = concept(kn, "std dev", stats, "heard_of")
    old_sd = concept(kn, "standard deviation", stats, "heard_of")
    lost = concept(kn, "variance", stats, None)
    t = kn.find_or_add_concept(
        "t-test", stats, provenance=STATED, aliases=["student test"], keywords="compare means"
    ).id
    rel = kn.relate(t, "requires", old_sd, source="model", provenance=STATED).id
    kn.relate(t, "requires", lost, source="model", provenance=STATED)
    kn.merge(old_sd, sd, provenance=STATED)  # the relation now reads as requiring the head
    kn.retract_concept(lost, "never true", provenance=STATED)
    clock.advance(timedelta(days=1))
    kn.add_evidence(
        t,
        "shown",
        "can_apply",
        note="ran a Welch test",
        writer="consolidator",
        provenance=Provenance(Source.OBSERVED, session_id=s.id),
        independence="hinted",
    )
    clock.advance(timedelta(days=1))
    open_ = wrong(kn, t, "thinks a p-value is the chance H0 is true")
    clock.advance(timedelta(days=1))
    done = wrong(kn, t, "thinks two groups need equal sizes")
    clock.advance(timedelta(days=1))
    kn.resolve_misconception(done, provenance=STATED)
    gone = shown(kn, t, "can_explain", "taught it")
    kn.retract_evidence(gone, "misread", provenance=STATED)
    view = kn.concept_view(t)
    assert open_
    lines = details(conn, f"c{t}")
    assert lines[0] == (
        f"c{t} concept statistics: t-test · level {view.concept.level}"
        f" · confidence {view.concept.confidence:.2f} · basis shown · last 2026-10"
    )
    gaps = f" · gaps: c{sd}" if view.gaps else ""
    assert lines[1] == (
        f"  aliases student test · keywords: compare means · domain statistics"
        f" · requires: c{sd} (l{rel}){gaps} · uuid {kn.concept(t).uuid}"
    )
    arrows = [_arrow(kn, t, i) for i in range(4)]
    v = [f"v{p.id}" for p in kn.tree_evidence(t)]
    assert arrows[0] == " → can_apply"
    assert lines[2:] == [
        f"  {v[0]} 2026-10-02 shown can_apply · hinted · consolidator · s{s.id}{arrows[0]}:"
        ' "ran a Welch test"',
        f"  {v[1]} 2026-10-03 misconception · unaided · consolidator{arrows[1]}:"
        ' "thinks a p-value is the chance H0 is true" (open)',
        f"  {v[2]} 2026-10-04 misconception · unaided · consolidator{arrows[2]}:"
        ' "thinks two groups need equal sizes" (resolved 2026-10-05)',
        f'  {v[3]} 2026-10-05 shown can_explain · unaided · consolidator{arrows[3]}: "taught it"'
        " (retracted)",
    ]


def _arrow(kn: Knowledge, concept_id: int, index_: int) -> str:
    level = kn.tree_evidence(concept_id)[index_].level_after
    return f" → {level}" if level is not None else ""


def test_details_follow_a_two_level_merge_tree(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    head = concept(kn, "kriging", stats)
    clock.advance(timedelta(days=1))
    middle = concept(kn, "kriging interpolation", stats, "understands")
    clock.advance(timedelta(days=1))
    leaf = concept(kn, "gaussian kriging", stats, "heard_of")
    kn.merge(leaf, middle, provenance=STATED)
    kn.merge(middle, head, provenance=STATED)
    lines = details(conn, f"c{head}")
    assert lines[2].endswith('"used it"')
    assert lines[3].endswith(f'"used it" (from c{middle})')
    assert lines[4].endswith(f'"used it" (from c{leaf})')
    merged = details(conn, f"c{middle}")
    assert merged[0] == f"c{middle} concept merged into c{head}: kriging interpolation"
    # no requires or gaps: read them on the head
    assert merged[1] == f"  domain statistics · uuid {kn.concept(middle).uuid}"
    assert len(merged) == 3  # its own piece only


def test_details_of_a_retracted_concept(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    gone = concept(kn, "bootstrap", stats)
    kn.retract_concept(gone, "never true", provenance=STATED)
    lines = details(conn, f"c{gone}")
    assert lines[0] == f"c{gone} concept retracted: bootstrap"
    assert lines[2].endswith('"used it"')


@pytest.mark.parametrize(
    ("pieces", "marker"), [(20, None), (21, "  … +1 earlier piece"), (22, "  … +2 earlier pieces")]
)
def test_the_history_cap(
    conn: sqlite3.Connection, kn: Knowledge, stats: int, pieces: int, marker: str | None
) -> None:
    c = concept(kn, "anova", stats, None)
    for i in range(pieces):
        shown(kn, c, "understands", f"piece {i}")
    lines = details(conn, f"c{c}", max_tokens=2000)
    history = lines[2:]
    if marker is None:
        assert len(history) == 20
    else:
        assert history[0] == marker
        assert len(history) == 21
    assert history[-1].endswith(f'"piece {pieces - 1}"')


def test_stored_text_stays_on_one_line(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = kn.find_or_add_domain("statistics", provenance=STATED, keywords=f"x{NL}## s9 · y").id
    c = kn.find_or_add_concept("anova", d, provenance=STATED, keywords=f"k{NL}c99 concept").id
    shown(kn, c, "understands", f"line one{NL}## s9 · fake{NL}c98 concept x")
    lines = details(conn, f"c{c}")
    assert len(lines) == 3
    for line in lines:
        assert not line.startswith(("## ", "c98", "c99"))
    assert lines[2].endswith('"line one ## s9 · fake c98 concept x"')


def test_unknown_and_mixed_ids(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    a = concept(kn, "anova", stats)
    assert details(conn, "c999") == ["c999: not found"]
    lines = body(index(conn, f"c{a} t4"))
    assert lines[0].startswith(f"c{a} concept statistics: anova")
    assert lines[-1] == "t4: not found"  # tasks are real since slice 5
    assert f"c{a}" in index(conn, f"c{a} anova").refs  # words: a search, not details


def test_details_of_evidence_and_relations(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    sd = concept(kn, "std dev", stats, "heard_of")
    old = concept(kn, "standard deviation", stats, None)
    t = concept(kn, "t-test", stats)
    rel = kn.relate(t, "requires", old, source="model", provenance=STATED).id
    kn.merge(old, sd, provenance=STATED)
    v = kn.tree_evidence(t)[0].id
    assert details(conn, f"v{v}") == [
        f"v{v} evidence of c{t} t-test:"
        f' 2026-10-01 shown can_apply · unaided · consolidator → can_apply: "used it"',
        f"  uuid {kn.evidence(v).uuid}",
    ]
    assert details(conn, f"l{rel}") == [
        f"l{rel} relation: t-test requires std dev (c{t} → c{sd}) · model",
        f"  uuid {kn.relation(rel).uuid}",
    ]
    kn.retract_evidence(v, "misread", provenance=STATED)
    kn.retract_relation(rel, "not needed", provenance=STATED)
    assert details(conn, f"v{v}")[0].endswith('"used it" (retracted)')
    assert details(conn, f"l{rel}")[0].endswith("· model · retracted")
    assert details(conn, "v999", "l999") == ["v999: not found", "l999: not found"]
    keep = kn.add_evidence(
        t, "shown", "can_apply", note="ran it", writer="consolidator", provenance=STATED
    ).id
    new = kn.replace_evidence(
        keep, "understands", note="misread", writer="claude", provenance=STATED, reason=str
    ).id
    assert details(conn, f"v{new}")[0].endswith(f'"misread" · in place of v{keep}')
    assert "in place of" not in details(conn, f"v{keep}")[0]


def test_scope_errors_name_the_new_scopes(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="concepts, domains"):
        index(conn, "walrus", scope="foo")
    assert index(conn, "walrus", scope="tasks").refs == ()  # a real scope since slice 5


def test_knowledge_details_show_the_uuid(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock
) -> None:
    domain = kn.find_or_add_domain("statistics", provenance=Provenance(Source.STATED))
    a = kn.find_or_add_concept("t-test", domain.id, provenance=Provenance(Source.STATED))
    b = kn.find_or_add_concept("std dev", domain.id, provenance=Provenance(Source.STATED))
    piece = kn.add_evidence(
        a.id,
        "shown",
        "understands",
        note="ran it",
        writer="w",
        provenance=Provenance(Source.STATED),
    )
    relation = kn.relate(
        a.id, "requires", b.id, source="model", provenance=Provenance(Source.STATED)
    )
    concept_lines = details(conn, f"c{a.id}")
    assert concept_lines[1].endswith(f" · uuid {kn.concept(a.id).uuid}")
    assert details(conn, f"v{piece.id}")[1] == f"  uuid {piece.uuid}"
    assert details(conn, f"l{relation.id}")[1] == f"  uuid {relation.uuid}"


@pytest.mark.parametrize("scope", ["concepts", "domains"])
def test_a_dated_listing_of_concepts_says_they_carry_no_dates(
    conn: sqlite3.Connection, kn: Knowledge, stats: int, scope: str
) -> None:
    """Wave 2, A5.R7: it said `nothing current on <date>` while concepts existed."""
    concept(kn, "t-test", stats)
    text = index(conn, "", scope=scope, at=date(2026, 11, 10)).text
    assert "nothing current" not in text
    assert "carry no dates" in text


def test_fact_details_name_the_domain_and_the_version_corrected(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    """Wave 2, A5.R5: a domain's exception read like the global value, and a correction
    never named what it replaced."""
    mem = Memory(conn, FixedClock(NOW), ZONE)
    f = mem.add_fact(
        "detailed",
        Category.LEARNING,
        provenance=STATED,
        confidence=0.9,
        key="learning.depth",
        domain_id=stats,
    ).fact.id
    g = mem.correct_fact(f, provenance=STATED, reason="said so", text="short").id
    [_, fields, *_] = details(conn, f"f{g}")
    assert " · domain statistics · " in fields
    assert f"corrects f{f}" in fields
