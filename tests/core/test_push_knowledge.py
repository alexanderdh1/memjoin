"""The push for domains and concepts (slice 4 cycle 11, design chunk 7 "What a hit expands to")."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.push import HEADER, Push, build_push
from memjoin.core.query import build_query
from memjoin.core.search import Fts5Search
from memjoin.core.sessions import Sessions, StartSource
from pushes import push_for_prompt

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
OBSERVED = Provenance(Source.OBSERVED)
HERE = "/home/example/plot-app"


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    c = connect(tmp_path / "memory.db")
    migrate(c, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    rows = [(f"f-{i}", f"filler record number {i}") for i in range(8)]
    c.executemany(
        "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
        "VALUES (?, ?, 'other', 0.9, '2026-11-02T12:00:00Z')",
        rows,
    )
    return c


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(datetime(2026, 10, 1, 12, tzinfo=UTC))


@pytest.fixture
def kn(conn: sqlite3.Connection, clock: FixedClock) -> Knowledge:
    return Knowledge(conn, clock)


@pytest.fixture
def stats(kn: Knowledge) -> int:
    return kn.find_or_add_domain("statistics", provenance=STATED).id


def memory(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), ZONE)


def push(
    conn: sqlite3.Connection,
    prompt: str,
    *,
    seen: tuple[str, ...] = (),
    cwd: str | None = None,
    budget: int = 400,
    knowledge: bool = True,
) -> Push:
    return build_push(
        memory(conn),
        Fts5Search(conn),
        build_query(prompt),
        cwd=cwd,
        seen=seen,
        budget=budget,
        knowledge=Knowledge(conn, FixedClock(NOW)) if knowledge else None,
    )


def lines(result: Push) -> list[str]:
    if not result.text:
        return []
    assert result.text.startswith(HEADER + "\n")
    return result.text.split("\n")[1:]


def concept(kn: Knowledge, name: str, domain: int, level: str | None = "can_apply") -> int:
    c = kn.find_or_add_concept(name, domain, provenance=STATED)
    if level is not None:
        kn.add_evidence(
            c.id, "shown", level, note="used it", writer="consolidator", provenance=OBSERVED
        )
    return c.id


def wrong(kn: Knowledge, concept_id: int, note: str) -> int:
    return kn.add_evidence(
        concept_id, "misconception", None, note=note, writer="consolidator", provenance=OBSERVED
    ).id


def learning(conn: sqlite3.Connection, text: str, **kw: object) -> str:
    added = memory(conn).add_fact(text, Category.LEARNING, provenance=STATED, confidence=0.9, **kw)  # type: ignore[arg-type]
    return f"f{added.fact.id}"


def build_everywhere(conn: sqlite3.Connection) -> str:
    return learning(conn, "build", key="learning.mode")


# --- a concept hit ---


def test_a_concept_hit_in_learn_mode(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    sd = concept(kn, "std dev", stats, "heard_of")
    t = concept(kn, "t-test", stats)
    kn.relate(t, "requires", sd, source="model", provenance=STATED)
    wrong(kn, t, "thinks a p-value is the chance H0 is true")
    gone = wrong(kn, t, "retracted belief")
    kn.retract_evidence(gone, "misread", provenance=STATED)
    result = push(conn, "my t-test fails")
    v = f"v{kn.tree_evidence(t)[0].id}"
    assert lines(result) == [
        f"statistics: t-test can_apply (concept c{t}, shown, last 2026-10)",
        f"misconception (open): thinks a p-value is the chance H0 is true (concept c{t})",
        f"gap: t-test needs std dev heard_of (concept c{sd})",
        f'evidence (concept c{t}): shown can_apply · unaided · 2026-10-01: "used it" ({v})',
    ]
    assert result.refs == (f"c{t}", v)


def test_a_concept_hit_in_build_mode(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    sd = concept(kn, "std dev", stats, "heard_of")
    t = concept(kn, "t-test", stats)
    kn.relate(t, "requires", sd, source="model", provenance=STATED)
    wrong(kn, t, "thinks a p-value is the chance H0 is true")
    learning(conn, "detailed", key="learning.depth", domain_id=stats)
    build_everywhere(conn)
    v = f"v{kn.tree_evidence(t)[0].id}"
    assert lines(push(conn, "my t-test fails")) == [
        f"statistics: t-test can_apply (concept c{t}, shown, last 2026-10)",
        f'evidence (concept c{t}): shown can_apply · unaided · 2026-10-01: "used it" ({v})',
    ]  # build mode: the level and its evidence, no misconception or gap


def test_said_basis_and_the_local_month(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    clock.advance(timedelta(days=30, hours=11, minutes=30))  # 2026-10-31T23:30Z = Nov 1 in Berlin
    c = kn.find_or_add_concept("anova", stats, provenance=STATED).id
    piece = kn.add_evidence(
        c, "said", "understands", note="said so", writer="consolidator", provenance=STATED
    )
    assert lines(push(conn, "anova")) == [
        f"statistics: anova understands (concept c{c}, said, last 2026-11)",
        f"evidence (concept c{c}): "
        f'said understands · unaided · 2026-11-01: "said so" (v{piece.id})',
    ]


def test_hidden_concepts(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    concept(kn, "kriging", stats, None)  # relation-made: no level
    gone = concept(kn, "anova", stats)
    kn.retract_concept(gone, "never true", provenance=STATED)
    lost = kn.find_or_add_concept("bootstrap", stats, provenance=STATED).id
    piece = kn.add_evidence(
        lost, "shown", "understands", note="used it", writer="consolidator", provenance=OBSERVED
    )
    kn.retract_evidence(piece.id, "misread", provenance=STATED)  # no level left
    other = kn.find_or_add_domain("other", provenance=STATED).id
    moved = concept(kn, "regression", other)
    kn.retract_domain(other, "never true", provenance=STATED)
    assert moved
    assert push(conn, "kriging anova bootstrap regression") == Push("", 0, (), False)


def test_a_merged_name_shows_its_head_once(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    head = concept(kn, "t-test", stats)
    old = concept(kn, "student test", stats, "understands")
    kn.merge(old, head, provenance=STATED)
    result = push(conn, "t-test or student test")
    assert result.refs[0] == f"c{head}"
    assert len(result.refs) == 2  # the head once, with its newest note
    gone = concept(kn, "welch", stats)
    older = concept(kn, "welch approximation", stats)
    kn.merge(older, gone, provenance=STATED)
    kn.retract_concept(gone, "never true", provenance=STATED)
    assert push(conn, "welch approximation", seen=(f"c{head}",)).refs == ()


def test_a_concept_hit_carries_its_newest_note(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    c = kn.find_or_add_concept("kriging", stats, provenance=STATED).id
    kn.add_evidence(
        c, "shown", "heard_of", note="asked what it is", writer="consolidator", provenance=OBSERVED
    )
    clock.advance(timedelta(days=2))
    newest = kn.add_evidence(
        c,
        "shown",
        "understands",
        note="explained the variogram",
        writer="consolidator",
        provenance=OBSERVED,
        independence="hinted",
    ).id
    build_everywhere(conn)  # notes are knowledge, like levels: build mode keeps them
    result = push(conn, "kriging")
    assert lines(result) == [
        f"statistics: kriging understands (concept c{c}, shown, last 2026-10)",
        f"evidence (concept c{c}): "
        f'shown understands · hinted · 2026-10-03: "explained the variogram"'
        f" (v{newest})",
    ]
    assert result.refs == (f"c{c}", f"v{newest}")


def test_a_said_level_also_shows_the_newest_shown_work(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    c = kn.find_or_add_concept("kriging", stats, provenance=STATED).id
    old = kn.add_evidence(
        c, "shown", "heard_of", note="asked what it is", writer="consolidator", provenance=OBSERVED
    ).id
    clock.advance(timedelta(days=1))
    work = kn.add_evidence(
        c,
        "shown",
        "understands",
        note="mapped the samples, with hints",
        writer="consolidator",
        provenance=OBSERVED,
        independence="hinted",
    ).id
    clock.advance(timedelta(days=1))
    claim = kn.add_evidence(
        c, "said", "can_apply", note="said uses it weekly", writer="consolidator", provenance=STATED
    ).id
    result = push(conn, "kriging")
    shown_line = (
        f"evidence (concept c{c}): shown understands · hinted · 2026-10-02:"
        f' "mapped the samples, with hints" (v{work})'
    )
    said_line = (
        f'evidence (concept c{c}): said can_apply · unaided · 2026-10-03: "said uses it weekly"'
        f" (v{claim})"
    )
    assert lines(result)[1:] == [shown_line, said_line]  # what was seen first, the claim last
    assert f"v{old}" not in result.refs
    level_and_work = len(lines(result)[0]) + len(shown_line)
    tight = push(conn, "kriging", budget=max(50, (level_and_work + 60) // 3))
    assert shown_line in lines(tight)  # a tight budget cuts the claim, not the work
    assert said_line not in lines(tight)
    only_work = push(conn, "kriging", seen=(f"c{c}", f"v{claim}"))
    assert lines(only_work) == [shown_line]
    only_claim = push(conn, "kriging", seen=(f"c{c}", f"v{work}"))
    assert lines(only_claim) == [said_line]


def test_shown_work_on_a_merged_concept_counts(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    head = kn.find_or_add_concept("kriging", stats, provenance=STATED).id
    old = kn.find_or_add_concept("kriging interpolation", stats, provenance=STATED).id
    work = kn.add_evidence(
        old,
        "shown",
        "understands",
        note="mapped the samples",
        writer="consolidator",
        provenance=OBSERVED,
    ).id
    kn.merge(old, head, provenance=STATED)
    clock.advance(timedelta(days=1))
    kn.add_evidence(
        head, "said", "can_apply", note="said uses it", writer="consolidator", provenance=STATED
    )
    assert f"v{work}" in push(conn, "kriging").refs


def test_a_said_level_without_shown_work_has_one_note(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    c = kn.find_or_add_concept("kriging", stats, provenance=STATED).id
    kn.add_evidence(
        c, "said", "can_apply", note="said uses it weekly", writer="consolidator", provenance=STATED
    )
    assert sum(x.startswith("evidence ") for x in lines(push(conn, "kriging"))) == 1


def test_a_tight_budget_keeps_the_level_and_drops_the_note(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    c = kn.find_or_add_concept("kriging", stats, provenance=STATED).id
    kn.add_evidence(
        c, "shown", "understands", note="n" * 200, writer="consolidator", provenance=OBSERVED
    )
    result = push(conn, "kriging", budget=50)
    assert (
        lines(result)[0] == f"statistics: kriging understands (concept c{c}, shown, last 2026-10)"
    )
    assert result.refs == (f"c{c}",)  # the note waits for the next prompt
    assert result.truncated


def test_a_note_comes_once_whoever_showed_the_concept(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    c = kn.find_or_add_concept("kriging", stats, provenance=STATED).id
    v = kn.add_evidence(
        c, "shown", "understands", note="explained it", writer="consolidator", provenance=OBSERVED
    ).id
    note = lines(push(conn, "kriging", seen=(f"c{c}",)))  # listed earlier by a domain hit
    assert note == [
        f'evidence (concept c{c}): shown understands · unaided · 2026-10-01: "explained it" (v{v})'
    ]
    assert push(conn, "kriging", seen=(f"c{c}", f"v{v}")) == Push("", 0, (), False)


def test_concepts_listed_by_a_domain_hit_carry_no_note(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    concept(kn, "kriging", stats)
    assert not any(x.startswith("evidence ") for x in lines(push(conn, "statistics")))


# --- a domain hit ---


def test_a_domain_hit_lists_recent_concepts(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    ids = []
    for name, level in (
        ("anova", "heard_of"),
        ("pca", "understands"),
        ("kriging", "can_apply"),
        ("bootstrap", "can_explain"),
        ("regression", "understands"),
        ("lasso", "heard_of"),
        ("ridge", "can_apply"),
    ):
        ids.append(concept(kn, name, stats, level))
        if name == "anova":  # the oldest evidence, so beyond the cap
            wrong(kn, ids[0], "thinks anova compares variances only")
        clock.advance(timedelta(days=1))
    concept(kn, "kmeans", stats, None)
    result = push(conn, "statistics")
    first = lines(result)[0]
    assert first.startswith("statistics: ridge can_apply (c")
    names = [part.split(" ")[0] for part in first.removeprefix("statistics: ").split(" · ")]
    assert names == ["ridge", "lasso", "regression", "bootstrap", "kriging", "pca", "anova"]
    assert (
        lines(result)[1]
        == f"misconception (open): thinks anova compares variances only (concept c{ids[0]})"
    )
    assert set(result.refs) == {f"c{i}" for i in ids}  # 6 recent + the one with a misconception


def test_a_domain_hit_at_the_cap_and_ties(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    ids = [concept(kn, f"name{i}x", stats, "understands") for i in range(6)]  # one instant
    raised = concept(kn, "lasso", stats, "can_explain")
    result = push(conn, "statistics")
    first = lines(result)[0].removeprefix("statistics: ")
    names = [part.split(" ")[0] for part in first.split(" · ")]
    assert names == ["lasso", *[f"name{i}x" for i in range(5)]]  # level, then id
    assert len(lines(result)) == 1
    assert f"c{raised}" in result.refs
    assert f"c{ids[5]}" not in result.refs


def test_a_domain_hit_skips_what_was_shown(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    t = concept(kn, "t-test", stats)
    anova = concept(kn, "anova", stats)
    wrong(kn, anova, "thinks anova compares variances only")
    both = push(conn, "statistics t-test")  # one call: concept and domain hit
    text = both.text
    assert text.count("t-test can_apply") == 1
    assert text.count("thinks anova") == 1
    v = f"v{kn.tree_evidence(t)[0].id}"  # the t-test hit's newest note
    assert sorted(both.refs) == sorted([f"c{t}", f"c{anova}", v])
    assert push(conn, "statistics", seen=both.refs).refs == ()


# --- learn[domain] ---


def test_domain_exceptions_follow_the_topic(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    t = concept(kn, "t-test", stats)
    glob = learning(conn, "short", key="learning.depth")
    depth = learning(conn, "detailed", key="learning.depth", domain_id=stats)
    note = learning(conn, "chess analogies", domain_id=stats)
    learning(conn, "diagrams", key="learning.format")
    learning(conn, "diagrams", key="learning.format", domain_id=stats)  # same as global
    order = learning(conn, "example_first", key="learning.order", domain_id=stats)
    result = push(conn, "t-test and statistics")
    [learn_line] = [x for x in lines(result) if x.startswith("learn[")]
    assert learn_line == (
        f"learn[statistics]: order example_first ({order})"
        f" · depth detailed ({depth}; global short) · chess analogies ({note})"
    )
    assert sum(line.startswith("learn[") for line in lines(result)) == 1
    assert glob not in result.refs
    later = push(conn, "statistics", seen=(f"c{t}", order, note))
    assert lines(later) == [f"learn[statistics]: depth detailed ({depth}; global short)"]


def test_no_domain_lines_in_build_mode(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    concept(kn, "t-test", stats)
    learning(conn, "detailed", key="learning.depth", domain_id=stats)
    plot = (
        memory(conn).add_episode(EpisodeKind.PROJECT, "plot-app", provenance=STATED, path=HERE).id
    )
    learning(conn, "build", key="learning.mode", episode_id=plot)
    assert not any(line.startswith("learn[") for line in lines(push(conn, "t-test", cwd=HERE)))
    assert any(line.startswith("learn[") for line in lines(push(conn, "t-test", cwd="/elsewhere")))


# --- facts ---


def test_learning_fact_hits_drop_in_build_mode(conn: sqlite3.Connection, stats: int) -> None:
    lf = learning(conn, "walrus diagrams", domain_id=stats)
    tool = (
        memory(conn)
        .add_fact("walrus editor", Category.TOOLING, provenance=STATED, confidence=0.9)
        .fact.id
    )
    assert set(push(conn, "walrus").refs) == {lf, f"f{tool}"}
    build_everywhere(conn)
    assert push(conn, "walrus").refs == (f"f{tool}",)


def test_project_records_still_come_first(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    concept(kn, "kriging", stats)
    plot = (
        memory(conn).add_episode(EpisodeKind.PROJECT, "plot-app", provenance=STATED, path=HERE).id
    )
    fact = (
        memory(conn)
        .add_fact(
            "kriging maps for the lab",
            Category.SITUATION,
            provenance=STATED,
            confidence=0.9,
            episode_id=plot,
        )
        .fact.id
    )
    first = lines(push(conn, "kriging", cwd=HERE))[0]
    assert f"(f{fact})" in first


# --- budget, log, off switch ---


def test_a_concept_item_too_big_is_skipped_and_its_evidence_line_still_shows(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    """Wave 2, A5.9: a too-big item no longer hides what is ranked after it; the evidence
    line names its concept, so it reads on its own."""
    t = concept(kn, "t-test", stats)
    wrong(kn, t, "n" * 200)
    result = push(conn, "t-test", budget=50)
    shown = lines(result)
    assert shown[-1] == "… +1 more (recall)"  # the concept item, cut whole
    assert all("n" * 50 not in line for line in shown)
    assert all(not r.startswith("c") for r in result.refs)


def test_the_log_stops_repeats(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    t = concept(kn, "t-test", stats)
    Sessions(conn, FixedClock(NOW)).start(
        "a", cwd="/x", transcript_src=None, source=StartSource.STARTUP
    )
    first = push_for_prompt(
        conn, FixedClock(NOW), ZONE, session_id=1, prompt="t-test", cwd=None, languages=("en",)
    )
    assert first.refs[0] == f"c{t}"
    again = push_for_prompt(
        conn, FixedClock(NOW), ZONE, session_id=1, prompt="t-test", cwd=None, languages=("en",)
    )
    assert again == Push("", 0, (), False)


def test_without_knowledge_no_concepts(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    concept(kn, "t-test", stats)
    assert push(conn, "t-test statistics", knowledge=False) == Push("", 0, (), False)


# --- mode facts and build mode (wave 2, A5.3) ---


def test_a_mode_fact_is_never_pushed_as_a_fact(conn: sqlite3.Connection) -> None:
    """Its search body holds `learning mode`: a prompt about building or learning matched it,
    and it came out as a bare `build (f1)` line, another project's mode included."""
    other = memory(conn).add_episode(
        EpisodeKind.PROJECT, "elsewhere", provenance=STATED, path="/home/example/other"
    )
    learning(conn, "build", key="learning.mode", episode_id=other.id)
    for prompt in ("build the CSV export", "learning mode", "elsewhere project"):
        assert not any(line.startswith("build (") for line in lines(push(conn, prompt, cwd=HERE)))
        assert all("learning.mode" not in line for line in lines(push(conn, prompt, cwd=HERE)))


def test_an_episode_hit_in_build_mode_shows_no_learning_facts(conn: sqlite3.Connection) -> None:
    build_everywhere(conn)
    thesis = memory(conn).add_episode(EpisodeKind.EDUCATION, "thesis", provenance=STATED)
    learning(conn, "likes worked examples for the thesis", episode_id=thesis.id)
    shown = lines(push(conn, "thesis", cwd=HERE))
    assert shown
    assert all("worked examples" not in line for line in shown)


def test_a_domain_setting_hit_is_its_learn_line(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    """Wave 2, A5.R4: it was pushed as a bare `detailed (f2)`, which then hid its line."""
    learning(conn, "short", key="learning.depth")
    depth = learning(conn, "detailed", key="learning.depth", domain_id=stats)
    assert lines(push(conn, "give me a detailed walkthrough")) == [
        f"learn[statistics]: depth detailed ({depth}; global short)"
    ]
