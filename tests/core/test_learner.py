"""`learner_context` (slice 4 cycle 13, design chunk 7 "`get_learner_context`"): the learning
part of the push on demand, also in build mode."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.learner import HEADER, NO_MATCH, learner_context
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.push import build_push
from memjoin.core.query import build_query
from memjoin.core.search import Fts5Search

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
OBSERVED = Provenance(Source.OBSERVED)
HERE = "/home/example/plot-app"
NL = chr(10)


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
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, FixedClock(datetime(2026, 10, 1, 12, tzinfo=UTC)))


@pytest.fixture
def stats(kn: Knowledge) -> int:
    return kn.find_or_add_domain("statistics", provenance=STATED).id


def memory(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), ZONE)


def context(conn: sqlite3.Connection, topic: str, **kw: object) -> list[str]:
    text = learner_context(conn, FixedClock(NOW), ZONE, topic=topic, **kw).text  # type: ignore[arg-type]
    head, *rest = text.split(NL)
    assert head == HEADER
    return rest


def concept(kn: Knowledge, name: str, domain: int, level: str | None = "can_apply") -> int:
    c = kn.find_or_add_concept(name, domain, provenance=STATED)
    if level is not None:
        kn.add_evidence(
            c.id, "shown", level, note="used it", writer="consolidator", provenance=OBSERVED
        )
    return c.id


def learning(conn: sqlite3.Connection, text: str, **kw: object) -> str:
    added = memory(conn).add_fact(text, Category.LEARNING, provenance=STATED, confidence=0.9, **kw)  # type: ignore[arg-type]
    return f"f{added.fact.id}"


def seeded(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> dict[str, str]:
    sd = concept(kn, "std dev", stats, "heard_of")
    t = concept(kn, "t-test", stats)
    kn.relate(t, "requires", sd, source="model", provenance=STATED)
    kn.add_evidence(
        t,
        "misconception",
        None,
        note="thinks a p-value is the chance H0 is true",
        writer="consolidator",
        provenance=OBSERVED,
    )
    return {
        "t": f"c{t}",
        "t_v": f"v{kn.tree_evidence(t)[0].id}",
        "sd": f"c{sd}",
        "order": learning(conn, "example_first", key="learning.order"),
        "depth": learning(conn, "short", key="learning.depth"),
        "stats_depth": learning(conn, "detailed", key="learning.depth", domain_id=stats),
    }


def expected(i: dict[str, str], conn: sqlite3.Connection, kn: Knowledge) -> list[str]:
    t = kn.concept(int(i["t"][1:]))
    return [
        f"learn: order example_first ({i['order']}) · depth short ({i['depth']})"
        " · check questions occasional (default)",
        f"statistics: t-test {t.level} (concept {i['t']}, shown, last 2026-10)",
        f"misconception (open): thinks a p-value is the chance H0 is true (concept {i['t']})",
        *(
            [f"gap: t-test needs std dev heard_of (concept {i['sd']})"]
            if kn.concept_view(t.id).gaps
            else []
        ),
        f"learn[statistics]: depth detailed ({i['stats_depth']}; global short)",
        f"evidence (concept {i['t']}): "
        f'shown can_apply · unaided · 2026-10-01: "used it" ({i["t_v"]})',
    ]


def test_learn_mode(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    i = seeded(conn, kn, stats)
    assert context(conn, "t-test") == expected(i, conn, kn)
    result = learner_context(conn, FixedClock(NOW), ZONE, topic="t-test")
    assert set(result.refs) == {i["t"], i["t_v"], i["order"], i["depth"], i["stats_depth"]}


def test_build_mode_still_teaches_on_request(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    i = seeded(conn, kn, stats)
    learning(conn, "build", key="learning.mode")
    lines = context(conn, "t-test")
    assert lines[0] == "mode: build (no teaching unless asked)"
    rest = expected(i, conn, kn)
    rest[0] = rest[0].removesuffix(" · check questions occasional (default)")  # build: none
    assert lines[1:] == rest


@pytest.mark.parametrize(
    ("cwd", "build"), [(HERE, True), (HERE + "/src/deep", True), ("/home/example/thesis", False)]
)
def test_project_mode_comes_from_cwd(
    conn: sqlite3.Connection, kn: Knowledge, stats: int, cwd: str, build: bool
) -> None:
    seeded(conn, kn, stats)
    plot = memory(conn).add_episode(EpisodeKind.PROJECT, "plot-app", provenance=STATED, path=HERE)
    learning(conn, "build", key="learning.mode", episode_id=plot.id)
    first = context(conn, "t-test", cwd=cwd)[0]
    assert (first == "mode: build in this project (no teaching unless asked)") is build
    assert not first.startswith("mode:") or build


def test_no_match(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    i = seeded(conn, kn, stats)
    lines = context(conn, "kriging walrus")
    assert lines == [
        f"learn: order example_first ({i['order']}) · depth short ({i['depth']})"
        " · check questions occasional (default)",
        NO_MATCH,
    ]
    assert "kriging" not in NL.join(lines)


def test_nothing_stored(conn: sqlite3.Connection) -> None:
    assert context(conn, "t-test") == ["learn: check questions occasional (default)", NO_MATCH]


def test_hidden_concepts_never_show(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    gone = concept(kn, "anova", stats)
    kn.retract_concept(gone, "never true", provenance=STATED)
    concept(kn, "kriging", stats, None)
    head = concept(kn, "bootstrap", stats)
    old = concept(kn, "bootstrap sampling", stats)
    kn.merge(old, head, provenance=STATED)
    lines = context(conn, "anova kriging bootstrap sampling")
    concept_lines = [x for x in lines if x.startswith("statistics: ")]
    assert concept_lines == [
        f"statistics: bootstrap can_apply (concept c{head}, shown, last 2026-10)"
    ]


def test_one_learn_line_per_domain_with_its_first_item(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    concept(kn, "anova", stats)
    concept(kn, "kriging", stats)
    learning(conn, "detailed", key="learning.depth", domain_id=stats)
    lines = context(conn, "anova kriging")
    assert sum(x.startswith("learn[statistics]") for x in lines) == 1
    first = next(n for n, x in enumerate(lines) if x.startswith("statistics: "))
    after = [x for x in lines[first + 1 :] if not x.startswith("evidence ")]
    assert after[0].startswith("learn[statistics]")  # joined to the first item, after its notes


def test_a_domain_without_levelled_concepts_still_shows_its_exceptions(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    """Wave 2, A5.6: the `learn[…]` line came only after a record's own lines, so a domain
    with no levelled concept never showed how the user wants to learn it."""
    learning(conn, "detailed", key="learning.depth", domain_id=stats)
    lines = context(conn, "statistics")
    assert sum(x.startswith("learn[statistics]: depth detailed") for x in lines) == 1
    assert NO_MATCH not in lines


def test_two_domains_one_with_an_exception(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    chess = kn.find_or_add_domain("chess", provenance=STATED).id
    learning(conn, "detailed", key="learning.depth", domain_id=stats)
    concept(kn, "openings", chess)
    lines = context(conn, "statistics chess")
    assert sum(x.startswith("learn[statistics]") for x in lines) == 1
    assert not any(x.startswith("learn[chess]") for x in lines)


def test_a_domain_without_exceptions_or_concepts_is_no_match(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    lines = context(conn, "statistics")
    assert lines[-1] == NO_MATCH
    assert not any(x.startswith("learn[") for x in lines)


def test_domain_hit(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    for name in ("anova", "pca", "kriging"):
        concept(kn, name, stats)
    lines = context(conn, "statistics")
    assert lines[1].startswith("statistics: ")
    assert lines[1].count(" · ") == 2


@pytest.mark.parametrize("budget", [49, 1001])
def test_budget_out_of_range(conn: sqlite3.Connection, budget: int) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        learner_context(conn, FixedClock(NOW), ZONE, topic="x", max_tokens=budget)


def test_a_small_budget_cuts_whole_items(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    seeded(conn, kn, stats)
    for name in ("anova", "pca", "kriging", "bootstrap"):
        concept(kn, name, stats)
    result = learner_context(
        conn, FixedClock(NOW), ZONE, topic="t-test anova pca kriging bootstrap", max_tokens=50
    )
    assert result.tokens <= 50
    assert result.truncated
    assert result.text.split(NL)[-1].startswith("… +")
    shown = result.text
    assert all(r in shown for r in result.refs)
    big = learner_context(conn, FixedClock(NOW), ZONE, topic="t-test anova", max_tokens=1000)
    assert not big.truncated


@pytest.mark.parametrize("topic", ['"t-test" AND NEAR( * -x', "?!", "the and of", "", "   "])
def test_any_topic_text_is_safe(
    conn: sqlite3.Connection, kn: Knowledge, stats: int, topic: str
) -> None:
    concept(kn, "pca", stats)
    assert context(conn, topic)[-1] == NO_MATCH


def note(kn: Knowledge, concept_id: int, kind: str, level: str | None, text: str, **kw: str) -> int:
    return kn.add_evidence(
        concept_id, kind, level, note=text, writer="consolidator", provenance=OBSERVED, **kw
    ).id


def evidence_lines(lines: list[str]) -> list[str]:
    return [x for x in lines if x.startswith("evidence ")]


def test_a_concept_hit_shows_its_latest_two_notes(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    c = concept(kn, "kriging", stats, None)
    first = note(kn, c, "shown", "heard_of", "asked what kriging is")
    second = note(kn, c, "shown", "understands", "explained the variogram", independence="hinted")
    note(kn, c, "misconception", None, "thinks kriging needs a grid")
    third = note(kn, c, "said", "can_apply", "said uses it weekly")
    gone = note(kn, c, "shown", "can_explain", "taught it")
    kn.retract_evidence(gone, "misread", provenance=STATED)
    lines = context(conn, "kriging")
    assert evidence_lines(lines) == [
        f"evidence (concept c{c}): "
        f'said can_apply · unaided · 2026-10-01: "said uses it weekly" (v{third})',
        f"evidence (concept c{c}): "
        f'shown understands · hinted · 2026-10-01: "explained the variogram"'
        f" (v{second})",
    ]
    assert f"v{first}" not in "\n".join(lines)
    result = learner_context(conn, FixedClock(NOW), ZONE, topic="kriging")
    assert {f"v{third}", f"v{second}"} <= set(result.refs)


def test_notes_follow_a_merge_and_skip_domain_hits(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    head = concept(kn, "anova", stats, None)
    old = concept(kn, "variance analysis", stats, None)
    piece = note(kn, old, "shown", "understands", "ran a one-way anova")
    kn.merge(old, head, provenance=STATED)
    assert evidence_lines(context(conn, "anova")) == [
        f"evidence (concept c{head}): "
        f'shown understands · unaided · 2026-10-01: "ran a one-way anova"'
        f" (v{piece})"
    ]
    assert evidence_lines(context(conn, "statistics")) == []  # a domain lists, it doesn't detail


def test_notes_come_once_even_after_a_domain_hit(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    c = concept(kn, "kriging", stats, None)
    piece = note(kn, c, "shown", "understands", "explained the variogram")
    lines = context(conn, "statistics statistics kriging")  # the domain ranks first
    assert evidence_lines(lines) == [
        f"evidence (concept c{c}): "
        f'shown understands · unaided · 2026-10-01: "explained the variogram"'
        f" (v{piece})"
    ]


def test_notes_go_last_so_a_tight_budget_drops_them_first(
    conn: sqlite3.Connection, kn: Knowledge, stats: int
) -> None:
    a = concept(kn, "kriging", stats, None)
    b = concept(kn, "anova", stats, None)
    for c in (a, b):
        note(kn, c, "shown", "understands", "n" * 190)
    full = context(conn, "kriging anova", max_tokens=1000)
    first_note = next(i for i, x in enumerate(full) if x.startswith("evidence "))
    assert all(x.startswith("evidence ") for x in full[first_note:])
    tight = learner_context(conn, FixedClock(NOW), ZONE, topic="kriging anova", max_tokens=150)
    assert tight.tokens <= 150
    assert f"c{a}" in tight.refs
    assert f"c{b}" in tight.refs  # both levels kept
    assert tight.truncated
    assert tight.text.count("evidence (") < 2  # notes go first


def test_notes_are_newest_first_by_time(conn: sqlite3.Connection, stats: int) -> None:
    clock = FixedClock(datetime(2026, 10, 1, 12, tzinfo=UTC))
    kn = Knowledge(conn, clock)
    c = kn.find_or_add_concept("kriging", stats, provenance=STATED).id
    later_id = note(kn, c, "shown", "heard_of", "asked what it is")
    clock.advance(timedelta(days=3))
    newer = note(kn, c, "shown", "understands", "explained the variogram")
    lines = evidence_lines(context(conn, "kriging"))
    assert [x.split("(v")[-1] for x in lines] == [f"{newer})", f"{later_id})"]
    assert "2026-10-04" in lines[0]


def test_the_push_shows_one_note(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    c = concept(kn, "kriging", stats, None)
    note(kn, c, "shown", "understands", "explained the variogram")
    push = build_push(
        memory(conn),
        Fts5Search(conn),
        build_query("kriging"),
        cwd=None,
        seen=(),
        knowledge=Knowledge(conn, FixedClock(NOW)),
    )
    assert push.text.count("evidence (") == 1  # the push shows only the newest note


def test_seen_doesnt_matter_for_a_pull(conn: sqlite3.Connection, kn: Knowledge, stats: int) -> None:
    t = concept(kn, "t-test", stats)
    once = context(conn, "t-test")
    assert once == context(conn, "t-test")
    assert any(f"(concept c{t}," in x for x in once)


@pytest.mark.parametrize("name", ["R", "Go", "C#"])
def test_a_short_name_is_found(
    conn: sqlite3.Connection, kn: Knowledge, stats: int, name: str
) -> None:
    """Wave 2, A5.R3: the learner is a pull, like recall, so 1- and 2-letter names count."""
    c = concept(kn, name, stats)
    assert any(f"c{c}" in line for line in context(conn, name))
