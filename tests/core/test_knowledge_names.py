"""`Knowledge.add_names` / `remove_names` (study import cycle 4b): a concept that already
exists gains aliases and keywords in place, never twice, with one `confirmed` event that lists
only what it added; `remove_names` (a revert) takes exactly those away. Example user only."""

import json
import sqlite3
from datetime import UTC, datetime

import pytest

from memjoin.core.checks import Field, Refused, max_length
from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.knowledge import Knowledge, format_added, parse_added
from memjoin.core.memory import Provenance, Source

NOW = datetime(2026, 12, 3, 9, tzinfo=UTC)
STATED = Provenance(Source.STATED)


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, FixedClock(NOW))


def domain(kn: Knowledge, name: str = "statistics") -> int:
    return kn.find_or_add_domain(name, provenance=STATED).id


def concept(
    kn: Knowledge,
    name: str = "t-test",
    aliases: tuple[str, ...] = (),
    keywords: str | None = None,
    domain_name: str = "statistics",
) -> int:
    d = domain(kn, domain_name)
    return kn.find_or_add_concept(name, d, aliases=aliases, keywords=keywords, provenance=STATED).id


def raw(conn: sqlite3.Connection, concept_id: int) -> tuple[str, str | None]:
    found = conn.execute(
        "SELECT aliases, keywords FROM concepts WHERE id = ?", (concept_id,)
    ).fetchone()
    return found[0], found[1]


def events(conn: sqlite3.Connection, concept_id: int) -> list[tuple[str, str | None]]:
    return [
        (r[0], r[1])
        for r in conn.execute(
            "SELECT action, reason FROM record_events WHERE concept_id = ? ORDER BY id",
            (concept_id,),
        )
    ]


def search_rows(conn: sqlite3.Connection, concept_id: int) -> list[tuple[str, str | None]]:
    return [
        (r[0], r[1])
        for r in conn.execute(
            "SELECT body, keywords FROM search_docs WHERE kind = 'concept' AND ref_id = ?",
            (concept_id,),
        )
    ]


# --- add_names -------------------------------------------------------------------------------


def test_new_names_are_added_in_place(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, aliases=("ttest",), keywords="mean")
    added = kn.add_names(c, aliases=["Student T-Test"], keywords=["p-value"], provenance=STATED)
    assert (added.aliases, added.keywords, added.taken, added.too_long) == (
        ("student t-test",),
        ("p-value",),
        (),
        (),
    )
    assert raw(conn, c) == (json.dumps(["ttest", "student t-test"]), "mean, p-value")
    assert conn.execute("SELECT count(*) FROM concepts").fetchone()[0] == 1
    assert search_rows(conn, c) == [("t-test ttest student t-test", "mean, p-value")]
    reason = format_added(("student t-test",), ("p-value",))
    assert events(conn, c) == [("created", None), ("confirmed", reason)]
    assert parse_added(reason) == (("student t-test",), ("p-value",))


def test_the_event_carries_the_run(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    run = conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, provider) "
        "VALUES ('u', '2026-12-03T09:00:00Z', 'study-import')"
    ).lastrowid
    kn.add_names(c, aliases=["z"], provenance=Provenance(Source.OBSERVED, run_id=run))
    found = conn.execute(
        "SELECT run_id FROM record_events WHERE concept_id = ? AND action = 'confirmed'", (c,)
    ).fetchone()
    assert found[0] == run


@pytest.mark.parametrize(
    ("aliases", "keywords"),
    [
        (["T-Test ", "ttest", " TTEST"], ["Mean"]),
        ([], []),
        (["t-test"], ["mean "]),
    ],
)
def test_names_already_held_write_nothing(
    conn: sqlite3.Connection, kn: Knowledge, aliases: list[str], keywords: list[str]
) -> None:
    c = concept(kn, aliases=("ttest",), keywords="mean")
    before = raw(conn, c)
    added = kn.add_names(c, aliases=aliases, keywords=keywords, provenance=STATED)
    assert (added.aliases, added.keywords, added.taken, added.too_long) == ((), (), (), ())
    assert raw(conn, c) == before
    assert events(conn, c) == [("created", None)]


def test_a_name_given_twice_is_added_once(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    added = kn.add_names(c, aliases=["a b", "A  B"], keywords=["x", "X", "y"], provenance=STATED)
    assert (added.aliases, added.keywords) == (("a b",), ("x", "y"))
    assert raw(conn, c) == ('["a b"]', "x, y")


def test_a_name_of_another_concept_is_taken(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    concept(kn, "anova", aliases=("analysis of variance",))
    concept(kn, "z-test", domain_name="probability")  # another domain: free
    added = kn.add_names(
        c, aliases=["anova", "analysis of variance", "z-test", "welch"], provenance=STATED
    )
    assert added.aliases == ("z-test", "welch")
    assert added.taken == ("anova", "analysis of variance")
    assert json.loads(raw(conn, c)[0]) == ["z-test", "welch"]


def test_merged_and_retracted_names(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    into_c = concept(kn, "ttest2")
    into_other = concept(kn, "f-test")
    other = concept(kn, "anova")
    gone = concept(kn, "chi square")
    kn.merge(into_c, c, provenance=STATED)
    kn.merge(into_other, other, provenance=STATED)
    kn.retract_concept(gone, "wrong", provenance=STATED)
    added = kn.add_names(c, aliases=["ttest2", "f-test", "chi square"], provenance=STATED)
    assert added.aliases == ("chi square",)  # a retracted name is free
    assert added.taken == ("f-test",)  # it leads to anova
    # ttest2 leads here already: held, not taken


def test_keywords_up_to_the_limit(conn: sqlite3.Connection, kn: Knowledge) -> None:
    limit = max_length(Field.KEYWORDS)
    start = "k" * (limit - 10)  # 290
    c = concept(kn, keywords=start)
    # ", " + 8 characters = 300 exactly: fits; then nothing more fits
    added = kn.add_names(c, keywords=["a" * 8, "b", "cc"], provenance=STATED)
    assert added.keywords == ("a" * 8,)
    assert added.too_long == ("b", "cc")
    assert raw(conn, c)[1] == f"{start}, {'a' * 8}"
    assert len(raw(conn, c)[1] or "") == limit
    d = concept(kn, "anova", keywords="k" * (limit - 9))  # 291 + 2 + 8 = 301
    assert kn.add_names(d, keywords=["a" * 8], provenance=STATED).too_long == ("a" * 8,)


def test_keywords_on_a_concept_with_none(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    kn.add_names(c, keywords=["Mean", "p-value"], provenance=STATED)
    assert raw(conn, c)[1] == "Mean, p-value"  # stored as given; compared without case


@pytest.mark.parametrize("state", ["retracted", "merged", "missing"])
def test_only_a_current_concept_gains_names(
    conn: sqlite3.Connection, kn: Knowledge, state: str
) -> None:
    c = concept(kn)
    if state == "retracted":
        kn.retract_concept(c, "wrong", provenance=STATED)
    elif state == "merged":
        kn.merge(c, concept(kn, "anova"), provenance=STATED)
    target = 999 if state == "missing" else c
    before = conn.execute("SELECT count(*) FROM record_events").fetchone()[0]
    with pytest.raises((InvalidOperation, RecordNotFound)):
        kn.add_names(target, aliases=["z"], provenance=STATED)
    assert conn.execute("SELECT count(*) FROM record_events").fetchone()[0] == before


def test_a_refused_name_writes_nothing(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    before = raw(conn, c)
    secret = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
    with pytest.raises(Refused):
        kn.add_names(c, aliases=["welch", secret], provenance=STATED)
    with pytest.raises(Refused):
        kn.add_names(c, aliases=["welch"], keywords=[f"key {secret}"], provenance=STATED)
    assert raw(conn, c) == before
    assert events(conn, c) == [("created", None)]


def test_a_keyword_with_a_comma_is_refused(kn: Knowledge) -> None:
    c = concept(kn)
    with pytest.raises(InvalidOperation):
        kn.add_names(c, keywords=["a, b"], provenance=STATED)
    with pytest.raises(InvalidOperation):
        kn.add_names(c, keywords=["  "], provenance=STATED)


def test_many_names(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    names = [f"name {i:02d} " + "x" * 70 for i in range(50)]
    added = kn.add_names(c, aliases=names, keywords=[f"w{i}" for i in range(15)], provenance=STATED)
    assert len(added.aliases) == 50
    reason = events(conn, c)[-1][1]
    assert parse_added(reason) == (tuple(names), tuple(f"w{i}" for i in range(15)))
    assert kn.remove_names(c, reason or "", provenance=STATED, reason="run r1 reverted") == 65
    assert raw(conn, c) == ("[]", None)


# --- parse_added -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reason",
    [
        None,
        "x",
        "added ",
        'added {"aliases": ["a"]}',
        'added {"aliases": ["a"], "keywords": [], "more": []}',
        'added {"aliases": "a", "keywords": []}',
        'added {"aliases": [1], "keywords": []}',
        'added ["a"]',
        "confidence 0.5 -> 0.7",
        'added {"aliases": [], "keywords": []}',  # nothing added: never written
    ],
)
def test_parse_added_is_strict(reason: str | None) -> None:
    assert parse_added(reason) is None


def test_format_added_round_trips_any_text() -> None:
    aliases, keywords = ('æøå "q"', "a,b"), ("c:d",)
    assert parse_added(format_added(aliases, keywords)) == (aliases, keywords)


# --- remove_names ----------------------------------------------------------------------------


def test_remove_takes_exactly_what_was_added(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, aliases=("ttest", "æ"), keywords="p-value test,mean")
    before = raw(conn, c)
    kn.add_names(c, aliases=["welch"], keywords=["p-value"], provenance=STATED)
    reason = events(conn, c)[-1][1] or ""
    assert kn.remove_names(c, reason, provenance=STATED, reason="run r1 reverted") == 2
    assert raw(conn, c) == before  # the raw text, its own format kept
    assert events(conn, c)[-1] == ("restored", "run r1 reverted")
    assert search_rows(conn, c) == [("t-test ttest æ", "p-value test,mean")]


def test_remove_back_to_no_keywords(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    kn.add_names(c, keywords=["mean"], provenance=STATED)
    first = events(conn, c)[-1][1] or ""
    kn.add_names(c, keywords=["p-value"], provenance=STATED)
    assert kn.remove_names(c, first, provenance=STATED, reason="run r1 reverted") == 1
    assert raw(conn, c) == ("[]", "p-value")  # the later names stay, in order
    second = events(conn, c)[-2][1] or ""
    kn.remove_names(c, second, provenance=STATED, reason="run r2 reverted")
    assert raw(conn, c) == ("[]", None)


def test_remove_keeps_the_order_of_the_rest(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, aliases=("a",))
    kn.add_names(c, aliases=["b", "c"], provenance=STATED)
    kn.add_names(c, aliases=["d"], provenance=STATED)
    first = events(conn, c)[1][1] or ""
    kn.remove_names(c, first, provenance=STATED, reason="run r1 reverted")
    assert raw(conn, c)[0] == '["a", "d"]'


def test_remove_what_is_gone_writes_nothing(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn)
    kn.add_names(c, aliases=["b"], provenance=STATED)
    reason = events(conn, c)[-1][1] or ""
    assert kn.remove_names(c, reason, provenance=STATED, reason="run r1 reverted") == 1
    n = len(events(conn, c))
    assert kn.remove_names(c, reason, provenance=STATED, reason="run r1 reverted") == 0
    assert len(events(conn, c)) == n


@pytest.mark.parametrize("state", ["retracted", "merged"])
def test_remove_works_on_any_status(conn: sqlite3.Connection, kn: Knowledge, state: str) -> None:
    c = concept(kn)
    kn.add_names(c, aliases=["welch"], provenance=STATED)
    reason = events(conn, c)[-1][1] or ""
    head = concept(kn, "anova")
    if state == "retracted":
        kn.retract_concept(c, "wrong", provenance=STATED)
    else:
        kn.merge(c, head, provenance=STATED)
    assert kn.remove_names(c, reason, provenance=STATED, reason="run r1 reverted") == 1
    assert raw(conn, c)[0] == "[]"
    d = kn.domain_named("statistics")
    assert d is not None
    assert kn.find_concept("welch", d.id) is None  # no longer leads to the head


def test_remove_refuses_a_reason_it_cannot_read(kn: Knowledge) -> None:
    c = concept(kn)
    with pytest.raises(InvalidOperation):
        kn.remove_names(c, "x", provenance=STATED, reason="run r1 reverted")
