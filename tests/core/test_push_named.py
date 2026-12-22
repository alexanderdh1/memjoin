"""What the user knows of the concepts a tool's result names (`named_push`; look-up trial,
bench point 8.1: the topic came from a tool's result, not the prompt)."""

import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.push import EMPTY, MAX_NAMED, NAMED_BUDGET, NAMED_HEADER, Push, named_push

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
OBSERVED = Provenance(Source.OBSERVED)


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    c = connect(tmp_path / "memory.db")
    migrate(c, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    return c


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, FixedClock(NOW))


@pytest.fixture
def design(kn: Knowledge) -> int:
    return kn.find_or_add_domain("software design", provenance=STATED).id


def memory(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), ZONE)


def concept(
    kn: Knowledge,
    name: str,
    domain: int,
    *,
    aliases: tuple[str, ...] = (),
    level: str | None = "understands",
) -> str:
    c = kn.find_or_add_concept(name, domain, aliases=aliases, provenance=STATED)
    if level is not None:
        kn.add_evidence(
            c.id, "shown", level, note="used it", writer="consolidator", provenance=OBSERVED
        )
    return f"c{c.id}"


def misunderstood(kn: Knowledge, ref: str, *notes: str) -> None:
    for note in notes:
        kn.add_evidence(
            int(ref[1:]),
            "misconception",
            None,
            note=note,
            writer="consolidator",
            provenance=OBSERVED,
        )


def push(
    conn: sqlite3.Connection,
    text: str,
    *,
    seen: tuple[str, ...] = (),
    budget: int = NAMED_BUDGET,
    languages: tuple[str, ...] = ("en",),
    titles: str = "",
    over: int | None = MAX_NAMED,
    most: int | None = None,
    notes: bool = True,
    cwd: str | None = None,
    line_words: int | None = None,
    often: int | None = None,
) -> Push:
    return named_push(
        memory(conn),
        Knowledge(conn, FixedClock(NOW)),
        text,
        languages=languages,
        seen=seen,
        budget=budget,
        titles=titles,
        over=over,
        most=most,
        notes=notes,
        cwd=cwd,
        line_words=line_words,
        often=often,
    )


def shown(result: Push) -> list[str]:
    """The concepts shown, in the order of their lines."""
    return [r for r in result.refs if r.startswith("c")]


# --- a name, word for word ---


def test_a_text_naming_a_concept_shows_it(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    unit = concept(kn, "unit testing", design)
    result = push(conn, "Prepare unit testing notes")
    lines = result.text.split("\n")
    assert lines[0] == NAMED_HEADER
    assert (
        lines[1]
        == f"software design: unit testing understands (concept {unit}, shown, last 2026-11)"
    )
    assert shown(result) == [unit]
    assert result.tokens > 0
    assert not result.truncated


@pytest.mark.parametrize(
    "text",
    [
        "testing of a unit",
        "unit and testing",
        "unit, testing",
        "unit\ntesting",
        "unit. Testing",
        "unit (testing)",
        "unit,testing",
        "| unit | testing |",
    ],
)
def test_the_words_alone_dont_name_it(
    conn: sqlite3.Connection, kn: Knowledge, design: int, text: str
) -> None:
    concept(kn, "unit testing", design)
    assert push(conn, text) == EMPTY


@pytest.mark.parametrize("text", ["unit-testing", "Unit  Testing", "unit_testing", "UNIT TESTING."])
def test_the_spelling_between_the_words_is_free(
    conn: sqlite3.Connection, kn: Knowledge, design: int, text: str
) -> None:
    unit = concept(kn, "unit testing", design)
    assert shown(push(conn, text)) == [unit]


def test_a_stopword_between_keeps_the_words_apart(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    machine = concept(kn, "state machine", design)
    art = concept(kn, "state of the art", design)
    assert push(conn, "the state of the machine") == EMPTY
    assert shown(push(conn, "a state machine")) == [machine]
    assert shown(push(conn, "State of the art in caching")) == [art]


def test_a_number_is_a_word(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    three = concept(kn, "python 3", design)
    assert push(conn, "python") == EMPTY
    assert push(conn, "Python 2") == EMPTY
    assert shown(push(conn, "Python 3")) == [three]


@pytest.mark.parametrize(
    ("name", "text"),
    [("go", "let's go"), ("c#", "C# hand-in"), ("to do", "things to do"), ("2026", "in 2026")],
)
def test_a_name_that_tells_nothing_never_counts(
    conn: sqlite3.Connection, kn: Knowledge, design: int, name: str, text: str
) -> None:
    concept(kn, name, design)
    assert push(conn, text) == EMPTY


def test_a_short_word_counts_inside_a_longer_name(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    templates = concept(kn, "c++ templates", design)
    assert shown(push(conn, "Read about C++ templates")) == [templates]
    assert push(conn, "c templates") == EMPTY  # the name has a break where `++ ` stands


def test_plural_and_singular_find_each_other(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    cache = concept(kn, "cache", design)
    sockets = concept(kn, "websockets", design)
    assert shown(push(conn, "Two caches")) == [cache]
    assert shown(push(conn, "a websocket lab")) == [sockets]


def test_only_whole_words_and_plural_forms_count(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    concept(kn, "tests", design)
    concept(kn, "class", design)
    assert push(conn, "testing a classification") == EMPTY


def test_an_alias_names_it(conn: sqlite3.Connection, kn: Knowledge) -> None:
    testing = kn.find_or_add_domain("software testing", provenance=STATED).id
    bva = concept(kn, "boundary value analysis", testing, aliases=("bva",))
    assert shown(push(conn, "Testing: coverage, BVA/EP")) == [bva]


def test_a_one_word_name_matches_its_word(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    # Accepted noise (decided 2026-12-21): a generic one-word name matches any text with it.
    review = concept(kn, "review", design)
    assert shown(push(conn, "Review notes")) == [review]


def test_one_name_in_two_domains_names_both(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    other = kn.find_or_add_domain("astronomy", provenance=STATED).id
    first = concept(kn, "observer", design)
    second = concept(kn, "observer", other)
    assert shown(push(conn, "the observer")) == [first, second]


def test_the_longest_name_wins(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    testing = concept(kn, "testing", design)
    unit = concept(kn, "unit testing", design)
    assert shown(push(conn, "Unit testing hand-in")) == [unit]
    assert shown(push(conn, "Unit testing, then more testing")) == [unit, testing]


def test_overlapping_names_both_count(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    first = concept(kn, "event driven", design)
    second = concept(kn, "driven design", design)
    assert shown(push(conn, "event driven design")) == [first, second]


# --- a listing shows nothing ---


def names(kn: Knowledge, design: int, count: int) -> list[str]:
    words = ["cqrs", "websocket", "observer", "mediator", "visitor", "adapter", "decorator"]
    return [concept(kn, word, design) for word in words[:count]]


def test_as_many_as_the_limit_show(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    refs = names(kn, design, MAX_NAMED)
    assert shown(push(conn, "cqrs, websocket, observer and mediator")) == refs


def test_one_more_is_a_listing(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    names(kn, design, MAX_NAMED + 1)
    assert push(conn, "cqrs, websocket, observer, mediator and visitor") == EMPTY


def test_a_concept_counts_once_however_often_and_by_whichever_name(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs = names(kn, design, MAX_NAMED - 1)
    cache = concept(kn, "cache", design, aliases=("caching",))
    text = "cqrs. websocket. observer. " + "cache, caching, caches. " * 5
    assert shown(push(conn, text)) == [cache, *refs]


def test_the_limit_counts_what_is_named_not_what_is_new(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs = names(kn, design, MAX_NAMED + 1)
    assert (
        push(conn, "cqrs, websocket, observer, mediator and visitor", seen=tuple(refs[:4])) == EMPTY
    )


# --- what the context holds, order, budget ---


def test_what_the_context_holds_is_not_repeated(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    cqrs = concept(kn, "cqrs", design)
    socket = concept(kn, "websocket", design)
    assert shown(push(conn, "CQRS hand-in, websocket lab", seen=(cqrs,))) == [socket]
    assert push(conn, "CQRS hand-in", seen=(cqrs,)) == EMPTY


def test_most_mentions_first_then_first_in_the_text_then_id(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    cqrs, socket, observer = names(kn, design, 3)
    assert shown(push(conn, "observer. websocket. cqrs. websocket.")) == [socket, observer, cqrs]
    other = kn.find_or_add_domain("astronomy", provenance=STATED).id
    twin = concept(kn, "observer", other)
    assert shown(push(conn, "the observer")) == [observer, twin]  # a tie: the lower id


def test_a_tight_budget_keeps_the_first_and_says_how_many_are_left(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    _, socket, _ = names(kn, design, 3)
    result = push(conn, "websocket, websocket, cqrs, observer", budget=50)
    assert result.tokens <= 50
    assert result.truncated
    assert shown(result)[:1] == [socket]
    assert result.text.split("\n")[0] == NAMED_HEADER
    assert result.text.split("\n")[-1].endswith("more (recall)")


def test_lines_too_long_for_the_budget_show_nothing(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    wide = kn.find_or_add_domain(
        "a domain with a name about as long as a name may be here", provenance=STATED
    )
    long = " ".join(f"word{i}" for i in range(11))  # a name may hold 80 characters
    c = kn.find_or_add_concept(long, wide.id, provenance=STATED)
    note = "explained every step of it without any help " * 4
    kn.add_evidence(
        c.id, "shown", "understands", note=note, writer="consolidator", provenance=OBSERVED
    )
    assert shown(push(conn, f"About {long} today")) == [f"c{c.id}"]
    assert push(conn, f"About {long} today", budget=50) == EMPTY  # no lone `… +2 more`


@pytest.mark.parametrize("budget", [49, 401])
def test_a_budget_outside_the_range_is_refused(conn: sqlite3.Connection, budget: int) -> None:
    with pytest.raises(ValueError, match="budget"):
        push(conn, "anything", budget=budget)


@pytest.mark.parametrize("budget", [50, 400])
def test_the_ends_of_the_range_work(
    conn: sqlite3.Connection, kn: Knowledge, design: int, budget: int
) -> None:
    cqrs = concept(kn, "cqrs", design)
    assert shown(push(conn, "cqrs", budget=budget)) == [cqrs]


# --- what never shows ---


def test_a_concept_without_a_level_never_shows_or_counts(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs = names(kn, design, MAX_NAMED)
    concept(kn, "visitor", design, level=None)
    assert shown(push(conn, "cqrs, websocket, observer, mediator and visitor")) == refs


def test_a_retracted_concept_never_shows(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    cqrs = kn.find_or_add_concept("cqrs", design, provenance=STATED)
    kn.add_evidence(
        cqrs.id, "shown", "understands", note="x", writer="consolidator", provenance=OBSERVED
    )
    kn.retract_concept(cqrs.id, reason="never true", provenance=STATED)
    assert push(conn, "CQRS hand-in") == EMPTY


def test_a_concept_of_a_retracted_domain_never_shows(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    concept(kn, "cqrs", design)
    kn.retract_domain(design, reason="not a domain", provenance=STATED)
    assert push(conn, "CQRS hand-in") == EMPTY


def test_a_merged_duplicate_shows_as_its_head_by_the_heads_names_only(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    head = kn.find_or_add_concept("unit testing", design, provenance=STATED)
    old = kn.find_or_add_concept("module checks", design, provenance=STATED)
    for c in (head, old):
        kn.add_evidence(
            c.id, "shown", "understands", note="x", writer="consolidator", provenance=OBSERVED
        )
    kn.merge(old.id, head.id, provenance=STATED)
    assert shown(push(conn, "unit testing")) == [f"c{head.id}"]
    assert push(conn, "module checks") == EMPTY  # known: only a current concept's names count


def test_facts_episodes_and_people_never_show(conn: sqlite3.Connection) -> None:
    mem = memory(conn)
    mem.add_fact("chose CQRS for the plot app", Category.OTHER, provenance=STATED, confidence=0.9)
    course = mem.add_episode(EpisodeKind.EDUCATION, "CQRS course", provenance=STATED)
    mem.add_person("Kim", "lecturer", episode_id=course.id, provenance=STATED)
    assert push(conn, "CQRS course with Kim") == EMPTY


@pytest.mark.parametrize("text", ["", "   \n ", "?! -- ()", "nothing stored is named here"])
def test_nothing_named_is_nothing(
    conn: sqlite3.Connection, kn: Knowledge, design: int, text: str
) -> None:
    concept(kn, "cqrs", design)
    assert push(conn, text) == EMPTY


def test_no_concepts_stored_is_nothing(conn: sqlite3.Connection) -> None:
    assert push(conn, "CQRS hand-in") == EMPTY


# --- a document's limits: the best few, those in its titles first ---


def mentions(kn: Knowledge, domain: int, *counts: int) -> tuple[list[str], str]:
    """A concept per count, and a text that names each so many times."""
    found, words = [], []
    for i, count in enumerate(counts):
        found.append(concept(kn, f"topic{i}", domain))
        words += [f"topic{i}"] * count
    return found, "\n".join(words)


def test_without_a_listing_rule_every_name_shows(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs, text = mentions(kn, design, 1, 1, 1, 1, 1)
    assert push(conn, text) == EMPTY
    assert shown(push(conn, text, over=None, notes=False)) == refs


def test_the_most_named_come_and_no_word_of_the_rest(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs, text = mentions(kn, design, 1, 7, 2, 6, 3, 5, 4)
    result = push(conn, text, over=None, most=5, notes=False)
    assert shown(result) == [refs[i] for i in (1, 3, 5, 6, 4)]
    assert "more" not in result.text
    assert not result.truncated


def test_a_title_beats_the_mentions(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    refs, text = mentions(kn, design, 1, 5)
    assert shown(push(conn, text, titles="topic0", most=1)) == [refs[0]]
    assert shown(push(conn, text, most=1)) == [refs[1]]


def test_the_titles_keep_the_order_by_mentions(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs, text = mentions(kn, design, 1, 2, 5)
    result = push(conn, text, titles="topic0\ntopic1", notes=False)
    assert shown(result) == [refs[1], refs[0], refs[2]]


def test_what_was_shown_leaves_its_place_empty(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs, text = mentions(kn, design, 5, 4, 3, 2, 1)
    assert push(conn, text, seen=(refs[0], refs[1]), over=None, most=2) == EMPTY
    result = push(conn, text, seen=(refs[1],), over=None, most=5, notes=False)
    assert shown(result) == [refs[0], refs[2], refs[3], refs[4]]


def test_the_titles_only_rank(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    refs, text = mentions(kn, design, 1, 2)
    other = concept(kn, "cqrs", design)
    result = push(conn, text, titles="CQRS")
    assert other not in result.refs
    assert shown(result) == [refs[1], refs[0]] == shown(push(conn, text))


def test_a_tie_goes_to_the_first_in_the_text(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    later, sooner = concept(kn, "cqrs", design), concept(kn, "websocket", design)
    assert shown(push(conn, "websocket, then CQRS", most=1)) == [sooner]
    assert shown(push(conn, "CQRS, then websocket", most=1)) == [later]


def test_the_notes_can_stay_away(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    cqrs = concept(kn, "cqrs", design)
    assert "evidence (" in push(conn, "CQRS").text
    without = push(conn, "CQRS", notes=False)
    assert "evidence (" not in without.text
    assert without.refs == (cqrs,)


def test_what_the_budget_cut_comes_with_the_next_read(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs, text = mentions(kn, design, 5, 4, 3, 2, 1)
    first = push(conn, text, budget=100, over=None, most=5, notes=False)
    assert first.truncated
    assert 0 < len(shown(first)) < 5
    second = push(conn, text, seen=first.refs, over=None, most=5, notes=False)
    assert shown(first) + shown(second) == refs
    assert push(conn, text, seen=(*first.refs, *second.refs), over=None, most=5) == EMPTY


def test_five_level_lines_fit_the_budget(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    names_ = ("domain driven design", "observer pattern", "message bus", "cqrs", "event sourcing")
    refs = [concept(kn, name, design) for name in names_]
    result = push(conn, "\n".join(names_), over=None, most=5, notes=False)
    assert shown(result) == refs
    assert not result.truncated


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_is_refused(conn: sqlite3.Connection, limit: int) -> None:
    with pytest.raises(ValueError, match="over"):
        push(conn, "CQRS", over=limit)
    with pytest.raises(ValueError, match="most"):
        push(conn, "CQRS", most=limit)
    with pytest.raises(ValueError, match="line_words"):
        push(conn, "CQRS", line_words=limit)
    with pytest.raises(ValueError, match="often"):
        push(conn, "CQRS", often=limit)


# --- languages, private spans, modes ---


def test_a_danish_name(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    algebra = concept(kn, "lineær algebra", design)
    states = concept(kn, "til og fra tilstand", design)
    both = ("en", "da")
    assert shown(push(conn, "Lineær algebra, uge 3", languages=both)) == [algebra]
    assert shown(push(conn, "Øvelse: til og fra tilstand", languages=both)) == [states]
    assert push(conn, "til fra tilstand", languages=both) == EMPTY


def test_a_private_span_hides_what_it_names_and_breaks_the_phrase(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    concept(kn, "cqrs", design)
    concept(kn, "unit testing", design)
    assert push(conn, "about <private>CQRS</private> today") == EMPTY
    assert push(conn, "unit <private>and integration</private> testing") == EMPTY


def test_learn_mode_adds_the_open_misconception_and_build_mode_doesnt(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    cqrs = concept(kn, "cqrs", design)
    kn.add_evidence(
        int(cqrs[1:]),
        "misconception",
        None,
        note="thinks it needs two databases",
        writer="consolidator",
        provenance=OBSERVED,
    )
    wrong = f"misconception (open): thinks it needs two databases (concept {cqrs})"
    assert wrong in push(conn, "CQRS hand-in").text.split("\n")
    memory(conn).add_fact(
        "build", Category.LEARNING, provenance=STATED, confidence=0.9, key="learning.mode"
    )
    built = push(conn, "CQRS hand-in")
    assert shown(built) == [cqrs]
    assert "misconception" not in built.text


@pytest.mark.parametrize("here", ["learn", "build"])
def test_a_projects_own_mode_rules_in_its_folder(
    conn: sqlite3.Connection, kn: Knowledge, design: int, here: str
) -> None:
    """As in the prompt push, where a project's mode goes before the global one."""
    cqrs = concept(kn, "cqrs", design)
    misunderstood(kn, cqrs, "thinks it needs two databases")
    elsewhere = {"learn": "build", "build": "learn"}[here]
    folder = "/home/example/plot-app"
    project = memory(conn).add_episode(
        EpisodeKind.PROJECT, "plot app", provenance=STATED, path=folder
    )
    for mode, episode in ((here, project.id), (elsewhere, None)):
        memory(conn).add_fact(
            mode,
            Category.LEARNING,
            provenance=STATED,
            confidence=0.9,
            key="learning.mode",
            episode_id=episode,
        )
    inside = push(conn, "CQRS hand-in", cwd=f"{folder}/src")
    assert ("misconception" in inside.text) == (here == "learn")
    for cwd in (None, "/home/example/other"):
        outside = push(conn, "CQRS hand-in", cwd=cwd)
        assert ("misconception" in outside.text) == (elsewhere == "learn")
        assert shown(outside) == shown(inside) == [cqrs]


# --- a name of one word: only in a short line (`line_words`) ---

PROSE = "so that the part which matters most comes first and the reader sees the whole of it "


def test_a_one_word_name_in_a_long_line_doesnt_count(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    stack, unit = concept(kn, "stack", design), concept(kn, "unit testing", design)
    help_text = f"Put the layered stack in order {PROSE} and call it unit testing"
    assert shown(push(conn, help_text, line_words=12)) == [unit]
    assert shown(push(conn, help_text)) == [stack, unit]
    assert shown(push(conn, f"{help_text}\nThe stack", line_words=12)) == [unit, stack]


@pytest.mark.parametrize(("more", "counts"), [(11, True), (12, False)])
def test_a_line_as_long_as_the_limit_is_short(
    conn: sqlite3.Connection, kn: Knowledge, design: int, more: int, counts: bool
) -> None:
    stack = concept(kn, "stack", design)
    text = " ".join(["stacks", *["w"] * more])
    assert shown(push(conn, text, line_words=12)) == ([stack] if counts else [])


def test_an_alias_of_one_word_follows_the_same_rule(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    bva = concept(kn, "boundary value analysis", design, aliases=("bva",))
    assert push(conn, f"use bva here {PROSE}", line_words=12) == EMPTY
    assert shown(push(conn, f"use boundary value analysis {PROSE}", line_words=12)) == [bva]
    assert shown(push(conn, "BVA hand-in", line_words=12)) == [bva]


def test_the_listing_limit_counts_only_what_passed(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    refs = names(kn, design, MAX_NAMED + 1)
    text = f"cqrs, websocket, observer, mediator\n the visitor {PROSE}"
    assert shown(push(conn, text, line_words=12, notes=False)) == refs[:-1]
    assert push(conn, text, notes=False) == EMPTY


def test_the_longer_name_still_wins_over_its_word(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    concept(kn, "testing", design)
    unit = concept(kn, "unit testing", design)
    assert shown(push(conn, "Unit testing hand-in", line_words=12)) == [unit]


# --- a name said often (`often`) ---


@pytest.mark.parametrize(("times", "counts"), [(7, False), (8, True)])
def test_a_name_in_no_title_counts_when_it_is_said_often(
    conn: sqlite3.Connection, kn: Knowledge, design: int, times: int, counts: bool
) -> None:
    socket = concept(kn, "websocket", design, aliases=("ws channel",))
    cqrs = concept(kn, "cqrs", design)
    said = ["a websocket", "websockets", "the ws channel"]
    text = "cqrs\n" + ". ".join((said * 3)[:times])
    result = push(conn, text, titles="# CQRS", over=None, often=8)
    assert shown(result) == ([cqrs, socket] if counts else [cqrs])


def test_a_word_of_a_longer_name_isnt_said(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    concept(kn, "testing", design)
    unit = concept(kn, "unit testing", design)
    assert shown(push(conn, "unit testing. " * 9, over=None, often=8)) == [unit]


def test_private_text_isnt_counted(conn: sqlite3.Connection, kn: Knowledge, design: int) -> None:
    concept(kn, "cqrs", design)
    text = "cqrs. " * 7 + "<private>cqrs</private>"
    assert push(conn, text, over=None, often=8) == EMPTY


# --- links ---


@pytest.mark.parametrize("scheme", ["https", "http", "HTTPS", "wss", "ftp", "file"])
def test_a_links_scheme_is_no_word(
    conn: sqlite3.Connection, kn: Knowledge, design: int, scheme: str
) -> None:
    for name in ("HTTP", "HTTPS", "wss", "ftp", "file"):
        concept(kn, name, design)
    assert push(conn, f"Dentist on Monday, map: {scheme}://maps.example.org/x") == EMPTY


def test_the_rest_of_a_link_still_names(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    http, injection = concept(kn, "HTTP", design), concept(kn, "dependency injection", design)
    link = "read https://docs.example.org/dependency-injection before"
    assert shown(push(conn, link)) == [injection]
    assert shown(push(conn, "what is http?")) == [http]


def test_https_is_not_the_plural_of_http(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    http, https = concept(kn, "HTTP", design), concept(kn, "HTTPS", design)
    assert shown(push(conn, "how https works")) == [https]
    assert shown(push(conn, "how http works")) == [http]


# --- an item too long for the budget ---

LONG = (
    "thinks the read side and the write side must each have a database server of their own, so "
    "a small app with one database can never use the pattern, whatever its load or its size is",
    "thinks a command may return the full updated record to the caller, because the read model "
    "is always up to date the moment the command handler has finished its work on the write side",
    "thinks every query has to go through the domain model and its repositories first, so that "
    "the rules of the aggregate are checked again each time that something is only read",
)


@pytest.mark.parametrize("notes", [True, False])
def test_the_level_shows_however_many_misconceptions(
    conn: sqlite3.Connection, kn: Knowledge, design: int, notes: bool
) -> None:
    cqrs = concept(kn, "cqrs", design)
    misunderstood(kn, cqrs, *LONG)
    result = push(conn, "CQRS hand-in", notes=notes)
    rows = result.text.split("\n")
    assert rows[1].startswith("software design: cqrs ")
    assert rows[2].startswith("misconception (open): ")  # as many whole rows as fit
    assert not any(row.startswith(f"misconception (open): {LONG[2][:20]}") for row in rows)
    assert rows[-1].endswith(" more (recall)")
    assert cqrs in result.refs
    assert result.truncated
    assert result.tokens <= NAMED_BUDGET


def test_an_item_that_fits_alone_is_never_cut(
    conn: sqlite3.Connection, kn: Knowledge, design: int
) -> None:
    """Beside others it waits for the next text, whole: a ref means all of its rows then."""
    cqrs, socket = concept(kn, "cqrs", design), concept(kn, "websocket", design)
    for ref in (cqrs, socket):
        misunderstood(kn, ref, *LONG[:2])
    first = push(conn, "cqrs, websocket", notes=False)
    assert shown(first) == [cqrs]
    assert first.text.count("misconception (open)") == 2
    second = push(conn, "cqrs, websocket", notes=False, seen=first.refs)
    assert shown(second) == [socket]
    assert second.text.count("misconception (open)") == 2


# --- size ---


def test_a_long_text_and_many_concepts_stay_fast(conn: sqlite3.Connection, kn: Knowledge) -> None:
    """The scan must not walk the text once per concept: 500 names against 50,000 words
    is about 25 million comparisons that way."""
    for d in range(5):
        domain = kn.find_or_add_domain(f"domain {d}", provenance=STATED).id
        for i in range(100):
            concept(kn, f"topic{d}x{i} part", domain)
    filler = "a b c d e f g h i j k l m n o p q r s t u v w x y\n" * 2000  # 50,000 words
    text = filler + "Now topic3x7 part and topic4x99 part.\n"
    assert len(text) > 100_000
    started = time.perf_counter()
    result = push(conn, text)
    assert time.perf_counter() - started < 2.0
    assert len(shown(result)) == 2
