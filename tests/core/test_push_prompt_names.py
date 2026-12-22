"""Look-up mode: the concepts a prompt names word for word show, since Claude mostly looks up
the first topic only (decisions, 2026-12-22)."""

import sqlite3
from datetime import UTC, datetime

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.push import (
    EMPTY,
    HEADER,
    MAX_NAMED,
    MAX_PROMPT,
    NAMED_IN_PROMPT,
    UNTIMED_LINE,
    Push,
    prompt_push,
)
from memjoin.core.sessions import Sessions, StartSource
from pushes import push_for_prompt

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
SRP = "single responsibility principle"


@pytest.fixture
def session(conn: sqlite3.Connection) -> int:
    sessions = Sessions(conn, FixedClock(NOW))
    return sessions.start("a", cwd="/x", transcript_src=None, source=StartSource.STARTUP).id


def known(conn: sqlite3.Connection, *names: str) -> list[str]:
    kn = Knowledge(conn, FixedClock(NOW))
    domain = kn.find_or_add_domain("software design", provenance=STATED).id
    refs = []
    for name in names:
        concept = kn.find_or_add_concept(name, domain, provenance=STATED).id
        kn.add_evidence(concept, "shown", "understands", note="x", writer="main", provenance=STATED)
        refs.append(f"c{concept}")
    return refs


def ask(conn: sqlite3.Connection, session_id: int, prompt: str, **kw: object) -> Push:
    return push_for_prompt(
        conn,
        FixedClock(NOW),
        ZONE,
        session_id=session_id,
        prompt=prompt,
        cwd=None,
        languages=("en",),
        **{"records": False, **kw},
    )


def shown(result: Push) -> list[str]:
    return [ref for ref in result.refs if ref.startswith("c")]


def test_a_named_concept_shows_once(conn: sqlite3.Connection, session: int) -> None:
    (polly,) = known(conn, "polly")
    result = ask(conn, session, "what is polly?")
    header, line, *_ = result.text.split("\n")
    assert header == NAMED_IN_PROMPT
    assert line.startswith("software design: polly understands")
    assert shown(result) == [polly]
    assert ask(conn, session, "and polly again?") == EMPTY


def test_only_the_names_no_search(conn: sqlite3.Connection, session: int) -> None:
    known(conn, "message bus")
    Memory(conn, FixedClock(NOW), ZONE).add_fact(
        "walrus fan", Category.OTHER, provenance=STATED, confidence=0.9
    )
    for prompt in ("walrus", "a bus with a message", "ok thanks", "", "?!"):
        assert ask(conn, session, prompt) == EMPTY


def test_as_many_as_the_limit_and_no_more(conn: sqlite3.Connection, session: int) -> None:
    refs = known(conn, "polly", "websocket", "mediator", "facade", "visitor")
    assert len(refs) == MAX_NAMED + 1
    assert ask(conn, session, "polly, websocket, mediator, facade and visitor?") == EMPTY
    assert ask(conn, session, "polly, websocket, mediator and facade?").refs[0] == refs[0]


def test_initials_count_for_the_limit(conn: sqlite3.Connection, session: int) -> None:
    known(conn, "polly", "websocket", "mediator", "facade", SRP)
    assert ask(conn, session, "polly, websocket, mediator, facade, and SRP?") == EMPTY


def test_an_everyday_name_in_the_users_own_long_line_counts(
    conn: sqlite3.Connection, session: int
) -> None:
    """Unlike in a tool's result (`line_words`): shown once per session, in 200 tokens."""
    refs = known(conn, "stack")
    prompt = "please fix the stack trace that the parser prints when a file ends in a comment line"
    assert shown(ask(conn, session, prompt)) == refs


def test_an_alias_has_initials_too(conn: sqlite3.Connection, session: int) -> None:
    (ref,) = known(conn, "one job per class")
    kn = Knowledge(conn, FixedClock(NOW))
    kn.add_names(int(ref[1:]), aliases=(SRP,), provenance=STATED)
    assert shown(ask(conn, session, "and SRP?")) == [ref]


def test_a_private_name_does_not_count(conn: sqlite3.Connection, session: int) -> None:
    known(conn, "polly")
    assert ask(conn, session, "what is <private>polly</private>?") == EMPTY


def test_a_notice_comes_first(conn: sqlite3.Connection, session: int) -> None:
    (polly,) = known(conn, "polly")
    result = ask(conn, session, "what is polly?", untimed=True)
    assert result.text.split("\n")[:2] == [UNTIMED_LINE, NAMED_IN_PROMPT]
    assert shown(result) == [polly]


def test_beside_a_notice_a_small_budget_leaves_it_out(
    conn: sqlite3.Connection, session: int
) -> None:
    known(conn, "polly")
    result = ask(conn, session, "what is polly?", untimed=True, budget=60)
    assert result.text == UNTIMED_LINE
    assert result.refs == ()


@pytest.mark.parametrize(
    ("prompt", "counts"),
    [
        ("does it break SRP?", True),
        ("SRP/OCP", True),
        ("does it break srp?", False),
        ("Srp", False),
        ("the SRPs", False),
        ("SRPX", False),
        ("<private>SRP</private> ok", False),
        ('see <pasted_content id="1">SRP</pasted_content id="1"> ok', False),
    ],
)
def test_initials_in_capitals_name_a_long_name(
    conn: sqlite3.Connection, session: int, prompt: str, counts: bool
) -> None:
    refs = known(conn, SRP)
    assert shown(ask(conn, session, prompt)) == (refs if counts else [])


def test_initials_of_two_words_or_a_stopword_name_nothing(
    conn: sqlite3.Connection, session: int
) -> None:
    known(conn, "message bus", "test helper engine", "go to it")
    assert ask(conn, session, "MB, THE and GTI") != EMPTY  # GTI
    assert shown(ask(conn, session, "MB or THE")) == []


def test_a_concept_of_that_name_goes_before_initials(
    conn: sqlite3.Connection, session: int
) -> None:
    css, _ = known(conn, "css", "cross site scripting")
    assert shown(ask(conn, session, "is this CSS?")) == [css]


def test_initials_of_two_concepts_name_both(conn: sqlite3.Connection, session: int) -> None:
    refs = known(conn, "open closed principle", "outbox commit protocol")
    assert shown(ask(conn, session, "now OCP")) == refs


def test_a_concept_named_both_ways_shows_once(conn: sqlite3.Connection, session: int) -> None:
    refs = known(conn, SRP)
    assert shown(ask(conn, session, f"SRP, the {SRP}")) == refs


def test_pasted_text_is_not_the_users(conn: sqlite3.Connection, session: int) -> None:
    (polly,) = known(conn, "polly")
    pasted = '<pasted_content id="1">polly</pasted_content id="1">'
    assert ask(conn, session, f"read this {pasted}") == EMPTY
    long = '<pasted_content id="1">' + "x " * MAX_PROMPT + '</pasted_content id="1">'
    assert shown(ask(conn, session, f"what is polly here? {long}")) == [polly]


@pytest.mark.parametrize(
    "start",
    [
        '<agent-message from="a1">',
        "<task-notification>",
        "Another Claude session sent a message:\n",
        '\n<cross-session-message from="x">',
        "[Cross-session idle notice] ",
    ],
)
def test_an_automatic_message_is_not_the_users_prompt(
    conn: sqlite3.Connection, session: int, start: str
) -> None:
    """Another agent's words bring nothing, and don't use up the once per session."""
    refs = known(conn, "polly", SRP)
    text = f"{start}polly is done, see SRP"
    assert ask(conn, session, text) == EMPTY
    noticed = ask(conn, session, text, untimed=True)
    assert (noticed.text, noticed.refs) == (UNTIMED_LINE, ())
    assert sorted(shown(ask(conn, session, "polly and SRP?"))) == sorted(refs)


def test_a_long_prompt_shows_nothing(conn: sqlite3.Connection, session: int) -> None:
    (polly,) = known(conn, "polly")
    assert ask(conn, session, "polly" + " x" * ((MAX_PROMPT - 4) // 2) + "x") == EMPTY
    fits = ("polly" + " x" * MAX_PROMPT)[:MAX_PROMPT]
    assert shown(ask(conn, session, fits)) == [polly]


def test_with_records_nothing_changes(conn: sqlite3.Connection, session: int) -> None:
    known(conn, "polly", SRP)
    assert HEADER in ask(conn, session, "what is polly?", records=True).text
    assert ask(conn, session, "SRP", records=True) == EMPTY


def test_on_a_pc_with_a_copy_its_own_list_counts(conn: sqlite3.Connection) -> None:
    (polly,) = known(conn, "polly")

    def there(*seen: str) -> Push:
        return prompt_push(
            conn,
            FixedClock(NOW),
            ZONE,
            session_id=None,
            prompt="polly",
            cwd=None,
            languages=("en",),
            seen=seen,
            records=False,
        )

    assert shown(there()) == [polly]
    assert there(polly) == EMPTY


def test_build_mode_leaves_the_misconceptions_out(conn: sqlite3.Connection, session: int) -> None:
    (polly,) = known(conn, "polly")
    Knowledge(conn, FixedClock(NOW)).add_evidence(
        int(polly[1:]),
        "misconception",
        None,
        note="thinks it caches",
        writer="main",
        provenance=STATED,
    )
    Memory(conn, FixedClock(NOW), ZONE).add_fact(
        "build", Category.LEARNING, provenance=STATED, confidence=0.9, key="learning.mode"
    )
    assert "thinks it caches" not in ask(conn, session, "polly").text
