import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.evaluation.retrieval import Question, Result, parse_questions, report, run, summary
from memjoin.evaluation.seed import load_seed
from pushes import push_for_prompt

NOW = datetime(2026, 11, 5, 12, tzinfo=UTC)
ZONE = ZoneInfo("Europe/Berlin")
PLOT = "/home/example/plot-app"
HOBBIES = ["kayak", "violin", "origami", "sourdough", "telescope", "chess"]

SEED: dict[str, Any] = {
    "episodes": [
        {"name": "bsc", "kind": "education", "title": "BSc Biology", "valid_from": "2025-09-01"},
        {"name": "plot", "kind": "project", "title": "plot-app", "path": PLOT},
        {
            "name": "garden",
            "kind": "project",
            "title": "allotment garden",
            "path": "/home/example/garden",
        },
    ],
    "facts": [
        {"name": "ggplot", "text": "charts with ggplot", "category": "tooling", "episode": "plot"},
        {"name": "zone", "text": "timezone Europe/Berlin", "category": "identity"},
        {
            "name": "cafe",
            "text": "works in a walrus cafe",
            "category": "situation",
            "valid_from": "2025-01-01",
            "ended": "2026-06-30",
        },
        {"name": "walrus_now", "text": "volunteers at the walrus zoo", "category": "situation"},
        {
            "name": "therapy",
            "text": "walrus therapy sessions",
            "category": "other",
            "sensitive": True,
        },
        *(  # one distinct word each: a word shared by most records is no clear match
            {
                "name": f"hobby{n}",
                "text": f"enjoys {word} on long weekends with friends from the club",
                "category": "interest",
            }
            for n, word in enumerate(HOBBIES, start=1)
        ),
    ],
}


@pytest.fixture
def seeded(tmp_path: Path) -> tuple[sqlite3.Connection, dict[str, str]]:
    conn = connect(tmp_path / "eval.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    return conn, load_seed(conn, FixedClock(NOW), ZONE, SEED)


def ask(seeded: tuple[sqlite3.Connection, dict[str, str]], **fields: Any) -> Result:
    conn, refs = seeded
    data = {"question": [{"id": "q1", **fields}]}
    (result,) = run(conn, FixedClock(NOW), ZONE, parse_questions(data, list(refs)), refs)
    return result


def probe(
    seeded: tuple[sqlite3.Connection, dict[str, str]], query: str, cwd: str | None = None
) -> Result:
    """What a push shows, with no expectation (a file question would be refused)."""
    conn, refs = seeded
    (result,) = run(conn, FixedClock(NOW), ZONE, [Question("p", "push", query, cwd=cwd)], refs)
    return result


# --- push ---


def test_a_push_with_the_right_expectation_hits(seeded: Any) -> None:
    result = ask(seeded, path="push", query="which ggplot charts", expect=["ggplot"])
    assert (result.hit, result.missing, result.passed) == (True, (), True)
    assert "ggplot" in result.shown
    assert result.tokens > 0


def test_a_wrong_expectation_misses_and_names_it(seeded: Any) -> None:
    result = ask(seeded, path="push", query="which ggplot charts", expect=["zone"])
    assert (result.hit, result.missing, result.passed) == (False, ("zone",), False)
    assert "ggplot" in result.noise


def test_forbidden_shown_in_a_push_counts_once(seeded: Any) -> None:
    result = ask(seeded, path="push", query="walrus", expect=["walrus_now"], forbid=["cafe"])
    assert result.forbidden_shown == ()  # an ended fact is never pushed
    shown = ask(seeded, path="push", query="ggplot charts", forbid=["ggplot"])
    assert shown.forbidden_shown == ("ggplot",)
    assert "ggplot" not in shown.noise
    assert not shown.passed


def test_a_sensitive_fact_is_never_pushed(seeded: Any) -> None:
    result = ask(seeded, path="push", query="walrus therapy", forbid=["therapy"])
    assert result.forbidden_shown == ()


def test_nothing_questions(seeded: Any) -> None:
    assert ask(seeded, path="push", query="the of and", nothing=True).passed
    pushed = ask(seeded, path="push", query="ggplot charts", nothing=True, forbid=["ggplot"])
    assert (pushed.nothing_ok, pushed.forbidden_shown, pushed.passed) == (False, ("ggplot",), False)


def test_a_tiny_budget_cuts_the_expected_record(seeded: Any) -> None:
    shown = probe(seeded, " ".join(HOBBIES)).shown
    assert len(shown) >= 3
    full = ask(seeded, path="push", query=" ".join(HOBBIES), expect=list(shown))
    assert full.hit
    cut = ask(seeded, path="push", query=" ".join(HOBBIES), expect=list(shown), budget=50)
    assert cut.truncated
    assert cut.missing
    assert set(cut.missing) | set(cut.shown) == set(shown)


def test_the_harness_push_matches_the_hook_flow(seeded: Any) -> None:
    conn, refs = seeded
    session = Sessions(conn, FixedClock(NOW), ZONE).start(
        "hook-flow", cwd=PLOT, transcript_src=None, source=StartSource.STARTUP
    )
    for query in ("ggplot charts", "walrus", "timezone", "the data part", "run the tests"):
        hook = push_for_prompt(
            conn,
            FixedClock(NOW),
            ZONE,
            session_id=session.id,
            prompt=query,
            cwd=PLOT,
            languages=("en", "da"),
        )
        conn.execute("DELETE FROM injection_log")  # each query as if first in its session
        harness = probe(seeded, query, cwd=PLOT)
        by_ref = {ref: name for name, ref in refs.items()}
        assert harness.shown == tuple(by_ref.get(r, r) for r in hook.refs)


# --- recall ---


def test_recall_shows_an_ended_fact_as_past_which_is_not_forbidden(seeded: Any) -> None:
    result = ask(seeded, path="recall", query="walrus cafe", forbid=["cafe"])
    assert "cafe" in result.shown
    assert result.forbidden_shown == ()


def test_recall_counts_a_live_forbidden_record(seeded: Any) -> None:
    result = ask(seeded, path="recall", query="walrus zoo", forbid=["walrus_now"])
    assert result.forbidden_shown == ("walrus_now",)


def test_recall_at_a_past_date_and_a_scope(seeded: Any) -> None:
    then = ask(seeded, path="recall", query="walrus cafe", at="2026-03-01", expect=["cafe"])
    assert then.hit
    assert then.forbidden_shown == ()
    episodes = ask(seeded, path="recall", query="plot-app", scope="episodes", expect=["plot"])
    assert episodes.hit
    assert "ggplot" not in episodes.shown


# --- questions file ---


@pytest.mark.parametrize(
    ("question", "message"),
    [
        ({"path": "push", "query": "x", "colour": 1}, "colour"),
        ({"path": "pull", "query": "x"}, "pull"),
        ({"path": "push", "query": "x", "expect": ["nobody"]}, "nobody"),
        ({"path": "push", "query": "x", "nothing": True, "expect": ["zone"]}, "nothing"),
        ({"path": "recall", "query": "x", "cwd": PLOT}, "cwd"),
        ({"path": "recall", "query": "x", "at": "2026-13-01"}, "at"),
        ({"path": "push", "query": "x", "at": "2026-01-01"}, "at"),
        ({"path": "push"}, "query"),
    ],
)
def test_bad_questions_name_the_problem(question: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_questions({"question": [{"id": "q1", **question}]}, ["zone", "zone.old"])


def test_question_ids_are_unique_and_generated_names_are_valid() -> None:
    names = ["semester", "semester.old", "ttest.v1"]
    ok = {"id": "q1", "path": "recall", "query": "x", "expect": ["semester.old", "ttest.v1"]}
    assert parse_questions({"question": [ok]}, names)[0].expect == ("semester.old", "ttest.v1")
    with pytest.raises(ValueError, match="q1"):
        parse_questions({"question": [ok, ok]}, names)
    with pytest.raises(ValueError, match="questions"):
        parse_questions({"questions": [ok]}, names)


def test_parsed_fields() -> None:
    data = {
        "question": [
            {
                "id": "a",
                "path": "recall",
                "query": "x",
                "at": "2026-03-01",
                "scope": "facts",
                "nothing": True,
            }
        ]
    }
    (q,) = parse_questions(data, [])
    assert q == Question("a", "recall", "x", scope="facts", at=date(2026, 3, 1), nothing=True)


# --- summary and report ---


def result(qid: str, *, expect: tuple[str, ...] = (), nothing: bool = False, **kw: Any) -> Result:
    q = Question(qid, "push", "x", expect=expect, nothing=nothing)
    fields: dict[str, Any] = {
        "shown": (),
        "missing": (),
        "noise": (),
        "forbidden_shown": (),
        "tokens": 0,
        "truncated": False,
    }
    return Result(q, **(fields | kw))


def test_summary_numbers() -> None:
    results = [
        result("a", expect=("x",), shown=("x", "n1"), noise=("n1",), tokens=40),
        result(
            "b", expect=("y",), missing=("y",), shown=("n2", "n3"), noise=("n2", "n3"), tokens=60
        ),
        result("c", nothing=True, forbidden_shown=("z",), shown=("z",), tokens=10),
    ]
    s = summary(results)
    assert (s.questions, s.hit_rate, s.nothing_rate, s.forbidden) == (3, 0.5, 0.0, 1)
    assert s.mean_noise == pytest.approx(1.0)
    assert (s.tokens, s.max_tokens) == (110, 60)
    assert s.failed == ("b", "c")


def test_summary_of_nothing() -> None:
    s = summary([])
    assert (s.questions, s.hit_rate, s.nothing_rate, s.forbidden, s.mean_noise) == (
        0,
        None,
        None,
        0,
        0.0,
    )
    only_nothing = summary([result("n", nothing=True)])
    assert (only_nothing.hit_rate, only_nothing.nothing_rate) == (None, 1.0)


def test_report_lists_failures_first_and_tokens_apart() -> None:
    results = [
        result("ok", expect=("x",), shown=("x",)),
        result("bad", expect=("y",), missing=("y",)),
    ]
    text = report(results, card_tokens=270, meta={"sha": "abc1234", "date": "2026-11-05"})
    assert text.index("bad") < text.index("| ok")
    assert "missing: y" in text
    assert "card tokens: 270" in text
    assert "push/recall tokens:" in text
    assert "abc1234" in text
    assert "single deterministic run" in text


# --- held-out questions and the share passed (phase 5, owner 2026-11-17) ---


@pytest.mark.parametrize(
    ("raw", "held"), [({}, False), ({"held_out": True}, True), ({"held_out": False}, False)]
)
def test_held_out_is_parsed(raw: dict[str, Any], held: bool) -> None:
    question = {"id": "q", "path": "push", "query": "x", "nothing": True, **raw}
    assert parse_questions({"question": [question]}, [])[0].held_out is held


@pytest.mark.parametrize("value", [1, "true", 0])
def test_held_out_must_be_a_bool(value: object) -> None:
    question = {"id": "q7", "path": "push", "query": "x", "nothing": True, "held_out": value}
    with pytest.raises(ValueError, match="q7"):
        parse_questions({"question": [question]}, [])


def held(qid: str, *, passed: bool, held_out: bool = False) -> Result:
    q = Question(qid, "push", "x", expect=("x",), held_out=held_out)
    fields: dict[str, Any] = {"noise": (), "forbidden_shown": (), "tokens": 0, "truncated": False}
    missing = () if passed else ("x",)
    return Result(q, shown=("x",) if passed else (), missing=missing, **fields)


META = {"sha": "abc1234", "date": "2026-11-17", "clock": "2026-11-05"}


@pytest.mark.parametrize(
    ("passes", "share"), [((1, 1, 1, 1, 0), "4 of 5 (80%)"), ((1,) * 7 + (0, 0), "7 of 9 (78%)")]
)
def test_the_share_passed_is_on_the_score_line(passes: tuple[int, ...], share: str) -> None:
    results = [held(f"q{i}", passed=bool(p)) for i, p in enumerate(passes)]
    assert f"passed: {share}" in report(results, card_tokens=0, meta=META)


def test_no_questions_report_no_share() -> None:
    assert "passed: 0 of 0 (n/a)" in report([], card_tokens=0, meta=META)


def test_held_out_questions_are_scored_apart() -> None:
    results = [
        held("a", passed=True),
        held("b", passed=False),
        held("c", passed=False, held_out=True),
    ]
    text = report(results, card_tokens=0, meta=META)
    assert "main (2): passed 1 (50%)" in text
    assert "held out (1): passed 0 (0%)" in text
    assert "| c | push | held out | FAIL |" in text
    assert "| a | push | main | pass |" in text


def test_without_held_out_questions_there_are_no_set_lines() -> None:
    text = report([held("a", passed=True)], card_tokens=0, meta=META)
    assert "held out (" not in text
    assert "main (" not in text
    assert "| a | push | main | pass |" in text


def test_every_question_held_out_leaves_an_empty_main_set() -> None:
    text = report([held("a", passed=True, held_out=True)], card_tokens=0, meta=META)
    assert "main (0): passed 0 (n/a)" in text
    assert "held out (1): passed 1 (100%)" in text


def test_the_date_line_names_the_run_day_and_the_fixed_clock() -> None:
    first = report([], card_tokens=0, meta=META).splitlines()[2]
    assert first.startswith("2026-11-17 · sha abc1234")
    assert "clock fixed at 2026-11-05" in first


def test_a_query_placeholder_becomes_the_display_id(seeded: Any) -> None:
    result = ask(seeded, path="recall", query="{zone} {plot}", expect=["zone", "plot"])
    assert (result.hit, result.noise) == (True, ())
    with pytest.raises(ValueError, match="nobody"):
        parse_questions(
            {"question": [{"id": "q", "path": "recall", "query": "{nobody}", "nothing": True}]},
            ["zone"],
        )


def test_a_question_that_cannot_fail_is_refused() -> None:
    with pytest.raises(ValueError, match="always pass"):
        parse_questions({"question": [{"id": "q", "path": "push", "query": "x"}]}, [])


def test_a_zero_budget_is_an_error_not_the_default(seeded: Any) -> None:
    with pytest.raises(ValueError, match="budget"):
        ask(seeded, path="push", query="ggplot", expect=["ggplot"], budget=0)
