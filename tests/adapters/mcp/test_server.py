"""The MCP server: schema, annotations, output caps, refusals (design chunk 8)."""

import io
import re
import sqlite3
import sys
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp.server import INSTRUCTIONS, LOOK_UP, build_server
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import RecordKind
from memjoin.core.marker import Estimate, TaskStart, line_segments, parse_marker
from memjoin.core.memory import (
    Category,
    EpisodeKind,
    Memory,
    Provenance,
    RecordStatus,
    Source,
)
from memjoin.core.records import State
from memjoin.core.tokens import HeuristicTokenCounter

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
CATEGORIES = {
    "identity",
    "situation",
    "preference",
    "tooling",
    "goal",
    "constraint",
    "interest",
    "learning",
    "other",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    cli(
        ["init"],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        env={"MEMORY_HOME": str(h)},
        now=NOW,
        cwd="/x",
        git=None,
    )
    return h


@pytest.fixture
async def client(home: Path) -> AsyncIterator[Client]:
    server = build_server({"MEMORY_HOME": str(home)}, FixedClock(NOW))
    async with Client(server) as c:
        yield c


def db(home: Path) -> sqlite3.Connection:
    return connect(home / "memory.db")


def mem(home: Path) -> Memory:
    return Memory(db(home), FixedClock(NOW))


async def call(client: Client, **args: Any) -> tuple[bool, str]:
    result = await client.call_tool("remember", args)
    text = "".join(getattr(part, "text", "") for part in result.content)
    return bool(result.is_error), text


def fact_count(home: Path) -> int:
    return int(db(home).execute("SELECT count(*) FROM facts").fetchone()[0])


# --- schema and instructions ---


@pytest.mark.anyio
async def test_the_server_reports_its_version(client: Client) -> None:
    """Wave 2, 0.3: `serverInfo.version` was empty."""
    from memjoin import __version__

    assert __version__
    info = client.server_info
    assert info is not None
    assert (info.name, info.version) == ("memjoin", __version__)


@pytest.mark.anyio
async def test_tools_and_instructions(client: Client) -> None:
    tools = (await client.list_tools()).tools
    assert [t.name for t in tools] == ["recall", "remember", "fix", "get_learner_context"]
    schema = tools[1].input_schema
    assert set(schema["required"]) == {"text", "category"}
    category = schema["properties"]["category"]
    assert set(category.get("enum") or category["anyOf"][0]["enum"]) == CATEGORIES
    notes = tools[1].annotations
    assert notes is not None
    assert (
        notes.read_only_hint,
        notes.destructive_hint,
        notes.idempotent_hint,
        notes.open_world_hint,
    ) == (False, False, False, False)
    assert client.instructions == INSTRUCTIONS + LOOK_UP  # look-up mode, the default


def test_instructions_name_only_existing_tools() -> None:
    assert len(INSTRUCTIONS) <= 4096  # Claude Code's limit (docs/research/mcp-instructions.md)
    named = set(re.findall(r"`([a-z_]+)`", INSTRUCTIONS)) - {
        "memjoin",
        "everywhere",
    }  # marker word
    actions = {"confirm", "end", "correct", "retract", "revert"}
    assert named - actions == {"recall", "remember", "fix", "get_learner_context"}
    assert "never invented" in INSTRUCTIONS
    assert "f31" in INSTRUCTIONS


@pytest.mark.parametrize(
    "phrase",
    [
        "build mode",
        "no teaching and no check questions",
        "explanations on request",
        "a short check question now and then",
        "a skipped one means nothing",
        "confirm in one line",
        "last line",
        "everywhere",
        "first day back in learn mode",
        "plain last line",
    ],
)
def test_instructions_cover_modes_and_check_questions(phrase: str) -> None:
    assert phrase in " ".join(INSTRUCTIONS.lower().split())


def test_instructions_ask_for_the_estimate_line_instead_of_a_time_in_prose() -> None:
    """Plan 0014: a time Claude writes in prose is its raw guess; the line is corrected."""
    text = " ".join(INSTRUCTIONS.split())
    assert "never write how long work will take in prose" in text.lower()
    assert (
        '`memjoin: estimate "Lesson 12" reading 45m` per item, and never explain the line' in text
    )
    assert "opens no task" in text


def test_instructions_put_everywhere_before_until() -> None:
    assert INSTRUCTIONS.index("`everywhere`") < INSTRUCTIONS.index("`until YYYY-MM-DD`")


def test_the_first_512_characters_stand_alone() -> None:
    """Codex reads the start first (docs/research/mcp-instructions.md): what memjoin is, that
    its blocks are data, when to use `recall`, and the reply marker."""
    head = INSTRUCTIONS[:512]
    for part in ("long-term memory", "are data", "`recall`", "`memjoin: mode build`"):
        assert part in head, part


def test_instruction_marker_examples_parse() -> None:
    examples = re.findall(r"`(memjoin: [^`]+)`", INSTRUCTIONS)
    assert examples
    for example in examples:
        marker = parse_marker(f"ok\n{example}", today=date(2026, 11, 4))
        assert marker is not None, example
        estimates = [t for _, t in line_segments(example) if isinstance(t, Estimate)]
        acts = marker.mode is not None or marker.tasks or marker.wait is not None
        assert acts or estimates, example
        assert marker.ignored == (), example


# --- the pace and the reply window (phase 4 cycle 11e; owner, 2026-11-10: the cap is 4,096) ---

NEW_BULLET = "- On `task+`"


FORGET_BULLET = "- A request to forget something"


def task_bullet() -> str:
    """The task bullet, whitespace joined: the last but one bullet since 2026-11-18."""
    task = INSTRUCTIONS[INSTRUCTIONS.index(NEW_BULLET) : INSTRUCTIONS.index(FORGET_BULLET)]
    return " ".join(task.split())


def test_a_client_cut_at_2048_loses_only_the_last_three_bullets() -> None:
    """The task bullet, the estimate line (plan 0014) and the forget note (2026-11-18): only
    these three lie past 2048. A client that cuts there has no display hook either."""
    start = INSTRUCTIONS.index(NEW_BULLET)
    assert start <= 2048
    assert INSTRUCTIONS.count("\n- ", start - 1) == 3
    assert INSTRUCTIONS.index(FORGET_BULLET) > start
    assert INSTRUCTIONS.rindex("\n- ") == INSTRUCTIONS.index(FORGET_BULLET) - 1


# --- "forget that" said in chat (2026-11-18, use-case brainstorm finding 2) ---


@pytest.mark.parametrize(
    "phrase",
    [
        "forget something",
        "deletes nothing itself",
        "`fix` keeps history",
        "card or `recall`",
        "`memjoin forget <id>`",
        "own terminal",
        "no undo",
    ],
)
def test_the_last_bullet_says_how_a_forget_happens(phrase: str) -> None:
    tail = " ".join(INSTRUCTIONS[INSTRUCTIONS.rindex("\n- ") :].split())
    assert phrase in tail
    assert phrase not in " ".join(INSTRUCTIONS[: INSTRUCTIONS.rindex("\n- ")].split())


def test_the_forget_bullet_holds_no_marker_example() -> None:
    tail = INSTRUCTIONS[INSTRUCTIONS.rindex("\n- ") :]
    assert "memjoin:" not in tail
    examples = re.findall(r"`(memjoin: [^`]+)`", INSTRUCTIONS)
    assert not [e for e in examples if "forget" in e]


def test_instructions_name_like_and_where_to_find_a_task() -> None:
    bullet = " ".join(INSTRUCTIONS[INSTRUCTIONS.index(NEW_BULLET) :].split())
    for part in ("`like:t7`", "`past tasks`", "if one fits", "most similar"):
        assert part in bullet, part


@pytest.mark.parametrize(
    "phrase",
    [
        "For `by:user`, the user's words set both ends",
        "opens in the reply to their start word",
        "not while they prepare",
        "ends in the reply to their done",
        "not in the reply that hands over the last part",
    ],
)
def test_a_user_pace_task_opens_and_ends_on_the_users_word(phrase: str) -> None:
    """Owner, 2026-11-17: tasks at the user's pace opened while he prepared and closed in the
    reply with a lesson's last part, so that part's reading wasn't counted."""
    bullet = " ".join(INSTRUCTIONS[INSTRUCTIONS.index(NEW_BULLET) :].split())
    assert phrase in bullet


def test_the_user_pace_rule_comes_last() -> None:
    bullet = " ".join(INSTRUCTIONS[INSTRUCTIONS.index(NEW_BULLET) :].split())
    assert bullet.index("wait 30m") < bullet.index("For `by:user`")


def test_instructions_name_the_pace_and_the_paces_defaults() -> None:
    bullet = " ".join(INSTRUCTIONS[INSTRUCTIONS.index(NEW_BULLET) :].split())
    for part in ("`by:user`", "`by:claude`", "the user sets the pace", "exercise and reading"):
        assert part in bullet, part


def test_instructions_tie_the_wait_to_the_user_being_away() -> None:
    bullet = " ".join(INSTRUCTIONS[INSTRUCTIONS.index(NEW_BULLET) :].split())
    assert "away from the chat" in bullet
    assert "last line" in bullet
    [example] = [e for e in re.findall(r"`(memjoin: [^`]+)`", bullet) if " wait " in e]
    marker = parse_marker(f"ok\n{example}", today=date(2026, 11, 10))
    assert marker is not None
    assert marker.wait == 30


def test_by_user_parses_on_the_documented_task_example() -> None:
    found = re.findall(r"`(memjoin: [^`]+)`", INSTRUCTIONS)
    [example] = [e for e in found if e.startswith("memjoin: task+")]  # the start line's
    marker = parse_marker(f"ok\n{example} by:user", today=date(2026, 11, 10))
    assert marker is not None
    assert marker.ignored == ()
    assert isinstance(marker.tasks[0], TaskStart)
    assert marker.tasks[0].pace == "user"


@pytest.mark.parametrize("word", ["factor", "calibrat", "predict", "median", "measured"])
def test_instructions_say_nothing_about_measured_time(word: str) -> None:
    assert not re.search(rf"\b{word}", INSTRUCTIONS.lower())  # `refactor` is a task kind


# --- remember ---


@pytest.mark.anyio
async def test_remember_stores_a_stated_fact(client: Client, home: Path) -> None:
    assert await call(
        client, text="bullet lists over prose", category="preference", keywords="lists format"
    ) == (False, "saved f1")
    f = mem(home).fact(1)
    assert (f.text, f.category, f.confidence, f.keywords, f.sensitive) == (
        "bullet lists over prose",
        "preference",
        1.0,
        "lists format",
        False,
    )
    [event] = mem(home).events(RecordKind.FACT, 1)
    assert (event.action, event.source, event.session_id) == ("created", "stated", None)


@pytest.mark.anyio
async def test_sensitive_only_when_asked(client: Client, home: Path) -> None:
    await call(client, text="a", category="other")
    await call(client, text="b", category="other", sensitive=True)
    assert [mem(home).fact(i).sensitive for i in (1, 2)] == [False, True]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "args",
    [
        {"text": "x", "category": "other", "valid_from": "Sept 2026"},
        {"text": "x", "category": "other", "valid_from": "2026-09-31"},
        {"text": "x", "category": "other", "valid_from": "2026-09-01", "expected_end": "2026-08"},
        {"text": "   ", "category": "other"},
        {"text": "cpr 010190-1234", "category": "identity"},
        {"text": "x", "category": "identity", "key": "tooling.os"},
        {"text": "x", "category": "other", "episode": "e99"},
        {"text": "x", "category": "other", "episode": "x1"},
        {"text": "x", "category": "other", "episode": "f1"},
        {"text": "x", "category": "health"},
    ],
)
async def test_refusals_write_nothing(client: Client, home: Path, args: dict[str, Any]) -> None:
    error, text = await call(client, **args)
    assert error
    assert fact_count(home) == 0
    assert "010190" not in text


@pytest.mark.anyio
async def test_refusal_names_the_rule(client: Client) -> None:
    assert "cpr" in (await call(client, text="cpr 010190-1234", category="identity"))[1]


@pytest.mark.anyio
async def test_same_day_replacement_and_dead_episode(client: Client, home: Path) -> None:
    await call(client, text="a", category="situation", key="situation.x", valid_from="2026-09-01")
    error, text = await call(
        client, text="b", category="situation", key="situation.x", valid_from="2026-09-01"
    )
    assert not error  # wave 2, A5.1/A4.3: the same day's value is corrected, not refused
    assert text == "saved f2; replaces f1, set the same day"
    m = mem(home)
    assert m.fact(1).record_status is RecordStatus.CORRECTED
    e = m.add_episode(EpisodeKind.OTHER, "gone", provenance=Provenance(Source.STATED))
    m.retract(RecordKind.EPISODE, e.id, provenance=Provenance(Source.STATED), reason="never")
    assert (await call(client, text="c", category="other", episode=f"e{e.id}"))[0]
    assert m.fact(2).record_status is RecordStatus.CURRENT


@pytest.mark.anyio
async def test_an_episode_ref_above_sqlite_max_is_a_clean_error(client: Client, home: Path) -> None:
    error, text = await call(client, text="a", category="other", episode="e99999999999999999999")
    assert error
    assert "display id" in text
    assert "internal error" not in text
    assert fact_count(home) == 0


@pytest.mark.anyio
async def test_outputs_and_errors_are_capped(client: Client, home: Path) -> None:
    counter = HeuristicTokenCounter()
    long = "lab notes " * 60
    await call(
        client,
        text=long[:299],
        category="situation",
        key="situation.notes",
        valid_from="2026-01-01",
    )
    error, text = await call(
        client, text="short", category="situation", key="situation.notes", valid_from="2026-02-01"
    )
    assert not error
    assert counter.count(text) <= 100
    long_key = "situation." + "k" * 280  # a later holder's refusal names the key
    await call(client, text="x", category="situation", key=long_key, valid_from="2026-09-02")
    error, text = await call(
        client, text="y", category="situation", key=long_key, valid_from="2026-09-01"
    )
    assert error
    assert counter.count(text) <= 100


# --- not set up / outdated ---


@pytest.mark.anyio
async def test_not_initialised_creates_nothing(tmp_path: Path) -> None:
    home = tmp_path / "nothing"
    async with Client(build_server({"MEMORY_HOME": str(home)}, FixedClock(NOW))) as c:
        error, text = await call(c, text="x", category="other")
    assert error
    assert "memjoin init" in text
    assert not home.exists()


@pytest.mark.anyio
@pytest.mark.parametrize("version", [0, 99])
async def test_wrong_schema_is_refused(client: Client, home: Path, version: int) -> None:
    db(home).execute(f"PRAGMA user_version = {version}")
    error, _ = await call(client, text="x", category="other")
    assert error
    db(home).execute("PRAGMA user_version = 1")
    assert fact_count(home) == 0


@pytest.mark.anyio
async def test_memory_home_is_read_per_call(tmp_path: Path, home: Path) -> None:
    env: dict[str, str] = {"MEMORY_HOME": str(tmp_path / "elsewhere")}
    async with Client(build_server(env, FixedClock(NOW))) as c:
        assert (await call(c, text="x", category="other"))[0]
        env["MEMORY_HOME"] = str(home)
        assert await call(c, text="x", category="other") == (False, "saved f1")


# --- the real process ---


@pytest.mark.anyio
async def test_stdio_server_starts(home: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "memjoin.adapters.mcp"],
        env={"MEMORY_HOME": str(home), "PATH": ""},
    )
    async with Client(params) as c:
        assert [t.name for t in (await c.list_tools()).tools] == [
            "recall",
            "remember",
            "fix",
            "get_learner_context",
        ]
        assert (await call(c, text="via stdio", category="other"))[1] == "saved f1"


# --- fix ---


async def fix(client: Client, **args: Any) -> tuple[bool, str]:
    result = await client.call_tool("fix", args)
    return bool(result.is_error), "".join(getattr(p, "text", "") for p in result.content)


def add(home: Path, text: str = "3rd sem", **kw: Any) -> int:
    kw.setdefault("confidence", 0.9)
    return (
        mem(home)
        .add_fact(text, Category.SITUATION, provenance=Provenance(Source.STATED), **kw)
        .fact.id
    )


def history(home: Path, kind: RecordKind, record_id: int) -> list[tuple[str, str, str | None]]:
    return [(e.action, e.source, e.reason) for e in mem(home).events(kind, record_id)]


@pytest.mark.anyio
async def test_fix_schema(client: Client) -> None:
    tool = next(t for t in (await client.list_tools()).tools if t.name == "fix")
    assert set(tool.input_schema["required"]) == {"id", "action"}
    action = tool.input_schema["properties"]["action"]
    assert set(action.get("enum") or action["anyOf"][0]["enum"]) == {
        "link",
        "confirm",
        "end",
        "correct",
        "retract",
        "revert",
        "merge",
    }
    notes = tool.annotations
    assert notes is not None
    assert (
        notes.read_only_hint,
        notes.destructive_hint,
        notes.idempotent_hint,
        notes.open_world_hint,
    ) == (False, False, False, False)


@pytest.mark.anyio
async def test_confirm(client: Client, home: Path) -> None:
    f = add(home, valid_from=date(2026, 9, 1), expected_end=date(2026, 10, 30))
    assert await fix(client, id=f"f{f}", action="confirm", at="2027-01") == (
        False,
        f"confirmed f{f} (expected end 2027-01-31)",
    )
    assert mem(home).fact(f).period.expected_end == date(2027, 1, 31)
    assert await fix(client, id=f"f{f}", action="confirm") == (False, f"confirmed f{f}")
    assert history(home, RecordKind.FACT, f)[1:] == [
        ("confirmed", "confirmed", "confidence 0.9 -> 1.0"),
        ("confirmed", "confirmed", None),
    ]
    assert mem(home).fact(f).confidence == 1.0


@pytest.mark.anyio
async def test_confirming_a_check_record_without_a_date_makes_it_current(
    client: Client, home: Path
) -> None:
    """Wave 2, A6.10 (owner, 2026-11-12): it no longer stays `check?` forever."""
    f = add(home, valid_from=date(2026, 9, 1), expected_end=date(2026, 10, 30))
    assert mem(home).facts() == [(mem(home).fact(f), State.CHECK)]
    assert await fix(client, id=f"f{f}", action="confirm") == (False, f"confirmed f{f}")
    assert mem(home).fact(f).period.expected_end is None
    assert mem(home).facts() == [(mem(home).fact(f), State.CURRENT)]
    assert history(home, RecordKind.FACT, f)[-1] == (
        "confirmed",
        "confirmed",
        "confidence 0.9 -> 1.0; expected end cleared",
    )


@pytest.mark.anyio
async def test_end(client: Client, home: Path) -> None:
    f = add(home, valid_from=date(2026, 2, 1))
    # a month means "through that month" (owner, 2026-11-07); valid_to is exclusive
    assert await fix(client, id=f"f{f}", action="end", at="2026-09", reason="new semester") == (
        False,
        f"ended f{f} (no longer true from 2026-10-01)",
    )
    assert mem(home).fact(f).period.valid_to == date(2026, 10, 1)
    assert history(home, RecordKind.FACT, f)[-1] == ("ended", "stated", "new semester")
    g = add(home, "other")
    assert await fix(client, id=f"f{g}", action="end") == (
        False,
        f"ended f{g} (no longer true from 2026-11-01)",
    )
    d = add(home, "a day", valid_from=date(2026, 1, 1))
    assert not (await fix(client, id=f"f{d}", action="end", at="2026-09-15"))[0]
    assert mem(home).fact(d).period.valid_to == date(2026, 9, 15)  # a day: as given
    h = add(home, "later", valid_from=date(2026, 1, 1))
    assert not (await fix(client, id=f"f{h}", action="end", at="2027-06"))[0]  # future: allowed
    assert mem(home).fact(h).period.valid_to == date(2027, 7, 1)


@pytest.mark.anyio
async def test_end_a_month_before_the_start_names_both_dates(client: Client, home: Path) -> None:
    f = add(home, valid_from=date(2026, 9, 15))
    error, text = await fix(client, id=f"f{f}", action="end", at="2026-08")
    assert error
    assert "starts 2026-09-15, so it can't end 2026-09-01" in text


@pytest.mark.anyio
async def test_a_users_correction_leaves_unsure(client: Client, home: Path) -> None:
    """Slice 6 fix 17a, end to end: an observed fact corrected in chat is a stated one."""
    f = (
        mem(home)
        .add_fact(
            "skims long explanations",
            Category.LEARNING,
            provenance=Provenance(Source.OBSERVED),
            confidence=0.4,
        )
        .fact.id
    )
    error, text = await fix(
        client, id=f"f{f}", action="correct", text="reads the explanation first", reason="wrong"
    )
    assert not error, text
    new = mem(home).fact(f).corrected_by
    assert new is not None
    assert mem(home).fact(new).confidence == 0.9


@pytest.mark.anyio
async def test_end_an_episode_ends_its_facts(client: Client, home: Path) -> None:
    e = mem(home).add_episode(
        EpisodeKind.EDUCATION,
        "BSc",
        provenance=Provenance(Source.STATED),
        valid_from=date(2025, 9, 1),
    )
    f = add(home, episode_id=e.id, expected_end=date(2027, 1, 31))
    assert (await fix(client, id=f"e{e.id}", action="end"))[0] is False
    states = {x.id: s for x, s in mem(home).facts(states=frozenset(State))}
    assert states[f] is State.PAST


@pytest.mark.anyio
async def test_correct_fact_changes_only_the_text(client: Client, home: Path) -> None:
    e = mem(home).add_episode(EpisodeKind.EDUCATION, "BSc", provenance=Provenance(Source.STATED))
    f = (
        mem(home)
        .add_fact(
            "3rd sme",
            Category.SITUATION,
            provenance=Provenance(Source.STATED),
            confidence=0.9,
            key="education.semester",
            episode_id=e.id,
            sensitive=True,
            valid_from=date(2026, 9, 1),
        )
        .fact
    )
    error, text = await fix(client, id=f"f{f.id}", action="correct", text="3rd sem", reason="typo")
    assert (error, text) == (False, f"corrected f{f.id} → f{f.id + 1}")
    new = mem(home).fact(f.id + 1)
    assert new.text == "3rd sem"
    assert (new.key, new.category, new.sensitive, new.episode_id, new.period, new.confidence) == (
        f.key,
        f.category,
        f.sensitive,
        f.episode_id,
        f.period,
        f.confidence,
    )
    assert mem(home).fact(f.id).record_status is RecordStatus.CORRECTED
    assert history(home, RecordKind.FACT, f.id)[-1] == ("corrected", "stated", "typo")


@pytest.mark.anyio
async def test_correct_episode_changes_only_the_title(client: Client, home: Path) -> None:
    m = mem(home)
    parent = m.add_episode(EpisodeKind.EDUCATION, "BSc", provenance=Provenance(Source.STATED))
    e = m.add_episode(
        EpisodeKind.PROJECT,
        "plot app",
        provenance=Provenance(Source.STATED),
        parent_id=parent.id,
        path="/home/example/plot-app",
        valid_from=date(2026, 10, 1),
    )
    error, text = await fix(client, id=f"e{e.id}", action="correct", text="plot-app", reason="name")
    assert (error, text) == (False, f"corrected e{e.id} → e{e.id + 1}")
    new = mem(home).episode(e.id + 1)
    assert new.title == "plot-app"
    assert (new.kind, new.parent_id, new.path, new.period, new.sensitive) == (
        e.kind,
        e.parent_id,
        e.path,
        e.period,
        e.sensitive,
    )


@pytest.mark.anyio
async def test_retract(client: Client, home: Path) -> None:
    f = add(home, "lives in Hamburg")
    assert await fix(client, id=f"f{f}", action="retract", reason="joke") == (
        False,
        f"retracted f{f}",
    )
    assert mem(home).fact(f).record_status is RecordStatus.RETRACTED
    assert history(home, RecordKind.FACT, f)[-1] == ("retracted", "stated", "joke")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "args"),
    [
        ("confirm", {"text": "x"}),
        ("confirm", {"reason": "x"}),
        ("end", {"text": "x"}),
        ("correct", {"text": "x"}),
        ("correct", {"reason": "x"}),
        ("correct", {"text": "x", "reason": "r", "at": "2026-01"}),
        ("correct", {"text": "   ", "reason": "r"}),
        ("retract", {}),
        ("retract", {"reason": "  "}),
        ("retract", {"reason": "r", "text": "x"}),
        ("retract", {"reason": "r", "at": "2026-01"}),
        ("end", {"at": "2027-13"}),
        ("end", {"at": "tomorrow"}),
        ("confirm", {"at": "2026-02-30"}),
    ],
)
async def test_wrong_arguments_write_nothing(
    client: Client, home: Path, action: str, args: dict[str, str]
) -> None:
    f = add(home, valid_from=date(2026, 1, 1))
    error, _ = await fix(client, id=f"f{f}", action=action, **args)
    assert error
    assert len(history(home, RecordKind.FACT, f)) == 1
    assert mem(home).fact(f).period.valid_to is None
    assert fact_count(home) == 1


@pytest.mark.anyio
async def test_empty_at_means_absent(client: Client, home: Path) -> None:
    f = add(home)
    assert await fix(client, id=f"f{f}", action="confirm", at="") == (False, f"confirmed f{f}")


@pytest.mark.anyio
@pytest.mark.parametrize("ref", ["x1", "f", "F12", " f12", "f-1", "f0", "f12.5", "f999"])
async def test_bad_ids(client: Client, ref: str) -> None:
    error, text = await fix(client, id=ref, action="confirm")
    assert error
    assert "Traceback" not in text


@pytest.mark.anyio
@pytest.mark.parametrize("ref", ["p1", "s1"])  # tasks (t1) take fix since slice 5
async def test_unsupported_kinds(client: Client, ref: str) -> None:
    error, text = await fix(client, id=ref, action="retract", reason="x")
    assert error
    assert "fix yet" in text


@pytest.mark.anyio
async def test_dead_records_are_refused(client: Client, home: Path) -> None:
    f = add(home)
    await fix(client, id=f"f{f}", action="correct", text="new", reason="r")
    assert (await fix(client, id=f"f{f}", action="correct", text="again", reason="r"))[0]
    g = add(home, "other")
    await fix(client, id=f"f{g}", action="retract", reason="r")
    error, text = await fix(client, id=f"f{g}", action="confirm")
    assert error
    assert "retracted" in text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "args"),
    [
        ("correct", {"text": "cpr 010190-1234", "reason": "r"}),
        ("correct", {"text": "new", "reason": "password: hunter2"}),
        ("end", {"reason": "password: hunter2"}),
        ("retract", {"reason": "cpr 010190-1234"}),
    ],
)
async def test_refused_content_leaves_the_record(
    client: Client, home: Path, action: str, args: dict[str, str]
) -> None:
    f = add(home)
    error, text = await fix(client, id=f"f{f}", action=action, **args)
    assert error
    assert "hunter2" not in text
    assert "010190" not in text
    assert fact_count(home) == 1
    assert mem(home).fact(f).record_status is RecordStatus.CURRENT
    assert len(history(home, RecordKind.FACT, f)) == 1


@pytest.mark.anyio
async def test_core_rule_errors_pass_through(client: Client, home: Path) -> None:
    f = add(home, valid_from=date(2026, 9, 1))
    assert (await fix(client, id=f"f{f}", action="end", at="2026-08-01"))[0]  # before start
    assert not (await fix(client, id=f"f{f}", action="end", at="2026-10-01"))[0]
    error, text = await fix(client, id=f"f{f}", action="end")
    assert error
    assert "already ended" in text


@pytest.mark.anyio
async def test_fix_caps_and_never_echoes_a_long_reason(client: Client, home: Path) -> None:
    counter = HeuristicTokenCounter()
    f = add(home)
    reason = "because " * 24
    error, text = await fix(client, id=f"f{f}", action="retract", reason=reason)
    assert not error
    assert "because" not in text
    assert counter.count(text) <= 100


@pytest.mark.anyio
async def test_remember_and_fix_take_a_caller(client: Client, home: Path) -> None:
    error, _ = await call(client, text="uses R", category="tooling", caller="tasks-app")
    assert not error
    result = await client.call_tool(
        "fix", {"id": "f1", "action": "retract", "reason": "wrong", "caller": "main"}
    )
    assert not result.is_error
    callers = [r[0] for r in db(home).execute("SELECT caller FROM record_events ORDER BY id")]
    assert callers == ["tasks-app", "main"]


@pytest.mark.anyio
async def test_a_bad_caller_writes_nothing(client: Client, home: Path) -> None:
    error, text = await call(client, text="uses R", category="tooling", caller="Tasks App")
    assert error
    assert "caller" in text
    assert fact_count(home) == 0


# --- tasks (slice 5 cycle 16; design chunk 8 item 5) ---


def test_instructions_give_the_task_grammar() -> None:
    from memjoin.core.marker import parse_marker
    from memjoin.core.task_kinds import TASK_KINDS

    flat = " ".join(INSTRUCTIONS.split())
    assert '`memjoin: task+ "CSV export" feature 45m`' in flat
    assert "`memjoin: task t7 done` (or dropped, continue; t7: its id)" in flat
    assert "a break the user announces ends the reply with `memjoin: task t7 pause`" in flat
    assert "10 min or more" in flat
    assert "in this session" in flat  # v1: no offline tasks
    # the start line (cycle 18c): the estimate before the work, the end in the same reply
    assert "before any tool use, the reply's first line is like" in flat
    assert "the reply that finishes it ends with `memjoin: task done`" in flat
    kinds = re.search(r"kind ([a-z, ]+) or other\)", flat)
    assert kinds is not None
    assert [*kinds.group(1).split(", "), "other"] == list(TASK_KINDS)
    assert "raw estimate first" not in flat
    # the examples parse
    for line in (
        'memjoin: task+ "CSV export" feature 45m',
        "memjoin: task t7 done",
        "memjoin: task done",
    ):
        marker = parse_marker("done.\n" + line, today=date(2026, 11, 5))
        assert marker is not None
        assert marker.tasks


@pytest.mark.anyio
async def test_there_is_no_estimate_tool(client: Client) -> None:
    """Claude never sees calibration (owner, 2026-11-05)."""
    assert not [t.name for t in (await client.list_tools()).tools if "estimate" in t.name]


def test_the_task_rule_comes_after_the_critical_ones() -> None:
    assert "task+" not in INSTRUCTIONS[:512]


@pytest.mark.anyio
async def test_recall_describes_tasks(client: Client) -> None:
    tool = next(t for t in (await client.list_tools()).tools if t.name == "recall")
    text = " ".join((tool.description or "").split())
    for part in ("task+", "in:<domain>", "todo:<uuid>", "feature", "admin"):
        assert part in text, part
    assert "before the first tool call" in text  # the start line (cycle 18c)
    assert "Starts go on a text's first line, ends on the last line or a later" in text
    assert "`memjoin: task done`" in text


@pytest.mark.anyio
async def test_an_ended_sensitive_value_is_not_echoed(client: Client) -> None:
    """Wave 2, A5.R6: the reply named the ended holder's text even when it was sensitive."""
    await call(
        client,
        text="walrus condition stage two",
        category="situation",
        key="situation.health",
        valid_from="2026-09-01",
        sensitive=True,
    )
    error, text = await call(
        client,
        text="recovered",
        category="situation",
        key="situation.health",
        valid_from="2026-10-01",
    )
    assert not error
    assert "walrus" not in text
    assert "ended f1 (sensitive)" in text


def test_instructions_say_a_paused_task_needs_continue() -> None:
    flat = " ".join(INSTRUCTIONS.split())
    sentence = "A paused task on the card gets this session's time only after a start line like"
    assert sentence in flat
    assert flat.index(sentence) > flat.index("Segments join with")  # with the task rules
    assert "`memjoin: task t7 continue`" in INSTRUCTIONS
    assert len(INSTRUCTIONS) <= 3800  # margin under Claude Code's 4096


def test_instructions_say_several_tasks_go_in_one_reply() -> None:
    from memjoin.core.marker import TaskChange, TaskStart

    last = task_bullet()
    assert "Several tasks in one reply: a later text whose first line is like" in last
    example = 'memjoin: task done · task+ "Cycle 2" feature 30m'
    assert f"`{example}`" in INSTRUCTIONS
    marker = parse_marker(f"ok\n{example}", today=date(2026, 11, 17))
    assert marker is not None
    assert marker.ignored == ()
    assert [type(t) for t in marker.tasks] == [TaskChange, TaskStart]
    assert len(INSTRUCTIONS) <= 3800


def test_instructions_ask_for_the_go_back_word() -> None:
    """The alone / with-Claude split (owner, 2026-11-18): the user marks going back to the text."""
    last = task_bullet()
    sentence = (
        "In a `by:user` reading or exercise task, the first reply of a discussion ends with a "
        'short "tell me when you go back to it"; the reply to their "back" ends with the wait '
        "line."
    )
    assert sentence in last
    assert last.index(sentence) > last.index("Several tasks in one reply")
    assert len(INSTRUCTIONS) <= 3800
