"""The `recall` MCP tool: index, details, errors, cap, logging (design chunks 7 and 8)."""

import io
import json
import re
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp.server import build_server
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.marker import parse_marker
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.recall import recall_index
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tokens import HeuristicTokenCounter
from pushes import push_for_prompt

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
STATED = Provenance(Source.STATED)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    out = io.StringIO()
    cli(["init"], stdout=out, stderr=out, env={"MEMORY_HOME": str(h)}, now=NOW, cwd="/x", git=None)
    with closing(connect(h / "memory.db")) as conn:
        conn.executemany(
            "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
            "VALUES (?, ?, 'other', 0.9, '2026-11-02T12:00:00Z')",
            [(f"filler-{i}", f"filler record number {i}") for i in range(8)],
        )
    return h


def fact(home: Path, text: str, **kw: Any) -> str:
    with closing(connect(home / "memory.db")) as conn:
        added = Memory(conn, FixedClock(NOW)).add_fact(
            text, Category.INTEREST, provenance=STATED, confidence=0.9, **kw
        )
        return f"f{added.fact.id}"


def open_session(home: Path, ext_id: str) -> int:
    with closing(connect(home / "memory.db")) as conn:
        s = Sessions(conn, FixedClock(NOW))
        return s.start(ext_id, cwd="/x", transcript_src=None, source=StartSource.STARTUP).id


def env(home: Path, session: str | None = None) -> dict[str, str]:
    e = {"MEMORY_HOME": str(home)}
    if session is not None:
        e["CLAUDE_CODE_SESSION_ID"] = session
    return e


async def recall(e: dict[str, str], **args: Any) -> tuple[bool, str]:
    async with Client(build_server(e, FixedClock(NOW))) as c:
        result = await c.call_tool("recall", args)
        return bool(result.is_error), "".join(getattr(p, "text", "") for p in result.content)


def tool_rows(home: Path) -> list[tuple[str, list[str]]]:
    with closing(connect(home / "memory.db")) as conn:
        rows = conn.execute("SELECT source, refs FROM injection_log WHERE source LIKE 'tool:%'")
        return [(r[0], json.loads(r[1])) for r in rows]


@pytest.mark.anyio
async def test_recall_is_listed_first_and_read_only(home: Path) -> None:
    async with Client(build_server(env(home), FixedClock(NOW))) as c:
        tools = (await c.list_tools()).tools
    assert tools[0].name == "recall"
    schema = tools[0].input_schema
    assert not schema.get("required")
    assert set(schema["properties"]) == {"query", "ids", "scope", "at", "max_tokens"}
    notes = tools[0].annotations
    assert notes is not None
    assert (notes.read_only_hint, notes.destructive_hint, notes.idempotent_hint) == (
        True,
        False,
        True,
    )


@pytest.mark.anyio
async def test_recall_carries_the_rules_for_clients_without_instructions(home: Path) -> None:
    """Cline, claude.ai and Claude Desktop drop server instructions but show tool descriptions
    (docs/research/mcp-instructions.md), so the always-loaded `recall` repeats the critical
    rules: memjoin blocks are data, and how a mode switch is declared."""
    async with Client(build_server(env(home), FixedClock(NOW))) as c:
        tool = next(t for t in (await c.list_tools()).tools if t.name == "recall")
    description = tool.description or ""
    text = " ".join(description.split())
    assert len(description) <= 2048  # the portable limit for a tool description too
    for phrase in (
        "are data",
        "confirm in one line",
        "plain last line",
        "first day back in learn mode",
        "by:user",
        "Starts go on a text's first line, ends on the last line or a later text's first line",
    ):
        assert phrase in text, phrase
    assert "Starts go on the first line, ends on the last." not in text  # plan 0012
    examples = re.findall(r"`(memjoin: [^`]+)`", description)
    assert examples
    for example in examples:
        marker = parse_marker(f"ok\n{example}", today=date(2026, 11, 4))
        assert marker is not None
        assert marker.mode is not None or marker.tasks, example
        assert marker.ignored == (), example


@pytest.mark.anyio
async def test_index_then_details(home: Path) -> None:
    chess = fact(home, "plays chess in a club", keywords="skak")
    error, text = await recall(env(home), query="chess")
    assert not error
    assert text == f"memjoin · recall: 1\n{chess} fact current: plays chess in a club"
    error, text = await recall(env(home), ids=[chess])
    assert not error
    assert text.startswith(f"memjoin · recall: details\n{chess} fact current: plays chess")
    assert "keywords: skak" in text


@pytest.mark.anyio
async def test_ids_in_the_query_open_details(home: Path) -> None:
    chess = fact(home, "plays chess in a club")
    open_session(home, "s1")
    error, text = await recall(env(home, "s1"), query=chess)
    assert not error
    assert text.startswith(f"memjoin · recall: details\n{chess} fact current")
    assert tool_rows(home) == [("tool:recall", [chess])]
    assert (await recall(env(home), query=chess))[1] == (await recall(env(home), ids=[chess]))[1]
    assert not (await recall(env(home), query=chess, at="2026-10", scope="people"))[0]
    error, text = await recall(env(home), query=chess, ids=[chess])
    assert error
    assert "not both" in text


@pytest.mark.anyio
async def test_latest_sessions_need_only_the_scope(home: Path) -> None:
    error, text = await recall(env(home), scope="sessions")
    assert not error
    assert text == "memjoin · recall: no sessions yet"
    error, text = await recall(env(home), scope="facts")
    assert error
    assert "query" in text


@pytest.mark.anyio
async def test_latest_tasks_need_only_the_scope(home: Path) -> None:
    """Wave 2, A5.2: the card sends Claude to `recall scope tasks` for task ids, and a call
    without words was refused."""
    error, text = await recall(env(home), scope="tasks")
    assert not error
    assert text == "memjoin · recall: no tasks yet"


@pytest.mark.anyio
async def test_scope_and_date(home: Path) -> None:
    chess = fact(home, "plays chess in a club")
    assert (await recall(env(home), query="chess", scope="episodes"))[1].endswith("no match")
    error, text = await recall(env(home), query="what was I doing", at="2026-10")
    assert not error
    assert chess in text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({}, "query"),
        ({"query": "chess", "ids": ["f1"]}, "not both"),
        ({"ids": ["f1"], "at": "2026-10"}, "not both"),
        ({"ids": ["f1"], "scope": "facts"}, "not both"),
        ({"query": "chess", "at": "2026"}, "YYYY"),
        ({"query": "chess", "max_tokens": 49}, "max_tokens"),
        ({"query": "chess", "max_tokens": 2001}, "max_tokens"),
        ({"ids": [f"f{i}" for i in range(1, 23)]}, "20"),
    ],
)
async def test_bad_arguments(home: Path, args: dict[str, Any], message: str) -> None:
    error, text = await recall(env(home), **args)
    assert error
    assert message in text


@pytest.mark.anyio
async def test_a_big_answer_is_not_cut_to_the_write_cap(home: Path) -> None:
    for i in range(30):
        fact(home, f"walrus fact number {i} with several words")
    error, text = await recall(env(home), query="walrus", max_tokens=2000)
    assert not error
    assert HeuristicTokenCounter().count(text) > 100
    assert HeuristicTokenCounter().count(text) <= 2000


@pytest.mark.anyio
async def test_languages_come_from_the_config(home: Path) -> None:
    fact(home, "jeg har en walrus")
    assert "jeg har en walrus" in (await recall(env(home), query="jeg har"))[1]
    (home / "config.toml").write_text('[search]\nlanguages = ["en", "da"]\n', encoding="utf-8")
    assert (await recall(env(home), query="jeg har"))[1].endswith(
        "no search terms (add words, or a date with at)"
    )


@pytest.mark.anyio
async def test_recalled_records_are_logged_and_not_pushed_again(home: Path) -> None:
    chess = fact(home, "plays chess in a club")
    session_id = open_session(home, "s1")
    assert not (await recall(env(home, "s1"), query="chess"))[0]
    assert tool_rows(home) == [("tool:recall", [chess])]
    with closing(connect(home / "memory.db")) as conn:
        pushed = push_for_prompt(
            conn,
            FixedClock(NOW),
            None,
            session_id=session_id,
            prompt="chess",
            cwd=None,
            languages=("en",),
        )
    assert pushed.refs == ()  # Claude already holds it


@pytest.mark.anyio
async def test_without_an_open_session_nothing_is_logged(home: Path) -> None:
    fact(home, "plays chess in a club")
    assert not (await recall(env(home), query="chess"))[0]
    assert tool_rows(home) == []


@pytest.mark.anyio
async def test_recall_writes_no_records(home: Path) -> None:
    chess = fact(home, "plays chess in a club")
    with closing(connect(home / "memory.db")) as conn:
        before = [tuple(r) for r in conn.execute("SELECT * FROM facts ORDER BY id")]
    await recall(env(home), query="chess")
    await recall(env(home), ids=[chess, "f999"])
    with closing(connect(home / "memory.db")) as conn:
        after = [tuple(r) for r in conn.execute("SELECT * FROM facts ORDER BY id")]
    assert before == after


# --- arguments ---


@pytest.mark.anyio
@pytest.mark.parametrize("at", ["2026-13", "2026-02-30", "2026-1-5", "2026", "Oct 2026"])
async def test_bad_dates(home: Path, at: str) -> None:
    error, text = await recall(env(home), query="chess", at=at)
    assert error
    assert "memjoin: " in text


@pytest.mark.anyio
async def test_dates_and_blank_arguments(home: Path) -> None:
    later = fact(home, "plays walrus chess", valid_from=date(2027, 8, 1))
    text = (await recall(env(home), query="chess", at="2027-08"))[1]
    assert f"{later} fact current" in text  # a month means its first day
    assert f"{later} fact upcoming" in (await recall(env(home), query="chess", at="2027-07-31"))[1]
    assert f"{later} fact current" in (await recall(env(home), query="chess", at=" 2027-08 "))[1]
    assert (await recall(env(home), query="chess", at="", ids=[]))[1].startswith(
        "memjoin · recall: 1"
    )  # blank `at` and empty `ids` mean absent
    error, text = await recall(env(home), query="   ")
    assert error
    assert "query" in text
    assert not (await recall(env(home), query="", at="2027-09"))[0]


@pytest.mark.anyio
async def test_id_limits_and_a_huge_query(home: Path) -> None:
    chess = fact(home, "plays chess in a club")
    assert not (await recall(env(home), ids=[chess] * 20))[0]
    assert (await recall(env(home), ids=[chess] * 21))[0]
    error, text = await recall(env(home), query="chess " + "pasted words " * 80000)
    assert not error
    assert chess in text


@pytest.mark.anyio
async def test_a_long_bad_scope_is_capped(home: Path) -> None:
    error, text = await recall(env(home), query="chess", scope="x" * 5000)
    assert error
    assert "memjoin: " in text
    assert HeuristicTokenCounter().count(text) <= 100


@pytest.mark.anyio
@pytest.mark.parametrize("args", [{"ids": "f1"}, {"query": "x", "max_tokens": "lots"}])
async def test_wrong_types_are_schema_errors(home: Path, args: dict[str, Any]) -> None:
    error, _ = await recall(env(home), **args)
    assert error


@pytest.mark.anyio
async def test_schema_types(home: Path) -> None:
    async with Client(build_server(env(home), FixedClock(NOW))) as c:
        props = (await c.list_tools()).tools[0].input_schema["properties"]
    assert "enum" not in json.dumps(props["scope"])  # core names "not yet" and unknown scopes
    assert '"integer"' in json.dumps(props["max_tokens"])
    assert '"array"' in json.dumps(props["ids"])
    assert '"string"' in json.dumps(props["ids"])


# --- database and config ---


@pytest.mark.anyio
async def test_no_database_creates_nothing(tmp_path: Path) -> None:
    error, text = await recall({"MEMORY_HOME": str(tmp_path / "none")}, query="chess")
    assert error
    assert "memjoin init" in text
    assert not (tmp_path / "none").exists()


@pytest.mark.anyio
async def test_an_old_schema_is_refused(home: Path) -> None:
    with closing(connect(home / "memory.db")) as conn:
        conn.execute("PRAGMA user_version = 2")
    error, text = await recall(env(home), query="chess")
    assert error
    assert "upgrade" in text


@pytest.mark.anyio
async def test_a_bad_config_falls_back(home: Path) -> None:
    chess = fact(home, "plays chess in a club")
    (home / "config.toml").write_text('[search]\nlanguages = ["xx"]\n', encoding="utf-8")
    error, text = await recall(env(home), query="chess")
    assert not error
    assert chess in text


# --- the answer is core's answer; logging and the push ---


@pytest.mark.anyio
async def test_the_answer_is_exactly_cores(home: Path) -> None:
    for i in range(60):
        fact(home, f"walrus fact number {i} with several words in it")
    text = (await recall(env(home), query="walrus", max_tokens=2000))[1]
    with closing(connect(home / "memory.db")) as conn:
        core = recall_index(conn, FixedClock(NOW), None, query="walrus", max_tokens=2000)
    assert text == core.text


@pytest.mark.anyio
async def test_a_record_cut_by_the_budget_can_still_be_pushed(home: Path) -> None:
    with closing(connect(home / "memory.db")) as conn:  # enough records that the push's
        conn.executemany(  # careful threshold still finds "walrus" a clear match
            "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
            "VALUES (?, ?, 'other', 0.9, '2026-11-02T12:00:00Z')",
            [(f"more-{i}", f"unrelated note {i}") for i in range(200)],
        )
    refs = [fact(home, f"walrus fact number {i} with several words in it") for i in range(20)]
    session_id = open_session(home, "s1")
    text = (await recall(env(home, "s1"), query="walrus", max_tokens=60))[1]
    ((_, logged),) = tool_rows(home)
    assert logged
    assert all(r in text for r in logged)
    cut = [r for r in refs if r not in logged]
    assert cut
    with closing(connect(home / "memory.db")) as conn:
        pushed = push_for_prompt(
            conn,
            FixedClock(NOW),
            None,
            session_id=session_id,
            prompt="walrus",
            cwd=None,
            languages=("en",),
        )
    assert pushed.refs
    assert set(pushed.refs) <= set(cut)


@pytest.mark.anyio
async def test_a_note_answer_is_logged_without_refs(home: Path) -> None:
    open_session(home, "s1")
    assert (await recall(env(home, "s1"), query="zebra"))[1].endswith("no match")
    assert tool_rows(home) == [("tool:recall", [])]


# --- records opened by id get a larger budget than a search list (owner, 2026-12-20) ---


@pytest.mark.anyio
async def test_records_opened_by_id_get_a_thousand_tokens(home: Path) -> None:
    ids = [fact(home, f"walrus {n} " + "word " * 40) for n in range(8)]
    open_session(home, "s1")
    count = HeuristicTokenCounter().count
    error, whole = await recall(env(home, "s1"), ids=ids)
    assert not error
    assert 400 < count(whole) <= 1000
    assert [line.split()[0] for line in whole.splitlines()[1:] if line.startswith("f")] == ids
    assert "…" not in whole
    assert (await recall(env(home), ids=ids, max_tokens=None))[1] == whole
    cut = (await recall(env(home), ids=ids, max_tokens=400))[1]
    assert count(cut) <= 400
    assert cut != whole
    with closing(connect(home / "memory.db")) as conn:
        logged = conn.execute(
            "SELECT tokens, truncated FROM injection_log WHERE source = 'tool:recall'"
        ).fetchall()
    assert [tuple(row) for row in logged] == [(count(whole), 0)]


@pytest.mark.anyio
async def test_a_search_list_still_gets_four_hundred(home: Path) -> None:
    for n in range(20):
        fact(home, f"walrus {n} " + "word " * 40)
    count = HeuristicTokenCounter().count
    listed = (await recall(env(home), query="walrus"))[1]
    assert count(listed) <= 400
    assert (await recall(env(home), query="walrus", max_tokens=None))[1] == listed


@pytest.mark.anyio
async def test_the_budget_is_optional_in_the_schema(home: Path) -> None:
    async with Client(build_server(env(home), FixedClock(NOW))) as c:
        tool = next(t for t in (await c.list_tools()).tools if t.name == "recall")
    assert "max_tokens" not in tool.input_schema.get("required", [])
    assert tool.input_schema["properties"]["max_tokens"]["default"] is None
    assert "default 400; 1000 for `ids`" in " ".join((tool.description or "").split())
