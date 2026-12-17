"""The plugin's `/memory-setup` interview (design chunk 10, "Setup and cold start").

The skill's question table is the only place the model learns which category and key each
answer gets, so these tests tie it to `core` and to the real `remember` tool: every key passes
the key-scope rule, and every example fact is saved through the MCP server.
"""

import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import pytest
from mcp import Client

from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp.server import build_server
from memjoin.core.checks import check_key, key_scope
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.memory import Category, Memory

PLUGIN = Path(__file__).resolve().parents[2] / "plugin"
SKILL = PLUGIN / "skills" / "memory-setup" / "SKILL.md"
NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
HEADER = ["#", "question", "category", "key", "example fact"]
LEARNING_KEYS = {
    "learning.order",
    "learning.overview",
    "learning.depth",
    "learning.format",
    "learning.check_questions",
}
# design chunk 10: study or work, languages, tools, goals, how the user learns
ALLOWED = {"situation", "preference", "tooling", "goal", "learning"}


class Row(NamedTuple):
    question: str
    category: str
    key: str
    example: str


def split(path: Path) -> tuple[dict[str, str], str]:
    text = path.read_text(encoding="utf-8")
    match = re.fullmatch(r"---\n(.*?)\n---\n(.*)", text, re.DOTALL)
    assert match, f"{path.name} has no frontmatter"
    meta = {}
    for line in match[1].splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, match[2]


def cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def rows() -> list[Row]:
    _, body = split(SKILL)
    lines = [line for line in body.splitlines() if line.startswith("|")]
    assert cells(lines[0]) == HEADER
    assert set("".join(cells(lines[1]))) <= {"-"}
    result = []
    for n, line in enumerate(lines[2:], start=1):
        number, question, category, key, example = cells(line)
        assert number == str(n)
        assert question, line
        assert example, line
        result.append(Row(question, category, key, example.strip("`")))
    return result


def normalised(text: str) -> str:
    return " ".join(text.lower().split())


# --- frontmatter ---


def remember_tool_name() -> str:
    """Claude Code's name for a plugin's MCP tool: mcp__plugin_<plugin>_<server>__<tool>."""
    plugin = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    [server] = json.loads((PLUGIN / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    return f"mcp__plugin_{plugin['name']}_{server}__remember"


def test_frontmatter_and_the_one_tool() -> None:
    meta, body = split(SKILL)
    assert meta["name"] == "memory-setup"
    assert meta["disable-model-invocation"] == "true"
    assert meta["allowed-tools"] == remember_tool_name()
    assert "`remember`" in body
    assert "/memory-setup" in meta["description"]
    assert "proactively" not in meta["description"].lower()


# --- the question table ---


def test_table_size_and_categories() -> None:
    table = rows()
    assert 8 <= len(table) <= 12
    categories = {r.category for r in table}
    assert categories <= {str(c) for c in Category}
    assert categories <= ALLOWED


def test_keys_follow_the_scope_rule_and_are_unique() -> None:
    keys = [r.key for r in rows() if r.key]
    assert len(keys) == len(set(keys))
    for row in rows():
        if row.key:
            assert check_key(row.key, key_scope(row.category, None)) == [], row
    assert check_key("preference.editor", key_scope("tooling", None)) != []  # not vacuous


def test_the_five_learning_keys() -> None:
    learning = {r.key for r in rows() if r.category == "learning" and r.key}
    assert learning == LEARNING_KEYS
    assert all(r.category == "learning" for r in rows() if r.key in LEARNING_KEYS)


def test_questions_are_open_not_either_or() -> None:
    """The owner was offered only two answers to "how do you learn" (real session,
    2026-11-02). Suggested values are examples after an open question, never the question."""
    for r in rows():
        question, _, suggestions = re.sub(
            r" For (example|instance), ", " FOR ", r.question
        ).partition(" FOR ")
        assert " or " not in question.replace("year or two", ""), r.question
        if r.key in LEARNING_KEYS:
            assert suggestions, r.question
            assert re.search(r"\b(a mix|it depends|depending)\b", suggestions), r.question


# A word-list tripwire, not proof: it misses paraphrases such as "where are you based".
DENY = re.compile(
    r"\b(name|age|born|birth|address|live|location|health|partner|relationship|married"
    r"|employer|student number|id|cpr|password|account|religio\w*|politic\w*)\b"
)


def test_no_question_asks_for_personal_identifiers() -> None:
    for row in rows():
        assert not DENY.search(row.question.lower()), row.question


# --- the rules ---


@pytest.mark.parametrize(
    "anchor",
    [
        "one question at a time",
        "can be skipped",
        "`stop` ends the interview",
        "a skipped question means nothing is stored",
        "look at the memjoin card",
        "saved earlier in this conversation",
        "including earlier runs of this interview",
        "the later save wins over the card",
        "an unchanged answer means nothing is stored",
        "only what the user said; never add or guess",
        "pass `valid_from` or `expected_end` only for a date the user gave",
        "pass `sensitive=true` only when the user asks",
        "a name with a role",
        "never store id numbers, account numbers or passwords",
        "one line per fact with its id",
        "use no other tool",
        "ask each question openly",
        "never a list to pick from",
        'the user\'s own words are fine, including "it depends"',
        "only when it matches what the user said",
    ],
)
def test_rules(anchor: str) -> None:
    _, body = split(SKILL)
    assert anchor in normalised(body)


# --- the examples, saved through the real tool ---


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_every_example_is_saved_and_a_rerun_ends_keyed_facts(tmp_path: Path) -> None:
    home = tmp_path / "memory"
    out, err = io.StringIO(), io.StringIO()
    env = {"MEMORY_HOME": str(home)}
    assert cli(["init"], stdout=out, stderr=err, env=env, now=NOW, cwd="/x", git=None) == 0
    table = rows()

    async def save(client: Client, row: Row) -> str:
        args = {"text": row.example, "category": row.category}
        if row.key:
            args["key"] = row.key
        result = await client.call_tool("remember", args)
        text = "".join(getattr(part, "text", "") for part in result.content)
        assert not result.is_error, (row, text)
        assert text.startswith("saved f"), (row, text)
        return text

    async with Client(build_server(env, FixedClock(NOW))) as client:
        assert "remember" in {t.name for t in (await client.list_tools()).tools}
        first = [await save(client, row) for row in table]
        second = [await save(client, row) for row in table]

    for row, a, b in zip(table, first, second, strict=True):
        first_id = a.removeprefix("saved ").split(";")[0]
        if row.key:
            assert f"; ended {first_id} (" in b, (row, b)
        else:
            assert "ended" not in b, (row, b)

    memory = Memory(connect(home / "memory.db"), FixedClock(NOW))
    live = [fact for fact, _ in memory.facts()]
    keyed = sum(1 for r in table if r.key)
    assert len(live) == keyed + 2 * (len(table) - keyed)  # why the skill checks the card first
    assert not any(f.sensitive for f in live)
    assert {f.key for f in live if f.key} == {r.key for r in table if r.key}
