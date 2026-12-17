"""Writes linked to the open Claude Code session, and tool output in the injection log
(`docs/research/slice-2.md`, "Session ids"; design chunk 8, "Injection log")."""

import io
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp import server as server_module
from memjoin.adapters.mcp.server import build_server
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.requests import OUTPUT_CAP
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tokens import HeuristicTokenCounter

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
COUNTER = HeuristicTokenCounter()
ERROR_PREFIX = "Error executing tool {}: "


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    out = io.StringIO()
    cli(["init"], stdout=out, stderr=out, env={"MEMORY_HOME": str(h)}, now=NOW, cwd="/x", git=None)
    return h


def db(home: Path) -> sqlite3.Connection:
    return connect(home / "memory.db")


def open_session(home: Path, ext_id: str) -> int:
    with closing(db(home)) as conn:
        s = Sessions(conn, FixedClock(NOW))
        return s.start(ext_id, cwd="/x", transcript_src=None, source=StartSource.STARTUP).id


def close_session(home: Path, ext_id: str) -> None:
    with closing(db(home)) as conn:
        conn.execute(
            "UPDATE sessions SET status = 'pending', ended_at = ?, end_reason = 'clear' "
            "WHERE ext_id = ?",
            (format_instant(NOW), ext_id),
        )


def env(home: Path, session: str | None) -> dict[str, str]:
    e = {"MEMORY_HOME": str(home)}
    if session is not None:
        e["CLAUDE_CODE_SESSION_ID"] = session
    return e


async def call(c: Client, tool: str, **args: Any) -> tuple[bool, str]:
    result = await c.call_tool(tool, args)
    return bool(result.is_error), "".join(getattr(p, "text", "") for p in result.content)


async def run(e: dict[str, str], tool: str, **args: Any) -> tuple[bool, str]:
    async with Client(build_server(e, FixedClock(NOW))) as c:
        return await call(c, tool, **args)


def event_sessions(home: Path) -> list[Any]:
    with closing(db(home)) as conn:
        return [r[0] for r in conn.execute("SELECT session_id FROM record_events ORDER BY id")]


def log(home: Path) -> list[tuple[Any, ...]]:
    with closing(db(home)) as conn:
        return [
            (r[0], r[1], r[2], r[3], json.loads(r[4]), r[5])
            for r in conn.execute(
                "SELECT session_id, source, tokens, chars, refs, truncated FROM injection_log "
                "WHERE source GLOB 'tool:*' ORDER BY id"
            )
        ]


def entry(sid: int, tool: str, text: str, refs: list[str], truncated: int = 0) -> tuple[Any, ...]:
    return (sid, f"tool:{tool}", COUNTER.count(text), len(text), refs, truncated)


def session_rows(home: Path) -> int:
    with closing(db(home)) as conn:
        return int(conn.execute("SELECT count(*) FROM sessions").fetchone()[0])


# --- remember ---


@pytest.mark.anyio
async def test_remember_links_the_open_session_and_logs_its_answer(home: Path) -> None:
    open_session(home, "a")
    sid = open_session(home, "b")
    error, text = await run(env(home, "b"), "remember", text="3rd sem", category="situation")
    assert (error, text) == (False, "saved f1")
    assert event_sessions(home) == [sid]
    assert log(home) == [entry(sid, "remember", text, ["f1"])]


@pytest.mark.anyio
async def test_remember_that_ends_a_fact_logs_both_ids(home: Path) -> None:
    sid = open_session(home, "a")
    e = env(home, "a")
    key = "situation.semester"
    await run(e, "remember", text="2nd sem", category="situation", key=key)
    _, text = await run(e, "remember", text="3rd sem", category="situation", key=key)
    assert log(home)[1] == entry(sid, "remember", text, ["f2", "f1"])


@pytest.mark.anyio
@pytest.mark.parametrize("session", [None, "", "   ", "unknown"])
async def test_without_a_known_session_nothing_is_linked_or_logged(
    home: Path, session: str | None
) -> None:
    error, _ = await run(env(home, session), "remember", text="3rd sem", category="situation")
    assert not error
    assert event_sessions(home) == [None]
    assert log(home) == []
    assert session_rows(home) == 0


@pytest.mark.anyio
async def test_stray_whitespace_around_the_id_still_links(home: Path) -> None:
    sid = open_session(home, "a")
    await run(env(home, " a\n"), "remember", text="3rd sem", category="situation")
    assert event_sessions(home) == [sid]


@pytest.mark.anyio
async def test_a_closed_session_is_not_linked(home: Path) -> None:
    open_session(home, "a")
    close_session(home, "a")  # e.g. stale after /clear
    await run(env(home, "a"), "remember", text="3rd sem", category="situation")
    assert event_sessions(home) == [None]
    assert log(home) == []


@pytest.mark.anyio
async def test_the_session_is_read_per_call(home: Path) -> None:
    sid = open_session(home, "a")
    e = env(home, "unknown")
    async with Client(build_server(e, FixedClock(NOW))) as c:
        await call(c, "remember", text="2nd sem", category="situation")
        e["CLAUDE_CODE_SESSION_ID"] = "a"
        await call(c, "remember", text="Uses R", category="tooling")
    assert event_sessions(home) == [None, sid]
    assert [row[4] for row in log(home)] == [["f2"]]


# --- errors and truncation ---


@pytest.mark.anyio
@pytest.mark.parametrize(
    "args",
    [
        {"text": " ", "category": "situation"},  # empty, refused in the adapter
        {"text": "password: hunter2", "category": "other"},  # refused by core checks
        {"text": "x", "category": "situation", "episode": "e9"},  # no such episode
    ],
)
async def test_an_error_is_logged_and_writes_nothing(home: Path, args: dict[str, Any]) -> None:
    sid = open_session(home, "a")
    error, text = await run(env(home, "a"), "remember", **args)
    assert error
    assert event_sessions(home) == []
    shown = text.removeprefix(ERROR_PREFIX.format("remember"))
    assert shown != text
    assert log(home) == [entry(sid, "remember", shown, [])]


@pytest.mark.anyio
async def test_a_truncated_answer_logs_what_was_returned(home: Path) -> None:
    sid = open_session(home, "a")
    e = env(home, "a")
    long = ("Uses " + "a long tool name " * 40)[:300]
    key = "tooling.editor"
    await run(e, "remember", text=long, category="tooling", key=key)
    _, text = await run(e, "remember", text="Uses Vim", category="tooling", key=key)
    assert COUNTER.count(text) <= OUTPUT_CAP
    assert log(home)[1] == entry(sid, "remember", text, ["f2", "f1"], truncated=1)


# --- fix ---


@pytest.mark.anyio
async def test_fix_actions_link_and_log(home: Path) -> None:
    sid = open_session(home, "a")
    e = env(home, "a")
    await run(e, "remember", text="2nd sem", category="situation")
    await run(e, "remember", text="Uses R", category="tooling")
    await run(e, "remember", text="Uses Vim", category="tooling")
    answers = [
        await run(e, "fix", id="f1", action="correct", text="3rd sem", reason="typo"),
        await run(e, "fix", id="f2", action="confirm"),
        await run(e, "fix", id="f2", action="end", reason="switched"),
        await run(e, "fix", id="f3", action="retract", reason="never"),
    ]
    assert not any(error for error, _ in answers)
    assert set(event_sessions(home)) == {sid}
    refs = [["f1", "f4"], ["f2"], ["f2"], ["f3"]]
    assert log(home)[3:] == [
        entry(sid, "fix", text, r) for (_, text), r in zip(answers, refs, strict=True)
    ]


@pytest.mark.anyio
async def test_a_fix_error_is_logged(home: Path) -> None:
    sid = open_session(home, "a")
    error, text = await run(env(home, "a"), "fix", id="f9", action="retract", reason="never")
    assert error
    shown = text.removeprefix(ERROR_PREFIX.format("fix"))
    assert log(home) == [entry(sid, "fix", shown, [])]


# --- the log never costs the answer ---


@pytest.mark.anyio
async def test_a_failing_log_still_answers_and_warns_on_stderr(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    open_session(home, "a")

    def broken(*_: Any, **__: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(server_module, "record_tool_output", broken)
    error, text = await run(env(home, "a"), "remember", text="3rd sem", category="situation")
    assert (error, text) == (False, "saved f1")
    captured = capsys.readouterr()
    assert "memjoin" in captured.err
    assert "OperationalError" in captured.err
    assert captured.out == ""


@pytest.mark.anyio
async def test_a_failing_session_lookup_works_unlinked(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    open_session(home, "a")

    def broken(*_: Any, **__: Any) -> int | None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Sessions, "open_id", broken)
    error, text = await run(env(home, "a"), "remember", text="3rd sem", category="situation")
    assert (error, text) == (False, "saved f1")
    assert event_sessions(home) == [None]
    assert log(home) == []
    assert "OperationalError" in capsys.readouterr().err
