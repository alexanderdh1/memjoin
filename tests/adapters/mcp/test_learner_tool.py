"""The `get_learner_context` MCP tool (slice 4 cycle 13): text, logging, errors, mode by the
session's folder."""

import io
import json
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp.server import build_server
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.learner import HEADER
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
STATED = Provenance(Source.STATED)
HERE = "/home/example/plot-app"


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
        kn = Knowledge(conn, FixedClock(NOW))
        d = kn.find_or_add_domain("statistics", provenance=STATED).id
        c = kn.find_or_add_concept("t-test", d, provenance=STATED).id
        kn.add_evidence(
            c, "shown", "can_apply", note="used it", writer="consolidator", provenance=STATED
        )
        mem = Memory(conn, FixedClock(NOW))
        plot = mem.add_episode(EpisodeKind.PROJECT, "plot-app", provenance=STATED, path=HERE)
        mem.add_fact(
            "build",
            Category.LEARNING,
            provenance=STATED,
            confidence=0.9,
            key="learning.mode",
            episode_id=plot.id,
        )
    return h


def env(home: Path, session: str | None = None) -> dict[str, str]:
    e = {"MEMORY_HOME": str(home)}
    if session is not None:
        e["CLAUDE_CODE_SESSION_ID"] = session
    return e


def open_session(home: Path, ext_id: str, cwd: str) -> None:
    with closing(connect(home / "memory.db")) as conn:
        Sessions(conn, FixedClock(NOW)).start(
            ext_id, cwd=cwd, transcript_src=None, source=StartSource.STARTUP
        )


async def call(e: dict[str, str], **args: Any) -> tuple[bool, str]:
    async with Client(build_server(e, FixedClock(NOW))) as c:
        result = await c.call_tool("get_learner_context", args)
        return bool(result.is_error), "".join(getattr(p, "text", "") for p in result.content)


@pytest.mark.anyio
async def test_the_tool_is_read_only(home: Path) -> None:
    async with Client(build_server(env(home), FixedClock(NOW))) as c:
        tool = next(t for t in (await c.list_tools()).tools if t.name == "get_learner_context")
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert set(tool.input_schema["properties"]) == {"topic", "max_tokens"}


@pytest.mark.anyio
async def test_answers_and_logs(home: Path) -> None:
    open_session(home, "a", "/elsewhere")
    error, text = await call(env(home, "a"), topic="t-test")
    assert not error
    assert text.startswith(HEADER)
    assert "statistics: t-test can_apply (concept c1, shown, last 2026-11)" in text
    assert "mode:" not in text  # the session's folder is outside the build project
    with closing(connect(home / "memory.db")) as conn:
        rows = conn.execute(
            "SELECT source, refs FROM injection_log WHERE source LIKE 'tool:%'"
        ).fetchall()
    assert [(r[0], json.loads(r[1])) for r in rows] == [("tool:get_learner_context", ["c1", "v1"])]


@pytest.mark.anyio
async def test_the_session_folder_sets_the_mode(home: Path) -> None:
    open_session(home, "b", HERE + "/src")
    _, text = await call(env(home, "b"), topic="t-test")
    assert "mode: build in this project (no teaching unless asked)" in text
    _, unknown = await call(env(home, "nobody"), topic="t-test")
    assert "mode:" not in unknown  # unknown session: no folder, so the global mode (learn)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"topic": "   "}, "topic"),
        ({"topic": ""}, "topic"),
        ({"topic": "t-test", "max_tokens": 49}, "max_tokens"),
        ({"topic": "t-test", "max_tokens": 1001}, "max_tokens"),
    ],
)
async def test_bad_arguments(home: Path, args: dict[str, Any], message: str) -> None:
    error, text = await call(env(home), **args)
    assert error
    assert message in text
