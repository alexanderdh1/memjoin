"""`remember` and `fix` from another caller, through the tool (phase 4 cycle 5)."""

import io
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp.server import build_server
from memjoin.core.card import build_card
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.learning import learning_settings
from memjoin.core.marker import TaskStart
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.review import review
from memjoin.core.sessions import QueueStatus, Sessions, StartSource
from memjoin.core.tasks import Tasks
from memjoin.core.tokens import HeuristicTokenCounter
from pushes import push_for_prompt

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
COUNTER = HeuristicTokenCounter()
NO_QUEUE = QueueStatus(0, 0, None)
KEY = "preference.response_format"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    out = io.StringIO()
    cli(["init"], stdout=out, stderr=out, env={"MEMORY_HOME": str(h)}, now=NOW, cwd="/x", git=None)
    return h


@pytest.fixture
async def client(home: Path) -> AsyncIterator[Client]:
    async with Client(build_server({"MEMORY_HOME": str(home)}, FixedClock(NOW))) as c:
        yield c


async def tool(client: Client, name: str, **args: Any) -> tuple[bool, str]:
    result = await client.call_tool(name, args)
    return bool(result.is_error), "".join(getattr(p, "text", "") for p in result.content)


def row(home: Path, sql: str) -> list[Any]:
    with closing(connect(home / "memory.db")) as conn:
        found = conn.execute(sql).fetchone()
        assert found is not None
        return list(found)


def rows(home: Path, sql: str) -> list[list[Any]]:
    with closing(connect(home / "memory.db")) as conn:
        return [list(r) for r in conn.execute(sql)]


def card_text(home: Path) -> str:
    with closing(connect(home / "memory.db")) as conn:
        return build_card(Memory(conn, FixedClock(NOW)), cwd="/x", queue=NO_QUEUE).text


def pushed(home: Path, prompt: str, session_name: str) -> str:
    with closing(connect(home / "memory.db")) as conn:
        session = Sessions(conn, FixedClock(NOW)).start(
            session_name, cwd="/x", transcript_src=None, source=StartSource.STARTUP
        )
        return push_for_prompt(
            conn,
            FixedClock(NOW),
            None,
            session_id=session.id,
            prompt=prompt,
            cwd=None,
            languages=("en",),
        ).text


@pytest.mark.anyio
async def test_another_callers_fact_is_stored_unconfirmed(client: Client, home: Path) -> None:
    error, text = await tool(
        client, "remember", text="uses R", category="tooling", caller="tasks-app"
    )
    assert not error
    assert row(home, "SELECT confidence FROM facts") == [0.4]
    assert row(home, "SELECT source, caller FROM record_events") == ["observed", "tasks-app"]
    assert text == "saved f1; unconfirmed, hidden until the user confirms"
    assert COUNTER.count(text) <= 100


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("given", "stored"),
    [({}, None), ({"caller": "main"}, "main"), ({"caller": ""}, None), ({"caller": "   "}, None)],
)
async def test_the_users_own_chat_is_unchanged(
    client: Client, home: Path, given: dict[str, str], stored: str | None
) -> None:
    error, text = await tool(client, "remember", text="uses R", category="tooling", **given)
    assert not error
    assert text == "saved f1"
    assert row(home, "SELECT confidence FROM facts") == [1.0]
    assert row(home, "SELECT source, caller FROM record_events") == ["stated", stored]


@pytest.mark.anyio
async def test_a_hidden_fact_stays_out_of_the_card_and_the_push(client: Client, home: Path) -> None:
    await tool(client, "remember", text="xylophone tuning", category="preference", caller="tasks")
    assert "xylophone" not in card_text(home)
    assert "xylophone" not in pushed(home, "xylophone tuning", "s1")
    _, found = await tool(client, "recall", query="xylophone")
    assert "unconfirmed" in found
    await tool(client, "fix", id="f1", action="confirm")  # the same fact, once confirmed, shows
    assert "xylophone" in card_text(home)
    assert "xylophone" in pushed(home, "xylophone tuning", "s2")


@pytest.mark.anyio
async def test_a_hidden_fact_in_an_episode_stays_out_of_the_card(
    client: Client, home: Path
) -> None:
    with closing(connect(home / "memory.db")) as conn:
        Memory(conn, FixedClock(NOW)).add_episode(
            EpisodeKind.PROJECT, "plot-app", provenance=Provenance(Source.STATED), path="/x"
        )
    error, _ = await tool(
        client,
        "remember",
        text="xylophone tuning",
        category="preference",
        episode="e1",
        caller="tasks",
    )
    assert not error
    assert "xylophone" not in card_text(home)
    _, details = await tool(client, "recall", ids=["f1"])
    assert "unconfirmed" in details
    await tool(client, "fix", id="f1", action="confirm")
    assert "xylophone" in card_text(home)


@pytest.mark.anyio
async def test_a_hidden_learning_fact_is_not_used(client: Client, home: Path) -> None:
    await tool(
        client, "remember", text="build", category="learning", key="learning.mode", caller="tasks"
    )
    await tool(
        client,
        "remember",
        text="tables",
        category="learning",
        key="learning.format",
        caller="tasks",
    )
    await tool(
        client, "remember", text="short xylophone notes", category="learning", caller="tasks"
    )
    with closing(connect(home / "memory.db")) as conn:
        settings = learning_settings(Memory(conn, FixedClock(NOW)))
    assert settings.mode.mode == "learn"
    assert settings.mode.fact_id is None
    assert "learning.format" not in {s.key for s in settings.settings}
    assert settings.notes == ()
    for fact in ("f1", "f2", "f3"):  # the same facts, once confirmed, are used
        await tool(client, "fix", id=fact, action="confirm")
    with closing(connect(home / "memory.db")) as conn:
        settings = learning_settings(Memory(conn, FixedClock(NOW)))
    assert settings.mode.mode == "build"
    assert "learning.format" in {s.key for s in settings.settings}
    assert len(settings.notes) == 1


@pytest.mark.anyio
async def test_the_review_lists_it_so_the_user_can_confirm(client: Client, home: Path) -> None:
    # `interest` on purpose: the review lists every category, the card doesn't.
    await tool(client, "remember", text="xylophone tuning", category="interest", caller="tasks")
    with closing(connect(home / "memory.db")) as conn:
        sections = review(conn, FixedClock(NOW), None)
    unsure = next(s for s in sections if s.title == "unsure")
    assert any("xylophone" in line for line in unsure.lines)


@pytest.mark.anyio
async def test_the_user_confirming_brings_it_into_the_card(client: Client, home: Path) -> None:
    await tool(client, "remember", text="xylophone tuning", category="preference", caller="tasks")
    error, _ = await tool(client, "fix", id="f1", action="confirm")
    assert not error
    assert row(home, "SELECT confidence FROM facts") == [1.0]
    assert "xylophone" in card_text(home)


@pytest.mark.anyio
async def test_another_caller_cannot_confirm_through_the_tool(client: Client, home: Path) -> None:
    await tool(client, "remember", text="uses R", category="tooling", caller="tasks")
    error, text = await tool(client, "fix", id="f1", action="confirm", caller="tasks")
    assert error
    assert "confirm" in text
    assert COUNTER.count(text) <= 100
    assert row(home, "SELECT confidence FROM facts") == [0.4]


@pytest.mark.anyio
async def test_a_held_key_refuses_and_says_what_to_do(client: Client, home: Path) -> None:
    await tool(client, "remember", text="tables", category="preference", key=KEY)
    error, text = await tool(
        client, "remember", text="prose", category="preference", key=KEY, caller="tasks"
    )
    assert error
    assert "f1" in text
    assert KEY in text
    assert "leave the key out" in text
    assert COUNTER.count(text) <= 100
    assert row(home, "SELECT count(*), max(valid_to) FROM facts") == [1, None]
    error, text = await tool(
        client, "remember", text="prose", category="preference", caller="tasks"
    )
    assert not error, text


@pytest.mark.anyio
async def test_a_sensitive_write_from_another_caller_is_refused(client: Client, home: Path) -> None:
    error, text = await tool(
        client, "remember", text="go club", category="other", sensitive=True, caller="tasks"
    )
    assert error
    assert "sensitive" in text
    assert row(home, "SELECT count(*) FROM facts") == [0]


@pytest.mark.anyio
async def test_a_bad_caller_stays_refused(client: Client, home: Path) -> None:
    error, text = await tool(client, "remember", text="x", category="other", caller="Tasks App")
    assert error
    assert "caller" in text
    assert row(home, "SELECT count(*) FROM facts") == [0]


@pytest.mark.anyio
async def test_the_tool_descriptions_say_so(client: Client) -> None:
    tools = {
        t.name: " ".join((t.description or "").split()) for t in (await client.list_tools()).tools
    }
    assert "hidden until the user confirms" in tools["remember"]
    assert "can't confirm" in tools["fix"]


# --- a blank caller in `fix` means none, on every path ---


def seed(home: Path) -> dict[str, str]:
    """A fact, a concept and a task for `fix`."""
    clock = FixedClock(NOW)
    with closing(connect(home / "memory.db")) as conn:
        who = Provenance(Source.STATED)
        kn = Knowledge(conn, clock)
        domain = kn.find_or_add_domain("statistics", provenance=who)
        concept = kn.find_or_add_concept("std dev", domain.id, provenance=who).id
        session = Sessions(conn, clock).start(
            "s9", cwd="/x", transcript_src=None, source=StartSource.STARTUP
        )
        task = Tasks(conn, clock, None, home / "transcripts").start(
            TaskStart("CSV export", "feature", 45), session_id=session.id
        )
        fact = Memory(conn, clock).add_fact(
            "uses R", Category.TOOLING, provenance=who, confidence=0.9
        )
        return {"f": f"f{fact.fact.id}", "c": f"c{concept}", "t": f"t{task.task.id}"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("target", "args"),
    [
        ("f", {"action": "confirm"}),
        ("f", {"action": "retract", "reason": "wrong"}),
        ("c", {"action": "correct", "text": "understands", "reason": "said so"}),
        ("t", {"action": "retract", "reason": "not a task"}),
    ],
)
@pytest.mark.parametrize("blank", ["", "   "])
async def test_a_blank_caller_in_fix_means_none(
    client: Client, home: Path, target: str, args: dict[str, str], blank: str
) -> None:
    ids = seed(home)
    before = row(home, "SELECT max(id) FROM record_events")[0]
    error, text = await tool(client, "fix", id=ids[target], caller=blank, **args)
    assert not error, text
    callers = rows(home, f"SELECT caller FROM record_events WHERE id > {before}")
    assert callers
    assert all(c == [None] for c in callers)


@pytest.mark.anyio
@pytest.mark.parametrize("blank", ["", "   "])
async def test_a_blank_caller_in_a_merge_means_none(client: Client, home: Path, blank: str) -> None:
    ids = seed(home)
    with closing(connect(home / "memory.db")) as conn:
        kn = Knowledge(conn, FixedClock(NOW))
        domain = kn.find_or_add_domain("statistics", provenance=Provenance(Source.STATED))
        head = kn.find_or_add_concept("sd", domain.id, provenance=Provenance(Source.STATED)).id
    before = row(home, "SELECT max(id) FROM record_events")[0]
    error, text = await tool(
        client, "fix", id=ids["c"], action="merge", text=f"c{head}", caller=blank
    )
    assert not error, text
    assert rows(home, f"SELECT caller FROM record_events WHERE id > {before}") == [[None]]
