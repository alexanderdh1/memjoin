"""No text Claude receives carries a measured time, a factor or a prediction (phase 4 cycle
12b; docs/decisions.md, "Time predictions: combine, don't pick"). Each source is reached the
way Claude reaches it where that is possible. A later cycle that shows a time must keep this
green, or put the text only where Claude can't read it. The one such place is the
`MessageDisplay` hook (`memjoin-display`, cycle 13): display-only, checked in a real session;
its output goes nowhere else (tests/adapters/cli/test_display.py).

The check knows the numbers of this world and every shape of a duration. User-written titles
may hold digits, so the known titles are removed first, and so are uuids, which are random."""

import io
import re
import shutil
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp.server import INSTRUCTIONS, LOOK_UP, build_server
from memjoin.core.calibration import samples
from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.memory import EpisodeKind, Memory, Provenance, Source
from memjoin.core.predictors import predict
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks, refused_end_notice, started_notices
from pushes import push_for_prompt

NOW = datetime(2026, 11, 10, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
STATED = Provenance(Source.STATED)
HERE = "/home/example/plot-app"
ROOT = Path(__file__).resolve().parents[2]
RAW, ACTIVE_S, OPEN_RAW = 37, 7777, 52
TITLES = ("Ledger import", "Ledger export", "Fix 45 min bug")
OPEN_TITLE = "Open thing"
DURATION = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:h|hrs?|hours?|m|mins?|minutes?|s|secs?|seconds?)\b", re.IGNORECASE
)
UUID = re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b")


def values() -> set[str]:
    """Every number of this world that Claude must not see, as it could be printed."""
    return {str(ACTIVE_S), "129", "130", "37", "3.5", "3.50", "x3", "x3.5", "2.2"}


def assert_clean(text: str, *, forbidden: set[str], allowed: tuple[str, ...] = ()) -> None:
    for known in (*TITLES, *allowed):
        text = text.replace(known, " ")
    text = UUID.sub(" ", text)
    assert DURATION.search(text) is None, text
    for value in forbidden:
        assert re.search(rf"(?<![\w.]){re.escape(value)}(?![\w.]|\.\d)", text) is None, (
            value,
            text,
        )


@pytest.mark.parametrize(
    "leak",
    ["took 2h 10m", "130 min", "2.2 hours", "x3.5", "3.5", "7777", "7777 s", "(129)", "~37"],
)
def test_the_check_catches_a_leak(leak: str) -> None:
    with pytest.raises(AssertionError):
        assert_clean(f"t1 feature {leak} end", forbidden=values())


def test_the_check_lets_a_title_and_a_date_through() -> None:
    assert_clean("past tasks: t2 feature Fix 45 min bug · 2026-11-10", forbidden=values())


def test_a_random_uuid_is_no_leak_but_a_number_beside_it_is() -> None:
    """A task's details show its uuid, and one in 4,096 holds the group `7777`."""
    uuid = "01a29b34-6969-7777-b222-853bc49ed4b3"
    assert_clean(f"t3 feature done (uuid {uuid})", forbidden=values())
    for leak in (f"{uuid} 7777", f"{uuid} 7777 s", "6969-7777-b222"):
        with pytest.raises(AssertionError):
            assert_clean(f"t3 feature {leak}", forbidden=values())


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.home = tmp_path / "memory"
        out = io.StringIO()
        cli(["init"], stdout=out, stderr=out, env=self.env(), now=NOW, cwd="/x", git=None)
        with closing(connect(self.home / "memory.db")) as conn:
            memory = Memory(conn, CLOCK)
            plot = memory.add_episode(
                EpisodeKind.PROJECT, "plot-app", provenance=STATED, path=HERE
            ).id
            sessions = Sessions(conn, CLOCK)
            session = sessions.start(
                "a", cwd=HERE, transcript_src=None, source=StartSource.STARTUP, model=None
            )
            sessions.prompt("a", cwd=HERE, transcript_src=None)
            self.session_id = session.id
            tasks = Tasks(conn, CLOCK, None, self.home / "transcripts")
            for title in TITLES:  # the real path, so they are indexed as real tasks are
                item = TaskStart(title, "feature", RAW)
                task = tasks.start(item, session_id=session.id, forecast=True).task
                assert task.episode_id == plot
                tasks.apply(TaskChange(task.id, "done"), session_id=session.id)
                conn.execute("UPDATE tasks SET active_s = ? WHERE id = ?", (ACTIVE_S, task.id))
            self.open_id = tasks.start(
                TaskStart(OPEN_TITLE, "feature", OPEN_RAW), session_id=session.id
            ).task.id
            conn.execute("UPDATE tasks SET active_s = ? WHERE id = ?", (ACTIVE_S, self.open_id))
            kn = Knowledge(conn, CLOCK)
            domain = kn.find_or_add_domain("statistics", provenance=STATED).id
            concept = kn.find_or_add_concept("t-test", domain, provenance=STATED).id
            kn.add_evidence(
                concept, "shown", "can_apply", note="used it", writer="main", provenance=STATED
            )
            prediction = predict(samples(conn)[0], "feature", OPEN_RAW, pace="claude")
        computed = [prediction.kind, prediction.scaled, prediction.combined]
        self.forbidden = values() | {str(round(v)) for v in computed if v is not None}
        assert all(v is not None for v in computed)
        ids = {str(n) for n in (1, 2, 3, self.open_id, self.session_id)}
        assert not ids & self.forbidden

    def env(self) -> dict[str, str]:
        return {"MEMORY_HOME": str(self.home), "CLAUDE_CODE_SESSION_ID": "a"}

    def run(self, *argv: str) -> str:
        out, err = io.StringIO(), io.StringIO()
        code = cli(
            list(argv),
            stdout=out,
            stderr=err,
            env=self.env(),
            now=NOW,
            cwd=HERE,
            git=shutil.which("git"),
        )
        assert code == 0, err.getvalue()
        return out.getvalue()

    def clean(self, text: str, allowed: tuple[str, ...] = ()) -> None:
        assert_clean(text, forbidden=self.forbidden, allowed=allowed)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


OPEN_ESTIMATE = (f"~{OPEN_RAW} min",)


def test_the_card(world: World) -> None:
    text = world.run("profile", "--cwd", HERE)
    assert "Ledger import" in text
    assert "past tasks:" in text
    world.clean(text, OPEN_ESTIMATE)


@pytest.mark.parametrize("records", [True, False])  # False: look-up mode, the default
def test_the_push(world: World, records: bool) -> None:
    with closing(connect(world.home / "memory.db")) as conn:
        push = push_for_prompt(
            conn,
            CLOCK,
            local_zone("Europe/Berlin"),
            session_id=world.session_id,
            prompt="how long did the ledger import take, and the t-test?",
            cwd=HERE,
            languages=("en",),
            records=records,
        )
    assert "t-test" in push.text  # not vacuous: the push did find something
    world.clean(push.text, OPEN_ESTIMATE)


def test_the_notices(world: World) -> None:
    with closing(connect(world.home / "memory.db")) as conn:
        memory = Memory(conn, CLOCK)
        started, _ = started_notices(conn, world.session_id, memory)
        refused, _ = refused_end_notice(conn, world.session_id)
    assert f"task started: t{world.open_id}" in started
    world.clean(started, OPEN_ESTIMATE)
    world.clean(refused)


async def tool(world: World, name: str, **args: Any) -> tuple[bool, str]:
    async with Client(build_server(world.env(), CLOCK)) as client:
        result = await client.call_tool(name, args)
    return bool(result.is_error), "".join(getattr(p, "text", "") for p in result.content)


@pytest.mark.anyio
async def test_the_recall_index(world: World) -> None:
    error, text = await tool(world, "recall", query="ledger", scope="tasks")
    assert not error
    assert re.search(r"\bt[123]\b", text)
    world.clean(text)


@pytest.mark.anyio
@pytest.mark.parametrize("task", ["t1", "t2", "t3"])
async def test_the_recall_details_of_a_measured_task(world: World, task: str) -> None:
    error, text = await tool(world, "recall", ids=[task])
    assert not error
    assert any(title in text for title in TITLES)
    world.clean(text)


@pytest.mark.anyio
async def test_the_learner_context(world: World) -> None:
    error, text = await tool(world, "get_learner_context", topic="t-test")
    assert not error
    assert "t-test" in text
    world.clean(text)


@pytest.mark.anyio
async def test_fix_on_a_measured_task(world: World) -> None:
    done = await tool(world, "fix", id=f"t{world.open_id}", action="end")
    assert done == (False, f"t{world.open_id} done")
    error, text = await tool(world, "fix", id=f"t{world.open_id}", action="end")
    assert error
    world.clean(text)


GENERIC_EXAMPLES = ("10 min", "30m", "45m")


@pytest.mark.anyio
async def test_the_instructions_and_tool_descriptions(world: World) -> None:
    async with Client(build_server(world.env(), CLOCK)) as client:
        tools = (await client.list_tools()).tools
    assert tools
    world.clean(INSTRUCTIONS + LOOK_UP, GENERIC_EXAMPLES)
    for found in tools:
        world.clean(found.description or "", GENERIC_EXAMPLES)


def test_the_export_commands_output(world: World) -> None:
    """The memory-review skill runs it; the files hold times, what Claude sees here doesn't."""
    world.clean(world.run("export"), OPEN_ESTIMATE)


def test_a_stored_size_reaches_nothing_claude_reads(world: World) -> None:
    with closing(connect(world.home / "memory.db")) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO task_sizes (task_id, files, lines, tool_calls, turns) "
            "VALUES (1, 8641, 8642, 8643, 8644)"
        )
    texts = [world.run("profile", "--cwd", HERE), world.run("review"), world.run("export")]
    for text in texts:
        assert re.search(r"864[1-4]", text) is None, text


def test_the_review_list(world: World) -> None:
    """The memory-review skill runs it through Bash and shows its stats line."""
    text = world.run("review")
    assert "30 days:" in text
    assert re.search(r"estimate|x\d|%", text) is None, text
    world.clean(text, OPEN_ESTIMATE)


def test_the_review_skill_still_forbids_reading_the_export() -> None:
    """The export's files hold times; only this rule keeps the skill that runs it out of them."""
    skill = (ROOT / "plugin" / "skills" / "memory-review" / "SKILL.md").read_text(encoding="utf-8")
    assert "any other export file" in skill


def plugin_texts() -> list[Path]:
    return [p for p in (ROOT / "plugin").rglob("*") if p.suffix in (".md", ".json") and p.is_file()]


def test_the_plugin_never_tells_claude_to_read_the_numbers() -> None:
    assert plugin_texts()
    for path in plugin_texts():
        text = path.read_text(encoding="utf-8")
        for command in ("memjoin estimate", "memjoin stats"):
            assert command not in text, path


def test_with_the_correction_off_claude_still_reads_no_time(world: World) -> None:
    """D-048: the switch changes only the user's screen and the owner's commands."""
    (world.home / "config.toml").write_text("[estimates]\ncorrect = false\n", encoding="utf-8")
    text = world.run("profile", "--cwd", HERE)
    assert "Ledger import" in text
    world.clean(text, OPEN_ESTIMATE)
    assert "uncorrected" not in text
    assert "correction off" not in text
