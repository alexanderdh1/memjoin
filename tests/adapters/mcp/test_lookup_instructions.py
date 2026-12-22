"""The MCP server's instructions in look-up mode (decisions, 2026-12-20, items 10 and 11): the
sentence that asks Claude to look records up, read once when the server starts."""

import io
import re
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from mcp import Client

from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp import server
from memjoin.adapters.mcp.server import INSTRUCTIONS, LOOK_UP, build_server
from memjoin.core import delivery
from memjoin.core.clock import FixedClock
from memjoin.core.config import load_config
from memjoin.core.marker import parse_marker
from memjoin.core.sessions import StartSource

NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
LOOKUP = '[memory]\ndelivery = "lookup"\n'
SENTENCE = (
    "Before answering a question or starting on a new topic, call `recall` once with that "
    "topic; use what applies and ignore the rest."
)
SETTINGS = {
    "none": "",
    "push": '[memory]\ndelivery = "push"\n',
    "lookup": LOOKUP,
    "bad": '[memory]\ndelivery = "yes"\n',
    "unreadable": LOOKUP + "broken\n",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A set-up data folder."""
    h = tmp_path / "memory"
    out = io.StringIO()
    cli(["init"], stdout=out, stderr=out, env={"MEMORY_HOME": str(h)}, now=NOW, cwd="/x", git=None)
    return h


def setting(home: Path, text: str) -> None:
    home.mkdir(exist_ok=True)
    (home / "config.toml").write_text(text, encoding="utf-8")


async def told(home: Path) -> str:
    """What a client gets as the server's instructions."""
    async with Client(build_server({"MEMORY_HOME": str(home)}, FixedClock(NOW))) as c:
        return c.instructions or ""


def test_the_sentence_is_the_approved_one_at_the_place_the_bench_had_it() -> None:
    assert f"- {SENTENCE}\n" == LOOK_UP
    assert INSTRUCTIONS.endswith(".\n")
    assert not INSTRUCTIONS.endswith("\n\n")
    assert INSTRUCTIONS.rstrip("\n") + "\n" + f"- {SENTENCE}" + "\n" == INSTRUCTIONS + LOOK_UP
    assert len(INSTRUCTIONS + LOOK_UP) == 3855  # as measured for the bench's text


@pytest.mark.anyio
async def test_with_the_push_the_instructions_have_no_sentence(home: Path) -> None:
    assert await told(home) == INSTRUCTIONS + LOOK_UP  # as `init` left it
    setting(home, SETTINGS["push"])
    assert await told(home) == INSTRUCTIONS


@pytest.mark.anyio
async def test_in_lookup_mode_the_sentence_is_the_last_bullet(home: Path) -> None:
    """Where the bench had it: after the untouched instructions."""
    setting(home, LOOKUP)
    text = await told(home)
    assert text == INSTRUCTIONS + LOOK_UP
    assert text.count(SENTENCE) == 1
    assert text[text.rindex("\n- ") + 1 :] == LOOK_UP
    assert SENTENCE not in INSTRUCTIONS


def test_the_lookup_text_fits_claude_codes_limit() -> None:
    """Cut at 4,096 characters; our own margin for this text is 3,900 (the push text: 3,800)."""
    text = INSTRUCTIONS + LOOK_UP
    assert "·" in text  # so its bytes are more than its characters
    assert len(text) <= 3900
    assert len(text.encode("utf-8")) <= 4096
    named = set(re.findall(r"`([a-z_]+)`", LOOK_UP))
    assert named == {"recall"}
    for example in re.findall(r"`(memjoin: [^`]+)`", text):
        assert parse_marker(f"ok\n{example}", today=date(2026, 12, 20)) is not None


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "added"), [("none", LOOK_UP), ("bad", LOOK_UP), ("unreadable", "")]
)
async def test_no_setting_and_a_bad_one_are_the_default(home: Path, name: str, added: str) -> None:
    """A file that can't be read may have said "push": no sentence."""
    setting(home, SETTINGS[name])
    assert await told(home) == INSTRUCTIONS + added


@pytest.mark.anyio
async def test_a_machine_that_is_not_set_up_gets_no_sentence(tmp_path: Path) -> None:
    """Claude would call a tool that only says memjoin isn't set up."""
    empty = tmp_path / "none"
    setting(empty, LOOKUP)
    assert await told(empty) == INSTRUCTIONS
    assert await told(tmp_path / "missing") == INSTRUCTIONS
    (empty / "memory.db").mkdir()  # no database either
    assert await told(empty) == INSTRUCTIONS


@pytest.mark.anyio
async def test_a_pc_whose_memory_is_on_a_server_gets_the_sentence(tmp_path: Path) -> None:
    pc = tmp_path / "pc"
    setting(pc, '[server]\nhost = "srv-memjoin"\n' + LOOKUP)
    assert await told(pc) == INSTRUCTIONS + LOOK_UP
    setting(pc, '[server]\nhost = "srv-memjoin"\n' + SETTINGS["push"])
    assert await told(pc) == INSTRUCTIONS


@pytest.mark.anyio
async def test_the_folder_is_the_one_the_server_was_given(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not the process's own, which the tools don't use either."""
    other = tmp_path / "other"
    out = io.StringIO()
    args = {"stdout": out, "stderr": out, "now": NOW, "cwd": "/x", "git": None}
    cli(["init"], env={"MEMORY_HOME": str(other)}, **args)  # type: ignore[arg-type]
    setting(home, LOOKUP)
    setting(other, SETTINGS["push"])
    monkeypatch.setenv("MEMORY_HOME", str(other))
    assert await told(home) == INSTRUCTIONS + LOOK_UP
    monkeypatch.setenv("MEMORY_HOME", str(home))
    assert await told(other) == INSTRUCTIONS
    async with Client(build_server(None, FixedClock(NOW))) as c:  # the process's own
        assert c.instructions == INSTRUCTIONS + LOOK_UP


@pytest.mark.anyio
async def test_the_setting_is_read_once_when_the_server_starts(home: Path) -> None:
    setting(home, LOOKUP)
    async with Client(build_server({"MEMORY_HOME": str(home)}, FixedClock(NOW))) as c:
        setting(home, SETTINGS["push"])
        await c.list_tools()
        assert c.instructions == INSTRUCTIONS + LOOK_UP
        # and the hooks push again at once, so that window has both
        delivery.start(home, "s1", source=StartSource.STARTUP, cwd="/x", lookup=True, now=NOW)
        now_set = load_config(home / "config.toml")[0].lookup
        assert not delivery.looks_up(home, "s1", lookup=now_set)
    assert await told(home) == INSTRUCTIONS


@pytest.mark.anyio
async def test_a_setting_that_cannot_be_read_never_stops_the_server(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setting(home, LOOKUP)

    def broken(path: Path) -> object:
        raise RuntimeError("private words")

    monkeypatch.setattr(server, "load_config", broken)
    async with Client(build_server({"MEMORY_HOME": str(home)}, FixedClock(NOW))) as c:
        assert c.instructions == INSTRUCTIONS
        assert "recall" in [t.name for t in (await c.list_tools()).tools]


@pytest.mark.anyio
@pytest.mark.parametrize("name", sorted(SETTINGS))
@pytest.mark.parametrize("set_up", [True, False])
async def test_the_hook_and_the_server_read_the_setting_alike(
    home: Path, tmp_path: Path, name: str, set_up: bool
) -> None:
    """A new window: its session looks records up exactly when its server has the sentence.
    The hook fixes no mode before the memory is set up (`test_hook_delivery`)."""
    where = home if set_up else tmp_path / "none"
    setting(where, SETTINGS[name])
    lookup = load_config(where / "config.toml")[0].lookup
    marked = set_up and delivery.start(
        where, "s1", source=StartSource.STARTUP, cwd="/x", lookup=lookup, now=NOW
    )
    assert (SENTENCE in await told(where)) is marked
    assert marked is (name in ("none", "lookup", "bad") and set_up)
