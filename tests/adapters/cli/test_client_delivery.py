"""Look-up mode on a PC whose memory is on a server (decisions, 2026-12-20, item 10): the PC's
own `config.toml` and its own files decide, since the MCP server with the sentence runs
there. Nothing of it is sent to the server."""

from pathlib import Path

import pytest

from made_up_days import CWD, at, data_home, reply, user
from made_up_pc import FACTS, PC, SERVER, remember
from made_up_server import Server
from memjoin.adapters.cli import client
from memjoin.core import delivery
from memjoin.core.clock import FixedClock
from memjoin.core.paths import lookup_file, lookup_next_file

LOOKUP = SERVER + '[memory]\ndelivery = "lookup"\n'
PUSH = SERVER + '[memory]\ndelivery = "push"\n'
LINE = "task end refused"


@pytest.fixture
def server(tmp_path: Path) -> Server:
    home = data_home(tmp_path / "server")
    remember(home, *FACTS)
    return Server(home, clock=FixedClock(at(0)))


@pytest.fixture
def pc(tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> PC:
    """A PC in look-up mode."""
    monkeypatch.setattr(client, "WAIT_S", 0.2)
    made = PC(tmp_path, server)
    setting(made, LOOKUP)
    return made


def setting(pc: PC, text: str) -> None:
    (pc.home / "config.toml").write_text(text, encoding="utf-8")


def delivery_files(pc: PC) -> list[str]:
    logs = pc.home / "logs"
    return sorted(p.name for p in logs.glob("lookup-*")) if logs.is_dir() else []


def ask(pc: PC, minute: float, ext_id: str = "s1") -> str:
    return pc.hook("UserPromptSubmit", minute, ext_id, prompt="walrus")


def test_a_lookup_session_gets_no_records_from_the_copy(pc: PC, server: Server) -> None:
    card = pc.hook("SessionStart", 0, source="startup")
    assert card.startswith("memjoin · about the user")
    assert ask(pc, 1) == ""
    assert delivery_files(pc) == [lookup_file(pc.home, "s1").name]
    assert [status for status, _ in pc.items("hook")] == ["applied", "applied"]  # both stored
    assert not list((server.home / "logs").glob("lookup-*"))  # the server knows nothing of it
    assert pc.errors() == []


def test_the_card_and_the_push_are_as_before_with_the_push_set(pc: PC) -> None:
    looking = pc.hook("SessionStart", 0, source="startup")
    setting(pc, PUSH)
    assert pc.hook("SessionStart", 1, "s2", source="startup") == looking
    assert "walrus" in ask(pc, 2, "s2")
    assert delivery_files(pc) == [lookup_file(pc.home, "s1").name]


def test_a_session_from_before_the_switch_keeps_its_push(pc: PC) -> None:
    setting(pc, PUSH)
    pc.hook("SessionStart", 0, source="startup")
    setting(pc, LOOKUP)
    assert "walrus" in ask(pc, 1)


def test_the_setting_switched_back_and_on_again(pc: PC) -> None:
    pc.hook("SessionStart", 0, source="startup")
    assert ask(pc, 1) == ""
    setting(pc, PUSH)
    assert "walrus" in ask(pc, 2)
    setting(pc, LOOKUP)
    assert pc.hook("UserPromptSubmit", 3, prompt="chess") == ""


def test_a_notice_from_the_server_is_still_told_once(pc: PC) -> None:
    pc.hook("SessionStart", 0, source="startup")
    pc.hook("UserPromptSubmit", 1, prompt="walrus")
    pc.says("s1", user("walrus", at(1)))
    pc.says("s1", reply("x\nmemjoin: task done", at(2), "end_turn"))
    pc.hook("Stop", 3, last_assistant_message="x\nmemjoin: task done")
    shown = ask(pc, 5)
    assert shown.startswith(LINE)
    assert "walrus" not in shown.lower()
    assert ask(pc, 6) == ""


def test_a_clear_keeps_the_window_in_lookup_mode(pc: PC) -> None:
    pc.hook("SessionStart", 0, source="startup")
    pc.hook("SessionEnd", 5, reason="clear")
    assert delivery_files(pc) == [lookup_next_file(pc.home, CWD).name]
    pc.hook("SessionStart", 5.2, "s2", source="clear")
    assert ask(pc, 6, "s2") == ""


def test_a_clear_in_a_window_from_before_the_switch_keeps_the_push(pc: PC) -> None:
    setting(pc, PUSH)
    pc.hook("SessionStart", 0, source="startup")
    setting(pc, LOOKUP)
    pc.hook("SessionEnd", 5, reason="clear")
    pc.hook("SessionStart", 5.2, "s2", source="clear")
    assert "walrus" in ask(pc, 6, "s2")


def test_a_session_the_server_ended_loses_its_marker(pc: PC) -> None:
    pc.hook("SessionStart", 0, source="startup")
    day = 24 * 60
    pc.server.clock = FixedClock(at(2 * day))
    pc.hook("SessionStart", 2 * day, "s2", source="startup")  # sweeps s1
    assert delivery_files(pc) == [lookup_file(pc.home, "s2").name]


def test_a_start_that_cannot_fix_the_mode_still_stores_and_shows(pc: PC) -> None:
    lookup_file(pc.home, "s1").mkdir(parents=True)
    assert pc.hook("SessionStart", 0, source="startup").startswith("memjoin · about the user")
    assert [line.rsplit(" ", 1)[0] for line in pc.errors()] == ["SessionStart delivery"]
    assert "walrus" in ask(pc, 1)
    assert [status for status, _ in pc.items("hook")] == ["applied", "applied"]


def test_a_check_that_fails_gives_the_push(pc: PC, monkeypatch: pytest.MonkeyPatch) -> None:
    pc.hook("SessionStart", 0, source="startup")

    def broken(*args: object, **kwargs: object) -> bool:
        raise RuntimeError("private words")

    monkeypatch.setattr(delivery, "looks_up", broken)
    assert "walrus" in ask(pc, 1)
    assert pc.errors() == ["UserPromptSubmit delivery RuntimeError"]


def test_a_config_that_cannot_be_read_is_the_push(pc: PC) -> None:
    """The outbox says this PC sends; the setting is unknown, so the push."""
    pc.hook("SessionStart", 0, source="startup")
    setting(pc, LOOKUP + "broken\n")
    assert "walrus" in ask(pc, 1)
    pc.hook("SessionStart", 2, "s2", source="startup")
    assert "walrus" in ask(pc, 3, "s2")
    assert lookup_file(pc.home, "s2").name not in delivery_files(pc)
