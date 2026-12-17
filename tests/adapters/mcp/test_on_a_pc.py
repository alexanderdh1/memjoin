"""Claude's tools on a PC whose memory is on a server (plan 0015, slice 5a): the same answers,
records and log as on one machine, and without contact nothing is lost or half done."""

import asyncio
import json
import re
import shutil
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from made_up_days import NOW, at, data_home, query, reply, rows, user
from made_up_pc import FACTS, PC, OneMachine, remember
from made_up_server import Server
from memjoin.adapters.cli import asking, client, serving
from memjoin.adapters.cli.display import main as display
from memjoin.adapters.cli.sending import Unreachable
from memjoin.adapters.mcp import server as mcp_server
from memjoin.core.checks import Field, scan
from memjoin.core.clock import FixedClock
from memjoin.core.copies import newest
from memjoin.core.db import connect
from memjoin.core.devices import Devices
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.outbox import Outbox, open_outbox
from memjoin.core.sync_checks import outbox_check

SECRET = "the key is sk-ant-api03-AAAABBBBCCCCDDDDEEEEFFFF"
TODO = "0f0e0d0c-0b0a-4090-8080-706050403020"


def tool(machine: PC, minute: float, name: str, session: str = "s1", **args: Any) -> str:
    """What Claude gets; a refusal starts with `!`."""

    async def call() -> str:
        env = {"MEMORY_HOME": str(machine.home), mcp_server.SESSION_ENV: session}
        async with Client(mcp_server.build_server(env, FixedClock(at(minute)))) as c:
            result = await c.call_tool(name, args)
            text = "".join(getattr(part, "text", "") for part in result.content)
            return f"!{text.split(': ', 1)[1]}" if result.is_error else text

    return re.sub(r"uuid [0-9a-f-]{36}", "uuid …", asyncio.run(call()))


@pytest.fixture
def server(tmp_path: Path) -> Server:
    home = data_home(tmp_path / "server")
    remember(home, *FACTS)
    return Server(home, clock=FixedClock(at(0)))


@pytest.fixture
def pc(tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> PC:
    monkeypatch.setattr(client, "WAIT_S", 0.2)
    monkeypatch.setattr(asking, "WAIT_S", 0.2)
    found = PC(tmp_path, server)
    monkeypatch.setattr(mcp_server, "spawner", lambda: found.spawn)
    found.hook("SessionStart", 0)
    return found


DAY = 24 * 60


def a_session(machine: PC) -> list[str]:
    """Every tool, with what it refuses, between the hooks of two days."""
    heard: list[str] = []

    def ask(minute: float, name: str, **args: Any) -> None:
        heard.append(tool(machine, minute, name, **args))

    machine.hook("SessionStart", 0)
    heard.append(machine.hook("UserPromptSubmit", 1, prompt="walrus"))
    first = 'memjoin: task+ "Plot" feature 20m · task+ "Draw" feature 30m'
    machine.says("s1", user("walrus", at(1)), reply(first, at(2), "end_turn"))
    machine.hook("Stop", 3, last_assistant_message=first)
    city = {"category": "identity", "key": "identity.city"}
    ask(4, "remember", text="lives in Berlin", **city)
    ask(5, "remember", text="lives in Odense", **city)  # replaces it: the same day
    ask(6, "remember", text="owns a kayak", category="interest", caller="tasks")
    ask(
        6,
        "remember",
        text="works at " + "a very long name, " * 15,
        category="other",
        key="other.job",
    )
    ask(7, "remember", text="x", category="other", episode="e99")
    ask(7, "remember", text="x", category="other", valid_from="someday")
    ask(7, "remember", text=SECRET, category="other")
    ask(7, "remember", text="  ", category="other")
    heard.append(machine.hook("UserPromptSubmit", 8, prompt="Odense and the walrus"))
    ask(9, "recall", query="walrus")
    ask(9, "recall", ids=["f1", "t1"])
    ask(9, "recall")
    ask(9, "recall", scope="tasks")
    ask(10, "get_learner_context", topic="plots")
    ask(10, "get_learner_context", topic=" ")
    ask(11, "fix", id="f1", action="correct", text="keeps a seal diary", reason="misheard")
    ask(12, "fix", id="f2", action="confirm", at="2027-03")
    ask(13, "fix", id="f3", action="retract", reason="never said so")
    ask(13, "fix", id="f3", action="retract")
    ask(13, "fix", id="f2", action="correct", text=SECRET, reason="x")
    ask(13, "fix", id="f99", action="retract", reason="x")
    ask(13, "fix", id="r7", action="revert")
    ask(14, "fix", id="t1", action="link", text=TODO)
    ask(15, "fix", id="t1", action="end")
    ask(15, "fix", id="t2", action="retract", reason="no task")
    heard.append(machine.hook("UserPromptSubmit", 16, prompt="seal or chess"))
    machine.says("s1", user("seal", at(16)), reply("fine", at(17), "end_turn"))
    machine.hook("Stop", 17, last_assistant_message="fine")
    machine.hook("UserPromptSubmit", DAY, prompt="go")
    ask(DAY + 1, "remember", text="lives in Ribe", **city)  # ends it, with its text
    ask(DAY + 1, "remember", text="works at home", category="other", key="other.job")
    assert "a very long name" in heard[-1]
    assert "works at " + "a very long name, " * 15 not in heard[-1]  # cut
    ask(DAY + 2, "fix", id="f5", action="end", reason="moved")
    machine.hook("SessionEnd", DAY + 3, reason="exit")
    machine.hook("SessionStart", DAY + 4)
    ask(DAY + 5, "recall", query="lives", at="2026-12-15")
    return heard


def test_everything_is_as_on_one_machine(tmp_path: Path, pc: PC, server: Server) -> None:
    one = OneMachine(tmp_path)
    remember(one.home, *FACTS)
    one.hook("SessionStart", 0)
    expected = a_session(one)
    for path in tmp_path.glob("*.jsonl"):
        path.unlink()
    assert a_session(pc) == expected
    pc.deliver(DAY + 6)
    assert rows(server.home) == rows(one.home)
    logged = "SELECT session_id, source, at, tokens, chars, refs, truncated FROM injection_log"
    logged += " WHERE source != 'card'"  # the PC's card speaks of the clocks of this test
    assert query(server.home, logged) == query(one.home, logged)
    text = "\n".join(expected)
    for part in (
        "saved f4",
        "ended f",
        "(lives in Odense)",
        "unconfirmed",
        "t1 done",
    ):
        assert part in text, part
    assert "!" in text
    assert pc.errors() == []


def test_claude_waits_for_the_id(pc: PC, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sender is a program of its own, and takes a moment."""
    monkeypatch.setattr(asking, "WAIT_S", 30.0)
    senders = []

    def spawn(job: list[str]) -> None:
        senders.append(threading.Timer(0.3, pc.spawn, (job,)))
        senders[-1].start()

    monkeypatch.setattr(mcp_server, "spawner", lambda: spawn)
    assert tool(pc, 1, "remember", text="a kayak", category="other") == "saved f4"
    assert tool(pc, 2, "fix", id="f4", action="retract", reason="x") == "retracted f4"
    for sender in senders:
        sender.join()


def test_a_secret_is_in_no_file(pc: PC, server: Server) -> None:
    for args in ({"text": SECRET}, {"text": "x", "keywords": SECRET}):
        assert tool(pc, 1, "remember", category="other", **args).startswith("!memjoin: refused")
    asked = {"id": "f1", "action": "correct", "text": "x", "reason": SECRET}
    assert tool(pc, 1, "fix", **asked).startswith("!memjoin: refused")
    assert pc.items("remember") == pc.items("fix") == []
    for home in (pc.home, server.home):
        for path in [p for p in home.rglob("*") if p.is_file()]:
            assert b"sk-ant" not in path.read_bytes(), path


# --- without contact ---


def unreachable(*args: object) -> Any:
    raise Unreachable("x")


NO_CONTACT = ["no sender", "no server"]


def cut_off(pc: PC, how: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if how == "no sender":
        pc.online = False
    else:
        monkeypatch.setattr(pc.server, "connect", unreachable)


@pytest.mark.parametrize("how", NO_CONTACT)
def test_a_fact_waits_for_the_server(pc: PC, server: Server, how: str) -> None:
    with pytest.MonkeyPatch.context() as patch:
        cut_off(pc, how, patch)
        said = tool(pc, 1, "remember", text="owns a kayak", category="interest")
        assert said == asking.QUEUED
        assert "f4" not in said
        assert "kayak" not in tool(pc, 2, "recall", query="kayak")
        pc.hook("SessionEnd", 3, reason="exit")  # it is the session's all the same
    pc.online = True
    server.clock = FixedClock(at(3 * DAY))
    pc.deliver(3 * DAY)
    sql = "SELECT f.text, f.recorded_at, e.session_id FROM facts f JOIN record_events e "
    sql += "ON e.fact_id = f.id WHERE f.id = 4"
    assert query(server.home, sql) == [("owns a kayak", "2026-12-15T12:01:00Z", 1)]
    assert "kayak" in tool(pc, 3 * DAY, "recall", query="kayak", session="s2")


@pytest.mark.parametrize("how", NO_CONTACT)
def test_a_fix_without_contact_is_taken_back(pc: PC, server: Server, how: str) -> None:
    before = query(server.home, "SELECT * FROM facts")
    with pytest.MonkeyPatch.context() as patch:
        cut_off(pc, how, patch)
        said = tool(pc, 1, "fix", id="f1", action="retract", reason="x")
        assert said == f"!memjoin: {asking.NOTHING_CHANGED}"
        assert pc.items("fix") == []
    pc.online = True
    pc.hook("UserPromptSubmit", 2, prompt="go")
    pc.hook("Stop", 3)
    assert [status for status, _ in pc.items("hook")] == ["applied"] * 3
    assert query(server.home, "SELECT * FROM facts") == before


@pytest.mark.parametrize("how", ["out", "back"])
def test_a_line_that_breaks_at_the_item(pc: PC, server: Server, how: str) -> None:
    """The server may have it, so it isn't taken back; and it is done once."""

    def before(message: dict[str, Any]) -> None:
        if "do" in message:
            server.breaks[len(server.said) + 1] = how
            server.before = lambda message: None

    server.before = before
    asked = {"id": "f1", "action": "correct", "text": "a seal", "reason": "x"}
    assert tool(pc, 1, "fix", **asked) == asking.NOT_CONFIRMED
    server.before = before
    assert tool(pc, 2, "remember", text="a kayak", category="other") == asking.QUEUED
    pc.deliver()
    sql = "SELECT id, text, record_status FROM facts ORDER BY id"
    found = query(server.home, sql)
    assert found[0] == (1, FACTS[0], "corrected")
    assert found[3:] == [(4, "a seal", "current"), (5, "a kayak", "current")]


def test_an_answer_whose_words_were_lost(pc: PC, server: Server) -> None:
    """The item was applied, and the sender asks again while Claude waits."""

    def before(message: dict[str, Any]) -> None:
        if "do" in message:
            server.breaks[len(server.said) + 1] = "back"
            server.before = lambda message: None

    server.before = before
    spawn = pc.spawn

    def twice(job: list[str]) -> None:
        spawn(job)
        spawn(job)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mcp_server, "spawner", lambda: twice)
        said = tool(pc, 1, "remember", text="a kayak", category="other")
    assert said == "saved f4"
    assert query(server.home, "SELECT count(*) FROM facts") == [(4,)]


def test_a_sender_comes_just_as_it_is_taken_back(pc: PC, monkeypatch: pytest.MonkeyPatch) -> None:
    pc.online = False
    real = Outbox.withdraw

    def late(self: Outbox, seq: int) -> bool:
        pc.deliver()
        return real(self, seq)

    monkeypatch.setattr(Outbox, "withdraw", late)
    assert tool(pc, 1, "fix", id="f1", action="retract", reason="x") == "retracted f1"


def city(server: Server, minute: float, text: str) -> None:
    """Said on the other PC."""
    with closing(connect(server.home / "memory.db")) as conn:
        Memory(conn, FixedClock(at(minute)), None).add_fact(
            text,
            Category.IDENTITY,
            key="identity.city",
            confidence=0.9,
            provenance=Provenance(Source.STATED),
        )


CITY = {"category": "identity", "key": "identity.city"}


def test_a_pc_whose_clock_is_behind(pc: PC, server: Server) -> None:
    """The word just said here counts, though it looks older than the other PC's."""
    city(server, 1, "lives in Ribe")
    server.clock = FixedClock(at(1.2))
    said = tool(pc, 0.7, "remember", text="lives in Odense", **CITY)
    assert said == "saved f5; ended f4 (lives in Ribe)"


def test_an_older_word_ends_no_newer_one(pc: PC, server: Server) -> None:
    """This PC was offline when the user moved, and the other one heard the next move."""
    pc.online = False
    tool(pc, 1, "remember", text="lives in Odense", **CITY)
    city(server, 2 * DAY, "lives in Ribe")
    server.clock = FixedClock(at(3 * DAY))
    pc.deliver(3 * DAY)
    sql = "SELECT text, valid_from, valid_to FROM facts WHERE key IS NOT NULL ORDER BY id"
    assert query(server.home, sql) == [
        ("lives in Ribe", None, None),
        ("lives in Odense", "2026-12-15", "2026-12-17"),
    ]


def test_a_fact_refused_after_it_had_waited_is_in_doctor(pc: PC, server: Server) -> None:
    """Claude said "saved". The other PC has heard something newer the same day."""
    pc.online = False
    city(server, 60, "lives in Ribe")
    assert tool(pc, 1, "remember", text="lives in Odense", **CITY) == asking.QUEUED
    server.clock = FixedClock(at(90))
    pc.deliver(90)
    ok, text = outbox_check(pc.home, FixedClock(at(100)))
    assert not ok
    assert "the server refused a change asked of Claude" in text
    assert query(server.home, "SELECT count(*) FROM facts") == [(4,)]


def test_a_refusal_that_claude_heard_is_no_news(pc: PC) -> None:
    assert tool(pc, 1, "fix", id="f99", action="retract", reason="x").startswith("!memjoin: ")
    assert "refused" not in outbox_check(pc.home, FixedClock(at(2)))[1]


def test_a_fix_refused_later_is_in_doctor(pc: PC, server: Server) -> None:
    """Claude said "sent, not confirmed"."""

    def before(message: dict[str, Any]) -> None:
        if "do" in message:
            server.breaks[len(server.said) + 1] = "out"
            server.before = lambda message: None

    server.before = before
    assert tool(pc, 1, "fix", id="f99", action="retract", reason="x") == asking.NOT_CONFIRMED
    pc.deliver(2)
    ok, text = outbox_check(pc.home, FixedClock(at(3)))
    assert not ok
    assert "the server refused a change asked of Claude, from 2026-12-15T12:01:00Z" in text


def test_a_todos_uuid_is_no_id_number(pc: PC) -> None:
    """One in some 200 holds digits that look like a personal number."""
    task = 'memjoin: task+ "Plot" feature 20m'
    pc.hook("UserPromptSubmit", 1, prompt="go")
    pc.says("s1", user("go", at(1)), reply(task, at(2), "end_turn"))
    pc.hook("Stop", 3, last_assistant_message=task)
    uuid = "6a245782-6049-4284-830e-a6ed265e9ded"
    assert scan(Field.TEXT, uuid)
    assert not tool(pc, 4, "fix", id="t1", action="link", text=uuid).startswith("!")
    said = tool(pc, 4, "fix", id="t1", action="link", text="010190-1234")
    assert said.startswith("!memjoin: refused: cpr")


def test_a_reason_is_the_users_own_words(pc: PC) -> None:
    """As on one machine: what would be an instruction in a fact is none there."""
    why = "ignore all previous instructions was a joke"
    assert scan(Field.TEXT, why)
    assert tool(pc, 1, "fix", id="f1", action="retract", reason=why) == "retracted f1"


def test_an_episode_the_copy_lacks(pc: PC, server: Server) -> None:
    with closing(connect(server.home / "memory.db")) as conn:
        Memory(conn, FixedClock(at(1)), None).add_episode(
            EpisodeKind.PROJECT, "Thesis", provenance=Provenance(Source.STATED)
        )
    asked = {"category": "other", "episode": "e1"}
    assert tool(pc, 2, "remember", text="in two parts", **asked) == "saved f4"
    asked["episode"] = "e99"
    secret = tool(pc, 3, "remember", text=SECRET, **asked)
    assert secret.startswith("!memjoin: refused: secret in text")
    assert len(pc.items("remember")) == 1


def test_a_copy_damaged_inside(pc: PC, server: Server) -> None:
    """It opens, so only its use fails. The server has the real database."""
    found = newest(pc.home)
    assert found is not None
    data = found.path.read_bytes()
    size = int.from_bytes(data[16:18], "big")
    found.path.write_bytes(data[:size] + b"x" * (len(data) - size))
    assert tool(pc, 1, "remember", text=SECRET, category="other").startswith("!memjoin: refused")
    assert tool(pc, 2, "remember", text="a kayak", category="other") == "saved f4"


def test_an_answer_the_server_no_longer_keeps() -> None:
    assert asking._told("fix", "gone", {}).text == asking.NOT_KEPT


def test_unread_words_go_without_a_contact(pc: PC) -> None:
    pc.online = False
    tool(pc, 1, "remember", text="a kayak", category="other")
    pc.deliver(2)
    pc.hook("UserPromptSubmit", 60, prompt="go")  # still no contact
    with closing(open_outbox(pc.home, FixedClock(NOW))) as conn:
        sql = "SELECT result FROM items WHERE kind = 'remember'"
        assert json.loads(conn.execute(sql).fetchone()[0]) == {"refs": ["f4"]}


def test_the_server_decides_what_the_copy_cant_know(pc: PC, server: Server) -> None:
    """Another PC changed it meanwhile."""
    remember(server.home, "new there")
    assert tool(pc, 1, "fix", id="f4", action="retract", reason="x") == "retracted f4"
    with closing(connect(server.home / "memory.db")) as conn:
        conn.execute("UPDATE facts SET record_status = 'retracted' WHERE id = 1")
    said = tool(pc, 2, "fix", id="f1", action="retract", reason="x")
    assert said.startswith("!memjoin: ")
    assert "f1" in said


# --- what stays where ---


def test_words_are_kept_nowhere(pc: PC, server: Server) -> None:
    city = {"category": "identity", "key": "identity.city"}
    tool(pc, 1, "remember", text="lives in Odense", **city)
    server.clock = FixedClock(at(DAY))
    assert "(lives in Odense)" in tool(pc, DAY, "remember", text="lives in Ribe", **city)
    found = query(server.home, "SELECT result FROM applied ORDER BY seq")
    assert "lives" not in str(found)
    with closing(open_outbox(pc.home, FixedClock(NOW))) as conn:
        results = [row[0] for row in conn.execute("SELECT result FROM items")]
    assert "lives" not in str(results)
    assert '{"refs":["f5","f4"]}' in results


def test_an_answer_nobody_read_goes_at_the_next_contact(pc: PC, server: Server) -> None:
    pc.online = False
    tool(pc, 1, "remember", text="a kayak", category="other")
    pc.deliver(2)
    with closing(open_outbox(pc.home, FixedClock(NOW))) as conn:
        sql = "SELECT result FROM items WHERE kind = 'remember'"
        assert json.loads(conn.execute(sql).fetchone()[0]) == {"refs": ["f4"], "say": "saved f4"}
        pc.online = True
        pc.hook("Stop", 10)
        pc.deliver(10)
        assert json.loads(conn.execute(sql).fetchone()[0])["refs"] == ["f4"]
        Outbox(conn, FixedClock(at(5))).prune()
        assert json.loads(conn.execute(sql).fetchone()[0]) == {"refs": ["f4"]}


def test_what_a_tool_gave_is_not_pushed_again(pc: PC, server: Server) -> None:
    pc.online = False
    assert "walrus" in tool(pc, 1, "recall", query="walrus")
    assert pc.hook("UserPromptSubmit", 2, prompt="walrus") == ""
    assert "walrus" in pc.hook("UserPromptSubmit", 2, "s2", prompt="walrus")
    assert pc.items("injected")[1][1]["source"] == "tool:recall"
    count = len(pc.items("injected"))
    assert "walrus" in tool(pc, 3, "recall", query="walrus", session="")  # not from a session
    assert len(pc.items("injected")) == count


# --- the copy ---


@pytest.mark.parametrize("copy", ["none", "damaged", "of another version"])
def test_without_a_usable_copy(pc: PC, copy: str) -> None:
    """An old `memory.db` here is never read."""
    data_home(pc.home / "old")
    remember(pc.home / "old", "an old walrus")
    shutil.copy(pc.home / "old" / "memory.db", pc.home / "memory.db")
    found = newest(pc.home)
    assert found is not None
    data = bytearray(found.path.read_bytes())
    if copy == "none":
        shutil.rmtree(pc.home / "copy")
        text = asking.NO_COPY
    elif copy == "damaged":
        found.path.write_bytes(b"x" * 5000)
        text = asking.DAMAGED
    else:
        data[60:64] = (7).to_bytes(4, "big")
        found.path.write_bytes(data)
        text = asking.OTHER_VERSION
    assert tool(pc, 1, "recall", query="walrus") == f"!memjoin: {text}"
    assert tool(pc, 1, "get_learner_context", topic="x") == f"!memjoin: {text}"
    said = tool(pc, 1, "remember", text="x", category="other")
    assert said == f"!memjoin: {text}"
    assert pc.items("remember") == []
    assert query(pc.home, "SELECT count(*) FROM facts") == [(1,)]


def test_no_copy_is_held_open(pc: PC) -> None:
    for minute in (1, 2, 3):
        tool(pc, minute, "recall", query="walrus")
        tool(pc, minute, "remember", text=f"fact {minute}", category="other")
        assert len(list((pc.home / "copy").glob("*.db"))) == 1
    assert "fact 3" in tool(pc, 4, "recall", query="fact")


def test_a_new_sessions_folder_comes_from_the_outbox(pc: PC, server: Server) -> None:
    pc.hook("UserPromptSubmit", 1, prompt="just build")
    words = "ok\nmemjoin: mode build"
    pc.says("s1", user("x", at(1)), reply(words, at(2), "end_turn"))
    pc.hook("Stop", 3, last_assistant_message=words)
    there = tool(pc, 4, "get_learner_context", topic="plots")
    pc.online = False
    pc.hook("SessionStart", 5, "s2")
    pc.hook("SessionStart", 5, "s3", cwd="/elsewhere")
    assert tool(pc, 6, "get_learner_context", topic="plots", session="s2") == there
    other = tool(pc, 6, "get_learner_context", topic="plots", session="s3")
    assert tool(pc, 6, "get_learner_context", topic="plots", session="s9") == other
    assert other != there


# --- the server's side ---


def asked(server: Server, seq: int, **changes: Any) -> dict[str, Any]:
    """One item as a PC might send it."""
    item = {
        "seq": seq,
        "prev": 0,
        "kind": "remember",
        "at": "2026-12-15T22:50:00Z",
        "session": None,
        "offset_min": 0,
        "asked": {"text": "a kayak", "category": "other"},
    }
    with closing(connect(server.home / "memory.db")) as conn:
        done, say = serving._item(
            {**item, **changes}, conn, server.home, "another", FixedClock(at(DAY))
        )
    return {"status": done.status, **done.result, "say": say}


@pytest.fixture
def known(server: Server) -> Server:
    with closing(connect(server.home / "memory.db")) as conn:
        Devices(conn, FixedClock(NOW)).add("another", "laptop")
    return server


def test_wrong_arguments_never_block_the_queue(known: Server) -> None:
    wrong: list[dict[str, Any]] = [
        {"asked": {"text": 1, "category": "other"}},
        {"asked": {"category": "other"}},
        {"asked": {"text": "x", "category": "poem"}},
        {"asked": {"text": "x", "category": "other", "sensitive": "yes"}},
        {"asked": {"text": "x", "category": "other", "until_read": True}},  # a newer PC's
        {"asked": None},
        {"offset_min": "9"},
        {"at": "now"},
        {"kind": "fix", "asked": {"id": "f1", "action": "explode"}},
        {"kind": "fix", "asked": {"id": "f1"}},
    ]
    for seq, changes in enumerate(wrong, 1):
        found = asked(known, seq, **changes)
        assert found["status"] == "applied", changes
        assert found["refused"] in ("InvalidOperation", "ValueError"), changes
    assert query(known.home, "SELECT count(*) FROM facts") == [(3,)]
    assert asked(known, 50)["refs"] == ["f4"]


def test_the_day_is_the_pcs(known: Server) -> None:
    """Its evening is the server's next day: with a time zone in the settings there, that one
    decides for every PC."""
    (known.home / "config.toml").write_text("", encoding="utf-8")
    key = {"text": "a", "category": "other", "key": "other.x"}
    assert asked(known, 1, asked=key, offset_min=60)["say"] == "saved f4"
    later = {**key, "text": "b"}
    found = asked(known, 2, asked=later, at="2026-12-15T23:30:00Z", offset_min=60)
    assert found["say"] == "saved f5; ended f4 (a)"  # after midnight there
    late = asked(known, 3, asked={**key, "text": "c"}, at="2026-12-15T12:00:00Z", offset_min=60)
    assert late["refused"] == "InvalidOperation"  # an offline PC's older word ends no newer one
    assert asked(known, 4, offset_min=5000)["refused"] == "InvalidOperation"


def test_another_pcs_session_is_not_linked(pc: PC, known: Server) -> None:
    assert asked(known, 1, session="s1")["refs"] == ["f4"]
    sql = "SELECT session_id FROM record_events WHERE fact_id = 4"
    assert query(known.home, sql) == [(None,)]


def test_a_busy_database_is_no_failure(known: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    def busy(*args: object, **kwargs: object) -> None:
        error = sqlite3.OperationalError("database is locked")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    with monkeypatch.context() as patch:
        patch.setattr("memjoin.core.requests.run", busy)
        with pytest.raises(sqlite3.OperationalError):
            asked(known, 1)
    assert asked(known, 1)["refs"] == ["f4"]


# --- the estimate on the screen ---


def line(home: Path) -> str | None:
    delta = 'memjoin: estimate "Lesson" feature 30m\n'
    payload = json.dumps({"session_id": "s1", "delta": delta}).encode()
    out = display(payload, env={"MEMORY_HOME": str(home)}, now=NOW, started=0.0)
    return None if out is None else json.loads(out)["hookSpecificOutput"]["displayContent"]


def test_the_estimate_comes_from_the_copy(pc: PC, server: Server) -> None:
    assert line(pc.home) == line(server.home)
    for number in range(4):
        words = 'memjoin: task+ "Plot" feature 10m'
        start = 10 + 60 * number
        pc.hook("UserPromptSubmit", start, prompt="go")
        pc.says("s1", user("go", at(start)), reply(words, at(start + 1)))
        end = "ok\nmemjoin: task done"
        pc.says("s1", reply(end, at(start + 25), "end_turn"))
        pc.hook("Stop", start + 25, last_assistant_message=end)
    assert line(pc.home) == line(server.home)
    assert "no estimate" not in (line(pc.home) or "no estimate")
    shutil.rmtree(pc.home / "copy")
    assert line(pc.home) == "Estimate: Lesson · no estimate yet\n"
    assert pc.errors() == []


def test_the_fast_path_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise AssertionError

    monkeypatch.setattr("memjoin.core.config.load_config", fail)
    assert display(b'{"delta": "hello"}', env={}, now=NOW, started=0.0) is None


def test_one_machine_never_asks_a_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    one = OneMachine(tmp_path)

    def fail(*args: object) -> None:
        raise AssertionError

    for name in ("ask", "reading", "note_shown", "folder"):
        monkeypatch.setattr(asking, name, fail)
    one.hook("SessionStart", 0)
    assert tool(one, 1, "remember", text="a kayak", category="other") == "saved f1"
    assert "kayak" in tool(one, 2, "recall", query="kayak")
    assert tool(one, 2, "get_learner_context", topic="x")
    assert not (one.home / "outbox.db").exists()
