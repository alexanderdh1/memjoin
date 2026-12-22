"""What a PC shows from its copy of the server's database: the same words as one machine, and
never a wait beyond the session's start (plan 0015, slice 4)."""

import os
import random
import time
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from made_up_days import (
    CWD,
    DAYS,
    GAPS,
    LAPTOP,
    NO_GAPS,
    NOW,
    OFFSET,
    Step,
    a_day,
    at,
    data_home,
    query,
    reply,
    user,
)
from made_up_pc import FACTS, PC, SERVER, remember
from made_up_server import Server
from memjoin.adapters.cli import client, hook, sending, serving
from memjoin.adapters.cli.common import Outside
from memjoin.adapters.cli.places import clear
from memjoin.adapters.cli.recording import Seen, record, record_shown
from memjoin.adapters.cli.sending import send
from memjoin.adapters.cli.showing import show_card, show_push
from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.config import load_config
from memjoin.core.copies import newest, newest_number
from memjoin.core.db import connect
from memjoin.core.learning import MODE_KEY
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import packaged_migrations
from memjoin.core.outbox import Outbox, open_outbox
from memjoin.core.pages import PAGE
from memjoin.core.sync_checks import copy_check

ZONE = "Etc/GMT-1"
PROMPTS = ["walrus?", "csv export please", "chess or walrus", "go", "<task-notification>x", ""]


# --- the same words ---


def write(step: Step) -> None:
    with Path(step.seen.transcript_src or "").open("a", encoding="utf-8", newline="") as file:
        file.writelines(step.new)
    when = step.when.timestamp()  # one machine's sweep asks when the file was last written
    os.utime(step.seen.transcript_src or "", (when, when))


def one_machine(home: Path, steps: list[Step], prompts: list[str]) -> list[str | None]:
    """`hook._event` and `_session_start`, step by step."""
    shown_texts: list[str | None] = []
    for step, prompt in zip(steps, prompts, strict=True):
        write(step)
        clock, zone = FixedClock(step.when), local_zone(ZONE)
        config = load_config(home / "config.toml")[0]
        ext_id, event = step.seen.ext_id, step.seen.event
        with closing(connect(home / "memory.db")) as conn:
            for job, *args in record(step.seen, conn, home, clock, zone):
                hook._job(job, args, conn, home, clock)
            if event == "SessionStart":
                shown = show_card(conn, clock, zone, config, cwd=step.seen.cwd, hook_errors=0)
            elif event == "UserPromptSubmit":
                found = show_push(prompt, ext_id, conn, home, clock, zone, config)
                if found is None:
                    shown_texts.append(None)
                    continue
                shown = found
            else:
                continue
            record_shown(shown, ext_id, conn, clock)
            for notice in shown.notices:
                clear(notice)
            shown_texts.append(shown.text)
    return shown_texts


def on_pcs(tmp_path: Path, server: Path, steps: list[Step], prompts: list[str]) -> list[str | None]:
    shown: list[str | None] = []
    for step, prompt in zip(steps, prompts, strict=True):
        write(step)
        name = "laptop" if step.outbox == LAPTOP else "pc"
        home, clock = tmp_path / name, FixedClock(step.when)
        home.mkdir(exist_ok=True)
        client.store(step.seen, home, step.when)
        send(home, clock, Server(server, name, clock).connect)
        if step.seen.event == "SessionStart":
            shown.append(client.show_start(step.seen, home, clock, Outside(), None))
        elif step.seen.event == "UserPromptSubmit":
            shown.append(client.show_prompt(prompt, step.seen, home, clock))
    return shown


@pytest.mark.parametrize("pcs", ["one PC", "two PCs"])
@pytest.mark.parametrize("seed", DAYS)
def test_a_pc_shows_what_one_machine_shows(tmp_path: Path, seed: int, pcs: str) -> None:
    """Without the gap of 8 days: a notice nobody read for a week goes with its item."""
    laptop = "s2" if pcs == "two PCs" else ""
    steps = (
        a_day(tmp_path, seed, turns=15, gaps=NO_GAPS, laptop=laptop)
        if laptop
        else a_day(tmp_path, seed, turns=15, gaps=GAPS[:-1])
    )
    rnd = random.Random(seed)
    prompts = [rnd.choice(PROMPTS) for _ in steps]
    one, server = data_home(tmp_path / "one"), data_home(tmp_path / "server")
    for home in (one, server):
        remember(home, *FACTS)
    expected = one_machine(one, steps, prompts)
    for path in tmp_path.glob("*.jsonl"):
        path.unlink()
    assert on_pcs(tmp_path, server, steps, prompts) == expected
    texts = "\n".join(text for text in expected if text)
    assert all(word in texts for word in ("walrus", "task started: t", "prefers CSV"))


# --- one PC's hooks, with a server that answers or doesn't ---


@pytest.fixture
def server(tmp_path: Path) -> Server:
    home = data_home(tmp_path / "server")
    remember(home, *FACTS)
    return Server(home, clock=FixedClock(at(0)))


@pytest.fixture
def pc(tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> PC:
    monkeypatch.setattr(client, "WAIT_S", 0.2)
    return PC(tmp_path, server)


def test_a_session_starts_with_a_fresh_card(pc: PC, server: Server) -> None:
    card = pc.hook("SessionStart", 0)
    assert card.startswith("memjoin · about the user · 2026-12-15")
    assert "walrus" not in card  # `other` facts are for prompts
    remember(server.home, "owns a kayak")  # by the other PC
    assert pc.hook("UserPromptSubmit", 1, prompt="my kayak") == ""  # no contact since
    pc.hook("Stop", 2)
    assert "kayak" in pc.hook("UserPromptSubmit", 3, prompt="my kayak")
    assert pc.errors() == []
    assert newest_number(pc.home) > 1
    assert len(list((pc.home / "copy").glob("*.db"))) == 1


def test_what_was_shown_is_not_shown_again_before_the_server_knows(pc: PC, server: Server) -> None:
    pc.hook("SessionStart", 0)
    pc.online = False
    assert "walrus" in pc.hook("UserPromptSubmit", 1, prompt="walrus")
    assert pc.hook("UserPromptSubmit", 2, prompt="walrus") == ""
    assert "walrus" in pc.hook("UserPromptSubmit", 3, "s2", prompt="walrus")  # another context
    pc.hook("SessionStart", 4, source="compact")  # the context is new
    assert "walrus" in pc.hook("UserPromptSubmit", 5, prompt="walrus")
    sources = [body["source"] for _, body in pc.items("injected")]
    assert sources == ["card", "prompt", "prompt", "card", "prompt"]  # nothing shown: no item
    pc.deliver()
    sql = "SELECT s.ext_id, i.source FROM injection_log i JOIN sessions s ON s.id = i.session_id"
    assert query(server.home, f"{sql} ORDER BY i.id") == [
        ("s1", "card"),
        ("s1", "prompt"),
        ("s2", "prompt"),
        ("s1", "card"),
        ("s1", "prompt"),
    ]


def test_the_copy_knows_what_this_outbox_no_longer_does(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    pc.hook("UserPromptSubmit", 1, prompt="walrus")
    pc.hook("Stop", 2)
    with closing(open_outbox(pc.home, FixedClock(NOW))) as conn:
        conn.execute("DELETE FROM items")  # answered a week ago
    assert pc.hook("UserPromptSubmit", 3, prompt="walrus") == ""
    assert "chess" in pc.hook("UserPromptSubmit", 4, prompt="walrus or chess")


def test_a_started_task_is_told_after_the_contact(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    pc.hook("UserPromptSubmit", 1, prompt="go")
    pc.online = False
    pc.says("s1", user("go", at(1)), reply('memjoin: task+ "Plot" feature 20m', at(2), "end_turn"))
    pc.hook("Stop", 3, last_assistant_message='memjoin: task+ "Plot" feature 20m')
    assert pc.hook("UserPromptSubmit", 4, prompt="go") == ""  # no id, and none made up
    pc.online = True
    pc.deliver()
    pc.online = False
    assert pc.hook("UserPromptSubmit", 5, prompt="go").startswith("task started: t1 Plot")
    assert pc.hook("UserPromptSubmit", 6, prompt="go") == ""  # the server doesn't know yet


def refused(pc: PC, minute: float) -> None:
    """A `task done` with no task open: told at the next prompt."""
    pc.hook("UserPromptSubmit", minute, prompt="go")
    pc.says("s1", user("go", at(minute)))
    pc.says("s1", reply("x\nmemjoin: task done", at(minute + 1), "end_turn"))
    pc.hook("Stop", minute + 2, last_assistant_message="x\nmemjoin: task done")


LINE = "task end refused"


def test_a_notice_that_comes_late_is_told_once(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    pc.online = False
    refused(pc, 1)
    assert LINE not in pc.hook("UserPromptSubmit", 5, prompt="go")
    pc.online = True
    pc.deliver()
    assert LINE in pc.hook("UserPromptSubmit", 6, prompt="go")
    assert LINE not in pc.hook("UserPromptSubmit", 7, prompt="go")


def test_a_notice_is_not_lost_when_it_cant_be_shown(
    pc: PC, monkeypatch: pytest.MonkeyPatch
) -> None:
    pc.hook("SessionStart", 0)
    refused(pc, 1)

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("private words")

    with monkeypatch.context() as patch:
        patch.setattr(client, "show_push_there", broken)
        assert pc.hook("UserPromptSubmit", 5, prompt="go") == ""
    assert pc.errors() == ["UserPromptSubmit show RuntimeError"]
    assert LINE in pc.hook("UserPromptSubmit", 6, prompt="go")


def test_a_notice_waits_for_the_copy_that_has_its_session(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    pc.hook("SessionStart", 0, "s2")
    pc.online = False
    refused(pc, 1)
    with monkeypatch.context() as patch:  # answered, but no new copy
        patch.setattr(sending, "install", lambda *args: (_ for _ in ()).throw(OSError()))
        pc.deliver()
    shown = pc.hook("UserPromptSubmit", 5, prompt="walrus")  # something else is shown then
    assert "walrus" in shown
    assert LINE not in shown
    pc.deliver()
    assert LINE in pc.hook("UserPromptSubmit", 6, prompt="go")


def test_a_session_too_new_for_the_copy_has_its_folder(pc: PC, server: Server) -> None:
    """Records of the project the user is in come first."""
    with closing(connect(server.home / "memory.db")) as conn:
        memory = Memory(conn, FixedClock(NOW), None)
        stated = Provenance(Source.STATED)
        for folder, text in (("/other", "parser one"), (CWD, "parser two")):
            project = memory.add_episode(
                EpisodeKind.PROJECT, f"Project {folder[1:]}", provenance=stated, path=folder
            )
            memory.add_fact(
                text,
                category=Category.OTHER,
                confidence=0.9,
                provenance=stated,
                episode_id=project.id,
            )
    pc.hook("SessionStart", 0, "s2", cwd="/third")
    pc.online = False
    here = pc.hook("UserPromptSubmit", 1, "s1", prompt="parser")
    there = pc.hook("UserPromptSubmit", 1, "s3", prompt="parser", cwd="/other")
    assert here.index("parser two") < here.index("parser one")
    assert there.index("parser one") < there.index("parser two")


def test_the_end_of_a_session_drops_its_notices(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    refused(pc, 1)
    pc.hook("SessionEnd", 5, reason="exit")
    pc.hook("SessionStart", 6, source="resume")
    assert LINE not in pc.hook("UserPromptSubmit", 7, prompt="go")


def test_a_session_the_server_ended_drops_its_notices(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    refused(pc, 1)
    day = 24 * 60
    pc.server.clock = FixedClock(at(2 * day))
    pc.hook("SessionStart", 2 * day, "s2")  # sweeps s1
    assert LINE not in pc.hook("UserPromptSubmit", 2 * day + 1, prompt="go")


# --- waiting ---


def test_the_start_waits_for_its_own_contact_only(pc: PC, monkeypatch: pytest.MonkeyPatch) -> None:
    now, slept = [0.0], []
    with closing(open_outbox(pc.home, FixedClock(NOW))) as conn:
        outbox = Outbox(conn, FixedClock(NOW))
        outbox.heard(0)
        before = client.contacts(pc.home)
        seq = client.store(Seen("SessionStart", "s1", CWD), pc.home, NOW)

        def events(seconds: float) -> None:
            now[0] += seconds
            slept.append(seconds)
            if len(slept) == 2:
                outbox.heard(0)  # one that began before the item was stored
            if len(slept) == 4:
                outbox.answered(seq, "applied", {})  # its copy isn't here yet
            if len(slept) == 6:
                outbox.heard(0)

        client.await_contact(pc.home, seq, before, 1.5, lambda: now[0], events)
        assert len(slept) == 6
        slept.clear()
        outbox.stopped({"why": "unreachable"})  # last time, not now
        seq = client.store(Seen("SessionStart", "s1", CWD), pc.home, NOW)

        def nothing(seconds: float) -> None:
            now[0] += seconds
            slept.append(seconds)

        client.await_contact(pc.home, seq, client.contacts(pc.home), 1.5, lambda: now[0], nothing)
        assert 1.4 < sum(slept) < 1.6


def test_no_server_ends_the_wait_at_once(pc: PC, monkeypatch: pytest.MonkeyPatch) -> None:
    pc.hook("SessionStart", 0)
    monkeypatch.setattr(client, "WAIT_S", 60.0)

    def nobody() -> Any:
        from memjoin.adapters.cli.sending import Unreachable

        raise Unreachable("x")

    monkeypatch.setattr(pc.server, "connect", nobody)
    started = time.monotonic()
    card = pc.hook("SessionStart", 200)
    assert time.monotonic() - started < 30
    assert card.startswith("memjoin · about the user")
    assert "memory as of 2026-12-15 14:40, no contact with the server since" in card


def test_a_prompt_never_waits(pc: PC, monkeypatch: pytest.MonkeyPatch) -> None:
    pc.hook("SessionStart", 0)

    def wait(*args: object) -> None:
        raise AssertionError("waited")

    monkeypatch.setattr(client, "await_contact", wait)
    sent_after: list[bool] = []
    real = client.show_prompt

    def show(*args: Any, **kwargs: Any) -> str | None:
        sent_after.append(pc.jobs == 1)
        return real(*args, **kwargs)

    monkeypatch.setattr(client, "show_prompt", show)
    assert "walrus" in pc.hook("UserPromptSubmit", 1, prompt="walrus")
    assert sent_after == [True]  # shown first, then sent
    assert pc.jobs == 2


# --- when the copy can't be used ---


def test_without_a_copy_the_card_says_so(pc: PC) -> None:
    pc.online = False
    card = pc.hook("SessionStart", 0)
    assert card == (
        "memjoin: no copy of the memory on this PC yet: nothing of it is shown (memjoin doctor)"
    )
    assert pc.hook("UserPromptSubmit", 1, prompt="walrus") == ""
    assert pc.errors() == []
    pc.online = True
    assert "about the user" in pc.hook("SessionStart", 2)


@pytest.mark.parametrize("more", [-1, 1])
def test_versions_that_differ(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch, more: int
) -> None:
    """The items arrive all the same. The old copy is shown, and which side to update."""
    pc.hook("SessionStart", 0)
    number = newest_number(pc.home)
    real = packaged_migrations
    with monkeypatch.context() as patch:
        patch.setattr(serving, "migrations", lambda: [*real(), *real()][: len(real()) + more])
        patch.setattr(serving, "migrate", lambda *args, **kwargs: None)
        card = pc.hook("SessionStart", 1)
    side = "this PC" if more == 1 else "the server"
    assert f"memjoin: the memjoin on {side} is the older one: update it" in card
    assert "about the user" in card
    assert newest_number(pc.home) == number
    assert all(status == "applied" for status, _ in pc.items("hook"))
    assert "the older one" not in pc.hook("SessionStart", 2)


def test_a_copy_of_another_version_is_not_read(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    copy = newest(pc.home)
    assert copy is not None
    data = bytearray(copy.path.read_bytes())
    data[60:64] = (19).to_bytes(4, "big")  # `user_version`
    copy.path.write_bytes(data)
    pc.online = False
    card = pc.hook("SessionStart", 1)
    assert "the copy here is for another version of memjoin" in card
    assert "about the user" not in card
    assert pc.hook("UserPromptSubmit", 2, prompt="walrus") == ""
    assert pc.errors() == []
    pc.online = True
    assert "about the user" in pc.hook("SessionStart", 3)  # mended by the next contact


def test_a_damaged_copy_costs_only_what_is_shown(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    copy = newest(pc.home)
    assert copy is not None
    copy.path.write_bytes(b"x" * 5000)
    assert pc.hook("UserPromptSubmit", 1, prompt="walrus") == ""
    assert pc.errors() == ["UserPromptSubmit show DatabaseError"]
    assert pc.items("hook")[-1][0] == "applied"
    assert "walrus" in pc.hook("UserPromptSubmit", 2, prompt="walrus")  # mended


@pytest.mark.parametrize("damage", ["no database", "the pages after the header"])
def test_a_session_start_says_that_the_copy_is_damaged(pc: PC, damage: str) -> None:
    pc.hook("SessionStart", 0)
    copy = newest(pc.home)
    assert copy is not None
    data = copy.path.read_bytes()
    kept = 100 if damage == "the pages after the header" else 0  # the header is fine
    copy.path.write_bytes(data[:kept] + b"x" * (len(data) - kept))
    pc.online = False
    assert pc.hook("SessionStart", 1).splitlines()[0] == (
        "memjoin: the copy of the memory on this PC is damaged: nothing of it is shown "
        "(memjoin doctor)"
    )
    assert pc.errors() == ["SessionStart show DatabaseError"]
    assert [body["source"] for _, body in pc.items("injected")] == ["card", "card"]
    ok, text = copy_check(pc.home, FixedClock(NOW), len(packaged_migrations()))
    assert (ok, text) == (False, "damaged; the next contact brings a new one")
    pc.online = True
    assert "about the user" in pc.hook("SessionStart", 2)


@pytest.mark.parametrize("broken", ["contacts", "await_contact"])
def test_an_error_at_the_start_keeps_the_item_and_sends_it(
    pc: PC, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    def fail(*args: object) -> None:
        raise OSError("private words")

    monkeypatch.setattr(client, broken, fail)
    assert pc.hook("SessionStart", 0) == ""
    assert pc.errors() == ["SessionStart show OSError"]
    assert pc.jobs == 1
    assert [status for status, _ in pc.items("hook")] == ["applied"]


def test_doctor_finds_a_page_that_is_wrong_inside(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    copy = newest(pc.home)
    assert copy is not None
    data = copy.path.read_bytes()
    with closing(connect(pc.server.home / "memory.db")) as conn:
        sql = "SELECT rootpage FROM sqlite_schema WHERE name = 'facts'"
        page = int(conn.execute(sql).fetchone()[0])
    start = (page - 1) * PAGE
    copy.path.write_bytes(data[:start] + bytes(PAGE) + data[start + PAGE :])
    ok, text = copy_check(pc.home, FixedClock(NOW), len(packaged_migrations()))
    assert (ok, text) == (False, "damaged; the next contact brings a new one")


def test_an_unknown_setting_here_is_logged_at_the_start_only(pc: PC) -> None:
    (pc.home / "config.toml").write_text(f"{SERVER}colour = 1\n", encoding="utf-8")
    pc.hook("SessionStart", 0)
    pc.hook("UserPromptSubmit", 1, prompt="go")
    assert pc.errors() == ["SessionStart config ConfigProblem"]


def test_a_sender_that_cant_start_is_not_waited_for(
    pc: PC, monkeypatch: pytest.MonkeyPatch
) -> None:
    pc.hook("SessionStart", 0)

    def fail(*args: object) -> None:
        raise OSError("private words")

    monkeypatch.setattr(pc, "spawn", fail)
    monkeypatch.setattr(client, "await_contact", fail)
    assert "about the user" in pc.hook("SessionStart", 1)
    assert pc.errors() == ["SessionStart spawn OSError"]


def test_a_copy_that_couldnt_be_made_is_not_called_silence(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    pc.online = False
    with closing(open_outbox(pc.home, FixedClock(NOW))) as conn:
        Outbox(conn, FixedClock(NOW)).stopped({"why": "copy", "error": "OSError"})
    card = pc.hook("SessionStart", 200)
    assert "no new copy since (memjoin doctor)" in card
    assert "no contact" not in card


def test_the_servers_settings_and_troubles_come_along(
    pc: PC, server: Server, tmp_path: Path
) -> None:
    (server.home / "logs").mkdir(exist_ok=True)
    (server.home / "logs" / "hook-errors.log").write_text("a\nb\n", encoding="utf-8")
    (server.home / "config.toml").write_text(
        '[time]\nzone = "Etc/GMT-14"\n[consolidate]\nexclude = ["/home/example/secret"]\n'
        'secret = "x"\n',
        encoding="utf-8",
    )
    card = pc.hook("SessionStart", 0)
    assert "about the user · 2026-12-16" in card  # the server's zone decides the day
    assert "on the server: hook errors: 2 (memjoin doctor there)" in card
    assert "consolidation paused" in card  # an unknown setting there
    sent = b"".join(path.read_bytes() for path in (pc.home / "copy").glob("*.json"))
    assert b"secret" not in sent


def test_the_prompts_words_are_stored_nowhere(pc: PC) -> None:
    pc.hook("SessionStart", 0)
    pc.hook("UserPromptSubmit", 1, prompt="walrus zanzibar")
    for path in [p for p in (*pc.home.rglob("*"), *pc.server.home.rglob("*")) if p.is_file()]:
        assert b"zanzibar" not in path.read_bytes(), path


def test_a_build_mode_switch_and_the_next_card(pc: PC, server: Server) -> None:
    pc.hook("SessionStart", 0)
    pc.hook("UserPromptSubmit", 1, prompt="just build it")
    pc.says("s1", user("x", at(1)), reply("ok\nmemjoin: mode build", at(2), "end_turn"))
    pc.hook("Stop", 3, last_assistant_message="ok\nmemjoin: mode build")
    assert "mode: build" in pc.hook("SessionStart", 4, source="compact")
    assert query(server.home, f"SELECT count(*) FROM facts WHERE key = '{MODE_KEY}'") == [(1,)]


def test_a_clock_never_reaches_the_days_test() -> None:
    """The two sides of it use one zone, whatever this machine's is."""
    assert local_zone(ZONE).utcoffset(NOW) == timedelta(minutes=OFFSET)
