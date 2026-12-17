"""The user's commands on a PC whose memory is on a server (plan 0015, slice 5b): the same
output and records as on one machine, done once, and nothing is left for later."""

import io
import json
import os
import re
import shutil
import threading
import time
from argparse import Namespace
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from made_up_days import CWD, at, data_home, query, reply, rows, user
from made_up_pc import FACTS, PC, OneMachine, remember
from made_up_server import Server
from memjoin.adapters.cli import client, commanding, main
from memjoin.adapters.cli.commanding import NotForAPC, Place, Rule, UnknownCommand, rule
from memjoin.adapters.cli.sending import Link, Stopped, Unreachable, fetch_copy
from memjoin.core.auto import Proposal, Usage
from memjoin.core.backups import LOCK_NAME, STALE_AFTER_S, backup_lock, rotate
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.memory import EpisodeKind, Memory, Provenance, Source
from memjoin.core.outbox import Outbox, open_outbox

TODO = "0f0e0d0c-0b0a-4090-8080-706050403020"
DAY = 24 * 60


class Moving(FixedClock):
    def __init__(self, now: datetime) -> None:
        super().__init__(now)
        self._at = now

    def now(self) -> datetime:
        return self._at

    def forward(self, by: timedelta) -> None:
        self._at += by


class Fake:
    """Instead of `claude -p`: a summary of each session, and no more."""

    model = "sonnet"

    def __init__(self) -> None:
        self.calls = 0
        self.during: Callable[[], None] = lambda: None

    def propose(self, batch_text: str, session_id: str) -> Proposal:
        self.calls += 1
        self.during()
        run = re.search(r"batch (r\d+)", batch_text)
        assert run is not None
        fact = {
            "op": "add_fact",
            "text": "owns a kayak",
            "category": "other",
            "source": "stated",
            "evidence": "said so",
            "ref": "s1#0",
        }
        changes = [
            {"op": "summary", "session": f"s{n}", "text": "plots, with æøå"}
            for n in re.findall(r"^## s(\d+)", batch_text, re.MULTILINE)
        ]
        content = json.dumps({"run": run[1], "changes": [*changes, fact]})
        return Proposal(content, Usage(10, 20_000, 30, 4_000, 0.25, "claude-sonnet-test"))


def typed(machine: PC, minute: float, *argv: str, cwd: str = CWD) -> tuple[int, str, str]:
    """What the user sees."""
    if not isinstance(machine, OneMachine) and not isinstance(machine.server.clock, Moving):
        machine.server.clock = FixedClock(at(minute))
    out, err = io.StringIO(), io.StringIO()
    code = main.main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(machine.home), "SYSBACKUP_HOME": str(machine.home / "none")},
        now=at(minute),
        cwd=cwd,
        git=None,
        find_command=lambda name: f"/bin/{name}",
        llm=Fake(),
    )
    return code, out.getvalue(), err.getvalue()


def a_project(home: Path) -> None:
    with closing(connect(home / "memory.db")) as conn:
        Memory(conn, FixedClock(at(0)), None).add_episode(
            EpisodeKind.PROJECT, "Plots", path=CWD, provenance=Provenance(Source.STATED)
        )


@pytest.fixture
def server(tmp_path: Path) -> Server:
    home = data_home(tmp_path / "server")
    remember(home, *FACTS)
    a_project(home)
    found = Server(home, clock=FixedClock(at(100)))  # as the made-up PC's sender
    found.llm = Fake()
    return found


@pytest.fixture
def pc(tmp_path: Path, server: Server, monkeypatch: pytest.MonkeyPatch) -> PC:
    monkeypatch.setattr(client, "WAIT_S", 0.0)
    monkeypatch.setattr(commanding, "WAIT_S", 0.3)
    monkeypatch.setattr(client, "connector", lambda *args: server.connect)
    found = PC(tmp_path, server)
    found.hook("SessionStart", 0)
    return found


@pytest.fixture
def one(tmp_path: Path) -> OneMachine:
    found = OneMachine(tmp_path)
    remember(found.home, *FACTS)
    a_project(found.home)
    found.hook("SessionStart", 0)
    return found


def person(text: str, minute: float) -> dict[str, Any]:
    """What makes a session worth consolidating."""
    return {**user(text, at(minute)), "origin": {"kind": "human"}}


def a_task(machine: PC, start: float, kind: str = "feature") -> None:
    asked = "walrus plots, please"
    machine.hook("UserPromptSubmit", start, prompt=asked)
    words = f'memjoin: task+ "Plot" {kind} 20m todo:{TODO}'
    machine.says("s1", person(asked, start), reply(words, at(start + 1), "end_turn"))
    machine.hook("Stop", start + 2, last_assistant_message=words)
    words = "ok\nmemjoin: task done"
    machine.says("s1", person("go on", start + 3), reply(words, at(start + 25), "end_turn"))
    machine.hook("Stop", start + 25, last_assistant_message=words)


COURSE = {
    "v": 1,
    "kind": "exercise",
    "semester": 2,
    "course": "Statistics",
    "lesson": "L03",
    "domain": "statistics",
    "topic": "t-test",
    "date": "2025-09-15",
    "date_from": "file",
    "what": "solved exercises 1 to 3",
    "help": "alone",
    "basis": "work",
    "source": "sem2: statistics/L03/exercise1.R",
    "outcome": "done",
}


def a_day(machine: PC, folder: Path) -> list[tuple[str, tuple[int, str, str]]]:
    """Every command, with what it refuses, between the hooks of two days."""
    heard = []
    course = folder / "s2.jsonl"
    course.write_text(json.dumps(COURSE) + "\n", encoding="utf-8")
    moved = folder / "moved to here"
    moved.mkdir(exist_ok=True)

    def ask(minute: float, *argv: str, cwd: str = CWD) -> None:
        found = typed(machine, minute, *argv, cwd=cwd)
        if argv[0] == "todo-time" and found[1].startswith("{"):
            answer = json.loads(found[1])
            assert answer.pop("devices")
            found = (found[0], json.dumps(answer), found[2])
        heard.append((" ".join(argv), found))

    for number in range(4):
        a_task(machine, 10 + 60 * number)
    ask(250, "todo-time", TODO, "--json")
    ask(250, "todo-time", TODO)
    ask(250, "todo-time", "x")
    ask(250, "timed", "t1", "13:10", "13:35", "--breaks", "5", "--note", "æøå")
    ask(250, "timed", "t1", "25:00", "26:00")
    ask(250, "timed", "t99", "13:00", "14:00")
    ask(251, "time-check")
    ask(251, "recompute")
    ask(251, "stats", "--days", "7")
    ask(251, "markers", "--since", "x")
    ask(252, "review")
    ask(252, "review", "--page", "99")
    ask(252, "estimate", "feature", "45m")
    ask(252, "estimate", "feature", "45m", "--json")
    ask(252, "estimate", "poem", "45m")
    ask(252, "estimate", "--json")
    ask(252, "estimate")
    machine.hook("SessionEnd", 253, reason="exit")
    ask(DAY, "markers", "--since", "2026-12-01")  # on a server lines come before the end
    ask(DAY, "consolidate", "--auto")
    ask(DAY, "consolidate", "--auto")
    ask(DAY + 1, "revert", "r1")
    ask(DAY + 1, "revert", "r1")
    ask(DAY + 1, "revert", "r99")
    ask(DAY + 1, "requeue", "s1")
    ask(DAY + 1, "requeue", "s99")
    ask(DAY + 2, "study-import", str(course))
    ask(DAY + 2, "study-import", str(course), "--write")
    ask(DAY + 2, "study-import", str(course), "--write")
    ask(DAY + 2, "study-import", str(folder / "none.jsonl"))
    ask(DAY + 2, "study-import", str(course), "--calendar", str(course))
    ask(DAY + 3, "add-folder", "e1", "moved to here", cwd=str(folder))
    ask(DAY + 3, "add-folder", "e1", "moved to here", cwd=str(folder))
    ask(DAY + 3, "add-folder", "e1", "none", cwd=str(folder))
    ask(DAY + 3, "remove-folder", "e1", str(folder / "none"))
    ask(DAY + 3, "remove-folder", "e1", "moved to here", cwd=str(folder))
    ask(DAY + 3, "move-project", "e1", "moved to here", cwd=str(folder))
    ask(DAY + 3, "move-project", "e1", str(folder / "none"))
    ask(DAY + 3, "move-project", "e99", str(folder))
    ask(DAY + 4, "profile", "--cwd", str(moved))
    ask(DAY + 4, "profile")
    return heard


MADE_THERE = {
    "consolidate --auto": "the server does this now; if the line breaks, it goes on there\n",
}


def test_every_command_is_as_on_one_machine(
    tmp_path: Path, pc: PC, one: OneMachine, server: Server
) -> None:
    expected = a_day(one, tmp_path)
    for path in tmp_path.glob("s1.jsonl"):
        path.unlink()
    found = a_day(pc, tmp_path)
    for (line, (code, out, err)), (_, wanted) in zip(found, expected, strict=True):
        if line == "profile" or line.startswith("profile "):
            out = re.sub(r"memjoin: .*\n?", "", out).strip()  # what it says of the server
            wanted = (wanted[0], re.sub(r"memjoin: .*\n?", "", wanted[1]).strip(), wanted[2])
        if line == "profile":  # in the old folder, which the PC's project has kept
            assert "project here: Plots (e2)" in out
            continue
        if line == "move-project e1 moved to here":  # it may be another PC's
            out, more = out.split("the old folder still counts", 1)
            assert "remove-folder e2 FOLDER" in more
        assert (code, out, err.replace(MADE_THERE.get(line, "\0"), "")) == wanted, line
    assert {code for _, (code, _, _) in expected} == {0, 1, 2}
    told = "\n".join(out + err for _, (_, out, err) in expected)
    for part in ("run r1", "+1 fact", "undo: memjoin revert r1", "written as r2", "moved e1", "s1"):
        assert part in told, part
    pc.deliver(DAY + 10)
    there, here = rows(server.home), rows(one.home)
    kept = there["project_folders"].pop()
    assert (kept["path"], kept["ended_at"]) == (CWD, None)
    assert there == here
    times_there, times_here = (
        [re.sub("uuid = .*", "", p.read_text("utf-8")) for p in home.rglob("hand-times.toml")]
        for home in (server.home, one.home)
    )
    assert times_there == times_here != []
    assert pc.errors() == []
    assert not (pc.home / "memory.db").exists()


# --- without contact, and once ---


def unreachable() -> Link:
    raise Unreachable("x")


def test_without_contact_nothing_is_done_or_kept(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = rows(server.home)
    monkeypatch.setattr(client, "connector", lambda *args: unreachable)
    for argv in (["revert", "r1"], ["todo-time", TODO, "--json"], ["recompute"]):
        assert typed(pc, 5, *argv) == (1, "", f"{commanding.NO_CONTACT}\n")
    pc.online = False
    pc.hook("UserPromptSubmit", 6, prompt="go")
    assert typed(pc, 7, "stats") == (1, "", f"{commanding.NO_CONTACT}\n")
    assert json.loads(typed(pc, 7, "estimate", "--json")[1])["kinds"]
    assert typed(pc, 7, "profile")[0] == typed(pc, 7, "estimate", "feature", "45m")[0] == 0
    monkeypatch.setattr(client, "connector", lambda *args: server.connect)
    pc.deliver(8)
    assert rows(server.home)["facts"] == before["facts"]
    assert not [said for said in server.said if "run" in said]


@pytest.mark.parametrize("how", ["out", "back"])
@pytest.mark.parametrize(
    ("argv", "text"), [("revert r1", commanding.MAYBE_DONE), ("stats", commanding.NO_ANSWER)]
)
def test_a_lost_answer_is_never_asked_for_again(
    pc: PC, server: Server, how: str, argv: str, text: str
) -> None:
    def before(message: dict[str, Any]) -> None:
        if "run" in message:
            server.breaks[len(server.said) + 1] = how

    server.before = before
    assert typed(pc, 5, *argv.split()) == (1, "", f"{text}\n")
    assert len([said for said in server.said if "run" in said]) == 1


# --- this PC's items ---


def test_what_waits_goes_first(pc: PC, server: Server) -> None:
    pc.online = False
    a_task(pc, 10)
    code, out, err = typed(pc, 40, "todo-time", TODO, "--json")
    assert (code, err) == (0, "")
    answer = json.loads(out)
    assert answer["todos"][0]["tasks"] == 1
    here = {"name": "pc", "heard_at": "2026-12-15T13:40:00Z", "held": 0}
    assert answer["devices"] == [{"name": "laptop", "heard_at": None, "held": None}, here]


def test_while_another_sender_is_at_work(pc: PC, server: Server) -> None:
    """Reading goes on and says what is missing; what computes with this PC's items doesn't."""
    pc.online = False
    a_task(pc, 10)
    with closing(open_outbox(pc.home, FixedClock(at(40)))) as conn:
        held = Outbox(conn, FixedClock(at(40))).held()
    assert held >= 3
    with backup_lock(pc.home / "locks" / "outbox"):
        code, out, err = typed(pc, 40, "todo-time", TODO, "--json")
        assert code == 0
        assert json.loads(out)["todos"][0]["tasks"] == 0
        assert json.loads(out)["devices"][1]["held"] == held
        assert err.startswith(f"note: {held} items of this PC didn't reach the server yet")
        for argv in (["recompute"], ["time-check"], ["timed", "t1", "13:00", "13:10"]):
            code, out, err = typed(pc, 40, *argv)
            assert (code, out) == (1, "")
            assert f"{held} items of this PC didn't reach the server yet, and this computes" in err
    assert typed(pc, 41, "recompute") == (0, "recomputed 1 task\n", "")


def test_a_crashed_senders_lock_holds_nothing_up(pc: PC) -> None:
    pc.online = False
    a_task(pc, 10)
    lock = pc.home / "locks" / "outbox" / LOCK_NAME
    lock.write_text("of a process that is gone", encoding="utf-8")
    long_ago = time.time() - STALE_AFTER_S - 60
    os.utime(lock, (long_ago, long_ago))
    assert typed(pc, 40, "recompute") == (0, "recomputed 1 task\n", "")


def test_another_sender_gets_a_while(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hook has just started it: the command waits for what it brings."""
    monkeypatch.setattr(commanding, "WAIT_S", 30.0)
    pc.online = False
    a_task(pc, 10)
    begun, go_on = threading.Event(), threading.Event()

    def before(message: dict[str, Any]) -> None:
        if "do" in message:
            begun.set()
            go_on.wait(10)

    server.before = before
    sender = threading.Thread(target=pc.deliver)
    sender.start()
    assert begun.wait(10)
    threading.Timer(0.3, go_on.set).start()
    code, out, err = typed(pc, 100, "recompute")
    sender.join()
    assert (code, out, err) == (0, "recomputed 1 task\n", "")


def test_a_hook_during_a_command_is_sent_after_it(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its own sender met the lock that brings the copy."""
    real = fetch_copy

    def slow(*args: Any) -> Any:
        pc.hook("UserPromptSubmit", 5, prompt="go")
        return real(*args)

    monkeypatch.setattr("memjoin.adapters.cli.commanding.fetch_copy", slow)
    typed(pc, 5, "revert", "r9")
    assert [status for status, _ in pc.items("hook")] == ["applied", "applied"]


# --- the copy ---


def test_the_copy_has_what_a_command_changed(pc: PC, server: Server) -> None:
    a_task(pc, 10)
    pc.hook("SessionEnd", 60, reason="exit")
    assert typed(pc, 90, "consolidate", "--auto")[0] == 0
    assert "owns a kayak (" in pc.hook("UserPromptSubmit", 100, "s2", prompt="kayak")
    pc.online = False
    assert typed(pc, 101, "revert", "r1")[0] == 0
    assert "owns a kayak (" not in pc.hook("UserPromptSubmit", 102, "s3", prompt="kayak")


def test_a_failing_copy_takes_no_answer_away(pc: PC, monkeypatch: pytest.MonkeyPatch) -> None:
    for error in (OSError("full"), Unreachable("x"), Stopped({"why": "copy"})):

        def fail(*args: object, error: Exception = error) -> None:
            raise error

        monkeypatch.setattr("memjoin.adapters.cli.commanding.fetch_copy", fail)
        assert typed(pc, 5, "recompute") == (0, "recomputed 0 tasks\n", "")


def test_a_copy_that_cant_be_read(pc: PC) -> None:
    shutil.rmtree(pc.home / "copy")
    code, out, err = typed(pc, 5, "estimate", "feature", "45m", "--json")
    assert (code, out) == (1, "")
    assert "no copy of the memory on this PC yet" in err
    code, out, _ = typed(pc, 5, "profile")
    assert code == 0
    assert "no copy of the memory on this PC yet" in out


# --- files and folders ---


def test_file_names_of_another_system(pc: PC, server: Server, tmp_path: Path) -> None:
    """`Path` writes `C:/x/s2.jsonl` with backslashes on Windows only."""
    course = tmp_path / "s2.jsonl"
    course.write_text(json.dumps(COURSE) + "\n", encoding="utf-8")
    asked: list[dict[str, Any]] = []

    def before(message: dict[str, Any]) -> None:
        if "run" in message:
            asked.append(message["run"])
            message["run"] = {**message["run"], "argv": ["study-import", "elsewhere/s2.jsonl"]}

    server.before = before
    code, out, err = typed(pc, 5, "study-import", course.as_posix())
    assert (code, err) == (0, "")
    assert "Statistics" in out
    assert list(asked[0]["files"]) == ["file"]


def test_a_stray_print_stays_out_of_the_messages(
    pc: PC, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def chatty(*args: object, **options: object) -> int:
        print("a stray line")
        return 0

    monkeypatch.setattr(main, "_recompute", chatty)
    assert typed(pc, 5, "recompute") == (0, "a stray line\n", "")
    assert capsys.readouterr().out == ""


def test_the_server_opens_none_of_the_pcs_files(
    pc: PC, server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    course, calendar = tmp_path / "s2.jsonl", tmp_path / "calendar.json"
    course.write_text(json.dumps(COURSE) + "\n", encoding="utf-8")
    calendar.write_text("{}", encoding="utf-8")

    def gone(message: dict[str, Any]) -> None:
        if "run" in message:  # another file has that name on the server
            course.write_text("not this", encoding="utf-8")
            calendar.unlink()

    server.before = gone
    argv = ["study-import", str(course), "--calendar", str(calendar)]
    code, out, err = typed(pc, 5, *argv)
    assert "didn't come along" not in err
    assert "can't read" not in err
    assert (code == 0 and "Statistics" in out) or str(calendar) in err
    run = main.runner(env={"MEMORY_HOME": str(server.home)}, cwd="/", git=None, clock=server.clock)
    code = run(["study-import", str(course)], {})[2]
    assert code == 1


@pytest.mark.parametrize("data", [b"\xff\xfe", b"x" * 5_000_001, None])
def test_a_file_that_cant_be_read_is_said_here(
    pc: PC, server: Server, tmp_path: Path, data: bytes | None
) -> None:
    path = tmp_path / "course.jsonl"
    if data is not None:
        path.write_bytes(data)
    before = server.contacts
    code, _, err = typed(pc, 5, "study-import", str(path))
    assert code == 1
    assert f"can't read {path}" in err
    assert server.contacts == before


def test_a_folder_is_as_it_is_on_the_pc(
    pc: PC, server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server may run another system, and has no such folder."""
    monkeypatch.setattr(main, "_is_folder", lambda folder, err: True)
    assert typed(pc, 5, "move-project", "e1", r"C:\Code\Plots")[0] == 0
    sql = "SELECT path FROM episodes ORDER BY id DESC LIMIT 1"
    assert query(server.home, sql) == [(r"C:\Code\Plots",)]
    monkeypatch.undo()
    run = main.runner(env={"MEMORY_HOME": str(server.home)}, cwd="/", git=None, clock=server.clock)
    out, err, code = run(["move-project", "e2", "--", r"c:\code\PLOTS"], {})
    assert (out, code) == ("", 1)
    assert "e2 is in that folder already" in err


# --- what a PC may ask ---


@pytest.fixture
def run(server: Server) -> Callable[..., tuple[str, str, int]]:
    made = main.runner(env={"MEMORY_HOME": str(server.home)}, cwd="/", git=None, clock=server.clock)
    return lambda *argv: made(list(argv), {})


def test_the_server_decides_for_itself(
    run: Callable[..., tuple[str, str, int]], capsys: pytest.CaptureFixture[str]
) -> None:
    for argv in (
        ["serve", "--device", "x"],
        ["migrate"],
        ["init"],
        ["import"],
        ["consolidate", "next"],
        ["consolidate", "apply"],
        ["timer", "install"],
        ["timer", "remove"],
        ["outbox"],
        ["profile"],
        ["estimate"],
    ):
        with pytest.raises(NotForAPC):
            run(*argv)
    for argv in (["stats", "--a-new-option"], ["a-new-command"], [], ["stats", "--help"]):
        with pytest.raises(UnknownCommand):
            run(*argv)
    assert capsys.readouterr().out == ""  # there the next message goes


@pytest.mark.parametrize(
    ("request_", "text"),
    [
        ({"argv": ["migrate"], "files": {}, "held": 0}, "refuses: not for a PC"),
        ({"argv": ["new"], "files": {}, "held": 0}, commanding.TOO_OLD),
        ({"argv": "stats", "files": {}, "held": 0}, commanding.TOO_OLD),
        ({"argv": [1], "files": {}, "held": 0}, commanding.TOO_OLD),
        ({"argv": ["stats"], "files": {"x": 1}, "held": 0}, commanding.TOO_OLD),
        ({"argv": ["stats"], "files": {}, "held": "x"}, commanding.TOO_OLD),
        (7, commanding.TOO_OLD),
    ],
)
def test_odd_requests(pc: PC, server: Server, request_: object, text: str) -> None:
    before = rows(server.home)

    def odd(message: dict[str, Any]) -> None:
        if "run" in message:
            message["run"] = request_

    server.before = odd
    code, out, err = typed(pc, 5, "stats")
    assert (code, out) == (1, "")
    assert text in err
    assert rows(server.home) == before


def test_a_server_without_commands(pc: PC, server: Server) -> None:
    """An older memjoin there."""
    server.knows_commands = False
    assert typed(pc, 5, "stats") == (1, "", f"{commanding.TOO_OLD}\n")


def test_a_command_that_crashes_there(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*args: object, **options: object) -> int:
        raise KeyError("private words")

    monkeypatch.setattr(main, "_recompute", crash)
    code, out, err = typed(pc, 5, "recompute")
    assert (code, out) == (1, "")
    assert "the server failed at this (KeyError)" in err
    assert "private" not in err + (server.home / "logs" / "hook-errors.log").read_text()


def test_a_retired_pc_gets_nothing(pc: PC, server: Server) -> None:
    with closing(connect(server.home / "memory.db")) as conn:
        conn.execute("UPDATE devices SET retired_at = '2026-12-15T12:00:00Z' WHERE name = 'pc'")
    code, out, err = typed(pc, 5, "stats")
    assert (code, out) == (1, "")
    assert "the server refuses: this outbox is retired" in err
    assert not [said for said in server.said if "run" in said]


def test_a_server_without_a_time_zone(pc: PC, server: Server) -> None:
    """`13:05` would be read by the server's clock, which is not the user's."""
    (server.home / "config.toml").write_text("", encoding="utf-8")
    code, out, err = typed(pc, 5, "timed", "t1", "13:05", "13:10")
    assert (code, out) == (1, "")
    assert "config.toml has no [time] zone" in err
    code, out, _ = typed(pc, 5, "doctor")
    assert code == 1
    assert "!!  server · time zone: config.toml has no [time] zone" in out


def test_rules_of_the_odd_ones() -> None:
    assert rule(Namespace(command="study-import", write=False)) == Rule(Place.SERVER)
    assert rule(Namespace(command="study-import", write=True)).writes
    assert rule(Namespace(command="timer", action="remove")).place is Place.HERE
    assert rule(Namespace(command="timer", action="install")).place is Place.NOWHERE


# --- an unattended run ---


def test_a_run_goes_on_when_the_line_breaks(pc: PC, server: Server) -> None:
    a_task(pc, 10)
    pc.hook("SessionEnd", 60, reason="exit")

    def before(message: dict[str, Any]) -> None:
        if "run" in message:
            server.breaks[len(server.said) + 1] = "back"

    server.before = before
    code, _, err = typed(pc, 90, "consolidate", "--auto")
    assert code == 1
    assert err.endswith(f"{commanding.MAYBE_DONE}\n")
    assert query(server.home, "SELECT status FROM consolidation_runs") == [("done",)]


def test_a_long_run_has_a_live_clock_and_a_long_wait(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its lease is an hour: dated at the start, another run could take its sessions."""
    waits: list[float] = []

    def connector(home: Path, config: object, answer_s: float) -> Callable[[], Link]:
        waits.append(answer_s)
        return server.connect

    monkeypatch.setattr(client, "connector", connector)
    for at_minute in (10, 100):
        a_task(pc, at_minute)
    pc.hook("SessionEnd", 130, reason="exit")
    clock = server.clock = Moving(at(140))
    llm = server.llm
    assert isinstance(llm, Fake)
    llm.during = lambda: clock.forward(timedelta(minutes=50))
    assert typed(pc, 140, "consolidate", "--auto")[0] == 0
    typed(pc, 141, "stats")
    assert waits == [commanding.LONG_S, commanding.COMMAND_S]
    ((ended,),) = query(server.home, "SELECT finished_at FROM consolidation_runs")
    assert ended == "2026-12-15T15:10:00Z"


def test_a_hook_meanwhile_is_not_held_up(pc: PC, server: Server) -> None:
    a_task(pc, 10)
    pc.hook("SessionEnd", 60, reason="exit")
    llm = server.llm
    assert isinstance(llm, Fake)

    def during() -> None:
        pc.hook("SessionStart", 91, "s2")

    llm.during = during
    assert typed(pc, 90, "consolidate", "--auto")[0] == 0
    assert query(server.home, "SELECT count(*) FROM sessions") == [(2,)]


# --- doctor ---


def backed_up(server: Server) -> None:
    """Its daily job has run."""
    with closing(connect(server.home / "memory.db")) as conn:
        assert rotate(conn, server.home / "backups", clock=server.clock, zone=None).status == "made"


def test_doctor_has_both_sides(pc: PC, server: Server) -> None:
    pc.deliver()
    backed_up(server)
    code, out, err = typed(pc, 5, "doctor")
    assert err == ""
    assert "ok  outbox: nothing waits" in out
    assert "ok  server · time zone: set" in out
    assert "ok  server · programs: found" in out
    assert re.search(r"^ok  server · other PCs: .*pc: last heard", out, re.M)
    assert out.index("ok  outbox") < out.index("server ·")
    (server.home / "logs").mkdir(exist_ok=True)
    log = server.home / "logs" / "hook-errors.log"
    log.write_text("2026-12-15T12:00:00Z Stop x KeyError\n", encoding="utf-8")
    code, out, _ = typed(pc, 5, "doctor")
    assert code == 1
    assert "!!  server · hook errors: 1" in out
    code, out, _ = typed(pc, 5, "doctor", "--clear", "--full")
    assert "server · hook errors: moved to logs/" in out
    assert not log.exists()


def test_doctor_without_contact(pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    pc.deliver()
    backed_up(server)
    before = typed(pc, 5, "doctor")[0]
    monkeypatch.setattr(client, "connector", lambda *args: unreachable)
    code, out, _ = typed(pc, 5, "doctor")
    assert code == before == 0
    assert f"ok  server: {commanding.NO_CONTACT}" in out


def test_programs_missing_for_a_pcs_commands(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The PC's key starts `memjoin serve` without a login shell."""
    server.find_command = lambda name: None if name == "claude" else f"/bin/{name}"
    code, out, _ = typed(pc, 5, "doctor")
    assert code == 1
    assert "!!  server · programs: not on PATH for a PC's commands: claude" in out
