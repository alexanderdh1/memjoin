"""The commands of the move, with the real hooks (plan 0015, slice 7b): one PC's memory goes to
a server, a second PC joins, and the memory comes home again."""

import io
import os
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from made_up_days import CWD, at, query, reply, user
from made_up_pc import PC, OneMachine, remember
from made_up_server import Server
from memjoin.adapters.cli import client, commanding, main, moving
from memjoin.adapters.cli.sending import Link, Unreachable
from memjoin.core.clock import FixedClock
from memjoin.core.config import change_server
from memjoin.core.copies import newest
from memjoin.core.db import connect
from memjoin.core.outbox import Outbox, open_outbox

MOVED = "this memory has moved to another machine"
START = 'memjoin: task+ "Walrus plots" feature 45m'


class Move:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.old = OneMachine(tmp_path)  # this PC, before the move
        with closing(connect(self.old.home / "memory.db")) as conn:
            conn.execute("DELETE FROM devices")
        self.server = Server(tmp_path / "server", name="desktop", clock=FixedClock(at(300)))
        self.asked: list[list[str]] = []

    def typed(
        self, home: Path, *argv: str, minute: float = 100, run: Any = None
    ) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()

        def nothing(command: list[str], **more: Any) -> Any:
            self.asked.append(command)
            raise OSError

        code = main.main(
            list(argv),
            stdout=out,
            stderr=err,
            env={"MEMORY_HOME": str(home), "SYSBACKUP_HOME": str(home / "none")},
            now=at(minute),
            cwd=CWD,
            git=None,
            find_command=lambda name: f"/bin/{name}",
            run_command=run or nothing,
            platform="win32",
        )
        return code, out.getvalue(), err.getvalue()

    def retire(self, home: Path, to: str = "srv", minute: float = 100) -> tuple[int, str, str]:
        folder = self.tmp_path / f"copy-{to}"
        return self.typed(home, "retire", "--to", to, "--copy", str(folder), minute=minute)

    def arrive(self) -> None:
        """The copy lies on the server, as the guide says."""
        shutil.copytree(self.tmp_path / "copy-srv", self.server.home)
        (self.server.home / "config.toml").write_text('[time]\nzone = "UTC"\n', encoding="utf-8")

    def pc(self, home: Path, name: str) -> PC:
        """The hooks of a PC that was set up with `init --server`."""
        made = PC.__new__(PC)
        made.home, made.server, made.tmp_path = home, self.server, self.tmp_path
        made.online, made.jobs = True, 0
        self.server.name = name
        return made


@pytest.fixture
def move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Move:
    monkeypatch.setattr(client, "WAIT_S", 0.0)
    monkeypatch.setattr(commanding, "WAIT_S", 0.3)
    found = Move(tmp_path)
    monkeypatch.setattr(client, "connector", lambda *args: found.server.connect)
    return found


def a_turn(pc: PC, minute: float, ext_id: str, *, ends: bool = True) -> None:
    pc.hook("SessionStart", minute, ext_id)
    pc.hook("UserPromptSubmit", minute + 1, ext_id, prompt="plots")
    pc.says(ext_id, user("plots", at(minute + 1)), reply(START, at(minute + 2)))
    pc.hook("Stop", minute + 12, ext_id, last_assistant_message=START)
    if ends:
        pc.hook("SessionEnd", minute + 13, ext_id, reason="exit")


def moved(move: Move) -> PC:
    """This PC after the whole move."""
    a_turn(move.old, 0, "s1")
    remember(move.old.home, "keeps a walrus diary")
    assert move.retire(move.old.home)[0] == 0
    move.arrive()
    code, _, err = move.typed(move.old.home, "init", "--server", "srv")
    assert (code, err) == (0, "")
    return move.pc(move.old.home, "desktop")


def tasks(home: Path) -> list[tuple[Any, ...]]:
    return [tuple(row) for row in query(home, "SELECT title, status FROM tasks ORDER BY id")]


def test_there_and_back(move: Move) -> None:
    pc = moved(move)
    card = pc.hook("SessionStart", 110, "s1")  # the session from before goes on
    assert "Walrus plots" in card
    pc.hook("UserPromptSubmit", 111, "s1", prompt="and the axes?")
    done = "memjoin: task t1 done"
    pc.says("s1", user("and the axes?", at(111)), reply(done, at(112)))
    pc.hook("Stop", 120, "s1", last_assistant_message=done)
    pc.hook("SessionEnd", 121, "s1", reason="exit")
    assert tasks(move.server.home) == [("Walrus plots", "done")]
    assert tasks(move.old.home) == [("Walrus plots", "active")]  # the old one took nothing
    assert pc.errors() == []

    move.server.name = "laptop"
    there = move.tmp_path / "laptop"
    assert move.typed(there, "init", "--server", "srv")[0] == 0
    laptop = move.pc(there, "laptop")
    a_turn(laptop, 130, "s2")
    assert laptop.errors() == []

    code, out, err = move.retire(move.server.home, "desktop", minute=200)
    assert (code, err) == (0, ""), out
    folder = move.tmp_path / "copy-desktop"
    code, out, err = move.typed(pc.home, "bring-home", str(folder), minute=210)
    assert (code, err) == (0, "")
    assert "2 sessions, 2 transcripts" in out
    assert "memory-before-server-2026-12-15.db" in out
    left = {path.name for path in pc.home.iterdir()}
    assert not left & {"outbox.db", "outbox.db-wal", "copy"}
    assert "[server]" not in (pc.home / "config.toml").read_text(encoding="utf-8")

    home = OneMachine.__new__(OneMachine)
    home.home, home.tmp_path, home._now = pc.home, move.tmp_path, at(220)
    assert "t1 feature Walrus plots" in home.hook("SessionStart", 220, "s1")
    assert query(pc.home, "SELECT text FROM facts")[0][0] == "keeps a walrus diary"
    a_turn(home, 221, "s1")
    assert home.errors() == []
    rows = query(pc.home, "SELECT ext_id, device_id IS NULL FROM sessions ORDER BY id")
    assert [tuple(row) for row in rows] == [("s1", 1), ("s2", 0)]
    copy = (pc.home / "transcripts" / "s1.jsonl").read_text(encoding="utf-8")
    assert copy.count("and the axes?") == 1
    assert copy.count("Walrus plots") == 2

    laptop.hook("SessionStart", 230, "s3")  # it doesn't know yet, and loses nothing
    laptop.hook("UserPromptSubmit", 231, "s3", prompt="hi")
    code, out, _ = move.typed(there, "outbox", minute=232)
    assert code == 1
    assert "the server refuses (the memory moved to desktop)" in out
    assert "waiting since" in out
    assert query(move.server.home, "SELECT count(*) FROM sessions")[0][0] == 2


def test_work_that_was_left_open_goes_along(move: Move) -> None:
    """The server can't read this PC's conversations, so their copies are made first."""
    a_turn(move.old, 0, "ended", ends=False)
    with closing(connect(move.old.home / "memory.db")) as conn:  # its job never ran
        conn.execute(
            "UPDATE sessions SET ended_at = '2026-12-15T12:20:00Z', end_reason = 'exit', "
            "status = 'pending'"
        )
    a_turn(move.old, 20, "killed", ends=False)
    with closing(connect(move.old.home / "memory.db")) as conn:
        conn.execute("UPDATE sessions SET copied_at = NULL")
    for name in ("ended", "killed"):
        os.utime(move.tmp_path / f"{name}.jsonl", (at(32).timestamp(),) * 2)
        (move.old.home / "transcripts" / f"{name}.jsonl").unlink(missing_ok=True)
    assert move.retire(move.old.home, minute=40) == (
        1,
        "",
        "a Claude Code session is open; close every one first\n",
    )
    assert move.retire(move.old.home, minute=100)[0] == 0
    copy = move.tmp_path / "copy-srv"
    assert {p.name for p in (copy / "transcripts").iterdir()} == {"ended.jsonl", "killed.jsonl"}
    rows = query(copy, "SELECT end_reason, copied_at IS NOT NULL FROM sessions ORDER BY id")
    assert [tuple(row) for row in rows] == [("exit", 1), ("lost", 1)]
    assert query(copy, "SELECT count(*) FROM task_spans WHERE ended_at IS NULL")[0][0] == 0


def test_the_old_memory_says_that_it_moved(move: Move) -> None:
    a_turn(move.old, 0, "s1")
    home = move.old.home
    out = move.retire(home)[1]
    assert "this memory has moved to srv" in out
    assert "`memjoin forget` there doesn't reach them" in out
    before = query(home, "SELECT count(*) FROM time_events")
    assert MOVED in move.old.hook("SessionStart", 110, "s9")
    assert move.old.hook("UserPromptSubmit", 111, "s9", prompt="plots") == ""
    assert move.old.errors() == []
    assert query(home, "SELECT count(*) FROM time_events") == before
    for argv in (["stats"], ["forget", "t1", "--yes"], ["consolidate", "--auto"], ["migrate"]):
        code, _, err = move.typed(home, *argv)
        assert (code, MOVED in err) == (1, True), argv
    code, out, _ = move.typed(home, "doctor")
    assert code == 1
    assert "this memory has moved to srv" in out
    code, _, err = move.typed(home, "retire", "--undo")
    assert code == 1
    assert "--yes" in err
    assert move.typed(home, "retire", "--undo", "--yes")[0] == 0
    assert move.typed(home, "retire", "--undo", "--yes") == (1, "", "this memory hasn't moved\n")
    assert "Walrus plots" in move.old.hook("SessionStart", 112, "s9")


@pytest.mark.parametrize(
    "argv", [["retire"], ["retire", "--to", "x"], ["retire", "--undo", "--to", "x", "--copy", "y"]]
)
def test_half_a_command(move: Move, argv: list[str]) -> None:
    assert move.typed(move.old.home, *argv)[0] == 2


def test_a_pc_is_set_up_only_when_all_is_well(move: Move, monkeypatch: pytest.MonkeyPatch) -> None:
    home = move.old.home
    config = home / "config.toml"
    before = config.read_bytes() if config.exists() else None
    code, _, err = move.typed(home, "init", "--server", "srv")
    assert code == 1
    assert "is a memory in use" in err
    assert move.retire(home)[0] == 0
    code, _, err = move.typed(home, "init", "--server", "srv")  # nothing lies there yet
    assert (code, err) == (1, "srv can't be used yet (not set up); nothing was changed\n")
    assert not (home / "outbox.db").exists()

    def nobody() -> Link:
        raise Unreachable("no answer")

    with monkeypatch.context() as patch:
        patch.setattr(client, "connector", lambda *args: nobody)
        assert "no answer" in move.typed(home, "init", "--server", "srv")[2]
    assert "[server]" not in config.read_text(encoding="utf-8")
    assert before is None or config.read_bytes() == before
    with closing(open_outbox(home, FixedClock(at(90)))) as conn:  # of an earlier try
        Outbox(conn, FixedClock(at(90))).add(at(90), "hook", "s1", {})
    assert move.typed(home, "init", "--server", "srv")[0] == 1
    assert (home / "outbox.db").exists()
    (home / "outbox.db").unlink()
    move.arrive()
    code, out, err = move.typed(home, "init", "--server", "srv")
    assert (code, err) == (0, "")
    assert "a copy of it is here" in out
    assert "kept as a way back: memory.db, transcripts" in out
    assert newest(home) is not None
    assert move.asked, "the timer was looked for"
    assert move.typed(home, "init", "--server", "srv")[0] == 0
    assert move.typed(home, "init", "--server", "other")[0] == 1
    assert "there is nothing to set up here" in move.typed(home, "init")[2]
    assert "only someone logged in there" in move.retire(home)[2]


def test_another_folders_daily_run_stays(move: Move, monkeypatch: pytest.MonkeyPatch) -> None:
    """The machine's daily run is the real memory's; this one is a throwaway folder."""
    assert move.retire(move.old.home)[0] == 0
    move.arrive()

    def task(command: list[str], **more: Any) -> Any:
        move.asked.append(command)
        text = b"<Arguments>memjoin consolidate --auto</Arguments>"
        return subprocess.CompletedProcess(command, 0, text, b"")

    code, _, err = move.typed(move.old.home, "init", "--server", "srv", run=task)
    assert code == 0  # the PC is set up all the same
    assert "another data folder, so it stays" in err
    assert not any("/Delete" in command for command in move.asked)


def test_bring_home_waits_for_what_never_arrived(move: Move) -> None:
    pc = moved(move)
    pc.online = False
    pc.hook("SessionStart", 110, "s5")
    assert move.retire(move.server.home, "desktop", minute=200)[0] == 0
    code, _, err = move.typed(pc.home, "bring-home", str(move.tmp_path / "copy-desktop"))
    assert code == 1
    assert "memjoin retire --undo --yes" in err
    assert "[server]" in (pc.home / "config.toml").read_text(encoding="utf-8")


def test_an_item_that_comes_meanwhile_is_kept(move: Move, monkeypatch: pytest.MonkeyPatch) -> None:
    pc = moved(move)
    assert move.retire(move.server.home, "desktop", minute=200)[0] == 0

    def meanwhile(path: Path, host: str | None) -> None:
        pc.online = False
        pc.hook("SessionStart", 205, "s5")
        change_server(path, host)

    monkeypatch.setattr(moving, "change_server", meanwhile)
    code, out, _ = move.typed(pc.home, "bring-home", str(move.tmp_path / "copy-desktop"))
    assert code == 0
    assert "came meanwhile" in out
    assert (pc.home / "outbox.db").exists()


def test_bring_home_first_looks_whether_the_config_can_be_changed(move: Move) -> None:
    pc = moved(move)
    assert move.retire(move.server.home, "desktop", minute=200)[0] == 0
    config = pc.home / "config.toml"
    text = config.read_text(encoding="utf-8").replace("[server]\nhost =", "server.host =")
    if "server.host" not in text:
        text = text.replace("[server]", "[server] # x\nuser = 'a'")
    config.write_text(text, encoding="utf-8")
    before = sorted(path.name for path in pc.home.iterdir())
    code, _, err = move.typed(pc.home, "bring-home", str(move.tmp_path / "copy-desktop"))
    assert (code, err != "") == (1, True)
    assert sorted(path.name for path in pc.home.iterdir()) == before


def test_a_removal_that_fails_can_be_done_again(
    move: Move, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved(move)
    move.server.name = "laptop"
    there = move.tmp_path / "laptop"
    assert move.typed(there, "init", "--server", "srv")[0] == 0
    move.server.name = "desktop"

    def broken(*args: object) -> int:
        raise sqlite3.OperationalError("database is locked")

    remove = ("device", "remove", "laptop", "--yes")
    with monkeypatch.context() as patch:
        patch.setattr(moving, "_end_sessions", broken)
        assert move.typed(move.old.home, *remove)[0] != 0
    assert move.typed(move.old.home, *remove)[0] == 0


def test_bring_home_without_a_server(move: Move) -> None:
    assert move.typed(move.old.home, "bring-home", "x")[0] == 1


def test_a_pc_that_leaves(move: Move) -> None:
    pc = moved(move)
    move.server.name = "laptop"
    there = move.tmp_path / "laptop"
    assert move.typed(there, "init", "--server", "srv")[0] == 0
    laptop = move.pc(there, "laptop")
    a_turn(laptop, 130, "s2", ends=False)
    move.server.name = "desktop"
    move.server.clock = FixedClock(at(143))  # right after its last turn
    code, out, _ = move.typed(pc.home, "device", "list")
    assert code == 0
    assert [line.split(":")[0] for line in out.splitlines()] == ["desktop", "laptop"]
    code, out, _ = move.typed(pc.home, "device", "remove", "laptop")
    assert code == 1
    assert "is lost, its task times too" in out
    assert query(move.server.home, "SELECT count(*) FROM devices WHERE retired_at > ''")[0][0] == 0
    code, out, _ = move.typed(pc.home, "device", "remove", "laptop", "--yes")
    assert code == 0
    assert "1 open session(s)" in out
    assert "authorized_keys" in out
    ended = "SELECT ended_at, end_reason FROM sessions WHERE ext_id = 's2'"
    assert [tuple(r) for r in query(move.server.home, ended)] == [("2026-12-15T14:22:00Z", "lost")]
    spans = "SELECT count(*) FROM task_spans WHERE ended_at IS NULL"
    assert query(move.server.home, spans)[0][0] == 0
    move.server.name = "laptop"
    laptop.hook("SessionStart", 150, "s3")
    with closing(open_outbox(there, FixedClock(at(150)))) as conn:
        outbox = Outbox(conn, FixedClock(at(150)))
        assert outbox.held() > 0
        assert "retired" in str(outbox.contact().stopped)
    move.server.name = "desktop"
    assert "those that do: desktop" in move.typed(pc.home, "device", "remove", "laptop", "--yes")[2]
    code, _, err = move.typed(pc.home, "device", "remove", "desktop", "--yes")
    assert code == 1
    assert "that is this PC" in err


def test_no_pc_yet(move: Move) -> None:
    assert move.typed(move.old.home, "device", "list") == (0, "no PC sends here\n", "")
