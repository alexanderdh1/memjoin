"""From a PC's outbox to the server's database and back (plan 0015, slice 3b): against the
real `serve`, in a thread or as a process of its own, whatever breaks on the way."""

import json
import os
import random
import shutil
import sqlite3
import sys
import threading
import time
from base64 import b64decode
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from made_up_days import (
    CWD,
    DAYS,
    LAPTOP,
    LATER,
    NO_GAPS,
    NOW,
    OFFSET,
    USER,
    a_day,
    at,
    data_home,
    lines,
    log,
    on_one_machine,
    query,
    reply,
    rows,
    user,
)
from made_up_server import Server
from memjoin.adapters.cli import applying, sending, serving
from memjoin.adapters.cli.client import store
from memjoin.adapters.cli.recording import Seen
from memjoin.adapters.cli.sending import Link, ProcessLink, Unreachable, send, ssh_command
from memjoin.adapters.cli.wire import encode_copy, to_line
from memjoin.core.backups import STALE_AFTER_S, backup_lock
from memjoin.core.clock import FixedClock
from memjoin.core.copies import About, newest
from memjoin.core.db import connect
from memjoin.core.devices import Devices
from memjoin.core.outbox import Outbox, open_outbox
from memjoin.core.pages import Changes


class PC:
    """What the hooks of one PC leave behind: an outbox, and Claude Code's files."""

    def __init__(self, home: Path, clock: FixedClock | None = None) -> None:
        home.mkdir(parents=True, exist_ok=True)
        self.home, self.clock = home, clock or FixedClock(LATER.now())
        self.paused: list[float] = []

    def file(self, ext_id: str) -> Path:
        return self.home / f"{ext_id}.jsonl"

    def write(self, ext_id: str, *entries: dict[str, Any]) -> None:
        with self.file(ext_id).open("a", encoding="utf-8", newline="") as file:
            file.writelines(lines(*entries))

    def hook(self, event: str, minute: float, ext_id: str = "s1", **fields: Any) -> int:
        return self.saw(
            at(minute), Seen(event, ext_id, CWD, str(self.file(ext_id)), USER, **fields)
        )

    def saw(self, when: datetime, seen: Seen) -> int:
        return store(seen, self.home, when, timezone(timedelta(minutes=OFFSET)))

    def send(self, server: Server) -> None:
        send(self.home, self.clock, server.connect, self.paused.append)

    def outbox(self, sql: str = "SELECT seq, status FROM items") -> list[tuple[Any, ...]]:
        with closing(open_outbox(self.home, self.clock)) as conn:
            return [tuple(row) for row in conn.execute(sql)]

    def stopped(self) -> Any:
        ((found,),) = self.outbox("SELECT stopped FROM outbox")
        return json.loads(found) if found else None


@pytest.fixture
def server(tmp_path: Path) -> Server:
    return Server(data_home(tmp_path / "server"))


@pytest.fixture
def pc(tmp_path: Path) -> PC:
    return PC(tmp_path / "pc")


def a_turn(pc: PC, minute: float = 0, ext_id: str = "s1", title: str = "Plot") -> None:
    pc.hook("SessionStart", minute, ext_id)
    pc.hook("UserPromptSubmit", minute + 1, ext_id)
    pc.write(ext_id, user("go", at(minute + 1)))
    pc.write(ext_id, reply(f'memjoin: task+ "{title}" feature 20m', at(minute + 2)))
    pc.write(ext_id, reply("x\nmemjoin: task done", at(minute + 8), "end_turn"))
    pc.hook("Stop", minute + 9, ext_id, message="x\nmemjoin: task done")


def titles(server: Server) -> list[tuple[Any, ...]]:
    return query(server.home, "SELECT title, status FROM tasks")


def test_what_a_pc_saw_is_stored_with_its_lines(pc: PC, server: Server) -> None:
    a_turn(pc)
    pc.hook("SessionEnd", 10, reason="exit")
    pc.write("s1", user("later", at(11)))  # after the last hook: not sent
    pc.send(server)
    assert titles(server) == [("Plot", "done")]
    assert pc.outbox() == [(n, "applied") for n in range(1, 5)]
    assert (server.home / "transcripts" / "s1.jsonl").read_bytes().count(b"\n") == 3
    assert pc.outbox("SELECT heard_at, clock_off_s, stopped FROM outbox") == [
        ("2026-12-18T12:00:00Z", 0, None)
    ]
    assert query(
        server.home, "SELECT name, last_seq, held, heard_at FROM devices d WHERE last_seq > 0"
    ) == [("pc", 4, 0, "2026-12-18T12:00:00Z")]


def test_nothing_to_say_makes_no_contact(pc: PC, server: Server) -> None:
    pc.send(server)
    assert server.contacts == 0


@pytest.mark.parametrize("how", ["out", "back"])
def test_a_line_that_breaks_anywhere_loses_and_doubles_nothing(tmp_path: Path, how: str) -> None:
    def day(name: str, breaks: list[int]) -> tuple[Any, int]:
        pc, server = PC(tmp_path / name), Server(data_home(tmp_path / f"{name}-server"))
        server.breaks = dict.fromkeys(breaks, how)
        for number in range(3):
            a_turn(pc, number * 20, title=f"T{number}")
            pc.send(server)
        for _ in range(len(breaks)):
            pc.send(server)
        assert pc.outbox("SELECT count(*) FROM items WHERE status IS NOT 'applied'") == [(0,)]
        found = rows(server.home)
        for session in found["sessions"]:
            del session["transcript_src"]  # the folder of this try
        return found, len(server.said)

    expected, messages = day("whole", [])
    for broken in range(1, messages + 1):
        assert day(f"broken-{broken}", [broken])[0] == expected, broken
    assert day("often", list(range(2, 12, 2)))[0] == expected


@pytest.mark.parametrize("pcs", ["one PC", "two PCs"])
@pytest.mark.parametrize("seed", DAYS)
def test_a_day_through_the_outbox_stores_what_one_machine_stores(
    tmp_path: Path, seed: int, pcs: str
) -> None:
    """One PC delivers now and then, over a line that breaks; two deliver in time, or their
    tasks would get other numbers."""
    laptop = "s2" if pcs == "two PCs" else ""
    steps = (
        a_day(tmp_path, seed, turns=20, gaps=NO_GAPS, laptop=laptop)
        if laptop
        else a_day(tmp_path, seed)
    )
    one = data_home(tmp_path / "one")
    on_one_machine(one, steps)
    for path in tmp_path.glob("*.jsonl"):
        path.unlink()
    home, rnd = data_home(tmp_path / "server"), random.Random(seed)
    year = FixedClock(NOW + timedelta(days=365))
    server = {name: Server(home, name, year) for name in ("pc", "laptop")}
    pc = {name: PC(tmp_path / name, year) for name in ("pc", "laptop")}
    if not laptop:
        server["pc"].breaks = {n: rnd.choice(["out", "back"]) for n in rnd.sample(range(200), 60)}
    for step in steps:
        where = "laptop" if step.outbox == LAPTOP else "pc"
        path = Path(step.seen.transcript_src or "")
        with path.open("a", encoding="utf-8", newline="") as file:
            file.writelines(step.new)
        pc[where].saw(step.when, step.seen)
        if laptop or rnd.random() < 0.2:
            pc[where].send(server[where])
    while pc["pc"].outbox("SELECT 1 FROM items WHERE status IS NULL"):
        pc["pc"].send(server["pc"])
    assert rows(home) == rows(one)
    assert log(home, "markers.log") == log(one, "markers.log")


def test_a_restored_server_gets_what_it_lost(pc: PC, server: Server, tmp_path: Path) -> None:
    a_turn(pc)
    pc.send(server)
    with closing(connect(server.home / "memory.db")) as conn:
        conn.execute("VACUUM INTO ?", (str(tmp_path / "backup.db"),))
    a_turn(pc, 20, title="Two")
    a_turn(pc, 40, "s2", title="Three")
    pc.send(server)
    expected = rows(server.home)
    for name in ("memory.db", "memory.db-wal", "memory.db-shm"):
        (server.home / name).unlink(missing_ok=True)
    shutil.copy(tmp_path / "backup.db", server.home / "memory.db")
    pc.hook("UserPromptSubmit", 60)
    pc.send(server)
    expected_titles = [("Plot", "done"), ("Two", "done"), ("Three", "done")]
    assert titles(server) == expected_titles
    assert rows(server.home)["tasks"] == expected["tasks"]
    assert pc.outbox("SELECT count(*) FROM items WHERE status IS NULL") == [(0,)]


# --- transcripts that aren't what they were ---


def test_a_deleted_file_stops_nothing(pc: PC, server: Server) -> None:
    a_turn(pc)
    pc.file("s1").unlink()
    pc.send(server)
    assert pc.outbox("SELECT status, result FROM items WHERE seq = 3")[0][0] == "applied"
    assert "missing" in pc.outbox("SELECT result FROM items WHERE seq = 3")[0][0]


@pytest.mark.parametrize("change", ["shorter", "another"])
def test_a_rewritten_file_sends_no_more_lines(pc: PC, server: Server, change: str) -> None:
    pc.write("s1", {"uuid": "a-1"}, {"uuid": "a-2"}, {"uuid": "a-3"})
    pc.hook("Stop", 1, message="x")
    pc.send(server)
    kept = (server.home / "transcripts" / "s1.jsonl").read_bytes()
    pc.file("s1").unlink()
    ids = ["a-1", "a-2"] if change == "shorter" else ["a-1", "a-2", "b-3", "b-4"]
    pc.write("s1", *({"uuid": uuid} for uuid in ids))
    pc.hook("Stop", 2, message="x")
    pc.hook("Stop", 3, message="x")
    pc.send(server)
    found = pc.outbox("SELECT status, json_extract(result, '$.transcript') FROM items")
    assert found == [("applied", None), ("applied", "rewritten"), ("applied", "rewritten")]
    assert (server.home / "transcripts" / "s1.jsonl").read_bytes() == kept


def test_a_file_cut_after_the_hook_saw_it(pc: PC, server: Server) -> None:
    pc.write("s1", {"uuid": "a-1"}, {"uuid": "a-2"})
    pc.hook("Stop", 1, message="x")
    pc.file("s1").write_bytes(b'{"uuid": "a-1"}\n')
    pc.send(server)
    assert pc.outbox("SELECT json_extract(result, '$.transcript') FROM items") == [("rewritten",)]


def test_a_file_that_cant_be_read_now_waits(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_turn(pc)

    def denied(*args: object) -> None:
        raise PermissionError("C:\\private\\path")

    with monkeypatch.context() as patch:
        patch.setattr(sending, "Source", denied)
        pc.send(server)
    why = {"why": "later", "error": "PermissionError", "here": True, "seq": 3}
    assert pc.stopped() == why
    assert pc.outbox() == [(1, "applied"), (2, "applied"), (3, None)]
    assert pc.paused == [2.0, 15.0]
    pc.send(server)
    assert titles(server) == [("Plot", "done")]


def test_a_long_transcript_goes_in_pieces(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sending, "CHUNK", 1000)
    pc.write("s1", *({"uuid": f"u-{n}", "text": "x" * (n * 37 % 1500)} for n in range(60)))
    pc.hook("Stop", 1, message="x")
    pc.write("s1", {"uuid": "end"})
    pc.hook("Stop", 2, message="x")
    server.breaks = {9: "back"}
    pc.send(server)
    pc.send(server)
    sent = [json.loads(line)["uuid"] for line in (server.home / "transcripts" / "s1.jsonl").open()]
    assert sent == [*(f"u-{n}" for n in range(60)), "end"]
    assert max(len(to_line(message)) for message in server.said) < 4000


def test_many_items_go_in_few_messages(pc: PC, server: Server) -> None:
    for minute in range(120):
        pc.hook("UserPromptSubmit", minute)
    pc.send(server)
    assert len(server.said) == 1 + 3 + 2
    assert pc.outbox("SELECT count(*) FROM items WHERE status = 'applied'") == [(120,)]


# --- at the same time ---


def test_what_happens_during_a_contact_goes_along(pc: PC, server: Server) -> None:
    """Another window's session too, which the greeting didn't name; and an item that comes
    when everything was sent already."""
    a_turn(pc)
    late = {"do": (20, "s2", "Two"), "held": (40, "s3", "Three")}

    def before(message: dict[str, Any]) -> None:
        for what in message.keys() & late.keys():
            minute, ext_id, title = late.pop(what)
            a_turn(pc, minute, ext_id, title)

    server.before = before
    pc.send(server)
    assert [title for title, _ in titles(server)] == ["Plot", "Two", "Three"]
    assert pc.outbox("SELECT count(*) FROM items WHERE status IS NULL") == [(0,)]


def test_one_sender_at_a_time(pc: PC, server: Server) -> None:
    a_turn(pc)
    with backup_lock(pc.home / sending.OUTBOX_LOCK):
        pc.send(server)
    assert server.contacts == 0
    threads = [threading.Thread(target=pc.send, args=(server,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert titles(server) == [("Plot", "done")]
    assert pc.outbox("SELECT count(*) FROM items WHERE status IS NULL") == [(0,)]


# --- why a contact stops ---


def test_no_server_keeps_everything(pc: PC) -> None:
    a_turn(pc)

    def nobody() -> Link:
        raise Unreachable("no route")

    send(pc.home, pc.clock, nobody)
    assert pc.stopped() == {"why": "unreachable"}
    assert pc.outbox() == [(1, None), (2, None), (3, None)]


def test_a_full_disk_there_means_later(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    from memjoin.core.sessions import Sessions

    def full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "full")

    a_turn(pc)
    with monkeypatch.context() as patch:
        patch.setattr(Sessions, "checkpoint", full)  # the Stop's, the third item
        pc.send(server)
    assert pc.outbox() == [(1, "applied"), (2, "applied"), (3, None)]
    assert pc.stopped() == {"why": "later", "error": "OSError", "seq": 3}
    assert pc.paused == [2.0, 15.0]  # not left until the next hook, and not for ever
    pc.send(server)
    assert titles(server) == [("Plot", "done")]
    assert pc.stopped() is None


def test_items_that_keep_failing_stop_until_one_is_given_up(pc: PC, server: Server) -> None:
    for minute in range(5):
        pc.hook("Odd", minute)
    pc.hook("SessionStart", 6)
    pc.send(server)
    assert pc.outbox()[:4] == [(1, "failed"), (2, "failed"), (3, "failed"), (4, None)]
    assert pc.stopped() == {"why": "stuck", "error": "ValueError", "seq": 4}
    with closing(open_outbox(pc.home, pc.clock)) as conn:
        for seq in (4, 5):
            assert Outbox(conn, pc.clock).skip(seq)
    pc.send(server)
    assert pc.outbox()[3:] == [(4, "failed"), (5, "failed"), (6, "applied")]
    assert pc.outbox("SELECT result FROM items WHERE seq = 4") == [('{"error": "Skipped"}',)]


def test_an_item_the_server_cant_read_is_used_up(pc: PC, server: Server) -> None:
    with closing(open_outbox(pc.home, pc.clock)) as conn:
        odd = {"seen": {"event": 3}, "offset_min": 0}
        Outbox(conn, pc.clock).add(NOW, "hook", "s1", odd)
    pc.hook("SessionStart", 1)
    pc.send(server)
    assert pc.outbox() == [(1, "failed"), (2, "applied")]


@pytest.mark.parametrize(
    ("how", "error"),
    [
        ("protocol", "server too old"),
        ("kind", "server too old"),
        ("no database", "not set up"),
        ("newer database", "server too old"),
        ("retired", "this outbox is retired: a newer one took its place"),
        ("another PC's", "this outbox belongs to another device"),
    ],
)
def test_a_server_that_refuses_says_why(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch, how: str, error: str
) -> None:
    a_turn(pc)
    with closing(connect(server.home / "memory.db")) as conn:
        if how == "newer database":
            conn.execute("PRAGMA user_version = 99")
        ((uuid,),) = pc.outbox("SELECT uuid FROM outbox")
        if how == "retired":
            Devices(conn, LATER).add(uuid, "pc")
            Devices(conn, LATER).add("the-next-outbox", "pc")
        if how == "another PC's":
            Devices(conn, LATER).add(uuid, "laptop")
    if how == "protocol":
        monkeypatch.setattr(sending, "PROTOCOL", 2)
    if how == "no database":
        server.home = server.home / "nothing"
    if how == "kind":
        monkeypatch.setattr(sending, "encode_item", lambda seq, prev, *a, **k: newer(seq, prev))
    pc.send(server)
    stopped = pc.stopped()
    stopped.pop("seq", None)
    assert stopped == {"why": "refused", "error": error}
    assert pc.outbox("SELECT count(*) FROM items WHERE status IS NULL") == [(3,)]


def newer(seq: int, prev: int) -> dict[str, Any]:
    return {"seq": seq, "prev": prev, "kind": "poem"}


@pytest.mark.parametrize(
    "answer",
    [{}, {"last_seq": "3", "now": "2026-12-18T12:00:00Z", "sessions": {}}, {"last_seq": 3}],
)
def test_an_answer_that_makes_no_sense_changes_nothing(pc: PC, answer: dict[str, Any]) -> None:
    class Odd:
        def ask(self, message: dict[str, Any]) -> dict[str, Any]:
            return answer

        def close(self) -> None:
            pass

    a_turn(pc)
    send(pc.home, pc.clock, Odd)
    assert pc.stopped() == {"why": "refused", "error": "message"}
    assert pc.outbox() == [(1, None), (2, None), (3, None)]


# --- the server's side of it ---


def test_the_servers_own_work_starts_once_a_day(pc: PC, server: Server) -> None:
    pc.hook("SessionStart", 0)
    pc.send(server)
    assert server.jobs == [["_sweep", "-"]]
    for hours, jobs in ((24, 1), (25, 2)):
        server.clock = FixedClock(LATER.now() + timedelta(hours=hours))
        pc.hook("UserPromptSubmit", hours)
        pc.send(server)
        assert len(server.jobs) == jobs


def test_no_words_of_the_user_reach_a_log_or_an_answer(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("private words")

    a_turn(pc)
    with monkeypatch.context() as patch:
        patch.setattr(serving, "known_lines", broken)
        pc.send(server)
    assert pc.stopped() == {"why": "refused", "error": "RuntimeError"}
    assert log(server.home, "hook-errors.log").split()[1:] == ["serve", "contact", "RuntimeError"]


def test_a_second_answer_is_the_first_one_again(pc: PC, server: Server) -> None:
    pc.hook("UserPromptSubmit", 0)
    pc.hook("Stop", 20, message="x\nmemjoin: task done")
    server.breaks = {2: "back"}
    pc.send(server)
    pc.send(server)
    found = pc.outbox("SELECT result FROM items WHERE seq = 2")[0][0]
    assert json.loads(found) == {"notices": ["refused-end", "untimed"]}


def test_old_answers_go_at_the_end_of_a_contact(pc: PC, server: Server) -> None:
    for minute in range(4):
        pc.hook("UserPromptSubmit", minute)
    pc.send(server)
    assert query(server.home, "SELECT count(*) FROM applied") == [(4,)]
    server.clock = FixedClock(server.clock.now() + timedelta(days=31))
    pc.hook("UserPromptSubmit", 5)
    pc.send(server)  # all but the newest three
    assert query(server.home, "SELECT seq FROM applied ORDER BY seq") == [(3,), (4,), (5,)]


def test_lines_the_server_lost_meanwhile_are_sent_at_once(pc: PC, server: Server) -> None:
    a_turn(pc)
    pc.send(server)
    pc.hook("UserPromptSubmit", 20)
    pc.write("s1", user("more", at(21)))
    pc.hook("Stop", 22, message="x")
    copy = server.home / "transcripts" / "s1.jsonl"

    def lose(message: dict[str, Any]) -> None:
        if "do" in message:
            copy.unlink(missing_ok=True)
            server.before = lambda message: None

    server.before = lose
    pc.send(server)
    assert pc.stopped() is None
    assert pc.outbox("SELECT count(*) FROM items WHERE status IS NOT 'applied'") == [(0,)]
    assert copy.read_bytes().count(b"\n") == 4


def test_a_long_backlog_is_taken_in_parts(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The PC ends a call that doesn't answer for two minutes, so the server never works
    that long on one message."""
    monkeypatch.setattr(serving, "WORK_S", 0.0)  # one step, and its time is up
    a_turn(pc)
    pc.send(server)
    assert server.contacts == 3
    assert titles(server) == [("Plot", "done")]
    assert (pc.stopped(), pc.paused) == (None, [])


def test_an_item_of_a_newer_memjoin_here_is_kept(pc: PC, server: Server) -> None:
    """After going back to an older version: what it doesn't know may be the user's words."""
    pc.hook("SessionStart", 0)
    with closing(open_outbox(pc.home, pc.clock)) as conn:
        Outbox(conn, pc.clock).add(at(1), "poem", None, {})
    pc.hook("UserPromptSubmit", 2)
    pc.send(server)
    assert pc.outbox() == [(1, "applied"), (2, None), (3, None)]
    assert pc.stopped() == {"why": "refused", "error": "this PC's memjoin too old", "seq": 2}


def test_a_sender_that_was_replaced_leaves(pc: PC, server: Server) -> None:
    """The PC slept in the middle, and another sender has the lock now."""
    a_turn(pc)
    lock = pc.home / sending.OUTBOX_LOCK / ".lock"

    def take(message: dict[str, Any]) -> None:
        lock.write_text("another 1 1", encoding="utf-8")

    server.before = take
    pc.send(server)
    assert pc.outbox() == [(1, None), (2, None), (3, None)]
    assert pc.stopped() is None
    assert lock.read_text(encoding="utf-8") == "another 1 1"


def test_a_replaced_sender_makes_no_copy(pc: PC, server: Server) -> None:
    a_turn(pc)
    lock = pc.home / sending.OUTBOX_LOCK / ".lock"

    def take(message: dict[str, Any]) -> None:
        if "copy" in message:
            lock.write_text("another 1 1", encoding="utf-8")

    server.before = take
    pc.send(server)
    assert pc.outbox() == [(1, "applied"), (2, "applied"), (3, "applied")]
    assert newest(pc.home) is None


@pytest.mark.parametrize("missing", ["outbox", "session"])
def test_a_message_without_an_id_is_refused(pc: PC, server: Server, missing: str) -> None:
    hello = {"protocol": 1, "outbox": "x", "now": "2026-12-18T12:00:00Z", "sessions": []}
    link = server.connect()
    try:
        if missing == "session":
            link.ask(hello)
            answer = link.ask({"do": [{"lines": {"first": 0, "lines": ["{}"]}}]})
        else:
            answer = link.ask({**hello, "outbox": None})
    finally:
        link.close()
    assert answer == {"error": "message"}
    assert not list((server.home / "transcripts").glob("None*"))


def test_a_file_that_grows_during_a_contact(pc: PC, server: Server) -> None:
    a_turn(pc)
    late = [True]

    def before(message: dict[str, Any]) -> None:
        if "do" in message and late:
            late.clear()
            pc.hook("UserPromptSubmit", 20)
            pc.write("s1", user("more", at(21)))
            pc.hook("Stop", 22, message="x")

    server.before = before
    pc.send(server)
    assert (server.home / "transcripts" / "s1.jsonl").read_bytes().count(b"\n") == 4
    results = pc.outbox("SELECT status, result FROM items")
    assert [status for status, _ in results] == ["applied"] * 5
    assert not any("transcript" in json.loads(result) for _, result in results)
    sent = [
        line
        for message in server.said
        for step in message.get("do", [])
        for line in (step["item"]["lines"] or {"lines": []})["lines"]
    ]
    assert len(sent) == 4  # none twice


def test_the_answer_to_another_item_is_not_believed(pc: PC) -> None:
    class Mixed:
        def ask(self, message: dict[str, Any]) -> dict[str, Any]:
            if "do" not in message:
                return {"last_seq": 0, "now": "2026-12-18T12:00:00Z", "sessions": {"s1": None}}
            return {"done": [{"seq": 7, "status": "applied", "result": {}} for _ in message["do"]]}

        def close(self) -> None: ...

    a_turn(pc)
    send(pc.home, pc.clock, Mixed)
    assert pc.outbox() == [(1, None), (2, None), (3, None)]
    assert pc.stopped() == {"why": "refused", "error": "message"}


def test_the_server_knows_what_the_pc_still_has(pc: PC, server: Server) -> None:
    """`tasks` tells from it whether this PC's times may still change."""
    a_turn(pc)

    def before(message: dict[str, Any]) -> None:
        if "held" in message and message["held"] == 0:
            message["held"] = 2

    server.before = before
    pc.send(server)
    assert query(server.home, "SELECT held, heard_at FROM devices WHERE heard_at NOT NULL") == [
        (2, "2026-12-18T12:00:00Z")
    ]


def test_sent_items_go_after_a_week(pc: PC, server: Server) -> None:
    a_turn(pc)
    pc.send(server)
    pc.clock = FixedClock(pc.clock.now() + timedelta(days=8))
    pc.hook("UserPromptSubmit", 20)
    pc.send(server)
    assert pc.outbox() == [(4, "applied")]


# --- the copy ---


def pages(server: Server) -> list[int]:
    """How many pages each copy message said the PC has."""
    return [
        len(b64decode(message["copy"]["prints"])) // 8
        for message in server.said
        if "copy" in message
    ]


def same(pc: PC, server: Server) -> bool:
    copy = newest(pc.home)
    assert copy is not None
    with closing(sqlite3.connect(copy.path)) as here:
        ours = list(here.iterdump())
    with closing(sqlite3.connect(server.home / "memory.db")) as there:
        theirs = list(there.iterdump())
    moving = ("UPDATE", 'INSERT INTO "devices"', 'INSERT INTO "applied"')
    kept = [[x for x in dump if not x.startswith(moving)] for dump in (ours, theirs)]
    return kept[0] == kept[1]


def test_a_contact_brings_a_copy_and_then_only_what_changed(pc: PC, server: Server) -> None:
    a_turn(pc)
    sizes = []
    real = encode_copy

    def count(schema: int, found: Changes, about: About) -> dict[str, Any]:
        sizes.append(len(found.pages))
        return real(schema, found, about)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(serving, "encode_copy", count)
        pc.send(server)
        assert same(pc, server)
        with closing(connect(server.home / "memory.db")) as conn:  # from another PC
            conn.execute("UPDATE tasks SET title = 'Renamed'")
        pc.hook("UserPromptSubmit", 20)
        pc.send(server)
        assert same(pc, server)
    assert pages(server) == [0, sizes[0]]
    assert sizes[0] > 50
    assert 1 <= sizes[1] < 25
    assert [p.name for p in sorted((pc.home / "copy").iterdir())] == ["copy-2.db", "copy-2.json"]


@pytest.mark.parametrize("damage", ["cut", "changed", "gone"])
def test_a_damaged_copy_is_made_whole(pc: PC, server: Server, damage: str) -> None:
    a_turn(pc)
    pc.send(server)
    copy = newest(pc.home)
    assert copy is not None
    data = copy.path.read_bytes()
    if damage == "cut":
        copy.path.write_bytes(data[:10_001])
    elif damage == "changed":
        copy.path.write_bytes(data[:9000] + b"x" * 500 + data[9500:])
    else:
        copy.path.unlink()
    pc.hook("UserPromptSubmit", 20)
    pc.send(server)
    assert same(pc, server)


@pytest.mark.parametrize("how", ["out", "back"])
@pytest.mark.parametrize("which", ["copy", "held"])
def test_a_line_that_breaks_at_the_copy_keeps_what_was_stored(
    pc: PC, server: Server, how: str, which: str
) -> None:
    a_turn(pc)

    def before(message: dict[str, Any]) -> None:
        if which in message:
            server.breaks[len(server.said) + 1] = how
            server.before = lambda message: None

    server.before = before
    pc.send(server)
    assert pc.outbox() == [(1, "applied"), (2, "applied"), (3, "applied")]
    assert pc.stopped() == {"why": "unreachable"}
    assert pc.outbox("SELECT heard_at, taken FROM outbox") == [(None, 0)]
    pc.hook("UserPromptSubmit", 20)
    pc.send(server)
    assert pc.stopped() is None
    assert pc.outbox("SELECT taken FROM outbox") == [(4,)]
    assert same(pc, server)
    assert query(server.home, "SELECT count(*) FROM applied") == [(4,)]


@pytest.mark.parametrize("times", [1, 2])
def test_pages_that_dont_fit_are_asked_for_whole_once(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch, times: int
) -> None:
    a_turn(pc)
    pc.send(server)
    server.said.clear()
    wrong = [True] * times
    real = encode_copy

    def encode(schema: int, found: Changes, about: About) -> dict[str, Any]:
        bad = replace(found, digest="0" * 64)
        return real(schema, bad if wrong and wrong.pop() else found, about)

    monkeypatch.setattr(serving, "encode_copy", encode)
    pc.hook("UserPromptSubmit", 20)
    pc.send(server)
    assert len(pages(server)) == 2
    assert pages(server)[1] == 0
    if times == 2:  # given up for now, and the old copy is still there
        assert pc.stopped() == {"why": "copy", "error": "DamagedPages"}
        assert newest(pc.home) is not None
        pc.hook("UserPromptSubmit", 21)
        pc.send(server)
    assert pc.stopped() is None
    assert same(pc, server)


def test_a_disk_that_is_full_here_keeps_the_old_copy(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_turn(pc)
    pc.send(server)

    def full(*args: object) -> None:
        raise OSError(28, "C:\\private\\path")

    pc.hook("UserPromptSubmit", 20)
    with monkeypatch.context() as patch:
        patch.setattr(sending, "install", full)
        pc.send(server)
    assert pc.outbox()[-1] == (4, "applied")
    assert pc.stopped() == {"why": "copy", "error": "OSError"}
    copy = newest(pc.home)
    assert copy is not None
    assert copy.number == 1


# --- as a program ---


def program(home: Path) -> Callable[[], Link]:
    env = {**os.environ, "MEMORY_HOME": str(home)}
    command = [sys.executable, "-m", "memjoin.adapters.cli.main", "serve", "--device", "pc"]
    return lambda: ProcessLink(command, env=env)


def test_the_real_program_answers(pc: PC, tmp_path: Path) -> None:
    home = data_home(tmp_path / "server")
    (home / "logs").mkdir()
    (home / "logs" / "last-sweep").write_text("2026-12-18T12:00:00Z", encoding="utf-8")
    a_turn(pc)
    send(pc.home, pc.clock, program(home))
    assert query(home, "SELECT title, status FROM tasks") == [("Plot", "done")]
    assert pc.outbox() == [(1, "applied"), (2, "applied"), (3, "applied")]


@pytest.mark.parametrize("code", ["import time; time.sleep(60)", "print('Welcome!')", "0"])
def test_a_program_that_doesnt_answer(pc: PC, code: str) -> None:
    a_turn(pc)
    send(pc.home, pc.clock, lambda: ProcessLink([sys.executable, "-c", code], answer_s=2))
    assert pc.stopped() in ({"why": "unreachable"}, {"why": "refused", "error": "message"})
    assert pc.outbox() == [(1, None), (2, None), (3, None)]


def test_no_such_program(pc: PC) -> None:
    a_turn(pc)
    send(pc.home, pc.clock, lambda: ProcessLink(["no-such-program-here"]))
    assert pc.stopped() == {"why": "unreachable"}


def test_the_host_can_be_no_option() -> None:
    command = ssh_command("ssh", "srv-memjoin")
    assert command[-3:] == ["--", "srv-memjoin", "memjoin serve"]
    assert "BatchMode=yes" in command  # a hook's job can't answer a question


def test_the_waits_fit_into_each_other() -> None:
    """A sender that waits for an answer keeps its lock, and the server gives up first."""
    one_step = applying.LOCK_WAIT_S + serving.BUSY_MS / 1000
    assert serving.WORK_S + one_step < sending.ANSWER_S
    assert 3 * sending.ANSWER_S + max(sending.PAUSES_S) < STALE_AFTER_S


def test_a_killed_sender_holds_the_others_up_for_a_while_only(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_turn(pc)
    folder = pc.home / sending.OUTBOX_LOCK
    folder.mkdir(parents=True)
    (folder / ".lock").write_text("dead 1 1", encoding="utf-8")
    pc.send(server)
    assert server.contacts == 0
    long_ago = time.time() - STALE_AFTER_S - 1
    os.utime(folder / ".lock", (long_ago, long_ago))
    pc.send(server)
    assert titles(server) == [("Plot", "done")]


def test_a_locked_database_there_means_later(
    pc: PC, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_turn(pc)
    pc.send(server)
    a_turn(pc, 20, title="Two")
    monkeypatch.setattr(serving, "BUSY_MS", 50)
    with closing(sqlite3.connect(server.home / "memory.db")) as other:
        other.execute("BEGIN IMMEDIATE")
        pc.send(server)
        other.execute("ROLLBACK")
    assert pc.stopped() is not None
    pc.send(server)
    assert [title for title, _ in titles(server)] == ["Plot", "Two"]
