"""`memjoin forget` with two PCs and a server (plan 0015, slice 7a): the real hooks and commands."""

import io
import json
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC
from pathlib import Path
from typing import Any

import pytest

from made_up_days import at, data_home, query, reply, stamp, user
from made_up_pc import PC, remember
from made_up_server import Server
from memjoin.adapters.cli import client, commanding, hook, main, sending, serving
from memjoin.adapters.cli.sending import Link
from memjoin.core import forget_flow, forget_here
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.errors import NotYet, StorageError
from memjoin.core.memory import EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import packaged_migrations
from memjoin.core.outbox import Outbox, open_outbox
from memjoin.core.paths import FORGET_LOG
from memjoin.core.sync_checks import devices_check

FACT = "keeps a walrus diary"
WORD = FACT.encode()
CLEAN = "this PC, since then: its copy and what it had sent are clean\n"


class Office:
    """Two PCs and their server; f1 is the fact to forget."""

    def __init__(self, tmp_path: Path) -> None:
        self.home = data_home(tmp_path / "server")
        remember(self.home, FACT, "prefers CSV export")
        self.server = Server(self.home, clock=FixedClock(at(100)))
        self.pcs = {}
        for name in ("desktop", "laptop"):
            (tmp_path / f"of-{name}").mkdir()
            self.pcs[name] = PC(tmp_path / f"of-{name}", self.server)

    def on(self, name: str) -> PC:
        self.server.name = name
        return self.pcs[name]

    def day(self, name: str, ext_id: str, minute: float = 0) -> PC:
        """A session in which the fact came up."""
        pc = self.on(name)
        pc.hook("SessionStart", minute, ext_id)
        pc.hook("UserPromptSubmit", minute + 1, ext_id, prompt="what about my walrus diary?")
        asked, said = user("he keeps a walrus diary", at(minute + 1)), reply("ok", at(minute + 2))
        pc.says(ext_id, {**asked, "uuid": f"{ext_id}-1"}, {**said, "uuid": f"{ext_id}-2"})
        pc.hook("Stop", minute + 2, ext_id, last_assistant_message="noted: keeps a walrus diary")
        return pc

    def ask(self, name: str, kind: str, minute: float, asked: dict[str, Any], session: str) -> int:
        """What Claude's tool leaves in the outbox."""
        with closing(open_outbox(self.on(name).home, FixedClock(at(minute)))) as conn:
            body = {"asked": asked, "offset_min": 0}
            return Outbox(conn, FixedClock(at(minute))).add(at(minute), kind, session, body)

    def forget(
        self,
        name: str,
        *argv: str,
        tty: bool = True,
        answer: bytes = b"y\n",
        minute: float = 100,
    ) -> tuple[int, str, str]:
        pc, out, err = self.on(name), io.StringIO(), io.StringIO()
        code = main.main(
            ["forget", *argv],
            stdout=out,
            stderr=err,
            stdin=io.BytesIO(answer),
            env={"MEMORY_HOME": str(pc.home), "SYSBACKUP_HOME": str(pc.home / "none")},
            now=at(minute),
            cwd="/x",
            git=None,
            find_command=lambda name: f"/bin/{name}",
            tty=tty,
        )
        return code, out.getvalue(), err.getvalue()

    def job(self, minute: float = 200) -> None:
        """The housekeeping that a contact started."""
        env = {"MEMORY_HOME": str(self.home), "SYSBACKUP_HOME": str(self.home / "none")}
        for found in self.server.jobs:
            hook.main(found, stdin=b"", stdout=io.StringIO(), env=env, now=at(minute), spawn=print)
        self.server.jobs.clear()

    def facts(self) -> list[str]:
        return [row[0] for row in query(self.home, "SELECT text FROM facts ORDER BY id")]

    def doctor_line(self) -> str:
        with closing(connect(self.home / "memory.db")) as conn:
            return devices_check(conn, FixedClock(at(120)))[1]

    def doctor(self) -> str:
        out = io.StringIO()
        main.main(
            ["doctor"],
            stdout=out,
            stderr=io.StringIO(),
            env={"MEMORY_HOME": str(self.home), "SYSBACKUP_HOME": str(self.home / "none")},
            now=at(120),
            cwd="/x",
            git=None,
            find_command=lambda name: f"/bin/{name}",
        )
        return out.getvalue()

    def marks(self) -> dict[str, bool]:
        """PC → whether it has said it is clean."""
        rows = query(
            self.home,
            "SELECT name, forgot IS NOT NULL FROM devices "
            "WHERE retired_at IS NULL AND heard_at IS NOT NULL ORDER BY name",
        )
        return {name: bool(clean) for name, clean in rows}


def wish(text: str) -> dict[str, Any]:
    return {"text": text, "category": "interest"}


def where(folder: Path, word: bytes = WORD) -> list[str]:
    """The files that hold the word."""
    files = [path for path in folder.rglob("*") if path.is_file()]
    return sorted(path.name for path in files if word in path.read_bytes().lower())


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Office:
    monkeypatch.setattr(client, "WAIT_S", 0.0)
    monkeypatch.setattr(commanding, "WAIT_S", 0.3)
    found = Office(tmp_path)
    monkeypatch.setattr(client, "connector", lambda *args: found.server.connect)
    return found


def test_nothing_is_left_on_either_pc(office: Office) -> None:
    desktop, laptop = office.day("desktop", "d1"), office.day("laptop", "l1")
    for home in (desktop.home, laptop.home, office.home):
        assert where(home)
    code, out, err = office.forget("desktop", "f1")
    assert (code, err) == (0, "")
    assert out.startswith("  f1 keeps a walrus diary")
    assert "facts: f1 ·" not in out  # the server's own list isn't shown again
    assert "- laptop (last heard 2026-" in out
    assert "what a PC hasn't sent yet comes in as it is" in out
    assert out.endswith(f"done\n{CLEAN}")
    assert office.facts() == ["prefers CSV export"]
    assert where(desktop.home) == []
    assert where(office.home) == []
    assert where(laptop.home) != []
    assert office.marks() == {"desktop": True, "laptop": False}
    held = ", may hold forgotten records until its next contact"
    assert f"desktop: last heard {stamp(at(100))}; laptop" in office.doctor_line()
    assert f"laptop: last heard {stamp(at(100))}{held}; pc" in office.doctor_line()

    office.on("laptop").hook("SessionStart", 110, "l2")
    assert where(laptop.home) == []
    assert office.marks() == {"desktop": True, "laptop": True}
    assert f"laptop: last heard {stamp(at(100))}; pc" in office.doctor_line()
    assert desktop.errors() == laptop.errors() == []
    assert office.forget("desktop", "f2")[1].endswith(CLEAN)  # and the next one


@pytest.mark.parametrize("answer", [b"n\n", b"", b"maybe\n"])
def test_without_a_yes_nothing_is_sent_or_done(office: Office, answer: bytes) -> None:
    pc = office.day("desktop", "d1")
    pc.says("d1", user("a walrus again", at(3)))  # no hook has told of it
    lines = (office.home / "transcripts" / "d1.jsonl").read_bytes()
    code, out, _ = office.forget("desktop", "f1", answer=answer)
    assert code == 1
    assert out.endswith("[y/N] \nnothing forgotten\n")
    assert len(office.facts()) == 2
    assert (office.home / "transcripts" / "d1.jsonl").read_bytes() == lines


def test_outside_a_terminal_ids_only(office: Office) -> None:
    office.day("desktop", "d1")
    code, out, _ = office.forget("desktop", "f1", tty=False)
    assert code == 1
    assert "walrus" not in out
    assert out.startswith("facts: f1 · ")
    assert out.endswith("run again with --yes\n")
    assert len(office.facts()) == 2
    code, out, _ = office.forget("desktop", "f1", "--yes", tty=False)
    assert code == 0
    assert "walrus" not in out
    assert out.endswith(CLEAN)


def test_only_what_was_shown_is_forgotten(office: Office) -> None:
    office.day("desktop", "d1")

    def before(message: dict[str, Any]) -> None:
        if "--yes" in message.get("run", {}).get("argv", []):
            with closing(connect(office.home / "memory.db")) as conn:
                conn.execute("UPDATE facts SET text = 'keeps a walrus and a cat' WHERE id = 1")

    office.server.before = before
    code, _, err = office.forget("desktop", "f1")
    assert code == 1
    assert "changed since they were shown" in err
    assert len(office.facts()) == 2


def test_lines_that_no_hook_has_told_of_are_blanked_too(office: Office) -> None:
    """On one machine `forget` reads the live files for this."""
    pc = office.day("desktop", "d1")
    pc.says("d1", user("she KEEPS a  walrus diary too", at(3)), user("something else", at(3)))
    assert office.forget("desktop", "f1")[0] == 0
    pc.says("d1", user("and now?", at(101)))
    office.on("desktop").hook("Stop", 102, "d1", last_assistant_message="fine")
    copy = (office.home / "transcripts" / "d1.jsonl").read_text(encoding="utf-8")
    assert "walrus diary" not in copy.lower()
    assert "something else" in copy
    assert "and now?" in copy
    assert where(office.home) == []
    assert pc.errors() == []


def test_a_whole_session(office: Office) -> None:
    pc = office.day("desktop", "d1")
    pc.says("d1", user("unsent", at(3)))
    session = query(office.home, "SELECT id FROM sessions WHERE ext_id = 'd1'")[0][0]
    code, out, _ = office.forget("desktop", f"s{session}")
    assert code == 0, out
    assert out.endswith(CLEAN)
    with closing(sqlite3.connect(pc.home / "outbox.db")) as conn:
        assert conn.execute("SELECT count(*) FROM items WHERE session = 'd1'").fetchone()[0] == 0
    assert not (office.home / "transcripts" / "d1.jsonl").exists()


def test_a_forgotten_session_that_goes_on(office: Office) -> None:
    pc = office.day("desktop", "d1")
    session = query(office.home, "SELECT id FROM sessions WHERE ext_id = 'd1'")[0][0]
    assert office.forget("desktop", f"s{session}")[0] == 0
    office.on("desktop").hook("Stop", 110, "d1", last_assistant_message="keeps a walrus diary")
    assert [name for name in where(pc.home) if name.startswith("outbox")] == []
    assert office.marks() == {"desktop": True}


def test_a_failing_clean_up_ends_no_contact(
    office: Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(conn: object) -> bool:
        raise StorageError("couldn't be rewritten")

    pc = office.day("desktop", "d1")
    with monkeypatch.context() as patch:
        patch.setattr(forget_here, "scrub_file", broken)
        assert "may still hold it" in office.forget("desktop", "f1")[1]
        office.on("desktop").hook("SessionStart", 105, "d2")
    assert {status for status, _ in pc.items("hook")} == {"applied"}
    assert office.marks() == {"desktop": False}
    assert query(office.home, "SELECT held FROM devices WHERE name = 'desktop'")[0][0] == 0
    assert pc.errors()
    office.on("desktop").hook("SessionStart", 106, "d3")
    assert office.marks() == {"desktop": True}


def test_a_replay_with_a_gap_in_the_numbers(office: Office, tmp_path: Path) -> None:
    """The `remember` was told and is gone from the outbox; what comes after it still comes."""
    pc = office.day("desktop", "d1")
    backup = back_up(office, tmp_path / "backup")
    seq = office.ask("desktop", "remember", 50, wish("a red kite"), "d1")
    office.on("desktop").deliver()
    with closing(open_outbox(pc.home, FixedClock(at(51)))) as conn:
        Outbox(conn, FixedClock(at(51))).heard_words(seq)
    office.on("desktop").hook("UserPromptSubmit", 52, "d1", prompt="and now?")
    assert office.forget("desktop", "f1")[1].endswith(CLEAN)
    restore(office, backup)
    office.on("desktop").hook("SessionStart", 110, "d2")
    applied = dict(query(office.home, "SELECT seq, status FROM applied"))
    assert seq not in applied
    assert max(applied) > seq > min(applied)
    assert set(applied.values()) == {"applied"}
    assert "a red kite" not in office.facts()  # a limit (decisions, slice 7a)


def test_a_path_of_a_pc_is_no_file_of_the_server(office: Office, tmp_path: Path) -> None:
    """It would be someone else's file there: here it holds a line that another session has too."""
    office.day("desktop", "d1")
    laptop = office.day("laptop", "l1")
    line = {"type": "note", "text": "a line of both"}
    laptop.says("l1", line)
    office.on("laptop").hook("SessionEnd", 5, "l1", reason="exit")
    (tmp_path / "of-desktop" / "d1.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    session = query(office.home, "SELECT id FROM sessions WHERE ext_id = 'd1'")[0][0]
    assert office.forget("laptop", f"s{session}")[0] == 0
    assert "a line of both" in (office.home / "transcripts" / "l1.jsonl").read_text("utf-8")


def test_lines_that_cant_be_stored_stop_it(office: Office, monkeypatch: pytest.MonkeyPatch) -> None:
    def busy(*args: object, **more: object) -> None:
        raise NotYet("the transcripts are in use")

    pc = office.day("desktop", "d1")
    pc.says("d1", user("keeps a walrus diary", at(3)))
    monkeypatch.setattr(serving, "add_lines", busy)
    code, _, err = office.forget("desktop", "f1")
    assert (code, err) == (1, f"{commanding.BUSY}\n")
    assert len(office.facts()) == 2


def test_a_server_that_knows_no_list_isnt_told_of_one(
    office: Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    pc = office.day("desktop", "d1")
    assert office.forget("desktop", "f1")[0] == 0
    real = sending.ask

    def older(link: Link, message: dict[str, Any]) -> dict[str, Any]:
        assert "forgotten" not in message
        answer = real(link, message)
        answer.pop("forgotten", None)
        return answer

    monkeypatch.setattr(sending, "ask", older)
    office.on("desktop").hook("SessionStart", 110, "d2")
    assert {status for status, _ in pc.items("hook")} == {"applied"}


def test_a_copy_in_use_waits_for_the_next_contact(
    office: Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    pc = office.day("desktop", "d1")
    real = Path.unlink

    def in_use(self: Path, missing_ok: bool = False) -> None:  # a hook reads it (Windows)
        if self.name.startswith("copy-") and self.suffix != ".tmp":
            raise PermissionError
        real(self, missing_ok)

    monkeypatch.setattr(Path, "unlink", in_use)
    code, out, _ = office.forget("desktop", "f1")
    assert code == 0
    assert "this PC, since then: may still hold it" in out
    assert office.marks() == {"desktop": False}
    monkeypatch.setattr(Path, "unlink", real)
    office.on("desktop").hook("SessionStart", 105, "d2")
    assert where(pc.home) == []
    assert office.marks() == {"desktop": True}


def test_an_outbox_in_use_waits_for_the_next_contact(office: Office) -> None:
    pc = office.day("desktop", "d1")
    with closing(sqlite3.connect(pc.home / "outbox.db", autocommit=True)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM items").fetchone()
        assert "may still hold it" in office.forget("desktop", "f1")[1]
        assert office.marks() == {"desktop": False}
        reader.execute("COMMIT")
    office.on("desktop").hook("SessionStart", 105, "d2")
    assert where(pc.home) == []
    assert office.marks() == {"desktop": True}


def test_another_version_keeps_its_old_copy_and_is_named(
    office: Office, monkeypatch: pytest.MonkeyPatch
) -> None:
    office.day("laptop", "l1")
    office.day("desktop", "d1")
    assert office.forget("desktop", "f1")[0] == 0
    older = packaged_migrations()[:-1]
    monkeypatch.setattr(sending, "packaged_migrations", lambda: older)
    laptop = office.on("laptop")
    laptop.hook("SessionStart", 105, "l2")
    assert where(laptop.home) != []
    assert office.marks() == {"desktop": True, "laptop": False}


def test_an_answer_claude_waits_for_is_not_lost(office: Office) -> None:
    pc = office.day("desktop", "d1")
    seq = office.ask("desktop", "remember", 99.9, wish(FACT), "d1")
    assert "may still hold it" in office.forget("desktop", "f1")[1]
    with closing(open_outbox(pc.home, FixedClock(at(100)))) as conn:
        assert Outbox(conn, FixedClock(at(100))).answer(seq) is not None
    office.on("desktop").deliver()
    office.server.clock = FixedClock(at(105))
    with closing(open_outbox(pc.home, FixedClock(at(105)))) as conn:
        Outbox(conn, FixedClock(at(105))).heard_words(seq)
    office.on("desktop").hook("SessionStart", 105, "d2")
    with closing(open_outbox(pc.home, FixedClock(at(105)))) as conn:
        assert Outbox(conn, FixedClock(at(105))).answer(seq) is None
    assert office.marks() == {"desktop": True}


def restore(office: Office, backup: Path) -> None:
    for name in ("memory.db-wal", "memory.db-shm"):
        (office.home / name).unlink(missing_ok=True)
    shutil.copy(backup / "memory.db", office.home / "memory.db")
    shutil.rmtree(office.home / "transcripts")
    shutil.copytree(backup / "transcripts", office.home / "transcripts")


def back_up(office: Office, folder: Path) -> Path:
    with closing(connect(office.home / "memory.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copytree(office.home, folder)
    return folder


def test_a_restored_server_forgets_again(office: Office, tmp_path: Path) -> None:
    pc = office.day("desktop", "d1")
    backup = back_up(office, tmp_path / "backup")
    office.ask("desktop", "remember", 50, wish("a walrus named Bo"), "d1")
    pc.says("d1", {**user("number two: keeps a walrus diary", at(51)), "uuid": "d1-3"})
    office.on("desktop").hook(
        "Stop", 52, "d1", last_assistant_message="again: keeps a walrus diary"
    )
    assert office.forget("desktop", "f1")[0] == 0
    restore(office, backup)
    assert "keeps a walrus diary" in office.facts()

    office.server.jobs.clear()
    office.on("desktop").hook("SessionStart", 110, "d2")  # its items are asked for again
    assert office.server.jobs  # at once, not only once a day
    copy = (office.home / "transcripts" / "d1.jsonl").read_text(encoding="utf-8")
    assert "number two" not in copy  # it came again, and was blank on arrival
    office.job()
    assert office.facts() == ["prefers CSV export", "a walrus named Bo"]  # it came again too
    assert where(office.home / "transcripts") == []
    assert {row[0] for row in query(office.home, "SELECT status FROM applied")} == {"applied"}

    remember(office.home, "has a walrus hat for winter")  # a new forget after it reaches the PC too
    office.on("desktop").hook("UserPromptSubmit", 120, "d2", prompt="my walrus hat?")
    hat = b"has a walrus hat for winter"
    assert where(pc.home, hat) != []
    new = query(office.home, "SELECT id FROM facts WHERE text LIKE '%hat%'")[0][0]
    code, out, _ = office.forget("desktop", f"f{new}", minute=130)
    assert (code, out.endswith(CLEAN)) == (0, True), out
    assert where(pc.home, hat) == where(pc.home) == []


def test_what_would_take_more_stays_and_is_named(office: Office, tmp_path: Path) -> None:
    office.day("desktop", "d1")
    with closing(connect(office.home / "memory.db")) as conn:
        memory = Memory(conn, FixedClock(at(0)), UTC)
        stated = Provenance(Source.STATED)
        episode = memory.add_episode(EpisodeKind.PROJECT, "Walrus", path="/w", provenance=stated)
    backup = back_up(office, tmp_path / "backup")
    assert office.forget("desktop", f"e{episode.id}")[0] == 0
    restore(office, backup)
    with closing(connect(office.home / "memory.db")) as conn:
        conn.execute("UPDATE facts SET episode_id = ? WHERE id = 2", (episode.id,))
    office.on("desktop").hook("SessionStart", 110, "d2")
    office.job()
    assert len(office.facts()) == 2
    assert f"here again after a restore: e{episode.id}" in office.doctor()


def test_a_wish_from_before_its_session_was_forgotten(office: Office) -> None:
    office.day("laptop", "l1")
    old = office.ask("laptop", "remember", 60, wish("a red kite"), "l1")
    new = office.ask("laptop", "remember", 150, wish("a blue kite"), "l1")
    session = query(office.home, "SELECT id FROM sessions WHERE ext_id = 'l1'")[0][0]
    office.on("desktop").hook("SessionStart", 90, "d1")
    assert office.forget("desktop", f"s{session}")[0] == 0
    office.server.clock = FixedClock(at(151))
    office.on("laptop").deliver(150.1)
    found = query(office.home, "SELECT seq, result FROM applied ORDER BY seq")
    results = {seq: json.loads(result) for seq, result in found if seq in (old, new)}
    assert results[old] == {"refused": "Forgotten"}
    assert results[new].keys() == {"refs"}
    assert "a blue kite" in office.facts()
    assert "a red kite" not in office.facts()


def test_what_a_pc_had_not_sent_comes_in_as_it_is(office: Office) -> None:
    """A limit, and the report says so."""
    laptop = office.day("laptop", "l1")
    laptop.online = False
    laptop.says("l1", user("he still keeps a walrus diary", at(60)))
    office.on("laptop").hook("Stop", 61, "l1", last_assistant_message="so he keeps a walrus diary")
    office.on("desktop").hook("SessionStart", 90, "d1")
    assert office.forget("desktop", "f1")[0] == 0
    laptop.online = True
    office.on("laptop").hook("SessionStart", 110, "l2")
    assert where(office.home / "transcripts") == ["l1.jsonl"]
    assert where(laptop.home) == []  # sent, so its own text is gone here
    assert office.marks()["laptop"]


def test_finish_and_abort(office: Office, monkeypatch: pytest.MonkeyPatch) -> None:
    pc = office.day("desktop", "d1")
    assert office.forget("desktop", "--finish") == (1, "", "there is no unfinished forget\n")
    assert "no unfinished forget" in office.forget("desktop", "--abort")[2]
    monkeypatch.setattr(forget_flow, "scrub_file", lambda conn: False)
    code, out, _ = office.forget("desktop", "f1")
    assert code == 1
    assert "memjoin forget --finish" in out
    assert "unfinished forget" in office.forget("desktop", "f2")[2]
    monkeypatch.undo()
    monkeypatch.setattr(client, "connector", lambda *args: office.server.connect)
    code, out, _ = office.forget("desktop", "--finish")
    assert (code, out.endswith(CLEAN)) == (0, True)
    assert where(pc.home) == where(office.home) == []


def test_an_old_memory_on_the_pc_is_named(office: Office) -> None:
    pc = office.day("desktop", "d1")
    (pc.home / "memory.db").write_bytes(b"old")
    (pc.home / "backups").mkdir()
    out = office.forget("desktop", "f1")[1]
    assert CLEAN in out
    assert "from before the move is untouched: memory.db, backups in" in out


def test_without_contact(office: Office, monkeypatch: pytest.MonkeyPatch) -> None:
    office.day("desktop", "d1")
    office.server.breaks = {len(office.server.said) + n: "out" for n in range(1, 9)}
    code, out, err = office.forget("desktop", "f1")
    assert (code, out) == (1, "")
    assert err == f"{commanding.NO_CONTACT}\n"
    assert len(office.facts()) == 2


def test_a_refused_one_is_the_servers_word(office: Office) -> None:
    office.day("desktop", "d1")
    for ref, text in (("f99", "no record f99"), ("x", "'x' is not a record id")):
        code, out, err = office.forget("desktop", ref)
        assert (code, out) == (1, "")
        assert err.startswith(text)


def test_a_server_from_before(office: Office) -> None:
    office.day("desktop", "d1")
    office.server.knows_commands = False
    code, out, err = office.forget("desktop", "f1")
    assert (code, out, err) == (1, "", f"{commanding.TOO_OLD}\n")
    assert len(office.facts()) == 2


def test_a_pc_from_before(office: Office) -> None:
    """It never says what it has cleaned, so it stays named."""

    def before(message: dict[str, Any]) -> None:
        message.pop("forgot", None)

    office.server.before = before
    office.day("desktop", "d1")
    out = office.forget("desktop", "f1")[1]
    assert "- desktop (last heard" in out
    assert office.marks() == {"desktop": False}


@pytest.mark.parametrize("told", [7, {}, {"records": [1], "entries": []}, {"records": ["u" * 101]}])
def test_an_odd_list_is_refused(office: Office, told: object) -> None:
    pc = office.day("desktop", "d1")
    assert office.forget("desktop", "f1")[0] == 0
    remember(office.home, "x" * 9)
    with closing(connect(office.home / "memory.db")) as conn:
        conn.execute("DELETE FROM forgotten")

    def before(message: dict[str, Any]) -> None:
        if "forgotten" in message:
            message["forgotten"] = told

    office.server.before = before
    office.on("desktop").hook("SessionStart", 110, "d2")
    with closing(open_outbox(pc.home, FixedClock(at(110)))) as conn:
        stopped = Outbox(conn, FixedClock(at(110))).contact().stopped
    assert stopped == {"why": "refused", "error": "message"}
    assert query(office.home, "SELECT * FROM forgotten") == []


def test_the_log_has_no_text(office: Office) -> None:
    office.day("desktop", "d1")
    office.forget("desktop", "f1")
    assert "forgotten fact" in (office.home / FORGET_LOG).read_text(encoding="utf-8")
    applied = json.dumps(query(office.home, "SELECT result FROM applied"))
    assert "walrus" not in applied
