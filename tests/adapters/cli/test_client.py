"""A PC whose memory is on a server: its hooks fill the outbox, and no command touches the old
database beside it (plan 0015, slice 3)."""

import io
import json
import os
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from made_up_days import data_home
from memjoin.adapters.cli import client, commanding, sending
from memjoin.adapters.cli.hook import timed_main
from memjoin.adapters.cli.main import main
from memjoin.adapters.cli.sending import Link, Unreachable
from memjoin.core.backups import STALE_AFTER_S
from memjoin.core.clock import FixedClock
from memjoin.core.copies import About, install
from memjoin.core.db import connect
from memjoin.core.devices import Devices
from memjoin.core.outbox import Outbox, open_outbox
from memjoin.core.pages import image
from memjoin.core.sync_checks import devices_check, outbox_check

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)
SERVER = '[server]\nhost = "srv-memjoin"\n'


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """After the move: the old database is still there, as a way back."""
    home = data_home(tmp_path / "pc")
    (home / "config.toml").write_text(SERVER, encoding="utf-8")
    return home


@pytest.fixture(autouse=True)
def no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "WAIT_S", 0.0)  # nobody sends here

    def nobody(*args: object, **options: object) -> Link:
        raise Unreachable("x")

    monkeypatch.setattr(client, "ProcessLink", nobody)


def call(
    home: Path, event: str, *args: str, now: datetime = NOW, raw: bytes | None = None, **fields: Any
) -> tuple[str, list[list[str]]]:
    out, jobs = io.StringIO(), list[list[str]]()
    stdin = json.dumps({"session_id": "s1", "cwd": "/code", **fields}).encode()
    code = timed_main(
        [event, *args],
        stdin=stdin if raw is None else raw,
        stdout=out,
        env={"MEMORY_HOME": str(home), "HOME": "/home/example"},
        now=now,
        spawn=jobs.append,
        started=0.0,
        ticks=lambda: 0.005,
    )
    assert code == 0
    return out.getvalue(), jobs


def items(home: Path) -> list[dict[str, Any]]:
    with closing(open_outbox(home, FixedClock(NOW))) as conn:
        return [
            {"seq": i.seq, "at": i.at, "session": i.session, **i.body}
            for i in Outbox(conn, FixedClock(NOW)).waiting()
        ]


def errors(home: Path) -> list[str]:
    log = home / "logs" / "hook-errors.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def cli(home: Path, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        stdin=io.BytesIO(b""),
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=None,
        find_command=lambda name: f"/bin/{name}",
    )
    return code, out.getvalue(), err.getvalue()


def files(home: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in home.iterdir() if p.name.startswith("memory.db")}


# --- the hooks ---


def test_every_hook_fills_the_outbox_and_starts_the_sender(home: Path, tmp_path: Path) -> None:
    before = files(home)
    path = tmp_path / "s1.jsonl"
    path.write_bytes(b'{"a": 1}\nhalf')
    fields: dict[str, Any] = {
        "transcript_path": str(path),
        "prompt": "my secret plan",
        "source": "resume",
    }
    for event in ("SessionStart", "UserPromptSubmit", "Stop", "PreCompact", "SessionEnd"):
        out, jobs = call(home, event, last_assistant_message="a <private>b</private>", **fields)
        assert jobs == [["_send", "-"]]
        assert ("no copy of the memory" in out) is (event == "SessionStart")
    found = [item for item in items(home) if "seen" in item]
    assert [item["seen"]["event"] for item in found] == [
        "SessionStart",
        "UserPromptSubmit",
        "Stop",
        "PreCompact",
        "SessionEnd",
    ]
    first = found[0]
    assert (first["at"], first["session"], first["size"]) == (NOW, "s1", 13)
    assert first["seen"]["user_home"] == "/home/example"
    assert first["seen"]["source"] == "resume"
    assert found[2]["seen"]["message"] == "a <private/>"
    assert b"secret" not in (home / "outbox.db").read_bytes()
    assert errors(home) == []
    assert files(home) == before
    assert (home / "logs" / "hook-times.log").read_text(encoding="utf-8").count("\n") == 5


def test_a_pc_that_never_had_a_database(tmp_path: Path) -> None:
    home = tmp_path / "laptop"
    home.mkdir()
    (home / "config.toml").write_text(SERVER, encoding="utf-8")
    out, _ = call(home, "SessionStart", "/memjoin:consolidate", "0.2.0")
    assert "no copy of the memory on this PC yet" in out  # not "set up memjoin"
    assert len(items(home)) == 2
    assert not (home / "memory.db").exists()
    assert (home / "logs" / "hook-times.log").is_file()
    assert (home / "logs" / "plugin-version").read_text(encoding="utf-8").startswith("0.2.0")


def test_the_pcs_time_zone_goes_along(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    call(home, "Stop")
    local = NOW.astimezone().utcoffset()
    assert local is not None
    assert items(home)[0]["offset_min"] == local.total_seconds() // 60


@pytest.mark.parametrize("src", [None, "gone.jsonl", "a\x00b", "\ud800.jsonl"])
def test_a_transcript_that_isnt_there_yet(home: Path, src: str | None) -> None:
    call(home, "SessionStart", transcript_path=src)
    assert items(home)[0]["size"] is None
    assert errors(home) == []


def test_a_bad_payload_is_one_error_line(home: Path) -> None:
    assert call(home, "Stop", raw=b"not json") == ("", [])
    assert [line.split()[1:] for line in errors(home)] == [["Stop", "outbox", "JSONDecodeError"]]
    assert items(home) == []


def test_a_damaged_config_goes_on_filling_the_outbox(home: Path) -> None:
    """The old database must not get it; without a server's name nothing can be sent."""
    call(home, "SessionStart")
    before = files(home)
    (home / "config.toml").write_text("[server\n", encoding="utf-8")
    assert call(home, "Stop") == ("", [])
    (home / "config.toml").write_text('[server]\nhost = "-oProxyCommand=x"\n', encoding="utf-8")
    assert call(home, "Stop") == ("", [])
    assert len([item for item in items(home) if "seen" in item]) == 3
    assert files(home) == before


def test_without_a_server_everything_is_as_it_was(home: Path) -> None:
    """Also after one was set: taking `[server]` out is the way back."""
    call(home, "SessionStart")
    for text in ("", "[card\n"):
        (home / "config.toml").write_text(text, encoding="utf-8")
        if text:
            (home / "outbox.db").unlink()
        out, jobs = call(home, "SessionStart")
        assert "memjoin" in out
        assert jobs == [["_sweep", "s1"]]


def test_the_senders_job_delivers(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def nobody(command: list[str], **options: Any) -> Link:
        asked.append((command, options))
        raise Unreachable("x")

    monkeypatch.setattr(client, "ProcessLink", nobody)
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    call(home, "Stop")
    call(home, "_send", "-")
    ((command, options),) = asked
    assert command[0] == "/usr/bin/ssh"
    assert "srv-memjoin" in command
    assert options == {"cwd": os.fspath(home), "answer_s": sending.ANSWER_S}
    for job in ("_sweep", "_copy", "_end"):  # the server's
        assert call(home, job, "s1") == ("", [])
    assert errors(home) == []


# --- the commands ---


def test_no_command_uses_the_old_database(home: Path) -> None:
    before = files(home)
    for argv in (
        ["stats"],
        ["forget", "f1", "--yes"],
        ["revert", "r7"],
        ["todo-time", "x", "--json"],
    ):
        assert cli(home, *argv) == (1, "", f"{commanding.NO_CONTACT}\n")
    for refused, instead in {
        ("consolidate", "next"): "run `memjoin consolidate --auto`",
        ("consolidate", "show", "r7"): "run `memjoin consolidate --auto`",
        ("consolidate", "apply"): "run `memjoin consolidate --auto`",
        ("migrate",): "at the first contact",
        ("import",): "before the memory moves",
        ("init",): "nothing to set up",
        ("timer", "install"): "the daily run belongs there",
        ("serve", "--device", "pc"): "can't be one",
    }.items():
        code, out, err = cli(home, *refused)
        assert (code, out) == (1, "")
        assert err.startswith(f"{commanding.ON_SERVER}: ")
        assert instead in err
    assert files(home) == before


def answer(home: Path, seq: int, status: str = "applied", **result: object) -> None:
    with closing(open_outbox(home, FixedClock(NOW))) as conn:
        Outbox(conn, FixedClock(NOW)).answered(seq, status, result)


def contact(home: Path, off: int | None = None, **why: object) -> None:
    with closing(open_outbox(home, FixedClock(NOW))) as conn:
        outbox = Outbox(conn, FixedClock(NOW))
        if off is not None:
            outbox.heard(off)
        if why:
            outbox.stopped(why)


def test_doctor_on_a_pc_is_about_the_outbox(home: Path) -> None:
    code, out, err = cli(home, "doctor")
    assert (code, err) == (0, "")
    assert "ok  outbox: nothing sent yet" in out
    assert "schema" not in out
    call(home, "Stop", raw=b"x")
    assert cli(home, "doctor")[0] == 1
    assert "moved to logs" in cli(home, "doctor", "--clear")[1]
    assert cli(home, "doctor")[0] == 0


@pytest.mark.parametrize(
    ("hours", "why", "ok", "text"),
    [
        (24, {"why": "unreachable"}, True, "the server can't be reached"),
        (25, {"why": "unreachable"}, False, "1 waiting since 2026-12-15T11:00:00Z"),
        (1, {}, True, "last contact never"),
        (1, {"why": "refused", "error": "retired"}, False, "the server refuses (retired)"),
        (
            1,
            {"why": "later", "error": "OSError", "here": True, "seq": 1},
            True,
            "can't be read (OSError) at item 1",
        ),
        (1, {"why": "copy", "error": "OSError"}, False, "couldn't make a new copy (OSError)"),
        (1, {"why": "stuck", "error": "KeyError", "seq": 1}, False, "memjoin outbox skip 1"),
        (1, {"why": "later", "here": True, "seq": 1}, True, "lost for good: memjoin outbox skip 1"),
    ],
)
def test_what_waits_and_why(
    home: Path, hours: int, why: dict[str, Any], ok: bool, text: str
) -> None:
    call(home, "Stop", now=NOW - timedelta(hours=hours))
    contact(home, **why)
    found = outbox_check(home, FixedClock(NOW))
    assert found[0] is ok
    assert text in found[1]


def test_what_the_server_couldnt_store(home: Path) -> None:
    for _ in range(5):
        call(home, "Stop")
    answer(home, 1)
    answer(home, 2, "failed", error="Skipped")
    answer(home, 3, transcript="missing")
    contact(home, off=30)
    assert outbox_check(home, FixedClock(NOW))[0]
    answer(home, 4, "failed", error="KeyError")
    answer(home, 5, errors=[["settle", "ValueError"], ["session", "OtherDevice"]])
    ok, text = outbox_check(home, FixedClock(NOW))
    assert not ok
    assert "failed in the last week: KeyError (1), OtherDevice (1), ValueError (1)" in text
    assert "transcripts that can't be sent on: missing (1)" in text


@pytest.mark.parametrize(("off", "text"), [(31, "31 s behind"), (-31, "31 s ahead")])
def test_a_wrong_clock(home: Path, off: int, text: str) -> None:
    call(home, "Stop")
    answer(home, 1)
    contact(home, off=off)
    ok, found = outbox_check(home, FixedClock(NOW))
    assert not ok
    assert text in found


def test_an_item_is_given_up_by_hand(home: Path) -> None:
    assert cli(home, "outbox", "skip", "1")[0] == 1
    assert not (home / "outbox.db").exists()
    call(home, "Stop")
    assert cli(home, "outbox")[1].startswith("1 waiting since")
    assert cli(home, "outbox", "skip", "2")[0] == 1
    assert cli(home, "outbox", "skip", "1")[0] == 0
    with closing(open_outbox(home, FixedClock(NOW))) as conn:
        assert [i.skip for i in Outbox(conn, FixedClock(NOW)).waiting()] == [True]


def test_the_server_tells_of_each_pc(tmp_path: Path) -> None:
    home = data_home(tmp_path / "server")
    assert cli(home, "outbox")[0] == 1
    with closing(connect(home / "memory.db")) as conn:
        clock = FixedClock(NOW)
        devices = Devices(conn, clock)
        devices.heard("outbox-pc", held=3)
        assert devices_check(conn, clock) == (
            True,
            "laptop: last heard never; pc: last heard 2026-12-16T12:00:00Z, still held 3 then",
        )

        def fail(_: object) -> dict[str, object]:
            raise KeyError("private")

        devices.apply("outbox-laptop", 1, 0, fail)
        ok, text = devices_check(conn, clock)
        assert not ok
        assert "laptop: last heard never, failed in 30 days: KeyError (1)" in text
        assert devices_check(conn, FixedClock(NOW + timedelta(days=31)))[0]
    assert "!!  other PCs: laptop" in cli(home, "doctor")[1]
    with closing(connect(home / "memory.db")) as conn:
        conn.execute("UPDATE devices SET retired_at = heard_at WHERE name = 'pc'")
        assert devices_check(conn, FixedClock(NOW))[1].startswith("laptop: ")
        assert "pc: " not in devices_check(conn, FixedClock(NOW))[1]
        conn.execute("UPDATE devices SET retired_at = '2026-12-16T12:00:00Z'")
    assert "other PCs" not in cli(home, "doctor")[1]  # nor on a machine that is alone


def test_the_job_holds_no_lock_for_longer_than_it_may() -> None:
    assert STALE_AFTER_S > sending.ANSWER_S


def test_doctor_on_the_copy(home: Path, tmp_path: Path) -> None:
    assert "ok  copy: none yet" in cli(home, "doctor")[1]
    call(home, "Stop")
    answer(home, 1)
    contact(home, off=0)  # a contact that ended well brings one, so its file was deleted
    assert "!!  copy: none yet" in cli(home, "doctor")[1]
    with closing(connect(home / "memory.db")) as conn:
        data = image(conn)
    install(home, data, About())
    assert "ok  copy: readable" in cli(home, "doctor")[1]
    with closing(open_outbox(home, FixedClock(NOW))) as conn:
        Outbox(conn, FixedClock(NOW)).heard(0, "pc")
    code, out, _ = cli(home, "doctor")
    assert code == 1
    assert "no new one since the versions differ; update memjoin on this PC" in out
    install(home, data[:60] + (7).to_bytes(4, "big") + data[64:], About())
    out = cli(home, "doctor")[1]
    assert "made for another version of memjoin; update memjoin on this PC" in out
    contact(home, why="copy", error="OSError")
    out = cli(home, "doctor")[1]
    assert (
        "nothing waits, last contact 2026-12-16T12:00:00Z; this PC couldn't make a new copy" in out
    )
