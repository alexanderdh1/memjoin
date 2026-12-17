"""`memjoin consolidate next | apply`, `revert`, `requeue`: what the consolidator agent and the
owner run. Errors are one line on stderr with exit 1; stdout carries only the result."""

import io
import json
import os
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Any

import pytest

from change_lists import with_summaries
from memjoin.adapters.cli.consolidate import NOTHING
from memjoin.adapters.cli.main import main
from memjoin.core import batch
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Provenance, Source
from memjoin.core.queue import LEASE
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"


def cli(
    home: Path, *argv: str, stdin: bytes | IO[bytes] | None = None, now: datetime = NOW
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        stdin=io.BytesIO(stdin) if isinstance(stdin, bytes) else stdin,
        env={"MEMORY_HOME": str(home)},
        now=now,
        cwd="/x",
        git=None,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "memory"
    assert cli(home, "init")[0] == 0
    return home


def prompt(text: str) -> dict[str, object]:
    return {"type": "user", "origin": {"kind": "human"}, "message": {"content": text}}


def answer(text: str = "ok") -> dict[str, object]:
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def session(
    home: Path, ext_id: str = "a", cwd: str = CWD, text: str = "I use R now", copy: bool = True
) -> int:
    """A pending session with a transcript copy in the data dir."""
    conn = connect(home / "memory.db")
    try:
        clock = FixedClock(NOW - timedelta(hours=2))
        Sessions(conn, clock).start(
            ext_id, cwd=cwd, transcript_src=None, source=StartSource.STARTUP
        )
        if copy:
            (home / "transcripts").mkdir(exist_ok=True)
            lines = [prompt(text), answer()]
            data = "".join(json.dumps(line) + "\n" for line in lines)
            (home / "transcripts" / f"{ext_id}.jsonl").write_bytes(data.encode("utf-8"))
        at = format_instant(NOW - timedelta(hours=1))
        conn.execute(
            "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = ?",
            (at, at if copy else None, ext_id),
        )
        return int(
            conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()[0]
        )
    finally:
        conn.close()


def query(home: Path, sql: str, *args: object) -> sqlite3.Row:
    conn = connect(home / "memory.db")
    try:
        row: sqlite3.Row = conn.execute(sql, args).fetchone()
        return row
    finally:
        conn.close()


def status(home: Path, sid: int = 1) -> str:
    return str(query(home, "SELECT status FROM sessions WHERE id = ?", sid)[0])


def change_list(run: object = "r1", *changes: dict[str, Any]) -> bytes:
    if not changes:
        changes = (
            {
                "op": "add_fact",
                "text": "Uses R",
                "category": "tooling",
                "source": "stated",
                "evidence": "said so",
                "ref": "s1#0",
            },
        )
    return json.dumps({"run": run, "changes": with_summaries([1], changes)}).encode("utf-8")


def one_error_line(out: str, err: str) -> str:
    assert out == ""
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1, err
    assert "Traceback" not in err
    return lines[0]


# --- next ---


def test_next_prints_the_batch(home: Path) -> None:
    session(home)
    code, out, err = cli(home, "consolidate", "next")
    assert (code, err) == (0, "")
    assert out.startswith("batch r1 · 1 session")
    assert "I use R now" in out
    assert out.endswith("\n")
    assert not out.endswith("\n\n")
    assert status(home) == "running"


class Unreadable(io.BytesIO):
    """A stdin that never ends, as an agent's open pipe can be."""

    def read(self, size: int | None = -1, /) -> bytes:
        raise AssertionError("stdin was read")


@pytest.mark.parametrize(
    "argv",
    [["consolidate", "next"], ["consolidate", "show", "r1"], ["revert", "r1"], ["requeue", "s1"]],
)
def test_only_apply_reads_stdin(home: Path, argv: list[str]) -> None:
    session(home)
    cli(home, *argv, stdin=Unreadable())  # no AssertionError


def test_stdin_is_not_read_before_the_setup_check(tmp_path: Path) -> None:
    code, _, err = cli(tmp_path / "nowhere", "consolidate", "apply", stdin=Unreadable())
    assert (code, "memjoin init" in err) == (1, True)


def test_apply_reads_at_most_what_core_could_take(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    code, out, err = cli(home, "consolidate", "apply", stdin=b"x" * 800_001)
    assert code == 1
    assert "over 200000 characters" in one_error_line(out, err)


def test_a_busy_database_says_try_again(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    writer = connect(home / "memory.db", busy_timeout_ms=0)
    writer.execute("BEGIN IMMEDIATE")
    try:
        code, out, err = cli(home, "consolidate", "apply", stdin=change_list())
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    assert code == 1
    assert "busy; try again" in one_error_line(out, err)
    assert status(home) == "running"


def test_next_with_nothing_waiting(home: Path) -> None:
    assert cli(home, "consolidate", "next") == (0, NOTHING + "\n", "")


def test_next_does_not_hand_out_running_sessions(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    assert cli(home, "consolidate", "next") == (0, NOTHING + "\n", "")


def test_next_leaves_a_session_without_its_copy_alone(home: Path, tmp_path: Path) -> None:
    """While Claude Code's file exists, the copy is still to come (wave 2, A2.4)."""
    sid = session(home, copy=False)
    live = tmp_path / "live.jsonl"
    live.write_text(json.dumps(prompt("I use R now")) + "\n", encoding="utf-8")
    conn = connect(home / "memory.db")
    try:
        conn.execute("UPDATE sessions SET transcript_src = ? WHERE id = ?", (str(live), sid))
    finally:
        conn.close()
    assert cli(home, "consolidate", "next")[1] == NOTHING + "\n"
    assert status(home, sid) == "pending"


def write_config(home: Path, consolidate: str) -> None:
    (home / "config.toml").write_text(f"[consolidate]\n{consolidate}\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("root", "cwd"),
    [
        ("/home/example/plot-app", "/home/example/plot-app"),
        ("/home/example", "/home/example/plot-app"),
        ("/home/example/", "/home/example/plot-app/src"),
        ("C:/Users/example/Work", "c:\\users\\example\\work\\memjoin"),
    ],
    ids=["same", "parent", "trailing slash", "windows, any case"],
)
def test_next_skips_excluded_sessions(home: Path, root: str, cwd: str) -> None:
    write_config(home, f"exclude = [{json.dumps(root)}]")
    sid = session(home, cwd=cwd)
    assert cli(home, "consolidate", "next") == (0, NOTHING + "\n", "")
    assert status(home, sid) == "skipped"


def test_exclude_matches_whole_folders(home: Path) -> None:
    write_config(home, 'exclude = ["/home/example/plot"]')
    session(home)  # /home/example/plot-app
    assert cli(home, "consolidate", "next")[1].startswith("batch r1")


@pytest.mark.parametrize(
    "line",
    [
        'exclude = "/home/example/plot-app"',
        'exclude = ["/home/example/plot-app", 3]',
        'exclude = [""]',
        'exclude = ["plot-app"]',
        'exclude = ["~/plot-app"]',
    ],
    ids=["text", "number", "empty", "relative", "tilde"],
)
def test_a_bad_exclude_list_refuses_the_next_batch(home: Path, line: str) -> None:
    """It was ignored with a note, so excluded folders got consolidated (wave 2, A6.2; owner,
    2026-11-12: fail closed)."""
    write_config(home, line)
    session(home)
    conn = connect(home / "memory.db")
    queue = conn.execute("SELECT id, status, read_upto FROM sessions").fetchall()
    code, out, err = cli(home, "consolidate", "next")
    assert (code, out) == (1, "")
    assert "consolidate.exclude" in err
    assert "consolidation waits until config.toml is fixed" in err
    assert conn.execute("SELECT count(*) FROM consolidation_runs").fetchone()[0] == 0
    assert conn.execute("SELECT id, status, read_upto FROM sessions").fetchall() == queue


def test_an_unreadable_config_refuses_next_but_not_show(home: Path) -> None:
    session(home)
    assert cli(home, "consolidate", "next")[0] == 0
    write_config(home, 'exclude = ["C:\\Users\\x"]')  # TOML reads `\U` as an escape
    code, _, err = cli(home, "consolidate", "next")
    assert code == 1
    assert "can't be read" in err
    assert cli(home, "consolidate", "show", "r1")[0] == 0  # a batch built before still works


# --- pages: show ---


@pytest.fixture
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "PAGE_CHARS", 600)
    monkeypatch.setattr(batch, "HEAD_RESERVE", 200)


def test_a_big_batch_prints_page_one_and_the_next_command(home: Path) -> None:
    session(home, text="I use R. " + "w" * 25_000)
    code, out, err = cli(home, "consolidate", "next")
    assert (code, err) == (0, "")
    assert out.startswith("batch r1 · 1 session · ")
    assert out.endswith("more: memjoin consolidate show r1 --page 2\n")
    assert len(out) <= batch.PAGE_CHARS


@pytest.mark.usefixtures("small_pages")
@pytest.mark.parametrize("run", ["r1", "1"])
def test_show_prints_a_page(home: Path, run: str) -> None:
    session(home, text="w" * 1500)
    _, first, _ = cli(home, "consolidate", "next")
    code, out, err = cli(home, "consolidate", "show", run, "--page", "2")
    assert (code, err) == (0, "")
    assert out.startswith("batch r1 · page 2 of ")
    assert "s1#0 user: " in out
    assert cli(home, "consolidate", "show", run) == (0, first, "")


@pytest.mark.usefixtures("small_pages")
def test_reading_every_page_shows_the_whole_batch(home: Path) -> None:
    session(home, text="I use R")
    session(home, ext_id="b", text="w" * 1500)
    _, out, _ = cli(home, "consolidate", "next")
    pages = [out]
    while (last := pages[-1].splitlines()[-1]).startswith("more: "):
        argv = last.removeprefix("more: memjoin ").split()
        code, out, err = cli(home, *argv)
        assert (code, err) == (0, "")
        pages.append(out)
    assert pages[-1].endswith("end of batch r1\n")
    text = "".join(pages)
    assert "s1#0 user: I use R" in text
    assert "s2#0 user: " in text


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        (["rx"], "like r7"),
        (["r0"], "like r7"),
        (["r1", "--page", "0"], "page"),
        (["r1", "--page", "x"], "page"),
        (["r1", "--page", "-1"], "page"),
        (["r1", "--page", "9"], "r1 has 1 page"),
        (["r9"], "r9"),
    ],
)
def test_show_errors_are_one_line(home: Path, argv: list[str], says: str) -> None:
    session(home)
    cli(home, "consolidate", "next")
    code, out, err = cli(home, "consolidate", "show", *argv)
    assert code == 1
    assert says in one_error_line(out, err)


def test_show_after_apply_is_refused(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    cli(home, "consolidate", "apply", stdin=change_list())
    code, out, err = cli(home, "consolidate", "show", "r1")
    assert code == 1
    assert "not running" in one_error_line(out, err)


# --- apply ---


def test_apply_reads_the_list_from_stdin(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    code, out, err = cli(home, "consolidate", "apply", stdin=change_list())
    assert (code, err) == (0, "")
    assert out.startswith("run r1 · 1 session · +1 fact")
    assert out.rstrip().endswith("queue: empty\nundo: memjoin revert r1")
    assert query(home, "SELECT text FROM facts")[0] == "Uses R"
    assert status(home) == "done"
    assert "Uses R" in (home / "export" / "facts.md").read_text(encoding="utf-8")


def test_a_bad_list_can_be_fixed_and_applied_again(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    bad = b'{"run": "r1", "changes": [}'
    code, out, err = cli(home, "consolidate", "apply", stdin=bad)
    assert code == 1
    assert "JSON" in one_error_line(out, err)
    assert status(home) == "running"
    assert cli(home, "consolidate", "apply", stdin=change_list())[0] == 0


def test_a_list_without_a_summary_is_refused_and_can_be_fixed(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    empty = json.dumps({"run": "r1", "changes": []}).encode("utf-8")
    code, out, err = cli(home, "consolidate", "apply", stdin=empty)
    assert code == 1
    assert "no valid summary for s1" in one_error_line(out, err)
    assert status(home) == "running"
    assert cli(home, "consolidate", "apply", stdin=change_list())[0] == 0


def test_apply_twice_is_refused(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    cli(home, "consolidate", "apply", stdin=change_list())
    code, out, err = cli(home, "consolidate", "apply", stdin=change_list())
    assert code == 1
    assert "r1" in one_error_line(out, err)


def test_a_late_apply_is_refused_and_next_batches_again(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    late = NOW + LEASE + timedelta(seconds=1)
    code, out, err = cli(home, "consolidate", "apply", stdin=change_list(), now=late)
    assert code == 1
    assert "start a new batch" in one_error_line(out, err)
    _, out, _ = cli(home, "consolidate", "next", now=late)
    assert out.startswith("batch r2")
    assert query(home, "SELECT attempts FROM sessions")[0] == 1


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"[1, 2]",
        b'{"changes": []}',
        b'{"run": true, "changes": []}',
        b'{"run": 1, "changes": []}',
        b'{"run": "r0", "changes": []}',
        b'{"run": "r-1", "changes": []}',
        b'{"run": "r1x", "changes": []}',
        b'{"run": "r' + b"9" * 400 + b'", "changes": []}',
        b'{"run": "r1", "changes": []}\xff',
    ],
    ids=[
        "empty",
        "list",
        "no run",
        "bool",
        "number",
        "r0",
        "negative",
        "trailing",
        "huge",
        "bytes",
    ],
)
def test_apply_needs_a_list_naming_its_run(home: Path, data: bytes) -> None:
    session(home)
    cli(home, "consolidate", "next")
    code, out, err = cli(home, "consolidate", "apply", stdin=data)
    assert code == 1
    one_error_line(out, err)
    assert status(home) == "running"


def test_apply_tolerates_a_byte_order_mark(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    assert cli(home, "consolidate", "apply", stdin=b"\xef\xbb\xbf" + change_list())[0] == 0


def test_apply_of_an_oversized_list_is_one_line(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    data = b'{"run": "r1", "changes": [], "pad": "' + b"x" * 300_000 + b'"}'
    code, out, err = cli(home, "consolidate", "apply", stdin=data)
    assert code == 1
    assert "characters" in one_error_line(out, err)


# --- revert and requeue ---


@pytest.mark.parametrize("ref", ["r1", "1"])
def test_revert(home: Path, ref: str) -> None:
    session(home)
    cli(home, "consolidate", "next")
    cli(home, "consolidate", "apply", stdin=change_list())
    code, out, err = cli(home, "revert", ref)
    assert (code, err) == (0, "")
    assert (
        out
        == "reverted r1 · 1 retracted, 1 summary cleared · s1 on hold until memjoin requeue r1\n"
    )
    code, out, err = cli(home, "revert", ref)
    assert code == 1
    assert "reverted" in one_error_line(out, err)


def test_knowledge_ops_apply_and_revert(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    domain = {"op": "add_domain", "name": "statistics", "ref": "s1#0"}
    evidence = {
        "op": "add_evidence",
        "concept": "t-test",
        "domain": "statistics",
        "kind": "shown",
        "level": "can_apply",
        "note": "ran a t-test unaided",
        "ref": "s1#0",
    }
    code, out, err = cli(home, "consolidate", "apply", stdin=change_list("r1", domain, evidence))
    assert (code, err) == (0, "")
    head = out.splitlines()[0]
    assert "+1 domain, +1 concept, +1 evidence" in head
    assert query(home, "SELECT writer FROM concept_evidence")[0] == "consolidator"
    code, out, err = cli(home, "revert", "r1")
    assert (code, err) == (0, "")
    assert out.startswith("reverted r1 · 3 retracted, 1 summary cleared · ")


def test_a_refused_revert_names_the_records(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    cli(home, "consolidate", "apply", stdin=change_list())
    conn = connect(home / "memory.db")
    conn.execute(  # claimed again: in use (a going session alone may be reverted, slice 6b)
        "UPDATE sessions SET status = 'running', claimed_at = ended_at WHERE id = 1"
    )
    conn.close()
    code, out, err = cli(home, "revert", "r1")
    assert code == 1
    assert "s1" in one_error_line(out, err)


@pytest.mark.parametrize("ref", ["0", "r", " 7", "7.0", "r0", "x", "s1"])
def test_revert_needs_a_run_id(home: Path, ref: str) -> None:
    code, out, err = cli(home, "revert", ref)
    assert code == 1
    assert "like r7" in one_error_line(out, err)


def test_revert_of_a_missing_run(home: Path) -> None:
    code, out, err = cli(home, "revert", "r9")
    assert code == 1
    assert "r9" in one_error_line(out, err)


def test_revert_and_requeue_name_a_session_still_going(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    cli(home, "consolidate", "apply", stdin=change_list())
    conn = connect(home / "memory.db")
    conn.execute("UPDATE sessions SET ended_at = NULL WHERE id = 1")
    conn.close()
    _, out, _ = cli(home, "revert", "r1")
    assert out == (
        "reverted r1 · 1 retracted, 1 summary cleared · s1 on hold until memjoin requeue r1"
        " · still going\n"
    )
    assert cli(home, "requeue", "s1") == (0, "s1 → pending · going\n", "")


def test_requeue_after_revert_batches_the_lines_again(home: Path) -> None:
    session(home)
    cli(home, "consolidate", "next")
    cli(home, "consolidate", "apply", stdin=change_list())
    cli(home, "revert", "r1")
    assert cli(home, "requeue", "s1") == (0, "s1 → pending\n", "")  # ended: no marker
    _, out, _ = cli(home, "consolidate", "next")
    assert out.startswith("batch r2")
    assert "s1#0" in out


@pytest.mark.parametrize("ref", ["s1", "1"])
def test_requeue_refuses_a_done_session(home: Path, ref: str) -> None:
    session(home)
    cli(home, "consolidate", "next")
    cli(home, "consolidate", "apply", stdin=change_list())
    code, out, err = cli(home, "requeue", ref)
    assert code == 1
    assert "done" in one_error_line(out, err)


@pytest.mark.parametrize("ref", ["s0", "sx", "", "s1 ", "S1", "R1", "r0", "r", "r-1", "r03"])
def test_requeue_needs_a_session_or_run_id(home: Path, ref: str) -> None:
    code, out, err = cli(home, "requeue", ref)
    assert code == 1
    assert "like s4 or a run id like r3" in one_error_line(out, err)


def reverted_run(home: Path) -> None:
    """Run r1 over s1 and s2, applied, then reverted: both sessions skipped."""
    session(home)
    session(home, ext_id="b", text="I use Git")
    cli(home, "consolidate", "next")
    changes = {"op": "summary", "session": "s2", "text": "git"}
    cli(
        home,
        "consolidate",
        "apply",
        stdin=change_list("r1", {"op": "summary", "session": "s1", "text": "r"}, changes),
    )
    assert cli(home, "revert", "r1")[0] == 0


def test_requeue_a_whole_run(home: Path) -> None:
    reverted_run(home)
    assert cli(home, "requeue", "r1") == (0, "s1 → pending\ns2 → pending\n", "")


def test_requeue_several_ids_each_in_turn(home: Path) -> None:
    reverted_run(home)
    code, out, err = cli(home, "requeue", "s1", "r9", "s1", "2")
    assert code == 1
    assert out == "s1 → pending\ns2 → pending\n"
    assert err.splitlines() == [
        "no run r9",
        "s1 is pending; only skipped or failed sessions can be requeued",
    ]


def test_requeue_of_a_run_with_nothing_to_requeue(home: Path) -> None:
    reverted_run(home)
    cli(home, "requeue", "r1")
    code, out, err = cli(home, "requeue", "r1")
    assert code == 1
    assert "r1 has no skipped or failed sessions" in one_error_line(out, err)


# --- set-up, schema, usage ---

COMMANDS = [
    ["consolidate", "next"],
    ["consolidate", "show", "r1"],
    ["consolidate", "apply"],
    ["revert", "r1"],
    ["requeue", "s1"],
]


@pytest.mark.parametrize("argv", COMMANDS)
def test_commands_need_a_setup(tmp_path: Path, argv: list[str]) -> None:
    home = tmp_path / "nowhere"
    code, out, err = cli(home, *argv, stdin=b"")
    assert code == 1
    assert "memjoin init" in one_error_line(out, err)
    assert not home.exists()


@pytest.mark.parametrize("argv", COMMANDS)
def test_commands_never_migrate(home: Path, argv: list[str]) -> None:
    conn = connect(home / "memory.db")
    conn.execute("PRAGMA user_version = 1")
    conn.close()
    code, out, err = cli(home, *argv, stdin=b"")
    assert code == 1
    assert "memjoin migrate" in one_error_line(out, err)
    assert query(home, "PRAGMA user_version")[0] == 1


@pytest.mark.parametrize("argv", COMMANDS)
def test_commands_refuse_a_newer_schema(home: Path, argv: list[str]) -> None:
    conn = connect(home / "memory.db")
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    code, out, err = cli(home, *argv, stdin=b"")
    assert code == 1
    assert "newer" in one_error_line(out, err)


@pytest.mark.parametrize("argv", COMMANDS)
def test_a_corrupt_database_is_one_line(tmp_path: Path, argv: list[str]) -> None:
    home = tmp_path / "memory"
    home.mkdir()
    (home / "memory.db").write_bytes(b"not a database" * 100)
    code, out, err = cli(home, *argv, stdin=b"")
    assert code == 1
    assert "can't be used" in one_error_line(out, err)


@pytest.mark.parametrize(
    "argv", [["consolidate"], ["revert"], ["requeue"], ["consolidate", "x"], ["revert", "--x"]]
)
def test_usage_errors(home: Path, argv: list[str]) -> None:
    assert cli(home, *argv)[0] == 2


def test_a_negative_run_is_ours_to_refuse(home: Path) -> None:
    code, out, err = cli(home, "revert", "-1")
    assert code == 1
    assert "like r7" in one_error_line(out, err)


# --- the real process: bytes in, UTF-8 out ---


def test_utf8_through_a_real_process(home: Path) -> None:
    session(home, text="Bor i Århus, kaffe ☕ hver dag")
    env = dict(os.environ, MEMORY_HOME=str(home), PYTHONIOENCODING="cp1252")
    command = [sys.executable, "-m", "memjoin.adapters.cli.main"]
    batch = subprocess.run(
        [*command, "consolidate", "next"], capture_output=True, env=env, check=True, timeout=60
    )
    assert "Bor i Århus, kaffe ☕ hver dag" in batch.stdout.decode("utf-8")
    run_id = batch.stdout.decode("utf-8").split()[1]
    change = {
        "op": "add_fact",
        "text": "Lives in Århus ☕",
        "category": "situation",
        "source": "stated",
        "evidence": "said so",
        "ref": "s1#0",
    }
    data = json.dumps(
        {"run": run_id, "changes": with_summaries([1], [change])}, ensure_ascii=False
    ).encode("utf-8")
    applied = subprocess.run(
        [*command, "consolidate", "apply"], input=data, capture_output=True, env=env, timeout=60
    )
    assert applied.returncode == 0, applied.stderr.decode("utf-8", "replace")
    assert query(home, "SELECT text FROM facts")[0] == "Lives in Århus ☕"


# --- knowledge in the batch (slice 4 cycle 9) ---


def seed_concept(home: Path, name: str, note: str | None = None) -> None:
    conn = connect(home / "memory.db")
    try:
        kn = Knowledge(conn, FixedClock(NOW - timedelta(days=1)))
        said = Provenance(Source.STATED)
        domain = kn.find_or_add_domain("statistics", provenance=said)
        concept = kn.find_or_add_concept(name, domain.id, provenance=said)
        if note is not None:
            kn.add_evidence(
                concept.id,
                "misconception",
                None,
                note=note,
                writer="consolidator",
                provenance=Provenance(Source.OBSERVED),
            )
    finally:
        conn.close()


@pytest.mark.parametrize(("config", "found"), [(None, True), ('languages = ["da"]', False)])
def test_next_searches_with_the_configured_languages(
    home: Path, config: str | None, found: bool
) -> None:
    if config is not None:
        (home / "config.toml").write_bytes(f"[search]{os.linesep}{config}{os.linesep}".encode())
    seed_concept(home, "det")
    session(home, text="det")
    code, out, _ = cli(home, "consolidate", "next")
    assert code == 0
    assert ("c1 statistics: det" in out) is found


def test_a_shown_misconception_resolves_by_its_copied_note(home: Path) -> None:
    seed_concept(home, "t-test", "thinks a p-value is" + chr(10) + "the chance  H0 is true")
    session(home, text="so a p-value is not that, got it")
    _, out, _ = cli(home, "consolidate", "next")
    [line] = [x for x in out.splitlines() if x.startswith("c1 ")]
    note = line.split("open misconception: ", 1)[1]
    assert note == "thinks a p-value is the chance H0 is true"
    change = {
        "op": "resolve_misconception",
        "concept": "t-test",
        "domain": "statistics",
        "misconception": note,
        "evidence": "explained why the belief was wrong",
        "ref": "s1#0",
    }
    code, report, err = cli(home, "consolidate", "apply", stdin=change_list("r1", change))
    assert (code, err) == (0, "")
    assert "rejected" not in report
    assert query(home, "SELECT resolved_at FROM concept_evidence")[0] is not None
