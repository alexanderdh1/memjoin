"""The two halves of a hook (plan 0015, slice 1): `recording` stores what was seen from plain
data, `showing` only reads. The hook's own behaviour is tested in `test_hook.py`."""

import io
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli import hook, recording
from memjoin.adapters.cli.places import clear_notices
from memjoin.adapters.cli.recording import Seen, record, record_shown, see
from memjoin.adapters.cli.showing import show_card, show_push
from memjoin.core.clock import FixedClock
from memjoin.core.config import Config
from memjoin.core.db import connect
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import refused_end_file, refused_mode_file, untimed_turn_file
from memjoin.core.sessions import StartSource

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
CWD = "/home/example/code/plot-app"  # directly in the home folder a mode is refused
USER = "/home/example"
PROMPT = "does the walrus swim zqxj"


def data_home(tmp_path: Path, name: str) -> Path:
    home = tmp_path / name
    home.mkdir()
    with closing(connect(home / "memory.db")) as conn:
        migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
        Memory(conn, FixedClock(NOW), None).add_fact(
            "keeps a walrus diary",
            category=Category.OTHER,
            confidence=0.9,
            provenance=Provenance(Source.STATED),
        )
    return home


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return data_home(tmp_path, "memory")


def day(tmp_path: Path) -> list[tuple[int, str, dict[str, Any]]]:
    """(minute, event, payload): a session with a task, a mode switch and a refused end."""
    src = tmp_path / "s1.jsonl"
    src.write_text(json.dumps({"type": "user", "message": {"content": "hi"}}) + "\n", "utf-8")
    base = {"session_id": "s1", "cwd": CWD, "transcript_path": str(src)}
    steps: list[tuple[int, str, dict[str, Any]]] = [
        (0, "SessionStart", {"source": "startup", "model": "claude-x"}),
        (1, "UserPromptSubmit", {"prompt": PROMPT}),
        (4, "Stop", {"last_assistant_message": 'Hi.\nmemjoin: task+ "Plot" feature 20m'}),
        (5, "UserPromptSubmit", {"prompt": "go on"}),
        (9, "Stop", {"last_assistant_message": "Ok.\nmemjoin: task done · mode build"}),
        (10, "UserPromptSubmit", {"prompt": "and?"}),
        (11, "Stop", {"last_assistant_message": "Ok.\nmemjoin: task done"}),  # refused
        (12, "PreCompact", {}),
        (13, "StopFailure", {"last_assistant_message": "API error", "agent_id": "a1"}),
        (14, "StopFailure", {"last_assistant_message": "memjoin: mode learn"}),
        (15, "SessionEnd", {"reason": "exit"}),
    ]
    return [(minute, event, {**base, **extra}) for minute, event, extra in steps]


def at(minute: int) -> datetime:
    return NOW + timedelta(minutes=minute)


def rows(home: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Every table's rows without uuids (made at write time) and the injection log."""
    found = {}
    with closing(connect(home / "memory.db")) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE '%fts%' "
            "AND name NOT IN ('injection_log', 'sqlite_sequence')"
        ).fetchall()
        for (table,) in tables:
            columns = [c[1] for c in conn.execute(f"PRAGMA table_info({table})")]
            kept = ", ".join(c for c in columns if c != "uuid")
            found[table] = [tuple(r) for r in conn.execute(f"SELECT {kept} FROM {table}")]
    return found


def files(home: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(home)): p.read_bytes()
        for p in sorted(home.rglob("*"))
        if p.is_file() and not p.name.startswith("memory.db")
    }


def replay(home: Path, steps: list[tuple[int, Seen]]) -> list[list[list[str]]]:
    jobs = []
    for minute, seen in steps:
        with closing(connect(home / "memory.db")) as conn:
            jobs.append(record(seen, conn, home, FixedClock(at(minute)), None))
    return jobs


def test_recording_alone_stores_what_the_whole_hook_stores(tmp_path: Path) -> None:
    """So the card and the push add nothing but their log, and a server that gets only `Seen`
    ends with the same rows, files and jobs."""
    whole, apart = data_home(tmp_path, "whole"), data_home(tmp_path, "apart")
    for home in (whole, apart):  # look-up mode's own file isn't recording's
        (home / "config.toml").write_text('[memory]\ndelivery = "push"\n', encoding="utf-8")
    steps = day(tmp_path)
    spawned: list[list[str]] = []
    jobs: list[list[str]] = []
    told: list[bool] = []
    for minute, event, payload in steps:
        hook.main(
            [event],
            stdin=json.dumps(payload).encode(),
            stdout=io.StringIO(),
            env={"MEMORY_HOME": str(whole), "HOME": USER},
            now=at(minute),
            spawn=spawned.append,
        )
        told.append(refused_end_file(whole, 1).is_file())
        [asked] = replay(apart, [(minute, see(event, payload, USER))])
        jobs += asked
        assert rows(whole) == rows(apart), event
        if event == "UserPromptSubmit":  # the push told its notices: showing's part
            clear_notices(apart, 1)
        assert files(whole) == files(apart), event
    assert spawned == jobs
    assert told[6]  # the refused end of minute 11
    assert not told[-1]  # the session has ended
    # the day did what it is here to test
    assert [r[0] for r in _query(whole, "SELECT status FROM tasks")] == ["done"]
    mode = "SELECT text FROM facts WHERE key = 'learning.mode'"
    assert _query(whole, mode) == [("build",)]
    assert _query(whole, "SELECT count(*) FROM injection_log")[0][0] >= 2
    assert _query(apart, "SELECT count(*) FROM injection_log")[0][0] == 0


def _query(home: Path, sql: str) -> list[tuple[Any, ...]]:
    with closing(connect(home / "memory.db")) as conn:
        return [tuple(r) for r in conn.execute(sql)]


def test_seen_survives_json_and_never_holds_the_prompt(tmp_path: Path) -> None:
    for _, event, payload in day(tmp_path):
        seen = see(event, payload, USER)
        sent = json.loads(json.dumps(asdict(seen)))
        assert Seen(**{**sent, "source": StartSource(sent["source"])}) == seen
        assert "zqxj" not in json.dumps(sent)


@pytest.mark.parametrize(
    ("event", "payload", "field", "expected"),
    [
        ("UserPromptSubmit", {"prompt": "<task-notification>\n<x>"}, "hand_back", True),
        ("UserPromptSubmit", {"prompt": "hello"}, "hand_back", False),
        ("UserPromptSubmit", {"prompt": 7}, "hand_back", False),
        ("UserPromptSubmit", {}, "hand_back", False),
        ("SessionStart", {"source": "compact"}, "source", StartSource.COMPACT),
        ("SessionStart", {"source": "brand-new"}, "source", StartSource.STARTUP),
        ("SessionStart", {"model": ["x"]}, "model", None),
        ("Stop", {"last_assistant_message": "Done."}, "message", "Done."),
        ("Stop", {"last_assistant_message": 3}, "message", None),
        ("StopFailure", {"last_assistant_message": "API error"}, "message", None),
        ("StopFailure", {"agent_id": "a1"}, "subagent", True),
        ("StopFailure", {"agent_id": ""}, "subagent", False),
        ("SessionEnd", {"reason": "clear"}, "reason", "clear"),
        ("SessionEnd", {"reason": ""}, "reason", "other"),
        ("SessionEnd", {"reason": None}, "reason", "other"),
        ("Stop", {"cwd": 5}, "cwd", ""),
        ("Stop", {"transcript_path": ""}, "transcript_src", None),
    ],
)
def test_see_takes_each_field_or_its_fallback(
    event: str, payload: dict[str, Any], field: str, expected: object
) -> None:
    assert getattr(see(event, {"session_id": "s1", **payload}, None), field) == expected


def test_a_subagents_failure_records_nothing(home: Path) -> None:
    before = rows(home), files(home)
    assert replay(home, [(0, Seen("StopFailure", "s1", subagent=True))]) == [[]]
    assert (rows(home), files(home)) == before


def test_a_forgotten_session_stores_no_task_and_asks_for_no_job(home: Path) -> None:
    replay(home, [(0, Seen("SessionStart", "s1", CWD))])
    with closing(connect(home / "memory.db")) as conn, conn:
        conn.execute("UPDATE sessions SET forgotten_at = '2026-11-01T12:01:00Z'")
    before = files(home)
    stop = Seen("Stop", "s1", CWD, message='x\nmemjoin: task+ "Plot" feature 20m · mode build')
    assert replay(home, [(2, stop)]) == [[]]
    assert _query(home, "SELECT count(*) FROM tasks") == [(0,)]
    assert files(home) == before  # no sweep stamp, no marker log


def test_an_unknown_event_is_refused(home: Path) -> None:
    with pytest.raises(ValueError, match="unknown hook event"):
        replay(home, [(0, Seen("Nope", "s1"))])


def test_showing_writes_nothing(home: Path) -> None:
    """On a PC it reads a copy of the database: a write would be lost, or fail."""
    replay(
        home,
        [
            (0, Seen("SessionStart", "s1", CWD)),
            (1, Seen("UserPromptSubmit", "s1", CWD)),
            (2, Seen("Stop", "s1", CWD, message='x\nmemjoin: task+ "Plot" feature 20m')),
        ],
    )
    notices = (refused_end_file(home, 1), refused_mode_file(home, 1), untimed_turn_file(home, 1))
    for notice in notices:
        notice.parent.mkdir(exist_ok=True)
        notice.write_bytes(b"")
    before = files(home)
    clock = FixedClock(at(3))
    with closing(connect(home / "memory.db")) as conn:
        conn.execute("PRAGMA query_only = ON")
        card = show_card(conn, clock, None, Config(), cwd=CWD, hook_errors=2)
        push = show_push(PROMPT, "s1", conn, home, clock, None, Config())
        with pytest.raises(sqlite3.OperationalError, match="readonly"):  # the check can fail
            record_shown(card, "s1", conn, clock)
    assert "Plot" in card.text
    assert push is not None
    assert "walrus" in push.text
    assert set(push.notices) == set(notices)  # told, and left for the caller to clear
    assert files(home) == before


def test_an_empty_push_is_nothing_to_log(home: Path) -> None:
    replay(home, [(0, Seen("SessionStart", "s1", CWD))])
    with closing(connect(home / "memory.db")) as conn:
        for prompt in ("qqq", "", None, 7):
            clock = FixedClock(at(1))
            assert show_push(prompt, "s1", conn, home, clock, None, Config()) is None


def test_a_push_that_cant_be_logged_is_not_shown_and_keeps_its_notice(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay(home, [(0, Seen("SessionStart", "s1", CWD))])
    notice = refused_end_file(home, 1)
    notice.parent.mkdir(exist_ok=True)
    notice.write_bytes(b"")

    def broken(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(recording, "record_injection", broken)
    out = io.StringIO()
    body = {"session_id": "s1", "cwd": CWD, "prompt": PROMPT}
    env = {"MEMORY_HOME": str(home)}
    stdin = json.dumps(body).encode()
    hook.main(["UserPromptSubmit"], stdin=stdin, stdout=out, env=env, now=at(1), spawn=print)
    assert out.getvalue() == ""
    assert notice.is_file()
    errors = (home / "logs" / "hook-errors.log").read_text(encoding="utf-8")
    assert errors.split()[1:] == ["UserPromptSubmit", "push", "OperationalError"]
