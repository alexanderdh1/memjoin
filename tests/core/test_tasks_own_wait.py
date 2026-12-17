"""A task's wait for Claude's own background work, end to end (owner, 2026-12-15): the hand-back's
line in the transcript marks the prompt that ended the gap, so the gap is Claude's time."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks

T0 = datetime(2026, 11, 5, 9, tzinfo=UTC)
CWD = "/home/example/plot-app"
CSV = TaskStart("CSV export", "feature", 45)
READ = TaskStart("Lesson 4", "reading", 45)
NOTE = "<task-notification>\n<task-id>w1</task-id>\n</task-notification>"


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def user(minutes: float, content: object, seconds: float = 0) -> dict[str, Any]:
    when = at(minutes) + timedelta(seconds=seconds)
    return {"type": "user", "timestamp": when.isoformat(), "message": {"content": content}}


def use(minutes: float, tool_id: str, name: str) -> dict[str, Any]:
    block = {"type": "tool_use", "id": tool_id, "name": name, "input": {}}
    message = {"role": "assistant", "model": "m", "content": [block]}
    return {"type": "assistant", "timestamp": format_instant(at(minutes)), "message": message}


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(at(-60))
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, tmp_path / "transcripts")
        self.path = tmp_path / "live.jsonl"

    def write(self, entries: list[dict[str, Any]], *, spaced: bool = False, pad: int = 0) -> None:
        separators = (", ", ": ") if spaced else (",", ":")
        lines = [json.dumps(e, separators=separators) + "\n" for e in entries]
        with self.path.open("w", encoding="utf-8") as f:
            f.writelines(lines[:1])
            f.writelines(["x" * (1024 * 1024 - 1) + "\n"] * pad)
            f.writelines(lines[1:])

    def now(self, minutes: float) -> None:
        self.clock.advance(at(minutes) - self.clock.now())

    def run(self, start: TaskStart, wait_ends: float = 31) -> sqlite3.Row:
        """Prompt at 0, stop at 4, the next prompt at `wait_ends`, stop and done 1 min later."""
        src = str(self.path)
        self.sessions.start("a", cwd=CWD, transcript_src=src, source=StartSource.STARTUP)
        sid = self.sessions.get("a").id
        for begin, end in ((0, 4), (wait_ends, wait_ends + 1)):
            self.now(begin)
            self.sessions.prompt("a", cwd=CWD, transcript_src=src)
            if begin == 0:
                self.tasks.start(start, session_id=sid, forecast=True)
            self.now(end)
            self.sessions.stop("a", cwd=CWD, transcript_src=src)
        self.tasks.apply(TaskChange(None, "done"), session_id=sid)
        return self.row()

    def row(self) -> sqlite3.Row:
        found: sqlite3.Row = self.conn.execute("SELECT * FROM tasks").fetchone()
        return found


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


@pytest.mark.parametrize("spaced", [False, True])  # the live file, and a copy's JSON
def test_a_wait_a_hand_back_ended_is_claudes_time(w: World, spaced: bool) -> None:
    w.write([user(0, "go"), user(31, NOTE)], spaced=spaced)
    row = w.run(CSV)
    assert row["active_s"] == 32 * 60
    assert w.tasks.parts(row["id"]).claude_s == 32 * 60
    assert w.tasks.recompute_all() == 1
    assert w.row()["active_s"] == 32 * 60


@pytest.mark.parametrize(
    "line",
    [
        user(31, "go on"),
        user(31, '<cross-session-message from="b">hi'),
        user(31, NOTE, seconds=-4),  # another moment's line
        user(31, NOTE, seconds=1),  # the user's prompt came first, the report in its turn
        user(10, NOTE),  # reported mid-gap, the user came at 31
    ],
)
def test_a_wait_the_user_ended_is_cut(w: World, line: dict[str, Any]) -> None:
    w.write([user(0, "go"), line])
    assert w.run(CSV)["active_s"] == (4 + 5 + 1) * 60


@pytest.mark.parametrize("seconds", [-3, 0.9])
def test_the_hand_backs_line_may_be_some_seconds_off(w: World, seconds: float) -> None:
    w.write([user(0, "go"), user(31, NOTE, seconds=seconds)])
    assert w.run(CSV)["active_s"] == 32 * 60


def test_a_reading_task_is_not_given_the_agents_time(w: World) -> None:
    w.write([user(0, "go"), user(31, NOTE)])
    row = w.run(READ)
    assert row["active_s"] == (4 + 5 + 1) * 60
    assert row["alone_s"] == 4 * 60  # the cut's 5 min but its first, as before


def test_without_a_transcript_the_wait_is_cut(w: World) -> None:
    assert w.run(CSV)["active_s"] == (4 + 5 + 1) * 60


def test_a_chat_over_50_mb_keeps_its_waits_and_size(w: World) -> None:
    """Seen live: a chat grew past the old limit, so a recompute counted a 52 min question."""
    answered = user(3.5, [{"type": "tool_result", "tool_use_id": "t1"}])
    answered["permissionDecision"] = {"source": "user_temporary"}
    w.write([user(0, "go"), use(1, "t1", "Bash"), answered], pad=51)
    row = w.run(CSV, wait_ends=5)
    assert row["active_s"] == (6 - 2.5) * 60
    assert w.conn.execute("SELECT tool_calls FROM task_sizes").fetchone()[0] == 1
