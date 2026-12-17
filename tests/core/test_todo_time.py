"""Measured time per linked to-do, for `tasks` (coordinator notice, item 1; owner D-024)."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.marker import TaskStart
from memjoin.core.memory import Provenance, Source
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks, todo_time

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
STATED = Provenance(Source.STATED)
TODO = "0f0e0d0c-0b0a-4090-8080-706050403020"
OTHER = "1a2b3c4d-5e6f-4a1b-8c2d-3e4f5a6b7c8d"


class World:
    def __init__(self, conn: sqlite3.Connection, tmp_path: Path) -> None:
        self.conn = conn
        self.clock = FixedClock(T0)
        self.sessions = Sessions(conn, self.clock)
        self.tasks = Tasks(conn, self.clock, None, tmp_path / "transcripts")
        self.sid = self.sessions.start(
            "a", cwd=CWD, transcript_src=None, source=StartSource.STARTUP
        ).id

    def at(self, minutes: float) -> None:
        self.clock.advance(T0 + timedelta(minutes=minutes) - self.clock.now())

    def turn(self, start: float, stop: float) -> None:
        self.at(start)
        self.sessions.prompt("a", cwd=CWD, transcript_src=None)
        self.at(stop)
        self.sessions.stop("a", cwd=CWD, transcript_src=None)

    def task(self, title: str, kind: str = "feature", todo: str | None = TODO) -> int:
        task_id = self.tasks.start(TaskStart(title, kind, 30), session_id=self.sid).task.id
        if todo is not None:
            self.tasks.link(task_id, todo, provenance=STATED)
        return task_id


@pytest.fixture
def w(conn: sqlite3.Connection, tmp_path: Path) -> World:
    return World(conn, tmp_path)


def test_an_unknown_todo_has_no_tasks(w: World) -> None:
    [found] = todo_time(w.conn, w.clock, None, [OTHER])
    assert (found.todo, found.active_s, found.open, found.tasks) == (OTHER, 0, False, ())


def test_the_time_of_every_linked_task_adds_up(w: World) -> None:
    w.turn(0, 1)
    a = w.task("CSV export")
    w.turn(2, 22)
    w.tasks.finish(a, provenance=STATED)
    b = w.task("Read the spec", kind="reading")
    w.turn(30, 40)
    w.tasks.finish(b, provenance=STATED)
    w.task("Unrelated", todo=None)
    w.turn(41, 50)
    [found] = todo_time(w.conn, w.clock, None, [TODO])
    assert [(t.kind, t.pace, t.status) for t in found.tasks] == [
        ("feature", "claude", "done"),
        ("reading", "user", "done"),
    ]
    assert found.active_s == sum(t.active_s for t in found.tasks) > 0
    assert found.open is False


def test_an_open_tasks_time_is_counted_up_to_now(w: World) -> None:
    w.turn(0, 1)
    a = w.task("CSV export")
    w.turn(2, 12)  # no change since: the stored cache lags
    stored = w.conn.execute("SELECT active_s FROM tasks WHERE id = ?", (a,)).fetchone()[0]
    w.turn(13, 33)
    [found] = todo_time(w.conn, w.clock, None, [TODO])
    assert found.open is True
    assert found.active_s > stored
    assert w.conn.execute("SELECT active_s FROM tasks WHERE id = ?", (a,)).fetchone()[0] == stored


def test_a_retracted_task_is_left_out(w: World) -> None:
    w.turn(0, 1)
    a = w.task("Not a task")
    w.tasks.retract(a, provenance=STATED, reason="not a task")
    [found] = todo_time(w.conn, w.clock, None, [TODO])
    assert found.tasks == ()


def test_uuids_are_trimmed_and_lowercased_and_kept_in_order(w: World) -> None:
    w.turn(0, 1)
    w.task("CSV export")
    found = todo_time(w.conn, w.clock, None, [f" {TODO.upper()} ", OTHER])
    assert [(f.todo, len(f.tasks)) for f in found] == [(TODO, 1), (OTHER, 0)]


def test_a_dropped_task_counts_with_its_status(w: World) -> None:
    w.turn(0, 1)
    a = w.task("CSV export")
    w.turn(2, 12)
    w.conn.execute(
        "UPDATE tasks SET status = 'dropped', active_s = 600, ended_at = started_at WHERE id = ?",
        (a,),
    )
    [found] = todo_time(w.conn, w.clock, None, [TODO])
    assert [(t.status, t.active_s) for t in found.tasks] == [("dropped", 600)]
    assert (found.active_s, found.open) == (600, False)


def test_a_turn_still_running_counts_once_it_ends(w: World) -> None:
    """The time model counts a trailing turn only once something bounds it (active_time)."""
    w.turn(0, 1)
    w.task("CSV export")
    w.at(2)
    w.sessions.prompt("a", cwd=CWD, transcript_src=None)  # no Stop yet
    w.at(7)
    [running] = todo_time(w.conn, w.clock, None, [TODO])
    w.sessions.stop("a", cwd=CWD, transcript_src=None)
    [stopped] = todo_time(w.conn, w.clock, None, [TODO])
    assert stopped.active_s - running.active_s == 5 * 60
