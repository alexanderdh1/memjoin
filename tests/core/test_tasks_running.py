"""Which open tasks are running (owner, 2026-11-17): an active, current task with an open span
in a session that isn't forgotten. The card shows the rest as paused, since a task of an
earlier session gets no time in a new one until `task tN continue`."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.marker import TaskStart
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks, running_task_ids

NOW = datetime(2026, 11, 2, 13, tzinfo=UTC)
CWD = "/home/example/plot-app"
NO_COPIES = Path("unused-transcripts")  # starting a task reads no copy


def started(conn: sqlite3.Connection, ext_id: str = "a") -> int:
    clock = FixedClock(NOW)
    sessions = Sessions(conn, clock)
    sessions.start(ext_id, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    sessions.prompt(ext_id, cwd=CWD, transcript_src=None)
    sid = sessions.get(ext_id).id
    task = Tasks(conn, clock, None, NO_COPIES).start(
        TaskStart("CSV export", "feature", 45), session_id=sid
    )
    return task.task.id


def close_spans(conn: sqlite3.Connection, task_id: int) -> None:
    conn.execute("UPDATE task_spans SET ended_at = started_at WHERE task_id = ?", (task_id,))


def test_an_open_span_in_a_live_session_is_running(conn: sqlite3.Connection) -> None:
    task = started(conn)
    assert running_task_ids(conn) == {task}


@pytest.mark.parametrize(
    "case", ["closed spans only", "no span", "forgotten session", "done", "retracted"]
)
def test_what_is_not_running(conn: sqlite3.Connection, case: str) -> None:
    task = started(conn)
    if case == "closed spans only":
        close_spans(conn, task)
    elif case == "no span":
        conn.execute("DELETE FROM task_spans WHERE task_id = ?", (task,))
    elif case == "forgotten session":
        conn.execute("UPDATE sessions SET forgotten_at = '2026-11-02T13:30:00Z'")
    elif case == "done":
        conn.execute(
            "UPDATE tasks SET status = 'done', ended_at = '2026-11-02T13:30:00Z' WHERE id = ?",
            (task,),
        )
    else:
        conn.execute("UPDATE tasks SET record_status = 'retracted' WHERE id = ?", (task,))
    assert running_task_ids(conn) == set()


def test_a_closed_span_and_an_open_one_is_running(conn: sqlite3.Connection) -> None:
    task = started(conn)
    conn.execute(
        "INSERT INTO task_spans (task_id, session_id, started_at, ended_at) "
        "VALUES (?, 1, '2026-11-02T12:00:00Z', '2026-11-02T12:30:00Z')",
        (task,),
    )
    assert running_task_ids(conn) == {task}


def test_an_open_span_in_another_live_session_counts(conn: sqlite3.Connection) -> None:
    task = started(conn, "a")
    Sessions(conn, FixedClock(NOW)).start(
        "b", cwd=CWD, transcript_src=None, source=StartSource.STARTUP
    )
    assert running_task_ids(conn) == {task}
