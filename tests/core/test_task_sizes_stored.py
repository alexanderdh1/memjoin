"""A finished task's size is stored (phase 4 cycle 12d)."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.memory import Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.task_size import Size
from memjoin.core.tasks import MAX_TRANSCRIPT, Tasks
from memjoin.core.transcripts import copy_path

T0 = datetime(2026, 11, 10, 9, tzinfo=UTC)
CWD = "/home/example/plot-app"
STATED = Provenance(Source.STATED)
_ids = iter(range(1, 100000))


def tool(minute: float, name: str, tool_input: dict[str, Any] | None = None) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "timestamp": (T0 + timedelta(minutes=minute)).isoformat(),
            "message": {
                "model": "claude-example",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"toolu_{next(_ids)}",
                        "name": name,
                        "input": tool_input or {},
                    }
                ],
            },
        }
    )


def wrote(minute: float, path: str, lines: int) -> str:
    return tool(minute, "Write", {"file_path": path, "content": "x\n" * lines})


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(T0)
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.copies = tmp_path / "transcripts"
        self.copies.mkdir()
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, self.copies)

    def at(self, minutes: float) -> None:
        self.clock.advance(T0 + timedelta(minutes=minutes) - self.clock.now())

    def live(self, ext_id: str, *lines: str) -> Path:
        path = self.tmp / f"live-{ext_id}.jsonl"
        path.write_bytes(("".join(f"{x}\n" for x in lines)).encode("utf-8"))
        return path

    def session(self, ext_id: str = "a", path: Path | None = None) -> int:
        session = self.sessions.start(
            ext_id,
            cwd=CWD,
            transcript_src=str(path) if path else None,
            source=StartSource.STARTUP,
            model=None,
        )
        return session.id

    def prompt(self, minutes: float, ext_id: str = "a") -> None:
        self.at(minutes)
        self.sessions.prompt(ext_id, cwd=CWD, transcript_src=None)

    def begin(self, sid: int, **kw: Any) -> int:
        self.prompt(0)
        return self.tasks.start(
            TaskStart("CSV export", "feature", 45, **kw), session_id=sid
        ).task.id

    def done(self, task_id: int, sid: int, minutes: float = 10) -> None:
        self.at(minutes)
        self.tasks.apply(TaskChange(task_id, "done"), session_id=sid)

    def size(self, task_id: int) -> Size | None:
        row = self.conn.execute(
            "SELECT files, lines, tool_calls, turns FROM task_sizes WHERE task_id = ?", (task_id,)
        ).fetchone()
        return None if row is None else Size(*row)

    def status(self, task_id: int) -> str:
        return self.tasks.task(task_id).status

    def mark_copied(self, sid: int) -> Path:
        self.conn.execute(
            "UPDATE sessions SET copied_at = ? WHERE id = ?", (format_instant(T0), sid)
        )
        ext = self.conn.execute("SELECT ext_id FROM sessions WHERE id = ?", (sid,)).fetchone()[0]
        return copy_path(self.copies, ext)


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


BASIC = (
    wrote(1, "/w/a.py", 3),
    tool(2, "Edit", {"file_path": "/w/b.py", "old_string": "a\nb", "new_string": "a\nB"}),
    tool(3, "Read", {"file_path": "/w/c.py"}),
)


def test_a_finished_task_stores_its_size(w: World) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    task = w.begin(sid)
    w.done(task, sid)
    assert w.size(task) == Size(2, 5, 3, 1)


@pytest.mark.parametrize(
    "start",
    [
        TaskStart("Own pace", "feature", 45, pace="user"),
        TaskStart("A chapter", "reading", 45),
    ],
)
def test_the_users_pace_stores_no_size(w: World, start: TaskStart) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    w.prompt(0)
    task = w.tasks.start(start, session_id=sid).task.id
    w.done(task, sid)
    assert w.status(task) == "done"
    assert w.size(task) is None


def test_a_dropped_task_stores_no_size(w: World) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    task = w.begin(sid)
    w.at(10)
    w.tasks.apply(TaskChange(task, "dropped"), session_id=sid)
    assert w.size(task) is None


def test_finishing_through_fix_stores_too(w: World) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    task = w.begin(sid)
    w.at(10)
    w.tasks.finish(task, provenance=STATED)
    assert w.size(task) == Size(2, 5, 3, 1)


def test_a_later_finish_replaces_it_with_the_whole_task(w: World) -> None:
    path = w.live("a", wrote(1, "/w/a.py", 3))
    sid = w.session(path=path)
    task = w.begin(sid)
    w.done(task, sid)
    assert w.size(task) == Size(1, 3, 1, 1)
    w.prompt(20)
    w.tasks.apply(TaskChange(task, "continue"), session_id=sid)
    w.live("a", wrote(1, "/w/a.py", 3), wrote(21, "/w/b.py", 7))
    w.done(task, sid, 30)
    assert w.size(task) == Size(2, 10, 2, 2)
    assert w.conn.execute("SELECT count(*) FROM task_sizes").fetchone()[0] == 1


def test_reopened_and_dropped_keeps_the_row_but_is_no_sample(w: World) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    task = w.begin(sid)
    w.done(task, sid)
    w.prompt(20)
    w.tasks.apply(TaskChange(task, "continue"), session_id=sid)
    w.at(30)
    w.tasks.apply(TaskChange(task, "dropped"), session_id=sid)
    assert w.size(task) == Size(2, 5, 3, 1)
    assert w.status(task) == "dropped"


def test_a_retracted_task_keeps_its_row(w: World) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    task = w.begin(sid)
    w.done(task, sid)
    w.tasks.retract(task, reason="not a task", provenance=STATED)
    assert w.size(task) == Size(2, 5, 3, 1)


def test_two_sessions_add_up_and_a_shared_file_counts_once(w: World) -> None:
    first = w.session("a", w.live("a", wrote(1, "C:\\w\\a.py", 2)))
    task = w.begin(first)
    w.at(5)
    second = w.session("b", w.live("b", wrote(6, "c:/w/a.py", 3), wrote(7, "/w/b.py", 4)))
    w.at(5)
    w.sessions.prompt("b", cwd=CWD, transcript_src=None)
    w.tasks.apply(TaskChange(task, "continue"), session_id=second)
    w.at(10)
    w.tasks.apply(TaskChange(task, "done"), session_id=second)
    assert w.size(task) == Size(2, 9, 3, 2)


def test_a_tool_use_outside_the_tasks_spans_does_not_count(w: World) -> None:
    sid = w.session(path=w.live("a", wrote(-5, "/w/x.py", 9), *BASIC, wrote(50, "/w/y.py", 9)))
    task = w.begin(sid)
    w.done(task, sid)
    assert w.size(task) == Size(2, 5, 3, 1)


def test_a_gap_between_two_spans_does_not_count(w: World) -> None:
    lines = [wrote(1, "/w/a.py", 1), wrote(15, "/w/gap.py", 9), wrote(21, "/w/b.py", 2)]
    sid = w.session(path=w.live("a", *lines))
    task = w.begin(sid)
    w.done(task, sid)
    w.prompt(20)
    w.tasks.apply(TaskChange(task, "continue"), session_id=sid)
    w.done(task, sid, 30)
    assert w.size(task) == Size(2, 3, 2, 2)


# --- which transcript ---


def test_the_live_transcript_wins_over_an_older_copy(w: World) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    w.mark_copied(sid).write_bytes(f"{wrote(1, '/w/old.py', 1)}\n".encode())
    task = w.begin(sid)
    w.done(task, sid)
    assert w.size(task) == Size(2, 5, 3, 1)


def test_a_shorter_live_transcript_is_still_the_one_read(w: World) -> None:
    """Live if readable, else the copy: never whichever is larger."""
    sid = w.session(path=w.live("a", wrote(1, "/w/a.py", 1)))
    w.mark_copied(sid).write_bytes(("".join(f"{x}\n" for x in BASIC)).encode("utf-8"))
    task = w.begin(sid)
    w.done(task, sid)
    assert w.size(task) == Size(1, 1, 1, 1)


def test_the_copy_is_read_when_the_live_file_is_gone(w: World) -> None:
    path = w.live("a", wrote(1, "/w/a.py", 1))
    sid = w.session(path=path)
    w.mark_copied(sid).write_bytes(("".join(f"{x}\n" for x in BASIC)).encode("utf-8"))
    path.unlink()
    task = w.begin(sid)
    w.done(task, sid)
    assert w.size(task) == Size(2, 5, 3, 1)


# --- unknown is not zero ---


def test_a_transcript_without_tool_uses_is_a_real_zero(w: World) -> None:
    sid = w.session(path=w.live("a", '{"type": "user"}'))
    task = w.begin(sid)
    w.done(task, sid)
    assert w.size(task) == Size(0, 0, 0, 1)


def test_bad_lines_are_skipped_not_fatal(w: World) -> None:
    sid = w.session(path=w.live("a", "not json", "", '{"tool_oops', *BASIC))
    task = w.begin(sid)
    w.done(task, sid)
    assert w.size(task) == Size(2, 5, 3, 1)


def test_no_transcript_at_all_stores_nothing(w: World) -> None:
    sid = w.session()
    task = w.begin(sid)
    w.done(task, sid)
    assert w.status(task) == "done"
    assert w.size(task) is None


def test_a_missing_file_or_a_folder_stores_nothing(w: World) -> None:
    gone = w.session("a", w.tmp / "gone.jsonl")
    task = w.begin(gone)
    w.done(task, gone)
    assert w.size(task) is None
    folder = w.tmp / "a-folder"
    folder.mkdir()
    other = w.session("b", folder)
    w.at(20)
    w.sessions.prompt("b", cwd=CWD, transcript_src=None)
    second = w.tasks.start(TaskStart("Other", "feature", 45), session_id=other).task.id
    w.done(second, other, 30)
    assert w.size(second) is None


def test_a_transcript_too_big_stores_nothing(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    monkeypatch.setattr("memjoin.core.tasks.MAX_TRANSCRIPT", 5)
    task = w.begin(sid)
    w.done(task, sid)
    assert w.status(task) == "done"
    assert w.size(task) is None
    assert MAX_TRANSCRIPT > 5


def test_a_live_file_too_big_is_not_replaced_by_an_older_copy(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    older = f"{wrote(1, '/w/old.py', 1)}\n".encode()
    w.mark_copied(sid).write_bytes(older)
    monkeypatch.setattr("memjoin.core.tasks.MAX_TRANSCRIPT", len(older) + 1)
    task = w.begin(sid)
    w.done(task, sid)
    assert w.status(task) == "done"
    assert w.size(task) is None


def test_one_unreadable_session_of_two_stores_nothing(w: World) -> None:
    first = w.session("a", w.live("a", *BASIC))
    task = w.begin(first)
    w.at(5)
    second = w.session("b", w.tmp / "gone.jsonl")
    w.sessions.prompt("b", cwd=CWD, transcript_src=None)
    w.tasks.apply(TaskChange(task, "continue"), session_id=second)
    w.at(10)
    w.tasks.apply(TaskChange(task, "done"), session_id=second)
    assert w.size(task) is None


def test_a_later_finish_with_its_transcript_gone_keeps_the_row(w: World) -> None:
    path = w.live("a", *BASIC)
    sid = w.session(path=path)
    task = w.begin(sid)
    w.done(task, sid)
    path.unlink()
    w.prompt(20)
    w.tasks.apply(TaskChange(task, "continue"), session_id=sid)
    w.done(task, sid, 30)
    assert w.size(task) == Size(2, 5, 3, 1)


@pytest.mark.parametrize(
    "error", [OSError("x"), ValueError("x"), ArithmeticError("x"), sqlite3.Error("x")]
)
def test_a_failing_measurement_never_costs_the_done(
    w: World, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    task = w.begin(sid)

    def broken(*args: Any, **kw: Any) -> Any:
        raise error

    monkeypatch.setattr("memjoin.core.tasks.measure", broken)
    w.done(task, sid)
    assert w.status(task) == "done"
    assert w.size(task) is None


def test_a_failing_write_never_costs_the_done(w: World) -> None:
    sid = w.session(path=w.live("a", *BASIC))
    task = w.begin(sid)
    w.conn.execute("DROP TABLE task_sizes")
    w.done(task, sid)
    assert w.status(task) == "done"


# --- one read ---


def test_each_transcript_is_read_once_per_finish(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    path = w.live("a", *BASIC)
    sid = w.session(path=path)
    task = w.begin(sid)
    w.live("a", *BASIC, '{"type": "user"}')  # changed since the start read it
    opened: list[Path] = []
    real = Path.open

    def counting(self: Path, *args: Any, **kw: Any) -> Any:
        if self == path:
            opened.append(self)
        return real(self, *args, **kw)

    monkeypatch.setattr(Path, "open", counting)
    w.done(task, sid)
    assert len(opened) == 1
    assert w.size(task) == Size(2, 5, 3, 1)


def test_a_changed_file_is_read_again(w: World) -> None:
    path = w.live("a", wrote(1, "/w/a.py", 1))
    sid = w.session(path=path)
    task = w.begin(sid)
    w.done(task, sid)
    w.prompt(20)
    w.tasks.apply(TaskChange(task, "continue"), session_id=sid)
    w.live("a", wrote(1, "/w/a.py", 1), wrote(21, "/w/longer-name-now.py", 2))
    w.done(task, sid, 30)
    assert w.size(task) == Size(2, 3, 2, 2)
