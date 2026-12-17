"""An interrupted turn's start line, read at the next Stop (owner, 2026-11-27; the s85
finding): an Esc ends a turn with no Stop hook, so its `task+` was never read, the task was
lost and the later `task done` refused. The Stop now reads the start line of each turn an Esc
ended since the previous Stop and starts its task at that turn's prompt."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import memjoin.core.tasks as tasks_module
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.marker_report import log_counts
from memjoin.core.memory import Memory
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks, apply_marker_tasks, apply_turn_lines, started_notices

T0 = datetime(2026, 11, 5, 9, tzinfo=UTC)
TODAY = T0.date()
CWD = "/home/example/plot-app"
DONE = TaskChange(None, "done")
ESC = "[Request interrupted by user]"
CSV = 'memjoin: task+ "CSV export" feature 45m'
PLOT = 'memjoin: task+ "Plot labels" bugfix 20m'
Entry = dict[str, Any]


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(at(-60))
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, tmp_path / "transcripts")
        self.sessions.start("a", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
        self.sid = self.sessions.get("a").id
        self.refused = 0
        self.entries: list[Entry] = []

    def now(self, minutes: float) -> None:
        self.clock.advance(at(minutes) - self.clock.now())

    def prompt(self, minutes: float, content: object = "add a CSV export") -> None:
        self.now(minutes)
        self.sessions.prompt("a", cwd=CWD, transcript_src=None)
        self.entries.append(user(minutes, content))

    def said(self, minutes: float, *blocks: Entry) -> None:
        self.entries.append(said(minutes, *blocks))

    def work(self, minutes: float, tool_id: str = "b") -> None:
        use = {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {}}
        self.entries += [said(minutes, use), user(minutes + 0.05, [result(tool_id)])]

    def esc(self, minutes: float) -> None:
        self.entries.append(user(minutes, [{"type": "text", "text": ESC}]))

    def esc_turn(self, minutes: float, line: str = CSV) -> None:
        """A turn that opened with a start line, worked, and was ended by an Esc: no Stop."""
        self.prompt(minutes)
        self.said(minutes + 0.1, text(f"{line}\nOn it."))
        self.work(minutes + 0.5)
        self.esc(minutes + 1)

    def stop(self, minutes: float, last: str | None = "Done.\nmemjoin: task done") -> list[str]:
        """The Stop's two task steps, as the hook runs them: the turn's lines (with the
        catch-up), then the reply's last line."""
        self.now(minutes)
        self.sessions.stop("a", cwd=CWD, transcript_src=None)
        if last is not None:
            self.said(minutes, text(last))
        notes = self.read(last)
        if last is not None and last.splitlines()[-1].startswith("memjoin: task done"):
            notes += self.line(DONE)
        return notes

    def read(self, last: str | None = None) -> list[str]:
        def refused() -> None:
            self.refused += 1

        return apply_turn_lines(
            self.tasks,
            self.transcript(),
            session_id=self.sid,
            today=TODAY,
            last=last,
            on_refused_end=refused,
        )

    def line(self, *items: TaskStart | TaskChange) -> list[str]:
        def refused() -> None:
            self.refused += 1

        return apply_marker_tasks(
            self.tasks, list(items), session_id=self.sid, on_refused_end=refused
        )

    def transcript(self) -> Path:
        path = self.tmp / "live.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in self.entries), encoding="utf-8")
        return path

    def rows(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM tasks ORDER BY id").fetchall()

    def spans(self) -> list[tuple[int, str, str | None]]:
        rows = self.conn.execute(
            "SELECT task_id, started_at, ended_at FROM task_spans ORDER BY id"
        ).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]

    def state(self) -> tuple[object, ...]:
        events = self.conn.execute("SELECT count(*) FROM record_events").fetchone()[0]
        return ([tuple(r) for r in self.rows()], self.spans(), events)


def user(minutes: float, content: object) -> Entry:
    return {
        "type": "user",
        "timestamp": format_instant(at(minutes)),
        "message": {"content": content},
    }


def said(minutes: float, *blocks: Entry) -> Entry:
    message = {"role": "assistant", "model": "m", "content": list(blocks)}
    return {"type": "assistant", "timestamp": format_instant(at(minutes)), "message": message}


def text(value: str) -> Entry:
    return {"type": "text", "text": value}


def result(tool_id: str, **extra: Any) -> Entry:
    return {"type": "tool_result", "tool_use_id": tool_id, **extra}


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def near(seconds: float, expected: float) -> bool:
    return abs(seconds - expected) <= 2


# --- which prompts got no Stop ---


def test_the_prompt_an_esc_left_without_a_stop(w: World) -> None:
    w.prompt(2)
    w.stop(4, last=None)
    w.prompt(7)
    w.prompt(9.5)
    w.now(12)
    w.sessions.stop("a", cwd=CWD, transcript_src=None)
    assert w.tasks.interrupted_prompts(w.sid) == [at(7)]


def test_two_escs_leave_two_prompts(w: World) -> None:
    w.prompt(3)
    w.stop(5, last=None)
    w.prompt(8)
    w.prompt(11)
    w.prompt(13)
    w.now(20)
    w.sessions.stop("a", cwd=CWD, transcript_src=None)
    assert w.tasks.interrupted_prompts(w.sid) == [at(8), at(11)]


def test_a_plain_turn_leaves_none(w: World) -> None:
    w.prompt(3)
    w.stop(6, last=None)
    assert w.tasks.interrupted_prompts(w.sid) == []


def test_a_stop_run_twice_leaves_none(w: World) -> None:
    w.prompt(3)
    w.prompt(4)
    w.stop(6, last=None)
    w.now(6.5)
    w.sessions.stop("a", cwd=CWD, transcript_src=None)
    assert w.tasks.interrupted_prompts(w.sid) == []


def test_the_sessions_first_turn_counts_from_its_start(w: World) -> None:
    w.prompt(1)
    w.prompt(6)
    w.now(9)
    w.sessions.stop("a", cwd=CWD, transcript_src=None)
    assert w.tasks.interrupted_prompts(w.sid) == [at(1)]


def test_a_prompt_before_a_resume_is_not_caught_up(w: World) -> None:
    """A killed terminal: the prompt's turn ended with no Stop, then a new start."""
    w.prompt(1)
    w.now(30)
    w.sessions.start("a", cwd=CWD, transcript_src=None, source=StartSource.RESUME)
    w.prompt(31)
    w.now(33)
    w.sessions.stop("a", cwd=CWD, transcript_src=None)
    assert w.tasks.interrupted_prompts(w.sid) == []


# --- the catch-up at the Stop ---


def test_the_esc_d_turns_task_starts_at_its_prompt_and_the_end_finds_it(w: World) -> None:
    """The s85 shape: the start line, an Esc, a new prompt, and `task done` at the end."""
    w.esc_turn(0)
    w.prompt(3, "go on, but skip the header")
    notes = w.stop(20)
    rows = w.rows()
    assert [(r["title"], r["status"]) for r in rows] == [("CSV export", "done")]
    assert rows[0]["started_at"] == format_instant(at(0))
    assert rows[0]["ended_at"] == format_instant(at(20))
    assert rows[0]["declared_s"] == 0  # a forecast
    assert near(rows[0]["active_s"], 1200)  # the 3 min before the new prompt count in full
    assert notes == ["caught up: task+"]
    assert w.refused == 0


def test_a_long_wait_after_the_esc_counts_as_the_users_turn(w: World) -> None:
    """Prompt to prompt with no Stop is an unclosed turn: over 10 min, only 5 count."""
    w.esc_turn(0)
    w.prompt(30)
    w.stop(45)
    assert near(w.rows()[0]["active_s"], (5 + 15) * 60)


def test_the_current_turn_repeating_the_line_is_the_same_task(w: World) -> None:
    w.esc_turn(0)
    w.prompt(3)
    w.said(3.1, text(f"{CSV}\nResuming."))
    notes = w.stop(20)
    assert [(r["title"], r["started_at"]) for r in w.rows()] == [
        ("CSV export", format_instant(at(0)))
    ]
    assert notes == ["caught up: task+"]


def test_another_task_in_the_current_turn_pauses_the_caught_up_one(w: World) -> None:
    w.esc_turn(0)
    w.prompt(3)
    w.said(3.1, text(f"{PLOT}\nSwitching."))
    w.stop(20, last="ok")
    rows = w.rows()
    assert [(r["title"], r["status"], r["started_at"]) for r in rows] == [
        ("CSV export", "active", format_instant(at(0))),
        ("Plot labels", "active", format_instant(at(3))),
    ]
    assert w.spans() == [
        (rows[0]["id"], format_instant(at(0)), format_instant(at(3))),
        (rows[1]["id"], format_instant(at(3)), None),
    ]


def test_a_bare_end_ends_the_current_turns_own_task(w: World) -> None:
    w.esc_turn(0)
    w.prompt(3)
    w.said(3.1, text(f"{PLOT}\nSwitching."))
    w.stop(20)
    assert [(r["title"], r["status"]) for r in w.rows()] == [
        ("CSV export", "active"),
        ("Plot labels", "done"),
    ]
    assert w.refused == 0


def test_a_bare_end_ends_the_caught_up_task_not_an_older_open_one(w: World) -> None:
    w.prompt(-30)
    w.line(TaskStart("Older", "feature", 60))
    w.stop(-29, last=None)
    w.esc_turn(0)
    w.prompt(3)
    w.stop(20)
    assert [(r["title"], r["status"]) for r in w.rows()] == [
        ("Older", "active"),
        ("CSV export", "done"),
    ]
    assert w.refused == 0


def test_an_end_before_the_turns_own_task_began_finds_the_caught_up_one(w: World) -> None:
    """A mid-turn end stamped before this turn's own task began (read again after that task
    was made): the own task can't be the one ended, so the caught-up one is."""
    w.esc_turn(0)
    w.prompt(3)
    w.stop(20, last="ok")
    apply_marker_tasks(
        w.tasks, [TaskStart("Plot labels", "bugfix", 20)], session_id=w.sid, at=at(10)
    )
    assert apply_marker_tasks(w.tasks, [DONE], session_id=w.sid, at=at(5)) == []
    assert [(r["title"], r["status"], r["ended_at"]) for r in w.rows()] == [
        ("CSV export", "done", format_instant(at(5))),
        ("Plot labels", "active", None),
    ]


def test_a_stop_read_twice_changes_nothing(w: World) -> None:
    w.esc_turn(0)
    w.prompt(3)
    w.stop(20, last="ok")
    before = w.state()
    assert w.read("ok") == []  # no second `caught up`
    assert w.state() == before


def test_the_next_turn_catches_up_nothing(w: World) -> None:
    w.esc_turn(0)
    w.prompt(3)
    w.stop(20, last="ok")
    w.prompt(25)
    assert w.stop(30, last="ok") == []
    assert len(w.rows()) == 1


def test_the_next_prompt_names_the_caught_up_task(w: World) -> None:
    """So Claude learns its id, and can drop a task the user stopped on purpose."""
    w.esc_turn(0)
    w.prompt(3)
    w.stop(20, last="ok")
    memory = Memory(w.conn, w.clock)
    assert started_notices(w.conn, w.sid, memory) == (
        "task started: t1 CSV export (~45 min)",
        ("t1",),
    )


def test_the_caught_up_task_is_named_beside_the_current_turns_own(w: World) -> None:
    w.esc_turn(0)
    w.prompt(3)
    w.said(3.1, text(f"{PLOT}\nSwitching."))
    w.stop(20, last="ok")
    lines, refs = started_notices(w.conn, w.sid, Memory(w.conn, w.clock))
    assert refs == ("t1", "t2")
    assert lines.splitlines()[0] == "task started: t1 CSV export (~45 min)"


def test_two_prompts_without_an_esc_catch_up_nothing(w: World) -> None:
    w.prompt(0)
    w.said(0.1, text(CSV))
    w.work(0.5)
    w.prompt(3)
    assert w.stop(20, last="ok") == []
    assert w.rows() == []


def test_an_esc_before_the_previous_stop_is_not_caught_up_again(w: World) -> None:
    """Two prompts without a Stop, and an older Esc'd turn in the transcript: that one was
    caught up at its own next Stop and lies before `since` now."""
    w.esc_turn(0)
    w.prompt(1)
    assert w.stop(2, last="ok") == ["caught up: task+"]
    w.prompt(5)
    w.prompt(6)
    assert w.stop(10, last="ok") == []
    assert [r["title"] for r in w.rows()] == ["CSV export"]


def test_two_escs_with_the_same_line_make_one_task_from_the_first(w: World) -> None:
    w.esc_turn(0)
    w.esc_turn(2)
    w.prompt(4)
    notes = w.stop(20)
    rows = w.rows()
    assert [(r["title"], r["started_at"], r["status"]) for r in rows] == [
        ("CSV export", format_instant(at(0)), "done")
    ]
    assert notes == ["caught up: task+"]


def test_two_escs_with_different_lines_make_two_tasks(w: World) -> None:
    w.esc_turn(0, CSV)
    w.esc_turn(2, PLOT)
    w.prompt(4)
    w.stop(20, last="ok")
    assert [(r["title"], r["started_at"]) for r in w.rows()] == [
        ("CSV export", format_instant(at(0))),
        ("Plot labels", format_instant(at(2))),
    ]


def test_only_the_starts_on_a_caught_up_line_apply(w: World) -> None:
    w.prompt(-30)
    w.line(TaskStart("Older", "feature", 60))
    w.stop(-29, last=None)
    w.esc_turn(0, 'memjoin: task done · task+ "CSV export" feature 45m')
    w.prompt(3)
    notes = w.stop(20, last="ok")
    assert [(r["title"], r["status"]) for r in w.rows()] == [
        ("Older", "active"),
        ("CSV export", "active"),
    ]
    assert notes == ["ignored caught up: task", "caught up: task+"]


def test_a_failed_catch_up_costs_only_itself(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> list[tuple[datetime, str]]:
        raise RuntimeError("boom")

    monkeypatch.setattr(tasks_module, "interrupted_start_texts", broken)
    w.esc_turn(0)
    w.prompt(3)
    w.said(3.1, text(f"{PLOT}\nSwitching."))
    notes = w.stop(20, last="ok")
    assert notes == ["failed: catch-up"]
    assert [r["title"] for r in w.rows()] == ["Plot labels"]


def test_a_plain_stop_never_looks_for_an_esc(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def spy(*args: object, **kwargs: object) -> list[tuple[datetime, str]]:
        calls.append(args)
        return []

    monkeypatch.setattr(tasks_module, "interrupted_start_texts", spy)
    w.prompt(0)
    w.said(0.1, text(CSV))
    w.esc(0.5)  # an interrupt line, yet the turn had its Stop
    w.stop(1, last="ok")
    assert calls == []


def test_a_long_current_turn_cant_push_the_esc_d_turn_out(w: World) -> None:
    """Over 2 MB of tool output in the Esc'd turn after its start line (wave 2, A3.5's tail)."""
    w.prompt(0)
    w.said(0.1, text(f"{CSV}\nOn it."))
    for n in range(2_500):
        use = {"type": "tool_use", "id": f"x{n}", "name": "Bash", "input": {}}
        w.entries += [said(0.5, use), user(0.6, [result(f"x{n}", content="y" * 1_000)])]
    w.esc(1)
    w.prompt(3)
    assert w.stop(20) == ["caught up: task+"]
    assert w.rows()[0]["status"] == "done"


def test_the_log_labels_count_in_memjoin_markers() -> None:
    log = (
        "2026-11-05T09:20:00Z caught up: task+\n"
        "2026-11-05T09:21:00Z ignored caught up: task wait\n"
        "2026-11-05T09:22:00Z failed: catch-up\n"
    )
    assert log_counts(log) == {"caught up task+": 1, "ignored caught up": 1, "failed other": 1}


def test_an_esc_d_turns_start_text_that_closes_with_the_line(w: World) -> None:
    w.prompt(0)
    w.said(0.1, text(f"I'll build the export.\n{CSV}"))
    w.esc(1)
    w.prompt(3)
    assert w.stop(20) == ["caught up: task+"]
    assert w.rows()[0]["started_at"] == format_instant(at(0))
