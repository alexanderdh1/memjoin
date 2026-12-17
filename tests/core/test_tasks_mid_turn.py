"""Task lines in any text of a turn, cycle A: the core (docs/plans/0012-mid-turn-task-lines.md;
owner, 2026-11-17). A line's segments apply at its instant (`at`); a chain of cycles in one
turn splits the turn; a Stop run twice changes nothing."""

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
from memjoin.core.memory import Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks, apply_marker_tasks, apply_turn_lines

T0 = datetime(2026, 11, 5, 9, tzinfo=UTC)
CWD = "/home/example/plot-app"
DONE = TaskChange(None, "done")


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def cycle(n: int) -> TaskStart:
    return TaskStart(f"Cycle {n}", "feature", 30)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(at(-60))  # before every turn in these tests
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, tmp_path / "transcripts")
        self.sessions.start("a", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
        self.sid = self.sessions.get("a").id
        self.refused = 0

    def now(self, minutes: float) -> None:
        self.clock.advance(at(minutes) - self.clock.now())

    def prompt(self, minutes: float) -> None:
        self.now(minutes)
        self.sessions.prompt("a", cwd=CWD, transcript_src=None)

    def stop(self, minutes: float) -> None:
        self.now(minutes)
        self.sessions.stop("a", cwd=CWD, transcript_src=None)

    def line(self, *items: TaskStart | TaskChange, when: datetime | None = None) -> list[str]:
        """One task line: mid-turn when `when` is given (a forecast at that instant), else the
        start line or the reply's last line at the Stop."""

        def refused() -> None:
            self.refused += 1

        return apply_marker_tasks(
            self.tasks,
            list(items),
            session_id=self.sid,
            forecast=when is not None,
            on_refused_end=refused,
            at=when,
        )

    def rows(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM tasks ORDER BY id").fetchall()

    def events(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM record_events").fetchone()[0])

    def spans(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM task_spans").fetchone()[0])


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def run_chain(w: World) -> list[list[str]]:
    """The Stop of a turn that chained three cycles: prompt at 0, lines at 10 and 20, stop at 30."""
    return [
        apply_marker_tasks(w.tasks, [cycle(1)], session_id=w.sid, forecast=True),  # start line
        w.line(DONE, cycle(2), when=at(10)),
        w.line(DONE, cycle(3), when=at(20)),
        w.line(DONE),  # the reply's last line, at the Stop
    ]


def test_a_chain_splits_the_turn(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    notes = run_chain(w)
    assert notes[:3] == [[], [], []]
    rows = w.rows()
    assert [(r["title"], r["status"]) for r in rows] == [
        ("Cycle 1", "done"),
        ("Cycle 2", "done"),
        ("Cycle 3", "done"),
    ]
    assert [r["started_at"] for r in rows] == [format_instant(at(m)) for m in (0, 10, 20)]
    assert [r["ended_at"] for r in rows] == [format_instant(at(m)) for m in (10, 20, 30)]
    seconds = [r["active_s"] for r in rows]
    assert all(abs(s - 600) <= 2 for s in seconds)
    assert abs(sum(seconds) - 1800) <= 2
    assert all(r["declared_s"] == 0 for r in rows)  # forecasts


def test_a_mid_turn_end_is_recorded_now_but_ends_at_its_instant(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    run_chain(w)
    recorded = w.conn.execute(
        "SELECT recorded_at FROM record_events WHERE task_id = 1 AND action = 'ended'"
    ).fetchone()[0]
    assert recorded == format_instant(at(30))
    assert w.rows()[0]["ended_at"] == format_instant(at(10))


def test_a_stop_run_twice_changes_nothing(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    run_chain(w)
    before = ([tuple(r) for r in w.rows()], w.events(), w.spans())
    again = run_chain(w)
    assert again[1:3] == [[], []]  # mid-turn repeats are silent
    assert again[3] == ["refused: task:9"]  # the last line's repeat: refused (A3.8)
    assert ([tuple(r) for r in w.rows()], w.events(), w.spans()) == before
    assert w.refused == 0  # "done already", as today: no notice at the next prompt


def test_an_older_open_task_survives_a_chain_run_twice(w: World) -> None:
    w.prompt(-20)
    w.line(TaskStart("Older", "bugfix", 20))  # t1, open from an earlier turn
    w.stop(-10)
    w.prompt(0)
    w.stop(30)
    run_chain(w)
    run_chain(w)
    assert w.rows()[0]["status"] == "active"


def test_a_run_stopped_half_way_then_run_again(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    apply_marker_tasks(w.tasks, [cycle(1)], session_id=w.sid, forecast=True)
    w.line(DONE, cycle(2), when=at(10))
    run_chain(w)
    rows = w.rows()
    assert [(r["title"], r["status"]) for r in rows] == [
        ("Cycle 1", "done"),
        ("Cycle 2", "done"),
        ("Cycle 3", "done"),
    ]


def test_the_last_lines_repeat_in_a_later_second_ends_nothing(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    run_chain(w)
    w.now(30.5)
    assert w.line(DONE) == ["refused: task:9"]
    assert [r["status"] for r in w.rows()] == ["done", "done", "done"]
    # a later second: no task of the turn is open, so the next prompt says the end was refused
    # (in the end's own second it is "done already", without that notice)
    assert w.refused == 1


def test_a_start_without_an_end_leaves_two_open_and_the_end_refused(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    apply_marker_tasks(w.tasks, [cycle(1)], session_id=w.sid, forecast=True)
    assert w.line(cycle(2), when=at(10)) == []
    assert w.line(DONE) == ["refused: task:9"]
    assert [r["status"] for r in w.rows()] == ["active", "active"]


def test_an_end_after_a_start_on_one_line_ends_the_earlier_task(w: World) -> None:
    """`task+ "B" · task done`: B starts at the line's instant, not before it, so the end can
    only mean cycle 1."""
    w.prompt(0)
    w.stop(30)
    apply_marker_tasks(w.tasks, [cycle(1)], session_id=w.sid, forecast=True)
    w.line(TaskStart("B", "feature", 10), DONE, when=at(10))
    assert [(r["title"], r["status"]) for r in w.rows()] == [("Cycle 1", "done"), ("B", "active")]


def test_an_end_in_the_second_a_task_started_is_refused(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    apply_marker_tasks(w.tasks, [cycle(1)], session_id=w.sid, forecast=True)
    assert w.line(DONE, when=at(0)) == ["refused: task:9"]
    assert w.rows()[0]["status"] == "active"


def test_two_identical_starts_at_two_instants_are_two_tasks(w: World) -> None:
    fix = TaskStart("Fix tests", "bugfix", 10)
    w.prompt(0)
    w.stop(30)
    for _ in range(2):  # the Stop run twice
        apply_marker_tasks(w.tasks, [fix], session_id=w.sid, forecast=True)
        w.line(DONE, fix, when=at(10))
    assert [(r["title"], r["status"]) for r in w.rows()] == [
        ("Fix tests", "done"),
        ("Fix tests", "active"),
    ]


def test_an_end_by_id_of_an_earlier_sessions_task(w: World) -> None:
    w.prompt(-20)
    w.line(TaskStart("Older", "bugfix", 20))
    w.stop(-10)
    w.sessions.start("b", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    w.sid = w.sessions.get("b").id
    w.now(0)
    w.sessions.prompt("b", cwd=CWD, transcript_src=None)
    w.now(30)
    w.sessions.stop("b", cwd=CWD, transcript_src=None)
    w.line(TaskChange(1, "done"), when=at(10))
    assert (w.rows()[0]["status"], w.rows()[0]["ended_at"]) == ("done", format_instant(at(10)))


def test_drop_and_continue_then_done_mid_turn_run_twice(w: World) -> None:
    w.prompt(-20)
    w.line(TaskStart("Older", "bugfix", 20))  # t1
    w.line(TaskChange(1, "done"))
    w.stop(-10)
    w.prompt(0)
    w.stop(30)
    for _ in range(2):
        apply_marker_tasks(w.tasks, [cycle(1)], session_id=w.sid, forecast=True)  # t2
        w.line(TaskChange(None, "dropped"), when=at(5))
        w.line(TaskChange(1, "continue"), when=at(10))
        w.line(TaskChange(1, "done"), when=at(20))
    rows = w.rows()
    assert [(r["title"], r["status"]) for r in rows] == [("Older", "done"), ("Cycle 1", "dropped")]
    assert rows[0]["ended_at"] == format_instant(at(20))
    assert rows[1]["ended_at"] == format_instant(at(5))
    events = [tuple(r) for r in w.conn.execute("SELECT task_id, action FROM record_events")]
    assert events.count((1, "reopened")) == 1
    assert w.spans() == 3  # t1's first span, its reopened span, t2's


def test_a_mid_turn_end_with_nothing_open_is_refused(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    assert w.line(DONE, when=at(10)) == ["refused: task:9"]
    assert w.refused == 1


def test_a_zero_length_cycle_stores_nothing(w: World) -> None:
    w.prompt(0)
    w.stop(30)
    apply_marker_tasks(w.tasks, [cycle(1)], session_id=w.sid, forecast=True)
    w.line(DONE, cycle(2), when=at(10))
    w.line(TaskChange(2, "done"), cycle(3), when=at(10))
    w.line(DONE)
    assert w.rows()[1]["active_s"] == 0


@pytest.mark.parametrize(("minutes", "expected"), [(-5, 0), (45, 30)])
def test_an_instant_outside_the_turn_is_clamped(w: World, minutes: float, expected: int) -> None:
    w.prompt(0)
    w.stop(30)
    w.line(cycle(1), when=at(minutes))
    assert w.rows()[0]["started_at"] == format_instant(at(expected))


# --- cycle B: the lines read from a transcript (`apply_turn_lines`) ---

TODAY = T0.date()
START = 'memjoin: task+ "Cycle 1" feature 30m'
TWO = 'memjoin: task done · task+ "Cycle 2" feature 30m'
THREE = 'memjoin: task done · task+ "Cycle 3" feature 30m'
END = "Done.\nmemjoin: task done"
Entry = dict[str, Any]


def user(minutes: float, content: object = "build the next cycles") -> Entry:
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


def work(minutes: float, tool_id: str = "b") -> list[Entry]:
    """A working tool use and its result, a few seconds later."""
    use = {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {}}
    done = [{"type": "tool_result", "tool_use_id": tool_id}]
    return [said(minutes, use), user(minutes + 0.05, done)]


def chain_turn() -> list[Entry]:
    return [
        user(0),
        said(0.1, text(f"{START}\nOn it.")),
        *work(1),
        said(10, text(f"{TWO}\nGoing on.")),
        *work(11),
        said(20, text(THREE)),
        *work(21),
        said(30, text(END)),
    ]


def write(tmp_path: Path, entries: list[Entry], name: str = "live.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


def read_turn(w: World, path: Path | None, last: str | None = END) -> list[str]:
    def refused() -> None:
        w.refused += 1

    return apply_turn_lines(
        w.tasks, path, session_id=w.sid, today=TODAY, last=last, on_refused_end=refused
    )


def stop_chain(w: World, path: Path) -> list[str]:
    """The Stop's two task steps: the turn's lines, then the reply's last line."""
    return read_turn(w, path) + w.line(DONE)


def test_a_chain_read_from_the_transcript_splits_the_turn(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    assert stop_chain(w, write(tmp_path, chain_turn())) == []
    rows = w.rows()
    assert [(r["title"], r["status"]) for r in rows] == [
        ("Cycle 1", "done"),
        ("Cycle 2", "done"),
        ("Cycle 3", "done"),
    ]
    assert [r["started_at"] for r in rows] == [format_instant(at(m)) for m in (0, 10, 20)]
    assert [r["ended_at"] for r in rows] == [format_instant(at(m)) for m in (10, 20, 30)]
    assert abs(sum(r["active_s"] for r in rows) - 1800) <= 2
    assert w.refused == 0


def test_a_chain_read_twice_changes_nothing(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    path = write(tmp_path, chain_turn())
    stop_chain(w, path)
    before = ([tuple(r) for r in w.rows()], w.events(), w.spans())
    assert read_turn(w, path) == []  # the start and mid-turn repeats are silent
    assert w.line(DONE) == ["refused: task:9"]  # the last line's repeat (A3.8)
    assert ([tuple(r) for r in w.rows()], w.events(), w.spans()) == before
    assert w.refused == 0


def test_a_stop_on_a_cut_transcript_then_the_full_one(w: World, tmp_path: Path) -> None:
    """Case 2b: the first Stop saw the transcript only up to cycle 2's start."""
    w.prompt(0)
    w.stop(30)
    full = chain_turn()
    cut = full[: full.index(said(10, text(f"{TWO}\nGoing on."))) + 1]
    assert read_turn(w, write(tmp_path, cut, "cut.jsonl"), last=None) == []
    stop_chain(w, write(tmp_path, full))
    rows = w.rows()
    assert [(r["title"], r["status"]) for r in rows] == [
        ("Cycle 1", "done"),
        ("Cycle 2", "done"),
        ("Cycle 3", "done"),
    ]
    assert [r["ended_at"] for r in rows] == [format_instant(at(m)) for m in (10, 20, 30)]


def test_a_text_stamped_after_now_starts_now(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    late = [user(0), *work(1), said(40, text('memjoin: task+ "Late" feature 5m\nok'))]
    assert read_turn(w, write(tmp_path, late), last="ok") == []
    assert w.rows()[0]["started_at"] == format_instant(at(30))


def test_an_approval_inside_cycle_2_costs_only_cycle_2(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    use = {"type": "tool_use", "id": "p", "name": "Bash", "input": {}}
    answered = {
        **user(17, [{"type": "tool_result", "tool_use_id": "p"}]),
        "permissionDecision": {"source": "user_temporary"},
    }
    turn = chain_turn()
    turn[turn.index(said(20, text(THREE))) : 0] = [said(12, use), answered]  # 12 → 17 min
    path = write(tmp_path, turn)
    w.conn.execute("UPDATE sessions SET transcript_src = ? WHERE id = ?", (str(path), w.sid))
    stop_chain(w, path)
    seconds = [r["active_s"] for r in w.rows()]
    assert [abs(s - e) <= 2 for s, e in zip(seconds, (600, 300, 600), strict=True)] == [True] * 3


def many(count: int) -> list[Entry]:
    entries = [user(0)]
    for n in range(count):
        entries += work(n * 0.5, f"b{n}")
        entries.append(said(n * 0.5 + 0.2, text(f'memjoin: task+ "N{n}" feature 5m\nok')))
    return entries


def test_at_most_20_mid_turn_lines_the_first_ones(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    assert read_turn(w, write(tmp_path, many(21)), last="ok") == ["skipped mid-turn: 1"]
    assert [r["title"] for r in w.rows()] == [f"N{n}" for n in range(20)]


def test_20_mid_turn_lines_are_all_read(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    assert read_turn(w, write(tmp_path, many(20)), last="ok") == []
    assert len(w.rows()) == 20


def test_a_mid_turn_end_alone_with_nothing_open(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    turn = [user(0), *work(1), said(10, text("memjoin: task done\nnext"))]
    assert read_turn(w, write(tmp_path, turn), last="next") == ["refused: task:9"]
    assert w.refused == 1


def test_mode_and_wait_mid_turn_are_logged_not_applied(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    line = 'memjoin: task+ "Secret title" feature 5m · mode build · wait 30m'
    turn = [user(0), *work(1), said(10, text(f"{line}\nok"))]
    notes = read_turn(w, write(tmp_path, turn), last="ok")
    assert notes == ["ignored mid-turn: mode wait"]
    assert [r["title"] for r in w.rows()] == ["Secret title"]
    assert (
        w.conn.execute("SELECT count(*) FROM facts WHERE key = 'learning.mode'").fetchone()[0] == 0
    )


def test_an_indented_mid_turn_line_is_code(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    turn = [user(0), *work(1), said(10, text(f"    {TWO}\nok"))]
    assert read_turn(w, write(tmp_path, turn), last="ok") == []
    assert w.rows() == []


@pytest.mark.parametrize("case", ["no prompt", "no transcript", "missing file"])
def test_nothing_without_a_prompt_or_a_transcript(w: World, tmp_path: Path, case: str) -> None:
    path: Path | None = write(tmp_path, chain_turn())
    if case == "no prompt":
        w.stop(30)
    else:
        w.prompt(0)
        w.stop(30)
        path = None if case == "no transcript" else tmp_path / "missing.jsonl"
    assert read_turn(w, path) == []
    assert w.rows() == []


def test_a_failing_mid_turn_read_keeps_the_start_line(
    w: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> list[tuple[datetime, str]]:
        raise RuntimeError("boom")

    monkeypatch.setattr(tasks_module, "turn_task_lines", broken)
    w.prompt(0)
    w.stop(30)
    assert read_turn(w, write(tmp_path, chain_turn())) == ["failed: mid-turn"]
    assert [r["title"] for r in w.rows()] == ["Cycle 1"]


# --- the start line's changes (2026-12-14, the t304 finding): every task segment on the
# turn's first text applies at the turn's prompt, as a mid-turn line does at its instant ---

CONTINUE = "memjoin: task t1 continue"


def older(w: World, *, paused: bool = True, session: str = "a") -> None:
    """t1 "Older", worked from -30 to -20 in `session`, then paused there (or left open)."""
    if session != "a":
        w.sessions.start(session, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    sid = w.sessions.get(session).id
    w.now(-30)
    w.sessions.prompt(session, cwd=CWD, transcript_src=None)
    w.now(-20)
    w.sessions.stop(session, cwd=CWD, transcript_src=None)
    apply_marker_tasks(w.tasks, [TaskStart("Older", "bugfix", 20)], session_id=sid)
    if paused:
        apply_marker_tasks(w.tasks, [TaskChange(1, "pause")], session_id=sid)


def opened_with(first: str, *rest: Entry) -> list[Entry]:
    return [user(0), said(0.1, text(first)), *work(1), *rest]


def spans_of(w: World, task_id: int) -> list[tuple[str, str | None]]:
    rows = w.conn.execute(
        "SELECT started_at, ended_at FROM task_spans WHERE task_id = ? ORDER BY id", (task_id,)
    )
    return [(r[0], r[1]) for r in rows]


def snapshot(w: World) -> tuple[object, ...]:
    events = [tuple(r) for r in w.conn.execute("SELECT * FROM record_events ORDER BY id")]
    spans = [tuple(r) for r in w.conn.execute("SELECT * FROM task_spans ORDER BY id")]
    return [tuple(r) for r in w.rows()], events, spans


def stop_turn(w: World, path: Path, last: str, *items: TaskStart | TaskChange) -> list[str]:
    """The Stop's two task steps: the turn's lines, then the reply's last line's segments."""
    return read_turn(w, path, last=last) + w.line(*items)


def test_a_start_line_continue_counts_the_turn(w: World, tmp_path: Path) -> None:
    older(w)
    w.prompt(0)
    w.stop(30)
    last = "Break.\nmemjoin: task t1 pause"
    path = write(tmp_path, opened_with(f"{CONTINUE}\nOn it.", said(30, text(last))))
    assert stop_turn(w, path, last, TaskChange(1, "pause")) == []
    assert spans_of(w, 1)[1:] == [(format_instant(at(0)), format_instant(at(30)))]
    assert abs(w.rows()[0]["active_s"] - 2400) <= 2
    before = snapshot(w)
    stop_turn(w, path, last, TaskChange(1, "pause"))  # the Stop run twice
    assert snapshot(w) == before


def test_a_start_line_continue_reopens_a_task_another_session_ended(
    w: World, tmp_path: Path
) -> None:
    older(w, paused=False, session="b")
    apply_marker_tasks(w.tasks, [TaskChange(1, "done")], session_id=w.sessions.get("b").id)
    w.prompt(0)
    w.stop(30)
    last = "Finished.\nmemjoin: task t1 done"
    path = write(tmp_path, opened_with(f"{CONTINUE}\nOn it.", said(30, text(last))))
    assert stop_turn(w, path, last, TaskChange(1, "done")) == []
    row = w.rows()[0]
    assert (row["status"], row["ended_at"]) == ("done", format_instant(at(30)))
    assert abs(row["active_s"] - 2400) <= 2
    reopened = w.conn.execute(
        "SELECT session_id FROM record_events WHERE task_id = 1 AND action = 'reopened'"
    ).fetchall()
    assert [r[0] for r in reopened] == [w.sid]
    before = snapshot(w)
    stop_turn(w, path, last, TaskChange(1, "done"))
    assert snapshot(w) == before


def test_a_start_line_continue_then_a_mid_turn_pause(w: World, tmp_path: Path) -> None:
    older(w)
    w.prompt(0)
    w.stop(30)
    pause = said(10, text("memjoin: task t1 pause\nBreak."))
    path = write(
        tmp_path, opened_with(f"{CONTINUE}\nOn it.", pause, *work(11), said(30, text("ok")))
    )
    assert read_turn(w, path, last="ok") == []
    assert spans_of(w, 1)[1:] == [(format_instant(at(0)), format_instant(at(10)))]
    before = snapshot(w)
    read_turn(w, path, last="ok")
    assert snapshot(w) == before


def test_a_single_line_continue_reply_is_left_to_the_last_line(w: World, tmp_path: Path) -> None:
    older(w)
    w.prompt(0)
    w.stop(30)
    path = write(tmp_path, [user(0), said(30, text(CONTINUE))])
    assert stop_turn(w, path, CONTINUE, TaskChange(1, "continue")) == []
    assert spans_of(w, 1)[1:] == [(format_instant(at(0)), None)]
    before = snapshot(w)
    assert stop_turn(w, path, CONTINUE, TaskChange(1, "continue")) == []
    assert snapshot(w) == before


def test_an_end_and_a_start_on_the_start_line(w: World, tmp_path: Path) -> None:
    older(w, paused=False)
    w.prompt(0)
    w.stop(30)
    first = 'memjoin: task t1 done · task+ "X" feature 30m\nOn it.'
    last = "Done.\nmemjoin: task done"
    path = write(tmp_path, opened_with(first, said(30, text(last))))
    assert stop_turn(w, path, last, DONE) == []
    rows = w.rows()
    assert [(r["title"], r["status"], r["ended_at"]) for r in rows] == [
        ("Older", "done", format_instant(at(0))),
        ("X", "done", format_instant(at(30))),
    ]
    assert (rows[1]["started_at"], rows[1]["declared_s"]) == (format_instant(at(0)), 0)
    before = snapshot(w)
    stop_turn(w, path, last, DONE)
    assert snapshot(w) == before


def test_an_id_less_end_on_the_start_line_ends_the_only_open_task(w: World, tmp_path: Path) -> None:
    older(w, paused=False)
    w.prompt(0)
    w.stop(30)
    first = 'memjoin: task done · task+ "X" feature 30m\nOn it.'
    path = write(tmp_path, opened_with(first, said(30, text("ok"))))
    assert read_turn(w, path, last="ok") == []
    assert [(r["title"], r["status"]) for r in w.rows()] == [("Older", "done"), ("X", "active")]
    assert w.rows()[0]["ended_at"] == format_instant(at(0))


def test_a_single_line_end_reply_ends_at_the_stop(w: World, tmp_path: Path) -> None:
    older(w, paused=False)
    w.prompt(0)
    w.stop(30)
    line = "memjoin: task t1 done"
    path = write(tmp_path, [user(0), said(30, text(line))])
    assert read_turn(w, path, last=line) == []
    assert w.rows()[0]["status"] == "active"
    assert w.line(TaskChange(1, "done")) == []
    assert w.rows()[0]["ended_at"] == format_instant(at(30))


@pytest.mark.parametrize("case", ["no such task", "retracted"])
def test_a_start_line_continue_of_no_live_task_is_refused(
    w: World, tmp_path: Path, case: str
) -> None:
    if case == "retracted":
        older(w)
        w.tasks.retract(1, reason="not a task", provenance=Provenance(Source.STATED, w.sid))
    w.prompt(0)
    w.stop(30)
    before = snapshot(w)
    path = write(tmp_path, opened_with(f"{CONTINUE}\nOn it.", said(30, text("ok"))))
    assert read_turn(w, path, last="ok") == ["refused: task:16"]
    assert snapshot(w) == before
    assert w.refused == 0


def test_an_id_less_end_on_the_start_line_with_nothing_open(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    path = write(tmp_path, opened_with("memjoin: task done\nOn it.", said(30, text("ok"))))
    assert read_turn(w, path, last="ok") == ["refused: task:9"]
    assert w.refused == 1


def test_a_start_line_continue_pauses_the_task_open_here(w: World, tmp_path: Path) -> None:
    older(w)
    apply_marker_tasks(w.tasks, [TaskStart("Other", "bugfix", 20)], session_id=w.sid)  # t2
    w.prompt(0)
    w.stop(30)
    path = write(tmp_path, opened_with(f"{CONTINUE}\nOn it.", said(30, text("ok"))))
    assert read_turn(w, path, last="ok") == []
    assert spans_of(w, 2)[-1][1] == format_instant(at(0))
    assert spans_of(w, 1)[-1] == (format_instant(at(0)), None)


def test_a_second_continue_of_one_task_on_the_start_line_is_ignored(
    w: World, tmp_path: Path
) -> None:
    older(w)
    w.prompt(0)
    w.stop(30)
    first = f"{CONTINUE} · task t1 continue\nOn it."
    path = write(tmp_path, opened_with(first, said(30, text("ok"))))
    assert read_turn(w, path, last="ok") == ["ignored: task:16"]
    assert len(spans_of(w, 1)) == 2


def test_a_mid_turn_continue_after_a_pause_resumes_again(w: World, tmp_path: Path) -> None:
    older(w)
    w.prompt(0)
    w.stop(30)
    rest = [
        said(5, text("memjoin: task t1 pause\nBreak.")),
        *work(6),
        said(10, text("memjoin: task t1 continue\nBack.")),
        *work(11),
        said(30, text("ok")),
    ]
    path = write(tmp_path, opened_with(f"{CONTINUE}\nOn it.", *rest))
    assert read_turn(w, path, last="ok") == []
    assert spans_of(w, 1)[1:] == [
        (format_instant(at(0)), format_instant(at(5))),
        (format_instant(at(10)), None),
    ]
    before = snapshot(w)
    read_turn(w, path, last="ok")
    assert snapshot(w) == before


def test_an_end_on_the_start_line_is_recorded_once(w: World, tmp_path: Path) -> None:
    older(w, paused=False)
    w.prompt(0)
    w.stop(30)
    first = 'memjoin: task t1 done · task+ "X" feature 30m\nOn it.'
    path = write(tmp_path, opened_with(first, said(30, text("ok"))))
    read_turn(w, path, last="ok")
    read_turn(w, path, last="ok")
    ended = w.conn.execute(
        "SELECT count(*) FROM record_events WHERE task_id = 1 AND action = 'ended'"
    ).fetchone()[0]
    assert ended == 1
    assert spans_of(w, 2) == [(format_instant(at(0)), None)]


# --- the last line of a text, and a last text not yet written (2026-12-15, the time audit) ---


def test_a_chain_of_closing_lines_splits_the_turn(w: World, tmp_path: Path) -> None:
    """The real case: each text ends with the line, so cycle 1 took the whole turn's time."""
    w.prompt(0)
    w.stop(30)
    turn = [
        user(0),
        said(0.1, text(f"I'll start with the parser.\n{START}")),
        *work(1),
        said(10, text(f"Cycle 1 is pushed.\n\n{TWO}")),
        *work(11),
        said(20, text(f"Cycle 2 is pushed.\n\n{THREE}")),
        *work(21),
        said(30, text(END)),
    ]
    path = write(tmp_path, turn)
    assert stop_chain(w, path) == []
    rows = w.rows()
    assert [(r["title"], r["status"]) for r in rows] == [
        ("Cycle 1", "done"),
        ("Cycle 2", "done"),
        ("Cycle 3", "done"),
    ]
    assert [r["started_at"] for r in rows] == [format_instant(at(m)) for m in (0, 10, 20)]
    assert all(abs(r["active_s"] - 600) <= 2 for r in rows)
    assert all(r["declared_s"] == 0 for r in rows)
    before = ([tuple(r) for r in rows], w.events(), w.spans())
    assert read_turn(w, path) == []  # the Stop run twice
    assert ([tuple(r) for r in w.rows()], w.events(), w.spans()) == before


def test_one_text_that_ends_two_cycles_at_one_instant(w: World, tmp_path: Path) -> None:
    """First line `task done · task+ B`, last line `task done`: B began at that very instant,
    so the second end can only mean cycle 1, already ended: nothing more happens."""
    w.prompt(0)
    w.stop(30)
    turn = [
        user(0),
        said(0.1, text(START)),
        *work(1),
        said(10, text(f"{TWO}\nCycle 1 is pushed.\nmemjoin: task done")),
        *work(11),
        said(30, text("Half way.")),
    ]
    assert read_turn(w, write(tmp_path, turn), last="Half way.") == []
    assert [(r["title"], r["status"]) for r in w.rows()] == [
        ("Cycle 1", "done"),
        ("Cycle 2", "active"),
    ]


def test_mode_and_wait_on_a_texts_last_line_are_logged(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    turn = [user(0), *work(1), said(10, text("Ok.\nmemjoin: mode build · wait 30m"))]
    assert read_turn(w, write(tmp_path, turn), last="more") == ["ignored mid-turn: mode wait"]


def test_the_cap_counts_lines_not_texts(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    entries = [user(0), *work(0.1)]
    for n in range(11):
        first, last = (f'memjoin: task+ "{side}{n}" feature 5m' for side in "AB")
        entries.append(said(n + 1, text(f"{first}\nok\n{last}")))
    assert read_turn(w, write(tmp_path, entries), last="ok") == ["skipped mid-turn: 2"]
    assert len(w.rows()) == 20


def test_a_resume_on_the_start_texts_last_line(w: World, tmp_path: Path) -> None:
    older(w)
    w.prompt(0)
    w.stop(30)
    path = write(tmp_path, opened_with(f"Back to it.\n{CONTINUE}"))
    assert read_turn(w, path, last="ok") == []
    assert spans_of(w, 1)[-1] == (format_instant(at(0)), None)


def test_an_end_the_transcript_does_not_hold_yet(w: World, tmp_path: Path) -> None:
    """The real case (t203): the report opened with `task done`, stamped a second before the
    Stop, and the Stop hook read the file before that text was in it."""
    report = "memjoin: task done\nAll fixed.\nThe report follows."
    w.prompt(0)
    w.stop(30)
    full = [user(0), said(0.1, text(START)), *work(1), said(29, text(report))]
    assert read_turn(w, write(tmp_path, full[:-1], "cut.jsonl"), last=report) == []
    first = w.rows()[0]
    assert (first["status"], first["ended_at"]) == ("done", format_instant(at(30)))
    assert abs(first["active_s"] - 1800) <= 2
    read_turn(w, write(tmp_path, full), last=report)  # a second run on the full file
    assert tuple(w.rows()[0]) == tuple(first)


def test_a_start_the_transcript_does_not_hold_yet(w: World, tmp_path: Path) -> None:
    w.prompt(0)
    w.stop(30)
    reply = f"{START}\nThe answer."
    assert read_turn(w, write(tmp_path, [user(0)]), last=reply) == []
    row = w.rows()[0]
    assert (row["title"], row["started_at"]) == ("Cycle 1", format_instant(at(0)))
    assert row["declared_s"] == 0


def test_a_line_that_ends_an_older_task_then_ends_nothing_at_its_own_instant(
    w: World, tmp_path: Path
) -> None:
    """As above, but the first end was an older task's: only Cycle 2 was created this turn, and
    it began at that very instant, so the last line's end is refused, never guessed."""
    w.prompt(-20)
    w.line(TaskStart("Older", "bugfix", 20))
    w.stop(-10)
    w.prompt(0)
    w.stop(30)
    turn = [user(0), *work(1), said(10, text(f"{TWO}\nPushed.\nmemjoin: task done"))]
    assert read_turn(w, write(tmp_path, turn), last="Half way.") == ["refused: task:9"]
    assert [(r["title"], r["status"]) for r in w.rows()] == [
        ("Older", "done"),
        ("Cycle 2", "active"),
    ]


def test_a_whole_task_in_the_start_text(w: World, tmp_path: Path) -> None:
    """One text, no tools: the start at the prompt, the end at the Stop, written yet or not."""
    reply = f"{START}\nThe answer.\nmemjoin: task done"
    w.prompt(0)
    w.stop(30)
    cut = write(tmp_path, [user(0)], "cut.jsonl")
    assert read_turn(w, cut, last=reply) + w.line(DONE) == []
    first = [tuple(r) for r in w.rows()]
    assert (w.rows()[0]["started_at"], w.rows()[0]["status"]) == (format_instant(at(0)), "done")
    full = write(tmp_path, [user(0), said(29, text(reply))])
    assert read_turn(w, full, last=reply) == []
    assert [tuple(r) for r in w.rows()] == first
