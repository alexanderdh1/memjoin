"""An untimed turn (owner, 2026-11-17): 10+ min of work at a Stop with no task of this session
over it. The hook tells Claude at the next prompt, so a missed start line shows at once."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import UNTIMED_TURN_S, Tasks

T0 = datetime(2026, 11, 5, 9, tzinfo=UTC)
CWD = "/home/example/plot-app"
CSV = TaskStart("CSV export", "feature", 45)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(at(-10_000))
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, tmp_path / "transcripts")
        self.sid = self.open("a")

    def open(self, ext_id: str) -> int:
        self.sessions.start(ext_id, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
        return self.sessions.get(ext_id).id

    def now(self, seconds: float) -> None:
        self.clock.advance(at(seconds) - self.clock.now())

    def prompt(self, seconds: float, ext_id: str = "a") -> None:
        self.now(seconds)
        self.sessions.prompt(ext_id, cwd=CWD, transcript_src=None)

    def stop(self, seconds: float, ext_id: str = "a") -> None:
        self.now(seconds)
        self.sessions.stop(ext_id, cwd=CWD, transcript_src=None)

    def turn(self, start: float, end: float) -> None:
        self.prompt(start)
        self.stop(end)

    def untimed(self) -> bool:
        return self.tasks.untimed_turn(self.sid)


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def test_a_long_turn_with_no_task_is_untimed(w: World) -> None:
    w.turn(0, 12 * 60)
    assert w.untimed()


@pytest.mark.parametrize(("seconds", "untimed"), [(599, False), (600, True), (601, True)])
def test_the_threshold_is_ten_minutes_of_work(w: World, seconds: int, untimed: bool) -> None:
    assert UNTIMED_TURN_S == 600
    w.turn(0, seconds)
    assert w.untimed() is untimed


def test_a_task_started_this_turn_times_it(w: World) -> None:
    w.prompt(0)
    w.tasks.start(CSV, session_id=w.sid, forecast=True)  # the start line
    w.stop(12 * 60)
    assert not w.untimed()


def test_a_task_open_from_an_earlier_turn_times_it(w: World) -> None:
    w.prompt(-600)
    w.tasks.start(CSV, session_id=w.sid)
    w.stop(-590)
    w.turn(0, 12 * 60)
    assert not w.untimed()


@pytest.mark.parametrize("when", ["mid-turn", "at the stop"])
def test_a_task_ended_in_the_turn_timed_part_of_it(w: World, when: str) -> None:
    w.prompt(-600)
    task = w.tasks.start(CSV, session_id=w.sid).task
    w.stop(-590)
    w.prompt(0)
    if when == "mid-turn":
        w.now(300)
        w.tasks.apply(TaskChange(task.id, "done"), session_id=w.sid, at=at(300))
        w.stop(12 * 60)
    else:
        w.stop(12 * 60)
        w.tasks.apply(TaskChange(task.id, "done"), session_id=w.sid)  # the reply's `task done`
    assert not w.untimed()


@pytest.mark.parametrize(("ended", "untimed"), [(0, True), (1, False), (2, False)])
def test_a_task_ended_by_the_prompts_second_is_no_task_of_the_turn(
    w: World, ended: int, untimed: bool
) -> None:
    """As A3.8: ended at or before the prompt's instant is no task of this turn."""
    w.prompt(-600)
    task = w.tasks.start(CSV, session_id=w.sid).task
    w.stop(-590)
    w.prompt(0)
    w.now(ended)
    w.tasks.apply(TaskChange(task.id, "done"), session_id=w.sid, at=at(ended))
    w.stop(12 * 60)
    assert w.untimed() is untimed


def test_an_approval_wait_is_no_work(w: World) -> None:
    use = {"type": "tool_use", "id": "p", "name": "Bash", "input": {}}
    lines: list[dict[str, Any]] = [
        {"type": "assistant", "timestamp": format_instant(at(120)), "message": {"content": [use]}},
        {
            "type": "user",
            "timestamp": format_instant(at(720)),
            "permissionDecision": {"source": "user_temporary"},
            "message": {"content": [{"type": "tool_result", "tool_use_id": "p"}]},
        },
    ]
    path = w.tmp / "live.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    w.conn.execute("UPDATE sessions SET transcript_src = ? WHERE id = ?", (str(path), w.sid))
    w.turn(0, 15 * 60)  # 15 min, 10 of them waiting on the user
    assert not w.untimed()


def test_a_paused_task_of_an_earlier_session_doesnt_time_it(w: World) -> None:
    old = w.open("old")
    w.prompt(-7200, "old")
    w.tasks.start(CSV, session_id=old)
    w.stop(-7000, "old")
    w.tasks.close_spans(old)  # that session ended; the task stays active
    w.turn(0, 12 * 60)
    assert w.untimed()


def test_a_task_running_in_another_live_session_doesnt_time_this_one(w: World) -> None:
    other = w.open("b")
    w.prompt(-10, "b")
    w.tasks.start(CSV, session_id=other)  # open over this whole turn
    w.turn(0, 12 * 60)
    assert w.untimed()


def test_a_retracted_task_doesnt_time_it(w: World) -> None:
    w.prompt(0)
    task = w.tasks.start(CSV, session_id=w.sid).task
    w.stop(12 * 60)
    w.conn.execute("UPDATE tasks SET record_status = 'retracted' WHERE id = ?", (task.id,))
    assert w.untimed()


def test_a_repeated_stop_is_checked_once(w: World) -> None:
    w.turn(0, 12 * 60)
    assert w.untimed()
    w.stop(12 * 60 + 5)
    assert not w.untimed()


def test_no_stop_yet_is_no_untimed_turn(w: World) -> None:
    w.prompt(0)
    w.now(12 * 60)
    assert not w.untimed()


def test_a_stop_stamped_before_its_prompt_is_no_untimed_turn(w: World) -> None:
    w.prompt(12 * 60)
    behind = Sessions(w.conn, FixedClock(at(0)))  # a clock set back
    behind.stop("a", cwd=CWD, transcript_src=None)
    assert not w.untimed()


# --- summed over turns (owner, 2026-11-18): Claude's work since the last covered turn ---

MIN = 60


def turns(w: World, *minutes: float, gap: float = 1) -> list[bool]:
    """Turns of the given minutes of Claude's work, `gap` minutes apart; the notice per Stop."""
    out = []
    t = 0.0
    for m in minutes:
        w.turn(t * MIN, (t + m) * MIN)
        out.append(w.untimed())
        t += m + gap
    return out


@pytest.mark.parametrize(
    ("minutes", "fired"),
    [
        ((6, 6), [False, True]),
        ((4, 4, 4), [False, False, True]),
        ((6, 6, 3, 6), [False, True, False, True]),  # 12, 15, 21: every ten minutes again
        ((5, 4.99), [False, False]),
        ((5, 5), [False, True]),  # on the boundary
        ((25, 1 / 60), [True, False]),  # one crossing per Stop, however long
        ((10,), [True]),
    ],
)
def test_claudes_work_adds_up_over_untimed_turns(
    w: World, minutes: tuple[float, ...], fired: list[bool]
) -> None:
    assert turns(w, *minutes) == fired


def test_the_users_gaps_never_count(w: World) -> None:
    assert turns(w, 6, 5, gap=30) == [False, True]


def test_a_covered_turn_starts_the_sum_afresh(w: World) -> None:
    w.turn(0, 6 * MIN)
    w.prompt(7 * MIN)
    task = w.tasks.start(CSV, session_id=w.sid, forecast=True).task
    w.stop(13 * MIN)
    w.tasks.apply(TaskChange(task.id, "done"), session_id=w.sid)  # opened and done in it
    assert not w.untimed()
    w.turn(14 * MIN, 20 * MIN)
    assert not w.untimed()  # 6 since the covered turn
    w.turn(21 * MIN, 25 * MIN)
    assert w.untimed()  # 10


def test_a_task_covering_part_of_a_turn_covers_it(w: World) -> None:
    w.turn(0, 6 * MIN)
    w.prompt(7 * MIN)
    task = w.tasks.start(CSV, session_id=w.sid, forecast=True).task
    w.now(8 * MIN)
    w.tasks.apply(TaskChange(task.id, "dropped"), session_id=w.sid, at=at(8 * MIN))
    w.stop(13 * MIN)
    assert not w.untimed()
    assert turns_from(w, 14, 6) is False


def turns_from(w: World, start: float, minutes: float) -> bool:
    w.turn(start * MIN, (start + minutes) * MIN)
    return w.untimed()


def test_a_covered_turn_is_never_untimed_however_much_came_before(w: World) -> None:
    assert turns(w, 9) == [False]
    w.prompt(10 * MIN)
    w.tasks.start(CSV, session_id=w.sid, forecast=True)
    w.stop(25 * MIN)
    assert not w.untimed()


def test_sessions_sum_on_their_own(w: World) -> None:
    other = w.open("b")
    w.turn(0, 6 * MIN)
    w.prompt(7 * MIN, "b")
    w.stop(13 * MIN, "b")
    assert not w.tasks.untimed_turn(other)
    w.turn(14 * MIN, 18 * MIN)
    assert w.untimed()  # 6 + 4 in session a; b's 6 count only for b


def test_an_end_and_resume_dont_reset_the_sum(w: World) -> None:
    w.turn(0, 6 * MIN)
    w.sessions.end("a", reason="other", cwd=CWD, transcript_src=None)
    w.turn(10 * MIN, 14 * MIN)
    assert w.untimed()


def test_an_interrupted_turn_is_left_out(w: World) -> None:
    w.turn(0, 6 * MIN)
    w.prompt(7 * MIN)  # Esc: no Stop, so its 5 min are the user's
    w.turn(12 * MIN, 15 * MIN)
    assert not w.untimed()  # 6 + 3
    w.turn(16 * MIN, 17 * MIN)
    assert w.untimed()  # 10


def wait(w: World, start: float, end: float) -> None:
    """An approval the user answered, from `start` to `end` minutes, in the live transcript."""
    use = {"type": "tool_use", "id": f"p{start}", "name": "Bash", "input": {}}
    lines: list[dict[str, Any]] = [
        {
            "type": "assistant",
            "timestamp": format_instant(at(start * MIN)),
            "message": {"content": [use]},
        },
        {
            "type": "user",
            "timestamp": format_instant(at(end * MIN)),
            "permissionDecision": {"source": "user_temporary"},
            "message": {"content": [{"type": "tool_result", "tool_use_id": f"p{start}"}]},
        },
    ]
    path = w.tmp / "live.jsonl"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(old + "".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    w.conn.execute("UPDATE sessions SET transcript_src = ? WHERE id = ?", (str(path), w.sid))


@pytest.mark.parametrize(("waited", "fired"), [(4, True), (6, False)])
def test_waits_come_off_the_sum(w: World, waited: float, fired: bool) -> None:
    w.turn(0, 6 * MIN)
    wait(w, 8, 8 + waited)
    w.turn(7 * MIN, 16 * MIN)  # 9 min, `waited` of them waiting on the user
    assert w.untimed() is fired


def test_a_raw_sum_over_ten_minutes_net_under_is_no_notice(w: World) -> None:
    wait(w, 7, 8)
    assert turns(w, 5, 5) == [False, False]  # 5 + (5 - 1) = 9


def test_under_ten_raw_minutes_no_transcript_is_read(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: object) -> None:
        raise AssertionError("read a transcript")

    monkeypatch.setattr(w.tasks, "_freshest_lines", boom)
    assert turns(w, 4, 5) == [False, False]
