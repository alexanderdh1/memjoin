"""A new task pauses the older open one in its session (owner, 2026-11-18, decisions "Owner
decisions on findings 9 and 8"; go 2026-11-21): no minute counts for two tasks of one session.
Mostly the older one is a task Claude forgot to close: it stops collecting time and shows as
paused. A `continue` opens a span too, so it pauses the others the same way."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import NoSingleTask, Tasks, apply_marker_tasks, running_task_ids

T0 = datetime(2026, 11, 21, 10, tzinfo=UTC)
CWD = "/home/example/plot-app"
CSV = TaskStart("CSV export", "feature", 45)
TESTS = TaskStart("Fix the tests", "bugfix", 30)
DOCS = TaskStart("Write the README", "writing", 20)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(T0)
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        transcripts = tmp_path / "transcripts"
        transcripts.mkdir()
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, transcripts)

    def at(self, minutes: float) -> datetime:
        when = T0 + timedelta(minutes=minutes)
        self.clock.advance(when - self.clock.now())
        return when

    def session(self, ext: str = "a") -> int:
        return self.sessions.start(ext, cwd=CWD, transcript_src=None, source=StartSource.STARTUP).id

    def prompt(self, minutes: float, ext: str = "a") -> None:
        self.at(minutes)
        self.sessions.prompt(ext, cwd=CWD, transcript_src=None)

    def stop(self, minutes: float, ext: str = "a") -> None:
        self.at(minutes)
        self.sessions.stop(ext, cwd=CWD, transcript_src=None)

    def spans(self, task_id: int) -> list[tuple[int, str, str | None]]:
        rows = self.conn.execute(
            "SELECT session_id, started_at, ended_at FROM task_spans WHERE task_id = ? ORDER BY id",
            (task_id,),
        )
        return [(r[0], r[1], r[2]) for r in rows]

    def active_s(self, task_id: int) -> int:
        return int(
            self.conn.execute("SELECT active_s FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]
        )

    def status(self, task_id: int) -> str:
        return str(
            self.conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]
        )


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def iso(minutes: float) -> str:
    return format_instant(T0 + timedelta(minutes=minutes))


def turn(w: World, start: float, end: float, task: TaskStart, sid: int, ext: str = "a") -> int:
    """One turn whose start line opens `task`; the task starts at the turn's prompt."""
    w.prompt(start, ext)
    task_id = w.tasks.start(task, session_id=sid).task.id
    w.stop(end, ext)
    return task_id


def test_a_new_task_pauses_the_older_one(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 20, CSV, sid)
    b = turn(w, 20, 50, TESTS, sid)
    assert w.spans(a) == [(sid, iso(0), iso(20))]
    assert w.status(a) == "active"
    assert running_task_ids(w.conn) == {b}
    assert w.active_s(a) == 20 * 60
    assert w.tasks.seconds_now(b) == 30 * 60
    assert w.tasks.seconds_now(a) == 20 * 60  # nothing after the pause counts for it


def test_a_mid_turn_line_pauses_at_its_own_instant(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    w.at(25)
    b = w.tasks.start(TESTS, session_id=sid, began=T0 + timedelta(minutes=18)).task.id
    assert w.spans(a)[-1][2] == iso(18)
    assert w.spans(b) == [(sid, iso(18), None)]
    w.stop(25)
    assert w.tasks.seconds_now(a) == 18 * 60  # the turn's prompt (10) to the line (18) too
    again = w.tasks.start(TESTS, session_id=sid, began=T0 + timedelta(minutes=18))
    assert again.repeated
    assert w.spans(a)[-1][2] == iso(18)


def test_a_continue_pauses_the_task_open_now(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    b = turn(w, 10, 20, TESTS, sid)
    w.prompt(20)
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid)
    w.stop(30)
    assert w.spans(b) == [(sid, iso(10), iso(20))]
    assert w.spans(a)[-1] == (sid, iso(20), None)
    assert running_task_ids(w.conn) == {a}
    assert w.status(b) == "active"


def test_a_continue_of_a_task_already_counting_changes_nothing(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    before = w.spans(a)
    w.prompt(10)
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid)
    assert w.spans(a) == before


def test_another_sessions_span_stays_open(w: World) -> None:
    s1, s2 = w.session("a"), w.session("b")
    a = turn(w, 0, 10, CSV, s1, "a")
    w.prompt(10, "b")
    w.tasks.apply(TaskChange(a, "continue"), session_id=s2)
    w.stop(15, "b")
    b = turn(w, 20, 30, TESTS, s1, "a")
    assert w.spans(a) == [(s1, iso(0), iso(20)), (s2, iso(10), None)]
    assert running_task_ids(w.conn) == {a, b}


def test_a_repeated_start_closes_nothing_more(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    b = w.tasks.start(TESTS, session_id=sid).task.id
    paused = w.spans(a)
    w.at(12)
    again = w.tasks.start(TESTS, session_id=sid)
    assert again.repeated
    assert again.task.id == b
    assert w.spans(a) == paused


def test_an_end_without_an_id_ends_the_newer_task(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    b = turn(w, 10, 20, TESTS, sid)
    w.prompt(25)
    ended = w.tasks.apply(TaskChange(None, "done"), session_id=sid)
    assert ended.id == b
    assert w.status(a) == "active"
    assert w.spans(a) == [(sid, iso(0), iso(10))]  # still paused


def test_done_then_a_new_task_pauses_nothing_else(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    w.tasks.apply(TaskChange(a, "done"), session_id=sid)
    c = w.tasks.start(DOCS, session_id=sid).task.id
    assert w.status(a) == "done"
    assert running_task_ids(w.conn) == {c}


def test_a_refused_start_pauses_nothing(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    with pytest.raises(InvalidOperation):
        w.tasks.start(TaskStart("x", "no-such-kind", 30), session_id=sid)
    assert w.spans(a) == [(sid, iso(0), None)]


def test_every_older_open_task_is_paused(w: World) -> None:
    """A state from before this rule: two tasks open at once in one session."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    b = w.tasks.start(TESTS, session_id=sid).task.id
    w.conn.execute(  # reopen a's span, as the old rule left it
        "UPDATE task_spans SET ended_at = NULL WHERE task_id = ?", (a,)
    )
    w.stop(15)
    c = turn(w, 20, 30, DOCS, sid)
    assert w.spans(a)[-1][2] == iso(20)
    assert w.spans(b)[-1][2] == iso(20)
    assert running_task_ids(w.conn) == {c}


def test_the_id_less_chain_ends_the_only_open_task_then_opens_the_next(w: World) -> None:
    """`memjoin: task done · task+ "C"`: A is the only open task, ends `done`; C opens."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    w.tasks.apply(TaskChange(None, "done"), session_id=sid)
    c = w.tasks.start(DOCS, session_id=sid).task.id
    assert w.status(a) == "done"
    assert running_task_ids(w.conn) == {c}


def test_a_replay_after_start_and_continue_is_stable(w: World) -> None:
    """Review: a Stop run twice repeats `task+ B` and `task tA continue`; neither re-pauses."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    w.at(20)
    b = w.tasks.start(TESTS, session_id=sid, began=T0 + timedelta(minutes=12)).task.id
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid, at=T0 + timedelta(minutes=15))
    first = (w.spans(a), w.spans(b))
    assert w.tasks.start(TESTS, session_id=sid, began=T0 + timedelta(minutes=12)).repeated
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid, at=T0 + timedelta(minutes=15))
    assert (w.spans(a), w.spans(b)) == first
    assert first[1] == [(sid, iso(12), iso(15))]
    assert first[0][-1] == (sid, iso(15), None)


def test_a_start_and_a_continue_at_one_instant_the_later_wins(w: World) -> None:
    """`task+ B · task tA continue` on one line: both at the turn's prompt; the one applied
    last counts, the other keeps a 0 s span and stays active (nothing drops it)."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.tasks.apply(TaskChange(a, "done"), session_id=sid)  # closed, then reopened below
    w.prompt(10)
    b = w.tasks.start(TESTS, session_id=sid).task.id
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid)
    w.stop(20)
    assert w.spans(b) == [(sid, iso(10), iso(10))]
    assert w.status(b) == "active"
    assert w.tasks.seconds_now(b) == 0
    assert running_task_ids(w.conn) == {a}
    assert w.tasks.seconds_now(a) == 20 * 60


def test_a_paused_task_continued_gets_no_reopened_event(w: World) -> None:
    """A paused task is still active: `continue` only opens a span ("reopened" is for an ended
    one)."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    turn(w, 10, 20, TESTS, sid)
    w.prompt(20)
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid)
    actions = [
        r[0] for r in w.conn.execute("SELECT action FROM record_events WHERE task_id = ?", (a,))
    ]
    assert actions == ["created"]


# --- the `pause` marker (owner, 2026-12-01; decisions "A `pause` marker for tasks") ---

READING = TaskStart("Chapter 3", "reading", 60, pace="user")


def pause(w: World, task_id: int | None, sid: int, at: float | None = None) -> None:
    when = None if at is None else T0 + timedelta(minutes=at)
    w.tasks.apply(TaskChange(task_id, "pause"), session_id=sid, at=when)


def stop_waiting(w: World, minutes: float, wait_min: int) -> None:
    w.at(minutes)
    w.sessions.stop("a", cwd=CWD, transcript_src=None, window_s=wait_min * 60)


def test_a_pause_at_the_stop_stops_the_clock(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    pause(w, a, sid)
    assert w.spans(a) == [(sid, iso(0), iso(10))]
    assert w.status(a) == "active"
    assert w.active_s(a) == 10 * 60  # stored at the pause
    assert running_task_ids(w.conn) == set()
    w.prompt(40)
    w.stop(41)
    assert w.tasks.seconds_now(a) == 10 * 60  # the break and the later turn count nothing


def test_a_pause_cuts_a_carried_wait_and_wins_over_one_in_the_same_reply(w: World) -> None:
    """A user-paced reading: the `wait 30m` before carries to the gap after 5 (15 min, all
    counted); the pause at 25, in a reply that also says `wait 30m`, ends the span there, so
    the 45 min after it count nothing."""
    sid = w.session()
    w.prompt(0)
    a = w.tasks.start(READING, session_id=sid).task.id
    stop_waiting(w, 5, 30)
    w.prompt(20)
    stop_waiting(w, 25, 30)
    pause(w, a, sid)
    w.prompt(70)
    w.stop(71)
    assert w.tasks.seconds_now(a) == 25 * 60


def test_a_continue_after_a_pause_opens_a_new_span(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    pause(w, a, sid)
    w.prompt(40)
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid)
    w.stop(50)
    assert w.spans(a) == [(sid, iso(0), iso(10)), (sid, iso(40), None)]
    assert w.tasks.seconds_now(a) == 20 * 60


def test_a_pause_with_no_span_here_changes_nothing(w: World) -> None:
    s1, s2 = w.session("a"), w.session("b")
    a = turn(w, 0, 10, CSV, s2, "b")
    w.prompt(10, "a")
    w.stop(12, "a")
    paused = w.tasks.apply(TaskChange(a, "pause"), session_id=s1)
    assert paused.status == "active"
    assert w.spans(a) == [(s2, iso(0), None)]
    assert running_task_ids(w.conn) == {a}


def test_a_pause_of_an_ended_task_is_refused(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.tasks.apply(TaskChange(a, "done"), session_id=sid)
    with pytest.raises(InvalidOperation):
        pause(w, a, sid)


def test_a_pause_of_an_unknown_task_is_refused(w: World) -> None:
    sid = w.session()
    w.prompt(0)
    with pytest.raises(RecordNotFound):
        pause(w, 99, sid)


def test_a_replayed_mid_turn_pause_of_a_task_ended_since_changes_nothing(w: World) -> None:
    """A mid-turn pause at 15, then `task done` at the Stop; the Stop runs twice: the pause
    replays on a task ended after its instant, a repeat (as an end's), not a refusal."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    w.at(20)
    pause(w, a, sid, at=15)
    w.stop(20)
    w.tasks.apply(TaskChange(a, "done"), session_id=sid)
    spans = w.spans(a)
    pause(w, a, sid, at=15)
    assert (w.status(a), w.spans(a)) == ("done", spans)
    assert spans == [(sid, iso(0), iso(15))]


def test_a_bare_pause_takes_the_only_task_open_here(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    pause(w, None, sid)
    assert w.spans(a) == [(sid, iso(0), iso(10))]
    with pytest.raises(NoSingleTask):
        pause(w, None, sid)  # nothing open here now


def test_a_bare_pause_with_two_tasks_open_here_is_refused(w: World) -> None:
    """A state from before the one-task rule, built as data."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    b = turn(w, 10, 20, TESTS, sid)
    w.conn.execute("UPDATE task_spans SET ended_at = NULL WHERE task_id = ?", (a,))
    with pytest.raises(NoSingleTask):
        pause(w, None, sid)
    assert running_task_ids(w.conn) == {a, b}


def test_a_pause_replayed_at_the_same_stop_changes_nothing(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    pause(w, a, sid)
    pause(w, a, sid)
    assert w.spans(a) == [(sid, iso(0), iso(10))]


def test_a_replayed_continue_and_pause_count_the_same_time(w: World) -> None:
    """Mid-turn `continue` at 20 and `pause` at 30, replayed by a second Stop run: a second
    span may be written, but spans are unioned, so the time stays the same (review, T6b)."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    pause(w, a, sid)
    w.prompt(18)
    w.at(35)
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid, at=T0 + timedelta(minutes=20))
    pause(w, a, sid, at=30)
    w.stop(35)
    first = w.tasks.seconds_now(a)
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid, at=T0 + timedelta(minutes=20))
    pause(w, a, sid, at=30)
    assert first == 20 * 60
    assert w.tasks.seconds_now(a) == first
    assert w.tasks.recompute(a) == first
    assert running_task_ids(w.conn) == set()


@pytest.mark.parametrize(("at", "ends"), [(18, 18), (5, 10)])
def test_a_mid_turn_pause_ends_the_span_at_its_instant(w: World, at: float, ends: float) -> None:
    """At the line's instant, clamped to the turn (its prompt at 10)."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    w.at(25)
    pause(w, a, sid, at=at)
    assert w.spans(a) == [(sid, iso(0), iso(ends))]


def test_a_mid_turn_pause_then_a_continue_at_the_stop_counts_the_whole_turn(w: World) -> None:
    """The `continue` at the Stop opens its span at the turn's prompt (as any continue), so the
    stretch after the pause counts again: Claude worked on through the turn (review, T8b)."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    w.prompt(10)
    w.at(30)
    pause(w, a, sid, at=15)
    w.stop(30)
    w.tasks.apply(TaskChange(a, "continue"), session_id=sid)
    assert w.spans(a) == [(sid, iso(0), iso(15)), (sid, iso(10), None)]
    assert w.tasks.seconds_now(a) == 30 * 60


def test_a_pause_then_a_continue_on_one_line_keeps_the_pause(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    items = [TaskChange(a, "pause"), TaskChange(a, "continue")]
    notes = apply_marker_tasks(w.tasks, items, session_id=sid)
    assert notes == ["ignored: task:16"]  # `task t1 continue`
    assert w.spans(a) == [(sid, iso(0), iso(10))]


def test_a_continue_then_a_pause_on_one_line_counts_the_turn(w: World) -> None:
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    pause(w, a, sid)
    w.prompt(40)
    w.stop(50)
    items = [TaskChange(a, "continue"), TaskChange(a, "pause")]
    assert apply_marker_tasks(w.tasks, items, session_id=sid) == []
    assert w.spans(a) == [(sid, iso(0), iso(10)), (sid, iso(40), iso(50))]
    assert w.tasks.seconds_now(a) == 20 * 60


def test_a_pause_then_a_done_on_one_line_keeps_the_task_open(w: World) -> None:
    """The one-change-per-task rule: only an end after a `continue` may follow."""
    sid = w.session()
    a = turn(w, 0, 10, CSV, sid)
    items = [TaskChange(a, "pause"), TaskChange(a, "done")]
    assert apply_marker_tasks(w.tasks, items, session_id=sid) == ["ignored: task:12"]
    assert w.status(a) == "active"


def test_a_refused_bare_pause_raises_the_refused_end_notice(w: World) -> None:
    sid = w.session()
    w.prompt(0)
    w.stop(5)
    calls: list[int] = []
    notes = apply_marker_tasks(
        w.tasks,
        [TaskChange(None, "pause")],
        session_id=sid,
        on_refused_end=lambda: calls.append(1),
    )
    assert (notes, calls) == (["refused: task:10"], [1])


def test_a_turn_paused_at_its_stop_is_covered(w: World) -> None:
    """No untimed-work notice: the span covers the turn up to the Stop. A control session
    with the same long turn and no task gets the notice."""
    s1, s2 = w.session("a"), w.session("b")
    w.prompt(0, "a")
    a = w.tasks.start(CSV, session_id=s1).task.id
    w.stop(15, "a")
    pause(w, a, s1)
    assert not w.tasks.untimed_turn(s1)
    w.prompt(20, "b")
    w.stop(35, "b")
    assert w.tasks.untimed_turn(s2)
