"""The wait carry-over and the alone / with-Claude split in stored task time (owner,
2026-11-18): a user-paced task carries the last declared wait over its span, and a reading or
exercise task at the user's pace stores its alone time; others keep today's rule and NULL."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.task_kinds import Pace
from memjoin.core.tasks import Tasks

T0 = datetime(2026, 11, 18, 9, tzinfo=UTC)
CWD = "/home/example/plot-app"
MIN = 60


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(T0 - timedelta(days=1))
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, tmp_path / "transcripts")
        self.n = 0

    def now(self, base: datetime, minutes: float) -> None:
        self.clock.advance(base + timedelta(minutes=minutes) - self.clock.now())

    def essay(self, kind: str, *, finish: bool = True, pace: Pace | None = None) -> int:
        """The owner's essay in its own session: the opening reply declares `wait 15m` (stop at
        1), a discussion reply at 6→7 declares none, 15 min reading, the last reply 22→23."""
        self.n += 1
        ext, base = f"s{self.n}", T0 + timedelta(hours=self.n)
        self.now(base, 0)
        self.sessions.start(ext, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
        sid = self.sessions.get(ext).id
        self.sessions.prompt(ext, cwd=CWD, transcript_src=None)
        started = self.tasks.start(
            TaskStart("Essay", kind, 15, pace=pace), session_id=sid, forecast=True
        )
        self.now(base, 1)
        self.sessions.stop(ext, cwd=CWD, transcript_src=None, window_s=15 * MIN)
        for prompt, stop in ((6, 7), (22, 23)):
            self.now(base, prompt)
            self.sessions.prompt(ext, cwd=CWD, transcript_src=None)
            if not finish and prompt == 22:
                return started.task.id
            self.now(base, stop)
            self.sessions.stop(ext, cwd=CWD, transcript_src=None)
        self.tasks.apply(TaskChange(started.task.id, "done"), session_id=sid)
        return started.task.id

    def stored(self, task_id: int) -> int:
        row = self.conn.execute("SELECT active_s FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return int(row[0])

    def alone(self, task_id: int) -> int | None:
        row = self.conn.execute("SELECT alone_s FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return None if row[0] is None else int(row[0])


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


CARRIED = (1 + 5 + 1 + 15 + 1) * MIN  # the 15 min of reading count in full
TODAYS = (1 + 5 + 1 + 5 + 1) * MIN  # cut to the default w


def test_a_user_paced_task_carries_the_wait_and_claudes_pace_does_not(w: World) -> None:
    reading = w.essay("reading")  # pace user by default
    feature = w.essay("feature")  # pace claude
    assert w.stored(reading) == CARRIED
    assert w.stored(feature) == TODAYS


def test_parts_agree_with_the_stored_time(w: World) -> None:
    """So `time-check` doesn't count a carried task as stale."""
    reading = w.essay("reading")
    parts = w.tasks.parts(reading)
    assert parts.total_s == w.stored(reading)
    assert parts.declared_s == 5 * MIN  # the carried gap isn't flagged declared


def test_seconds_now_carries_for_an_open_task(w: World) -> None:
    reading = w.essay("reading", finish=False)  # now: the prompt at 22
    assert w.tasks.seconds_now(reading) == (1 + 5 + 1 + 15) * MIN


def test_recompute_all_brings_old_times_up_to_the_rule(w: World) -> None:
    reading, feature = w.essay("reading"), w.essay("feature")
    w.conn.execute("UPDATE tasks SET active_s = ?, alone_s = NULL WHERE id = ?", (TODAYS, reading))
    w.conn.commit()
    assert w.tasks.recompute_all() == 2
    assert (w.stored(reading), w.stored(feature)) == (CARRIED, TODAYS)
    assert w.tasks.recompute_all() == 2  # idempotent
    assert (w.stored(reading), w.stored(feature)) == (CARRIED, TODAYS)


# --- the alone / with-Claude split ---

ALONE = (5 + 14) * MIN  # the declared gap 1→6; the carried reading 7→22 less its first minute


@pytest.mark.parametrize(
    ("kind", "pace", "expected"),
    [
        ("reading", None, ALONE),
        ("exercise", None, ALONE),
        ("reading", "claude", None),
        ("admin", "user", None),
        ("feature", None, None),
    ],
)
def test_only_reading_and_exercise_at_the_users_pace_store_alone_time(
    w: World, kind: str, pace: Pace | None, expected: int | None
) -> None:
    task_id = w.essay(kind, pace=pace)
    assert w.alone(task_id) == expected


def test_parts_agree_with_the_stored_alone_time(w: World) -> None:
    reading = w.essay("reading")
    assert w.tasks.parts(reading).alone_s == w.alone(reading)


def test_an_open_task_stores_its_alone_time_so_far(w: World) -> None:
    reading = w.essay("reading", finish=False)  # the open span ends at the last event, 22
    w.tasks.recompute(reading)
    assert (w.stored(reading), w.alone(reading)) == ((1 + 5 + 1 + 15) * MIN, ALONE)


def test_recompute_all_fills_and_clears_alone_time(w: World) -> None:
    reading, feature = w.essay("reading"), w.essay("feature")
    w.conn.execute("UPDATE tasks SET alone_s = NULL WHERE id = ?", (reading,))
    w.conn.execute("UPDATE tasks SET alone_s = 0 WHERE id = ?", (feature,))  # out of scope
    retracted = w.essay("exercise")
    w.conn.execute("UPDATE tasks SET record_status = 'retracted' WHERE id = ?", (retracted,))
    w.conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, pace, estimate_min, status, started_at, "
        "ended_at, active_s, recorded_at) "
        "VALUES (?, 'x', 'reading', 'build', 'user', 10, 'done', ?, ?, 0, ?)",
        ("00000000-0000-4000-8000-000000000000", *["2026-11-18T09:00:00Z"] * 3),
    )
    w.conn.commit()
    assert w.tasks.recompute_all() == 4
    assert (w.alone(reading), w.alone(feature), w.alone(retracted)) == (ALONE, None, ALONE)
    assert w.alone(4) == 0  # no spans: zero, not unknown
    assert w.tasks.recompute_all() == 4
    assert w.alone(reading) == ALONE
