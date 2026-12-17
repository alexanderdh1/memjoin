"""A task names the past task it most resembles (phase 4 cycle 12b, the storage layer)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from memjoin.core.calibration import is_sample
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import MAX_ID, new_uuid
from memjoin.core.marker import TaskStart
from memjoin.core.memory import EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.task_kinds import Pace
from memjoin.core.tasks import Tasks, apply_marker_tasks, past_samples, sample_folders

T0 = datetime(2026, 11, 10, 9, tzinfo=UTC)
AT = "2026-11-05T12:00:00Z"
CWD = "/home/example/plot-app"
STATED = Provenance(Source.STATED)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(T0)
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, tmp_path / "transcripts")

    def session(self) -> int:
        session = self.sessions.start(
            "a", cwd=CWD, transcript_src=None, source=StartSource.STARTUP, model=None
        )
        self.sessions.prompt("a", cwd=CWD, transcript_src=None)
        return session.id

    def past(self, kind: str = "feature", **kw: object) -> int:
        """A finished task of Claude's pace, a sample unless `kw` says otherwise."""
        values: dict[str, object] = {
            "uuid": new_uuid(),
            "title": "x",
            "kind": kind,
            "mode": "build",
            "estimate_min": 30.0,
            "declared_s": 0,
            "status": "done",
            "started_at": AT,
            "ended_at": AT,
            "active_s": 1800,
            "recorded_at": AT,
        } | kw
        cur = self.conn.execute(
            f"INSERT INTO tasks ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
            list(values.values()),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def stored_like(self, task_id: int) -> int | None:
        row = self.conn.execute(
            "SELECT like_task_id FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return cast("int | None", row[0])


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def start(like: int | None, title: str = "CSV export", kind: str = "feature") -> TaskStart:
    return TaskStart(title, kind, 45, like=like)


# --- stored ---


def test_a_like_naming_a_sample_is_stored(w: World) -> None:
    named = w.past()
    started = w.tasks.start(start(named), session_id=w.session())
    assert started.like_unknown is False
    assert started.task.like_task_id == named
    assert w.tasks.task(started.task.id).like_task_id == named
    assert w.stored_like(started.task.id) == named


def test_two_tasks_name_their_own_samples(w: World) -> None:
    first, second = w.past(), w.past()
    sid = w.session()
    a = w.tasks.start(start(first, "A"), session_id=sid).task
    b = w.tasks.start(start(second, "B"), session_id=sid).task
    assert (a.like_task_id, b.like_task_id) == (first, second)


def test_no_like_stores_none_and_flags_nothing(w: World) -> None:
    started = w.tasks.start(start(None), session_id=w.session())
    assert (started.task.like_task_id, started.like_unknown) == (None, False)


def test_the_start_line_path_stores_it_too(w: World) -> None:
    named = w.past()
    task = w.tasks.start(start(named), session_id=w.session(), forecast=True).task
    assert task.like_task_id == named


def test_another_kind_of_the_same_pace_is_accepted(w: World) -> None:
    named = w.past("bugfix")
    assert w.tasks.start(start(named), session_id=w.session()).task.like_task_id == named


def test_a_sample_from_another_project_is_accepted(w: World) -> None:
    memory = Memory(w.conn, w.clock)
    other = memory.add_episode(EpisodeKind.PROJECT, "other", provenance=STATED, path="/other")
    named = w.past(episode_id=other.id)
    assert w.tasks.start(start(named), session_id=w.session()).task.like_task_id == named


# --- not a sample of the pace: only the like goes ---


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "active", "ended_at": None},
        {"status": "dropped"},
        {"record_status": "retracted"},
        {"pace": "user"},
        {"estimate_min": None},
        {"active_s": 59},
        {"declared_s": 1800},  # declared in hindsight
    ],
)
def test_a_like_that_is_no_sample_drops_only_itself(w: World, overrides: dict[str, object]) -> None:
    named = w.past("feature", **overrides)
    started = w.tasks.start(start(named), session_id=w.session())
    assert (started.task.like_task_id, started.like_unknown) == (None, True)
    assert started.task.status == "active"


@pytest.mark.parametrize("missing", [999, MAX_ID])
def test_an_unknown_id_drops_only_itself(w: World, missing: int) -> None:
    started = w.tasks.start(start(missing), session_id=w.session())
    assert (started.task.like_task_id, started.like_unknown) == (None, True)


def test_a_task_cannot_name_itself(w: World) -> None:
    next_id = w.past() + 1
    started = w.tasks.start(start(next_id), session_id=w.session())
    assert started.task.id == next_id
    assert (started.task.like_task_id, started.like_unknown) == (None, True)


@pytest.mark.parametrize("overrides", [{"active_s": 60}, {"declared_s": 1799}])
def test_the_edges_of_a_sample_are_accepted(w: World, overrides: dict[str, object]) -> None:
    named = w.past("feature", **overrides)
    assert w.tasks.start(start(named), session_id=w.session()).task.like_task_id == named


# --- whose pace ---


def test_by_user_names_a_sample_of_the_users_pace(w: World) -> None:
    named = w.past(pace="user")
    item = TaskStart("x", "feature", 45, pace="user", like=named)
    assert w.tasks.start(item, session_id=w.session()).task.like_task_id == named


def test_a_reading_names_the_users_pace_by_default(w: World) -> None:
    named = w.past("reading", pace="user")
    assert w.tasks.start(start(named, kind="reading"), session_id=w.session()).like_unknown is False


def test_a_plain_feature_cannot_name_the_users_pace(w: World) -> None:
    named = w.past("reading", pace="user")
    assert w.tasks.start(start(named), session_id=w.session()).like_unknown is True


# --- is_sample itself, and when it runs ---


@pytest.mark.parametrize("pace", ["claude", "user"])
def test_is_sample_answers_for_one_pace(w: World, pace: Pace) -> None:
    named = w.past(pace="user")
    assert is_sample(w.conn, named, pace) is (pace == "user")


def test_the_check_runs_inside_the_inserts_transaction(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    named = w.past()
    sid = w.session()
    seen: list[bool] = []

    def spy(conn: sqlite3.Connection, task_id: int, pace: Pace) -> bool:
        seen.append(conn.in_transaction)
        return True

    monkeypatch.setattr("memjoin.core.tasks.is_sample", spy)
    w.tasks.start(start(named), session_id=sid)
    # stored and predicted from the same check (`predict_start`), both inside the transaction
    assert seen == [True, True]


# --- the log ---


def test_an_unknown_like_is_noted_by_length_and_blocks_nothing(w: World) -> None:
    sid = w.session()
    notes = apply_marker_tasks(
        w.tasks,
        [start(987654, "Secret title"), TaskStart("Docs", "writing", 20)],
        session_id=sid,
    )
    assert notes == ["unknown like: like:7"]
    assert "Secret" not in " ".join(notes)
    assert "987654" not in " ".join(notes)
    assert w.conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 2


def test_a_like_the_marker_already_dropped_gets_no_note(w: World) -> None:
    assert apply_marker_tasks(w.tasks, [start(None)], session_id=w.session()) == []


# --- the same task again ---


def test_a_repeat_does_not_fill_in_a_like(w: World) -> None:
    named = w.past()
    sid = w.session()
    first = w.tasks.start(start(None), session_id=sid).task
    again = w.tasks.start(start(named), session_id=sid)
    assert again.repeated is True
    assert (again.task.id, again.task.like_task_id) == (first.id, None)


def test_a_repeat_does_not_change_a_like(w: World) -> None:
    one, two = w.past(), w.past()
    sid = w.session()
    first = w.tasks.start(start(one), session_id=sid).task
    again = w.tasks.start(start(two), session_id=sid)
    assert (again.task.id, again.task.like_task_id) == (first.id, one)


def test_a_repeat_with_a_bad_like_flags_nothing(w: World) -> None:
    named = w.past()
    sid = w.session()
    w.tasks.start(start(named), session_id=sid)
    again = w.tasks.start(start(999), session_id=sid)
    assert (again.repeated, again.like_unknown, again.task.like_task_id) == (True, False, named)


# --- other callers, and afterwards ---


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "7", MAX_ID + 1])
def test_a_like_that_is_no_positive_id_is_refused_for_other_callers(
    w: World, value: object
) -> None:
    with pytest.raises(InvalidOperation, match="like"):
        w.tasks.start(start(cast("int", value)), session_id=w.session())


# --- the card's samples ---


def span(w: World, task_id: int, session_id: int) -> None:
    w.conn.execute(
        "INSERT INTO task_spans (task_id, session_id, started_at, ended_at) VALUES (?, ?, ?, ?)",
        (task_id, session_id, AT, AT),
    )


def test_past_samples_are_the_samples_of_both_paces_newest_first(w: World) -> None:
    oldest = w.past()
    w.past(status="dropped")
    w.past(status="active", ended_at=None)
    w.past(record_status="retracted")
    w.past(estimate_min=None)
    w.past(active_s=59)
    w.past(declared_s=1800)
    user = w.past("reading", pace="user")
    newest = w.past("bugfix")
    assert [t.id for t in past_samples(w.conn)] == [newest, user, oldest]


def test_a_task_retracted_later_leaves_the_samples(w: World) -> None:
    named = w.past()
    w.conn.execute("UPDATE tasks SET record_status = 'retracted' WHERE id = ?", (named,))
    assert past_samples(w.conn) == []


def test_a_samples_folder_is_the_one_of_its_first_span(w: World) -> None:
    sid = w.session()
    named = w.past()
    span(w, named, sid)
    assert sample_folders(w.conn) == {named: CWD}


def test_a_forgotten_session_gives_no_folder(w: World) -> None:
    sid = w.session()
    named = w.past()
    span(w, named, sid)
    w.conn.execute("UPDATE sessions SET forgotten_at = ? WHERE id = ?", (AT, sid))
    assert sample_folders(w.conn) == {}


def test_a_task_without_a_span_or_no_sample_gives_no_folder(w: World) -> None:
    sid = w.session()
    w.past()  # no span
    dropped = w.past(status="dropped")
    span(w, dropped, sid)
    assert sample_folders(w.conn) == {}


def test_a_like_stays_stored_when_the_named_task_is_retracted_later(w: World) -> None:
    named = w.past()
    task = w.tasks.start(start(named), session_id=w.session()).task
    w.conn.execute("UPDATE tasks SET record_status = 'retracted' WHERE id = ?", (named,))
    assert w.stored_like(task.id) == named
