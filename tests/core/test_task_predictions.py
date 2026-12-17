"""A task's predictions are stored once, when it starts (phase 4 cycle 12c)."""

import math
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.calibration import Sample, samples
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.memory import Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.predictors import Predictions, predict
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks

T0 = datetime(2026, 11, 10, 9, tzinfo=UTC)
AT = "2026-11-05T12:00:00Z"
CWD = "/home/example/plot-app"
COLUMNS = "kind_min, scaled_min, curve_min, like_min, combined_min"


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(T0)
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, tmp_path / "transcripts")

    def session(self, model: str | None = None) -> int:
        session = self.sessions.start(
            "a", cwd=CWD, transcript_src=None, source=StartSource.STARTUP, model=model
        )
        self.sessions.prompt("a", cwd=CWD, transcript_src=None)
        return session.id

    def past(self, kind: str = "feature", raw: float = 30.0, real: float = 15.0, **kw: Any) -> int:
        values: dict[str, Any] = {
            "uuid": new_uuid(),
            "title": "x",
            "kind": kind,
            "mode": "build",
            "estimate_min": raw,
            "declared_s": 0,
            "status": "done",
            "started_at": AT,
            "ended_at": AT,
            "active_s": round(real * 60),
            "recorded_at": AT,
        } | kw
        cur = self.conn.execute(
            f"INSERT INTO tasks ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
            list(values.values()),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def row(self, task_id: int) -> tuple[Any, ...] | None:
        found = self.conn.execute(
            f"SELECT {COLUMNS} FROM task_predictions WHERE task_id = ?", (task_id,)
        ).fetchone()
        return None if found is None else tuple(found)

    def count(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM task_predictions").fetchone()[0])

    def data(self) -> list[Sample]:
        return samples(self.conn)[0]


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def item(raw: int = 40, title: str = "CSV export", kind: str = "feature", **kw: Any) -> TaskStart:
    return TaskStart(title, kind, raw, **kw)


def expected(p: Predictions) -> tuple[Any, ...]:
    return (p.kind, p.scaled, p.curve, p.like, p.combined)


def assert_row(found: tuple[Any, ...] | None, p: Predictions) -> None:
    assert found is not None
    assert found == pytest.approx(expected(p), nan_ok=False)


# --- what is stored ---


def test_under_three_samples_the_task_stands_without_a_row(w: World) -> None:
    w.past()
    w.past()
    task = w.tasks.start(item(), session_id=w.session()).task
    assert task.status == "active"
    assert w.row(task.id) is None


def test_three_samples_store_what_predict_says_column_by_column(w: World) -> None:
    w.past(real=10)
    w.past(real=20)
    w.past(real=45)
    want = predict(w.data(), "feature", 40, pace="claude")
    task = w.tasks.start(item(), session_id=w.session()).task
    found = w.row(task.id)
    assert_row(found, want)
    assert found is not None
    kind, scaled, curve, like, combined = found
    assert (curve, like) == (None, None)
    assert len({round(kind, 3), round(scaled, 3)}) == 2
    assert combined == pytest.approx(math.sqrt(kind * scaled))


def test_five_samples_store_the_curve(w: World) -> None:
    for raw in (10, 20, 40, 80, 160):
        w.past(raw=raw, real=raw**1.5)
    want = predict(w.data(), "feature", 40, pace="claude")
    assert want.curve is not None
    task = w.tasks.start(item(), session_id=w.session()).task
    assert_row(w.row(task.id), want)


def test_a_like_stores_the_named_tasks_real_minutes(w: World) -> None:
    w.past(real=10)
    w.past(real=20)
    named = w.past(real=75)
    want = predict(w.data(), "feature", 40, pace="claude", like_min=75.0)
    task = w.tasks.start(item(like=named), session_id=w.session()).task
    found = w.row(task.id)
    assert_row(found, want)
    assert found is not None
    assert found[3] == 75.0


def test_a_dropped_like_stores_none_and_changes_nothing(w: World) -> None:
    for _ in range(3):
        w.past()
    dropped = w.past(status="dropped", real=90)
    want = predict(w.data(), "feature", 40, pace="claude")
    task = w.tasks.start(item(like=dropped), session_id=w.session()).task
    assert_row(w.row(task.id), want)


def test_the_start_line_path_stores_too(w: World) -> None:
    for _ in range(3):
        w.past()
    task = w.tasks.start(item(), session_id=w.session(), forecast=True).task
    assert w.row(task.id) is not None


# --- whose samples ---


def test_by_user_counts_only_the_users_samples(w: World) -> None:
    for _ in range(2):
        w.past(pace="user")
    for _ in range(5):
        w.past()
    task = w.tasks.start(item(pace="user"), session_id=w.session()).task
    assert w.row(task.id) is None


def test_by_claude_counts_only_claudes_samples(w: World) -> None:
    for _ in range(2):
        w.past()
    for _ in range(5):
        w.past(pace="user")
    task = w.tasks.start(item(pace="claude"), session_id=w.session()).task
    assert w.row(task.id) is None


def test_a_reading_uses_the_users_samples_by_default(w: World) -> None:
    for _ in range(3):
        w.past("reading", real=50, pace="user")
    for _ in range(5):
        w.past("reading", real=5)
    want = predict(w.data(), "reading", 40, pace="user")
    task = w.tasks.start(item(kind="reading"), session_id=w.session()).task
    assert_row(w.row(task.id), want)


def test_the_sessions_model_is_passed_on(w: World) -> None:
    for _ in range(6):
        w.past(real=30, model="a")
    for _ in range(3):
        w.past(real=120, model="b")
    want = predict(w.data(), "feature", 40, pace="claude", model="b")
    without = predict(w.data(), "feature", 40, pace="claude")
    assert want.scaled != pytest.approx(without.scaled)
    task = w.tasks.start(item(), session_id=w.session(model="b")).task
    assert_row(w.row(task.id), want)


# --- once ---


def test_the_row_never_changes(w: World) -> None:
    for _ in range(3):
        w.past()
    sid = w.session()
    task = w.tasks.start(item(), session_id=sid).task
    before = w.row(task.id)
    w.tasks.apply(TaskChange(task.id, "done"), session_id=sid)
    w.tasks.apply(TaskChange(task.id, "continue"), session_id=sid)
    w.past(real=200)
    w.tasks.recompute(task.id)
    w.tasks.recompute_all()
    assert w.row(task.id) == before
    w.tasks.retract(task.id, reason="not a task", provenance=Provenance(Source.STATED))
    assert w.row(task.id) == before


def test_a_repeated_task_keeps_its_one_row(w: World) -> None:
    for _ in range(3):
        w.past()
    sid = w.session()
    first = w.tasks.start(item(), session_id=sid).task
    before = w.row(first.id)
    w.past(real=200)
    again = w.tasks.start(item(), session_id=sid)
    assert again.repeated is True
    assert (w.count(), w.row(first.id)) == (1, before)


# --- when, and what it reads ---


def test_an_open_task_is_not_among_the_samples(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in range(3):
        w.past()
    seen: list[int] = []

    def spy(data: Sequence[Sample], *args: Any, **kw: Any) -> Predictions:
        seen.append(len(data))
        return predict(data, *args, **kw)

    monkeypatch.setattr("memjoin.core.tasks.predict", spy)
    sid = w.session()
    w.tasks.start(item(title="First"), session_id=sid)
    w.tasks.start(item(title="Second"), session_id=sid)
    assert seen == [3, 3]


def test_the_read_is_inside_the_inserts_transaction(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(3):
        w.past()
    sid = w.session()
    seen: list[bool] = []

    def spy(data: Sequence[Sample], *args: Any, **kw: Any) -> Predictions:
        seen.append(w.conn.in_transaction)
        return predict(data, *args, **kw)

    monkeypatch.setattr("memjoin.core.tasks.predict", spy)
    w.tasks.start(item(), session_id=sid)
    assert seen == [True]


# --- a prediction never costs the task ---


@pytest.mark.parametrize(
    "error", [ValueError("bad"), ArithmeticError("bad"), OverflowError("bad"), sqlite3.Error("bad")]
)
@pytest.mark.parametrize("where", ["predict", "samples"])
def test_a_failure_leaves_the_task_and_no_row(
    w: World, monkeypatch: pytest.MonkeyPatch, error: Exception, where: str
) -> None:
    for _ in range(3):
        named = w.past()

    def broken(*args: Any, **kw: Any) -> Any:
        raise error

    monkeypatch.setattr(f"memjoin.core.tasks.{where}", broken)
    started = w.tasks.start(item(like=named), session_id=w.session())
    assert started.task.status == "active"
    assert started.task.like_task_id == named
    assert w.count() == 0


@pytest.mark.parametrize("error", [TypeError("secret title"), KeyError("secret"), ValueError("x")])
def test_any_failure_is_reported_by_type_and_never_costs_the_task(
    w: World, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Wave 2, 0.1: a bug in a predictor (TypeError) cost the whole task start, and every
    failure was silent. Now the task stands and the type, never the message, is reported."""
    for _ in range(3):
        w.past()

    def broken(*args: Any, **kw: Any) -> Any:
        raise error

    monkeypatch.setattr("memjoin.core.tasks.predict", broken)
    started = w.tasks.start(item(), session_id=w.session())
    assert started.task.status == "active"
    assert started.prediction_failed == type(error).__name__
    assert w.count() == 0


def test_an_insert_that_fails_keeps_the_task(w: World) -> None:
    for _ in range(3):
        w.past()
    w.conn.execute(
        "CREATE TRIGGER no_rows BEFORE INSERT ON task_predictions "
        "BEGIN SELECT RAISE(ABORT, 'no'); END"
    )
    started = w.tasks.start(item(), session_id=w.session())
    assert started.prediction_failed == "IntegrityError"
    assert w.tasks.task(started.task.id).status == "active"  # committed, not rolled back
    assert w.count() == 0
    assert not w.conn.in_transaction


def test_no_failure_is_reported_when_nothing_is_predicted_or_it_works(w: World) -> None:
    w.past()
    assert w.tasks.start(item(), session_id=w.session()).prediction_failed is None
    w.past()
    w.past()
    started = w.tasks.start(item(title="Other"), session_id=w.session())
    assert started.prediction_failed is None
    assert w.row(started.task.id) is not None
    again = w.tasks.start(item(title="Other"), session_id=w.session())
    assert again.repeated
    assert again.prediction_failed is None


def test_the_marker_log_notes_a_failure_by_type_only(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memjoin.core.tasks import apply_marker_tasks

    for _ in range(3):
        w.past()
    real = predict
    calls: list[str] = []

    def first_fails(*args: Any, **kw: Any) -> Any:
        calls.append("x")
        if len(calls) == 1:
            raise TypeError("secret words")
        return real(*args, **kw)

    monkeypatch.setattr("memjoin.core.tasks.predict", first_fails)
    sid = w.session()
    notes = apply_marker_tasks(w.tasks, [item(title="A"), item(title="B")], session_id=sid)
    assert notes == ["prediction failed: TypeError"]
    assert w.count() == 1  # the second task's prediction is stored
    assert "secret" not in " ".join(notes)


@pytest.mark.parametrize("combined", [math.nan, math.inf, 0.0, -1.0])
def test_an_unusable_combined_value_writes_no_row(
    w: World, monkeypatch: pytest.MonkeyPatch, combined: float
) -> None:
    for _ in range(3):
        w.past()
    monkeypatch.setattr(
        "memjoin.core.tasks.predict",
        lambda *a, **k: Predictions(10.0, 20.0, None, None, combined),
    )
    started = w.tasks.start(item(), session_id=w.session())
    assert started.task.status == "active"
    assert started.prediction_failed == "unusable"
    assert w.count() == 0


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0, -1.0])
def test_an_unusable_predictor_is_stored_as_none(
    w: World, monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    for _ in range(3):
        w.past()
    monkeypatch.setattr(
        "memjoin.core.tasks.predict", lambda *a, **k: Predictions(bad, 20.0, bad, None, 15.0)
    )
    task = w.tasks.start(item(), session_id=w.session()).task
    assert w.row(task.id) == (None, 20.0, None, None, 15.0)
