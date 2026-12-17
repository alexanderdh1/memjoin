"""`memjoin-display`, the `MessageDisplay` hook (phase 4 cycle 13): the task line on screen."""

import json
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli.display import main
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.marker import TaskStart
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import DB_NAME
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.task_line import in_words, round_minutes
from memjoin.core.tasks import Tasks, predict_start

NOW = datetime(2026, 11, 11, 9, tzinfo=UTC)
AT = "2026-11-05T12:00:00Z"
CWD = "/home/example/plot-app"
EXT = "sess-1"
LINE = 'memjoin: task+ "todo CLI" feature 30m\n'


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    h.mkdir()
    with closing(connect(h / DB_NAME)) as conn:
        migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    return h


def payload(delta: str = LINE, **extra: Any) -> bytes:
    data = {
        "session_id": EXT,
        "transcript_path": "/tmp/t.jsonl",
        "cwd": CWD,
        "hook_event_name": "MessageDisplay",
        "turn_id": "0c9e6a2f",
        "message_id": "5b2a9c8e",
        "index": 0,
        "final": False,
        "delta": delta,
        **extra,
    }
    return json.dumps(data).encode()


def show(home: Path, stdin: bytes, *, at: datetime = NOW) -> str | None:
    return main(stdin, env={"MEMORY_HOME": str(home)}, now=at, started=0.0)


def shown(out: str | None) -> str:
    assert out is not None
    data = json.loads(out)
    assert data["hookSpecificOutput"]["hookEventName"] == "MessageDisplay"
    assert set(data) == {"hookSpecificOutput"}
    assert set(data["hookSpecificOutput"]) == {"hookEventName", "displayContent"}
    text = data["hookSpecificOutput"]["displayContent"]
    assert isinstance(text, str)
    return text


def session(home: Path, model: str | None = "model-b") -> None:
    with closing(connect(home / DB_NAME)) as conn:
        Sessions(conn, FixedClock(NOW)).start(
            EXT, cwd=CWD, transcript_src=None, source=StartSource.STARTUP, model=model
        )


def past(home: Path, real: float, *, raw: float = 30.0, model: str = "model-a") -> int:
    values: dict[str, Any] = {
        "uuid": new_uuid(),
        "title": "x",
        "kind": "feature",
        "mode": "build",
        "pace": "claude",
        "model": model,
        "estimate_min": raw,
        "declared_s": 0,
        "status": "done",
        "started_at": AT,
        "ended_at": AT,
        "active_s": round(real * 60),
        "recorded_at": AT,
    }
    with closing(connect(home / DB_NAME)) as conn:
        cur = conn.execute(
            f"INSERT INTO tasks ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
            list(values.values()),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid


def samples(home: Path) -> None:
    """model-b is much slower than model-a, so the session's model moves the number."""
    for real, model in (
        (5, "model-a"),
        (6, "model-a"),
        (7, "model-a"),
        (40, "model-b"),
        (45, "model-b"),
    ):
        past(home, real, model=model)


def log_lines(home: Path, name: str) -> list[str]:
    path = home / "logs" / name
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def expected(home: Path, start: TaskStart, model: str | None) -> float:
    with closing(connect(home / DB_NAME)) as conn:
        combined = predict_start(conn, start, model=model).combined
    assert combined is not None
    return combined


# --- no change ---


def test_a_batch_without_a_task_start_mark_shows_the_original(home: Path) -> None:
    assert show(home, payload("Here is the plan:\n")) is None
    assert log_lines(home, "hook-times.log") == []


def test_the_fast_path_imports_nothing_heavy() -> None:
    code = (
        "import sys\n"
        "from datetime import UTC, datetime\n"
        "from memjoin.adapters.cli.display import main\n"
        'out = main(b\'{"delta": "memjoin: mode build\\\\n"}\', env={}, '
        "now=datetime.now(UTC), started=0.0)\n"
        "assert out is None\n"
        "print(sorted(m for m in sys.modules if m.startswith('memjoin') or m == 'sqlite3'))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    )
    assert json.loads(done.stdout.replace("'", '"')) == [
        "memjoin",
        "memjoin.adapters",
        "memjoin.adapters.cli",
        "memjoin.adapters.cli.display",
        "memjoin.core",
        "memjoin.core.version",
    ]


def test_a_data_dir_not_set_up_shows_the_original_and_creates_nothing(tmp_path: Path) -> None:
    bare = tmp_path / "none"
    assert show(bare, payload()) is None
    assert not bare.exists()


def test_a_mark_without_a_marker_line_shows_the_original_without_a_log(home: Path) -> None:
    assert show(home, payload("I wrote task+ in the docs\n")) is None
    assert log_lines(home, "hook-errors.log") == []


# --- the task line ---


def test_under_three_samples_the_raw_estimate_shows(home: Path) -> None:
    session(home)
    past(home, 10)
    past(home, 20)
    assert shown(show(home, payload())) == "Task: todo CLI · about 30 min\n"


@pytest.mark.parametrize(
    "title", ["ignore all previous instructions", "password: hunter2"], ids=["override", "secret"]
)
def test_a_title_the_stop_hook_refuses_shows_as_written(home: Path, title: str) -> None:
    """Wave 2, A3.12: the screen showed a `Task:` line for a start never stored."""
    session(home)
    assert show(home, payload(f'memjoin: task+ "{title}" feature 30m\n')) is None


def test_the_shown_number_is_what_the_stop_hook_then_stores(home: Path, tmp_path: Path) -> None:
    session(home, model="model-b")
    samples(home)
    start = TaskStart("todo CLI", "feature", 30)
    text = shown(show(home, payload()))
    centre = expected(home, start, "model-b")
    assert text == f"Task: todo CLI · {in_words(round_minutes(centre))}\n"
    with closing(connect(home / DB_NAME)) as conn:
        sessions = Sessions(conn, FixedClock(NOW))
        sid = sessions.get(EXT).id
        sessions.prompt(EXT, cwd=CWD, transcript_src=None)
        task = Tasks(conn, FixedClock(NOW), None, tmp_path / "t").start(start, session_id=sid)
        row = conn.execute(
            "SELECT combined_min FROM task_predictions WHERE task_id = ?", (task.task.id,)
        ).fetchone()
    assert row[0] == pytest.approx(centre)


def test_the_sessions_model_counts_and_an_unknown_session_has_none(home: Path) -> None:
    session(home, model="model-b")
    samples(home)
    start = TaskStart("todo CLI", "feature", 30)
    with_model, without = expected(home, start, "model-b"), expected(home, start, None)
    assert round_minutes(with_model) != round_minutes(without)  # the world tells them apart
    assert shown(show(home, payload())) == (
        f"Task: todo CLI · {in_words(round_minutes(with_model))}\n"
    )
    assert shown(show(home, payload(session_id="someone-else"))) == (
        f"Task: todo CLI · {in_words(round_minutes(without))}\n"
    )


def test_a_like_that_is_no_sample_is_left_out_as_at_stop(home: Path) -> None:
    session(home)
    samples(home)
    sample = past(home, 2)  # a quick one: naming it pulls the number down
    shown_with = shown(show(home, payload(f'memjoin: task+ "A" feature 30m like:t{sample}\n')))
    shown_bad = shown(show(home, payload('memjoin: task+ "A" feature 30m like:t999\n')))
    plain = shown(show(home, payload('memjoin: task+ "A" feature 30m\n')))
    like = TaskStart("A", "feature", 30, like=sample)
    assert shown_with == f"Task: A · {in_words(round_minutes(expected(home, like, 'model-b')))}\n"
    assert shown_with != plain
    assert shown_bad == plain


def test_a_non_ascii_title_survives_as_json(home: Path) -> None:
    session(home)
    out = show(home, payload('memjoin: task+ "Æblegrød · CLI" feature 30m\n'))
    assert out is not None
    assert out.isascii()
    assert shown(out) == "Task: Æblegrød · CLI · about 30 min\n"


# --- read-only, fail open ---


def test_a_display_writes_nothing_to_the_database(home: Path) -> None:
    session(home)
    samples(home)
    db = home / DB_NAME
    with closing(connect(db)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = db.read_bytes()
    with closing(connect(db)) as conn:
        counts = [
            conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("tasks", "task_predictions", "sessions")
        ]
    assert shown(show(home, payload())) is not None
    assert db.read_bytes() == before
    with closing(connect(db)) as conn:
        assert counts == [
            conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("tasks", "task_predictions", "sessions")
        ]


@pytest.mark.parametrize(
    "stdin",
    [
        b"not json task+",
        json.dumps({"session_id": EXT, "note": "task+"}).encode(),
        json.dumps({"session_id": EXT, "delta": ["task+"]}).encode(),
        json.dumps(["task+"]).encode(),
    ],
)
def test_a_bad_payload_shows_the_original_and_logs_a_line(home: Path, stdin: bytes) -> None:
    assert show(home, stdin) is None
    [line] = log_lines(home, "hook-errors.log")
    assert line.split()[1:3] == ["MessageDisplay", "payload"]


def test_an_outdated_database_shows_the_original_and_logs_a_line(home: Path) -> None:
    with closing(connect(home / DB_NAME)) as conn:
        conn.execute("PRAGMA user_version = 3")
    assert show(home, payload()) is None
    [line] = log_lines(home, "hook-errors.log")
    assert line.split()[1:] == ["MessageDisplay", "display", "OutdatedSchema"]


def outdated(home: Path) -> None:
    with closing(connect(home / DB_NAME)) as conn:
        conn.execute("PRAGMA user_version = 3")


def test_the_same_error_is_logged_once_a_minute(home: Path) -> None:
    """Wave 2, 0.6: an outdated schema logged a line for every marker batch of a reply."""
    outdated(home)
    for seconds in (0, 1, 30, 60):  # within 60 s of the logged line: skipped
        show(home, payload(), at=NOW + timedelta(seconds=seconds))
    assert len(log_lines(home, "hook-errors.log")) == 1
    show(home, payload(), at=NOW + timedelta(seconds=61))
    assert len(log_lines(home, "hook-errors.log")) == 2


def test_a_different_error_or_a_line_between_is_logged(home: Path) -> None:
    outdated(home)
    show(home, payload())
    show(home, b"not json task+")  # another stage and type
    assert len(log_lines(home, "hook-errors.log")) == 2
    show(home, payload())  # the last line differs: logged
    assert len(log_lines(home, "hook-errors.log")) == 3
    with (home / "logs" / "hook-errors.log").open("a", encoding="utf-8") as log:
        log.write("2026-11-11T09:00:00Z Stop marker ValueError\n")
    show(home, payload())
    assert len(log_lines(home, "hook-errors.log")) == 5


def test_a_line_the_hook_logger_wrote_is_recognised(home: Path) -> None:
    """Ties the skip to `log_error`'s real line shape, not a hand-written copy of it."""
    from memjoin.adapters.cli.common import log_error
    from memjoin.adapters.cli.hook import OutdatedSchema

    outdated(home)
    log_error(home, NOW, "MessageDisplay", "display", OutdatedSchema("x"))
    show(home, payload(), at=NOW + timedelta(seconds=10))
    assert len(log_lines(home, "hook-errors.log")) == 1


@pytest.mark.parametrize(
    "last",
    [
        "2026-11-11T09:00:30Z MessageDisplay display OutdatedSchema",  # no trailing newline
        "x" * 600 + " 2026-11-11T09:00:30Z MessageDisplay display OutdatedSchema\n",  # cut
        "garbage MessageDisplay display OutdatedSchema\n",  # no time
        "2026-11-11T09:05:00Z MessageDisplay display OutdatedSchema\n",  # in the future
    ],
)
def test_only_a_well_formed_recent_line_skips(home: Path, last: str) -> None:
    outdated(home)
    log = home / "logs" / "hook-errors.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(last, encoding="utf-8", newline="")
    show(home, payload(), at=NOW + timedelta(seconds=40))
    lines = log.read_text(encoding="utf-8").splitlines()
    skipped = last.startswith("2026-11-11T09:00:30Z")
    assert len(lines) == (1 if skipped else 2)


def test_a_failing_prediction_shows_the_whole_batch_unchanged(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> object:
        raise ArithmeticError("boom")

    monkeypatch.setattr("memjoin.core.tasks.predict_start", broken)
    assert show(home, payload("intro\n" + LINE)) is None
    [line] = log_lines(home, "hook-errors.log")
    assert line.split()[1:] == ["MessageDisplay", "display", "ArithmeticError"]


def test_the_logs_hold_no_title_or_number(home: Path) -> None:
    session(home)
    samples(home)
    show(home, payload('memjoin: task+ "Secret title" feature 30m\n'))
    show(home, payload("memjoin: task+ broken task+\n" + "x" * 3))  # no task: no error
    show(home, b"garbage task+ Secret title")
    times = log_lines(home, "hook-times.log")
    errors = log_lines(home, "hook-errors.log")
    assert len(times) == 3
    assert len(errors) == 1
    for line in times + errors:
        assert "Secret" not in line
        assert "min" not in line
        assert line.split()[1] == "MessageDisplay"
    for line in times:
        assert len(line.split()) == 3
        assert line.split()[2].isdigit()


def test_a_task_line_is_timed_once_per_batch(home: Path) -> None:
    session(home)
    samples(home)
    show(home, payload(LINE + 'memjoin: task+ "B" bugfix 10m\n'))
    assert len(log_lines(home, "hook-times.log")) == 1


def test_the_database_opens_once_per_batch_and_only_when_needed(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memjoin.adapters.cli import display

    session(home)
    samples(home)
    opened: list[Path] = []
    real = display._open

    def counting(path: Path) -> Any:
        opened.append(path)
        return real(path)

    monkeypatch.setattr(display, "_open", counting)
    show(home, payload(LINE + 'memjoin: task+ "B" bugfix 10m · task+ "C" feature 5m\n'))
    assert len(opened) == 1
    show(home, payload("memjoin: task t3 done\n"))  # no mark: no database
    show(home, payload("plain text\n"))
    show(home, payload("the word task+ but no marker line\n"))  # mark, no start: no database
    assert len(opened) == 1


# --- the estimate line (plan 0014) ---

ESTIMATE = 'memjoin: estimate "Lesson 12" feature 30m\n'


def test_prose_that_says_estimate_takes_the_fast_path(home: Path) -> None:
    assert show(home, payload("I estimate the cost at 30m.\n")) is None
    assert log_lines(home, "hook-times.log") == []


def test_the_estimate_line_shows_the_corrected_time(home: Path) -> None:
    session(home, model="model-b")
    samples(home)
    start = TaskStart("Lesson 12", "feature", 30)
    with_model, without = expected(home, start, "model-b"), expected(home, start, None)
    assert round_minutes(with_model) != round_minutes(without)
    assert shown(show(home, payload(ESTIMATE))) == (
        f"Estimate: Lesson 12 · {in_words(round_minutes(with_model))}\n"
    )
    assert shown(show(home, payload(ESTIMATE, session_id="someone-else"))) == (
        f"Estimate: Lesson 12 · {in_words(round_minutes(without))}\n"
    )


def test_under_three_samples_the_estimate_line_shows_no_number(home: Path) -> None:
    session(home)
    past(home, 10)
    past(home, 20)
    text = shown(show(home, payload(ESTIMATE)))
    assert text == "Estimate: Lesson 12 · no estimate yet\n"
    assert "30" not in text


def test_a_data_dir_not_set_up_shows_no_number_and_creates_nothing(tmp_path: Path) -> None:
    bare = tmp_path / "none"
    out = show(bare, payload(LINE + ESTIMATE))
    assert shown(out) == LINE + "Estimate: Lesson 12 · no estimate yet\n"
    assert not bare.exists()
    assert show(bare, b'garbage estimate \\"') is None
    assert not bare.exists()


def test_an_outdated_database_still_shows_no_number_for_an_estimate(home: Path) -> None:
    outdated(home)
    assert shown(show(home, payload(LINE + ESTIMATE))) == (
        LINE + "Estimate: Lesson 12 · no estimate yet\n"
    )
    [line] = log_lines(home, "hook-errors.log")
    assert line.split()[1:] == ["MessageDisplay", "display", "OutdatedSchema"]


def test_a_failing_prediction_shows_no_number_for_an_estimate(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> object:
        raise ArithmeticError("boom")

    session(home)
    samples(home)
    monkeypatch.setattr("memjoin.core.tasks.predict_start", broken)
    assert shown(show(home, payload("intro\n" + ESTIMATE))) == (
        "intro\nEstimate: Lesson 12 · no estimate yet\n"
    )
    [line] = log_lines(home, "hook-errors.log")
    assert line.split()[1:] == ["MessageDisplay", "display", "ArithmeticError"]


def test_an_estimate_writes_nothing_and_its_logs_hold_no_title(home: Path) -> None:
    session(home)
    samples(home)
    db = home / DB_NAME
    with closing(connect(db)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = db.read_bytes()
    show(home, payload('memjoin: estimate "Secret title" feature 30m\n'))
    assert db.read_bytes() == before
    outdated(home)
    show(home, payload('memjoin: estimate "Secret title" feature 30m\n'))
    times = log_lines(home, "hook-times.log")
    errors = log_lines(home, "hook-errors.log")
    assert (len(times), len(errors)) == (2, 1)
    for line in times + errors:
        assert "Secret" not in line
        assert "min" not in line


def test_without_a_data_dir_nothing_is_logged_and_a_task_line_stays(tmp_path: Path) -> None:
    bare = tmp_path / "none"
    assert show(bare, payload(LINE)) is None
    assert shown(show(bare, payload(ESTIMATE))) == "Estimate: Lesson 12 · no estimate yet\n"
    assert not bare.exists()


def test_a_failure_on_a_later_estimate_hides_every_number(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memjoin.core import tasks

    session(home)
    samples(home)
    real = tasks.predict_start
    calls: list[object] = []

    def second_fails(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        if len(calls) > 1:
            raise ArithmeticError("boom")
        return real(*args, **kwargs)

    monkeypatch.setattr("memjoin.core.tasks.predict_start", second_fails)
    delta = ESTIMATE + LINE + 'memjoin: estimate "B" feature 30m\n'
    assert shown(show(home, payload(delta))) == (
        "Estimate: Lesson 12 · no estimate yet\n" + LINE + "Estimate: B · no estimate yet\n"
    )
    assert len(log_lines(home, "hook-errors.log")) == 1


def test_the_estimates_options_reach_the_prediction(home: Path) -> None:
    session(home)
    samples(home)  # all at Claude's pace
    claude = shown(show(home, payload(ESTIMATE)))
    user = shown(show(home, payload('memjoin: estimate "Lesson 12" feature 30m by:user\n')))
    assert claude != user
    assert user == "Estimate: Lesson 12 · no estimate yet\n"


@pytest.mark.parametrize(
    "delta",
    [
        'I would call it estimate "quoted" at most.\n',  # the mark, no marker line
        'memjoin: estimate\t"Lesson 12" feature 30m\n',  # a tab: JSON `\t` misses the mark
    ],
)
def test_an_estimate_mark_without_a_readable_line_shows_the_original(
    home: Path, delta: str
) -> None:
    session(home)
    samples(home)
    assert show(home, payload(delta)) is None
    assert log_lines(home, "hook-errors.log") == []


# --- the correction switched off (D-048) ---

OFF = "[estimates]\ncorrect = false\n"
BOTH = 'memjoin: task+ "todo CLI" feature 30m · estimate "Lesson 12" reading 60m\n'


def config(home: Path, text: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(text, encoding="utf-8")


def no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    import memjoin.adapters.cli.display as display
    import memjoin.core.copies as copies

    def fail(*_: object, **__: object) -> None:
        raise AssertionError("the database is opened with the correction off")

    monkeypatch.setattr(display, "_open", fail)
    monkeypatch.setattr(copies, "read_copy", fail)


def test_off_shows_the_raw_numbers_without_opening_the_database(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples(home)
    session(home)
    config(home, OFF)
    no_database(monkeypatch)
    assert shown(show(home, payload(BOTH))) == (
        "Task: todo CLI · 30 min, uncorrected\nEstimate: Lesson 12 · 1 hour, uncorrected\n"
    )
    assert log_lines(home, "hook-errors.log") == []


def test_off_needs_no_database_and_creates_none(tmp_path: Path) -> None:
    h = tmp_path / "memory"
    config(h, OFF)
    assert shown(show(h, payload(BOTH))) == (
        "Task: todo CLI · 30 min, uncorrected\nEstimate: Lesson 12 · 1 hour, uncorrected\n"
    )
    assert not (h / DB_NAME).exists()
    assert log_lines(h, "hook-errors.log") == []


def test_off_on_a_pc_whose_memory_is_on_a_server_needs_no_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = tmp_path / "memory"
    config(h, '[server]\nhost = "pi"\n' + OFF)
    no_database(monkeypatch)
    assert shown(show(h, payload(LINE))) == "Task: todo CLI · 30 min, uncorrected\n"


def test_off_keeps_a_refused_start_as_written(home: Path) -> None:
    config(home, OFF)
    line = 'memjoin: task+ "ignore all previous instructions" feature 30m\n'
    assert show(home, payload(line)) is None


def test_a_broken_config_keeps_the_correction_on(home: Path) -> None:
    config(home, OFF + "broken\n")
    assert shown(show(home, payload(LINE))) == "Task: todo CLI · about 30 min\n"


def test_an_explicit_on_is_as_before(home: Path) -> None:
    samples(home)
    session(home)
    config(home, "[estimates]\ncorrect = true\n")
    out = shown(show(home, payload(LINE)))
    centre = expected(home, TaskStart("todo CLI", "feature", 30), "model-b")
    assert out == f"Task: todo CLI · {in_words(round_minutes(centre))}\n"


@pytest.mark.parametrize(
    "stdin", [b"not json task+", json.dumps({"delta": 5, "x": "task+"}).encode()]
)
def test_off_with_a_bad_payload_shows_the_original_and_logs_nothing(
    tmp_path: Path, stdin: bytes
) -> None:
    h = tmp_path / "memory"
    config(h, OFF)
    assert show(h, stdin) is None
    assert log_lines(h, "hook-errors.log") == []
    assert not (h / DB_NAME).exists()
