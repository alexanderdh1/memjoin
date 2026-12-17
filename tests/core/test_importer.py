"""`memjoin import`: find the sessions Claude Code still keeps and queue the new ones."""

import json
import sqlite3
from contextlib import ExitStack
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from memjoin.core import importer
from memjoin.core.backups import BackupBusyError, backup_lock
from memjoin.core.batch import BatchBuilder
from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation
from memjoin.core.importer import Importer, scan
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tokens import HeuristicTokenCounter
from memjoin.core.transcript_reader import read_transcript
from memjoin.core.transcripts import TRANSCRIPT_LOCK, copy_transcript

NOW = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"
C = "33333333-3333-4333-8333-333333333333"


def ts(at: datetime) -> str:
    return at.strftime("%Y-%m-%dT%H:%M:%S.123Z")


def prompt(text: str, at: datetime, cwd: str = CWD) -> dict[str, Any]:
    return {
        "type": "user",
        "origin": {"kind": "human"},
        "message": {"content": text},
        "cwd": cwd,
        "timestamp": ts(at),
    }


def answer(text: str, at: datetime, cwd: str = CWD) -> dict[str, Any]:
    return {
        "type": "assistant",
        "message": {"content": [{"type": "text", "text": text}]},
        "cwd": cwd,
        "timestamp": ts(at),
    }


def write(path: Path, entries: list[Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [e if isinstance(e, str) else json.dumps(e) for e in entries]
    path.write_bytes("".join(line + "\n" for line in lines).encode("utf-8"))
    return path


def kept(
    projects: Path,
    ext_id: str,
    *,
    cwd: str = CWD,
    end: datetime = NOW - timedelta(days=2),
    text: str = "I use R for statistics",
    folder: str = "-home-example-plot-app",
) -> Path:
    """A kept Claude Code session: one prompt and one reply, an hour long, ending at `end`."""
    return write(
        projects / folder / f"{ext_id}.jsonl",
        [prompt(text, end - timedelta(hours=1), cwd), answer("noted", end, cwd)],
    )


@pytest.fixture
def projects(tmp_path: Path) -> Path:
    d = tmp_path / "claude" / "projects"
    d.mkdir(parents=True)
    return d


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    return tmp_path / "memory" / "transcripts"


@pytest.fixture
def imp(conn: sqlite3.Connection, transcripts: Path) -> Importer:
    return Importer(conn, FixedClock(NOW), transcripts)


def total(result: importer.ImportResult) -> int:
    return (
        len(result.queued)
        + result.known
        + result.active
        + result.excluded
        + result.filtered
        + result.unusable
    )


# --- scan ---


def test_scan_reads_id_cwd_and_times_from_the_entries(projects: Path) -> None:
    end = datetime(2026, 10, 30, 15, 0, 0, tzinfo=UTC)
    # Lines out of order, folder name unrelated to the cwd: both are taken from the entries.
    write(
        projects / "-x-y" / f"{A}.jsonl",
        [
            answer("b", end, "/home/example/thesis"),
            prompt("a", end - timedelta(hours=2), "/home/example/thesis"),
            prompt("c", end - timedelta(hours=1), "/home/example/other"),
        ],
    )
    kept(projects, B, end=end - timedelta(days=1))
    kept(projects, C, end=end + timedelta(days=1), folder="-other")
    found, unusable = scan(projects)
    assert unusable == 0
    assert [f.ext_id for f in found] == [B, A, C]  # by end
    a = found[1]
    assert a.cwd == "/home/example/thesis"  # the first entry that has one
    assert a.started_at == end - timedelta(hours=2)
    assert a.ended_at == end
    assert a.path == projects / "-x-y" / f"{A}.jsonl"


def test_scan_ignores_files_that_are_not_sessions(projects: Path) -> None:
    folder = projects / "-p"
    kept(projects, A, folder="-p")
    for name in (
        f"{A}/subagents/agent-a1.jsonl",
        "agent-a1b2.jsonl",
        f"{B}.orphaned-1.jsonl",
        f"{B}.jsonl.superseded-2",
        "notes.jsonl",
    ):
        write(folder / name, [prompt("x", NOW - timedelta(days=1))])
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    write(projects / f"{C}.jsonl", [prompt("x", NOW - timedelta(days=1))])  # not in a project
    found, unusable = scan(projects)
    assert [f.ext_id for f in found] == [A]
    assert unusable == 0


def test_scan_counts_files_it_cannot_use(projects: Path) -> None:
    day = NOW - timedelta(days=1)
    folder = projects / "-p"
    write(folder / f"{A}.jsonl", [{"type": "mode", "timestamp": ts(day)}])  # no cwd
    write(folder / f"{B}.jsonl", [{"type": "user", "cwd": CWD}])  # no timestamp
    write(folder / f"{C}.jsonl", ["not json", "{also not"])
    write(folder / "44444444-4444-4444-8444-444444444444.jsonl", [])
    # Bad lines among good ones don't spoil a session.
    write(folder / "55555555-5555-4555-8555-555555555555.jsonl", ["{bad", prompt("x", day)])
    found, unusable = scan(projects)
    assert [f.ext_id for f in found] == ["55555555-5555-4555-8555-555555555555"]
    assert unusable == 4


def test_scan_times_are_whole_seconds_utc_and_need_a_zone(projects: Path) -> None:
    write(
        projects / "-p" / f"{A}.jsonl",
        [
            {"type": "mode", "timestamp": "2026-10-01T08:00:00"},  # naive: ignored
            {"type": "ai-title", "timestamp": 1790000000},  # not text: ignored
            {"type": "system", "timestamp": "2026-10-01T10:00:00.999Z", "cwd": CWD},
            {"type": "user", "timestamp": "2026-10-01T14:30:00+02:00", "cwd": CWD},
        ],
    )
    write(projects / "-p" / f"{B}.jsonl", [prompt("x", datetime(2026, 10, 2, 9, tzinfo=UTC))])
    found, _ = scan(projects)
    a, b = found
    # Start and end may come from non-message entries.
    assert a.started_at == datetime(2026, 10, 1, 10, 0, 0, tzinfo=UTC)
    assert a.ended_at == datetime(2026, 10, 1, 12, 30, 0, tzinfo=UTC)
    assert b.started_at == b.ended_at  # a single timestamp


@pytest.mark.parametrize(
    "stamp", ["0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"], ids=["year 1", "9999"]
)
def test_a_timestamp_past_the_calendar_is_no_time(projects: Path, stamp: str) -> None:
    """Wave 2, A6.8: its conversion to UTC raised OverflowError and stopped the import."""
    early, late = datetime(2026, 10, 1, 9, tzinfo=UTC), datetime(2026, 10, 1, 11, tzinfo=UTC)
    middle = {"type": "system", "timestamp": stamp, "cwd": CWD}
    write(projects / "-p" / f"{A}.jsonl", [prompt("x", early), middle, answer("y", late)])
    write(projects / "-p" / f"{B}.jsonl", [{"type": "system", "timestamp": stamp, "cwd": CWD}])
    found, unusable = scan(projects)
    assert [(f.ext_id, f.started_at, f.ended_at) for f in found] == [(A, early, late)]
    assert unusable == 1  # only that time: no usable session


def test_the_first_instant_of_the_calendar_is_no_time(projects: Path) -> None:
    """Was a time (A6.8); a west-of-UTC zone can't make it a local date, which broke the card
    and `profile` later (wave 2, A6.R1)."""
    write(
        projects / "-p" / f"{A}.jsonl",
        [{"type": "user", "timestamp": "0001-01-01T00:00:00Z", "cwd": CWD}],
    )
    assert scan(projects) == ([], 1)


def test_a_folder_that_cant_be_listed_counts_once_and_the_rest_go_on(
    projects: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept(projects, A, folder="-locked")
    kept(projects, B, folder="-locked")
    kept(projects, C, folder="-open")
    real = Path.iterdir

    def iterdir(self: Path) -> Any:
        if self.name == "-locked":
            raise PermissionError("no")
        return real(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    found, unusable = scan(projects)
    assert ([f.ext_id for f in found], unusable) == ([C], 1)


def test_a_file_that_cant_be_opened_is_unusable(
    projects: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept(projects, A)
    kept(projects, B)
    real = Path.open

    def opener(self: Path, *args: Any, **kw: Any) -> Any:
        if self.stem == A:
            raise PermissionError("no")
        return real(self, *args, **kw)

    monkeypatch.setattr(Path, "open", opener)
    found, unusable = scan(projects)
    assert ([f.ext_id for f in found], unusable) == ([B], 1)


def test_a_projects_folder_that_cant_be_listed_still_raises(
    projects: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Path.iterdir

    def iterdir(self: Path) -> Any:
        if self == projects:
            raise PermissionError("no")
        return real(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    with pytest.raises(PermissionError):
        scan(projects)


# --- the transcripts lock (wave 2, A1.10) ---


def lock_dir(transcripts: Path) -> Path:
    return transcripts.parent / TRANSCRIPT_LOCK


def rows(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT ext_id FROM sessions ORDER BY id")]


def test_a_busy_lock_stops_the_import_and_copies_nothing(
    conn: sqlite3.Connection, projects: Path, transcripts: Path
) -> None:
    """`forget` holds the lock while it blanks: an import beside it put lines back."""
    kept(projects, A)
    naps: list[float] = []
    imp = Importer(conn, FixedClock(NOW), transcripts, lock_wait_s=0.3, sleep=naps.append)
    with backup_lock(lock_dir(transcripts)), pytest.raises(BackupBusyError):
        imp.run(projects, exclude=())
    assert rows(conn) == []
    assert not (transcripts / f"{A}.jsonl").exists()
    assert naps  # it waited before giving up


def test_a_lock_released_while_waiting_lets_the_import_go_on(
    conn: sqlite3.Connection, projects: Path, transcripts: Path
) -> None:
    kept(projects, A)
    holder = ExitStack()
    holder.enter_context(backup_lock(lock_dir(transcripts)))
    imp = Importer(
        conn, FixedClock(NOW), transcripts, lock_wait_s=5.0, sleep=lambda _: holder.close()
    )
    assert [s.ext_id for s in imp.run(projects, exclude=()).queued] == [A]


def test_the_lock_is_free_after_a_failing_copy(
    conn: sqlite3.Connection,
    projects: Path,
    transcripts: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept(projects, A)

    def broken(*args: Any, **kw: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(importer, "copy_transcript", broken)
    with pytest.raises(OSError, match="disk full"):
        Importer(conn, FixedClock(NOW), transcripts).run(projects, exclude=())
    with backup_lock(lock_dir(transcripts)):  # free again
        pass


def test_sessions_imported_before_a_busy_lock_stay(
    conn: sqlite3.Connection,
    projects: Path,
    transcripts: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept(projects, A, end=NOW - timedelta(days=3))
    kept(projects, B, end=NOW - timedelta(days=2))
    real = backup_lock
    calls: list[Path] = []

    def busy_from_the_second(path: Path) -> Any:  # a forget starts after the first session
        calls.append(path)
        if len(calls) > 1:
            raise BackupBusyError("held")
        return real(path)

    monkeypatch.setattr(importer, "backup_lock", busy_from_the_second)
    imp = Importer(conn, FixedClock(NOW), transcripts, lock_wait_s=0.2, sleep=lambda _: None)
    with pytest.raises(BackupBusyError):
        imp.run(projects, exclude=())
    assert rows(conn) == [A]  # its own step, kept
    assert not (transcripts / f"{B}.jsonl").exists()


def test_scan_empty_and_missing(projects: Path, tmp_path: Path) -> None:
    assert scan(projects) == ([], 0)
    with pytest.raises(FileNotFoundError):
        scan(tmp_path / "nowhere")


# --- Sessions.imported ---


def test_imported_session_round_trip(conn: sqlite3.Connection) -> None:
    sessions = Sessions(conn, FixedClock(NOW))
    start, end = NOW - timedelta(days=3, hours=1), NOW - timedelta(days=3)
    s = sessions.imported(A, cwd=CWD, started_at=start, ended_at=end, transcript_src="/t/a.jsonl")
    assert s == sessions.get(A)
    assert (s.status, s.end_reason, s.started_at, s.ended_at) == ("pending", "imported", start, end)
    assert (s.copied_at, s.transcript_src, s.read_upto, s.attempts) == (NOW, "/t/a.jsonl", 0, 0)
    assert conn.execute("SELECT count(*) FROM time_events").fetchone()[0] == 0
    with pytest.raises(InvalidOperation):
        sessions.imported(A, cwd=CWD, started_at=start, ended_at=end, transcript_src=None)


def test_hooks_on_an_imported_session_reopen_it(conn: sqlite3.Connection) -> None:
    sessions = Sessions(conn, FixedClock(NOW))
    end = NOW - timedelta(days=3)
    sessions.imported(A, cwd=CWD, started_at=end, ended_at=end, transcript_src=None)
    sessions.prompt(A, cwd=CWD, transcript_src=None)  # no crash; logged
    s = sessions.start(A, cwd=CWD, transcript_src=None, source=StartSource.RESUME)
    assert (s.status, s.ended_at) == ("pending", None)  # still queued (slice 6b cycle 4)


# --- Importer.run ---


def test_run_queues_new_sessions(imp: Importer, projects: Path, transcripts: Path) -> None:
    pa = kept(projects, A, end=NOW - timedelta(days=3))
    kept(projects, B, end=NOW - timedelta(days=2))
    result = imp.run(projects, exclude=())
    assert [s.ext_id for s in result.queued] == [A, B]
    a = result.queued[0]
    assert (a.status, a.end_reason, a.copied_at) == ("pending", "imported", NOW)
    assert a.ended_at == NOW - timedelta(days=3)
    assert a.started_at == NOW - timedelta(days=3, hours=1)
    assert a.transcript_src == str(pa)
    assert (transcripts / f"{A}.jsonl").is_file()
    assert (transcripts / f"{B}.jsonl").is_file()
    assert total(result) == 2


def test_run_redacts_private_text(imp: Importer, projects: Path, transcripts: Path) -> None:
    kept(projects, A, text="my plan <private>secret-word</private> is fine")
    result = imp.run(projects, exclude=())
    copy = (transcripts / f"{A}.jsonl").read_text(encoding="utf-8")
    assert "secret-word" not in copy
    assert "<private/>" in copy
    shown = read_transcript(transcripts / f"{A}.jsonl").lines
    assert all("secret-word" not in line.text for line in shown)
    assert result.tokens > 0


def test_run_leaves_known_sessions_alone(
    conn: sqlite3.Connection, imp: Importer, projects: Path, transcripts: Path
) -> None:
    sessions = Sessions(conn, FixedClock(NOW - timedelta(days=5)))
    sessions.start(A, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)  # open
    sessions.start(B, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    conn.execute("UPDATE sessions SET status = 'done' WHERE ext_id = ?", (B,))
    write(transcripts / f"{B}.jsonl", [{"kept": "as is"}])
    before = conn.execute("SELECT * FROM sessions ORDER BY id").fetchall()
    kept(projects, A)
    kept(projects, B)
    result = imp.run(projects, exclude=())
    assert (result.queued, result.known) == ([], 2)
    assert conn.execute("SELECT * FROM sessions ORDER BY id").fetchall() == before
    assert (transcripts / f"{B}.jsonl").read_text(encoding="utf-8") == '{"kept": "as is"}\n'
    assert not (transcripts / f"{A}.jsonl").exists()


def test_run_skips_sessions_still_active(imp: Importer, projects: Path) -> None:
    kept(projects, A, end=NOW - timedelta(hours=5, minutes=59))  # may still be open
    kept(projects, B, end=NOW - timedelta(hours=6))
    result = imp.run(projects, exclude=())
    assert [s.ext_id for s in result.queued] == [B]
    assert result.active == 1


def test_run_respects_the_exclude_list(
    conn: sqlite3.Connection, imp: Importer, projects: Path, transcripts: Path
) -> None:
    kept(projects, A, cwd="/home/example/private/notes")
    kept(projects, B, cwd="C:\\Users\\Example\\Secret\\x")
    kept(projects, C, cwd="/home/example/privateer")  # a sibling, not inside
    result = imp.run(projects, exclude=("/home/example/private", "c:\\users\\example\\secret"))
    assert [s.ext_id for s in result.queued] == [C]
    assert result.excluded == 2
    assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
    assert not (transcripts / f"{A}.jsonl").exists()


@pytest.mark.parametrize(
    ("end", "queued"),
    [
        (datetime(2026, 10, 14, 21, 59, tzinfo=UTC), False),  # 23:59 on the 14th in Copenhagen
        (datetime(2026, 10, 14, 22, 0, tzinfo=UTC), True),  # 00:00 on the 15th there
        (datetime(2026, 10, 16, 9, 0, tzinfo=UTC), True),
    ],
)
def test_since_is_a_local_date(
    conn: sqlite3.Connection,
    transcripts: Path,
    projects: Path,
    end: datetime,
    queued: bool,
) -> None:
    imp = Importer(conn, FixedClock(NOW), transcripts, ZoneInfo("Europe/Copenhagen"))
    kept(projects, A, end=end)
    result = imp.run(projects, exclude=(), since=date(2026, 10, 15))
    assert (len(result.queued), result.filtered) == ((1, 0) if queued else (0, 1))


def test_since_west_of_utc_and_in_the_future(
    conn: sqlite3.Connection, transcripts: Path, projects: Path
) -> None:
    imp = Importer(conn, FixedClock(NOW), transcripts, ZoneInfo("America/New_York"))
    kept(projects, A, end=datetime(2026, 10, 15, 2, 0, tzinfo=UTC))  # 22:00 on the 14th there
    kept(projects, B, end=datetime(2026, 10, 15, 4, 0, tzinfo=UTC))  # 00:00 on the 15th there
    result = imp.run(projects, exclude=(), since=date(2026, 10, 15))
    assert [s.ext_id for s in result.queued] == [B]
    later = imp.run(projects, exclude=(), since=date(2026, 12, 1))
    assert (later.queued, later.filtered, later.known) == ([], 1, 1)


@pytest.mark.parametrize(
    ("project", "expected"),
    [
        ("/home/example/plot-app", [A, B]),
        ("/home/example/plot-app/", [A, B]),
        ("/home/example/missing", []),
    ],
)
def test_project_limits_to_one_folder(
    imp: Importer, projects: Path, project: str, expected: list[str]
) -> None:
    kept(projects, A, cwd="/home/example/plot-app", end=NOW - timedelta(days=3))
    kept(projects, B, cwd="/home/example/plot-app/src", end=NOW - timedelta(days=2))
    kept(projects, C, cwd="/home/example/plot-app2")
    result = imp.run(projects, exclude=(), project=project)
    assert [s.ext_id for s in result.queued] == expected
    assert result.filtered == 3 - len(expected)


def test_project_on_windows_ignores_case(imp: Importer, projects: Path) -> None:
    kept(projects, A, cwd="C:\\Users\\Example\\Plot-App\\src")
    result = imp.run(projects, exclude=(), project="c:\\users\\example\\plot-app")
    assert [s.ext_id for s in result.queued] == [A]


def test_every_session_lands_in_one_counter(imp: Importer, projects: Path) -> None:
    sessions = Sessions(imp._conn, FixedClock(NOW - timedelta(days=9)))
    sessions.start(A, cwd="/home/example/private", transcript_src=None, source=StartSource.STARTUP)
    kept(projects, A, cwd="/home/example/private")  # known and excluded → known
    kept(projects, B, cwd="/home/example/private", end=NOW - timedelta(hours=1))  # active first
    kept(projects, C, cwd="/home/example/private", end=NOW - timedelta(days=20))  # excluded first
    write(projects / "-p" / "44444444-4444-4444-8444-444444444444.jsonl", ["{bad"])
    kept(projects, "55555555-5555-4555-8555-555555555555", end=NOW - timedelta(days=20))
    kept(projects, "66666666-6666-4666-8666-666666666666")
    result = imp.run(projects, exclude=("/home/example/private",), since=date(2026, 10, 25))
    assert (result.known, result.active, result.excluded) == (1, 1, 1)
    assert (result.filtered, result.unusable, len(result.queued)) == (1, 1, 1)
    assert total(result) == 6


def test_run_twice_queues_once(imp: Importer, projects: Path) -> None:
    kept(projects, A)
    kept(projects, B)
    assert len(imp.run(projects, exclude=()).queued) == 2
    again = imp.run(projects, exclude=())
    assert (again.queued, again.known, again.tokens) == ([], 2, 0)


def test_a_failure_mid_run_keeps_what_was_queued(
    imp: Importer, projects: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept(projects, A, end=NOW - timedelta(days=3))
    kept(projects, B, end=NOW - timedelta(days=2))
    real = copy_transcript
    calls = []

    def flaky(src: Path, dest: Path, ext_id: str, **kw: Any) -> Any:
        calls.append(ext_id)
        if ext_id == B:
            raise OSError("disk full")
        return real(src, dest, ext_id, **kw)

    monkeypatch.setattr("memjoin.core.importer.copy_transcript", flaky)
    with pytest.raises(OSError, match="disk full"):
        imp.run(projects, exclude=())
    assert [r[0] for r in imp._conn.execute("SELECT ext_id FROM sessions")] == [A]
    monkeypatch.setattr("memjoin.core.importer.copy_transcript", real)
    rerun = imp.run(projects, exclude=())
    assert ([s.ext_id for s in rerun.queued], rerun.known) == ([B], 1)


def test_a_hook_that_wins_the_race_makes_it_known(
    conn: sqlite3.Connection,
    imp: Importer,
    projects: Path,
    transcripts: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept(projects, A)
    real = copy_transcript

    def hook_first(src: Path, dest: Path, ext_id: str, **kw: Any) -> Any:
        result = real(src, dest, ext_id, **kw)
        Sessions(conn, FixedClock(NOW)).start(
            ext_id, cwd=CWD, transcript_src=str(src), source=StartSource.RESUME
        )
        return result

    monkeypatch.setattr("memjoin.core.importer.copy_transcript", hook_first)
    result = imp.run(projects, exclude=())
    assert (result.queued, result.known) == ([], 1)
    rows = conn.execute("SELECT status, end_reason FROM sessions").fetchall()
    assert [tuple(r) for r in rows] == [("idle", None)]  # the hook's row, untouched
    assert "I use R" in (transcripts / f"{A}.jsonl").read_text(encoding="utf-8")


def test_imported_sessions_reach_a_batch(
    conn: sqlite3.Connection, imp: Importer, projects: Path, transcripts: Path
) -> None:
    kept(projects, A, text="I switched my thesis to Bayesian methods", end=NOW - timedelta(days=3))
    write(
        projects / "-p" / f"{B}.jsonl",
        [{"type": "system", "cwd": CWD, "timestamp": ts(NOW - timedelta(days=2))}],
    )
    imp.run(projects, exclude=())
    batch = BatchBuilder(conn, FixedClock(NOW), transcripts).next(())
    assert batch is not None
    assert "Bayesian methods" in batch.text
    assert [p.session.ext_id for p in batch.parts] == [A]
    status = conn.execute("SELECT status FROM sessions WHERE ext_id = ?", (B,)).fetchone()[0]
    assert status == "skipped"  # no prompt: the pre-filter skips it


def test_tokens_estimate_the_batch_text(
    conn: sqlite3.Connection, transcripts: Path, projects: Path
) -> None:
    counter = HeuristicTokenCounter()
    imp = Importer(conn, FixedClock(NOW), transcripts, counter=counter)
    kept(projects, A, text="short")
    one = imp.run(projects, exclude=()).tokens
    kept(projects, B, text="a much longer prompt " * 50)
    two = imp.run(projects, exclude=()).tokens
    assert 0 < one < two
    shown = read_transcript(transcripts / f"{B}.jsonl").lines
    assert two >= counter.count(" ".join(line.text for line in shown))


def test_an_import_blanks_a_forgotten_entry(
    conn: sqlite3.Connection, imp: Importer, projects: Path, transcripts: Path
) -> None:
    end = NOW - timedelta(days=2)
    secret = {**prompt("walrus secret", end - timedelta(hours=1)), "uuid": "gone"}
    write(projects / "-home-example-plot-app" / f"{A}.jsonl", [secret, answer("noted", end)])
    conn.execute("INSERT INTO forgotten_entries (entry_uuid) VALUES ('gone')")
    assert len(imp.run(projects, exclude=()).queued) == 1
    assert "walrus" not in (transcripts / f"{A}.jsonl").read_text(encoding="utf-8")


# --- times and folders the OS can't use (wave 2, A6.R1) ---


@pytest.mark.parametrize(
    "stamp", ["1969-06-01T00:00:00Z", "0001-01-01T00:00:00Z", "9999-12-31T23:00:00Z"]
)
def test_a_time_out_of_any_local_calendar_is_no_time(projects: Path, stamp: str) -> None:
    """`import` died after queuing such a session, and its row then broke the card."""
    entry = {"type": "user", "origin": {"kind": "human"}, "message": {"content": "x"}}
    write(projects / "-p" / f"{A}.jsonl", [entry | {"cwd": CWD, "timestamp": stamp}])
    found, unusable = scan(projects)
    assert (found, unusable) == ([], 1)


def test_a_folder_that_isnt_text_is_no_folder(projects: Path) -> None:
    day = NOW - timedelta(days=1)
    write(projects / "-p" / f"{A}.jsonl", [prompt("x", day, cwd="/home/\ud83d")])
    found, unusable = scan(projects)
    assert (found, unusable) == ([], 1)
