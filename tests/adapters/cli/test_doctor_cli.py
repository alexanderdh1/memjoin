"""`memjoin doctor` on the command line, and the hook timing behind its last check (slice 6
cycle 13, owner decision 7)."""

import io
import os
import stat
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

import memjoin
from memjoin.adapters.cli import hook
from memjoin.adapters.cli.commands import COMMANDS
from memjoin.adapters.cli.hook import record_time, timed_main
from memjoin.adapters.cli.main import main
from memjoin.core.backups import backup_lock
from memjoin.core.plugin_version import record

NOW = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)


def found(name: str) -> str | None:
    return f"/bin/{name}"


def cli(home: Path, *argv: str, find: Callable[[str], str | None] = found) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=None,
        find_command=find,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    assert cli(h, "init")[0] == 0
    return h


def errors_log(home: Path) -> Path:
    return home / "logs" / "hook-errors.log"


# --- the command ---


def test_a_fresh_data_dir_is_healthy(home: Path) -> None:
    code, out, _ = cli(home, "doctor")
    assert code == 0
    assert out.splitlines()[0].startswith("ok  schema: v")
    assert all(line.startswith("ok  ") for line in out.splitlines())


def test_an_odd_hook_times_line_keeps_doctor_healthy(home: Path) -> None:
    """Wave 2, A6.18: one `²` in the info line's log made doctor exit 1."""
    (home / "logs").mkdir(exist_ok=True)
    (home / "logs" / "hook-times.log").write_text(
        "2026-11-06T11:00:00Z Stop ²\n2026-11-06T11:00:00Z Stop 120\n", encoding="utf-8"
    )
    code, out, _ = cli(home, "doctor")
    assert code == 0
    assert "Stop: median 120 ms, slowest 120 ms (n=1)" in out


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_a_fresh_posix_data_dir_is_private(home: Path) -> None:
    """Wave 2, A6.1: SQLite made `memory.db` 0o644 and the new check failed every install."""
    assert stat.S_IMODE(home.stat().st_mode) == 0o700
    assert stat.S_IMODE((home / "memory.db").stat().st_mode) == 0o600
    code, out, _ = cli(home, "doctor")
    assert code == 0
    assert "ok  permissions: only you can read the data" in out.splitlines()


def test_missing_commands_give_exit_1_in_a_stable_order(home: Path) -> None:
    code, out, _ = cli(home, "doctor", find=lambda _: None)
    assert code == 1
    assert "!!  commands: " in out
    assert "memjoin, memjoin-hook, memjoin-guard, memjoin-display, memjoin-mcp, sysbackup" in out


def test_every_command_is_looked_for(home: Path) -> None:
    asked: list[str] = []

    def find(name: str) -> str | None:
        asked.append(name)
        return found(name)

    cli(home, "doctor", find=find)
    assert asked == list(COMMANDS)


def test_doctor_compares_with_the_running_code(home: Path) -> None:
    record(home, memjoin.__version__)
    code, out, _ = cli(home, "doctor")
    assert code == 0
    assert f"ok  plugin: {memjoin.__version__}" in out


def test_a_problem_gives_exit_1(home: Path) -> None:
    errors_log(home).parent.mkdir(exist_ok=True)
    errors_log(home).write_text("2026-11-06T10:00:00Z Stop marker OSError\n")
    code, out, _ = cli(home, "doctor")
    assert code == 1
    assert "!!  hook errors: 1 " in out


def test_clear_archives_without_overwriting(home: Path) -> None:
    logs = home / "logs"
    logs.mkdir(exist_ok=True)
    for n in range(3):
        errors_log(home).write_text(f"2026-11-06T10:00:0{n}Z Stop marker OSError\n")
        code, out, _ = cli(home, "doctor", "--clear")
        assert code == 0
        assert "hook errors: moved to logs/" in out
    assert sorted(p.name for p in logs.glob("hook-errors-*.log")) == [
        "hook-errors-2026-11-06-2.log",
        "hook-errors-2026-11-06-3.log",
        "hook-errors-2026-11-06.log",
    ]
    assert not errors_log(home).exists()


def test_clear_with_nothing_to_clear(home: Path) -> None:
    code, out, _ = cli(home, "doctor", "--clear")
    assert code == 0
    assert "nothing to clear" in out


def test_full_runs_the_integrity_check(home: Path) -> None:
    assert "integrity_check: ok" in cli(home, "doctor", "--full")[1]


def test_not_set_up(tmp_path: Path) -> None:
    code, _, err = cli(tmp_path / "none", "doctor")
    assert code == 1
    assert "memjoin init" in err


def test_doctor_writes_no_timing(home: Path) -> None:
    cli(home, "doctor")
    assert not (home / "logs" / "hook-times.log").exists()


# --- hook timing ---


def lines(home: Path) -> list[str]:
    path = home / "logs" / "hook-times.log"
    return path.read_text().splitlines() if path.exists() else []


def test_record_time_appends_one_line(home: Path) -> None:
    record_time(home, "UserPromptSubmit", 140, NOW)
    assert lines(home) == ["2026-11-06T12:00:00Z UserPromptSubmit 140"]


def test_a_strange_event_name_is_never_written_raw(home: Path) -> None:
    record_time(home, "Bad Name\nInjected 5", 10, NOW)
    assert lines(home) == ["2026-11-06T12:00:00Z ? 10"]


def test_no_data_dir_no_file(tmp_path: Path) -> None:
    bare = tmp_path / "bare"
    bare.mkdir()
    record_time(bare, "Stop", 5, NOW)
    assert list(bare.iterdir()) == []


def test_the_cap_boundary(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hook, "TIMES_CAP_BYTES", 1000)
    monkeypatch.setattr(hook, "TIMES_KEEP_LINES", 5)
    path = home / "logs" / "hook-times.log"
    path.parent.mkdir(exist_ok=True)
    line = b"2026-11-06T12:00:00Z Stop 1" + bytes([10])  # 28 bytes
    pad = 1000 - 28 - 28 * 30  # one filler line so the next record lands exactly on the cap
    path.write_bytes(b"2026-11-06T12:00:00Z Stop " + b"9" * (pad - 27) + bytes([10]) + line * 30)
    record_time(home, "Stop", 1, NOW)
    assert path.stat().st_size == 1000  # exactly the cap: kept as it is
    record_time(home, "Stop", 2, NOW)  # one line over: rewritten
    kept = lines(home)
    assert len(kept) == 5
    assert kept[-1].endswith(" 2")


def test_the_cap_keeps_the_newest_lines_in_order(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hook, "TIMES_CAP_BYTES", 100)
    monkeypatch.setattr(hook, "TIMES_KEEP_LINES", 3)
    for n in range(6):
        record_time(home, "Stop", n, NOW)
    assert [line.split()[-1] for line in lines(home)] == ["3", "4", "5"]


def test_an_unwritable_log_is_silent(home: Path) -> None:
    (home / "logs").mkdir(exist_ok=True)
    (home / "logs" / "hook-times.log").mkdir()  # a folder where the file should be
    record_time(home, "Stop", 5, NOW)  # no exception


def run_timed(home: Path, event: str) -> None:
    ticks = iter([1.25])
    timed_main(
        [event],
        stdin=b"",
        stdout=io.StringIO(),
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        spawn=lambda *a, **k: None,
        started=1.0,
        ticks=lambda: next(ticks),
    )


def test_a_hook_event_is_timed(home: Path) -> None:
    run_timed(home, "Stop")
    assert lines(home) == ["2026-11-06T12:00:00Z Stop 250"]


def test_a_detached_job_is_not_timed(home: Path) -> None:
    with backup_lock(home / "backups"):  # keep the job's housekeeping cheap
        run_timed(home, "_sweep")
    assert lines(home) == []


def test_a_garbage_database_is_reported(home: Path) -> None:
    for suffix in ("-wal", "-shm"):
        (home / f"memory.db{suffix}").unlink(missing_ok=True)
    (home / "memory.db").write_bytes(b"this is not a database at all, just bytes" * 50)
    code, out, _ = cli(home, "doctor")
    assert code == 1
    assert "!!" in out


# --- memjoin stats ---


def test_stats_prints_the_summary(home: Path) -> None:
    code, out, _ = cli(home, "stats")
    assert code == 0
    assert out.startswith("last 30 days\n")
    assert "estimates:" in out


@pytest.mark.parametrize(
    ("days", "code"),
    [("1", 0), ("3650", 0), ("0", 2), ("3651", 2), ("x", 2), ("1.5", 2), ("-3", 2), (chr(178), 2)],
)
def test_stats_days(home: Path, days: str, code: int) -> None:
    assert cli(home, "stats", "--days", days)[0] == code


def test_stats_not_set_up(tmp_path: Path) -> None:
    code, _, err = cli(tmp_path / "none", "stats")
    assert code == 1
    assert "memjoin init" in err
