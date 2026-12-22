"""The owner CLI: init (idempotent), profile (read-only), migrate."""

import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli.main import main
from memjoin.core import paths
from memjoin.core.clock import FixedClock
from memjoin.core.config import Config, load_config
from memjoin.core.db import connect
from memjoin.core.errors import MigrationError
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import data_dir
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.task_kinds import TASK_KINDS

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
GIT = shutil.which("git")
LATEST = len(packaged_migrations())


def cli(home: Path, *argv: str, git: str | None = GIT, cwd: str = "/x") -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd=cwd,
        git=git,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "memory"


def version(home: Path) -> int:
    conn = connect(home / "memory.db")
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def counts(home: Path) -> tuple[int, ...]:
    conn = sqlite3.connect(home / "memory.db")
    try:
        return tuple(
            conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("sessions", "time_events", "injection_log")
        )
    finally:
        conn.close()


# --- init ---


@pytest.fixture
def open_umask() -> Iterator[None]:
    """The umask that left a new data dir at 0775 on a clean Linux install."""
    old = os.umask(0o002)
    try:
        yield
    finally:
        os.umask(old)


def mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
@pytest.mark.usefixtures("open_umask")
def test_init_makes_a_new_data_dir_private(home: Path) -> None:
    assert cli(home, "init", git=None)[0] == 0
    assert (home / "memory.db").is_file()
    assert mode(home) == 0o700


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
@pytest.mark.usefixtures("open_umask")
def test_init_makes_only_the_data_dir_private(tmp_path: Path) -> None:
    home = tmp_path / "a" / "b" / "memory"
    assert cli(home, "init", git=None)[0] == 0
    assert mode(home) == 0o700
    assert mode(tmp_path / "a") == mode(tmp_path / "a" / "b") == 0o775


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_init_keeps_the_mode_of_an_existing_folder(home: Path) -> None:
    home.mkdir()
    home.chmod(0o750)
    assert cli(home, "init", git=None)[0] == 0
    assert (home / "memory.db").is_file()
    assert mode(home) == 0o750


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
@pytest.mark.usefixtures("open_umask")
def test_init_twice_stays_private(home: Path) -> None:
    assert cli(home, "init", git=None)[0] == 0
    assert cli(home, "init", git=None)[0] == 0
    assert mode(home) == 0o700
    assert version(home) == LATEST


def test_init_creates_everything(home: Path) -> None:
    code, out, err = cli(home, "init")
    assert code == 0
    assert version(home) == LATEST
    assert load_config(home / "config.toml") == (Config(None, 1500), [])
    ignore = (home / ".gitignore").read_text(encoding="utf-8")
    for entry in ("/*", "!/.gitignore", "!/export/", "/export/sensitive.md"):
        assert entry in ignore.splitlines()
    assert f"memory.db: schema v0 → v{LATEST}" in out
    assert "config.toml: created" in out
    assert "claude plugin install" in out
    if GIT:
        assert (home / ".git").is_dir()
        status = subprocess.run(
            [GIT, "-C", str(home), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert status.splitlines() == ["?? .gitignore"]  # the database and config stay out
        assert err == ""
    assert not (home / "backups").exists()  # an empty v0 database needs no backup


def test_the_config_template_names_every_setting(home: Path) -> None:
    assert cli(home, "init")[0] == 0
    text = (home / "config.toml").read_text(encoding="utf-8")
    assert "[search]" in text
    assert 'languages = ["en"]' in text
    assert 'delivery = "lookup"' in text
    assert load_config(home / "config.toml")[1] == []
    # every setting it names, made live, is a known one (wave 2, A6.13)
    live = text.replace('# zone = "Europe/Berlin"', 'zone = "Europe/Berlin"')
    (home / "config.toml").write_text(live, encoding="utf-8")
    assert load_config(home / "config.toml") == (load_config(home / "config.toml")[0], [])
    assert load_config(home / "config.toml")[0].zone == "Europe/Berlin"


def test_init_twice_keeps_everything(home: Path) -> None:
    cli(home, "init")
    edited = "# mine\n[card]\nmax_tokens = 800\n"
    (home / "config.toml").write_text(edited, encoding="utf-8")
    (home / ".gitignore").write_text("custom\n", encoding="utf-8")
    code, out, _ = cli(home, "init")
    assert code == 0
    assert (home / "config.toml").read_text(encoding="utf-8") == edited
    assert (home / ".gitignore").read_text(encoding="utf-8") == "custom\n"
    assert f"schema v{LATEST} is current" in out
    assert "config.toml: found, kept" in out
    if GIT:
        assert "git: found" in out


def test_init_completes_a_partial_setup(home: Path) -> None:
    home.mkdir()
    (home / "config.toml").write_text("[card]\nmax_tokens = 900\n", encoding="utf-8")
    assert cli(home, "init")[0] == 0
    assert version(home) == LATEST
    assert (home / ".gitignore").exists()
    assert (home / "config.toml").read_text(encoding="utf-8") == "[card]\nmax_tokens = 900\n"


def test_init_without_git_warns(home: Path, tmp_path: Path) -> None:
    code, _, err = cli(home, "init", git=None)
    assert code == 0
    assert "git: not found" in err
    assert not (home / ".git").exists()
    code, _, err = cli(tmp_path / "other", "init", git=str(tmp_path / "no-such-git"))
    assert code == 0
    assert "git init` failed" in err


@pytest.mark.parametrize("what", ["home", "db"])
def test_init_refuses_non_folders(home: Path, what: str) -> None:
    if what == "home":
        home.write_text("x", encoding="utf-8")
    else:
        (home / "memory.db").mkdir(parents=True)
    code, _, err = cli(home, "init")
    assert code == 1
    assert "not a" in err


def test_init_touches_nothing_outside_the_data_dir(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "user"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    cli(home, "init")
    assert list(fake_home.iterdir()) == []


def test_data_dir_expands_the_home_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(paths, "PACKAGE_FILE", tmp_path / "paths.py")  # no worktree above it
    assert data_dir({"MEMORY_HOME": "~/mem"}) == tmp_path / "mem"
    assert data_dir({}) == tmp_path / ".personal-memory"


def test_a_command_run_from_a_linked_worktree_finds_no_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plan 0015: unfinished code, migrations included, must not open the real database."""
    user, project = tmp_path / "user", tmp_path / "wt" / "memjoin"
    for folder in (user / ".personal-memory", project / "src" / "memjoin" / "core"):
        folder.mkdir(parents=True)
    (user / ".personal-memory" / "memory.db").write_bytes(b"the real one")
    (tmp_path / "wt" / ".git").write_text("gitdir: /r/.git/worktrees/wt", encoding="utf-8")
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("USERPROFILE", str(user))
    monkeypatch.setattr(paths, "PACKAGE_FILE", project / "src" / "memjoin" / "core" / "paths.py")
    out, err = io.StringIO(), io.StringIO()
    code = main(["doctor"], stdout=out, stderr=err, env={}, now=NOW, cwd="/x", git=None)
    assert code == 1
    assert str(project / ".memory-home") in err.getvalue()
    assert (user / ".personal-memory" / "memory.db").read_bytes() == b"the real one"


# --- profile ---


def test_profile_prints_the_card_and_writes_nothing(home: Path) -> None:
    cli(home, "init")
    conn = connect(home / "memory.db")
    Memory(conn, FixedClock(NOW)).add_fact(
        "bullet lists over prose",
        Category.PREFERENCE,
        provenance=Provenance(Source.STATED),
        confidence=0.9,
    )
    conn.close()
    before = counts(home), version(home)
    code, out, _ = cli(home, "profile", "--cwd", "/home/example/plot-app")
    assert code == 0
    assert out.startswith("memjoin · about the user · 2026-11-01")
    assert "bullet lists over prose (f1)" in out
    assert (counts(home), version(home)) == before


def test_profile_shows_the_project_s_past_tasks_without_a_time(home: Path) -> None:
    """Newer samples of another project don't push these off: the card filters, then cuts."""
    from memjoin.core.ids import new_uuid

    cli(home, "init")
    conn = connect(home / "memory.db")
    memory = Memory(conn, FixedClock(NOW))
    stated = Provenance(Source.STATED)
    plot = memory.add_episode(
        EpisodeKind.PROJECT, "plot-app", provenance=stated, path="/home/example/plot-app"
    ).id
    thesis = memory.add_episode(
        EpisodeKind.PROJECT, "thesis", provenance=stated, path="/home/example/thesis"
    ).id
    at = "2026-10-20T12:00:00Z"
    for title, episode in [("CSV export", plot), ("Login form", plot), *[("Chapter", thesis)] * 8]:
        conn.execute(
            "INSERT INTO tasks (uuid, title, kind, mode, episode_id, estimate_min, status, "
            "started_at, ended_at, active_s, recorded_at) "
            "VALUES (?, ?, 'feature', 'build', ?, 45.0, 'done', ?, ?, 1800, ?)",
            (new_uuid(), title, episode, at, at, at),
        )
    conn.close()
    code, out, _ = cli(home, "profile", "--cwd", "/home/example/plot-app")
    assert code == 0
    found = next(x for x in out.split("\n") if x.startswith("past tasks:"))
    assert found == "past tasks: t2 feature Login form · t1 feature CSV export"
    assert "Chapter" not in out
    for text in ("45", "30", "1800", "min"):
        assert text not in found


@pytest.mark.parametrize(
    ("value", "cwd"), [(".", "/home/example/plot-app"), ("..", "/home/example/plot-app/src")]
)
def test_profile_cwd_may_be_relative(home: Path, value: str, cwd: str) -> None:
    """Wave 2, A6.11: `--cwd .` was used as written and matched no project."""
    cli(home, "init")
    conn = connect(home / "memory.db")
    Memory(conn, FixedClock(NOW)).add_episode(
        EpisodeKind.PROJECT,
        "plot-app",
        provenance=Provenance(Source.STATED),
        path="/home/example/plot-app",
    )
    conn.close()
    code, out, _ = cli(home, "profile", "--cwd", value, cwd=cwd)
    assert code == 0
    assert any(line.startswith("project here: plot-app") for line in out.split("\n"))


def old_schema(home: Path, upto: int = 3) -> None:
    home.mkdir(parents=True)
    conn = connect(home / "memory.db")
    migrate(conn, packaged_migrations()[:upto], backup_dir=None, clock=FixedClock(NOW))
    conn.close()


def fail_with(exc: BaseException) -> Any:
    def fail(*args: object, **kw: object) -> object:
        raise exc

    return fail


@pytest.mark.parametrize("command", ["migrate", "init"])
def test_a_backup_that_cant_be_written_stops_the_migration_cleanly(
    home: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Wave 2, A6.7: a traceback, where one line says what happened."""
    old_schema(home)
    monkeypatch.setattr("memjoin.core.migrate._backup", fail_with(PermissionError("denied")))
    code, _, err = cli(home, command)
    assert (code, err) == (1, "backup failed, nothing migrated: PermissionError\n")
    assert version(home) == 3


@pytest.mark.parametrize(
    ("exc", "line"),
    [
        (MigrationError("0004_x.sql failed: boom"), "migration failed: 0004_x.sql failed: boom"),
        (sqlite3.OperationalError("database is locked"), "migration stopped: OperationalError"),
    ],
)
def test_a_failing_migration_stops_cleanly(
    home: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException, line: str
) -> None:
    old_schema(home)
    monkeypatch.setattr("memjoin.core.migrate._apply", fail_with(exc))
    code, _, err = cli(home, "migrate")
    assert (code, err) == (1, line + "\n")


def test_init_on_a_new_folder_takes_no_backup_so_a_bad_backup_folder_is_harmless(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("memjoin.core.migrate._backup", fail_with(PermissionError("denied")))
    code, _, err = cli(home, "init")
    assert (code, err) == (0, "")
    assert list((home / "backups").glob("memory-v*")) == []


def test_profile_names_a_past_tasks_pace_when_it_isnt_the_kinds_default(home: Path) -> None:
    """Wave 2, A3.10: the stored pace reaches the card."""
    from memjoin.core.ids import new_uuid

    cli(home, "init")
    conn = connect(home / "memory.db")
    at = "2026-10-20T12:00:00Z"
    for title, pace in [("CSV export", "claude"), ("Kata", "user")]:
        conn.execute(
            "INSERT INTO tasks (uuid, title, kind, mode, pace, estimate_min, status, "
            "started_at, ended_at, active_s, recorded_at) "
            "VALUES (?, ?, 'feature', 'build', ?, 45.0, 'done', ?, ?, 1800, ?)",
            (new_uuid(), title, pace, at, at, at),
        )
    conn.close()
    code, out, _ = cli(home, "profile", "--cwd", "/home/example/elsewhere")
    assert code == 0
    found = next(x for x in out.split("\n") if x.startswith("past tasks:"))
    assert found == "past tasks: t2 feature Kata by:user · t1 feature CSV export"


def test_profile_follows_the_config(home: Path) -> None:
    cli(home, "init")
    (home / "config.toml").write_text("[card]\nmax_tokens = 100\n", encoding="utf-8")
    conn = connect(home / "memory.db")
    mem = Memory(conn, FixedClock(NOW))
    for n in range(40):
        mem.add_fact(
            f"preference number {n}",
            Category.PREFERENCE,
            provenance=Provenance(Source.STATED),
            confidence=0.9,
        )
    conn.close()
    _, out, _ = cli(home, "profile")
    assert "more (recall)" in out


def test_profile_and_migrate_need_a_setup(home: Path) -> None:
    for command in ("profile", "migrate"):
        code, _, err = cli(home, command)
        assert code == 1
        assert "memjoin init" in err
        assert not home.exists()
    home.mkdir()
    assert cli(home, "profile")[0] == 1
    assert list(home.iterdir()) == []


def test_profile_never_migrates(home: Path) -> None:
    home.mkdir()
    connect(home / "memory.db").close()  # an empty v0 database
    code, _, err = cli(home, "profile")
    assert code == 1
    assert "memjoin migrate" in err
    assert version(home) == 0


# --- migrate ---


def test_migrate(home: Path) -> None:
    home.mkdir()
    connect(home / "memory.db").close()
    assert cli(home, "migrate")[:2] == (0, f"schema v0 → v{LATEST}\n")
    assert cli(home, "migrate")[:2] == (0, f"schema v{LATEST} is current\n")
    assert not (home / "backups").exists()


def test_migrate_refuses_a_newer_schema(home: Path) -> None:
    cli(home, "init")
    conn = connect(home / "memory.db")
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    code, _, err = cli(home, "migrate")
    assert code == 1
    assert "newer" in err
    assert version(home) == 99
    assert not (home / "backups").exists()


# --- usage ---


@pytest.mark.parametrize("argv", [[], ["nope"]])
def test_usage_errors(home: Path, argv: list[str]) -> None:
    code, _, _ = cli(home, *argv)
    assert code == 2


def test_help_is_plain(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(home, "--help")[0] == 0
    printed = capsys.readouterr().out
    assert "init" in printed
    assert "\x1b[" not in printed


def test_failing_git_init_and_existing_git(home: Path, tmp_path: Path) -> None:
    import sys

    code, _, err = cli(home, "init", git=sys.executable)  # "python init ..." exits non-zero
    assert code == 0
    assert "git init` failed" in err
    other = tmp_path / "other"
    (other / ".git").mkdir(parents=True)
    code, out, _ = cli(other, "init")
    assert code == 0
    assert "git: found" in out


@pytest.mark.parametrize("command", [["review"], ["stats"], ["time-check"], ["recompute"]])
@pytest.mark.parametrize(("version", "said"), [(99, "newer"), (3, "memjoin migrate")])
def test_review_and_stats_refuse_a_schema_they_dont_know(
    home: Path, command: list[str], version: int, said: str
) -> None:
    """Wave 2, A6.4: an old schema read as a damaged database, a newer one exited 0."""
    cli(home, "init")
    conn = connect(home / "memory.db")
    conn.execute(f"PRAGMA user_version = {version}")
    conn.close()
    code, out, err = cli(home, *command)
    assert (code, out) == (1, "")
    assert said in err
    assert "copies are in backups" not in err


def test_profile_on_a_newer_schema(home: Path) -> None:
    cli(home, "init")
    conn = connect(home / "memory.db")
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    code, _, err = cli(home, "profile")
    assert code == 1
    assert "newer" in err
    assert "memjoin migrate" not in err


def test_profile_reports_config_problems(home: Path) -> None:
    cli(home, "init")
    (home / "config.toml").write_text("[card]\nmax_tokens = 5\n", encoding="utf-8")
    code, out, err = cli(home, "profile")
    assert code == 0
    assert "about the user" in out
    assert "max_tokens" in err


@pytest.mark.parametrize("command", ["profile", "migrate"])
def test_corrupt_database_is_one_line(home: Path, command: str) -> None:
    home.mkdir()
    (home / "memory.db").write_bytes(b"not a database" * 100)
    code, _, err = cli(home, command)
    assert code == 1
    assert err.count("\n") == 1
    assert "can't be used" in err


def test_refused_migration_still_writes_the_gitignore(home: Path) -> None:
    home.mkdir()
    conn = connect(home / "memory.db")
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    assert cli(home, "init")[0] == 1
    assert (home / ".gitignore").exists()


def test_profile_names_waiting_sessions(home: Path) -> None:
    cli(home, "init")
    conn = connect(home / "memory.db")
    Sessions(conn, FixedClock(NOW - timedelta(days=5))).start(
        "q1", cwd="/x", transcript_src=None, source=StartSource.STARTUP
    )
    conn.execute("UPDATE sessions SET status = 'pending', ended_at = '2026-10-28T12:00:00Z'")
    conn.close()
    code, out, _ = cli(home, "profile")
    assert code == 0
    assert out.rstrip().endswith(
        "memjoin: 1 session awaits consolidation (consolidate skill, oldest 2026-10-28)"
    )


# --- memjoin estimate (slice 5 cycle 11; the owner reads calibration, Claude never does) ---


def add_tasks(
    home: Path,
    kind: str,
    raw: float,
    actual_min: float,
    n: int,
    status: str = "done",
    pace: str = "claude",
) -> None:
    from memjoin.core.ids import new_uuid

    conn = connect(home / "memory.db")
    at = "2026-11-01T10:00:00Z"
    for _ in range(n):
        conn.execute(
            "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, declared_s, status, "
            "started_at, ended_at, active_s, recorded_at, pace) "
            "VALUES (?, 'x', ?, 'build', ?, 10, ?, ?, ?, ?, ?, ?)",
            (new_uuid(), kind, raw, status, at, at, int(actual_min * 60), at, pace),
        )
    conn.commit()
    conn.close()


def test_estimate_answers_for_a_kind(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 4)
    add_tasks(home, "feature", 30, 0, 1, status="dropped")
    before = counts(home)
    for raw in ("45", "45m"):
        code, out, err = cli(home, "estimate", "feature", raw)
        assert (code, err) == (0, "")
        assert out.startswith("feature: raw 45 min ≈ 68 min")
        assert "n=4 of 4, few · 1 dropped" in out
    assert cli(home, "estimate", "feature", "1h30m")[1].startswith("feature: raw 90 min ≈ 135 min")
    assert counts(home) == before  # read-only


def test_estimate_without_arguments_lists_every_kind(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 3)
    add_tasks(home, "bugfix", 20, 20, 2)
    code, out, _ = cli(home, "estimate")
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == (
        "calibration, Claude's pace · 5 finished tasks (raw estimate x factor = expected time)"
    )
    assert any(line.startswith("feature: x1.") and "n=3 of 5" in line for line in lines)
    assert any(line.startswith("bugfix: x1.") and "n=2 of 5" in line for line in lines)


def test_estimate_before_three_tasks(home: Path) -> None:
    cli(home, "init")
    assert cli(home, "estimate")[1] == (
        "calibration, Claude's pace · 0 finished tasks: no factor yet (3 needed)\n"
    )


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["chores", "45"], "kind"),
        (["feature", "0"], "estimate"),
        (["feature", "1.5h"], "45"),
        (["feature"], "both"),
    ],
)
def test_estimate_refuses_bad_input(home: Path, argv: list[str], message: str) -> None:
    cli(home, "init")
    code, out, err = cli(home, "estimate", *argv)
    assert (code, out) == (2, "")
    assert message in err


def test_estimate_needs_a_setup(home: Path) -> None:
    assert cli(home, "estimate")[0] == 1


@pytest.mark.parametrize("raw", [chr(0xFF14) + chr(0xFF15), "045", chr(0xB2), "+45", "9" * 5000])
def test_estimate_takes_plain_ascii_minutes_only(home: Path, raw: str) -> None:
    cli(home, "init")
    assert cli(home, "estimate", "feature", raw)[0] == 2


# --- estimate --json (phase 4 cycle 6) ---


def test_estimate_json_answers_with_one_line(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 4)
    add_tasks(home, "feature", 30, 0, 1, status="dropped")
    before = counts(home)
    code, out, err = cli(home, "estimate", "feature", "45m", "--json")
    assert (code, err) == (0, "")
    assert out.endswith("\n")
    assert len(out.splitlines()) == 1
    answer = json.loads(out)
    assert (answer["kind"], answer["raw_min"], answer["expected_min"]) == ("feature", 45, 68)
    assert (answer["n_kind"], answer["dropped"]) == (4, 1)
    assert counts(home) == before  # read-only


@pytest.mark.parametrize(("raw", "minutes"), [("45", 45), ("1h30m", 90)])
def test_estimate_json_reads_a_raw_estimate_like_the_text(
    home: Path, raw: str, minutes: int
) -> None:
    cli(home, "init")
    assert json.loads(cli(home, "estimate", "bugfix", raw, "--json")[1])["raw_min"] == minutes


def test_estimate_json_may_come_first(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 4)
    first = cli(home, "estimate", "--json", "feature", "45")
    assert first == cli(home, "estimate", "feature", "45", "--json")
    assert first[0] == 0


def test_estimate_json_without_a_pair_publishes_the_kinds(home: Path) -> None:
    cli(home, "init")
    code, out, err = cli(home, "estimate", "--json")
    assert (code, err) == (0, "")
    assert json.loads(out) == {"kinds": list(TASK_KINDS), "correction": "on"}
    assert len(TASK_KINDS) == 9


def test_the_published_kinds_need_no_setup(home: Path) -> None:
    code, out, err = cli(home, "estimate", "--json")
    assert (code, err) == (0, "")
    assert json.loads(out) == {"kinds": list(TASK_KINDS), "correction": "on"}
    assert not (home / "memory.db").exists()


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["chores", "45"], "admin"),  # names the kinds
        (["feature", "0"], "estimate"),
        (["feature", "1.5h"], "45"),
        (["feature"], "both"),
        (["feature", "45m", "extra"], "both"),
    ],
)
def test_estimate_json_keeps_stdout_for_json(home: Path, argv: list[str], message: str) -> None:
    cli(home, "init")
    code, out, err = cli(home, "estimate", *argv, "--json")
    assert (code, out) == (2, "")
    assert message in err


def test_estimate_json_for_a_kind_needs_a_setup(home: Path) -> None:
    code, out, _ = cli(home, "estimate", "feature", "45", "--json")
    assert (code, out) == (1, "")


# --- estimate --pace (phase 4 cycle 11d) ---


@pytest.fixture
def both_paces(home: Path) -> Path:
    """The same kinds at x2 for Claude and x0.5 for the user, so swapped groups fail."""
    cli(home, "init")
    for kind in ("feature", "reading"):
        add_tasks(home, kind, 30, 60, 4, pace="claude")
        add_tasks(home, kind, 30, 15, 3, pace="user")
    return home


@pytest.mark.parametrize(
    ("kind", "flags", "expected", "pace", "n_kind"),
    [
        ("feature", ["--pace", "user"], 15, "user", 3),
        ("feature", ["--pace", "claude"], 60, "claude", 4),
        ("reading", ["--pace", "claude"], 60, "claude", 4),
        ("reading", ["--pace", "user"], 15, "user", 3),
        ("feature", [], 60, "claude", 4),  # no flag: the kind's default
        ("reading", [], 15, "user", 3),
    ],
)
def test_estimate_answers_from_one_pace(
    both_paces: Path, kind: str, flags: list[str], expected: int, pace: str, n_kind: int
) -> None:
    code, out, err = cli(both_paces, "estimate", kind, "30", *flags, "--json")
    assert (code, err) == (0, "")
    result = json.loads(out)
    assert (result["expected_min"], result["pace"]) == (expected, pace)
    assert (result["n_kind"], result["n_global"]) == (n_kind, n_kind * 2)


def add_scored(home: Path, kind: str, pace: str, real: float, combined: float, n: int) -> None:
    """Finished tasks of 30 min raw with a stored prediction."""
    from memjoin.core.ids import new_uuid

    conn = connect(home / "memory.db")
    at = "2026-11-01T10:00:00Z"
    for _ in range(n):
        cur = conn.execute(
            "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, declared_s, status, "
            "started_at, ended_at, active_s, recorded_at, pace) "
            "VALUES (?, 'x', ?, 'build', 30.0, 0, 'done', ?, ?, ?, ?, ?)",
            (new_uuid(), kind, at, at, round(real * 60), at, pace),
        )
        conn.execute(
            "INSERT INTO task_predictions (task_id, combined_min) VALUES (?, ?)",
            (cur.lastrowid, combined),
        )
    conn.commit()
    conn.close()


def estimate(home: Path, *argv: str) -> dict[str, Any]:
    code, out, err = cli(home, "estimate", *argv, "--json")
    assert (code, err) == (0, "")
    answer: dict[str, Any] = json.loads(out)
    return answer


def test_estimate_json_nulls_before_three_samples(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 60, 2)
    answer = estimate(home, "feature", "30")
    assert ("combined_min", None) in answer.items()
    assert ("by_min", None) in answer.items()


def test_estimate_json_has_a_centre_before_three_scored_tasks(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 60, 3)
    add_scored(home, "feature", "claude", 60, 30, 2)
    answer = estimate(home, "feature", "30")
    assert answer["combined_min"] == 60  # five samples at x2: kind 60, scaled 60
    assert answer["by_min"] is None


def test_estimate_json_gives_the_upper_value_from_three_scored(home: Path) -> None:
    cli(home, "init")
    add_scored(home, "feature", "claude", 60, 30, 3)  # real / combined = 2
    answer = estimate(home, "feature", "30")
    assert answer["combined_min"] == 60
    assert answer["by_min"] == 120


def test_estimate_json_takes_both_from_one_pace(home: Path) -> None:
    cli(home, "init")
    add_scored(home, "feature", "claude", 60, 3, 3)  # a huge factor that must not count
    add_scored(home, "feature", "user", 15, 10, 3)  # real / combined = 1.5
    answer = estimate(home, "feature", "30", "--pace", "user")
    assert answer["combined_min"] == 15
    assert answer["by_min"] == 22  # 22.5, rounded as the other minutes are


def test_estimate_json_follows_the_kinds_default_pace(home: Path) -> None:
    cli(home, "init")
    add_scored(home, "reading", "claude", 60, 3, 3)
    add_scored(home, "reading", "user", 15, 10, 3)
    assert estimate(home, "reading", "30")["combined_min"] == 15


@pytest.mark.parametrize("error", [ValueError("bad"), ArithmeticError("bad"), sqlite3.Error("bad")])
def test_estimate_json_survives_a_failing_prediction(
    home: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 60, 3)

    def broken(*args: Any, **kw: Any) -> Any:
        raise error

    monkeypatch.setattr("memjoin.core.predictors.predict", broken)
    answer = estimate(home, "feature", "30")
    assert (answer["combined_min"], answer["by_min"]) == (None, None)
    assert answer["expected_min"] == 60


def test_estimate_text_is_unchanged_by_the_predictions(home: Path) -> None:
    cli(home, "init")
    add_scored(home, "feature", "claude", 60, 30, 3)
    code, out, _ = cli(home, "estimate", "feature", "30")
    assert code == 0
    assert out == "feature: raw 30 min ≈ 60 min (60-60) x2.0, n=3 of 3, few\n"


def test_stats_prints_the_scoreboard(home: Path) -> None:
    cli(home, "init")
    code, out, _ = cli(home, "stats")
    assert code == 0
    assert "scoreboard: no scored tasks yet\n" in out
    add_scored(home, "feature", "claude", 60, 30, 3)
    assert "scoreboard, Claude's pace · 3 scored tasks\n" in cli(home, "stats")[1]


def test_stats_prints_the_alone_split(home: Path) -> None:
    cli(home, "init")
    assert "alone / with Claude: no reading or exercise tasks yet\n" in cli(home, "stats")[1]
    linked(home, TODO, 20, kind="reading", pace="user")
    conn = connect(home / "memory.db")
    conn.execute("UPDATE tasks SET alone_s = 300")  # of 20 min, ended in the window
    conn.commit()
    conn.close()
    assert "alone / with Claude: no topic 25 % / 75 % (1 task)\n" in cli(home, "stats")[1]


def test_estimate_counts_the_dropped_tasks_of_its_pace(both_paces: Path) -> None:
    add_tasks(both_paces, "feature", 30, 0, 2, status="dropped", pace="user")
    add_tasks(both_paces, "feature", 30, 0, 1, status="dropped", pace="claude")
    answer = cli(both_paces, "estimate", "feature", "30", "--pace", "user", "--json")[1]
    assert json.loads(answer)["dropped"] == 2
    assert json.loads(cli(both_paces, "estimate", "feature", "30", "--json")[1])["dropped"] == 1


def test_estimate_text_names_a_pace_that_is_not_the_default(both_paces: Path) -> None:
    named = cli(both_paces, "estimate", "feature", "30", "--pace", "user")[1]
    assert named.startswith("feature (user pace): raw 30 min ≈ 15 min")
    assert cli(both_paces, "estimate", "feature", "30")[1].startswith("feature: raw 30 min")


@pytest.mark.parametrize(
    "argv",
    [
        ["--pace", "user", "feature", "30"],
        ["feature", "30", "--pace=user"],
    ],
)
def test_estimate_pace_goes_before_or_after_the_pair(both_paces: Path, argv: list[str]) -> None:
    assert cli(both_paces, "estimate", *argv) == cli(
        both_paces, "estimate", "feature", "30", "--pace", "user"
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["feature", "30", "--pace", "both"],
        ["feature", "30", "--pace", "both", "--json"],
        ["--pace", "user"],
        ["--pace", "user", "--json"],
    ],
)
def test_estimate_refuses_a_bad_pace(
    both_paces: Path, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = cli(both_paces, "estimate", *argv)
    assert (code, out) == (2, "")
    assert "--pace" in capsys.readouterr().err


def test_estimate_checks_the_kind_before_it_answers(both_paces: Path) -> None:
    code, out, err = cli(both_paces, "estimate", "chores", "30", "--pace", "claude", "--json")
    assert (code, out) == (2, "")
    assert "unknown task kind" in err


# --- memjoin todo-time (coordinator notice item 1; owner D-024, 2026-11-13) ---

TODO = "0f0e0d0c-0b0a-4090-8080-706050403020"
UNKNOWN = "1a2b3c4d-5e6f-4a1b-8c2d-3e4f5a6b7c8d"


def linked(
    home: Path, todo: str, minutes: int, kind: str = "feature", pace: str = "claude"
) -> None:
    from memjoin.core.ids import new_uuid

    conn = connect(home / "memory.db")
    at = "2026-11-01T10:00:00Z"
    conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, declared_s, status, "
        "started_at, ended_at, active_s, recorded_at, pace, todo_uuid) "
        "VALUES (?, 'x', ?, 'build', 30, 10, 'done', ?, ?, ?, ?, ?, ?)",
        (new_uuid(), kind, at, at, minutes * 60, at, pace, todo),
    )
    conn.commit()
    conn.close()


def test_todo_time_answers_per_uuid_in_json(home: Path) -> None:
    cli(home, "init")
    linked(home, TODO, 45)
    linked(home, TODO, 20, kind="reading", pace="user")
    code, out, err = cli(home, "todo-time", TODO, UNKNOWN, "--json")
    assert (code, err) == (0, "")
    assert json.loads(out) == {
        "todos": [
            {
                "todo": TODO,
                "tasks": 2,
                "active_s": 3900,
                "active_min": 65,
                "open": False,
                "linked": [
                    {
                        "kind": "feature",
                        "pace": "claude",
                        "status": "done",
                        "active_s": 2700,
                        "active_min": 45,
                    },
                    {
                        "kind": "reading",
                        "pace": "user",
                        "status": "done",
                        "active_s": 1200,
                        "active_min": 20,
                    },
                ],
            },
            {
                "todo": UNKNOWN,
                "tasks": 0,
                "active_s": 0,
                "active_min": 0,
                "open": False,
                "linked": [],
            },
        ],
        "devices": [],
    }
    assert out.count("\n") == 1


def test_todo_time_in_words(home: Path) -> None:
    cli(home, "init")
    linked(home, TODO, 45)
    assert cli(home, "todo-time", TODO)[1] == f"{TODO} · 1 task · 45 min\n"


def test_todo_time_bad_input_and_no_setup(home: Path) -> None:
    assert cli(home, "todo-time", TODO, "--json")[0] == 1  # not set up
    cli(home, "init")
    code, out, err = cli(home, "todo-time", "not-a-uuid", "--json")
    assert (code, out) == (2, "")
    assert "uuid" in err


# --- memjoin timed (phase 5 time check; owner 2026-11-14) ---


def test_timed_notes_a_hand_time_and_says_only_its_own_minutes(home: Path) -> None:
    cli(home, "init")
    linked(home, TODO, 45)  # t1: measured 45 min, estimated 30
    code, out, err = cli(home, "timed", "t1", "10:05", "11:10", "--breaks", "15")
    assert (code, err) == (0, "")
    assert out == "t1 noted: 2026-11-01 10:05-11:10, breaks 15 min → 50 min\n"
    assert "45" not in out  # never the measured time
    assert "30" not in out  # nor the estimate
    assert (home / "eval" / "hand-times.toml").is_file()


def test_timed_says_when_it_replaces_an_earlier_note(home: Path) -> None:
    cli(home, "init")
    linked(home, TODO, 45)
    cli(home, "timed", "t1", "10:05", "11:10")
    code, out, _ = cli(
        home, "timed", "t1", "10:00", "11:00", "--note", "redo", "--day", "2026-10-31"
    )
    assert code == 0
    assert out.splitlines()[1] == "replaces the earlier note of t1 (the last one counts)"


@pytest.mark.parametrize(
    "argv",
    [
        ("t1", "25:00", "11:00"),
        ("t1", "10:00", "11:00", "--breaks", "1.5"),
        ("t1", "10:00", "11:00", "--breaks", "abc"),
        ("t1", "10:00", "11:00", "--day", "2026-11-02"),  # tomorrow
        ("f1", "10:00", "11:00"),
        ("t1", "10:00"),
    ],
)
def test_timed_bad_input_is_exit_2(home: Path, argv: tuple[str, ...]) -> None:
    cli(home, "init")
    linked(home, TODO, 45)
    code, out, _ = cli(home, "timed", *argv)
    assert (code, out) == (2, "")  # argparse writes its own errors to the real stderr
    assert not (home / "eval").exists()


def test_timed_not_set_up_unknown_task_or_bad_file_is_exit_1(home: Path) -> None:
    assert cli(home, "timed", "t1", "10:00", "11:00")[0] == 1  # not set up
    cli(home, "init")
    code, _, err = cli(home, "timed", "t9", "10:00", "11:00")
    assert code == 1
    assert "t9" in err
    linked(home, TODO, 45)
    (home / "eval").mkdir()
    (home / "eval" / "hand-times.toml").write_text("[[broken", encoding="utf-8")
    code, _, err = cli(home, "timed", "t1", "10:00", "11:00")
    assert code == 1
    assert "hand-times.toml" in err


def test_timed_into_an_eval_file_is_exit_1(home: Path) -> None:
    cli(home, "init")
    linked(home, TODO, 45)
    (home / "eval").write_text("x", encoding="utf-8")
    code, _, err = cli(home, "timed", "t1", "10:00", "11:00")
    assert code == 1
    assert "hand-times.toml" in err


# --- memjoin time-check (phase 5 plan chunk 4; owner 2026-11-17) ---


def test_time_check_with_no_hand_times(home: Path) -> None:
    cli(home, "init")
    assert cli(home, "time-check") == (0, "time check: no hand times yet (memjoin timed)\n", "")


def test_time_check_sets_the_hand_time_against_the_measured_one(home: Path) -> None:
    cli(home, "init")
    linked(home, TODO, 45)  # t1: measured 45 min at Claude's pace
    cli(home, "timed", "t1", "10:05", "11:10", "--breaks", "15")  # 50 min by hand
    code, out, err = cli(home, "time-check")
    assert (code, err) == (0, "")
    assert "Claude's pace · 1 task · median 0.90 · too few for a verdict (3 needed)\n" in out
    assert "  worst: t1 0.90 (hand 50, measured 45 min: " in out


def test_time_check_not_set_up_or_a_bad_file_is_exit_1(home: Path) -> None:
    assert cli(home, "time-check")[0] == 1
    cli(home, "init")
    (home / "eval").mkdir()
    (home / "eval" / "hand-times.toml").write_text("[[broken", encoding="utf-8")
    code, out, err = cli(home, "time-check")
    assert (code, out) == (1, "")
    assert "hand-times.toml" in err


# --- memjoin recompute (the wait carry-over, owner 2026-11-18) ---


def test_recompute_brings_every_stored_time_up_to_the_rules(home: Path) -> None:
    cli(home, "init")
    assert cli(home, "recompute") == (0, "recomputed 0 tasks\n", "")
    linked(home, TODO, 45)  # 45 min stored, but no spans or events behind it
    linked(home, TODO, 20, kind="reading", pace="user")
    assert cli(home, "recompute") == (0, "recomputed 2 tasks\n", "")
    conn = connect(home / "memory.db")
    assert [r[0] for r in conn.execute("SELECT active_s FROM tasks ORDER BY id")] == [0, 0]
    conn.close()
    assert cli(home, "recompute") == (0, "recomputed 2 tasks\n", "")


def test_recompute_not_set_up_is_exit_1(home: Path) -> None:
    code, out, _ = cli(home, "recompute")
    assert (code, out) == (1, "")


# --- memjoin markers (phase 5 eval, part 6; owner 2026-11-17) ---


def test_markers_on_an_empty_data_dir(home: Path) -> None:
    cli(home, "init")
    code, out, err = cli(home, "markers")
    assert (code, err) == (0, "")
    assert out == (
        "tasks: 0 · start line 0 · last line 0\n"
        "start lines: 0 in 0 transcripts · not read 0 · read but no task 0\n"
        "markers.log: none\n"
    )


def test_markers_counts_a_lost_start_line_and_the_log(home: Path) -> None:
    cli(home, "init")
    stamp = "2026-11-01T09:00:0{}.000Z"
    start = 'memjoin: task+ "Secret title" feature 45m'
    lines = [
        {"type": "user", "timestamp": stamp.format(1), "message": {"content": "go"}},
        {
            "type": "assistant",
            "timestamp": stamp.format(2),
            "message": {"model": "m", "content": [{"type": "tool_use", "name": "Bash"}]},
        },
        {  # no timestamp: never read (a start line after a tool is read since plan 0012)
            "type": "assistant",
            "message": {"model": "m", "content": [{"type": "text", "text": f"{start}\nx"}]},
        },
    ]
    folder = home / "transcripts"
    folder.mkdir(exist_ok=True)
    (folder / "a.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), "utf-8")
    (folder / "b.jsonl").mkdir()
    (home / "logs").mkdir(exist_ok=True)
    log = "2026-11-01T09:00:04Z refused: task:9; ignored: secretword:4\n"
    (home / "logs" / "markers.log").write_text(log + log.replace("task:9", "task:4"), "utf-8")
    code, out, _ = cli(home, "markers")
    assert code == 0
    assert out.splitlines()[1:] == [
        "start lines: 1 in 1 transcripts · not read 1 · read but no task 0 · 1 unreadable",
        "markers.log: ignored other 2 · refused task 2",
    ]
    assert "Secret" not in out  # counts and fixed words only
    assert "secretword" not in out


@pytest.mark.parametrize(
    ("since", "code"), [("2026-13-01", 2), ("17-11-2026", 2), ("2030-01-01", 0)]
)
def test_markers_since(home: Path, since: str, code: int) -> None:
    cli(home, "init")
    assert cli(home, "markers", "--since", since)[0] == code


def test_markers_not_set_up_is_exit_1(home: Path) -> None:
    assert cli(home, "markers")[0] == 1


# --- estimate with the correction switched off (D-048) ---

CORRECTED = (
    "expected_min",
    "low_min",
    "high_min",
    "range95_min",
    "factor",
    "combined_min",
    "by_min",
)


def switch_off(home: Path) -> None:
    (home / "config.toml").write_text("[estimates]\ncorrect = false\n", encoding="utf-8")


def test_estimate_json_says_the_correction_is_on(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 4)
    answer = estimate(home, "feature", "45m")
    assert answer["correction"] == "on"
    assert answer["expected_min"] == 68
    assert answer["combined_min"] is not None


def test_estimate_json_off_gives_no_corrected_number(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import memjoin.core.predictors as predictors
    import memjoin.core.scoring as scoring

    def fail(*_: object, **__: object) -> None:
        raise AssertionError("a predictor ran with the correction off")

    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 4)
    add_tasks(home, "feature", 30, 0, 1, status="dropped")
    switch_off(home)
    monkeypatch.setattr(predictors, "predict", fail)
    monkeypatch.setattr(scoring, "by_minutes", fail)
    answer = estimate(home, "feature", "45m")
    assert answer["correction"] == "off"
    assert all(answer[key] is None for key in CORRECTED)
    assert (answer["kind"], answer["raw_min"], answer["pace"]) == ("feature", 45, "claude")
    assert (answer["n_kind"], answer["n_global"], answer["few"], answer["dropped"]) == (
        4,
        4,
        True,
        1,
    )


def test_an_old_reader_of_the_json_falls_back_to_the_raw_number(home: Path) -> None:
    """A caller that knows nothing of `correction` reads `expected_min` null, as before three
    finished tasks, and plans with `raw_min`."""
    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 4)
    switch_off(home)
    answer = estimate(home, "feature", "45m")
    planned = answer["expected_min"] if answer["expected_min"] is not None else answer["raw_min"]
    assert planned == 45


def test_estimate_text_off_says_so(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 4)
    on = cli(home, "estimate", "feature", "45")[1]
    switch_off(home)
    code, out, err = cli(home, "estimate", "feature", "45")
    assert (code, err) == (0, "")
    assert out == on.rstrip("\n") + " · correction off\n"


def test_estimate_table_off_starts_with_a_line_saying_so(home: Path) -> None:
    cli(home, "init")
    add_tasks(home, "feature", 30, 45, 3)
    on = cli(home, "estimate")[1]
    switch_off(home)
    code, out, _ = cli(home, "estimate")
    assert code == 0
    assert out == "correction off: config.toml [estimates] correct = false\n" + on


def test_estimate_json_kinds_say_the_correction_is_off(home: Path) -> None:
    """For `tasks doctor`, which asks only this form: no calibration in it."""
    cli(home, "init")
    switch_off(home)
    code, out, err = cli(home, "estimate", "--json")
    assert (code, err) == (0, "")
    assert json.loads(out) == {"kinds": list(TASK_KINDS), "correction": "off"}


def test_estimate_json_kinds_off_need_no_setup(home: Path) -> None:
    home.mkdir()
    switch_off(home)
    assert json.loads(cli(home, "estimate", "--json")[1])["correction"] == "off"
    assert not (home / "memory.db").exists()


def test_estimate_json_kinds_with_a_broken_config_say_on(home: Path) -> None:
    home.mkdir()
    (home / "config.toml").write_text("[estimates]\ncorrect = false\nbroken\n", encoding="utf-8")
    assert json.loads(cli(home, "estimate", "--json")[1])["correction"] == "on"


def test_estimate_json_kinds_off_on_a_pc_whose_memory_is_on_a_server(home: Path) -> None:
    home.mkdir()
    (home / "config.toml").write_text(
        '[server]\nhost = "pi"\n[estimates]\ncorrect = false\n', encoding="utf-8"
    )
    code, out, _ = cli(home, "estimate", "--json")
    assert code == 0
    assert json.loads(out) == {"kinds": list(TASK_KINDS), "correction": "off"}
