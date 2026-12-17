"""`sysbackup run` (phase 6 slice 3), with a scripted restic."""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sysbackup_fakes import FakeRunner

from sysbackup.config import DEFAULT_KEEP, BackupSet, Config
from sysbackup.lock import Busy, run_lock
from sysbackup.paths import Home
from sysbackup.restic import Done, Restic
from sysbackup.run import RunReport, SetOutcome, run_sets
from sysbackup.stage import SQLITE_HEADER
from sysbackup.status import read_status, write_status

NOW = datetime(2026, 11, 28, 4, 30, tzinfo=UTC)  # ISO week 48
STAMP = "2026-11-28T04:30:00Z"
KEEP = "--keep-daily 7 --keep-weekly 4 --keep-monthly 6"


def backup(name: str) -> str:
    return f"backup {name} --tag {name} --host sysbackup --retry-lock 2m --json --quiet"


def forget(name: str) -> str:
    return f"forget --tag {name} --host sysbackup --group-by host,tags {KEEP} --retry-lock 2m"


PRUNE = "prune --retry-lock 30m"


def check(n: int) -> str:
    return f"check --read-data-subset {n}/12 --retry-lock 30m"


@pytest.fixture
def fake() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / "sb")


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, Path]:
    found = {}
    for name in ("a", "b"):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        (folder / "f.txt").write_bytes(name.encode())
        found[name] = folder
    return found


def config_for(folders: Mapping[str, Path]) -> Config:
    return Config("repo", DEFAULT_KEEP, tuple(BackupSet(n, p, ()) for n, p in folders.items()))


def go(
    fake: FakeRunner,
    home: Home,
    folders: Mapping[str, Path],
    *,
    now: datetime = NOW,
    only: Sequence[str] = (),
    restic: bool = True,
) -> RunReport:
    tool = Restic("restic", "repo", home.password, runner=fake, env={}) if restic else None
    return run_sets(config_for(folders), home, tool, now=lambda: now, only=only)


def status(home: Home) -> dict[str, Any]:
    return read_status(home.status)


def entry(home: Home, name: str) -> dict[str, Any]:
    result: dict[str, Any] = status(home)["sets"][name]
    return result


# --- the sets ---


def test_two_sets_back_up_then_keep_then_maintain(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    seen: list[bool] = []
    real = fake.__call__

    def watching(argv: Sequence[str], env: Mapping[str, str], cwd: Path | None, t: float) -> Done:
        if argv[1] == "backup":
            assert cwd == home.staging
            seen.append((home.staging / argv[2] / "f.txt").is_file())
        return real(argv, env, cwd, t)

    report = run_sets(
        config_for(folders),
        home,
        Restic("restic", "repo", home.password, runner=watching, env={}),
        now=lambda: NOW,
    )
    assert fake.commands() == [backup("a"), forget("a"), backup("b"), forget("b"), PRUNE, check(1)]
    assert seen == [True, True]
    assert report == RunReport((SetOutcome("a", "ok"), SetOutcome("b", "ok")), "ok")
    assert report.ok()
    for name in ("a", "b"):
        assert entry(home, name) == {
            "configured": True,
            "last_run": STAMP,
            "result": "ok",
            "last_backup": STAMP,
            "last_success": STAMP,
        }
    assert status(home)["maintenance"] == {
        "last_run": STAMP,
        "result": "ok",
        "last_success": STAMP,
        "subset": 1,
    }
    assert status(home)["written"] == STAMP
    assert not (home.staging / "a").exists()  # the copy goes once restic has it
    assert not (home.staging / "b").exists()


def test_a_missing_folder_is_missing_and_never_run(
    fake: FakeRunner, home: Home, folders: dict[str, Path], tmp_path: Path
) -> None:
    folders["b"] = tmp_path / "nowhere"
    report = go(fake, home, folders)
    assert backup("b") not in fake.commands()
    assert report.sets[1] == SetOutcome("b", "missing")
    assert report.ok()
    assert entry(home, "b") == {
        "configured": True,
        "last_run": STAMP,
        "result": "missing",
        "last_backup": None,
        "last_success": None,
    }


def test_a_stage_failure_costs_only_its_set(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    (folders["a"] / "broken.db").write_bytes(SQLITE_HEADER + b"x" * 200)
    report = go(fake, home, folders)
    assert report.sets == (SetOutcome("a", "database-broken"), SetOutcome("b", "ok"))
    assert not report.ok()
    assert fake.commands()[:2] == [backup("b"), forget("b")]
    assert entry(home, "a")["last_success"] is None


def test_a_failed_backup_skips_the_keep_rule_and_keeps_the_last_success(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    earlier = "2026-11-20T04:30:00Z"
    seeded = {"configured": True, "last_run": earlier, "result": "ok"}
    write_status(
        home.status,
        {
            "schema": 1,
            "written": earlier,
            "sets": {"a": {**seeded, "last_backup": earlier, "last_success": earlier}},
            "maintenance": None,
        },
    )
    fake.reply("backup", Done(3, "", "error: secret-name.txt unreadable"))
    report = go(fake, home, folders)
    assert report.sets[0] == SetOutcome("a", "restic-partial")
    assert forget("a") not in fake.commands()
    assert entry(home, "a") == {
        "configured": True,
        "last_run": STAMP,
        "result": "restic-partial",
        "last_backup": earlier,
        "last_success": earlier,
    }


def test_a_failed_keep_rule_still_counts_the_backup(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    fake.reply("forget", Done(11, "", ""))
    report = go(fake, home, folders)
    assert report.sets[0] == SetOutcome("a", "repository-locked")
    assert entry(home, "a")["last_backup"] == STAMP
    assert entry(home, "a")["last_success"] is None
    assert not report.ok()


def test_only_runs_the_named_sets_without_maintenance(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    report = go(fake, home, folders, only=("b",))
    assert fake.commands() == [backup("b"), forget("b")]
    assert report == RunReport((SetOutcome("b", "ok"),), None)
    assert entry(home, "a") == {
        "configured": True,
        "last_run": None,
        "result": None,
        "last_backup": None,
        "last_success": None,
    }


def test_an_unknown_name_is_refused_before_any_work(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    with pytest.raises(ValueError, match="nope"):
        go(fake, home, folders, only=("b", "nope"))
    assert fake.calls == []
    assert not home.status.exists()


def test_without_restic_every_set_says_so(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    report = go(fake, home, folders, restic=False)
    assert report == RunReport(
        (SetOutcome("a", "restic-missing"), SetOutcome("b", "restic-missing")), None
    )
    assert not home.staging.exists() or list(home.staging.iterdir()) == []
    assert entry(home, "a")["result"] == "restic-missing"


# --- maintenance ---


def seed_maintenance(home: Home, last_success: datetime) -> None:
    stamp = last_success.strftime("%Y-%m-%dT%H:%M:%SZ")
    write_status(
        home.status,
        {
            "schema": 1,
            "written": stamp,
            "sets": {},
            "maintenance": {"last_run": stamp, "result": "ok", "last_success": stamp},
        },
    )


@pytest.mark.parametrize(
    ("ago", "due"),
    [
        (timedelta(days=6), True),
        (timedelta(days=5, hours=23, minutes=59), False),
        (timedelta(days=30), True),
    ],
)
def test_maintenance_is_weekly(
    ago: timedelta, due: bool, fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    seed_maintenance(home, NOW - ago)
    report = go(fake, home, folders)
    assert (PRUNE in fake.commands()) is due
    assert report.maintenance == ("ok" if due else None)


def test_the_checked_twelfth_turns_with_the_week(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    go(fake, home, folders, now=NOW)
    go(fake, home, folders, now=NOW + timedelta(days=7))  # week 49
    checks = [c for c in fake.commands() if c.startswith("check")]
    assert checks == [check(1), check(2)]


def test_a_failed_check_makes_the_run_not_ok(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    seed_maintenance(home, NOW - timedelta(days=8))
    fake.reply("check", Done(1, "", ""))
    report = go(fake, home, folders)
    assert report.maintenance == "restic-fatal"
    assert not report.ok()
    assert status(home)["maintenance"]["last_success"] == "2026-11-20T04:30:00Z"


def test_maintenance_runs_after_a_failed_set(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    fake.reply("backup", Done(1, "", ""))
    report = go(fake, home, folders)
    assert PRUNE in fake.commands()
    assert report.maintenance == "ok"


def test_a_failed_prune_skips_the_check(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    fake.reply("prune", Done(11, "", ""))
    report = go(fake, home, folders)
    assert report.maintenance == "repository-locked"
    assert not any(c.startswith("check") for c in fake.commands())


# --- the status file and logs ---


def test_a_set_no_longer_listed_is_kept_as_not_configured(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    old = {
        "configured": True,
        "last_run": "x",
        "result": "ok",
        "last_backup": "x",
        "last_success": "x",
    }
    write_status(
        home.status, {"schema": 1, "written": "x", "sets": {"gone": old}, "maintenance": None}
    )
    go(fake, home, folders)
    assert entry(home, "gone") == {**old, "configured": False}


def test_a_set_listed_again_is_configured_again(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    old = {
        "configured": False,
        "last_run": "x",
        "result": "ok",
        "last_backup": "x",
        "last_success": "x",
    }
    write_status(
        home.status, {"schema": 1, "written": "x", "sets": {"a": old}, "maintenance": None}
    )
    go(fake, home, folders, only=("b",))
    assert entry(home, "a")["configured"] is True


def test_an_unreadable_status_is_replaced(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    home.root.mkdir(parents=True)
    home.status.write_bytes(b"{not json")
    assert go(fake, home, folders).ok()
    assert entry(home, "a")["result"] == "ok"
    log = (home.logs / "sysbackup.log").read_text(encoding="utf-8")
    assert f"{STAMP} - status-unreadable -" in log


def test_the_log_has_one_line_per_set_and_no_names(
    fake: FakeRunner, home: Home, folders: dict[str, Path], tmp_path: Path
) -> None:
    folders["b"] = tmp_path / "nowhere"
    fake.reply("backup", Done(3, "secret-name.txt", "secret-name.txt can't be read"))
    go(fake, home, folders)
    lines = (home.logs / "sysbackup.log").read_text(encoding="utf-8").splitlines()
    assert lines == [
        f"{STAMP} a restic-partial 3",
        f"{STAMP} b missing -",
        f"{STAMP} maintenance ok 0",
    ]
    assert "secret-name" not in home.status.read_text(encoding="utf-8")


def test_the_status_is_written_after_each_set(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    written: list[dict[str, Any]] = []
    real = fake.__call__

    def watching(argv: Sequence[str], env: Mapping[str, str], cwd: Path | None, t: float) -> Done:
        if argv[1] == "backup" and argv[2] == "b":
            written.append(json.loads(home.status.read_text(encoding="utf-8")))
        return real(argv, env, cwd, t)

    run_sets(
        config_for(folders),
        home,
        Restic("restic", "repo", home.password, runner=watching, env={}),
        now=lambda: NOW,
    )
    [before_b] = written
    assert before_b["sets"]["a"]["result"] == "ok"


def test_a_status_file_held_open_elsewhere_doesnt_stop_the_run(
    fake: FakeRunner, home: Home, folders: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to replace a file a reader has open (memjoin's card reads it)."""

    def refuse(self: Path, target: Path) -> Path:
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "replace", refuse)
    monkeypatch.setattr("sysbackup.status.REPLACE_WAIT", 0.0)
    report = go(fake, home, folders)
    assert report.ok()
    assert fake.commands()[:4] == [backup("a"), forget("a"), backup("b"), forget("b")]
    log = (home.logs / "sysbackup.log").read_text(encoding="utf-8")
    assert f"{STAMP} - status-unwritable -" in log


def test_a_run_while_another_holds_the_lock_is_busy(
    fake: FakeRunner, home: Home, folders: dict[str, Path]
) -> None:
    home.root.mkdir(parents=True)
    with run_lock(home.root / "run.lock"), pytest.raises(Busy):
        go(fake, home, folders)
    assert fake.calls == []
    assert not home.status.exists()
