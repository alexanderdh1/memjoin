"""The card's view of sysbackup's `status.json` (phase 6 slice 6, owner Q1 and Q2).

memjoin reads the documented file and never imports sysbackup. The fixture
`tests/fixtures/sysbackup_status.json` is the contract, checked from sysbackup's side too
(`tests/sysbackup/test_sysbackup_contract.py`).
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core import backup_status
from memjoin.core.backup_status import (
    BackupStatusUnreadable,
    backup_notice,
    forget_hint,
    sysbackup_dir,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sysbackup_status.json"
NOW = datetime(2026, 11, 28, 4, 30, tzinfo=UTC)
TAIL = " (the user runs sysbackup status)"


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def entry(result: str | None = "ok", ago: timedelta | None = timedelta(days=1)) -> dict[str, Any]:
    when = stamp(NOW - ago) if ago is not None else None
    return {
        "configured": True,
        "last_run": stamp(NOW),
        "result": result,
        "last_backup": when,
        "last_success": when,
    }


def folder_with(tmp_path: Path, sets: dict[str, Any], **top: Any) -> Path:
    data = {"schema": 1, "written": stamp(NOW), "sets": sets, "maintenance": None, **top}
    (tmp_path / "status.json").write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


def test_no_status_file_no_line(tmp_path: Path) -> None:
    assert backup_notice(tmp_path, NOW) is None
    assert backup_notice(tmp_path / "nowhere", NOW) is None


@pytest.mark.parametrize("ago", [timedelta(days=1), timedelta(days=3), timedelta(days=-1)])
def test_fresh_sets_no_line(tmp_path: Path, ago: timedelta) -> None:
    """Exactly 3 days is still fresh; a backup from the future (clock skew) isn't stale."""
    folder = folder_with(tmp_path, {"a": entry(ago=ago), "b": entry()})
    assert backup_notice(folder, NOW) is None


def test_no_sets_no_line(tmp_path: Path) -> None:
    assert backup_notice(folder_with(tmp_path, {}), NOW) is None


def test_a_stale_set(tmp_path: Path) -> None:
    folder = folder_with(tmp_path, {"a": entry(ago=timedelta(days=3, seconds=1)), "b": entry()})
    assert backup_notice(folder, NOW) == "backup: over 3 days old, last snapshot 2026-11-25" + TAIL


def test_the_oldest_stale_set_wins(tmp_path: Path) -> None:
    folder = folder_with(
        tmp_path, {"a": entry(ago=timedelta(days=5)), "b": entry(ago=timedelta(days=8))}
    )
    assert backup_notice(folder, NOW) == "backup: over 3 days old, last snapshot 2026-11-20" + TAIL


def test_a_set_that_never_backed_up(tmp_path: Path) -> None:
    folder = folder_with(
        tmp_path, {"a": entry(ago=timedelta(days=9)), "new": entry(result=None, ago=None)}
    )
    assert backup_notice(folder, NOW) == "backup: never ran" + TAIL


def test_only_present_listed_sets_count(tmp_path: Path) -> None:
    gone = {**entry(ago=timedelta(days=40)), "configured": False}
    missing = entry(result="missing", ago=None)
    folder = folder_with(tmp_path, {"gone": gone, "missing": missing})
    assert backup_notice(folder, NOW) is None


def test_an_entry_without_configured_or_result_counts(tmp_path: Path) -> None:
    """The contract only grows: a missing key takes its plain meaning."""
    bare = {"last_backup": stamp(NOW - timedelta(days=4))}
    assert backup_notice(folder_with(tmp_path, {"a": bare}), NOW) is not None


def test_a_failed_keep_rule_with_a_recent_snapshot_no_line(tmp_path: Path) -> None:
    folder = folder_with(tmp_path, {"a": entry(result="repository-locked")})
    assert backup_notice(folder, NOW) is None


def test_the_shared_fixture_as_status_json(tmp_path: Path) -> None:
    """tasks: last snapshot 2026-11-23, 5 days before NOW (its last run failed); memjoin
    fresh; assistant missing; old taken out of the list."""
    (tmp_path / "status.json").write_bytes(FIXTURE.read_bytes())
    assert backup_notice(tmp_path, NOW) == (
        "backup: over 3 days old, last snapshot 2026-11-23" + TAIL
    )


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[1]",
        b"\xff",
        b'{"schema": 2, "sets": {}}',
        b'{"schema": true, "sets": {}}',
        b'{"schema": 1, "sets": []}',
        b'{"schema": 1, "sets": {"a": 3}}',
        b'{"schema": 1, "sets": {"a": {"configured": "no"}}}',
        b'{"schema": 1, "sets": {"a": {"configured": null}}}',
        b'{"schema": 1, "sets": {"a": {"last_backup": 5}}}',
        b'{"schema": 1, "sets": {"a": {"last_backup": "2026-11-20T04:30:00"}}}',
        b'{"schema": 1, "sets": {"a": {"last_backup": "2026-11-20T04:30:00z"}}}',
        b'{"schema": 1, "sets": {"a": {"last_backup": "2026-11-20T04:30:00+00:00"}}}',
        b'{"schema": 1, "sets": {"a": {"result": 3}}}',
        b"[" * 100_000 + b"]" * 100_000,
    ],
)
def test_an_unusable_file_is_unreadable(tmp_path: Path, content: bytes) -> None:
    """Stricter than sysbackup's own reader on purpose: a card line must never rest on a
    guess, so anything off the documented shape is logged instead."""
    (tmp_path / "status.json").write_bytes(content)
    with pytest.raises(BackupStatusUnreadable):
        backup_notice(tmp_path, NOW)


def test_a_huge_file_is_unreadable(tmp_path: Path) -> None:
    (tmp_path / "status.json").write_bytes(b" " * 2_000_000)
    with pytest.raises(BackupStatusUnreadable):
        backup_notice(tmp_path, NOW)


def test_a_folder_named_status_json_is_unreadable(tmp_path: Path) -> None:
    (tmp_path / "status.json").mkdir()
    with pytest.raises(BackupStatusUnreadable):
        backup_notice(tmp_path, NOW)


# --- where sysbackup's folder is ---


def test_sysbackup_dir_follows_the_variable(tmp_path: Path) -> None:
    assert sysbackup_dir({"SYSBACKUP_HOME": str(tmp_path)}) == tmp_path


def test_sysbackup_dir_defaults_to_the_home_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(backup_status, "default_dir", backup_status.home_default)  # undo conftest
    assert sysbackup_dir({}) == tmp_path / ".sysbackup"
    assert sysbackup_dir({"SYSBACKUP_HOME": ""}) == tmp_path / ".sysbackup"
    assert sysbackup_dir({"SYSBACKUP_HOME": "~/sb"}) == tmp_path / "sb"


def test_no_home_folder_means_no_sysbackup_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plugin's hooks may run with a bare environment."""

    def no_home() -> Path:
        raise RuntimeError("Could not determine home directory")

    monkeypatch.setattr(Path, "home", no_home)
    assert backup_status.home_default() is None


def test_a_relative_sysbackup_dir_is_none() -> None:
    """sysbackup refuses a relative SYSBACKUP_HOME, so there is no file to read."""
    assert sysbackup_dir({"SYSBACKUP_HOME": "relative/sb"}) is None


# --- the forget hint (Q2: printed, never run) ---


def test_the_forget_hint_when_sysbackup_is_set_up(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text('repository = "r"\n', encoding="utf-8")
    assert forget_hint(tmp_path) == "off-machine backup: run sysbackup forget-history memjoin"


def test_no_forget_hint_otherwise(tmp_path: Path) -> None:
    assert forget_hint(tmp_path) is None
    (tmp_path / "config.toml").mkdir()
    assert forget_hint(tmp_path) is None
    assert forget_hint(None) is None
