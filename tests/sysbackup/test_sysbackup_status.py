"""`status.json`: the last run per set (phase 6 slice 3; a contract memjoin reads)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sysbackup.config import DEFAULT_KEEP, BackupSet, Config
from sysbackup.status import (
    SCHEMA,
    STALE_DAYS,
    SetState,
    StatusError,
    iso,
    read_status,
    states,
    write_status,
)


def test_a_missing_file_is_an_empty_status(tmp_path: Path) -> None:
    assert read_status(tmp_path / "status.json") == {
        "schema": SCHEMA,
        "written": None,
        "sets": {},
        "maintenance": None,
    }
    assert (SCHEMA, STALE_DAYS) == (1, 3)


def test_write_then_read(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    data = {"schema": 1, "written": "2026-11-28T04:30:00Z", "sets": {"a": {}}, "maintenance": None}
    write_status(path, data)
    assert read_status(path) == data
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]  # no .tmp left


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[1, 2]",
        b'{"schema": 2, "sets": {}}',
        b'{"schema": 1, "sets": []}',
        b"\xff",
        b'{"schema": 1, "sets": {"a": 3}}',
        b'{"schema": 1, "sets": {}, "maintenance": "ok"}',
    ],
)
def test_an_unusable_file_is_a_status_error(content: bytes, tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    path.write_bytes(content)
    with pytest.raises(StatusError):
        read_status(path)


def test_iso_is_utc_seconds_with_z() -> None:
    local = datetime(2026, 11, 28, 5, 30, 12, 999_000).astimezone()
    assert iso(datetime(2026, 11, 28, 4, 30, 12, 500_000, tzinfo=UTC)) == "2026-11-28T04:30:12Z"
    assert iso(local).endswith("Z")
    with pytest.raises(ValueError, match="aware"):
        iso(datetime(2026, 11, 28))


def test_the_file_is_json_with_sorted_keys(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    write_status(
        path, {"schema": 1, "written": None, "sets": {"b": {}, "a": {}}, "maintenance": None}
    )
    text = path.read_text(encoding="utf-8")
    assert json.loads(text)["sets"] == {"a": {}, "b": {}}
    assert text.index('"a"') < text.index('"b"')


# --- states: present and stale (slice 4; the rule memjoin's card follows too) ---

NOW = datetime(2026, 11, 28, 4, 30, tzinfo=UTC)


def config(*names: str) -> Config:
    return Config("r", DEFAULT_KEEP, tuple(BackupSet(n, Path(f"/x/{n}"), ()) for n in names))


def entry(result: str | None, last_backup: datetime | None) -> dict[str, object]:
    stamp = iso(last_backup) if last_backup else None
    return {
        "configured": True,
        "last_run": stamp,
        "result": result,
        "last_backup": stamp,
        "last_success": None,
    }


def with_sets(**entries: dict[str, object]) -> dict[str, object]:
    return {"schema": 1, "written": None, "sets": entries, "maintenance": None}


@pytest.mark.parametrize(
    ("ago", "stale"),
    [
        (timedelta(days=STALE_DAYS), False),
        (timedelta(days=STALE_DAYS, seconds=1), True),
        (timedelta(hours=1), False),
    ],
)
def test_stale_is_past_the_limit(ago: timedelta, stale: bool) -> None:
    [state] = states(config("a"), with_sets(a=entry("ok", NOW - ago)), NOW)
    assert state == SetState("a", present=True, last_backup=NOW - ago, result="ok", stale=stale)


def test_a_set_with_no_entry_is_present_and_stale() -> None:
    [state] = states(config("new"), with_sets(), NOW)
    assert state == SetState("new", present=True, last_backup=None, result=None, stale=True)


def test_a_missing_set_is_not_present_and_not_stale() -> None:
    [state] = states(config("c"), with_sets(c=entry("missing", None)), NOW)
    assert (state.present, state.stale) == (False, False)


def test_a_failed_last_run_with_a_recent_backup_is_not_stale() -> None:
    """Only the keep rule failed: the data is safe (the card counts `last_backup`)."""
    [state] = states(config("a"), with_sets(a=entry("repository-locked", NOW)), NOW)
    assert (state.stale, state.result) == (False, "repository-locked")


def test_only_listed_sets_in_list_order() -> None:
    gone = {**entry("ok", NOW), "configured": False}
    found = states(config("b", "a"), with_sets(a=entry("ok", NOW), gone=gone), NOW)
    assert [s.name for s in found] == ["b", "a"]


def test_states_dont_look_at_the_folders() -> None:
    """A folder deleted after a good run stays present (its backup is getting old): status
    reads only the file, as memjoin's card does; `run` is what notices `missing`."""
    [state] = states(config("a"), with_sets(a=entry("ok", NOW - timedelta(days=4))), NOW)
    assert (state.present, state.stale) == (True, True)
