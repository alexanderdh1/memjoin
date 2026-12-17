"""The off-machine backup as the card sees it (phase 6, owner Q1 and Q2).

sysbackup (`src/sysbackup/`, its own package) backs up every data folder and writes
`status.json` in its folder (`SYSBACKUP_HOME`, else `~/.sysbackup`), a documented contract:
the shape is in `sysbackup/status.py`, and `tests/fixtures/sysbackup_status.json` is checked
from both sides. memjoin reads that file and never imports sysbackup; the constants below are
its own copies (a contract test keeps them equal).

- **Q1:** the card gets one line when a present set's last snapshot is over `STALE_DAYS` days
  old or it never had one. Present: listed (`configured` not false) and its last run didn't
  find the folder missing. No file means sysbackup isn't set up: no line.
- **Q2:** `memjoin forget` ends by printing the command that removes the off-machine history,
  when sysbackup is set up. It never runs it.

The reader is stricter than sysbackup's own: anything off the documented shape (a type, an
instant not written as `YYYY-MM-DDTHH:MM:SSZ`, a newer schema) is `BackupStatusUnreadable`, which
the hook logs instead of guessing a line. The hook sees Claude Code's environment, so a
`SYSBACKUP_HOME` set only for sysbackup's timer isn't seen here.
"""

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

STATUS_NAME = "status.json"
SCHEMA = 1
STALE_DAYS = 3
_MAX_BYTES = 1_000_000
_INSTANT = "%Y-%m-%dT%H:%M:%SZ"
_TAIL = " (the user runs sysbackup status)"


class BackupStatusUnreadable(Exception):
    pass


def home_default() -> Path | None:
    """`~/.sysbackup`; None when the environment names no home folder (no folder, no file)."""
    try:
        return Path.home() / ".sysbackup"
    except RuntimeError:
        return None


default_dir = home_default  # the tests' autouse fixture swaps this for a tmp folder


def sysbackup_dir(env: Mapping[str, str]) -> Path | None:
    """`SYSBACKUP_HOME` (a leading `~` expanded), else `~/.sysbackup`; None for a relative
    value, which sysbackup itself refuses, so no file can be there."""
    value = env.get("SYSBACKUP_HOME")
    if not value:
        return default_dir()
    path = Path(value).expanduser()
    return path if path.is_absolute() else None


def backup_notice(folder: Path | None, now: datetime) -> str | None:
    """The card's line, or None (no file, or nothing stale)."""
    if folder is None:
        return None
    data = _read(folder / STATUS_NAME)
    if data is None:
        return None
    limit = timedelta(days=STALE_DAYS)
    never = False
    oldest: datetime | None = None
    for entry in data["sets"].values():
        if entry.get("configured", True) is False or entry.get("result") == "missing":
            continue
        last = _instant(entry.get("last_backup"))
        if last is None:
            never = True
        elif now - last > limit and (oldest is None or last < oldest):
            oldest = last
    if never:
        return "backup: never ran" + _TAIL
    if oldest is not None:
        day = oldest.date().isoformat()  # a UTC day, as sysbackup keeps it
        return f"backup: over {STALE_DAYS} days old, last snapshot {day}" + _TAIL
    return None


def forget_hint(folder: Path | None) -> str | None:
    """The report line after a forget, when sysbackup is set up. The set's name is the
    default list's (`sysbackup init` writes `memjoin`)."""
    if folder is None or not (folder / "config.toml").is_file():
        return None
    return "off-machine backup: run sysbackup forget-history memjoin"


def _read(path: Path) -> dict[str, dict[str, dict[str, object]]] | None:
    try:
        with path.open("rb") as file:
            raw = file.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise BackupStatusUnreadable(type(exc).__name__) from None
    if len(raw) > _MAX_BYTES:
        raise BackupStatusUnreadable("too large")
    try:
        data = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError, ValueError, RecursionError:
        raise BackupStatusUnreadable("not JSON") from None
    if not isinstance(data, dict) or type(data.get("schema")) is not int:
        raise BackupStatusUnreadable("no schema")
    if data["schema"] != SCHEMA:
        raise BackupStatusUnreadable(f"schema {data['schema']}")
    sets = data.get("sets")
    if not isinstance(sets, dict):
        raise BackupStatusUnreadable("no sets")
    for entry in sets.values():
        _check(entry)
    return {"sets": sets}


def _check(entry: object) -> None:
    if not isinstance(entry, dict):
        raise BackupStatusUnreadable("a set entry isn't an object")
    if "configured" in entry and type(entry["configured"]) is not bool:
        raise BackupStatusUnreadable("configured isn't true or false")
    if "result" in entry and not isinstance(entry["result"], str | None):
        raise BackupStatusUnreadable("result isn't text")
    for key in ("last_run", "last_backup", "last_success"):
        if key in entry and entry[key] is not None:
            _instant(entry[key])


def _instant(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise BackupStatusUnreadable("an instant isn't text")
    # strptime matches a literal Z in any case and takes short fields: pin the exact form.
    if len(value) != len("2026-11-28T04:30:00Z") or not value.endswith("Z"):
        raise BackupStatusUnreadable("an instant isn't YYYY-MM-DDTHH:MM:SSZ")
    try:
        return datetime.strptime(value, _INSTANT).replace(tzinfo=UTC)
    except ValueError:
        raise BackupStatusUnreadable("an instant isn't YYYY-MM-DDTHH:MM:SSZ") from None
