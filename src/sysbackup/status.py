"""`status.json`: the last run per set, a documented contract.

memjoin's card reads this file (plan slice 6) without importing sysbackup, so its shape only
grows (new keys), and `schema` changes if a key ever changes meaning:

```json
{"schema": 1,
 "written": "2026-11-28T04:30:00Z",
 "sets": {"memjoin": {"configured": true,
                       "last_run": "2026-11-28T04:30:00Z",
                       "result": "ok",
                       "last_backup": "2026-11-28T04:30:00Z",
                       "last_success": "2026-11-28T04:30:00Z"}},
 "maintenance": {"last_run": "...", "result": "ok", "last_success": "...", "subset": 1}}
```

Instants are UTC, to the second, with `Z`; any of them may be null (a set that never ran).
`result` is `ok`, `missing` (the folder isn't there: not a failure) or a fixed error word,
never a file name. `last_backup` is the last snapshot made (stamped with the start of that
set's run); `last_success` the last run where
the snapshot and the keep rule both worked. `configured` is false for a set no longer in
`config.toml` (kept for its history). A set is *present* when it is configured and its last
result isn't `missing`; one is *stale* when present and its `last_backup` is null or more than
`STALE_DAYS` days old.
"""

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sysbackup.config import Config

SCHEMA = 1
STALE_DAYS = 3


class StatusError(Exception):
    pass


def iso(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("an aware datetime is required")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class SetState:
    name: str
    present: bool
    last_backup: datetime | None
    result: str | None
    stale: bool


def states(config: Config, status: dict[str, Any], now: datetime) -> list[SetState]:
    """Each listed set, in list order, judged from the status alone (no folder is looked
    at, as on memjoin's card): present unless its last run found the folder missing; stale
    when present and its last snapshot is missing or over `STALE_DAYS` days old."""
    found = []
    limit = timedelta(days=STALE_DAYS)
    for backup_set in config.sets:
        entry = status["sets"].get(backup_set.name) or {}
        result = entry.get("result")
        last_backup = parse_instant(entry.get("last_backup"))
        present = result != "missing"
        stale = present and (last_backup is None or now - last_backup > limit)
        found.append(SetState(backup_set.name, present, last_backup, result, stale))
    return found


def parse_instant(value: object) -> datetime | None:
    """An instant as `iso` writes it; None for null or anything else."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except ValueError:
        return None


def empty() -> dict[str, Any]:
    return {"schema": SCHEMA, "written": None, "sets": {}, "maintenance": None}


def read_status(path: Path) -> dict[str, Any]:
    """The status; an empty one when the file doesn't exist."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return empty()
    except OSError as exc:
        raise StatusError(f"can't be read ({type(exc).__name__})") from None
    try:
        data = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError, json.JSONDecodeError:
        raise StatusError("not valid JSON") from None
    if (
        not isinstance(data, dict)
        or data.get("schema") != SCHEMA
        or not isinstance(data.get("sets"), dict)
        or not all(isinstance(entry, dict) for entry in data["sets"].values())
        or not isinstance(data.get("maintenance"), dict | None)
    ):
        raise StatusError(f"not a schema {SCHEMA} status")
    return {**empty(), **data}


REPLACE_TRIES = 5
REPLACE_WAIT = 0.2  # seconds between tries


def write_status(path: Path, data: dict[str, Any]) -> None:
    """Atomic: a reader sees the old file or the new one, never half. Windows refuses to
    replace a file another process has open (memjoin's card reads it), so a refusal is tried
    again a few times before it is raised."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    for attempt in range(REPLACE_TRIES):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(REPLACE_WAIT)
