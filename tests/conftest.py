"""Shared fixtures.

`conn`: a migrated database at `tmp_path / "memory.db"` (wave 2, 0.8: it was copied into most
test files; a file that needs another setup defines its own).

`example_user`: a migrated tmp database seeded with the fictional example user
(`tests/fixtures/example_user.json`) through raw INSERTs, so search tests don't depend on the
write path's rules. `refs` maps each fixture `ref` to its `(kind, id)`.

Git is kept to the temp folder first (`git_safety.py`): a git hook runs the checks with
`GIT_DIR` and `GIT_WORK_TREE` set, and the tests' git then changed the real repository
(2026-12-17, twice: its config, a branch, two tags and a worktree's HEAD).

The user's real data folders are out of reach for the whole process (`home_safety.py`).
"""

import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from git_safety import contain_git
from home_safety import keep_out
from memjoin.core import backup_status
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations

contain_git(os.environ)  # before anything runs git (git_safety.py)
keep_out(os.environ)  # before a test can change where the user's home is (home_safety.py)

FIXTURE = Path(__file__).parent / "fixtures" / "example_user.json"
AT = "2026-11-02T12:00:00Z"


def _insert(conn: sqlite3.Connection, table: str, values: dict[str, Any]) -> int:
    values = {"uuid": new_uuid(), **values}
    cols = ", ".join(values)
    cur = conn.execute(
        f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def seed(conn: sqlite3.Connection) -> Refs:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    refs: dict[str, tuple[str, int]] = {}
    for e in data["episodes"]:
        values = {k: v for k, v in e.items() if k not in ("ref", "parent")}
        if "parent" in e:
            values["parent_id"] = refs[e["parent"]][1]
        refs[e["ref"]] = ("episode", _insert(conn, "episodes", {**values, "recorded_at": AT}))
    for f in data["facts"]:
        values = {k: v for k, v in f.items() if k not in ("ref", "episode")}
        if "episode" in f:
            values["episode_id"] = refs[f["episode"]][1]
        values.setdefault("confidence", 0.9)
        refs[f["ref"]] = ("fact", _insert(conn, "facts", {**values, "recorded_at": AT}))
    for p in data["people"]:
        values = {"name": p["name"], "role": p["role"], "episode_id": refs[p["episode"]][1]}
        refs[p["ref"]] = ("person", _insert(conn, "people", {**values, "recorded_at": AT}))
    for s in data["sessions"]:
        values = {
            "ext_id": new_uuid(),
            "client": "claude-code",
            "cwd": s["cwd"],
            "started_at": AT,
            "summary": s["summary"],
        }
        refs[s["ref"]] = ("session", _insert(conn, "sessions", values))
    return refs


Refs = dict[str, tuple[str, int]]


@pytest.fixture(autouse=True)
def _own_memory_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every test gets its own empty data dir in `MEMORY_HOME`, so code that falls back to
    `os.environ` never reaches the real `~/.personal-memory` (error review 8.5). A separate
    dir, not `tmp_path`, so it can't collide with a test's own files. Tests of the default
    path `delenv` it themselves."""
    monkeypatch.setenv("MEMORY_HOME", str(tmp_path_factory.mktemp("memory-home")))
    # sysbackup's folder too (phase 6): it holds the restic password. memjoin's own default
    # for it is swapped as well, since many tests hand the hook an env without the variable.
    sysbackup_home = tmp_path_factory.mktemp("sysbackup-home")
    monkeypatch.setenv("SYSBACKUP_HOME", str(sysbackup_home))
    monkeypatch.setattr(backup_status, "default_dir", lambda: sysbackup_home)


@pytest.fixture
def example_user(tmp_path: Path) -> tuple[sqlite3.Connection, Refs]:
    conn = connect(tmp_path / "example.db")
    clock = FixedClock(datetime(2026, 11, 2, 12, tzinfo=UTC))
    migrate(conn, packaged_migrations(), backup_dir=None, clock=clock)
    return conn, seed(conn)


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    """No backup is made (`backup_dir=None`), so the migration clock changes nothing."""
    c = connect(tmp_path / "memory.db")
    migrate(
        c,
        packaged_migrations(),
        backup_dir=None,
        clock=FixedClock(datetime(2026, 11, 2, 12, tzinfo=UTC)),
    )
    return c
