"""The card's backup line at SessionStart, in `memjoin profile`, and not in the export
(phase 6 slice 6, owner Q1)."""

import io
import json
import os
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli.hook import main
from memjoin.adapters.cli.main import main as cli_main
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.migrate import load_migrations, migrate

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
LINE = "backup: over 3 days old, last snapshot 2026-10-20 (the user runs sysbackup status)"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    h.mkdir()
    conn = connect(h / "memory.db")
    migrate(
        conn,
        load_migrations(files("memjoin.core.migrations")),
        backup_dir=None,
        clock=FixedClock(NOW),
    )
    conn.close()
    return h


def sysbackup_folder() -> Path:
    """The test's own, from the autouse fixture; the hook finds it as its default."""
    return Path(os.environ["SYSBACKUP_HOME"])


def write_status(sets: dict[str, Any]) -> None:
    data = {"schema": 1, "written": "2026-10-20T04:30:00Z", "sets": sets, "maintenance": None}
    (sysbackup_folder() / "status.json").write_text(json.dumps(data), encoding="utf-8")


def stale() -> None:
    write_status(
        {
            "memjoin": {
                "configured": True,
                "last_run": "2026-10-20T04:30:00Z",
                "result": "ok",
                "last_backup": "2026-10-20T04:30:00Z",
                "last_success": "2026-10-20T04:30:00Z",
            }
        }
    )


def card(home: Path) -> str:
    out = io.StringIO()
    body = {"session_id": "s1", "cwd": "/home/example/app", "hook_event_name": "SessionStart"}
    code = main(
        ["SessionStart"],
        stdin=json.dumps({**body, "source": "startup"}).encode(),
        stdout=out,
        env={"MEMORY_HOME": str(home)},  # no SYSBACKUP_HOME: the default folder is used
        now=NOW,
        spawn=lambda job: None,
    )
    assert code == 0
    text: str = json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"]
    return text


def errors(home: Path) -> list[str]:
    path = home / "logs" / "hook-errors.log"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def test_a_stale_backup_shows_on_the_card(home: Path) -> None:
    stale()
    lines = card(home).splitlines()
    assert LINE in lines
    assert lines[-1] == LINE  # with the other notices, at the end
    assert errors(home) == []


def test_no_status_file_no_line(home: Path) -> None:
    assert "backup:" not in card(home)


def test_the_line_comes_after_the_hook_error_line(home: Path) -> None:
    stale()
    (home / "logs").mkdir(exist_ok=True)
    (home / "logs" / "hook-errors.log").write_text("x Stop event ValueError\n", encoding="utf-8")
    lines = card(home).splitlines()
    assert lines.index(LINE) == lines.index("memjoin: 1 hook error (memjoin doctor)") + 1


@pytest.mark.parametrize("kind", ["not json", "folder", "deep"])
def test_an_unreadable_status_costs_no_card(home: Path, kind: str) -> None:
    path = sysbackup_folder() / "status.json"
    if kind == "folder":
        path.mkdir()
    elif kind == "deep":
        path.write_bytes(b"[" * 100_000 + b"]" * 100_000)
    else:
        path.write_bytes(b"{nope")
    text = card(home)
    assert text.startswith("memjoin · about the user")
    assert "backup:" not in text
    [line] = errors(home)
    assert line.split()[1:3] == ["SessionStart", "backup-status"]


def test_profile_shows_the_same_line(home: Path) -> None:
    stale()
    out, err = io.StringIO(), io.StringIO()
    code = cli_main(
        ["profile"],
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/home/example/app",
        git=None,
    )
    assert code == 0, err.getvalue()
    assert LINE in out.getvalue().splitlines()


def test_the_export_leaves_the_line_out(home: Path) -> None:
    """The export is committed to the data folder's git: a line that changes with the days
    would churn it, and it isn't a record."""
    stale()
    out, err = io.StringIO(), io.StringIO()
    code = cli_main(
        ["export"],
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/home/example/app",
        git=None,
    )
    assert code == 0, err.getvalue()
    exported = "".join(
        p.read_text(encoding="utf-8") for p in (home / "export").rglob("*.md") if p.is_file()
    )
    assert exported  # the export ran
    assert "backup:" not in exported
