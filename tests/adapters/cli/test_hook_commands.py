"""SessionStart says when a memjoin command is missing from the hook's PATH: a line on the card
for Claude and a notice for the user (2026-12-09). No PATH, or an empty one: no check."""

import io
import json
import sys
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli import commands, common
from memjoin.adapters.cli.commands import COMMANDS
from memjoin.adapters.cli.hook import main
from memjoin.core.card import missing_commands_line, missing_commands_notice
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.migrate import load_migrations, migrate

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
GONE = ["memjoin", "sysbackup"]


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


def launchers(
    folder: Path, names: tuple[str, ...] | list[str], monkeypatch: pytest.MonkeyPatch
) -> str:
    """A PATH folder holding these launchers, as `shutil.which` finds them on this platform."""
    folder.mkdir(exist_ok=True)
    if sys.platform == "win32":
        monkeypatch.setenv("PATHEXT", ".EXE")
    for name in names:
        path = folder / (f"{name}.exe" if sys.platform == "win32" else name)
        path.write_bytes(b"")
        path.chmod(0o755)
    return str(folder)


def start(home: Path, path: str | None, source: str = "startup") -> dict[str, Any]:
    env = {"MEMORY_HOME": str(home)} | ({} if path is None else {"PATH": path})
    body = {
        "session_id": "s1",
        "transcript_path": None,
        "cwd": "/x",
        "hook_event_name": "SessionStart",
    }
    out = io.StringIO()
    assert (
        main(
            ["SessionStart"],
            stdin=json.dumps(body | {"source": source}).encode(),
            stdout=out,
            env=env,
            now=NOW,
            spawn=lambda _: None,
        )
        == 0
    )
    text = out.getvalue()
    assert text.isascii()
    result: dict[str, Any] = json.loads(text)
    return result


def card(result: dict[str, Any]) -> str:
    return str(result["hookSpecificOutput"]["additionalContext"])


def errors(home: Path) -> list[str]:
    path = home / "logs" / "hook-errors.log"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def card_rows(home: Path) -> int:
    conn = connect(home / "memory.db")
    try:
        return int(
            conn.execute("SELECT count(*) FROM injection_log WHERE source = 'card'").fetchone()[0]
        )
    finally:
        conn.close()


def test_all_commands_found(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = start(home, launchers(tmp_path / "bin", COMMANDS, monkeypatch))
    assert "systemMessage" not in result
    assert "memjoin: commands missing" not in card(result)


@pytest.mark.parametrize("source", ["startup", "resume", "compact"])
def test_missing_commands_show_on_the_card_and_to_the_user(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    present = [c for c in COMMANDS if c not in GONE]
    result = start(home, launchers(tmp_path / "bin", present, monkeypatch), source)
    assert result["systemMessage"] == missing_commands_notice(GONE)
    assert card(result).split("\n")[-1] == missing_commands_line(GONE)
    assert card_rows(home) == 1


@pytest.mark.parametrize("path", [None, "", "   "])
def test_no_path_means_no_check(home: Path, path: str | None) -> None:
    result = start(home, path)
    assert "systemMessage" not in result
    assert "memjoin: commands missing" not in card(result)


def test_a_failing_check_costs_nothing_else(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(path: str, find: object = None) -> list[str]:
        raise OSError("no")

    monkeypatch.setattr(commands, "missing_commands", broken)
    result = start(home, str(tmp_path))
    assert "systemMessage" not in result
    assert card(result).startswith("memjoin · about the user")
    assert card_rows(home) == 1
    assert any(" SessionStart commands " in line for line in errors(home))


def test_a_failing_backup_status_keeps_the_commands_line(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(env: object, now: object) -> str | None:
        raise OSError("no")

    monkeypatch.setattr(common, "backup_notice", broken)
    present = [c for c in COMMANDS if c not in GONE]
    result = start(home, launchers(tmp_path / "bin", present, monkeypatch))
    assert result["systemMessage"] == missing_commands_notice(GONE)
    assert card(result).split("\n")[-1] == missing_commands_line(GONE)
    assert any(" SessionStart backup-status " in line for line in errors(home))
    assert not any(" SessionStart commands " in line for line in errors(home))
