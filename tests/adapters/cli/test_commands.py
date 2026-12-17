"""The six memjoin commands and which of them PATH lacks (2026-12-09: an update with a session
open left `memjoin` and `sysbackup` out of PATH, and nothing said so)."""

import tomllib
from pathlib import Path

from memjoin.adapters.cli.commands import COMMANDS, missing_commands
from memjoin.adapters.cli.main import HOOK_COMMANDS

ROOT = Path(__file__).resolve().parents[3]


def test_the_commands_are_the_packaged_scripts() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert isinstance(COMMANDS, tuple)
    assert tuple(scripts["scripts"]) == COMMANDS
    assert set(HOOK_COMMANDS) <= set(COMMANDS)


def test_missing_commands_in_order_with_the_path_passed_on() -> None:
    asked: list[tuple[str, str | None]] = []

    def find(name: str, path: str | None = None) -> str | None:
        asked.append((name, path))
        return None if name in ("sysbackup", "memjoin") else f"/bin/{name}"

    assert missing_commands("/opt/bin", find) == ["memjoin", "sysbackup"]
    assert asked == [(name, "/opt/bin") for name in COMMANDS]


def test_nothing_missing() -> None:
    assert missing_commands("/opt/bin", lambda name, path=None: f"/bin/{name}") == []
