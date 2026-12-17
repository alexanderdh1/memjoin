"""Shared helpers for sysbackup's tests: a scripted restic."""

import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from sysbackup.restic import Done, find_restic


def real_restic() -> str:
    """The real restic: `SYSBACKUP_TEST_RESTIC`, else `restic` on PATH. Skips without one,
    unless `SYSBACKUP_REQUIRE_RESTIC` is set (CI installs it, so a broken install fails)."""
    program = os.environ.get("SYSBACKUP_TEST_RESTIC") or find_restic(os.environ)
    if program and shutil.which(program):
        return program
    if os.environ.get("SYSBACKUP_REQUIRE_RESTIC"):
        pytest.fail("restic is required (SYSBACKUP_REQUIRE_RESTIC) but not found")
    pytest.skip("restic is not on PATH (set SYSBACKUP_TEST_RESTIC to run this)")


@dataclass(frozen=True)
class Call:
    args: list[str]
    env: dict[str, str]
    cwd: Path | None


class FakeRunner:
    """Answers restic calls from scripted replies, keyed by the command (`backup`, `forget`,
    `prune`, `check`, `init`, or two words for `cat config`, `key add`, `key list`,
    `key remove`); an unscripted call succeeds with no output."""

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.replies: dict[str, list[Done]] = {}

    def reply(self, command: str, *dones: Done) -> None:
        self.replies.setdefault(command, []).extend(dones)

    def __call__(
        self, argv: Sequence[str], env: Mapping[str, str], cwd: Path | None, timeout: float
    ) -> Done:
        args = list(argv[1:])
        self.calls.append(Call(args, dict(env), cwd))
        key = " ".join(args[:2]) if args[0] in ("cat", "key") else args[0]
        queue = self.replies.get(key)
        return queue.pop(0) if queue else Done(0, "", "")

    def commands(self) -> list[str]:
        return [" ".join(c.args) for c in self.calls]

    def passwords(self) -> list[str]:
        """The password file each call used."""
        return [c.env["RESTIC_PASSWORD_FILE"] for c in self.calls]


def keys(*entries: tuple[str, bool]) -> Done:
    """A `key list --json` reply: (id, current) pairs."""
    data = [{"id": i, "current": c, "userName": "u", "hostName": "h"} for i, c in entries]
    return Done(0, json.dumps(data), "")
