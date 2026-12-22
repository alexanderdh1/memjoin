"""The tests never reach the user's real data (as `git_safety.py` does for git).

- `keep_out` names data folders of the process's own in the environment, below each test's own
  setting: `monkeypatch.undo()` or a child process falls back to those.
- It also installs a Python audit hook: opening, listing, changing or removing anything in one
  of the real folders raises `RealData`, however the path was reached.

An accident guard, not a sandbox: it doesn't see SQL that names a file (`ATTACH`, `VACUUM
INTO`), a mere look (`Path.exists`), or what a child process does with a path of its own.
"""

import os
import sys
import tempfile
from collections.abc import Callable, MutableMapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import uuid4

FOLDERS = (".personal-memory", ".personal-tasks", ".sysbackup", ".secrets", ".claude")
# Python's audit events that name a path, with how many of their first arguments are paths.
EVENTS = {
    "open": 1,
    "sqlite3.connect": 1,
    **dict.fromkeys(("os.chdir", "os.listdir", "os.scandir", "os.mkdir", "os.remove"), 1),
    **dict.fromkeys(("os.rmdir", "os.truncate", "os.utime", "os.chmod", "os.startfile"), 1),
    **dict.fromkeys(("os.rename", "os.link", "os.symlink"), 2),
    **dict.fromkeys(("_winapi.CopyFile2", "_winapi.CreateJunction"), 2),
    **dict.fromkeys(("shutil.copyfile", "shutil.copytree", "shutil.move"), 2),
    "shutil.rmtree": 1,
}


class RealData(BaseException):
    """A test was about to touch the user's real data. Not an `Exception`: the hooks catch
    those and go on, and the test would stay green."""


def _path(value: object, *, uri: bool) -> str | None:
    """The absolute path in `value`, spelled as this system compares paths."""
    if not isinstance(value, str | bytes | os.PathLike):
        return None  # a file descriptor
    text = os.fsdecode(value)
    if uri and text.startswith("file:"):
        text = unquote(urlsplit(text).path)
        if os.name == "nt" and text[2:3] == ":":
            text = text.lstrip("/")
    return os.path.normcase(os.path.abspath(text.removeprefix("\\\\?\\")))  # noqa: PTH100


def watch(home: Path) -> Callable[[str, tuple[Any, ...]], None]:
    """The audit hook for the folders of `home`. Paths are compared as text, which is quick
    enough for every `open`; making a link into a folder is refused, so none leads there."""
    folders = {os.path.normcase(base / name) for base in (home, home.resolve()) for name in FOLDERS}

    def check(event: str, args: tuple[Any, ...]) -> None:
        for value in args[: EVENTS.get(event, 0)]:
            path = _path(value, uri=event == "sqlite3.connect")
            if path is None:
                continue
            for folder in folders:
                if path == folder or path.startswith(folder + os.sep):
                    raise RealData(f"{event}: {path} is the user's real data")

    return check


def keep_out(env: MutableMapping[str, str]) -> None:
    """Call once, before any test runs. The folders aren't made: nothing should need them."""
    for name in ("MEMORY_HOME", "SYSBACKUP_HOME"):
        own = f"{name.lower().replace('_', '-')}-process-{uuid4().hex}"
        env[name] = str(Path(tempfile.gettempdir()) / own)
    sys.addaudithook(watch(Path.home()))
