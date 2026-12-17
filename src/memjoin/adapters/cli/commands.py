"""The memjoin commands `[project.scripts]` installs, and which of them PATH lacks (2026-12-09:
on Windows, `uv tool upgrade` with a session open stops at the locked `memjoin-mcp.exe` and
leaves `memjoin` and `sysbackup` out of PATH). Stdlib only: the hook imports it."""

import shutil
from collections.abc import Callable

COMMANDS: tuple[str, ...] = (
    "memjoin",
    "memjoin-hook",
    "memjoin-guard",
    "memjoin-display",
    "memjoin-mcp",
    "sysbackup",
)  # equal to pyproject.toml's [project.scripts], in order (tested)


def missing_commands(path: str, find: Callable[..., str | None] = shutil.which) -> list[str]:
    """The commands `find` can't see on `path`, in `COMMANDS` order."""
    return [name for name in COMMANDS if find(name, path=path) is None]
