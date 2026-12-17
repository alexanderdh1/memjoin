"""Starting a detached job (`memjoin-hook _sweep`, `_send`, …) that outlives its caller."""

import subprocess
import sys
from collections.abc import Callable
from typing import Any

Spawn = Callable[[list[str]], None]
MODULE = "memjoin.adapters.cli.hook"

# Windows process creation flags (subprocess only defines them on Windows).
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000


def detach_options(platform: str) -> dict[str, Any]:
    """Popen options that let a job outlive the hook process."""
    options: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if platform == "win32":
        # No DETACHED_PROCESS: the venv's python.exe is a launcher, and a detached launcher's
        # child gets a console window of its own (a visible flicker, found in the real
        # session). CREATE_NO_WINDOW gives the job a hidden console that its children share.
        options["creationflags"] = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    else:
        options["start_new_session"] = True
    return options


def job_command(job: list[str]) -> list[str]:
    # -P: the job starts in the session's folder, and a project's own `memjoin` must not load
    return [sys.executable, "-P", "-m", MODULE, *job]


def spawner(platform: str = sys.platform) -> Spawn:
    def spawn(job: list[str]) -> None:
        subprocess.Popen(job_command(job), **detach_options(platform))

    return spawn
