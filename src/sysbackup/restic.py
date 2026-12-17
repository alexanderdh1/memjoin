"""Running restic, an external program found on PATH (BSD-2-Clause; tested with 0.20.0).

Every call gets the repository and the password file through restic's own variables. Every
other `RESTIC_*` variable from the caller's environment is dropped except the cache folder, so a
password set in the shell can never take the place of the sysbackup one.
"""

import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

_KEEP_FROM_ENV = frozenset({"RESTIC_CACHE_DIR"})
_WORDS = {
    1: "restic-fatal",
    3: "restic-partial",
    10: "no-repository",
    11: "repository-locked",
    12: "wrong-password",
    -1: "restic-missing",
    -2: "restic-timeout",
}


@dataclass(frozen=True)
class Done:
    code: int  # restic's exit code; -1 it couldn't start, -2 it ran past its timeout
    stdout: str
    stderr: str


Runner = Callable[[Sequence[str], Mapping[str, str], Path | None, float], Done]


def subprocess_runner(
    argv: Sequence[str], env: Mapping[str, str], cwd: Path | None, timeout: float
) -> Done:
    try:
        done = subprocess.run(
            list(argv),
            env=dict(env),
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return Done(-2, "", "")
    except OSError:
        return Done(-1, "", "")
    return Done(done.returncode, done.stdout, done.stderr)


def error_word(code: int) -> str:
    """The fixed word for a failed call; logs and `status.json` hold only these."""
    if code == 0:
        raise ValueError("exit 0 is not an error")
    return _WORDS.get(code, f"restic-exit-{code}")


def find_restic(env: Mapping[str, str]) -> str | None:
    return shutil.which("restic", path=env.get("PATH", ""))


class Restic:
    def __init__(
        self,
        program: str,
        repository: str,
        password_file: Path,
        *,
        runner: Runner,
        env: Mapping[str, str],
    ) -> None:
        self.program = program
        self.repository = repository
        self.password_file = password_file
        self._runner = runner
        self._env = {  # Windows names ignore case: `restic_password` counts too
            k: v
            for k, v in env.items()
            if not k.upper().startswith("RESTIC_") or k.upper() in _KEEP_FROM_ENV
        }

    def __call__(
        self,
        *args: str,
        cwd: Path | None = None,
        timeout: float = 3600,
        password_file: Path | None = None,
    ) -> Done:
        env = {
            **self._env,
            "RESTIC_REPOSITORY": self.repository,
            "RESTIC_PASSWORD_FILE": str(password_file or self.password_file),
        }
        return self._runner([self.program, *args], env, cwd, timeout)
