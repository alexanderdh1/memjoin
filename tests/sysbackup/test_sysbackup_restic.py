"""Running restic (phase 6 slice 3): its environment, exit codes and the subprocess runner."""

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from sysbackup.restic import Done, Restic, error_word, find_restic, subprocess_runner


class Recorder:
    def __init__(self, *results: Done) -> None:
        self.calls: list[tuple[list[str], dict[str, str], Path | None, float]] = []
        self.results = list(results)

    def __call__(
        self, argv: Sequence[str], env: Mapping[str, str], cwd: Path | None, timeout: float
    ) -> Done:
        self.calls.append((list(argv), dict(env), cwd, timeout))
        return self.results.pop(0) if self.results else Done(0, "", "")


def test_the_child_env_never_inherits_a_restic_secret(tmp_path: Path) -> None:
    runner = Recorder()
    inherited = {
        "PATH": "/bin",
        "RESTIC_PASSWORD": "from-the-shell",
        "RESTIC_PASSWORD_COMMAND": "echo x",
        "RESTIC_REPOSITORY_FILE": "/elsewhere",
        "RESTIC_CACHE_DIR": "/cache",
        "HOME": "/home/u",
    }
    restic = Restic("restic", "rclone:gd:sb", tmp_path / "password", runner=runner, env=inherited)
    restic("snapshots", cwd=tmp_path, timeout=5)
    [(argv, env, cwd, timeout)] = runner.calls
    assert argv == ["restic", "snapshots"]
    assert env == {
        "PATH": "/bin",
        "HOME": "/home/u",
        "RESTIC_CACHE_DIR": "/cache",
        "RESTIC_REPOSITORY": "rclone:gd:sb",
        "RESTIC_PASSWORD_FILE": str(tmp_path / "password"),
    }
    assert (cwd, timeout) == (tmp_path, 5)


def test_a_lower_case_restic_variable_is_dropped_too(tmp_path: Path) -> None:
    runner = Recorder()
    env = {"restic_password": "x", "Restic_Repository": "y", "restic_cache_dir": "/c"}
    Restic("restic", "repo", tmp_path / "pw", runner=runner, env=env)("snapshots")
    passed = runner.calls[0][1]
    assert "restic_password" not in passed
    assert "Restic_Repository" not in passed
    assert passed["restic_cache_dir"] == "/c"


def test_another_password_file_for_one_call(tmp_path: Path) -> None:
    runner = Recorder()
    restic = Restic("/x/restic", "repo", tmp_path / "password", runner=runner, env={})
    restic("init", password_file=tmp_path / "password.init")
    assert runner.calls[0][1]["RESTIC_PASSWORD_FILE"] == str(tmp_path / "password.init")
    assert runner.calls[0][0][0] == "/x/restic"


@pytest.mark.parametrize(
    ("code", "word"),
    [
        (1, "restic-fatal"),
        (3, "restic-partial"),
        (10, "no-repository"),
        (11, "repository-locked"),
        (12, "wrong-password"),
        (-1, "restic-missing"),
        (-2, "restic-timeout"),
        (7, "restic-exit-7"),
    ],
)
def test_error_words(code: int, word: str) -> None:
    assert error_word(code) == word


def test_exit_zero_is_not_an_error() -> None:
    with pytest.raises(ValueError, match="0"):
        error_word(0)


def test_the_runner_reports_a_missing_program(tmp_path: Path) -> None:
    done = subprocess_runner([str(tmp_path / "no-such-program")], {}, None, 5)
    assert done.code == -1


def test_the_runner_returns_the_exit_code_and_output(tmp_path: Path) -> None:
    code = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"
    done = subprocess_runner([sys.executable, "-I", "-c", code], {}, tmp_path, 30)
    assert (done.code, done.stdout.strip(), done.stderr.strip()) == (3, "out", "err")


def test_the_runner_stops_a_command_past_its_timeout(tmp_path: Path) -> None:
    done = subprocess_runner(
        [sys.executable, "-I", "-c", "import time; time.sleep(30)"], {}, None, 0.5
    )
    assert done.code == -2


def test_find_restic_looks_on_the_given_path(tmp_path: Path) -> None:
    assert find_restic({"PATH": str(tmp_path)}) is None
    name = "restic.exe" if sys.platform == "win32" else "restic"
    program = tmp_path / name
    program.write_bytes(b"#!/bin/sh\n")
    program.chmod(0o755)
    found = find_restic({"PATH": str(tmp_path)})
    assert found is not None
    assert Path(found) == program  # Windows may spell the extension .EXE
