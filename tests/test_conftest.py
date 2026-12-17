"""The autouse `MEMORY_HOME` fixture (error review 8.5): no test can reach the real data dir
through the default path without an explicit `delenv`."""

import os
import subprocess
from pathlib import Path

import pytest

from git_safety import GIT_REPO_VARIABLES, TEMP, NotInTemp, contain_git, temp_only
from memjoin.core.backup_status import sysbackup_dir
from memjoin.core.paths import data_dir

REAL = (Path.home() / ".personal-memory").resolve()
seen: list[Path] = []


def own_home() -> Path:
    return Path(os.environ["MEMORY_HOME"]).resolve()


@pytest.mark.parametrize("run", [1, 2])
def test_memory_home_is_a_fresh_tmp_dir_per_test(run: int) -> None:
    home = own_home()
    assert home != REAL
    assert not home.is_relative_to(REAL)
    assert home.is_dir()
    assert data_dir(os.environ).resolve() == home
    assert home not in seen
    seen.append(home)


def test_memory_home_is_not_the_tests_own_tmp_path(tmp_path: Path) -> None:
    assert not own_home().is_relative_to(tmp_path.resolve())


REAL_SYSBACKUP = (Path.home() / ".sysbackup").resolve()
seen_sysbackup: list[Path] = []


@pytest.mark.parametrize("run", [1, 2])
def test_sysbackup_home_is_a_fresh_empty_tmp_dir_per_test(run: int, tmp_path: Path) -> None:
    """Phase 6: no test reaches the real `~/.sysbackup` (the password lives there)."""
    home = Path(os.environ["SYSBACKUP_HOME"]).resolve()
    assert home != REAL_SYSBACKUP
    assert not home.is_relative_to(REAL_SYSBACKUP)
    assert home.is_dir()
    assert list(home.iterdir()) == []
    assert home != own_home()
    assert not home.is_relative_to(tmp_path.resolve())
    assert home not in seen_sysbackup
    seen_sysbackup.append(home)


def test_memjoins_default_sysbackup_folder_is_the_tmp_one_too() -> None:
    """Hook tests pass an env without SYSBACKUP_HOME; the default must not be the real one."""
    found = sysbackup_dir({})
    assert found is not None
    assert found.resolve() == Path(os.environ["SYSBACKUP_HOME"]).resolve()
    assert found.resolve() != REAL_SYSBACKUP


# --- git's own variables (2026-12-17): a test's git stays out of the real repository ---


def test_git_variables_are_cleared_and_the_search_stops_at_the_temp_folder() -> None:
    env = dict.fromkeys(GIT_REPO_VARIABLES, "x") | {"GIT_EDITOR": "true", "PATH": "p"}
    contain_git(env)
    assert env == {"GIT_EDITOR": "true", "PATH": "p", "GIT_CEILING_DIRECTORIES": str(TEMP)}


def test_none_is_set_while_the_tests_run() -> None:
    assert not set(GIT_REPO_VARIABLES) & set(os.environ)
    assert os.environ["GIT_CEILING_DIRECTORIES"] == str(TEMP)


def test_a_git_init_in_a_tmp_folder_stays_there(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    assert (tmp_path / ".git" / "config").read_text(encoding="utf-8").count("Test") == 1


def test_git_outside_a_repository_under_temp_finds_none(tmp_path: Path) -> None:
    done = subprocess.run(["git", "rev-parse", "--git-dir"], cwd=tmp_path, capture_output=True)
    assert done.returncode != 0


def test_a_folder_under_temp_is_allowed(tmp_path: Path) -> None:
    assert temp_only(tmp_path) == tmp_path.resolve()


@pytest.mark.parametrize("folder", [Path(__file__).parent, Path.home(), TEMP])
def test_a_folder_outside_temp_is_refused(folder: Path) -> None:
    with pytest.raises(NotInTemp):
        temp_only(folder)
