"""Folder arguments as the user types them (wave 2, A6.11), and the default data dir."""

from pathlib import Path

import pytest

from memjoin.core import paths
from memjoin.core.paths import data_dir, default_home, parse_path, resolve_folder

BS = chr(92)  # a backslash
POSIX_CWD = "/home/example/plot-app/src"
WIN_CWD = "C:" + BS + "Users" + BS + "example" + BS + "plot-app"
WIN_HOME = "C:" + BS + "Users" + BS + "example"


@pytest.mark.parametrize(
    ("value", "cwd", "home", "expected"),
    [
        (".", POSIX_CWD, None, "/home/example/plot-app/src"),
        ("..", POSIX_CWD, None, "/home/example/plot-app"),
        ("../../../../..", POSIX_CWD, None, "/"),  # never above the root
        ("lib/", POSIX_CWD, None, "/home/example/plot-app/src/lib"),
        ("foo/../bar", POSIX_CWD, None, "/home/example/plot-app/src/bar"),
        ("~", POSIX_CWD, "/home/example", "/home/example"),
        ("~/plot-app", POSIX_CWD, "/home/example", "/home/example/plot-app"),
        ("/srv/x/../y", POSIX_CWD, None, "/srv/y"),
        (".", WIN_CWD, None, WIN_CWD),
        ("..", WIN_CWD, None, WIN_HOME),
        ("~" + BS + "plot-app", WIN_CWD, WIN_HOME, WIN_HOME + BS + "plot-app"),
        ("~/plot-app", WIN_CWD, WIN_HOME, WIN_HOME + BS + "plot-app"),
        ("C:" + BS + ".." + BS + "..", WIN_CWD, None, "C:" + BS),
    ],
)
def test_a_folder_is_made_absolute_and_normal(
    value: str, cwd: str, home: str | None, expected: str
) -> None:
    found = resolve_folder(value, cwd=cwd, home=home)
    assert parse_path(found) == parse_path(expected)
    assert parse_path(found).is_absolute()


@pytest.mark.parametrize(
    ("value", "home"),
    [
        ("~", None),  # no home known
        ("~/x", ""),
        ("~/x", "relative/home"),  # a relative home would make it relative again
        ("~example/x", "/home/example"),  # another user's home: not ours to guess
        ("C:foo", WIN_HOME),  # drive-relative: rare, left alone
    ],
)
def test_what_cant_be_placed_is_left_as_written(value: str, home: str | None) -> None:
    assert resolve_folder(value, cwd=POSIX_CWD, home=home) == value


def test_a_unc_folder_is_already_absolute() -> None:
    unc = BS * 2 + "server" + BS + "share" + BS + "x"
    assert parse_path(resolve_folder(unc, cwd=POSIX_CWD, home=None)) == parse_path(unc)


# --- a linked worktree never defaults to the real data dir (plan 0015) ---


def checkout(root: Path, git: str | None = None) -> Path:
    """A checkout with memjoin in a subfolder; returns the package file. `git`: the text of a
    `.git` file, None for a `.git` folder."""
    package = root / "memjoin" / "src" / "memjoin" / "core" / "paths.py"
    package.parent.mkdir(parents=True)
    package.write_text("", encoding="utf-8")
    if git is None:
        (root / ".git").mkdir()
    else:
        (root / ".git").write_text(git, encoding="utf-8")
    return package


@pytest.fixture
def user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "user"
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    return folder


@pytest.mark.parametrize(
    "git",
    [
        "gitdir: C:/work/repo/.git/worktrees/repo-sync\n",
        "gitdir: C:" + BS + "work" + BS + ".git" + BS + "worktrees" + BS + "repo-sync",
    ],
)
def test_code_in_a_linked_worktree_gets_a_folder_of_its_own(
    tmp_path: Path, user: Path, monkeypatch: pytest.MonkeyPatch, git: str
) -> None:
    monkeypatch.setattr(paths, "PACKAGE_FILE", checkout(tmp_path / "wt", git))
    assert data_dir({}) == tmp_path / "wt" / "memjoin" / ".memory-home"
    assert data_dir({"MEMORY_HOME": str(tmp_path / "mine")}) == tmp_path / "mine"
    assert default_home() == user / ".personal-memory"  # what must be refused stays the same


@pytest.mark.parametrize(
    "git",
    [
        None,
        "gitdir: ../.git/modules/memjoin\n",  # a submodule
        "gitdir: C:/x/worktrees/r/.git/modules/memjoin\n",  # one in a folder named worktrees
    ],
)
def test_an_ordinary_checkout_keeps_the_default(
    tmp_path: Path, user: Path, monkeypatch: pytest.MonkeyPatch, git: str | None
) -> None:
    monkeypatch.setattr(paths, "PACKAGE_FILE", checkout(tmp_path / "repo", git))
    assert data_dir({}) == user / ".personal-memory"
    assert data_dir({"MEMORY_HOME": ""}) == user / ".personal-memory"  # empty: not set


def test_an_installed_copy_keeps_the_default(
    tmp_path: Path, user: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = checkout(tmp_path / "site-packages")
    (tmp_path / "site-packages" / ".git").rmdir()
    monkeypatch.setattr(paths, "PACKAGE_FILE", package)
    assert data_dir({}) == user / ".personal-memory"


def test_the_nearest_git_decides(
    tmp_path: Path, user: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    worktree = checkout(tmp_path / "wt", "gitdir: /x/.git/worktrees/wt")
    monkeypatch.setattr(paths, "PACKAGE_FILE", worktree)
    assert data_dir({}) == tmp_path / "wt" / "memjoin" / ".memory-home"


def test_a_git_file_that_cant_be_read_counts_as_a_worktree(
    tmp_path: Path, user: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths, "PACKAGE_FILE", checkout(tmp_path / "wt", "gitdir: x"))

    def denied(self: Path) -> bytes:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_bytes", denied)
    assert data_dir({}) == tmp_path / "wt" / "memjoin" / ".memory-home"
