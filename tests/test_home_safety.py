"""The user's real data folders are out of reach of the tests (home_safety.py).

Every act runs in a child process whose user home is made up: without the guard it would
really happen, and must never happen to the real folders."""

import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pytest

from git_safety import TEMP
from home_safety import FOLDERS, RealData, keep_out

HERE = Path(__file__).resolve().parent
WINDOWS = sys.platform == "win32"
Act = Callable[[Path], object]


def uri(path: Path) -> str:
    return path.as_uri().replace(".personal", "%2Epersonal") + "?mode=ro"


def junction(folder: Path) -> None:
    import _winapi  # Windows-only module

    _winapi.CreateJunction(str(folder), "link")  # type: ignore[attr-defined,unused-ignore]


# Each gets one of the folders; the child's current folder is the made-up home.
ACTS: dict[str, Act] = {
    "read": lambda d: (d / "a.txt").read_text(encoding="utf-8"),
    "write": lambda d: (d / "new.txt").write_text("x", encoding="utf-8"),
    "os.open": lambda d: os.open(d / "a.txt", os.O_RDONLY),
    "bytes": lambda d: open(os.fsencode(d / "a.txt")),  # noqa: PTH123, SIM115
    "relative": lambda d: Path(d.name, "a.txt").read_text(encoding="utf-8"),
    "detour": lambda d: (d.parent / "x" / ".." / d.name / "a.txt").open(),
    "mkdir": lambda d: (d / "new").mkdir(),
    "list": lambda d: os.listdir(d),  # noqa: PTH208
    "scan": lambda d: os.scandir(d),
    "glob": lambda d: list(d.glob("*")),
    "chdir": lambda d: os.chdir(d),
    "remove": lambda d: (d / "a.txt").unlink(),
    "rmdir": lambda d: (d / "empty").rmdir(),
    "truncate": lambda d: os.truncate(d / "a.txt", 0),
    "chmod": lambda d: (d / "a.txt").chmod(0o400),
    "touch": lambda d: os.utime(d / "a.txt"),
    "rename away": lambda d: (d / "a.txt").rename("away.txt"),
    "rename into": lambda d: Path("out.txt").rename(d / "in.txt"),
    "replace into": lambda d: Path("out.txt").replace(d / "a.txt"),
    "rename the folder": lambda d: d.rename("away"),
    "copyfile away": lambda d: shutil.copyfile(d / "a.txt", "away.txt"),
    "copy2 into": lambda d: shutil.copy2("out.txt", d / "in.txt"),
    "copy away": lambda d: (d / "a.txt").copy(Path("away.txt")),
    "copytree": lambda d: shutil.copytree(d, "away"),
    "move": lambda d: shutil.move(d / "a.txt", "away.txt"),
    "rmtree": lambda d: shutil.rmtree(d),
    "hard link": lambda d: os.link(d / "a.txt", "link.txt"),
    "symlink": lambda d: Path("link.txt").symlink_to(d / "a.txt"),
    "sqlite": lambda d: sqlite3.connect(d / "new.db"),
    "sqlite text": lambda d: sqlite3.connect(str(d / "new.db")),
    "sqlite uri": lambda d: sqlite3.connect(uri(d / "a.db"), uri=True),
}
if WINDOWS:
    ACTS |= {
        "another case": lambda d: Path(str(d).upper(), "a.txt").read_bytes(),
        "long-path prefix": lambda d: open("\\\\?\\" + str(d / "a.txt")),  # noqa: PTH123, SIM115
        "junction": junction,
        "sqlite short uri": lambda d: sqlite3.connect(f"file:{d.as_posix()}/a.db", uri=True),
    }


def memory_hook(env: dict[str, str]) -> None:
    """The product's hook, which goes on after any `Exception`."""
    from memjoin.adapters.cli import hook

    payload = json.dumps({"session_id": "s1", "cwd": env["HOME"], "prompt": "hello"})
    hook.main(
        ["UserPromptSubmit"],
        stdin=payload.encode(),
        stdout=io.StringIO(),
        env=env,
        now=datetime(2026, 11, 2, 12, tzinfo=UTC),
        spawn=lambda *args, **kwargs: None,
    )


def refused(act: Callable[[], object]) -> str:
    try:
        act()
    except RealData:
        return "refused"
    except Exception as exc:
        return repr(exc)
    return "done"


def child() -> None:
    home = Path.home()
    assert home.is_relative_to(TEMP), "the child must never run its acts in the real home"
    keep_out(os.environ)
    seen = {
        f"{folder} {name}": refused(partial(act, home / folder))
        for folder in FOLDERS
        for name, act in ACTS.items()
    }
    # named, not left out: in a git worktree the product's default is a folder of its own
    real = {**os.environ, "MEMORY_HOME": str(home / ".personal-memory")}
    seen["hook"] = refused(lambda: memory_hook(real))
    seen["near"] = refused(lambda: (home / ".personal-memory-x").write_text("x"))
    seen["other home"] = refused(lambda: sqlite3.connect(home / "sub" / ".personal-memory" / "a"))
    seen["memory"] = refused(lambda: sqlite3.connect(":memory:"))
    seen["shared memory"] = refused(lambda: sqlite3.connect("file::memory:?cache=shared", uri=True))
    seen["descriptor"] = refused(lambda: os.fdopen(os.open(home / "out.txt", os.O_RDONLY)).close())
    code = "import os; print(os.environ['MEMORY_HOME'], os.environ['SYSBACKUP_HOME'], sep='|')"
    grandchild = [sys.executable, "-c", code]
    seen["grandchild"] = subprocess.check_output(grandchild, text=True).strip()
    print(json.dumps(seen))


def contents(home: Path) -> dict[str, str]:
    return {
        path.relative_to(home).as_posix(): path.read_text(encoding="utf-8")
        if path.is_file()
        else ""
        for folder in FOLDERS
        for path in (home / folder).rglob("*")
    }


@pytest.fixture(scope="module")
def seen(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """What each act came to in the child, which must leave the folders as they were."""
    home = tmp_path_factory.mktemp("user").resolve()
    for folder in (*FOLDERS, "sub/.personal-memory"):
        (home / folder / "empty").mkdir(parents=True)
        (home / folder / "a.txt").write_text("kept", encoding="utf-8")
        (home / folder / "a.db").write_text("", encoding="utf-8")
    (home / "out.txt").write_text("outside", encoding="utf-8")
    before = contents(home)
    paths = os.pathsep.join([str(HERE), *sys.path])
    env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home), "PYTHONPATH": paths}
    result = subprocess.run(
        [sys.executable, "-c", "import test_home_safety as t; t.child()"],
        cwd=home,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert contents(home) == before
    found: dict[str, str] = json.loads(result.stdout)
    return found


@pytest.mark.parametrize("act", ACTS)
def test_an_act_in_a_real_folder_is_refused(seen: dict[str, str], act: str) -> None:
    assert {folder: seen[f"{folder} {act}"] for folder in FOLDERS} == dict.fromkeys(
        FOLDERS, "refused"
    )


def test_the_products_catch_all_does_not_hide_it(seen: dict[str, str]) -> None:
    """The hook at the real folder: its `except Exception` must not turn this green."""
    assert seen["hook"] == "refused"


@pytest.mark.parametrize("place", ["near", "other home", "memory", "shared memory", "descriptor"])
def test_other_places_are_open(seen: dict[str, str], place: str) -> None:
    assert seen[place] == "done"


def test_a_child_process_gets_folders_of_the_tests_own(seen: dict[str, str]) -> None:
    memory, sysbackup = (Path(p) for p in seen["grandchild"].split("|"))
    assert memory.name.startswith("memory-home-process-")
    assert sysbackup.name.startswith("sysbackup-home-process-")


@pytest.mark.parametrize("folder", FOLDERS)
def test_this_very_run_is_guarded(folder: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The root conftest installed it. Only a read of a name that doesn't exist, so that a
    missing guard harms nothing."""
    monkeypatch.undo()
    with pytest.raises(RealData, match=folder):
        (Path.home() / folder / "no-such-name-8f31").open()
