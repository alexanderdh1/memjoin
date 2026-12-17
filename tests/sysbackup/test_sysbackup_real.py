"""`init` and `run` with the real restic on a local repository (phase 6 slice 3).

Skipped when restic isn't found, except in CI, which installs it (`SYSBACKUP_REQUIRE_RESTIC`).
"""

import contextlib
import io
import json
import os
import shutil
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sysbackup_fakes import real_restic

from sysbackup.cli import main
from sysbackup.config import load
from sysbackup.init import init
from sysbackup.paths import Home
from sysbackup.restic import Restic, subprocess_runner
from sysbackup.restore import forget_history
from sysbackup.run import run_sets

NOW = datetime(2026, 11, 28, 4, 30, tzinfo=UTC)


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Home, Path, str]:
    program = real_restic()
    monkeypatch.setenv("RESTIC_CACHE_DIR", str(tmp_path / "restic-cache"))
    return Home(tmp_path / "sb"), tmp_path / "repo", program


def tool(home: Home, repo: Path, program: str) -> Restic:
    return Restic(program, str(repo), home.password, runner=subprocess_runner, env=os.environ)


def test_init_run_and_restore_one_set(setup: tuple[Home, Path, str], tmp_path: Path) -> None:
    home, repo, program = setup
    out, err = io.StringIO(), io.StringIO()
    code = init(
        home,
        str(repo),
        lambda r: Restic(program, r, home.password, runner=subprocess_runner, env=os.environ),
        user_home=tmp_path / "user",
        out=out,
        err=err,
    )
    assert (code, err.getvalue()) == (0, "")
    restic = tool(home, repo, program)
    [key] = json.loads(restic("key", "list", "--json").stdout)
    assert (key["hostName"], key["userName"]) == ("sysbackup", "sysbackup")
    assert not (home.root / "password.init").exists()

    a, b = tmp_path / "data" / "a", tmp_path / "data" / "b"
    (a / "sub").mkdir(parents=True)
    b.mkdir()
    (a / "notes.txt").write_text("first", encoding="utf-8")
    (a / "sub" / "deep.txt").write_text("deep", encoding="utf-8")
    (b / "other.txt").write_text("b", encoding="utf-8")
    db = a / "memory.db"
    with contextlib.closing(sqlite3.connect(db, isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE t(x)")
    home.config.write_text(
        f'repository = "{repo.as_posix()}"\n'
        "keep = { daily = 1, weekly = 0, monthly = 0 }\n"
        f"[[set]]\nname = \"a\"\npath = '{a}'\n"
        f"[[set]]\nname = \"b\"\npath = '{b}'\n",
        encoding="utf-8",
    )
    config = load(home.root, user_home=tmp_path / "user")

    writer = sqlite3.connect(db, isolation_level=None)
    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
        assert run_sets(config, home, restic, now=lambda: NOW).ok()
        (a / "notes.txt").write_text("second", encoding="utf-8")
        writer.execute("INSERT INTO t VALUES (3)")
        assert run_sets(config, home, restic, now=lambda: NOW + timedelta(hours=1)).ok()
    finally:
        writer.close()

    for name in ("a", "b"):
        snaps = json.loads(restic("snapshots", "--json", "--tag", name).stdout)
        assert len(snaps) == 1, name  # keep daily 1: the second run's forget left one
        assert snaps[0]["hostname"] == "sysbackup"

    target = tmp_path / "restored"
    done = restic(
        "restore", "latest:a", "--tag", "a", "--host", "sysbackup", "--target", str(target)
    )
    assert done.code == 0, done.stderr
    files = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    assert files == ["memory.db", "notes.txt", "sub/deep.txt"]
    assert (target / "notes.txt").read_text(encoding="utf-8") == "second"
    with contextlib.closing(sqlite3.connect(target / "memory.db")) as conn:
        assert [r[0] for r in conn.execute("SELECT x FROM t ORDER BY x")] == [1, 2, 3]
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert restic("check").code == 0


def blob_of(restic: Restic, tag: str, *path: str) -> str:
    """The data blob of a file in the newest snapshot of `tag` (`cat tree <id>:<folder>`)."""
    [latest] = json.loads(restic("snapshots", "--json", "--tag", tag, "--latest", "1").stdout)
    folder = "/".join(path[:-1])
    nodes = json.loads(restic("cat", "tree", f"{latest['id']}:{folder}").stdout)["nodes"]
    [blob] = next(n["content"] for n in nodes if n["name"] == path[-1])
    return str(blob)


def test_forget_history_removes_the_data_and_spares_the_other_set(
    setup: tuple[Home, Path, str], tmp_path: Path
) -> None:
    home, repo, program = setup
    user = tmp_path / "user"
    code = init(
        home,
        str(repo),
        lambda r: Restic(program, r, home.password, runner=subprocess_runner, env=os.environ),
        user_home=user,
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code == 0
    a, b = tmp_path / "data" / "a", tmp_path / "data" / "b"
    a.mkdir(parents=True)
    b.mkdir()
    (a / "secret.txt").write_text("a record the user forgot " * 50, encoding="utf-8")
    (a / "keep.txt").write_text("stays", encoding="utf-8")
    (b / "other.txt").write_text("b's own", encoding="utf-8")
    home.config.write_text(
        f'repository = "{repo.as_posix()}"\n'
        f"[[set]]\nname = \"a\"\npath = '{a}'\n"
        f"[[set]]\nname = \"b\"\npath = '{b}'\n",
        encoding="utf-8",
    )
    config = load(home.root, user_home=user)
    restic = tool(home, repo, program)
    assert run_sets(config, home, restic, now=lambda: NOW).ok()
    assert run_sets(config, home, restic, only=("a",), now=lambda: NOW).ok()
    secret = blob_of(restic, "a", "a", "secret.txt")
    b_ids = [s["id"] for s in json.loads(restic("snapshots", "--json", "--tag", "b").stdout)]

    (a / "secret.txt").unlink()
    out, err = io.StringIO(), io.StringIO()
    code = forget_history(
        "a", config, home, restic, now=lambda: NOW, confirm=None, out=out, err=err
    )
    assert code == 0, err.getvalue()

    a_snaps = json.loads(restic("snapshots", "--json", "--tag", "a").stdout)
    assert len(a_snaps) == 1  # only the fresh one
    assert [s["id"] for s in json.loads(restic("snapshots", "--json", "--tag", "b").stdout)] == (
        b_ids
    )
    blobs = restic("list", "blobs").stdout
    assert secret not in blobs  # pruned with --max-unused 0: the data left the repository
    assert restic("check", "--read-data").code == 0

    # The wrapper gives the files straight into the folder...
    target = tmp_path / "restored-b"
    bin_dir = tmp_path / "bin"  # the CLI looks for `restic` by name on PATH
    bin_dir.mkdir()
    shutil.copy2(program, bin_dir / ("restic.exe" if sys.platform == "win32" else "restic"))
    env = {**os.environ, "SYSBACKUP_HOME": str(home.root), "PATH": str(bin_dir)}
    done = main(
        ["restore", "b", "--target", str(target)],
        out=io.StringIO(),
        err=io.StringIO(),
        env=env,
        user_home=user,
    )
    assert done == 0
    assert (target / "other.txt").read_text(encoding="utf-8") == "b's own"
    # ...plain restic (the README's way, no sysbackup) puts them under the set's name.
    plain = tmp_path / "plain"
    assert restic("restore", "latest", "--tag", "a", "--target", str(plain)).code == 0
    assert sorted(p.name for p in (plain / "a").iterdir()) == ["keep.txt"]

    # A read-only look at a copy of the repository (no empty
    # `locks/`), read with --no-lock and a fresh cache.
    download = tmp_path / "download" / "sysbackup"
    shutil.copytree(repo, download)
    shutil.rmtree(download / "locks", ignore_errors=True)
    copy = Restic(program, str(download), home.password, runner=subprocess_runner, env=os.environ)
    assert copy("--no-lock", "check").code == 0
    unzipped = tmp_path / "from-download"
    done_copy = copy("--no-lock", "restore", "latest", "--tag", "b", "--target", str(unzipped))
    assert done_copy.code == 0, done_copy.stderr
    assert (unzipped / "b" / "other.txt").read_text(encoding="utf-8") == "b's own"
