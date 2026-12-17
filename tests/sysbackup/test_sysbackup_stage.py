"""The consistent copy of one set (phase 6 slice 2; design "The consistent copy")."""

import contextlib
import hashlib
import os
import shutil
import sqlite3
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sysbackup.config import BackupSet
from sysbackup.stage import ERRORS, SQLITE_HEADER, StageResult, stage

ROWS = 300  # a few pages, so the copy is more than one page


def make_db(path: Path, *, wal: bool, rows: int = ROWS) -> None:
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as conn:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA user_version=7")
        conn.execute("CREATE TABLE t(x INTEGER, pad TEXT)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", [(i, "p" * 50) for i in range(rows)])


def rows(path: Path) -> list[int]:
    with contextlib.closing(sqlite3.connect(path)) as conn:
        return [r[0] for r in conn.execute("SELECT x FROM t ORDER BY x")]


def tree(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def state(folder: Path) -> dict[str, tuple[int, str, int]]:
    return {
        p.name: (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


@pytest.fixture
def source(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


@pytest.fixture
def staging(tmp_path: Path) -> Path:
    return tmp_path / "sb" / "staging"


def run(folder: Path, staging: Path, *exclude: str, **kwargs: float) -> StageResult:
    return stage(BackupSet("one", folder, tuple(exclude)), staging, **kwargs)


@contextlib.contextmanager
def live_writer(db: Path) -> Iterator[sqlite3.Connection]:
    """A WAL writer that never checkpoints, with 3 committed rows only in the -wal and one
    uncommitted row in an open write transaction."""
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.executemany("INSERT INTO t VALUES (?, '')", [(1000,), (1001,), (1002,)])
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO t VALUES (9999, '')")
        yield conn
    finally:
        conn.execute("ROLLBACK")
        conn.close()


# --- databases ---


def test_a_live_wal_database_gives_a_consistent_snapshot(source: Path, staging: Path) -> None:
    db = source / "memory.db"
    make_db(db, wal=True)
    with live_writer(db):
        assert (source / "memory.db-wal").stat().st_size > 0
        result = run(source, staging)
    copy = staging / "one" / "memory.db"
    assert result == StageResult("ok", None, files=0, databases=1, skipped=0)
    assert rows(copy) == [*range(ROWS), 1000, 1001, 1002]
    with contextlib.closing(sqlite3.connect(copy)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (7,)
        assert conn.execute("PRAGMA quick_check").fetchone() == ("ok",)


def test_the_staged_copy_is_one_file(source: Path, staging: Path) -> None:
    db = source / "memory.db"
    make_db(db, wal=True)
    with live_writer(db):
        run(source, staging)
    assert sorted(p.name for p in (staging / "one").iterdir()) == ["memory.db"]
    with contextlib.closing(sqlite3.connect(staging / "one" / "memory.db")) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)  # a faithful copy
    assert sorted(p.name for p in (staging / "one").iterdir()) == ["memory.db"]


def test_a_crashed_wal_database_keeps_its_committed_rows(
    source: Path, staging: Path, tmp_path: Path
) -> None:
    """A -wal left by a process that died: the copy holds it, and the source isn't rolled
    forward (read-only)."""
    live = tmp_path / "live"
    live.mkdir()
    make_db(live / "memory.db", wal=True)
    with live_writer(live / "memory.db"):
        shutil.copyfile(live / "memory.db", source / "memory.db")
        shutil.copyfile(live / "memory.db-wal", source / "memory.db-wal")
    before = (source / "memory.db").read_bytes()
    assert run(source, staging).status == "ok"
    assert rows(staging / "one" / "memory.db") == [*range(ROWS), 1000, 1001, 1002]
    assert (source / "memory.db").read_bytes() == before


def test_a_live_database_is_read_without_changing_it(source: Path, staging: Path) -> None:
    db = source / "memory.db"
    make_db(db, wal=True)
    with live_writer(db):
        before = state(source) if sys.platform != "win32" else None
        main, wal = db.read_bytes(), (source / "memory.db-wal").read_bytes()
        stamps = (db.stat().st_mtime_ns, (source / "memory.db-wal").stat().st_mtime_ns)
        run(source, staging)
        assert db.read_bytes() == main
        assert (source / "memory.db-wal").read_bytes() == wal
        assert (db.stat().st_mtime_ns, (source / "memory.db-wal").stat().st_mtime_ns) == stamps
        assert {p.name for p in source.iterdir()} == {"memory.db", "memory.db-wal", "memory.db-shm"}
        if before is not None:  # -shm read-marks may change; Windows locks -shm against reads
            assert {k: v for k, v in state(source).items() if not k.endswith("-shm")} == {
                k: v for k, v in before.items() if not k.endswith("-shm")
            }


def test_an_idle_wal_database_keeps_its_bytes(source: Path, staging: Path) -> None:
    """Known limit (probed 2026-11-28): a read-only read of a WAL database with no -shm makes
    SQLite leave an empty -wal and a -shm beside it, which its next open makes anyway. The
    database file itself is untouched."""
    db = source / "memory.db"
    make_db(db, wal=True)
    before = (db.read_bytes(), db.stat().st_mtime_ns)
    assert run(source, staging).status == "ok"
    assert (db.read_bytes(), db.stat().st_mtime_ns) == before
    assert {p.name for p in source.iterdir()} <= {"memory.db", "memory.db-wal", "memory.db-shm"}
    wal = source / "memory.db-wal"
    assert not wal.exists() or wal.stat().st_size == 0


def test_a_rollback_journal_database_is_copied_unchanged(source: Path, staging: Path) -> None:
    db = source / "tasks.db"
    make_db(db, wal=False)
    before = state(source)
    assert run(source, staging) == StageResult("ok", None, files=0, databases=1, skipped=0)
    assert rows(staging / "one" / "tasks.db") == list(range(ROWS))
    assert state(source) == before


def test_companions_go_only_with_their_database(source: Path, staging: Path) -> None:
    make_db(source / "tasks.db", wal=False)
    (source / "tasks.db-journal").write_bytes(b"")  # an empty journal is not a hot one
    (source / "notes-journal").write_bytes(b"a text file")
    (source / "notes-wal").write_bytes(b"another")
    (source / "other.txt-shm").write_bytes(b"and another")
    result = run(source, staging)
    assert result.status == "ok"
    assert sorted(tree(staging / "one")) == [
        "notes-journal",
        "notes-wal",
        "other.txt-shm",
        "tasks.db",
    ]
    assert (result.files, result.databases) == (3, 1)


@pytest.mark.parametrize(
    "content",
    [
        SQLITE_HEADER,  # the header alone is not a database
        SQLITE_HEADER + bytes(range(256)) * 16,
    ],
)
def test_a_broken_database_fails_the_set(content: bytes, source: Path, staging: Path) -> None:
    (source / "a.txt").write_bytes(b"x")
    (source / "broken.db").write_bytes(content)
    result = run(source, staging)
    assert (result.status, result.error) == ("failed", "database-broken")
    assert not (staging / "one").exists()


def test_a_locked_database_fails_after_one_retry(source: Path, staging: Path) -> None:
    db = source / "tasks.db"
    make_db(db, wal=False)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    holder.execute("INSERT INTO t VALUES (1, '')")
    results: list[StageResult] = []
    worker = threading.Thread(
        target=lambda: results.append(run(source, staging, retry_after=0.05, lock_deadline=0.2)),
        daemon=True,
    )
    started = time.monotonic()
    worker.start()
    worker.join(timeout=10)
    elapsed = time.monotonic() - started
    holder.execute("ROLLBACK")
    holder.close()
    assert not worker.is_alive(), "stage hung on a locked database"
    [result] = results
    assert (result.status, result.error) == ("failed", "database-locked")
    assert elapsed >= 0.4  # two attempts of 0.2 s
    assert not (staging / "one").exists()


def test_a_lock_released_before_the_retry_is_copied(
    source: Path, staging: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pause before the retry releases the lock: no timing to race under load."""
    db = source / "tasks.db"
    make_db(db, wal=False)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    holder.execute("INSERT INTO t VALUES (5000, '')")
    pauses: list[float] = []

    def pause(seconds: float) -> None:
        pauses.append(seconds)
        holder.execute("ROLLBACK")

    monkeypatch.setattr("sysbackup.stage.time.sleep", pause)
    try:
        result = run(source, staging, retry_after=1.0, lock_deadline=0.1)
    finally:
        holder.close()
    assert pauses == [1.0]
    assert result.status == "ok", result
    assert rows(staging / "one" / "tasks.db") == list(range(ROWS))
    assert sorted(p.name for p in (staging / "one").iterdir()) == ["tasks.db"]


def test_an_unreadable_database_is_not_called_locked(
    source: Path, staging: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_db(source / "tasks.db", wal=False)
    real = sqlite3.connect

    def refuse(target: str | Path, **kwargs: Any) -> sqlite3.Connection:
        if "mode=ro" in str(target):
            raise sqlite3.OperationalError("unable to open database file")
        conn: sqlite3.Connection = real(target, **kwargs)
        return conn

    monkeypatch.setattr(sqlite3, "connect", refuse)
    result = run(source, staging, retry_after=0)
    assert (result.status, result.error) == ("failed", "database-unreadable")


# --- other files ---


def test_other_files_are_copied_byte_for_byte(source: Path, staging: Path) -> None:
    (source / "a.txt").write_text("hello", encoding="utf-8")
    (source / "bin").write_bytes(bytes(range(256)))
    (source / "a" / "b").mkdir(parents=True)
    (source / "a" / "b" / "c.txt").write_bytes(b"deep")
    (source / "empty").mkdir()
    (source / "zero").write_bytes(b"")
    (source / "short").write_bytes(SQLITE_HEADER[:15])
    (source / "near").write_bytes(SQLITE_HEADER[:15] + b"!" + b"rest")
    result = run(source, staging)
    assert result == StageResult("ok", None, files=6, databases=0, skipped=0)
    assert tree(staging / "one") == tree(source)
    assert (staging / "one" / "empty").is_dir()


def test_excludes_match_top_level_names_only(source: Path, staging: Path) -> None:
    (source / "transcripts").mkdir()
    (source / "transcripts" / "x.jsonl").write_bytes(b"x")
    (source / "a" / "transcripts").mkdir(parents=True)
    (source / "a" / "transcripts" / "y").write_bytes(b"y")
    (source / "backups").write_bytes(b"a file named like an exclude")
    result = run(source, staging, "transcripts", "backups")
    assert sorted(tree(staging / "one")) == ["a/transcripts/y"]
    assert result.files == 1


def test_staging_is_made_fresh_and_other_sets_stay(source: Path, staging: Path) -> None:
    (staging / "one").mkdir(parents=True)
    (staging / "one" / "old.txt").write_bytes(b"old")
    (staging / "other").mkdir()
    (staging / "other" / "keep.txt").write_bytes(b"keep")
    (source / "new.txt").write_bytes(b"new")
    run(source, staging)
    assert sorted(tree(staging / "one")) == ["new.txt"]
    assert (staging / "other" / "keep.txt").read_bytes() == b"keep"


def test_a_missing_folder_is_missing(tmp_path: Path, staging: Path) -> None:
    (staging / "one").mkdir(parents=True)
    result = run(tmp_path / "nowhere", staging)
    assert result == StageResult("missing", None, files=0, databases=0, skipped=0)
    assert not (staging / "one").exists()


def test_a_file_instead_of_a_folder_fails(tmp_path: Path, staging: Path) -> None:
    (tmp_path / "file").write_bytes(b"x")
    result = run(tmp_path / "file", staging)
    assert (result.status, result.error) == ("failed", "not-a-folder")


def test_a_file_that_cant_be_copied_fails_the_set(
    source: Path, staging: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (source / "a.txt").write_bytes(b"a")
    (source / "b.txt").write_bytes(b"b")

    def refuse(src: object, dst: object, **kwargs: object) -> None:
        raise PermissionError("no")

    monkeypatch.setattr(shutil, "copy2", refuse)
    result = run(source, staging)
    assert (result.status, result.error) == ("failed", "copy-failed")
    assert not (staging / "one").exists()


def test_a_file_gone_before_its_copy_is_skipped(
    source: Path, staging: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (source / "a.txt").write_bytes(b"a")
    (source / "gone.txt").write_bytes(b"g")
    real = shutil.copy2

    def vanish(src: str | os.PathLike[str], dst: str | os.PathLike[str], **kw: object) -> object:
        if Path(src).name == "gone.txt":
            raise FileNotFoundError(src)
        return real(src, dst)

    monkeypatch.setattr(shutil, "copy2", vanish)
    result = run(source, staging)
    assert result == StageResult("ok", None, files=1, databases=0, skipped=1)
    assert sorted(tree(staging / "one")) == ["a.txt"]


def test_a_failed_stage_with_a_database_cleans_up(source: Path, staging: Path) -> None:
    """The copy's connection is closed before the cleanup (Windows can't delete an open file)."""
    make_db(source / "a.db", wal=False)
    (source / "z.db").write_bytes(SQLITE_HEADER + b"garbage" * 100)
    result = run(source, staging)
    assert result.error == "database-broken"
    assert not (staging / "one").exists()


def symlink_or_skip(target: Path, link: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("no privilege to make symlinks")


def test_symlinks_inside_are_not_followed(source: Path, staging: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"s")
    symlink_or_skip(outside / "secret.txt", source / "file-link")
    symlink_or_skip(outside, source / "dir-link")
    (source / "a.txt").write_bytes(b"a")
    result = run(source, staging)
    assert sorted(tree(staging / "one")) == ["a.txt"]
    assert result.skipped == 2


def test_a_root_that_is_a_symlink_is_followed(source: Path, staging: Path, tmp_path: Path) -> None:
    """The user named that folder; only links inside it are skipped."""
    (source / "a.txt").write_bytes(b"a")
    symlink_or_skip(source, tmp_path / "link")
    assert run(tmp_path / "link", staging).status == "ok"
    assert sorted(tree(staging / "one")) == ["a.txt"]


def test_a_junction_inside_is_not_followed(source: Path, staging: Path, tmp_path: Path) -> None:
    if sys.platform != "win32":  # a platform check mypy understands, unlike skipif
        pytest.skip("junctions are Windows only")
    import _winapi

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"s")
    _winapi.CreateJunction(str(outside), str(source / "junction"))
    (source / "a.txt").write_bytes(b"a")
    result = run(source, staging)
    assert sorted(tree(staging / "one")) == ["a.txt"]
    assert result.skipped == 1


def test_a_read_only_file_can_be_staged_again(source: Path, staging: Path) -> None:
    """copy2 keeps the read-only bit, and Windows won't delete such a file without help."""
    (source / "ro.txt").write_bytes(b"r")
    (source / "ro.txt").chmod(0o444)
    try:
        assert run(source, staging).status == "ok"
        assert run(source, staging).status == "ok"
        assert tree(staging / "one") == {"ro.txt": b"r"}
    finally:
        (source / "ro.txt").chmod(0o644)


def test_a_staging_folder_that_cant_be_removed_fails_the_set(
    source: Path, staging: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (staging / "one").mkdir(parents=True)
    (source / "a.txt").write_bytes(b"a")

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("in use")

    monkeypatch.setattr(shutil, "rmtree", refuse)
    assert run(source, staging) == StageResult("failed", "copy-failed", 0, 0, 0)


def test_an_interrupted_stage_leaves_no_half_copy(
    source: Path, staging: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (source / "a.txt").write_bytes(b"a")
    (source / "b.txt").write_bytes(b"b")
    real = shutil.copy2

    def interrupt(src: str | os.PathLike[str], dst: str | os.PathLike[str], **kw: object) -> object:
        if Path(src).name == "b.txt":
            raise KeyboardInterrupt
        return real(src, dst)

    monkeypatch.setattr(shutil, "copy2", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(source, staging)
    assert not (staging / "one").exists()


def test_every_error_word_is_known() -> None:
    assert set(ERRORS) == {
        "not-a-folder",
        "database-locked",
        "database-broken",
        "database-unreadable",
        "copy-failed",
    }
