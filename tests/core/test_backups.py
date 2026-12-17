import os
import sqlite3
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.backups import STALE_AFTER_S, BackupBusyError, backup_lock, keep, rotate
from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.db import connect
from memjoin.core.errors import StorageError

NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
CPH = local_zone("Europe/Copenhagen")


def days(start: date, n: int, step: int = 1) -> list[date]:
    return [start + timedelta(days=i * step) for i in range(n)]


# keep() --------------------------------------------------------------------------------------


def test_keep_nothing() -> None:
    assert keep([]) == set()


def test_keep_few_keeps_all() -> None:
    d = days(date(2026, 11, 1), 3)
    assert keep(d) == set(d)


def test_keep_ten_days_keeps_the_newest_seven_plus_each_weeks_newest() -> None:
    d = days(date(2026, 10, 27), 10)  # Tue 27 Oct .. Thu 5 Nov
    kept = keep(d)
    assert set(d[-7:]) <= kept
    # the week of 26 Oct (W44) has its newest copy on Sun 1 Nov, already among the 7
    assert kept == set(d[-7:])


def test_keep_sixty_days_reaches_back_four_weeks() -> None:
    d = days(date(2026, 9, 7), 60)  # Mon 7 Sep .. Thu 5 Nov
    kept = keep(d)
    assert set(d[-7:]) <= kept
    weekly = kept - set(d[-7:])
    assert all(x.isoweekday() == 7 for x in weekly)  # each older week's newest is its Sunday
    assert len(kept) <= 11
    assert min(kept) >= date(2026, 10, 12)  # within the 4th-newest week (W42)


def test_keep_with_gaps_picks_each_weeks_newest() -> None:
    d = days(date(2026, 9, 1), 22, step=3)
    kept = keep(d)
    weeks = {x.isocalendar()[:2] for x in d}
    newest_weeks = sorted(weeks)[-4:]
    for week in newest_weeks:
        assert max(x for x in d if x.isocalendar()[:2] == week) in kept


def test_keep_across_an_iso_year_boundary() -> None:
    # 2026-12-28 .. 2027-01-03 is one ISO week (2026-W53)
    d = [date(2026, 12, 28), date(2026, 12, 31), date(2027, 1, 3), *days(date(2027, 1, 4), 10)]
    kept = keep(d)
    assert date(2027, 1, 3) in kept
    assert date(2026, 12, 31) not in kept


def test_keep_ignores_duplicates() -> None:
    d = [date(2026, 11, 1), date(2026, 11, 1)]
    assert keep(d) == {date(2026, 11, 1)}


# rotate() ------------------------------------------------------------------------------------


def make_db(tmp_path: Path) -> tuple[sqlite3.Connection, Path]:
    path = tmp_path / "memory.db"
    conn = connect(path)
    conn.execute("PRAGMA user_version = 7")
    conn.execute("CREATE TABLE facts (id INTEGER PRIMARY KEY, text TEXT) STRICT")
    conn.execute("INSERT INTO facts (text) VALUES ('likes R')")
    return conn, path


def set_mtime(path: Path, at: float) -> None:
    os.utime(path, (at, at))


def db_mtime(path: Path, at: float) -> None:
    for p in (path, path.with_name(path.name + "-wal")):
        if p.exists():
            set_mtime(p, at)


def test_first_copy_is_made_and_complete(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    result = rotate(conn, tmp_path / "backups", clock=FixedClock(NOW), zone=CPH)
    assert result.status == "made"
    assert result.path == tmp_path / "backups" / "memory-2026-11-05.db"
    copy = sqlite3.connect(result.path)
    try:
        assert copy.execute("SELECT text FROM facts").fetchall() == [("likes R",)]
        assert copy.execute("PRAGMA user_version").fetchone() == (7,)
        assert copy.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert copy.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        copy.execute("INSERT INTO facts (text) VALUES ('x')")
        copy.commit()
    finally:
        copy.close()
    assert not result.path.with_name(result.path.name + "-wal").exists()
    assert sorted(p.name for p in (tmp_path / "backups").iterdir()) == ["memory-2026-11-05.db"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_copy_is_private(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    result = rotate(conn, tmp_path / "backups", clock=FixedClock(NOW), zone=CPH)
    assert result.path is not None
    assert result.path.stat().st_mode & 0o777 == 0o600


def test_name_uses_the_local_date(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    late = datetime(2026, 11, 5, 23, 30, tzinfo=UTC)
    result = rotate(conn, tmp_path / "b", clock=FixedClock(late), zone=CPH)
    assert result.path is not None
    assert result.path.name == "memory-2026-11-06.db"


def test_name_around_the_dst_change(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    # Copenhagen leaves summer time on 2026-10-25 at 01:00 UTC
    before = rotate(
        conn, tmp_path / "a", clock=FixedClock(datetime(2026, 10, 24, 22, 30, tzinfo=UTC)), zone=CPH
    )
    after = rotate(
        conn, tmp_path / "b", clock=FixedClock(datetime(2026, 10, 25, 22, 30, tzinfo=UTC)), zone=CPH
    )
    assert before.path is not None
    assert before.path.name == "memory-2026-10-25.db"
    assert after.path is not None
    assert after.path.name == "memory-2026-10-25.db"


def test_second_call_the_same_day_exists(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    rotate(conn, tmp_path / "b", clock=FixedClock(NOW), zone=CPH)
    conn.execute("INSERT INTO facts (text) VALUES ('later')")  # waits for the next day
    again = rotate(conn, tmp_path / "b", clock=FixedClock(NOW + timedelta(hours=3)), zone=CPH)
    assert (again.status, again.path) == ("exists", None)
    assert len(list((tmp_path / "b").iterdir())) == 1


def test_next_day_unchanged_or_changed(tmp_path: Path) -> None:
    conn, path = make_db(tmp_path)
    first = rotate(conn, tmp_path / "b", clock=FixedClock(NOW), zone=CPH)
    assert first.path is not None
    base = time.time()
    db_mtime(path, base - 100)
    set_mtime(first.path, base)
    tomorrow = FixedClock(NOW + timedelta(days=1))
    assert rotate(conn, tmp_path / "b", clock=tomorrow, zone=CPH).status == "unchanged"
    conn.execute("INSERT INTO facts (text) VALUES ('new')")
    db_mtime(path, base + 100)
    assert rotate(conn, tmp_path / "b", clock=tomorrow, zone=CPH).status == "made"


def test_a_write_only_in_the_wal_counts_as_a_change(tmp_path: Path) -> None:
    conn, path = make_db(tmp_path)
    first = rotate(conn, tmp_path / "b", clock=FixedClock(NOW), zone=CPH)
    assert first.path is not None
    base = time.time()
    set_mtime(first.path, base)
    conn.execute("INSERT INTO facts (text) VALUES ('wal only')")
    set_mtime(path, base - 100)
    wal = path.with_name(path.name + "-wal")
    assert wal.exists()
    set_mtime(wal, base + 100)
    result = rotate(conn, tmp_path / "b", clock=FixedClock(NOW + timedelta(days=1)), zone=CPH)
    assert result.status == "made"


def test_prune_touches_only_rotating_copies(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    b = tmp_path / "b"
    b.mkdir()
    old = days(date(2026, 10, 1), 15)
    for d in old:
        (b / f"memory-{d.isoformat()}.db").write_bytes(b"x")
    others = [
        "memory-v3-20260901T120000Z.db",
        "notes.txt",
        "memory-2026-13-45.db",
        ".memory-2026-11-01.tmp",
    ]
    for name in others:
        (b / name).write_bytes(b"x")
    for p in b.iterdir():
        set_mtime(p, time.time() - 10_000)
    result = rotate(conn, b, clock=FixedClock(NOW), zone=CPH)
    assert result.status == "made"
    kept = keep([*old, date(2026, 11, 5)])
    expected = sorted(f"memory-{d.isoformat()}.db" for d in old if d not in kept)
    assert list(result.pruned) == expected
    assert expected
    names = {p.name for p in b.iterdir()}
    assert {"memory-v3-20260901T120000Z.db", "notes.txt", "memory-2026-13-45.db"} <= names
    assert not names & set(expected)


def test_a_copy_that_cannot_be_removed_is_left_for_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn, _ = make_db(tmp_path)
    b = tmp_path / "b"
    b.mkdir()
    for d in days(date(2026, 10, 1), 15):
        (b / f"memory-{d.isoformat()}.db").write_bytes(b"x")
        set_mtime(b / f"memory-{d.isoformat()}.db", time.time() - 10_000)
    real = Path.unlink
    locked = b / "memory-2026-10-01.db"

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self == locked:
            raise PermissionError("in use")
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    result = rotate(conn, b, clock=FixedClock(NOW), zone=CPH)
    assert locked.name not in result.pruned
    assert locked.exists()
    assert result.pruned == tuple(sorted(result.pruned))


def test_a_future_dated_copy_counts_as_the_newest(tmp_path: Path) -> None:
    conn, path = make_db(tmp_path)
    b = tmp_path / "b"
    b.mkdir()
    future = b / "memory-2026-12-24.db"
    future.write_bytes(b"x")
    set_mtime(future, time.time() - 10_000)
    db_mtime(path, time.time())
    result = rotate(conn, b, clock=FixedClock(NOW), zone=CPH)
    assert result.status == "made"
    assert future.exists()


def test_a_stale_temp_file_is_replaced(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    b = tmp_path / "b"
    b.mkdir()
    (b / ".memory-2026-11-05.tmp").write_bytes(b"half")
    result = rotate(conn, b, clock=FixedClock(NOW), zone=CPH)
    assert result.status == "made"
    assert sorted(p.name for p in b.iterdir()) == ["memory-2026-11-05.db"]


def test_backup_dir_is_created(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    assert rotate(conn, tmp_path / "x" / "b", clock=FixedClock(NOW), zone=CPH).status == "made"


def test_in_memory_has_no_file() -> None:
    conn = connect(":memory:")
    result = rotate(conn, Path("unused"), clock=FixedClock(NOW), zone=CPH)
    assert result.status == "no-file"


def test_open_transaction_is_refused(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    conn.execute("BEGIN")
    with pytest.raises(StorageError, match="transaction"):
        rotate(conn, tmp_path / "b", clock=FixedClock(NOW), zone=CPH)
    conn.execute("ROLLBACK")
    assert not (tmp_path / "b" / "memory-2026-11-05.db").exists()


def test_a_failed_copy_leaves_no_target_or_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn, _ = make_db(tmp_path)
    b = tmp_path / "b"

    def boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        rotate(conn, b, clock=FixedClock(NOW), zone=CPH)
    assert [p.name for p in b.iterdir()] == []


# the lock ------------------------------------------------------------------------------------


def test_a_held_lock_makes_rotate_busy(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    b = tmp_path / "b"
    with backup_lock(b):
        assert rotate(conn, b, clock=FixedClock(NOW), zone=CPH).status == "busy"
    assert sorted(p.name for p in b.iterdir()) == []
    assert rotate(conn, b, clock=FixedClock(NOW), zone=CPH).status == "made"
    assert not (b / ".lock").exists()


def test_a_second_holder_is_refused(tmp_path: Path) -> None:
    with backup_lock(tmp_path), pytest.raises(BackupBusyError), backup_lock(tmp_path):
        pass


def test_a_stale_lock_is_taken_over(tmp_path: Path) -> None:
    conn, _ = make_db(tmp_path)
    b = tmp_path / "b"
    b.mkdir()
    (b / ".lock").write_text("123 old", encoding="utf-8")
    set_mtime(b / ".lock", time.time() - STALE_AFTER_S - 60)
    assert rotate(conn, b, clock=FixedClock(NOW), zone=CPH).status == "made"
    assert not (b / ".lock").exists()
    assert sorted(p.name for p in b.iterdir()) == ["memory-2026-11-05.db"]


def test_a_refreshed_lock_is_not_stale(tmp_path: Path) -> None:
    with backup_lock(tmp_path) as lock:
        set_mtime(tmp_path / ".lock", time.time() - STALE_AFTER_S - 60)
        lock.refresh()
        with pytest.raises(BackupBusyError), backup_lock(tmp_path):
            pass


def test_a_stale_lock_that_vanishes_during_takeover_means_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".lock").write_text("1 old", encoding="utf-8")
    set_mtime(tmp_path / ".lock", time.time() - STALE_AFTER_S - 60)

    def lost(src: object, dst: object) -> None:
        raise FileNotFoundError("taken by another process")

    monkeypatch.setattr(Path, "rename", lost)
    with pytest.raises(BackupBusyError), backup_lock(tmp_path):
        pass


def test_the_lock_is_released_when_the_body_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), backup_lock(tmp_path):
        raise RuntimeError("x")
    assert not (tmp_path / ".lock").exists()


def test_a_taken_over_lock_is_not_removed_by_the_old_holder(tmp_path: Path) -> None:
    with backup_lock(tmp_path) as lock:
        set_mtime(tmp_path / ".lock", time.time() - STALE_AFTER_S - 60)  # forgot to refresh
        with backup_lock(tmp_path) as newer:
            assert not lock.held()
            assert newer.held()
            (tmp_path / ".lock").write_text("other 1 2", encoding="utf-8")  # a third holder
        assert (tmp_path / ".lock").exists()  # the second holder's release left it alone
    assert (tmp_path / ".lock").read_text(encoding="utf-8") == "other 1 2"


@pytest.mark.parametrize("times", [1, 10_000])
def test_a_lock_file_that_is_just_going(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: int
) -> None:
    """Windows answers "permission denied" while its holder deletes it. One that stays so is a
    real problem, and said."""
    real = os.open
    refused: list[Path] = []

    def refuse(path: Path, flags: int, mode: int = 0o777) -> int:
        if len(refused) < times:
            refused.append(path)
            raise PermissionError(13, "Permission denied")
        return real(path, flags, mode)

    monkeypatch.setattr("memjoin.core.backups.sys.platform", "win32")
    monkeypatch.setattr("memjoin.core.backups.os.open", refuse)
    if times == 1:
        with backup_lock(tmp_path) as lock:
            assert lock.held()
        return
    with pytest.raises(PermissionError), backup_lock(tmp_path):
        pass


@pytest.mark.parametrize("times", [1, 10_000])
def test_a_held_lock_file_that_is_just_going(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: int
) -> None:
    """The same one step later. A refusal that stays is no "busy", which callers pass over."""
    (tmp_path / ".lock").write_text("other 1 1\n", encoding="utf-8")
    real, refused = Path.stat, list[Path]()

    def refuse(path: Path, **options: bool) -> os.stat_result:
        if path.name == ".lock" and len(refused) < times:
            refused.append(path)
            raise PermissionError(13, "Permission denied")
        return real(path, **options)

    monkeypatch.setattr("memjoin.core.backups.sys.platform", "win32")
    monkeypatch.setattr(Path, "stat", refuse)
    expected = BackupBusyError if times == 1 else PermissionError
    with pytest.raises(expected), backup_lock(tmp_path):
        pass
