"""`forget`'s backup scrub (slice 6 cycle 11b): every backup loses the forgotten records by
uuid; one that can't be cleaned is removed."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core import forget_files
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.forget import RemovalSet, removal_set
from memjoin.core.forget_files import BackupScrub, LockLostError, scrub_backups
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 6, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
MARK = "zqxbackupmark"


class Lock:
    def __init__(self, lose_after: int | None = None) -> None:
        self.checks = 0
        self.refreshes = 0
        self.lose_after = lose_after

    def held(self) -> bool:
        self.checks += 1
        return self.lose_after is None or self.checks <= self.lose_after

    def refresh(self) -> None:
        self.refreshes += 1


@pytest.fixture
def live(tmp_path: Path) -> sqlite3.Connection:
    c = connect(tmp_path / "memory.db")
    migrate(c, packaged_migrations(), backup_dir=None, clock=CLOCK)
    return c


@pytest.fixture
def bdir(tmp_path: Path) -> Path:
    d = tmp_path / "backups"
    d.mkdir()
    return d


def copy(live: sqlite3.Connection, target: Path) -> Path:
    """A copy made the way rotation makes one: VACUUM INTO, then a plain rollback journal."""
    live.execute("VACUUM INTO ?", (str(target),))
    plain = sqlite3.connect(target)
    plain.execute("PRAGMA journal_mode = DELETE")
    plain.close()
    return target


def seed(live: sqlite3.Connection) -> tuple[RemovalSet, int, int]:
    """A fact chain holding the marker (text and excerpt), another fact, and a session whose
    summary is cleared; returns the removal set, the kept fact and the session."""
    s = (
        Sessions(live, CLOCK)
        .start("s1", cwd="/w", transcript_src=None, source=StartSource.STARTUP)
        .id
    )
    live.execute("UPDATE sessions SET summary = 'talked about tools' WHERE id = ?", (s,))
    mem = Memory(live, CLOCK, UTC)
    old = mem.add_fact(
        f"uses {MARK} daily",
        Category.TOOLING,
        confidence=0.9,
        provenance=Provenance(Source.STATED, session_id=s, excerpt=f"I use {MARK}"),
    ).fact
    new = mem.correct_fact(
        old.id, provenance=Provenance(Source.STATED), reason="typo", text=f"uses {MARK} a lot"
    )
    kept = mem.add_fact(
        "likes worked examples",
        Category.LEARNING,
        confidence=0.8,
        provenance=Provenance(Source.STATED),
    ).fact.id
    return removal_set(live, f"f{new.id}", transcripts=live_dir(live)), kept, s


def live_dir(live: sqlite3.Connection) -> Path:
    path = Path(live.execute("PRAGMA database_list").fetchone()[2])
    return path.parent / "transcripts"


def open_copy(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(path, autocommit=True)
    c.row_factory = sqlite3.Row
    return c


def run(rs: RemovalSet, bdir: Path, lock: Lock | None = None) -> BackupScrub:
    return scrub_backups(rs, backups=bdir, clock=CLOCK, lock=lock or Lock())


# --- cleaning ---


def test_every_copy_loses_the_records(live: sqlite3.Connection, bdir: Path) -> None:
    rs, kept, s = seed(live)
    names = ("memory-2026-11-05.db", "memory-v8-20261105T120000Z.db")
    for name in names:
        copy(live, bdir / name)
        assert MARK.encode() in (bdir / name).read_bytes()  # the test can see it
    result = run(rs, bdir)
    assert result == BackupScrub(cleaned=tuple(sorted(names)))
    for name in names:
        path = bdir / name
        assert MARK.encode() not in path.read_bytes()
        c = open_copy(path)
        assert [r[0] for r in c.execute("SELECT id FROM facts")] == [kept]
        marks = ",".join("?" * len(rs.uuids))
        assert (
            c.execute(
                f"SELECT count(*) FROM facts WHERE uuid IN ({marks})", sorted(rs.uuids)
            ).fetchone()[0]
            == 0
        )
        assert c.execute("SELECT summary FROM sessions WHERE id = ?", (s,)).fetchone()[0] is None
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        c.close()
        assert not path.with_name(name + "-wal").exists()
        assert not path.with_name(name + "-shm").exists()


def test_an_old_schema_copy(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    old = open_copy(bdir / "memory-v4-20261101T000000Z.db")
    migrate(old, packaged_migrations()[:4], backup_dir=None, clock=CLOCK)
    head = live.execute(
        "SELECT uuid, text FROM facts WHERE record_status = 'current' AND text LIKE ?",
        (f"%{MARK}%",),
    ).fetchone()
    old.execute(
        "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
        "VALUES (?, ?, 'tooling', 0.9, ?)",
        (head[0], head[1], format_instant(NOW)),
    )
    old.execute("PRAGMA journal_mode = DELETE")
    old.close()
    assert run(rs, bdir).cleaned == ("memory-v4-20261101T000000Z.db",)
    assert MARK.encode() not in (bdir / "memory-v4-20261101T000000Z.db").read_bytes()


def test_a_forgotten_session_in_a_copy(live: sqlite3.Connection, bdir: Path) -> None:
    _, _, s = seed(live)
    copy(live, bdir / "memory-2026-11-05.db")
    rs = removal_set(live, f"s{s}", transcripts=live_dir(live))
    run(rs, bdir)
    c = open_copy(bdir / "memory-2026-11-05.db")
    row = c.execute("SELECT summary, forgotten_at FROM sessions WHERE id = ?", (s,)).fetchone()
    assert tuple(row) == (None, format_instant(NOW))


def test_a_second_run(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-05.db")
    first = run(rs, bdir)
    assert run(rs, bdir) == first
    assert MARK.encode() not in (bdir / "memory-2026-11-05.db").read_bytes()


# --- what can't be cleaned is removed ---


def test_a_file_that_is_no_database(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    (bdir / "x.db").write_bytes(b"not sqlite at all " + MARK.encode())
    assert run(rs, bdir) == BackupScrub(deleted=("x.db",))
    assert not (bdir / "x.db").exists()


def test_unmigrated_files(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    (bdir / "empty.db").write_bytes(b"")
    plain = sqlite3.connect(bdir / "plain.db")
    plain.execute("CREATE TABLE notes (t TEXT)")
    plain.close()
    assert run(rs, bdir) == BackupScrub(deleted=("empty.db", "plain.db"))


def test_a_locked_copy_is_never_reported_clean(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-04.db")
    copy(live, bdir / "memory-2026-11-05.db")
    holder = sqlite3.connect(bdir / "memory-2026-11-04.db", autocommit=True)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        result = run(rs, bdir)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert result.cleaned == ("memory-2026-11-05.db",)
    assert "memory-2026-11-04.db" in result.deleted + result.failed


def test_a_removal_that_fails(
    live: sqlite3.Connection, bdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rs, _, _ = seed(live)
    bad = bdir / "x.db"
    bad.write_bytes(b"garbage")
    real = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == "x.db":
            raise PermissionError("in use")
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert run(rs, bdir) == BackupScrub(failed=("x.db",))


def test_a_copy_that_still_holds_a_record_is_removed(
    live: sqlite3.Connection, bdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-05.db")
    monkeypatch.setattr(forget_files, "delete", lambda *a, **k: None)
    assert run(rs, bdir) == BackupScrub(deleted=("memory-2026-11-05.db",))


def test_siblings_go_with_a_removed_file(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    (bdir / "bad.db").write_bytes(b"garbage")
    (bdir / "bad.db-journal").write_bytes(MARK.encode())
    run(rs, bdir)
    assert sorted(p.name for p in bdir.iterdir()) == []


def test_other_names_are_untouched(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    (bdir / ".lock").write_text("nonce")
    (bdir / "notes.txt").write_text(MARK)
    (bdir / "old.db").mkdir()
    assert run(rs, bdir) == BackupScrub()
    assert sorted(p.name for p in bdir.iterdir()) == [".lock", "notes.txt", "old.db"]


def test_rotation_leftovers_go(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    leftover = bdir / ".memory-2026-11-06.tmp"
    leftover.write_text(MARK)
    run(rs, bdir)
    assert not leftover.exists()


# --- the lock, and nothing to do ---


def test_a_lost_lock_stops_before_the_next_file(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-04.db")
    second = copy(live, bdir / "memory-2026-11-05.db")
    data = second.read_bytes()
    with pytest.raises(LockLostError, match="backup lock"):
        run(rs, bdir, Lock(lose_after=1))
    assert second.read_bytes() == data


def test_the_lock_is_refreshed_per_file(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-04.db")
    copy(live, bdir / "memory-2026-11-05.db")
    lock = Lock()
    run(rs, bdir, lock)
    assert lock.refreshes >= 2


def test_nothing_to_do(
    live: sqlite3.Connection, bdir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-05.db")
    assert run(rs, tmp_path / "none") == BackupScrub()
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("opened"))
    assert run(RemovalSet(), bdir) == BackupScrub()


# --- added after the case review ---


def test_no_journal_is_left_and_bytes_are_gone_after_close(
    live: sqlite3.Connection, bdir: Path
) -> None:
    rs, _, _ = seed(live)
    path = copy(live, bdir / "memory-2026-11-05.db")
    run(rs, bdir)
    assert sorted(p.name for p in bdir.iterdir()) == ["memory-2026-11-05.db"]
    assert MARK.encode() not in path.read_bytes()


def test_a_wal_mode_copy(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    path = bdir / "memory-v8-20261105T120000Z.db"
    live.execute("VACUUM INTO ?", (str(path),))
    hand = sqlite3.connect(path, autocommit=True)
    hand.execute("PRAGMA journal_mode = WAL")
    hand.execute("PRAGMA wal_autocheckpoint = 0")
    hand.execute("UPDATE facts SET keywords = ? WHERE text LIKE ?", (MARK, f"%{MARK}%"))
    wal = path.with_name(path.name + "-wal")
    # Keep the WAL on disk: copy both files while the writer is open, then let it go.
    data, wal_data = path.read_bytes(), wal.read_bytes()
    hand.close()
    path.write_bytes(data)
    wal.write_bytes(wal_data)
    assert MARK.encode() in wal_data
    assert run(rs, bdir).cleaned == (path.name,)
    assert MARK.encode() not in path.read_bytes()
    assert not wal.exists()
    assert not path.with_name(path.name + "-shm").exists()
    c = open_copy(path)
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"  # unchanged
    c.close()


def test_a_stale_journal_next_to_a_copy(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    path = copy(live, bdir / "memory-2026-11-05.db")
    journal = path.with_name(path.name + "-journal")
    journal.write_bytes(b"left by a crash " + MARK.encode())
    assert run(rs, bdir).cleaned == (path.name,)
    assert not journal.exists()
    assert MARK.encode() not in path.read_bytes()


def test_the_oldest_memjoin_schema_is_cleaned(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    head = live.execute(
        "SELECT uuid, text FROM facts WHERE record_status = 'current' AND text LIKE ?",
        (f"%{MARK}%",),
    ).fetchone()
    v1 = open_copy(bdir / "memory-v1.db")
    migrate(v1, packaged_migrations()[:1], backup_dir=None, clock=CLOCK)
    v1.execute(
        "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
        "VALUES (?, ?, 'tooling', 0.9, ?)",
        (head[0], head[1], format_instant(NOW)),
    )
    v1.execute("PRAGMA journal_mode = DELETE")
    v1.close()
    other = sqlite3.connect(bdir / "other.db")
    other.execute("CREATE TABLE notes (t TEXT)")
    other.execute("PRAGMA user_version = 3")
    other.close()
    assert run(rs, bdir) == BackupScrub(cleaned=("memory-v1.db",), deleted=("other.db",))


@pytest.mark.parametrize("failure", ["scrub", "delete"])
def test_a_failed_step_removes_the_copy(
    live: sqlite3.Connection, bdir: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from memjoin.core.errors import StorageError

    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-05.db")
    if failure == "scrub":
        monkeypatch.setattr(forget_files, "scrub_file", lambda conn: False)
    else:

        def boom(*_: object, **__: object) -> None:
            raise StorageError("broken")

        monkeypatch.setattr(forget_files, "delete", boom)
    assert run(rs, bdir) == BackupScrub(deleted=("memory-2026-11-05.db",))


def test_a_symlink_is_skipped(live: sqlite3.Connection, bdir: Path, tmp_path: Path) -> None:
    rs, _, _ = seed(live)
    target = copy(live, tmp_path / "elsewhere.db")
    data = target.read_bytes()
    try:
        (bdir / "link.db").symlink_to(target)
    except OSError:
        pytest.skip("symlinks need extra rights here")
    assert run(rs, bdir) == BackupScrub()
    assert target.read_bytes() == data


def test_rotation_leftover_journals_go_and_other_tmp_files_stay(
    live: sqlite3.Connection, bdir: Path
) -> None:
    rs, _, _ = seed(live)
    (bdir / ".memory-2026-11-06.tmp-journal").write_text(MARK)
    (bdir / "mine.tmp").write_text("keep")
    run(rs, bdir)
    assert sorted(p.name for p in bdir.iterdir()) == ["mine.tmp"]


def test_a_lost_lock_changes_nothing_more(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-04.db")
    copy(live, bdir / "memory-2026-11-05.db")
    (bdir / ".memory-2026-11-06.tmp").write_text(MARK)
    with pytest.raises(LockLostError):
        run(rs, bdir, Lock(lose_after=1))
    assert (bdir / ".memory-2026-11-06.tmp").exists()


def test_files_go_in_name_order_with_one_refresh_each(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    for name in ("memory-2026-11-05.db", "memory-2026-11-04.db", "a.db"):
        copy(live, bdir / name)
    lock = Lock()
    result = run(rs, bdir, lock)
    assert result.cleaned == ("a.db", "memory-2026-11-04.db", "memory-2026-11-05.db")
    assert lock.refreshes == 3


def test_a_second_run_has_nothing_left_to_remove(live: sqlite3.Connection, bdir: Path) -> None:
    rs, _, _ = seed(live)
    copy(live, bdir / "memory-2026-11-05.db")
    (bdir / "x.db").write_bytes(b"garbage")
    run(rs, bdir)
    assert run(rs, bdir) == BackupScrub(cleaned=("memory-2026-11-05.db",))


def test_an_empty_set_leaves_leftovers_alone(live: sqlite3.Connection, bdir: Path) -> None:
    leftover = bdir / ".memory-2026-11-06.tmp"
    leftover.write_text("x")
    assert run(RemovalSet(), bdir) == BackupScrub()
    assert leftover.exists()  # an empty forget opens and removes nothing


def test_a_sibling_that_stays_is_never_clean(
    live: sqlite3.Connection, bdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rs, _, _ = seed(live)
    path = copy(live, bdir / "memory-2026-11-05.db")
    path.with_name(path.name + "-wal").write_bytes(MARK.encode())
    real = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith("-wal"):
            raise PermissionError("in use")
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    result = run(rs, bdir)
    assert result.cleaned == ()
    assert result.failed == ("memory-2026-11-05.db",)


def test_a_leftover_that_stays_is_reported(
    live: sqlite3.Connection, bdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rs, _, _ = seed(live)
    (bdir / ".memory-2026-11-06.tmp").write_text(MARK)
    real = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".tmp"):
            raise PermissionError("in use")
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert run(rs, bdir) == BackupScrub(failed=(".memory-2026-11-06.tmp",))


@pytest.mark.parametrize(
    "name", ["memory-v14-20261113T100000Z.db.tmp", "memory-v14-20261113T100000Z-1.db.tmp-wal"]
)
def test_a_killed_pre_migration_copy_goes(live: sqlite3.Connection, bdir: Path, name: str) -> None:
    """Wave 2, A1.R3: a hook killed mid-backup leaves `memory-vN-….db.tmp`, a full copy that
    `forget` neither cleaned nor removed."""
    rs, _, _ = seed(live)
    (bdir / name).write_text(MARK)
    (bdir / "memory-v14-notes.tmp").write_text("keep")  # not a backup's temp copy
    run(rs, bdir)
    assert sorted(p.name for p in bdir.iterdir()) == ["memory-v14-notes.tmp"]
