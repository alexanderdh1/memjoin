import contextlib
import os
import sqlite3
import stat
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.errors import MigrationError, SchemaTooNewError, StorageError
from memjoin.core.migrate import (
    Migration,
    MigrationResult,
    _apply,
    _backup,
    load_migrations,
    migrate,
    packaged_migrations,
    schema_version,
)

A = "CREATE TABLE a (id INTEGER PRIMARY KEY) STRICT;"
B = "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER NOT NULL REFERENCES a(id)) STRICT;"
M1 = Migration(1, "a", A)
M2 = Migration(2, "b", B)
NOON = datetime(2026, 11, 1, 12, 0, 0, tzinfo=UTC)


def write(directory: Path, names: dict[str, str]) -> Path:
    directory.mkdir(exist_ok=True)
    for name, sql in names.items():
        (directory / name).write_text(sql, encoding="utf-8")
    return directory


def tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")
    return {r[0] for r in rows}


def clock() -> FixedClock:
    return FixedClock(NOON)


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    return connect(tmp_path / "memory.db")


# --- load_migrations ---


def test_load_sorted_and_ignores_other_files(tmp_path: Path) -> None:
    d = write(
        tmp_path / "m",
        {"0002_b.sql": B, "0001_a.sql": A, "__init__.py": "", "README.txt": "x"},
    )
    assert load_migrations(d) == [M1, M2]


def test_load_empty_dir(tmp_path: Path) -> None:
    assert load_migrations(write(tmp_path / "m", {})) == []


@pytest.mark.parametrize(
    "names",
    [
        ["0001_a.sql", "0003_c.sql"],  # gap
        ["0002_b.sql"],  # doesn't start at 1
        ["0000_x.sql", "0001_a.sql"],  # version 0
        ["0001_a.sql", "0001_b.sql"],  # duplicate
        ["1_a.sql"],
        ["00001_a.sql"],
        ["0001-a.sql"],
        ["0001_A.sql"],
        ["0001.sql"],
    ],
)
def test_load_rejects_bad_sets(tmp_path: Path, names: list[str]) -> None:
    d = write(tmp_path / "m", dict.fromkeys(names, A))
    with pytest.raises(MigrationError):
        load_migrations(d)


def test_load_rejects_directory_named_like_a_migration(tmp_path: Path) -> None:
    d = write(tmp_path / "m", {"0001_a.sql": A})
    (d / "0002_b.sql").mkdir()
    with pytest.raises(MigrationError, match=r"0002_b\.sql"):
        load_migrations(d)


def test_load_rejects_non_utf8(tmp_path: Path) -> None:
    d = tmp_path / "m"
    d.mkdir()
    (d / "0001_a.sql").write_bytes(b"CREATE TABLE \xff")
    with pytest.raises(MigrationError, match=r"0001_a\.sql"):
        load_migrations(d)


def test_packaged_migrations_load() -> None:
    migrations = load_migrations(files("memjoin.core.migrations"))
    assert [m.version for m in migrations] == list(range(1, len(migrations) + 1))


# --- migrate ---


def test_migrate_empty_db_to_latest(db: sqlite3.Connection, tmp_path: Path) -> None:
    result = migrate(db, [M1, M2], backup_dir=tmp_path / "backups", clock=clock())
    assert result == MigrationResult(0, 2, None)
    assert schema_version(db) == 2
    assert {"a", "b"} <= tables(db)
    assert not (tmp_path / "backups").exists()  # v0 is empty: nothing to back up


def test_migrate_empty_list_on_empty_db(db: sqlite3.Connection) -> None:
    assert migrate(db, [], backup_dir=None, clock=clock()) == MigrationResult(0, 0, None)


def test_migrate_at_latest_is_a_no_op(db: sqlite3.Connection, tmp_path: Path) -> None:
    migrate(db, [M1, M2], backup_dir=None, clock=clock())
    result = migrate(db, [M1, M2], backup_dir=tmp_path / "backups", clock=clock())
    assert result == MigrationResult(2, 2, None)
    assert not (tmp_path / "backups").exists()


def test_backup_before_migrating(db: sqlite3.Connection, tmp_path: Path) -> None:
    migrate(db, [M1], backup_dir=None, clock=clock())
    backups = tmp_path / "backups"
    result = migrate(db, [M1, M2], backup_dir=backups, clock=clock())
    assert result == MigrationResult(1, 2, backups / "memory-v1-20261101T120000Z.db")
    assert sorted(p.name for p in backups.iterdir()) == ["memory-v1-20261101T120000Z.db"]
    copy = connect(backups / "memory-v1-20261101T120000Z.db")
    assert schema_version(copy) == 1
    assert "a" in tables(copy)
    assert "b" not in tables(copy)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_a_backup_only_the_user_can_read(db: sqlite3.Connection, tmp_path: Path) -> None:
    """Wave 2, A1.14: it holds the whole memory, but was made with the umask (0o644)."""
    migrate(db, [M1], backup_dir=None, clock=clock())
    old = os.umask(0o022)
    try:
        result = migrate(db, [M1, M2], backup_dir=tmp_path / "backups", clock=clock())
    finally:
        os.umask(old)
    assert result.backup is not None
    assert stat.S_IMODE(result.backup.stat().st_mode) == 0o600


def test_one_backup_per_run_for_several_migrations(db: sqlite3.Connection, tmp_path: Path) -> None:
    m3 = Migration(3, "c", "CREATE TABLE c (id INTEGER PRIMARY KEY) STRICT;")
    migrate(db, [M1], backup_dir=None, clock=clock())
    backups = tmp_path / "backups"
    migrate(db, [M1, M2, m3], backup_dir=backups, clock=clock())
    assert [p.name for p in backups.iterdir()] == ["memory-v1-20261101T120000Z.db"]


def test_backup_never_overwrites(db: sqlite3.Connection, tmp_path: Path) -> None:
    backups = tmp_path / "backups"
    backups.mkdir()
    (backups / "memory-v1-20261101T120000Z.db").write_bytes(b"older backup")
    migrate(db, [M1], backup_dir=None, clock=clock())
    result = migrate(db, [M1, M2], backup_dir=backups, clock=clock())
    assert result.backup == backups / "memory-v1-20261101T120000Z-1.db"
    assert (backups / "memory-v1-20261101T120000Z.db").read_bytes() == b"older backup"


def test_no_backup_without_backup_dir(db: sqlite3.Connection) -> None:
    migrate(db, [M1], backup_dir=None, clock=clock())
    assert migrate(db, [M1, M2], backup_dir=None, clock=clock()) == MigrationResult(1, 2, None)


def test_db_newer_than_code_is_refused(db: sqlite3.Connection, tmp_path: Path) -> None:
    db.execute("PRAGMA user_version = 3")
    with pytest.raises(SchemaTooNewError) as err:
        migrate(db, [M1, M2], backup_dir=tmp_path / "backups", clock=clock())
    assert (err.value.db_version, err.value.code_version) == (3, 2)
    assert "v3" in str(err.value)
    assert "v2" in str(err.value)
    assert isinstance(err.value, StorageError)
    assert schema_version(db) == 3
    assert not (tmp_path / "backups").exists()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "CREAT TABLE b (id INTEGER PRIMARY KEY) STRICT;",  # first statement
        "CREATE TABLE b (id INTEGER PRIMARY KEY) STRICT; INSERT INTO nope VALUES (1);",  # later
    ],
)
def test_failed_migration_rolls_back_whole_file(db: sqlite3.Connection, bad_sql: str) -> None:
    with pytest.raises(MigrationError, match="0002_b"):
        migrate(db, [M1, Migration(2, "b", bad_sql)], backup_dir=None, clock=clock())
    assert schema_version(db) == 1
    assert "a" in tables(db)
    assert "b" not in tables(db)
    assert db.in_transaction is False


def test_rerun_after_fix_resumes(db: sqlite3.Connection) -> None:
    with pytest.raises(MigrationError):
        migrate(db, [M1, Migration(2, "b", "CREAT oops;")], backup_dir=None, clock=clock())
    assert migrate(db, [M1, M2], backup_dir=None, clock=clock()) == MigrationResult(1, 2, None)


def test_tables_at_version_zero_fail_clearly(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE a (id INTEGER PRIMARY KEY) STRICT")  # hand-made, unversioned
    with pytest.raises(MigrationError, match="0001_a"):
        migrate(db, [M1], backup_dir=None, clock=clock())
    assert schema_version(db) == 0


def test_migrate_validates_the_list(db: sqlite3.Connection) -> None:
    with pytest.raises(MigrationError):
        migrate(db, [M2], backup_dir=None, clock=clock())
    with pytest.raises(MigrationError):
        migrate(db, [M2, M1], backup_dir=None, clock=clock())
    assert schema_version(db) == 0


def test_apply_skips_what_another_connection_applied(tmp_path: Path) -> None:
    a, b = connect(tmp_path / "memory.db"), connect(tmp_path / "memory.db")
    migrate(b, [M1, M2], backup_dir=None, clock=clock())
    assert _apply(a, M1) is False
    assert _apply(a, M2) is False
    assert schema_version(a) == 2
    assert a.in_transaction is False


def test_apply_runs_the_next_migration(db: sqlite3.Connection) -> None:
    assert _apply(db, M1) is True
    assert schema_version(db) == 1


def test_apply_refuses_to_skip_a_version(db: sqlite3.Connection) -> None:
    with pytest.raises(MigrationError, match=r"0002_b\.sql can't follow schema v0"):
        _apply(db, M2)
    assert schema_version(db) == 0
    assert db.in_transaction is False


def test_failed_backup_leaves_no_file(tmp_path: Path) -> None:
    source = connect(tmp_path / "memory.db")
    source.close()
    backups = tmp_path / "backups"
    with pytest.raises(sqlite3.ProgrammingError):
        _backup(source, backups, 1, clock())
    assert list(backups.iterdir()) == []


def test_a_backup_is_written_under_a_temporary_name_then_renamed(
    db: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2, 0.11: any hook now migrates, and a hook killed at its timeout mid-copy left a
    partial `.db` that passed for a good backup. The copy happens under `.db.tmp`."""
    migrate(db, [M1], backup_dir=None, clock=clock())
    backups = tmp_path / "backups"
    seen: list[list[str]] = []
    real = Path.replace

    def watch(self: Path, target: Path) -> Path:
        seen.append(sorted(p.name for p in backups.iterdir()))  # the copy, before the rename
        return real(self, target)

    monkeypatch.setattr(Path, "replace", watch)
    result = migrate(db, [M1, M2], backup_dir=backups, clock=clock())
    assert seen == [["memory-v1-20261101T120000Z.db.tmp"]]
    assert result.backup == backups / "memory-v1-20261101T120000Z.db"
    assert sorted(p.name for p in backups.iterdir()) == ["memory-v1-20261101T120000Z.db"]


def test_a_leftover_temporary_copy_is_not_reused(db: sqlite3.Connection, tmp_path: Path) -> None:
    backups = tmp_path / "backups"
    backups.mkdir()
    (backups / "memory-v1-20261101T120000Z.db.tmp").write_bytes(b"killed half way")
    migrate(db, [M1], backup_dir=None, clock=clock())
    result = migrate(db, [M1, M2], backup_dir=backups, clock=clock())
    assert result.backup == backups / "memory-v1-20261101T120000Z-1.db"
    assert (backups / "memory-v1-20261101T120000Z.db.tmp").read_bytes() == b"killed half way"


def test_second_process_finds_nothing_to_do(tmp_path: Path) -> None:
    a, b = connect(tmp_path / "memory.db"), connect(tmp_path / "memory.db")
    migrate(b, [M1, M2], backup_dir=None, clock=clock())
    assert migrate(a, [M1, M2], backup_dir=None, clock=clock()) == MigrationResult(2, 2, None)


def test_locked_database_propagates(tmp_path: Path) -> None:
    holder = connect(tmp_path / "memory.db")
    holder.execute("BEGIN EXCLUSIVE")
    a = connect(tmp_path / "memory.db", busy_timeout_ms=50)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        migrate(a, [M1], backup_dir=None, clock=clock())
    assert a.in_transaction is False
    holder.execute("ROLLBACK")
    assert schema_version(a) == 0


def test_foreign_keys_enforced_on_migrated_db(db: sqlite3.Connection) -> None:
    migrate(db, [M1, M2], backup_dir=None, clock=clock())
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO b (a_id) VALUES (99)")


# --- a rebuild never fires foreign-key actions (wave 2, A1.12) ---

PARENT = Migration(
    1,
    "parent",
    "CREATE TABLE p (id INTEGER PRIMARY KEY, t TEXT) STRICT;"
    "CREATE TABLE kids (p_id INTEGER PRIMARY KEY REFERENCES p (id) ON DELETE CASCADE) STRICT;"
    "CREATE TABLE refs (id INTEGER PRIMARY KEY,"
    " p_id INTEGER REFERENCES p (id) ON DELETE SET NULL) STRICT;"
    "CREATE TABLE holds (id INTEGER PRIMARY KEY,"
    " p_id INTEGER NOT NULL REFERENCES p (id) ON DELETE RESTRICT) STRICT;"
    "INSERT INTO p VALUES (1, 'x'), (2, 'y'); INSERT INTO kids VALUES (1), (2);"
    "INSERT INTO refs VALUES (1, 1), (2, 2); INSERT INTO holds VALUES (1, 2);",
)
REBUILD = Migration(
    2,
    "rebuild",
    "CREATE TABLE p_new (id INTEGER PRIMARY KEY, t TEXT, extra TEXT) STRICT;"
    "INSERT INTO p_new (id, t) SELECT id, t FROM p;"
    "DROP TABLE p; ALTER TABLE p_new RENAME TO p;",
)


def test_rebuilding_a_parent_table_keeps_its_children(db: sqlite3.Connection) -> None:
    """DROP TABLE's implicit delete ran ON DELETE CASCADE / SET NULL, even with deferred
    checks: the next `tasks` rebuild would have emptied task_predictions and task_sizes."""
    migrate(db, [PARENT, REBUILD], backup_dir=None, clock=clock())
    assert [r[0] for r in db.execute("SELECT p_id FROM kids ORDER BY p_id")] == [1, 2]
    assert [tuple(r) for r in db.execute("SELECT id, p_id FROM refs ORDER BY id")] == [
        (1, 1),
        (2, 2),
    ]
    assert [tuple(r) for r in db.execute("SELECT id, p_id FROM holds")] == [(1, 2)]
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_rebuilding_tasks_keeps_predictions_sizes_and_likes(db: sqlite3.Connection) -> None:
    real = packaged_migrations()
    migrate(db, real, backup_dir=None, clock=clock())
    at = "2026-11-01T12:00:00Z"
    db.execute(
        "INSERT INTO tasks (id, uuid, title, kind, mode, status, started_at, ended_at, "
        "recorded_at) VALUES (1, 'u1', 'a', 'feature', 'build', 'done', ?, ?, ?)",
        (at, at, at),
    )
    db.execute(
        "INSERT INTO tasks (id, uuid, title, kind, mode, status, started_at, ended_at, "
        "recorded_at, like_task_id) VALUES (2, 'u2', 'b', 'feature', 'build', 'done', ?, ?, ?, 1)",
        (at, at, at),
    )
    db.execute("INSERT INTO task_predictions (task_id, combined_min) VALUES (1, 15.0)")
    db.execute(
        "INSERT INTO task_sizes (task_id, files, lines, tool_calls, turns) VALUES (1, 1, 2, 3, 1)"
    )
    columns = [r[1] for r in db.execute("PRAGMA table_info(tasks)")]
    schema = db.execute("SELECT sql FROM sqlite_schema WHERE name = 'tasks'").fetchone()[0]
    rebuild = Migration(
        len(real) + 1,
        "rebuild_tasks",
        schema.replace("CREATE TABLE tasks", "CREATE TABLE tasks_new", 1)
        + f";INSERT INTO tasks_new SELECT {', '.join(columns)} FROM tasks;"
        "DROP TABLE tasks; ALTER TABLE tasks_new RENAME TO tasks;",
    )
    migrate(db, [*real, rebuild], backup_dir=None, clock=clock())
    prediction = db.execute("SELECT task_id, combined_min FROM task_predictions").fetchall()
    assert [tuple(r) for r in prediction] == [(1, 15.0)]
    size = db.execute("SELECT task_id, files, lines, tool_calls, turns FROM task_sizes")
    assert [tuple(r) for r in size] == [(1, 1, 2, 3, 1)]
    assert db.execute("SELECT like_task_id FROM tasks WHERE id = 2").fetchone()[0] == 1


def test_a_migration_leaving_a_broken_reference_is_refused(db: sqlite3.Connection) -> None:
    broken = Migration(
        2, "broken", "CREATE TABLE leftover (id INTEGER) STRICT; INSERT INTO kids VALUES (99);"
    )
    migrate(db, [PARENT], backup_dir=None, clock=clock())
    with pytest.raises(MigrationError, match="foreign_key_check"):
        migrate(db, [PARENT, broken], backup_dir=None, clock=clock())
    assert schema_version(db) == 1
    assert [r[0] for r in db.execute("SELECT p_id FROM kids ORDER BY p_id")] == [1, 2]
    assert "leftover" not in tables(db)
    assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_a_broken_reference_from_before_refuses_too(db: sqlite3.Connection) -> None:
    """An older dangling row (only possible with keys off) refuses the next migration with
    the way to find it, as a rebuild copying it did before (0009, 0010 tests)."""
    migrate(db, [PARENT], backup_dir=None, clock=clock())
    db.execute("PRAGMA foreign_keys = OFF")
    db.execute("INSERT INTO kids VALUES (77)")
    db.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(MigrationError, match="foreign_key_check"):
        migrate(db, [PARENT, REBUILD], backup_dir=None, clock=clock())
    assert schema_version(db) == 1


@pytest.mark.parametrize(
    "second",
    [
        Migration(2, "ok", "CREATE TABLE ok (id INTEGER) STRICT;"),
        Migration(2, "bad", "CREATE TABLE ;"),
        Migration(2, "dangling", "INSERT INTO kids VALUES (99);"),
    ],
    ids=["success", "failing sql", "broken reference"],
)
def test_foreign_keys_come_back_as_they_were(db: sqlite3.Connection, second: Migration) -> None:
    migrate(db, [PARENT], backup_dir=None, clock=clock())
    for before in (1, 0):
        db.execute(f"PRAGMA foreign_keys = {before}")
        with contextlib.suppress(MigrationError):
            migrate(db, [PARENT, second], backup_dir=None, clock=clock())
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == before


def test_foreign_keys_come_back_after_a_lock(tmp_path: Path) -> None:
    a = connect(tmp_path / "memory.db", busy_timeout_ms=50)
    holder = connect(tmp_path / "memory.db")
    holder.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        migrate(a, [M1], backup_dir=None, clock=clock())
    holder.execute("ROLLBACK")
    assert a.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_a_connection_inside_a_transaction_is_refused(db: sqlite3.Connection) -> None:
    """`PRAGMA foreign_keys` does nothing inside a transaction, so keys would stay on."""
    db.execute("BEGIN")
    with pytest.raises(MigrationError, match="open transaction"):
        migrate(db, [M1], backup_dir=None, clock=clock())
    db.execute("ROLLBACK")


# --- a migration that keeps failing (wave 2, A1.R4) ---


def test_a_failing_migration_backs_up_once_while_nothing_changes(tmp_path: Path) -> None:
    db = connect(tmp_path / "memory.db")
    migrate(db, [M1], backup_dir=None, clock=clock())
    backups = tmp_path / "backups"
    bad = [M1, Migration(2, "b", "CREAT oops;")]
    for minutes in (0, 1, 2):
        later = FixedClock(NOON + timedelta(minutes=minutes))
        with pytest.raises(MigrationError):
            migrate(db, bad, backup_dir=backups, clock=later)
    assert len(list(backups.glob("memory-v1-*.db"))) == 1


def test_a_change_after_the_last_backup_gets_a_new_one(tmp_path: Path) -> None:
    db = connect(tmp_path / "memory.db")
    migrate(db, [M1], backup_dir=None, clock=clock())
    backups = tmp_path / "backups"
    bad = [M1, Migration(2, "b", "CREAT oops;")]
    with pytest.raises(MigrationError):
        migrate(db, bad, backup_dir=backups, clock=clock())
    first = next(backups.glob("memory-v1-*.db"))
    os.utime(first, (first.stat().st_mtime - 60, first.stat().st_mtime - 60))  # an hour ago, say
    db.execute("INSERT INTO a (id) VALUES (1)")
    with pytest.raises(MigrationError):
        migrate(db, bad, backup_dir=backups, clock=FixedClock(NOON + timedelta(minutes=5)))
    assert len(list(backups.glob("memory-v1-*.db"))) == 2


def test_one_copy_when_each_try_is_a_new_process(tmp_path: Path) -> None:
    """Each hook is its own process: a fresh connection recreates an empty `-wal` (review of
    A1.R4), which must not count as a change."""
    path = tmp_path / "memory.db"
    db = connect(path)
    migrate(db, [M1], backup_dir=None, clock=clock())
    db.execute("INSERT INTO a (id) VALUES (1)")
    db.close()
    backups = tmp_path / "backups"
    bad = [M1, Migration(2, "b", "CREAT oops;")]
    for minutes in (0, 1, 2):
        again = connect(path)
        with pytest.raises(MigrationError):
            migrate(
                again, bad, backup_dir=backups, clock=FixedClock(NOON + timedelta(minutes=minutes))
            )
        again.close()
    assert len(list(backups.glob("memory-v1-*.db"))) == 1
