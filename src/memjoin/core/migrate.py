"""Numbered SQL migrations, versioned with `PRAGMA user_version` (design §10).

Built ourselves (docs/research/slice-1.md): yoyo is dormant and Alembic needs SQLAlchemy.

Rules for migration files: `NNNN_<name>.sql`, versions 1..n without gaps, never edited once
committed. Outside trigger bodies, a file has no transaction control (`BEGIN`, `COMMIT`,
`SAVEPOINT`) and never toggles `PRAGMA foreign_keys`: the runner wraps each file in one
exclusive transaction, so a failing file leaves no trace. The runner applies each file with
foreign keys off and checks them before COMMIT (wave 2, A1.12), so a rebuild never fires a
foreign-key action; 0009 and 0010 still set `PRAGMA defer_foreign_keys = ON` (committed,
now redundant).
"""

import contextlib
import os
import re
import sqlite3
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

from memjoin.core.clock import Clock
from memjoin.core.db import MOVED
from memjoin.core.errors import MigrationError, MovedError, SchemaTooNewError

_FILE_NAME = re.compile(r"([0-9]{4})_([a-z0-9_]+)\.sql", re.ASCII)


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def file_name(self) -> str:
        return f"{self.version:04d}_{self.name}.sql"


@dataclass(frozen=True)
class MigrationResult:
    from_version: int
    to_version: int
    backup: Path | None


def load_migrations(directory: Traversable) -> list[Migration]:
    """All `*.sql` migrations in `directory`, in order; other files are ignored."""
    migrations = []
    for entry in directory.iterdir():
        if not entry.name.endswith(".sql"):
            continue
        match = _FILE_NAME.fullmatch(entry.name)
        if match is None:
            raise MigrationError(f"bad migration file name {entry.name!r} (want NNNN_name.sql)")
        if not entry.is_file():
            raise MigrationError(f"{entry.name} is not a file")
        try:
            sql = entry.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MigrationError(f"{entry.name} is not UTF-8") from exc
        migrations.append(Migration(int(match[1]), match[2], sql))
    migrations.sort(key=lambda m: (m.version, m.name))
    _check_sequence(migrations)
    return migrations


def schema_version(conn: sqlite3.Connection) -> int:
    version: int = conn.execute("PRAGMA user_version").fetchone()[0]
    return version


def migrate(
    conn: sqlite3.Connection,
    migrations: list[Migration],
    *,
    backup_dir: Path | None,
    clock: Clock,
) -> MigrationResult:
    """Bring the database up to the last migration, backing it up first.

    A lock held by another connection beyond its busy timeout raises
    `sqlite3.OperationalError`; callers in hooks fail open on it.
    """
    _check_sequence(migrations)
    latest = len(migrations)
    current = schema_version(conn)
    if current >= MOVED:
        raise MovedError
    if current > latest:
        raise SchemaTooNewError(current, latest)
    if current == latest:
        return MigrationResult(current, current, None)
    # Taken before the lock: if another process migrates first, this copy is just a spare.
    backup = None
    if backup_dir and current > 0:
        backup = _fresh_backup(conn, backup_dir, current) or _backup(
            conn, backup_dir, current, clock
        )
    for migration in migrations[current:]:
        _apply(conn, migration)
    return MigrationResult(current, schema_version(conn), backup)


def _fresh_backup(conn: sqlite3.Connection, backup_dir: Path, version: int) -> Path | None:
    """A backup of this version newer than the database's last change, if any: a migration
    that keeps failing (every hook tries it, and they write nothing meanwhile) made one full
    copy per try, never pruned (wave 2, A1.R4). The change time is the file's and its WAL's
    mtime; an in-memory database (no file) always gets a new copy."""
    row = conn.execute("PRAGMA database_list").fetchone()
    if row is None or not row[2]:
        return None
    main = Path(row[2])
    wal = main.with_name(main.name + "-wal")
    # An empty `-wal` is what a new connection creates (each hook is its own process), not a
    # write: only one holding frames counts.
    files = [main] + ([wal] if wal.exists() and wal.stat().st_size > 0 else [])
    if not main.exists() or not backup_dir.is_dir():
        return None
    changed = max(p.stat().st_mtime for p in files)
    copies = [
        p
        for p in backup_dir.glob(f"memory-v{version}-*.db")
        if p.is_file() and not p.is_symlink() and p.stat().st_size > 0
    ]
    # Strictly newer: a write in the backup's own clock tick gets a new copy (the safe side).
    fresh = [p for p in copies if p.stat().st_mtime > changed]
    return max(fresh, key=lambda p: p.stat().st_mtime, default=None)


def _apply(conn: sqlite3.Connection, migration: Migration) -> bool:
    """Apply one migration in its own exclusive transaction; False if already applied.

    The version is re-read under the lock, so a migration another process applied meanwhile
    is skipped instead of failing on "table already exists".

    Foreign keys are off while the file runs (SQLite's own recipe for schema changes): with
    them on, a rebuild's `DROP TABLE` runs ON DELETE CASCADE / SET NULL on the children, even
    with deferred checks (wave 2, A1.12: the next `tasks` rebuild would have emptied
    task_predictions and task_sizes). `foreign_key_check` then refuses the file on any broken
    reference: one it made, or an older dangling row (only possible with keys off), as a
    rebuild copying one was refused before. The connection's own setting comes back whatever
    happens.
    """
    if conn.in_transaction:  # `PRAGMA foreign_keys` would do nothing
        raise MigrationError("migrate needs a connection with no open transaction")
    keys_were = int(conn.execute("PRAGMA foreign_keys").fetchone()[0])
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN EXCLUSIVE")
        try:
            current = schema_version(conn)
            if current >= migration.version:
                conn.execute("ROLLBACK")
                return False
            if current != migration.version - 1:
                raise MigrationError(f"{migration.file_name} can't follow schema v{current}")
            try:
                conn.executescript(migration.sql)
            except sqlite3.Error as exc:
                raise MigrationError(f"{migration.file_name} failed: {exc}") from exc
            if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise MigrationError(
                    f"{migration.file_name} failed: a broken reference; the database stays "
                    f"at v{migration.version - 1} (find it with "
                    "PRAGMA foreign_key_check on the data dir's memory.db)"
                )
            conn.execute(f"PRAGMA user_version = {migration.version:d}")
            conn.execute("COMMIT")
            return True
        except BaseException:
            if conn.in_transaction:
                with contextlib.suppress(sqlite3.Error):  # never mask the original error
                    conn.execute("ROLLBACK")
            raise
    finally:
        with contextlib.suppress(sqlite3.Error):  # a broken connection mustn't mask the error
            conn.execute(f"PRAGMA foreign_keys = {keys_were:d}")


def _backup(conn: sqlite3.Connection, backup_dir: Path, version: int, clock: Clock) -> Path:
    """Copy the database with the SQLite backup API; never overwrites an existing file.

    The copy is written as `<name>.db.tmp` and renamed when complete, so a process killed
    mid-copy (any hook may migrate, and a hook has a timeout: wave 2, 0.11) leaves a `.tmp`,
    never a partial `.db` that passes for a good backup. A `.tmp` name is reserved atomically
    and the `.db` is only ever made from its own `.tmp`, so two processes never share one.
    Known limit: a killed copy's `.tmp` stays (one per kill) until deleted by hand."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    stem = f"memory-v{version}-{clock.now().strftime('%Y%m%dT%H%M%SZ')}"
    suffix = 0
    while True:
        target = backup_dir / (f"{stem}.db" if suffix == 0 else f"{stem}-{suffix}.db")
        partial = target.with_name(target.name + ".tmp")
        if not target.exists():
            try:  # reserve the name atomically, only the user may read it (wave 2, A1.14)
                os.close(os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
                break
            except FileExistsError:
                pass
        suffix += 1
    try:
        copy = sqlite3.connect(partial)
        try:
            conn.backup(copy)
        finally:
            copy.close()
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)  # an empty file would pass for a good backup
        raise
    return target


def _check_sequence(migrations: list[Migration]) -> None:
    versions = [m.version for m in migrations]
    if versions != list(range(1, len(migrations) + 1)):
        raise MigrationError(f"migration versions must be 1..n without gaps, got {versions}")


def packaged_migrations() -> list[Migration]:
    """The migrations shipped with this memjoin."""

    return load_migrations(files("memjoin.core.migrations"))
