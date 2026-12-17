"""SQLite connections with the settings every memjoin connection needs (design §10)."""

import contextlib
import errno
import itertools
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from memjoin.core.errors import MovedError, NotYet, StorageError

MOVED = 1_000_000  # added to the schema number of a memory that moved away (`core.moving`)


class TransactionActive(StorageError):
    """A transaction was started while another one is open on the same connection."""


class TransactionLost(StorageError):
    """SQLite itself ended the `joined` transaction (a full disk, a trigger): nothing is kept."""


_TEMPORARY_SQLITE = frozenset(
    {
        sqlite3.SQLITE_PERM,
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
        sqlite3.SQLITE_NOMEM,
        sqlite3.SQLITE_READONLY,
        sqlite3.SQLITE_INTERRUPT,
        sqlite3.SQLITE_IOERR,
        sqlite3.SQLITE_CORRUPT,
        sqlite3.SQLITE_FULL,
        sqlite3.SQLITE_CANTOPEN,
        sqlite3.SQLITE_PROTOCOL,
        sqlite3.SQLITE_SCHEMA,
        sqlite3.SQLITE_MISUSE,
        sqlite3.SQLITE_AUTH,
        sqlite3.SQLITE_NOTADB,
    }
)
_TEMPORARY_OS = frozenset(
    getattr(errno, name)
    for name in (
        [
            "ENOSPC",
            "EDQUOT",
            "EIO",
            "EAGAIN",
            "EBUSY",
            "EMFILE",
            "ENFILE",
            "ENOMEM",
            "EACCES",
            "EPERM",
            "EROFS",
        ]
    )
    if hasattr(errno, name)
)


def is_temporary(exc: BaseException) -> bool:
    """Whether the machine is at fault and not the work (a full disk, a lock, a damaged file):
    the same work may succeed later. Told by codes, never by an error's text, and looked for
    in the errors behind it too."""
    waiting, seen = [exc], set[int]()
    while waiting:
        error = waiting.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, TransactionLost | NotYet | MemoryError):
            return True
        if isinstance(error, sqlite3.Error):
            # the low byte is the primary code: SQLITE_IOERR_WRITE is an SQLITE_IOERR
            if (getattr(error, "sqlite_errorcode", None) or 0) & 0xFF in _TEMPORARY_SQLITE:
                return True
        elif isinstance(error, OSError) and error.errno in _TEMPORARY_OS:
            return True
        waiting += [e for e in (error.__cause__, error.__context__) if e is not None]
        if isinstance(error, BaseExceptionGroup):
            waiting += error.exceptions
    return False


class Joined:
    """The open `joined` transaction."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.in_step = False
        self.error: BaseException | None = None  # the first temporary one inside a step

    def check(self) -> None:
        """Raise if what was done so far can't be kept. Needed before a write of one's own:
        without a transaction that write would be committed alone."""
        if not self.conn.in_transaction:
            raise TransactionLost("SQLite ended the transaction") from self.error
        if self.error is not None:
            raise self.error


_joined: ContextVar[Joined | None] = ContextVar("joined", default=None)


def check_live(conn: sqlite3.Connection) -> None:
    """Raise when this memory has moved away. Checked inside each write transaction: a
    connection opened before the move must not store what the copy then lacks."""
    if conn.execute("PRAGMA user_version").fetchone()[0] >= MOVED:
        raise MovedError


def _joined_on(conn: sqlite3.Connection) -> Joined | None:
    outer = _joined.get()
    return outer if outer is not None and outer.conn is conn else None


@contextmanager
def joined(conn: sqlite3.Connection) -> Iterator[Joined]:
    """One transaction around several steps: until it ends, each `transaction()` on `conn` is
    a savepoint in it, so a step that fails still costs only itself, and all is kept or none.

    A step's temporary error (`is_temporary`) undoes everything even if the caller swallowed
    it: the work is then done again as a whole. Nothing is stored before the block has ended,
    so what another connection must see (a started job) waits until then. The write lock is
    held all the way.
    """
    if conn.in_transaction:
        raise TransactionActive("a transaction is already open on this connection")
    outer = Joined(conn)
    conn.execute("BEGIN IMMEDIATE")
    token = _joined.set(outer)
    try:
        check_live(conn)
        yield outer
        outer.check()
        conn.execute("COMMIT")
    except BaseException as exc:
        if conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):  # never mask the original error
                conn.execute("ROLLBACK")
        elif isinstance(exc, Exception) and not isinstance(exc, TransactionLost):
            raise TransactionLost("SQLite ended the transaction") from exc
        raise
    finally:
        _joined.reset(token)


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """One `BEGIN IMMEDIATE` … `COMMIT`; any error rolls back and propagates.

    Refuses to nest, and leaves an already open transaction untouched when it does. Inside
    `joined` it is a savepoint of that transaction, and refuses to nest all the same.
    """
    outer = _joined_on(conn)
    if outer is not None:
        with _step(outer):
            yield
        return
    if conn.in_transaction:
        raise TransactionActive("a transaction is already open on this connection")
    conn.execute("BEGIN IMMEDIATE")
    try:
        check_live(conn)
        yield
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):  # never mask the original error
                conn.execute("ROLLBACK")
        raise


def swallowed(conn: sqlite3.Connection, exc: BaseException) -> None:
    """For code that goes on after an error: inside `joined` on `conn`, a temporary one is
    remembered, so all the work is undone and done again later. Elsewhere nothing happens:
    what failed is lost, as the caller decided."""
    outer = _joined_on(conn)
    if outer is not None and outer.error is None and is_temporary(exc):
        outer.error = exc


@contextmanager
def _step(outer: Joined) -> Iterator[None]:
    """A `transaction()` inside `joined`."""
    if outer.in_step:
        raise TransactionActive("a transaction is already open on this connection")
    if not outer.conn.in_transaction:  # a BEGIN here would store this step alone
        raise TransactionLost("SQLite ended the transaction")
    outer.in_step = True
    try:
        with savepoint(outer.conn):
            yield
    finally:
        outer.in_step = False


_savepoints = itertools.count(1)  # unique savepoint names


@contextmanager
def savepoint(conn: sqlite3.Connection) -> Iterator[None]:
    """A savepoint inside the caller's open transaction; an error rolls back to it only and
    propagates, leaving the transaction open. Savepoints nest."""
    if not conn.in_transaction:
        raise StorageError("a savepoint needs an open transaction")
    name = f"sp{next(_savepoints)}"
    conn.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException as exc:
        swallowed(conn, exc)
        with contextlib.suppress(sqlite3.Error):  # never mask the original error
            conn.execute(f"ROLLBACK TO {name}")
            conn.execute(f"RELEASE {name}")
        raise
    conn.execute(f"RELEASE {name}")


def is_busy(exc: sqlite3.OperationalError) -> bool:
    """Another connection holds a lock (`database is locked`, `… table is locked`, busy): a
    later try may work, unlike a broken disk or schema."""
    text = str(exc).lower()
    return "locked" in text or "busy" in text


def connect(path: Path | str, *, busy_timeout_ms: int = 2000) -> sqlite3.Connection:
    """Open a database: explicit transactions only, foreign keys on, WAL, a busy timeout.

    `autocommit=True` means sqlite3 never opens or commits transactions on its own; callers
    use `BEGIN` / `COMMIT`. The parent directory must exist (`memjoin init` creates it).
    """
    if busy_timeout_ms < 0:
        raise ValueError(f"busy_timeout must be >= 0 ms, got {busy_timeout_ms}")
    conn = sqlite3.connect(path, timeout=busy_timeout_ms / 1000, autocommit=True)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")  # an in-memory database stays "memory"
    return conn
