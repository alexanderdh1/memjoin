"""`joined`: one outer transaction in which each `transaction()` is a savepoint (plan 0015)."""

import contextlib
import errno
import sqlite3
from pathlib import Path

import pytest

from memjoin.core.db import (
    TransactionActive,
    TransactionLost,
    connect,
    is_temporary,
    joined,
    savepoint,
    swallowed,
    transaction,
)
from memjoin.core.errors import StorageError


@pytest.fixture
def path(tmp_path: Path) -> Path:
    conn = connect(tmp_path / "m.db")
    conn.execute("CREATE TABLE t (x INTEGER) STRICT")
    # -1 makes SQLite end the whole transaction, as a full disk can
    conn.execute(
        "CREATE TRIGGER lose BEFORE INSERT ON t WHEN new.x = -1 "
        "BEGIN SELECT RAISE(ROLLBACK, 'lost'); END"
    )
    conn.close()
    return tmp_path / "m.db"


@pytest.fixture
def conn(path: Path) -> sqlite3.Connection:
    return connect(path, busy_timeout_ms=10)


def put(conn: sqlite3.Connection, x: int) -> None:
    conn.execute("INSERT INTO t VALUES (?)", (x,))


def rows(conn: sqlite3.Connection) -> list[int]:
    return [r[0] for r in conn.execute("SELECT x FROM t ORDER BY x")]


def step(conn: sqlite3.Connection, x: int, error: BaseException | None = None) -> None:
    with transaction(conn):
        put(conn, x)
        if error is not None:
            raise error


def test_steps_are_kept_together_at_the_end(conn: sqlite3.Connection, path: Path) -> None:
    other = connect(path)
    with joined(conn):
        step(conn, 1)
        step(conn, 2)
        assert rows(other) == []
    assert rows(other) == [1, 2]


def test_a_failed_step_costs_only_itself(conn: sqlite3.Connection) -> None:
    with joined(conn):
        step(conn, 1)
        with contextlib.suppress(ValueError):
            step(conn, 2, ValueError())
        step(conn, 3)
    assert rows(conn) == [1, 3]


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_an_error_undoes_every_step(conn: sqlite3.Connection, error: type[BaseException]) -> None:
    def work() -> None:
        with joined(conn):
            step(conn, 1)
            raise error

    with pytest.raises(error):
        work()
    assert rows(conn) == []
    assert not conn.in_transaction


def test_another_connection_is_not_joined(conn: sqlite3.Connection, path: Path) -> None:
    other = connect(path, busy_timeout_ms=10)
    with joined(conn):
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            step(other, 9)
        step(conn, 1)
    step(other, 2)
    assert rows(conn) == [1, 2]


def test_nothing_else_nests(conn: sqlite3.Connection) -> None:
    with joined(conn):
        with pytest.raises(TransactionActive), joined(conn):
            pass
        with transaction(conn):
            put(conn, 1)
            with pytest.raises(TransactionActive), transaction(conn):
                pass
            with savepoint(conn):  # as today
                put(conn, 2)
            put(conn, 3)
        step(conn, 4)  # the first step is over: the next one may start
    with transaction(conn):
        with pytest.raises(TransactionActive), joined(conn):
            pass
        put(conn, 5)
    assert rows(conn) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("fails", [False, True])
def test_afterwards_transactions_stand_alone_again(conn: sqlite3.Connection, fails: bool) -> None:
    with contextlib.suppress(ValueError), joined(conn):
        if fails:
            raise ValueError
    step(conn, 1)
    assert not conn.in_transaction
    with transaction(conn), pytest.raises(TransactionActive), transaction(conn):
        pass
    assert rows(conn) == [1]


def test_a_lost_transaction_never_goes_on_alone(conn: sqlite3.Connection) -> None:
    def work() -> None:
        with joined(conn) as outer:
            step(conn, 1)
            with contextlib.suppress(sqlite3.Error):
                step(conn, -1)
            with pytest.raises(TransactionLost):
                step(conn, 2)
            with pytest.raises(TransactionLost):
                outer.check()

    with pytest.raises(TransactionLost):
        work()
    assert rows(conn) == []


def test_a_lost_transaction_is_told_at_the_end(conn: sqlite3.Connection) -> None:
    with pytest.raises(TransactionLost), joined(conn), contextlib.suppress(sqlite3.Error):
        step(conn, -1)
    step(conn, 1)
    assert rows(conn) == [1]


def test_losing_it_inside_a_step_that_goes_on_is_told_too(conn: sqlite3.Connection) -> None:
    def work() -> None:
        with joined(conn), transaction(conn), contextlib.suppress(sqlite3.Error):
            put(conn, -1)

    with pytest.raises(TransactionLost):
        work()
    assert rows(conn) == []


@pytest.mark.parametrize("wrap", [transaction, savepoint])
def test_a_swallowed_temporary_error_undoes_everything(
    conn: sqlite3.Connection, wrap: object
) -> None:
    """One step short of disk space must not be stored as a whole item: it is tried again."""
    full = OSError(errno.ENOSPC, "full")

    def work() -> None:
        with joined(conn) as outer:
            step(conn, 1)
            with contextlib.suppress(OSError), wrap(conn):  # type: ignore[operator]
                raise full
            step(conn, 2)
            with pytest.raises(OSError, match="full"):
                outer.check()

    with pytest.raises(OSError, match="full") as caught:
        work()
    assert caught.value is full
    assert rows(conn) == []


def sqlite_error(code: int, kind: type[sqlite3.Error] = sqlite3.OperationalError) -> sqlite3.Error:
    exc = kind("x")
    exc.sqlite_errorcode = code
    return exc


def wrapped(inner: BaseException, *, cause: bool) -> BaseException:
    outer = StorageError("wrapped")
    if cause:
        outer.__cause__ = inner
    else:
        outer.__context__ = inner
    return outer


FULL = OSError(errno.ENOSPC, "x")


@pytest.mark.parametrize(
    "exc",
    [
        *(
            sqlite_error(getattr(sqlite3, f"SQLITE_{name}"))
            for name in [
                "BUSY",
                "LOCKED",
                "FULL",
                "IOERR",
                "NOMEM",
                "CANTOPEN",
                "READONLY",
                "PROTOCOL",
                "INTERRUPT",
                "CORRUPT",
                "NOTADB",
                "SCHEMA",
                "MISUSE",
                "IOERR_WRITE",
                "BUSY_SNAPSHOT",
                "PERM",
                "AUTH",
            ]
        ),
        sqlite_error(sqlite3.SQLITE_CORRUPT, sqlite3.DatabaseError),
        *(
            OSError(getattr(errno, name), "x")
            for name in [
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
        ),
        MemoryError(),
        TransactionLost(),
        wrapped(FULL, cause=True),
        wrapped(FULL, cause=False),
        ExceptionGroup("g", [ValueError(), FULL]),
    ],
    ids=repr,
)
def test_temporary(exc: BaseException) -> None:
    assert is_temporary(exc)


def circular() -> BaseException:
    one, two = ValueError(), KeyError()
    one.__context__, two.__context__ = two, one
    return one


@pytest.mark.parametrize(
    "exc",
    [
        sqlite_error(sqlite3.SQLITE_ERROR),  # a missing table
        sqlite_error(sqlite3.SQLITE_CONSTRAINT_UNIQUE, sqlite3.IntegrityError),
        sqlite_error(sqlite3.SQLITE_TOOBIG, sqlite3.DataError),
        sqlite3.OperationalError("no code"),
        FileNotFoundError(errno.ENOENT, "x"),
        OSError("no number"),
        ValueError("disk is full, database is locked"),  # its text decides nothing
        StorageError(),
        circular(),
    ],
    ids=repr,
)
def test_not_temporary(exc: BaseException) -> None:
    assert not is_temporary(exc)


def test_a_swallowed_error_outside_a_step_counts_too(conn: sqlite3.Connection) -> None:
    """A transcript that can't be read: no statement of the database is involved."""

    def work() -> None:
        with joined(conn):
            step(conn, 1)
            swallowed(conn, ValueError())  # for good: the rest is kept
            swallowed(conn, FULL)

    with pytest.raises(OSError, match="x") as caught:
        work()
    assert caught.value is FULL
    assert rows(conn) == []


def test_a_swallowed_error_is_lost_as_before_elsewhere(
    conn: sqlite3.Connection, path: Path
) -> None:
    swallowed(conn, FULL)
    with transaction(conn):
        put(conn, 1)
        swallowed(conn, FULL)
    with joined(conn):
        step(conn, 2)
        swallowed(conn, ValueError())
        swallowed(connect(path), FULL)  # another connection's error
    assert rows(conn) == [1, 2]
