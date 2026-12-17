"""A database as pages: only what changed travels, and the result is the same to the byte."""

import sqlite3
import threading
import zlib
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from memjoin.core.db import connect
from memjoin.core.pages import PAGE, Changes, DamagedPages, changes, image, prints, rebuild


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(connect(tmp_path / "db")) as conn:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, text TEXT)")
        conn.executemany(
            "INSERT INTO t (n, text) VALUES (0, ?)", [(f"row {i} " * 40,) for i in range(500)]
        )
        yield conn


def opened(tmp_path: Path, data: bytes) -> list[tuple[object, ...]]:
    path = tmp_path / "image.db"
    path.write_bytes(data)
    uri = f"{path.as_uri()}?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        found = conn.execute("SELECT count(*), min(n), max(n) FROM t").fetchall()
    assert [p.name for p in tmp_path.glob("image.db*")] == ["image.db"]  # nothing beside it
    return found


def test_an_image_holds_what_is_still_in_the_wal(tmp_path: Path, conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE t SET n = 1")
    assert (tmp_path / "db-wal").stat().st_size > 0
    assert opened(tmp_path, image(conn)) == [(500, 1, 1)]


def test_an_image_asks_for_no_wal(conn: sqlite3.Connection) -> None:
    assert conn.serialize()[18:20] == b"\x02\x02"
    assert image(conn)[18:20] == b"\x01\x01"


def test_an_image_is_of_one_moment(tmp_path: Path, conn: sqlite3.Connection) -> None:
    stop = threading.Event()

    def write() -> None:
        with closing(connect(tmp_path / "db")) as other:
            while not stop.is_set():
                other.execute("UPDATE t SET n = n + 1")

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for _ in range(20):
            ((count, least, most),) = opened(tmp_path, image(conn))
            assert (count, least) == (500, most)
    finally:
        stop.set()
        writer.join()


def test_only_changed_pages_travel(conn: sqlite3.Connection) -> None:
    old = image(conn)
    assert changes(old, prints(old)).pages == ()
    conn.execute("UPDATE t SET n = 7 WHERE id = 250")
    new = image(conn)
    found = changes(new, prints(old))
    assert 1 <= len(found.pages) <= 3
    assert rebuild(old, found) == new


@pytest.mark.parametrize(
    "sql", ["DELETE FROM t WHERE id > 20", "INSERT INTO t (n, text) SELECT n, text FROM t"]
)
def test_a_database_that_shrinks_or_grows(conn: sqlite3.Connection, sql: str) -> None:
    old = image(conn)
    conn.execute(sql)
    conn.execute("VACUUM")
    new = image(conn)
    assert len(new) != len(old)
    assert rebuild(old, changes(new, prints(old))) == new


@pytest.mark.parametrize("old", [b"", b"x", b"x" * PAGE, b"y" * (40 * PAGE + 7)])
@pytest.mark.parametrize("size", [0, 1, PAGE, 3 * PAGE + 5])
def test_any_base_becomes_the_whole(old: bytes, size: int) -> None:
    new = bytes(i % 251 for i in range(size))
    assert rebuild(old, changes(new, prints(old))) == new


def wrong(found: Changes) -> list[Changes]:
    return [
        replace(found, digest="0" * 64),
        replace(found, data=b"no zlib"),
        replace(found, data=zlib.compress(b"short")),
        replace(found, pages=(-1, *found.pages[1:])),
        replace(found, pages=(10**9, *found.pages[1:])),
        replace(found, pages=(*found.pages, 0)),
        replace(found, pages=found.pages[:-1]),
        replace(found, size=found.size - 1),
        replace(found, size=found.size + 1),
        replace(found, size=-5),
    ]


@pytest.mark.parametrize("case", range(10))
def test_what_doesnt_add_up_is_refused(case: int) -> None:
    new = bytes(i % 251 for i in range(3 * PAGE))
    with pytest.raises(DamagedPages):
        rebuild(b"", wrong(changes(new, b""))[case])
