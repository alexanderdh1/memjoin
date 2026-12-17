"""A database as pages, and what changed between two of them (plan 0015, question 4).

The server takes an `image` of its database. A PC says which pages its copy has (`prints`), and
gets only those that differ (`changes`), which it puts together again (`rebuild`). The digest
of the whole decides: a copy is right to the last byte or it isn't used.
"""

import sqlite3
import zlib
from dataclasses import dataclass
from hashlib import blake2b

from memjoin.core.errors import StorageError

PAGE = 4096  # compared in pieces of this size, whatever SQLite's own page size is
PRINT = 8  # bytes; two pages taken for the same one would fail the digest


class DamagedPages(StorageError):
    """The pages don't make the database they came from."""


@dataclass(frozen=True)
class Changes:
    """What makes a PC's copy equal to the server's image."""

    size: int  # of the whole, in bytes
    pages: tuple[int, ...]
    data: bytes  # those pages, joined and compressed
    digest: str


def image(conn: sqlite3.Connection) -> bytes:
    """The database as the bytes of one file, as of one moment: also what is still in `-wal`,
    and while others write. It doesn't ask for a `-wal` of its own (bytes 18 and 19), so it can
    be read with nothing made beside it."""
    found = bytearray(conn.serialize())
    found[18:20] = b"\x01\x01"
    return bytes(found)


def prints(data: bytes) -> bytes:
    return b"".join(blake2b(page, digest_size=PRINT).digest() for page in _pages(data))


def changes(new: bytes, have: bytes) -> Changes:
    """`have`: the `prints` of what the other side has."""
    theirs = [have[i : i + PRINT] for i in range(0, len(have), PRINT)]
    ours = prints(new)
    differ = [
        n
        for n in range(len(ours) // PRINT)
        if n >= len(theirs) or theirs[n] != ours[n * PRINT : (n + 1) * PRINT]
    ]
    data = b"".join(new[n * PAGE : (n + 1) * PAGE] for n in differ)
    return Changes(len(new), tuple(differ), zlib.compress(data), _digest(new))


def rebuild(old: bytes, found: Changes) -> bytes:
    """`old` with the changes. Raises `DamagedPages`."""
    try:
        data = zlib.decompressobj().decompress(found.data, max(1, len(found.pages) * PAGE))
    except zlib.error as exc:
        raise DamagedPages("the pages can't be unpacked") from exc
    new = bytearray(old[: found.size].ljust(found.size, b"\0"))
    at = 0
    for n in found.pages:
        start = n * PAGE
        length = min(PAGE, found.size - start)
        if n < 0 or length <= 0:
            raise DamagedPages("a page outside the database")
        new[start : start + length] = data[at : at + length]
        at += length
    if _digest(new) != found.digest:  # also too few bytes
        raise DamagedPages("the pages don't add up")
    return bytes(new)


def _pages(data: bytes) -> list[bytes]:
    return [data[i : i + PAGE] for i in range(0, len(data), PAGE)]


def _digest(data: bytes | bytearray) -> str:
    return blake2b(data, digest_size=32).hexdigest()
