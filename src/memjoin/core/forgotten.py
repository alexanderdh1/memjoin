"""What `memjoin forget` took away: uuids, never a text (migration 0022).

- **For the PCs:** the list is part of each PC's copy. A PC that hasn't said it cleaned up to
  this very list (`digest`, `devices.forgot`) may still hold the text (`holders`).
- **After a restore:** an older database knows nothing of a forget made since. A PC's copy does,
  so the PC tells the server (`learn`), and what is back there is forgotten again
  (`forget_flow.again`).
"""

import hashlib
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

from memjoin.core.clock import Clock, format_instant
from memjoin.core.db import transaction
from memjoin.core.errors import InvalidOperation

MAX_LENGTH = 100  # of a uuid, as in both tables
_TABLES = (  # domains last: one can go when nothing uses it any more
    ("facts", "f"),
    ("tasks", "t"),
    ("concept_evidence", "v"),
    ("concept_relations", "l"),
    ("people", "p"),
    ("concepts", "c"),
    ("episodes", "e"),
    ("domains", "d"),
)


@dataclass(frozen=True)
class Forgotten:
    """`records`: of records and whole sessions. `entries`: Claude Code's own ids of blanked
    transcript lines (`forgotten_entries`). Both sorted."""

    records: tuple[str, ...] = ()
    entries: tuple[str, ...] = ()

    def digest(self) -> str:
        text = "\n".join(self.records) + "\n\n" + "\n".join(self.entries)
        return hashlib.sha256(text.encode()).hexdigest()


def add(conn: sqlite3.Connection, at: str, uuids: Iterable[str]) -> None:
    """In the caller's transaction, which deletes them."""
    conn.executemany(
        "INSERT OR IGNORE INTO forgotten (at, uuid) VALUES (?, ?)", [(at, u) for u in sorted(uuids)]
    )


def read(conn: sqlite3.Connection) -> Forgotten:
    records = conn.execute("SELECT uuid FROM forgotten ORDER BY uuid")
    entries = conn.execute("SELECT entry_uuid FROM forgotten_entries ORDER BY entry_uuid")
    return Forgotten(tuple(r[0] for r in records), tuple(r[0] for r in entries))


def holders(conn: sqlite3.Connection) -> list[tuple[str, str | None]]:
    """The PCs that may still hold something forgotten, and when each was last heard from."""
    forgotten = read(conn)
    if not forgotten.records:
        return []
    rows = conn.execute(
        "SELECT name, heard_at FROM devices WHERE retired_at IS NULL AND forgot IS NOT ? "
        "ORDER BY name",
        (forgotten.digest(),),
    )
    return [(row[0], row[1]) for row in rows]


def learn(conn: sqlite3.Connection, clock: Clock, told: Forgotten) -> None:
    """Add what this database doesn't know, so that a line sent again arrives blank."""
    if any(not 1 <= len(uuid) <= MAX_LENGTH for uuid in (*told.records, *told.entries)):
        raise InvalidOperation("a forgotten record has an id")
    with transaction(conn):
        add(conn, format_instant(clock.now()), told.records)
        conn.executemany(
            "INSERT OR IGNORE INTO forgotten_entries (entry_uuid) VALUES (?)",
            [(uuid,) for uuid in told.entries],
        )


def back(conn: sqlite3.Connection) -> list[str]:
    """The records and sessions that were forgotten and are here all the same."""
    gone = "uuid IN (SELECT uuid FROM forgotten)"
    sessions = conn.execute(f"SELECT id FROM sessions WHERE {gone} AND forgotten_at IS NULL")
    found = [f"s{row[0]}" for row in sessions]
    for table, letter in _TABLES:
        rows = conn.execute(f"SELECT id FROM {table} WHERE {gone} ORDER BY id")
        found += [f"{letter}{row[0]}" for row in rows]
    return found
