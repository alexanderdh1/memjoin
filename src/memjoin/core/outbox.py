"""What this PC still has to tell the server: `outbox.db` (plan 0015, question 1).

One row per item, numbered 1, 2, 3 …; never used again, also after a row is deleted. A hook
adds a row and is done: it never waits for the network. The sender (`adapters/cli/sending.py`)
delivers the rows in order and stores each answer.

- **The outbox has a random id of its own.** The server counts per outbox, so a lost file and
  the new one that replaces it are never taken for each other.
- **An answered item stays for `KEPT`,** so a server restored from yesterday's backup gets it
  again: `waiting` gives every item the server doesn't have, answered or not.
- The file holds what a hook saw: Claude's last texts and what it was asked to remember. After
  a `memjoin forget`, `forget` takes them out (`core/forget_here.py`).
"""

import json
import sqlite3
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from memjoin.core.clock import Clock, format_instant, parse_instant
from memjoin.core.db import connect, is_busy, transaction
from memjoin.core.errors import SchemaTooNewError
from memjoin.core.ids import new_uuid
from memjoin.core.paths import OUTBOX_NAME

KEPT = timedelta(days=7)
WORDS_KEPT = timedelta(minutes=1)  # whoever asked for it has stopped waiting long before
SHOWN = "injected"  # the kind of an item that says what Claude was shown
ASKED = ("remember", "fix")  # the kinds that Claude asked for: the MCP tools' names
OPEN_WAIT_S = 3.0
_VERSION = 1
_SCHEMA = """
CREATE TABLE outbox (
    uuid       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    heard_at   TEXT,     -- the last contact with the server that ended well
    clock_off_s INTEGER, -- the server's clock minus this PC's, then
    contacts   INTEGER NOT NULL DEFAULT 0,  -- how many have ended, well or not
    taken      INTEGER NOT NULL DEFAULT 0,  -- the newest item the last good one had brought
    stopped    TEXT,     -- JSON: why the last contact left items behind
    older      TEXT,     -- whose memjoin is too old for a copy: `pc`, `server`; NULL: neither
    forgot     TEXT      -- the list of forgotten records this PC holds nothing of any more
) STRICT;
CREATE TABLE items (
    seq     INTEGER PRIMARY KEY AUTOINCREMENT,
    at      TEXT NOT NULL,
    kind    TEXT NOT NULL,
    session TEXT,               -- Claude Code's id of the session it is about
    body    TEXT NOT NULL,      -- JSON
    skip    INTEGER NOT NULL DEFAULT 0,  -- the user gave this item up
    status  TEXT,               -- the server's answer; NULL: none yet
    result  TEXT,
    answered_at TEXT,
    told    INTEGER NOT NULL DEFAULT 0, -- Claude got the notices, or the answer, in `result`
    sent    INTEGER NOT NULL DEFAULT 0  -- a contact took it: the server may have it
) STRICT;
CREATE INDEX items_of_session ON items (session, kind);
"""


@dataclass(frozen=True)
class Held:
    """`prev`: the number of the newest item before it that is still here, 0 for none."""

    seq: int
    prev: int
    at: datetime
    kind: str
    session: str | None
    body: dict[str, Any]
    skip: bool


@dataclass(frozen=True)
class Contact:
    heard_at: datetime | None
    clock_off_s: int | None
    stopped: dict[str, Any] | None
    older: str | None = None
    contacts: int = 0
    taken: int = 0


class Outbox:
    def __init__(self, conn: sqlite3.Connection, clock: Clock) -> None:
        self._conn = conn
        self._clock = clock
        self.uuid = str(conn.execute("SELECT uuid FROM outbox").fetchone()[0])

    def add(self, at: datetime, kind: str, session: str | None, body: Mapping[str, object]) -> int:
        with transaction(self._conn):
            cur = self._conn.execute(
                "INSERT INTO items (at, kind, session, body) VALUES (?, ?, ?, ?)",
                (format_instant(at), kind, session, json.dumps(dict(body))),
            )
            self._wipe_unread()  # also on a PC that never reaches the server again
        assert cur.lastrowid is not None
        return cur.lastrowid

    def waiting(self, last_seq: int | None = None) -> list[Held]:
        """The items without an answer, and those after `last_seq`, the newest one the server
        has (it may have lost some: a restored backup). In order."""
        beyond = last_seq if last_seq is not None else self.newest()
        rows = self._conn.execute(
            "SELECT *, coalesce((SELECT max(p.seq) FROM items p WHERE p.seq < i.seq), 0) AS prev "
            "FROM items i WHERE status IS NULL OR seq > ? ORDER BY seq",
            (beyond,),
        )
        return [
            Held(
                seq=row["seq"],
                prev=row["prev"],
                at=parse_instant(row["at"]),
                kind=row["kind"],
                session=row["session"],
                body=json.loads(row["body"]),
                skip=bool(row["skip"]),
            )
            for row in rows
        ]

    def take(self, last_seq: int) -> list[Held]:
        """`waiting`, for the server now: none of them can be withdrawn any more."""
        with transaction(self._conn):
            self._conn.execute(
                "UPDATE items SET sent = 1 WHERE status IS NULL OR seq > ?", (last_seq,)
            )
            return self.waiting(last_seq)

    def withdraw(self, seq: int) -> bool:
        """Take an item back, unless a contact has taken it."""
        with transaction(self._conn):
            cur = self._conn.execute(
                "DELETE FROM items WHERE seq = ? AND status IS NULL AND sent = 0", (seq,)
            )
        return cur.rowcount == 1

    def answer(self, seq: int) -> tuple[str, dict[str, Any]] | None:
        """The server's answer to an item: its status and result."""
        row = self._conn.execute("SELECT status, result FROM items WHERE seq = ?", (seq,))
        found = row.fetchone()
        if found is None or found["status"] is None:
            return None
        return str(found["status"]), json.loads(found["result"])

    def heard_words(self, seq: int) -> None:
        """Claude has the answer. Its words go: they can quote the user's records."""
        with transaction(self._conn):
            self._conn.execute(
                "UPDATE items SET told = 1, result = json_remove(result, '$.say') WHERE seq = ?",
                (seq,),
            )

    def held(self) -> int:
        """How many items have no answer yet."""
        row = self._conn.execute("SELECT count(*) FROM items WHERE status IS NULL").fetchone()
        return int(row[0])

    def newest(self) -> int:
        return int(self._conn.execute("SELECT coalesce(max(seq), 0) FROM items").fetchone()[0])

    def answered(self, seq: int, status: str, result: Mapping[str, object]) -> None:
        with transaction(self._conn):
            self._conn.execute(
                "UPDATE items SET status = ?, result = ?, answered_at = ? WHERE seq = ?",
                (status, json.dumps(dict(result)), format_instant(self._clock.now()), seq),
            )

    def shown(self, session: str) -> tuple[frozenset[str], bool]:
        """What this PC's hooks put into the session's context since its latest card, as record
        ids; and whether that card is among the items still here. If not, the copy knows what
        came before (`core.injections.seen_refs`, the same rule)."""
        rows = self._conn.execute(
            "SELECT body FROM items WHERE session = ? AND kind = ? ORDER BY seq DESC",
            (session, SHOWN),
        )
        refs: set[str] = set()
        for (body,) in rows:
            shown = json.loads(body)
            refs.update(shown["refs"])
            if shown["source"] == "card":
                return frozenset(refs), True
        return frozenset(refs), False

    def folder(self, session: str) -> str | None:
        """Where the session was first seen, for one the copy doesn't have yet."""
        row = self._conn.execute(
            "SELECT body FROM items WHERE session = ? AND kind = 'hook' ORDER BY seq LIMIT 1",
            (session,),
        ).fetchone()
        return None if row is None else json.loads(row["body"])["seen"].get("cwd") or None

    def notices(self, session: str) -> dict[int, list[str]]:
        """Item → the notices in its answer that Claude hasn't got. Those from before the
        session's last end are too old: there was no next prompt."""
        rows = self._conn.execute(
            "SELECT seq, result FROM items WHERE session = :s AND told = 0 AND status = 'applied' "
            "AND seq > coalesce((SELECT max(seq) FROM items WHERE session = :s AND kind = 'hook' "
            "AND json_extract(body, '$.seen.event') = 'SessionEnd'), 0) ORDER BY seq",
            {"s": session},
        )
        found = {row["seq"]: json.loads(row["result"]).get("notices") for row in rows}
        return {seq: names for seq, names in found.items() if names}

    def told(self, seqs: Iterable[int]) -> None:
        with transaction(self._conn):
            self._conn.executemany("UPDATE items SET told = 1 WHERE seq = ?", [(s,) for s in seqs])

    def drop_notices(self, session: str, before: int) -> None:
        """The server ended the session for good: those of earlier items have no reader."""
        with transaction(self._conn):
            self._conn.execute(
                "UPDATE items SET told = 1 WHERE session = ? AND seq < ?", (session, before)
            )

    def skip(self, seq: int) -> bool:
        """Give an unanswered item up: the server stores it as failed and goes on."""
        with transaction(self._conn):
            cur = self._conn.execute(
                "UPDATE items SET skip = 1 WHERE seq = ? AND status IS NULL", (seq,)
            )
        return cur.rowcount == 1

    def transcripts(self) -> dict[str, Path]:
        """Session → Claude Code's own file of it, for those still here."""
        rows = self._conn.execute(
            "SELECT session, json_extract(body, '$.transcript') AS path FROM items "
            "WHERE kind = 'hook' AND session IS NOT NULL ORDER BY seq"
        )
        return {row["session"]: Path(row["path"]) for row in rows if row["path"]}

    def forgot(self) -> str | None:
        found = self._conn.execute("SELECT forgot FROM outbox").fetchone()[0]
        return None if found is None else str(found)

    def has_forgotten(self, digest: str) -> None:
        with transaction(self._conn):
            self._conn.execute("UPDATE outbox SET forgot = ?", (digest,))

    def drop(self, sessions: Iterable[str]) -> int:
        """Delete what the server has of these sessions; how many items."""
        with transaction(self._conn):
            return self._conn.executemany(
                "DELETE FROM items WHERE session = ? AND status IS NOT NULL",
                [(session,) for session in sessions],
            ).rowcount

    def forget(self, sessions: Iterable[str]) -> bool:
        """Take the texts out of what the server has: any of them may quote a forgotten record.
        A server restored from an older backup gets the items without them (a reply's last text
        is in the transcript too), and a `remember` or `fix` not at all. `sessions`: those
        forgotten as a whole. False: something had to stay, for Claude or for the server. The
        caller scrubs the file (`forget.scrub_file`)."""
        old = format_instant(self._clock.now() - WORDS_KEPT)
        self.drop(sessions)
        with transaction(self._conn):
            self._conn.execute(
                "DELETE FROM items WHERE kind IN ('remember', 'fix') AND status IS NOT NULL "
                "AND (told = 1 OR answered_at < ?)",
                (old,),
            )
            self._conn.execute(
                "UPDATE items SET body = json_set(body, '$.seen.message', NULL) "
                "WHERE kind = 'hook' AND status IS NOT NULL "
                "AND json_extract(body, '$.seen.message') IS NOT NULL"
            )
        left = self._conn.execute(
            "SELECT 1 FROM items WHERE status IS NULL OR kind IN ('remember', 'fix') LIMIT 1"
        )
        return left.fetchone() is None

    def prune(self) -> None:
        """Delete what was answered more than `KEPT` ago, and answers in words nobody read."""
        now = self._clock.now()
        with transaction(self._conn):
            self._conn.execute(
                "DELETE FROM items WHERE answered_at < ?", (format_instant(now - KEPT),)
            )
            self._wipe_unread()

    def _wipe_unread(self) -> None:
        """Answers in words that Claude no longer waits for."""
        self._conn.execute(
            "UPDATE items SET result = json_remove(result, '$.say') "
            "WHERE answered_at < ? AND json_extract(result, '$.say') IS NOT NULL",
            (format_instant(self._clock.now() - WORDS_KEPT),),
        )

    def contact(self) -> Contact:
        row = self._conn.execute("SELECT * FROM outbox").fetchone()
        return Contact(
            parse_instant(row["heard_at"]) if row["heard_at"] else None,
            row["clock_off_s"],
            json.loads(row["stopped"]) if row["stopped"] else None,
            row["older"],
            row["contacts"],
            row["taken"],
        )

    def heard(self, clock_off_s: int, older: str | None = None) -> None:
        """A contact in which the server took everything there was. `older`: this side or that
        one is too old, so no new copy came (`pc`, `server`)."""
        with transaction(self._conn):
            self._conn.execute(
                "UPDATE outbox SET heard_at = ?, clock_off_s = ?, stopped = NULL, older = ?, "
                "contacts = contacts + 1, "
                "taken = (SELECT coalesce(max(seq), 0) FROM items WHERE status IS NOT NULL)",
                (format_instant(self._clock.now()), clock_off_s, older),
            )

    def stopped(self, why: Mapping[str, object]) -> None:
        """A contact that left items behind. `why`: codes, numbers and type names only."""
        with transaction(self._conn):
            self._conn.execute(
                "UPDATE outbox SET stopped = ?, contacts = contacts + 1", (json.dumps(dict(why)),)
            )


def open_outbox(home: Path, clock: Clock) -> sqlite3.Connection:
    """The connection for `Outbox`; makes the file the first time. Hooks that do so at once
    wait for each other here: SQLite's own busy timeout doesn't cover the change to WAL."""
    until = time.monotonic() + OPEN_WAIT_S
    while True:
        try:
            return _open(home, clock)
        except sqlite3.OperationalError as exc:
            if not is_busy(exc) or time.monotonic() >= until:
                raise
            time.sleep(0.02)


def _open(home: Path, clock: Clock) -> sqlite3.Connection:
    conn = connect(home / OUTBOX_NAME)
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version > _VERSION:
            raise SchemaTooNewError(version, _VERSION)
        if version == 0:
            with transaction(conn):  # two hooks at once: the second finds it made
                if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
                    for statement in _SCHEMA.split(";\n"):
                        if statement.strip():
                            conn.execute(statement)
                    conn.execute(
                        "INSERT INTO outbox (uuid, created_at) VALUES (?, ?)",
                        (new_uuid(), format_instant(clock.now())),
                    )
                    conn.execute(f"PRAGMA user_version = {_VERSION}")
        return conn
    except BaseException:
        conn.close()
        raise
