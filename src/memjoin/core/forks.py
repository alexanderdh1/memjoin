"""Forked and resumed sessions under a new id (design chunk 2, "Resume"; wave 2, A2.3).

A fork (`claude --resume <id> --fork-session`) starts its transcript with the parent's lines:
the same entry `uuid`s, `sessionId` rewritten, original timestamps; nothing names the parent.
Without a link those lines are batched once in the parent and again in the fork.

Rules:
- `link()` runs first in every `BatchBuilder.next`. It looks at pending sessions without a
  parent (not forgotten, with a readable copy). The probe is the first `PROBES` string `uuid`
  values of the copy that aren't forgotten; lines without one are passed over.
- A parent candidate has the same `cwd` text, isn't forgotten, and comes strictly before the
  child by `(started_at, id)`: no cycle is possible, and an import (whose start is its first
  line's time, so a fork ties with its parent) falls back to the id. A cheap byte search for
  a probe picks the copies worth parsing; the overlap counts parsed `uuid` fields only, so a
  uuid quoted in message text is no link.
- The parent is the candidate with the largest overlap (at least 1); a tie goes to the latest,
  whose copy then holds the same lines. Once stored, a parent never changes.
- `inherited(session)` is the parent's copy's uuids: the readers skip them (batch, pre-filter,
  apply's user lines). The parent's copy holds its own ancestors' lines too.

Accepted edges: a parent whose copy expired (one year) or lags (a fork of a session that is
still going, copied before the fork) leaves those lines read twice; a folder spelled another
way (case, slashes) isn't matched; a parent that was skipped or failed takes the shared lines
with it, so they are never read; an unlinked pending session is probed again at each `next()`
(a byte search per earlier copy of its folder). Only `next()` links, so `memjoin import`'s
token estimate counts an imported fork's inherited lines; its batch doesn't.
"""

import json
import sqlite3
from pathlib import Path

from memjoin.core.db import transaction
from memjoin.core.sessions import Session
from memjoin.core.transcripts import copy_path

PROBES = 3


class Forks:
    def __init__(self, conn: sqlite3.Connection, transcripts: Path) -> None:
        self._conn = conn
        self._transcripts = transcripts
        self._parsed: dict[str, list[str]] = {}  # ext_id -> its readable copy's uuids, in order

    def link(self) -> list[tuple[int, int]]:
        """Find and store the parent of each pending session that has none; returns the
        (child id, parent id) pairs stored now. Parses are cached until the next `link()`:
        `--auto` keeps one builder across rounds while copies are made."""
        self._parsed.clear()
        forgotten = self._forgotten()
        rows = self._conn.execute(
            "SELECT id, ext_id, cwd, started_at FROM sessions WHERE status = 'pending' "
            "AND parent_id IS NULL AND forgotten_at IS NULL ORDER BY started_at, id"
        ).fetchall()
        linked = []
        for row in rows:
            parent = self._find(row, forgotten)
            if parent is None:
                continue
            with transaction(self._conn):
                cur = self._conn.execute(
                    "UPDATE sessions SET parent_id = ? WHERE id = ? AND parent_id IS NULL",
                    (parent, row["id"]),
                )
            if cur.rowcount:
                linked.append((row["id"], parent))
        return linked

    def parent_of(self, session_id: int) -> int | None:
        """The stored parent, else the one the link rule finds now, not stored: `forget` asks
        for any session, linked or not yet (wave 2, A1.R5)."""
        row = self._conn.execute(
            "SELECT id, ext_id, cwd, started_at, parent_id FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        if row["parent_id"] is not None:
            return int(row["parent_id"])
        return self._find(row, self._forgotten())

    def copy_uuids(self, session_id: int) -> frozenset[str]:
        """The uuids of a session's copy; empty when it can't be read."""
        row = self._conn.execute(
            "SELECT ext_id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return frozenset(self._entries(row[0]) or ()) if row is not None else frozenset()

    def inherited(self, session: Session) -> frozenset[str]:
        """The uuids of the parent's copy, which the readers skip; empty without a parent or
        when its copy can't be read."""
        return frozenset() if session.parent_id is None else self.copy_uuids(session.parent_id)

    def _find(self, row: sqlite3.Row, forgotten: frozenset[str]) -> int | None:
        entries = self._entries(row["ext_id"])
        if not entries:
            return None
        probes = [u for u in entries if u not in forgotten][:PROBES]
        return self._parent(row, frozenset(entries), probes) if probes else None

    def _forgotten(self) -> frozenset[str]:
        return frozenset(
            r[0] for r in self._conn.execute("SELECT entry_uuid FROM forgotten_entries")
        )

    def _parent(self, child: sqlite3.Row, entries: frozenset[str], probes: list[str]) -> int | None:
        candidates = self._conn.execute(
            "SELECT id, ext_id FROM sessions WHERE cwd = ? AND forgotten_at IS NULL "
            "AND (started_at < ? OR (started_at = ? AND id < ?)) ORDER BY started_at, id",
            (child["cwd"], child["started_at"], child["started_at"], child["id"]),
        ).fetchall()
        needles = [json.dumps(p).encode() for p in probes]
        best, most = None, 0
        for candidate in candidates:
            raw = self._bytes(candidate["ext_id"])
            if raw is None or not any(needle in raw for needle in needles):
                continue
            overlap = len(entries.intersection(self._entries(candidate["ext_id"]) or ()))
            if overlap and overlap >= most:  # oldest first: a tie goes to the latest
                best, most = int(candidate["id"]), overlap
        return best

    def _bytes(self, ext_id: str) -> bytes | None:
        try:
            return copy_path(self._transcripts, ext_id).read_bytes()
        except OSError, ValueError:
            return None

    def _entries(self, ext_id: str) -> list[str] | None:
        """The string `uuid` of each complete line of the copy, in order; None if unreadable
        (not cached: the copy may come)."""
        if ext_id not in self._parsed:
            raw = self._bytes(ext_id)
            if raw is None:
                return None
            self._parsed[ext_id] = _uuids(raw)
        return self._parsed[ext_id]


def _uuids(raw: bytes) -> list[str]:
    text = raw.decode("utf-8", errors="replace").removeprefix("﻿")
    found = []
    for line in text.split("\n")[:-1]:  # the last part is a partial line or ""
        try:
            entry = json.loads(line)
        except ValueError, RecursionError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("uuid"), str):
            found.append(entry["uuid"])
    return found
