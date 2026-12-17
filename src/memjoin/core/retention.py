"""Transcript retention (design chunk 2, "Transcript copies"): a copy is deleted one year after
its session was finished. What was learned stays; only the raw text goes.

- **Finished** = the later of `sessions.ended_at` and the newest `finished_at` of any run that
  read the session (whatever that run's status), so a session a revert skipped last week keeps
  its copy for `requeue` even if it ended long ago. Only `done` and `skipped` sessions that
  have ended expire: a going one never does (slice 6b), even when a checkpoint run read it
  long ago.
- The selection uses status and time, never `copied_at`: a crash between a copy and
  `mark_copied` leaves a file with `copied_at` NULL, and it must expire too. Leftover temp files
  of a crashed copy (`.<ext_id>.*.tmp`) go with it.
- The status is checked again, in the same transaction that clears `copied_at`, right before
  the delete: a session resumed meanwhile keeps its copy. The file calls run inside that
  short write transaction on purpose. An expired session with no file and no `copied_at`
  left is skipped without a write.
- The clock is trusted: a system clock set years ahead would expire old copies early, and
  nothing in the database can tell. `MAX_PER_RUN` bounds what one run deletes.
"""

import contextlib
import os
import sqlite3
from datetime import timedelta
from pathlib import Path

from memjoin.core.clock import Clock, format_instant
from memjoin.core.db import transaction
from memjoin.core.transcripts import copy_path

RETENTION = timedelta(days=365)
MAX_PER_RUN = 100

_FINISHED = """max(
        coalesce(s.ended_at, ''),
        coalesce((SELECT max(r.finished_at) FROM run_sessions rs
                  JOIN consolidation_runs r ON r.id = rs.run_id
                  WHERE rs.session_id = s.id), '')
      )"""
_EXPIRED = f"""
SELECT s.id, s.ext_id, s.copied_at FROM sessions s
WHERE s.status IN ('done', 'skipped') AND s.ended_at IS NOT NULL
  AND {_FINISHED} BETWEEN '0' AND ?
ORDER BY s.id
"""


def past_retention(conn: sqlite3.Connection, session_id: int, *, clock: Clock) -> bool:
    """Whether the session finished long enough ago that its copy may have expired (its
    status aside: a revert may have changed it since). `requeue` tells "expired" from "never
    copied" with it, as expiry clears `copied_at` too (slice 6 fix 17c)."""
    row = conn.execute(
        f"SELECT {_FINISHED} BETWEEN '0' AND ? FROM sessions s WHERE s.id = ?",
        (format_instant(clock.now() - RETENTION), session_id),
    ).fetchone()
    return bool(row and row[0])


def expire_transcripts(
    conn: sqlite3.Connection, transcripts_dir: Path, *, clock: Clock
) -> tuple[int, ...]:
    """Delete expired copies; return the ids of the sessions whose copy was deleted, sorted."""
    cutoff = format_instant(clock.now() - RETENTION)
    try:  # one listing: expired sessions with nothing left cost no write, run after run
        names = {entry.name for entry in os.scandir(transcripts_dir)}
    except FileNotFoundError:
        names = set()
    deleted: list[int] = []
    for row in _select(conn, cutoff):
        if len(deleted) >= MAX_PER_RUN:
            break
        try:
            path = copy_path(transcripts_dir, row["ext_id"])
        except ValueError:
            continue  # not a usable file name: there is no copy of ours
        leftover = path.name in names or any(n.startswith(f".{path.stem}.") for n in names)
        if not leftover and row["copied_at"] is None:
            continue
        if _expire(conn, row["id"], path):
            deleted.append(row["id"])
    return tuple(deleted)


def _select(conn: sqlite3.Connection, cutoff: str) -> list[sqlite3.Row]:
    return conn.execute(_EXPIRED, (cutoff,)).fetchall()


def _expire(conn: sqlite3.Connection, session_id: int, path: Path) -> bool:
    with transaction(conn):
        row = conn.execute(
            "SELECT status, ended_at FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None or row[0] not in ("done", "skipped") or row[1] is None:
            return False  # resumed since the selection, or still going
        for tmp in path.parent.glob(f".{path.stem}.*.tmp"):
            with contextlib.suppress(OSError):
                tmp.unlink()
        existed = path.is_file() and not path.is_symlink()
        if existed:
            try:
                path.unlink()
            except OSError:
                return False  # in use (Windows); retried at the next run, copied_at kept
        conn.execute("UPDATE sessions SET copied_at = NULL WHERE id = ?", (session_id,))
    return existed
