"""`memjoin forget` on a PC whose memory is on a server (plan 0015, slice 7a): what is left of it
in the copies and in `outbox.db`. Runs at the end of a contact, when the newest copy no longer
holds what was forgotten but says that something was (`core.forgotten`)."""

import sqlite3
from contextlib import closing
from pathlib import Path

from memjoin.core.copies import read_copy, sweep_old
from memjoin.core.errors import StorageError
from memjoin.core.forget import scrub_file
from memjoin.core.forgotten import Forgotten, read
from memjoin.core.migrate import packaged_migrations
from memjoin.core.outbox import Outbox
from memjoin.core.paths import DB_NAME

OLD_MEMORY = (DB_NAME, "transcripts", "backups", "export", ".git")  # .git: the export's history


def in_copy(home: Path) -> tuple[Forgotten, tuple[str, ...]]:
    """What this PC's copy says was forgotten, and Claude Code's ids of the sessions among it.
    Nothing without a copy this code can read."""
    try:
        found = read_copy(home, len(packaged_migrations()))
        if found is None:
            return Forgotten(), ()
        with closing(found[0]) as copy:
            rows = copy.execute("SELECT ext_id FROM sessions WHERE forgotten_at IS NOT NULL")
            return read(copy), tuple(row[0] for row in rows)
    except StorageError, sqlite3.Error, OSError:
        return Forgotten(), ()


def forget_here(conn: sqlite3.Connection, outbox: Outbox, home: Path) -> bool:
    """Whether this PC holds nothing any more of what its copy calls forgotten. What can't be
    cleaned now (a hook reads an old copy) is tried again at the next contact. `conn`: the
    outbox's own."""
    forgotten, sessions = in_copy(home)
    if not forgotten.records:
        return True
    if outbox.forgot() == forgotten.digest():  # a forgotten session may have gone on since
        return not outbox.drop(sessions) or scrub_file(conn)
    clean = outbox.forget(sessions)
    clean = sweep_old(home) and clean
    if not (scrub_file(conn) and clean):
        return False
    outbox.has_forgotten(forgotten.digest())
    return True


def old_memory(home: Path) -> list[str]:
    """What still lies here of the memory this PC had before the move."""
    aside = sorted(path.name for path in home.glob("*-before-server-*"))
    return [name for name in OLD_MEMORY if (home / name).exists()] + aside
