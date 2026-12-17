"""The injection log: what memjoin put into Claude's context, and its size (design chunk 8)."""

import json
import re
import sqlite3

from memjoin.core.clock import Clock, format_instant
from memjoin.core.db import transaction
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import new_uuid
from memjoin.core.tokens import TokenCounter

_SOURCE = re.compile(r"card|prompt|tool:[a-z_]+", re.ASCII)


def record_injection(
    conn: sqlite3.Connection,
    clock: Clock,
    *,
    session_id: int,
    source: str,
    text: str,
    tokens: int,
    refs: list[str],
    truncated: bool,
) -> None:
    """Log one injection; `chars` is the text's length."""
    record_size(
        conn,
        clock,
        session_id=session_id,
        source=source,
        chars=len(text),
        tokens=tokens,
        refs=refs,
        truncated=truncated,
    )


def record_size(
    conn: sqlite3.Connection,
    clock: Clock,
    *,
    session_id: int,
    source: str,
    chars: int,
    tokens: int,
    refs: list[str],
    truncated: bool,
) -> None:
    """The same without the text (another PC's, which never sends it)."""
    if not _SOURCE.fullmatch(source):
        raise InvalidOperation(f"unknown injection source {source!r}")
    try:
        with transaction(conn):
            conn.execute(
                "INSERT INTO injection_log (uuid, session_id, source, at, tokens, chars, refs, "
                "truncated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    new_uuid(),
                    session_id,
                    source,
                    format_instant(clock.now()),
                    tokens,
                    chars,
                    json.dumps(refs),
                    int(truncated),
                ),
            )
    except sqlite3.IntegrityError as exc:
        raise InvalidOperation(f"refused by the database: {exc}") from exc


def record_tool_output(
    conn: sqlite3.Connection,
    clock: Clock,
    counter: TokenCounter,
    *,
    session_id: int,
    tool: str,
    text: str,
    refs: list[str],
    truncated: bool,
) -> None:
    """Log what an MCP tool answered (an answer or an error) as source `tool:<name>`."""
    record_injection(
        conn,
        clock,
        session_id=session_id,
        source=f"tool:{tool}",
        text=text,
        tokens=counter.count(text),
        refs=refs,
        truncated=truncated,
    )


def seen_refs(conn: sqlite3.Connection, session_id: int) -> frozenset[str]:
    """Every ref the session's context holds: all rows from its latest card on (a compaction
    injects a new card), or all its rows if it has no card. Rows are ordered by id, not time:
    several land in the same second. Non-text refs are skipped."""
    since = conn.execute(
        "SELECT coalesce(max(id), 0) FROM injection_log WHERE session_id = ? AND source = 'card'",
        (session_id,),
    ).fetchone()[0]
    refs: set[str] = set()
    for (raw,) in conn.execute(
        "SELECT refs FROM injection_log WHERE session_id = ? AND id >= ?", (session_id, since)
    ):
        refs.update(r for r in json.loads(raw) if isinstance(r, str))
    return frozenset(refs)
