"""The injection log, and what a tool's output costs in context (design chunk 8)."""

import json
import sqlite3
from datetime import UTC, datetime

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation
from memjoin.core.injections import record_tool_output
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tokens import HeuristicTokenCounter

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)


def session(conn: sqlite3.Connection) -> int:
    s = Sessions(conn, FixedClock(T0))
    return s.start("a", cwd="/x", transcript_src=None, source=StartSource.STARTUP).id


def rows(conn: sqlite3.Connection) -> list[tuple[object, ...]]:
    return [
        tuple(r)
        for r in conn.execute(
            "SELECT session_id, source, at, tokens, chars, refs, truncated FROM injection_log"
        )
    ]


@pytest.mark.parametrize(
    ("tool", "text", "refs", "truncated"),
    [
        ("remember", "saved f1", ["f1"], False),
        ("fix", "corrected f1 → f2 · from r1 …", ["f1", "f2"], True),
        ("fix", "memjoin: the fact text is empty", [], False),
    ],
)
def test_tool_output_is_logged_with_its_size(
    conn: sqlite3.Connection, tool: str, text: str, refs: list[str], truncated: bool
) -> None:
    sid = session(conn)
    counter = HeuristicTokenCounter()
    record_tool_output(
        conn,
        FixedClock(T0),
        counter,
        session_id=sid,
        tool=tool,
        text=text,
        refs=refs,
        truncated=truncated,
    )
    assert rows(conn) == [
        (
            sid,
            f"tool:{tool}",
            "2026-11-01T09:00:00Z",
            counter.count(text),
            len(text),
            json.dumps(refs),
            int(truncated),
        )
    ]


@pytest.mark.parametrize("tool", ["", "Remember", "fix;drop"])
def test_bad_tool_name_is_refused(conn: sqlite3.Connection, tool: str) -> None:
    sid = session(conn)
    with pytest.raises(InvalidOperation):
        record_tool_output(
            conn,
            FixedClock(T0),
            HeuristicTokenCounter(),
            session_id=sid,
            tool=tool,
            text="x",
            refs=[],
            truncated=False,
        )
    assert rows(conn) == []
