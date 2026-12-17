"""The per-prompt push as the hook runs it: built, then logged (`adapters.cli.hook`)."""

import sqlite3
from datetime import tzinfo
from typing import Any

from memjoin.core.clock import Clock
from memjoin.core.injections import record_injection
from memjoin.core.push import EMPTY, Push, prompt_push


def push_for_prompt(
    conn: sqlite3.Connection, clock: Clock, zone: tzinfo | None, *, session_id: int, **kw: Any
) -> Push:
    push = prompt_push(conn, clock, zone, session_id=session_id, **kw)
    if push != EMPTY:
        record_injection(
            conn,
            clock,
            session_id=session_id,
            source="prompt",
            text=push.text,
            tokens=push.tokens,
            refs=list(push.refs),
            truncated=push.truncated,
        )
    return push
