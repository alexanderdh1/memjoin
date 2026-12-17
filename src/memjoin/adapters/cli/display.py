"""`memjoin-display`: Claude Code's `MessageDisplay` hook (phase 4 cycle 13; Decisions,
"Phase 4 cycle 13 spike" and "Cycle 13: show only the estimate, in words").

Replaces, on screen only, Claude's `memjoin: task+ …` line with `Task: <title> · about 15 min`
(`core.task_line`). What Claude and the transcript see keep the original, so the prediction
stays where only the user sees it. Not registered by the plugin since 0.1.13: one
`MessageDisplay` hook in the user's settings starts it, for every streamed batch or (through a
dispatcher) only for one holding a mark (D-043).

- **Fast:** a batch whose raw bytes hold neither `task+` nor `estimate \\"` (the word, a
  space and the JSON-escaped quote) is answered (no output) before anything but the stdlib
  and `memjoin.core.version` is imported, so most calls cost only the bare start; prose that
  merely says "estimate" stays fast. A mark written as a JSON escape (`\\u002b`), a tab after
  `estimate`, or a line split across two batches is missed and shows as written.
- **An estimate** (plan 0014): `memjoin: estimate "Lesson 12" reading 45m` shows as
  `Estimate: Lesson 12 · about 30 min`, and as `· no estimate yet` under 3 samples and
  whenever the hook can't predict (no data dir, an outdated schema, any failure past the
  payload): then only the estimate lines change, every task line stays as written. Never the
  raw number.
- **Read-only:** the database is opened `mode=ro`, once per batch and only when a task start
  needs a number, with a short busy timeout (calls overlap, and Stop writes meanwhile).
- **Fail open:** any problem shows the original text (no output) and, past the fast check in
  a set-up data dir, appends one line without content to `logs/hook-errors.log`. The same
  calls append their duration to `logs/hook-times.log`. Exit code 0 always.
- **The correction off** (D-048, `[estimates] correct = false`): every task and estimate line
  shows Claude's raw number marked `uncorrected`, and neither the database nor a copy is read.
- **A preview:** the number is predicted from the database as it is now; the Stop hook
  stores its own when it registers the task, which may differ if a task finished meanwhile.
"""

import os
import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # the fast path imports none
    import sqlite3
    from pathlib import Path

    from memjoin.core.marker import TaskStart

EVENT = "MessageDisplay"
MARK = b"task+"
ESTIMATE_MARK = b'estimate \\"'  # as JSON carries `estimate "`
BUSY_TIMEOUT_S = 0.2
REPEAT_S = 60  # the same error again within this many seconds isn't logged again
TAIL_BYTES = 512


class NoCopy(Exception):
    """This PC's memory is on a server, and no copy has come yet."""


def main(stdin: bytes, *, env: Mapping[str, str], now: datetime, started: float) -> str | None:
    """The hook's stdout (one JSON object), or None to show the original text."""
    if MARK not in stdin and ESTIMATE_MARK not in stdin:
        return None
    return _display(stdin, env, now, started)


def _display(stdin: bytes, env: Mapping[str, str], now: datetime, started: float) -> str | None:
    import contextlib
    import json

    from memjoin.adapters.cli.common import log_error
    from memjoin.adapters.cli.hook import OutdatedSchema, record_time
    from memjoin.core.config import load_config, sends
    from memjoin.core.copies import read_copy
    from memjoin.core.migrate import packaged_migrations, schema_version
    from memjoin.core.paths import CONFIG_NAME, DB_NAME, data_dir
    from memjoin.core.task_line import display_text
    from memjoin.core.tasks import predict_start

    home = data_dir(env)
    stage = "config"
    conn: sqlite3.Connection | None = None
    delta: object = None
    try:
        config = load_config(home / CONFIG_NAME)[0]
        if not config.correct:  # D-048: Claude's own numbers, so no database and no copy
            return _uncorrected(stdin)
        elsewhere = sends(home, config)  # it has a copy; an old `memory.db` isn't the memory
        if not elsewhere and not (home / DB_NAME).is_file():
            return _estimates_only(stdin, None)  # not set up: nothing logged, nothing created
        stage = "payload"
        payload = json.loads(stdin.decode("utf-8-sig", errors="replace"))
        delta = _delta(stdin, payload)
        session = payload.get("session_id")
        model: str | None = None

        def centre(start: TaskStart) -> float | None:
            nonlocal conn, model
            if conn is None:
                schema = len(packaged_migrations())
                if elsewhere:
                    found = read_copy(home, schema)
                    if found is None:
                        raise NoCopy("the first contact brings one")
                    conn = found[0]
                else:
                    conn = _open(home / DB_NAME)
                    if schema_version(conn) != schema:
                        raise OutdatedSchema("the next hook migrates the database")
                model = _model(conn, session)
            return predict_start(conn, start, model=model).combined

        stage = "display"
        text = display_text(delta, centre, accepts=_accepts)
        return None if text is None else _output(text)
    except Exception as exc:
        if not isinstance(exc, NoCopy) and not _logged_recently(
            home, now, stage, type(exc).__name__
        ):
            log_error(home, now, EVENT, stage, exc)
        return _estimates_only(stdin, delta)
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
        record_time(home, EVENT, int((time.perf_counter() - started) * 1000), now)


def _estimates_only(stdin: bytes, delta: object) -> str | None:
    """The hook's output with only the estimate lines rewritten, to `no estimate yet`, or None:
    the fallback when nothing can be predicted (plan 0014). `delta` None: read it from the
    payload. Raises nothing and logs nothing."""
    import json

    from memjoin.core.task_line import display_text

    try:
        if delta is None:
            payload = json.loads(stdin.decode("utf-8-sig", errors="replace"))
            delta = payload.get("delta") if isinstance(payload, dict) else None
        if not isinstance(delta, str):
            return None
        text = display_text(delta, _no_centre, tasks=False)
        return None if text is None else _output(text)
    except Exception:
        return None


def _uncorrected(stdin: bytes) -> str | None:
    """The hook's output with the correction off (D-048), or None: any problem shows the
    original text, and nothing is logged, as nothing here touches the memory."""
    from memjoin.core.task_line import display_text

    try:
        text = display_text(_delta(stdin), _no_centre, accepts=_accepts, correct=False)
    except Exception:
        return None
    return None if text is None else _output(text)


def _delta(stdin: bytes, payload: object = None) -> str:
    """The payload's text; `payload` already parsed, or None to parse `stdin`."""
    import json

    if payload is None:
        payload = json.loads(stdin.decode("utf-8-sig", errors="replace"))
    delta = payload.get("delta") if isinstance(payload, dict) else None
    if not isinstance(delta, str):
        raise ValueError("the payload has no delta")
    return delta


def _no_centre(_: TaskStart) -> None:
    return None


def _accepts(start: TaskStart) -> bool:
    """Whether the Stop hook would store this start: a refused one shows as written."""
    from memjoin.core.tasks import start_refused

    return not start_refused(start)


def _output(text: str) -> str:
    import json

    output = {"hookSpecificOutput": {"hookEventName": EVENT, "displayContent": text}}
    return json.dumps(output)  # ASCII: safe on any console code page


def _logged_recently(home: Path, now: datetime, stage: str, kind: str) -> bool:
    """Whether the error log's last line is this same error, at most `REPEAT_S` before `now`
    (wave 2, 0.6: a reply makes many batches, and an outdated schema failed every one). Only a
    well-formed line counts; anything odd, or no log, logs as before."""
    from memjoin.core.clock import parse_instant
    from memjoin.core.paths import ERROR_LOG

    try:
        with (home / ERROR_LOG).open("rb") as handle:
            size = handle.seek(0, 2)
            handle.seek(max(0, size - TAIL_BYTES))
            tail = handle.read().decode("utf-8", errors="replace")
        lines = tail.splitlines()
        if size > TAIL_BYTES:
            lines = lines[1:]  # the first may be cut
        if not lines:
            return False
        parts = lines[-1].split()
        if len(parts) != 4 or parts[1:] != [EVENT, stage, kind]:
            return False
        age = (now - parse_instant(parts[0])).total_seconds()
        return 0 <= age <= REPEAT_S
    except Exception:  # unreadable, odd or future: log it
        return False


def _open(path: Path) -> sqlite3.Connection:
    import sqlite3

    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_S, autocommit=True)
    conn.row_factory = sqlite3.Row
    return conn


def _model(conn: sqlite3.Connection, session: object) -> str | None:
    """The model of the session showing this reply, as SessionStart stored it."""
    if not isinstance(session, str) or not session:
        return None
    row = conn.execute("SELECT model FROM sessions WHERE ext_id = ?", (session,)).fetchone()
    return row[0] if row is not None and isinstance(row[0], str) else None


def run() -> None:
    started = time.perf_counter()
    now = datetime.now(UTC)
    try:
        stdin = b"" if sys.stdin is None else sys.stdin.buffer.read()
        out = main(stdin, env=os.environ, now=now, started=started)
        if out is not None:
            sys.stdout.buffer.write(out.encode("ascii"))
            sys.stdout.flush()
    except Exception:  # never break the display: the original text shows
        pass
    finally:
        from memjoin.adapters.cli.streams import settle_stdout  # here: the fast path stays light

        settle_stdout()  # a closed pipe must not turn exit 0 into 120 (wave 2, A2.11)
        sys.exit(0)


if __name__ == "__main__":
    run()
