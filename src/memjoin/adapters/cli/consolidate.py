"""`memjoin consolidate next | show | apply`, `revert <run>`, `requeue <ids>` (design
chunk 9).

Stdlib and `memjoin.core` only. Stdout carries only the result (the batch, the report, the
line); every refusal is one line on stderr with exit 1, so the consolidator agent can read the
reason, fix its change list and apply again within the lease.

- `next` claims the next batch (`BatchBuilder.next` keeps the queue first: the exclude list,
  sessions without prompts, expired leases) and prints its first page, or `nothing to
  consolidate`. A batch too big for one Bash output (cycle 13a) is printed in pages; each page
  but the last ends with the `show` command for the next one.
- `show <run> --page <n>` prints one page of a running batch again (default page 1).
- `apply` reads the change list from stdin as UTF-8 (a byte order mark is allowed, invalid bytes
  are refused); the run it answers is its own `"run"` (`"r7"`), which core checks again.
- `revert` takes `r7` or `7`; `requeue` takes one or more of `s4`, `4` or `r3` (every skipped
  or failed session of run r3).
"""

import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import tzinfo
from pathlib import Path
from typing import IO

from memjoin.core.apply import Applier
from memjoin.core.auto import AutoResult
from memjoin.core.batch import BatchBuilder
from memjoin.core.changes import MAX_TEXT
from memjoin.core.clock import Clock
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.revert import Reverter
from memjoin.core.sessions import going_mark

NOTHING = "nothing to consolidate"
MAX_BYTES = 4 * MAX_TEXT  # UTF-8 needs at most 4 bytes per character
_RUN = re.compile(r"r?([1-9][0-9]{0,8})", re.ASCII)
_PAGE = re.compile(r"([1-9][0-9]{0,8})", re.ASCII)
_SESSION = re.compile(r"s?([1-9][0-9]{0,8})", re.ASCII)
_LIST_RUN = re.compile(r"r([1-9][0-9]{0,8})", re.ASCII)
_NEEDS_RUN = 'a change list is a JSON object with "run": "r7"'


class _Refused(Exception):
    pass


def dispatch(
    command: str,
    arg: str | None,
    *,
    conn: sqlite3.Connection,
    clock: Clock,
    transcripts: Path,
    zone: tzinfo | None,
    exclude: Sequence[str],
    stdin: IO[bytes] | None,
    out: IO[str],
    err: IO[str],
    page: str | None = None,
    refs: Sequence[str] = (),
    languages: Sequence[str] = ("en",),
) -> int:
    """Run one of `next`, `show`, `apply`, `revert`, `requeue`; return the exit code."""
    if command == "requeue":
        return _requeue(Reverter(conn, clock, transcripts, zone), refs, out, err)
    builder = BatchBuilder(conn, clock, transcripts, zone, languages=languages)
    try:
        if command == "next":
            batch = builder.next(exclude)
            out.write(batch.pages[0] if batch is not None else NOTHING + "\n")
        elif command == "show":
            run_id = _number(_RUN, arg, "a run id like r7")
            number = _number(_PAGE, page, "a page number like 2")
            out.write(builder.page(run_id, number))
        elif command == "apply":
            text = _decode(_read(stdin))
            report = Applier(conn, clock, transcripts, zone).apply(_list_run(text), text)
            out.write(report.render() + "\n")
        elif command == "revert":
            run_id = _number(_RUN, arg, "a run id like r7")
            out.write(Reverter(conn, clock, transcripts, zone).revert(run_id).render() + "\n")
        else:  # pragma: no cover - argparse allows only the five
            raise AssertionError(command)
    except (_Refused, InvalidOperation, RecordNotFound, StorageError) as exc:
        err.write(one_line(str(exc)) + "\n")
        return 1
    return 0


def _requeue(reverter: Reverter, refs: Sequence[str], out: IO[str], err: IO[str]) -> int:
    """Each ref in turn, each in its own transaction: a failing one is one stderr line and
    exit 1, and the refs before and after it still run. `r3` is every skipped or failed
    session of run r3, all or nothing."""
    code = 0
    for ref in refs:
        try:
            run = _LIST_RUN.fullmatch(ref)
            if run is not None:
                sessions = reverter.requeue_run(int(run[1]))
            else:
                session_id = _number(_SESSION, ref, "a session id like s4 or a run id like r3")
                sessions = [reverter.requeue(session_id)]
            out.write(
                "".join(f"s{s.id} → {s.status}{going_mark(s.ended_at is None)}\n" for s in sessions)
            )
        except (_Refused, InvalidOperation, RecordNotFound, StorageError) as exc:
            err.write(one_line(str(exc)) + "\n")
            code = 1
    return code


def _read(stdin: IO[bytes] | None) -> bytes:
    """Only `apply` reads stdin, and at most what core's character limit can hold."""
    data = stdin.read(MAX_BYTES + 1) if stdin is not None else b""
    if len(data) > MAX_BYTES:
        raise _Refused(f"the change list is over {MAX_TEXT} characters")
    return data


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise _Refused("the change list is not UTF-8") from None


def _list_run(text: str) -> int:
    """The run a change list names; the full validation is core's."""
    try:
        data = json.loads(text)
    except ValueError, RecursionError:
        raise _Refused(f"not valid JSON; {_NEEDS_RUN}") from None
    run = data.get("run") if isinstance(data, dict) else None
    match = _LIST_RUN.fullmatch(run) if isinstance(run, str) else None
    if match is None:
        raise _Refused(_NEEDS_RUN)
    return int(match[1])


def _number(pattern: re.Pattern[str], arg: str | None, what: str) -> int:
    match = pattern.fullmatch(arg) if arg is not None else None
    if match is None:
        raise _Refused(f"expected {what}")
    return int(match[1])


def one_line(text: str) -> str:
    return " ".join(text.split()) or "refused"


def auto_text(result: AutoResult) -> str:
    """What `--auto` prints: each round's report verbatim and what the call used."""
    if not result.rounds and result.failure is None:
        return NOTHING + "\n"
    lines: list[str] = []
    for number, done in enumerate(result.rounds, start=1):
        usage = done.usage
        sent = usage.input_tokens + usage.cache_created + usage.cache_read
        price = "" if usage.list_usd is None else f" · list price ${usage.list_usd:.2f}"
        lines += [
            f"round {number}",
            done.report,
            f"usage r{done.run_id}: batch {done.batch_tokens:,} tokens · sent {sent:,}"
            f" · reply {usage.output_tokens:,}{price}",
        ]
    if result.more_waiting:
        lines.append("more sessions are waiting; run memjoin consolidate --auto again")
    return "".join(f"{line}\n" for line in lines)
