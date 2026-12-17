"""Unattended consolidation: `memjoin consolidate --auto` (design chunk 9; phase 4 cycle 8).

The same contract as the `/consolidate` skill: the model proposes a change list, `Applier`
validates and writes it. Up to `MAX_ROUNDS` batches, one provider call each; the first failure
stops the rounds.

**The run's own session.** The provider's prompt is a batch of old sessions, and a logged child
would copy it into the data dir as a session of its own. The transcript reader drops it today,
because Claude Code doesn't mark a `-p` prompt as typed by a human, but memory must not depend
on that marking. So the provider turns hooks off, and every call is checked anyway, right after
the provider returns and before anything is applied: a session row with the call's id, or a new
one in the child's folder, means the isolation failed. The row is skipped and closed (a closed
session can't be queued again by a late `SessionEnd` or checkpoint; its copy, if any, stays on
disk), the list is not applied and the rounds stop. No attempt is counted, so `logs/auto-stopped`
ends the repeat instead: `--auto` refuses until `--auto --resume`, or a timer would pay for the
same batch on every tick.

**What counts against a session.** A failed call is the batch's fault or not (`ProviderFailed`):
no login, limits or a missing command give the batch back with no attempt counted; a timeout or
an answer that can't be used counts one, so a batch nobody can answer ends `failed` after
`MAX_ATTEMPTS` instead of being paid for on every run. There is no retry within a run (a retry
sends the whole batch again), with one exception (wave 2, A4.R4; owner, 2026-11-13): a list
refused only because the write scan refused summaries is sent back once, the batch plus a
note naming the rules (never the refused text); the first call logs `retried`.

**The log** gets one line per call with numbers and a fixed outcome word, never text from the
batch, the report or the provider. `batch_tokens` is memjoin's estimate of the batch; the other
numbers are what the provider reports, and `list_usd` is its price at list rates, which isn't
necessarily what the user's plan is charged.
"""

import contextlib
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Protocol

from memjoin.core.apply import Applier, RefusedSummaries
from memjoin.core.batch import BATCH_TOKENS, Batch, BatchBuilder
from memjoin.core.clock import Clock, format_instant, parse_instant
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.ids import new_uuid
from memjoin.core.paths import AUTO_STOPPED
from memjoin.core.queue import Queue

MAX_ROUNDS = 5  # as the /consolidate skill
PROVIDER = "claude-p"
PROMPT_FILE = "consolidate_prompt.md"
_REFUSED = (InvalidOperation, RecordNotFound, StorageError)
OWN_SESSION = "own-session"
TOO_BIG = "too-big"
CRASHED = "crashed"
FAILURES = ("unavailable", "bad-answer", "refused", OWN_SESSION, TOO_BIG, CRASHED)
RETRIED = "retried"  # a call whose list the scan refused for its summaries; one retry follows
RETRY_NOTE = (
    "\n## your answer was refused\n"
    "{reason}\nSend the whole change list again, with those summaries said another way.\n"
)
# A batch the model can't take in at all (its window, minus the rules and the answer): such a
# batch failed as `unavailable` on every run and blocked the queue (wave 2, A4.8). Batches are
# about 40k tokens; only a single huge turn, which is never cut, can reach this. Heuristic
# tokens (3.2 characters each, an overcount for prose): the rest of a 200k window is for the
# rules and the answer.
MAX_BATCH_TOKENS = 150_000
_LOG_LINE = re.compile(
    rf"(\S+) r([1-9][0-9]{{0,8}}) (ok|{RETRIED}|{'|'.join(FAILURES)}) batch_tokens=[0-9]+( .*)?",
    re.ASCII,
)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    cache_created: int = 0
    cache_read: int = 0
    output_tokens: int = 0
    list_usd: float | None = None
    model: str | None = None

    def plus(self, other: Usage) -> Usage:
        """Two calls of one round (a retry, A4.R4): what the round cost in all."""
        prices = [p for p in (self.list_usd, other.list_usd) if p is not None]
        return Usage(
            self.input_tokens + other.input_tokens,
            self.cache_created + other.cache_created,
            self.cache_read + other.cache_read,
            self.output_tokens + other.output_tokens,
            sum(prices) if prices else None,
            other.model or self.model,
        )


@dataclass(frozen=True)
class Proposal:
    change_list: str
    usage: Usage


class ProviderFailed(Exception):
    """The call gave no usable change list. `batch_fault`: the batch counts one more attempt."""

    def __init__(self, message: str, *, batch_fault: bool, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.batch_fault = batch_fault
        self.usage = usage


class LLMProvider(Protocol):
    model: str

    def propose(self, batch_text: str, session_id: str) -> Proposal:
        """A change list for the batch. `session_id` identifies the call, for the own-session
        check; raises `ProviderFailed`."""
        ...


@dataclass(frozen=True)
class AutoRound:
    run_id: int
    report: str
    batch_tokens: int
    usage: Usage


@dataclass(frozen=True)
class AutoResult:
    rounds: list[AutoRound]
    failure: str | None
    more_waiting: bool
    outcome: str | None = None  # the failing call's word, one of `FAILURES`


@dataclass(frozen=True)
class LogLine:
    at: str
    run_id: int
    outcome: str


def stopped_since(home: Path) -> str | None:
    """When a run last logged a session of its own, or None. The file's existence is the signal;
    its content is only shown, so anything but an instant reads as unknown."""
    try:
        text = (home / AUTO_STOPPED).read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError, NotADirectoryError:
        return None
    except OSError:  # there, but unreadable
        return "an unknown time"
    try:
        parse_instant(text)
    except ValueError:
        return "an unknown time"
    return text


def mark_stopped(home: Path, clock: Clock) -> None:
    path = home / AUTO_STOPPED
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_instant(clock.now()), encoding="utf-8")


def clear_stopped(home: Path) -> None:
    (home / AUTO_STOPPED).unlink(missing_ok=True)


def parse_log_line(line: str) -> LogLine | None:
    """A line `_Rounds._write` wrote, or None for any other shape."""
    match = _LOG_LINE.fullmatch(line.strip())
    if match is None:
        return None
    try:
        parse_instant(match[1])
    except ValueError:
        return None
    return LogLine(match[1], int(match[2]), match[3])


def run_auto(
    conn: sqlite3.Connection,
    clock: Clock,
    transcripts: Path,
    zone: tzinfo | None,
    *,
    exclude: Sequence[str],
    languages: Sequence[str],
    provider: LLMProvider,
    own_cwd: str,
    log: Callable[[str], None],
    budget: int = BATCH_TOKENS,
) -> AutoResult:
    """Up to `MAX_ROUNDS` batches. `own_cwd` is the folder the provider's process runs in."""
    queue = Queue(conn, clock, transcripts)
    builder = BatchBuilder(conn, clock, transcripts, zone, languages=languages)
    rounds = _Rounds(queue, Applier(conn, clock, transcripts, zone), clock, provider, own_cwd, log)
    done: list[AutoRound] = []
    for _ in range(MAX_ROUNDS):
        batch = builder.next(exclude, budget=budget, provider=PROVIDER, model=provider.model)
        if batch is None:
            return AutoResult(done, None, False)
        try:
            result = rounds.one(batch)
        except BaseException:  # Ctrl-C included: don't keep the sessions claimed for an hour
            queue.abandon_run(batch.run_id, count_attempt=False)
            raise
        if isinstance(result, _Stop):
            return AutoResult(done, result.why, False, result.outcome)
        done.append(result)
    queue.prefilter(exclude)
    return AutoResult(done, None, bool(queue.candidates()))


@dataclass(frozen=True)
class _Stop:
    outcome: str
    why: str


class _Rounds:
    def __init__(
        self,
        queue: Queue,
        applier: Applier,
        clock: Clock,
        provider: LLMProvider,
        own_cwd: str,
        log: Callable[[str], None],
    ) -> None:
        self._queue = queue
        self._applier = applier
        self._clock = clock
        self._provider = provider
        self._own_cwd = own_cwd
        self._log = log

    def one(self, batch: Batch) -> AutoRound | _Stop:
        """The round's result, or why the rounds stop."""
        run_id = batch.run_id
        before = self._queue.last_session_id()
        started = self._clock.now()
        if batch.tokens > MAX_BATCH_TOKENS:
            # it stays too big: retrying can't help, so its session fails now and the next
            # run takes the sessions behind it
            self._queue.abandon_run(run_id, count_attempt=True, give_up=True)
            self._write(TOO_BIG, batch, None, started)
            return _Stop(
                TOO_BIG,
                f"r{run_id}: the batch is too big to send ({batch.tokens} tokens, over "
                f"{MAX_BATCH_TOKENS}); its session is marked failed (memjoin requeue to retry)",
            )
        text = batch.text
        earlier: Usage | None = None  # the refused first call's, when this is the retry
        for call in (1, 2):  # a second call only after a scan-refused summary (A4.R4)
            session_id = new_uuid()
            proposal, failed = None, None
            try:
                proposal = self._provider.propose(text, session_id)
            except ProviderFailed as exc:
                failed = exc
            usage = proposal.usage if proposal is not None else (failed.usage if failed else None)

            def stop(
                outcome: str,
                why: str,
                *,
                count_attempt: bool,
                usage: Usage | None = usage,  # this call's, bound now
                started: datetime = started,
            ) -> _Stop:
                return self._stop(batch, outcome, why, count_attempt, usage, started)

            own = self._queue.quarantine_own(session_id, after=before, cwd=self._own_cwd)
            if own is not None:
                return stop(
                    OWN_SESSION,
                    f"the run logged a session of its own (s{own}): nothing applied, that "
                    "session is skipped; check the claude flags",
                    count_attempt=False,
                )
            if failed is not None:
                outcome = "bad-answer" if failed.batch_fault else "unavailable"
                return stop(outcome, failed.message, count_attempt=failed.batch_fault)
            assert proposal is not None
            assert usage is not None
            try:
                report = self._applier.apply(run_id, proposal.change_list)
            except RefusedSummaries as exc:
                if call == 2:
                    return stop(
                        "refused", f"r{run_id}: change list refused: {exc}", count_attempt=True
                    )
                # Nothing was written (the summary check comes first), so the same run takes
                # the second answer. The note holds rule names only, never refused text.
                self._write(RETRIED, batch, usage, started)
                earlier = usage
                text = batch.text + RETRY_NOTE.format(reason=exc)
                before = self._queue.last_session_id()
                started = self._clock.now()
                continue
            except _REFUSED as exc:
                return stop("refused", f"r{run_id}: change list refused: {exc}", count_attempt=True)
            except Exception as exc:  # a bug: logged and counted, so the batch isn't paid
                # forever (wave 2, A4.10); its type only, the text could quote the batch
                return stop(
                    CRASHED, f"r{run_id}: apply crashed ({type(exc).__name__})", count_attempt=True
                )
            self._write("ok", batch, usage, started)
            total = usage if earlier is None else earlier.plus(usage)
            return AutoRound(run_id, report.render(), batch.tokens, total)
        raise AssertionError("unreachable: the second call returns")  # pragma: no cover

    def _stop(
        self,
        batch: Batch,
        outcome: str,
        why: str,
        count_attempt: bool,
        usage: Usage | None,
        started: datetime,
    ) -> _Stop:
        self._queue.abandon_run(batch.run_id, count_attempt=count_attempt)
        self._write(outcome, batch, usage, started)
        return _Stop(outcome, why)

    def _write(self, outcome: str, batch: Batch, usage: Usage | None, started: datetime) -> None:
        """A line that can't be written never stops a run."""
        now = self._clock.now()
        numbers = f"batch_tokens={batch.tokens}"
        if usage is not None:
            numbers += (
                f" input={usage.input_tokens} cache_created={usage.cache_created}"
                f" cache_read={usage.cache_read} output={usage.output_tokens}"
            )
            if usage.list_usd is not None:
                numbers += f" list_usd={usage.list_usd:g}"
        model = re.sub(r"\s", "", (usage.model if usage else None) or self._provider.model)
        seconds = int((now - started).total_seconds())
        line = f"{format_instant(now)} r{batch.run_id} {outcome} {numbers} model={model}"
        with contextlib.suppress(OSError):
            self._log(f"{line} seconds={seconds}")
