"""`memjoin-hook <Event>`: what Claude Code's hooks run (design chunk 8, "Hooks").

Thin: parse the payload, store what it says (`recording`), print the card (SessionStart) or the
per-prompt push (UserPromptSubmit, only when it shows a record; `showing`). Imports only the
stdlib and `memjoin.core`, so it starts fast. Rules:
- The time is stamped first and used for every record of this run.
- Fail open: any error appends one line to `logs/hook-errors.log` (time, event, stage,
  error type; never a message, which could hold user text) and the hook exits 0 with no
  output, so the next card counts it. A memory problem must never break a Claude Code
  session. Except: a memory that can't be read (database, schema, migration) would fail every
  next card too, so a SessionStart says so at once, naming only the error's type.
- Any hook or job that meets an outdated database migrates it, backing it up first, so a new
  migration in a running session doesn't make every hook refuse until the next SessionStart
  (wave 2, 0.11; owner, 2026-11-12). A newer schema still fails open.
- Slow work (transcript copies, the orphan sweep) runs in a detached process: SessionEnd has
  a 1.5 s budget.
- Look-up mode (`[memory] delivery`, `core.delivery`): SessionStart fixes the session's mode,
  SessionEnd hands it to the session that follows in the window, and a prompt of a session
  that looks its records up gets none pushed. Each of those steps costs only itself, and a
  mode that couldn't be fixed is the push.
"""

import contextlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from memjoin.adapters.cli import commands
from memjoin.adapters.cli.common import (
    Outside,
    backup_line,
    error_count,
    log_error,
    migrations,
    settings,
)
from memjoin.adapters.cli.ending import end_session, sweep
from memjoin.adapters.cli.jobs import Spawn, spawner
from memjoin.adapters.cli.places import clear, clear_notices, write_sweep_stamp
from memjoin.adapters.cli.recording import Seen, record, record_shown, see
from memjoin.adapters.cli.results import late, wanted
from memjoin.adapters.cli.showing import Shown, show_card, show_push
from memjoin.adapters.cli.streams import settle_stdout
from memjoin.core import delivery
from memjoin.core.backups import BackupBusyError, backup_lock, rotate
from memjoin.core.card import (
    MEMORY_DOWN_LINE,
    MEMORY_DOWN_NOTICE,
    NOT_SET_UP_LINE,
    NOT_SET_UP_NOTICE,
    missing_commands_notice,
)
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.config import Config, load_config, sends
from memjoin.core.db import connect
from memjoin.core.errors import MigrationError, MovedError, RecordNotFound, StorageError
from memjoin.core.injections import seen_refs
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Memory
from memjoin.core.migrate import migrate
from memjoin.core.paths import (
    CONFIG_NAME,
    DB_NAME,
    HOOK_TIMES_LOG,
    OUTBOX_NAME,
    RETENTION_LOG,
    data_dir,
    user_home,
)
from memjoin.core.plugin_version import is_version
from memjoin.core.plugin_version import record as record_plugin_version
from memjoin.core.push import named_push
from memjoin.core.retention import expire_transcripts
from memjoin.core.sessions import Session, Sessions, StartSource
from memjoin.core.tasks import Tasks
from memjoin.core.transcripts import (
    PAYLOADS_STRIPPED,
    TRANSCRIPT_LOCK,
    copy_transcript,
    strip_old_copies,
)

# Starts of a conversation whose context already held the first-run line.
_CONTINUED = frozenset({StartSource.RESUME, StartSource.COMPACT, StartSource.FORK})


class OutdatedSchema(StorageError):
    """The database needs a migration, which a read-only caller (`memjoin-display`) can't
    run; the next hook does (wave 2, 0.11)."""


class ConfigProblem(Exception):
    """config.toml had a bad value; defaults were used."""


def main(
    argv: list[str],
    *,
    stdin: bytes,
    stdout: IO[str],
    env: Mapping[str, str],
    now: datetime,
    spawn: Spawn,
) -> int:
    """Handle one hook event or detached job. Always returns 0."""
    event = _safe_name(argv[0] if argv else "")
    try:
        home = data_dir(env)
    except Exception:  # no home directory at all: nothing to log to
        return 0
    stage = "start"
    try:
        db_path = home / DB_NAME
        config = load_config(home / CONFIG_NAME)[0]
        if sends(home, config):
            stage = "outbox"
            return _on_client(event, argv, stdin, stdout, home, config, env, now, spawn)
        if not db_path.is_file():
            _first_run(event, stdin, stdout)
            return 0
        if event == "PostToolUse":  # first: most results are no source, and nothing opens for them
            stage = "payload"
            if not wanted(_payload(stdin), config.documents):
                return 0
        clock = FixedClock(now)
        stage = "db"
        conn = connect(db_path)
        try:
            if event.startswith("_"):
                stage = "job"
                _job(event, argv[1:], conn, home, clock)
                return 0
            stage = "payload"
            payload = _payload(stdin)
            stage = "event"
            command = _command(argv[1]) if event == "SessionStart" and len(argv) > 1 else None
            output, jobs = _event(
                event, payload, conn, home, clock, command, user_home(env), env=env
            )
        finally:
            conn.close()
    except MovedError as exc:  # said at each start, and no error to log at every event
        if event != "SessionStart":
            return 0
        text = f"memjoin: {exc}. No memory is shown or stored (memjoin doctor)"
        output, jobs = _context("SessionStart", text), []
    # After MovedError, a StorageError too. On a PC that sends (`_on_client`) it is the outbox
    # or the copy that can't be read: the warning is just as true there.
    except (sqlite3.DatabaseError, StorageError) as exc:
        log_error(home, now, event, stage, exc)
        if event == "SessionStart":  # no card will ever count it: say it now, then nothing more
            _memory_down(type(exc).__name__, stdout)
        return 0
    except Exception as exc:
        log_error(home, now, event, stage, exc)
        return 0
    if output is not None:
        try:
            stdout.write(output)
            stdout.flush()
        except Exception as exc:  # a closed pipe must not turn into a failed hook
            log_error(home, now, event, "output", exc)
    if event == "SessionStart" and len(argv) == 3 and is_version(argv[2]):  # after the card
        try:
            record_plugin_version(home, argv[2])
        except Exception as exc:
            log_error(home, now, event, "plugin-version", exc)
    for job in jobs:
        try:
            spawn(job)
        except Exception as exc:
            log_error(home, now, event, "spawn", exc)
    return 0


def _on_client(
    event: str,
    argv: list[str],
    stdin: bytes,
    stdout: IO[str],
    home: Path,
    config: Config,
    env: Mapping[str, str],
    now: datetime,
    spawn: Spawn,
) -> int:
    """This PC's memory is on a server (plan 0015): store the event for it, let the sender
    run, and show Claude what this PC's copy says. Imported here: on one machine no hook
    needs it."""
    from memjoin.adapters.cli import client
    from memjoin.core.folders import find_checkout

    if event == "PostToolUse":  # the server takes no such event: no records for a result here yet
        return 0
    if event.startswith("_"):
        if event == client.SEND_JOB[0]:
            client.deliver(home, config, user_home(env))
        return 0  # any other job is the server's
    payload = _payload(stdin)
    seen = see(event, payload, user_home(env))
    starts, tried = event == "SessionStart", False
    repo = None
    if starts:  # first: the server needs it to know the project
        try:
            repo = find_checkout(seen.cwd, seen.user_home)
        except Exception as exc:
            log_error(home, now, event, "repo", exc)
    seq = client.store(seen, home, now, repo=repo)  # before all else: the rest only shows
    # this PC's own setting and files: the MCP server with the sentence runs here
    if starts:
        _start_delivery(seen, home, now, config, _window_source(payload))
    elif event == "SessionEnd":
        _end_delivery(seen, home, now)

    def send() -> bool:
        nonlocal tried
        tried = True
        if config.server is None:
            return False
        try:
            spawn(client.SEND_JOB)
        except Exception as exc:
            log_error(home, now, event, "spawn", exc)
            return False
        return True

    try:  # whatever goes wrong here costs only what is shown
        if starts:
            before = client.contacts(home)
            if send():  # first: the user may have just come from the other PC
                client.await_contact(home, seq, before)
            outside = _outside(home, FixedClock(now), env)
            if load_config(home / CONFIG_NAME)[1]:
                log_error(home, now, event, "config", ConfigProblem())
            command = _command(argv[1]) if len(argv) > 1 else None
            text = client.show_start(seen, home, FixedClock(now), outside, command)
            notice = missing_commands_notice(outside.missing) if outside.missing else None
            stdout.write(_context(event, text, notice=notice))
            stdout.flush()
        elif event == "UserPromptSubmit":
            records = _pushes_records(home, seen.ext_id, config, now)
            shown = client.show_prompt(
                payload.get("prompt"), seen, home, FixedClock(now), records=records
            )
            if shown is not None:
                stdout.write(_context(event, shown))
                stdout.flush()
    except Exception as exc:
        log_error(home, now, event, "show", exc)
    if not tried:
        send()
    if starts and len(argv) == 3 and is_version(argv[2]):
        record_plugin_version(home, argv[2])
    return 0


def _first_run(event: str, stdin: bytes, stdout: IO[str]) -> None:
    """Not set up: one line at the start of a conversation says how to begin. Every other
    event stays silent. Never `_log`: the data dir is `memjoin init`'s to create, so nothing
    is written here, and a failure just means no line."""
    if event != "SessionStart":
        return
    with contextlib.suppress(Exception):
        if str(_payload(stdin).get("source")) not in _CONTINUED:
            # The notice too: in a real session Claude got the line but never passed it on.
            stdout.write(_context("SessionStart", NOT_SET_UP_LINE, notice=NOT_SET_UP_NOTICE))
            stdout.flush()


def _memory_down(error: str, stdout: IO[str]) -> None:
    """The memory can't be read at a start (database, schema or migration): one line for
    Claude and one for the user, naming only the error's type. A failure means no line."""
    with contextlib.suppress(Exception):
        text = MEMORY_DOWN_LINE.format(error=error)
        stdout.write(_context("SessionStart", text, notice=MEMORY_DOWN_NOTICE.format(error=error)))
        stdout.flush()


def _context(event: str, text: str, *, notice: str | None = None) -> str:
    """A hook's output: `text` for Claude and, when given, `notice` for the user."""
    shown = {} if notice is None else {"systemMessage": notice}
    return json.dumps(
        {**shown, "hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}
    )


def _event(
    event: str,
    payload: dict[str, Any],
    conn: sqlite3.Connection,
    home: Path,
    clock: FixedClock,
    command: str | None = None,
    home_dir: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, list[list[str]]]:
    """Record what the hook saw, then show what Claude gets (plan 0015): (output, jobs).
    `home_dir`: the user's home folder (for a mode switch's too-broad check); `env`: the
    hook's environment (for the off-machine backup's status at SessionStart)."""
    if event == "PostToolUse":  # shows only: no session bookkeeping, no time
        return _after_tool(payload, conn, home, clock), []
    seen = see(event, payload, home_dir)
    if event == "SessionStart":
        return _session_start(seen, conn, home, clock, command, env, _window_source(payload))
    if event == "SessionEnd":  # first: it needs nothing of what follows, not the database
        _end_delivery(seen, home, clock.now())
    _bring_current(conn, home, clock)
    config, zone, _ = settings(home)  # config problems are logged once, at SessionStart
    jobs = record(seen, conn, home, clock, zone)  # kept even if the push fails
    if event != "UserPromptSubmit":
        return None, jobs
    records = _pushes_records(home, seen.ext_id, config, clock.now())
    try:
        shown = show_push(
            payload.get("prompt"), seen.ext_id, conn, home, clock, zone, config, records=records
        )
        if shown is None:
            return None, jobs
        record_shown(shown, seen.ext_id, conn, clock)
        for notice in shown.notices:  # last: if the push failed, the next prompt tells Claude
            clear(notice)
    except Exception as exc:
        log_error(home, clock.now(), "UserPromptSubmit", "push", exc)
        return None, jobs
    return _context("UserPromptSubmit", shown.text), jobs


def _after_tool(
    payload: Mapping[str, Any], conn: sqlite3.Connection, home: Path, clock: FixedClock
) -> str | None:
    """After a tool whose result is `wanted`: what the user knows of the concepts it names,
    which a look-up on the prompt's words misses (look-up trial, bench point 8.1). A session
    this memory has no row for (started before the plugin, or elsewhere) gets nothing."""
    config, zone, _ = settings(home)
    source = late(payload, config.documents)
    if source is None:
        return None
    _bring_current(conn, home, clock)
    ext_id = str(payload.get("session_id") or "")
    try:
        session = Sessions(conn, clock, zone).get(ext_id)
    except RecordNotFound:
        return None
    push = named_push(
        Memory(conn, clock, zone),
        Knowledge(conn, clock),
        source.text,
        languages=config.languages,
        seen=seen_refs(conn, session.id),
        titles=source.titles,
        over=source.over,
        most=source.most,
        notes=source.notes,
        line_words=source.line_words,
        often=source.often,
        cwd=session.cwd or None,  # not the event's: Claude's shell `cd` moves that one
    )
    if not push.refs:
        return None
    shown = Shown(source.source, push.text, push.tokens, push.refs, push.truncated)
    record_shown(shown, ext_id, conn, clock)
    return _context("PostToolUse", push.text)


def _window_source(payload: Mapping[str, Any]) -> StartSource:
    """How the session started, for its way of getting records. A kind this code doesn't know
    counts as a fork: a new session of unknown origin gets the push unless one was handed over
    (`Seen.source` says startup for it, so that the card still shows)."""
    try:
        return StartSource(str(payload.get("source")))
    except ValueError:
        return StartSource.FORK


def _start_delivery(
    seen: Seen, home: Path, now: datetime, config: Config, source: StartSource
) -> None:
    """The event's folder, here and at the end, not the session row's: `/clear` ends and
    starts in one moment, so its two payloads name the same folder."""
    try:
        delivery.start(
            home, seen.ext_id, source=source, cwd=seen.cwd, lookup=config.lookup, now=now
        )
    except Exception as exc:
        log_error(home, now, "SessionStart", "delivery", exc)


def _end_delivery(seen: Seen, home: Path, now: datetime) -> None:
    try:
        delivery.end(home, seen.ext_id, reason=seen.reason, cwd=seen.cwd, now=now)
    except Exception as exc:
        log_error(home, now, "SessionEnd", "delivery", exc)


def _pushes_records(home: Path, ext_id: str, config: Config, now: datetime) -> bool:
    """Whether this prompt gets its records pushed; when that can't be told, it does."""
    try:
        return not delivery.looks_up(home, ext_id, lookup=config.lookup)
    except Exception as exc:
        log_error(home, now, "UserPromptSubmit", "delivery", exc)
        return True


def _outside(home: Path, clock: FixedClock, env: Mapping[str, str] | None) -> Outside:
    """What the card says of this machine and isn't in the database."""
    errors = error_count(home)  # before this run logs anything
    backup = None
    if env is not None:
        try:  # anything at all: a backup status must never cost the card
            backup = backup_line(env, clock.now())
        except Exception as exc:
            log_error(home, clock.now(), "SessionStart", "backup-status", exc)
    missing: list[str] = []
    path = (env or {}).get("PATH", "")
    if path.strip():  # no PATH, or an empty one: unknown, not "everything missing"
        try:
            missing = commands.missing_commands(path)
        except Exception as exc:
            log_error(home, clock.now(), "SessionStart", "commands", exc)
    return Outside(errors, backup, missing)


def _session_start(
    seen: Seen,
    conn: sqlite3.Connection,
    home: Path,
    clock: FixedClock,
    command: str | None,
    env: Mapping[str, str] | None = None,
    source: StartSource = StartSource.FORK,
) -> tuple[str, list[list[str]]]:
    outside = _outside(home, clock, env)
    config, zone, problems = settings(home)
    if problems:
        log_error(home, clock.now(), "SessionStart", "config", ConfigProblem())
    _bring_current(conn, home, clock)
    jobs = record(seen, conn, home, clock, zone)
    _start_delivery(seen, home, clock.now(), config, source)
    shown = show_card(
        conn,
        clock,
        zone,
        config,
        cwd=seen.cwd or None,
        hook_errors=outside.errors,
        consolidate_command=command,
        backup_notice=outside.backup,
        missing_commands=outside.missing,
    )
    record_shown(shown, seen.ext_id, conn, clock)
    notice = missing_commands_notice(outside.missing) if outside.missing else None
    return _context("SessionStart", shown.text, notice=notice), jobs


def _job(
    job: str, args: list[str], conn: sqlite3.Connection, home: Path, clock: FixedClock
) -> None:
    if len(args) != 1:
        raise ValueError("a job takes one session id")
    _bring_current(conn, home, clock)
    sessions = Sessions(conn, clock, settings(home)[1])
    if job == "_copy":
        copy_session(sessions, args[0], home)
    elif job == "_end":
        end_session(
            args[0],
            sessions,
            Tasks(conn, clock, settings(home)[1], home / "transcripts"),
            copy=lambda ext_id: copy_session(sessions, ext_id, home),
            failed=lambda step, exc: log_error(home, clock.now(), job, step, exc),
        )
    elif job == "_sweep":
        try:
            write_sweep_stamp(home, clock)
        except OSError as exc:
            log_error(home, clock.now(), job, "stamp", exc)
        sweep(
            args[0],
            sessions,
            Tasks(conn, clock, settings(home)[1], home / "transcripts"),
            last_write=last_write,
            copy=lambda ext_id: copy_session(sessions, ext_id, home),
            swept=lambda session: _swept(home, session),
            failed=lambda step, exc: log_error(home, clock.now(), job, step, exc),
        )
        _housekeeping(conn, home, clock, job)
    else:
        raise ValueError("unknown job")


def _swept(home: Path, session: Session) -> None:
    """A session left open has ended: nothing of it waits for a next prompt."""
    clear_notices(home, session.id)
    delivery.forget(home, session.ext_id)


def _finish_forget(conn: sqlite3.Connection, home: Path, clock: FixedClock, job: str) -> None:
    """An unfinished `memjoin forget` is finished first (design chunk 10): quietly, a busy
    lock is no error (the next session start tries again), anything else is one hook-error
    line with the type name only. Imported here: only this detached job needs it."""
    from memjoin.core import forget_flow
    from memjoin.core.forgotten import back

    try:
        if forget_flow.pending(home) is None and not back(conn):
            return
        from memjoin.adapters.cli import exporting

        config, zone, _ = settings(home)

        git = shutil.which("git")
        if git is None and (home / ".git").is_dir():
            return  # it can't finish without git (wave 2, A1.2): pending, and doctor says so

        def export() -> None:
            exporting.export_after_forget(conn, home, clock, zone=zone, config=config, git=git)

        if forget_flow.pending(home) is not None:
            forget_flow.finish(conn, home, clock=clock, export=export, wait_s=FORGET_WAIT_S)
        forget_flow.again(conn, home, clock=clock, export=export, wait_s=FORGET_WAIT_S)
    except BackupBusyError:
        return
    except Exception as exc:
        log_error(home, clock.now(), job, "forget", exc)


def _housekeeping(conn: sqlite3.Connection, home: Path, clock: FixedClock, job: str) -> None:
    """Missing copies of ended sessions, today's database backup, then expired transcript
    copies (design chunks 2 and 10); each on its own, so one failing never skips the
    others. A busy backup lock is not an error."""
    _finish_forget(conn, home, clock, job)
    sessions = Sessions(conn, clock, settings(home)[1])
    for ext_id in sessions.uncopied(limit=MISSING_COPIES_PER_RUN):
        try:
            copy_session(sessions, ext_id, home)
        except Exception as exc:
            log_error(home, clock.now(), job, "copy", exc)
    try:
        rotate(conn, home / "backups", clock=clock, zone=settings(home)[1])
    except Exception as exc:
        log_error(home, clock.now(), job, "backup", exc)
    try:  # once: old copies lose their API payloads (A2.R3); a busy lock waits a day
        if not (home / PAYLOADS_STRIPPED).exists():
            with backup_lock(home / TRANSCRIPT_LOCK):
                strip_old_copies(home / "transcripts")
            (home / PAYLOADS_STRIPPED).parent.mkdir(parents=True, exist_ok=True)
            (home / PAYLOADS_STRIPPED).write_text(format_instant(clock.now()), encoding="utf-8")
    except BackupBusyError:
        pass
    except Exception as exc:
        log_error(home, clock.now(), job, "payloads", exc)
    try:
        expired = expire_transcripts(conn, home / "transcripts", clock=clock)
    except Exception as exc:
        log_error(home, clock.now(), job, "retention", exc)
        return
    if not expired:
        return
    try:
        path = home / RETENTION_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = format_instant(clock.now())
        with path.open("a", encoding="utf-8", newline="") as handle:
            handle.writelines(f"{stamp} expired s{session_id}\n" for session_id in expired)
    except OSError as exc:
        log_error(home, clock.now(), job, "retention-log", exc)


COPY_WAIT_S = 30.0
FORGET_WAIT_S = 5.0  # the detached job waits this long for forget's locks
COPY_POLL_S = 0.5
MISSING_COPIES_PER_RUN = 20


def _own_file(session: Session) -> Path | None:
    """Claude Code's file of the session, if it is on this machine and may be copied."""
    if session.transcript_src is None or session.forgotten_at is not None:
        return None
    return Path(session.transcript_src) if session.device_id is None else None


def copy_session(sessions: Sessions, ext_id: str, home: Path) -> None:
    """Copy under the transcripts lock, which `forget` holds while it blanks, so a copy
    can't put back lines between forget's tombstones and its blanking. The job is
    detached, so a busy lock is waited for up to `COPY_WAIT_S`; then BackupBusyError is
    raised (a hook error) and the SessionStart housekeeping copies it later."""
    session = sessions.get(ext_id)
    if _own_file(session) is None:
        return
    tries = max(1, int(COPY_WAIT_S / COPY_POLL_S))
    for attempt in range(tries):
        try:
            with backup_lock(home / TRANSCRIPT_LOCK):
                # read again under the lock: a forget may have finished while we waited
                # (wave 2, A2.1: the stale row put the forgotten transcript back)
                session = sessions.get(ext_id)
                source = _own_file(session)
                if source is None:
                    return
                result = copy_transcript(
                    source,
                    home / "transcripts",
                    ext_id,
                    blank=sessions.forgotten_lines(session.id),
                    blank_uuids=sessions.forgotten_entries(),
                )
                if result.status == "copied":  # still under the lock: no forget in between
                    sessions.mark_copied(ext_id)
            return
        except BackupBusyError:
            if attempt == tries - 1:
                raise
            time.sleep(COPY_POLL_S)


def last_write(src: str) -> datetime | None:
    """None when the file can't be stat-ed, for any reason: a NUL or an overlong path raised
    inside the sweep and skipped its housekeeping (wave 2, A2.7)."""
    try:
        return datetime.fromtimestamp(Path(src).stat().st_mtime, UTC)
    except OSError, ValueError:
        return None


def _payload(raw: bytes) -> dict[str, Any]:
    data = json.loads(raw.decode("utf-8-sig", errors="replace"))  # a leading BOM is dropped
    if not isinstance(data, dict):
        raise ValueError("payload is not an object")
    session_id = data.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("payload has no session id")
    return data


def _bring_current(conn: sqlite3.Connection, home: Path, clock: FixedClock) -> None:
    """Migrate an outdated database (backup first; a newer one raises `SchemaTooNewError`).
    Cheap when current: `migrate` reads the version and returns. A backup that can't be
    written stops every hook in the same way, so it counts as a failed migration here and the
    next start says so (`_memory_down`)."""
    try:
        migrate(conn, migrations(), backup_dir=home / "backups", clock=clock)
    except OSError as exc:
        raise MigrationError("no backup before the migration") from exc


# The plugin's consolidate command, passed by its SessionStart hook entry (the prefix is the
# plugin's name, so core can't know it). Anything else is ignored: the card falls back.
_COMMAND = re.compile(r"/[a-z0-9][a-z0-9-]{0,40}(?::[a-z0-9][a-z0-9-]{0,40})?", re.ASCII)


def _command(arg: str) -> str | None:
    return arg if _COMMAND.fullmatch(arg) else None


def _safe_name(name: str) -> str:
    return name if re.fullmatch(r"_?[A-Za-z]{1,40}", name) else "?"


TIMES_CAP_BYTES = 256 * 1024
TIMES_KEEP_LINES = 2000


def timed_main(
    argv: list[str],
    *,
    stdin: bytes,
    stdout: IO[str],
    env: Mapping[str, str],
    now: datetime,
    spawn: Spawn,
    started: float,
    ticks: Callable[[], float] = time.perf_counter,
) -> int:
    """`main`, then its duration from `started` (taken first in `run`) into the timing log
    (owner decision 7), stamped with the hook's start time `now`. Detached jobs (`_sweep`, …)
    aren't timed: nobody waits for them."""
    try:
        return main(argv, stdin=stdin, stdout=stdout, env=env, now=now, spawn=spawn)
    finally:
        event = _safe_name(argv[0] if argv else "")
        if not event.startswith("_"):
            with contextlib.suppress(Exception):
                record_time(data_dir(env), event, int((ticks() - started) * 1000), now)


def record_time(home: Path, event: str, ms: int, now: datetime) -> None:
    """Append `<UTC time> <event> <ms>`; only in a set-up data dir, never raising. Past
    `TIMES_CAP_BYTES` the log is rewritten with its newest `TIMES_KEEP_LINES` lines (a line
    another hook appends meanwhile may be lost; it's only a timing)."""
    try:
        if not (home / DB_NAME).is_file() and not (home / OUTBOX_NAME).is_file():
            return
        path = home / HOOK_TIMES_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as handle:
            handle.write(f"{format_instant(now)} {_safe_name(event)} {max(0, ms)}\n")
        if path.stat().st_size > TIMES_CAP_BYTES:
            _trim(path)
    except Exception:  # timing must never cost a hook
        pass


def _trim(path: Path) -> None:
    data = path.read_bytes()
    lines = data.split(b"\n")[:-1]  # a trailing partial line is dropped with the rest
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(b"".join(line + b"\n" for line in lines[-TIMES_KEEP_LINES:]))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run() -> None:
    started = time.perf_counter()
    now = datetime.now(UTC)  # stamp first
    try:
        stdin = b"" if sys.stdin is None else sys.stdin.buffer.read()
    except Exception:
        stdin = b""  # treated as a bad payload: logged, no output
    try:
        timed_main(
            sys.argv[1:],
            stdin=stdin,
            stdout=sys.stdout,
            env=os.environ,
            now=now,
            spawn=spawner(),
            started=started,
        )
    finally:
        settle_stdout()  # a closed pipe must not turn exit 0 into 120 (wave 2, A2.11)
        sys.exit(0)


if __name__ == "__main__":
    run()
