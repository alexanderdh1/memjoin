"""`memjoin`: the owner's command line (design §10 "Owner CLI"): init, profile, migrate, and
consolidation (`consolidate next | apply`, `revert`, `requeue`) and `import`.

Stdlib and `memjoin.core` only, like the hook CLI.
"""

import argparse
import contextlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import IO

from memjoin.adapters.cli import (
    asking,
    client,
    commanding,
    consolidate,
    exporting,
    forgetting,
    imports,
    moving,
)
from memjoin.adapters.cli.claude_provider import ClaudeProvider
from memjoin.adapters.cli.commanding import NotForAPC, Place, UnknownCommand
from memjoin.adapters.cli.commands import COMMANDS
from memjoin.adapters.cli.common import (
    Outside,
    error_count,
    migrations,
    quiet_backup_line,
    session_card,
    settings,
)
from memjoin.adapters.cli.jobs import spawner
from memjoin.adapters.cli.serving import Runner, serve
from memjoin.adapters.cli.timer import DEFAULT_AT, System, at_time, run_timer
from memjoin.core.auto import (
    OWN_SESSION,
    LLMProvider,
    clear_stopped,
    mark_stopped,
    run_auto,
    stopped_since,
)
from memjoin.core.calibration import (
    Sample,
    calibrate,
    estimate_json,
    estimate_text,
    samples,
    table,
)
from memjoin.core.clock import Clock, FixedClock, SystemClock, format_instant, local_date
from memjoin.core.config import PAUSED, Config, load_config, sends
from memjoin.core.db import MOVED, connect, is_busy, transaction
from memjoin.core.devices import Devices
from memjoin.core.doctor import Check, doctor, pc_doctor
from memjoin.core.durations import parse_duration
from memjoin.core.errors import (
    InvalidOperation,
    MigrationError,
    MovedError,
    RecordNotFound,
    SchemaTooNewError,
    StorageError,
)
from memjoin.core.hand_times import HAND_TIMES, note_hand_time, parse_day
from memjoin.core.marker_report import marker_report
from memjoin.core.memory import Memory
from memjoin.core.migrate import migrate, schema_version
from memjoin.core.outbox import Outbox, open_outbox
from memjoin.core.paths import (
    AUTO_LOG,
    CONFIG_NAME,
    DB_NAME,
    ERROR_LOG,
    OUTBOX_NAME,
    data_dir,
    resolve_folder,
    user_home,
)
from memjoin.core.projects import add_folder, move_project, remove_folder
from memjoin.core.render import clean
from memjoin.core.sync_checks import outbox_check
from memjoin.core.task_kinds import PACES, TASK_KINDS, Pace, default_pace
from memjoin.core.tasks import todo_time
from memjoin.core.version import __version__

HOOK_COMMANDS = (
    "memjoin-hook",
    "memjoin-guard",
    "memjoin-display",
    "memjoin-mcp",
)  # the plugin starts three; the user's display hook starts memjoin-display (D-043)
# Kept for tests/plugin/test_plugin.py; doctor checks every command (`COMMANDS`).

CONFIG_TEMPLATE = """\
# memjoin configuration. Edit by hand; a bad value falls back to its default.

[time]
# IANA time zone for calendar dates ("until Friday", valid_from). Unset: the OS zone.
# zone = "Europe/Berlin"

[card]
# Token budget of the card injected at session start (100 to 1500).
max_tokens = 1500

[consolidate]
# Project folders whose sessions are logged but never consolidated.
exclude = []

[search]
# Stopword lists for search, by the languages the user writes in: "en", "da".
languages = ["en"]

[memory]
# "lookup": Claude looks records up when a topic comes up. "push": memjoin sends the records
# that fit with each prompt. A change counts for windows opened after it.
delivery = "lookup"
"""

# Local git tracks only the Markdown export (design §10 "Backups").
GITIGNORE = """\
# memjoin: track only the Markdown export; never the database, backups,
# transcripts, logs or sensitive records.
/*
!/.gitignore
!/export/
/export/sensitive.md
"""


def main(
    argv: list[str],
    *,
    stdout: IO[str],
    stderr: IO[str],
    stdin: IO[bytes] | None = None,
    env: Mapping[str, str],
    now: datetime,
    cwd: str,
    git: str | None,
    tty: bool = False,
    find_command: Callable[[str], str | None] = shutil.which,
    llm: LLMProvider | None = None,
    live_clock: Clock | None = None,
    run_command: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run,
    platform: str = sys.platform,
    sent: Mapping[str, str] | None = None,
) -> int:
    """`sent`: this runs on a server for a PC, and these are the contents of the files that the
    command names. Raises `NotForAPC` and `UnknownCommand` then."""
    parser = argparse.ArgumentParser(
        prog="memjoin", description="memjoin owner commands", color=False
    )
    commands = parser.add_subparsers(dest="command", required=True)
    starting = commands.add_parser("init", help="create or complete the data dir")
    starting.add_argument(
        "--server", metavar="NAME", help="this PC's memory is on this server (a Host of ssh's)"
    )
    profile = commands.add_parser("profile", help="print the card Claude sees")
    profile.add_argument("--cwd", help="project folder to show the card for (default: here)")
    commands.add_parser("migrate", help="upgrade the database (backup first)")
    commands.add_parser("export", help="write the Markdown export and commit it")
    consolidating = commands.add_parser("consolidate", help="for the /memjoin:consolidate skill")
    consolidating.add_argument(
        "--auto", action="store_true", help="consolidate unattended through `claude -p`"
    )
    consolidating.add_argument(
        "--resume", action="store_true", help="with --auto: clear a stop and run again"
    )
    steps = consolidating.add_subparsers(dest="step")
    steps.add_parser("next", help="claim the next batch and print it")
    show = steps.add_parser("show", help="print one page of a running batch")
    show.add_argument("run")
    show.add_argument("--page", default="1", help="page number (default 1)")
    steps.add_parser("apply", help="apply the change list on stdin; print the report")
    commands.add_parser("revert", help="undo a consolidation run").add_argument("run")
    commands.add_parser(
        "requeue", help="queue skipped or failed sessions again (s4, or every one of run r3)"
    ).add_argument("session", nargs="+")
    estimating = commands.add_parser(
        "estimate", help="the calibration table, or one corrected estimate (KIND RAW)"
    )
    estimating.add_argument("pair", nargs="*", metavar="KIND RAW", help="e.g. feature 45m")
    estimating.add_argument(
        "--json",
        action="store_true",
        help="one line of JSON for other systems: the estimate, or alone the task kinds",
    )
    estimating.add_argument(
        "--pace",
        choices=PACES,
        help="whose pace the work goes at, with KIND RAW (default: the kind's own)",
    )
    todo_timing = commands.add_parser(
        "todo-time", help="measured time of the tasks linked to to-dos (for other systems)"
    )
    todo_timing.add_argument("todos", nargs="+", metavar="UUID", help="a to-do's uuid")
    todo_timing.add_argument("--json", action="store_true", help="one line of JSON")
    hand_timing = commands.add_parser(
        "timed", help="note a hand-timed task for the time check (eval/hand-times.toml)"
    )
    hand_timing.add_argument("ref", metavar="TASK", help="the task's id, like t71")
    hand_timing.add_argument("start", help="when you started, HH:MM by your clock")
    hand_timing.add_argument("end", help="when you finished, HH:MM (before START: the next day)")
    hand_timing.add_argument(
        "--breaks", type=int, default=0, metavar="MIN", help="minutes away in between (default 0)"
    )
    hand_timing.add_argument("--day", help="the day you started, YYYY-MM-DD (default: the task's)")
    hand_timing.add_argument("--note", help="one line, at most 200 characters")
    commands.add_parser(
        "time-check", help="measured time against your hand times, per pace (your terminal only)"
    )
    commands.add_parser(
        "recompute", help="recompute every task's stored time from its events (after a rule change)"
    )
    marking = commands.add_parser(
        "markers", help="how tasks were opened: start lines, last lines, lost ones (counts only)"
    )
    marking.add_argument(
        "--since",
        metavar="YYYY-MM-DD",
        help="from this day: tasks by start, transcript turns by their prompt, log lines by time",
    )
    timing = commands.add_parser("timer", help="run consolidate --auto once a day").add_subparsers(
        dest="action", required=True
    )
    installing = timing.add_parser("install", help="add or replace the daily run")
    installing.add_argument(
        "--at", type=at_time, default=DEFAULT_AT, help=f"local time, HH:MM (default {DEFAULT_AT})"
    )
    timing.add_parser("status", help="say whether the daily run is installed")
    timing.add_parser("remove", help="take the daily run away")
    forgetting_cmd = commands.add_parser(
        "forget", help="delete a record everywhere memjoin keeps it (asks first)"
    )
    forgetting_cmd.add_argument("ref", nargs="?", help="f13, e3, p4, t7, c7, v41, l7, d2 or s41")
    forgetting_cmd.add_argument(
        "--with-dependents",
        action="store_true",
        help="an episode: also its facts, tasks and sub-episodes; a session: also the records "
        "learned only from it (never tasks or domains)",
    )
    forgetting_cmd.add_argument(
        "--yes", action="store_true", help="don't ask (required outside a terminal)"
    )
    # between a PC and its server only: the list as JSON, and the fingerprint of the list that
    # the user said yes to
    forgetting_cmd.add_argument("--list", action="store_true", help=argparse.SUPPRESS)
    forgetting_cmd.add_argument("--shown", help=argparse.SUPPRESS)
    resume = forgetting_cmd.add_mutually_exclusive_group()
    resume.add_argument("--finish", action="store_true", help="finish an unfinished forget")
    resume.add_argument(
        "--abort", action="store_true", help="drop a forget that deleted nothing yet"
    )
    reviewing = commands.add_parser("review", help="the list /memory-review goes through")
    reviewing.add_argument("--page", type=_page, default=1, help="page number (default 1)")
    stating = commands.add_parser("stats", help="injected tokens, sessions, runs, tasks, estimates")
    stating.add_argument(
        "--days", type=_days, default=30, help="the window (1 to 3650, default 30)"
    )
    doctoring = commands.add_parser("doctor", help="check the data dir's health")
    doctoring.add_argument("--full", action="store_true", help="the slow integrity_check too")
    doctoring.add_argument("--clear", action="store_true", help="archive the hook-error log first")
    studying = commands.add_parser(
        "study-import", help="dry-run or write a study-history course file (one run)"
    )
    studying.add_argument("file", type=Path)
    studying.add_argument("--calendar", type=Path, help="calendar.json: each semester's weeks")
    studying.add_argument("--write", action="store_true", help="write it (undo: revert)")
    studying.add_argument("--program", help="the education episode semesters go under (e1)")
    studying.add_argument("--ongoing", action="store_true", help="a project not yet ended")
    moving = commands.add_parser(
        "move-project", help="a project's folder moved: point its record at the new one"
    )
    moving.add_argument("ref", type=_project_ref, metavar="eN", help="the project's id, like e2")
    moving.add_argument("folder", help="its new folder (a relative one is taken from here)")
    adding = commands.add_parser(
        "add-folder", help="a project has another folder too, as on another PC (not for git repos)"
    )
    adding.add_argument("ref", type=_project_ref, metavar="eN", help="the project's id, like e2")
    adding.add_argument("folder", help="the folder (a relative one is taken from here)")
    removing = commands.add_parser("remove-folder", help="take a folder away that was added")
    removing.add_argument("ref", type=_project_ref, metavar="eN", help="the project's id, like e2")
    removing.add_argument("folder", help="the folder; it may be gone")
    holding = commands.add_parser(
        "outbox", help="on a PC with a server: what waits to be sent (or give one item up)"
    ).add_subparsers(dest="action")
    skipping = holding.add_parser("skip", help="give up an item the server fails at")
    skipping.add_argument("seq", type=int, metavar="N", help="its number, from `memjoin doctor`")
    serving_cmd = commands.add_parser(
        "serve", help="on the server: take what one PC sends (its ssh key starts this)"
    )
    serving_cmd.add_argument("--device", required=True, metavar="NAME", help="the PC's name")
    retiring = commands.add_parser(
        "retire", help="the memory moves to another machine: copy it, and stop using it here"
    )
    retiring.add_argument("--to", metavar="NAME", help="the new machine's name, for messages")
    retiring.add_argument("--copy", metavar="FOLDER", help="a new folder for the copy")
    retiring.add_argument("--undo", action="store_true", help="use it here again")
    retiring.add_argument("--yes", action="store_true", help="with --undo: yes, I am sure")
    homing = commands.add_parser("bring-home", help="take the memory back from the server")
    homing.add_argument("folder", help="the copy that `memjoin retire` made there")
    sending_pcs = commands.add_parser(
        "device", help="the PCs that send to this memory"
    ).add_subparsers(dest="action", required=True)
    sending_pcs.add_parser("list", help="each PC, and when it was last heard from")
    leaving = sending_pcs.add_parser("remove", help="a PC is lost, sold or no longer used")
    leaving.add_argument("name", help="its name, from `memjoin device list`")
    leaving.add_argument("--yes", action="store_true", help="also if it still holds something")
    importing = commands.add_parser("import", help="queue the sessions Claude Code still keeps")
    importing.add_argument("--since", help="only sessions that ended on or after YYYY-MM-DD")
    importing.add_argument("--project", help="only sessions in this folder")
    try:
        args = parser.parse_args(argv)
        if args.command == "estimate" and args.pace and not args.pair:
            estimating.error("--pace goes with a kind and a raw estimate")
        if args.command == "forget" and (
            (args.ref is None) != (args.finish or args.abort)
            or (args.with_dependents and (args.finish or args.abort))
        ):
            forgetting_cmd.error(
                "give a ref, or --finish / --abort without one (no --with-dependents)"
            )
        if args.command == "retire" and args.undo == bool(args.to and args.copy):
            retiring.error("give --to NAME and --copy FOLDER, or --undo")
        if args.command == "consolidate" and (
            args.auto == (args.step is not None) or (args.resume and not args.auto)
        ):
            consolidating.error("give one of next, show, apply, or --auto [--resume]")
    except SystemExit as exc:  # argparse already printed usage or help
        if sent is not None:
            raise UnknownCommand from None
        return int(exc.code or 0)
    if sent is not None and not commanding.for_a_pc(args):
        raise NotForAPC
    home = data_dir(env)
    clock = FixedClock(now)
    try:
        config = load_config(home / CONFIG_NAME)[0]
        on_server = sends(home, config)
        if on_server and (how := commanding.rule(args)).place is Place.NOWHERE:
            stderr.write(f"{commanding.ON_SERVER}: {how.instead}\n")
            return 1
        if args.command == "init" and args.server is not None:
            system = System(platform, env, find_command, run_command)
            return _use_server(home, args.server, clock, system, stdout, stderr)
        if args.command == "init":
            return _init(home, clock, stdout, stderr, git)
        if args.command == "timer":  # the machine's own time: config.toml isn't read (A6.12)
            return run_timer(
                args.action,
                getattr(args, "at", DEFAULT_AT),
                home=home,
                clock=clock,
                system=System(platform, env, find_command, run_command),
                out=stdout,
                err=stderr,
            )
        if args.command == "estimate" and args.json and not args.pair:
            correction = "on" if config.correct else "off"  # D-048; no number, no database
            stdout.write(json.dumps({"kinds": list(TASK_KINDS), "correction": correction}) + "\n")
            return 0
        if on_server:
            return _on_client(
                home, config, clock, argv, args, cwd, env, stdout, stderr, find_command, tty, stdin
            )
        if sent is not None and config.zone is None and args.command != "doctor":
            stderr.write(f"on the server: {NO_ZONE}\n")
            return 1
        if args.command in ("outbox", "bring-home"):
            stderr.write("this memory is on this machine: nothing is sent (no [server])\n")
            return 1
        if args.command == "serve":
            if stdin is None:
                return 1
            live = live_clock or clock
            run = runner(
                env=env,
                cwd=str(home),
                git=git,
                clock=live,
                find_command=find_command,
                llm=llm,
                run_command=run_command,
                platform=platform,
            )
            return serve(stdin, stdout, home, args.device, live, spawner(platform), env, run)
        if not (home / DB_NAME).is_file():
            stderr.write(f"memjoin is not set up at {home}; run `memjoin init`\n")
            return 1
        if args.command == "profile":
            here = resolve_folder(args.cwd, cwd=cwd, home=user_home(env)) if args.cwd else cwd
            return _profile(home, clock, here, stdout, stderr, env)
        if args.command == "consolidate" and args.auto:
            provider = llm or ClaudeProvider(find_command, run_command, home)
            return _auto(home, live_clock or clock, provider, args.resume, stdout, stderr, git)
        if args.command in ("consolidate", "revert", "requeue"):
            return _consolidation(home, clock, args, stdin, stdout, stderr, git)
        if args.command == "export":
            return _export(home, clock, stdout, stderr, git)
        if args.command == "estimate":
            return _estimate(
                lambda: _database(home, stderr),
                args.pair,
                args.pace,
                args.json,
                stdout,
                stderr,
                correct=config.correct,
            )
        if args.command == "todo-time":
            return _todo_time(home, clock, args.todos, args.json, stdout, stderr)
        if args.command == "timed":
            return _timed(home, clock, args, stdout, stderr)
        if args.command == "time-check":
            return _time_check(home, clock, stdout, stderr)
        if args.command == "recompute":
            return _recompute(home, clock, stdout, stderr)
        if args.command == "markers":
            return _markers(home, args.since, stdout, stderr)
        if args.command == "import":
            return _import(home, clock, args, env, cwd, stdout, stderr)
        if args.command == "study-import":
            return _study_import(home, clock, args, stdout, stderr, sent)
        if args.command in _FOLDER_COMMANDS:
            folder = args.folder  # from a PC: as it is there
            if sent is None:
                folder = resolve_folder(folder, cwd=cwd, home=user_home(env))
                if args.command != "remove-folder" and not _is_folder(folder, stderr):
                    return 1
            return _project_folder(home, clock, args, folder, stdout, stderr, sent is not None)
        if args.command == "review":
            return _review(home, clock, args.page, stdout, stderr)
        if args.command == "stats":
            return _stats(home, clock, args.days, stdout, stderr)
        if args.command == "doctor":
            return _doctor(home, clock, args, stdout, stderr, find_command, sent is not None)
        if args.command in ("retire", "device"):
            return _moving(home, clock, args, stdout, stderr)
        if args.command == "forget":
            return _forget(home, clock, args, tty, stdin, stdout, stderr, git, env)
        return _migrate(home, clock, stdout, stderr)
    except sqlite3.DatabaseError as exc:
        if isinstance(exc, sqlite3.OperationalError) and is_busy(exc):
            # The 2 s busy timeout lost to another writer (a hook, a second run).
            stderr.write(f"{home / DB_NAME} is busy; try again\n")
            return 1
        stderr.write(
            f"{home / DB_NAME} can't be used ({type(exc).__name__}); copies are in backups/\n"
        )
        return 1


def runner(
    *,
    env: Mapping[str, str],
    cwd: str,
    git: str | None,
    clock: Clock,
    find_command: Callable[[str], str | None] = shutil.which,
    llm: LLMProvider | None = None,
    run_command: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run,
    platform: str = sys.platform,
) -> Runner:
    """What `memjoin serve` does with a command typed on a PC: the same `main`, its output
    kept, with nobody to ask and no input. `clock`: a live one, as an unattended run is long."""

    def run(argv: list[str], files: Mapping[str, str]) -> tuple[str, str, int]:
        out, err = io.StringIO(), io.StringIO()
        # `sys.stdout` carries the messages: argparse's help or a stray print would break them
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(
                argv,
                stdout=out,
                stderr=err,
                env=env,
                now=clock.now(),
                cwd=cwd,
                git=git,
                find_command=find_command,
                llm=llm,
                live_clock=clock,
                run_command=run_command,
                platform=platform,
                sent=files,
            )
        return out.getvalue(), err.getvalue(), code

    return run


NO_ZONE = "config.toml has no [time] zone, so a time or a day can't be read; set it there"


def _init(home: Path, clock: FixedClock, out: IO[str], err: IO[str], git: str | None) -> int:
    if home.exists() and not home.is_dir():
        err.write(f"{home} exists and is not a folder\n")
        return 1
    db_path = home / DB_NAME
    if db_path.exists() and not db_path.is_file():
        err.write(f"{db_path} exists and is not a file\n")
        return 1
    # Private, like every backup: it holds the whole memory. A folder that already exists keeps
    # its mode. On Windows the mode does nothing and the user folder's permissions apply.
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not db_path.exists():  # SQLite would create it by the umask (0o644); an empty file is fine
        os.close(os.open(db_path, os.O_CREAT | os.O_WRONLY, 0o600))
    out.write(f"memjoin data dir: {home}\n")
    # Files first, so a refused migration still leaves the .gitignore that keeps the database
    # out of git.
    _write_files(home, out)
    status = _migrate_db(db_path, home, clock, err)
    if status is None:
        return 1
    out.write(f"  {DB_NAME}: {status}\n")
    if (home / ".git").exists():
        out.write("  git: found\n")
    elif git is None:
        err.write("  git: not found; the Markdown export won't be versioned\n")
    else:
        try:
            subprocess.run(
                [git, "init", "-q", str(home)], check=True, capture_output=True, timeout=30
            )
            out.write("  git: initialised (tracks export/ only)\n")
        except OSError, subprocess.SubprocessError:
            err.write("  git: `git init` failed; the Markdown export won't be versioned\n")
    out.write(
        "Next: add the marketplace (see the README), then "
        "`claude plugin install memjoin@memjoin`.\n"
    )
    return 0


def _use_server(
    home: Path, host: str, clock: FixedClock, system: System, out: IO[str], err: IO[str]
) -> int:
    if home.exists() and not home.is_dir():
        err.write(f"{home} exists and is not a folder\n")
        return 1
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    _write_files(home, out)

    def remove_timer() -> None:
        """It would go on consolidating the old memory. Trouble is told, and stops nothing."""
        run_timer("remove", DEFAULT_AT, home=home, clock=clock, system=system, out=out, err=err)

    return moving.use_server(
        home, host, clock, lambda config: client.connector(home, config), remove_timer, out, err
    )


def _moving(
    home: Path, clock: FixedClock, args: argparse.Namespace, out: IO[str], err: IO[str]
) -> int:
    with closing(connect(home / DB_NAME)) as conn:
        if not (args.command == "retire" and args.undo) and not _schema_current(conn, err):
            return 1
        run = moving.run_retire if args.command == "retire" else moving.run_device
        return run(conn, home, clock, args, out, err)


def _write_files(home: Path, out: IO[str]) -> None:
    for name, text in ((CONFIG_NAME, CONFIG_TEMPLATE), (".gitignore", GITIGNORE)):
        path = home / name
        if path.exists():
            out.write(f"  {name}: found, kept\n")
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            out.write(f"  {name}: created\n")


def _schema_current(conn: sqlite3.Connection, err: IO[str]) -> bool:
    """Commands other than init and migrate never migrate; they refuse an old or new schema."""
    current, latest = schema_version(conn), len(migrations())
    if current >= MOVED:
        err.write(f"{MovedError()} (memjoin doctor)\n")
        return False
    if current > latest:
        err.write(f"{SchemaTooNewError(current, latest)}\n")
        return False
    if current < latest:
        err.write("the database needs an upgrade; run `memjoin migrate`\n")
        return False
    return True


def _exclude_known(config: Config, err: IO[str]) -> bool:
    """False, and says why, when config.toml's excluded folders are unknown (wave 2, A6.2):
    consolidating then could read a folder the user excluded."""
    if config.exclude_known:
        return True
    err.write(f"config.toml: {PAUSED}\n")
    return False


def _settings(home: Path, err: IO[str]) -> tuple[Config, tzinfo | None]:
    config, zone, problems = settings(home)
    for problem in problems:
        err.write(f"config.toml: {problem}; using the default\n")
    return config, zone


def _consolidation(
    home: Path,
    clock: FixedClock,
    args: argparse.Namespace,
    stdin: IO[bytes] | None,
    out: IO[str],
    err: IO[str],
    git: str | None,
) -> int:
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        config, zone = _settings(home, err)
        command = args.step if args.command == "consolidate" else args.command
        if command == "next" and not _exclude_known(config, err):
            return 1
        arg = args.run if command in ("revert", "show") else None
        code = consolidate.dispatch(
            command,
            arg,
            refs=args.session if command == "requeue" else (),
            conn=conn,
            clock=clock,
            transcripts=home / "transcripts",
            zone=zone,
            exclude=config.exclude,
            languages=config.languages,
            stdin=stdin,
            out=out,
            err=err,
            page=getattr(args, "page", None),
        )
        if code == 0 and command in ("apply", "revert"):
            _export_after(conn, home, clock, zone, config, git, err)
        return code
    finally:
        conn.close()


def _auto(
    home: Path,
    clock: Clock,
    provider: LLMProvider,
    resume: bool,
    out: IO[str],
    err: IO[str],
    git: str | None,
) -> int:
    """Unattended consolidation. The clock is a live one: a run can take over an hour, and a
    lease dated at the start would let another process expire the last rounds. An unknown
    exclude list refuses first: before the stop check, the database and any `claude -p`
    call, so it leaves no stop to `--resume` and no run (wave 2, A6.2)."""
    if not _exclude_known(settings(home)[0], err):
        return 1
    if not resume and stopped_since(home) is not None:
        err.write(
            "unattended runs are stopped: a run logged a session of its own; fix the claude "
            "flags, then run `memjoin consolidate --auto --resume`\n"
        )
        return 1
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        config, zone = _settings(home, err)

        def log(line: str) -> None:
            (home / AUTO_LOG).parent.mkdir(parents=True, exist_ok=True)
            with (home / AUTO_LOG).open("a", encoding="utf-8", newline="\n") as file:
                file.write(line + "\n")

        result = run_auto(
            conn,
            clock,
            home / "transcripts",
            zone,
            exclude=config.exclude,
            languages=config.languages,
            provider=provider,
            own_cwd=str(home),
            log=log,
        )
        out.write(consolidate.auto_text(result))
        if result.rounds:
            _export_after(conn, home, clock, zone, config, git, err)
    finally:
        conn.close()
    _after_auto(home, clock, result.outcome, resume, err)
    if result.failure is not None:
        err.write(consolidate.one_line(result.failure) + "\n")
        return 1
    return 0


def _after_auto(home: Path, clock: Clock, outcome: str | None, resume: bool, err: IO[str]) -> None:
    """Record a stop, and leave a mark on the card for a failure nobody was watching. `--resume`
    clears the stop only after a run with no failure (every round passed its check, or the
    queue was empty): a failed or missing call proved nothing (wave 2, A4.15: it cleared the
    stop when `claude` was missing), nor did a run interrupted before its check."""
    if outcome == OWN_SESSION:
        try:
            mark_stopped(home, clock)
        except OSError:
            err.write("warning: the stop could not be recorded; the next run will call claude\n")
    elif resume and outcome is None:
        try:
            clear_stopped(home)
        except OSError:
            err.write("warning: the stop could not be cleared (logs/auto-stopped)\n")
    if outcome is not None:
        with contextlib.suppress(OSError), (home / ERROR_LOG).open("a", encoding="utf-8") as log:
            log.write(f"{format_instant(clock.now())} auto {outcome} failed\n")


def _export_after(
    conn: sqlite3.Connection,
    home: Path,
    clock: Clock,
    zone: tzinfo | None,
    config: Config,
    git: str | None,
    err: IO[str],
) -> None:
    """The export after a run or a revert. It prints nothing when it worked; its stderr line
    otherwise reaches the consolidator agent, so it names no file (a changed `sensitive.md`
    would tell the model something). The exit code stays the command's own."""
    try:
        result = exporting.write_export(conn, home, clock, zone=zone, config=config, git=git)
    except exporting.ExportBusyError:
        err.write("export: busy (memjoin export)\n")
        return
    except Exception as exc:
        err.write(f"export: failed ({type(exc).__name__})\n")
        return
    if result.failed or result.git in ("failed", "skipped"):
        err.write("export: incomplete (memjoin export)\n")


def _export(
    home: Path,
    clock: FixedClock,
    out: IO[str],
    err: IO[str],
    git: str | None,
) -> int:
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        config, zone = _settings(home, err)
        try:
            result = exporting.write_export(conn, home, clock, zone=zone, config=config, git=git)
        except exporting.ExportBusyError:
            err.write("export: busy (another export is running); try again\n")
            return 1
        except OSError as exc:
            err.write(f"export: can't write {home / exporting.EXPORT_DIR} ({type(exc).__name__})\n")
            return 1
    finally:
        conn.close()
    out.write(exporting.report(result))
    return 1 if result.failed else 0


def _forget(
    home: Path,
    clock: FixedClock,
    args: argparse.Namespace,
    tty: bool,
    stdin: IO[bytes] | None,
    out: IO[str],
    err: IO[str],
    git: str | None,
    env: Mapping[str, str],
) -> int:
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        config, zone = _settings(home, err)
        return forgetting.run_forget(
            conn,
            home,
            clock,
            args,
            tty=tty,
            stdin=stdin,
            out=out,
            err=err,
            git=git,
            zone=zone,
            config=config,
            env=env,
        )
    finally:
        conn.close()


def _page(text: str) -> int:
    if not (text.isascii() and text.isdigit()) or int(text) < 1:
        raise argparse.ArgumentTypeError("a page number from 1")
    return int(text)


def _review(home: Path, clock: FixedClock, page: int, out: IO[str], err: IO[str]) -> int:
    from memjoin.core.review import pages, review

    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):  # wave 2, A6.4
            return 1
        _, zone = _settings(home, err)
        found = pages(review(conn, clock, zone))
    finally:
        conn.close()
    if page > len(found):
        err.write(f"page {page} of {len(found)} doesn't exist\n")
        return 1
    out.write(found[page - 1])
    return 0


def _days(text: str) -> int:
    if not (text.isascii() and text.isdigit()) or not 1 <= int(text) <= 3650:
        raise argparse.ArgumentTypeError("a whole number of days from 1 to 3650")
    return int(text)


def _stats(home: Path, clock: FixedClock, days: int, out: IO[str], err: IO[str]) -> int:
    from memjoin.core.stats import render, stats

    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):  # wave 2, A6.4
            return 1
        out.write(render(stats(conn, clock, days=days, scoreboard=True)))
    finally:
        conn.close()
    return 0


def _database(home: Path, err: IO[str]) -> sqlite3.Connection | None:
    """The database, if this code can use it; else it is said why not."""
    conn = connect(home / DB_NAME)
    if _schema_current(conn, err):
        return conn
    conn.close()
    return None


def _copied(home: Path, err: IO[str]) -> sqlite3.Connection | None:
    """The same on a PC whose memory is on a server: its newest copy."""
    try:
        return asking.open_copy(home)[0]
    except StorageError as exc:
        err.write(f"{exc}\n")
        return None


def _on_client(
    home: Path,
    config: Config,
    clock: FixedClock,
    argv: list[str],
    args: argparse.Namespace,
    cwd: str,
    env: Mapping[str, str],
    out: IO[str],
    err: IO[str],
    find_command: Callable[[str], str | None],
    tty: bool,
    stdin: IO[bytes] | None,
) -> int:
    """A PC whose memory is on a server. An old `memory.db` here is a way back, not the
    memory, so no command touches it."""
    if args.command == "doctor":
        _settings(home, err)
        if args.clear:
            _clear_errors(home, local_date(clock.now(), None).isoformat(), out, err)
        code = _print_checks(
            pc_doctor(
                home,
                clock,
                latest=len(migrations()),
                code_version=__version__,
                missing_commands=[c for c in COMMANDS if find_command(c) is None],
                mode_of=_mode_of(),
            ),
            out,
        )
        return max(code, _server_checks(home, config, clock, argv, out))
    if args.command == "profile":
        here = resolve_folder(args.cwd, cwd=cwd, home=user_home(env)) if args.cwd else cwd
        outside = Outside(error_count(home), quiet_backup_line(env, clock.now()))
        out.write(client.profile(home, clock, outside, here) + "\n")
        return 0
    if args.command == "estimate":
        return _estimate(
            lambda: _copied(home, err),
            args.pair,
            args.pace,
            args.json,
            out,
            err,
            correct=config.correct,
        )
    if args.command == "outbox":
        if args.action is None:
            ok, text = outbox_check(home, clock)
            out.write(text + "\n")
            return 0 if ok else 1
        if not (home / OUTBOX_NAME).is_file():
            skipped = False
        else:
            with closing(open_outbox(home, clock)) as conn:
                skipped = Outbox(conn, clock).skip(args.seq)
        if not skipped:
            err.write(f"no item {args.seq} is waiting\n")
            return 1
        out.write(f"item {args.seq} is given up; the server is told at the next contact\n")
        return 0
    if args.command == "bring-home":
        return moving.run_bring_home(home, args.folder, clock, settings(home)[1], out, err)
    if args.command == "forget":
        connect = client.connector(home, config, commanding.COMMAND_S)
        return forgetting.forget_there(
            home, clock, argv, args, connect, tty=tty, stdin=stdin, out=out, err=err
        )
    return _there(home, config, clock, argv, args, cwd, env, out, err)


def _there(
    home: Path,
    config: Config,
    clock: FixedClock,
    argv: list[str],
    args: argparse.Namespace,
    cwd: str,
    env: Mapping[str, str],
    out: IO[str],
    err: IO[str],
) -> int:
    """What the server does. Only this PC can read the files and folders it names."""
    files: dict[str, str] = {}
    if args.command == "study-import":
        from memjoin.adapters.cli.study import read_file  # loaded only for this command

        for name, path in (("file", args.file), ("calendar", args.calendar)):
            if path is not None:
                text = read_file(path, err)
                if text is None:
                    return 1
                files[name] = text
    if args.command in _FOLDER_COMMANDS:
        folder = resolve_folder(args.folder, cwd=cwd, home=user_home(env))
        if args.command != "remove-folder" and not _is_folder(folder, err):
            return 1
        argv = [args.command, f"e{args.ref}", "--", folder]
    if args.command == "export":
        err.write("the export is made on the server\n")
    long = args.command == "consolidate"
    if long:
        err.write("the server does this now; if the line breaks, it goes on there\n")
    connect = client.connector(home, config, commanding.LONG_S if long else commanding.COMMAND_S)
    how = commanding.rule(args)
    try:
        result = commanding.run_there(home, clock, argv, how, connect, files=files)
    except commanding.NoResult as exc:
        err.write(f"{exc}\n")
        return 1
    except KeyboardInterrupt:
        err.write("stopped waiting; what the server had begun goes on there\n")
        return 1
    if result.held:
        err.write(commanding.note_held(result.held) + "\n")
    out.write(result.out)
    err.write(result.err)
    return result.code


def _server_checks(
    home: Path, config: Config, clock: FixedClock, argv: list[str], out: IO[str]
) -> int:
    """`doctor` on the server, below this PC's own. No contact is no problem by itself: the
    outbox's line says for how long."""
    how, connect = commanding.Rule(Place.SERVER), client.connector(home, config)
    try:
        result = commanding.run_there(home, clock, argv, how, connect, deliver=False)
    except commanding.NoResult as exc:
        out.write(f"{'!!' if exc.reached else 'ok'}  server: {exc}\n")
        return 1 if exc.reached else 0
    for line in (result.out + result.err).splitlines():
        mark = line[:4] if line[:4] in ("ok  ", "!!  ") else ""
        out.write(f"{mark}server · {line[len(mark) :]}\n")
    return result.code


def _mode_of() -> Callable[[Path], int] | None:
    return (lambda p: p.stat().st_mode) if os.name == "posix" else None


def _print_checks(checks: list[Check], out: IO[str]) -> int:
    for check in checks:
        out.write(f"{'ok' if check.ok else '!!'}  {check.name}: {check.text}\n")
    return 0 if all(c.ok for c in checks) else 1


def _clear_errors(home: Path, day: str, out: IO[str], err: IO[str]) -> None:
    log = home / ERROR_LOG
    if not log.is_file():
        out.write("hook errors: nothing to clear\n")
        return
    try:
        out.write(f"hook errors: moved to logs/{_archive(log, day).name}\n")
    except OSError as exc:
        err.write(f"hook errors: couldn't move the log ({type(exc).__name__})\n")


def _doctor(
    home: Path,
    clock: FixedClock,
    args: argparse.Namespace,
    out: IO[str],
    err: IO[str],
    find_command: Callable[[str], str | None],
    for_pc: bool = False,
) -> int:
    """One line per check (`ok` or `!!`); exit 1 on any problem. `--clear` archives the
    hook-error log first, never overwriting an earlier archive. `for_pc`: also what a command
    from a PC needs here, where no login shell sets up the PATH."""
    _, zone = _settings(home, err)
    if args.clear:
        _clear_errors(home, local_date(clock.now(), zone).isoformat(), out, err)
    try:
        conn = connect(home / DB_NAME)
    except sqlite3.DatabaseError as exc:
        out.write(f"!!  database: can't be opened ({type(exc).__name__}); copies are in backups/\n")
        return 1
    try:
        checks = doctor(
            conn,
            home,
            clock,
            zone,
            latest=len(migrations()),
            code_version=__version__,
            missing_commands=[c for c in COMMANDS if find_command(c) is None],
            full=args.full,
            mode_of=_mode_of(),
        )
    finally:
        conn.close()
    if for_pc:
        checks.append(Check("time zone", zone is not None, NO_ZONE if zone is None else "set"))
        gone = [name for name in ("claude", "git") if find_command(name) is None]
        text = f"not on PATH for a PC's commands: {', '.join(gone)}" if gone else "found"
        checks.append(Check("programs", not gone, text))
    return _print_checks(checks, out)


def _archive(log: Path, day: str) -> Path:
    """Move the log to the first free `hook-errors-<day>[-n].log`; a hard link claims the
    name atomically, so an earlier archive is never overwritten."""
    n = 1
    while True:
        name = f"hook-errors-{day}.log" if n == 1 else f"hook-errors-{day}-{n}.log"
        target = log.with_name(name)
        try:
            os.link(log, target)
        except FileExistsError:
            n += 1
            continue
        log.unlink()
        return target


def _interactive(stdin: IO[str], stdout: IO[str]) -> bool:
    """Both ends are a terminal (a person can answer y/N and read the text)."""
    try:
        return stdin.isatty() and stdout.isatty()
    except ValueError, OSError:  # a closed stream
        return False


def _import(
    home: Path,
    clock: FixedClock,
    args: argparse.Namespace,
    env: Mapping[str, str],
    cwd: str,
    out: IO[str],
    err: IO[str],
) -> int:
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        config, zone = _settings(home, err)
        if not _exclude_known(config, err):
            return 1
        return imports.run_import(
            conn=conn,
            clock=clock,
            transcripts=home / "transcripts",
            zone=zone,
            exclude=config.exclude,
            env=env,
            cwd=cwd,
            since=args.since,
            project=args.project,
            out=out,
            err=err,
        )
    finally:
        conn.close()


def _study_import(
    home: Path,
    clock: FixedClock,
    args: argparse.Namespace,
    out: IO[str],
    err: IO[str],
    sent: Mapping[str, str] | None,
) -> int:
    from memjoin.adapters.cli import study  # loaded only for this command

    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        _, zone = _settings(home, err)
        return study.run_study_import(
            conn=conn,
            clock=clock,
            file=args.file,
            calendar_file=args.calendar,
            write=args.write,
            out=out,
            err=err,
            program=args.program,
            ongoing=args.ongoing,
            zone=zone,
            sent=sent,
        )
    finally:
        conn.close()


_PROJECT_REF = re.compile(r"[eE]([1-9][0-9]*)", re.ASCII)


def _project_ref(text: str) -> int:
    found = _PROJECT_REF.fullmatch(text.strip())
    if found is None:
        raise argparse.ArgumentTypeError("a project's id, like e2")
    return int(found[1])


def _is_folder(folder: str, err: IO[str]) -> bool:
    if Path(folder).is_dir():
        return True
    err.write(f"no folder at {folder}\n")
    return False


_FOLDER_COMMANDS = ("move-project", "add-folder", "remove-folder")


def _project_folder(
    home: Path,
    clock: FixedClock,
    args: argparse.Namespace,
    folder: str,
    out: IO[str],
    err: IO[str],
    for_pc: bool,
) -> int:
    """The folders of project `args.ref` (D-047's shared repo, 2026-12-10; plan 0015, slice 6).
    A folder to move to or to add exists; core refuses the rest."""
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        _, zone = _settings(home, err)
        try:
            with transaction(conn):
                memory = Memory(conn, clock, zone, savepoints=True)
                if args.command == "move-project":
                    old, new = move_project(memory, args.ref, folder, keep_old=for_pc)
                else:
                    change = add_folder if args.command == "add-folder" else remove_folder
                    old = new = change(memory, args.ref, folder)
        except InvalidOperation as exc:
            err.write(f"{exc}\n")
            return 1
    finally:
        conn.close()
    if args.command != "move-project":
        out.write(f"e{new.id} {clean(new.title)}: {', '.join(new.folders) or 'no folder'}\n")
        return 0
    where = f"{old.path or 'no folder'} → {new.path}"
    out.write(f"moved e{old.id} {clean(old.title)}: {where} (now e{new.id})\n")
    if for_pc and old.path is not None:
        out.write(
            "the old folder still counts, as it may be another PC's: "
            f"memjoin remove-folder e{new.id} FOLDER takes it away\n"
        )
    return 0


def _markers(home: Path, since: str | None, out: IO[str], err: IO[str]) -> int:
    """How tasks were opened (phase 5 eval, part 6, `core.marker_report`): counts and fixed
    label words only, so Claude may run it. Exit 2 for a bad `--since`."""
    try:
        day = parse_day(since) if since is not None else None
    except InvalidOperation as exc:
        err.write(f"{exc}\n")
        return 2
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        _, zone, _ = settings(home)
        report = marker_report(conn, home, since=day, zone=zone)
    finally:
        conn.close()
    out.write(
        f"tasks: {report.tasks} · start line {report.by_start_line} · "
        f"last line {report.by_last_line}\n"
    )
    unreadable = f" · {report.unreadable} unreadable" if report.unreadable else ""
    out.write(
        f"start lines: {report.start_lines} in {report.transcripts} transcripts · "
        f"not read {report.not_read} · read but no task {report.no_task}{unreadable}\n"
    )
    labels = sorted(report.log.items(), key=lambda item: (-item[1], item[0]))
    logged = " · ".join(f"{label} {count}" for label, count in labels) or "none"
    out.write(f"markers.log: {logged}\n")
    return 0


def _time_check(home: Path, clock: FixedClock, out: IO[str], err: IO[str]) -> int:
    """Measured time against the hand times (phase 5, `core.time_check`): read-only; exit 1
    for a data dir not set up, an unknown schema or a hand-times file that isn't TOML. The
    owner's own terminal only: Claude can't run it (the Bash guard)."""
    from memjoin.core.tasks import Tasks
    from memjoin.core.time_check import render, time_check

    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        _, zone, _ = settings(home)
        tasks = Tasks(conn, clock, zone, home / "transcripts")
        try:
            check = time_check(tasks, conn, home, clock=clock, zone=zone)
        except StorageError as exc:
            err.write(f"{exc}\n")
            return 1
    finally:
        conn.close()
    out.write(render(check))
    return 0


def _recompute(home: Path, clock: FixedClock, out: IO[str], err: IO[str]) -> int:
    """Every task's stored time from its events under today's rules (`Tasks.recompute_all`),
    e.g. after the wait carry-over (owner, 2026-11-18). Prints a count only, never a time, so
    the Bash guard lets Claude run it; exit 1 for a data dir not set up or an unknown schema."""
    from memjoin.core.tasks import Tasks

    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        _, zone, _ = settings(home)
        n = Tasks(conn, clock, zone, home / "transcripts").recompute_all()
    finally:
        conn.close()
    out.write(f"recomputed {n} task{'s' if n != 1 else ''}\n")
    return 0


def _timed(
    home: Path, clock: FixedClock, args: argparse.Namespace, out: IO[str], err: IO[str]
) -> int:
    """Note a hand time (phase 5 time check, `core.hand_times`): exit 2 for bad input, 1 for an
    unknown task or a file that can't be used. It prints the hand time only, never the
    measured time or the estimate, so the check stays independent; Claude can't run it (the
    Bash guard)."""
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        _, zone, _ = settings(home)
        try:
            noted = note_hand_time(
                conn,
                home,
                args.ref,
                args.start,
                args.end,
                breaks_min=args.breaks,
                day=args.day,
                note=args.note,
                clock=clock,
                zone=zone,
            )
        except InvalidOperation as exc:
            err.write(f"{exc}\n")
            return 2
        except (RecordNotFound, StorageError) as exc:
            err.write(f"{exc}\n")
            return 1
        except OSError as exc:
            err.write(f"{HAND_TIMES} can't be written ({type(exc).__name__})\n")
            return 1
    finally:
        conn.close()
    span = f"{noted.start:%H:%M}-{noted.end:%H:%M}"
    out.write(
        f"{noted.task} noted: {noted.day} {span}, breaks {noted.breaks_min} min "
        f"→ {noted.minutes} min\n"
    )
    if noted.replaced:
        out.write(f"replaces the earlier note of {noted.task} (the last one counts)\n")
    return 0


def _todo_time(
    home: Path, clock: FixedClock, todos: list[str], as_json: bool, out: IO[str], err: IO[str]
) -> int:
    """Measured time per to-do for `tasks` (coordinator notice item 1; owner D-024): read
    only, and never for Claude, whose own call the Bash guard refuses. With `as_json`, stdout
    only ever holds JSON."""
    bad = [t for t in todos if not _TODO_UUID.fullmatch(t.strip().lower())]
    if bad:
        err.write("a to-do uuid looks like 0f0e0d0c-0b0a-4090-8080-706050403020\n")
        return 2
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        _, zone, _ = settings(home)
        found = todo_time(conn, clock, zone, todos, transcripts=home / "transcripts")
        devices = Devices(conn, clock).known()
    finally:
        conn.close()
    if as_json:
        answer = {
            "todos": [
                {
                    "todo": f.todo,
                    "tasks": len(f.tasks),
                    "active_s": f.active_s,  # exact: the rounded minutes needn't add up
                    "active_min": round(f.active_s / 60),
                    "open": f.open,
                    "linked": [
                        {
                            "kind": t.kind,
                            "pace": t.pace,
                            "status": t.status,
                            "active_s": t.active_s,
                            "active_min": round(t.active_s / 60),
                        }
                        for t in f.tasks
                    ],
                }
                for f in found
            ],
            # the PCs that send here: what one hasn't sent yet is missing above
            "devices": [
                {
                    "name": d.name,
                    "heard_at": None if d.heard_at is None else format_instant(d.heard_at),
                    "held": d.held,  # when it was last heard from
                }
                for d in devices
            ],
        }
        out.write(json.dumps(answer) + "\n")
        return 0
    for f in found:
        state = " · open" if f.open else ""
        tasks = f"{len(f.tasks)} task" + ("" if len(f.tasks) == 1 else "s")
        out.write(f"{f.todo} · {tasks} · {round(f.active_s / 60)} min{state}\n")
    return 0


CORRECTION_OFF = "correction off: config.toml [estimates] correct = false"
_TODO_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.ASCII)


def _estimate(
    database: Callable[[], sqlite3.Connection | None],
    pair: list[str],
    pace: Pace | None,
    as_json: bool,
    out: IO[str],
    err: IO[str],
    *,
    correct: bool,
) -> int:
    """The user's view of calibration, and other systems' with `as_json` (Claude never sees
    it; owner, 2026-11-05). Read-only. With `as_json`, stdout only ever holds JSON. With the
    correction off (D-048) the JSON carries no corrected number and the predictors don't run;
    the owner's text still shows what the correction would say, marked off."""
    if len(pair) not in (0, 2):
        err.write("give both a kind and a raw estimate (feature 45m), or neither\n")
        return 2
    raw = None
    if pair:
        if pair[0] not in TASK_KINDS:
            err.write(f"unknown task kind; use one of {', '.join(TASK_KINDS)}\n")
            return 2
        try:
            plain = re.fullmatch(r"[1-9][0-9]{0,3}", pair[1], re.ASCII)  # minutes, ASCII
            raw = int(pair[1]) if plain else parse_duration(pair[1])
        except ValueError:
            err.write("a raw estimate looks like 45, 45m or 1h30m\n")
            return 2
        if not 1 <= raw <= 1440:
            err.write("a raw estimate is 1 to 1440 minutes\n")
            return 2
    conn = database()
    if conn is None:
        return 1
    try:
        found, dropped = samples(conn)
        chosen = (pace or default_pace(pair[0])) if pair else None
        combined, by = (None, None)
        if raw is not None and chosen is not None and as_json and correct:
            combined, by = _predicted(conn, found, pair[0], raw, chosen)
    finally:
        conn.close()
    if raw is None or chosen is None:
        if not correct:
            out.write(CORRECTION_OFF + "\n")
        out.write(table(found, dropped) + "\n")
    else:
        count = dropped.get((chosen, pair[0]), 0)
        calibration = calibrate(found, pair[0], pace=chosen, dropped=count)
        if as_json:
            answer = estimate_json(calibration, raw, combined=combined, by=by, correct=correct)
            out.write(json.dumps(answer, allow_nan=False) + "\n")
        else:
            out.write(estimate_text(calibration, raw, correct=correct) + "\n")
    return 0


def _predicted(
    conn: sqlite3.Connection, found: list[Sample], kind: str, raw: int, pace: Pace
) -> tuple[float | None, float | None]:
    """The centre and "by" as a task started now would get them, without a session's model.
    Anything that goes wrong gives none: the rest of the answer stands."""
    from memjoin.core.predictors import predict
    from memjoin.core.scoring import by_minutes, scored_tasks

    try:
        combined = predict(found, kind, raw, pace=pace).combined
        if combined is None or not math.isfinite(combined):
            return None, None
        return combined, by_minutes(combined, scored_tasks(conn, pace))
    except ValueError, ArithmeticError, sqlite3.Error:
        return None, None


def _profile(
    home: Path, clock: FixedClock, cwd: str, out: IO[str], err: IO[str], env: Mapping[str, str]
) -> int:
    conn = connect(home / DB_NAME)
    try:
        if not _schema_current(conn, err):
            return 1
        config, zone = _settings(home, err)
        card = session_card(
            conn,
            clock,
            cwd=cwd,
            config=config,
            zone=zone,
            hook_errors=error_count(home),
            backup_notice=quiet_backup_line(env, clock.now()),
        )
    finally:
        conn.close()
    out.write(card.text + "\n")
    return 0


def _migrate(home: Path, clock: FixedClock, out: IO[str], err: IO[str]) -> int:
    status = _migrate_db(home / DB_NAME, home, clock, err)
    if status is None:
        return 1
    out.write(f"{status}\n")
    return 0


def _migrate_db(db_path: Path, home: Path, clock: FixedClock, err: IO[str]) -> str | None:
    """Migrate with a backup first (none for an empty v0 database). None on refusal, with one
    line on stderr, never a traceback (wave 2, A6.7). The backup comes before any migration,
    so a failing one means nothing ran; a database error may come after some migrations, so
    that line claims nothing about the state (each migration commits whole or not at all)."""
    conn = connect(db_path)
    try:
        result = migrate(conn, migrations(), backup_dir=home / "backups", clock=clock)
    except (SchemaTooNewError, MigrationError) as exc:
        prefix = "" if isinstance(exc, SchemaTooNewError) else "migration failed: "
        err.write(f"{prefix}{exc}\n")
        return None
    except OSError as exc:
        err.write(f"backup failed, nothing migrated: {type(exc).__name__}\n")
        return None
    except sqlite3.Error as exc:
        err.write(f"migration stopped: {type(exc).__name__}\n")
        return None
    finally:
        conn.close()
    if result.from_version == result.to_version:
        return f"schema v{result.to_version} is current"
    backup = f" (backup: {result.backup})" if result.backup else ""
    return f"schema v{result.from_version} → v{result.to_version}{backup}"


def run() -> None:
    # Output is UTF-8 with replacement (never crash on a console); input stays bytes and the
    # change list is decoded strictly in `consolidate`, so a mangled list is refused, not guessed.
    for stream in (sys.stdout, sys.stderr):  # the card has "·"; Windows consoles default to cp1252
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    code = main(
        sys.argv[1:],
        stdout=sys.stdout,
        stderr=sys.stderr,
        env=os.environ,
        now=datetime.now(UTC),
        stdin=sys.stdin.buffer,
        cwd=str(Path.cwd()),
        git=shutil.which("git"),
        tty=_interactive(sys.stdin, sys.stdout),
        live_clock=SystemClock(),
    )
    sys.exit(code)


if __name__ == "__main__":
    run()
