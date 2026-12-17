"""`sysbackup`: the command line.

`main` never exits: argparse's own exits (usage errors, `--help`, `--version`) become its
return code, and its output goes to the given streams, so the CLI is testable as a function.
Exit codes: 0 ok, 1 a backup problem (a failed set, another run going, restic missing),
2 a usage or config problem.
"""

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import IO

import sysbackup
from sysbackup.config import ConfigError, default_home, load
from sysbackup.init import init
from sysbackup.lock import Busy
from sysbackup.paths import Home
from sysbackup.restic import Restic, Runner, find_restic, subprocess_runner
from sysbackup.restore import forget_history, restore
from sysbackup.run import UnknownSet, run_sets
from sysbackup.status import STALE_DAYS, SetState, StatusError, parse_instant, read_status, states
from sysbackup.timer import DEFAULT_AT, System, at_time, run_timer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sysbackup",
        description="One encrypted off-machine backup for every data folder (restic).",
    )
    parser.add_argument("--version", action="version", version=f"sysbackup {sysbackup.__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    initing = commands.add_parser("init", help="set up the folder, the password and the repository")
    initing.add_argument(
        "--repository", help="restic's repository, e.g. rclone:b2:BUCKET/sysbackup"
    )
    running = commands.add_parser("run", help="back up every set, or the ones named")
    running.add_argument("sets", nargs="*", metavar="SET")
    commands.add_parser("status", help="each set's last backup; exit 1 if one is over 3 days old")
    restoring = commands.add_parser("restore", help="restore one set into a new folder")
    restoring.add_argument("set", metavar="SET")
    restoring.add_argument("--target", required=True, type=Path, help="a new or empty folder")
    restoring.add_argument("--host", help="only snapshots from this device")
    restoring.add_argument("--snapshot", help="this snapshot id instead of the newest")
    restoring.add_argument("--repository", help="when there is no config.toml (a new machine)")
    restoring.add_argument("--password-file", type=Path, help="when there is no password file")
    forgetting = commands.add_parser(
        "forget-history", help="a fresh backup of a set, then delete all its older snapshots"
    )
    forgetting.add_argument("set", metavar="SET")
    forgetting.add_argument("--yes", action="store_true", help="don't ask")
    timing = commands.add_parser("timer", help="run sysbackup run once a day").add_subparsers(
        dest="action", metavar="ACTION", required=True
    )
    installing = timing.add_parser("install", help="add or replace the daily run")
    installing.add_argument("--at", type=at_time, default=DEFAULT_AT, help="local time, HH:MM")
    timing.add_parser("status", help="say whether the daily run is installed")
    timing.add_parser("remove", help="take the daily run away")
    return parser


def main(
    argv: Sequence[str],
    *,
    out: IO[str],
    err: IO[str],
    env: Mapping[str, str],
    runner: Runner = subprocess_runner,
    now: Callable[[], datetime] | None = None,
    user_home: Path | None = None,
    system: System | None = None,
    today: date | None = None,
    stdin: IO[str] | None = None,
    interactive: bool | None = None,
) -> int:
    parser = _parser()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            args = parser.parse_args(list(argv))
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    user_home = user_home or Path.home()
    clock = now or (lambda: datetime.now(UTC))
    try:
        home = Home(default_home(env, user_home))
    except ConfigError as exc:
        err.write(f"sysbackup: {exc}\n")
        return 2
    program = find_restic(env)

    def restic_for(repository: str) -> Restic:
        assert program is not None
        return Restic(program, repository, home.password, runner=runner, env=env)

    if args.command == "init":
        if program is None:
            err.write("sysbackup: restic is not on PATH; install it first\n")
            return 1
        return init(home, args.repository, restic_for, user_home=user_home, out=out, err=err)
    if args.command == "status":
        return _status(home, clock(), user_home, out, err)
    if args.command == "restore":
        return _restore(args, home, program, runner, env, user_home, out, err)
    if args.command == "forget-history":
        reader = stdin or sys.stdin
        asked = reader.isatty() if interactive is None else interactive
        return _forget_history(
            args, home, restic_for if program else None, clock, user_home, reader, asked, out, err
        )
    if args.command == "timer":
        # Only install needs the list; remove and status work with it gone or broken.
        try:
            repository = load(home.root, user_home=user_home).repository
        except ConfigError as exc:
            if args.action == "install":
                err.write(f"sysbackup: {exc}\n")
                return 2
            repository = ""
        machine = system or System(
            sys.platform, env, lambda c: shutil.which(c, path=env.get("PATH")), subprocess.run
        )
        return run_timer(
            args.action,
            getattr(args, "at", DEFAULT_AT),
            home=home,
            usual=default_home({}, user_home),
            repository=repository,
            today=today or date.today(),  # the machine's own local date, as the scheduler's
            system=machine,
            out=out,
            err=err,
        )
    return _run(home, args.sets, restic_for if program else None, clock, user_home, out, err)


def _restore(
    args: argparse.Namespace,
    home: Home,
    program: str | None,
    runner: Runner,
    env: Mapping[str, str],
    user_home: Path,
    out: IO[str],
    err: IO[str],
) -> int:
    """Works without `config.toml` on a new machine: `--repository` (and `--password-file`
    when the password isn't in the sysbackup folder)."""
    if program is None:
        err.write("sysbackup: restic is not on PATH; install it first\n")
        return 1
    guarded: tuple[Path, ...] = ()
    repository = args.repository
    try:
        config = load(home.root, user_home=user_home)
        guarded = tuple(s.path for s in config.sets)
        repository = repository or config.repository
    except ConfigError as exc:
        if repository is None:
            err.write(f"sysbackup: {exc} (or give --repository)\n")
            return 2
        if home.config.exists():
            err.write("sysbackup: note: config.toml can't be read, so the target isn't checked "
                      "against the backed-up folders\n")  # fmt: skip
    password = args.password_file or home.password
    if not password.is_file():
        err.write(f"sysbackup: no password file at {password}; give --password-file\n")
        return 2
    restic = Restic(program, repository, password, runner=runner, env=env)
    return restore(
        args.set,
        args.target,
        restic,
        host=args.host,
        snapshot=args.snapshot,
        guarded=guarded,
        out=out,
        err=err,
    )


def _forget_history(
    args: argparse.Namespace,
    home: Home,
    restic_for: Callable[[str], Restic] | None,
    now: Callable[[], datetime],
    user_home: Path,
    stdin: IO[str],
    interactive: bool,
    out: IO[str],
    err: IO[str],
) -> int:
    if not args.yes and not interactive:
        err.write("sysbackup: forget-history deletes backups; outside a terminal add --yes\n")
        return 2
    if restic_for is None:
        err.write("sysbackup: restic is not on PATH; install it first\n")
        return 1
    try:
        config = load(home.root, user_home=user_home)
    except ConfigError as exc:
        err.write(f"sysbackup: {exc}\n")
        return 2

    def ask(question: str) -> bool:
        out.write(question)
        out.flush()
        answer = stdin.readline()  # "" at the end of input: a no
        return answer.strip().lower() in ("y", "yes")

    return forget_history(
        args.set,
        config,
        home,
        restic_for(config.repository),
        now=now,
        confirm=None if args.yes else ask,
        out=out,
        err=err,
    )


def _status(home: Home, now: datetime, user_home: Path, out: IO[str], err: IO[str]) -> int:
    """Reads only `config.toml` and `status.json`: no restic, so it works offline."""
    try:
        config = load(home.root, user_home=user_home)
    except ConfigError as exc:
        err.write(f"sysbackup: {exc}\n")
        return 2
    try:
        status = read_status(home.status)
    except StatusError as exc:
        err.write(f"sysbackup: status.json can't be used ({exc})\n")
        return 1
    found = states(config, status, now)
    for state in found:
        out.write(_set_line(state, now) + "\n")
    out.write(_maintenance_line(status.get("maintenance")) + "\n")
    return 1 if any(s.stale for s in found) else 0


def _set_line(state: SetState, now: datetime) -> str:
    """Dates are UTC days, as status.json keeps them."""
    if not state.present:
        return f"{state.name}: folder missing, not backed up"
    if state.last_backup is None:
        line = f"{state.name}: never backed up"
    else:
        days = (now - state.last_backup) // timedelta(days=1)
        age = "1 day ago" if days == 1 else f"{days} days ago"
        line = f"{state.name}: last backup {state.last_backup.date()}, {age}"
        if state.stale:
            line += f" · over {STALE_DAYS} days old"
    if state.result not in (None, "ok", "missing"):
        line += f" · last run: {state.result}"
    return line


def _maintenance_line(entry: object) -> str:
    if not isinstance(entry, dict):
        return "maintenance: never ran"
    last = parse_instant(entry.get("last_success"))
    line = f"maintenance: last ok {last.date()}" if last else "maintenance: never ok"
    if entry.get("result") not in (None, "ok"):
        line += f" · last run: {entry['result']}"
    return line


def _run(
    home: Home,
    names: Sequence[str],
    restic_for: Callable[[str], Restic] | None,
    now: Callable[[], datetime],
    user_home: Path,
    out: IO[str],
    err: IO[str],
) -> int:
    try:
        config = load(home.root, user_home=user_home)
    except ConfigError as exc:
        err.write(f"sysbackup: {exc}\n")
        return 2
    restic = restic_for(config.repository) if restic_for else None
    try:
        report = run_sets(config, home, restic, now=now, only=names)
    except UnknownSet as exc:
        err.write(f"sysbackup: {exc}\n")
        return 2
    except Busy as exc:
        err.write(f"sysbackup: {exc}\n")
        return 1
    for outcome in report.sets:
        out.write(f"{outcome.name} {outcome.result}\n")
    if report.maintenance is not None:
        out.write(f"maintenance {report.maintenance}\n")
    if restic is None:
        err.write("sysbackup: restic is not on PATH, so nothing was backed up\n")
    return 0 if report.ok() else 1


def run() -> None:
    sys.exit(main(sys.argv[1:], out=sys.stdout, err=sys.stderr, env=os.environ))
