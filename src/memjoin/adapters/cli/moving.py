"""The commands that move the memory between machines (plan 0015, slice 7b; the guide is
`docs/move-to-a-server.md`):

- `retire --to NAME --copy FOLDER`: on the machine that has the memory. Background work is
  finished first, as a server couldn't: it can't read this machine's conversations.
- `init --server NAME`: this PC's memory is on a server from now on.
- `bring-home FOLDER`: this PC takes the memory back, from a folder that `retire` made there.
- `device list` and `device remove NAME`: the PCs that send to this memory.
"""

import argparse
import contextlib
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from typing import IO

from memjoin.adapters.cli.common import log_error, settings
from memjoin.adapters.cli.ending import end_session
from memjoin.adapters.cli.sending import Link, Stopped, Unreachable, renew, say_hello
from memjoin.adapters.cli.wire import BadMessage
from memjoin.core import moving
from memjoin.core.backups import BackupBusyError
from memjoin.core.clock import Clock, FixedClock, format_instant, local_date
from memjoin.core.config import Config, change_server, load_config, with_server
from memjoin.core.copies import FOLDER, newest
from memjoin.core.db import MOVED
from memjoin.core.devices import Device, Devices
from memjoin.core.errors import InvalidOperation, StorageError
from memjoin.core.forget_here import old_memory
from memjoin.core.outbox import Outbox, open_outbox
from memjoin.core.paths import CONFIG_NAME, DB_NAME, OUTBOX_NAME
from memjoin.core.sessions import Sessions
from memjoin.core.tasks import Tasks
from memjoin.core.transcript_lines import last_written
from memjoin.core.transcripts import copy_path

_AT_ONCE = timedelta(seconds=-1)  # idle or not
_MANY = 1_000_000  # no limit


def run_retire(
    conn: sqlite3.Connection,
    home: Path,
    clock: FixedClock,
    args: argparse.Namespace,
    out: IO[str],
    err: IO[str],
) -> int:
    try:
        if args.undo:
            if not args.yes:
                err.write(
                    "only when the new place has stored nothing yet: else two machines each "
                    "have a part of the memory. If that is so, run it again with --yes\n"
                )
                return 1
            if not moving.come_back(conn, home):
                err.write("this memory hasn't moved\n")
                return 1
            out.write("this memory is in use here again\n")
            return 0
        folder = Path(args.copy).expanduser().absolute()
        if not moving.active(conn, clock):  # else `retire` says so
            _finish_work(conn, home, clock)
        copied = moving.retire(conn, home, args.to, folder, clock)
    except BackupBusyError:
        err.write("busy: a transcript copy or a backup is running; try again\n")
        return 1
    except (InvalidOperation, StorageError) as exc:
        err.write(f"{exc}\n")
        return 1
    except (OSError, sqlite3.DatabaseError) as exc:
        err.write(f"the copy failed ({type(exc).__name__}); this memory is still in use here\n")
        return 1
    out.write(
        f"copied to {folder}: {DB_NAME} ({copied.sessions} sessions) and "
        f"{copied.transcripts} transcripts\n"
        f"this memory has moved to {args.to}: nothing is stored here any more\n"
        "both folders still hold all of it, backups/ too, and `memjoin forget` there doesn't "
        "reach them: delete the copy when it has arrived, and this one when you no longer need "
        "it as a way back\n"
        "a daily run on this machine: `memjoin timer remove`\n"
    )
    return 0


def _finish_work(conn: sqlite3.Connection, home: Path, clock: FixedClock) -> None:
    """End what was left open and copy every conversation that has no copy yet. One whose file
    is gone stays without."""
    from memjoin.adapters.cli.hook import copy_session, last_write

    zone = settings(home)[1]
    sessions = Sessions(conn, clock, zone)
    tasks = Tasks(conn, clock, zone, home / "transcripts")

    def failed(step: str, exc: BaseException) -> None:
        log_error(home, clock.now(), "retire", step, exc)

    for session in sessions.sweep_orphans(
        except_ext_id="", last_write=last_write, idle=moving.ACTIVE
    ):
        end_session(session.ext_id, sessions, tasks, copy=lambda _: None, failed=failed)
    for ext_id in sessions.uncopied(limit=_MANY):
        copy_session(sessions, ext_id, home)


# --- a PC and its server ---


def use_server(
    home: Path,
    host: str,
    clock: Clock,
    connector: Callable[[Config], Callable[[], Link]],
    remove_timer: Callable[[], None],
    out: IO[str],
    err: IO[str],
) -> int:
    """`init --server`, when the data folder has its `config.toml`."""
    config, _ = load_config(home / CONFIG_NAME)
    if config.sends:
        if config.server == host:
            out.write(f"this PC's memory is on {host} already\n")
            return 0
        err.write(f"this PC's memory is on {config.server or 'another server'} already\n")
        return 1
    if _live_memory(home):
        err.write(
            f"{home / DB_NAME} is a memory in use. Move it first, with `memjoin retire` (see the "
            "guide), or put it elsewhere if it isn't needed\n"
        )
        return 1
    connect = connector(Config(sends=True, server=host))
    fresh = not (home / OUTBOX_NAME).exists()
    try:
        with closing(open_outbox(home, clock)) as conn, closing(connect()) as link:
            say_hello(link, Outbox(conn, clock), clock, [])
        change_server(home / CONFIG_NAME, host)
    except (Unreachable, Stopped, BadMessage, InvalidOperation, OSError) as exc:
        if fresh:
            _drop_outbox(home)
        why = exc.why.get("error") or exc.why.get("why") if isinstance(exc, Stopped) else exc
        err.write(f"{host} can't be used yet ({why}); nothing was changed\n")
        return 1
    out.write(f"{CONFIG_NAME}: this PC's memory is on {host}\n")
    renew(home, clock, connect)
    out.write("a copy of it is here\n" if newest(home) else "no copy of it yet: memjoin doctor\n")
    remove_timer()
    if old := old_memory(home):
        out.write(f"kept as a way back: {', '.join(old)}\n")
    return 0


def _live_memory(home: Path) -> bool:
    path = home / DB_NAME
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with closing(sqlite3.connect(path, autocommit=True)) as conn:
        return int(conn.execute("PRAGMA user_version").fetchone()[0]) < MOVED


def _drop_outbox(home: Path) -> None:
    for name in (OUTBOX_NAME, f"{OUTBOX_NAME}-wal", f"{OUTBOX_NAME}-shm"):
        with contextlib.suppress(OSError):
            (home / name).unlink(missing_ok=True)


def run_bring_home(
    home: Path, folder: str, clock: Clock, zone: tzinfo | None, out: IO[str], err: IO[str]
) -> int:
    with closing(open_outbox(home, clock)) as conn:
        outbox = Outbox(conn, clock)
        held, uuid, answered = outbox.held(), outbox.uuid, outbox.newest()
    if held:
        err.write(
            f"{held} item(s) of this PC never reached the server, and the copy lacks them: run "
            "`memjoin retire --undo --yes` there, then `memjoin outbox` here until nothing "
            "waits, and make the copy again\n"
        )
        return 1
    day = local_date(clock.now(), zone)
    try:
        with_server((home / CONFIG_NAME).read_text(encoding="utf-8"), None)  # can it be changed?
        path = Path(folder).expanduser().absolute()
        found = moving.bring_home(home, path, uuid, answered, day)
        change_server(home / CONFIG_NAME, None)
    except (InvalidOperation, StorageError) as exc:
        err.write(f"{exc}\n")
        return 1
    except (OSError, sqlite3.DatabaseError) as exc:
        err.write(f"stopped ({type(exc).__name__}); this PC still uses the server: try again\n")
        return 1
    out.write(
        f"this memory is on this PC again: {found.sessions} sessions, {found.transcripts} "
        "transcripts\n"
    )
    if found.aside:
        out.write(f"what lay here before: {', '.join(found.aside)}\n")
    with closing(open_outbox(home, clock)) as conn:
        late = Outbox(conn, clock).held()
    if late:  # a session was open after all
        out.write(f"{late} item(s) came meanwhile and are only in {OUTBOX_NAME}\n")
    else:
        _drop_outbox(home)
        shutil.rmtree(home / FOLDER, ignore_errors=True)
    out.write(
        f"delete {path}: `memjoin forget` doesn't reach it\n"
        "for the daily run: `memjoin timer install`; for the export: `memjoin export`\n"
    )
    return 0


# --- the PCs of this memory ---


def run_device(
    conn: sqlite3.Connection,
    home: Path,
    clock: FixedClock,
    args: argparse.Namespace,
    out: IO[str],
    err: IO[str],
) -> int:
    devices = Devices(conn, clock)
    if args.action == "list":
        known = devices.known()
        out.writelines(f"{device.name}: {_state(device)}\n" for device in known)
        if not known:
            out.write("no PC sends here\n")
        return 0
    found = next((device for device in devices.known() if device.name == args.name), None)
    if found is not None and not args.yes:
        out.write(
            f"{found.name}: {_state(found)}\n"
            "What it hasn't sent by then is lost, its task times too. If it still works, let it "
            "send first (`memjoin outbox` there). Then run this again with --yes\n"
        )
        return 1
    # its sessions first: if that fails, the PC is still there to be removed again
    ended = 0 if found is None else _end_sessions(conn, home, clock, found)
    try:
        device = devices.remove(args.name)
    except InvalidOperation as exc:
        err.write(f"{exc}\n")
        return 1
    out.write(
        f"{device.name} is removed; {ended} open session(s) ended at their last activity\n"
        "still to do: delete its line in ~/.ssh/authorized_keys on the server, or it can come "
        "back as a new PC; and delete the data folder on that PC, which holds a copy\n"
    )
    return 0


def _state(device: Device) -> str:
    heard = "never heard from" if device.heard_at is None else format_instant(device.heard_at)
    held = "" if not device.held else f", still held {device.held} item(s) then"
    return heard + held if device.heard_at is None else f"last heard {heard}{held}"


def _end_sessions(conn: sqlite3.Connection, home: Path, clock: FixedClock, device: Device) -> int:
    """Nothing sweeps the sessions of a PC that never comes again."""
    zone, files = settings(home)[1], home / "transcripts"
    sessions = Sessions(conn, clock, zone, device=device.id)
    tasks = Tasks(conn, clock, zone, files, device=device.id)

    def copy(ext_id: str) -> None:
        if copy_path(files, ext_id).is_file():
            sessions.mark_copied(ext_id)

    def failed(step: str, exc: BaseException) -> None:
        log_error(home, clock.now(), "device", step, exc)

    def written(ext_id: str) -> datetime | None:
        return last_written(copy_path(files, ext_id))

    ended = sessions.sweep_orphans(except_ext_id="", last_write=written, idle=_AT_ONCE)
    for session in ended:
        end_session(session.ext_id, sessions, tasks, copy=copy, failed=failed)
    return len(ended)
