"""`memjoin serve --device NAME`: the server's end of one contact with a PC (plan 0015).

The PC starts it over `ssh`. Its key may start nothing else (`authorized_keys`), and the name
stands there too, so a PC can't say it is another one. Everything a step stores is stored when
its answer is sent; a connection that breaks loses answers, never items.

An error's text can hold the user's words, so only its type is sent and logged.
"""

import sqlite3
import time
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import IO, Any

from memjoin.adapters.cli.applying import (
    AskedItem,
    ShownItem,
    add_lines,
    apply_asked,
    apply_hook,
    apply_shown,
    known_lines,
)
from memjoin.adapters.cli.commanding import NotForAPC, UnknownCommand
from memjoin.adapters.cli.common import (
    error_count,
    log_error,
    migrations,
    quiet_backup_line,
    settings,
)
from memjoin.adapters.cli.jobs import Spawn
from memjoin.adapters.cli.places import write_sweep_stamp
from memjoin.adapters.cli.wire import (
    PROTOCOL,
    BadMessage,
    decode_asked,
    decode_checkouts,
    decode_forgotten,
    decode_item,
    decode_lines,
    decode_shown,
    encode_copy,
    number,
    read_message,
    text,
    to_line,
    unpack,
)
from memjoin.core import forgotten
from memjoin.core.clock import Clock, FixedClock, format_instant
from memjoin.core.copies import About
from memjoin.core.db import connect, is_temporary, transaction
from memjoin.core.devices import Answer, Device, Devices, OutOfOrder, QueueStuck
from memjoin.core.errors import InvalidOperation, MovedError, SchemaTooNewError
from memjoin.core.folders import keep_checkout
from memjoin.core.migrate import migrate
from memjoin.core.moving import moved_to
from memjoin.core.outbox import ASKED, SHOWN
from memjoin.core.pages import changes, image
from memjoin.core.paths import DB_NAME, SWEEP_STAMP
from memjoin.core.sessions import sweep_due
from memjoin.core.transcript_end import TranscriptBehind

BUSY_MS = 15_000  # another PC's item holds the write lock while it reads its transcript
WORK_S = 45.0  # on one message, then the rest is asked for again: the PC waits only so long


# The command and the contents of its files → what it printed, its errors and its exit code.
Runner = Callable[[list[str], Mapping[str, str]], tuple[str, str, int]]


class UnknownKind(Exception):
    """An item from a newer memjoin than this one."""


class Refused(Exception):
    """The contact can't go on; the code is for the PC."""


def serve(
    stdin: IO[bytes],
    stdout: IO[str],
    home: Path,
    name: str,
    clock: Clock,
    spawn: Spawn,
    env: Mapping[str, str] | None = None,
    run: Runner | None = None,
) -> int:
    """One contact. 0: it ended as it should. `env`: where this machine's backup status is;
    None: not told, so nothing is said of it. `run`: does a command of the user's."""
    try:
        hello = read_message(stdin)  # first: the PC reads no answer before it has spoken
        if hello is None:
            return 1
        if not (home / DB_NAME).is_file():
            raise Refused("not set up")
        with closing(connect(home / DB_NAME, busy_timeout_ms=BUSY_MS)) as conn:
            migrate(conn, migrations(), backup_dir=home / "backups", clock=clock)
            return _contact(conn, hello, stdin, stdout, home, name, clock, spawn, env, run)
    except Refused as exc:
        code = str(exc)
    except BadMessage:
        code = "message"
    except MovedError:  # its items stay in the PC's outbox
        code = f"the memory moved to {moved_to(home) or 'another machine'}"
    except SchemaTooNewError:
        code = "server too old"
    except Exception as exc:
        code = "later"
        if not is_temporary(exc):
            log_error(home, clock.now(), "serve", "contact", exc)
            code = type(exc).__name__
    _say(stdout, {"error": code})
    return 1


def _contact(
    conn: sqlite3.Connection,
    hello: dict[str, Any],
    stdin: IO[bytes],
    stdout: IO[str],
    home: Path,
    name: str,
    clock: Clock,
    spawn: Spawn,
    env: Mapping[str, str] | None,
    run: Runner | None,
) -> int:
    if number(hello, "protocol") > PROTOCOL:  # an older PC is fine: the server goes first
        raise Refused("server too old")
    devices, uuid = Devices(conn, clock), text(hello, "outbox")
    try:
        device = devices.add(uuid, name)
    except InvalidOperation as exc:
        raise Refused(str(exc)) from exc  # fixed texts: retired, or another PC's
    _say(
        stdout,
        {
            "protocol": PROTOCOL,
            "now": format_instant(clock.now()),
            "last_seq": device.last_seq,
            "sessions": _known(conn, home, uuid, hello.get("sessions")),
            "forgotten": forgotten.read(conn).digest(),
        },
    )
    restored = False
    while (message := read_message(stdin)) is not None:
        if "held" in message:
            forgot = message.get("forgot")
            forgot = forgot if isinstance(forgot, str) else None  # nothing yet, or an older PC
            devices.heard(uuid, held=number(message, "held"), forgot=forgot)
            devices.prune(uuid)
            _say(stdout, {"ok": True})
            _housekeeping(home, clock, spawn, now=restored)
            return 0
        if "forgotten" in message:
            forgotten.learn(conn, clock, decode_forgotten(message["forgotten"]))
            restored = bool(forgotten.back(conn))
            _say(stdout, {"ok": True})
            continue
        if "run" in message:
            _say(stdout, _run(message["run"], devices, uuid, home, clock, run))
            continue
        if "repos" in message:
            device = devices.get(uuid)
            with transaction(conn):
                for checkout in decode_checkouts(message["repos"]):
                    if checkout is not None:
                        keep_checkout(conn, device.id, checkout)
            _say(stdout, {"ok": True})
            continue
        if "copy" in message:
            _say(stdout, {"copy": _copy(message["copy"], conn, home, clock, env)})
            continue
        if "sessions" in message:
            found = _known(conn, home, uuid, message["sessions"])
            _say(stdout, {"sessions": found})
            continue
        steps = message.get("do")
        if not isinstance(steps, list):
            raise BadMessage("nothing to do")
        _say(stdout, _do(steps, conn, home, uuid, clock))
    return 1


def _say(stdout: IO[str], message: dict[str, Any]) -> None:
    stdout.write(to_line(message))
    stdout.flush()


def _run(
    request: object, devices: Devices, uuid: str, home: Path, clock: Clock, run: Runner | None
) -> dict[str, Any]:
    """A command typed on the PC. It gives its output, or the type of what went wrong."""
    if not isinstance(request, dict) or run is None:
        raise BadMessage("no command")
    argv, files = request.get("argv"), request.get("files")
    if not isinstance(argv, list) or not all(isinstance(word, str) for word in argv):
        raise BadMessage("no command")
    if not isinstance(files, dict) or not all(isinstance(text, str) for text in files.values()):
        raise BadMessage("no files")
    devices.heard(uuid, held=number(request, "held"))  # `todo-time` tells it
    if argv[:2] == ["device", "remove"] and devices.get(uuid).name in argv[2:]:
        text = "that is this PC; to take the memory back here, see `memjoin bring-home`\n"
        return {"out": "", "err": text, "code": 1}
    try:
        out, err, code = run(argv, files)
    except NotForAPC:
        raise Refused("not for a PC") from None
    except UnknownCommand:
        raise Refused("server too old") from None
    except Exception as exc:
        log_error(home, clock.now(), "serve", "run", exc)
        return {"failed": type(exc).__name__}
    return {"out": out, "err": err, "code": code}


def _known(
    conn: sqlite3.Connection, home: Path, uuid: str, sessions: object
) -> dict[str, dict[str, Any] | None]:
    if not isinstance(sessions, list) or not all(isinstance(s, str) for s in sessions):
        raise BadMessage("no sessions")
    found = {ext_id: known_lines(conn, home, uuid, ext_id) for ext_id in sessions}
    return {ext_id: None if known is None else asdict(known) for ext_id, known in found.items()}


def _copy(
    wanted: object,
    conn: sqlite3.Connection,
    home: Path,
    clock: Clock,
    env: Mapping[str, str] | None,
) -> dict[str, Any]:
    """The pages the PC lacks, as of now: what it just sent is in them."""
    if not isinstance(wanted, dict):
        raise BadMessage("no copy asked for")
    schema = len(migrations())
    if number(wanted, "schema") != schema:
        return {"schema": schema}
    found = changes(image(conn), unpack(wanted, "prints"))
    return encode_copy(schema, found, _about(home, clock, env))


def _about(home: Path, clock: Clock, env: Mapping[str, str] | None) -> About:
    config = settings(home)[0]
    errors = error_count(home)
    backup = None if env is None else quiet_backup_line(env, clock.now())
    notes = [f"hook errors: {errors} (memjoin doctor there)"] if errors else []
    notes += [backup] if backup else []
    return About(
        zone=config.zone,
        card_max_tokens=config.card_max_tokens,
        languages=config.languages,
        exclude_known=config.exclude_known,
        notes=tuple(f"on the server: {note}" for note in notes),
    )


def _do(
    steps: list[object], conn: sqlite3.Connection, home: Path, uuid: str, clock: Clock
) -> dict[str, Any]:
    """Each step in turn, up to the first that can't be done now."""
    done: list[dict[str, Any]] = []
    until = time.monotonic() + WORK_S
    for step in steps:
        if done and time.monotonic() >= until:  # at least one, so it always gets on
            return {"done": done, "stop": {"why": "time"}}
        if not isinstance(step, dict):
            raise BadMessage("a step is an object")
        try:
            if isinstance(item := step.get("item"), dict):
                answer, say = _item(item, conn, home, uuid, clock)
                told = {"seq": answer.seq, "status": answer.status, "result": answer.result}
                done.append(told if say is None else {**told, "say": say})
            elif isinstance(lines := step.get("lines"), dict):
                add_lines(conn, home, uuid, text(lines, "session"), decode_lines(lines))
                done.append({})
            else:
                raise BadMessage("unknown step")
        except (OutOfOrder, TranscriptBehind) as exc:
            return {"done": done, "stop": {"why": "behind", "error": type(exc).__name__}}
        except UnknownKind:  # kept by the PC: a newer server will know it
            return {"done": done, "stop": {"why": "refused", "error": "server too old"}}
        except QueueStuck as exc:
            cause = type(exc.__cause__).__name__
            return {"done": done, "stop": {"why": "stuck", "error": cause}}
        except Exception as exc:
            if not is_temporary(exc):
                raise
            return {"done": done, "stop": {"why": "later", "error": type(exc).__name__}}
    return {"done": done}


def _item(
    data: dict[str, Any],
    conn: sqlite3.Connection,
    home: Path,
    uuid: str,
    clock: Clock,
) -> tuple[Answer, str | None]:
    """The answer, and what `remember` and `fix` say in words."""
    config, zone, _ = settings(home)
    seq, prev = number(data, "seq"), number(data, "prev")
    if data.get("kind") == "skip":
        return Devices(conn, clock).skip(uuid, seq, prev), None
    if data.get("kind") == SHOWN:
        shown: ShownItem | Exception
        try:
            shown = decode_shown(data)
        except ValueError as exc:
            shown = exc
        return apply_shown(conn, uuid, seq, prev, shown, received=clock), None
    if data.get("kind") in ASKED:
        asked: AskedItem | Exception
        try:
            asked = decode_asked(data)
        except ValueError as exc:
            asked = exc
        return apply_asked(
            conn,
            home,
            uuid,
            seq,
            prev,
            asked,
            received=clock,
            zone=zone,
            languages=config.languages,
        )
    if data.get("kind") != "hook":
        raise UnknownKind
    try:
        item = decode_item(data)
    except ValueError as exc:
        broken = exc  # used up like any item that can't be applied

        def work(_: Device) -> dict[str, object]:
            raise broken

        return Devices(conn, clock).apply(uuid, seq, prev, work), None
    return apply_hook(conn, home, uuid, seq, prev, item, received=clock, zone=zone), None


def _housekeeping(home: Path, clock: Clock, spawn: Spawn, *, now: bool = False) -> None:
    """Once a day, after a contact: the sweep's job with the database's backup, the clean-up
    and an unfinished `forget`. On one machine a hook starts it; here no hook runs. Without any
    contact nothing changes that would need it. `now`: something forgotten is back."""
    try:
        last = (home / SWEEP_STAMP).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        last = "never"  # due
    if not now and not sweep_due(last, clock.now()):
        return
    try:
        write_sweep_stamp(home, FixedClock(clock.now()))  # here too: another PC may be next
        spawn(["_sweep", "-"])  # no session of its own to spare
    except Exception as exc:
        log_error(home, clock.now(), "serve", "spawn", exc)
