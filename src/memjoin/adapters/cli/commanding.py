"""The user's commands on a PC whose memory is on a server (plan 0015, slice 5b).

`rule` says where each one runs; the PC and the server both ask it, so neither trusts the
other. One for the server goes over as a contact of its own, and the same `main` does it there:

- **First what waits here**, so a command sees this PC's latest work. What still waits after
  that is told; a command that computes with it is refused.
- **Once:** nothing is queued and nothing is asked again. If the answer is lost, the text says
  whether the server may have done it.
- **A new copy** comes back with a command that changes records, unless another sender is
  bringing one anyway.

Stdlib and `memjoin.core` only.
"""

import argparse
import time
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from memjoin.adapters.cli.sending import (
    OUTBOX_LOCK,
    Link,
    LockLost,
    Stopped,
    Unreachable,
    ask,
    fetch_copy,
    say_hello,
    send,
)
from memjoin.adapters.cli.wire import BadMessage, number
from memjoin.core.backups import LOCK_NAME, STALE_AFTER_S, BackupBusyError, backup_lock
from memjoin.core.clock import Clock
from memjoin.core.outbox import Outbox, open_outbox

ON_SERVER = "this PC's memory is on a server"  # the consolidate skill looks for it
NO_CONTACT = "no contact with the server; nothing was done"
NO_ANSWER = "the server didn't answer; try again"
MAYBE_DONE = "the answer didn't come, so the server may have done it: look before you try again"
TOO_OLD = "the server's memjoin doesn't know this command: update it there first"
BUSY = "the server is busy; try again"

WAIT_S = 10.0  # for another sender that is bringing this PC's items
COMMAND_S = 15 * 60.0  # some read every transcript; a dead line is noticed far sooner
LONG_S = 3 * 60 * 60.0  # up to five calls of `claude -p`


class Place(Enum):
    HERE = auto()  # about this PC itself
    COPY = auto()  # from this PC's copy of the memory
    SERVER = auto()
    NOWHERE = auto()  # not from a PC


@dataclass(frozen=True)
class Rule:
    place: Place
    writes: bool = False  # something on the server may change
    complete: bool = False  # it computes with this PC's items, and may store the result
    instead: str = ""  # why not, or what to do


_READS = Rule(Place.SERVER)
_WRITES = Rule(Place.SERVER, writes=True)
_RULES = {
    "doctor": Rule(Place.HERE),  # and then the server's own checks
    "outbox": Rule(Place.HERE),
    "timer": Rule(Place.HERE),
    "profile": Rule(Place.COPY),
    "estimate": Rule(Place.COPY),
    "stats": _READS,
    "todo-time": _READS,
    "review": _READS,
    "markers": _READS,
    "time-check": Rule(Place.SERVER, complete=True),
    "timed": Rule(Place.SERVER, writes=True, complete=True),
    "recompute": Rule(Place.SERVER, writes=True, complete=True),
    "revert": _WRITES,
    "requeue": _WRITES,
    "export": _WRITES,
    "study-import": _WRITES,
    "move-project": _WRITES,
    "add-folder": _WRITES,
    "remove-folder": _WRITES,
    "consolidate": _WRITES,
    "forget": _WRITES,  # asked about on the PC first (`forgetting.forget_there`)
    "bring-home": Rule(Place.HERE),
    "init": Rule(Place.NOWHERE, instead="there is nothing to set up here"),
    "retire": Rule(Place.NOWHERE, instead="only someone logged in there can move it away"),
    "migrate": Rule(Place.NOWHERE, instead="it is upgraded there, at the first contact"),
    "serve": Rule(Place.NOWHERE, instead="it can't be one for others"),
    "import": Rule(
        Place.NOWHERE, instead="older sessions are imported before the memory moves there"
    ),
}


def rule(args: argparse.Namespace) -> Rule:
    if args.command == "consolidate" and not args.auto:
        return Rule(Place.NOWHERE, instead="run `memjoin consolidate --auto`")
    if args.command == "timer" and args.action == "install":
        return Rule(Place.NOWHERE, instead="the daily run belongs there")
    if args.command == "init" and args.server is not None:
        return Rule(Place.HERE)
    if args.command == "device":
        return _READS if args.action == "list" else _WRITES
    if args.command == "study-import" and not args.write:
        return _READS
    return _RULES[args.command]


def for_a_pc(args: argparse.Namespace) -> bool:
    """On the server: whether a PC may ask for this."""
    return args.command == "doctor" or rule(args).place is Place.SERVER


class NotForAPC(Exception):
    """The command doesn't run for a PC."""


class UnknownCommand(Exception):
    """This memjoin can't read the command: the PC's is newer."""


class NoResult(Exception):
    """The command gave no answer; the text is for the user. `reached`: the server spoke."""

    def __init__(self, text: str, *, reached: bool = True) -> None:
        super().__init__(text)
        self.reached = reached


@dataclass(frozen=True)
class Result:
    out: str
    err: str
    code: int
    held: int  # this PC's items that the server lacked


def run_there(
    home: Path,
    clock: Clock,
    argv: list[str],
    how: Rule,
    connect: Callable[[], Link],
    *,
    files: Mapping[str, str] | None = None,
    deliver: bool = True,
    wait_s: float | None = None,
    first: Callable[[Link, Outbox], None] | None = None,
) -> Result:
    """The command, done by the server. `files`: the contents of those it names. `first`: what
    is told before it, in the same contact. Raises `NoResult`."""
    wait = WAIT_S if wait_s is None else wait_s
    held = _deliver(home, clock, connect, wait) if deliver else _held(home, clock)
    if held and how.complete:
        raise NoResult(
            f"{_items(held)} of this PC didn't reach the server yet, and this computes with "
            "them; try again (memjoin outbox)"
        )
    asked = False
    link: Link | None = None
    try:
        link = connect()
        with closing(open_outbox(home, clock)) as conn:
            outbox = Outbox(conn, clock)
            say_hello(link, outbox, clock, [])
            if first is not None:
                first(link, outbox)
        asked = True
        request = {"argv": argv, "files": dict(files or {}), "held": held}
        answer = ask(link, {"run": request})
        if how.writes:
            _refresh(link, home)
    except Unreachable as exc:
        if not asked:
            raise NoResult(NO_CONTACT, reached=False) from exc
        raise NoResult(MAYBE_DONE if how.writes else NO_ANSWER) from exc
    except Stopped as exc:
        raise NoResult(_refusal(exc.why)) from exc
    except BadMessage as exc:
        raise NoResult(MAYBE_DONE if asked and how.writes else NO_ANSWER) from exc
    finally:
        if link is not None:
            link.close()
    if how.writes:  # a hook's sender may have met the lock of `_refresh`, and gone
        send(home, clock, connect, lambda _: None)
    if "failed" in answer:
        raise NoResult(f"the server failed at this ({answer['failed']}); see memjoin doctor")
    try:
        return Result(str(answer["out"]), str(answer["err"]), number(answer, "code"), held)
    except (KeyError, BadMessage) as exc:
        raise NoResult(MAYBE_DONE if how.writes else NO_ANSWER) from exc


def note_held(held: int) -> str:
    return f"note: {_items(held)} of this PC didn't reach the server yet (memjoin outbox)"


def _items(count: int) -> str:
    return "1 item" if count == 1 else f"{count} items"


def _refusal(why: Mapping[str, object]) -> str:
    if why.get("why") == "later":
        return BUSY
    error = why.get("error")
    if error in ("message", "server too old"):  # `message`: it knows no commands at all
        return TOO_OLD
    return f"the server refuses: {error}"


def _held(home: Path, clock: Clock) -> int:
    with closing(open_outbox(home, clock)) as conn:
        return Outbox(conn, clock).held()


def _deliver(home: Path, clock: Clock, connect: Callable[[], Link], wait_s: float) -> int:
    """Send what waits; how much still does. Another sender may be at it: it gets a while."""
    until = time.monotonic() + wait_s
    while held := _held(home, clock):
        if _sender_at_work(home):
            if time.monotonic() >= until:
                return held
            time.sleep(0.05)
            continue
        send(home, clock, connect, lambda _: None)
        with closing(open_outbox(home, clock)) as conn:
            outbox = Outbox(conn, clock)
            stopped = outbox.contact().stopped or {}
            held = outbox.held()
        if held and _sender_at_work(home):
            continue  # one took over just now
        if held and stopped.get("why") == "unreachable":
            raise NoResult(NO_CONTACT, reached=False)
        return held
    return 0


def _sender_at_work(home: Path) -> bool:
    """Only a look: to take the lock could send another sender home. One that a crashed sender
    left is no sender: `send` takes it over."""
    try:
        touched = (home / OUTBOX_LOCK / LOCK_NAME).stat().st_mtime
    except FileNotFoundError:
        return False
    except PermissionError:  # Windows, while it is being deleted
        return True
    return time.time() - touched <= STALE_AFTER_S


def _refresh(link: Link, home: Path) -> None:
    """The copy, with what the command changed. Any trouble: the next contact brings it."""
    try:
        with backup_lock(home / OUTBOX_LOCK) as lock:

            def alive() -> None:
                if not lock.held():
                    raise LockLost
                lock.refresh()

            fetch_copy(link, home, alive)
    except BackupBusyError, LockLost, Stopped, Unreachable, BadMessage, OSError:
        return
