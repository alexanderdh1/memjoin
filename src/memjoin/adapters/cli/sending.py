"""The PC's end: deliver what `outbox.db` holds to the server (plan 0015, questions 1 and 5).

Runs in the background; no hook waits for it. One sender at a time (`locks/outbox`): items go
in order, and one that finds the lock busy leaves, since the other looks again before it ends.

A contact ends well when the server took everything. Else the outbox notes why (`stopped`),
the items stay, and the next hook tries again:
- `unreachable`: no server, no network, or an answer that didn't come.
- `later`: a temporary error there (a full disk, a lock), tried again after `PAUSES_S`.
- `behind`: it lacks lines or items this side thought it had; asked once more at once.
- `stuck`: this item and those before it failed, so the server is broken, not the item.
- `refused`: it doesn't take this PC, or one side is older and doesn't know an item's kind.
An answer that came back only to keep to the time (`time`) goes on at once.
"""

import contextlib
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from memjoin.adapters.cli.applying import Lines
from memjoin.adapters.cli.common import log_error
from memjoin.adapters.cli.jobs import CREATE_NO_WINDOW
from memjoin.adapters.cli.wire import (
    PROTOCOL,
    BadMessage,
    decode_copy,
    encode_asked,
    encode_item,
    encode_lines,
    encode_shown,
    number,
    pack,
    read_message,
    to_line,
)
from memjoin.core import delivery
from memjoin.core.backups import BackupBusyError, backup_lock
from memjoin.core.clock import Clock, format_instant, parse_instant
from memjoin.core.copies import clean, install, newest
from memjoin.core.errors import StorageError
from memjoin.core.folders import Checkout
from memjoin.core.forget_here import forget_here, in_copy
from memjoin.core.migrate import packaged_migrations
from memjoin.core.outbox import ASKED, SHOWN, Held, Outbox, open_outbox
from memjoin.core.pages import DamagedPages, prints, rebuild
from memjoin.core.transcript_lines import Known, Source

OUTBOX_LOCK = Path("locks") / "outbox"
_REPOS_LOCK = Path("locks") / "repos"
PAUSES_S = (2.0, 15.0)
ANSWER_S = 120.0  # a message's work, with the server's own waits for its locks
STEPS = 50  # in one message
CHUNK = 1_000_000  # characters of transcript lines in one message, about


class Unreachable(Exception):
    """No answer."""


class Stopped(Exception):
    """The server left items behind; `why` is stored."""

    def __init__(self, why: dict[str, Any]) -> None:
        super().__init__(str(why.get("why")))
        self.why = why


class TimeUp(Exception):
    """The server did a part and wants the rest in a new contact."""


class LockLost(Exception):
    """Another sender took over while this one stood still (a PC that slept)."""


class Link(Protocol):
    def ask(self, message: dict[str, Any]) -> dict[str, Any]:
        """Say something and wait for the answer. Raises `Unreachable`."""

    def close(self) -> None: ...


class ProcessLink:
    """A program that answers on its output: `ssh`, or `memjoin serve` itself in a test."""

    def __init__(self, command: Sequence[str], answer_s: float = ANSWER_S, **options: Any) -> None:
        if sys.platform == "win32":
            options.setdefault("creationflags", CREATE_NO_WINDOW)
        self._answer_s = answer_s
        try:
            self._process = subprocess.Popen(
                list(command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                **options,
            )
        except OSError as exc:
            raise Unreachable(type(exc).__name__) from exc

    def ask(self, message: dict[str, Any]) -> dict[str, Any]:
        process = self._process
        assert process.stdin is not None
        assert process.stdout is not None
        timer = threading.Timer(self._answer_s, process.kill)  # then the read below ends
        timer.start()
        try:
            process.stdin.write(to_line(message).encode())
            process.stdin.flush()
            answer = read_message(process.stdout)
        except OSError as exc:
            raise Unreachable(type(exc).__name__) from exc
        finally:
            timer.cancel()
        if answer is None:
            raise Unreachable("no answer")
        return answer

    def close(self) -> None:
        for stream in (self._process.stdin, self._process.stdout):
            with contextlib.suppress(OSError):
                if stream is not None:
                    stream.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


def ssh_command(ssh: str, host: str) -> list[str]:
    """No terminal, no question, and an end to a dead connection. The server's key entry
    decides what runs there; the last word is only for a server without one."""
    options = ["BatchMode=yes", "ConnectTimeout=5", "ServerAliveInterval=10"]
    flags = [part for option in options for part in ("-o", option)]
    return [ssh, "-T", *flags, "--", host, "memjoin serve"]


def send(
    home: Path,
    clock: Clock,
    connect: Callable[[], Link],
    pause: Callable[[float], None] = time.sleep,
    repos: Callable[[], list[Checkout]] = list,
) -> None:
    """Deliver everything that waits, unless another sender is at it. `repos`: this PC's git
    repos that the server doesn't know; looked for when a session has started, after all else:
    it can take a while, and the session's card waits for the rest."""
    starts = False
    while _held(home, clock):  # again after each: one may have come at the last moment
        try:
            with (
                backup_lock(home / OUTBOX_LOCK) as lock,
                closing(open_outbox(home, clock)) as conn,
            ):
                outbox = Outbox(conn, clock)
                starts = starts or any(map(_is_start, outbox.waiting()))

                def alive() -> None:
                    if not lock.held():
                        raise LockLost
                    lock.refresh()

                if not _deliver(conn, outbox, home, clock, connect, alive, pause):
                    return
        except BackupBusyError, LockLost:
            return
    if starts:
        _tell(repos, home, clock, connect)


def renew(home: Path, clock: Clock, connect: Callable[[], Link]) -> None:
    """A whole contact, also when nothing waits. Another sender at work does the same."""
    with (
        contextlib.suppress(BackupBusyError, LockLost),
        backup_lock(home / OUTBOX_LOCK) as lock,
        closing(open_outbox(home, clock)) as conn,
    ):

        def alive() -> None:
            if not lock.held():
                raise LockLost
            lock.refresh()

        _deliver(conn, Outbox(conn, clock), home, clock, connect, alive, lambda _: None)


def _held(home: Path, clock: Clock) -> int:
    with closing(open_outbox(home, clock)) as conn:
        return Outbox(conn, clock).held()


def _deliver(
    conn: sqlite3.Connection,
    outbox: Outbox,
    home: Path,
    clock: Clock,
    connect: Callable[[], Link],
    alive: Callable[[], None],
    pause: Callable[[float], None],
) -> bool:
    again = {"behind": iter((0.0,)), "later": iter(PAUSES_S)}  # what it has is asked again
    while True:
        alive()
        try:
            contact(conn, outbox, home, clock, connect, alive)
            return True
        except TimeUp:
            continue
        except Stopped as exc:
            wait = next(again.get(str(exc.why.get("why")), iter(())), None)
            if wait is None:
                outbox.stopped(exc.why)
                return False
            pause(wait)
        except Unreachable:
            outbox.stopped({"why": "unreachable"})
            return False
        except BadMessage:
            outbox.stopped({"why": "refused", "error": "message"})
            return False


def contact(
    conn: sqlite3.Connection,
    outbox: Outbox,
    home: Path,
    clock: Clock,
    connect: Callable[[], Link],
    alive: Callable[[], None],
) -> None:
    """Everything there is, then a fresh copy, which holds what was just sent. `conn`: the
    outbox's own."""
    link = connect()
    try:
        sessions = {item.session for item in outbox.waiting() if item.session}
        answer = say_hello(link, outbox, clock, sessions)
        last_seq = number(answer, "last_seq")
        try:
            off = int((parse_instant(str(answer.get("now"))) - clock.now()).total_seconds())
        except ValueError as exc:
            raise BadMessage("no time") from exc
        mine, _ = in_copy(home)
        if mine.records and answer.get("forgotten") not in (None, mine.digest()):
            # it knows more, or it was restored from an older backup: then it lacks some
            told = {"records": list(mine.records), "entries": list(mine.entries)}
            ask(link, {"forgotten": told})
        files = _Files()
        files.add(answer.get("sessions"), sessions)
        while items := outbox.take(last_seq):
            new = {item.session for item in items if item.session} - files.known.keys()
            if new:  # begun meanwhile, or of items a restored server asks for again
                files.add(ask(link, {"sessions": sorted(new)}).get("sessions"), new)
            for message in _messages(items, files):
                alive()
                answer = ask(link, {"do": message})
                last_seq = max(last_seq, _store(outbox, message, answer, home))
        alive()
        older = fetch_copy(link, home, alive)
        try:
            forget_here(conn, outbox, home)
        except (sqlite3.Error, StorageError, OSError) as exc:  # the server goes on naming this PC
            log_error(home, clock.now(), "send", "forget", exc)
        ask(link, {"held": outbox.held(), "forgot": outbox.forgot()})
        outbox.prune()
        outbox.heard(off, older)
    finally:
        link.close()


def bring_lines(link: Link, outbox: Outbox) -> None:
    """The transcripts of this PC's sessions as they are now, not only up to the last hook:
    `forget` can blank only what the server has."""
    paths = outbox.transcripts()
    if not paths:
        return
    files = _Files()
    files.add(ask(link, {"sessions": sorted(paths)}).get("sessions"), paths)
    for session, path in paths.items():
        try:
            _, lines, _ = files.upto(session, path, path.stat().st_size)
        except OSError, ValueError:  # gone: nothing of it can come any more
            continue
        for piece in [] if lines is None else _pieces(lines):
            assert piece is not None
            step = {"lines": {"session": session, **encode_lines(piece)}}
            if (stop := ask(link, {"do": [step]}).get("stop")) is not None:
                raise Stopped(stop if isinstance(stop, dict) else {"why": "later"})


def _tell(
    repos: Callable[[], list[Checkout]], home: Path, clock: Clock, connect: Callable[[], Link]
) -> None:
    """A contact of its own, when there are any. If it fails, the next session brings them.
    One search at a time: a drive that doesn't answer would hold up each of them."""
    link: Link | None = None
    try:
        with backup_lock(home / _REPOS_LOCK):
            found = [asdict(repo) for repo in repos()]
            if not found:
                return
            link = connect()
            with closing(open_outbox(home, clock)) as conn:
                say_hello(link, Outbox(conn, clock), clock, [])
            ask(link, {"repos": found})
    except BackupBusyError, Stopped, Unreachable, BadMessage:
        return
    finally:
        if link is not None:
            link.close()


def _is_start(item: Held) -> bool:
    seen = item.body.get("seen")
    return isinstance(seen, dict) and seen.get("event") == "SessionStart"


def say_hello(
    link: Link, outbox: Outbox, clock: Clock, sessions: Collection[str]
) -> dict[str, Any]:
    """Every contact starts with it: the server checks who this is."""
    hello = {
        "protocol": PROTOCOL,
        "outbox": outbox.uuid,
        "now": format_instant(clock.now()),
        "sessions": sorted(sessions),
    }
    return ask(link, hello)


def fetch_copy(link: Link, home: Path, alive: Callable[[], None]) -> str | None:
    """Make this PC's copy equal to the server's database. Which side is too old for that
    (`pc`, `server`), if one is: then the copy that is here stays. Raises `Stopped` (`copy`)
    when none could be made; what was sent is stored there all the same."""
    schema = len(packaged_migrations())
    old = _newest_bytes(home)
    for base in (old, b""):  # the whole, should the pages not fit together
        wanted = {"schema": schema, "prints": pack(prints(base))}
        answer = ask(link, {"copy": wanted}).get("copy")
        if not isinstance(answer, dict):
            raise BadMessage("no copy")
        if (theirs := number(answer, "schema")) != schema:
            return "pc" if theirs > schema else "server"
        found, about = decode_copy(answer)
        try:
            new = rebuild(base, found)
        except DamagedPages:
            continue
        alive()  # two senders would make the same number
        try:
            install(home, new, about)
        except OSError as exc:  # no room here
            raise Stopped({"why": "copy", "error": type(exc).__name__}) from exc
        clean(home)
        return None
    raise Stopped({"why": "copy", "error": DamagedPages.__name__})


def _newest_bytes(home: Path) -> bytes:
    copy = newest(home)
    try:
        return b"" if copy is None else copy.path.read_bytes()
    except OSError:
        return b""


def _store(
    outbox: Outbox,
    message: list[dict[str, Any]],
    answer: dict[str, Any],
    home: Path,
) -> int:
    """The newest item answered (0: none). Raises `Stopped` after storing what was done."""
    done = answer.get("done")
    if not isinstance(done, list) or len(done) > len(message):
        raise BadMessage("no answers")
    newest = 0
    for step, result in zip(message, done, strict=False):
        if "item" not in step:
            continue
        if not isinstance(result, dict) or result.get("seq") != step["item"]["seq"]:
            raise BadMessage("the answer to another item")
        status, found, say = result.get("status"), result.get("result"), result.get("say")
        if status not in ("applied", "failed", "gone") or not isinstance(found, dict):
            raise BadMessage("no answer to an item")
        newest = step["item"]["seq"]
        if isinstance(say, str):  # in words, once: the server doesn't keep them
            found = {**found, "say": say}
        outbox.answered(newest, status, found)
        swept = found.get("swept")
        for session in swept if isinstance(swept, list) else []:
            outbox.drop_notices(str(session), newest)
            delivery.forget(home, str(session))  # nor its way of getting records
    stop = answer.get("stop")
    if stop is None:
        if len(done) < len(message):
            raise BadMessage("an answer is missing")
        return newest
    if isinstance(stop, dict) and stop.get("why") == "time" and done:
        raise TimeUp
    why = {k: v for k, v in stop.items() if k in ("why", "error") and isinstance(v, str)}
    item = next((s["item"]["seq"] for s in message[len(done) :] if "item" in s), None)
    raise Stopped({**why, "seq": item})


class _Files:
    """Claude Code's files of this contact's sessions, and what the server has of each."""

    def __init__(self) -> None:
        self.known: dict[str, Known | None] = {}  # None: the server wants no lines of it
        self._sources: dict[str, Source | None] = {}

    def add(self, answer: object, asked: Collection[str]) -> None:
        if not isinstance(answer, dict) or answer.keys() != set(asked):
            raise BadMessage("not the sessions asked for")
        for ext_id, known in answer.items():
            if known is None:
                self.known[ext_id] = None
            elif isinstance(known, dict):
                at = None if known.get("at") is None else number(known, "at")
                self.known[ext_id] = Known(number(known, "lines"), at, known.get("uuid"))
            else:
                raise BadMessage("no lines")

    def lines(self, item: Held) -> tuple[int | None, Lines | None, str | None]:
        """What the item says of its transcript: how many lines there were, those the server
        lacks, and why they can't be had."""
        path, size = item.body.get("transcript"), item.body.get("size")
        if item.session is None or not path or size is None:
            return None, None, None
        return self.upto(item.session, Path(path), size)

    def upto(
        self, session: str, path: Path, size: int
    ) -> tuple[int | None, Lines | None, str | None]:
        """The same for the session's file when it had `size` bytes."""
        known = self.known.get(session)
        if known is None:
            return None, None, None
        source = self._source(session, path, size)
        if source is None:
            return None, None, "missing"
        if size > source.size or not source.matches(known):
            return None, None, "rewritten"
        to = source.count(size)
        if to <= known.lines:
            return to, None, None
        self.known[session] = Known(to)
        return to, Lines(known.lines, tuple(source.cleaned(known.lines, to))), None

    def _source(self, ext_id: str, path: Path, size: int) -> Source | None:
        """Read once, and again when the file has grown since."""
        kept = self._sources.get(ext_id)
        if kept is None or kept.size < size:
            try:
                kept = Source(path)
            except FileNotFoundError:
                kept = None
            self._sources[ext_id] = kept
        return kept


def _messages(items: list[Held], files: _Files) -> Iterator[list[dict[str, Any]]]:
    """The items as steps, in messages of a bounded size. Lines too many for one message go
    ahead of their item."""
    message: list[dict[str, Any]] = []
    size = 0
    for item in items:
        if item.skip:
            message.append({"item": {"seq": item.seq, "prev": item.prev, "kind": "skip"}})
        elif item.kind == SHOWN:
            shown = encode_shown(item.seq, item.prev, item.at, item.session or "", item.body)
            message.append({"item": shown})
        elif item.kind in ASKED:
            message.append({"item": encode_asked(item)})
        elif item.kind != "hook":  # from a newer memjoin on this PC: kept for it
            if message:
                yield message
            raise Stopped({"why": "refused", "error": "this PC's memjoin too old", "seq": item.seq})
        else:
            try:
                to, lines, short = files.lines(item)
            except OSError as exc:  # it is there and can't be read now
                if message:
                    yield message
                why = {"why": "later", "error": type(exc).__name__, "here": True}
                raise Stopped({**why, "seq": item.seq}) from exc
            *ahead, last = [None] if lines is None else _pieces(lines)
            for piece in ahead:
                assert piece is not None
                message.append({"lines": {"session": item.session, **encode_lines(piece)}})
                yield message
                message, size = [], 0
            step = encode_item(
                item.seq,
                item.prev,
                item.at,
                item.body,
                transcript_to=to,
                lines=last,
                short=short,
            )
            message.append({"item": step})
            size += 0 if last is None else sum(map(len, last.lines))
        if len(message) >= STEPS or size >= CHUNK:
            yield message
            message, size = [], 0
    if message:
        yield message


def _pieces(lines: Lines) -> list[Lines | None]:
    """Each about `CHUNK` long; a longer line goes alone."""
    pieces: list[Lines | None] = []
    first, piece, size = lines.first, list[str](), 0
    for line in lines.lines:
        if piece and size + len(line) > CHUNK:
            pieces.append(Lines(first, tuple(piece)))
            first, piece, size = first + len(piece), [], 0
        piece.append(line)
        size += len(line)
    return [*pieces, Lines(first, tuple(piece))]


def ask(link: Link, message: dict[str, Any]) -> dict[str, Any]:
    """Raises `Stopped` when the server says no."""
    answer = link.ask(message)
    if answer.get("error") == "later":
        raise Stopped({"why": "later"})
    if "error" in answer:
        raise Stopped({"why": "refused", "error": str(answer["error"])[:80]})
    return answer
