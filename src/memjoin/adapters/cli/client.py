"""A PC whose memory is on a server (`[server]` in `config.toml`; plan 0015, slice 3).

Its hooks store what they saw in the outbox and start the sender; what they show comes from the
newest copy of the server's database (`core/copies.py`). They never open `memory.db`: after the
move an old one still lies there as a way back.

What was put into a session's context is known here at once, long before the server hears of
it: each time is an item of its own in the outbox. Stdlib and `memjoin.core` only.
"""

import os
import shutil
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, tzinfo
from pathlib import Path

from memjoin.adapters.cli.common import Outside, log_error, migrations
from memjoin.adapters.cli.recording import Seen
from memjoin.adapters.cli.sending import (
    ANSWER_S,
    Link,
    ProcessLink,
    Unreachable,
    send,
    ssh_command,
)
from memjoin.adapters.cli.showing import Shown, show_card, show_push_there
from memjoin.adapters.cli.wire import encode_seen
from memjoin.core.clock import FixedClock, SystemClock, local_zone
from memjoin.core.config import Config
from memjoin.core.copies import OtherSchema, read_copy
from memjoin.core.errors import RecordNotFound
from memjoin.core.folders import Checkout, unknown_checkouts
from memjoin.core.injections import seen_refs
from memjoin.core.outbox import SHOWN, Contact, Outbox, open_outbox
from memjoin.core.paths import OUTBOX_NAME
from memjoin.core.sessions import Sessions
from memjoin.core.sync_checks import card_notes
from memjoin.core.tokens import HeuristicTokenCounter

SEND_JOB = ["_send", "-"]  # no session: it takes whatever waits
WAIT_S = 1.5  # at a session's start, for a fresh copy
_POLL_S = 0.05


def store(
    seen: Seen,
    home: Path,
    now: datetime,
    zone: tzinfo | None = None,
    repo: Checkout | None = None,
) -> int:
    """One row for the sender. The transcript's size says how much of it this hook saw: the
    file grows on, and counting its lines here would cost every prompt. `zone`: this PC's.
    `repo`: the git repo the session is in, when it starts."""
    size = None
    if seen.transcript_src is not None:
        try:
            size = Path(seen.transcript_src).stat().st_size
        except OSError, ValueError:  # not there yet
            size = None
    body: dict[str, object] = {
        "seen": encode_seen(seen),
        **offset(now, zone),
        "transcript": seen.transcript_src,
        "size": size,
    }
    if repo is not None:
        body["checkouts"] = [asdict(repo)]
    conn = open_outbox(home, FixedClock(now))
    try:
        return Outbox(conn, FixedClock(now)).add(now, "hook", seen.ext_id, body)
    finally:
        conn.close()


def offset(now: datetime, zone: tzinfo | None = None) -> dict[str, int]:
    """This PC's UTC offset then, for a server without a time zone in its settings."""
    found = now.astimezone(zone).utcoffset()
    return {"offset_min": int(found.total_seconds() // 60) if found is not None else 0}


def contacts(home: Path) -> int:
    """How many contacts have ended; 0 without an outbox."""
    if not (home / OUTBOX_NAME).is_file():
        return 0
    with closing(open_outbox(home, SystemClock())) as conn:
        return Outbox(conn, SystemClock()).contact().contacts


def await_contact(
    home: Path,
    seq: int,
    before: int,
    wait_s: float | None = None,
    ticks: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Until a contact has ended that took item `seq` or failed, so its copy is as new as it
    gets; or for `wait_s`, with the copy there is. Not the end of one that began too early."""
    until = ticks() + (WAIT_S if wait_s is None else wait_s)
    with closing(open_outbox(home, SystemClock())) as conn:
        outbox = Outbox(conn, SystemClock())
        while ticks() < until:
            contact = outbox.contact()
            if contact.taken >= seq or (contact.contacts > before and contact.stopped):
                return
            sleep(_POLL_S)


def show_start(
    seen: Seen, home: Path, clock: FixedClock, outside: Outside, command: str | None
) -> str:
    """The card; without a readable copy only why there is none."""
    with closing(open_outbox(home, clock)) as conn:
        outbox = Outbox(conn, clock)
        shown = _any_card(outbox.contact(), seen.cwd or None, home, clock, outside, command)
        _store_shown(shown, seen.ext_id, outbox, clock)
        return shown.text


def profile(home: Path, clock: FixedClock, outside: Outside, cwd: str) -> str:
    """The card a session in `cwd` would get now."""
    with closing(open_outbox(home, clock)) as conn:
        contact = Outbox(conn, clock).contact()
    return _any_card(contact, cwd, home, clock, outside, None).text


def _any_card(
    contact: Contact,
    cwd: str | None,
    home: Path,
    clock: FixedClock,
    outside: Outside,
    command: str | None,
) -> Shown:
    try:
        return _card(contact, cwd, home, clock, outside, command)
    except OtherSchema:
        return _no_card(contact, clock, "unreadable")
    except sqlite3.DatabaseError as exc:  # of the copy: the outbox is read already
        log_error(home, clock.now(), "SessionStart", "show", exc)
        return _no_card(contact, clock, "damaged")


def _card(
    contact: Contact,
    cwd: str | None,
    home: Path,
    clock: FixedClock,
    outside: Outside,
    command: str | None,
) -> Shown:
    found = read_copy(home, len(migrations()))
    if found is None:
        return _no_card(contact, clock, "none")
    copy, about = found
    with closing(copy):
        zone = local_zone(about.zone) if about.zone else None
        return show_card(
            copy,
            clock,
            zone,
            about.config(),
            cwd=cwd,
            hook_errors=outside.errors,
            consolidate_command=command,
            backup_notice=outside.backup,
            missing_commands=outside.missing,
            notes=[*card_notes(contact, clock, zone, copy="good"), *about.notes],
        )


def _no_card(contact: Contact, clock: FixedClock, state: str) -> Shown:
    text = "\n".join(card_notes(contact, clock, None, copy=state))
    return Shown("card", text, HeuristicTokenCounter().count(text), (), False)


def show_prompt(
    prompt: object, seen: Seen, home: Path, clock: FixedClock, *, records: bool = True
) -> str | None:
    """The push for this prompt, from the copy there is: it waits for nothing. None: nothing
    to show, or no copy this code can read, which the card has said. `records` False: the
    session looks its records up, only notices show."""
    try:
        found = read_copy(home, len(migrations()))
    except OtherSchema:
        return None
    if found is None:
        return None
    with closing(found[0]) as copy, closing(open_outbox(home, clock)) as conn:
        outbox = Outbox(conn, clock)
        zone = local_zone(found[1].zone) if found[1].zone else None
        try:
            session = Sessions(copy, clock, zone).get(seen.ext_id)
        except RecordNotFound:  # its first contact isn't over
            session = None
        refs, since_card = outbox.shown(seen.ext_id)
        if session is not None and not since_card:
            refs |= seen_refs(copy, session.id)
        # in the copy before they are told, since they speak of its tasks
        notices = outbox.notices(seen.ext_id) if session is not None else {}
        shown = show_push_there(
            prompt,
            session,
            copy,
            clock,
            zone,
            found[1].config(),
            cwd=outbox.folder(seen.ext_id),
            seen=refs,
            notices={name for names in notices.values() for name in names},
            records=records,
        )
        if shown is None:
            return None
        _store_shown(shown, seen.ext_id, outbox, clock)
        outbox.told(notices)
        return shown.text


def _store_shown(shown: Shown, ext_id: str, outbox: Outbox, clock: FixedClock) -> None:
    """For the server's log, and for the next prompt here. Sizes and record ids, no text."""
    body = {
        "source": shown.source,
        "tokens": shown.tokens,
        "chars": len(shown.text),
        "refs": list(shown.refs),
        "truncated": shown.truncated,
    }
    outbox.add(clock.now(), SHOWN, ext_id, body)


def connector(home: Path, config: Config, answer_s: float = ANSWER_S) -> Callable[[], Link]:
    """How to reach the server."""

    def connect() -> Link:
        ssh = shutil.which("ssh")
        if ssh is None or config.server is None:
            raise Unreachable("no ssh, or no usable server name")
        # in the data folder, not the session's: ssh itself reads nothing there
        command = ssh_command(ssh, config.server)
        return ProcessLink(command, answer_s=answer_s, cwd=os.fspath(home))

    return connect


def repos(home: Path, user_home: str | None) -> list[Checkout]:
    """Those of this PC that the server doesn't know, by its newest copy. Never an error: it
    would end the contact."""
    try:
        found = read_copy(home, len(migrations()))
        if found is None:
            return []
        with closing(found[0]) as copy:
            return unknown_checkouts(copy, user_home)
    except OtherSchema:  # the card says so
        return []
    except Exception as exc:
        log_error(home, SystemClock().now(), SEND_JOB[0], "repos", exc)
        return []


def deliver(home: Path, config: Config, user_home: str | None) -> None:
    """The `_send` job."""
    send(home, SystemClock(), connector(home, config), repos=lambda: repos(home, user_home))
