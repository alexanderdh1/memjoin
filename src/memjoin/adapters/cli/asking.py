"""What Claude asks for through the MCP tools, on a PC whose memory is on a server (plan 0015,
question 3).

- **Reading** (`recall`, `get_learner_context`) uses this PC's newest copy, with the settings
  that came with it.
- **Writing** (`remember`, `fix`) is an item in the outbox like a hook's, so it is applied
  once and after everything this session did before it. The caller waits a little for the
  answer, since it holds the new id.
- **Nothing that may not be stored gets into the outbox:** a `remember` is rehearsed first, on a
  duplicate of the copy in memory, and the texts of a `fix` are searched for secrets and ID
  numbers. The rest of a `fix` is the server's to judge, and so is a `remember` that names a
  record the copy lacks: it may be new there.
- **Without contact** a fact waits here like everything else. A `fix` is taken back: the
  record may look different on the server by now.
"""

import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from memjoin.adapters.cli import client
from memjoin.adapters.cli.common import migrations
from memjoin.adapters.cli.jobs import Spawn
from memjoin.core import checks, requests
from memjoin.core.checks import Field, Finding, scan
from memjoin.core.clock import Clock, FixedClock, local_zone
from memjoin.core.copies import About, OtherSchema, read_copy
from memjoin.core.db import connect
from memjoin.core.errors import RecordNotFound, StorageError
from memjoin.core.outbox import SHOWN, Outbox, open_outbox
from memjoin.core.requests import Db
from memjoin.core.sessions import Sessions

WAIT_S = 3.0

NO_COPY = "no copy of the memory on this PC yet; try again when the server has answered"
OTHER_VERSION = "this PC's copy is for another version of memjoin (memjoin doctor)"
DAMAGED = "this PC's copy of the memory is damaged; the next contact brings a new one"
QUEUED = (
    "saved on this PC, no id yet: the server gets it at the next contact, and recall finds it "
    "after that"
)
NOTHING_CHANGED = "no contact with the server, so nothing was changed; try again later"
NOT_KEPT = "the server had this already and no longer keeps its answer; recall shows how it is"
NOT_CONFIRMED = "sent, not confirmed: the server changes it once, now or at the next contact"


class Refused(Exception):
    """The text is for Claude."""


@contextmanager
def reading(home: Path, clock: Clock, ext_id: str | None) -> Iterator[Db]:
    """The newest copy as the tools read it. Raises `StorageError` with a text for Claude."""
    copy, about = open_copy(home)
    with closing(copy):
        zone = local_zone(about.zone) if about.zone else None
        session = Sessions(copy, clock, zone).open_id(ext_id)
        yield Db(copy, clock, zone, home, session, about.languages)


def folder(home: Path, clock: Clock, ext_id: str | None) -> str | None:
    """Where a session is that the copy doesn't have yet."""
    if not ext_id:
        return None
    with closing(open_outbox(home, clock)) as conn:
        return Outbox(conn, clock).folder(ext_id)


def note_shown(
    home: Path,
    clock: Clock,
    ext_id: str,
    tool: str,
    text: str,
    refs: tuple[str, ...],
    *,
    truncated: bool,
) -> None:
    """For the server's log, and so that no prompt repeats it. It goes with the next hook."""
    body = {
        "source": f"tool:{tool}",
        "tokens": requests.count(text),
        "chars": len(text),
        "refs": list(refs),
        "truncated": truncated,
    }
    with closing(open_outbox(home, clock)) as conn:
        Outbox(conn, clock).add(clock.now(), SHOWN, ext_id, body)


def ask(
    tool: str,
    asked: Mapping[str, object],
    home: Path,
    now: datetime,
    ext_id: str | None,
    spawn: Spawn | None,
) -> requests.Answer:
    """`remember` or `fix`, done by the server. Raises `Refused`. `spawn`: starts the sender;
    None: there is no usable server."""
    clock = FixedClock(now)
    _check(tool, asked, home, clock)
    before = client.contacts(home)
    with closing(open_outbox(home, clock)) as conn:
        outbox = Outbox(conn, clock)
        seq = outbox.add(now, tool, ext_id, {"asked": dict(asked), **client.offset(now)})
        if spawn is not None and _started(spawn):
            client.await_contact(home, seq, before, WAIT_S)
        found = outbox.answer(seq)
        if found is None and tool == "fix":
            if outbox.withdraw(seq):
                raise Refused(f"memjoin: {NOTHING_CHANGED}")
            found = outbox.answer(seq)  # it may have come just now
        if found is None:
            return requests.Answer(QUEUED if tool == "remember" else NOT_CONFIRMED, ())
        outbox.heard_words(seq)
    return _told(tool, *found)


def _started(spawn: Spawn) -> bool:
    try:
        spawn(client.SEND_JOB)
    except Exception:
        return False  # as without contact
    return True


def _told(tool: str, status: str, result: Mapping[str, Any]) -> requests.Answer:
    """The server's answer in its words; or in ours, when only the stored part of it came (the
    first answer was lost)."""
    refs = tuple(str(ref) for ref in result.get("refs", ()))
    say = result.get("say")
    if status == "gone":
        return requests.Answer(NOT_KEPT, ())
    if status != "applied":
        raise Refused(f"memjoin: the server failed at this ({result.get('error')})")
    if "refused" in result:
        raise Refused(str(say or f"memjoin: the server refused this ({result['refused']})"))
    if say is None:
        say = ("saved " if tool == "remember" else "done: ") + ", ".join(refs)
    return requests.Answer(str(say), refs)


def _check(tool: str, asked: Mapping[str, object], home: Path, clock: Clock) -> None:
    """Raises `Refused`. A rehearsal's own answer is dropped: its ids are made up."""
    if tool == "remember" and _rehearsed(tool, asked, home, clock):
        return
    findings = [f for name, value in asked.items() for f in _never_stored(name, value)]
    if findings:
        raise Refused(requests.message(checks.Refused(findings)))


def _rehearsed(tool: str, asked: Mapping[str, object], home: Path, clock: Clock) -> bool:
    """Whether it went well on a duplicate of the copy. False: it can't be told here."""
    copy, about = open_copy(home)
    with closing(copy), closing(connect(":memory:")) as conn:
        zone = local_zone(about.zone) if about.zone else None
        db = Db(conn, clock, zone, home, None, about.languages)
        try:
            copy.backup(conn)
            requests.run(tool, db, asked)
        except requests.REFUSALS as exc:
            if isinstance(exc, RecordNotFound) or isinstance(exc.__cause__, RecordNotFound):
                return False  # the server may have it
            raise Refused(requests.message(exc)) from None
        except sqlite3.Error, StorageError:
            return False  # trouble with the copy says nothing about the request
    return True


def _never_stored(name: str, value: object) -> list[Finding]:
    """What would be wrong in a record of any kind."""
    if not isinstance(value, str) or _is_uuid(value):  # a to-do's, for `link`
        return []
    field = Field.TEXT if name == "text" else Field.REASON  # REASON: no rules for instructions
    return scan(field, value)


def _is_uuid(text: str) -> bool:
    """In the usual form, with its hyphens."""
    try:
        return str(UUID(text.strip())) == text.strip().lower()
    except ValueError:
        return False


def open_copy(home: Path) -> tuple[sqlite3.Connection, About]:
    try:
        found = read_copy(home, len(migrations()))
    except OtherSchema:
        raise StorageError(OTHER_VERSION) from None
    except sqlite3.DatabaseError:
        raise StorageError(DAMAGED) from None
    if found is None:
        raise StorageError(NO_COPY)
    return found
