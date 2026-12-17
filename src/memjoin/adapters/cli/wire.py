"""What a PC and the server say to each other (plan 0015): one JSON object per line, by turns.

1. `{"protocol", "outbox", "now", "sessions": [id, …]}`
   → `{"protocol", "now", "last_seq", "sessions": {id: {"lines", "at", "uuid"} or null},
   "forgotten"}`, the last one a fingerprint of what `forget` took away there. When this PC's copy
   has another list, the server may have been restored from an older backup:
   `{"forgotten": {"records": [uuid, …], "entries": [uuid, …]}}` → `{"ok": true}`
2. `{"sessions": [id, …]}`, when there are more → `{"sessions": {…}}`, the same
3. `{"do": [step, …]}`, often
   → `{"done": [answer, …]}`, and `"stop": {"why", …}` at the first step that wasn't done
4. `{"copy": {"schema", "prints"}}`, the version this PC reads and the pages it has
   → `{"copy": {"schema", "size", "pages", "data", "digest", "about"}}`, the pages that differ;
   or only `schema`, when it isn't the same there
5. `{"held": n, "forgot"}`, the items the PC still has, and the fingerprint it has cleaned up to
   → `{"ok": true}`, and the contact ends

An answer is `{"seq", "status", "result"}`, and for `remember` and `fix` also `"say"`, the
answer in words: it can quote the user's records, so the server sends it once and keeps only ids.

A step is `{"lines": {"session", "first", "lines"}}` or `{"item": {…}}` (`encode`). Instead of
any answer: `{"error": code}`, and that is the end.

The server is updated first, so it must take what the version before sends: a field it doesn't
know is ignored, and a missing one has its default. A change that breaks this raises `PROTOCOL`.
"""

import json
from base64 import b64decode, b64encode
from dataclasses import asdict, fields
from datetime import datetime
from typing import IO, Any, TypeGuard, cast

from memjoin.adapters.cli.applying import AskedItem, HookItem, Lines, ShownItem
from memjoin.adapters.cli.recording import Seen
from memjoin.core.clock import format_instant, parse_instant
from memjoin.core.copies import About, decode_about
from memjoin.core.errors import InvalidOperation
from memjoin.core.folders import MAX_CHECKOUTS, Checkout, is_checkout
from memjoin.core.forgotten import MAX_LENGTH, Forgotten
from memjoin.core.outbox import SHOWN, Held
from memjoin.core.pages import Changes
from memjoin.core.sessions import StartSource
from memjoin.core.transcripts import redact

PROTOCOL = 1
_TYPES: dict[str, type] = {
    "event": str,
    "ext_id": str,
    "cwd": str,
    "source": str,
    "hand_back": bool,
    "reason": str,
    "subagent": bool,
}  # the rest: text or null


def encode_seen(seen: Seen) -> dict[str, Any]:
    """What may leave the PC: every text without its `<private>` parts, as the transcript's
    lines are."""
    return {
        name: _text(redact(value)) if isinstance(value, str) else value
        for name, value in asdict(seen).items()
    }


def decode_seen(data: object) -> Seen:
    if not isinstance(data, dict):
        raise InvalidOperation("a hook's fields are an object")
    known = {}
    for field in fields(Seen):
        if field.name not in data:
            continue
        value = data[field.name]
        wanted = _TYPES.get(field.name)
        if not (isinstance(value, wanted) if wanted else value is None or isinstance(value, str)):
            raise InvalidOperation(f"{field.name} has another type")
        known[field.name] = value
    if not known.get("event") or not known.get("ext_id"):
        raise InvalidOperation("a hook has an event and a session")
    try:
        known["source"] = StartSource(known.get("source", StartSource.STARTUP))
    except ValueError:
        known["source"] = StartSource.STARTUP  # as `see` does
    return Seen(**known)


def encode_item(
    seq: int,
    prev: int,
    at: datetime,
    body: dict[str, Any],
    *,
    transcript_to: int | None,
    lines: Lines | None,
    short: str | None,
) -> dict[str, Any]:
    return {
        "seq": seq,
        "prev": prev,
        "kind": "hook",
        "at": format_instant(at),
        "seen": body["seen"],
        "offset_min": body["offset_min"],
        "transcript_to": transcript_to,
        "lines": None if lines is None else encode_lines(lines),
        "short": short,
        "checkouts": body.get("checkouts", []),
    }


def decode_item(data: dict[str, Any]) -> HookItem:
    """Raises ValueError (`InvalidOperation` is one) for what no PC of ours sends."""
    lines, to, short = data.get("lines"), data.get("transcript_to"), data.get("short")
    offset = data.get("offset_min")
    if not _is_int(offset) or not (to is None or (_is_int(to) and to >= 0)):
        raise InvalidOperation("an item has an offset and a number of lines")
    if short not in (None, "missing", "rewritten"):
        raise InvalidOperation("unknown reason for missing lines")
    return HookItem(
        at=parse_instant(str(data.get("at"))),
        seen=decode_seen(data.get("seen")),
        offset_min=offset,
        transcript_to=to,
        lines=None if lines is None else decode_lines(lines),
        short=short,
        checkouts=decode_checkouts(data.get("checkouts", [])),
    )


def decode_checkouts(data: object) -> tuple[Checkout | None, ...]:
    """None for one that can't be used: it costs the hook nothing else."""
    if not isinstance(data, list):
        return (None,)
    found: list[Checkout | None] = []
    for item in data[:MAX_CHECKOUTS]:
        root, remote = (item.get("root"), item.get("remote")) if isinstance(item, dict) else (0, 0)
        if isinstance(root, str) and isinstance(remote, str):
            checkout = Checkout(root, remote)
            found.append(checkout if is_checkout(checkout) else None)
        else:
            found.append(None)
    return tuple(found)


def decode_forgotten(data: object) -> Forgotten:
    lists = [data.get(name) for name in ("records", "entries")] if isinstance(data, dict) else []
    found = [
        tuple(sorted(values))
        for values in lists
        if isinstance(values, list)
        and all(isinstance(value, str) and 1 <= len(value) <= MAX_LENGTH for value in values)
    ]
    if len(found) != 2:
        raise BadMessage("no list of what was forgotten")
    return Forgotten(*found)


def encode_shown(
    seq: int, prev: int, at: datetime, session: str, body: dict[str, Any]
) -> dict[str, Any]:
    """What a hook of this PC showed Claude: sizes and record ids, no text."""
    item = {"seq": seq, "prev": prev, "kind": SHOWN, "at": format_instant(at)}
    return {**item, "session": session, "shown": body}


def decode_shown(data: dict[str, Any]) -> ShownItem:
    """Raises ValueError, as `decode_item`."""
    shown, session = data.get("shown"), data.get("session")
    if not isinstance(shown, dict) or not isinstance(session, str):
        raise InvalidOperation("what was shown has a session")
    source, refs = shown.get("source"), shown.get("refs")
    sizes = [shown.get("tokens"), shown.get("chars")]
    if not isinstance(source, str) or not all(_is_int(size) and size >= 0 for size in sizes):
        raise InvalidOperation("what was shown has a source and sizes")
    if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
        raise InvalidOperation("what was shown has record ids")
    return ShownItem(
        at=parse_instant(str(data.get("at"))),
        session=session,
        source=source,
        tokens=int(shown["tokens"]),
        chars=int(shown["chars"]),
        refs=tuple(refs),
        truncated=shown.get("truncated") is True,
    )


def encode_asked(item: Held) -> dict[str, Any]:
    """What Claude asked for with `remember` or `fix`."""
    return {
        "seq": item.seq,
        "prev": item.prev,
        "kind": item.kind,
        "at": format_instant(item.at),
        "session": item.session,
        "asked": item.body["asked"],
        "offset_min": item.body["offset_min"],
    }


def decode_asked(data: dict[str, Any]) -> AskedItem:
    """Raises ValueError, as `decode_item`."""
    session, asked, offset = data.get("session"), data.get("asked"), data.get("offset_min")
    if not isinstance(asked, dict) or not (session is None or isinstance(session, str)):
        raise InvalidOperation("what is asked for has arguments")
    if not _is_int(offset):
        raise InvalidOperation("an item has an offset")
    at = parse_instant(str(data.get("at")))
    return AskedItem(at, session, str(data["kind"]), asked, offset)


def encode_copy(schema: int, found: Changes, about: About) -> dict[str, Any]:
    return {
        "schema": schema,
        "size": found.size,
        "pages": list(found.pages),
        "data": pack(found.data),
        "digest": found.digest,
        "about": asdict(about),
    }


_NO_SETTINGS = "memjoin: this PC can't use the server's settings (an unknown time zone?)"


def decode_copy(data: dict[str, Any]) -> tuple[Changes, About]:
    pages = data.get("pages")
    if not isinstance(pages, list) or not all(_is_int(page) for page in pages):
        raise BadMessage("no pages")
    try:
        about = decode_about(data.get("about"))
    except ValueError:
        about = About(notes=(_NO_SETTINGS,))  # never a reason to go without the copy
    packed = unpack(data, "data")
    return Changes(number(data, "size"), tuple(pages), packed, text(data, "digest")), about


def pack(data: bytes) -> str:
    return b64encode(data).decode("ascii")


def unpack(data: dict[str, Any], name: str) -> bytes:
    value = data.get(name)
    try:
        return b64decode(value if isinstance(value, str) else "?", validate=True)
    except ValueError as exc:
        raise BadMessage(f"{name} is no data") from exc


def encode_lines(lines: Lines) -> dict[str, Any]:
    return {"first": lines.first, "lines": list(lines.lines)}


def decode_lines(data: object) -> Lines:
    if isinstance(data, dict):
        first, lines = data.get("first"), data.get("lines")
        if (
            _is_int(first)
            and isinstance(lines, list)
            and all(isinstance(line, str) for line in lines)
        ):
            return Lines(first, tuple(lines))
    raise InvalidOperation("lines have a first number and text")


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def number(data: dict[str, Any], name: str) -> int:
    value = data.get(name)
    if not _is_int(value):
        raise BadMessage(f"{name} is no number")
    return value


def text(data: dict[str, Any], name: str) -> str:
    value = data.get(name)
    if not isinstance(value, str) or not value:
        raise BadMessage(f"{name} is no text")
    return value


class BadMessage(Exception):
    """The other side said something this version doesn't understand."""


def to_line(message: dict[str, Any]) -> str:
    return json.dumps(message) + "\n"  # ASCII: no terminal's encoding can change it


def read_message(stream: IO[bytes]) -> dict[str, Any] | None:
    """The next message; None: the other side is gone. Of any length: one line of a transcript
    can hold a picture, and a limit would hold its item back for ever."""
    line = stream.readline()
    if not line.endswith(b"\n"):
        return None
    try:
        message = json.loads(line)
    except ValueError as exc:
        raise BadMessage("not JSON") from exc
    if not isinstance(message, dict):
        raise BadMessage("not an object")
    return cast(dict[str, Any], message)


def _text(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8")  # no lone surrogates
