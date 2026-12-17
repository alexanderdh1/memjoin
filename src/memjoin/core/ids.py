"""Record identity: global UUIDv7s and compact display ids such as `f31` (design: Conventions).

`uuid` is the global identity (export, backups, sync). The integer `id` is local to one
database; its display form costs about 2 tokens and lets the user point at a record.
"""

import re
import uuid
from enum import StrEnum


class RecordKind(StrEnum):
    FACT = "fact"
    EPISODE = "episode"
    SESSION = "session"
    TASK = "task"
    CONCEPT = "concept"
    RUN = "run"
    PERSON = "person"
    EVIDENCE = "evidence"  # a piece of concept evidence (owner, 2026-11-04)
    RELATION = "relation"  # a concept relation (owner, 2026-11-04)


_PREFIX: dict[RecordKind, str] = {
    RecordKind.FACT: "f",
    RecordKind.EPISODE: "e",
    RecordKind.SESSION: "s",
    RecordKind.TASK: "t",
    RecordKind.CONCEPT: "c",
    RecordKind.RUN: "r",
    RecordKind.PERSON: "p",
    RecordKind.EVIDENCE: "v",
    RecordKind.RELATION: "l",
}
_KIND = {prefix: kind for kind, prefix in _PREFIX.items()}
# One canonical form per record: known prefix, ASCII digits, no leading zero.
_DISPLAY_ID = re.compile(rf"([{''.join(_KIND)}])([1-9][0-9]*)", re.ASCII)


def new_uuid() -> str:
    """A UUIDv7: time-ordered, and monotonic within one process (CPython's 42-bit counter)."""
    return str(uuid.uuid7())


MAX_ID = 2**63 - 1  # SQLite's largest INTEGER; no row id can be above it


def display_id(kind: RecordKind, record_id: int) -> str:
    if not 0 < record_id <= MAX_ID:
        raise ValueError(f"record ids are positive and at most {MAX_ID}, got {record_id}")
    return f"{_PREFIX[kind]}{record_id}"


def looks_like_display_id(text: str) -> bool:
    """The display-id shape alone, with no upper bound: `recall` answers `not found` for an
    id-shaped token that can't exist instead of searching for it as text."""
    return _DISPLAY_ID.fullmatch(text) is not None


def parse_display_id(text: str) -> tuple[RecordKind, int]:
    match = _DISPLAY_ID.fullmatch(text)
    # The length check comes first, so a huge digit string is never converted (int() refuses
    # over 4,300 digits); no leading zeros, so the length is exact.
    if match is None or len(match[2]) > len(str(MAX_ID)) or int(match[2]) > MAX_ID:
        raise ValueError(f"not a display id: {text!r}")
    return _KIND[match[1]], int(match[2])
