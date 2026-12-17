"""What Claude asks for through `remember` and `fix`: the checks on the arguments, the write,
and the answer's text (design chunk 8, "MCP tools").

Run by the MCP server, and by `memjoin serve` for a PC whose memory is there (plan 0015), so
both answer alike. A refusal is an `InvalidOperation`, `RecordNotFound`, `StorageError` or
`ValueError`, which `message` puts into words for Claude.
"""

import inspect
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Literal

from memjoin.core.clock import Clock, parse_calendar, parse_end
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.ids import RecordKind, display_id, parse_display_id
from memjoin.core.knowledge_fix import (
    correct_evidence,
    merge_concepts,
    retract_evidence,
    retract_relation,
    state_level,
)
from memjoin.core.memory import Category, Memory, Provenance, Source, remembered_as
from memjoin.core.render import clean
from memjoin.core.revert import Reverter, origin
from memjoin.core.tasks import Tasks
from memjoin.core.tokens import HeuristicTokenCounter, truncate

OUTPUT_CAP = 100  # tokens, for write answers and all errors (design chunk 8)
# The MCP SDK puts "Error executing tool <name>: " (~10 tokens) in front of every error.
ERROR_CAP = OUTPUT_CAP - 12
REFUSALS = (InvalidOperation, RecordNotFound, ValueError)  # the request is wrong
_COUNTER = HeuristicTokenCounter()

ActionName = Literal["confirm", "end", "correct", "retract", "revert", "link", "merge"]
# action -> (arguments it accepts, arguments it needs)
ARGUMENTS: dict[str, tuple[set[str], set[str]]] = {
    "confirm": ({"at"}, set()),
    "end": ({"at", "reason"}, set()),
    "correct": ({"text", "reason"}, {"text", "reason"}),
    "retract": ({"reason"}, {"reason"}),
    "revert": (set(), set()),
    "link": ({"text"}, {"text"}),  # tasks only: the to-do's uuid
    "merge": ({"text"}, {"text"}),  # concepts only: the concept it duplicates
}


@dataclass(frozen=True)
class Db:
    conn: sqlite3.Connection
    clock: Clock
    zone: tzinfo | None
    home: Path
    session_id: int | None = None  # the open Claude Code session, if any
    languages: tuple[str, ...] = ("en",)  # search.languages
    said_at: datetime | None = None  # on another PC, which may have been offline since

    @property
    def memory(self) -> Memory:
        return Memory(self.conn, self.clock, self.zone)


@dataclass(frozen=True)
class Answer:
    text: str  # not capped yet
    refs: tuple[str, ...]  # the records the answer is about; hint ids are left out


def message(exc: Exception) -> str:
    """Core errors in short; anything else shows only its type."""
    if isinstance(exc, (*REFUSALS, StorageError)):
        return cap(f"memjoin: {exc}", ERROR_CAP)
    if isinstance(exc, sqlite3.Error):
        return f"memjoin: database error ({type(exc).__name__})"
    return f"memjoin: internal error ({type(exc).__name__})"


def count(text: str) -> int:
    return _COUNTER.count(text)


def cap(text: str, limit: int = OUTPUT_CAP) -> str:
    return truncate(text, limit, _COUNTER)[0]


def remember(
    db: Db,
    *,
    text: str,
    category: str,
    key: str | None = None,
    episode: str | None = None,
    valid_from: str | None = None,
    expected_end: str | None = None,
    keywords: str | None = None,
    sensitive: bool = False,
    caller: str | None = None,
) -> Answer:
    if not text.strip():
        raise InvalidOperation("the fact text is empty")
    provenance, confidence = remembered_as(_named(caller), db.session_id)
    added = db.memory.add_fact(
        text,
        Category(category),
        provenance=provenance,
        confidence=confidence,
        key=key or None,
        episode_id=_episode_id(episode),
        keywords=keywords or None,
        sensitive=sensitive,
        valid_from=parse_calendar(valid_from) if valid_from else None,
        expected_end=parse_calendar(expected_end, end=True) if expected_end else None,
        said_at=db.said_at,
    )
    answer = f"saved f{added.fact.id}"
    if provenance.outside:
        answer += "; unconfirmed, hidden until the user confirms"
    refs: tuple[str, ...] = (f"f{added.fact.id}",)
    if added.ended is not None:  # one line: stored text can hold a newline (A5.12)
        ended = added.ended  # a sensitive value is never echoed (wave 2, A5.R6)
        shown = "sensitive" if db.memory.is_sensitive(ended) else clean(ended.text)
        answer += f"; ended f{ended.id} ({shown})"
        refs += (f"f{added.ended.id}",)
    if added.corrected is not None:  # the same day's value (wave 2, A5.1/A4.3)
        answer += f"; replaces f{added.corrected.id}, set the same day"
        refs += (f"f{added.corrected.id}",)
    return Answer(answer, refs)


def fix(
    db: Db,
    *,
    id: str,
    action: str,
    text: str | None = None,
    at: str | None = None,
    reason: str | None = None,
    caller: str | None = None,
) -> Answer:
    who = _named(caller)
    kind, record_id = _target(id, action)
    given = {
        name: value.strip()
        for name, value in (("text", text), ("at", at), ("reason", reason))
        if value is not None and value.strip()
    }
    if action not in ARGUMENTS:
        raise InvalidOperation(f"unknown action {action}")
    allowed, required = ARGUMENTS[action]
    extra, missing = given.keys() - allowed, required - given.keys()
    if extra or missing:
        problems = [f"{action} doesn't take {n}" for n in sorted(extra)]
        problems += [f"{action} needs {n}" for n in sorted(missing)]
        raise InvalidOperation("; ".join(problems))
    if kind is RecordKind.TASK:
        return _fix_task(db, record_id, action, given, who)
    if action == "link":
        raise InvalidOperation("link is for tasks (t7): text is the to-do's uuid")
    if action == "merge" and kind not in _KNOWLEDGE_ACTIONS:
        raise InvalidOperation("merge is for concepts (c12)")
    if kind in _KNOWLEDGE_ACTIONS:
        return _fix_knowledge(db, kind, record_id, action, given, who)
    if action == "revert":
        # A revert's events belong to the run it undoes, not to this session.
        reverter = Reverter(db.conn, db.clock, db.home / "transcripts", db.zone)
        return Answer(reverter.revert(record_id).render(), (f"r{record_id}",))
    memory = db.memory
    ref = display_id(kind, record_id)
    stated = Provenance(Source.STATED, session_id=db.session_id, caller=who)
    if action == "confirm":
        until = parse_calendar(given["at"], end=True) if "at" in given else None
        confirmed = Provenance(Source.CONFIRMED, session_id=db.session_id, caller=who)
        memory.confirm(kind, record_id, provenance=confirmed, expected_end=until)
        return Answer(f"confirmed {ref}" + (f" (expected end {until})" if until else ""), (ref,))
    if action == "end":
        ended = parse_end(given["at"]) if "at" in given else None
        memory.end(kind, record_id, provenance=stated, at=ended, reason=given.get("reason"))
        record = memory.fact(record_id) if kind is RecordKind.FACT else memory.episode(record_id)
        return Answer(  # as stored: exclusive
            f"ended {ref} (no longer true from {record.period.valid_to})", (ref,)
        )
    came = origin(db.conn, kind, record_id)  # before the write changes what is current
    hint = came.render() if came is not None else None
    if action == "correct":
        if kind is RecordKind.FACT:
            new = memory.correct_fact(
                record_id, provenance=stated, reason=given["reason"], text=given["text"]
            ).id
        else:
            new = memory.correct_episode(
                record_id, provenance=stated, reason=given["reason"], title=given["text"]
            ).id
        new_ref = display_id(kind, new)
        return Answer(with_hint(f"corrected {ref} → {new_ref}", hint), (ref, new_ref))
    if action == "retract":
        memory.retract(kind, record_id, provenance=stated, reason=given["reason"])
        return Answer(with_hint(f"retracted {ref}", hint), (ref,))
    raise InvalidOperation(f"unknown action {action}")


def _named(caller: str | None) -> str | None:
    """A blank `caller` means none, as for `key` and `keywords`; a padded name stays refused."""
    return caller if caller and caller.strip() else None


def _target(ref: str, action: str) -> tuple[RecordKind, int]:
    """A run for `revert`; a fact or episode for every other action."""
    kind, record_id = parse_display_id(ref)
    if action == "revert":
        if kind is not RecordKind.RUN:
            raise ValueError("revert takes a run id like r7")
        return kind, record_id
    if kind is RecordKind.RUN:
        raise ValueError(f"a run ({ref}) can only be reverted")
    if kind not in (RecordKind.FACT, RecordKind.EPISODE, RecordKind.TASK, *_KNOWLEDGE_ACTIONS):
        raise ValueError(
            f"{kind} records can't be changed with fix yet; facts (f12), episodes (e4), "
            "concepts (c3), evidence (v41), relations (l7) and tasks (t7) can"
        )
    return kind, record_id


# What `fix` may do to knowledge records (slice 4 cycle 14).
_KNOWLEDGE_ACTIONS: dict[RecordKind, tuple[str, ...]] = {
    RecordKind.CONCEPT: ("correct", "merge"),
    RecordKind.EVIDENCE: ("correct", "retract"),
    RecordKind.RELATION: ("retract",),
}


# What `fix` may do to a task (slice 5 cycle 14a): action -> (arguments it takes)
_TASK_ACTIONS: dict[str, set[str]] = {"retract": {"reason"}, "end": set(), "link": {"text"}}


def _fix_task(
    db: Db, task_id: int, action: str, given: Mapping[str, str], caller: str | None
) -> Answer:
    ref = f"t{task_id}"
    if action not in _TASK_ACTIONS:
        raise InvalidOperation(f"{ref} can't take {action}; a task takes retract, end or link")
    extra = given.keys() - _TASK_ACTIONS[action]
    if extra:
        raise InvalidOperation("; ".join(f"{action} doesn't take {n}" for n in sorted(extra)))
    tasks = Tasks(db.conn, db.clock, db.zone, db.home / "transcripts")
    provenance = Provenance(Source.STATED, session_id=db.session_id, caller=caller)
    if action == "retract":
        tasks.retract(task_id, reason=given["reason"], provenance=provenance)
        return Answer(f"{ref} retracted", (ref,))
    if action == "end":
        tasks.finish(task_id, provenance=provenance)
        return Answer(f"{ref} done", (ref,))
    linked = tasks.link(task_id, given["text"], provenance=provenance)
    return Answer(f"{ref} linked to to-do {linked.todo_uuid}", (ref,))


def _fix_knowledge(
    db: Db,
    kind: RecordKind,
    record_id: int,
    action: str,
    given: Mapping[str, str],
    caller: str | None,
) -> Answer:
    ref = display_id(kind, record_id)
    if action not in _KNOWLEDGE_ACTIONS[kind]:
        allowed = " or ".join(_KNOWLEDGE_ACTIONS[kind])
        raise InvalidOperation(f"{ref} can't take {action}; a {kind} takes {allowed}")
    session = db.session_id
    try:
        if action == "merge":
            done = merge_concepts(
                db.conn, db.clock, record_id, given["text"], session_id=session, caller=caller
            )
        elif kind is RecordKind.CONCEPT:
            done = state_level(
                db.conn,
                db.clock,
                record_id,
                given["text"],
                given["reason"],
                session_id=session,
                caller=caller,
            )
        elif kind is RecordKind.RELATION:
            done = retract_relation(
                db.conn, db.clock, record_id, given["reason"], session_id=session, caller=caller
            )
        elif action == "retract":
            done = retract_evidence(
                db.conn, db.clock, record_id, given["reason"], session_id=session, caller=caller
            )
        else:
            done = correct_evidence(
                db.conn,
                db.clock,
                record_id,
                given["text"],
                given["reason"],
                session_id=session,
                caller=caller,
            )
    except RecordNotFound:
        raise InvalidOperation(f"{ref} not found") from None
    return Answer(done.text, done.refs)


def _episode_id(ref: str | None) -> int | None:
    if not ref:
        return None
    kind, record_id = parse_display_id(ref)
    if kind is not RecordKind.EPISODE:
        raise ValueError(f"{ref} is not an episode id (e.g. e4)")
    return record_id


def with_hint(answer: str, hint: str | None) -> str:
    """The answer plus ` · hint`; a hint that doesn't fit the cap is dropped whole (the
    answer itself is capped later, by `_respond`)."""
    if hint is not None:
        full = f"{answer} · {hint}"
        if _COUNTER.count(full) <= OUTPUT_CAP:
            return full
    return answer


TOOLS: dict[str, Callable[..., Answer]] = {"remember": remember, "fix": fix}
_NEEDED = {"remember": ("text", "category"), "fix": ("id", "action")}


def run(tool: str, db: Db, asked: Mapping[str, object]) -> Answer:
    """`remember` or `fix` with the arguments as they came from somewhere else: their names and
    types are checked first."""
    known = inspect.signature(TOOLS[tool]).parameters.keys() - {"db"}
    if unknown := asked.keys() - known:
        raise InvalidOperation(f"{tool} doesn't take {', '.join(sorted(unknown))}")
    for name in known:
        value, needed = asked.get(name), name in _NEEDED[tool]
        wanted = bool if name == "sensitive" else str
        if not isinstance(value, wanted) and (value is not None or needed):
            raise InvalidOperation(f"{tool} needs another {name}")
    given = {name: value for name, value in asked.items() if value is not None}
    return TOOLS[tool](db, **given)
