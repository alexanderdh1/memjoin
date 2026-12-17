"""Parse and validate a consolidator's change list (design chunk 9, "The change list").

The LLM proposes, `core` decides. This module is the first gate and touches no database: it
checks the JSON's shape, the ops, the fields and their types, ISO dates, display ids, refs
inside the batch, labels for episodes added earlier in the same list, that sensitive
records come from the user's own statement, and, when the caller knows the batch's line
roles, that a change resting on the user's word cites a user line: `stated` provenance (a
change may not claim `confirmed`, wave 2 A4.4), a `confirm`, `said` evidence and a `stated`
relation (wave 2, 0.7; wave 1 B3).
`observed`, `shown`, `misconception` and `model` may point at Claude's lines. Invalid
changes are rejected with a reason, never repaired by guessing. Content rules that `Memory`
enforces at write time (the never-store list and instruction scan, the people rule, key
scopes, period order, people with no expected end, whether an id exists and is live) are not
repeated here: apply (cycle 7) reports their refusals the same way.

Shape: `{"run": "r7", "changes": [{"op": ..., ...}, ...]}`. Accepted changes keep their index
in the list and its order, so apply can map each `Label` to the episode it created. A label
whose `add_episode` was rejected stays unusable for the rest of the list (a later
`add_episode` can't take it over), so no dependant binds to the wrong episode.

Reasons never echo a value from the list; field and op names are named only when they look
like one (`[a-z_]{1,30}`), so a rejection can't carry text into the report.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from types import MappingProxyType
from typing import Any, get_args

from memjoin.core.checks import Field, scan
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind
from memjoin.core.knowledge import RelationKind, RelationSource
from memjoin.core.levels import LEVELS, EvidenceKind, Independence, Level
from memjoin.core.memory import Category, EpisodeKind, Source
from memjoin.core.queue import RunPart

MAX_TEXT = 200_000  # characters of JSON
MAX_CHANGES = 500  # against a runaway list; MAX_TEXT bounds it too
LATER_OPS = frozenset({"set_keywords", "add_task", "report_time"})


class InvalidChangeList(InvalidOperation):
    """The list as a whole is unusable; nothing from it is applied."""


@dataclass(frozen=True)
class Ref:
    """A transcript line in the batch, `s41#3`."""

    session_id: int
    line: int


@dataclass(frozen=True)
class RecordRef:
    """An existing record, `f17`."""

    kind: RecordKind
    id: int


@dataclass(frozen=True)
class Label:
    """An episode added earlier in the same list, `new1`."""

    name: str


EpisodeRef = RecordRef | Label


@dataclass(frozen=True)
class AddFact:
    text: str
    category: Category
    source: Source
    evidence: str
    ref: Ref
    key: str | None = None
    episode: EpisodeRef | None = None
    keywords: str | None = None
    sensitive: bool = False
    valid_from: date | None = None
    expected_end: date | None = None
    domain: str | None = None  # a known domain's name; only for `learning` facts


@dataclass(frozen=True)
class AddEpisode:
    kind: EpisodeKind
    title: str
    source: Source
    evidence: str
    ref: Ref
    label: Label | None = None
    parent: EpisodeRef | None = None
    path: str | None = None
    sensitive: bool = False
    valid_from: date | None = None
    expected_end: date | None = None
    keywords: str | None = None


@dataclass(frozen=True)
class AddPerson:
    name: str
    role: str
    episode: EpisodeRef
    source: Source
    evidence: str
    ref: Ref
    valid_from: date | None = None


@dataclass(frozen=True)
class Confirm:
    """The user confirmed a record; its source is `confirmed`."""

    target: RecordRef
    evidence: str
    ref: Ref
    expected_end: date | None = None


@dataclass(frozen=True)
class End:
    target: RecordRef
    source: Source
    evidence: str
    ref: Ref
    at: date | None = None
    reason: str | None = None


@dataclass(frozen=True)
class Correct:
    """`changes` holds parsed values by field name; None clears a nullable field."""

    target: RecordRef
    source: Source
    evidence: str
    ref: Ref
    reason: str
    changes: Mapping[str, object]


@dataclass(frozen=True)
class Retract:
    target: RecordRef
    source: Source
    evidence: str
    ref: Ref
    reason: str


@dataclass(frozen=True)
class AddDomain:
    """A topic area; no source or evidence, a domain is a label, not a fact about the user."""

    name: str
    ref: Ref
    keywords: str | None = None


@dataclass(frozen=True)
class AddEvidence:
    """A piece of evidence on a concept named in a known domain; apply writes `consolidator`."""

    concept: str
    domain: str
    kind: EvidenceKind
    note: str
    ref: Ref
    level: Level | None = None
    independence: Independence = "unaided"


@dataclass(frozen=True)
class ResolveMisconception:
    """Every open misconception of the concept whose note is `misconception` (normalised)."""

    concept: str
    domain: str
    misconception: str
    evidence: str
    ref: Ref


@dataclass(frozen=True)
class Relate:
    """`from` in JSON; `to_domain` defaults to `domain`."""

    from_: str
    kind: RelationKind
    to: str
    domain: str
    source: RelationSource
    ref: Ref
    to_domain: str | None = None


@dataclass(frozen=True)
class Summary:
    """A session's summary; no evidence or ref, it is about the whole session."""

    session_id: int
    text: str


Change = (
    AddFact
    | AddEpisode
    | AddPerson
    | Confirm
    | End
    | Correct
    | Retract
    | AddDomain
    | AddEvidence
    | ResolveMisconception
    | Relate
    | Summary
)


@dataclass(frozen=True)
class Rejected:
    index: int
    op: str | None  # only a known op name
    reason: str


@dataclass(frozen=True)
class ChangeList:
    run_id: int
    changes: list[tuple[int, Change]]  # (index in the list, change), in list order
    rejected: list[Rejected]
    # session id → the write-scan rules that refused its summary (rule names only, never text),
    # so a missing-summary refusal can say why (wave 2, A4.2)
    refused_summaries: dict[int, str] = field(default_factory=dict)


class _Reject(Exception):
    pass


def parse_change_list(
    text: str,
    *,
    run_id: int,
    parts: Sequence[RunPart],
    user_lines: Mapping[int, frozenset[int]] | None = None,
) -> ChangeList:
    """Validate `text` against the run it answers; raise `InvalidChangeList` if unusable.
    `user_lines`: per session, the batch lines the user wrote as prompt text; a session
    missing from it (its copy couldn't be read), or no map at all, gets no role check."""
    data = _load(text)
    if not isinstance(data, dict):
        raise InvalidChangeList("a change list is a JSON object")
    unknown = set(data) - {"run", "changes"}
    if unknown:
        raise InvalidChangeList(f"unknown top-level {_names(unknown)}")
    if "run" not in data or "changes" not in data:
        raise InvalidChangeList("a change list has 'run' and 'changes'")
    if data["run"] != f"r{run_id}":
        raise InvalidChangeList(f"this list must answer run r{run_id}")
    changes = data["changes"]
    if not isinstance(changes, list):
        raise InvalidChangeList("'changes' is a list")
    if len(changes) > MAX_CHANGES:
        raise InvalidChangeList(f"at most {MAX_CHANGES} changes")
    return _Parser(run_id, parts, user_lines).parse(changes)


def _load(text: str) -> Any:
    if len(text) > MAX_TEXT:
        raise InvalidChangeList(f"over {MAX_TEXT} characters")

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        if len(set(keys)) != len(keys):
            raise InvalidChangeList("a key appears twice in one object")
        return dict(pairs)

    def no_constant(name: str) -> None:
        raise InvalidChangeList("NaN and Infinity aren't JSON")

    try:
        return json.loads(text, object_pairs_hook=no_duplicates, parse_constant=no_constant)
    except InvalidChangeList:  # our own refusals say why (wave 2, A4.9); it's a ValueError
        raise
    except json.JSONDecodeError as e:
        raise InvalidChangeList(f"not valid JSON (line {e.lineno})") from None
    except ValueError:  # e.g. an integer over the 4300-digit limit
        raise InvalidChangeList("not valid JSON") from None
    except RecursionError:
        raise InvalidChangeList("nested too deeply") from None


# --- value parsers: each takes the JSON value and returns the parsed one, or raises _Reject ---

_NAME = re.compile(r"[a-z_]{1,30}", re.ASCII)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_ID = re.compile(r"([a-z])([1-9][0-9]{0,8})", re.ASCII)
_REF = re.compile(r"s([1-9][0-9]{0,8})#(0|[1-9][0-9]{0,8})", re.ASCII)
_LABEL = re.compile(r"new[a-z0-9_]{0,17}", re.ASCII)
_KIND = {"f": RecordKind.FACT, "e": RecordKind.EPISODE, "p": RecordKind.PERSON}

Parse = Callable[[Any], Any]


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise _Reject("is text")
    if not value.strip():
        raise _Reject("is empty")
    if any("\ud800" <= c <= "\udfff" for c in value):  # wave 2, A4.11: SQLite can't store it
        raise _Reject("holds an unpaired surrogate")
    return value


def _bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise _Reject("is true or false")
    return value


def _date(value: Any) -> date:
    if not isinstance(value, str) or not _DATE.fullmatch(value):
        raise _Reject("is a date YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise _Reject("is not a calendar date") from None


def _enum(enum: type[StrEnum]) -> Parse:
    allowed = ", ".join(enum)

    def parse(value: Any) -> StrEnum:
        try:
            if isinstance(value, str):
                return enum(value)
        except ValueError:
            pass
        raise _Reject(f"is one of {allowed}")

    return parse


def _choice(values: tuple[str, ...]) -> Parse:
    allowed = ", ".join(values)

    def parse(value: Any) -> str:
        if isinstance(value, str) and value in values:
            return value
        raise _Reject(f"is one of {allowed}")

    return parse


def _record(*kinds: RecordKind) -> Parse:
    prefixes = "/".join(k for k, v in _KIND.items() if v in kinds)

    def parse(value: Any) -> RecordRef:
        match = _ID.fullmatch(value) if isinstance(value, str) else None
        if match is None or _KIND.get(match[1]) not in kinds:
            raise _Reject(f"is an id of kind {prefixes}, like {prefixes[0]}12")
        return RecordRef(_KIND[match[1]], int(match[2]))

    return parse


def _label(value: Any) -> Label:
    if not isinstance(value, str) or not _LABEL.fullmatch(value):
        raise _Reject("is new plus up to 17 of a-z 0-9 _, like new1")
    return Label(value)


def _nullable(parse: Parse) -> Parse:
    def wrapped(value: Any) -> Any:
        return None if value is None else parse(value)

    return wrapped


@dataclass(frozen=True)
class _Spec:
    parse: Parse
    required: bool = False


def _resolved(value: Any) -> Any:
    """Marks a field `_Parser._value` resolves against the batch or the list (refs, sessions,
    episodes, a correct's changes)."""
    return value


# Reference fields: the parser resolves these against the batch and the list's labels.
_REF_FIELD = "ref"
_EPISODE_FIELDS = frozenset({"episode", "parent"})
_SESSION_FIELD = "session"

# Wave 2, A4.4 (owner, 2026-11-12): a change may not claim `confirmed`: only `fix confirm`
# gives 1.0, and a yes in chat is `stated`. The `confirm` op sets it itself (apply.py).
_CHANGE_SOURCES = (Source.STATED, Source.OBSERVED)


def _change_source(value: Any) -> Source:
    return Source(_choice(_CHANGE_SOURCES)(value))  # `_choice` gives the plain str


_SOURCE = _Spec(_change_source, required=True)
_EVIDENCE = _Spec(_text, required=True)
_REQUIRED_REF = _Spec(_resolved, required=True)
_EPISODE_REF = _Spec(_resolved)
_FACT_TARGET = (RecordKind.FACT, RecordKind.EPISODE, RecordKind.PERSON)

_FACT_CHANGES: dict[str, _Spec] = {
    "text": _Spec(_text),
    "category": _Spec(_enum(Category)),
    "key": _Spec(_nullable(_text)),
    "episode": _Spec(_resolved),
    "keywords": _Spec(_nullable(_text)),
    "sensitive": _Spec(_bool),
    "valid_from": _Spec(_nullable(_date)),
    "valid_to": _Spec(_nullable(_date)),
    "expected_end": _Spec(_nullable(_date)),
}
_EPISODE_CHANGES: dict[str, _Spec] = {
    "kind": _Spec(_enum(EpisodeKind)),
    "title": _Spec(_text),
    "parent": _Spec(_resolved),
    "path": _Spec(_nullable(_text)),
    "keywords": _Spec(_nullable(_text)),
    "sensitive": _Spec(_bool),
    "valid_from": _Spec(_nullable(_date)),
    "valid_to": _Spec(_nullable(_date)),
    "expected_end": _Spec(_nullable(_date)),
}

_OPS: dict[str, tuple[type[Change], dict[str, _Spec]]] = {
    "add_fact": (
        AddFact,
        {
            "text": _Spec(_text, required=True),
            "category": _Spec(_enum(Category), required=True),
            "source": _SOURCE,
            "evidence": _EVIDENCE,
            "ref": _REQUIRED_REF,
            "key": _Spec(_text),
            "episode": _EPISODE_REF,
            "keywords": _Spec(_text),
            "sensitive": _Spec(_bool),
            "valid_from": _Spec(_date),
            "expected_end": _Spec(_date),
            "domain": _Spec(_text),
        },
    ),
    "add_episode": (
        AddEpisode,
        {
            "kind": _Spec(_enum(EpisodeKind), required=True),
            "title": _Spec(_text, required=True),
            "source": _SOURCE,
            "evidence": _EVIDENCE,
            "ref": _REQUIRED_REF,
            "label": _Spec(_label),
            "parent": _EPISODE_REF,
            "path": _Spec(_text),
            "keywords": _Spec(_text),
            "sensitive": _Spec(_bool),
            "valid_from": _Spec(_date),
            "expected_end": _Spec(_date),
        },
    ),
    "add_person": (
        AddPerson,
        {
            "name": _Spec(_text, required=True),
            "role": _Spec(_text, required=True),
            "episode": _Spec(_resolved, required=True),
            "source": _SOURCE,
            "evidence": _EVIDENCE,
            "ref": _REQUIRED_REF,
            "valid_from": _Spec(_date),
        },
    ),
    "confirm": (
        Confirm,
        {
            "target": _Spec(_record(*_FACT_TARGET), required=True),
            "evidence": _EVIDENCE,
            "ref": _REQUIRED_REF,
            "expected_end": _Spec(_date),
        },
    ),
    "end": (
        End,
        {
            "target": _Spec(_record(*_FACT_TARGET), required=True),
            "source": _SOURCE,
            "evidence": _EVIDENCE,
            "ref": _REQUIRED_REF,
            "at": _Spec(_date),
            "reason": _Spec(_text),
        },
    ),
    "correct": (
        Correct,
        {
            "target": _Spec(_record(RecordKind.FACT, RecordKind.EPISODE), required=True),
            "source": _SOURCE,
            "evidence": _EVIDENCE,
            "ref": _REQUIRED_REF,
            "reason": _Spec(_text, required=True),
            "changes": _Spec(_resolved, required=True),
        },
    ),
    "retract": (
        Retract,
        {
            "target": _Spec(_record(*_FACT_TARGET), required=True),
            "source": _SOURCE,
            "evidence": _EVIDENCE,
            "ref": _REQUIRED_REF,
            "reason": _Spec(_text, required=True),
        },
    ),
    "add_domain": (
        AddDomain,
        {"name": _Spec(_text, required=True), "ref": _REQUIRED_REF, "keywords": _Spec(_text)},
    ),
    "add_evidence": (
        AddEvidence,
        {
            "concept": _Spec(_text, required=True),
            "domain": _Spec(_text, required=True),
            "kind": _Spec(_choice(get_args(EvidenceKind)), required=True),
            "note": _Spec(_text, required=True),
            "ref": _REQUIRED_REF,
            "level": _Spec(_nullable(_choice(LEVELS))),
            "independence": _Spec(_choice(get_args(Independence))),
        },
    ),
    "resolve_misconception": (
        ResolveMisconception,
        {
            "concept": _Spec(_text, required=True),
            "domain": _Spec(_text, required=True),
            "misconception": _Spec(_text, required=True),
            "evidence": _EVIDENCE,
            "ref": _REQUIRED_REF,
        },
    ),
    "relate": (
        Relate,
        {
            "from": _Spec(_text, required=True),
            "kind": _Spec(_choice(get_args(RelationKind)), required=True),
            "to": _Spec(_text, required=True),
            "domain": _Spec(_text, required=True),
            "source": _Spec(_choice(get_args(RelationSource)), required=True),
            "ref": _REQUIRED_REF,
            "to_domain": _Spec(_text),
        },
    ),
    "summary": (
        Summary,
        {"session": _Spec(_resolved, required=True), "text": _Spec(_text, required=True)},
    ),
}


class _Parser:
    def __init__(
        self,
        run_id: int,
        parts: Sequence[RunPart],
        user_lines: Mapping[int, frozenset[int]] | None = None,
    ) -> None:
        self._run_id = run_id
        self._user_lines = user_lines or {}
        self._lines = {p.session_id: range(p.from_line, p.to_line) for p in parts}
        self._labels: set[str] = set()  # declared by an accepted add_episode
        self._failed_labels: set[str] = set()  # declared by a rejected one
        self._summarised: set[int] = set()
        self._refused_summaries: dict[int, str] = {}

    def parse(self, items: list[Any]) -> ChangeList:
        accepted: list[tuple[int, Change]] = []
        rejected: list[Rejected] = []
        for index, item in enumerate(items):
            op = item.get("op") if isinstance(item, dict) else None
            known = op if isinstance(op, str) and (op in _OPS or op in LATER_OPS) else None
            try:
                accepted.append((index, self._change(item)))
            except _Reject as e:
                rejected.append(Rejected(index, known, str(e)))
                label = item.get("label") if known == "add_episode" else None
                if isinstance(label, str) and label not in self._labels:
                    self._failed_labels.add(label)
        return ChangeList(self._run_id, accepted, rejected, dict(self._refused_summaries))

    def _change(self, item: Any) -> Change:
        if not isinstance(item, dict):
            raise _Reject("a change is an object")
        if "op" not in item:
            raise _Reject("missing op")
        op = item["op"]
        if isinstance(op, str) and op in LATER_OPS:
            raise _Reject(f"op {op} not yet supported")
        if not isinstance(op, str) or op not in _OPS:
            raise _Reject("unknown op")
        cls, specs = _OPS[op]
        values = self._fields({k: v for k, v in item.items() if k != "op"}, specs)
        if op == "correct":
            values["changes"] = self._correct_changes(values["changes"], values["target"])
        self._check_sensitive(values)
        self._check_users_line(op, values)  # after all fields: their order is arbitrary
        if op == "add_evidence":
            self._check_level(values)
        if op == "relate":
            values["from_"] = values.pop("from")
        if op == "summary":
            values["session_id"] = values.pop("session")
            self._check_summary(values["session_id"], values["text"])
        if op == "add_episode" and values.get("label") is not None:
            name = values["label"].name
            if name in self._labels or name in self._failed_labels:
                raise _Reject("label used twice")
            self._labels.add(name)
        return cls(**values)

    def _fields(
        self, item: dict[str, Any], specs: Mapping[str, _Spec], *, clears: bool = False
    ) -> dict[str, Any]:
        """`clears`: a correct's `changes`, where null clears a field."""
        unknown = set(item) - set(specs)
        if unknown:
            raise _Reject(f"unknown {_names(unknown, 'field')}")
        if not clears:  # wave 2, A4.14 (owner): null on an optional op field is "not given"
            item = {k: v for k, v in item.items() if v is not None or specs[k].required}
        for name, spec in specs.items():
            if spec.required and name not in item:
                raise _Reject(f"missing field {name}")
        values = {}
        for name, value in item.items():
            if value is None and name in _EPISODE_FIELDS and specs[name].required:
                # wave 2, A4.1: a null episode on add_person passed and crashed the apply
                raise _Reject(f"{name} is required, not null")
            try:
                values[name] = self._value(name, specs[name].parse, value)
            except _Reject as e:
                raise _Reject(f"{name} {e}") from None
        return values

    def _value(self, name: str, parse: Parse, value: Any) -> Any:
        if name == _REF_FIELD:
            return self._ref(value)
        if name == _SESSION_FIELD:
            return self._session(value)
        if name in _EPISODE_FIELDS:
            return None if value is None else self._episode(value)
        return parse(value)

    def _ref(self, value: Any) -> Ref:
        match = _REF.fullmatch(value) if isinstance(value, str) else None
        if match is None:
            raise _Reject("is a transcript line like s41#3")
        ref = Ref(int(match[1]), int(match[2]))
        if ref.line not in self._lines.get(ref.session_id, range(0)):
            raise _Reject("is not a line in this batch")
        return ref

    def _session(self, value: Any) -> int:
        session_id: int = _record_session(value)
        if session_id not in self._lines:
            raise _Reject("is not a session in this batch")
        return session_id

    def _episode(self, value: Any) -> EpisodeRef:
        if isinstance(value, str) and value in self._failed_labels:
            # whatever its shape: a rejected `add_episode` labelled `e1` must not hand its
            # dependants to the existing e1 (wave 2, A4.R2)
            raise _Reject("refers to a rejected change")
        if isinstance(value, str) and _LABEL.fullmatch(value):
            if value in self._failed_labels:
                raise _Reject("refers to a rejected change")
            if value not in self._labels:
                raise _Reject("is a label no earlier add_episode declared")
            return Label(value)
        ref: RecordRef = _record(RecordKind.EPISODE)(value)
        return ref

    def _correct_changes(self, value: Any, target: RecordRef) -> Mapping[str, object]:
        if not isinstance(value, dict):
            raise _Reject("changes is an object")
        if not value:
            raise _Reject("changes names at least one field")
        specs = _FACT_CHANGES if target.kind is RecordKind.FACT else _EPISODE_CHANGES
        return MappingProxyType(self._fields(value, specs, clears=True))

    @staticmethod
    def _check_sensitive(values: Mapping[str, Any]) -> None:
        # Setting sensitive, or any sensitive key in a correct (clearing too), is the user's call.
        changes = values.get("changes", {})
        if (values.get("sensitive") or "sensitive" in changes) and (
            values.get("source") is not Source.STATED
        ):
            raise _Reject("sensitive needs source stated (the user's explicit request)")

    @staticmethod
    def _check_level(values: dict[str, Any]) -> None:
        if values["kind"] == "misconception":
            if values.get("level") is not None:
                raise _Reject("level is left out for a misconception")
            values.pop("level", None)
        elif values.get("level") is None:
            raise _Reject("level is required for said and shown")

    def _check_users_line(self, op: str, values: Mapping[str, Any]) -> None:
        """A change resting on the user's word cites a line the user wrote."""
        ref = values.get("ref")
        if not isinstance(ref, Ref) or ref.session_id not in self._user_lines:
            return
        source = values.get("source")
        if op == "confirm":
            what = "a confirm"
        elif op == "relate":  # its source is a plain `model` or `stated`, not a Source
            if source != "stated":
                return
            what = "a stated relation"
        elif source is Source.STATED:
            what = f"source {source}"
        elif op == "add_evidence" and values.get("kind") == "said":
            what = "said evidence"
        else:
            return
        if ref.line not in self._user_lines[ref.session_id]:
            raise _Reject(f"ref must be the user's own line for {what}")

    def _check_summary(self, session_id: int, text: str) -> None:
        if session_id in self._summarised:
            raise _Reject("a second summary for one session")
        findings = scan(Field.SUMMARY, text)
        if findings:
            rules = ", ".join(str(f.rule) for f in findings)
            self._refused_summaries.setdefault(session_id, rules)
            raise _Reject("summary refused: " + rules)
        self._summarised.add(session_id)


def _record_session(value: Any) -> int:
    match = _ID.fullmatch(value) if isinstance(value, str) else None
    if match is None or match[1] != "s":
        raise _Reject("is a session id like s41")
    return int(match[2])


def _names(names: set[str], what: str = "key") -> str:
    shown = sorted(n for n in names if _NAME.fullmatch(n))
    if len(shown) != len(names) or not shown:
        return what + ("s" if len(names) > 1 else "")
    return f"{what}{'s' if len(shown) > 1 else ''} " + ", ".join(shown)
