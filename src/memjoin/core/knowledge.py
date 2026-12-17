"""Domains, concepts, evidence and relations (design chunk 3 "Operations", chunk 7 `domains`).

Evidence in, level out: a concept's `level`, `confidence` and `last_evidence_at` are caches.
Every evidence write recomputes them with the level engine over all of the concept's pieces,
and rewrites every piece's `level_after`, in the same transaction (a retraction can change
later pieces' values). Nothing is deleted: evidence is retracted, a misconception resolved.

Merges: `merge(old, new)` marks `old` corrected by `new`. A concept's pieces are those of its
merge tree (every concept whose `corrected_by` chain ends at it); only the head's caches are
recomputed, a merged concept keeps the ones it had. Relations stay as stored and are read
through `resolve`, so both ends are always judged on their current heads.

Names are matched after `normalise_name`, only within one domain and only against current
records. A find that matches writes nothing. Notes, names, aliases and keywords pass the
content scan; the people rule on free text is the consolidator's (as for fact text), because a
word list would refuse ordinary technical notes ("parent class", "child process").
"""

import json
import re
import sqlite3
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, time, timedelta
from typing import Any, Literal, cast, get_args

from memjoin.core.checks import Field, Finding, Refused, max_length, scan
from memjoin.core.clock import Clock, format_instant, parse_calendar, parse_instant
from memjoin.core.db import savepoint, transaction
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.ids import new_uuid
from memjoin.core.levels import (
    LEVELS,
    TAUGHT_NOTE,
    Basis,
    Evidence,
    EvidenceKind,
    Independence,
    Level,
    LevelState,
    compute_level,
)
from memjoin.core.memory import EventAction, Provenance, RecordStatus


@dataclass(frozen=True)
class Domain:
    id: int
    uuid: str
    name: str
    keywords: str | None
    record_status: RecordStatus
    corrected_by: int | None
    recorded_at: datetime


@dataclass(frozen=True)
class Concept:
    id: int
    uuid: str
    name: str
    aliases: tuple[str, ...]
    domain_id: int
    keywords: str | None
    level: Level | None
    confidence: float | None
    last_evidence_at: datetime | None
    record_status: RecordStatus
    corrected_by: int | None
    recorded_at: datetime


@dataclass(frozen=True)
class ConceptEvidence:
    id: int
    uuid: str
    concept_id: int
    kind: EvidenceKind
    level: Level | None
    independence: Independence
    writer: str
    note: str
    resolved_at: datetime | None
    level_after: Level | None
    session_id: int | None
    run_id: int | None
    record_status: RecordStatus
    recorded_at: datetime
    takes_place_of: int | None = None  # the piece this one corrects; it replays at its place
    # when it was said: its session's start, else `recorded_at`; levels and lists go by it
    # (wave 2, A4.R6). None only for a row read without the session join.
    said_at: datetime | None = field(default=None, compare=False)
    happened_on: str | None = None

    @property
    def when(self) -> datetime:
        return self.said_at or self.recorded_at


RelationKind = Literal["requires", "related_to"]
RelationSource = Literal["model", "stated"]


@dataclass(frozen=True)
class Relation:
    id: int
    uuid: str
    from_id: int
    to_id: int
    kind: RelationKind
    source: RelationSource
    session_id: int | None
    run_id: int | None
    record_status: RecordStatus
    recorded_at: datetime


@dataclass(frozen=True)
class ConceptView:
    """What is known about a concept, over its whole merge tree (design chunk 3 `concept_view`).

    `concept` is the chain's end: its level, confidence and `last_evidence_at` (the age)."""

    concept: Concept
    basis: Basis | None
    misconceptions: tuple[ConceptEvidence, ...]
    prerequisites: tuple[Concept, ...]
    gaps: tuple[Concept, ...]


_KINDS: tuple[str, ...] = get_args(EvidenceKind)
_INDEPENDENCE: tuple[str, ...] = get_args(Independence)
_DOMAIN_NAME_MAX = 60
_CONCEPT_NAME_MAX = 80
# An agent's name, not prose (decision A: who recorded the evidence).
_WRITER = re.compile(r"[a-z][a-z0-9_-]{0,39}", re.ASCII)
_RESOLVED = "resolved"
_DUPLICATE = "duplicate"
_RELATION_KINDS: tuple[str, ...] = get_args(RelationKind)
_RELATION_SOURCES: tuple[str, ...] = get_args(RelationSource)
_MAX_REQUIRES = 3
# A prerequisite gap (owner decision 4): the dependent at `can_apply` or above, the prerequisite
# below `understands`. A prerequisite with no evidence has no level and is no gap (no claim).
_GAP_FROM = LEVELS.index("can_apply")
_GAP_LEVELS = frozenset(LEVELS[: LEVELS.index("understands")])


# Hyphens and dashes that read as a word break; the soft hyphen is invisible, so it goes.
_KEY_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe63\uff0d"
_KEY_TABLE: dict[int, str | None] = {ord(c): " " for c in _KEY_DASHES} | {0xAD: None}


def match_key(text: str) -> str:
    """What concept names are matched by: `normalise_name`, then every hyphen or dash a space
    (whitespace collapsed) and soft hyphens removed, so `open-closed principle` finds `open
    closed principle` (2026-12-09). Only for matching; stored names keep their punctuation.
    A name of dashes only keeps its normalised form."""
    normal = normalise_name(text)
    return " ".join(normal.translate(_KEY_TABLE).split()) or normal


def normalise_name(text: str) -> str:
    """NFC, lowercase, trimmed, whitespace runs collapsed to one space. Punctuation and plurals
    are kept, so `c++` and `t-test` survive (design chunk 3)."""
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


class Knowledge:
    def __init__(self, conn: sqlite3.Connection, clock: Clock, *, savepoints: bool = False) -> None:
        """`savepoints=True`: each write joins the caller's open transaction as a savepoint
        (consolidation apply); by default each write is its own transaction."""
        self._conn = conn
        self._clock = clock
        self._savepoints = savepoints

    # --- writes ---

    def find_or_add_domain(
        self, name: str, *, provenance: Provenance, keywords: str | None = None
    ) -> Domain:
        """The current domain with this normalised name, else a new one."""
        normal = _valid_name(name, _DOMAIN_NAME_MAX, "domain")
        with self._write() as now:
            row = self._conn.execute(
                "SELECT * FROM domains WHERE name = ? AND record_status = 'current'", (normal,)
            ).fetchone()
            if row is not None:
                return _domain(row)  # a find writes nothing, so nothing is scanned
            _refuse(_scanned(provenance, (Field.NAME, normal), (Field.KEYWORDS, keywords)))
            domain_id = self._insert("domains", {"name": normal, "keywords": keywords}, now)
            self._event("domain_id", domain_id, EventAction.CREATED, provenance, now)
        return self.domain(domain_id)

    def find_or_add_concept(
        self,
        name: str,
        domain_id: int,
        *,
        provenance: Provenance,
        aliases: Sequence[str] = (),
        keywords: str | None = None,
    ) -> Concept:
        """The current concept in the domain whose name or alias is the normalised name, else a
        new one. Never matches across domains. A new concept's aliases must not name another
        current concept of the domain.

        With no current match, a merged concept of the domain with this name or alias returns
        its current head, whose `domain_id` may differ from the one asked for."""
        normal = _valid_name(name, _CONCEPT_NAME_MAX, "concept")
        own_aliases: list[str] = []
        seen = {match_key(normal)}
        for alias in aliases:
            a = _valid_name(alias, _CONCEPT_NAME_MAX, "alias")
            if match_key(a) not in seen:  # the own name or an earlier alias by key: dropped
                own_aliases.append(a)
                seen.add(match_key(a))
        with self._write() as now:
            self._require_live("domains", domain_id, "domain")
            found = self._find(normal, domain_id)
            if found is not None:
                return found  # a find writes nothing, so nothing is scanned
            for sibling in self._siblings(domain_id):
                held = _keys(sibling)
                taken = sorted(a for a in own_aliases if match_key(a) in held)
                if taken:
                    raise InvalidOperation(
                        f"alias {taken[0]!r} already names concept c{sibling.id}"
                    )
            _refuse(
                _scanned(
                    provenance,
                    (Field.CONCEPT, normal),
                    *((Field.CONCEPT, a) for a in own_aliases),
                    (Field.KEYWORDS, keywords),
                )
            )
            row = {
                "name": normal,
                "aliases": json.dumps(own_aliases, ensure_ascii=False),
                "domain_id": domain_id,
                "keywords": keywords,
            }
            concept_id = self._insert("concepts", row, now)
            self._event("concept_id", concept_id, EventAction.CREATED, provenance, now)
        return self.concept(concept_id)

    def add_names(
        self,
        concept_id: int,
        *,
        aliases: Sequence[str] = (),
        keywords: Sequence[str] = (),
        provenance: Provenance,
    ) -> NamesAdded:
        """Add aliases and keywords the current concept doesn't hold yet, in place (study import
        cycle 4b). A name already held (its own name, an alias, a merged concept leading here;
        a keyword without regard to case) is skipped; an alias that leads to another concept of
        the domain is `taken`; a keyword that would take the keywords past their write limit is
        `too_long`. What is added is scanned and logged as one `confirmed` event whose reason
        lists it (`format_added`), so `remove_names` can take exactly that back. Nothing new:
        nothing written."""
        names = [_valid_name(a, _CONCEPT_NAME_MAX, "alias") for a in aliases]
        words = [k.strip() for k in keywords]
        if any(not k or "," in k for k in words):
            raise InvalidOperation("a keyword must be non-empty and hold no comma")
        with self._write() as now:
            self._require_live("concepts", concept_id, "concept")
            concept = self.concept(concept_id)
            new_aliases: list[str] = []
            taken: list[str] = []
            looked_at: set[str] = set()
            for name in names:
                if match_key(name) in looked_at:  # the same name by key earlier in this call
                    continue
                looked_at.add(match_key(name))
                owner = self._find(name, concept.domain_id)
                if owner is None:
                    new_aliases.append(name)
                elif owner.id != concept.id:
                    taken.append(name)
            text, new_words, too_long = merge_keywords(concept.keywords, words)
            added = NamesAdded(tuple(new_aliases), new_words, tuple(taken), too_long)
            if not new_aliases and not new_words:
                return added
            _refuse(
                _scanned(
                    provenance,
                    *((Field.CONCEPT, a) for a in new_aliases),
                    (Field.KEYWORDS, ", ".join(new_words) or None),
                )
            )
            all_aliases = [*concept.aliases, *new_aliases]
            self._conn.execute(
                "UPDATE concepts SET aliases = ?, keywords = ? WHERE id = ?",
                (json.dumps(all_aliases, ensure_ascii=False), text, concept_id),
            )
            reason = format_added(new_aliases, new_words)
            self._event("concept_id", concept_id, EventAction.CONFIRMED, provenance, now, reason)
        return added

    def remove_names(
        self, concept_id: int, added: str, *, provenance: Provenance, reason: str
    ) -> int:
        """Take back the names an `add_names` event's reason lists, those still there, from the
        concept in any state (a run's revert). The rest keep their order and their own text.
        Logged as one `restored` event if anything went; how many went."""
        parsed = parse_added(added)
        if parsed is None:
            raise InvalidOperation(f"c{concept_id}: not a names-added reason")
        aliases, words = parsed
        with self._write() as now:
            concept = self.concept(concept_id)
            kept_aliases = [a for a in concept.aliases if a not in aliases]
            removed = len(concept.aliases) - len(kept_aliases)
            text = concept.keywords
            if text is not None:
                parts = text.split(",")
                kept = [p for p in parts if p.strip() not in words]
                removed += len(parts) - len(kept)
                text = ",".join(kept)
                if parts[0].strip() in words:  # the next one led with a space
                    text = text.lstrip()
                text = text or None
            if not removed:
                return 0
            self._conn.execute(
                "UPDATE concepts SET aliases = ?, keywords = ? WHERE id = ?",
                (json.dumps(kept_aliases, ensure_ascii=False), text, concept_id),
            )
            self._event("concept_id", concept_id, EventAction.RESTORED, provenance, now, reason)
        return removed

    def add_evidence(
        self,
        concept_id: int,
        kind: str,
        level: str | None,
        *,
        note: str,
        writer: str,
        provenance: Provenance,
        independence: str = "unaided",
        happened_on: str | None = None,
    ) -> ConceptEvidence:
        """Append a piece of evidence and recompute the concept's level from all its pieces.

        `happened_on` (`YYYY-MM-DD` or `YYYY-MM`, at most tomorrow in UTC, so today in any zone):
        the day it happened, for a writer that knows one other than the session's (the
        study-history import); the piece then dates from it (`_pieces`)."""
        if kind not in _KINDS:
            raise InvalidOperation(f"unknown evidence kind {kind!r}")
        if level is not None and level not in LEVELS:
            raise InvalidOperation(f"unknown level {level!r}")
        if (kind == "misconception") != (level is None):
            raise InvalidOperation(
                "a misconception points to no level"
                if kind == "misconception"
                else f"{kind} evidence needs a level"
            )
        if independence not in _INDEPENDENCE:
            raise InvalidOperation(f"unknown independence {independence!r}")
        if not _WRITER.fullmatch(writer):
            raise InvalidOperation("writer must be an agent name: a-z, 0-9, _ or -, max 40")
        note = note.strip()
        if not note:
            raise InvalidOperation("a note is required")
        with self._write() as now:
            _check_happened_on(happened_on, now)
            self._require_live("concepts", concept_id, "concept")
            _refuse(_scanned(provenance, (Field.NOTE, note)))
            row = {
                "concept_id": concept_id,
                "kind": kind,
                "level": level,
                "independence": independence,
                "writer": writer,
                "note": note,
                "session_id": provenance.session_id,
                "run_id": provenance.run_id,
                "happened_on": happened_on,
            }
            evidence_id = self._insert("concept_evidence", row, now)
            self._event("evidence_id", evidence_id, EventAction.CREATED, provenance, now)
            self._recompute(concept_id)
        return self._evidence(evidence_id)

    def replace_evidence(
        self,
        evidence_id: int,
        level: str,
        *,
        note: str,
        writer: str,
        provenance: Provenance,
        reason: Callable[[int], str],
        kind: str = "said",
    ) -> ConceptEvidence:
        """The user says an old piece was wrong: a new piece on the head of its tree takes its
        place (replays where it stood, so later evidence still stands), and the old piece is
        retracted with `reason(new_id)`. One write; `recorded_at` is the true write time."""
        with self._write():
            old = self._evidence(evidence_id)
            if old.kind == "misconception":
                raise InvalidOperation("a misconception has no level to correct; retract it")
            if old.record_status is not RecordStatus.CURRENT:
                raise InvalidOperation(f"evidence {evidence_id} is {old.record_status}")
            head = self._end(old.concept_id)
            inner = Knowledge(self._conn, self._clock, savepoints=True)
            new = inner.add_evidence(
                head.id, kind, level, note=note, writer=writer, provenance=provenance
            )
            self._conn.execute(
                "UPDATE concept_evidence SET takes_place_of = ? WHERE id = ?",
                (evidence_id, new.id),
            )
            inner.retract_evidence(evidence_id, reason(new.id), provenance=provenance)
        return self._evidence(new.id)

    def resolve_misconception(self, evidence_id: int, *, provenance: Provenance) -> ConceptEvidence:
        """Mark a misconception cleared up. The level stays: only new support raises it.

        Logged as `ended` with reason `resolved` (0004's actions have no `resolved`); a run's
        revert must undo it by clearing `resolved_at`.
        """
        with self._write() as now:
            piece = self._evidence(evidence_id)
            if piece.kind != "misconception":
                raise InvalidOperation(f"evidence {evidence_id} is not a misconception")
            if piece.record_status is not RecordStatus.CURRENT:
                raise InvalidOperation(f"evidence {evidence_id} is {piece.record_status}")
            if piece.resolved_at is not None:
                raise InvalidOperation(f"evidence {evidence_id} is already resolved")
            _refuse(_scanned(provenance))
            self._conn.execute(
                "UPDATE concept_evidence SET resolved_at = ? WHERE id = ?",
                (format_instant(now), evidence_id),
            )
            self._event("evidence_id", evidence_id, EventAction.ENDED, provenance, now, _RESOLVED)
        return self._evidence(evidence_id)

    def retract_evidence(
        self, evidence_id: int, reason: str, *, provenance: Provenance
    ) -> ConceptEvidence:
        """Retract a piece (it is then ignored) and recompute its concept, live or not."""
        if not reason.strip():
            raise InvalidOperation("a reason is required")
        with self._write() as now:
            piece = self._evidence(evidence_id)
            if piece.record_status is not RecordStatus.CURRENT:
                raise InvalidOperation(f"evidence {evidence_id} is {piece.record_status}")
            _refuse(_scanned(provenance, (Field.REASON, reason)))
            self._conn.execute(
                "UPDATE concept_evidence SET record_status = 'retracted' WHERE id = ?",
                (evidence_id,),
            )
            self._event("evidence_id", evidence_id, EventAction.RETRACTED, provenance, now, reason)
            self._recompute(piece.concept_id)
        return self._evidence(evidence_id)

    def relate(
        self,
        from_id: int,
        kind: str,
        to_id: int,
        *,
        source: str,
        provenance: Provenance,
    ) -> Relation:
        """Relate two current concepts, or return the current relation this one duplicates.

        A duplicate is returned before the excerpt scan: a find writes nothing.
        Judged on heads, so a relation stored before a merge still counts: `related_to` is
        unordered; a `requires` whose reverse exists is refused (2-cycles only: longer cycles
        aren't detected, the cap and read-time resolution bound the harm); at most 3 distinct
        `requires` targets per concept (a merge may leave more; then relate refuses until
        fewer than 3 are left).
        """
        if kind not in _RELATION_KINDS:
            raise InvalidOperation(f"unknown relation kind {kind!r}")
        if source not in _RELATION_SOURCES:
            raise InvalidOperation(f"unknown relation source {source!r}")
        if from_id == to_id:
            raise InvalidOperation("a concept can't relate to itself")
        with self._write() as now:
            self._require_live("concepts", from_id, "concept")
            self._require_live("concepts", to_id, "concept")
            targets: set[int] = set()
            for relation, start, end in self._resolved(kind, self._tree(from_id, to_id)):
                pair = (start.id, end.id)
                if pair == (from_id, to_id) or (kind == "related_to" and pair == (to_id, from_id)):
                    return relation  # a find writes nothing, so nothing is scanned
                if kind == "requires" and pair == (to_id, from_id):
                    raise InvalidOperation(f"c{to_id} already requires c{from_id}")
                if start.id == from_id and end.id != from_id and _is_current(end):
                    targets.add(end.id)
            if kind == "requires" and len(targets) >= _MAX_REQUIRES:
                raise InvalidOperation(
                    f"c{from_id} already requires {_MAX_REQUIRES} concepts; retract one first"
                )
            _refuse(_scanned(provenance))
            row = {
                "from_id": from_id,
                "to_id": to_id,
                "kind": kind,
                "source": source,
                "session_id": provenance.session_id,
                "run_id": provenance.run_id,
            }
            relation_id = self._insert("concept_relations", row, now)
            self._event("relation_id", relation_id, EventAction.CREATED, provenance, now)
        return self.relation(relation_id)

    def retract_relation(
        self, relation_id: int, reason: str, *, provenance: Provenance
    ) -> Relation:
        """Retract a relation. Relations never touch levels, so nothing is recomputed."""
        if not reason.strip():
            raise InvalidOperation("a reason is required")
        with self._write() as now:
            relation = self.relation(relation_id)
            if relation.record_status is not RecordStatus.CURRENT:
                raise InvalidOperation(f"relation {relation_id} is {relation.record_status}")
            _refuse(_scanned(provenance, (Field.REASON, reason)))
            self._conn.execute(
                "UPDATE concept_relations SET record_status = 'retracted' WHERE id = ?",
                (relation_id,),
            )
            self._event("relation_id", relation_id, EventAction.RETRACTED, provenance, now, reason)
        return self.relation(relation_id)

    def reopen_misconception(
        self, evidence_id: int, reason: str, *, provenance: Provenance
    ) -> ConceptEvidence:
        """Undo a resolve (a run's revert): clear `resolved_at`, log `reopened`. The level
        stays, as resolving never changed it."""
        if not reason.strip():
            raise InvalidOperation("a reason is required")
        with self._write() as now:
            piece = self._evidence(evidence_id)
            if piece.kind != "misconception" or piece.resolved_at is None:
                raise InvalidOperation(f"evidence {evidence_id} is not a resolved misconception")
            _refuse(_scanned(provenance, (Field.REASON, reason)))
            self._conn.execute(
                "UPDATE concept_evidence SET resolved_at = NULL WHERE id = ?", (evidence_id,)
            )
            self._event("evidence_id", evidence_id, EventAction.REOPENED, provenance, now, reason)
        return self._evidence(evidence_id)

    def retract_concept(self, concept_id: int, reason: str, *, provenance: Provenance) -> Concept:
        """Retract a current concept (a run's revert). Its evidence is left as it is."""
        self._retract("concepts", "concept_id", concept_id, reason, provenance)
        return self.concept(concept_id)

    def retract_domain(self, domain_id: int, reason: str, *, provenance: Provenance) -> Domain:
        """Retract a current domain (a run's revert). Its concepts are left as they are."""
        self._retract("domains", "domain_id", domain_id, reason, provenance)
        return self.domain(domain_id)

    def _retract(
        self, table: str, column: str, record_id: int, reason: str, provenance: Provenance
    ) -> None:
        if not reason.strip():
            raise InvalidOperation("a reason is required")
        with self._write() as now:
            status = RecordStatus(self._row(table, record_id)["record_status"])
            if status is not RecordStatus.CURRENT:
                raise InvalidOperation(f"{column.removesuffix('_id')} {record_id} is {status}")
            _refuse(_scanned(provenance, (Field.REASON, reason)))
            self._conn.execute(
                f"UPDATE {table} SET record_status = 'retracted' WHERE id = ?", (record_id,)
            )
            self._event(column, record_id, EventAction.RETRACTED, provenance, now, reason)

    def merge(self, old_id: int, new_id: int, *, provenance: Provenance) -> Concept:
        """Merge a duplicate: `old` → corrected by `new` (reason `duplicate`), and its evidence
        counts for `new` from now on. Both must be current; domains may differ (the head keeps
        its own). `old`'s caches stay as they were at the merge; relations are resolved on read.
        """
        if old_id == new_id:
            raise InvalidOperation("a concept can't be merged into itself")
        with self._write() as now:
            self._require_live("concepts", old_id, "concept")
            self._require_live("concepts", new_id, "concept")
            _refuse(_scanned(provenance))
            self._conn.execute(
                "UPDATE concepts SET record_status = 'corrected', corrected_by = ? WHERE id = ?",
                (new_id, old_id),
            )
            self._event("concept_id", old_id, EventAction.CORRECTED, provenance, now, _DUPLICATE)
            self._recompute(new_id)
        return self.concept(new_id)

    # --- reads ---

    def relation(self, relation_id: int) -> Relation:
        return _relation(self._row("concept_relations", relation_id))

    def resolve(self, uuid: str) -> Concept:
        """The end of the concept's `corrected_by` chain: current, unless it was retracted.

        Other systems keep a concept's `uuid` and call this after merges."""
        row = self._conn.execute("SELECT id FROM concepts WHERE uuid = ?", (uuid,)).fetchone()
        if row is None:
            raise RecordNotFound(f"no concept with uuid {uuid}")
        return self._end(row["id"])

    def concept_view(self, concept_id: int) -> ConceptView:
        """The view of the concept's head, over its whole merge tree."""
        head = self._end(concept_id)
        members = self._tree(head.id)
        rows = self._pieces(members)
        state = self._compute(rows, head.id)
        open_misconceptions = tuple(
            _evidence(r)
            for r in sorted(rows, key=lambda r: (r["said_at"], r["id"]))
            if r["kind"] == "misconception"
            and r["record_status"] == RecordStatus.CURRENT
            and r["resolved_at"] is None
        )
        found: dict[int, Concept] = {}
        for _, _, end in self._resolved("requires", members):
            if end.id != head.id and _is_current(end):
                found[end.id] = end
        prerequisites = tuple(sorted(found.values(), key=lambda c: (c.name, c.id)))
        gaps: tuple[Concept, ...] = ()
        if head.level is not None and LEVELS.index(head.level) >= _GAP_FROM:
            gaps = tuple(p for p in prerequisites if p.level in _GAP_LEVELS)
        return ConceptView(head, state.basis, open_misconceptions, prerequisites, gaps)

    def domain_named(self, name: str) -> Domain | None:
        """The current domain with this normalised name; a lookup that never creates."""
        row = self._conn.execute(
            "SELECT * FROM domains WHERE name = ? AND record_status = 'current'",
            (normalise_name(name),),
        ).fetchone()
        return None if row is None else _domain(row)

    def find_concept(self, name: str, domain_id: int) -> Concept | None:
        """What `find_or_add_concept` would find, without ever creating."""
        return self._find(normalise_name(name), domain_id)

    def tree_evidence(self, concept_id: int) -> list[ConceptEvidence]:
        """Every piece of the concept's head's merge tree, retracted ones included, in time
        order (the pieces its level is computed from)."""
        rows = self._pieces(self._tree(self._end(concept_id).id))
        return [_evidence(r) for r in sorted(rows, key=lambda r: (r["said_at"], r["id"]))]

    def evidence(self, evidence_id: int) -> ConceptEvidence:
        return self._evidence(evidence_id)

    def prerequisite_relations(self, concept_id: int) -> list[tuple[Relation, Concept]]:
        """The current `requires` relations of the head's merge tree with their current target
        heads (self-loops after a merge skipped), as `concept_view.prerequisites` reads them."""
        head = self._end(concept_id)
        found: dict[int, tuple[Relation, Concept]] = {}
        for relation, _, end in self._resolved("requires", self._tree(head.id)):
            if end.id != head.id and _is_current(end):
                found.setdefault(end.id, (relation, end))
        return sorted(found.values(), key=lambda rc: (rc[1].name, rc[1].id))

    def head(self, concept_id: int) -> Concept:
        """The end of the concept's `corrected_by` chain (as `resolve`, by id); cheap."""
        return self._end(concept_id)

    def domains(self) -> list[Domain]:
        """Every current domain, by name."""
        rows = self._conn.execute(
            "SELECT * FROM domains WHERE record_status = 'current' ORDER BY name, id"
        )
        return [_domain(r) for r in rows]

    def domain_concepts(self, domain_id: int) -> list[Concept]:
        """The domain's current concepts (merged ones live on in their heads), by id."""
        return sorted(self._siblings(domain_id), key=lambda c: c.id)

    def open_misconception_heads(self) -> list[Concept]:
        """The current heads of every concept with an open misconception, newest open
        misconception first (each head once, at its newest)."""
        rows = self._conn.execute(
            "SELECT concept_id FROM concept_evidence WHERE kind = 'misconception' "
            "AND record_status = 'current' AND resolved_at IS NULL "
            "ORDER BY recorded_at DESC, id DESC"
        ).fetchall()
        heads: dict[int, Concept] = {}
        for row in rows:
            head = self._end(row["concept_id"])
            if _is_current(head):
                heads.setdefault(head.id, head)
        return list(heads.values())

    def domain(self, domain_id: int) -> Domain:
        return _domain(self._row("domains", domain_id))

    def concept(self, concept_id: int) -> Concept:
        return _concept(self._row("concepts", concept_id))

    def evidence_of(self, concept_id: int) -> list[ConceptEvidence]:
        """Every piece of the concept, retracted ones included, in time order."""
        self._row("concepts", concept_id)
        rows = self._pieces([concept_id])
        return [_evidence(r) for r in sorted(rows, key=lambda r: (r["said_at"], r["id"]))]

    # --- helpers ---

    @contextmanager
    def _write(self) -> Iterator[datetime]:
        """One immediate transaction (or a savepoint in the caller's, with `savepoints=True`);
        database rule violations become InvalidOperation."""
        now = self._clock.now()
        try:
            with savepoint(self._conn) if self._savepoints else transaction(self._conn):
                yield now
        except sqlite3.IntegrityError as exc:
            raise InvalidOperation(f"refused by the database: {exc}") from exc

    def simulate(self, concept_id: int, extra: Sequence[Evidence]) -> LevelState:
        """The head's state over its merge tree's stored pieces plus `extra`, writing nothing
        (the study import's dry run). The extras are re-numbered here, in order, above every
        stored id, so a tie sorts them after the stored pieces, as a real write's would."""
        head = self._end(concept_id).id
        return self._compute(self._pieces(self._tree(head)), head, renumber(extra))

    def recompute_level(self, concept_id: int) -> None:
        """Recompute the head's level from its tree's pieces, inside the caller's open
        transaction (`forget` deletes a piece and recomputes in the same one)."""
        self._recompute(concept_id)

    def _recompute(self, concept_id: int) -> None:
        """Rewrite the head's caches and every tree piece's `level_after` from all the pieces of
        the concept's merge tree. Merged concepts keep the caches they had at the merge."""
        head = self._end(concept_id).id
        rows = self._pieces(self._tree(head))
        state = self._compute(rows, head)
        self._conn.execute(
            "UPDATE concepts SET level = ?, confidence = ?, last_evidence_at = ? WHERE id = ?",
            (state.level, state.confidence, state.last_evidence_at, head),
        )
        self._conn.executemany(
            "UPDATE concept_evidence SET level_after = ? WHERE id = ?",
            [(state.level_after.get(r["id"]), r["id"]) for r in rows],
        )

    def _pieces(self, concept_ids: Sequence[int]) -> list[sqlite3.Row]:
        """The pieces, each with `said_at`: the day it happened (`happened_on`), else when its
        session started, else when it was stored; never after it was stored. Levels follow that
        order, so an older session consolidated late doesn't override newer evidence (wave 2,
        A4.R6; owner, 2026-11-13), nor an old exercise imported late (study-history point 2).

        A day counts as 12:00:00Z (a month as its first day's): the same instant whoever
        recomputes, in whatever zone, and its local date is that day from UTC-12 to UTC+11."""
        marks = ", ".join("?" * len(concept_ids))
        return self._conn.execute(
            "SELECT e.*, min(coalesce(CASE length(e.happened_on) "
            "WHEN 10 THEN e.happened_on || 'T12:00:00Z' "
            "WHEN 7 THEN e.happened_on || '-01T12:00:00Z' END, "
            "s.started_at, e.recorded_at), e.recorded_at) AS said_at "
            "FROM concept_evidence e LEFT JOIN sessions s ON s.id = e.session_id "
            f"WHERE e.concept_id IN ({marks})",
            list(concept_ids),
        ).fetchall()

    @staticmethod
    def _compute(
        rows: Sequence[sqlite3.Row], head: int, extra: Sequence[Evidence] = ()
    ) -> LevelState:
        """The engine over the stored `rows` plus `extra` pieces not stored (`simulate`).
        No ORDER BY needed: the engine sorts by `Evidence.order()` (place, then id) itself."""
        by_id = {r["id"]: r for r in rows}

        def place(row: sqlite3.Row) -> tuple[str, int] | None:
            """The (recorded_at, id) of the piece a replacement chain started from. A root
            outside the tree (only corruption) counts as the piece's own place."""
            if row["takes_place_of"] is None:
                return None
            seen = {row["id"]}
            root = row
            while root["takes_place_of"] is not None:
                if root["takes_place_of"] in seen:
                    raise InvalidOperation(f"evidence v{row['id']} has a loop in its places")
                seen.add(root["takes_place_of"])
                if root["takes_place_of"] not in by_id:
                    return None
                root = by_id[root["takes_place_of"]]
            return (root["said_at"], root["id"])

        stored = [
            Evidence(
                r["id"],
                r["kind"],
                r["level"],
                r["independence"],
                r["said_at"],
                r["record_status"] == RecordStatus.CURRENT,
                place(r),
                r["kind"] == "shown" and str(r["note"] or "").startswith(TAUGHT_NOTE),
            )
            for r in rows
        ]
        try:
            return compute_level([*stored, *extra])
        except ValueError as exc:
            raise InvalidOperation(f"can't compute the level of c{head}: {exc}") from exc

    def _end(self, concept_id: int) -> Concept:
        """The end of the concept's `corrected_by` chain."""
        seen: set[int] = set()
        concept = self.concept(concept_id)
        while concept.corrected_by is not None:
            seen.add(concept.id)
            if concept.corrected_by in seen:
                raise InvalidOperation(f"concept c{concept_id} has a loop in its merges")
            concept = self.concept(concept.corrected_by)
        return concept

    def _tree(self, *heads: int) -> list[int]:
        """The heads plus every concept whose `corrected_by` chain leads to one of them."""
        marks = ", ".join("?" * len(heads))
        rows = self._conn.execute(
            f"WITH RECURSIVE tree(id) AS (SELECT id FROM concepts WHERE id IN ({marks}) "
            "UNION SELECT c.id FROM concepts c JOIN tree ON c.corrected_by = tree.id) "
            "SELECT id FROM tree",
            heads,
        )
        return [r["id"] for r in rows]

    def _resolved(
        self, kind: str, from_ids: Sequence[int]
    ) -> Iterator[tuple[Relation, Concept, Concept]]:
        """Current relations of the kind from these concepts, with both ends resolved."""
        marks = ", ".join("?" * len(from_ids))
        rows = self._conn.execute(
            "SELECT * FROM concept_relations WHERE record_status = 'current' AND kind = ? "
            f"AND from_id IN ({marks}) ORDER BY id",
            (kind, *from_ids),
        ).fetchall()
        for row in rows:
            relation = _relation(row)
            yield relation, self._end(relation.from_id), self._end(relation.to_id)

    def _siblings(self, domain_id: int) -> list[Concept]:
        rows = self._conn.execute(
            "SELECT * FROM concepts WHERE domain_id = ? AND record_status = 'current' ORDER BY id",
            (domain_id,),
        )
        return [_concept(r) for r in rows]

    def _find(self, normal: str, domain_id: int) -> Concept | None:
        """A current concept of the domain by name or alias, else a merged one's current head.
        Within each, an exact match wins over a `match_key` match, then the lowest id."""
        found = _matching(normal, self._siblings(domain_id))
        return found if found is not None else self._merged_head(normal, domain_id)

    def _merged_head(self, name: str, domain_id: int) -> Concept | None:
        """The current head of a merged concept of the domain with this name or alias."""
        rows = self._conn.execute(
            "SELECT * FROM concepts WHERE domain_id = ? AND record_status = 'corrected' "
            "ORDER BY id",
            (domain_id,),
        ).fetchall()
        merged = [_concept(r) for r in rows]
        key = match_key(name)
        exact = [m for m in merged if name == m.name or name in m.aliases]
        by_key = [m for m in merged if m not in exact and key in _keys(m)]
        for match in (*exact, *by_key):  # a match whose head is gone gives way to the next
            head = self._end(match.id)
            if _is_current(head):
                return head
        return None

    def _require_live(self, table: str, record_id: int, what: str) -> None:
        row = self._conn.execute(
            f"SELECT record_status FROM {table} WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            raise InvalidOperation(f"no {what} {record_id}")
        if row["record_status"] != RecordStatus.CURRENT:
            raise InvalidOperation(f"{what} {record_id} is {row['record_status']}")

    def _evidence(self, evidence_id: int) -> ConceptEvidence:
        return _evidence(self._row("concept_evidence", evidence_id))

    def _row(self, table: str, record_id: int) -> sqlite3.Row:
        row: sqlite3.Row | None = self._conn.execute(
            f"SELECT * FROM {table} WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            raise RecordNotFound(f"no {table} record with id {record_id}")
        return row

    def _insert(self, table: str, row: dict[str, Any], now: datetime) -> int:
        values = {"uuid": new_uuid(), **row, "recorded_at": format_instant(now)}
        columns, marks = ", ".join(values), ", ".join("?" * len(values))
        cur = self._conn.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(values.values())
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def _event(
        self,
        column: str,
        record_id: int,
        action: EventAction,
        provenance: Provenance,
        now: datetime,
        reason: str | None = None,
    ) -> None:
        self._conn.execute(
            f"INSERT INTO record_events (uuid, {column}, action, session_id, run_id, source, "
            "excerpt, reason, recorded_at, caller) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                new_uuid(),
                record_id,
                action,
                provenance.session_id,
                provenance.run_id,
                provenance.source,
                provenance.excerpt,
                reason,
                format_instant(now),
                provenance.caller,
            ),
        )


@dataclass(frozen=True)
class NamesAdded:
    aliases: tuple[str, ...]
    keywords: tuple[str, ...]
    taken: tuple[str, ...]
    too_long: tuple[str, ...]


_ADDED = "added "  # the reason of an `add_names` event: this, then a JSON object
_ADDED_KEYS = ("aliases", "keywords")


def format_added(aliases: Sequence[str], keywords: Sequence[str]) -> str:
    """An `add_names` event's reason: what it added, read back by `parse_added`."""
    lists = {"aliases": list(aliases), "keywords": list(keywords)}
    return _ADDED + json.dumps(lists, ensure_ascii=False, sort_keys=True)


def parse_added(reason: str | None) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """(aliases, keywords) from a `format_added` reason that added something; None for any
    other reason, so only a names event is ever undone as one."""
    if reason is None or not reason.startswith(_ADDED):
        return None
    try:
        value = json.loads(reason.removeprefix(_ADDED))
    except ValueError:
        return None
    if not isinstance(value, dict) or sorted(value) != list(_ADDED_KEYS):
        return None
    lists = [value[k] for k in _ADDED_KEYS]
    if not all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in lists):
        return None
    if not lists[0] and not lists[1]:
        return None
    return tuple(lists[0]), tuple(lists[1])


def merge_keywords(
    text: str | None, words: Sequence[str]
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    """`text` with the words it doesn't hold (compared without case) appended with `, `, as far
    as the keywords write limit allows: (the new text, the words added, those too long)."""
    held = {normalise_name(k) for k in (text or "").split(",") if k.strip()}
    added: list[str] = []
    too_long: list[str] = []
    for word in words:
        if normalise_name(word) in held:
            continue
        longer = f"{text}, {word}" if text else word
        if len(longer) > max_length(Field.KEYWORDS):
            too_long.append(word)
            continue
        text = longer
        held.add(normalise_name(word))
        added.append(word)
    return text, tuple(added), tuple(too_long)


_EXTRA_ID = 2**40  # above every stored id


def renumber(pieces: Sequence[Evidence]) -> list[Evidence]:
    """Pieces not stored, given ids in their order above every stored one."""
    return [replace(e, id=_EXTRA_ID + i, place=None) for i, e in enumerate(pieces)]


def happened_at(happened_on: str) -> datetime:
    """The instant a dated piece counts from, as `_pieces`' SQL gives it: 12:00:00Z of the day
    (a month: of its first day)."""
    return datetime.combine(parse_calendar(happened_on), time(12), tzinfo=UTC)


def _check_happened_on(happened_on: str | None, now: datetime) -> None:
    """A day or month, starting no later than tomorrow in UTC (today somewhere)."""
    if happened_on is None:
        return
    try:
        first_day = parse_calendar(happened_on)
    except ValueError:
        raise InvalidOperation(
            f"happened_on must be YYYY-MM-DD or YYYY-MM, got {happened_on!r}"
        ) from None
    if first_day > (now + timedelta(days=1)).date():
        raise InvalidOperation(f"happened_on {happened_on} is a date in the future")


def _keys(concept: Concept) -> set[str]:
    return {match_key(concept.name), *(match_key(a) for a in concept.aliases)}


def _matching(normal: str, concepts: Sequence[Concept]) -> Concept | None:
    """The first concept named `normal` exactly (name or alias), else the first by key."""
    for concept in concepts:
        if normal == concept.name or normal in concept.aliases:
            return concept
    key = match_key(normal)
    return next((c for c in concepts if key in _keys(c)), None)


def _valid_name(text: str, limit: int, what: str) -> str:
    normal = normalise_name(text)
    if not normal:
        raise InvalidOperation(f"a {what} name is required")
    if len(normal) > limit:
        raise InvalidOperation(f"a {what} name is at most {limit} characters")
    return normal


def _scanned(provenance: Provenance, *fields: tuple[Field, str | None]) -> list[Finding]:
    """Content findings for the given fields plus the provenance excerpt."""
    values = [*fields, (Field.EXCERPT, provenance.excerpt)]
    return [f for field, v in values if v is not None for f in scan(field, v)]


def _refuse(findings: list[Finding]) -> None:
    if findings:
        raise Refused(findings)


def _is_current(record: Concept) -> bool:
    return record.record_status is RecordStatus.CURRENT


def _instant(text: str | None) -> datetime | None:
    return parse_instant(text) if text is not None else None


def _domain(row: sqlite3.Row) -> Domain:
    return Domain(
        id=row["id"],
        uuid=row["uuid"],
        name=row["name"],
        keywords=row["keywords"],
        record_status=RecordStatus(row["record_status"]),
        corrected_by=row["corrected_by"],
        recorded_at=parse_instant(row["recorded_at"]),
    )


def _concept(row: sqlite3.Row) -> Concept:
    return Concept(
        id=row["id"],
        uuid=row["uuid"],
        name=row["name"],
        aliases=tuple(json.loads(row["aliases"])),
        domain_id=row["domain_id"],
        keywords=row["keywords"],
        level=cast(Level | None, row["level"]),
        confidence=row["confidence"],
        last_evidence_at=_instant(row["last_evidence_at"]),
        record_status=RecordStatus(row["record_status"]),
        corrected_by=row["corrected_by"],
        recorded_at=parse_instant(row["recorded_at"]),
    )


def _evidence(row: sqlite3.Row) -> ConceptEvidence:
    return ConceptEvidence(
        id=row["id"],
        uuid=row["uuid"],
        concept_id=row["concept_id"],
        kind=cast(EvidenceKind, row["kind"]),
        level=cast(Level | None, row["level"]),
        independence=cast(Independence, row["independence"]),
        writer=row["writer"],
        note=row["note"],
        resolved_at=_instant(row["resolved_at"]),
        level_after=cast(Level | None, row["level_after"]),
        session_id=row["session_id"],
        run_id=row["run_id"],
        record_status=RecordStatus(row["record_status"]),
        recorded_at=parse_instant(row["recorded_at"]),
        takes_place_of=row["takes_place_of"],
        # `in row` would test a Row's values, not its keys
        said_at=parse_instant(row["said_at"]) if "said_at" in row.keys() else None,  # noqa: SIM118
        happened_on=row["happened_on"],
    )


def _relation(row: sqlite3.Row) -> Relation:
    return Relation(
        id=row["id"],
        uuid=row["uuid"],
        from_id=row["from_id"],
        to_id=row["to_id"],
        kind=cast(RelationKind, row["kind"]),
        source=cast(RelationSource, row["source"]),
        session_id=row["session_id"],
        run_id=row["run_id"],
        record_status=RecordStatus(row["record_status"]),
        recorded_at=parse_instant(row["recorded_at"]),
    )
