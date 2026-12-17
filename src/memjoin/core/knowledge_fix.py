"""`fix` on concepts, evidence and relations (slice 4 cycle 14; design chunk 3 "Corrections by
the user"). Nothing is deleted; every answer names what changed and the level before → after.

- `c12` + a level: the user says how well they know it. That enters as `said` evidence
  (writer `main`, source `stated`, the reason as its note), so the level engine applies the
  design's rule: upward raises and shows `(said)`, downward drops at once. Only a current
  concept: a merged one names its head, a retracted one is refused.
- `v41` retract: the piece is ignored from now on and the level recomputed on its head.
- `v41` + a level: memjoin misread the piece. A `said` piece at the new level goes on the
  head, then the old one is retracted with `<reason> · replaced by v46`, in one transaction.
  A misconception has no level, so it can only be retracted.
- `l7` retract: the relation no longer counts; levels never depend on relations.
- `c5` merge `c9`: c5 duplicates c9 (`Knowledge.merge`; the event's reason is always
  `duplicate`). There is no unmerge yet, so the runs that made either concept can't be
  reverted afterwards (2026-12-09).
- Level text is matched after trimming and casefolding (`Can_Apply` is `can_apply`).
"""

import sqlite3
from dataclasses import dataclass

from memjoin.core.clock import Clock
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.ids import RecordKind, display_id, parse_display_id
from memjoin.core.knowledge import Concept, Knowledge
from memjoin.core.levels import LEVELS, Level
from memjoin.core.memory import Provenance, RecordStatus, Source

WRITER = "main"  # evidence the user states in chat; consolidation writes `consolidator`
REASON_MAX = 200  # the note and reason column caps
_NOT_A_CONCEPT = "text: the concept it duplicates, like c12"


@dataclass(frozen=True)
class FixResult:
    text: str
    refs: tuple[str, ...]


def state_level(
    conn: sqlite3.Connection,
    clock: Clock,
    concept_id: int,
    level: str,
    reason: str,
    *,
    session_id: int | None,
    caller: str | None = None,
) -> FixResult:
    wanted, why = _level(level), _reason(reason)
    kn = Knowledge(conn, clock)
    concept = kn.concept(concept_id)
    if concept.corrected_by is not None:
        head = display_id(RecordKind.CONCEPT, concept.corrected_by)
        raise InvalidOperation(f"{_c(concept)} is merged into {head}; use that id")
    if concept.record_status is not RecordStatus.CURRENT:
        raise InvalidOperation(f"{_c(concept)} is {concept.record_status}")
    before = concept.level
    piece = kn.add_evidence(
        concept.id,
        "said",
        wanted,
        note=why,
        writer=caller or WRITER,
        provenance=_stated(session_id, caller),
    )
    after = kn.concept(concept.id).level
    v = _v(piece.id)
    text = f"{_c(concept)} {concept.name}: said {wanted} ({v}) · {_change(before, after)}"
    return FixResult(text, (_c(concept), v))


def retract_evidence(
    conn: sqlite3.Connection,
    clock: Clock,
    evidence_id: int,
    reason: str,
    *,
    session_id: int | None,
    caller: str | None = None,
) -> FixResult:
    why = _reason(reason)
    kn = Knowledge(conn, clock)
    piece = kn.evidence(evidence_id)
    before = kn.head(piece.concept_id).level
    kn.retract_evidence(evidence_id, why, provenance=_stated(session_id, caller))
    head = kn.head(piece.concept_id)
    text = f"retracted {_v(evidence_id)} · {_c(head)} {_change(before, head.level)}"
    return FixResult(text, (_v(evidence_id), _c(head)))


def correct_evidence(
    conn: sqlite3.Connection,
    clock: Clock,
    evidence_id: int,
    level: str,
    reason: str,
    *,
    session_id: int | None,
    caller: str | None = None,
) -> FixResult:
    wanted, why = _level(level), _reason(reason)
    kn = Knowledge(conn, clock)
    piece = kn.evidence(evidence_id)
    if piece.kind == "misconception":
        raise InvalidOperation("a misconception has no level to correct; retract it instead")
    if piece.record_status is not RecordStatus.CURRENT:
        raise InvalidOperation(f"{_v(evidence_id)} is {piece.record_status}")
    head = kn.head(piece.concept_id)
    if head.record_status is not RecordStatus.CURRENT:
        raise InvalidOperation(f"{_c(head)} is {head.record_status}")
    before = head.level
    prov = _stated(session_id, caller)
    # The replacement counts where the old piece stood: later evidence still stands (owner,
    # 2026-11-04). A statement about the current level is `state_level` (stamped now).
    new = kn.replace_evidence(
        evidence_id,
        wanted,
        note=why,
        writer=caller or WRITER,
        provenance=prov,
        reason=lambda new_id: _replaced(why, _v(new_id)),
    )
    after = kn.concept(head.id).level
    text = (
        f"corrected {_v(evidence_id)} → {_v(new.id)} (said {wanted}) · "
        f"{_c(head)} {_change(before, after)}"
    )
    return FixResult(text, (_v(evidence_id), _v(new.id), _c(head)))


def retract_relation(
    conn: sqlite3.Connection,
    clock: Clock,
    relation_id: int,
    reason: str,
    *,
    session_id: int | None,
    caller: str | None = None,
) -> FixResult:
    why = _reason(reason)
    kn = Knowledge(conn, clock)
    relation = kn.retract_relation(relation_id, why, provenance=_stated(session_id, caller))
    start, end = kn.head(relation.from_id), kn.head(relation.to_id)
    kind = relation.kind.replace("_", " ")
    ref = display_id(RecordKind.RELATION, relation_id)
    return FixResult(f"retracted {ref} ({start.name} {kind} {end.name})", (ref,))


def merge_concepts(
    conn: sqlite3.Connection,
    clock: Clock,
    concept_id: int,
    into: str,
    *,
    session_id: int | None,
    caller: str | None = None,
) -> FixResult:
    """The user says `concept_id` duplicates `into` (a display id, `c7`). Refusals come in a
    fixed order: the text, the same concept, then the old side, then the target."""
    try:
        kind, head_id = parse_display_id(into.strip())
    except ValueError:
        raise InvalidOperation(_NOT_A_CONCEPT) from None
    if kind is not RecordKind.CONCEPT:
        raise InvalidOperation(_NOT_A_CONCEPT)
    if head_id == concept_id:
        raise InvalidOperation("a concept can't be merged into itself")
    kn = Knowledge(conn, clock)
    old = _mergeable(kn, concept_id, merged="{ref} is merged into {head} already")
    head = _mergeable(kn, head_id, merged="{ref} is merged into {head}; use that id")
    before = head.level
    kn.merge(old.id, head.id, provenance=_stated(session_id, caller))
    after = kn.concept(head.id).level
    text = f"merged {_c(old)} {old.name} into {_c(head)} {head.name} · {_change(before, after)}"
    return FixResult(text, (_c(old), _c(head)))


def _mergeable(kn: Knowledge, concept_id: int, *, merged: str) -> Concept:
    """A current concept, else the refusal: not found, merged (`merged`'s words), retracted."""
    ref = display_id(RecordKind.CONCEPT, concept_id)
    try:
        concept = kn.concept(concept_id)
    except RecordNotFound:
        raise InvalidOperation(f"{ref} not found") from None
    if concept.corrected_by is not None:
        head = display_id(RecordKind.CONCEPT, concept.corrected_by)
        raise InvalidOperation(merged.format(ref=ref, head=head))
    if concept.record_status is not RecordStatus.CURRENT:
        raise InvalidOperation(f"{ref} is {concept.record_status}")
    return concept


def _level(text: str) -> Level:
    normal = text.strip().casefold()
    for level in LEVELS:
        if level == normal:
            return level
    raise InvalidOperation(f"unknown level; use one of {', '.join(LEVELS)}")


def _reason(text: str) -> str:
    if not text.strip():
        raise InvalidOperation("a reason is required")
    if len(text.strip()) > REASON_MAX:
        raise InvalidOperation(f"a reason is at most {REASON_MAX} characters")
    return text.strip()


def _replaced(why: str, new_ref: str) -> str:
    """The old piece's retraction reason, cut to fit; the full reason is the new piece's note."""
    suffix = f" · replaced by {new_ref}"
    return why[: REASON_MAX - len(suffix)].rstrip() + suffix


def _stated(session_id: int | None, caller: str | None = None) -> Provenance:
    return Provenance(Source.STATED, session_id=session_id, caller=caller)


def _change(before: Level | None, after: Level | None) -> str:
    if before == after:
        return f"level {before or 'no level'} unchanged"
    return f"level {before or 'no level'} → {after or 'no level'}"


def _c(concept: Concept) -> str:
    return display_id(RecordKind.CONCEPT, concept.id)


def _v(evidence_id: int) -> str:
    return display_id(RecordKind.EVIDENCE, evidence_id)
