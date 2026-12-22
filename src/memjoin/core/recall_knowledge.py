"""`recall` lines for concepts and domains (slice 4 cycle 12; design chunk 7 "`recall`").

Index:
- A concept hit shows its current head (merges followed), never a retracted head or one in a
  non-current domain: `c12 concept statistics: t-test · can_apply (shown, last 2026-03) ·
  1 open misconception: "thinks …"`, or `· no level`. The newest one's note shows, cut at
  `NOTE_CHARS`: from the bare count Claude mostly didn't ask for the details, and its answer
  left the belief standing (decisions 2026-12-22).
- A domain hit (current only): `domain statistics: 3 concepts · anova (c13) · …`, its current
  concepts by name, at most `DOMAIN_LIST` then `· +N`. Domains have no display id, so the ref
  is `domain <name>` (refs only feed the injection log).
Concepts have no world time: `at` never filters them.

Details (`c12`):
- Head line: current `… · level can_apply · confidence 0.67 · basis shown · last 2026-03`;
  `merged into c14` or `retracted` otherwise.
- Fields: aliases, keywords, domain; for a current concept also `requires` (current heads; a
  retracted prerequisite is left out) and `gaps`. A merged concept's relations are read on its
  head.
- Evidence, oldest first, the latest `HISTORY` pieces: a current concept's whole merge tree
  (`(from c13)` names the concept a piece was filed on), else its own pieces. Retracted
  members are no part of the tree, so their pieces show only in their own details.
Stored text is collapsed to one line; notes are quoted, as data.
"""

from collections.abc import Sequence
from datetime import datetime

from memjoin.core.errors import RecordNotFound
from memjoin.core.ids import RecordKind, display_id
from memjoin.core.knowledge import Concept, ConceptEvidence, Knowledge
from memjoin.core.memory import Memory, RecordStatus
from memjoin.core.render import clean

DOMAIN_LIST = 10
HISTORY = 20
NOTE_CHARS = 140


def index_line(kn: Knowledge, memory: Memory, kind: str, ref_id: int) -> tuple[str, str] | None:
    """(text, ref) of a concept or domain hit, or None when it isn't shown."""
    if kind == "domain":
        domain = kn.domain(ref_id)
        if domain.record_status is not RecordStatus.CURRENT:
            return None
        concepts = sorted(kn.domain_concepts(domain.id), key=lambda c: (c.name, c.id))
        parts = [f"domain {clean(domain.name)}: {_count(len(concepts), 'concept')}"]
        parts += [f"{clean(c.name)} ({_ref(c)})" for c in concepts[:DOMAIN_LIST]]
        if len(concepts) > DOMAIN_LIST:
            parts.append(f"+{len(concepts) - DOMAIN_LIST}")
        # Unique: `domains_current_name` allows one current domain per name.
        return " · ".join(parts), f"domain {clean(domain.name)}"
    head = kn.head(ref_id)
    if head.record_status is not RecordStatus.CURRENT:
        return None
    domain = kn.domain(head.domain_id)
    if domain.record_status is not RecordStatus.CURRENT:
        return None
    view = kn.concept_view(head.id)
    text = f"{_ref(head)} concept {clean(domain.name)}: {clean(head.name)}"
    if head.level is None:
        text += " · no level"
    else:
        detail = [*([view.basis] if view.basis else []), *_last(memory, head.last_evidence_at)]
        text += f" · {head.level} ({', '.join(detail)})"
    if view.misconceptions:
        held = view.misconceptions
        newest = clean(held[-1].note)  # in the order they were said
        if len(newest) > NOTE_CHARS:
            newest = newest[: NOTE_CHARS - 1] + "…"
        text += f" · {_count(len(held), 'open misconception')}{', newest' if held[1:] else ''}"
        text += f': "{newest}"'
    return text, _ref(head)


def concept_details(kn: Knowledge, memory: Memory, concept_id: int) -> list[str] | None:
    """The head line, the fields line and the evidence lines; None for an unknown id."""
    try:
        concept = kn.concept(concept_id)
    except RecordNotFound:
        return None
    domain = kn.domain(concept.domain_id)
    fields = []
    if concept.aliases:
        fields.append("aliases " + ", ".join(clean(a) for a in concept.aliases))
    if concept.keywords:
        fields.append(f"keywords: {clean(concept.keywords)}")
    fields.append(f"domain {clean(domain.name)}")
    name = clean(concept.name)
    if concept.corrected_by is not None:
        merged_into = display_id(RecordKind.CONCEPT, concept.corrected_by)
        head = f"{_ref(concept)} concept merged into {merged_into}: {name}"
        pieces = kn.evidence_of(concept.id)
    elif concept.record_status is not RecordStatus.CURRENT:
        head = f"{_ref(concept)} concept {concept.record_status}: {name}"
        pieces = kn.evidence_of(concept.id)
    else:
        view = kn.concept_view(concept.id)
        head = f"{_ref(concept)} concept {clean(domain.name)}: {name}"
        if concept.level is None:
            head += " · no level"
        else:
            head += f" · level {concept.level} · confidence {concept.confidence or 0:.2f}"
            if view.basis:
                head += f" · basis {view.basis}"
            head += "".join(f" · {x}" for x in _last(memory, concept.last_evidence_at))
        links = kn.prerequisite_relations(concept.id)
        if links:
            fields.append(
                "requires: "
                + ", ".join(
                    f"{_ref(c)} ({display_id(RecordKind.RELATION, r.id)})" for r, c in links
                )
            )
        if view.gaps:
            fields.append("gaps: " + ", ".join(_ref(c) for c in view.gaps))
        pieces = kn.tree_evidence(concept.id)
    fields.append(f"uuid {concept.uuid}")
    return [head, "  " + " · ".join(fields), *_history(memory, concept.id, pieces)]


def _history(memory: Memory, concept_id: int, pieces: Sequence[ConceptEvidence]) -> list[str]:
    lines = []
    if len(pieces) > HISTORY:
        lines.append(f"  … +{_count(len(pieces) - HISTORY, 'earlier piece')}")
    for p in pieces[-HISTORY:]:
        text = f"  {_v(p.id)} {_piece(memory, p)}"
        if p.concept_id != concept_id:
            text += f" (from {display_id(RecordKind.CONCEPT, p.concept_id)})"
        lines.append(text)
    return lines


def evidence_details(kn: Knowledge, memory: Memory, evidence_id: int) -> list[str] | None:
    """`v41 evidence of c12 t-test: <the piece>`; None for an unknown id."""
    try:
        piece = kn.evidence(evidence_id)
    except RecordNotFound:
        return None
    concept = kn.concept(piece.concept_id)
    head = f"{_v(piece.id)} evidence of {_ref(concept)} {clean(concept.name)}"
    return [
        f"{head}: {_piece(memory, piece)}",
        f"  uuid {piece.uuid}",
    ]


def relation_details(kn: Knowledge, relation_id: int) -> list[str] | None:
    """`l7 relation: t-test requires std dev (c12 → c3) · model`, ends read on their heads;
    `· retracted` when it no longer counts. None for an unknown id."""
    try:
        relation = kn.relation(relation_id)
    except RecordNotFound:
        return None
    start, end = kn.head(relation.from_id), kn.head(relation.to_id)
    text = (
        f"{display_id(RecordKind.RELATION, relation.id)} relation: {clean(start.name)} "
        f"{relation.kind.replace('_', ' ')} {clean(end.name)} ({_ref(start)} → {_ref(end)})"
        f" · {relation.source}"
    )
    if relation.record_status is not RecordStatus.CURRENT:
        text += f" · {relation.record_status}"
    return [text, f"  uuid {relation.uuid}"]


def _piece(memory: Memory, p: ConceptEvidence) -> str:
    text = f"{memory.local_day(p.when).isoformat()} {p.kind}"
    if p.level is not None:
        text += f" {p.level}"
    text += f" · {p.independence} · {p.writer}"
    if p.session_id is not None:
        text += f" · s{p.session_id}"
    if p.run_id is not None:
        text += f" · r{p.run_id}"
    if p.level_after is not None:
        text += f" → {p.level_after}"
    text += f': "{clean(p.note)}"'
    if p.takes_place_of is not None:  # replays at that piece's place (pieces list in write order)
        text += f" · in place of {_v(p.takes_place_of)}"
    if p.record_status is not RecordStatus.CURRENT:
        text += f" ({p.record_status})"
    elif p.kind == "misconception":
        resolved = p.resolved_at
        text += " (open)" if resolved is None else f" (resolved {_day(memory, resolved)})"
    return text


def _v(evidence_id: int) -> str:
    return display_id(RecordKind.EVIDENCE, evidence_id)


def _last(memory: Memory, at: datetime | None) -> list[str]:
    return [] if at is None else [f"last {memory.local_day(at).isoformat()[:7]}"]


def _day(memory: Memory, at: datetime) -> str:
    return memory.local_day(at).isoformat()


def _ref(concept: Concept) -> str:
    return display_id(RecordKind.CONCEPT, concept.id)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")
