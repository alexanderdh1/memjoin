"""Concept and domain lines for injected text: the push (cycle 11) and `get_learner_context`
(cycle 13) show what the user knows the same way.

- A visible concept is the current head (merges followed) in a current domain, with a level
  (a relation-made concept carries no information); a visible domain is current.
- Ids read `concept c12` (a bare `c1` read as the CEFR level C1 in a real session).
- A concept is one item: `statistics: t-test can_apply (concept c12, shown, last 2026-03)`,
  then with `learn` its open misconceptions and prerequisite gaps. A domain is one item with up to
  `DOMAIN_CONCEPTS` of its concepts (newest evidence, then level, then id) plus, with `learn`,
  every other concept of it with an open misconception. A concept in `used` is not expanded
  again, so its ref always means level, misconceptions and gaps together (but for a late text's
  item too long for its budget, which `push.named_push` cuts).
- `learn[domain]: …`: the domain's learning exceptions (`depth detailed (f40; global short)`)
  and notes not in `used`.
"""

from collections.abc import Collection
from dataclasses import dataclass

from memjoin.core.ids import RecordKind, display_id
from memjoin.core.knowledge import Concept, ConceptEvidence, ConceptView, Domain, Knowledge
from memjoin.core.learning import LearningSettings, Setting
from memjoin.core.levels import LEVELS
from memjoin.core.memory import Memory, RecordStatus
from memjoin.core.render import clean, fact_text, ref
from memjoin.core.search import Hit

DOMAIN_CONCEPTS = 6  # a domain hit's concepts (design chunk 7)


@dataclass(frozen=True)
class Line:
    text: str  # may hold several rows, the one that matters most first
    refs: tuple[str, ...]
    whole: bool = True  # False: rows were cut from the end (`push._fit`)


class KnowledgeLines:
    def __init__(self, memory: Memory, knowledge: Knowledge) -> None:
        self._memory = memory
        self._knowledge = knowledge
        self.domains = {d.id: d for d in knowledge.domains()}

    def record(self, hit: Hit) -> Concept | Domain | None:
        """The visible record behind a concept or domain hit, else None."""
        if hit.kind == "domain":
            return self.domains.get(hit.ref_id)
        if hit.kind != "concept":
            return None
        head = self._knowledge.head(hit.ref_id)
        visible = head.record_status is RecordStatus.CURRENT and head.level is not None
        return head if visible and head.domain_id in self.domains else None

    def concepts(self) -> list[Concept]:
        """Every visible concept: the current ones with a level, of the current domains (what
        `record` lets through), by domain name, then id."""
        kn = self._knowledge
        return [c for d in self.domains for c in kn.domain_concepts(d) if c.level is not None]

    def items(
        self, record: Concept | Domain, used: set[str], learn: bool, *, newest_note: bool = False
    ) -> list[Line]:
        """`newest_note`: a concept hit (not a domain's list) also shows its newest note, as
        its own line right after the item, so a tight budget drops the note and keeps the
        level. The note comes once: skipped when already shown, shown alone when the concept
        was (by a domain's list or an earlier prompt)."""
        notes = []
        if newest_note and isinstance(record, Concept):
            notes = [n for n in self._push_notes(record) if not set(n.refs) & used]
        kn = self._knowledge
        if isinstance(record, Concept):
            views = [] if concept_ref(record) in used else [kn.concept_view(record.id)]
            domain = self.domains[record.domain_id]
        else:
            domain = record
            leveled = [c for c in kn.domain_concepts(record.id) if c.level is not None]
            leveled.sort(key=_recent)
            fresh = [c for c in leveled if concept_ref(c) not in used]
            all_views = [kn.concept_view(c.id) for c in fresh]
            views = all_views[:DOMAIN_CONCEPTS]
            views += [v for v in all_views[DOMAIN_CONCEPTS:] if learn and v.misconceptions]
        if not views:
            return notes
        parts = [self._concept_text(v) for v in views]
        rows = [f"{clean(domain.name)}: {' · '.join(parts)}"]
        if learn:
            for v in views:
                rows += [
                    f"misconception (open): {clean(m.note)} ({concept_label(v.concept)})"
                    for m in v.misconceptions
                ]
            for v in views:
                rows += [
                    f"gap: {clean(v.concept.name)} needs {clean(g.name)} {g.level}"
                    f" ({concept_label(g)})"
                    for g in v.gaps
                ]
        return [Line("\n".join(rows), tuple(concept_ref(v.concept) for v in views)), *notes]

    def _push_notes(self, concept: Concept) -> list[Line]:
        """The newest note; when that is the user's own word (`said`), the newest piece of
        shown work comes first, so a tight budget keeps what was seen and cuts the claim
        (the level line already marks it `said`; cycle 17e)."""
        pieces = self._level_pieces(concept)
        if not pieces:
            return []
        newest = pieces[-1]
        shown = [p for p in pieces if p.kind == "shown"][-1:] if newest.kind == "said" else []
        return [self._note_line(concept, p) for p in [*shown, newest]]

    def _level_pieces(self, concept: Concept) -> list[ConceptEvidence]:
        return [
            p
            for p in self._knowledge.tree_evidence(concept.id)
            if p.record_status is RecordStatus.CURRENT and p.level is not None
        ]

    def _note_line(self, concept: Concept, piece: ConceptEvidence) -> Line:
        eid = display_id(RecordKind.EVIDENCE, piece.id)
        return Line(self._note_text(concept, piece), (eid,))

    def note_lines(self, concept: Concept, count: int) -> list[Line]:
        """The concept tree's newest `count` current pieces that point to a level, newest
        first, one line each (misconceptions have their own lines)."""
        pieces = self._level_pieces(concept)
        return [self._note_line(concept, p) for p in pieces[-count:][::-1]]

    def _note_text(self, concept: Concept, piece: ConceptEvidence) -> str:
        day = self._memory.local_day(piece.when).isoformat()
        v = display_id(RecordKind.EVIDENCE, piece.id)
        return (
            f"evidence ({concept_label(concept)}): {piece.kind} {piece.level} · "
            f'{piece.independence} · {day}: "{clean(piece.note)}" ({v})'
        )

    def learn_items(self, domain: int, settings: LearningSettings, used: set[str]) -> list[Line]:
        """The domain's learning exceptions and notes not in `used`."""
        globals_ = {s.key: s.value for s in settings.settings if s.origin != "default"}
        parts: list[tuple[str, str]] = []
        for s in settings.exceptions.get(domain, ()):
            r = f"f{s.fact_id}"
            if r in used:
                continue
            glob = f"; global {clean(globals_[s.key])}" if s.key in globals_ else ""
            parts.append((f"{setting_name(s)} {clean(s.value)} ({r}{glob})", r))
        for f in settings.domain_notes.get(domain, ()):
            if ref(f) not in used:
                parts.append((fact_text(f), ref(f)))
        if not parts:
            return []
        name = clean(self.domains[domain].name)
        text = f"learn[{name}]: " + " · ".join(p for p, _ in parts)
        return [Line(text, tuple(r for _, r in parts))]

    def _concept_text(self, view: ConceptView) -> str:
        c = view.concept
        detail = [concept_label(c), *([view.basis] if view.basis else [])]
        if c.last_evidence_at is not None:
            detail.append(f"last {self._memory.local_day(c.last_evidence_at).isoformat()[:7]}")
        return f"{clean(c.name)} {c.level} ({', '.join(detail)})"


def global_learning(
    settings: LearningSettings, *, skip: Collection[int] = (), show_default: bool
) -> list[tuple[str, str]]:
    """(text, ref) per global setting (key order: `order example_first (f1)`, a value from
    several domains as `(several domains)`, the default as `(default)` when shown), then
    the unkeyed notes. Facts in `skip` are left out (the card shows `check?` ones there)."""
    out = []
    for s in settings.settings:
        if s.fact_id in skip or (s.origin == "default" and not show_default):
            continue
        where = display_id(RecordKind.FACT, s.fact_id) if s.fact_id is not None else ""
        label = where or ("default" if s.origin == "default" else "several domains")
        out.append((f"{setting_name(s)} {clean(s.value)} ({label})", where))
    out += [(fact_text(f), ref(f)) for f in settings.notes if f.id not in skip]
    return out


def setting_name(setting: Setting) -> str:
    """`learning.check_questions` -> `check questions`."""
    return setting.key.removeprefix("learning.").replace("_", " ")


def concept_label(concept: Concept) -> str:
    """`concept c12` in injected text, so an id can't read as a level (CEFR C1)."""
    return f"concept {concept_ref(concept)}"


def concept_ref(concept: Concept) -> str:
    return display_id(RecordKind.CONCEPT, concept.id)


def _recent(concept: Concept) -> tuple[float, int, int]:
    """Newest evidence first, then the higher level, then the older concept."""
    at = concept.last_evidence_at
    level = LEVELS.index(concept.level) if concept.level is not None else -1
    return (-(at.timestamp() if at else 0.0), -level, concept.id)
