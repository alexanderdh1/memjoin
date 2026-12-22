"""`get_learner_context(topic)` (design chunk 7): the learning part of the push on demand,
with more room. Read-only; the MCP tool logs what it returns.

- Concept and domain hits as the push (`knowledge_lines`; the push's thresholds, but not its
  careful short-term rule or relative cut), always with misconceptions, gaps and
  `learn[domain]` lines: it works in build mode too, so "how did you build this?" can be
  answered at the right level. Nothing is dropped as seen (a pull).
- Every concept hit also gets its newest `NOTES` evidence notes, one line each
  (`evidence (concept c1): shown understands · hinted · 2026-11-04: "…" (v1)`), once per
  concept even when a domain hit listed it first. The notes come after all other lines, so a
  tight budget drops them before any level; a domain hit adds none for its listed concepts.
- Lines: the header; `mode: build …` only in build mode (the project of `cwd`, else global);
  `learn: …` with the global settings, the check-question default shown as `(default)`; then
  per hit its item, the domain's `learn[…]` line joined to the domain's first item so a cut
  never orphans it; `no known concepts match` when no hit is visible (the topic is never
  echoed, as in recall).
- Budget 50 to 1,000 tokens (default 300): whole items are cut from the end with
  `… +N more (recall)` (N counts items); refs are the shown concepts and facts only.
"""

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import tzinfo

from memjoin.core.card import BUILD_NOTE
from memjoin.core.clock import Clock
from memjoin.core.knowledge import Concept, Knowledge
from memjoin.core.knowledge_lines import KnowledgeLines, Line, global_learning
from memjoin.core.learning import learning_settings
from memjoin.core.memory import Memory
from memjoin.core.query import build_query
from memjoin.core.records import State
from memjoin.core.render import project_here
from memjoin.core.search import MAX_LIMIT, make_search
from memjoin.core.tokens import HeuristicTokenCounter, TokenCounter

HEADER = "memjoin · learner context"
NO_MATCH = "no known concepts match"
NOTES = 2  # a concept hit's newest evidence notes (cycle 17b: what was seen, not just a level)
MIN_TOKENS = 50
MAX_TOKENS = 1000
_COUNTER = HeuristicTokenCounter()


@dataclass(frozen=True)
class LearnerContext:
    text: str
    tokens: int
    refs: tuple[str, ...]
    truncated: bool


def learner_context(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    *,
    topic: str,
    languages: Sequence[str] = ("en",),
    cwd: str | None = None,
    max_tokens: int = 300,
    counter: TokenCounter = _COUNTER,
) -> LearnerContext:
    if not MIN_TOKENS <= max_tokens <= MAX_TOKENS:
        raise ValueError(f"max_tokens must be {MIN_TOKENS} to {MAX_TOKENS}, got {max_tokens}")
    memory = Memory(conn, clock, zone)
    lines = KnowledgeLines(memory, Knowledge(conn, clock))
    hits = make_search(conn).search(
        build_query(topic, languages, short=True, forms=True),  # asked on purpose, as recall
        kinds={"concept", "domain"},
        limit=MAX_LIMIT,
    )
    records = [r for hit in hits if (r := lines.record(hit)) is not None]
    domains = {r.domain_id if isinstance(r, Concept) else r.id for r in records}
    settings = learning_settings(memory, domain_ids=domains, project_id=_project(memory, cwd))

    items: list[Line] = []
    if settings.mode.mode == "build":
        where = " in this project" if settings.mode.scope == "project" else ""
        items.append(Line(f"mode: build{where} ({BUILD_NOTE})", ()))
    learn = global_learning(settings, show_default=True)
    if learn:
        text = "learn: " + " · ".join(t for t, _ in learn)
        items.append(Line(text, tuple(r for _, r in learn if r)))
    used: set[str] = set()
    taught: set[int] = set()
    noted: set[int] = set()
    notes: list[Line] = []  # after every item, so a tight budget drops notes before levels
    found = False
    for record in records:
        if isinstance(record, Concept) and record.id not in noted:
            noted.add(record.id)
            notes += lines.note_lines(record, NOTES)  # also when a domain hit listed it first
        new = lines.items(record, used, learn=True)
        domain = record.domain_id if isinstance(record, Concept) else record.id
        if domain not in taught:
            extra = lines.learn_items(domain, settings, used)
            if extra:
                taught.add(domain)
                if new:
                    last = new[-1]
                    new[-1] = Line(f"{last.text}\n{extra[0].text}", (*last.refs, *extra[0].refs))
                else:  # a domain with no levelled concept: its exceptions alone (A5.6)
                    new = extra
        for item in new:
            used.update(item.refs)
        found = found or bool(new)
        items += new
    if not found:
        items.append(Line(NO_MATCH, ()))
    return _fit(items + notes, max_tokens, counter)


def _project(memory: Memory, cwd: str | None) -> int | None:
    episodes = memory.episodes(states=frozenset({State.CURRENT, State.CHECK}))
    here = project_here(episodes, cwd, memory.places())
    if here is None or any(e.sensitive for e in memory.episode_context(here.id)):
        return None
    return here.id


def _fit(items: list[Line], budget: int, counter: TokenCounter) -> LearnerContext:
    def render(keep: int) -> str:
        out = [HEADER, *(item.text for item in items[:keep])]
        if keep < len(items):
            out.append(f"… +{len(items) - keep} more (recall)")
        return "\n".join(out)

    keep = len(items)
    while keep > 0 and counter.count(render(keep)) > budget:
        keep -= 1
    text = render(keep)
    refs = tuple(dict.fromkeys(r for item in items[:keep] for r in item.refs))
    return LearnerContext(text, counter.count(text), refs, keep < len(items))
