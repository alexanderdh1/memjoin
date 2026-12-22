"""The per-prompt push: the few visible records that match a prompt (design chunk 7,
"Per-prompt injection"). Pure: it reads, never writes; the hook logs what it injects.

Rules:
- Search returns candidates (facts, episodes, people; sessions are recall-only), up to 100,
  because the index also holds records nobody may see. Visibility is applied afterwards.
- Visible: `current` records in state current, `check?` or upcoming; never sensitive or inside
  a sensitive episode; facts only from confidence 0.6 (an observed fact stays hidden until
  it is seen in another session or confirmed, as on the card). Unlike the card, `interest`
  and `other` facts and other projects' records may be pushed: matching the prompt is the
  reason to show them.
- Nothing in `seen` (what the card and earlier prompts showed since the last card) is shown
  again, and every record appears at most once.
- A hit expands: a fact to its line; an episode to its title plus up to 5 of its current facts
  and 3 of its people (an episode already seen shows those as lines of their own); a person
  to name, role and episode.
- Order: records in the current project first (the card's `project_here`), then the search
  score plus a small confidence boost (`CONFIDENCE_BOOST` x confidence: enough to reorder
  neighbours, not to lift a weak match over a clear one). Episodes and people have no
  confidence and count as 1.0. Recency is left for later (slice 4 brings evidence dates).
- Budget: 50 to 400 tokens, header and the `… +N more (recall)` line included. Items are kept
  in order while they fit.
- Data only: stored text is collapsed to one line, keywords are never shown.

Knowledge (slice 4 cycle 11; only with `knowledge`, which `prompt_push` passes):
- Domain and concept hits too. A concept counts as its current head in a current domain, and
  only with a level. A concept hit is one item: `statistics: t-test can_apply (concept c12,
  shown, last 2026-03)`, then in learn mode its open misconceptions and prerequisite gaps,
  then (in every mode) its newest evidence note as a line of its own (cycle 17c). A domain
  hit is one item with up to `DOMAIN_CONCEPTS` of its concepts (newest evidence, then level,
  then id) plus, in learn mode, every other concept of it with an open misconception.
- A concept shown once (`cN` in `seen` or earlier in the call) is not expanded again, so its
  ref always means level, misconceptions and gaps together; an item is kept or cut whole.
- Learn mode: after the first hit of a domain, `learn[domain]: …` with the domain's learning
  exceptions (`depth detailed (f40; global short)`) and notes not shown yet.
- Build mode (one mode per prompt: the project's, else the global one; modes have no domain):
  no misconceptions, gaps, `learn[…]` lines or `learning` fact hits; levels and other facts
  still show.

Named in a text (`named_push`; 2026-12-21, first for text that comes after the look-up and is
never searched; `core.late` says which texts, and with which limits):
- Concepts only, and no search: every visible concept is tried by its name and each alias,
  word for word (`query.ordered_words`: stopwords and numbers are words, a line end or
  punctuation breaks a phrase, a plural and its singular are one word). A name that tells
  nothing (`Go`, `to do`) never counts.
- The longest name wins: a match inside a longer one doesn't count (`unit testing` is not
  `testing` too). A concept counts once, by whichever of its names.
- `line_words`: a name of one word counts only in a short line and on its own
  (`query.lone_places`). `often`: a name in no title counts only when it is said so many times.
- A text that names more than `over` concepts (`MAX_NAMED`) is a listing and shows nothing,
  whatever `seen` holds.
- Order: those named in `titles`, then most mentions, then first in the text, then id. `most`
  keeps the first so many, before `seen` is taken out, so a text read again brings nothing
  further down. Lines, `seen` and modes (the project's in its folder) as above.
- In look-up mode the user's own prompt goes through it too (2026-12-22): Claude looks up the
  first topic and mostly not one named later in the talk. No `line_words` there: the words are
  the user's own, so an everyday name counts anywhere. Pasted blocks don't count, a prompt over
  `MAX_PROMPT` shows nothing, and initials in capitals (`SRP`) are a name (`query.short_form`).
- An item too long for the small budget all by itself would never show, and its note alone says
  nothing: it keeps as many rows as fit (the level is the first), and `… +N more` counts it.
"""

import sqlite3
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from datetime import date, tzinfo

from memjoin.core.clock import Clock
from memjoin.core.injections import seen_refs
from memjoin.core.knowledge import Concept, Domain, Knowledge
from memjoin.core.knowledge_lines import KnowledgeLines, Line, concept_ref
from memjoin.core.learning import MODE_KEY, LearningSettings, learning_settings
from memjoin.core.memory import (
    MIN_CONFIDENCE,
    Category,
    Episode,
    Fact,
    Memory,
    Person,
)
from memjoin.core.modes import MODE_REFUSED_LINE
from memjoin.core.query import (
    Query,
    build_query,
    capitals,
    lone_places,
    name_words,
    ordered_words,
    short_form,
)
from memjoin.core.records import State
from memjoin.core.render import (
    check_text,
    clean,
    episode_text,
    fact_text,
    project_here,
    ref,
    stored,
    upcoming_text,
)
from memjoin.core.search import MAX_LIMIT, Hit, Kind, Search, make_search
from memjoin.core.sessions import is_hand_back
from memjoin.core.tasks import refused_end_notice, started_notices
from memjoin.core.tokens import HeuristicTokenCounter, TokenCounter, truncate
from memjoin.core.transcripts import PASTED

HEADER = "memjoin · relevant"
MIN_BUDGET = 50
MAX_BUDGET = 400
CANDIDATES = MAX_LIMIT  # as many as search gives: hidden records are in the index too
EPISODE_FACTS = 5
EPISODE_PEOPLE = 3
Record = Fact | Episode | Person | Concept | Domain
_COUNTER = HeuristicTokenCounter()  # stateless
CONFIDENCE_BOOST = 0.005  # RRF scores are about 0.016 to 0.033
MIN_STRENGTH = 0.5  # of the best visible hit's raw score, per index (eval, 2026-12-02)
_SHOWN = frozenset({State.CURRENT, State.CHECK, State.UPCOMING})
# What the user knows of the concepts a late text names (look-up trial, bench point 8.1: a
# topic that comes from a tool's result, not the prompt, was never looked up).
NAMED_HEADER = "memjoin · named in this result"
# Look-up mode, for a topic the user's own prompt names: Claude looks up the first one and
# mostly not those in the middle of a lesson (decisions 2026-12-22).
NAMED_IN_PROMPT = "memjoin · named in this prompt"
MAX_PROMPT = 3_000  # characters without what was pasted; a longer one is no question
NAMED_BUDGET = 200
MAX_NAMED = 4  # a tool's result that names more is a listing or a page, not a topic


@dataclass(frozen=True)
class Push:
    text: str  # "" = inject nothing
    tokens: int
    refs: tuple[str, ...]  # every record shown
    truncated: bool


EMPTY = Push("", 0, (), False)


_Item = Line


def build_push(
    memory: Memory,
    search: Search,
    query: Query,
    *,
    cwd: str | None,
    seen: Collection[str],
    budget: int = MAX_BUDGET,
    counter: TokenCounter = _COUNTER,
    knowledge: Knowledge | None = None,
) -> Push:
    """What to inject for a prompt; `EMPTY` when nothing clearly matches."""
    if not MIN_BUDGET <= budget <= MAX_BUDGET:
        raise ValueError(f"budget must be {MIN_BUDGET} to {MAX_BUDGET} tokens, got {budget}")
    kinds: set[Kind] = {"fact", "episode", "person"}
    if knowledge is not None:
        kinds |= {"domain", "concept"}
    hits = search.search(query, kinds=kinds, limit=CANDIDATES)
    if not hits:
        return EMPTY
    view = _Visible(memory, knowledge)
    here = _here(memory, view, cwd)
    ranked = view.ranked(_strong(hits, view), here)
    domains = {r.domain_id if isinstance(r, Concept) else r.id for r in ranked if _knowledge(r)}
    domains |= {r.domain_id for r in ranked if isinstance(r, Fact) and r.domain_id is not None}
    settings = learning_settings(memory, domain_ids=domains, project_id=_id(here))
    items = view.items(ranked, set(seen), settings)
    return _fit(items, budget, counter)


def _here(memory: Memory, view: _Visible, cwd: str | None) -> Episode | None:
    """The project of the folder `cwd`: the deepest among all of them, then none when it is
    sensitive, as the card and the learner find it: the visible ones alone gave a sensitive
    project's outer one (wave 2, A5.11)."""
    here = project_here(memory.episodes(states=_SHOWN), cwd, memory.places())
    return None if here is None or view.sensitive(here.id) else here


class _Visible:
    """The records a push may show, read once per prompt."""

    def __init__(self, memory: Memory, knowledge: Knowledge | None = None) -> None:
        self._memory = memory
        self._lines = KnowledgeLines(memory, knowledge) if knowledge else None
        self._chains: dict[int, list[Episode]] = {}
        self.episodes = {
            e.id: (e, s)
            for e, s in memory.episodes(states=_SHOWN)
            if not self._sensitive_chain(e.id)
        }
        self.facts = {
            f.id: (f, s)
            for f, s in memory.facts(states=_SHOWN)
            if not f.sensitive
            and f.confidence >= MIN_CONFIDENCE
            and f.key != MODE_KEY  # the mode is a setting, never a fact line (wave 2, A5.3)
            and (f.episode_id is None or not self._sensitive_chain(f.episode_id))
        }
        self.people = {p.id: (p, s) for p, s in memory.people(states=_SHOWN)}

    def _chain(self, episode_id: int) -> list[Episode]:
        if episode_id not in self._chains:
            self._chains[episode_id] = self._memory.episode_context(episode_id)
        return self._chains[episode_id]

    def _sensitive_chain(self, episode_id: int) -> bool:
        return any(e.sensitive for e in self._chain(episode_id))

    def sensitive(self, episode_id: int) -> bool:
        """The episode, or one it sits in, is sensitive."""
        return self._sensitive_chain(episode_id)

    def _live(self, episode_id: int | None) -> int | None:
        """The live end of an episode's correction chain: records keep the id they were
        written with, and follow the episode when read."""
        return None if episode_id is None else self._chain(episode_id)[0].id

    def record(self, hit: Hit) -> Record | None:
        entry: tuple[Fact | Episode | Person, State] | None = None
        if hit.kind == "fact":
            entry = self.facts.get(hit.ref_id)
        elif hit.kind == "episode":
            entry = self.episodes.get(hit.ref_id)
        elif hit.kind == "person":
            entry = self.people.get(hit.ref_id)
        elif self._lines is not None:
            return self._lines.record(hit)
        return entry[0] if entry else None

    def ranked(self, hits: list[Hit], here: Episode | None) -> list[Record]:
        def in_project(record: Record) -> bool:
            if isinstance(record, Concept | Domain):
                return False
            episode_id = record.id if isinstance(record, Episode) else record.episode_id
            if here is None or episode_id is None:
                return False
            return any(e.id == here.id for e in self._chain(episode_id))

        found = [(hit, record) for hit in hits if (record := self.record(hit)) is not None]
        found.sort(
            key=lambda hr: (
                not in_project(hr[1]),
                -(hr[0].score + CONFIDENCE_BOOST * _confidence(hr[1])),
            )
        )
        return [record for _, record in found]

    def items(
        self,
        records: list[Record],
        used: set[str],
        settings: LearningSettings,
        *,
        notes: bool = True,
    ) -> list[_Item]:
        learn = settings.mode.mode == "learn"
        taught: set[int] = set()  # domains whose learn[…] line was considered
        items: list[_Item] = []
        for record in records:
            new: list[_Item] = []
            if isinstance(record, Concept | Domain):
                assert self._lines is not None
                new = self._lines.items(record, used, learn, newest_note=notes)
                domain = record.domain_id if isinstance(record, Concept) else record.id
                if learn and domain not in taught:
                    taught.add(domain)
                    new += self._lines.learn_items(domain, settings, used | _refs(new))
            elif ref(record) in used and not isinstance(record, Episode):
                continue
            elif isinstance(record, Fact) and record.domain_id is not None and self._lines:
                # a domain's learning setting: its learn[…] line, which names what the bare
                # value is about (wave 2, A5.R4: the value alone then hid that line)
                if learn and record.domain_id not in taught:
                    taught.add(record.domain_id)
                    new = self._lines.learn_items(record.domain_id, settings, used)
            elif isinstance(record, Fact):
                if learn or record.category is not Category.LEARNING:
                    new = [self._fact_item(record)]
            elif isinstance(record, Person):
                new = [self._person_item(record)]
            else:
                new = self._episode_items(record, used, learn)
            for item in new:
                used.update(item.refs)
            items += new
        return items

    def _fact_item(self, fact: Fact) -> _Item:
        state = self.facts[fact.id][1]
        r = ref(fact)
        if state is State.CHECK:
            text = f"check? {check_text(r, fact.text, fact)}"
        elif state is State.UPCOMING:
            text = upcoming_text(fact.text, r, self._start(fact.period.valid_from, fact.episode_id))
        else:
            text = fact_text(fact)
        return _Item(text, (r,))

    def _person_item(self, person: Person) -> _Item:
        entry = self.episodes.get(self._chain(person.episode_id)[0].id)
        r = ref(person)
        if entry is None:  # defensive: people end and hide with their episode
            return _Item(f"{clean(person.name)}: {clean(person.role)} ({r})", (r,))
        e = entry[0]
        when = ""
        if self.people[person.id][1] is State.UPCOMING:  # inside an upcoming episode (A5.R1)
            start = self._start(person.period.valid_from, person.episode_id)
            when = f", from {start.isoformat()[:7]}" if start else ", upcoming"
        text = (
            f"{clean(person.name)}: {clean(person.role)}, {stored(e.title)} ({r}, {ref(e)}{when})"
        )
        return _Item(text, (r,))

    def _start(self, own: date | None, episode_id: int | None) -> date | None:
        """When an upcoming record begins: the latest start of its own and its episodes' (a
        fact in an upcoming episode has none of its own; wave 2, A5.R1)."""
        starts = [own] if own is not None else []
        if episode_id is not None:
            starts += [e.period.valid_from for e in self._chain(episode_id) if e.period.valid_from]
        return max(starts, default=None)

    def _episode_items(self, episode: Episode, used: set[str], learn: bool) -> list[_Item]:
        facts = [
            f
            for f, s in self.facts.values()
            if self._live(f.episode_id) == episode.id
            and s is State.CURRENT
            and ref(f) not in used
            and (learn or f.category is not Category.LEARNING)  # as for a fact hit (A5.3)
        ][:EPISODE_FACTS]
        people = [
            p
            for p, s in self.people.values()
            if self._live(p.episode_id) == episode.id and s is State.CURRENT and ref(p) not in used
        ][:EPISODE_PEOPLE]
        r = ref(episode)
        if r in used:  # seen: only what is new about it, each on its own line
            return [self._fact_item(f) for f in facts] + [self._person_item(p) for p in people]
        state = self.episodes[episode.id][1]
        if state is State.CHECK:
            head = f"check? {check_text(r, episode.title, episode)}"
        elif state is State.UPCOMING:
            head = upcoming_text(episode.title, r, self._start(None, episode.id))
        else:
            head = episode_text(episode)
        parts = [head]
        parts += [fact_text(f) for f in facts]
        parts += [f"{clean(p.name)}: {clean(p.role)} ({ref(p)})" for p in people]
        refs = (r, *(ref(f) for f in facts), *(ref(p) for p in people))
        return [_Item(" · ".join(parts), refs)]


UNTIMED_LINE = "untimed: 10+ min of work over recent turns, no task open"  # owner, 2026-11-18


def prompt_push(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    *,
    session_id: int | None,
    prompt: str,
    cwd: str | None,
    languages: Sequence[str],
    budget: int = MAX_BUDGET,
    counter: TokenCounter = _COUNTER,
    end_refused: bool = False,
    mode_refused: bool = False,
    untimed: bool = False,
    seen: Collection[str] | None = None,
    records: bool = True,
) -> Push:
    """The flow behind `UserPromptSubmit`: the push for `prompt`, minus what the session's
    context already holds. Reads only: the caller logs it as a `prompt` injection, unless it
    is `EMPTY`, which it is when it would show no record: a lone `… +N more` line isn't worth
    its tokens. The prompt itself is never stored. `end_refused`: the last reply's `task done`
    was not applied; `mode_refused`: its mode switch was not stored, the folder being too
    broad for a project (wave 2, A5.13); `untimed`: the last turn was 10+ min of work with no
    task open (owner, 2026-11-17). Those lines come first (untimed, mode, then end) and show
    even when nothing matches.

    On a PC that reads a copy (plan 0015): `seen` is what that PC knows the context holds (None:
    the log's word), and a `session_id` of None is a session the copy doesn't have yet, so it
    has no tasks there either.

    `records` False (look-up mode, `core.delivery`): no search; only the concepts the prompt
    names word for word or by their initials (`named_push`), without what was pasted into it,
    and none for a message of another agent or session (`is_hand_back`).
    The lines above and the started tasks show as always."""
    if seen is None:
        seen = seen_refs(conn, session_id) if session_id is not None else frozenset()
    # tasks the last reply started; never a sensitive project's (owner, 2026-11-05)
    notice, started = "", tuple[str, ...]()
    if session_id is not None:
        memory = Memory(conn, clock, zone)
        notice, started = started_notices(conn, session_id, memory, named=seen)
    if end_refused and session_id is not None:
        line, named = refused_end_notice(conn, session_id)
        notice = "\n".join(part for part in (line, notice) if part)
        started = tuple(dict.fromkeys((*named, *started)))
    if mode_refused:
        notice = "\n".join(part for part in (MODE_REFUSED_LINE, notice) if part)
    if untimed:
        notice = "\n".join(part for part in (UNTIMED_LINE, notice) if part)
    # The facts get what the notice leaves, the joining line break included; too little left
    # and there are none (wave 2, A5.15: a floor at MIN_BUDGET, and the join, went over).
    left = budget - (counter.count(notice) + 1 if notice else 0)
    result = EMPTY
    if records and left >= MIN_BUDGET:
        result = build_push(
            Memory(conn, clock, zone),
            make_search(conn, careful=True),
            build_query(prompt, languages),
            cwd=cwd,
            seen=seen,
            budget=min(left, MAX_BUDGET),
            counter=counter,
            knowledge=Knowledge(conn, clock),
        )
    elif not records and left >= MIN_BUDGET and not is_hand_back(prompt):
        said = PASTED.sub("\n", prompt)
        if len(said) <= MAX_PROMPT:
            result = named_push(
                Memory(conn, clock, zone),
                Knowledge(conn, clock),
                said,
                languages=languages,
                seen=seen,
                budget=min(left, NAMED_BUDGET),
                counter=counter,
                cwd=cwd,
                header=NAMED_IN_PROMPT,
                short_forms=True,
            )
    if notice:
        body = result.text if result.refs else ""  # a lone `… +N more` isn't worth its tokens
        text = "\n".join(part for part in (notice, body) if part)
        refs = started + (result.refs if body else ())
        truncated = result.truncated
        if counter.count(text) > budget:  # the body doesn't fit beside the notice
            text, refs, truncated = notice, started, True
        if counter.count(text) > budget:  # nor the notice alone: cut, and log no ref
            text, _ = truncate(notice, budget, counter)
            refs = ()
        result = Push(text, counter.count(text), refs, truncated)
    if not result.refs and not end_refused and not mode_refused and not untimed:
        return EMPTY
    return result


def named_push(
    memory: Memory,
    knowledge: Knowledge,
    text: str,
    *,
    languages: Sequence[str] = ("en",),
    seen: Collection[str] = (),
    budget: int = NAMED_BUDGET,
    counter: TokenCounter = _COUNTER,
    titles: str = "",
    over: int | None = MAX_NAMED,
    most: int | None = None,
    notes: bool = True,
    cwd: str | None = None,
    line_words: int | None = None,
    often: int | None = None,
    header: str = NAMED_HEADER,
    short_forms: bool = False,
) -> Push:
    """What the user knows of the concepts `text` names (the module's "Named in a text"), for
    text that reached Claude after the look-up. `EMPTY` when it names none, more than `over`
    (None: no such rule), or only ones in `seen`. `titles` ranks and adds nothing; `most`:
    only the best so many; `notes`: with each concept's newest evidence note; `cwd`: the
    session's folder, whose project may have a mode of its own; `line_words`: a name of one
    word counts only in a line of at most so many words; `often`: a name in no title counts
    only when the text has it so many times; `short_forms`: initials in capitals (`SRP`) name
    a concept of three or more words, unless they are a concept's own name. Reads only; the
    caller logs it."""
    if not MIN_BUDGET <= budget <= MAX_BUDGET:
        raise ValueError(f"budget must be {MIN_BUDGET} to {MAX_BUDGET} tokens, got {budget}")
    for name, limit in (
        ("over", over),
        ("most", most),
        ("line_words", line_words),
        ("often", often),
    ):
        if limit is not None and limit < 1:
            raise ValueError(f"{name} must be 1 or more, got {limit}")
    spoken = ordered_words(text, languages)
    if not spoken:
        return EMPTY
    concepts = KnowledgeLines(memory, knowledge).concepts()
    lone = None if line_words is None else lone_places(text, line_words)
    counts = _named(spoken, concepts, languages, lone)
    titled = {c.id for c, _ in _named(ordered_words(titles, languages), concepts, languages)}
    found = [c for c, times in counts if often is None or times >= often or c.id in titled]
    if short_forms:
        own = {name.upper() for c in concepts for name in (c.name, *c.aliases)}
        written = capitals(text) - own
        found += [
            c
            for c in concepts
            if c not in found
            and any(short_form(name, languages) in written for name in (c.name, *c.aliases))
        ]
    if not found or (over is not None and len(found) > over):
        return EMPTY
    found.sort(key=lambda c: c.id not in titled)  # stable: each group keeps its order
    new = [c for c in found[:most] if concept_ref(c) not in seen]
    if not new:
        return EMPTY
    view = _Visible(memory, knowledge)
    here = _id(_here(memory, view, cwd))
    settings = learning_settings(memory, domain_ids={c.domain_id for c in new}, project_id=here)
    items = view.items(list[Record](new), set(seen), settings, notes=notes)
    result = _fit(items, budget, counter, header=header, cut=True)
    return result if result.refs else EMPTY  # a lone `… +N more` isn't worth its tokens


def _named(
    spoken: Sequence[frozenset[str]],
    concepts: Sequence[Concept],
    languages: Sequence[str],
    lone: Collection[int] | None = None,
) -> list[tuple[Concept, int]]:
    """The concepts `spoken` names with their mentions, most first, then first in the text,
    then id. With `lone`, a name of one word counts only at those places.
    The text is indexed once (form to places) and a name is tried only where its first word
    stands, so a long text costs no more per concept."""
    places: dict[str, list[int]] = {}
    for place, forms in enumerate(spoken):
        for form in forms:
            places.setdefault(form, []).append(place)
    matches: set[tuple[int, int, int]] = set()  # (start, end, concept id)
    for concept in concepts:
        for name in (concept.name, *concept.aliases):
            words = name_words(name, languages)
            if words is None:
                continue
            for start in {place for form in words[0] for place in places.get(form, ())}:
                if lone is not None and len(words) == 1 and start not in lone:
                    continue
                end = start + len(words)
                if end <= len(spoken) and all(
                    words[i] & spoken[start + i] for i in range(1, len(words))
                ):
                    matches.add((start, end, concept.id))
    # The longest name wins. By start, the longer first: a span that ends no later than one
    # before it lies inside that one; the matches of one span all count.
    counted: dict[int, tuple[int, int]] = {}  # concept id -> (mentions, first place)
    far, kept = 0, (-1, -1)
    for start, end, concept_id in sorted(matches, key=lambda m: (m[0], -m[1], m[2])):
        if (start, end) != kept:
            if end <= far:
                continue
            far, kept = end, (start, end)
        mentions, first = counted.get(concept_id, (0, start))
        counted[concept_id] = (mentions + 1, first)
    by_id = {c.id: c for c in concepts}
    order = sorted(counted, key=lambda i: (-counted[i][0], counted[i][1], i))
    return [(by_id[i], counted[i][0]) for i in order]


def _strong(hits: list[Hit], view: _Visible) -> list[Hit]:
    """The hits whose raw score, in at least one index, is `MIN_STRENGTH` of the best score
    there among the hits the push may show (seen ones included: a strong record shown earlier
    still sets the bar). A hidden record is no yardstick, so a sensitive strong match can't cut
    a visible one. A hit without scores (another backend, a fake) is kept. Order is kept."""
    visible = [h.scores for h in hits if h.scores is not None and view.record(h) is not None]
    best = (
        max((w for w, _ in visible if w is not None), default=None),
        max((t for _, t in visible if t is not None), default=None),
    )

    def strong(hit: Hit) -> bool:
        if hit.scores is None:
            return True
        return any(
            s is not None and top is not None and s >= MIN_STRENGTH * top
            for s, top in zip(hit.scores, best, strict=True)
        )

    return [h for h in hits if strong(h)]


def _confidence(record: Record) -> float:
    return record.confidence if isinstance(record, Fact) else 1.0


def _knowledge(record: Record) -> bool:
    return isinstance(record, Concept | Domain)


def _refs(items: list[_Item]) -> set[str]:
    return {r for item in items for r in item.refs}


def _id(episode: Episode | None) -> int | None:
    return episode.id if episode is not None else None


def _fit(
    items: list[_Item],
    budget: int,
    counter: TokenCounter,
    *,
    header: str = HEADER,
    cut: bool = False,
) -> Push:
    """The ranked items that fit with the header and a `… +N more` line for the rest, best
    first; one too big is skipped, not blocking the ones after it (wave 2, A5.9: the longest
    prefix let one long item hide everything ranked below it, on every prompt). With `cut`,
    one too big to ever show gives up rows from its end first."""
    if not items:
        return EMPTY

    def render(kept: list[_Item]) -> str:
        lines = [header, *(item.text for item in kept)]
        if left := len(items) - sum(item.whole for item in kept):
            lines.append(f"… +{left} more (recall)")
        return "\n".join(lines)

    def showable(item: _Item) -> _Item:
        rows = item.text.split("\n")
        while counter.count(render([item])) > budget and len(rows) > 1:
            rows.pop()
            item = replace(item, text="\n".join(rows), whole=False)
        return item

    if cut:
        items = [showable(item) for item in items]
    if counter.count(render(items)) <= budget:
        kept = items
    else:
        kept = []
        for item in items:  # the marker stays in every try, as some item is left out
            if counter.count(render([*kept, item])) <= budget:
                kept.append(item)
    text = render(kept)
    refs = tuple(r for item in kept for r in item.refs)
    left_out = len(kept) < len(items) or not all(item.whole for item in kept)
    return Push(text, counter.count(text), refs, left_out)
