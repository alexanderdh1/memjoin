"""`recall` (design chunk 7, "`recall` (pull, progressive disclosure)"): an index of the
records that match a query, then the details of the ones Claude opens. Read-only; the MCP
tool logs what it returns.

Index (`recall_index`):
- One line per hit: id, kind, state on `at` (default today) and a short text. Every state is
  shown, past included. Only live versions: corrected and retracted records are reached by
  id, through their successor's history.
- Sensitive records appear only when the query matches them (recall never expands a hit), and
  are marked `sensitive`; facts under confidence 0.6 are marked `unconfirmed`. Keywords stay
  hidden here (details show them).
- Every textual match counts (search thresholds 0): Claude asked, so a word found in many
  records still finds them, best first. Search fetches 100 candidates, because the index also
  holds old versions; 50 lines at most.
- A search word naming an episode kind (`project`, `projects`, `work`, `education`, `activity`;
  never `other`) adds that kind's live episodes after the text hits, in id order, every
  state, never sensitive ones (the index holds titles, not kinds; wave 2, 0.10). Recall only:
  the push still searches text alone, or every prompt saying "project" would push them all.
- A query without search terms but with `at` lists what was current on that date: episodes,
  each followed by its facts, then other facts, then people. Never sensitive, never
  unconfirmed, no sessions: a listing by date is no direct question about any one record.
- With scope `sessions` and no search terms: the latest closed sessions, newest first (with
  `at`: those started on or before it; in a word search sessions ignore `at`); a session
  without a summary shows its status. A word search on sessions that finds nothing falls back
  to this list, saying so. At most 50.
- A session run in a sensitive project (its folder inside the folder of any sensitive project
  version, as the export decides: `Sensitivity.folder`) is never listed and never a search
  hit; by id it is shown, marked `sensitive`, like such a project's tasks (wave 2, A5.4;
  owner, 2026-11-12). Nothing says that one was left out.
- The header counts the lines (`3`, or `12 of 50` when the budget cuts) and never repeats the
  query.

Details (`recall_details`): up to 20 ids (counted before duplicates are dropped). Each record
with all its fields, keywords included, and its latest 20 history events. A malformed or
unknown id is a `not found` line; ids of kinds that later slices add (`r`) are `not yet`.
Tasks (`scope="tasks"`, never part of `all`): an index line per current task open on `at`
when given; without words, the latest tasks, active first; details without times (owner Q2).
Concepts (`c12`) and domains: `core/recall_knowledge.py`. Asking for an id is asking directly,
so sensitive records are shown, marked.

Budget: 50 to 2,000 tokens, header and `… +N more` line included. Stored text and excerpts are
collapsed to one line; excerpts are quoted, as data.
"""

import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, tzinfo

from memjoin.core.clock import Clock, local_date, parse_instant
from memjoin.core.errors import RecordNotFound
from memjoin.core.ids import RecordKind, looks_like_display_id, parse_display_id
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import MIN_CONFIDENCE, Episode, EpisodeKind, Fact, Memory, Person
from memjoin.core.paths import parse_path
from memjoin.core.query import build_query
from memjoin.core.recall_knowledge import (
    concept_details,
    evidence_details,
    index_line,
    relation_details,
)
from memjoin.core.records import Period, State
from memjoin.core.render import clean
from memjoin.core.render import ref as _ref
from memjoin.core.search import MAX_LIMIT, Kind, make_search
from memjoin.core.sensitivity import Sensitivity
from memjoin.core.sessions import going_mark
from memjoin.core.tasks import projectless_task_folders
from memjoin.core.tokens import HeuristicTokenCounter, TokenCounter

HEADER = "memjoin · recall"
MIN_TOKENS = 50
MAX_TOKENS = 2000
LIST_TOKENS = 400  # a search list: sorted best first, and it says how many more there are
DETAILS_TOKENS = 1000  # records asked for by id: not to be cut (owner, 2026-12-20, item 12)
MAX_LINES = 50
MAX_IDS = 20
HISTORY = 20
SCOPES: dict[str, tuple[Kind, ...]] = {
    "facts": ("fact",),
    "episodes": ("episode",),
    "people": ("person",),
    "sessions": ("session",),
    "concepts": ("concept",),
    "domains": ("domain",),
    "tasks": ("task",),  # workflow, not facts about the user: never in `all`
    "all": ("fact", "episode", "person", "session", "concept", "domain"),
}
LATER_SCOPES: tuple[str, ...] = ()
_ID_SPLIT = re.compile(r"[\s,]+")
# A search word naming an episode kind (the index holds titles, not kinds; wave 2, 0.10).
# Exact words and their plurals only; never `other`.
_KIND_WORDS = {
    word: kind
    for kind, words in {
        EpisodeKind.EDUCATION: ("education", "educations"),
        EpisodeKind.WORK: ("work",),
        EpisodeKind.PROJECT: ("project", "projects"),
        EpisodeKind.ACTIVITY: ("activity", "activities"),
    }.items()
    for word in words
}
_ALL_STATES = frozenset(State)
_COUNTER = HeuristicTokenCounter()
_EVENT_COLUMN = {
    RecordKind.FACT: "fact_id",
    RecordKind.EPISODE: "episode_id",
    RecordKind.PERSON: "person_id",
}


@dataclass(frozen=True)
class Recall:
    text: str
    tokens: int
    refs: tuple[str, ...]
    truncated: bool


@dataclass(frozen=True)
class _Line:
    text: str
    ref: str | None = None  # set on a record's first line


def recall_index(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    *,
    query: str,
    scope: str = "all",
    at: date | None = None,
    languages: Sequence[str] = ("en",),
    max_tokens: int | None = None,
    counter: TokenCounter = _COUNTER,
) -> Recall:
    """The index for `query` within `scope`, states on `at` (default today). A query made
    only of display ids (`e2 s11, f3`) is answered as `recall_details` for them: callers put
    ids there too (seen in real sessions), and ids are no search words. `max_tokens` None:
    `LIST_TOKENS`, or for such a query the details' own default."""
    ids = _only_ids(query)
    if ids:
        return recall_details(conn, clock, zone, ids=ids, max_tokens=max_tokens, counter=counter)
    if scope in LATER_SCOPES:
        raise ValueError(f"scope {scope!r} is not yet supported")
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; use one of {', '.join(SCOPES)}")
    budget = _budget(max_tokens, LIST_TOKENS)
    memory = Memory(conn, clock, zone)
    view = _View(conn, memory, at or memory.today(), Knowledge(conn, clock))
    view.asked_at = at  # tasks filter only on a date the caller gave
    # asked on purpose: `R`, `Go` kept (A5.7), and a plural finds its singular
    terms = build_query(query, languages, short=True, forms=True)
    kinds = SCOPES[scope]
    label = ""  # what the header calls the lines
    if terms.terms:
        lines: list[_Line] = []
        refs: set[str | None] = set()
        search = make_search(conn, every_match=True)
        for hit in search.search(terms, kinds=kinds, limit=MAX_LIMIT):
            line = view.index_line(hit.kind, hit.ref_id, conn, zone)
            if line is not None and line.ref not in refs:  # refs are unique per record;
                # a merged concept name and its head both give the head
                refs.add(line.ref)
                lines.append(line)
                if len(lines) == MAX_LINES:
                    break
        if "episode" in kinds:
            wanted = {_KIND_WORDS[t] for t in terms.terms if t in _KIND_WORDS}
            for line in view.of_kinds(wanted):
                if len(lines) == MAX_LINES:
                    break
                if line.ref not in refs:
                    refs.add(line.ref)
                    lines.append(line)
        empty = "no match"
        if not lines and scope == "sessions":  # "what did I do lately" is a list question
            lines = _latest_sessions(conn, zone, at, view.sensitive_session)
            label = " latest sessions (no match for the words)"
            empty = _no_sessions(at)
    elif scope == "tasks":  # finding a task's id in a new session: the latest ones
        lines = _latest_tasks(conn, zone, at, view.sensitive_task)
        label = "" if at else " latest tasks"
        empty = f"no task open on {at.isoformat()}" if at else "no tasks yet"
    elif scope == "sessions":
        lines = _latest_sessions(conn, zone, at, view.sensitive_session)
        label = " latest sessions"
        empty = _no_sessions(at)
    elif at is not None and set(kinds) <= {"concept", "domain"}:
        # levels have no dates: a dated listing of them found nothing, which read as "none
        # exist" (wave 2, A5.R7)
        lines, empty = [], "concepts and domains carry no dates: add words (a topic)"
    elif at is not None:
        lines = view.listing(kinds)[:MAX_LINES]
        empty = f"nothing current on {at.isoformat()}"
    else:
        lines, empty = [], "no search terms (add words, or a date with at)"
    if not lines:
        return _note(empty, counter)

    def header(shown: int) -> str:
        total = len(lines)
        count = str(shown) if shown == total else f"{shown} of {total}"
        return f"{HEADER}: {count}{label}"

    return _fit(header, lines, budget, counter)


def recall_details(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    *,
    ids: Sequence[object],
    max_tokens: int | None = None,
    counter: TokenCounter = _COUNTER,
) -> Recall:
    """Full records and their history for up to 20 ids. `max_tokens` None: `DETAILS_TOKENS`."""
    if not ids:
        raise ValueError("recall details need at least one of the ids from the index")
    if len(ids) > MAX_IDS:
        raise ValueError(f"at most {MAX_IDS} ids at a time, got {len(ids)}")
    budget = _budget(max_tokens, DETAILS_TOKENS)
    memory = Memory(conn, clock, zone)
    view = _View(conn, memory, memory.today(), Knowledge(conn, clock))
    lines: list[_Line] = []
    for raw in dict.fromkeys(ids):
        lines += view.details(raw, conn, zone)
    return _fit(lambda _: f"{HEADER}: details", lines, budget, counter)


class _View:
    """Records with their states on one date, and their sensitivity."""

    def __init__(
        self, conn: sqlite3.Connection, memory: Memory, on: date, knowledge: Knowledge
    ) -> None:
        self._conn = conn
        self._memory = memory
        self._knowledge = knowledge
        self.on = on
        self.asked_at: date | None = None  # the caller's `at`, when given (tasks filter on it)
        self._chains: dict[int, list[Episode]] = {}
        self._sensitivity: Sensitivity | None = None
        self._task_folders: dict[int, str] | None = None  # loaded on the first such task
        self.facts = {f.id: (f, s) for f, s in memory.facts(on=on, states=_ALL_STATES)}
        self.episodes = {e.id: (e, s) for e, s in memory.episodes(on=on, states=_ALL_STATES)}
        self.people = {
            p.id: (p, s)
            for p, s in memory.people(on=on, states=_ALL_STATES, include_sensitive=True)
        }

    def _sensitive(self, record: Fact | Episode | Person) -> bool:
        if isinstance(record, Fact) and record.sensitive:
            return True
        episode_id = record.id if isinstance(record, Episode) else record.episode_id
        if episode_id is None:
            return False
        return any(e.sensitive for e in self._chain(episode_id))

    def sensitive_task(self, row: sqlite3.Row) -> bool:
        """A task in a sensitive project (its live chain): only by id (owner, 2026-11-05). One
        with no project goes by its first span's folder, as sessions (owner, A5.R8). Broader
        than the card's rule (any project version with a sensitive path counts), so it errs on
        the hidden side."""
        episode_id = row["episode_id"]
        if episode_id is None:
            if self._task_folders is None:
                self._task_folders = projectless_task_folders(self._conn)
            return self.sensitive_session(self._task_folders.get(row["id"]))
        return any(e.sensitive for e in self._chain(episode_id))

    def sensitive_session(self, cwd: str | None) -> bool:
        """A session run in a sensitive project's folder: only by id (wave 2, A5.4). Every
        version is read once, on the first session asked about."""
        if self._sensitivity is None:
            self._sensitivity = Sensitivity(self._memory)
        return self._sensitivity.folder(cwd)

    def _chain(self, episode_id: int) -> list[Episode]:
        if episode_id not in self._chains:
            self._chains[episode_id] = self._memory.episode_context(episode_id)
        return self._chains[episode_id]

    def _live(self, episode_id: int) -> int:
        """The live end of an episode's correction chain: records keep the id they were
        written with, and follow the episode when read."""
        return self._chain(episode_id)[0].id

    def _markers(self, record: Fact | Episode | Person) -> str:
        marks = ", sensitive" if self._sensitive(record) else ""
        if isinstance(record, Fact) and record.confidence < MIN_CONFIDENCE:
            marks += ", unconfirmed"
        return marks

    def _head(self, record: Fact | Episode | Person, state: State) -> str:
        r = _ref(record)
        label = _state_label(state, record.period) + self._markers(record)
        if isinstance(record, Fact):
            return f"{r} fact {label}: {clean(record.text)}"
        if isinstance(record, Episode):
            return f"{r} episode {label}: {clean(record.title)}"
        return f"{r} person {label}: {clean(record.name)}, {clean(record.role)}"

    def index_line(
        self, kind: Kind, ref_id: int, conn: sqlite3.Connection, zone: tzinfo | None
    ) -> _Line | None:
        entry: tuple[Fact | Episode | Person, State] | None
        if kind in ("concept", "domain"):
            found = index_line(self._knowledge, self._memory, kind, ref_id)
            return _Line(*found) if found is not None else None
        if kind == "task":
            row = _task_row(conn, ref_id)
            if row is None or row["record_status"] != "current":
                return None
            if self.asked_at is not None and not _open_on(row, self.asked_at, zone):
                return None
            if self.sensitive_task(row):
                return None  # a sensitive project's task: only by id
            return _Line(_task_head(row), f"t{ref_id}")
        if kind == "session":
            row = _session_row(conn, ref_id)
            if row is None or row["summary"] is None or self.sensitive_session(row["cwd"]):
                return None
            return _Line(_session_head(row, zone), f"s{ref_id}")
        if kind == "fact":
            entry = self.facts.get(ref_id)
        elif kind == "episode":
            entry = self.episodes.get(ref_id)
        else:
            entry = self.people.get(ref_id)
        if entry is None:
            return None
        record, state = entry
        text = self._head(record, state)
        if isinstance(record, Person):
            text += f" (e{self._live(record.episode_id)})"
        return _Line(text, _ref(record))

    def of_kinds(self, wanted: set[EpisodeKind]) -> list[_Line]:
        """The live episodes of these kinds, in id order, every state, never sensitive: a
        kind word is no direct question about one record (wave 2, 0.10)."""
        return [
            _Line(self._head(e, s), _ref(e))
            for e, s in self.episodes.values()
            if e.kind in wanted and not self._sensitive(e)
        ]

    def listing(self, kinds: tuple[Kind, ...]) -> list[_Line]:
        def shown(record: Fact | Episode | Person, state: State) -> bool:
            unsure = isinstance(record, Fact) and record.confidence < MIN_CONFIDENCE
            return state is State.CURRENT and not unsure and not self._sensitive(record)

        facts = [f for f, s in self.facts.values() if shown(f, s)] if "fact" in kinds else []
        lines: list[_Line] = []
        placed: set[int] = set()
        if "episode" in kinds:
            for e, s in self.episodes.values():
                if not shown(e, s):
                    continue
                lines.append(_Line(self._head(e, s), _ref(e)))
                for f in facts:
                    if f.episode_id is not None and self._live(f.episode_id) == e.id:
                        lines.append(_Line(self._head(f, State.CURRENT), _ref(f)))
                        placed.add(f.id)
        lines += [_Line(self._head(f, State.CURRENT), _ref(f)) for f in facts if f.id not in placed]
        if "person" in kinds:
            for p, s in self.people.values():
                if shown(p, s):
                    head = self._head(p, s) + f" (e{self._live(p.episode_id)})"
                    lines.append(_Line(head, _ref(p)))
        return lines

    def details(self, raw: object, conn: sqlite3.Connection, zone: tzinfo | None) -> list[_Line]:
        if not isinstance(raw, str):
            return [_Line("(not an id): not found")]
        try:
            kind, record_id = parse_display_id(raw)
        except ValueError:
            return [_Line(f"{clean(raw)[:24] or '(empty)'}: not found")]
        knowledge = {
            RecordKind.CONCEPT: lambda i: concept_details(self._knowledge, self._memory, i),
            RecordKind.EVIDENCE: lambda i: evidence_details(self._knowledge, self._memory, i),
            RecordKind.RELATION: lambda i: relation_details(self._knowledge, i),
        }
        if kind in knowledge:
            found = knowledge[kind](record_id)
            if found is None:
                return [_Line(f"{raw}: not found")]
            return [_Line(found[0], raw), *(_Line(text) for text in found[1:])]
        if kind is RecordKind.TASK:
            row = _task_row(conn, record_id)
            if row is None:
                return [_Line(f"{raw}: not found")]
            return _task_details(conn, row, zone, self._live, self.sensitive_task)
        if kind not in (RecordKind.FACT, RecordKind.EPISODE, RecordKind.PERSON, RecordKind.SESSION):
            return [_Line(f"{raw}: not yet")]
        if kind is RecordKind.SESSION:
            row = _session_row(conn, record_id)
            if row is None:
                return [_Line(f"{raw}: not found")]
            return _session_details(row, zone, self.sensitive_session(row["cwd"]))
        try:
            record = self._load(kind, record_id)
        except RecordNotFound:
            return [_Line(f"{raw}: not found")]
        return [
            _Line(self._details_head(record), _ref(record)),
            _Line("  " + " · ".join(self._fields(record))),
            *_history(conn, kind, record_id, zone),
        ]

    def _load(self, kind: RecordKind, record_id: int) -> Fact | Episode | Person:
        if kind is RecordKind.FACT:
            return self._memory.fact(record_id)
        if kind is RecordKind.EPISODE:
            return self._memory.episode(record_id)
        return self._memory.person(record_id)

    def _details_head(self, record: Fact | Episode | Person) -> str:
        table: (
            dict[int, tuple[Fact, State]]
            | dict[int, tuple[Episode, State]]
            | dict[int, tuple[Person, State]]
        ) = (
            self.facts
            if isinstance(record, Fact)
            else self.episodes
            if isinstance(record, Episode)
            else self.people
        )
        entry = table.get(record.id)
        if entry is not None:
            return self._head(record, entry[1])
        kind = (
            "fact"
            if isinstance(record, Fact)
            else "episode"
            if isinstance(record, Episode)
            else "person"
        )
        if record.corrected_by is not None:
            status = f"corrected by {_ref(record)[0]}{record.corrected_by}"
        elif record.record_status == "retracted":
            status = "retracted"
        else:
            status = "never true (its episode was retracted)"
        text = (
            record.text
            if isinstance(record, Fact)
            else record.title
            if isinstance(record, Episode)
            else f"{record.name}, {record.role}"
        )
        return f"{_ref(record)} {kind} {status}{self._markers(record)}: {clean(text)}"

    def _fields(self, record: Fact | Episode | Person) -> list[str]:
        fields: list[str] = []
        if isinstance(record, Fact):
            fields.append(f"category {record.category}")
            if record.key:
                fields.append(f"key {record.key}")
            if record.domain_id is not None:  # a domain's exception, not the global value (A5.R5)
                fields.append(f"domain {clean(self._knowledge.domain(record.domain_id).name)}")
            fields.append(f"confidence {record.confidence:g}")
        elif isinstance(record, Episode):
            fields.append(f"kind {record.kind}")
            if record.path:
                fields.append(f"path {clean(record.path)}")
            fields += [f"also in {clean(folder)}" for folder in record.also]
        fields += _period_fields(record.period)
        if isinstance(record, Fact) and record.episode_id is not None:
            fields.append(f"episode e{self._live(record.episode_id)}")
        if isinstance(record, Fact):  # the version it replaced, reachable by id (A5.R5)
            row = self._conn.execute(
                "SELECT corrects FROM facts WHERE id = ?", (record.id,)
            ).fetchone()
            if row is not None and row[0] is not None:
                fields.append(f"corrects f{row[0]}")
        if isinstance(record, Episode) and record.parent_id is not None:
            fields.append(f"parent e{self._live(record.parent_id)}")
        if isinstance(record, Person):
            fields.append(f"episode e{self._live(record.episode_id)}")
        if not isinstance(record, Person) and record.keywords:
            fields.append(f"keywords: {clean(record.keywords)}")
        if isinstance(record, Episode):
            people = [
                f"p{p.id}"
                for p, _ in self._memory.people(states=_ALL_STATES, include_sensitive=True)
                # its own people as recorded, and, for the live end, those of its old versions
                if p.episode_id == record.id or self._live(p.episode_id) == record.id
            ]
            if people:
                fields.append(f"people: {', '.join(people)}")
        fields.append(f"uuid {record.uuid}")  # the identity other systems link to
        return fields


def _state_label(state: State, period: Period) -> str:
    if state is State.CHECK:
        end = period.expected_end.isoformat() if period.expected_end else "?"
        return f"check? (expected end {end})"
    if state is State.UPCOMING and period.valid_from is not None:
        return f"upcoming (from {period.valid_from.isoformat()})"
    if state is State.PAST and period.valid_to is not None:
        return f"past (to {period.valid_to.isoformat()})"
    return str(state)


def _period_fields(period: Period) -> list[str]:
    fields = []
    if period.valid_from or period.valid_to:
        start = period.valid_from.isoformat() if period.valid_from else ""
        end = period.valid_to.isoformat() if period.valid_to else ""
        fields.append(f"valid {start}→{end}")
    if period.expected_end:
        fields.append(f"expected end {period.expected_end.isoformat()}")
    return fields


def _task_row(conn: sqlite3.Connection, task_id: int) -> sqlite3.Row | None:
    row: sqlite3.Row | None = conn.execute(
        "SELECT * FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    return row


def _task_head(row: sqlite3.Row) -> str:
    """`t7 task done · feature: CSV export`; no times or estimates (owner Q2)."""
    if row["record_status"] != "current":
        return f"t{row['id']} task {row['record_status']}: {clean(row['title'])}"
    return f"t{row['id']} task {row['status']} · {row['kind']}: {clean(row['title'])}"


def _open_on(row: sqlite3.Row, day: date, zone: tzinfo | None) -> bool:
    if local_date(parse_instant(row["started_at"]), zone) > day:
        return False
    ended = row["ended_at"]
    return ended is None or local_date(parse_instant(ended), zone) >= day


def _latest_tasks(
    conn: sqlite3.Connection,
    zone: tzinfo | None,
    at: date | None,
    hidden: Callable[[sqlite3.Row], bool],
) -> list[_Line]:
    rows = conn.execute(
        "SELECT * FROM tasks WHERE record_status = 'current' "
        "ORDER BY status = 'active' DESC, id DESC"
    ).fetchall()
    shown = [r for r in rows if (at is None or _open_on(r, at, zone)) and not hidden(r)]
    return [_Line(_task_head(r), f"t{r['id']}") for r in shown[:MAX_LINES]]


def _task_details(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    zone: tzinfo | None,
    live: Callable[[int], int],
    sensitive: Callable[[sqlite3.Row], bool],
) -> list[_Line]:
    """Mode, dates, sessions, domain, project, to-do link and uuid: never the estimate or the
    measured time (Claude never sees calibration; owner, 2026-11-05)."""
    fields = [f"mode {row['mode']}", f"started {_day(parse_instant(row['started_at']), zone)}"]
    if sensitive(row):
        fields.insert(0, "sensitive")
    if row["ended_at"]:
        fields.append(f"ended {_day(parse_instant(row['ended_at']), zone)}")
    sessions = [
        f"s{r[0]}"
        for r in conn.execute(
            "SELECT DISTINCT session_id FROM task_spans WHERE task_id = ? ORDER BY session_id",
            (row["id"],),
        )
    ]
    if sessions:
        fields.append(f"sessions {', '.join(sessions)}")
    if row["domain_id"] is not None:
        domain = conn.execute(
            "SELECT name, record_status FROM domains WHERE id = ?", (row["domain_id"],)
        ).fetchone()
        if domain is not None:
            state = "" if domain[1] == "current" else f" ({domain[1]})"
            fields.append(f"domain {clean(domain[0])}{state}")
    if row["episode_id"] is not None:
        fields.append(f"project e{live(row['episode_id'])}")  # its live end, as for facts
    if row["todo_uuid"]:
        fields.append(f"to-do {row['todo_uuid']}")
    fields.append(f"uuid {row['uuid']}")
    return [_Line(_task_head(row), f"t{row['id']}"), _Line("  " + " · ".join(fields))]


def _session_row(conn: sqlite3.Connection, session_id: int) -> sqlite3.Row | None:
    row: sqlite3.Row | None = conn.execute(
        "SELECT * FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    return row


def _session_head(row: sqlite3.Row, zone: tzinfo | None) -> str:
    day = _day(parse_instant(row["started_at"]), zone)
    folder = parse_path(row["cwd"]).name or row["cwd"]
    summary = clean(row["summary"]) if row["summary"] else "(no summary)"
    going = going_mark(row["ended_at"] is None)  # before the free-text summary
    return f"s{row['id']} session {day} {clean(folder)}{going}: {summary}"


def _no_sessions(at: date | None) -> str:
    return "no sessions yet" if at is None else f"no sessions on or before {at.isoformat()}"


def _latest_sessions(
    conn: sqlite3.Connection,
    zone: tzinfo | None,
    at: date | None,
    sensitive: Callable[[str | None], bool],
) -> list[_Line]:
    """Sessions newest first, up to `MAX_LINES`; with `at`, those that started on or before
    that local date (checked per row in the zone, before the cap). An `idle` session has
    nothing to show yet (going or not: a checkpoint's summary shows), and a `skipped` one
    never will. A going one says ` · going` before its summary (slice 6b cycle 7). One run in
    a sensitive project is left out before the cap (wave 2, A5.4)."""
    lines: list[_Line] = []
    rows = conn.execute(
        "SELECT * FROM sessions WHERE status NOT IN ('idle', 'skipped') "
        "ORDER BY started_at DESC, id DESC"
    )
    for row in rows:
        if at is not None and local_date(parse_instant(row["started_at"]), zone) > at:
            continue
        if sensitive(row["cwd"]):
            continue
        text = _session_head(row, zone)
        if not row["summary"]:
            text += f" · {row['status']}"
        lines.append(_Line(text, f"s{row['id']}"))
        if len(lines) == MAX_LINES:
            break
    return lines


def _session_details(row: sqlite3.Row, zone: tzinfo | None, sensitive: bool) -> list[_Line]:
    fields = ["sensitive"] if sensitive else []
    fields += [f"cwd {clean(row['cwd'])}", f"status {row['status']}"]
    if row["ended_at"]:
        fields.append(f"ended {_day(parse_instant(row['ended_at']), zone)}")
    else:
        fields.append("going")
    fields.append(f"uuid {row['uuid']}")
    return [_Line(_session_head(row, zone), f"s{row['id']}"), _Line("  " + " · ".join(fields))]


def _history(
    conn: sqlite3.Connection, kind: RecordKind, record_id: int, zone: tzinfo | None
) -> list[_Line]:
    rows = conn.execute(
        "SELECT action, source, session_id, run_id, excerpt, reason, recorded_at "
        f"FROM record_events WHERE {_EVENT_COLUMN[kind]} = ? ORDER BY id",
        (record_id,),
    ).fetchall()
    lines = []
    if len(rows) > HISTORY:
        lines.append(_Line(f"  … +{len(rows) - HISTORY} earlier events"))
    for r in rows[-HISTORY:]:
        text = f"  {_day(parse_instant(r['recorded_at']), zone)} {r['action']} · {r['source']}"
        if r["session_id"] is not None:
            text += f" · s{r['session_id']}"
        if r["run_id"] is not None:
            text += f" · r{r['run_id']}"
        if r["excerpt"]:
            text += f': "{clean(r["excerpt"])}"'
        if r["reason"]:
            text += f" ({clean(r['reason'])})"
        lines.append(_Line(text))
    return lines


def _day(instant: datetime, zone: tzinfo | None) -> str:
    return local_date(instant, zone).isoformat()


def _only_ids(query: str) -> list[str]:
    """The query's tokens (split on whitespace and commas) if every one has the display-id
    shape; one too large to exist still counts, so it is answered `not found`."""
    tokens = [t for t in _ID_SPLIT.split(query) if t]
    return tokens if all(looks_like_display_id(t) for t in tokens) else []


def _budget(max_tokens: int | None, default: int) -> int:
    """The budget asked for, checked; `default` when none was."""
    if max_tokens is None:
        return default
    if not MIN_TOKENS <= max_tokens <= MAX_TOKENS:
        raise ValueError(f"max_tokens must be {MIN_TOKENS} to {MAX_TOKENS}, got {max_tokens}")
    return max_tokens


def _note(text: str, counter: TokenCounter) -> Recall:
    full = f"{HEADER}: {text}"
    return Recall(full, counter.count(full), (), False)


def _fit(
    header: Callable[[int], str], lines: list[_Line], budget: int, counter: TokenCounter
) -> Recall:
    """The longest prefix of `lines` that fits with the header and a `… +N more` line."""
    records = sum(1 for line in lines if line.ref)

    def render(keep: int) -> str:
        shown = sum(1 for line in lines[:keep] if line.ref)
        out = [header(shown), *(line.text for line in lines[:keep])]
        if keep < len(lines):
            more = records - shown if records - shown else len(lines) - keep
            out.append(f"… +{more} more")
        return "\n".join(out)

    keep = len(lines)
    while keep > 0 and counter.count(render(keep)) > budget:
        keep -= 1
    text = render(keep)
    refs = tuple(line.ref for line in lines[:keep] if line.ref)
    return Recall(text, counter.count(text), refs, keep < len(lines))
