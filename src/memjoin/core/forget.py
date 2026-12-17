"""`memjoin forget`: the only hard delete (design chunk 10, "forget"; owner decisions
2026-11-05). This part gathers what one forget removes, read-only; nothing is deleted here.

- **Chains:** a record goes with every version of it, found over its link columns (`LINKS`)
  in both directions, whatever their status (a loop in corrupt data ends). For a concept that
  means its whole merge tree: forgetting a merged-away concept removes the head it went into
  and everything else merged there (the display says so). One exception, by design: an undone
  correction (its original was restored) takes only itself and its successors, never the
  restored original (wave 2, A1.6); forgetting the original still takes it.
- **An episode** takes its people (they exist only as roles in it). Its facts, tasks and
  sub-episodes, all levels down, are dependents: listed and refused unless
  `with_dependents` (then they go too, sub-episodes with their own people).
- **A concept** takes its evidence and every relation from or to it; **evidence** its
  replacement chain (the concept's level is recomputed after the delete: `recompute`); **a
  relation** itself; **a task** its spans; **a domain** is refused while any concept, fact or
  task (any version, any status) uses it, with or without `with_dependents`.
- **A session** becomes a tombstone: its summary and copy go, what was learned from it stays,
  unless `with_dependents` (owner, 2026-11-18: someone else used the machine): then the
  records learned only from it go too. A chain is learned only from it when every event of the
  chain (any source: consolidation and an in-chat write in that session alike) has its
  session id; another session's event or one with no session (an owner CLI write) keeps it.
  Evidence and relations need their own rows' session to be it as well. An episode goes only
  with all of its facts, people and sub-episodes and no task; a concept only with all of its
  evidence and relations. Tasks and domains never go. A fork's records cite the fork, so they
  stay; so does a record a later session ended (its `ended` event is that session's).
  Its Claude Code entry uuids (from the copy and Claude Code's own file together: a stale
  copy of an open session misses the newest) are collected so a resumed or imported copy
  blanks them. An open session may be forgotten (the hooks stop recording it); one being
  consolidated may not.
- **Texts for the transcript scan** are record texts (a person's name and role apart, a
  concept's name and aliases) and event excerpts (verbatim quotes), never reasons or evidence
  notes (model-written, not transcript text). An anchor shorter than `MIN_ANCHOR` characters
  would blank unrelated lines, so it is not scanned; the count goes to the can't-reach list. A
  project's folder isn't scanned either (it is in every transcript line); `has_folder` says
  so. `source_sessions` (summaries to clear) come from the events and from the evidence and
  relation rows' own sessions.
- Known gap (data from before migration 0006 only, which has no `corrects`): a version whose
  correction link a restore cleared then is outside its chain even from the original, and
  stays; the can't-reach list says so. Not the A1.6 rule above, which is deliberate.
- **Registries:** `REFERENCES` names how every foreign key into a forgettable table is
  handled, and `TEXT_COLUMNS` classifies every text column of the schema; tests fail when a
  migration adds one that isn't classified. A backup with an older schema skips entries for
  tables or columns it doesn't have.
"""

import contextlib
import json
import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from memjoin.core import forgotten
from memjoin.core.clock import Clock, format_instant
from memjoin.core.db import check_live, is_busy
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.forks import Forks
from memjoin.core.ids import MAX_ID, RecordKind, display_id, parse_display_id
from memjoin.core.knowledge import Knowledge
from memjoin.core.transcripts import copy_path

MIN_ANCHOR = 12

# How each version chain is linked (child → parent columns).
LINKS: dict[str, tuple[str, ...]] = {
    "facts": ("corrected_by", "corrects"),
    "episodes": ("corrected_by", "corrects"),
    "people": ("corrected_by",),
    "concepts": ("corrected_by",),
    "domains": ("corrected_by",),
    "concept_evidence": ("takes_place_of",),
}
FORGETTABLE = (
    "facts",
    "episodes",
    "people",
    "tasks",
    "concepts",
    "concept_evidence",
    "concept_relations",
    "domains",
)
# Every foreign key into a forgettable table, and how forget handles it.
REFERENCES: dict[tuple[str, str], str] = {
    ("facts", "corrected_by"): "chain",
    ("facts", "corrects"): "chain",
    ("facts", "episode_id"): "dependent",
    ("facts", "domain_id"): "refused",
    ("episodes", "corrected_by"): "chain",
    ("episodes", "corrects"): "chain",
    ("episodes", "parent_id"): "dependent",
    ("people", "corrected_by"): "chain",
    ("people", "episode_id"): "taken",
    ("project_folders", "episode_id"): "taken",
    ("tasks", "episode_id"): "dependent",
    ("tasks", "domain_id"): "refused",
    ("tasks", "like_task_id"): "cleared",  # ON DELETE SET NULL: the task naming it stays
    ("task_spans", "task_id"): "taken",
    ("task_predictions", "task_id"): "taken",  # ON DELETE CASCADE
    ("task_sizes", "task_id"): "taken",  # ON DELETE CASCADE
    ("concepts", "corrected_by"): "chain",
    ("concepts", "domain_id"): "refused",
    ("concept_evidence", "concept_id"): "taken",
    ("concept_evidence", "takes_place_of"): "chain",
    ("concept_relations", "from_id"): "taken",
    ("concept_relations", "to_id"): "taken",
    ("domains", "corrected_by"): "chain",
    ("record_events", "fact_id"): "events",
    ("record_events", "episode_id"): "events",
    ("record_events", "person_id"): "events",
    ("record_events", "task_id"): "events",
    ("record_events", "concept_id"): "events",
    ("record_events", "evidence_id"): "events",
    ("record_events", "relation_id"): "events",
    ("record_events", "domain_id"): "events",
}
# Every text column outside the forgettable tables (whose text goes with the row), and what a
# forget does with it.
_ID = "content-free"
TEXT_COLUMNS: dict[tuple[str, str], str] = {
    **{("record_events", c): "row" for c in ("excerpt", "reason")},
    **{("record_events", c): _ID for c in ("uuid", "action", "source", "recorded_at", "caller")},
    ("task_spans", "started_at"): _ID,
    ("task_spans", "ended_at"): _ID,
    ("search_docs", "kind"): _ID,
    ("search_docs", "body"): "index",
    ("search_docs", "keywords"): "index",
    **{
        ("consolidation_runs", c): _ID
        for c in (
            "uuid",
            "started_at",
            "finished_at",
            "provider",
            "model",
            "status",
            "stats",
            "rejections",
        )
    },
    ("forgotten_entries", "entry_uuid"): _ID,
    **{("injection_log", c): _ID for c in ("uuid", "source", "at")},
    ("injection_log", "refs"): "ids scrubbed",
    **{
        ("sessions", c): _ID
        for c in (
            "uuid",
            "ext_id",
            "client",
            "started_at",
            "ended_at",
            "end_reason",
            "copied_at",
            "status",
            "claimed_at",
            "model",
            "forgotten_at",
            "checkpoint_at",
        )
    },
    ("sessions", "summary"): "cleared",
    ("sessions", "cwd"): "unreachable",
    ("sessions", "transcript_src"): "unreachable",
    ("project_folders", "path"): "row",
    ("project_folders", "added_at"): _ID,
    ("project_folders", "ended_at"): _ID,
    ("checkouts", "root"): "unreachable",  # a folder, as a session's `cwd`
    ("checkouts", "remote"): "unreachable",
    **{("time_events", c): _ID for c in ("uuid", "agent_id", "kind", "at")},
    **{
        ("devices", c): _ID
        for c in (
            "uuid",
            "name",
            "added_at",
            "heard_at",
            "retired_at",
            "last_at",
            "swept_at",
            "forgot",
        )
    },
    ("forgotten", "uuid"): _ID,
    ("forgotten", "at"): _ID,
    # an item's answer: ids and error types only (`Devices.apply`)
    **{("applied", c): _ID for c in ("status", "at", "result")},
}
_EVENT_COLUMN = {
    "facts": "fact_id",
    "episodes": "episode_id",
    "people": "person_id",
    "tasks": "task_id",
    "concepts": "concept_id",
    "concept_evidence": "evidence_id",
    "concept_relations": "relation_id",
    "domains": "domain_id",
}
_KIND_TABLE = {
    RecordKind.FACT: "facts",
    RecordKind.EPISODE: "episodes",
    RecordKind.PERSON: "people",
    RecordKind.TASK: "tasks",
    RecordKind.CONCEPT: "concepts",
    RecordKind.EVIDENCE: "concept_evidence",
    RecordKind.RELATION: "concept_relations",
}
_TABLE_KIND = {table: kind for kind, table in _KIND_TABLE.items()}
_DOMAIN = re.compile(r"d([1-9][0-9]{0,18})", re.ASCII)


class HasDependentsError(InvalidOperation):
    """The episode has facts, tasks or sub-episodes; `dependents` lists them by kind letter,
    then id (`e7, f12, f13, t3`)."""

    def __init__(self, dependents: tuple[str, ...]) -> None:
        super().__init__("has dependents: " + ", ".join(dependents))
        self.dependents = dependents


@dataclass(frozen=True)
class RemovalSet:
    facts: frozenset[int] = frozenset()
    episodes: frozenset[int] = frozenset()
    people: frozenset[int] = frozenset()
    tasks: frozenset[int] = frozenset()
    concepts: frozenset[int] = frozenset()
    evidence: frozenset[int] = frozenset()
    relations: frozenset[int] = frozenset()
    domains: frozenset[int] = frozenset()
    events: frozenset[int] = frozenset()  # record_events of every removed row
    uuids: frozenset[str] = frozenset()  # every removed row's uuid (backups are scrubbed by it)
    texts: tuple[str, ...] = ()  # anchors for the transcript scan: sorted, deduped
    unscannable: int = 0  # anchors too short to scan
    source_sessions: frozenset[int] = frozenset()  # their summaries are cleared
    recompute: frozenset[int] = frozenset()  # concept heads whose level is recomputed
    session: int | None = None  # a session tombstone
    session_uuid: str | None = None  # its uuid (the set may hold records' uuids too)
    entry_uuids: frozenset[str] = frozenset()
    has_folder: bool = False  # a project folder that stays in sessions' `cwd`
    open_session: bool = False
    display: tuple[str, ...] = ()  # what goes, for the y/N list


def removal_set(
    conn: sqlite3.Connection, ref: str, *, transcripts: Path, with_dependents: bool = False
) -> RemovalSet:
    """What forgetting `ref` (`f13`, `e3`, `p4`, `t7`, `c7`, `v41`, `l7`, `d2`, `s41`)
    removes; read-only.

    Raises InvalidOperation for a malformed or unsupported ref (and for a used domain),
    RecordNotFound for an unknown one, HasDependentsError for an episode with dependents
    unless `with_dependents`. `transcripts` is the copies folder (a session's entry uuids)."""
    domain = _DOMAIN.fullmatch(ref)  # domains have no RecordKind
    if domain is not None:
        if int(domain[1]) > MAX_ID:  # SQLite can't hold it (wave 2, A1.11: OverflowError)
            raise InvalidOperation(f"{ref!r} is not a record id (like f13, e3, p4 or s41)")
        return _domain(conn, int(domain[1]))
    try:
        kind, record_id = parse_display_id(ref)
    except ValueError:
        raise InvalidOperation(f"{ref!r} is not a record id (like f13, e3, p4 or s41)") from None
    if kind is RecordKind.RUN:
        raise InvalidOperation("runs can't be forgotten; undo one with `memjoin revert`")
    if kind is RecordKind.SESSION:
        return _session(conn, record_id, transcripts, with_dependents)
    table = _KIND_TABLE.get(kind)
    if table is None:
        raise InvalidOperation(f"forgetting {kind} records is not supported")
    if conn.execute(f"SELECT 1 FROM {table} WHERE id = ?", (record_id,)).fetchone() is None:
        raise RecordNotFound(f"no record {ref}")
    if kind is RecordKind.EPISODE:
        return _episode(conn, record_id, with_dependents)
    if kind is RecordKind.CONCEPT:
        return _concept(conn, record_id)
    if kind is RecordKind.EVIDENCE:
        pieces = _chain(conn, "concept_evidence", record_id)
        heads = {_head(conn, c) for c in _ids_in(conn, "concept_evidence", "concept_id", pieces)}
        return _finish(conn, {"concept_evidence": pieces}, recompute=heads)
    if kind is RecordKind.RELATION:
        return _finish(conn, {"concept_relations": {record_id}})
    if kind is RecordKind.TASK:
        return _finish(conn, {"tasks": {record_id}})
    return _finish(conn, {table: _chain(conn, table, record_id)})


# --- chains ---------------------------------------------------------------------------------


def _chain(conn: sqlite3.Connection, table: str, start: int) -> set[int]:
    """Every version linked to `start` by the table's link columns, either way. A version
    reaches the one it `corrects` only while that one still names it as `corrected_by`: once
    the older one was restored (the correction undone), forgetting the undone version takes it
    and its successors, never the restored original (wave 2, A1.6; owner, 2026-11-12). The
    original still takes the undone versions (`corrects` read downwards)."""
    links = LINKS.get(table, ())
    found, todo = {start}, [start]
    while todo:
        current = todo.pop()
        for column in links:
            if column == "corrects":
                upward = (
                    f"SELECT v.corrects FROM {table} v JOIN {table} o ON o.id = v.corrects "
                    f"WHERE v.id = ? AND o.corrected_by = v.id"
                )
            else:
                upward = f"SELECT {column} FROM {table} WHERE id = ?"
            rows = conn.execute(
                f"SELECT id FROM {table} WHERE {column} = ? UNION {upward}",
                (current, current),
            )
            for (linked,) in rows:
                if linked is not None and linked not in found:
                    found.add(linked)
                    todo.append(linked)
    return found


def _head(conn: sqlite3.Connection, concept_id: int) -> int:
    """The end of a concept's `corrected_by` chain (where its merges went)."""
    seen = set()
    current = concept_id
    while current not in seen:
        seen.add(current)
        row = conn.execute("SELECT corrected_by FROM concepts WHERE id = ?", (current,)).fetchone()
        if row is None or row[0] is None:
            break
        current = row[0]
    return current


def _ids(conn: sqlite3.Connection, sql: str, value: int) -> set[int]:
    return {r[0] for r in conn.execute(sql, (value,))}


def _ids_in(conn: sqlite3.Connection, table: str, column: str, ids: Iterable[int]) -> set[int]:
    wanted = sorted(set(ids))
    if not wanted:
        return set()
    marks = ",".join("?" * len(wanted))
    rows = conn.execute(f"SELECT {column} FROM {table} WHERE id IN ({marks})", wanted)
    return {r[0] for r in rows if r[0] is not None}


def _where_in(conn: sqlite3.Connection, table: str, column: str, ids: Iterable[int]) -> set[int]:
    wanted = sorted(set(ids))
    if not wanted:
        return set()
    marks = ",".join("?" * len(wanted))
    rows = conn.execute(f"SELECT id FROM {table} WHERE {column} IN ({marks})", wanted)
    return {r[0] for r in rows}


def _heads(conn: sqlite3.Connection, table: str, ids: set[int], kind: RecordKind) -> set[str]:
    """One display id per chain: its live (or last) version."""
    out, done = set(), set()
    for record_id in sorted(ids):
        if record_id in done:
            continue
        chain = _chain(conn, table, record_id)
        done |= chain
        out.add(display_id(kind, _newest(conn, table, chain)))
    return out


def _newest(conn: sqlite3.Connection, table: str, chain: set[int]) -> int:
    if "corrected_by" not in LINKS.get(table, ()):
        return max(chain)
    marks = ",".join("?" * len(chain))
    row = conn.execute(
        f"SELECT id FROM {table} WHERE id IN ({marks}) AND corrected_by IS NULL ORDER BY id DESC",
        sorted(chain),
    ).fetchone()
    return int(row[0]) if row else max(chain)


def _by_kind(dependents: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(dependents), key=lambda d: (d[0], int(d[1:]))))


# --- per kind -------------------------------------------------------------------------------


def _episode(conn: sqlite3.Connection, episode_id: int, with_dependents: bool) -> RemovalSet:
    episodes = _chain(conn, "episodes", episode_id)
    facts: set[int] = set()
    tasks: set[int] = set()
    children: set[int] = set()
    todo = list(episodes)
    seen = set(episodes)
    while todo:
        current = todo.pop()
        facts |= _ids(conn, "SELECT id FROM facts WHERE episode_id = ?", current)
        tasks |= _ids(conn, "SELECT id FROM tasks WHERE episode_id = ?", current)
        for child in _ids(conn, "SELECT id FROM episodes WHERE parent_id = ?", current):
            for version in _chain(conn, "episodes", child):
                if version not in seen:
                    seen.add(version)
                    children.add(version)
                    todo.append(version)
    fact_chains: set[int] = set()
    for f in facts:
        fact_chains |= _chain(conn, "facts", f)
    if (fact_chains or tasks or children) and not with_dependents:
        raise HasDependentsError(
            _by_kind(
                _heads(conn, "episodes", children, RecordKind.EPISODE)
                | _heads(conn, "facts", fact_chains, RecordKind.FACT)
                | {display_id(RecordKind.TASK, t) for t in tasks}
            )
        )
    every_episode = episodes | children
    people: set[int] = set()
    for e in every_episode:
        for p in _ids(conn, "SELECT id FROM people WHERE episode_id = ?", e):
            people |= _chain(conn, "people", p)
    return _finish(
        conn,
        {"facts": fact_chains, "episodes": every_episode, "people": people, "tasks": tasks},
    )


def _concept(conn: sqlite3.Connection, concept_id: int) -> RemovalSet:
    concepts = _chain(conn, "concepts", concept_id)
    evidence: set[int] = set()
    for piece in _where_in(conn, "concept_evidence", "concept_id", concepts):
        evidence |= _chain(conn, "concept_evidence", piece)
    relations = _where_in(conn, "concept_relations", "from_id", concepts) | _where_in(
        conn, "concept_relations", "to_id", concepts
    )
    head = _head(conn, concept_id)
    merged = sorted(concepts - {head})
    note = []
    if merged:
        ids = ", ".join(display_id(RecordKind.CONCEPT, c) for c in merged)
        if concept_id != head:
            note.append(
                f"{display_id(RecordKind.CONCEPT, concept_id)} was merged into "
                f"{display_id(RecordKind.CONCEPT, head)}; forgetting removes "
                f"{display_id(RecordKind.CONCEPT, head)} and these merged concepts: {ids}"
            )
        else:
            note.append(f"merged concepts: {ids}")
    return _finish(
        conn,
        {"concepts": concepts, "concept_evidence": evidence, "concept_relations": relations},
        notes=note,
    )


def _domain(conn: sqlite3.Connection, domain_id: int) -> RemovalSet:
    ref = f"d{domain_id}"
    if conn.execute("SELECT 1 FROM domains WHERE id = ?", (domain_id,)).fetchone() is None:
        raise RecordNotFound(f"no record {ref}")
    domains = _chain(conn, "domains", domain_id)
    users = (
        _heads(
            conn,
            "concepts",
            _where_in(conn, "concepts", "domain_id", domains),
            RecordKind.CONCEPT,
        )
        | _heads(conn, "facts", _where_in(conn, "facts", "domain_id", domains), RecordKind.FACT)
        | {display_id(RecordKind.TASK, t) for t in _where_in(conn, "tasks", "domain_id", domains)}
    )
    if users:
        raise InvalidOperation(
            f"{ref} is still used by {', '.join(_by_kind(users))}; forget these first"
        )
    return _finish(conn, {"domains": domains})


# --- the set --------------------------------------------------------------------------------


def _finish(
    conn: sqlite3.Connection,
    sets: Mapping[str, set[int]],
    *,
    recompute: Iterable[int] = (),
    notes: Iterable[str] = (),
    anchors: Iterable[str] = (),
) -> RemovalSet:
    uuids: set[str] = set()
    found: list[str] = list(anchors)
    display: list[str] = []
    sources: set[int] = set()
    has_folder = False
    for table in ("domains", "episodes", "people", "facts", "tasks", "concepts"):
        rows = _rows(conn, table, sets.get(table, set()))
        older = _older_versions(table, rows)
        for row in rows:
            uuids.add(row["uuid"])
            found += _anchors_of(table, row)
            if table == "episodes" and row["path"]:
                has_folder = True
            if row["id"] not in older:
                continue  # an older version: counted on its newest one's line
            n = older[row["id"]]
            more = f" (+{n} older version{'s' if n > 1 else ''})" if n else ""
            display.append(f"{_ref(table, row['id'])} {_label(table, row)}{more}")
    for table in ("concept_evidence", "concept_relations"):
        rows = _rows(conn, table, sets.get(table, set()))
        uuids |= {r["uuid"] for r in rows}
        sources |= {r["session_id"] for r in rows if r["session_id"]}
        if table == "concept_relations" and rows and not sets.get("concepts"):
            display += [
                f"{_ref(table, r['id'])} c{r['from_id']} {r['kind']} c{r['to_id']}" for r in rows
            ]
        if table == "concept_evidence" and rows and not sets.get("concepts"):
            display += [f"{_ref(table, r['id'])} {' '.join(r['note'].split())}" for r in rows]
    counts = [
        (len(sets.get("concept_evidence", ())), "evidence pieces"),
        (len(sets.get("concept_relations", ())), "relations"),
        (_span_count(conn, sets.get("tasks", set())), "time spans of the tasks"),
    ]
    if sets.get("concepts"):
        display += [f"{n} {what}" for n, what in counts[:2] if n]
    display += [f"{n} {what}" for n, what in counts[2:] if n]
    display += list(notes)
    event_rows = _events(conn, sets)
    for row in event_rows:
        uuids.add(row["uuid"])
        if row["excerpt"]:
            found.append(row["excerpt"])
        if row["session_id"]:
            sources.add(row["session_id"])
    texts, short = _anchors(found)
    return RemovalSet(
        facts=frozenset(sets.get("facts", ())),
        episodes=frozenset(sets.get("episodes", ())),
        people=frozenset(sets.get("people", ())),
        tasks=frozenset(sets.get("tasks", ())),
        concepts=frozenset(sets.get("concepts", ())),
        evidence=frozenset(sets.get("concept_evidence", ())),
        relations=frozenset(sets.get("concept_relations", ())),
        domains=frozenset(sets.get("domains", ())),
        events=frozenset(r["id"] for r in event_rows),
        uuids=frozenset(uuids),
        texts=texts,
        unscannable=short,
        source_sessions=frozenset(sources),
        recompute=frozenset(recompute),
        has_folder=has_folder,
        display=tuple(display),
    )


def _older_versions(table: str, rows: list[sqlite3.Row]) -> dict[int, int]:
    """Each listed row (a chain's newest version in the set) → how many older versions of it
    the set also removes, so the y/N list accounts for every record (slice 6 fix 17f)."""
    if "corrected_by" not in LINKS.get(table, ()):
        return {r["id"]: 0 for r in rows}
    successor = {r["id"]: r["corrected_by"] for r in rows}
    counts = {i: 0 for i, nxt in successor.items() if nxt not in successor}
    for record_id, nxt in successor.items():
        if record_id in counts:
            continue
        seen = {record_id}
        while nxt in successor and nxt not in counts and nxt not in seen:
            seen.add(nxt)
            nxt = successor[nxt]
        if nxt in counts:
            counts[nxt] += 1
        else:  # a cycle, never written by Memory: list the row itself
            counts[record_id] = 0
    return counts


def _ref(table: str, record_id: int) -> str:
    return f"d{record_id}" if table == "domains" else display_id(_TABLE_KIND[table], record_id)


def _rows(conn: sqlite3.Connection, table: str, ids: set[int]) -> list[sqlite3.Row]:
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    return conn.execute(
        f"SELECT * FROM {table} WHERE id IN ({marks}) ORDER BY id DESC", sorted(ids)
    ).fetchall()


def _anchors_of(table: str, row: sqlite3.Row) -> list[str]:
    if table == "facts":
        return [row["text"]]
    if table in ("episodes", "tasks"):
        return [row["title"]]
    if table == "people":  # name and role apart: the pair rarely occurs verbatim
        return [row["name"], row["role"]]
    if table == "concepts":
        aliases = []
        with contextlib.suppress(ValueError, TypeError):
            aliases = [a for a in json.loads(row["aliases"] or "[]") if isinstance(a, str)]
        return [row["name"], *aliases]
    return [row["name"]]  # domains


def _label(table: str, row: sqlite3.Row) -> str:
    if table == "people":
        text = f"{row['name']}, {row['role']}"
    elif table == "facts":
        text = str(row["text"])
    elif table in ("episodes", "tasks"):
        text = str(row["title"])
    else:  # concepts, domains
        text = str(row["name"])
    return " ".join(text.split())


def _span_count(conn: sqlite3.Connection, tasks: set[int]) -> int:
    if not tasks:
        return 0
    marks = ",".join("?" * len(tasks))
    sql = f"SELECT count(*) FROM task_spans WHERE task_id IN ({marks})"
    return int(conn.execute(sql, sorted(tasks)).fetchone()[0])


_EVENT_FIELDS = "id, uuid, excerpt, session_id"


def _events(conn: sqlite3.Connection, sets: Mapping[str, set[int]]) -> list[sqlite3.Row]:
    """The removed rows' events, plus the events their own writes left on records that stay
    (wave 2, A1.R1): a keyed add's `ended` on the old holder (`replaced by fN`) and a
    correction's `corrected` on the version it corrected, when that one stays (restored after
    a revert, A1.6). Both carry the forgotten version's excerpt and reason. People have no
    API that corrects them, so no such event."""
    out: dict[int, sqlite3.Row] = {}
    for table, column in _EVENT_COLUMN.items():
        ids = sorted(sets.get(table, set()))
        if ids:
            marks = ",".join("?" * len(ids))
            for row in conn.execute(
                f"SELECT {_EVENT_FIELDS} FROM record_events WHERE {column} IN ({marks})", ids
            ):
                out[row["id"]] = row
    for row in _companions(conn, sets):
        out.setdefault(row["id"], row)
    return [out[k] for k in sorted(out)]


def _companions(conn: sqlite3.Connection, sets: Mapping[str, set[int]]) -> list[sqlite3.Row]:
    """Tied to the write by event id: `add_fact` writes the new fact's `created`, then the old
    holder's `ended`; `correct` writes the old version's `corrected`, then the new one's
    `created`. Matching by reason or time alone would take a user's own end that happens to
    say `replaced by f2`, or a second correction in the same second (a user's end written right
    after the fact, in the same second, with that exact reason is the one case not told apart)."""
    found: list[sqlite3.Row] = []
    for table, column in (("facts", "fact_id"), ("episodes", "episode_id")):
        removed = sets.get(table, set())
        for version_id in sorted(removed):
            created = _created(conn, column, version_id)
            if created is None:
                continue
            corrects = conn.execute(
                f"SELECT corrects FROM {table} WHERE id = ?", (version_id,)
            ).fetchone()[0]
            if corrects is not None and corrects not in removed:
                found += conn.execute(
                    f"SELECT {_EVENT_FIELDS} FROM record_events WHERE id = ? AND {column} = ? "
                    "AND action = 'corrected'",
                    (created - 1, corrects),
                ).fetchall()
            if table == "facts":
                found += conn.execute(
                    f"SELECT {_EVENT_FIELDS} FROM record_events WHERE id = ? AND action = 'ended' "
                    "AND fact_id IS NOT NULL AND fact_id != ? AND reason = ? AND recorded_at = "
                    "(SELECT recorded_at FROM record_events WHERE id = ?)",
                    (
                        created + 1,
                        version_id,
                        f"replaced by {display_id(RecordKind.FACT, version_id)}",
                        created,
                    ),
                ).fetchall()
    return found


def _created(conn: sqlite3.Connection, column: str, record_id: int) -> int | None:
    """The id of the record's `created` event."""
    row = conn.execute(
        f"SELECT id FROM record_events WHERE {column} = ? AND action = 'created' "
        "ORDER BY id LIMIT 1",
        (record_id,),
    ).fetchone()
    return None if row is None else int(row[0])


def _anchors(values: Iterable[str]) -> tuple[tuple[str, ...], int]:
    """Deduped, sorted anchors of at least `MIN_ANCHOR` characters (spacing collapsed for the
    count only; the scan normalises), and how many distinct ones were too short."""
    kept: set[str] = set()
    short: set[str] = set()
    for value in values:
        stripped = str(value).strip()
        if not stripped:
            continue
        (kept if len(" ".join(stripped.split())) >= MIN_ANCHOR else short).add(stripped)
    return tuple(sorted(kept)), len(short)


def _session(
    conn: sqlite3.Connection, session_id: int, transcripts: Path, with_dependents: bool = False
) -> RemovalSet:
    row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    ref = display_id(RecordKind.SESSION, session_id)
    if row is None:
        raise RecordNotFound(f"no record {ref}")
    if row["forgotten_at"] is not None:
        raise InvalidOperation(f"{ref} is already forgotten")
    if row["status"] == "running":
        raise InvalidOperation(f"{ref} is being consolidated; forget it after the run")
    sources = []
    with contextlib.suppress(ValueError):  # an id that is no file name: no copy of ours
        sources.append(copy_path(transcripts, row["ext_id"]))
    if row["transcript_src"]:
        sources.append(Path(row["transcript_src"]))
    entries: frozenset[str] = frozenset()
    for source in sources:  # both: a stale copy misses the newest entries of an open one
        if source.is_file():
            entries |= _entry_uuids(source)
    # A fork keeps the lines it shares with its parent: they are the parent's (owner,
    # 2026-11-13, A1.R5); forgetting the parent takes them.
    kept = ""
    forks = Forks(conn, transcripts)
    parent = forks.parent_of(session_id)
    if parent is not None:
        shared = entries & forks.copy_uuids(parent)
        entries -= shared
        if shared:
            kept = f" · keeps {len(shared)} lines it shares with s{parent}"
    summary = f" · summary: {' '.join(row['summary'].split())}" if row["summary"] else ""
    line = f"{ref} {row['cwd'] or ''}{summary}{kept}".rstrip()
    sets, recompute = _learned(conn, session_id) if with_dependents else ({}, set())
    found = _finish(
        conn, sets, recompute=recompute, anchors=[row["summary"]] if row["summary"] else []
    )
    return replace(
        found,
        uuids=found.uuids | {row["uuid"]},
        session=session_id,
        session_uuid=row["uuid"],
        entry_uuids=entries,
        open_session=row["ended_at"] is None,  # going, whatever the queue state
        display=(line, *found.display),
    )


def _learned(conn: sqlite3.Connection, session_id: int) -> tuple[dict[str, set[int]], set[int]]:
    """The records learned only from the session (see the module doc), and the concept heads
    whose level is recomputed once its evidence goes."""

    def candidates(table: str) -> set[int]:
        column = _EVENT_COLUMN[table]
        return _ids(
            conn,
            f"SELECT DISTINCT {column} FROM record_events "
            f"WHERE session_id = ? AND {column} IS NOT NULL",
            session_id,
        )

    def only_here(table: str, chain: set[int]) -> bool:
        column = _EVENT_COLUMN[table]
        ids = sorted(chain)
        marks = ",".join("?" * len(ids))
        events = [
            r[0]
            for r in conn.execute(
                f"SELECT session_id FROM record_events WHERE {column} IN ({marks})", ids
            )
        ]
        if table in ("concept_evidence", "concept_relations"):
            rows = [
                r[0]
                for r in conn.execute(f"SELECT session_id FROM {table} WHERE id IN ({marks})", ids)
            ]
            return all(s == session_id for s in rows + events)
        return bool(events) and all(s == session_id for s in events)

    def chains(table: str, starts: Iterable[int]) -> set[int]:
        out: set[int] = set()
        for start in sorted(starts):
            if start not in out:
                chain = _chain(conn, table, start)
                if only_here(table, chain):
                    out |= chain
        return out

    facts = chains("facts", candidates("facts"))
    people = chains("people", candidates("people"))
    evidence = chains(
        "concept_evidence",
        _ids(conn, "SELECT id FROM concept_evidence WHERE session_id = ?", session_id),
    )
    relations = chains(
        "concept_relations",
        _ids(conn, "SELECT id FROM concept_relations WHERE session_id = ?", session_id),
    )
    episodes = chains("episodes", candidates("episodes"))
    changed = True
    while changed:  # an episode goes only with everything in it; a kept child keeps its parent
        changed = False
        for e in sorted(episodes):
            inside = (
                _ids(conn, "SELECT id FROM facts WHERE episode_id = ?", e) <= facts
                and _ids(conn, "SELECT id FROM people WHERE episode_id = ?", e) <= people
                and not _ids(conn, "SELECT id FROM tasks WHERE episode_id = ?", e)
                and _ids(conn, "SELECT id FROM episodes WHERE parent_id = ?", e) <= episodes
            )
            if not inside:
                episodes -= _chain(conn, "episodes", e)
                changed = True
                break
    concepts: set[int] = set()
    for chain in {frozenset(_chain(conn, "concepts", c)) for c in candidates("concepts")}:
        if not only_here("concepts", set(chain)):
            continue
        pieces = _where_in(conn, "concept_evidence", "concept_id", chain)
        links = _where_in(conn, "concept_relations", "from_id", chain) | _where_in(
            conn, "concept_relations", "to_id", chain
        )
        if pieces <= evidence and links <= relations:
            concepts |= chain
    heads = {_head(conn, c) for c in _ids_in(conn, "concept_evidence", "concept_id", evidence)}
    sets = {
        "facts": facts,
        "people": people,
        "episodes": episodes,
        "concepts": concepts,
        "concept_evidence": evidence,
        "concept_relations": relations,
    }
    return {k: v for k, v in sets.items() if v}, heads - concepts


def _entry_uuids(path: Path) -> frozenset[str]:
    found = set()
    with path.open("rb") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except ValueError, RecursionError:
                continue
            if isinstance(entry, dict) and isinstance(entry.get("uuid"), str):
                found.add(entry["uuid"])
    return frozenset(found)


# --- the delete -----------------------------------------------------------------------------

_DELETE_ORDER = (
    "concept_relations",
    "concept_evidence",
    "concepts",
    "people",
    "facts",
    "tasks",
    "episodes",
    "domains",
)
_SET_FIELD = {
    "concept_relations": "relations",
    "concept_evidence": "evidence",
    "concepts": "concepts",
    "people": "people",
    "facts": "facts",
    "tasks": "tasks",
    "episodes": "episodes",
    "domains": "domains",
}


def delete(conn: sqlite3.Connection, rs: RemovalSet, *, clock: Clock, live: bool = True) -> None:
    """Delete the set in one transaction, with `secure_delete` on (deleted content is
    overwritten) and the foreign keys checked at commit against the state before: a dangling
    reference that was already there doesn't block a forget, a new one rolls everything back.
    Idempotent. `live=False` is a backup copy: an older schema (tables and columns it lacks are
    skipped), no level recompute. Who writes `forgotten_lines`/`forgotten_entries`: the
    forget flow, before this (cycle 11). `scrub_file` then clears the file itself."""
    if conn.in_transaction:
        raise StorageError("forget needs a connection with no open transaction")
    tables = _table_columns(conn)
    secure = conn.execute("PRAGMA secure_delete").fetchone()[0]
    conn.execute("PRAGMA secure_delete = ON")
    try:
        before = _violations(conn)
        conn.execute("BEGIN IMMEDIATE")
        try:
            if live:
                check_live(conn)
            conn.execute("PRAGMA defer_foreign_keys = ON")
            _delete_rows(conn, rs, tables)
            _scrub_refs(conn, rs, tables)
            _clear_sessions(conn, rs, tables, clock)
            if live:
                if "forgotten" in tables:
                    forgotten.add(conn, format_instant(clock.now()), rs.uuids)
                kn = Knowledge(conn, clock, savepoints=True)
                for concept_id in sorted(rs.recompute):
                    kn.recompute_level(concept_id)
            for fts in ("search_words", "search_trigrams"):
                if fts in tables:
                    conn.execute(f"INSERT INTO {fts} ({fts}) VALUES ('rebuild')")
            new = _violations(conn) - before
            if new:
                where = ", ".join(sorted({f"{t} → {parent}" for t, _, parent, _ in new})[:5])
                raise StorageError(
                    f"forget would leave broken references ({where}); nothing deleted"
                )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.execute(f"PRAGMA secure_delete = {int(secure)}")


def _table_columns(conn: sqlite3.Connection) -> dict[str, set[str]]:
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    return {n: {c[1] for c in conn.execute(f"PRAGMA table_info({n})")} for n in names}


def _violations(conn: sqlite3.Connection) -> set[tuple[str, int | None, str, int]]:
    """(table, rowid, parent, key); the rowid is None in a WITHOUT ROWID table."""
    return {(r[0], r[1], r[2], r[3]) for r in conn.execute("PRAGMA foreign_key_check")}


def _delete_rows(conn: sqlite3.Connection, rs: RemovalSet, tables: Mapping[str, set[str]]) -> None:
    if "record_events" in tables and rs.events:
        _delete_ids(conn, "record_events", "id", rs.events)
    if "task_spans" in tables and rs.tasks:
        _delete_ids(conn, "task_spans", "task_id", rs.tasks)
    if "project_folders" in tables and rs.episodes:
        _delete_ids(conn, "project_folders", "episode_id", rs.episodes)
    for table in _DELETE_ORDER:
        ids = getattr(rs, _SET_FIELD[table])
        if table in tables and ids:
            # By uuid: the same records in a backup have other ids only if ids were reused,
            # never the same uuid.
            _delete_uuids(conn, table, rs.uuids)


def _delete_ids(conn: sqlite3.Connection, table: str, column: str, ids: Iterable[int]) -> None:
    wanted = sorted(ids)
    for start in range(0, len(wanted), 500):
        chunk = wanted[start : start + 500]
        marks = ",".join("?" * len(chunk))
        conn.execute(f"DELETE FROM {table} WHERE {column} IN ({marks})", chunk)


def _delete_uuids(conn: sqlite3.Connection, table: str, uuids: Iterable[str]) -> None:
    wanted = sorted(uuids)
    for start in range(0, len(wanted), 500):
        chunk = wanted[start : start + 500]
        marks = ",".join("?" * len(chunk))
        conn.execute(f"DELETE FROM {table} WHERE uuid IN ({marks})", chunk)


def removed_refs(rs: RemovalSet) -> frozenset[str]:
    """Every display id the set removes (`injection_log.refs` loses exactly these)."""
    refs = set()
    for field, kind in (
        ("facts", RecordKind.FACT),
        ("episodes", RecordKind.EPISODE),
        ("people", RecordKind.PERSON),
        ("tasks", RecordKind.TASK),
        ("concepts", RecordKind.CONCEPT),
        ("evidence", RecordKind.EVIDENCE),
        ("relations", RecordKind.RELATION),
    ):
        refs |= {display_id(kind, i) for i in getattr(rs, field)}
    refs |= {f"d{i}" for i in rs.domains}
    if rs.session is not None:
        refs.add(display_id(RecordKind.SESSION, rs.session))
    return frozenset(refs)


def _scrub_refs(conn: sqlite3.Connection, rs: RemovalSet, tables: Mapping[str, set[str]]) -> None:
    if "injection_log" not in tables:
        return
    gone = removed_refs(rs)
    if not gone:
        return
    ordered = sorted(gone)
    rows = []
    for start in range(0, len(ordered), 200):  # a cheap SQL prefilter, then exact ids
        chunk = ordered[start : start + 200]
        where = " OR ".join("refs LIKE ?" for _ in chunk)
        rows += conn.execute(
            f"SELECT id, refs FROM injection_log WHERE {where}",
            [f'%"{ref}"%' for ref in chunk],
        ).fetchall()
    rows = list({row[0]: row for row in rows}.values())
    for row in rows:
        try:
            refs = json.loads(row[1])
        except ValueError:
            continue
        if not isinstance(refs, list) or not any(r in gone for r in refs):
            continue
        kept = [r for r in refs if r not in gone]  # exact ids, order kept
        conn.execute("UPDATE injection_log SET refs = ? WHERE id = ?", (json.dumps(kept), row[0]))


def _clear_sessions(
    conn: sqlite3.Connection, rs: RemovalSet, tables: Mapping[str, set[str]], clock: Clock
) -> None:
    columns = tables.get("sessions", set())
    if rs.source_sessions and "summary" in columns:
        ids = sorted(rs.source_sessions)
        marks = ",".join("?" * len(ids))
        conn.execute(
            f"UPDATE sessions SET summary = NULL WHERE id IN ({marks}) AND summary IS NOT NULL",
            ids,
        )
    if rs.session is None or not columns:
        return
    uuid = rs.session_uuid
    if uuid is None:  # a set from before `session_uuid` held the session's uuid only
        if len(rs.uuids) != 1:
            raise StorageError("a session's removal set without its uuid")
        uuid = next(iter(rs.uuids))
    changes = {"status": "'skipped'", "summary": "NULL", "copied_at": "NULL"}
    for optional in ("claimed_at", "transcript_src"):
        if optional in columns:
            changes[optional] = "NULL"
    assignments = ", ".join(f"{k} = {v}" for k, v in changes.items())
    conn.execute(f"UPDATE sessions SET {assignments} WHERE uuid = ?", (uuid,))
    if "forgotten_at" in columns:
        conn.execute(
            "UPDATE sessions SET forgotten_at = ? WHERE uuid = ? AND forgotten_at IS NULL",
            (format_instant(clock.now()), uuid),
        )


def scrub_file(conn: sqlite3.Connection) -> bool:
    """Leave no deleted bytes in the files: checkpoint the WAL into the database and empty it,
    rewrite the database (`VACUUM`), checkpoint again. All three always run; False when a
    checkpoint was busy (another connection reads the WAL, so its copy of the old pages stays
    until a later run: `memjoin forget --finish`)."""
    if conn.in_transaction:
        raise StorageError("forget needs a connection with no open transaction")
    try:
        first = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        conn.execute("VACUUM")
        second = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    except sqlite3.OperationalError as exc:
        if is_busy(exc):  # another connection's lock: busy, like a checkpoint (wave 2, A1.13)
            return False
        raise StorageError(
            f"the database file couldn't be rewritten ({type(exc).__name__}); "
            "memjoin forget --finish retries"
        ) from exc
    return not (first and first[0]) and not (second and second[0])
