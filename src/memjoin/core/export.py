"""The Markdown export (design chunk 10, "Export"): readable files for the owner, never read by
Claude. This module renders text only; writing the files and committing them is the CLI's job.

- **Deterministic for a given database and day:** record states (`current`, `check`,
  `upcoming`, `past`) are computed for today's local date, so the same database renders the
  same bytes on the same day; nothing records when the export ran. Dates are `YYYY-MM-DD`,
  confidence has two decimals, every line ends with `\\n`, one final newline per file.
- **Every file is always rendered**, even when empty, so a writer overwrites stale content
  (a record made non-sensitive again, or forgotten).
- **Sensitive records go only to `sensitive.md`** (git-ignored): a fact or episode flagged
  sensitive, and every older version of one that was ever flagged (only an unflagged live
  version is public again); anything whose episode's live chain holds a sensitive episode
  (people have no flag of their own); and sessions whose folder is inside the folder of any
  sensitive project version, retracted or moved ones included (the folder alone can name it).
- Stored text is collapsed to one line without control characters; event excerpts and hidden
  keywords are not exported.
"""

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from datetime import tzinfo

from memjoin.core import export_more
from memjoin.core.clock import Clock, local_date, parse_instant
from memjoin.core.export_text import Section, Split, doc, join, one_line, quote
from memjoin.core.ids import RecordKind, display_id
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, Episode, Fact, Memory, Person
from memjoin.core.records import State
from memjoin.core.sensitivity import Sensitivity

ALL_STATES = frozenset(State)
_STATE_ORDER = {
    s: i for i, s in enumerate((State.CURRENT, State.CHECK, State.UPCOMING, State.PAST))
}
SENSITIVE_TITLE = "# Sensitive (never committed)"
# Every file `export_files` writes, in its order: what git may stage is named, never globbed
# (wave 2, A6.9). `sensitive.md` is written, never staged.
EXPORT_FILES = (
    "profile.md",
    "facts.md",
    "knowledge.md",
    "learning.md",
    "time.md",
    "sessions.md",
    "runs.md",
    "sensitive.md",
)


_RECORD_LINE = re.compile(r"^\s*- ([a-z][0-9]+)\b", re.MULTILINE)


def record_ids(text: str) -> set[str]:
    """The display ids that start a record line (`- f12 …`) in an export file. An id quoted
    inside a line (`in e3`) doesn't count; a line of text that happens to start that way only
    makes a needless reset, the safe side (wave 2, A1.8)."""
    return set(_RECORD_LINE.findall(text))


def export_files(
    conn: sqlite3.Connection, clock: Clock, zone: tzinfo | None, *, card: str = ""
) -> dict[str, str]:
    """File name → content for every export file, sensitive split applied. `card` is the card
    the CLI builds (core can't); without one, `profile.md` says nothing is stored."""
    memory = Memory(conn, clock, zone)
    kn = Knowledge(conn, clock)
    sensitive = Sensitivity(memory)
    facts = _facts(conn, memory, sensitive)
    sessions = _sessions(conn, memory, zone, sensitive)
    learning = export_more.learning_part(memory, kn, sensitive.in_sensitive_episode)
    tasks = export_more.time_part(conn, memory, zone)
    private = facts.private + sessions.private + learning.private + tasks.private
    return {
        "profile.md": doc("# Profile", export_more.profile(card), export_more.PROFILE_INTRO),
        "facts.md": doc("# Facts and episodes", facts.public),
        "knowledge.md": doc("# Knowledge", export_more.knowledge(conn, kn, zone)),
        "learning.md": doc("# Learning", learning.public),
        "time.md": doc("# Time", tasks.public),
        "sessions.md": doc("# Sessions", sessions.public),
        "runs.md": doc("# Consolidation runs", _runs(conn, zone)),
        "sensitive.md": doc(SENSITIVE_TITLE, private),
    }


# --- facts.md -------------------------------------------------------------------------------


def _reasons(conn: sqlite3.Connection, column: str, action: str) -> dict[int, str]:
    rows = conn.execute(
        f"SELECT {column} AS rid, reason FROM record_events WHERE {column} IS NOT NULL "
        f"AND action = ? ORDER BY id",
        (action,),
    )
    return {r["rid"]: r["reason"] for r in rows if r["reason"]}  # the latest one wins


def _period(record: Fact | Episode | Person) -> list[str]:
    p = record.period
    return [
        f"from {p.valid_from.isoformat()}" if p.valid_from else "",
        f"until {p.valid_to.isoformat()}" if p.valid_to else "",
        f"expected end {p.expected_end.isoformat()}" if p.expected_end else "",
    ]


def _facts(conn: sqlite3.Connection, memory: Memory, sensitive: Sensitivity) -> Split:
    fact_versions = sensitive.facts
    episode_versions = sensitive.episodes
    person_versions = memory.person_versions()
    ended = {
        "fact_id": _reasons(conn, "fact_id", "ended"),
        "episode_id": _reasons(conn, "episode_id", "ended"),
    }
    retracted = {
        "fact_id": _reasons(conn, "fact_id", "retracted"),
        "episode_id": _reasons(conn, "episode_id", "retracted"),
        "person_id": _reasons(conn, "person_id", "retracted"),
    }
    domains = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM domains")}

    def live_ref(episode_id: int | None) -> str:
        if episode_id is None:
            return ""
        return f"in {display_id(RecordKind.EPISODE, sensitive.live_id(episode_id))}"

    groups: dict[str, tuple[list[str], list[str]]] = {}

    def add(group: str, line: str, secret: bool) -> None:
        groups.setdefault(group, ([], []))[1 if secret else 0].append(line)

    # current groups
    for e, state in sorted(memory.episodes(states=ALL_STATES), key=_order):
        line = join(
            f"- {display_id(RecordKind.EPISODE, e.id)} {e.kind}: {one_line(e.title)}",
            state,
            f"folder {', '.join(map(one_line, e.folders))}" if e.folders else "",
            *_period(e),
            live_ref(e.parent_id),
            f"ended: {quote(ended['episode_id'].get(e.id))}"
            if e.period.valid_to and e.id in ended["episode_id"]
            else "",
            f"uuid {e.uuid}",
        )
        add("## Episodes", line, sensitive.episode(e))
    for person, state in sorted(
        memory.people(states=ALL_STATES, include_sensitive=True), key=_order
    ):
        line = join(
            f"- {display_id(RecordKind.PERSON, person.id)} "
            f"{one_line(person.name)}, {one_line(person.role)}",
            live_ref(person.episode_id),
            state,
            *_period(person),
            f"uuid {person.uuid}",
        )
        add("## People", line, sensitive.person(person))
    live_facts = memory.facts(states=ALL_STATES)
    for category in Category:
        for f, state in sorted((x for x in live_facts if x[0].category is category), key=_order):
            line = join(
                f"- {display_id(RecordKind.FACT, f.id)} {one_line(f.text)}",
                state,
                f"key {one_line(f.key)}" if f.key else "",
                f"confidence {f.confidence:.2f}",
                *_period(f),
                live_ref(f.episode_id),
                f"domain {domains[f.domain_id]}" if f.domain_id in domains else "",
                f"ended: {quote(ended['fact_id'].get(f.id))}"
                if f.period.valid_to and f.id in ended["fact_id"]
                else "",
                f"uuid {f.uuid}",
            )
            add(f"## Facts: {category}", line, sensitive.fact(f))

    # history: corrected and retracted versions, and records under a retracted episode
    shown_episodes = {e.id for e, _ in memory.episodes(states=ALL_STATES)}
    shown_people = {p.id for p, _ in memory.people(states=ALL_STATES, include_sensitive=True)}
    shown_facts = {f.id for f, _ in live_facts}
    history: list[tuple[int, int, str, bool]] = []

    def fate(
        record: Fact | Episode | Person, column: str, shown: set[int], kind: RecordKind
    ) -> str:
        if record.record_status == "corrected" and record.corrected_by is not None:
            return f"corrected by {display_id(kind, record.corrected_by)}"
        if record.record_status == "retracted":
            reason = quote(retracted[column].get(record.id))
            return f"retracted: {reason}" if reason else "retracted"
        if record.id in shown:
            return ""
        parent = record.parent_id if isinstance(record, Episode) else record.episode_id
        if parent is None:
            return "hidden"
        return f"in retracted {display_id(RecordKind.EPISODE, sensitive.live_id(parent))}"

    def versions_of(
        kind_order: int,
    ) -> tuple[Sequence[Fact | Episode | Person], RecordKind, str, set[int]]:
        if kind_order == 0:
            return episode_versions, RecordKind.EPISODE, "episode_id", shown_episodes
        if kind_order == 1:
            return person_versions, RecordKind.PERSON, "person_id", shown_people
        return fact_versions, RecordKind.FACT, "fact_id", shown_facts

    for kind_order in range(3):
        versions, kind, column, shown = versions_of(kind_order)
        for record in versions:
            what = fate(record, column, shown, kind)
            if not what:
                continue
            if isinstance(record, Fact):
                text, secret = one_line(record.text), sensitive.fact(record)
            elif isinstance(record, Episode):
                text = f"{record.kind}: {one_line(record.title)}"
                secret = sensitive.episode(record)
            else:
                text = f"{one_line(record.name)}, {one_line(record.role)}"
                secret = sensitive.person(record)
            line = join(f"- {display_id(kind, record.id)} {text}", what, f"uuid {record.uuid}")
            history.append((kind_order, record.id, line, secret))
    for _, _, line, secret in sorted(history):
        add("## History", line, secret)

    result = Split()
    for heading in [
        "## Episodes",
        "## People",
        *(f"## Facts: {c}" for c in Category),
        "## History",
    ]:
        public, private = groups.get(heading, ([], []))
        result.public.append((heading, public))
        result.private.append((heading, private))
    return result


def _order(item: tuple[Fact | Episode | Person, State]) -> tuple[int, int]:
    record, state = item
    return _STATE_ORDER[state], record.id


# --- sessions.md ----------------------------------------------------------------------------


def _sessions(
    conn: sqlite3.Connection, memory: Memory, zone: tzinfo | None, sensitive: Sensitivity
) -> Split:
    public: list[str] = []
    private: list[str] = []
    for row in conn.execute("SELECT * FROM sessions ORDER BY id"):
        line = join(
            f"- {display_id(RecordKind.SESSION, row['id'])} "
            f"{local_date(parse_instant(row['started_at']), zone).isoformat()}",
            row["status"],
            "going" if row["ended_at"] is None else "",
            one_line(row["cwd"]) if row["cwd"] else "",
            f"summary: {one_line(row['summary'])}" if row["summary"] else "",
        )
        (private if sensitive.folder(row["cwd"]) else public).append(line)
    return Split([("## Sessions", public)], [("## Sessions", private)])


# --- runs.md --------------------------------------------------------------------------------


def _runs(conn: sqlite3.Connection, zone: tzinfo | None) -> list[Section]:
    sessions: dict[int, list[int]] = {}
    for r in conn.execute(
        "SELECT DISTINCT run_id, session_id FROM run_sessions ORDER BY run_id, session_id"
    ):
        sessions.setdefault(r["run_id"], []).append(r["session_id"])
    lines = []
    for row in conn.execute("SELECT * FROM consolidation_runs ORDER BY id"):
        stats = json.loads(row["stats"])
        counts = sorted(
            (k, v)
            for k, v in stats.items()
            if isinstance(v, int) and not isinstance(v, bool) and v and k != "batch_tokens"
        )
        rules = Counter(
            str(r.get("rule")) for r in json.loads(row["rejections"]) if isinstance(r, dict)
        )
        reverted = stats.get("reverted_at")
        lines.append(
            join(
                f"- {display_id(RecordKind.RUN, row['id'])} {_day(row['started_at'], zone)}",
                row["status"],
                ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in counts),
                f"batch {stats['batch_tokens']} tokens"
                if type(stats.get("batch_tokens")) is int
                else "",
                "rejected "
                + ", ".join(
                    f"{one_line(rule)} x{n}" if n > 1 else one_line(rule)
                    for rule, n in sorted(rules.items())
                )
                if rules
                else "",
                f"reverted {_day(reverted, zone)}" if isinstance(reverted, str) else "",
                "sessions "
                + ", ".join(display_id(RecordKind.SESSION, s) for s in sessions[row["id"]])
                if row["id"] in sessions
                else "",
            )
        )
    return [("## Runs", lines)]


def _day(instant: str, zone: tzinfo | None) -> str:
    return local_date(parse_instant(instant), zone).isoformat()


__all__ = ["SENSITIVE_TITLE", "export_files", "one_line"]
