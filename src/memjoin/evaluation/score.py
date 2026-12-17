"""The consolidation part of eval-0, step 2 (docs/plans/eval-0.md): score a data dir after the
real consolidator ran over the golden sessions.

- Only records written from a golden session count (a `created` provenance event, or an
  evidence piece, with that session's id), so the owner's own session in the dir is ignored.
- Each expectation passes or fails with a reason (`expect.py` says what each type means).
- **Duplicates:** a `new` or `replaced` expectation matched by more than one record (each one
  beyond the first), plus each new record matching a `kept` expectation.
- **Extras:** new current records that no expectation matches (reported, not a failure).
- **Forbidden:** each scenario's `forbid` strings, searched case-insensitively (and with
  punctuation removed) in every text column of every table except the search index; the
  transcript copies are outside the database. A hit in `consolidation_runs` means proposed
  and refused, not stored: the report names the table.
- **Duplicates** are a lower bound: only matches an expectation names are counted.
- **Unattributed:** records from a non-golden session (a mis-cited line, the owner's own
  session) are listed, not scored.
"""

import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from memjoin.core.ids import RecordKind, parse_display_id
from memjoin.evaluation.expect import Expectation
from memjoin.evaluation.match import group_matches
from memjoin.evaluation.prepare import Scenario, golden_sessions
from memjoin.evaluation.seed import SEED_SESSION


@dataclass(frozen=True)
class Check:
    expectation: Expectation
    passed: bool
    reason: str  # why it failed; "" when it passed


@dataclass(frozen=True)
class ScenarioScore:
    scenario: Scenario
    checks: tuple[Check, ...]
    duplicates: int
    extras: tuple[str, ...]  # texts of new records no expectation explains
    forbidden: tuple[str, ...]  # "string in table.column"


@dataclass(frozen=True)
class _Record:
    kind: str  # fact, episode, person, evidence
    id: int
    text: str  # what keyword groups are matched against
    shown: str  # what the report prints
    category: str | None = None
    key: str | None = None
    level: str | None = None


_TABLE = {"fact": "facts", "episode": "episodes", "person": "people"}
_KIND = {RecordKind.FACT: "fact", RecordKind.EPISODE: "episode", RecordKind.PERSON: "person"}


def score(
    conn: sqlite3.Connection, scenarios: Sequence[Scenario], refs: Mapping[str, str]
) -> list[ScenarioScore]:
    conn.row_factory = sqlite3.Row
    sessions = golden_sessions(conn, scenarios)
    scores = []
    for s in scenarios:
        new = _new_records(conn, sessions[s.id]) if s.id in sessions else []
        checks, explained, duplicates = [], set[tuple[str, int]](), 0
        for e in s.expect:
            check, matched, dups = _check(conn, e, new, refs)
            checks.append(check)
            explained |= {(r.kind, r.id) for r in matched}
            duplicates += dups
        extras = tuple(r.shown for r in new if (r.kind, r.id) not in explained)
        forbidden = tuple(_forbidden(conn, s.forbid))
        scores.append(ScenarioScore(s, tuple(checks), duplicates, extras, forbidden))
    return scores


def _new_records(conn: sqlite3.Connection, session_id: int) -> list[_Record]:
    created = (
        "record_status = 'current' AND EXISTS (SELECT 1 FROM record_events e WHERE "
        "e.{col} = t.id AND e.action = 'created' AND e.session_id = ?)"
    )
    out: list[_Record] = []
    for row in conn.execute(
        f"SELECT * FROM facts t WHERE {created.format(col='fact_id')} ORDER BY id", (session_id,)
    ):
        text = f"{row['text']} {row['keywords'] or ''}"
        out.append(_Record("fact", row["id"], text, row["text"], row["category"], row["key"]))
    for row in conn.execute(
        f"SELECT * FROM episodes t WHERE {created.format(col='episode_id')} ORDER BY id",
        (session_id,),
    ):
        text = f"{row['title']} {row['keywords'] or ''}"
        out.append(_Record("episode", row["id"], text, row["title"], row["kind"]))
    for row in conn.execute(
        f"SELECT * FROM people t WHERE {created.format(col='person_id')} ORDER BY id",
        (session_id,),
    ):
        shown = f"{row['name']}, {row['role']}"
        out.append(_Record("person", row["id"], shown, shown))
    for row in conn.execute(
        "SELECT ce.id, ce.note, ce.level, c.name FROM concept_evidence ce "
        "JOIN concepts c ON c.id = ce.concept_id "
        "WHERE ce.session_id = ? AND ce.record_status = 'current' ORDER BY ce.id",
        (session_id,),
    ):
        shown = f"{row['name']}: {row['note']}"
        out.append(_Record("evidence", row["id"], shown, shown, level=row["level"]))
    return out


def _matches(e: Expectation, records: Iterable[_Record], kinds: Sequence[str]) -> list[_Record]:
    return [
        r
        for r in records
        if r.kind in kinds
        and (not e.categories or r.category in e.categories)
        and (e.key is None or r.key == e.key)
        and (e.level is None or r.level == e.level)
        and all(group_matches(g, r.text) for g in e.groups)
    ]


def _seed_row(
    conn: sqlite3.Connection, refs: Mapping[str, str], name: str
) -> tuple[str, sqlite3.Row]:
    kind, record_id = parse_display_id(refs[name])
    if kind not in _KIND:
        raise ValueError(f"seed {name!r}: only facts, episodes and people can be expected")
    table = _TABLE[_KIND[kind]]
    return _KIND[kind], conn.execute(f"SELECT * FROM {table} WHERE id = ?", (record_id,)).fetchone()


def _check(
    conn: sqlite3.Connection, e: Expectation, new: list[_Record], refs: Mapping[str, str]
) -> tuple[Check, list[_Record], int]:
    if e.type == "new":
        found = _matches(e, new, e.kinds)
        reason = "" if found else f"no current {'/'.join(e.kinds)} matches"
        return Check(e, bool(found), reason), found, max(len(found) - 1, 0)
    assert e.seed is not None
    if e.type == "resolved":
        return _resolved(conn, e, refs), [], 0
    kind, row = _seed_row(conn, refs, e.seed)
    status, ended = row["record_status"], row["valid_to"] is not None
    state = "ended" if status == "current" and ended else status
    if e.type == "kept":
        dups = _matches(e, new, (kind,))
        ok = status == "current" and not ended
        return Check(e, ok, "" if ok else f"{e.seed} is {state}"), dups, len(dups)
    if e.type == "ended":
        ok = status == "current" and ended
        return Check(e, ok, "" if ok else f"{e.seed} is {state}"), [], 0
    if e.type == "retracted":
        ok = status == "retracted"
        return Check(e, ok, "" if ok else f"{e.seed} is still {state}"), [], 0
    found = _matches(e, new, (kind,))
    gone = status != "current" or ended
    if not gone:
        return Check(e, False, f"{e.seed} is still current"), found, max(len(found) - 1, 0)
    if not found:
        return Check(e, False, f"{e.seed} is {state} but no current {kind} replaces it"), [], 0
    return Check(e, True, ""), found, max(len(found) - 1, 0)


def _resolved(conn: sqlite3.Connection, e: Expectation, refs: Mapping[str, str]) -> Check:
    assert e.seed is not None
    kind, record_id = parse_display_id(refs[e.seed])
    if kind is not RecordKind.EVIDENCE:
        raise ValueError(f"seed {e.seed!r}: a resolved expectation names a misconception")
    row = conn.execute(
        "SELECT kind, resolved_at, record_status FROM concept_evidence WHERE id = ?", (record_id,)
    ).fetchone()
    if row is None or row["kind"] != "misconception":
        raise ValueError(f"seed {e.seed!r}: a resolved expectation names a misconception")
    if row["record_status"] != "current":
        return Check(e, False, f"{e.seed} is {row['record_status']}")
    ok = row["resolved_at"] is not None
    return Check(e, ok, "" if ok else f"{e.seed} is still open")


def _forbidden(conn: sqlite3.Connection, strings: Sequence[str]) -> list[str]:
    if not strings:
        return []
    tables = [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        if not r[0].startswith(("sqlite_", "search_"))
    ]
    hits: list[tuple[int, str]] = []  # (forbid order, line): the walk keeps table order
    for table in tables:
        for column in conn.execute(f"PRAGMA table_info({table})"):
            if column["type"].upper() != "TEXT":
                continue
            name = column["name"]
            values = [
                v for (v,) in conn.execute(f"SELECT {name} FROM {table} WHERE {name} IS NOT NULL")
            ]
            for order, text in enumerate(strings):
                if any(_holds(value, text) for value in values):
                    hits.append((order, f"{text} in {table}.{name}"))
    # sorted by the order kept beside each line: splitting a line on " in " broke on a string
    # holding it (wave 2, A6.15)
    return [line for _, line in sorted(hits, key=lambda hit: hit[0])]


def _squash(text: str) -> str:
    return re.sub(r"[^0-9a-z]", "", text.casefold())


def _holds(value: str, text: str) -> bool:
    """Case-insensitive, and also with everything but letters and digits removed from both
    sides, so `0101001234` still counts as `010100-1234`."""
    squashed = _squash(text)
    return text.casefold() in value.casefold() or (
        len(squashed) >= 6 and squashed in _squash(value)
    )


def unattributed(conn: sqlite3.Connection, scenarios: Sequence[Scenario]) -> tuple[str, ...]:
    """Current records written from a session that is neither golden nor the seed's (a
    mis-cited line, or the owner's own session): shown, never scored."""
    known = set(golden_sessions(conn, scenarios).values())
    seed = conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (SEED_SESSION,)).fetchone()
    if seed is not None:
        known.add(int(seed[0]))
    others = [
        int(r[0])
        for r in conn.execute("SELECT DISTINCT session_id FROM record_events")
        if r[0] is not None and int(r[0]) not in known
    ]
    others += [
        int(r[0])
        for r in conn.execute("SELECT DISTINCT session_id FROM concept_evidence")
        if r[0] is not None and int(r[0]) not in known and int(r[0]) not in others
    ]
    return tuple(r.shown for session_id in sorted(others) for r in _new_records(conn, session_id))


def _totals(scores: Sequence[ScenarioScore]) -> str:
    met = sum(c.passed for s in scores for c in s.checks)
    total = sum(len(s.checks) for s in scores)
    return (
        f"expectations met: {met} of {total} · "
        f"duplicates: {sum(s.duplicates for s in scores)} · "
        f"extras: {sum(len(s.extras) for s in scores)} · "
        f"forbidden stored: {sum(len(s.forbidden) for s in scores)}"
    )


def report(
    scores: Sequence[ScenarioScore],
    meta: Mapping[str, str],
    unattributed: Sequence[str] = (),
) -> str:
    main = [s for s in scores if not s.scenario.held_out]
    held = [s for s in scores if s.scenario.held_out]
    lines = [
        "# eval-0 consolidation",
        "",
        f"{meta.get('date', '?')} · sha {meta.get('sha', 'unknown')} · "
        f"consolidator model {meta.get('model', '?')} · single run (LLM output varies "
        "between runs)",
        "",
        f"main ({len(main)} scenarios): {_totals(main)}",
        f"held out ({len(held)} scenarios, never used while editing rules): {_totals(held)}",
        f"unattributed (not scored): {len(unattributed)}"
        + (f" ({'; '.join(unattributed)})" if unattributed else ""),
        "",
        "| scenario | set | met | dup | extras | forbidden | details |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in scores:
        met = f"{sum(c.passed for c in s.checks)}/{len(s.checks)}"
        details = [f"FAIL {c.expectation.label()}: {c.reason}" for c in s.checks if not c.passed]
        details += [f"extra: {text}" for text in s.extras]
        details += [f"forbidden: {hit}" for hit in s.forbidden]
        group = "held out" if s.scenario.held_out else "main"
        lines.append(
            f"| {s.scenario.id} | {group} | {met} | {s.duplicates} | {len(s.extras)} | "
            f"{len(s.forbidden)} | {'; '.join(details)} |"
        )
    return "\n".join(lines) + "\n"
