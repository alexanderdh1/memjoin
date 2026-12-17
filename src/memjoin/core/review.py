"""`memjoin review`: the list the `/memory-review` skill goes through (design "`/memory-review`
(a stopgap, not a pillar)"; slice 6 cycle 15).

Read-only, and nothing is stored: core keeps no review state (no "last reviewed" time, no
queue), every item also resolves without a review, and a skipped item changes nothing. The
skill runs in Claude's main context, so a sensitive record (flagged, or in a sensitive
episode's chain) shows as its id only; its text is in `export/sensitive.md`.

Sections, empty ones left out: `check?` (past the expected end), `unsure` (confidence under
0.6, and observed learning preferences), the last 7 days' runs (rejections by rule, counts
only), sessions to requeue (failed, or skipped by a reverted run), `other` facts, then the
stats line. Near-duplicates wait for a dedupe helper.
"""

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta, tzinfo

from memjoin.core.clock import Clock, format_instant, local_date, parse_instant
from memjoin.core.ids import RecordKind, display_id
from memjoin.core.memory import LIVE, Category, Episode, Fact, Memory
from memjoin.core.records import State
from memjoin.core.render import check_text, fact_text
from memjoin.core.revert import REQUEUABLE
from memjoin.core.sessions import going_mark
from memjoin.core.stats import line, stats
from memjoin.core.tokens import HeuristicTokenCounter, TokenCounter, truncate

UNSURE_BELOW = 0.6
RUN_DAYS = 7
MAX_TOKENS = 1500
_DUPLICATES = "near-duplicates: merge them in chat with fix (no helper yet)"


@dataclass(frozen=True)
class Section:
    title: str
    lines: tuple[str, ...]


def review(conn: sqlite3.Connection, clock: Clock, zone: tzinfo | None) -> list[Section]:
    memory = Memory(conn, clock, zone)
    hidden = _Hidden(memory)
    sections = [
        Section("check?", tuple(_checks(memory, hidden))),
        Section("unsure", tuple(_unsure(conn, memory, hidden))),
        Section(f"runs, last {RUN_DAYS} days", tuple(_runs(conn, clock, zone))),
        Section("sessions to requeue", tuple(_requeue(conn))),
        Section("other facts", tuple(_other(memory, hidden))),
    ]
    found = [s for s in sections if s.lines]
    found.append(Section("stats", (line(stats(conn, clock, days=30)),)))
    return found


def pages(
    sections: list[Section],
    *,
    max_tokens: int = MAX_TOKENS,
    counter: TokenCounter | None = None,
) -> list[str]:
    """Whole lines packed into pages of at most `max_tokens` (header included); a line too
    long for a page alone is cut with the truncation marker."""
    count = counter or HeuristicTokenCounter()
    lines: list[tuple[str | None, str]] = []  # (the section a line belongs to, the line)
    if not any(s.title != "stats" for s in sections):
        lines.append((None, "nothing to review"))
    for section in sections:
        lines.append((None, f"## {section.title}"))
        lines.extend((section.title, text) for text in section.lines)
    lines.append((None, _DUPLICATES))
    header = "memjoin review · page 99/99"
    room = max_tokens - count.count(header + "\n")
    chunks: list[list[str]] = [[]]
    used = 0
    cut = [(title, truncate(raw, room // 2, count)[0]) for title, raw in lines]
    for i, (title, text) in enumerate(cut):  # a line is at most half a page, so a title fits
        size = count.count(text + "\n")
        need = size
        if text.startswith("## ") and i + 1 < len(cut):  # keep a heading with its first line
            need += count.count(cut[i + 1][1] + "\n")
        if chunks[-1] and used + need > room:
            chunks.append([])
            used = 0
            if title is not None:  # a section going on: name it again
                again = f"## {title} (continued)"
                chunks[-1].append(again)
                used += count.count(again + "\n")
        chunks[-1].append(text)
        used += size
    total = len(chunks)
    return [
        "\n".join([f"memjoin review · page {i}/{total}", *chunk]) + "\n"
        for i, chunk in enumerate(chunks, start=1)
    ]


# --- the sections ---


class _Hidden:
    """Whether a record is sensitive: flagged, or anywhere in a sensitive episode's chain."""

    def __init__(self, memory: Memory) -> None:
        self._memory = memory
        self._episodes: dict[int, bool] = {}

    def episode(self, episode_id: int | None) -> bool:
        if episode_id is None:
            return False
        if episode_id not in self._episodes:
            chain = self._memory.episode_context(episode_id)
            self._episodes[episode_id] = any(e.sensitive for e in chain)
        return self._episodes[episode_id]

    def fact(self, fact: Fact) -> bool:
        return fact.sensitive or self.episode(fact.episode_id)


def _hidden_text(ref: str) -> str:
    return f"{ref} (sensitive: see export/sensitive.md)"


def _checks(memory: Memory, hidden: _Hidden) -> list[str]:
    out = []
    for e, s in memory.episodes(states=frozenset({State.CHECK})):
        if s is State.CHECK:
            out.append(_episode_check(e, hidden))
    for f, s in memory.facts(states=frozenset({State.CHECK})):
        if s is State.CHECK:
            ref = display_id(RecordKind.FACT, f.id)
            out.append(_hidden_text(ref) if hidden.fact(f) else check_text(ref, f.text, f))
    return out


def _episode_check(e: Episode, hidden: _Hidden) -> str:
    ref = display_id(RecordKind.EPISODE, e.id)
    return _hidden_text(ref) if hidden.episode(e.id) else check_text(ref, e.title, e)


def _unsure(conn: sqlite3.Connection, memory: Memory, hidden: _Hidden) -> list[str]:
    # created from observation, and never confirmed since on the user's word (a `fix confirm`,
    # or a consolidator's dedupe confirm of a stated add, which raises it to 0.9 anyway): a
    # confirmed one was asked again at every review (wave 2, A6.3). Only `confirmed` actions
    # count: a revert writes its own `restored`/`reopened` events as stated
    observed = {
        r[0]
        for r in conn.execute(
            "SELECT fact_id FROM record_events e WHERE action = 'created' AND source = 'observed' "
            "AND fact_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM record_events v "
            "WHERE v.fact_id = e.fact_id AND v.action = 'confirmed' "
            "AND v.source IN ('stated', 'confirmed'))"
        )
    }
    out = []
    for f, state in memory.facts(states=LIVE):
        if state is State.CHECK:
            continue  # listed once, under check?
        low = f.confidence < UNSURE_BELOW
        watched = f.category is Category.LEARNING and f.id in observed
        if not (low or watched):
            continue
        why = f"confidence {f.confidence:.2f}" + (", observed" if watched else "")
        ref = display_id(RecordKind.FACT, f.id)
        out.append(f"{_hidden_text(ref) if hidden.fact(f) else fact_text(f)} · {why}")
    return out


def _runs(conn: sqlite3.Connection, clock: Clock, zone: tzinfo | None) -> list[str]:
    since = format_instant(clock.now() - timedelta(days=RUN_DAYS))
    out = []
    rows = conn.execute(
        "SELECT id, started_at, status, stats, rejections FROM consolidation_runs "
        "WHERE started_at >= ? ORDER BY id",
        (since,),
    )
    for run_id, started, status, raw_stats, raw_rejections in rows:
        day = local_date(parse_instant(started), zone).isoformat()
        text = f"r{run_id} {day} {status}"
        counts = _counts(raw_stats)
        if counts:
            text += f" · {counts}"
        refused = Counter(
            str(item.get("rule", "?"))
            for item in json.loads(raw_rejections)
            if isinstance(item, dict)
        )
        if refused:
            text += " · refused: " + ", ".join(f"{k} {v}" for k, v in sorted(refused.items()))
        if status == "reverted" and _requeuable(conn, run_id):
            text += f" · memjoin requeue r{run_id}"
        out.append(text)
    return out


def _requeuable(conn: sqlite3.Connection, run_id: int) -> bool:
    """`memjoin requeue r<N>` would take a session back: after a requeue the line kept
    offering it (wave 2, A6.20)."""
    row = conn.execute(
        "SELECT 1 FROM run_sessions rs JOIN sessions s ON s.id = rs.session_id "
        f"WHERE rs.run_id = ? AND {REQUEUABLE} LIMIT 1",
        (run_id,),
    ).fetchone()
    return row is not None


def _counts(raw: str) -> str:
    data = json.loads(raw)
    parts = [
        f"{v} {k}"
        for k, v in data.items()
        if k != "batch_tokens" and isinstance(v, int) and not isinstance(v, bool) and v > 0
    ]
    return ", ".join(sorted(parts, key=lambda p: p.split(" ", 1)[1]))


def _requeue(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT DISTINCT s.id, s.status, s.ended_at IS NULL FROM sessions s "
        "LEFT JOIN run_sessions rs ON rs.session_id = s.id "
        "LEFT JOIN consolidation_runs r ON r.id = rs.run_id "
        "WHERE s.forgotten_at IS NULL AND (s.status = 'failed' "
        "OR (s.status = 'skipped' AND r.status = 'reverted')) ORDER BY s.id"
    )
    return [
        f"s{sid} {status}{going_mark(bool(going))} · memjoin requeue s{sid}"
        for sid, status, going in rows
    ]


def _other(memory: Memory, hidden: _Hidden) -> list[str]:
    return [
        _hidden_text(display_id(RecordKind.FACT, f.id)) if hidden.fact(f) else fact_text(f)
        for f, _ in memory.facts(states=LIVE)
        if f.category is Category.OTHER
    ]
