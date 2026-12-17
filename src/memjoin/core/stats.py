"""`memjoin stats`: counts over the last `days`, and the estimate error (design "Owner CLI"
and the `/memory-review` stats line; slice 6 cycle 14). Read-only; numbers, plus domain
names in the split (below); never a title, so sensitive projects need no special case.

- Sessions, runs and task counts go by `started_at`; injections by `at`; measured hours by
  the done tasks' `ended_at` (with or without an estimate). The window's start is included.
- "Going": sessions started in the window with no `ended_at` (slice 6b), any queue state.
- "Per session" divides the injected tokens by the sessions that got injections in the window,
  which can differ from the sessions started in it.
- Batch tokens: every run started in the window whose `stats.batch_tokens` is a whole number
  of 0 or more (anything else counts 0).
- The estimate error is all-time over the calibration samples (`calibration.samples`, the same
  filters): the median of actual / estimate, and the median and the mean of
  |actual - estimate| / estimate (the mean is the brief's "mean deviation in percent", owner
  2026-11-17; one overrun moves it a lot, so the median stays). Per pace, never pooled; a pace
  with fewer than `MIN_SAMPLES` is left out. Percents round half up on exact halves.
- The card (eval plan chunk 4, owner 2026-11-17): the `injection_log` rows of source `card` in
  the window (by `at`, like the injected tokens), one per SessionStart, so a resumed or compacted
  session counts again: how many, the median (half up to a token) and max tokens, and how often
  `truncated` (the budget dropped items or cut the card). In `render` and in `line`, which
  Claude reads for the phase 5 tokens result (no percent there).
- `line` goes to Claude through `/memory-review`, so it holds no estimate error: Claude never
  sees calibration. `render` is the owner's and has it.
- The alone / with-Claude split (owner, 2026-11-18): done, current reading and exercise tasks at
  the user's pace (`alone_s` set) with time, ended in the window like the measured hours (the
  estimate error is all-time only because it needs samples). Per topic: the domain, followed
  along its corrections to the last one; time-weighted, rounded half up; the most tasks first,
  then by name, no topic last; at most `SPLIT_TOPICS`. It names **domains** (topics such as
  "parallel programming"), the one text here, never a title; not for `eval/results/`, which
  takes aggregates only. A domain named "no topic" would read like the label.
- The scoreboard (`core.scoring`, phase 4 cycle 12c) is all-time and built only when asked,
  since its permutation test costs more than everything else here; `memjoin review` doesn't.
"""

import json
import math
import sqlite3
import statistics
from dataclasses import dataclass
from datetime import timedelta

from memjoin.core.calibration import MIN_SAMPLES, PACE_NAMES, samples
from memjoin.core.clock import Clock, format_instant
from memjoin.core.scoring import Board, board, scored_tasks
from memjoin.core.task_kinds import PACES, Pace

SPLIT_TOPICS = 5
Split = tuple[str | None, int, int, int]  # topic (None: none), tasks, alone_s, active_s


@dataclass(frozen=True)
class Stats:
    days: int
    sessions: dict[str, int]
    injected: tuple[int, int, int]  # sessions with injections, total tokens, most in one session
    by_source: dict[str, int]  # card, prompt, tool (every tool:* summed)
    runs: dict[str, int]
    batch_tokens: int
    tasks: dict[str, int]
    measured_h: float
    estimate: dict[Pace, tuple[int, float, float, float]]  # n, median ratio; relative error:
    # median, mean
    going: int = 0  # sessions started in the window and not ended, whatever their status
    boards: tuple[Board, ...] | None = None  # None: not asked for; paces with scored tasks
    split: tuple[Split, ...] = ()  # per topic, in display order
    card: tuple[int, float, int, int] = (0, 0.0, 0, 0)  # cards, median, max tokens, truncated


def stats(
    conn: sqlite3.Connection, clock: Clock, *, days: int = 30, scoreboard: bool = False
) -> Stats:
    since = format_instant(clock.now() - timedelta(days=days))
    per_session = [
        int(r[0])
        for r in conn.execute(
            "SELECT sum(tokens) FROM injection_log WHERE at >= ? GROUP BY session_id", (since,)
        )
    ]
    by_source: dict[str, int] = {}
    for source, tokens in conn.execute(
        "SELECT source, sum(tokens) FROM injection_log WHERE at >= ? GROUP BY source", (since,)
    ):
        key = "tool" if source.startswith("tool:") else source
        by_source[key] = by_source.get(key, 0) + int(tokens)
    batch = 0
    for (raw,) in conn.execute(
        "SELECT stats FROM consolidation_runs WHERE started_at >= ?", (since,)
    ):
        value = json.loads(raw).get("batch_tokens")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            batch += value
    measured = conn.execute(
        "SELECT coalesce(sum(active_s), 0) FROM tasks WHERE status = 'done' "
        "AND record_status = 'current' AND ended_at >= ?",
        (since,),
    ).fetchone()[0]
    return Stats(
        days=days,
        sessions=_counts(conn, "sessions", "", since),
        injected=(len(per_session), sum(per_session), max(per_session, default=0)),
        by_source=by_source,
        runs=_counts(conn, "consolidation_runs", "", since),
        batch_tokens=batch,
        tasks=_counts(conn, "tasks", "AND record_status = 'current'", since),
        measured_h=int(measured) / 3600,
        estimate=_estimate(conn),
        going=conn.execute(
            "SELECT count(*) FROM sessions WHERE started_at >= ? AND ended_at IS NULL", (since,)
        ).fetchone()[0],
        boards=_boards(conn) if scoreboard else None,
        split=_split(conn, since),
        card=_card(conn, since),
    )


def render(s: Stats) -> str:
    lines = [f"last {s.days} days"]
    going = f"; going {s.going}" if s.going else ""
    lines.append(f"sessions: {_listed(s.sessions)}{going}")
    n, total, top = s.injected
    if n:
        sources = ", ".join(f"{k} {v:,}" for k, v in sorted(s.by_source.items()))
        lines.append(
            f"injected: {total:,} tokens in {_plural(n, 'session')}, "
            f"{_per(total, n):,} per session (max {top:,}); {sources}"
        )
    else:
        lines.append("injected: no injections yet")
    lines.append(f"card: {_card_text(s.card)}")
    lines.append(f"consolidation runs: {_listed(s.runs)}; batch tokens {s.batch_tokens:,}")
    lines.append(f"tasks: {_listed(s.tasks)}; measured {s.measured_h:.1f} h")
    lines.append(f"alone / with Claude: {_split_text(s.split)}")
    lines.append(f"estimates: {_estimate_text(s)}")
    if s.boards is not None:
        lines += _scoreboard(s.boards)
    return "\n".join(lines) + "\n"


def line(s: Stats) -> str:
    """One line for `/memory-review`, which Claude reads: no estimate error. "Consolidated"
    (status `done`) and "still going" overlap: a going session can be `done` (consolidated up
    to its last checkpoint)."""
    total_sessions = sum(s.sessions.values())
    parts = [f"{s.days} days: {_plural(total_sessions, 'session')}"]
    done = s.sessions.get("done", 0)
    if done:
        parts[0] += f" ({done} consolidated)"
    if s.going:
        parts[0] += f", {s.going} still going"
    n, total, top = s.injected
    parts.append(
        f"{_per(total, n):,} tokens injected per session (max {top:,})" if n else "no injections"
    )
    cards, median, most, cut = s.card
    if cards:
        parts.append(f"card median {_whole(median):,} tokens (max {most:,}), cut {cut} of {cards}")
    return " · ".join(parts)


def _counts(conn: sqlite3.Connection, table: str, extra: str, since: str) -> dict[str, int]:
    rows = conn.execute(
        f"SELECT status, count(*) FROM {table} WHERE started_at >= ? {extra} GROUP BY status",
        (since,),
    )
    return {r[0]: int(r[1]) for r in rows}


def _estimate(conn: sqlite3.Connection) -> dict[Pace, tuple[int, float, float, float]]:
    found, _ = samples(conn)
    result: dict[Pace, tuple[int, float, float, float]] = {}
    for pace in PACES:
        ratios = [(x.active_s / 60) / x.raw_min for x in found if x.pace == pace]
        if len(ratios) >= MIN_SAMPLES:
            errors = [abs(r - 1) for r in ratios]
            result[pace] = (
                len(ratios),
                statistics.median(ratios),
                statistics.median(errors),
                statistics.fmean(errors),
            )
    return result


def _estimate_text(s: Stats) -> str:
    if not s.estimate:
        return "too few finished tasks for an estimate error"
    parts = [
        f"at {PACE_NAMES[pace]} x{ratio:.1f} actual, typically off {_percent(error)} %, "
        f"mean {_percent(mean)} % (n={n})"
        for pace, (n, ratio, error, mean) in s.estimate.items()
    ]
    return "; ".join(parts)


def _percent(share: float) -> int:
    """Half up (Python's `round` goes to even: 12.5 → 12); exact on binary halves."""
    return math.floor(share * 100 + 0.5)


def _card(conn: sqlite3.Connection, since: str) -> tuple[int, float, int, int]:
    rows = conn.execute(
        "SELECT tokens, truncated FROM injection_log WHERE source = 'card' AND at >= ?", (since,)
    ).fetchall()
    if not rows:
        return (0, 0.0, 0, 0)
    tokens = [int(r[0]) for r in rows]
    cut = sum(1 for r in rows if r[1])
    return (len(tokens), float(statistics.median(tokens)), max(tokens), cut)


def _card_text(card: tuple[int, float, int, int]) -> str:
    cards, median, most, cut = card
    if not cards:
        return "no cards yet"
    return (
        f"{_plural(cards, 'card')}, median {_whole(median):,} tokens, max {most:,}; "
        f"hit the budget {_plural(cut, 'time')} ({_percent(cut / cards)} %)"
    )


def _whole(x: float) -> int:
    return math.floor(x + 0.5)  # half up; exact on halves


def _split(conn: sqlite3.Connection, since: str) -> tuple[Split, ...]:
    domains = {
        int(r[0]): (str(r[1]), r[2])
        for r in conn.execute("SELECT id, name, corrected_by FROM domains")
    }
    groups: dict[int | None, list[int]] = {}
    for domain_id, alone, active in conn.execute(
        "SELECT domain_id, alone_s, active_s FROM tasks WHERE status = 'done' "
        "AND record_status = 'current' AND alone_s IS NOT NULL AND active_s > 0 AND ended_at >= ?",
        (since,),
    ):
        head = _head(domains, domain_id)
        group = groups.setdefault(head, [0, 0, 0])
        group[0] += 1
        group[1] += int(alone)
        group[2] += int(active)
    found: list[Split] = [
        (domains[h][0] if h is not None else None, g[0], g[1], g[2]) for h, g in groups.items()
    ]
    found.sort(key=lambda x: (x[0] is None, -x[1], x[0] or ""))
    return tuple(found)


def _head(domains: dict[int, tuple[str, int | None]], domain_id: int | None) -> int | None:
    """The last domain along `corrected_by` (a cycle stops where it would repeat)."""
    if domain_id is None or domain_id not in domains:
        return None
    seen = {domain_id}
    while (after := domains[domain_id][1]) is not None and after in domains and after not in seen:
        seen.add(after)
        domain_id = after
    return domain_id


def _split_text(split: tuple[Split, ...]) -> str:
    if not split:
        return "no reading or exercise tasks yet"
    parts = []
    for name, n, alone, active in split[:SPLIT_TOPICS]:
        share = (200 * alone + active) // (2 * active)  # round half up
        parts.append(f"{name or 'no topic'} {share} % / {100 - share} % ({_plural(n, 'task')})")
    if len(split) > SPLIT_TOPICS:
        parts.append(f"+{len(split) - SPLIT_TOPICS} more")
    return " · ".join(parts)


def _boards(conn: sqlite3.Connection) -> tuple[Board, ...]:
    found = (board(scored_tasks(conn, pace), pace) for pace in PACES)
    return tuple(b for b in found if b.n)


def _scoreboard(boards: tuple[Board, ...]) -> list[str]:
    if not boards:
        return ["scoreboard: no scored tasks yet"]
    lines: list[str] = []
    for b in boards:
        lines.append(f"scoreboard, {PACE_NAMES[b.pace]} · {_plural(b.n, 'scored task')}")
        lines += [
            f"{r.name}: miss x{r.squared_miss:.2f}, n={r.n}, noticed {r.noticed}, "
            f"worst {round(r.worst_min)} min, longer {r.ran_longer}"
            for r in b.rows
        ]
        if b.by_n:
            lines.append(f"by: under {b.by_under} of {b.by_n}")
        if b.p_value is not None:
            lines.append(f"test: combined {_verdict(b.combined_better)} raw, p={b.p_value:.3f}")
    return lines


def _verdict(better: bool | None) -> str:
    if better is None:
        return "no different from"
    return "better than" if better else "worse than"


def _per(total: int, n: int) -> int:
    return (total + n // 2) // n  # half up


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _listed(counts: dict[str, int]) -> str:
    if not counts:
        return "none"
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
