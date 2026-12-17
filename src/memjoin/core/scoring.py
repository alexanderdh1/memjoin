"""Scoring stored predictions against the real time (phase 4 cycle 12c; plan "Time
predictions"; docs/research/time-estimation.md). Claude never sees any of this.

- **Scored tasks:** calibration samples that have a `task_predictions` row, oldest first. The
  sample rule decides, not the row: a retracted task keeps its row. Tasks from before the row
  existed are not replayed.
- **Upper value ("by"):** the combined value times the rank rule's 75th percentile of real /
  combined over the pace's scored tasks, never under x1, from 3 tasks. The rank is
  k = ceil(0.75 * (n + 1)), the smallest n for which k <= n being 3.
- **Scoreboard**, per pace, per predictor where it existed: the squared miss (the judge),
  exp(root mean square of ln(real / prediction)); noticed misses (off by more than x1.5 and
  more than 5 minutes); the worst miss in minutes; how often the task ran longer. "By" walks
  forward: a task is judged by the factor the tasks that had ended when it started give, as
  it would have been.
- **Permutation test**, from 30 tasks: is the combination better than the raw estimate? A paired
  sign-flip test on the squared log error (the plan's measure; the research note used the
  absolute one), so it needs no assumption about the shape of the errors. It gates nothing.
"""

import math
import random
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field

from memjoin.core.calibration import MIN_ACTIVE_S, SAMPLE_WHERE
from memjoin.core.task_kinds import Pace

MIN_SCORED = 3
MIN_FOR_TEST = 30
FLIPS = 5000
NOTICED_FACTOR = 1.5
NOTICED_MINUTES = 5


@dataclass(frozen=True, slots=True)
class Scored:
    """One task, in minutes; a predictor that had nothing to say is None."""

    real: float
    raw: float
    kind: float | None
    scaled: float | None
    curve: float | None
    like: float | None
    combined: float
    # when the task started and ended, as stored (one instant format, so they compare as
    # text); "" is unknown. Only the walk-forward "by" reads them (wave 2, A3.9).
    started: str = field(default="", compare=False)
    ended: str = field(default="", compare=False)


@dataclass(frozen=True, slots=True)
class Row:
    name: str
    n: int
    squared_miss: float
    noticed: int
    worst_min: float
    ran_longer: int


@dataclass(frozen=True, slots=True)
class Board:
    pace: Pace
    n: int
    rows: tuple[Row, ...]  # raw, the predictors that existed, combined
    by_n: int  # tasks with a "by" from the tasks before them
    by_under: int  # of those, how many stayed at or under it
    p_value: float | None  # None under 30 tasks
    combined_better: bool | None  # None under 30 tasks, or with no difference at all


def scored_tasks(conn: sqlite3.Connection, pace: Pace) -> list[Scored]:
    rows = conn.execute(
        "SELECT t.active_s, t.estimate_min, p.kind_min, p.scaled_min, p.curve_min, p.like_min, "
        "p.combined_min, t.started_at, coalesce(t.ended_at, '') "
        "FROM tasks t JOIN task_predictions p ON p.task_id = t.id "
        f"WHERE t.pace = ? AND t.id IN (SELECT id FROM tasks WHERE {SAMPLE_WHERE}) ORDER BY t.id",
        (pace, MIN_ACTIVE_S),
    ).fetchall()
    return [Scored(r[0] / 60, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]) for r in rows]


def upper_factor(scored: Sequence[Scored]) -> float | None:
    n = len(scored)
    if n < MIN_SCORED:
        return None
    ratios = sorted(s.real / s.combined for s in scored)
    k = min(n, (3 * (n + 1) + 3) // 4)  # ceil(0.75 * (n + 1)) in whole numbers
    return max(1.0, ratios[k - 1])


def by_minutes(combined: float, scored: Sequence[Scored]) -> float | None:
    factor = upper_factor(scored)
    return None if factor is None else combined * factor


def board(scored: Sequence[Scored], pace: Pace) -> Board:
    candidates: list[tuple[str, list[tuple[float, float]]]] = [
        ("raw", [(s.real, s.raw) for s in scored]),
        ("kind", [(s.real, s.kind) for s in scored if s.kind is not None]),
        ("scaled", [(s.real, s.scaled) for s in scored if s.scaled is not None]),
        ("curve", [(s.real, s.curve) for s in scored if s.curve is not None]),
        ("like", [(s.real, s.like) for s in scored if s.like is not None]),
        ("combined", [(s.real, s.combined) for s in scored]),
    ]
    rows = tuple(_row(name, pairs) for name, pairs in candidates if pairs)
    by_n, by_under = _walk_by(scored)
    p_value, better = _permutation(scored)
    return Board(pace, len(scored), rows, by_n, by_under, p_value, better)


def _row(name: str, pairs: Sequence[tuple[float, float]]) -> Row:
    squared = sum(math.log(real / predicted) ** 2 for real, predicted in pairs)
    return Row(
        name,
        len(pairs),
        math.exp(math.sqrt(squared / len(pairs))),
        sum(_noticed(real, predicted) for real, predicted in pairs),
        max(abs(real - predicted) for real, predicted in pairs),
        sum(real > predicted for real, predicted in pairs),
    )


def _noticed(real: float, predicted: float) -> bool:
    factor = max(real / predicted, predicted / real)
    return factor > NOTICED_FACTOR and abs(real - predicted) > NOTICED_MINUTES


def _walk_by(scored: Sequence[Scored]) -> tuple[int, int]:
    """Each task against the "by" it would have had: from the earlier tasks that had ended
    when it started (wave 2, A3.9: every earlier one counted, running ones too). With its
    start unknown, every earlier task; one with an unknown end is never known."""
    count, under = 0, 0
    for i, task in enumerate(scored):
        known = [p for p in scored[:i] if not task.started or (p.ended and p.ended <= task.started)]
        limit = by_minutes(task.combined, known)
        if limit is None:  # under MIN_SCORED known
            continue
        count += 1
        under += task.real <= limit
    return count, under


def _permutation(scored: Sequence[Scored]) -> tuple[float | None, bool | None]:
    if len(scored) < MIN_FOR_TEST:
        return None, None
    gains = [
        math.log(s.real / s.raw) ** 2 - math.log(s.real / s.combined) ** 2 for s in scored
    ]  # positive: the combination missed by less
    observed = abs(sum(gains))
    rng = random.Random(0)  # a fixed seed: the same report every time
    hits = 0
    for _ in range(FLIPS):
        flipped = sum(g if rng.random() < 0.5 else -g for g in gains)
        hits += abs(flipped) >= observed - 1e-12
    total = sum(gains)
    return (hits + 1) / (FLIPS + 1), (total > 0 if total else None)
