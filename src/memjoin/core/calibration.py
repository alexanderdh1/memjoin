"""Calibration of task estimates (slice 5 cycle 10; design chunk 5 "v1 as built").

The formulas follow pi-eta (MIT, `github.com/alasano/house-of-pi`, `packages/pi-eta`,
CALIBRATION.md; docs/research/slice-5.md): ratio r = actual / raw estimate;
factor = exp(median(ln r)); spread = exp(1.4826 · MAD(ln r)); a band from 3 samples, a ~95 %
range from 10; a kind blended toward its parent in log space with weight
n / (n + min(n_parent, 10)).

- **Samples:** `done`, current tasks with a raw estimate, at least 60 s active, and not
  declared in hindsight (the declaring turn alone took less than the estimate). Dropped tasks
  are counted apart (they never calibrate: a known survivorship bias, shown in the text).
- **Pace** (phase 4 cycle 11): `claude` and `user` tasks calibrate apart and never blend, so
  the user's work never borrows Claude's factor. "Global" below means the samples of one pace;
  samples of the other don't enter at all.
- **Factor:** none below 3 samples overall. A kind's median ln r is blended toward the global
  one; a kind with no samples takes the global factor.
- **Spread:** the kind's MAD from 3 of its samples, else the global one. The band is
  factor times or divided by spread; the ~95 % range uses spread^1.96, only from 10 of the
  kind's own samples. `few` marks a kind with fewer than 10.
- Claude never sees any of this (owner, 2026-11-05): only the owner command and other
  systems read it.
"""

import math
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Literal, TypedDict

from memjoin.core.task_kinds import PACES, TASK_KINDS, Pace, default_pace

MIN_SAMPLES = 3  # for any factor and for a band
FULL_SAMPLES = 10  # for the ~95 % range; below it a kind is `few`
PRIOR_CAP = 10  # the parent's weight is capped at this many samples
MIN_ACTIVE_S = 60
MAD_SCALE = 1.4826
PACE_NAMES: dict[Pace, str] = {"claude": "Claude's pace", "user": "the user's pace"}
# What makes a task a sample: one parameter, MIN_ACTIVE_S. For a bare `tasks` table only, since
# `status` is ambiguous once `sessions` is joined.
SAMPLE_WHERE = (
    "status = 'done' AND record_status = 'current' AND estimate_min IS NOT NULL "
    "AND active_s >= ? AND declared_s < estimate_min * 60"
)


@dataclass(frozen=True, slots=True)
class Sample:
    kind: str
    raw_min: float
    active_s: int
    pace: Pace
    model: str | None = None


@dataclass(frozen=True)
class Calibration:
    kind: str
    n_kind: int
    n_global: int
    factor: float | None
    band: tuple[float, float] | None  # as factors, not minutes
    range95: tuple[float, float] | None
    few: bool
    dropped: int
    pace: Pace


def samples(conn: sqlite3.Connection) -> tuple[list[Sample], dict[tuple[str, str], int]]:
    """The calibration samples, and how many tasks per (pace, kind) were dropped."""
    rows = conn.execute(
        f"SELECT kind, estimate_min, active_s, pace, model FROM tasks WHERE {SAMPLE_WHERE} "
        "ORDER BY id",
        (MIN_ACTIVE_S,),
    ).fetchall()
    found = [Sample(r[0], float(r[1]), int(r[2]), r[3], r[4]) for r in rows]
    dropped = Counter(
        (r[0], r[1])
        for r in conn.execute(
            "SELECT pace, kind FROM tasks WHERE status = 'dropped' AND record_status = 'current'"
            # with or without an estimate: the bias it shows is about tasks left unfinished
        )
    )
    return found, dict(dropped)


def is_sample(conn: sqlite3.Connection, task_id: int, pace: Pace) -> bool:
    """Whether the task is a calibration sample of that pace, as `samples` would give it."""
    row = conn.execute(
        f"SELECT 1 FROM tasks WHERE id = ? AND pace = ? AND {SAMPLE_WHERE}",
        (task_id, pace, MIN_ACTIVE_S),
    ).fetchone()
    return row is not None


def sample_logs(data: Sequence[Sample]) -> list[float]:
    for sample in data:
        if sample.raw_min <= 0 or sample.active_s <= 0:
            raise ValueError(f"an unusable sample: {sample}")
    return [math.log(s.active_s / 60 / s.raw_min) for s in data]


def _mad(values: list[float]) -> float:
    center = median(values)
    return median(abs(v - center) for v in values)


def calibrate(
    data: Sequence[Sample], kind: str, *, pace: Pace | None = None, dropped: int = 0
) -> Calibration:
    """One kind within one pace; without a `pace`, the kind's default. An unknown kind is
    reported before an unknown pace."""
    if kind not in TASK_KINDS:
        raise ValueError(f"unknown task kind {kind!r}")
    chosen = default_pace(kind) if pace is None else pace
    if chosen not in PACES:
        raise ValueError(f"unknown pace {chosen!r}")
    group = [s for s in data if s.pace == chosen]
    all_logs = sample_logs(group)
    own = sample_logs([s for s in group if s.kind == kind])
    n, n_global = len(own), len(all_logs)
    if n_global < MIN_SAMPLES:
        return Calibration(kind, n, n_global, None, None, None, True, dropped, chosen)
    m_global = median(all_logs)
    weight = n / (n + min(n_global, PRIOR_CAP)) if n else 0.0
    m = weight * median(own) + (1 - weight) * m_global if n else m_global
    basis = own if n >= MIN_SAMPLES else all_logs
    spread = math.exp(MAD_SCALE * _mad(basis))
    factor = math.exp(m)
    band = (factor / spread, factor * spread)
    wide = spread**1.96
    range95 = (factor / wide, factor * wide) if n >= FULL_SAMPLES else None  # its own only
    return Calibration(kind, n, n_global, factor, band, range95, n < FULL_SAMPLES, dropped, chosen)


def estimate_text(calibration: Calibration, raw_min: int, *, correct: bool = True) -> str:
    """`feature: raw 45 min ≈ 55 min (55-55) x1.2, n=7 of 20, few · 2 dropped`; shown minutes
    are at least 1. The user's pace, and Claude's on a kind that is the user's by default, is
    named after the kind. With the correction off (D-048) the owner still sees what it would
    say, ending ` · correction off`."""
    check_raw(raw_min)
    c = calibration
    plain = c.pace == "claude" and default_pace(c.kind) == "claude"
    label = c.kind if plain else f"{c.kind} ({c.pace} pace)"
    head = f"{label}: raw {raw_min} min"
    if c.factor is None or c.band is None:
        text = f"{head} (no factor yet: {c.n_global} of {MIN_SAMPLES} finished tasks)"
    else:
        low, high = (_minutes(raw_min, f) for f in c.band)
        text = (
            f"{head} ≈ {_minutes(raw_min, c.factor)} min ({low}-{high}) x{c.factor:.1f}, "
            f"n={c.n_kind} of {c.n_global}" + (", few" if c.few else "")
        )
    text += f" · {c.dropped} dropped" if c.dropped else ""
    return text if correct else text + " · correction off"


def check_raw(raw_min: float) -> None:
    if not 1 <= raw_min <= 1440:
        raise ValueError(f"a raw estimate is 1 to 1440 minutes, got {raw_min}")


def _minutes(raw_min: int, factor: float) -> int:
    return max(1, round(raw_min * factor))


class EstimateJson(TypedDict):
    """What other systems read (`memjoin estimate KIND RAW --json`): a public contract, so
    changes are additive. Without a factor yet, the minutes and `factor` are null. `few`: under
    10 of the kind's own tasks. `range95_min` needs 10 of them. `pace`: the group that answered,
    which `n_kind` and `n_global` count. `combined_min`: the median of the predictors (phase 4
    cycle 12c), null under 3 samples of the pace. `by_min`: the upper value, null under 3 scored
    tasks. Both without a model, so without a new model's shift. `correction` (D-048): "off"
    when the user switched the correction off; then every corrected number (`expected_min`,
    `low_min`, `high_min`, `range95_min`, `factor`, `combined_min`, `by_min`) is null, as
    before three finished tasks, and a caller plans with `raw_min`. The counts stay."""

    kind: str
    raw_min: int
    expected_min: int | None
    low_min: int | None
    high_min: int | None
    range95_min: list[int] | None
    factor: float | None
    n_kind: int
    n_global: int
    few: bool
    dropped: int
    pace: Pace
    combined_min: int | None
    by_min: int | None
    correction: Literal["on", "off"]


def estimate_json(
    calibration: Calibration,
    raw_min: int,
    *,
    combined: float | None = None,
    by: float | None = None,
    correct: bool = True,
) -> EstimateJson:
    """The same numbers as `estimate_text`, for another system, and the prediction if given;
    with `correct` off, none of the corrected ones."""
    check_raw(raw_min)
    c = calibration
    if not correct:
        return EstimateJson(
            kind=c.kind,
            raw_min=raw_min,
            expected_min=None,
            low_min=None,
            high_min=None,
            range95_min=None,
            factor=None,
            n_kind=c.n_kind,
            n_global=c.n_global,
            few=c.few,
            dropped=c.dropped,
            pace=c.pace,
            combined_min=None,
            by_min=None,
            correction="off",
        )
    low, high = (_minutes(raw_min, f) for f in c.band) if c.band is not None else (None, None)
    return EstimateJson(
        kind=c.kind,
        raw_min=raw_min,
        expected_min=_minutes(raw_min, c.factor) if c.factor is not None else None,
        low_min=low,
        high_min=high,
        range95_min=[_minutes(raw_min, f) for f in c.range95] if c.range95 is not None else None,
        factor=round(c.factor, 3) if c.factor is not None else None,
        n_kind=c.n_kind,
        n_global=c.n_global,
        few=c.few,
        dropped=c.dropped,
        pace=c.pace,
        combined_min=_whole(combined),
        by_min=_whole(by),
        correction="on",
    )


def _whole(minutes: float | None) -> int | None:
    return None if minutes is None else max(1, round(minutes))


def factor_line(calibration: Calibration) -> str:
    """One kind for the table: `feature: x1.6 (1.1-2.3), n=7 of 20, few · 2 dropped`."""
    c = calibration
    if c.factor is None or c.band is None:
        text = f"{c.kind}: no factor yet, n={c.n_kind} of {c.n_global}"
    else:
        low, high = c.band
        text = f"{c.kind}: x{c.factor:.1f} ({low:.1f}-{high:.1f}), n={c.n_kind} of {c.n_global}"
        text += ", few" if c.few else ""
    return text + (f" · {c.dropped} dropped" if c.dropped else "")


def table(data: Sequence[Sample], dropped: Mapping[tuple[str, str], int]) -> str:
    """Claude's pace always, the user's once it has a finished or dropped task."""
    lines = _section(data, dropped, "claude")
    if any(s.pace == "user" for s in data) or any(
        p == "user" and n for (p, _), n in dropped.items()
    ):
        lines += _section(data, dropped, "user")
    return "\n".join(lines)


def _section(
    data: Sequence[Sample], dropped: Mapping[tuple[str, str], int], pace: Pace
) -> list[str]:
    """One pace: every kind with a finished or dropped task, in the published kind order."""
    own = [s for s in data if s.pace == pace]
    head = f"calibration, {PACE_NAMES[pace]} · {len(own)} finished tasks"
    if len(own) < MIN_SAMPLES:
        return [f"{head}: no factor yet ({MIN_SAMPLES} needed)"]
    lines = [f"{head} (raw estimate x factor = expected time)"]
    seen = {s.kind for s in own}
    seen |= {kind for (p, kind), n in dropped.items() if p == pace and n}
    for kind in TASK_KINDS:
        if kind in seen:
            count = dropped.get((pace, kind), 0)
            lines.append(factor_line(calibrate(data, kind, pace=pace, dropped=count)))
    return lines
