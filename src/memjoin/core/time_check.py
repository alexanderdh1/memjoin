"""`memjoin time-check`: measured time against the owner's hand times (phase 5 eval, plan
chunk 4; Decisions, "Coordinator notice: check measured time against hand-timed tasks", owner
2026-11-14, and "Eval plan chunk 4", 2026-11-17).

Rules:
- **A hand time counts** when its task (found by uuid) is done and current, and the block's
  display id is that task's. Anything else is skipped under a named reason: `active`,
  `dropped`, `retracted`, `unknown` (no task has the uuid: forgotten), `id mismatch` (both ids
  are listed, never guessed; the owner fixes the file), `bad block` (unreadable, or breaks a
  `timed` rule; a task's last block counts, so a bad last block skips it).
- **The ratio** is the stored `active_s` (what calibration sees) ÷ the hand time. Per pace,
  never pooled: the median of the ratios, the spread as calibration measures it,
  `exp(1.4826 · MAD(ln ratio))`, and a verdict against `BAND` (inclusive). Below
  `MIN_SAMPLES` there is no spread and no verdict; below `FULL_SAMPLES` it is `few`. A ratio
  of 0 (a task measured 0 s) stays in: logs use `FLOOR`, the median the raw 0.
- **The worst** `WORST` tasks are the furthest from 1 (|ln ratio|, ties by id), each with its
  breakdown (`active_time.Parts`) under today's w and k.
- **What if:** the median ratio recomputed from the events for each w in `GRID_W` and k in
  `GRID_K`, with nothing stored. A task whose stored time differs from today's recomputed one
  is counted as `stale` (a rule or a transcript changed since); its ratio still uses the stored
  time.
- **Read-only**, and the output holds display ids and numbers only: no title, no note. It is
  the owner's: hand times and measured times never reach Claude (the Bash guard), and
  calibration never reads hand times.
"""

import math
import sqlite3
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta, tzinfo
from pathlib import Path

from memjoin.core.active_time import WINDOW, Event, Interval, K, Parts
from memjoin.core.calibration import FULL_SAMPLES, MAD_SCALE, MIN_SAMPLES, PACE_NAMES
from memjoin.core.clock import Clock
from memjoin.core.hand_times import read_hand_times
from memjoin.core.task_kinds import PACES, Pace
from memjoin.core.tasks import Tasks

BAND = (0.8, 1.25)
GRID_W = (5, 10, 15)  # minutes
GRID_K = (2, 3)
WORST = 3
FLOOR = 0.01  # a ratio of 0 in logs
REASONS = ("active", "dropped", "retracted", "unknown", "id mismatch", "bad block")
TOO_FEW, IN_BAND, UNDER, OVER = "too few", "in band", "undercounts", "overcounts"


@dataclass(frozen=True)
class Checked:
    task_id: int
    pace: Pace
    hand_min: int
    measured_s: int  # the stored active_s
    ratio: float
    parts: Parts  # under today's w and k


@dataclass(frozen=True)
class PaceCheck:
    pace: Pace
    n: int
    median: float
    spread: float | None  # None below MIN_SAMPLES
    verdict: str  # TOO_FEW, IN_BAND, UNDER or OVER
    few: bool
    worst: tuple[Checked, ...]
    grid: dict[tuple[int, int], float]  # (w minutes, k) -> median ratio


@dataclass(frozen=True)
class TimeCheck:
    paces: tuple[PaceCheck, ...]  # paces with hand times, in PACES order
    skipped: dict[str, int]
    mismatches: tuple[tuple[str, str], ...]  # (the id in the file, the uuid's task)
    stale: int


def time_check(
    tasks: Tasks, conn: sqlite3.Connection, home: Path, *, clock: Clock, zone: tzinfo | None
) -> TimeCheck:
    hands = read_hand_times(home, clock=clock, zone=zone)
    skipped: Counter[str] = Counter()
    skipped["bad block"] += hands.unnamed + len(hands.bad)
    mismatches: list[tuple[str, str]] = []
    counted: list[tuple[int, Pace, int, int]] = []  # id, pace, active_s, hand minutes
    for hand in hands.times.values():
        row = conn.execute(
            "SELECT id, status, record_status, pace, active_s FROM tasks WHERE lower(uuid) = ?",
            (hand.task_uuid,),
        ).fetchone()
        if row is None:
            skipped["unknown"] += 1
        elif hand.task != f"t{row[0]}":
            skipped["id mismatch"] += 1
            mismatches.append((hand.task, f"t{row[0]}"))
        elif row[2] != "current":
            skipped["retracted"] += 1
        elif row[1] != "done":
            skipped[str(row[1])] += 1
        else:
            counted.append((int(row[0]), row[3], int(row[4]), hand.minutes))
    cache: dict[int, tuple[list[Event], list[Interval]]] = {}
    checked: list[Checked] = []
    grids: dict[int, dict[tuple[int, int], float]] = {}
    stale = 0
    for task_id, pace, active_s, minutes in sorted(counted, key=lambda c: c[0]):
        parts = tasks.parts(task_id, window=WINDOW, k=K, cache=cache)
        stale += parts.total_s != active_s
        checked.append(Checked(task_id, pace, minutes, active_s, active_s / (60 * minutes), parts))
        grids[task_id] = {
            (w, k): tasks.parts(task_id, window=timedelta(minutes=w), k=k, cache=cache).total_s
            / (60 * minutes)
            for w in GRID_W
            for k in GRID_K
        }
    paces = tuple(
        _pace(pace, own, grids) for pace in PACES if (own := [c for c in checked if c.pace == pace])
    )
    reasons = {r: skipped[r] for r in REASONS if skipped[r]}
    return TimeCheck(paces, reasons, tuple(sorted(mismatches)), stale)


def _pace(
    pace: Pace, own: list[Checked], grids: dict[int, dict[tuple[int, int], float]]
) -> PaceCheck:
    ratios = [c.ratio for c in own]
    median = statistics.median(ratios)
    spread = None
    verdict = TOO_FEW
    if len(own) >= MIN_SAMPLES:
        logs = [math.log(max(r, FLOOR)) for r in ratios]
        center = statistics.median(logs)
        spread = math.exp(MAD_SCALE * statistics.median(abs(x - center) for x in logs))
        verdict = UNDER if median < BAND[0] else OVER if median > BAND[1] else IN_BAND
    worst = sorted(own, key=lambda c: (-abs(math.log(max(c.ratio, FLOOR))), c.task_id))
    grid = {
        cell: statistics.median(grids[c.task_id][cell] for c in own)
        for cell in next(iter(grids.values()))
    }
    few = MIN_SAMPLES <= len(own) < FULL_SAMPLES
    return PaceCheck(pace, len(own), median, spread, verdict, few, tuple(worst[:WORST]), grid)


def render(check: TimeCheck) -> str:
    """The owner's terminal only (the Bash guard refuses it for Claude)."""
    if not (check.paces or check.skipped):
        return "time check: no hand times yet (memjoin timed)\n"
    lines = [f"time check · measured ÷ hand time · band {BAND[0]:.2f} to {BAND[1]:.2f}"]
    for p in check.paces:
        head = f"{PACE_NAMES[p.pace]} · {p.n} task{'s' if p.n != 1 else ''}"
        head += f"{' (few)' if p.few else ''} · median {p.median:.2f}"
        if p.spread is not None:
            head += f" · spread x{p.spread:.2f}"
        if p.verdict == TOO_FEW:
            head += f" · too few for a verdict ({MIN_SAMPLES} needed)"
        else:
            head += f" · {p.verdict}"
        lines.append(head)
        lines += [_worst(c) for c in p.worst]
        lines.append(_row("what-if medians", [f"k {k}" for k in GRID_K]))
        lines += [_row(f"w {w} min", [f"{p.grid[(w, k)]:.2f}" for k in GRID_K]) for w in GRID_W]
    if check.skipped:
        lines.append("skipped: " + " · ".join(f"{r} {n}" for r, n in check.skipped.items()))
    lines += [f"id mismatch: {a} in the file, its uuid is {b}'s" for a, b in check.mismatches]
    if check.stale:
        lines.append(
            f"stale: {check.stale} task{'s' if check.stale != 1 else ''}'s stored time differs "
            "from today's events; the ratios use the stored time"
        )
    return "\n".join(lines) + "\n"


def _worst(c: Checked) -> str:
    p = c.parts
    kinds = (
        f"Claude {_min(p.claude_s)}, full {_min(p.user_full_s)}, cut {_min(p.user_cut_s)}, "
        f"uncounted {_min(p.uncounted_s)}, waits {_min(p.waits_s)}; declared {_min(p.declared_s)}"
    )
    return (
        f"  worst: t{c.task_id} {c.ratio:.2f} "
        f"(hand {c.hand_min}, measured {_min(c.measured_s)} min: {kinds})"
    )


def _row(label: str, cells: list[str]) -> str:
    return ("  " + f"{label:<18}" + "   ".join(f"{c:<4}" for c in cells)).rstrip()


def _min(seconds: int) -> int:
    return round(seconds / 60)
