"""`time-check` (phase 5 eval, plan chunk 4): measured time against the owner's hand times, per
pace (Decisions, "Coordinator notice: check measured time against hand-timed tasks", owner
2026-11-14; "Eval plan chunk 4", 2026-11-17). Owner-only output; read-only."""

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.calibration import calibrate, samples
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.hand_times import HAND_TIMES
from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.task_kinds import Pace
from memjoin.core.tasks import Tasks
from memjoin.core.time_check import BAND, TimeCheck, render, time_check

T0 = datetime(2026, 11, 16, 9, tzinfo=UTC)
CWD = "/home/example/plot-app"
SENTINEL = "Zebra quilt export"  # a title that must never show


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.home = tmp_path
        self.conn = connect(tmp_path / "memory.db")
        self.clock = FixedClock(at(-1000))
        migrate(self.conn, packaged_migrations(), backup_dir=None, clock=self.clock)
        self.sessions = Sessions(self.conn, self.clock)
        self.tasks = Tasks(self.conn, self.clock, None, tmp_path / "transcripts")
        self.blocks: list[str] = []
        self.n = 0
        self.offset = 0.0  # each task gets its own stretch of time

    def now(self, minutes: float) -> None:
        self.clock.advance(at(self.offset + minutes) - self.clock.now())

    def task(
        self,
        turns: Sequence[tuple[float, float]],
        *,
        pace: Pace = "claude",
        end: str = "done",
        hand: int | None = None,
    ) -> int:
        """A task over `turns` (prompt, stop minutes from its start) in its own session; ended
        at the last stop; `hand` notes a hand time for it."""
        self.n += 1
        ext = f"s{self.n}"
        self.now(turns[0][0])
        self.sessions.start(ext, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
        sid = self.sessions.get(ext).id
        task_id: int | None = None
        for prompt, stop in turns:
            self.now(prompt)
            self.sessions.prompt(ext, cwd=CWD, transcript_src=None)
            if task_id is None:
                start = TaskStart(f"{SENTINEL} {self.n}", "feature", 30, pace=pace)
                task_id = self.tasks.start(start, session_id=sid, forecast=True).task.id
            self.now(stop)
            self.sessions.stop(ext, cwd=CWD, transcript_src=None)
        assert task_id is not None
        if end != "active":
            self.tasks.apply(TaskChange(task_id, end), session_id=sid)  # type: ignore[arg-type]
        self.tasks.recompute(task_id)
        self.offset += turns[-1][1] + 600
        if hand is not None:
            self.hand(task_id, hand)
        return task_id

    def hand(self, task_id: int, minutes: int, *, ref: str | None = None, **raw: str) -> None:
        uuid = str(
            self.conn.execute("SELECT uuid FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]
        )
        self.hand_uuid(raw.pop("uuid", uuid), minutes, ref=ref or f"t{task_id}", **raw)

    def hand_uuid(self, uuid: str, minutes: int, *, ref: str = "t1", **raw: str) -> None:
        hours, mins = divmod(minutes, 60)
        fields = {
            "task": f'"{ref}"',
            "task_uuid": f'"{uuid}"',
            "day": "2026-11-16",
            "start": "08:00:00",
            "end": f"{8 + hours:02d}:{mins:02d}:00",
            "breaks_min": "0",
            "note": f'"{SENTINEL} note"',
        }
        fields.update(raw)
        self.blocks.append("[[timed]]\n" + "".join(f"{k} = {v}\n" for k, v in fields.items()))
        path = self.home / HAND_TIMES
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.blocks), encoding="utf-8")

    def check(self) -> TimeCheck:
        return time_check(self.tasks, self.conn, self.home, clock=self.clock, zone=UTC)

    def stored(self, task_id: int) -> int:
        return int(
            self.conn.execute("SELECT active_s FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]
        )


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def one_turn(minutes: float) -> list[tuple[float, float]]:
    return [(0, minutes)]


def by_pace(check: TimeCheck, pace: Pace) -> object:
    [found] = [p for p in check.paces if p.pace == pace]
    return found


# --- one task ---


def test_the_ratio_is_stored_measured_time_over_the_hand_time(w: World) -> None:
    task = w.task(one_turn(45), hand=50)
    [p] = w.check().paces
    [checked] = p.worst
    assert (checked.task_id, checked.hand_min, checked.measured_s) == (task, 50, 45 * 60)
    assert checked.ratio == pytest.approx(0.9)
    assert p.median == pytest.approx(0.9)
    assert (p.n, p.spread, p.verdict) == (1, None, "too few")


def test_the_parts_explain_the_measured_time(w: World) -> None:
    w.task([(0, 4), (8, 10), (60, 65)], hand=60)  # gaps of 4 (full) and 50 (5 cut, 45 not)
    [checked] = w.check().paces[0].worst
    parts = checked.parts
    assert (parts.claude_s, parts.user_full_s, parts.user_cut_s, parts.uncounted_s) == (
        11 * 60,
        4 * 60,
        5 * 60,
        45 * 60,
    )
    assert parts.total_s == checked.measured_s == 20 * 60


# --- per pace ---


def test_median_and_spread_as_calibration_measures_them(w: World) -> None:
    for minutes in (30, 60, 120):
        w.task(one_turn(minutes), hand=60)  # ratios 0.5, 1, 2
    p = w.check().paces[0]
    assert p.median == pytest.approx(1.0)
    assert p.spread == pytest.approx(math.exp(1.4826 * math.log(2)))


def test_an_even_count_takes_the_middle_two(w: World) -> None:
    for minutes in (30, 54, 66, 120):
        w.task(one_turn(minutes), hand=60)
    assert w.check().paces[0].median == pytest.approx(1.0)  # (0.9 + 1.1) / 2


@pytest.mark.parametrize(
    ("measured", "verdict"),
    [(79, "undercounts"), (80, "in band"), (125, "in band"), (126, "overcounts")],
)
def test_the_band_is_inclusive(w: World, measured: int, verdict: str) -> None:
    assert BAND == (0.8, 1.25)
    for _ in range(3):
        w.task(one_turn(measured), hand=100)
    assert w.check().paces[0].verdict == verdict


@pytest.mark.parametrize(
    ("n", "verdict", "few", "spread"),
    [(1, "too few", False, False), (2, "too few", False, False), (3, "in band", True, True)],
)
def test_too_few_has_no_verdict_and_no_spread(
    w: World, n: int, verdict: str, few: bool, spread: bool
) -> None:
    for _ in range(n):
        w.task(one_turn(60), hand=60)
    p = w.check().paces[0]
    assert (p.verdict, p.few, p.spread is not None) == (verdict, few, spread)


@pytest.mark.parametrize(("n", "few"), [(9, True), (10, False)])
def test_few_below_ten(w: World, n: int, few: bool) -> None:
    for _ in range(n):
        w.task(one_turn(60), hand=60)
    assert w.check().paces[0].few is few


def test_paces_are_never_pooled(w: World) -> None:
    for _ in range(3):
        w.task(one_turn(60), hand=60)
        w.task(one_turn(30), hand=60, pace="user")
    check = w.check()
    assert [p.pace for p in check.paces] == ["claude", "user"]
    assert by_pace(check, "claude").median == pytest.approx(1.0)  # type: ignore[attr-defined]
    assert by_pace(check, "user").median == pytest.approx(0.5)  # type: ignore[attr-defined]


def test_a_pace_with_no_hand_times_is_left_out(w: World) -> None:
    w.task(one_turn(60), hand=60, pace="user")
    assert [p.pace for p in w.check().paces] == ["user"]


# --- the worst three ---


def test_the_worst_three_are_the_furthest_from_one(w: World) -> None:
    ids = {r: w.task(one_turn(60 * r), hand=60) for r in (1.0, 0.95, 3.0, 0.3, 1.5)}
    worst = w.check().paces[0].worst
    assert [c.task_id for c in worst] == [ids[0.3], ids[3.0], ids[1.5]]


def test_fewer_than_three_shows_them_all_and_ties_go_by_id(w: World) -> None:
    a = w.task(one_turn(30), hand=60)
    b = w.task(one_turn(120), hand=60)  # |ln 0.5| == |ln 2|
    assert [c.task_id for c in w.check().paces[0].worst] == [a, b]


def test_a_task_measured_zero_is_kept_and_worst(w: World) -> None:
    zero_a = w.task(one_turn(60), hand=60)
    zero_b = w.task(one_turn(60), hand=60)
    w.conn.execute("UPDATE tasks SET active_s = 0 WHERE id IN (?, ?)", (zero_a, zero_b))
    w.task(one_turn(60), hand=60)
    p = w.check().paces[0]
    assert [c.task_id for c in p.worst[:2]] == [zero_a, zero_b]
    assert p.median == 0.0  # the raw ratios: 0, 0, 1
    assert p.spread is not None
    assert math.isfinite(p.spread)


# --- what if ---


def test_the_grid_recomputes_every_cell(w: World) -> None:
    # Claude's turns 1 min each; gaps 12, 18, 25, 40, 50 min
    turns = [(0, 1), (13, 14), (32, 33), (58, 59), (99, 100), (150, 151)]
    w.task(turns, hand=60)
    grid = w.check().paces[0].grid
    counted = {(5, 2): 25, (5, 3): 32, (10, 2): 60, (10, 3): 75, (15, 2): 85, (15, 3): 110}
    assert set(grid) == set(counted)
    for cell, gaps in counted.items():
        assert grid[cell] == pytest.approx((6 + gaps) / 60), cell


def test_the_todays_cell_matches_the_main_median(w: World) -> None:
    for gap in (3, 20, 40):
        w.task([(0, 10), (10 + gap, 30 + gap)], hand=50)
    p = w.check().paces[0]
    assert p.grid[(5, 2)] == pytest.approx(p.median)


# --- skipped, never counted ---


def test_only_done_current_tasks_count(w: World) -> None:
    w.task(one_turn(60), hand=60)
    w.task(one_turn(60), hand=60, end="active")
    w.task(one_turn(60), hand=60, end="dropped")
    retracted = w.task(one_turn(60), hand=60)
    w.conn.execute("UPDATE tasks SET record_status = 'retracted' WHERE id = ?", (retracted,))
    w.hand_uuid("0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b", 60, ref="t77")  # forgotten
    check = w.check()
    assert check.paces[0].n == 1
    assert check.skipped == {"active": 1, "dropped": 1, "retracted": 1, "unknown": 1}


def test_a_display_id_that_isnt_the_uuids_task_is_named_not_guessed(w: World) -> None:
    first = w.task(one_turn(60), hand=60)
    second = w.task(one_turn(60))
    w.hand(first, 60, ref=f"t{second}")  # the later block wins: then skipped
    w.task(one_turn(60), hand=60)
    w.hand(first, 60, ref="t999")  # no such task: the later one again
    check = w.check()
    assert check.paces[0].n == 1
    assert check.skipped == {"id mismatch": 1}
    assert check.mismatches == (("t999", f"t{first}"),)


def test_an_uppercase_uuid_finds_its_task(w: World) -> None:
    task = w.task(one_turn(60))
    uuid = str(w.conn.execute("SELECT uuid FROM tasks WHERE id = ?", (task,)).fetchone()[0])
    w.hand(task, 60, uuid=uuid.upper())
    assert w.check().paces[0].n == 1


def test_bad_blocks_are_counted(w: World) -> None:
    task = w.task(one_turn(60))
    w.hand(task, 60, breaks_min="-1")
    w.hand_uuid("not-a-uuid", 60)
    check = w.check()
    assert check.paces == ()
    assert check.skipped == {"bad block": 2}


def test_a_stored_time_that_todays_events_dont_give_is_stale(w: World) -> None:
    fresh = w.task(one_turn(60), hand=60)
    old = w.task(one_turn(60), hand=60)
    w.conn.execute("UPDATE tasks SET active_s = 30 * 60 WHERE id = ?", (old,))
    check = w.check()
    assert check.stale == 1
    ratios = {c.task_id: c.ratio for c in check.paces[0].worst}
    assert ratios == {fresh: pytest.approx(1.0), old: pytest.approx(0.5)}  # the stored time


# --- read-only, independent, no text ---


def test_the_check_writes_nothing(w: World, tmp_path: Path) -> None:
    for minutes in (30, 60, 90):
        w.task(one_turn(minutes), hand=60)
    w.conn.commit()
    before = [list(map(tuple, w.conn.execute(f"SELECT * FROM {t} ORDER BY id"))) for t in TABLES]
    hand_file = (tmp_path / HAND_TIMES).read_bytes()
    w.conn.execute("PRAGMA query_only = ON")
    w.check()
    w.conn.execute("PRAGMA query_only = OFF")
    assert [
        list(map(tuple, w.conn.execute(f"SELECT * FROM {t} ORDER BY id"))) for t in TABLES
    ] == before
    assert (tmp_path / HAND_TIMES).read_bytes() == hand_file


TABLES = ("tasks", "task_spans", "record_events", "time_events", "sessions")


def test_calibration_never_reads_hand_times(w: World, tmp_path: Path) -> None:
    for minutes in (30, 60, 90):
        w.task(one_turn(minutes))
    before = (samples(w.conn), calibrate(samples(w.conn)[0], "feature", pace="claude"))
    for task_id in (1, 2, 3):
        w.hand(task_id, 10)
    assert (samples(w.conn), calibrate(samples(w.conn)[0], "feature", pace="claude")) == before


def test_no_title_or_note_ever_shows(w: World) -> None:
    for minutes in (30, 60, 90):
        w.task(one_turn(minutes), hand=60)
    w.task(one_turn(60), hand=60, pace="user")
    other = w.task(one_turn(60))
    w.hand(1, 60, ref=f"t{other}")
    check = w.check()
    assert "Zebra" not in render(check)
    assert "Zebra" not in repr(check)


# --- the owner's output ---


def test_no_hand_times_says_so(w: World) -> None:
    check = w.check()
    assert (check.paces, check.skipped, check.mismatches, check.stale) == ((), {}, (), 0)
    assert render(check) == "time check: no hand times yet (memjoin timed)\n"


def test_render_shape(w: World) -> None:
    for minutes, gap in ((40, 0), (50, 20), (60, 0)):
        turns = [(0, minutes)] if not gap else [(0, 25), (25 + gap, 25 + gap + 25)]
        w.task(turns, hand=60)
    w.task(one_turn(30), hand=60, pace="user")
    w.task(one_turn(60), hand=60, end="active")
    first_uuid = str(w.conn.execute("SELECT uuid FROM tasks WHERE id = 1").fetchone()[0])
    w.hand_uuid(first_uuid, 60, ref="t9")  # t1's last block names t9
    # t1's block is the mismatch; t2: 50 + 5 cut of a 20-min gap = 55 of 60
    assert render(w.check()) == (
        "time check · measured ÷ hand time · band 0.80 to 1.25\n"
        "Claude's pace · 2 tasks · median 0.96 · too few for a verdict (3 needed)\n"
        "  worst: t2 0.92 (hand 60, measured 55 min: "
        "Claude 50, full 0, cut 5, uncounted 15, waits 0; declared 0)\n"
        "  worst: t3 1.00 (hand 60, measured 60 min: "
        "Claude 60, full 0, cut 0, uncounted 0, waits 0; declared 0)\n"
        "  what-if medians   k 2    k 3\n"
        "  w 5 min           0.96   0.96\n"
        "  w 10 min          1.08   1.08\n"
        "  w 15 min          1.08   1.08\n"
        "the user's pace · 1 task · median 0.50 · too few for a verdict (3 needed)\n"
        "  worst: t4 0.50 (hand 60, measured 30 min: "
        "Claude 30, full 0, cut 0, uncounted 0, waits 0; declared 0)\n"
        "  what-if medians   k 2    k 3\n"
        "  w 5 min           0.50   0.50\n"
        "  w 10 min          0.50   0.50\n"
        "  w 15 min          0.50   0.50\n"
        "skipped: active 1 · id mismatch 1\n"
        "id mismatch: t9 in the file, its uuid is t1's\n"
    )


def test_render_marks_few_and_stale(w: World) -> None:
    for _ in range(3):
        w.task(one_turn(60), hand=60)
    w.conn.execute("UPDATE tasks SET active_s = 59 * 60 WHERE id = 1")
    text = render(w.check())
    assert "Claude's pace · 3 tasks (few) · median 1.00 · spread x1.00 · in band\n" in text
    assert text.endswith(
        "stale: 1 task's stored time differs from today's events; the ratios use the stored time\n"
    )
