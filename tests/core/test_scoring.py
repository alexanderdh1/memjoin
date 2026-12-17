"""Scoring stored predictions against the real time (phase 4 cycle 12c)."""

import math
import sqlite3
from typing import Any

import pytest

from memjoin.core.ids import new_uuid
from memjoin.core.scoring import Board, Row, Scored, board, by_minutes, scored_tasks, upper_factor

AT = "2026-11-05T12:00:00Z"


def s(
    real: float,
    combined: float,
    raw: float = 999.0,
    kind: float | None = None,
    scaled: float | None = None,
    curve: float | None = None,
    like: float | None = None,
    started: str = "",
    ended: str = "",
) -> Scored:
    return Scored(real, raw, kind, scaled, curve, like, combined, started, ended)


def timed(value: float, started: int, ended: int) -> Scored:
    """real / combined = `value`, started and ended at minute marks of one day."""
    return s(value * 10, 10.0, started=f"2026-11-05T10:{started:02}:00Z", ended=minute(ended))


def minute(m: int, second: int = 0) -> str:
    return f"2026-11-05T10:{m:02}:{second:02}Z"


def ratios(*values: float) -> list[Scored]:
    """Tasks whose real / combined are `values`; the raw estimate is far from all of them."""
    return [s(value * 10, 10.0) for value in values]


def row(b: Board, name: str) -> Row:
    return next(r for r in b.rows if r.name == name)


# --- the upper value ---


@pytest.mark.parametrize("count", [0, 1, 2])
def test_no_factor_under_three_tasks(count: int) -> None:
    assert upper_factor(ratios(*[2.0] * count)) is None


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((0.5, 2.0, 1.5), 2.0),  # n=3, k=3; unsorted
        ((4.0, 1.0, 3.0, 2.0), 4.0),  # n=4, k=4
        ((1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0), 6.0),  # n=7, k=6
        ((8.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0), 7.0),  # n=8, k=7
    ],
)
def test_the_factor_is_the_rank_rules_ratio_of_real_to_combined(
    values: tuple[float, ...], expected: float
) -> None:
    assert upper_factor(ratios(*values)) == pytest.approx(expected)


def test_the_factor_is_never_under_one() -> None:
    assert upper_factor(ratios(0.5, 0.6, 0.7)) == 1.0


def test_by_is_the_combined_value_times_the_factor() -> None:
    assert by_minutes(20.0, ratios(0.5, 2.0, 1.5)) == pytest.approx(40.0)
    assert by_minutes(20.0, ratios(2.0, 2.0)) is None


# --- the squared miss ---


def test_a_miss_by_a_factor_scores_that_factor() -> None:
    b = board([s(20, 20, raw=40, kind=20)], "claude")
    assert row(b, "raw").squared_miss == pytest.approx(2.0)
    assert row(b, "kind").squared_miss == pytest.approx(1.0)


def test_the_miss_is_the_root_mean_square_of_the_logs() -> None:
    b = board([s(20, 20, raw=10), s(20, 20, raw=160)], "claude")  # x2 and x8
    want = math.exp(math.sqrt((math.log(2) ** 2 + math.log(8) ** 2) / 2))
    assert row(b, "raw").squared_miss == pytest.approx(want)


def test_ten_exact_and_one_wild_is_worse_than_eleven_nearly_right() -> None:
    """The owner's requirement: the number is for real people."""
    wild = board([*[s(20, 20)] * 10, s(20, 160)], "claude")
    near = board([s(20, 24)] * 11, "claude")
    assert row(wild, "combined").squared_miss > row(near, "combined").squared_miss


def test_too_high_and_too_low_miss_alike() -> None:
    high, low = board([s(20, 40)], "claude"), board([s(20, 10)], "claude")
    assert row(high, "combined").squared_miss == pytest.approx(row(low, "combined").squared_miss)


# --- noticed, worst, longer (values exact in binary: a failure here is logic, not rounding) ---


@pytest.mark.parametrize(
    ("real", "predicted", "noticed"),
    [
        (30.0, 20.0, 0),  # x1.5 exactly, 10 min off
        (16.0, 10.0, 1),  # x1.6, 6 min off
        (10.0, 16.0, 1),  # the same the other way
        (10.0, 5.0, 0),  # x2, exactly 5 min off
        (12.0, 6.0, 1),  # x2, 6 min off
        (360.0, 300.0, 0),  # 60 min off, but only x1.2
    ],
)
def test_noticed_takes_both_a_factor_and_minutes(
    real: float, predicted: float, noticed: int
) -> None:
    assert row(board([s(real, predicted)], "claude"), "combined").noticed == noticed


def test_the_worst_miss_is_in_minutes() -> None:
    b = board([s(4, 1), s(240, 200)], "claude")  # x4 is 3 min off, x1.2 is 40
    assert row(b, "combined").worst_min == pytest.approx(40)


def test_ran_longer_is_strict() -> None:
    b = board([s(20, 20), s(30, 20), s(10, 20)], "claude")
    assert row(b, "combined").ran_longer == 1


# --- which rows ---


def test_rows_come_in_order_and_an_absent_predictor_has_none() -> None:
    b = board([s(20, 20, raw=40, kind=20, scaled=30, curve=25)], "user")
    assert [r.name for r in b.rows] == ["raw", "kind", "scaled", "curve", "combined"]
    assert (b.pace, b.n) == ("user", 1)


def test_a_predictor_is_scored_only_where_it_existed() -> None:
    tasks = [s(20, 20, curve=40), s(20, 20, curve=20), s(500, 20)]
    curve = row(board(tasks, "claude"), "curve")
    assert curve.n == 2
    assert curve.worst_min == pytest.approx(20)
    assert curve.squared_miss == pytest.approx(math.exp(math.sqrt(math.log(2) ** 2 / 2)))


def test_nothing_scored() -> None:
    assert board([], "claude") == Board("claude", 0, (), 0, 0, None, None)


# --- by, walking forward ---


def test_by_starts_after_three_tasks() -> None:
    assert board(ratios(1.0, 1.0, 1.0), "claude").by_n == 0
    assert board(ratios(1.0, 1.0, 1.0, 1.0), "claude").by_n == 1


def test_a_later_task_changes_no_earlier_by() -> None:
    first = ratios(2.0, 2.0, 2.0, 1.0, 1.0)
    assert board(first, "claude").by_under == board([*first, s(9000, 10)], "claude").by_under


def test_the_real_time_on_the_by_counts_as_under() -> None:
    b = board(ratios(2.0, 2.0, 2.0, 2.0), "claude")
    assert (b.by_n, b.by_under) == (1, 1)


def test_a_task_is_judged_only_by_those_before_it() -> None:
    """Over all four the factor would be 2 and the last task under it; before it, 1."""
    assert board(ratios(1.0, 1.0, 1.0, 2.0), "claude").by_under == 0


def test_a_task_is_judged_only_by_those_that_ended_before_it_started() -> None:
    """Wave 2, A3.9: the third ended after the fourth started, so the fourth had 2 known."""
    tasks = [timed(1.0, 0, 5), timed(1.0, 6, 10), timed(1.0, 11, 30), timed(1.0, 20, 25)]
    assert board(tasks, "claude").by_n == 0


def test_an_early_task_without_a_by_and_a_later_one_with_it() -> None:
    tasks = [
        timed(1.0, 0, 5),
        timed(1.0, 6, 10),
        timed(1.0, 11, 40),  # still running when the next two start
        timed(2.0, 12, 15),  # 2 known: no by
        timed(1.0, 41, 45),  # 4 known: judged
    ]
    b = board(tasks, "claude")
    assert (b.by_n, b.by_under) == (1, 1)


def test_tasks_that_never_overlap_walk_as_before() -> None:
    tasks = [timed(1.0, 0, 5), timed(1.0, 6, 10), timed(1.0, 11, 15), timed(2.0, 16, 20)]
    assert (board(tasks, "claude").by_n, board(tasks, "claude").by_under) == (1, 0)


@pytest.mark.parametrize(("ended", "judged"), [(minute(20), 1), (minute(20, 1), 0)])
def test_an_end_at_the_start_is_known_and_a_second_later_is_not(ended: str, judged: int) -> None:
    tasks = [timed(1.0, 0, 5), timed(1.0, 6, 10)]
    tasks += [s(10, 10, started=minute(11), ended=ended), s(10, 10, started=minute(20))]
    assert board(tasks, "claude").by_n == judged


def test_an_earlier_task_with_no_end_is_not_known() -> None:
    tasks = [timed(1.0, 0, 5), timed(1.0, 6, 10), s(10, 10, started=minute(11))]
    tasks += [s(10, 10, started=minute(20), ended=minute(25))]
    assert board(tasks, "claude").by_n == 0


def test_the_floor_of_one_applies_while_walking() -> None:
    b = board(ratios(0.5, 0.5, 0.5, 0.875), "claude")
    assert (b.by_n, b.by_under) == (1, 1)


# --- the permutation test ---


def varied(count: int, *, raw_factor: float, combined_factor: float) -> list[Scored]:
    tasks = []
    for n in range(count):
        wobble = 1 + (n % 5) / 10
        tasks.append(s(20.0, 20.0 * combined_factor * wobble, raw=20.0 * raw_factor * wobble))
    return tasks


def test_no_test_under_thirty_tasks() -> None:
    assert board(varied(29, raw_factor=5, combined_factor=1), "claude").p_value is None
    assert board(varied(29, raw_factor=5, combined_factor=1), "claude").combined_better is None
    assert board(varied(30, raw_factor=5, combined_factor=1), "claude").p_value is not None


def test_the_test_gives_the_same_answer_every_time() -> None:
    tasks = varied(30, raw_factor=2, combined_factor=1.5)
    first = board(tasks, "claude").p_value
    board(varied(31, raw_factor=9, combined_factor=1), "claude")
    assert board(tasks, "claude").p_value == first


def test_a_better_combination_is_found_and_says_so() -> None:
    b = board(varied(30, raw_factor=5, combined_factor=1), "claude")
    assert b.p_value is not None
    assert b.p_value < 0.01
    assert b.combined_better is True


def test_a_worse_combination_is_found_and_says_so() -> None:
    b = board(varied(30, raw_factor=1, combined_factor=5), "claude")
    assert b.p_value is not None
    assert b.p_value < 0.01
    assert b.combined_better is False


def test_no_difference_gives_one() -> None:
    b = board([s(20, 40, raw=40)] * 30, "claude")
    assert b.p_value == 1.0
    assert b.combined_better is None


def test_every_task_the_same_way_is_no_error() -> None:
    b = board([s(20, 20, raw=40)] * 30, "claude")
    assert b.p_value is not None
    assert b.p_value < 0.01


# --- the stored tasks ---


def task(conn: sqlite3.Connection, row_values: dict[str, float] | None = None, **kw: Any) -> int:
    values: dict[str, Any] = {
        "uuid": new_uuid(),
        "title": "x",
        "kind": "feature",
        "mode": "build",
        "estimate_min": 30.0,
        "declared_s": 0,
        "status": "done",
        "started_at": AT,
        "ended_at": AT,
        "active_s": 1800,
        "recorded_at": AT,
    } | kw
    cur = conn.execute(
        f"INSERT INTO tasks ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    if row_values is not None:
        names = ", ".join(row_values)
        conn.execute(
            f"INSERT INTO task_predictions (task_id, {names}) "
            f"VALUES (?, {', '.join('?' * len(row_values))})",
            [cur.lastrowid, *row_values.values()],
        )
    return cur.lastrowid


def test_a_stored_task_comes_back_in_minutes(conn: sqlite3.Connection) -> None:
    task(
        conn,
        {
            "kind_min": 11.0,
            "scaled_min": 12.0,
            "curve_min": 13.0,
            "like_min": 14.0,
            "combined_min": 15.0,
        },
        active_s=1500,
        estimate_min=40.0,
    )
    assert scored_tasks(conn, "claude") == [Scored(25.0, 40.0, 11.0, 12.0, 13.0, 14.0, 15.0)]


def test_a_stored_task_comes_back_with_its_start_and_end(conn: sqlite3.Connection) -> None:
    task(
        conn,
        {"combined_min": 15.0},
        started_at="2026-11-05T09:00:00Z",
        ended_at="2026-11-05T09:40:00Z",
    )
    (found,) = scored_tasks(conn, "claude")
    assert (found.started, found.ended) == ("2026-11-05T09:00:00Z", "2026-11-05T09:40:00Z")


def test_an_absent_predictor_comes_back_as_none(conn: sqlite3.Connection) -> None:
    task(conn, {"combined_min": 15.0})
    assert scored_tasks(conn, "claude") == [Scored(30.0, 30.0, None, None, None, None, 15.0)]


@pytest.mark.parametrize(
    "overrides",
    [
        {"record_status": "retracted"},
        {"status": "dropped"},
        {"status": "active", "ended_at": None},
        {"active_s": 59},
        {"declared_s": 1800},
    ],
)
def test_only_samples_are_scored(conn: sqlite3.Connection, overrides: dict[str, Any]) -> None:
    task(conn, {"combined_min": 15.0}, **overrides)
    assert scored_tasks(conn, "claude") == []


def test_a_sample_without_predictions_is_not_scored(conn: sqlite3.Connection) -> None:
    task(conn)
    assert scored_tasks(conn, "claude") == []


def test_each_pace_gets_its_own(conn: sqlite3.Connection) -> None:
    task(conn, {"combined_min": 15.0}, model="a")
    task(conn, {"combined_min": 16.0}, pace="user", model="b")
    assert [x.combined for x in scored_tasks(conn, "claude")] == [15.0]
    assert [x.combined for x in scored_tasks(conn, "user")] == [16.0]


def test_the_oldest_comes_first(conn: sqlite3.Connection) -> None:
    for combined in (30.0, 10.0, 20.0):
        task(conn, {"combined_min": combined})
    assert [x.combined for x in scored_tasks(conn, "claude")] == [30.0, 10.0, 20.0]
