"""Calibration (slice 5 cycle 10; plan "Decided by Claude"; pi-eta's formulas, MIT)."""

import json
import math
import sqlite3
from typing import cast

import pytest

from memjoin.core.calibration import (
    Sample,
    calibrate,
    check_raw,
    estimate_json,
    estimate_text,
    samples,
    table,
)
from memjoin.core.ids import new_uuid
from memjoin.core.task_kinds import Pace

AT = "2026-11-05T12:00:00Z"


def s(kind: str, raw: float, actual_min: float) -> Sample:
    return Sample(kind, raw, int(actual_min * 60), "claude")


def u(kind: str, raw: float, actual_min: float) -> Sample:
    return Sample(kind, raw, int(actual_min * 60), "user")


# --- the numbers ---


def test_below_three_tasks_overall_there_is_no_factor() -> None:
    c = calibrate([s("feature", 30, 60), s("feature", 30, 60)], "feature")
    assert (c.factor, c.band, c.n_kind, c.n_global) == (None, None, 2, 2)


def test_three_equal_ratios_give_that_factor() -> None:
    c = calibrate([s("feature", 30, 45)] * 3, "feature")
    assert c.factor == pytest.approx(1.5)
    assert c.band == pytest.approx((45 / 30 * 1.0, 45 / 30 * 1.0))  # no spread: MAD 0
    assert (c.few, c.range95) == (True, None)


def test_the_median_of_log_ratios() -> None:
    data = [s("feature", 10, 10), s("feature", 10, 20), s("feature", 10, 40)]  # ratios 1, 2, 4
    c = calibrate(data, "feature")
    assert c.factor == pytest.approx(2.0)
    # MAD of ln(1), ln(2), ln(4) around ln(2) is ln(2); spread = exp(1.4826 ln 2)
    spread = math.exp(1.4826 * math.log(2))
    assert c.band == pytest.approx((2.0 / spread, 2.0 * spread))


def test_a_kind_is_blended_toward_the_global_factor() -> None:
    others = [s("bugfix", 10, 10)] * 20  # global median ratio 1 (with the two below: still 1)
    mine = [s("feature", 10, 40)] * 2  # ratio 4
    c = calibrate(others + mine, "feature")
    w = 2 / (2 + 10)  # n / (n + min(n_global, 10))
    assert c.factor == pytest.approx(math.exp(w * math.log(4) + (1 - w) * math.log(1)))
    assert (c.n_kind, c.n_global) == (2, 22)


def test_an_unseen_kind_takes_the_global_factor() -> None:
    c = calibrate([s("bugfix", 10, 20)] * 4, "research")
    assert c.factor == pytest.approx(2.0)
    assert c.n_kind == 0


# --- whose pace (phase 4 cycle 11): the two groups never blend ---


def test_the_users_work_never_borrows_claudes_factor() -> None:
    c = calibrate([s("feature", 10, 20)] * 20, "feature", pace="user")
    assert (c.factor, c.band, c.n_kind, c.n_global, c.pace) == (None, None, 0, 0, "user")


def test_a_kind_without_a_named_pace_takes_its_default() -> None:
    claudes = [s("feature", 10, 20)] * 5
    assert calibrate(claudes, "reading").factor is None  # reading is the user's
    assert calibrate(claudes, "reading").pace == "user"
    assert calibrate(claudes, "research").factor == pytest.approx(2.0)
    assert calibrate(claudes, "research").pace == "claude"


def test_a_kind_can_be_measured_in_either_pace() -> None:
    data = [u("feature", 10, 30)] * 3 + [s("feature", 10, 20)] * 4
    theirs = calibrate(data, "feature")
    mine = calibrate(data, "feature", pace="user")
    assert theirs.factor == pytest.approx(2.0)
    assert (theirs.n_kind, theirs.n_global) == (4, 4)
    assert mine.factor == pytest.approx(3.0)
    assert (mine.n_kind, mine.n_global) == (3, 3)


def test_blending_stays_inside_the_pace() -> None:
    data = [
        *[u("feature", 10, 20)] * 2,  # ratio 2
        *[u("reading", 10, 40)] * 10,  # ratio 4
        *[s("feature", 10, 1000)] * 20,  # ratio 100, another pace: invisible
    ]
    c = calibrate(data, "feature", pace="user")
    # the pace's median is ln 4, the weight 2 / (2 + 10), so (1/6) ln 2 + (5/6) ln 4 = (11/6) ln 2
    assert c.factor == pytest.approx(2 ** (11 / 6))
    assert (c.n_kind, c.n_global) == (2, 12)


def test_under_three_of_its_own_a_pace_has_no_factor() -> None:
    others = [s("feature", 10, 20)] * 20
    two = calibrate([*others, *[u("reading", 10, 15)] * 2], "reading")
    three = calibrate([*others, *[u("reading", 10, 15)] * 3], "reading")
    assert (two.factor, two.n_global) == (None, 2)
    assert three.factor == pytest.approx(1.5)
    assert three.n_global == 3


def test_the_range_needs_ten_of_the_paces_own() -> None:
    others = [s("reading", 10, m) for m in range(8, 40)]  # another pace's samples don't count
    nine = calibrate([*others, *[u("reading", 10, m) for m in range(8, 17)]], "reading")
    ten = calibrate([*others, *[u("reading", 10, m) for m in range(8, 18)]], "reading")
    assert (nine.few, nine.range95) == (True, None)
    assert (ten.few, ten.range95 is None) == (False, False)


@pytest.mark.parametrize("kind", ["feature", "chores"])
def test_an_unknown_pace_is_refused(kind: str) -> None:
    with pytest.raises(ValueError, match="unknown"):
        calibrate([], kind, pace=cast(Pace, "both"))


def test_the_text_names_the_users_pace() -> None:
    data = [u("reading", 10, 15)] * 3 + [s("reading", 10, 90)] * 5
    assert estimate_text(calibrate(data, "reading", dropped=1), 20) == (
        "reading (user pace): raw 20 min ≈ 30 min (30-30) x1.5, n=3 of 3, few · 1 dropped"
    )
    assert estimate_text(calibrate(data[:2], "reading"), 20) == (
        "reading (user pace): raw 20 min (no factor yet: 2 of 3 finished tasks)"
    )


def test_the_text_names_claudes_pace_only_where_it_is_not_the_default() -> None:
    data = [s("reading", 10, 20)] * 3 + [s("feature", 10, 20)] * 3
    assert estimate_text(calibrate(data, "reading", pace="claude"), 10).startswith(
        "reading (claude pace): raw 10 min"
    )
    assert estimate_text(calibrate(data, "feature"), 10).startswith("feature: raw 10 min")


def test_the_json_says_which_pace_answered() -> None:
    data = [s("feature", 30, 45)] * 3
    assert estimate_json(calibrate(data, "feature"), 40)["pace"] == "claude"
    assert estimate_json(calibrate(data, "feature", pace="user"), 40)["pace"] == "user"
    assert estimate_json(calibrate(data, "reading"), 40)["pace"] == "user"


CLAUDES = "calibration, Claude's pace"
USERS = "calibration, the user's pace"
HOW = "(raw estimate x factor = expected time)"


def test_the_table_with_nothing() -> None:
    assert table([], {}) == f"{CLAUDES} · 0 finished tasks: no factor yet (3 needed)"


def test_the_table_with_only_the_users_tasks() -> None:
    assert table([u("reading", 10, 15)] * 3, {}).splitlines() == [
        f"{CLAUDES} · 0 finished tasks: no factor yet (3 needed)",
        f"{USERS} · 3 finished tasks {HOW}",
        "reading: x1.5 (1.5-1.5), n=3 of 3, few",
    ]


def test_the_table_with_a_dropped_task_alone_shows_that_pace() -> None:
    assert table([], {("user", "reading"): 1}).splitlines() == [
        f"{CLAUDES} · 0 finished tasks: no factor yet (3 needed)",
        f"{USERS} · 0 finished tasks: no factor yet (3 needed)",
    ]


def test_the_table_keeps_each_pace_apart_in_the_published_order() -> None:
    data = [
        *[s("research", 10, 20)] * 3,
        *[s("feature", 10, 20)] * 3,
        *[s("reading", 10, 20)] * 3,  # a reading Claude did alone: by:claude
        *[u("reading", 10, 15)] * 3,
    ]
    dropped = {("claude", "feature"): 2, ("user", "feature"): 1}
    assert table(data, dropped).splitlines() == [
        f"{CLAUDES} · 9 finished tasks {HOW}",
        "feature: x2.0 (2.0-2.0), n=3 of 9, few · 2 dropped",
        "reading: x2.0 (2.0-2.0), n=3 of 9, few",
        "research: x2.0 (2.0-2.0), n=3 of 9, few",
        f"{USERS} · 3 finished tasks {HOW}",
        "feature: x1.5 (1.5-1.5), n=0 of 3, few · 1 dropped",
        "reading: x1.5 (1.5-1.5), n=3 of 3, few",
    ]


def test_a_pace_under_three_lists_no_kinds() -> None:
    data = [*[s("feature", 10, 20)] * 3, u("reading", 10, 15)]
    assert table(data, {}).splitlines()[-1] == (
        f"{USERS} · 1 finished tasks: no factor yet (3 needed)"
    )


def test_ten_tasks_of_a_kind_give_a_wide_range_and_no_few_mark() -> None:
    data = [s("feature", 10, m) for m in (8, 9, 10, 10, 11, 12, 12, 13, 15, 20)]
    c = calibrate(data, "feature")
    assert c.few is False
    assert c.range95 is not None
    assert c.band is not None
    assert c.range95[0] < c.band[0] < c.band[1] < c.range95[1]


# --- the samples ---


def task(conn: sqlite3.Connection, kind: str = "feature", **kw: object) -> None:
    values: dict[str, object] = {
        "uuid": new_uuid(),
        "title": "x",
        "kind": kind,
        "mode": "build",
        "estimate_min": 30.0,
        "declared_s": 60,
        "status": "done",
        "started_at": AT,
        "ended_at": AT,
        "active_s": 1800,
        "recorded_at": AT,
    } | kw
    cols = ", ".join(values)
    conn.execute(
        f"INSERT INTO tasks ({cols}) VALUES ({', '.join('?' * len(values))})", list(values.values())
    )


def test_only_trustworthy_tasks_are_samples(conn: sqlite3.Connection) -> None:
    task(conn)  # counts
    task(conn, status="dropped")  # dropped never calibrates (counted apart)
    task(conn, status="active", ended_at=None)
    task(conn, record_status="retracted")
    task(conn, estimate_min=None)  # no estimate made before the work
    task(conn, active_s=59)  # under a minute
    task(conn, declared_s=1800)  # declared in hindsight: the declaring turn took the estimate
    found, dropped = samples(conn)
    assert found == [Sample("feature", 30.0, 1800, "claude")]
    assert dropped == {("claude", "feature"): 1}


def test_dropped_tasks_count_in_their_own_pace(conn: sqlite3.Connection) -> None:
    task(conn, kind="reading", status="dropped", pace="user")
    task(conn, status="dropped")
    task(conn, status="dropped")
    task(conn, status="dropped", pace="user", record_status="retracted")  # not a task
    assert samples(conn)[1] == {("user", "reading"): 1, ("claude", "feature"): 2}


def test_a_sample_says_whose_pace_it_measured(conn: sqlite3.Connection) -> None:
    task(conn, pace="user")
    task(conn, kind="reading", pace="claude")
    assert [x.pace for x in samples(conn)[0]] == ["user", "claude"]


# --- the text ---


def test_the_estimate_text() -> None:
    data = [s("feature", 10, 16)] * 7 + [s("bugfix", 10, 10)] * 13
    text = estimate_text(calibrate(data, "feature", dropped=2), 45)
    assert text.startswith("feature: raw 45 min ≈ ")
    assert "n=7 of 20, few" in text
    assert text.endswith("· 2 dropped")


def test_the_estimate_text_without_a_factor() -> None:
    text = estimate_text(calibrate([s("feature", 10, 16)], "feature"), 45)
    assert text == "feature: raw 45 min (no factor yet: 1 of 3 finished tasks)"


@pytest.mark.parametrize("raw", [0, 1441])
def test_a_raw_estimate_out_of_range_is_refused(raw: int) -> None:
    with pytest.raises(ValueError, match="estimate"):
        estimate_text(calibrate([], "feature"), raw)


def test_an_unknown_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="kind"):
        calibrate([], "chores")


# --- after the review ---


def test_the_exact_text() -> None:
    """7 feature tasks at x1.6, 13 bugfix at x1: global median 1, w = 7/17,
    factor = exp(7/17 ln 1.6) = 1.2135; no spread of its own."""
    data = [s("feature", 10, 16)] * 7 + [s("bugfix", 10, 10)] * 13
    text = estimate_text(calibrate(data, "feature", dropped=2), 45)
    assert text == "feature: raw 45 min ≈ 55 min (55-55) x1.2, n=7 of 20, few · 2 dropped"


def test_the_range_needs_ten_of_the_kinds_own() -> None:
    spread_out = [s("bugfix", 10, m) for m in range(5, 35)]
    small = calibrate([*spread_out, s("feature", 10, 15), s("feature", 10, 20)], "feature")
    assert (small.few, small.range95) == (True, None)
    nine = calibrate([s("feature", 10, m) for m in range(8, 17)], "feature")
    ten = calibrate([s("feature", 10, m) for m in range(8, 18)], "feature")
    assert (nine.few, nine.range95 is None, ten.few, ten.range95 is None) == (
        True,
        True,
        False,
        False,
    )


def test_which_spread_a_kind_uses() -> None:
    others = [s("bugfix", 10, m) for m in (5, 10, 20, 40)]
    two = calibrate([*others, s("feature", 10, 10), s("feature", 10, 10)], "feature")
    assert two.band is not None
    assert two.band[0] < two.band[1]  # the global spread: two own tasks are too few
    three = calibrate([*others, *[s("feature", 10, 10)] * 3], "feature")
    assert three.band is not None
    assert three.band[0] == pytest.approx(three.band[1])  # its own, which is 0


@pytest.mark.parametrize(
    "bad", [Sample("feature", 0, 600, "claude"), Sample("feature", 10, 0, "claude")]
)
def test_unusable_samples_are_refused(bad: Sample) -> None:
    with pytest.raises(ValueError, match="sample"):
        calibrate([bad, s("feature", 10, 10), s("feature", 10, 10)], "feature")


def test_a_shown_minute_is_at_least_one() -> None:
    data = [s("feature", 10, 1), s("feature", 10, 2), s("feature", 10, 8)]
    assert "≈ 1 min (1-" in estimate_text(calibrate(data, "feature"), 2)


def test_sample_boundaries(conn: sqlite3.Connection) -> None:
    task(conn, active_s=60)  # counts
    task(conn, declared_s=1799)  # counts
    task(conn, declared_s=1800)  # hindsight
    task(conn, status="dropped", estimate_min=None)  # dropped counts without an estimate
    task(conn, status="dropped", record_status="retracted")  # not a task: not counted
    found, dropped = samples(conn)
    assert [x.active_s for x in found] == [60, 1800]
    assert dropped == {("claude", "feature"): 1}


def test_a_forecast_whose_turn_outlasted_its_estimate_is_a_sample(conn: sqlite3.Connection) -> None:
    """The start line (cycle 18a) stores `declared_s` 0: the estimate came before the work."""
    task(conn, declared_s=0, active_s=3600)
    assert samples(conn)[0] == [Sample("feature", 30.0, 3600, "claude")]


def test_a_sample_carries_its_tasks_model(conn: sqlite3.Connection) -> None:
    """The task's own model, and None for the rows from before models were stored."""
    task(conn, model="model-a")
    task(conn, model="model-b")
    task(conn)
    assert [x.model for x in samples(conn)[0]] == ["model-a", "model-b", None]


def test_samples_come_oldest_first(conn: sqlite3.Connection) -> None:
    """The user pace's "latest 10" (predictors) depends on this order."""
    for active_s in (300, 100, 200):
        task(conn, active_s=active_s)
    assert [x.active_s for x in samples(conn)[0]] == [300, 100, 200]


@pytest.mark.parametrize("raw", [1, 1.5, 1440])
def test_check_raw_accepts_the_range_and_its_edges(raw: float) -> None:
    check_raw(raw)


@pytest.mark.parametrize("raw", [0, 0.5, 1440.5, 1441, math.nan, math.inf])
def test_check_raw_refuses_what_is_outside(raw: float) -> None:
    with pytest.raises(ValueError, match="raw estimate"):
        check_raw(raw)


# --- the machine-readable estimate (phase 4 cycle 6): a public contract ---

KEYS = {
    "kind",
    "raw_min",
    "expected_min",
    "low_min",
    "high_min",
    "range95_min",
    "factor",
    "n_kind",
    "n_global",
    "few",
    "dropped",
    "pace",
    "combined_min",
    "by_min",
    "correction",  # D-048: added, as the contract allows
}
SPREAD_OUT = [10, 12, 14, 16, 18, 20, 22, 24, 26, 30]


def test_the_json_estimate() -> None:
    data = [s("feature", 30, 45)] * 3 + [s("bugfix", 30, 45)] * 5
    assert estimate_json(calibrate(data, "feature", dropped=2), 40) == {
        "kind": "feature",
        "raw_min": 40,
        "expected_min": 60,
        "low_min": 60,
        "high_min": 60,
        "range95_min": None,
        "factor": 1.5,
        "n_kind": 3,
        "n_global": 8,
        "few": True,
        "dropped": 2,
        "pace": "claude",
        "combined_min": None,
        "by_min": None,
        "correction": "on",
    }


@pytest.mark.parametrize(
    ("combined", "by", "expected"),
    [
        (7.6, 15.4, (8, 15)),  # rounded, not cut off
        (0.4, 0.6, (1, 1)),  # at least 1, as every shown minute
        (20.0, None, (20, None)),  # a centre before three scored tasks
    ],
)
def test_the_json_estimate_carries_the_prediction(
    combined: float, by: float | None, expected: tuple[int, int | None]
) -> None:
    result = estimate_json(
        calibrate([s("bugfix", 10, 20)] * 3, "bugfix"), 10, combined=combined, by=by
    )
    assert (result["combined_min"], result["by_min"]) == expected
    assert all(not isinstance(result[key], float) for key in ("combined_min", "by_min"))


def test_the_json_estimate_follows_its_input() -> None:
    result = estimate_json(calibrate([s("bugfix", 10, 20)] * 3, "bugfix"), 10)
    assert (result["kind"], result["expected_min"], result["factor"]) == ("bugfix", 20, 2.0)
    assert result["dropped"] == 0


def test_the_factor_has_three_decimals() -> None:
    assert estimate_json(calibrate([s("feature", 3, 4)] * 3, "feature"), 3)["factor"] == 1.333


@pytest.mark.parametrize(
    ("data", "n_kind", "n_global"),
    [([], 0, 0), ([s("feature", 10, 15), s("bugfix", 10, 15)], 1, 2)],
)
def test_the_json_estimate_without_a_factor(data: list[Sample], n_kind: int, n_global: int) -> None:
    result = estimate_json(calibrate(data, "feature"), 45)
    for empty in ("expected_min", "low_min", "high_min", "range95_min", "factor"):
        assert result[empty] is None, empty
    assert (result["raw_min"], result["n_kind"], result["n_global"]) == (45, n_kind, n_global)
    assert result["few"] is True


def test_a_kind_without_tasks_takes_the_global_factor() -> None:
    result = estimate_json(calibrate([s("bugfix", 10, 20)] * 5, "feature"), 10)
    assert result["expected_min"] == 20
    assert (result["n_kind"], result["n_global"]) == (0, 5)
    assert result["few"] is True
    assert result["range95_min"] is None


def test_the_range_comes_from_ten_of_the_kinds_own() -> None:
    nine = [s("feature", 10, a) for a in SPREAD_OUT[:9]]
    ten = [s("feature", 10, a) for a in SPREAD_OUT]
    assert estimate_json(calibrate(nine, "feature"), 60)["range95_min"] is None
    assert estimate_json(calibrate(nine, "feature"), 60)["few"] is True
    wide = calibrate(ten, "feature")
    result = estimate_json(wide, 60)
    assert result["few"] is False
    assert wide.range95 is not None
    assert result["range95_min"] == [max(1, round(60 * f)) for f in wide.range95]


def test_the_range_is_wider_than_the_band_and_in_order() -> None:
    result = estimate_json(calibrate([s("feature", 10, a) for a in SPREAD_OUT], "feature"), 60)
    low, high = result["range95_min"] or [0, 0]
    assert low < (result["low_min"] or 0)
    assert (result["low_min"] or 0) <= (result["expected_min"] or 0) <= (result["high_min"] or 0)
    assert (result["high_min"] or 0) < high


def test_every_shown_minute_is_at_least_one() -> None:
    tiny = [s("feature", 100, 1 + i / 10) for i in range(10)]
    result = estimate_json(calibrate(tiny, "feature"), 1)
    assert (result["expected_min"], result["low_min"]) == (1, 1)
    assert (result["range95_min"] or [0])[0] == 1


@pytest.mark.parametrize("raw", [0, 1441])
def test_a_json_raw_estimate_out_of_range_is_refused(raw: int) -> None:
    with pytest.raises(ValueError, match="estimate"):
        estimate_json(calibrate([], "feature"), raw)


@pytest.mark.parametrize("raw", [1, 1440])
def test_a_json_raw_estimate_on_the_limits_is_taken(raw: int) -> None:
    assert estimate_json(calibrate([], "feature"), raw)["raw_min"] == raw


@pytest.mark.parametrize(
    "data",
    [[], [s("feature", 10, 15)] * 3, [s("feature", 10, a) for a in SPREAD_OUT]],
    ids=["no factor", "factor", "range"],
)
def test_the_contract_has_these_keys_and_types(data: list[Sample]) -> None:
    result = estimate_json(calibrate(data, "feature", dropped=1), 45)
    assert set(result) == KEYS
    for name in ("raw_min", "n_kind", "n_global", "dropped"):
        assert type(result[name]) is int, name
    assert type(result["few"]) is bool
    assert result["correction"] == "on"
    plain: dict[str, object] = dict(result)
    for name in ("expected_min", "low_min", "high_min"):
        assert plain[name] is None or type(plain[name]) is int, name
    assert result["factor"] is None or type(result["factor"]) is float
    assert result["range95_min"] is None or all(type(v) is int for v in result["range95_min"])
    json.dumps(result, allow_nan=False)  # raises on NaN or infinity


@pytest.mark.parametrize(
    ("data", "raw"),
    [
        ([s("feature", 10, 15)] * 3, 45),
        ([s("feature", 10, 1), s("feature", 10, 2), s("feature", 10, 8)], 2),
        ([s("feature", 10, a) for a in SPREAD_OUT], 90),
    ],
)
def test_the_json_and_the_text_show_the_same_minutes(data: list[Sample], raw: int) -> None:
    calibration = calibrate(data, "feature")
    result = estimate_json(calibration, raw)
    shown = f"≈ {result['expected_min']} min ({result['low_min']}-{result['high_min']})"
    assert shown in estimate_text(calibration, raw)


# --- the correction switched off (D-048) ---

CORRECTED = (
    "expected_min",
    "low_min",
    "high_min",
    "range95_min",
    "factor",
    "combined_min",
    "by_min",
)


def test_the_json_estimate_says_the_correction_is_on() -> None:
    result = estimate_json(calibrate([s("bugfix", 10, 20)] * 3, "bugfix"), 10)
    assert set(result) == KEYS
    assert result["correction"] == "on"


def test_with_the_correction_off_no_corrected_number_is_given() -> None:
    data = [s("feature", 30, 45)] * 12 + [s("bugfix", 30, 45)] * 5
    result = estimate_json(
        calibrate(data, "feature", dropped=2), 40, combined=50.0, by=70.0, correct=False
    )
    assert set(result) == KEYS
    assert result["correction"] == "off"
    assert all(result[key] is None for key in CORRECTED)  # type: ignore[literal-required]
    assert (result["kind"], result["raw_min"], result["pace"]) == ("feature", 40, "claude")
    assert (result["n_kind"], result["n_global"], result["few"], result["dropped"]) == (
        12,
        17,
        False,
        2,
    )


def test_with_the_correction_off_and_no_tasks_the_shape_stays() -> None:
    result = estimate_json(calibrate([], "feature"), 40, correct=False)
    assert set(result) == KEYS
    assert all(result[key] is None for key in CORRECTED)  # type: ignore[literal-required]
    assert (result["n_kind"], result["n_global"]) == (0, 0)


def test_the_text_says_when_the_correction_is_off() -> None:
    calibration = calibrate([s("bugfix", 10, 20)] * 3, "bugfix")
    on = estimate_text(calibration, 10)
    assert estimate_text(calibration, 10, correct=False) == on + " · correction off"
