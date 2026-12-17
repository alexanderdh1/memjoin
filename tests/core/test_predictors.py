"""The time predictors and their combination (phase 4 cycle 12a)."""

import math
from statistics import median

import pytest

from memjoin.core.calibration import Sample, calibrate
from memjoin.core.predictors import Predictions, predict

NOTHING = Predictions(None, None, None, None, None)
RAWS = (10, 20, 40, 80, 160)  # with real = raw ** 1.5: a line of slope 1.5 in log space


def c(raw: float, real: float, kind: str = "feature", model: str | None = None) -> Sample:
    return Sample(kind, raw, round(real * 60), "claude", model)


def u(raw: float, real: float, kind: str = "reading", model: str | None = None) -> Sample:
    return Sample(kind, raw, round(real * 60), "user", model)


def on_the_line(raws: tuple[int, ...] = RAWS) -> list[Sample]:
    return [c(raw, raw**1.5) for raw in raws]


def number(value: float | None) -> float:
    assert value is not None
    return value


# --- too little data ---


def test_under_three_samples_nothing_is_predicted_not_even_like() -> None:
    assert predict([c(30, 15)] * 2, "feature", 30, pace="claude", like_min=5) == NOTHING


def test_the_other_paces_samples_do_not_count() -> None:
    data = [c(30, 15)] * 2 + [u(30, 15, "feature")] * 5
    assert predict(data, "feature", 30, pace="claude") == NOTHING


def test_no_samples_at_all() -> None:
    assert predict([], "feature", 30, pace="claude") == NOTHING


def test_three_samples_give_kind_scaled_and_combined() -> None:
    p = predict([c(30, 15)] * 3, "feature", 30, pace="claude")
    assert p.kind == pytest.approx(15)
    assert p.scaled == pytest.approx(15)
    assert p.combined == pytest.approx(15)
    assert (p.curve, p.like) == (None, None)


# --- kind: the median real time ---


def test_kind_is_the_median_real_time_from_three_of_the_kind() -> None:
    data = [c(30, m) for m in (10, 20, 40)] + [c(30, 100, "bugfix")] * 2
    assert predict(data, "feature", 30, pace="claude").kind == pytest.approx(20)


def test_kind_with_an_even_count_averages_the_middle_two_in_minutes() -> None:
    data = [c(30, m) for m in (10, 20, 30, 50)]
    assert predict(data, "feature", 30, pace="claude").kind == pytest.approx(25)


def test_kind_with_fewer_than_three_falls_back_to_the_paces_median() -> None:
    data = [c(30, 10)] * 2 + [c(30, m, "bugfix") for m in (30, 50, 70)]
    assert predict(data, "feature", 30, pace="claude").kind == pytest.approx(30)


def test_the_fallback_with_an_even_count_averages_in_minutes() -> None:
    data = [c(30, 10)] * 2 + [c(30, m, "bugfix") for m in (30, 50, 70, 90)]
    assert predict(data, "feature", 30, pace="claude").kind == pytest.approx(40)


def test_kind_does_not_depend_on_the_raw_estimate() -> None:
    data = [c(30, m) for m in (10, 20, 40)]
    low = predict(data, "feature", 10, pace="claude")
    high = predict(data, "feature", 100, pace="claude")
    assert low.kind == high.kind == pytest.approx(20)


def test_kind_ignores_the_other_pace() -> None:
    data = [c(30, m) for m in (10, 20, 40)]
    with_user = data + [u(30, 900, "feature")] * 5
    assert predict(with_user, "feature", 30, pace="claude") == predict(
        data, "feature", 30, pace="claude"
    )


# --- scaled: the multiplier, and a model's shift ---


def test_scaled_is_todays_multiplier_times_the_raw_estimate() -> None:
    data = [c(10, 20), c(10, 30), c(20, 20), c(10, 5, "bugfix"), c(10, 10, "bugfix")]
    factor = number(calibrate(data, "feature", pace="claude").factor)
    assert predict(data, "feature", 25, pace="claude").scaled == pytest.approx(25 * factor)


@pytest.mark.parametrize("model", ["new-model", None])
def test_no_samples_of_the_model_means_no_shift(model: str | None) -> None:
    data = [c(10, 20, model="old")] * 3 + [c(10, 80, model="older")]
    factor = number(calibrate(data, "feature", pace="claude").factor)
    assert predict(data, "feature", 30, pace="claude", model=model).scaled == pytest.approx(
        30 * factor
    )


def test_rows_without_a_model_are_not_the_current_model() -> None:
    data = [c(10, 10, model="old")] * 6 + [c(10, 40)] * 3
    assert predict(data, "feature", 30, pace="claude", model=None).scaled == pytest.approx(30)
    assert predict(data, "feature", 30, pace="claude", model="b").scaled == pytest.approx(30)


def test_three_tasks_of_a_new_model_weigh_as_much_as_the_old_ones() -> None:
    data = [c(10, 10, model="a")] * 6 + [c(10, 40, model="b")] * 3
    assert predict(data, "feature", 30, pace="claude", model="b").scaled == pytest.approx(60)


def test_one_task_of_a_new_model_weighs_a_quarter() -> None:
    data = [c(10, 10, model="a")] * 6 + [c(10, 40, model="b")]
    assert predict(data, "feature", 30, pace="claude", model="b").scaled == pytest.approx(
        30 * 4**0.25
    )


def test_six_tasks_of_a_new_model_weigh_two_thirds() -> None:
    data = [c(10, 10, model="a")] * 7 + [c(10, 40, model="b")] * 6
    assert predict(data, "feature", 30, pace="claude", model="b").scaled == pytest.approx(
        30 * 4 ** (2 / 3)
    )


def test_a_faster_model_shifts_down() -> None:
    data = [c(10, 10, model="a")] * 6 + [c(10, 2.5, model="b")] * 3
    assert predict(data, "feature", 30, pace="claude", model="b").scaled == pytest.approx(15)


def test_when_every_sample_is_the_current_model_there_is_no_shift() -> None:
    data = [c(10, 20, model="b")] * 5
    assert predict(data, "feature", 30, pace="claude", model="b").scaled == pytest.approx(60)


def test_the_shift_sits_on_top_of_the_kind_blend() -> None:
    """Three tasks of a new model move every kind halfway, also a kind with its own samples."""
    data = [
        *[c(10, 10, "bugfix", "a")] * 6,
        *[c(10, 20, "feature", "a")] * 3,
        *[c(10, 40, "bugfix", "b")] * 3,
    ]
    factor = number(calibrate(data, "feature", pace="claude").factor)
    middle = median(math.log(s.active_s / 60 / s.raw_min) for s in data)
    shift = math.exp(0.5 * (math.log(4) - middle))
    assert predict(data, "feature", 30, pace="claude", model="b").scaled == pytest.approx(
        30 * factor * shift
    )


# --- the user's pace: the latest 10, no model split ---


def test_the_user_pace_has_no_model_split() -> None:
    data = [u(10, 10, model="a")] * 6 + [u(10, 40, model="b")] * 3
    assert predict(data, "reading", 30, pace="user", model="b") == predict(
        data, "reading", 30, pace="user"
    )


def test_the_user_pace_uses_the_latest_samples() -> None:
    slow, fast = [u(30, 90)] * 10, [u(30, 10)] * 10
    assert predict(slow + fast, "reading", 30, pace="user").kind == pytest.approx(10)
    assert predict(fast + slow, "reading", 30, pace="user").kind == pytest.approx(90)


def test_an_eleventh_sample_drops_the_oldest() -> None:
    latest = [u(30, m) for m in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)]
    assert predict([u(30, 9000), *latest], "reading", 30, pace="user") == predict(
        latest, "reading", 30, pace="user"
    )


def test_ten_samples_are_all_used() -> None:
    data = [u(30, 100)] * 5 + [u(30, 10)] * 5
    assert predict(data, "reading", 30, pace="user").kind == pytest.approx(55)


def test_a_kinds_samples_older_than_the_latest_ten_do_not_count() -> None:
    data = [u(30, 100, "exercise")] * 3 + [u(30, 10)] * 10
    assert predict(data, "exercise", 30, pace="user").kind == pytest.approx(10)


def test_the_multiplier_on_the_user_pace_sees_the_latest_ten() -> None:
    data = [u(10, 30)] * 10 + [u(10, 10)] * 10
    assert predict(data, "reading", 30, pace="user").scaled == pytest.approx(30)


def test_the_curve_on_the_user_pace_sees_the_latest_ten() -> None:
    old = [u(raw, 2000 / raw) for raw in (*RAWS, *RAWS)]
    new = [u(raw, raw**1.5) for raw in (*RAWS, *RAWS)]
    assert predict(old + new, "reading", 30, pace="user").curve == pytest.approx(30**1.5, rel=0.01)


def test_claudes_pace_keeps_every_sample() -> None:
    data = [c(30, 100)] * 8 + [c(30, 10)] * 5
    assert predict(data, "feature", 30, pace="claude").kind == pytest.approx(100)


# --- curve ---


def test_no_curve_under_five_samples() -> None:
    data = on_the_line((10, 20, 40, 40))
    assert predict(data, "feature", 30, pace="claude").curve is None


def test_no_curve_from_two_different_raw_estimates() -> None:
    data = on_the_line((10, 10, 10, 20, 20))
    assert predict(data, "feature", 30, pace="claude").curve is None


def test_a_curve_from_five_samples_and_three_different_raw_estimates() -> None:
    data = on_the_line((10, 20, 40, 10, 20))
    assert predict(data, "feature", 30, pace="claude").curve == pytest.approx(30**1.5, rel=0.01)


def test_the_curve_follows_a_slope_other_than_one() -> None:
    assert predict(on_the_line(), "feature", 30, pace="claude").curve == pytest.approx(
        30**1.5, rel=0.01
    )


def test_one_wild_task_does_not_bend_the_curve() -> None:
    data = [*on_the_line((10, 15, 20, 30, 40, 60, 80, 120, 160)), c(200, 200**1.5 * 10)]
    assert predict(data, "feature", 100, pace="claude").curve == pytest.approx(1000, rel=0.01)


def test_pairs_with_the_same_raw_estimate_give_no_slope() -> None:
    """28 of the 45 pairs have the same raw estimate: counted as flat, the median slope is 0."""
    data = on_the_line((10, 10, 10, 10, 10, 10, 10, 10, 20, 40))
    assert predict(data, "feature", 15, pace="claude").curve == pytest.approx(15**1.5, rel=0.01)


@pytest.mark.parametrize("raw", [10, 160])
def test_the_curve_is_exact_on_the_edges(raw: int) -> None:
    assert predict(on_the_line(), "feature", raw, pace="claude").curve == pytest.approx(
        raw**1.5, rel=0.01
    )


def test_above_the_raw_estimates_seen_the_curve_continues_with_slope_one() -> None:
    assert predict(on_the_line(), "feature", 320, pace="claude").curve == pytest.approx(
        160**1.5 * 2, rel=0.01
    )


def test_below_the_raw_estimates_seen_the_curve_continues_with_slope_one() -> None:
    assert predict(on_the_line(), "feature", 5, pace="claude").curve == pytest.approx(
        10**1.5 / 2, rel=0.01
    )


def test_flat_data_give_a_flat_curve_and_slope_one_outside() -> None:
    data = [c(raw, 50) for raw in RAWS]
    assert predict(data, "feature", 30, pace="claude").curve == pytest.approx(50, rel=0.01)
    assert predict(data, "feature", 320, pace="claude").curve == pytest.approx(100, rel=0.01)


def test_a_falling_curve_is_not_clamped() -> None:
    data = [c(raw, 10000 / raw) for raw in RAWS]
    assert predict(data, "feature", 30, pace="claude").curve == pytest.approx(10000 / 30, rel=0.01)


# --- like, and the combination ---


TWICE = [c(10, 20)] * 3  # kind 20 minutes; scaled twice the raw estimate


def test_like_is_passed_through_and_a_high_one_moves_the_median() -> None:
    p = predict(TWICE, "feature", 30, pace="claude", like_min=100)
    assert p.like == 100
    assert p.combined == pytest.approx(60)


def test_a_low_like_moves_the_median_the_other_way() -> None:
    assert predict(TWICE, "feature", 30, pace="claude", like_min=10).combined == pytest.approx(20)


def test_no_like_without_one() -> None:
    assert predict(TWICE, "feature", 30, pace="claude").like is None


def test_two_predictors_combine_as_their_geometric_mean() -> None:
    assert predict(TWICE, "feature", 30, pace="claude").combined == pytest.approx(math.sqrt(1200))


def test_kind_scaled_and_curve_combine_as_their_median() -> None:
    data = [c(raw, raw**1.5 / 2) for raw in RAWS]
    p = predict(data, "feature", 150, pace="claude")
    values = [number(p.kind), number(p.scaled), number(p.curve)]
    assert len({round(v) for v in values}) == 3
    assert p.combined == pytest.approx(sorted(values)[1])


def test_four_predictors_combine_as_the_geometric_mean_of_the_middle_two() -> None:
    data = [c(raw, raw**1.5 / 2) for raw in RAWS]
    p = predict(data, "feature", 150, pace="claude", like_min=7)
    low, high = sorted([number(p.kind), number(p.scaled), number(p.curve), 7])[1:3]
    assert p.combined == pytest.approx(math.sqrt(low * high))


# --- bad input ---


SAMPLE_COUNTS = [0, 2, 3]


@pytest.mark.parametrize("count", SAMPLE_COUNTS)
@pytest.mark.parametrize("raw", [0, 0.5, 1441, math.nan, math.inf])
def test_a_bad_raw_estimate_raises_however_many_samples(count: int, raw: float) -> None:
    with pytest.raises(ValueError, match="raw estimate"):
        predict([c(30, 15)] * count, "feature", raw, pace="claude")


@pytest.mark.parametrize("count", SAMPLE_COUNTS)
@pytest.mark.parametrize("like", [0, -1, math.nan, math.inf])
def test_a_bad_like_raises_however_many_samples(count: int, like: float) -> None:
    with pytest.raises(ValueError, match="like"):
        predict([c(30, 15)] * count, "feature", 30, pace="claude", like_min=like)


@pytest.mark.parametrize("count", SAMPLE_COUNTS)
def test_an_unknown_kind_raises_however_many_samples(count: int) -> None:
    with pytest.raises(ValueError, match="kind"):
        predict([c(30, 15)] * count, "nonsense", 30, pace="claude")


@pytest.mark.parametrize("count", SAMPLE_COUNTS)
def test_an_unknown_pace_raises_however_many_samples(count: int) -> None:
    with pytest.raises(ValueError, match="pace"):
        predict([c(30, 15)] * count, "feature", 30, pace="nobody")  # type: ignore[arg-type]


def test_an_unusable_sample_in_the_used_group_raises() -> None:
    with pytest.raises(ValueError, match="unusable"):
        predict(
            [*[c(30, 15)] * 2, Sample("feature", 0, 600, "claude")], "feature", 30, pace="claude"
        )


def test_an_unusable_sample_of_the_other_pace_is_not_looked_at() -> None:
    data = [*[c(30, 15)] * 3, Sample("feature", 0, 600, "user")]
    assert predict(data, "feature", 30, pace="claude").combined == pytest.approx(15)


def test_an_unusable_sample_older_than_the_latest_ten_is_not_looked_at() -> None:
    data = [Sample("reading", 0, 600, "user"), *[u(30, 15)] * 10]
    assert predict(data, "reading", 30, pace="user").combined == pytest.approx(15)


@pytest.mark.parametrize("raw", [1, 1440])
def test_the_edges_of_the_raw_estimate_are_accepted(raw: int) -> None:
    assert predict([c(30, 15)] * 3, "feature", raw, pace="claude").scaled == pytest.approx(raw / 2)
