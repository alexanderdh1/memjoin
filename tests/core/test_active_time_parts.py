"""The what-if knobs and the breakdown behind `time-check` (phase 5 eval, plan chunk 4): the
default w and k as parameters, and a task's time by kind (Decisions, "Coordinator notice: check
measured time against hand-timed tasks")."""

from datetime import UTC, datetime, timedelta

import pytest

from memjoin.core.active_time import (
    Event,
    Parts,
    Span,
    active_intervals,
    task_parts,
    task_seconds,
)

DAY = datetime(2026, 11, 5, tzinfo=UTC)
MIN = 60


def at(hhmm: str, seconds: float = 0) -> datetime:
    hours, minutes = hhmm.split(":")
    return DAY + timedelta(hours=int(hours), minutes=int(minutes), seconds=seconds)


def ev(kind: str, hhmm: str, window_min: int | None = None) -> Event:
    return Event(kind, at(hhmm), window_min * 60 if window_min else None)


def minutes(events: list[Event], *, window: timedelta | None = None, k: int = 2) -> float:
    intervals = active_intervals(events, window=window or timedelta(minutes=5), k=k)
    return sum((b - a).total_seconds() for a, b in intervals) / 60


def gap(hhmm: str) -> list[Event]:
    return [ev("prompt", "10:00"), ev("stop", "10:04"), ev("prompt", hhmm)]


# --- w and k as parameters ---


def test_the_grid_window_moves_the_cap() -> None:
    assert minutes(gap("10:20")) == 4 + 5  # gap 16 > 2·5
    assert minutes(gap("10:20"), window=timedelta(minutes=10)) == 4 + 16  # 16 <= 2·10


@pytest.mark.parametrize(("next_prompt", "counted"), [("10:19", 15), ("10:20", 5)])
def test_k_moves_the_cap(next_prompt: str, counted: int) -> None:
    assert minutes(gap(next_prompt), k=3) == 4 + counted  # gap 15 = 3·5 in full, 16 not


@pytest.mark.parametrize(
    ("next_prompt", "knobs", "counted"),
    [
        ("11:14", {}, 30),  # gap 70 > 2·30: the declared 30
        ("11:14", {"window": timedelta(minutes=15)}, 30),  # the grid's w never reaches it
        ("11:04", {}, 60),  # gap 60 = 2·30: in full
        ("11:14", {"k": 3}, 70),  # 70 <= 3·30
    ],
)
def test_a_declared_window_keeps_its_own_w(
    next_prompt: str, knobs: dict[str, object], counted: int
) -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04", window_min=30), ev("prompt", next_prompt)]
    assert minutes(events, **knobs) == 4 + counted  # type: ignore[arg-type]


def test_the_window_cap_still_applies_with_a_grid_window() -> None:
    stop = Event("stop", at("00:10"), 200_000)  # over a day: capped to 24 h
    events = [
        Event("prompt", at("00:00")),
        stop,
        Event("prompt", at("00:10") + timedelta(hours=49)),
    ]
    assert minutes(events, window=timedelta(minutes=10)) == 10 + 24 * 60  # 49 h > 2·24 h


@pytest.mark.parametrize(
    "knobs", [{"window": timedelta(0)}, {"window": timedelta(minutes=-5)}, {"k": 0}]
)
def test_a_window_or_k_that_counts_nothing_is_refused(knobs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="window must be positive"):
        active_intervals(gap("10:20"), **knobs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="window must be positive"):
        task_parts([Span(1, at("10:00"), at("10:20"))], {1: gap("10:20")}, **knobs)  # type: ignore[arg-type]


def test_naive_times_are_still_refused_with_the_knobs() -> None:
    with pytest.raises(ValueError, match="timezone"):
        active_intervals([Event("prompt", datetime(2026, 11, 5, 10))], window=timedelta(minutes=10))


# --- the breakdown ---

# Claude 10:00-10:04, a full gap 10:04-10:08, Claude 10:08-10:10, a 50-min gap (5 cut, 45
# uncounted), Claude 11:00-11:05.
DAY_EVENTS = [
    ev("prompt", "10:00"),
    ev("stop", "10:04"),
    ev("prompt", "10:08"),
    ev("stop", "10:10"),
    ev("prompt", "11:00"),
    ev("stop", "11:05"),
]


def parts(
    start: str,
    end: str,
    events: list[Event] = DAY_EVENTS,
    pauses: list[tuple[datetime, datetime]] | None = None,
) -> Parts:
    return task_parts(
        [Span(1, at(start), at(end))], {1: events}, pauses={1: pauses} if pauses else None
    )


def in_min(p: Parts) -> tuple[float, ...]:
    return tuple(
        x / MIN
        for x in (p.claude_s, p.user_full_s, p.user_cut_s, p.uncounted_s, p.waits_s, p.total_s)
    )


def test_each_kind_of_time_once() -> None:
    #                                      claude full cut uncounted waits total
    assert in_min(parts("10:00", "11:05")) == (11, 4, 5, 45, 0, 20)
    assert parts("10:00", "11:05").declared_s == 0


def test_spans_clip_every_kind() -> None:
    assert in_min(parts("10:02", "10:09")) == (3, 4, 0, 0, 0, 7)


def test_a_span_ending_inside_a_cut_gap_clips_cut_and_rest() -> None:
    assert in_min(parts("10:00", "10:30")) == (6, 4, 5, 15, 0, 15)


def test_waits_come_out_of_the_kind_they_fell_in() -> None:
    inside = parts("10:00", "11:05", pauses=[(at("10:01"), at("10:03"))])
    straddle = parts("10:00", "11:05", pauses=[(at("10:03"), at("10:05"))])
    assert in_min(inside) == (9, 4, 5, 45, 2, 18)
    assert in_min(straddle) == (10, 3, 5, 45, 2, 18)


def test_a_pause_outside_counted_time_takes_nothing() -> None:
    assert in_min(parts("10:00", "11:05", pauses=[(at("10:20"), at("10:30"))])) == (
        11,
        4,
        5,
        45,
        0,
        20,
    )


def test_unclosed_turns_count_as_the_users_with_the_default_w() -> None:
    events = [ev("prompt", "10:00"), ev("prompt", "10:07"), ev("stop", "10:09"), ev("end", "10:30")]
    # prompt → prompt 7 min (full); Claude 10:07-10:09; stop → end 21 min (5 cut, 16 uncounted)
    assert in_min(parts("10:00", "10:30", events)) == (2, 7, 5, 16, 0, 14)


def test_declared_time_is_named() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04", window_min=30), ev("prompt", "11:14")]
    p = parts("10:00", "11:14", events)
    assert in_min(p) == (4, 0, 30, 40, 0, 34)
    assert p.declared_s == 30 * MIN
    events_full = [ev("prompt", "10:00"), ev("stop", "10:04", window_min=30), ev("prompt", "10:40")]
    assert parts("10:00", "10:40", events_full).declared_s == 36 * MIN


def test_two_terminals_on_one_task_sum_above_the_union() -> None:
    events = {
        1: [ev("prompt", "10:00"), ev("stop", "10:10")],
        2: [ev("prompt", "10:05"), ev("stop", "10:15")],
    }
    spans = [Span(1, at("10:00"), at("10:15")), Span(2, at("10:00"), at("10:15"))]
    p = task_parts(spans, events)
    assert p.claude_s == 20 * MIN
    assert p.total_s == 15 * MIN


def test_two_sessions_apart_add_up() -> None:
    events = {
        1: [ev("prompt", "10:00"), ev("stop", "10:10")],
        2: [ev("prompt", "11:00"), ev("stop", "11:05")],
    }
    spans = [Span(1, at("10:00"), at("10:10")), Span(2, at("11:00"), at("11:05"))]
    p = task_parts(spans, events)
    assert (p.claude_s, p.total_s) == (15 * MIN, 15 * MIN)


@pytest.mark.parametrize(("w", "k"), [(5, 2), (10, 3), (15, 2)])
def test_the_total_is_task_seconds_for_the_same_knobs(w: int, k: int) -> None:
    events = {
        1: [*DAY_EVENTS, ev("prompt", "11:30"), ev("stop", "11:31")],
        2: [ev("prompt", "10:03"), ev("stop", "10:20")],
    }
    spans = [Span(1, at("10:00"), at("11:31")), Span(2, at("10:00"), at("10:20"))]
    pauses = {1: [(at("10:01"), at("10:02"))]}
    window = timedelta(minutes=w)
    p = task_parts(spans, events, pauses=pauses, window=window, k=k)
    assert p.total_s == task_seconds(spans, events, pauses=pauses, window=window, k=k)


def test_sub_second_times_lose_under_a_second_per_kind() -> None:
    events = [
        Event("prompt", at("10:00", 0.4)),
        Event("stop", at("10:00", 10.7)),
        Event("prompt", at("10:00", 15.2)),
        Event("stop", at("10:00", 20.9)),
    ]
    p = task_parts([Span(1, at("10:00", 0.4), at("10:00", 20.9))], {1: events})
    exact = 20.5  # 10.3 + 4.5 + 5.7
    assert p.total_s == int(exact)
    assert 0 <= p.total_s - (p.claude_s + p.user_full_s + p.user_cut_s) < 3
