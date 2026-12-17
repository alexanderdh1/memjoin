"""Active time from hook events (slice 5 cycle 7; design chunk 5 "v1 as built"). Pure."""

from datetime import UTC, datetime, timedelta

import pytest

from memjoin.core.active_time import (
    Event,
    Span,
    active_intervals,
    task_seconds,
    turn_pieces,
)

DAY = datetime(2026, 11, 5, tzinfo=UTC)


def at(hhmm: str) -> datetime:
    hours, minutes = hhmm.split(":")
    return DAY + timedelta(hours=int(hours), minutes=int(minutes))


def ev(kind: str, hhmm: str, window_min: int | None = None) -> Event:
    return Event(kind, at(hhmm), window_min * 60 if window_min else None)


def total(intervals: list[tuple[datetime, datetime]]) -> int:
    return sum(int((b - a).total_seconds()) for a, b in intervals) // 60


def minutes(events: list[Event]) -> int:
    return total(active_intervals(events))


# --- turns ---


def test_the_designs_worked_example() -> None:
    events = [
        ev("prompt", "10:00"),
        ev("stop", "10:04"),
        ev("prompt", "10:12"),
        ev("stop", "10:15"),
        ev("prompt", "12:15"),
    ]
    assert minutes(events) == 4 + 8 + 3 + 5  # 20; the open turn at 12:15 counts nothing yet


@pytest.mark.parametrize(
    ("gap", "counted"),
    [("10:14", 10), ("10:15", 5), ("10:05", 1), ("11:04", 5)],  # gap 10 = k·w counts in full
)
def test_the_users_turn_is_capped(gap: str, counted: int) -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04"), ev("prompt", gap)]
    assert minutes(events) == 4 + counted


def test_the_cap_is_one_second_strict() -> None:
    events = [Event("prompt", at("10:00")), Event("stop", at("10:04"))]
    on = [*events, Event("prompt", at("10:14"))]
    above = [*events, Event("prompt", at("10:14") + timedelta(seconds=1))]
    assert total(active_intervals(on)) == 14
    assert sum(int((b - a).total_seconds()) for a, b in active_intervals(above)) == 9 * 60


def test_a_declared_window_sets_the_cap() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04", window_min=20), ev("prompt", "10:44")]
    assert minutes(events) == 4 + 40  # 40 <= 2 * 20
    events[-1] = ev("prompt", "11:30")
    assert minutes(events) == 4 + 20  # longer: only the window


def test_an_interrupted_turn_counts_as_the_users_turn() -> None:
    """No Stop on an interrupt: `prompt -> prompt` counts like a gap with the default window."""
    assert minutes([ev("prompt", "10:00"), ev("prompt", "10:07")]) == 7
    assert minutes([ev("prompt", "10:00"), ev("prompt", "10:30")]) == 5


def test_the_end_closes_the_last_turn() -> None:
    assert minutes([ev("prompt", "10:00"), ev("stop", "10:04"), ev("end", "10:06")]) == 6
    assert minutes([ev("prompt", "10:00"), ev("stop", "10:04"), ev("end", "11:00")]) == 9
    assert minutes([ev("prompt", "10:00"), ev("end", "10:03")]) == 3  # prompt -> end


def test_before_the_first_prompt_nothing_counts() -> None:
    assert minutes([ev("start", "09:00"), ev("prompt", "10:00"), ev("stop", "10:02")]) == 2


def test_other_event_kinds_are_ignored_in_cycle_7() -> None:
    events = [ev("prompt", "10:00"), ev("permission", "10:01"), ev("tool", "10:02")]
    assert minutes([*events, ev("stop", "10:04")]) == 4


def test_events_are_sorted_and_ties_keep_their_order() -> None:
    events = [ev("stop", "10:04"), ev("prompt", "10:00"), ev("prompt", "10:10")]
    assert minutes(events) == 4 + 6


def test_nothing_in_nothing_out() -> None:
    assert active_intervals([]) == []
    assert active_intervals([ev("stop", "10:00")]) == []


# --- tasks: intervals ∩ spans, unioned ---


def test_a_task_counts_only_inside_its_spans() -> None:
    events = {
        1: [ev("prompt", "10:00"), ev("stop", "10:30"), ev("prompt", "10:35"), ev("stop", "10:50")]
    }
    spans = [Span(1, at("10:10"), at("10:40"))]
    assert task_seconds(spans, events) == 30 * 60  # 10:10-10:40, all active


def test_two_sessions_on_one_task_never_count_twice() -> None:
    both = [ev("prompt", "10:00"), ev("stop", "10:30")]
    events = {1: both, 2: both}
    spans = [Span(1, at("10:00"), at("10:30")), Span(2, at("10:00"), at("10:30"))]
    assert task_seconds(spans, events) == 30 * 60


def test_spans_in_two_sessions_add_up() -> None:
    events = {
        1: [ev("prompt", "10:00"), ev("stop", "10:20")],
        2: [ev("prompt", "11:00"), ev("stop", "11:15")],
    }
    spans = [Span(1, at("10:00"), at("10:20")), Span(2, at("11:00"), at("11:15"))]
    assert task_seconds(spans, events) == 35 * 60


def test_an_open_span_runs_to_the_last_event_or_until() -> None:
    events = {1: [ev("prompt", "10:00"), ev("stop", "10:20"), ev("prompt", "10:25")]}
    spans = [Span(1, at("10:00"), None)]
    assert task_seconds(spans, events) == 25 * 60
    assert task_seconds(spans, events, until=at("10:10")) == 10 * 60


def test_a_session_without_events_counts_nothing() -> None:
    assert task_seconds([Span(9, at("10:00"), at("11:00"))], {}) == 0


def test_a_span_ending_before_it_starts_is_an_error() -> None:
    with pytest.raises(ValueError, match="span"):
        task_seconds([Span(1, at("10:00"), at("09:00"))], {})


def test_a_repeated_stop_changes_nothing() -> None:
    events = [
        ev("prompt", "10:00"),
        ev("stop", "10:04"),
        ev("stop", "10:06"),
        ev("prompt", "10:12"),
    ]
    assert minutes(events) == 4 + 8


# --- after the case review ---


def test_a_stop_before_the_first_prompt_counts_nothing() -> None:
    assert minutes([ev("stop", "09:50"), ev("prompt", "10:00"), ev("stop", "10:02")]) == 2


def test_chains_of_interrupts_and_long_ends() -> None:
    assert minutes([ev("prompt", "10:00"), ev("prompt", "10:03"), ev("prompt", "10:09")]) == 9
    assert minutes([ev("prompt", "10:00"), ev("end", "13:00")]) == 5


def test_a_reopened_session_counts_from_its_next_prompt() -> None:
    events = [
        ev("prompt", "10:00"),
        ev("stop", "10:04"),
        ev("end", "10:05"),
        ev("start", "14:00"),
        ev("prompt", "14:10"),
        ev("stop", "14:12"),
    ]
    assert minutes(events) == 4 + 1 + 2


@pytest.mark.parametrize(("window_s", "counted"), [(0, 5), (-60, 5), (60, 1), (86400, 100)])
def test_window_values(window_s: int, counted: int) -> None:
    events = [
        Event("prompt", at("10:00")),
        Event("stop", at("10:04"), window_s),
        Event("prompt", at("11:44")),
    ]
    assert total(active_intervals(events)) == 4 + counted  # 100 min gap: in full under 2 x 24 h


def test_ties_keep_the_input_order() -> None:
    assert active_intervals([ev("stop", "10:00"), ev("prompt", "10:00")]) == []
    assert active_intervals([ev("prompt", "10:00"), ev("stop", "10:00")]) == []


def test_intervals_are_merged_ascending_and_disjoint() -> None:
    events = [
        ev("prompt", "10:00"),
        ev("stop", "10:04"),
        ev("prompt", "10:08"),
        ev("stop", "10:09"),
    ]
    assert active_intervals(events) == [(at("10:00"), at("10:09"))]
    gap = [ev("prompt", "10:00"), ev("stop", "10:04"), ev("prompt", "11:00"), ev("stop", "11:01")]
    assert active_intervals(gap) == [(at("10:00"), at("10:09")), (at("11:00"), at("11:01"))]


def test_unknown_kinds_are_ignored() -> None:
    assert minutes([ev("prompt", "10:00"), ev("whatever", "10:01"), ev("stop", "10:04")]) == 4


def test_naive_times_are_refused() -> None:
    with pytest.raises(ValueError, match="timezone"):
        active_intervals([Event("prompt", datetime(2026, 11, 5, 10)), ev("stop", "10:04")])


SESSION = [ev("prompt", "10:00"), ev("stop", "10:30"), ev("prompt", "11:00"), ev("stop", "11:20")]


@pytest.mark.parametrize(
    ("span", "expected_min"),
    [
        (Span(1, at("10:10"), at("10:20")), 10),  # inside one interval
        (
            Span(1, at("09:00"), at("12:00")),
            30 + 5 + 20,
        ),  # covers all; the 30 min gap gives 5
        (Span(1, at("10:20"), at("11:10")), 10 + 5 + 10),
        (Span(1, at("10:10"), at("10:10")), 0),  # zero length
        (Span(1, at("12:00"), None), 0),  # opens after the last event
    ],
)
def test_spans_cut_intervals(span: Span, expected_min: int) -> None:
    assert task_seconds([span], {1: SESSION}) // 60 == expected_min


def test_until_bounds_an_open_span() -> None:
    span = Span(1, at("10:10"), None)
    assert task_seconds([span], {1: SESSION}, until=at("10:05")) == 0  # until before the start
    assert task_seconds([span], {1: SESSION}, until=at("10:10")) == 0
    trailing = [*SESSION, ev("prompt", "11:30")]
    assert task_seconds([span], {1: trailing}, until=at("13:00")) // 60 == 20 + 5 + 20 + 10


def test_overlapping_spans_of_one_task_count_once() -> None:
    spans = [Span(1, at("10:00"), at("10:20")), Span(1, at("10:10"), at("10:30"))]
    assert task_seconds(spans, {1: SESSION}) == 30 * 60


def test_two_tasks_share_time_and_nothing_is_mutated() -> None:
    events = {1: list(reversed(SESSION))}
    before = list(events[1])
    first = task_seconds([Span(1, at("10:00"), at("10:30"))], events)
    second = task_seconds([Span(1, at("10:15"), at("10:30"))], events)
    assert (first, second) == (30 * 60, 15 * 60)
    assert events[1] == before


def test_seconds_are_whole() -> None:
    events = {
        1: [Event("prompt", at("10:00")), Event("stop", at("10:00") + timedelta(seconds=1.9))]
    }
    assert task_seconds([Span(1, at("10:00"), None)], events) == 1


@pytest.mark.parametrize("window_s", [10**15, 24 * 3600])
def test_a_huge_window_is_clamped_to_a_day(window_s: int) -> None:
    events = [
        Event("prompt", at("10:00")),
        Event("stop", at("10:04"), window_s),
        Event("prompt", at("10:04") + timedelta(days=3)),
    ]
    assert total(active_intervals(events)) == 4 + 24 * 60


def test_naive_span_or_until_is_refused() -> None:
    events = {1: SESSION}
    with pytest.raises(ValueError, match="timezone"):
        task_seconds([Span(1, datetime(2026, 11, 5, 10), None)], events)
    with pytest.raises(ValueError, match="timezone"):
        task_seconds([Span(1, at("10:00"), None)], events, until=datetime(2026, 11, 5, 11))


# --- a wait for Claude's own background work (owner, 2026-12-15) ---


def back(hhmm: str) -> Event:
    return Event("prompt", at(hhmm), hand_back=True)


@pytest.mark.parametrize(
    ("ended", "counted"),
    [("10:12", 8), ("10:14", 10), ("10:31", 27), ("11:04", 60), ("11:05", 5)],
)
def test_a_wait_for_claudes_own_work_counts_in_full_up_to_an_hour(ended: str, counted: int) -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04"), back(ended)]
    assert minutes(events) == 4 + counted


def test_an_own_wait_is_claudes_time_whatever_the_stop_declared() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04", 30), back("10:54")]
    assert turn_pieces(events) == [
        ("claude", at("10:00"), at("10:04"), False),
        ("claude", at("10:04"), at("10:54"), False),
    ]
    late = Event("prompt", at("11:04") + timedelta(seconds=1), hand_back=True)
    assert [p[0] for p in turn_pieces([*events[:2], late])] == ["claude", "cut", "uncounted"]


def test_the_users_own_prompt_after_the_same_wait_is_cut() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04"), ev("prompt", "10:31")]
    assert minutes(events) == 4 + 5


def test_two_own_waits_in_a_chain() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04"), back("10:24"), ev("stop", "10:25")]
    assert minutes([*events, back("10:45")]) == 45


def test_only_a_stop_to_prompt_gap_is_an_own_wait() -> None:
    unclosed = [ev("prompt", "10:00"), back("10:30")]
    assert minutes(unclosed) == 5
    after_the_end = [ev("prompt", "10:00"), ev("stop", "10:04"), ev("end", "10:05"), back("10:30")]
    assert minutes(after_the_end) == 5


def test_a_user_paced_task_keeps_its_own_rule() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04"), back("10:31"), ev("stop", "10:32")]
    span = Span(1, at("10:00"), at("10:32"))
    assert task_seconds([span], {1: events}, carry=True) == (4 + 5 + 1) * 60
    assert task_seconds([span], {1: events}) == 32 * 60


def test_an_own_wait_is_clipped_to_the_span_and_loses_its_pauses() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:04"), back("10:34")]
    span = Span(1, at("10:10"), at("10:30"))
    assert task_seconds([span], {1: events}) == 20 * 60
    pauses = {1: [(at("10:12"), at("10:15"))]}
    assert task_seconds([span], {1: events}, pauses=pauses) == 17 * 60
