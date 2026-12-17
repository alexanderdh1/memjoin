"""The alone / with-Claude split of a task's time (owner, 2026-11-18; Decisions, "Alone /
with-Claude split" and "First minute with Claude"). A user gap after a Stop that declared its
own wait is alone; any other user gap (undeclared, carried, an unclosed turn) gives its first
`ALONE_AFTER` to Claude (reading the answer, typing) and the rest to the user alone. Claude's
turns never are. Counted after waits, inside the spans, unioned across sessions. Pure."""

from datetime import UTC, datetime, timedelta

import pytest

from memjoin.core.active_time import ALONE_AFTER, Event, Interval, Span, task_parts

DAY = datetime(2026, 11, 5, 10, tzinfo=UTC)


def at(minutes: float) -> datetime:
    return DAY + timedelta(minutes=minutes)


def ev(kind: str, minutes: float, wait_min: float | None = None) -> Event:
    return Event(kind, at(minutes), int(wait_min * 60) if wait_min is not None else None)


def alone(
    events: list[Event],
    span: tuple[float, float] = (0, 600),
    *,
    waits: list[Interval] | None = None,
    window: timedelta = timedelta(minutes=5),
) -> float:
    spans = [Span(1, at(span[0]), at(span[1]))]
    parts = task_parts(spans, {1: events}, pauses={1: waits or []}, carry=True, window=window)
    return parts.alone_s / 60


def gap(minutes: float) -> list[Event]:
    """Claude's turn 0→1, an undeclared gap of `minutes`, Claude's next turn of 1 min."""
    return [ev("prompt", 0), ev("stop", 1), ev("prompt", 1 + minutes), ev("stop", 2 + minutes)]


def test_the_first_minute_goes_to_claude() -> None:
    assert timedelta(minutes=1) == ALONE_AFTER


def test_the_essay() -> None:
    """Declared gap 1→6: alone 5; carried reading 7→22: its first minute with Claude, 14."""
    events = [ev("prompt", 0), ev("stop", 1, 15), ev("prompt", 6), ev("stop", 7)]
    events += [ev("prompt", 22), ev("stop", 23)]
    parts = task_parts([Span(1, at(0), at(23))], {1: events}, carry=True)
    assert (parts.total_s, parts.alone_s) == (23 * 60, 19 * 60)


@pytest.mark.parametrize(
    ("minutes", "expected"),
    [(0.5, 0), (1, 0), (1 + 1 / 60, 1 / 60), (3, 2), (8, 7)],  # 3: the owner's case
)
def test_an_undeclared_gap_after_its_first_minute_is_alone(minutes: float, expected: float) -> None:
    assert alone(gap(minutes)) == pytest.approx(expected)


def test_a_long_undeclared_gap_gives_its_cut_less_a_minute() -> None:
    assert alone(gap(25)) == 4  # cut at w = 5


def test_a_cut_shorter_than_a_minute_has_no_alone_time() -> None:
    assert alone(gap(25), window=timedelta(seconds=30)) == 0
    assert alone(gap(25), window=timedelta(minutes=1)) == 0


def test_carried_gaps_split_full_or_cut() -> None:
    declared = [ev("prompt", 0), ev("stop", 1, 10), ev("prompt", 3), ev("stop", 4)]
    assert alone([*declared, ev("prompt", 29), ev("stop", 30)]) == 2 + 9  # cut 10, less 1
    assert alone([*declared, ev("prompt", 19), ev("stop", 20)]) == 2 + 14  # full 15, less 1


def test_a_declared_gap_is_wholly_alone() -> None:
    assert alone([ev("prompt", 0), ev("stop", 1, 10), ev("prompt", 3), ev("stop", 4)]) == 2
    assert alone([ev("prompt", 0), ev("stop", 1, 10), ev("prompt", 1), ev("stop", 2)]) == 0
    short = [ev("prompt", 0), ev("stop", 1, 0.5), ev("prompt", 1.5), ev("stop", 2)]
    assert alone(short) == 0.5


def test_unclosed_turns_split_too() -> None:
    to_prompt = [ev("prompt", 0), ev("stop", 1), ev("prompt", 2), ev("prompt", 14)]
    assert alone([*to_prompt, ev("stop", 15)]) == 4  # the 12-min prompt → prompt, cut at 5
    to_end = [ev("prompt", 0), ev("stop", 1), ev("prompt", 2), ev("end", 14)]
    assert alone(to_end) == 4


def test_waits_come_off_the_alone_time() -> None:
    declared = [ev("prompt", 0), ev("stop", 1, 15), ev("prompt", 16), ev("stop", 17)]
    assert alone(declared, waits=[(at(5), at(8))]) == 12
    straddling = [(at(1.5), at(2.5))]  # 0:30 to 1:30 into the gap: 0:30 of it was alone
    parts = task_parts([Span(1, at(0), at(600))], {1: gap(8)}, pauses={1: straddling}, carry=True)
    assert (parts.total_s, parts.alone_s) == (9 * 60, 6.5 * 60)  # with Claude 2.5


def test_a_wait_in_the_uncounted_rest_takes_nothing() -> None:
    spans = [Span(1, at(0), at(600))]
    parts = task_parts(spans, {1: gap(25)}, pauses={1: [(at(10), at(20))]}, carry=True)
    assert (parts.alone_s, parts.waits_s) == (4 * 60, 0)


def test_the_first_minute_counts_from_the_gap_not_the_span() -> None:
    assert alone(gap(8), (7, 600)) == 2  # the span holds 7→9; the minute lay before it
    assert alone(gap(3), (1.5, 600)) == 2  # 2→4
    assert alone(gap(8), (0, 1.5)) == 0  # the span ends inside the first minute


def test_two_spans_in_one_session_carry_only_within_each() -> None:
    events = [ev("prompt", 0), ev("stop", 1, 15), ev("prompt", 2), ev("stop", 3)]
    events += [ev("prompt", 7), ev("stop", 8)]
    spans = [Span(1, at(0), at(2)), Span(1, at(2.5), at(8))]
    parts = task_parts(spans, {1: events}, carry=True)
    assert parts.alone_s == (1 + 3) * 60  # declared 1→2; 3→7 uncarried, less its minute


def test_two_terminals_union_the_alone_time() -> None:
    """Alone is unioned like the total and never exceeds it; with Claude (total minus alone) can
    then be less than the summed Claude turns, which overlap across terminals."""
    one = [ev("prompt", 0), ev("stop", 1, 15), ev("prompt", 11), ev("stop", 12)]
    two = [ev("prompt", 0), ev("stop", 1), ev("prompt", 2), ev("stop", 12)]
    spans = [Span(1, at(0), at(12)), Span(2, at(0), at(12))]
    parts = task_parts(spans, {1: one, 2: two}, carry=True)
    assert (parts.total_s, parts.alone_s) == (12 * 60, 10 * 60)
    assert parts.claude_s > parts.total_s - parts.alone_s
    same = task_parts(spans, {1: one, 2: list(one)}, carry=True)
    assert (same.total_s, same.alone_s) == (12 * 60, 10 * 60)
