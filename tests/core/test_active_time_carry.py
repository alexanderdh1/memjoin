"""A declared wait carried over in a user-paced task (owner, 2026-11-18; Decisions, "Alone /
with-Claude split" and "Wait carry-over"). Inside a carry interval (a task's span in this
session), a Stop with no window of its own takes the last window declared inside that interval;
it only sets the cut and is not flagged declared. Pure."""

from datetime import UTC, datetime, timedelta

from memjoin.core.active_time import (
    CLAUDE,
    CUT,
    FULL,
    UNCOUNTED,
    Event,
    Interval,
    Piece,
    Span,
    task_parts,
    task_seconds,
    turn_pieces,
)

DAY = datetime(2026, 11, 5, 10, tzinfo=UTC)
MIN = 60


def at(minutes: float) -> datetime:
    return DAY + timedelta(minutes=minutes)


def ev(kind: str, minutes: float, wait_min: float | None = None) -> Event:
    return Event(kind, at(minutes), int(wait_min * 60) if wait_min is not None else None)


def span(a: float, b: float) -> Interval:
    return (at(a), at(b))


def after(pieces: list[Piece], minutes: float) -> list[tuple[str, float, bool]]:
    """The user's gap after the stop at `minutes`: (kind, minutes, declared flag) per piece."""
    out: list[tuple[str, float, bool]] = []
    start = at(minutes)
    for kind, a, b, flag in pieces:
        if kind != CLAUDE and a == start:
            out.append((kind, (b - a).total_seconds() / 60, flag))
            start = b if kind == CUT else start
    return out


# the owner's essay: wait 15m declared at 1, a discussion reply without one at 7, 15 min reading
ESSAY = [ev("prompt", 0), ev("stop", 1, 15), ev("prompt", 6), ev("stop", 7), ev("prompt", 22)]


def test_without_carry_the_default_window_cuts_the_gap() -> None:
    assert after(turn_pieces(ESSAY), 7) == [(CUT, 5, False), (UNCOUNTED, 10, False)]


def test_a_carried_window_counts_the_gap_in_full_but_not_as_declared() -> None:
    pieces = turn_pieces(ESSAY, carry=[span(0, 60)])
    assert after(pieces, 7) == [(FULL, 15, False)]
    assert after(pieces, 1) == [(FULL, 5, True)]  # the Stop's own declaration is unchanged


def test_a_carried_window_keeps_the_k_rule() -> None:
    events = [ev("prompt", 0), ev("stop", 1, 10), ev("prompt", 6), ev("stop", 7), ev("prompt", 32)]
    pieces = turn_pieces(events, carry=[span(0, 60)])
    assert after(pieces, 7) == [(CUT, 10, False), (UNCOUNTED, 15, False)]


def test_a_new_declaration_replaces_the_carried_one() -> None:
    events = [
        ev("prompt", 0),
        ev("stop", 1, 30),
        ev("prompt", 6),
        ev("stop", 7, 5),
        ev("prompt", 12),
        ev("stop", 13),
        ev("prompt", 28),
    ]
    assert after(turn_pieces(events, carry=[span(0, 60)]), 13) == [
        (CUT, 5, False),
        (UNCOUNTED, 10, False),
    ]


def test_a_declaration_before_the_interval_does_not_carry() -> None:
    assert after(turn_pieces(ESSAY, carry=[span(2, 60)]), 7) == [
        (CUT, 5, False),
        (UNCOUNTED, 10, False),
    ]


def test_a_declaration_at_the_interval_start_carries() -> None:
    assert after(turn_pieces(ESSAY, carry=[span(1, 60)]), 7) == [(FULL, 15, False)]


def test_a_stop_at_the_interval_end_is_not_carried() -> None:
    assert after(turn_pieces(ESSAY, carry=[span(0, 7)]), 7) == [
        (CUT, 5, False),
        (UNCOUNTED, 10, False),
    ]


def test_each_interval_starts_afresh() -> None:
    """A paused and continued task: the wait declared in the first span (0, 4) lies in neither
    the second span (6, 60) nor the gap between them."""
    assert after(turn_pieces(ESSAY, carry=[span(0, 4), span(6, 60)]), 7) == [
        (CUT, 5, False),
        (UNCOUNTED, 10, False),
    ]


def test_an_end_clears_the_carried_window() -> None:
    events = [
        ev("prompt", 0),
        ev("stop", 1, 15),
        ev("end", 3),
        ev("prompt", 4),
        ev("stop", 5),
        ev("prompt", 20),
    ]
    assert after(turn_pieces(events, carry=[span(0, 60)]), 5) == [
        (CUT, 5, False),
        (UNCOUNTED, 10, False),
    ]


def test_a_carried_window_reaches_a_trailing_end() -> None:
    events = [ev("prompt", 0), ev("stop", 1, 15), ev("prompt", 6), ev("stop", 7), ev("end", 22)]
    assert after(turn_pieces(events, carry=[span(0, 60)]), 7) == [(FULL, 15, False)]


def test_an_unclosed_turn_is_not_carried() -> None:
    """prompt → prompt (an interrupt, no Stop) keeps the default window (Decisions)."""
    events = [ev("prompt", 0), ev("stop", 1, 15), ev("prompt", 6), ev("prompt", 21)]
    pieces = turn_pieces(events, carry=[span(0, 60)])
    assert [(k, (b - a).total_seconds() / 60) for k, a, b, _ in pieces if a >= at(6)] == [
        (CUT, 5),
        (UNCOUNTED, 10),
    ]


def test_a_repeated_stop_window_is_not_read() -> None:
    events = [ev("prompt", 0), ev("stop", 1), ev("stop", 1, 15), ev("prompt", 16)]
    assert after(turn_pieces(events, carry=[span(0, 60)]), 1) == [
        (CUT, 5, False),
        (UNCOUNTED, 10, False),
    ]


def test_a_repeated_stop_without_a_window_keeps_the_carry() -> None:
    events = [*ESSAY[:4], ev("stop", 7), ev("prompt", 22)]
    assert after(turn_pieces(events, carry=[span(0, 60)]), 7) == [(FULL, 15, False)]


def test_a_zero_window_does_not_cancel_the_carry() -> None:
    events = [*ESSAY[:3], Event("stop", at(7), 0), ev("prompt", 22)]
    assert after(turn_pieces(events, carry=[span(0, 60)]), 7) == [(FULL, 15, False)]


def test_a_carried_window_is_capped_like_a_declared_one() -> None:
    """The shared 24 h cap: a carried `wait 30h` cuts a 49 h gap at 24 h, as a declared one."""
    events = [ev("prompt", 0), ev("stop", 1, 30 * 60), ev("prompt", 6), ev("stop", 7)]
    events.append(ev("prompt", 7 + 49 * 60))
    pieces = turn_pieces(events, carry=[span(0, 60 * 60)])
    assert after(pieces, 7) == [(CUT, 24 * 60, False), (UNCOUNTED, 25 * 60, False)]


def test_a_grid_window_does_not_replace_a_carried_one() -> None:
    tight = turn_pieces(ESSAY, window=timedelta(minutes=1), k=1, carry=[span(0, 60)])
    assert after(tight, 7) == [(FULL, 15, False)]  # 15 ≤ 1·15 under the carried w, not 1


# --- task_seconds and task_parts ---


def test_task_seconds_and_parts_carry_only_when_asked() -> None:
    spans = [Span(1, at(0), at(60))]
    events = {1: [*ESSAY]}
    carried = task_seconds(spans, events, carry=True)
    assert carried == (1 + 5 + 1 + 15) * MIN
    assert task_seconds(spans, events) == (1 + 5 + 1 + 5) * MIN
    parts = task_parts(spans, events, carry=True)
    assert parts.total_s == carried
    assert parts.declared_s == 5 * MIN  # only the gap after the Stop that declared it
    assert task_parts(spans, events).total_s == 12 * MIN


def test_carry_never_crosses_sessions() -> None:
    """The task's span in session 2 doesn't inherit session 1's declared wait."""
    spans = [Span(1, at(0), at(5)), Span(2, at(6), at(60))]
    events = {
        1: [ev("prompt", 0), ev("stop", 1, 15), ev("prompt", 5)],
        2: [ev("prompt", 6), ev("stop", 7), ev("prompt", 22)],
    }
    assert task_seconds(spans, events, carry=True) == (1 + 4 + 1 + 5) * MIN
