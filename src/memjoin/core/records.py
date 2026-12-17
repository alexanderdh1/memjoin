"""Record states, computed when read and never stored (design chunk 1, "States")."""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum


class State(StrEnum):
    CURRENT = "current"
    CHECK = "check"
    UPCOMING = "upcoming"
    PAST = "past"


@dataclass(frozen=True)
class Period:
    """World time of a record: `valid_to` is exclusive; `expected_end` is a soft end."""

    valid_from: date | None = None
    valid_to: date | None = None
    expected_end: date | None = None


def state_of(period: Period, today: date, within: State | None = None) -> State:
    """The state of a record on `today`, a local calendar date the caller takes from its Clock.

    `within` is the enclosing episode's state, computed outermost first. An ended or not yet
    started episode makes everything inside it past or upcoming. An enclosing `check` doesn't
    spread inward: the episode shows its own `check?`. Corrected and retracted records are
    history, not states; callers filter them out first.
    """
    own = _own_state(period, today)
    for dominant in (State.PAST, State.UPCOMING):
        if dominant in (own, within):
            return dominant
    return own


def _own_state(period: Period, today: date) -> State:
    # Order matters: an ended record is past even if it was set to start later (bad input).
    if period.valid_to is not None and period.valid_to <= today:
        return State.PAST
    if period.valid_from is not None and period.valid_from > today:
        return State.UPCOMING
    if period.expected_end is not None and period.expected_end < today:
        return State.CHECK
    return State.CURRENT
