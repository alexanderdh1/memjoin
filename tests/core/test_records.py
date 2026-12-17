from datetime import date, timedelta

import pytest

from memjoin.core.records import Period, State, state_of

TODAY = date(2026, 11, 1)
YESTERDAY = TODAY - timedelta(days=1)
TOMORROW = TODAY + timedelta(days=1)

C, K, U, P = State.CURRENT, State.CHECK, State.UPCOMING, State.PAST


@pytest.mark.parametrize(
    ("period", "expected"),
    [
        (Period(), C),
        # start
        (Period(valid_from=YESTERDAY), C),
        (Period(valid_from=TODAY), C),
        (Period(valid_from=TOMORROW), U),
        # exclusive end
        (Period(valid_to=TOMORROW), C),
        (Period(valid_to=TODAY), P),
        (Period(valid_to=YESTERDAY), P),
        # soft end
        (Period(expected_end=TOMORROW), C),
        (Period(expected_end=TODAY), C),
        (Period(expected_end=YESTERDAY), K),
        # started today, soft end already two days overdue
        (Period(valid_from=TODAY, expected_end=YESTERDAY - timedelta(days=1)), K),
        # rule order: PAST > UPCOMING > CHECK
        (Period(valid_to=TODAY, expected_end=YESTERDAY), P),
        (Period(valid_from=TOMORROW, expected_end=YESTERDAY), U),
        (Period(valid_from=TOMORROW, valid_to=YESTERDAY), P),  # inverted: bad input
        # empty intervals follow the plain rules
        (Period(valid_from=TODAY, valid_to=TODAY), P),
        (Period(valid_from=TOMORROW, valid_to=TOMORROW), U),
    ],
)
def test_own_state(period: Period, expected: State) -> None:
    assert state_of(period, TODAY) == expected


OWN = {
    C: Period(),
    K: Period(expected_end=YESTERDAY),
    U: Period(valid_from=TOMORROW),
    P: Period(valid_to=TODAY),
}

# within (enclosing episode) x own -> combined. An enclosing CHECK doesn't spread inward.
GRID = {
    None: {C: C, K: K, U: U, P: P},
    C: {C: C, K: K, U: U, P: P},
    K: {C: C, K: K, U: U, P: P},
    U: {C: U, K: U, U: U, P: P},
    P: {C: P, K: P, U: P, P: P},
}


@pytest.mark.parametrize(
    ("within", "own", "expected"),
    [(w, o, e) for w, row in GRID.items() for o, e in row.items()],
)
def test_combined_with_enclosing_episode(within: State | None, own: State, expected: State) -> None:
    assert state_of(OWN[own], TODAY, within) == expected


def test_year_boundary() -> None:
    period = Period(valid_to=date(2027, 1, 1))
    assert state_of(period, date(2026, 12, 31)) == C
    assert state_of(period, date(2027, 1, 1)) == P
