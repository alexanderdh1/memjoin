"""The `estimate` segment (plan 0014, cycle 1): read as a `task+`, opens no task, logs nothing."""

from datetime import date

import pytest

from memjoin.core.marker import (
    MAX_ESTIMATES,
    MAX_TASKS,
    Estimate,
    Marker,
    TaskChange,
    TaskStart,
    line_segments,
    parse_marker,
)
from memjoin.core.start_line import line_items

TODAY = date(2026, 11, 28)
UUID = "0190f5a2-1111-7222-8333-444455556666"


def parse(text: str) -> Marker | None:
    return parse_marker(text, today=TODAY)


def items(line: str) -> list[object]:
    return [item for _, item in line_segments(line)]


def test_an_estimate_is_read() -> None:
    line = 'memjoin: estimate "Lesson 12: tasks" reading 60m'
    start = TaskStart("Lesson 12: tasks", "reading", 60)
    assert line_segments(line) == [('estimate "Lesson 12: tasks" reading 60m', Estimate(start))]


def test_whitespace_after_the_word_may_be_a_tab_as_for_a_task_start() -> None:
    assert items('memjoin: estimate\t"x" feature 5m') == [Estimate(TaskStart("x", "feature", 5))]


def test_a_bad_like_drops_only_the_hint() -> None:
    assert items('memjoin: estimate "x" feature 5m like:f3') == [
        Estimate(TaskStart("x", "feature", 5))
    ]


def test_an_estimate_takes_the_options_of_a_task_start() -> None:
    line = f'memjoin: estimate "x" feature 1h30m by:user like:t7 in:Web todo:{UUID}'
    assert items(line) == [Estimate(TaskStart("x", "feature", 90, "web", UUID, "user", 7))]


@pytest.mark.parametrize(
    "segment",
    [
        'estimate "x" sculpting 30m',  # no such kind
        'estimate "x" feature soon',
        'estimate "x" feature',
        "estimate x feature 30m",
        'estimate "" feature 30m',
        'estimate "' + "a" * 81 + '" feature 30m',
        'estimate "x" feature 30m by:user by:user',
        'estimate "x" feature 30m at:home',
        'estimate"x" feature 30m',
        'estimates "x" feature 30m',
        'estimate "x" feature 30m by:bob',
        'Estimate "x" feature 30m',  # the word is case-sensitive
        'estimate "x feature 30m',  # an unclosed quote
        'estimate "a\x07b" feature 30m',  # not printable
    ],
)
def test_an_unreadable_estimate_is_no_estimate_and_stays_ignored(segment: str) -> None:
    assert items(f"memjoin: {segment}") == [None]
    assert parse(f"memjoin: {segment}") == Marker(None, (segment,))


def test_an_estimate_at_stop_opens_nothing_and_is_not_ignored() -> None:
    assert parse('memjoin: estimate "x" reading 60m') == Marker(None, ())


def test_an_estimate_beside_other_segments_changes_none_of_them() -> None:
    line = 'memjoin: task done · estimate "x" feature 30m · wait 10m'
    assert parse(line) == Marker(None, (), 10, (TaskChange(None, "done"),))


def test_estimates_past_their_cap_are_ignored() -> None:
    segments = [f'estimate "e{n}" feature {n + 1}m' for n in range(MAX_ESTIMATES + 1)]
    found = items("memjoin: " + " · ".join(segments))
    assert found[:MAX_ESTIMATES] == [
        Estimate(TaskStart(f"e{n}", "feature", n + 1)) for n in range(MAX_ESTIMATES)
    ]
    assert found[MAX_ESTIMATES] is None
    assert parse("memjoin: " + " · ".join(segments)) == Marker(None, (segments[-1],))


def test_the_estimate_cap_and_the_task_cap_count_apart() -> None:
    tasks = [f'task+ "t{n}" feature 5m' for n in range(MAX_TASKS)]
    found = items("memjoin: " + " · ".join([*tasks, 'estimate "e" feature 5m']))
    assert all(isinstance(item, TaskStart) for item in found[:MAX_TASKS])
    assert found[MAX_TASKS] == Estimate(TaskStart("e", "feature", 5))


def test_task_changes_count_toward_the_task_cap_and_estimates_do_not() -> None:
    changes = [f"task t{n} done" for n in range(1, MAX_TASKS + 2)]
    found = items("memjoin: " + " · ".join([*changes, 'estimate "e" feature 5m']))
    assert found[:MAX_TASKS] == [TaskChange(n, "done") for n in range(1, MAX_TASKS + 1)]
    assert found[MAX_TASKS] is None
    assert found[MAX_TASKS + 1] == Estimate(TaskStart("e", "feature", 5))


def test_an_estimate_on_the_start_line_starts_no_task_and_is_not_ignored() -> None:
    line = 'memjoin: estimate "a" reading 30m · task+ "b" feature 20m\nThe reply.'
    assert line_items(line, today=TODAY) == ((TaskStart("b", "feature", 20),), ())


def test_an_unreadable_estimate_on_the_start_line_is_listed_as_ignored() -> None:
    line = 'memjoin: estimate "a" sculpting 30m · task+ "b" feature 20m'
    assert line_items(line, today=TODAY) == ((TaskStart("b", "feature", 20),), ("estimate",))
