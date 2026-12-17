"""The task and estimate lines with the correction switched off (D-048): Claude's raw number,
as written and marked, and no prediction asked for."""

import pytest

from memjoin.core.marker import TaskStart
from memjoin.core.task_line import display_text


def never(start: TaskStart) -> float | None:
    raise AssertionError(f"no prediction is asked for with the correction off: {start}")


def off(delta: str, accepts: bool = True) -> str | None:
    return display_text(delta, never, accepts=lambda _: accepts, correct=False)


def test_a_task_start_shows_the_raw_number() -> None:
    assert off('memjoin: task+ "A" feature 30m\n') == "Task: A · 30 min, uncorrected\n"


def test_an_estimate_shows_the_raw_number_and_hides_its_options() -> None:
    line = 'memjoin: estimate "B" reading 60m by:user like:t7\n'
    assert off(line) == "Estimate: B · 1 hour, uncorrected\n"


@pytest.mark.parametrize(
    ("raw", "words"),
    [
        ("1m", "1 min"),
        ("45m", "45 min"),
        ("60m", "1 hour"),
        ("75m", "1 hour 15 min"),
        ("90m", "1.5 hours"),
        ("1h30m", "1.5 hours"),
        ("120m", "2 hours"),
        ("47m", "47 min"),  # as written: never rounded to a step
    ],
)
def test_the_raw_number_is_shown_as_written(raw: str, words: str) -> None:
    assert off(f'memjoin: task+ "A" feature {raw}\n') == f"Task: A · {words}, uncorrected\n"


def test_a_mixed_line_keeps_its_order() -> None:
    line = 'memjoin: task+ "A" feature 30m · estimate "B" reading 60m · wait 5m\n'
    assert off(line) == (
        "Task: A · 30 min, uncorrected\nEstimate: B · 1 hour, uncorrected\nmemjoin: wait 5m\n"
    )


def test_a_refused_start_stays_as_written_and_an_estimate_still_changes() -> None:
    line = 'memjoin: task+ "A" feature 30m · estimate "B" reading 60m\n'
    assert (
        off(line, accepts=False)
        == 'memjoin: task+ "A" feature 30m\nEstimate: B · 1 hour, uncorrected\n'
    )


def test_a_rewritten_line_is_not_rewritten_again() -> None:
    first = off('memjoin: task+ "A" feature 30m\n')
    assert first is not None
    assert off(first) is None


def test_a_line_without_a_marker_is_left_alone() -> None:
    assert off("Task: A · 30 min, uncorrected\nprose about an estimate\n") is None


def test_on_is_the_default_and_unchanged() -> None:
    assert display_text('memjoin: task+ "A" feature 30m\n', lambda _: 44.0) == (
        "Task: A · about 45 min\n"
    )
