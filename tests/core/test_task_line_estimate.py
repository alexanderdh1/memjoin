"""The estimate line as the user sees it (plan 0014, cycle 1): corrected, or no number at all."""

import math

import pytest

from memjoin.core.marker import MAX_ESTIMATES, MAX_TASKS, TaskStart
from memjoin.core.task_line import display_text


class Centre:
    """A stand-in predictor that records what it was asked."""

    def __init__(self, value: float | None) -> None:
        self.value = value
        self.asked: list[TaskStart] = []

    def __call__(self, start: TaskStart) -> float | None:
        self.asked.append(start)
        return self.value


LINE = 'memjoin: estimate "Lesson 12" reading 60m\n'


def show(delta: str, value: float | None = 44.0) -> str | None:
    return display_text(delta, Centre(value))


def test_the_estimate_line_shows_title_and_rounded_centre() -> None:
    assert show(LINE) == "Estimate: Lesson 12 · about 45 min\n"
    assert show(LINE, 100) == "Estimate: Lesson 12 · about 1.5 hours\n"


@pytest.mark.parametrize("value", [None, math.nan, math.inf, 0.0, -1.0])
def test_without_a_usable_centre_no_number_shows(value: float | None) -> None:
    out = show(LINE, value)
    assert out == "Estimate: Lesson 12 · no estimate yet\n"
    assert "60" not in out


def test_options_reach_the_predictor_and_are_not_shown() -> None:
    centre = Centre(44.0)
    line = 'memjoin: estimate "Read ch. 3" reading 40m by:user like:t7\n'
    assert display_text(line, centre) == "Estimate: Read ch. 3 · about 45 min\n"
    assert centre.asked == [TaskStart("Read ch. 3", "reading", 40, pace="user", like=7)]


def test_a_mixed_line_keeps_its_order() -> None:
    line = 'memjoin: task+ "A" feature 30m · estimate "B" reading 60m · wait 5m\n'
    assert show(line) == "Task: A · about 45 min\nEstimate: B · about 45 min\nmemjoin: wait 5m\n"


def test_a_refusal_for_task_starts_does_not_touch_an_estimate() -> None:
    line = 'memjoin: task+ "A" feature 30m · estimate "B" reading 60m\n'
    out = display_text(line, Centre(44.0), accepts=lambda _: False)
    assert out == 'memjoin: task+ "A" feature 30m\nEstimate: B · about 45 min\n'


def test_with_tasks_off_only_estimates_change() -> None:
    centre = Centre(None)
    line = 'memjoin: task+ "A" feature 30m · estimate "B" reading 60m\n'
    out = display_text(line, centre, tasks=False)
    assert out == 'memjoin: task+ "A" feature 30m\nEstimate: B · no estimate yet\n'
    assert [s.title for s in centre.asked] == ["B"]
    assert display_text('memjoin: task+ "A" feature 30m\n', centre, tasks=False) is None


def test_each_estimate_line_in_a_delta_is_rewritten_with_its_ending() -> None:
    delta = (
        "Points:\r\n"
        'memjoin: estimate "Point 1" reading 10m\r\n'
        'memjoin: estimate "Point 2" exercise 20m'
    )
    assert show(delta, 12.0) == (
        "Points:\r\nEstimate: Point 1 · about 10 min\r\nEstimate: Point 2 · about 10 min"
    )


@pytest.mark.parametrize(
    "line",
    [
        'memjoin: estimate "x" sculpting 30m\n',
        '    memjoin: estimate "x" reading 30m\n',  # an indented code block
        'see `memjoin: estimate "x" reading 30m`\n',
    ],
)
def test_a_line_without_a_readable_estimate_is_left_alone(line: str) -> None:
    assert show(line) is None


def test_estimates_past_their_cap_stay_as_written() -> None:
    segments = [f'estimate "e{n}" feature 5m' for n in range(MAX_ESTIMATES + 1)]
    out = show("memjoin: " + " · ".join(segments) + "\n")
    assert out is not None
    lines = out.splitlines()
    assert lines[:MAX_ESTIMATES] == [f"Estimate: e{n} · about 45 min" for n in range(MAX_ESTIMATES)]
    assert lines[MAX_ESTIMATES:] == ["memjoin: " + segments[-1]]


def test_refused_task_starts_fill_the_task_cap_but_not_the_estimate_cap() -> None:
    tasks = [f'task+ "t{n}" feature 5m' for n in range(MAX_TASKS)]
    line = "memjoin: " + " · ".join([*tasks, 'estimate "e" feature 5m']) + "\n"
    out = display_text(line, Centre(44.0), accepts=lambda _: False)
    assert out == "memjoin: " + " · ".join(tasks) + "\nEstimate: e · about 45 min\n"


def test_lines_split_as_the_marker_parser_splits_them() -> None:
    delta = 'Text\x0cmemjoin: estimate "x" reading 30m\u2028more'
    assert show(delta) == "Text\x0cEstimate: x · about 45 min\u2028more"


def test_a_failing_predictor_fails_the_batch() -> None:
    def boom(_: TaskStart) -> float | None:
        raise RuntimeError("database locked")

    with pytest.raises(RuntimeError):
        display_text(LINE, boom)
