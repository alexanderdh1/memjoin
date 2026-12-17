"""The task line as the user sees it (phase 4 cycle 13): rounding, words, the rewritten lines."""

import math
from datetime import date

import pytest

from memjoin.core.marker import MAX_TASKS, TaskStart, parse_marker
from memjoin.core.task_line import display_text, in_words, round_minutes

# --- rounding ---


@pytest.mark.parametrize(
    ("minutes", "rounded"),
    [
        (0.4, 1),
        (0.99, 1),
        (1, 1),
        (1.01, 1),
        (3.1, 2),  # the geometric midpoint of 2 and 5 is 3.162
        (3.2, 5),
        (12, 10),  # of 10 and 15: 12.25
        (13, 15),
        (15, 15),
        (51.9, 45),  # of 45 and 60: 51.96
        (52, 60),
        (100, 90),  # of 90 and 120: 103.9
        (110, 120),
        (130, 120),  # of 120 and 150: 134.2
        (135, 150),
        (180, 180),
        (1440, 1440),
        (2000, 1440),
    ],
)
def test_rounds_to_the_nearest_step_by_ratio(minutes: float, rounded: int) -> None:
    assert round_minutes(minutes) == rounded


def test_an_exact_geometric_tie_goes_up() -> None:
    assert round_minutes(math.sqrt(10 * 15)) == 15
    assert round_minutes(math.sqrt(2 * 5)) == 5


@pytest.mark.parametrize("bad", [0, -1, math.nan, math.inf, -math.inf])
def test_rounding_refuses_what_is_no_duration(bad: float) -> None:
    with pytest.raises(ValueError, match="positive number of minutes"):
        round_minutes(bad)


# --- words ---


@pytest.mark.parametrize(
    ("minutes", "words"),
    [
        (1, "about 1 min"),
        (45, "about 45 min"),
        (59, "about 59 min"),
        (60, "about 1 hour"),
        (61, "about 1 hour 1 min"),
        (75, "about 1 hour 15 min"),
        (90, "about 1.5 hours"),
        (120, "about 2 hours"),
        (135, "about 2 hours 15 min"),
        (150, "about 2.5 hours"),
        (180, "about 3 hours"),
        (1440, "about 24 hours"),
        (1500, "about 25 hours"),
    ],
)
def test_minutes_in_words(minutes: int, words: str) -> None:
    assert in_words(minutes) == words


@pytest.mark.parametrize("bad", [0, -5])
def test_words_refuse_what_is_no_duration(bad: int) -> None:
    with pytest.raises(ValueError, match="at least 1 minute"):
        in_words(bad)


# --- the rewritten lines ---


class Centre:
    """A stand-in predictor that records what it was asked."""

    def __init__(self, value: float | None) -> None:
        self.value = value
        self.asked: list[TaskStart] = []

    def __call__(self, start: TaskStart) -> float | None:
        self.asked.append(start)
        return self.value


def show(delta: str, value: float | None = 14.2) -> str | None:
    return display_text(delta, Centre(value))


def test_a_delta_without_a_marker_line_is_left_alone() -> None:
    centre = Centre(14.2)
    assert display_text("Here is the plan:\n- one\n", centre) is None
    assert centre.asked == []


def test_the_task_line_shows_title_and_rounded_centre() -> None:
    assert show('memjoin: task+ "todo CLI" feature 30m\n') == "Task: todo CLI · about 15 min\n"
    assert show('memjoin: task+ "todo CLI" feature 30m\n', 100) == (
        "Task: todo CLI · about 1.5 hours\n"
    )


@pytest.mark.parametrize("value", [None, math.nan, math.inf, 0.0, -3.0])
def test_without_a_usable_centre_the_raw_estimate_shows_unrounded(value: float | None) -> None:
    assert show('memjoin: task+ "todo CLI" feature 25m\n', value) == (
        "Task: todo CLI · about 25 min\n"
    )
    assert show('memjoin: task+ "Big one" feature 1h15m\n', value) == (
        "Task: Big one · about 1 hour 15 min\n"
    )


def test_options_are_not_shown_but_reach_the_predictor() -> None:
    centre = Centre(14.2)
    uuid = "0190f5a2-1111-7222-8333-444455556666"
    line = f'memjoin: task+ "Read ch. 3" reading 40m in:react todo:{uuid} by:claude like:t7\n'
    assert display_text(line, centre) == "Task: Read ch. 3 · about 15 min\n"
    assert centre.asked == [TaskStart("Read ch. 3", "reading", 40, "react", uuid, "claude", 7)]


def test_only_the_marker_line_changes_and_line_endings_are_kept() -> None:
    delta = 'Intro line\r\nmemjoin: task+ "todo CLI" feature 30m\r\nmore text, no newline'
    assert show(delta) == "Intro line\r\nTask: todo CLI · about 15 min\r\nmore text, no newline"
    assert show('memjoin: task+ "todo CLI" feature 30m') == "Task: todo CLI · about 15 min"


def test_other_segments_keep_their_order_as_marker_lines() -> None:
    line = 'memjoin: task t3 done · task+ "X" feature 30m · wait 30m\n'
    assert show(line) == "memjoin: task t3 done\nTask: X · about 15 min\nmemjoin: wait 30m\n"


def test_two_task_starts_on_one_line_give_two_task_lines() -> None:
    centre = Centre(14.2)
    line = 'memjoin: task+ "A" feature 30m · task+ "B" bugfix 10m · mode build\n'
    assert display_text(line, centre) == (
        "Task: A · about 15 min\nTask: B · about 15 min\nmemjoin: mode build\n"
    )
    assert [s.title for s in centre.asked] == ["A", "B"]


@pytest.mark.parametrize(
    "line",
    [
        'memjoin: task+ "todo CLI" sculpting 30m\n',  # no such kind
        'memjoin: task+ "todo CLI" feature soon\n',
        "memjoin: task done\n",
        "memjoin: mode build\n",
        'Memjoin: task+ "todo CLI" feature 30m\n',  # the prefix is case-sensitive
        'see `memjoin: task+ "todo CLI" feature 30m`\n',  # not at the line's start
    ],
)
def test_a_line_with_no_readable_task_start_is_left_alone(line: str) -> None:
    assert show(line) is None


def test_an_unreadable_task_start_beside_a_readable_one_stays_as_written() -> None:
    line = 'memjoin: task+ "A" feature 30m · task+ "B" sculpting 9m\n'
    assert show(line) == 'Task: A · about 15 min\nmemjoin: task+ "B" sculpting 9m\n'


def test_an_indented_marker_line_keeps_its_indent() -> None:
    assert show('  memjoin: task+ "todo CLI" feature 30m\n') == (
        "  Task: todo CLI · about 15 min\n"
    )


def test_a_marker_without_a_space_after_the_colon() -> None:
    assert show(' memjoin:task+ "todo CLI" feature 30m\n') == " Task: todo CLI · about 15 min\n"


@pytest.mark.parametrize("indent", ["    ", "\t"])
def test_a_marker_in_an_indented_code_block_is_left_alone(indent: str) -> None:
    """Wave 2, A3.13: the Stop hook doesn't read it, so the screen doesn't either."""
    assert show(f'{indent}memjoin: task+ "todo CLI" feature 30m\n') is None


def refuse_b(start: TaskStart) -> bool:
    return start.title != "B"


def test_a_start_the_hook_would_refuse_stays_as_written() -> None:
    """Wave 2, A3.12: the screen showed a task the Stop hook refuses (its write scan)."""
    line = 'memjoin: task+ "A" feature 30m · task done · task+ "B" feature 9m · wait 5m\n'
    assert display_text(line, Centre(14.2), accepts=refuse_b) == (
        'Task: A · about 15 min\nmemjoin: task done · task+ "B" feature 9m · wait 5m\n'
    )


def test_a_line_whose_every_start_is_refused_is_left_alone() -> None:
    line = 'memjoin:  task+ "B" feature 9m  ·  task done\n'
    assert display_text(line, Centre(14.2), accepts=refuse_b) is None


def test_a_refused_start_still_counts_toward_the_cap() -> None:
    starts = " · ".join(f'task+ "{"B" if n == 0 else n}" feature 9m' for n in range(MAX_TASKS + 1))
    shown = display_text(f"memjoin: {starts}\n", Centre(14.2), accepts=refuse_b)
    assert shown is not None
    assert shown.count("Task: ") == MAX_TASKS - 1  # B is refused; the last is past the cap


def test_a_title_holding_the_separator_or_markdown_is_shown_as_written() -> None:
    assert show('memjoin: task+ "a · b" feature 30m\n') == "Task: a · b · about 15 min\n"
    assert show('memjoin: task+ "**fix** `x`" bugfix 30m\n') == (
        "Task: **fix** `x` · about 15 min\n"
    )


def test_an_empty_delta_is_left_alone() -> None:
    assert show("") is None


def test_every_marker_line_in_a_delta_is_rewritten_on_its_own() -> None:
    delta = 'memjoin: task+ "A" feature 30m\ntext\nmemjoin: task+ "B" feature 5m · wait 30m\n'
    assert show(delta, None) == (
        "Task: A · about 30 min\ntext\nTask: B · about 5 min\nmemjoin: wait 30m\n"
    )


@pytest.mark.parametrize("ending", ["\x0c", chr(0x2028), "\r"])
def test_lines_split_as_the_marker_parser_splits_them(ending: str) -> None:
    delta = f'one{ending}memjoin: task+ "A" feature 30m{ending}two\n'
    assert show(delta) == f"one{ending}Task: A · about 15 min{ending}two\n"


def test_task_segments_past_the_stop_hooks_cap_stay_as_written() -> None:
    centre = Centre(14.2)
    starts = [f'task+ "T{i}" feature 30m' for i in range(MAX_TASKS + 1)]
    line = "memjoin: " + " · ".join(starts)
    shown = [f"Task: T{i} · about 15 min" for i in range(MAX_TASKS)]
    assert display_text(line, centre) == "\n".join([*shown, f"memjoin: {starts[-1]}"])
    assert len(centre.asked) == MAX_TASKS


def test_a_task_change_counts_toward_the_cap_as_it_does_at_stop() -> None:
    changes = [f"task t{i} done" for i in range(1, MAX_TASKS)]
    line = "memjoin: " + " · ".join([*changes, 'task+ "A" feature 30m', 'task+ "B" feature 9m'])
    assert show(line) == "\n".join(
        [
            "memjoin: " + " · ".join(changes),
            "Task: A · about 15 min",
            'memjoin: task+ "B" feature 9m',
        ]
    )


@pytest.mark.parametrize(
    "line",
    [
        'memjoin: task+ "A" feature 30m · task t2 done · task+ "B" sculpting 9m · wait 5m',
        'memjoin:task+ "A" exercise 1h by:user like:t4 · task+ "C" research 2h in:web',
        "memjoin: " + " · ".join(f'task+ "T{i}" feature 30m' for i in range(12)),
    ],
)
def test_the_display_asks_for_exactly_the_starts_the_stop_hook_reads(line: str) -> None:
    centre = Centre(14.2)
    display_text(line, centre)
    marker = parse_marker(line, today=date(2026, 11, 11))
    assert marker is not None
    assert centre.asked == [t for t in marker.tasks if isinstance(t, TaskStart)]


def test_a_failing_predictor_fails_the_whole_batch() -> None:
    def broken(start: TaskStart) -> float | None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        display_text('memjoin: task+ "A" feature 30m\n', broken)


def test_an_old_word_line_is_left_alone() -> None:
    """The word before the rename (D-046) no longer reads (2026-12-12)."""
    assert show('memlayer: task t3 done · task+ "X" feature 30m · wait 30m\n') is None
