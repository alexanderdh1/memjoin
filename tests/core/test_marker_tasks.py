"""The marker line's `wait` and `task` segments (slice 5 cycle 6; design chunk 8, chunk 5
"v1 as built"). Strict: anything uncertain is ignored and logged, never guessed at."""

from datetime import date
from typing import Literal

import pytest

from memjoin.core.ids import MAX_ID
from memjoin.core.marker import Marker, TaskChange, TaskStart, parse_marker
from memjoin.core.task_kinds import TASK_KINDS

TODAY = date(2026, 11, 5)
TODO = "0190f7e2-9c1a-7c3e-8f00-1a2b3c4d5e6f"
UPPER = TODO.upper()


def parse(line: str) -> Marker:
    marker = parse_marker(f"Done.\n{line}", today=TODAY)
    assert marker is not None
    return marker


def test_the_kinds_are_the_owners_list() -> None:
    assert TASK_KINDS == (
        "feature",
        "bugfix",
        "refactor",
        "exercise",
        "reading",
        "writing",
        "research",
        "admin",
        "other",
    )


# --- task+ ---


@pytest.mark.parametrize(
    ("segment", "start"),
    [
        ('task+ "CSV export" feature 45m', TaskStart("CSV export", "feature", 45)),
        ('task+ "CSV export" feature 1h30m', TaskStart("CSV export", "feature", 90)),
        (
            'task+ "t-test drill" exercise 20m in:statistics',
            TaskStart("t-test drill", "exercise", 20, domain="statistics"),
        ),
        (
            'task+ "Ch. 3" reading 2h in:Statistics',
            TaskStart("Ch. 3", "reading", 120, domain="statistics"),
        ),
        (
            f'task+ "CSV export" feature 45m todo:{TODO}',
            TaskStart("CSV export", "feature", 45, todo=TODO),
        ),
        (
            f'task+ "CSV export" feature 45m todo:{TODO} in:r',
            TaskStart("CSV export", "feature", 45, domain="r", todo=TODO),
        ),
        ('task+  "  CSV export  "   feature   45m', TaskStart("CSV export", "feature", 45)),
        (
            'task+ "a · b" feature 10m',
            TaskStart("a · b", "feature", 10),
        ),  # the separator inside quotes
        ('task+ "' + "x" * 80 + '" other 10m', TaskStart("x" * 80, "other", 10)),
    ],
)
def test_a_task_start(segment: str, start: TaskStart) -> None:
    marker = parse(f"memjoin: {segment}")
    assert (marker.tasks, marker.ignored) == ((start,), ())


@pytest.mark.parametrize(
    "segment",
    [
        "task+ CSV feature 45m",  # no quotes
        'task+ "CSV export feature 45m',  # unclosed
        'task+ "" feature 45m',
        'task+ "   " feature 45m',
        'task+ "' + "x" * 81 + '" other 10m',
        'task+ "CSV export" coding.feature 45m',  # the old dotted categories
        'task+ "CSV export" Feature 45m',
        'task+ "CSV export" feature',
        'task+ "CSV export" feature 0m',
        'task+ "CSV export" feature 45',
        'task+ "CSV export" feature 45m offline',  # not in v1
        'task+ "CSV export" feature 45m in:',
        'task+ "CSV export" feature 45m in:r in:python',
        'task+ "CSV export" feature 45m todo:not-a-uuid',
        f'task+ "CSV export" feature 45m todo:{TODO} todo:{TODO}',
        'task+ "CSV" "export" feature 45m',
        'task+ "CSV export"feature 45m',
        'task + "CSV export" feature 45m',
        'task+ "tab\there" feature 45m',  # a control character in the title
    ],
)
def test_a_bad_task_start_is_ignored(segment: str) -> None:
    marker = parse(f"memjoin: {segment}")
    assert marker.tasks == ()
    assert len(marker.ignored) == 1


# --- by: whose pace (phase 4 cycle 11) ---


@pytest.mark.parametrize(
    ("segment", "start"),
    [
        ('task+ "x" feature 45m by:user', TaskStart("x", "feature", 45, pace="user")),
        ('task+ "x" reading 45m by:claude', TaskStart("x", "reading", 45, pace="claude")),
        (
            f'task+ "x" feature 45m in:r by:user todo:{TODO}',
            TaskStart("x", "feature", 45, domain="r", todo=TODO, pace="user"),
        ),
        (
            'task+ "x" feature 45m by:claude in:r',
            TaskStart("x", "feature", 45, domain="r", pace="claude"),
        ),
    ],
)
def test_by_names_the_pace(segment: str, start: TaskStart) -> None:
    marker = parse(f"memjoin: {segment}")
    assert (marker.tasks, marker.ignored) == ((start,), ())


def test_without_by_the_pace_is_left_open() -> None:
    parsed = parse('memjoin: task+ "x" feature 45m').tasks[0]
    assert parsed == TaskStart("x", "feature", 45)
    assert parsed != TaskStart("x", "feature", 45, pace="user")


@pytest.mark.parametrize(
    "option",
    [
        "by:me",
        "by:",
        "by:USER",
        "by:user:x",
        "BY:user",
        "by:user by:claude",
        "by:user by:user",
        "by:claude in:r by:claude",
    ],
)
def test_a_bad_by_ignores_the_segment(option: str) -> None:
    marker = parse(f'memjoin: task+ "x" feature 45m {option}')
    assert marker.tasks == ()
    assert len(marker.ignored) == 1


# --- like: the past task this one resembles (phase 4 cycle 12b) ---


@pytest.mark.parametrize(
    ("option", "start"),
    [
        ("like:t13", TaskStart("x", "feature", 45, like=13)),
        ("like:t7 in:r", TaskStart("x", "feature", 45, domain="r", like=7)),
        (
            f"in:r like:t7 by:user todo:{TODO}",
            TaskStart("x", "feature", 45, domain="r", todo=TODO, pace="user", like=7),
        ),
        (f"like:t{MAX_ID}", TaskStart("x", "feature", 45, like=MAX_ID)),
    ],
)
def test_like_names_a_task(option: str, start: TaskStart) -> None:
    marker = parse(f'memjoin: task+ "x" feature 45m {option}')
    assert (marker.tasks, marker.ignored) == ((start,), ())


def test_without_like_there_is_none() -> None:
    parsed = parse('memjoin: task+ "x" feature 45m').tasks[0]
    assert isinstance(parsed, TaskStart)
    assert parsed.like is None


@pytest.mark.parametrize(
    "value",
    [
        "none",
        "13",
        "f13",
        "t13,t7",
        "",
        "t0",
        "t-1",
        "T13",
        "t13:x",
        "t13.",
        "t" + "9" * 30,
        f"t{MAX_ID + 1}",
    ],
)
def test_a_like_that_is_no_task_id_drops_only_that_part(value: str) -> None:
    marker = parse(f'memjoin: task+ "x" feature 45m like:{value}')
    assert (marker.tasks, marker.ignored) == ((TaskStart("x", "feature", 45),), ())


def test_a_bad_like_keeps_the_other_options() -> None:
    marker = parse('memjoin: task+ "x" feature 45m by:user like:none in:r')
    assert marker.tasks == (TaskStart("x", "feature", 45, domain="r", pace="user"),)


@pytest.mark.parametrize(
    "option",
    [
        "like:t1 like:t2",
        "like:t1 like:t1",
        "like:x like:x",
        "like:x like:t2",
        "like:t1 like:x",
        "like: like:t1",
    ],
)
def test_two_likes_ignore_the_segment(option: str) -> None:
    marker = parse(f'memjoin: task+ "x" feature 45m {option}')
    assert marker.tasks == ()
    assert len(marker.ignored) == 1


@pytest.mark.parametrize(
    "option",
    [
        "by:nobody",
        "todo:not-a-uuid",
        "in:" + "r" * 61,
        "foo:1",
        "LIKE:t4",
        "13",  # what `like:t 13` leaves after the option
    ],
)
def test_a_good_like_does_not_soften_the_other_options(option: str) -> None:
    marker = parse(f'memjoin: task+ "x" feature 45m like:t3 {option}')
    assert marker.tasks == ()
    assert len(marker.ignored) == 1


# --- task <id> ---


@pytest.mark.parametrize("action", ["done", "dropped", "continue", "pause"])
def test_a_task_change(action: Literal["done", "dropped", "continue", "pause"]) -> None:
    marker = parse(f"memjoin: task t7 {action}")
    assert (marker.tasks, marker.ignored) == ((TaskChange(7, action),), ())


@pytest.mark.parametrize(
    "segment",
    [
        "task t7",
        "task t7 finished",
        "task f7 done",
        "task t0 done",
        "task 7 done",
        "task t7 done now",
        "task T7 done",
        "task continue",  # only an end or a pause may leave out the id
        "task t7 paused",
        "task t7 pause now",
        "task f7 pause",
        "task T7 pause",
        "task pause now",
        "task done now",
        "task done done",
    ],
)
def test_a_bad_task_change_is_ignored(segment: str) -> None:
    marker = parse(f"memjoin: {segment}")
    assert (marker.tasks, len(marker.ignored)) == ((), 1)


# --- wait ---


@pytest.mark.parametrize(
    ("segment", "minutes"), [("wait 20m", 20), ("wait 2h", 120), ("wait  1h30m", 90)]
)
def test_a_wait(segment: str, minutes: int) -> None:
    marker = parse(f"memjoin: {segment}")
    assert (marker.wait, marker.ignored) == (minutes, ())


@pytest.mark.parametrize("segment", ["wait", "wait 20", "wait 0m", "wait 25h", "wait 20m please"])
def test_a_bad_wait_is_ignored(segment: str) -> None:
    marker = parse(f"memjoin: {segment}")
    assert (marker.wait, marker.ignored) == (None, (segment,))


def test_two_waits_apply_none() -> None:
    marker = parse("memjoin: wait 20m · task t7 done · wait 1h")
    assert marker.wait is None
    assert marker.ignored == ("wait 20m", "wait 1h")
    assert marker.tasks == (TaskChange(7, "done"),)


# --- together ---


def test_the_designs_example() -> None:
    marker = parse('memjoin: task t6 done · task+ "CSV export" feature 45m · wait 20m')
    assert marker.tasks == (TaskChange(6, "done"), TaskStart("CSV export", "feature", 45))
    assert (marker.wait, marker.mode, marker.ignored) == (20, None, ())


def test_segments_keep_their_order_and_a_bad_one_blocks_nothing() -> None:
    line = 'memjoin: task+ "A" feature 10m · task t3 paused · mode build · task t4 continue'
    marker = parse(line)
    assert marker.tasks == (TaskStart("A", "feature", 10), TaskChange(4, "continue"))
    assert marker.ignored == ("task t3 paused",)
    assert marker.mode is not None


def test_an_unclosed_quote_swallows_the_rest_of_the_line() -> None:
    marker = parse('memjoin: task t1 done · task+ "A · wait 20m')
    assert marker.tasks == (TaskChange(1, "done"),)
    assert (marker.wait, marker.ignored) == (None, ('task+ "A · wait 20m',))


def test_a_marker_inside_a_code_block_is_still_no_marker() -> None:
    text = 'x\n```\nmemjoin: task+ "A" feature 10m'
    assert parse_marker(text, today=TODAY) is None


# --- after the case review ---


def test_a_bad_mode_blocks_nothing_else() -> None:
    marker = parse("memjoin: mode build · mode learn · task t7 done")
    assert (marker.mode, marker.tasks) == (None, (TaskChange(7, "done"),))
    assert marker.ignored == ("mode build", "mode learn")
    marker = parse("memjoin: mode sometimes · wait 20m")
    assert (marker.mode, marker.wait, marker.ignored) == (None, 20, ("mode sometimes",))


def test_ignored_keeps_the_line_order_across_kinds() -> None:
    marker = parse("memjoin: hello · wait 20 · task t1 nope · mode x")
    assert marker.ignored == ("hello", "wait 20", "task t1 nope", "mode x")


@pytest.mark.parametrize("line", ["memjoin: wait 20m · wait 20", "memjoin: Wait 20m"])
def test_every_wait_word_counts(line: str) -> None:
    marker = parse(line)
    assert marker.wait is None
    assert len(marker.ignored) == len(line.split(" · "))


@pytest.mark.parametrize(
    ("value", "domain"),
    [("r", "r"), ("Statistics", "statistics"), ("STRAẞE", "straße"), ("x" * 60, "x" * 60)],
)
def test_an_in_value_is_lowercased_as_domain_names_are(value: str, domain: str) -> None:
    marker = parse(f'memjoin: task+ "A" feature 10m in:{value}')
    assert marker.tasks == (TaskStart("A", "feature", 10, domain=domain),)


@pytest.mark.parametrize(
    "option",
    [
        "in:" + "x" * 61,
        'in:"r"',
        "in:r" + chr(7),
        "todo:{UPPER}",
        "todo:0190f7e29c1a7c3e8f001a2b3c4d5e6f",
        "todo:zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz",
        "todo:0190f7e2-9c1a-7c3e-8f00-1a2b3c4d5e6" + chr(0x0661),
        "in:r todo:{TODO} in:r",
        "[offline]",
    ],
)
def test_a_bad_option_ignores_the_whole_start(option: str) -> None:
    option = option.replace("{UPPER}", UPPER).replace("{TODO}", TODO)
    marker = parse(f'memjoin: task+ "A" feature 10m {option}')
    assert (marker.tasks, len(marker.ignored)) == ((), 1)


def test_two_changes_to_one_task_are_both_returned() -> None:
    """Which one wins is the Stop hook's rule (cycle 9)."""
    marker = parse("memjoin: task t7 done · task t7 dropped · task t7 continue")
    assert [c.action for c in marker.tasks if isinstance(c, TaskChange)] == [
        "done",
        "dropped",
        "continue",
    ]


@pytest.mark.parametrize(
    ("segment", "ok"),
    [
        ("task t07 done", False),
        ("task t99999999999999999999 done", False),
        ("task t7  done", True),
        ("task t7 DONE", False),
        ("task t-1 done", False),
    ],
)
def test_task_ids(segment: str, ok: bool) -> None:
    assert bool(parse(f"memjoin: {segment}").tasks) is ok


def test_quotes() -> None:
    curly = parse("memjoin: task+ " + chr(0x201C) + "CSV" + chr(0x201D) + " feature 10m")
    assert (curly.tasks, len(curly.ignored)) == ((), 1)
    escaped = parse('memjoin: task+ "a \\"b\\" c" feature 10m · task t2 done')
    assert escaped.tasks == (TaskChange(2, "done"),)  # a title holds no quote; parity intact
    spaced = parse('memjoin: task+ "a  b" feature 10m')
    assert spaced.tasks == (TaskStart("a  b", "feature", 10),)  # inner runs are kept
    swallowed = parse('memjoin: note "x · task t2 done')
    assert (swallowed.tasks, swallowed.ignored) == ((), ('note "x · task t2 done',))


def test_at_most_ten_task_segments_count() -> None:
    ten = " · ".join(f"task t{n} done" for n in range(1, 11))
    assert len(parse(f"memjoin: {ten}").tasks) == 10
    eleven = ten + " · task t11 done"
    marker = parse(f"memjoin: {eleven}")
    assert (len(marker.tasks), marker.ignored) == (10, ("task t11 done",))


def test_the_task_types_are_hashable() -> None:
    assert len({TaskStart("A", "feature", 10), TaskChange(1, "done")}) == 2


@pytest.mark.parametrize("action", ["done", "dropped", "pause"])
def test_an_end_without_an_id_means_this_turns_task(
    action: Literal["done", "dropped", "pause"],
) -> None:
    marker = parse(f"memjoin: task {action}")
    assert (marker.tasks, marker.ignored) == ((TaskChange(None, action),), ())
