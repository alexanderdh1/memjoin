"""The start line (slice 5 cycle 18a; owner, 2026-11-05, proposal A): Claude's first text in a
turn, before any tool use (read-only lookups aside), may open with `memjoin: task+ …`: an
estimate made before the work.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.marker import TaskChange, TaskStart
from memjoin.core.start_line import (
    line_items,
    start_line_tasks,
    turn_start_lines,
    turn_start_text,
    turn_task_lines,
)

TODAY = date(2026, 11, 5)
SINCE = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
LINE = 'memjoin: task+ "CSV export" feature 45m'


def at(second: int) -> str:
    return f"2026-11-05T12:00:{second:02d}.000Z"


def prompt(second: int, text: str = "add a CSV export", **extra: Any) -> dict[str, Any]:
    return {
        "type": "user",
        "timestamp": at(second),
        "origin": {"kind": "human"},
        "message": {"role": "user", "content": text},
        **extra,
    }


def said(second: int, *blocks: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "type": "assistant",
        "timestamp": at(second),
        "message": {"role": "assistant", "model": "claude-opus-5-5", "content": list(blocks)},
        **extra,
    }


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def tool(name: str = "Bash") -> dict[str, Any]:
    return {"type": "tool_use", "id": "toolu_1", "name": name, "input": {}}


def result(second: int) -> dict[str, Any]:
    return {
        "type": "user",
        "timestamp": at(second),
        "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1"}]},
    }


def test_the_start_line_keeps_the_pace() -> None:
    starts, ignored = start_line_tasks(f"{LINE} by:user", today=TODAY)
    assert (starts, ignored) == ((TaskStart("CSV export", "feature", 45, pace="user"),), ())


@pytest.mark.parametrize(
    ("option", "start"),
    [
        ("like:t9", TaskStart("CSV export", "feature", 45, like=9)),
        ("by:user like:t4", TaskStart("CSV export", "feature", 45, pace="user", like=4)),
        ("like:none", TaskStart("CSV export", "feature", 45)),
    ],
)
def test_the_start_line_keeps_like(option: str, start: TaskStart) -> None:
    assert start_line_tasks(f"{LINE} {option}", today=TODAY) == ((start,), ())


@pytest.mark.parametrize(("indent", "found"), [("    ", False), ("\t", False), ("  ", True)])
def test_an_indented_start_line_is_code(indent: str, found: bool) -> None:
    """Wave 2, A3.13: as the last line, a start line in an indented code block is none."""
    starts, _ = start_line_tasks(f"{indent}{LINE}{chr(10)}more text", today=TODAY)
    assert bool(starts) is found


def test_the_first_text_of_the_turn() -> None:
    entries = [
        prompt(1),
        said(2, {"type": "thinking", "thinking": "plan"}),
        said(3, text(f"{LINE}\nI'll add it.")),
        said(4, tool()),
        result(5),
        said(6, text("Done.\nmemjoin: task done")),
    ]
    assert turn_start_text(entries, since=SINCE) == f"{LINE}\nI'll add it."


def test_text_after_a_tool_use_is_not_a_start() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(LINE))]
    assert turn_start_text(entries, since=SINCE) is None


def test_a_tool_result_is_no_new_turn() -> None:
    entries = [prompt(1), said(2, text(LINE), tool()), result(3), said(4, text("more"))]
    assert turn_start_text(entries, since=SINCE) == LINE


def test_only_the_latest_turn_counts() -> None:
    entries = [prompt(1), said(2, text(LINE)), prompt(3, "next"), said(4, text("ok"))]
    assert turn_start_text(entries, since=SINCE) == "ok"
    assert turn_start_text([*entries, prompt(5, "again")], since=SINCE) is None


def test_any_non_tool_user_line_opens_a_turn() -> None:
    """A notification or hand-back also starts a turn: the start text never reaches back."""
    note = prompt(3, "<task-notification>…</task-notification>", origin={"kind": "task"})
    assert turn_start_text([prompt(1), said(2, text(LINE)), note], since=SINCE) is None


def test_before_the_turns_prompt_time_nothing_counts() -> None:
    entries = [prompt(1), said(2, text(LINE))]
    later = datetime(2026, 11, 5, 12, 0, 30, tzinfo=UTC)
    assert turn_start_text(entries, since=later) is None


def test_meta_sidechain_and_synthetic_lines_are_skipped() -> None:
    entries = [
        prompt(1),
        said(2, text(LINE), isSidechain=True),
        said(3, text("x"), message={"role": "assistant", "model": "<synthetic>", "content": []}),
        prompt(4, "meta", isMeta=True),
        said(5, text("real start")),
    ]
    assert turn_start_text(entries, since=SINCE) == "real start"


def test_odd_lines_are_skipped() -> None:
    entries: list[object] = [None, "x", {"type": "assistant"}, prompt(1), {"type": "user"}]
    entries += [said(2, text(LINE))]
    assert turn_start_text(entries, since=SINCE) == LINE


# --- the line itself ---


def test_task_starts_on_the_first_line_only() -> None:
    starts, ignored = start_line_tasks(f'{LINE} · task+ "Docs" writing 20m\nmore', today=TODAY)
    assert starts == (
        TaskStart("CSV export", "feature", 45),
        TaskStart("Docs", "writing", 20),
    )
    assert ignored == ()
    assert start_line_tasks(f"Plan first.\n{LINE}", today=TODAY) == ((), ())


def test_anything_but_a_task_start_is_ignored_at_the_start() -> None:
    starts, ignored = start_line_tasks(
        f'{LINE} · task t3 done · mode build · wait 20m · task+ "bad" cooking 5m', today=TODAY
    )
    assert starts == (TaskStart("CSV export", "feature", 45),)
    assert ignored == ("task", "mode", "wait", "task+")


def test_no_text_no_start() -> None:
    assert start_line_tasks(None, today=TODAY) == ((), ())
    assert start_line_tasks("   \n", today=TODAY) == ((), ())


# --- review cases (cycle 18a) ---


def test_an_older_start_line_never_comes_back() -> None:
    entries = [prompt(1), said(2, text(LINE)), prompt(3, "next"), said(4, tool())]
    assert turn_start_text(entries, since=SINCE) is None


def test_an_unknown_opener_leaves_only_the_time_guard() -> None:
    odd = {"type": "user", "timestamp": at(3), "message": {"role": "user", "content": 7}}
    entries = [prompt(1), said(2, text(LINE)), odd]
    assert turn_start_text(entries, since=SINCE) == LINE  # no opener seen: the old text stays
    later = datetime(2026, 11, 5, 12, 0, 3, tzinfo=UTC)
    entries = [prompt(1), said(2, text(LINE)), odd, said(4, text("new"))]
    assert turn_start_text(entries, since=later) == "new"  # the old line is before the turn


def test_a_list_prompt_opens_a_turn_too() -> None:
    listed = prompt(3, "x")
    listed["message"] = {"role": "user", "content": [{"type": "text", "text": "next"}]}
    entries = [prompt(1), said(2, text(LINE)), listed, said(4, text("fresh"))]
    assert turn_start_text(entries, since=SINCE) == "fresh"


def test_a_tail_that_starts_mid_turn_finds_nothing() -> None:
    assert turn_start_text([said(2, text(LINE)), said(3, tool())], since=SINCE) is None


def test_a_line_without_a_timestamp_is_skipped() -> None:
    blank = said(2, text(LINE))
    del blank["timestamp"]
    assert turn_start_text([prompt(1), blank, said(3, text("ok"))], since=SINCE) == "ok"


def test_an_empty_first_text_is_no_start() -> None:
    found = turn_start_text([prompt(1), said(2, text("")), said(3, text(LINE))], since=SINCE)
    assert start_line_tasks(found, today=TODAY) == ((), ())


def test_a_naive_since_is_refused() -> None:
    with pytest.raises(ValueError, match="aware"):
        turn_start_text([], since=datetime(2026, 11, 5, 12))


# --- the transcript tail (cycle 18b) ---


def test_the_tail_drops_a_cut_first_line(tmp_path: Path) -> None:
    from memjoin.core.start_line import tail_entries

    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in [prompt(1), said(2, text(LINE))]))
    assert tail_entries(path) == [prompt(1), said(2, text(LINE))]
    size = len(json.dumps(said(2, text(LINE)))) + 1
    assert tail_entries(path, max_bytes=size + 5, limit=size + 5) == [said(2, text(LINE))]


def test_a_long_turn_is_followed_back_to_its_start_line(tmp_path: Path) -> None:
    """Wave 2, A3.5 (seen live 2026-11-11): over 2 MiB after the first text pushed the turn's
    opener out of the tail, so the task was never created."""
    from memjoin.core.start_line import TAIL_BYTES, tail_entries

    big = {**result(4), "pad": "x" * 100_000}
    turn = [prompt(1), said(2, text(LINE), tool()), *[big] * 30, said(5, text("Done."))]
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in turn))
    assert path.stat().st_size > TAIL_BYTES
    entries = tail_entries(path)
    assert turn_start_text(entries, since=datetime(2026, 11, 5, 12, tzinfo=UTC)) == LINE


def test_a_long_turn_without_a_start_line_never_takes_an_older_turns(
    tmp_path: Path,
) -> None:
    from memjoin.core.start_line import tail_entries

    older = [prompt(1), said(2, text(LINE))]  # an older turn's start line, far back
    big = {**result(4), "pad": "x" * 100_000}
    newer = [prompt(3, "now something else"), said(3, text("ok"), tool()), *[big] * 30]
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in [*older, *[big] * 30, *newer]))
    entries = tail_entries(path)
    assert turn_start_text(entries, since=datetime(2026, 11, 5, 12, tzinfo=UTC)) != LINE


def test_a_long_turn_with_no_task_start_anywhere_gives_nothing(tmp_path: Path) -> None:
    from memjoin.core.start_line import tail_entries

    big = {**result(4), "pad": "x" * 100_000}
    path = tmp_path / "t.jsonl"
    turn = [prompt(1), said(2, text("ok"), tool()), *[big] * 30]
    path.write_text("".join(json.dumps(e) + "\n" for e in turn))
    assert tail_entries(path) == []


def test_the_cheap_opener_look() -> None:
    from memjoin.core.start_line import _may_open_a_turn

    def line(entry: dict[str, Any]) -> bytes:
        return json.dumps(entry).encode() + b"\n"

    assert _may_open_a_turn(line(prompt(1)))
    assert _may_open_a_turn(line(prompt(1, 'the word "type":"tool_result" in a prompt')))
    assert not _may_open_a_turn(line(result(1)))
    for flag in ("isMeta", "isSidechain", "isCompactSummary"):
        assert not _may_open_a_turn(line({**prompt(1), flag: True}))
    tool_output = said(2, text('{"type": "user"} in a file'))  # escaped inside a string
    assert not _may_open_a_turn(line(tool_output))


def test_the_tail_skips_bad_lines_and_a_missing_file(tmp_path: Path) -> None:
    from memjoin.core.start_line import tail_entries

    path = tmp_path / "t.jsonl"
    good = [prompt(1), said(2, text(LINE))]
    path.write_bytes(b"\xff\n{\n" + b"".join(json.dumps(e).encode() + b"\n" for e in good))
    assert tail_entries(path) == good
    assert tail_entries(tmp_path / "missing.jsonl") == []


# --- read-only lookups before the start line (2026-11-16, seen live in s77) ---

TOOL_SEARCH = "ToolSearch"
LIST_TASKS = "mcp__plugin_tasks_tasks__list_tasks"
RECALL = "mcp__plugin_memjoin_memjoin__recall"
LEARNER = "mcp__plugin_memjoin_memjoin__get_learner_context"


def test_the_lookups_the_tasks_plugin_asks_for_pass() -> None:
    """s77: `tasks` tells Claude to look the to-do up first, so the start line came after a
    ToolSearch and a list_tasks, and the task was never created."""
    entries = [
        prompt(1),
        said(2, tool(TOOL_SEARCH)),
        result(3),
        said(4, tool(LIST_TASKS)),
        result(5),
        said(6, {"type": "thinking", "thinking": "plan"}),
        said(7, text(f"{LINE}\nPoint 1.")),
    ]
    assert turn_start_text(entries, since=SINCE) == f"{LINE}\nPoint 1."


@pytest.mark.parametrize("name", [TOOL_SEARCH, LIST_TASKS, RECALL, LEARNER])
def test_each_lookup_passes(name: str) -> None:
    entries = [prompt(1), said(2, tool(name)), result(3), said(4, text(LINE))]
    assert turn_start_text(entries, since=SINCE) == LINE


def test_a_lookup_and_the_text_in_one_line() -> None:
    entries = [prompt(1), said(2, tool(RECALL), text(LINE))]
    assert turn_start_text(entries, since=SINCE) == LINE


def test_the_same_lookup_twice_passes() -> None:
    entries = [prompt(1), said(2, tool(LIST_TASKS)), result(3), said(4, tool(LIST_TASKS))]
    entries += [result(5), said(6, text(LINE))]
    assert turn_start_text(entries, since=SINCE) == LINE


@pytest.mark.parametrize("order", [(TOOL_SEARCH, "Bash"), ("Bash", LIST_TASKS)])
def test_a_working_tool_ends_the_look_wherever_it_is(order: tuple[str, str]) -> None:
    first, second = order
    entries = [prompt(1), said(2, tool(first)), result(3), said(4, tool(second)), result(5)]
    assert turn_start_text([*entries, said(6, text(LINE))], since=SINCE) is None


@pytest.mark.parametrize(
    "name",
    [
        "mcp__plugin_tasks_tasks__add_task",
        "mcp__plugin_tasks_tasks__next",
        "mcp__plugin_memjoin_memjoin__remember",
        "mcp__plugin_other_x__list_tasks",
        "list_tasks",
        "toolsearch",
        "TOOLSEARCH",
        "ToolSearch ",
        "mcp__plugin_tasks_tasks__list_tasks_x",
    ],
)
def test_only_the_exact_lookup_names_pass(name: str) -> None:
    entries = [prompt(1), said(2, tool(name)), result(3), said(4, text(LINE))]
    assert turn_start_text(entries, since=SINCE) is None


@pytest.mark.parametrize("name", [None, 7, ["ToolSearch"], {}])
def test_a_tool_use_without_a_name_ends_the_look(name: object) -> None:
    block: dict[str, Any] = {"type": "tool_use", "id": "toolu_1", "input": {}}
    if name is not None:
        block["name"] = name
    entries = [prompt(1), said(2, block), result(3), said(4, text(LINE))]
    assert turn_start_text(entries, since=SINCE) is None


def test_lookups_alone_find_no_text() -> None:
    entries = [prompt(1), said(2, tool(TOOL_SEARCH)), result(3), said(4, tool(LIST_TASKS))]
    assert turn_start_text([*entries, result(5)], since=SINCE) is None


def test_a_text_before_a_lookup_stays_the_first() -> None:
    entries = [prompt(1), said(2, text("Plan.")), said(3, tool(LIST_TASKS)), result(4)]
    assert turn_start_text([*entries, said(5, text(LINE))], since=SINCE) == "Plan."


def test_after_a_lookup_the_time_guard_still_holds() -> None:
    entries = [prompt(1), said(2, tool(LIST_TASKS)), result(3), said(4, text(LINE))]
    later = datetime(2026, 11, 5, 12, 0, 30, tzinfo=UTC)
    assert turn_start_text(entries, since=later) is None


def test_the_tail_reads_only_a_file_holding_a_start(tmp_path: Path) -> None:
    from memjoin.core.start_line import tail_entries

    assert tail_entries(tmp_path) == []  # a directory
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(prompt(1)) + "\n" + json.dumps(said(2, text("plain"))) + "\n")
    assert tail_entries(path) == []  # no `task+`: nothing parsed


# --- task lines in any text of a turn (plan 0012, cycle B) ---

TWO = 'memjoin: task done · task+ "Cycle 2" feature 30m'
THREE = 'memjoin: task done · task+ "Cycle 3" feature 30m'
END = "Done.\nmemjoin: task done"


def when(second: int) -> datetime:
    return datetime(2026, 11, 5, 12, 0, second, tzinfo=UTC)


def chain() -> list[dict[str, Any]]:
    return [
        prompt(1),
        said(2, text(f"{LINE}\nOn it.")),
        said(3, tool()),
        result(4),
        said(5, text(f"{TWO}\nGoing on.")),
        said(6, tool()),
        result(7),
        said(8, text(THREE)),
        said(9, tool()),
        result(10),
        said(11, text(END)),
    ]


def test_the_mid_turn_lines_of_a_chain() -> None:
    lines = turn_task_lines(chain(), since=SINCE, last=END)
    assert lines == [(when(5), TWO), (when(8), THREE)]


def test_a_first_text_after_a_working_tool_is_a_mid_turn_line() -> None:
    line = 'memjoin: task+ "A" feature 10m'
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(f"{line}\nok"))]
    assert turn_task_lines(entries, since=SINCE) == [(when(4), line)]


def test_a_start_line_after_a_lookup_and_a_later_mid_turn_line() -> None:
    entries = [
        prompt(1),
        said(2, tool("ToolSearch")),
        result(2),
        said(3, text(LINE)),
        said(4, tool()),
        result(5),
        said(6, text(f"{TWO}\nnext")),
    ]
    assert turn_start_text(entries, since=SINCE) == LINE
    assert turn_task_lines(entries, since=SINCE) == [(when(6), TWO)]


def test_the_start_line_alone_is_no_mid_turn_line() -> None:
    assert turn_task_lines([prompt(1), said(2, text(LINE))], since=SINCE, last=LINE) == []
    assert turn_task_lines([prompt(1), said(2, text(LINE))], since=SINCE) == []


def test_the_start_lines_text_again_later_is_a_mid_turn_line() -> None:
    """Excluded by position, not text: two identical lines at two instants are two tasks."""
    entries = [prompt(1), said(2, text(LINE)), said(3, tool()), result(4), said(5, text(LINE))]
    assert turn_task_lines(entries, since=SINCE, last="All done.") == [(when(5), LINE)]


X = 'memjoin: task+ "X" feature 10m'


@pytest.mark.parametrize(
    ("last", "found"),
    [
        (X, []),  # the reply's last line: the Stop applies it
        (f"  {X}  \r\n", []),  # the payload compared stripped
        (f"Summary first.\n\n{X}", []),  # a final message of two text blocks
        ("Something else.", [(when(4), X)]),  # the transcript's last text isn't the reply's
        (None, [(when(4), X)]),  # no last-line path: applied once, mid-turn
    ],
)
def test_a_single_line_last_text_is_the_replys_last_line(
    last: str | None, found: list[tuple[datetime, str]]
) -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(X))]
    assert turn_task_lines(entries, since=SINCE, last=last) == found


def test_a_last_text_of_several_lines_keeps_its_first_line() -> None:
    reply = f"{TWO}\nmore\nmemjoin: task done"
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(reply))]
    assert turn_task_lines(entries, since=SINCE, last=reply) == [(when(4), TWO)]


def test_only_the_turns_last_text_can_be_the_replys_last_line() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(X)), said(5, text("ok"))]
    assert turn_task_lines(entries, since=SINCE, last=X) == [(when(4), X)]


def test_a_fenced_marker_is_no_task_line() -> None:
    fenced = f"```\n{TWO}\n```"
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(fenced))]
    assert turn_task_lines(entries, since=SINCE) == []


def test_skipped_lines_hold_no_task_line() -> None:
    synthetic = {"role": "assistant", "model": "<synthetic>", "content": [text(TWO)]}
    stamped = said(6, text(TWO))
    del stamped["timestamp"]
    entries = [
        prompt(1),
        said(2, tool()),
        result(3),
        said(4, text(TWO), isSidechain=True),
        said(5, message=synthetic),
        stamped,
    ]
    assert turn_task_lines(entries, since=SINCE) == []
    early = [prompt(1), said(2, tool()), result(3), said(4, text(TWO))]
    assert turn_task_lines(early, since=when(10)) == []


def test_the_first_non_blank_line_and_the_last_count_not_one_between() -> None:
    entries = [
        prompt(1),
        said(2, tool()),
        result(3),
        said(4, text(f"\n  \n{TWO}\nok")),
        said(5, text(f"Cycle 3 next.\n{THREE}")),
        said(6, text(f"Before.\n{X}\nafter")),
    ]
    assert turn_task_lines(entries, since=SINCE) == [(when(4), TWO), (when(5), THREE)]


def test_a_text_without_a_marker_is_no_task_line() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text("Going on with cycle 2."))]
    assert turn_task_lines(entries, since=SINCE) == []


def test_a_tail_with_no_opener_has_no_task_lines() -> None:
    assert turn_task_lines([said(2, tool()), result(3), said(4, text(TWO))], since=SINCE) == []


def test_a_notification_opens_a_turn_for_mid_turn_lines_too() -> None:
    note = prompt(5, "<task-notification>…</task-notification>", origin={"kind": "task"})
    entries = [
        prompt(1),
        said(2, tool()),
        result(3),
        said(4, text(TWO)),
        note,
        said(6, tool()),
        result(7),
        said(8, text(THREE)),
    ]
    assert turn_task_lines(entries, since=SINCE) == [(when(8), THREE)]


def test_several_text_blocks_in_one_line_each_count() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(TWO), text(THREE))]
    assert turn_task_lines(entries, since=SINCE) == [(when(4), TWO), (when(4), THREE)]


def test_a_naive_since_is_refused_for_mid_turn_lines() -> None:
    with pytest.raises(ValueError, match="aware"):
        turn_task_lines([], since=datetime(2026, 11, 5, 12))


def test_line_items_keeps_ends_and_starts_in_order() -> None:
    items, ignored = line_items(TWO, today=TODAY)
    assert items == (TaskChange(None, "done"), TaskStart("Cycle 2", "feature", 30))
    assert ignored == ()


def test_line_items_ignores_mode_wait_and_what_doesnt_parse() -> None:
    items, ignored = line_items(f"{TWO} · mode build · wait 30m · bogus thing", today=TODAY)
    assert len(items) == 2
    assert ignored == ("mode", "wait", "bogus")


@pytest.mark.parametrize("value", [f"    {TWO}", "Going on.", "", None, f"ok\n{TWO}"])
def test_line_items_finds_nothing_off_the_first_line(value: str | None) -> None:
    assert line_items(value, today=TODAY) == ((), ())


def test_the_tail_reads_a_file_whose_only_task_line_is_an_end(tmp_path: Path) -> None:
    """R4: a turn whose only mid-turn line is an end, with no `task+` anywhere."""
    from memjoin.core.start_line import tail_entries

    entries = [prompt(1), said(2, tool()), result(3), said(4, text("memjoin: task done\nok"))]
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    assert tail_entries(path) == entries
    path.write_text(json.dumps(prompt(1)) + "\n" + json.dumps(said(2, text("memjoin: mode"))))
    assert len(tail_entries(path)) == 2  # `memjoin:` alone is enough to parse


def test_a_long_turn_is_followed_back_for_an_end_line(tmp_path: Path) -> None:
    from memjoin.core.start_line import TAIL_BYTES, tail_entries

    big = {**result(4), "pad": "x" * 100_000}
    turn = [prompt(1), said(2, tool()), *[big] * 30, said(5, text("memjoin: task done\nok"))]
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in turn))
    assert path.stat().st_size > TAIL_BYTES
    found = turn_task_lines(tail_entries(path), since=SINCE)
    assert found == [(when(5), "memjoin: task done")]


# --- the word before the rename (D-046) no longer counts (2026-12-12) ---

OLD_LINE = LINE.replace("memjoin:", "memlayer:", 1)


def test_a_start_line_in_the_old_word_no_longer_counts() -> None:
    assert start_line_tasks(OLD_LINE, today=TODAY) == start_line_tasks("Done.", today=TODAY)
    assert start_line_tasks(LINE, today=TODAY)[0] == (TaskStart("CSV export", "feature", 45),)


def test_a_mid_turn_line_in_the_old_word_no_longer_counts() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(f"{OLD_LINE}\nok"))]
    assert turn_task_lines(entries, since=SINCE) == []


def test_the_tail_skips_a_turn_marked_only_by_the_old_word(tmp_path: Path) -> None:
    from memjoin.core.start_line import tail_entries

    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in [prompt(1), said(2, text(OLD_LINE))]))
    assert tail_entries(path) == []
    path.write_text("".join(json.dumps(e) + "\n" for e in [prompt(1), said(2, text(LINE))]))
    assert tail_entries(path) == [prompt(1), said(2, text(LINE))]


@pytest.mark.parametrize("name", ["recall", "get_learner_context"])
def test_a_tool_under_the_old_plugin_name_is_work(name: str) -> None:
    entries = [prompt(1), said(2, tool(f"mcp__plugin_memlayer_memlayer__{name}")), result(2)]
    entries.append(said(3, text(LINE)))
    assert turn_start_text(entries, since=SINCE) is None


# --- the start line's own text and the reply's last line (2026-12-14) ---


def test_the_start_line_that_is_also_the_replys_last_line() -> None:
    single = [prompt(0), said(1, text(LINE))]
    assert turn_start_lines(single, since=SINCE, last=f"Done.\n{LINE}\n") == [(LINE, True)]
    assert turn_start_lines(single, since=SINCE, last="Done.") == [(LINE, False)]
    assert turn_start_lines(single, since=SINCE) == [(LINE, False)]
    two_lines = [prompt(0), said(1, text(f"{LINE}\nOn it."))]
    assert turn_start_lines(two_lines, since=SINCE, last="On it.") == [(LINE, False)]
    then_more = [prompt(0), said(1, text(LINE)), said(2, tool()), result(3), said(4, text(LINE))]
    assert turn_start_lines(then_more, since=SINCE, last=LINE) == [(LINE, False)]
    assert turn_start_lines([prompt(0), said(1, tool())], since=SINCE, last=LINE) == []


def test_an_id_less_continue_is_no_task_segment() -> None:
    assert line_items("memjoin: task continue", today=TODAY) == ((), ("task",))
    items, _ = line_items("memjoin: task t3 continue · task t2 pause", today=TODAY)
    assert items == (TaskChange(3, "continue"), TaskChange(2, "pause"))


# --- the last line of a text (2026-12-15, the time audit: 23 tasks were lost because Claude
# closed a mid-turn text with the line instead of opening it) ---


def mid(*values: str) -> list[dict[str, Any]]:
    """A turn whose texts all come after a working tool use, from second 4 on."""
    texts = [said(4 + n, text(value)) for n, value in enumerate(values)]
    return [prompt(1), said(2, tool()), result(3), *texts]


def test_a_mid_turn_texts_last_line_counts() -> None:
    entries = mid(f"Cycle 1 is pushed.\n\n{TWO}", "more")
    assert turn_task_lines(entries, since=SINCE, last="more") == [(when(4), TWO)]


def test_a_texts_first_and_last_line_both_count_in_order() -> None:
    entries = mid(f"{TWO}\nQuick one.\n{THREE}", "more")
    assert turn_task_lines(entries, since=SINCE) == [(when(4), TWO), (when(4), THREE)]


def test_a_one_line_text_counts_once() -> None:
    assert turn_task_lines(mid(TWO, "more"), since=SINCE) == [(when(4), TWO)]


@pytest.mark.parametrize(
    "value",
    [f"For example:\n```\n{TWO}\n```", f"For example:\n```\n{TWO}", f"For example:\n\n    {TWO}"],
)
def test_a_last_line_in_code_is_no_task_line(value: str) -> None:
    assert turn_task_lines(mid(value, "more"), since=SINCE) == []


def test_a_several_line_last_texts_last_line_is_the_stops() -> None:
    reply = f"All pushed.\n{TWO}"
    assert turn_task_lines(mid(reply), since=SINCE, last=reply) == []
    assert turn_task_lines(mid(reply), since=SINCE, last="Another text.") == [(when(4), TWO)]
    assert turn_task_lines(mid(reply), since=SINCE, last=None) == [(when(4), TWO)]


def test_the_start_texts_last_line_is_a_start_line() -> None:
    entries = [prompt(1), said(2, text(f"I'll build it.\n{LINE}")), said(3, tool()), result(4)]
    assert turn_start_lines(entries, since=SINCE) == [(LINE, False)]
    assert turn_task_lines(entries, since=SINCE) == []


def test_the_start_texts_first_and_last_line() -> None:
    entries = [prompt(1), said(2, text(f"{LINE}\nOn it.\n{X}")), said(3, tool()), result(4)]
    assert turn_start_lines(entries, since=SINCE) == [(LINE, False), (X, False)]


def test_a_start_text_that_is_the_whole_reply() -> None:
    """One line: the Stop applies its changes, its starts count at the prompt. Several lines:
    the last one is the Stop's alone, a start made after the work."""
    one = [prompt(1), said(2, text(LINE))]
    assert turn_start_lines(one, since=SINCE, last=LINE) == [(LINE, True)]
    reply = f"Here is the plan.\n{LINE}"
    several = [prompt(1), said(2, text(reply))]
    assert turn_start_lines(several, since=SINCE, last=reply) == []


# --- a reply's last text not yet in the transcript when the Stop hook runs (2026-12-15) ---

STOPPED = when(50)
REPORT = "memjoin: task done\nAll fixed.\nThe report follows."


def test_an_unwritten_last_text_is_read_from_the_stops_payload() -> None:
    cut = [prompt(1), said(2, tool()), result(3)]
    found = turn_task_lines(cut, since=SINCE, last=REPORT, stopped=STOPPED)
    assert found == [(STOPPED, "memjoin: task done")]
    assert turn_start_lines(cut, since=SINCE, last=REPORT, stopped=STOPPED) == []


def test_a_written_last_text_is_read_once_at_its_own_time() -> None:
    found = turn_task_lines(mid(REPORT), since=SINCE, last=f"{REPORT}\n", stopped=STOPPED)
    assert found == [(when(4), "memjoin: task done")]


def test_an_unwritten_only_text_is_the_start_text() -> None:
    reply = f"{LINE}\nThe answer."
    cut = [prompt(1)]
    assert turn_start_lines(cut, since=SINCE, last=reply, stopped=STOPPED) == [(LINE, False)]
    assert turn_task_lines(cut, since=SINCE, last=reply, stopped=STOPPED) == []


@pytest.mark.parametrize("written", [(REPORT,), (REPORT, "In short: done."), ("In short: done.",)])
def test_a_payload_of_two_texts_is_not_read_twice(written: tuple[str, ...]) -> None:
    last = f"{REPORT}\n\nIn short: done."
    found = turn_task_lines(mid(*written), since=SINCE, last=last, stopped=STOPPED)
    assert [line for _, line in found] == ["memjoin: task done"] * (REPORT in written)


def test_a_payload_repeating_an_earlier_reply_adds_nothing() -> None:
    earlier = [prompt(1), said(2, text(REPORT))]
    entries = [*earlier, prompt(5), said(6, tool()), result(7)]
    assert turn_task_lines(entries, since=when(5), last=REPORT, stopped=STOPPED) == []


def test_no_unwritten_text_without_an_opener_or_the_stops_instant() -> None:
    assert turn_task_lines([result(3)], since=SINCE, last=REPORT, stopped=STOPPED) == []
    cut = [prompt(1), said(2, tool()), result(3)]
    assert turn_task_lines(cut, since=SINCE, last=REPORT) == []


def test_the_tail_is_parsed_for_a_line_only_the_payload_holds(tmp_path: Path) -> None:
    from memjoin.core.start_line import tail_entries

    path = tmp_path / "t.jsonl"
    cut = [prompt(1), said(2, tool()), result(3)]
    path.write_text("".join(json.dumps(e) + "\n" for e in cut))
    assert tail_entries(path) == []
    assert tail_entries(path, last=REPORT) == cut
    assert tail_entries(path, last="All done.") == []
    assert tail_entries(path, last="All done.\nmemjoin: task done") == []  # the Stop's alone


def test_two_equal_lines_in_one_text_are_two_lines() -> None:
    entries = mid("memjoin: task done\n\nmemjoin: task done", "\n\nmemjoin: task done\n", "more")
    found = turn_task_lines(entries, since=SINCE)
    assert [at_ for at_, _ in found] == [when(4), when(4), when(5)]


def test_a_last_line_the_stop_cant_read_is_read_here() -> None:
    """Two texts, joined in the payload: the first one's open fence hides the second's line
    from the Stop, so it isn't the Stop's."""
    entries = mid("For example:\n```\nx = 1", "All pushed.\nmemjoin: task done")
    last = "For example:\n```\nx = 1\n\nAll pushed.\nmemjoin: task done"
    assert turn_task_lines(entries, since=SINCE, last=last) == [(when(5), "memjoin: task done")]


def test_a_first_line_counts_when_a_fence_hides_the_last() -> None:
    entries = mid(f"{TWO}\n~~~\n{THREE}", f"Ok.\n\n\t{THREE}", "more")
    assert turn_task_lines(entries, since=SINCE) == [(when(4), TWO)]


def test_a_first_line_is_never_taken_for_the_stops_last_line() -> None:
    """A fence left open by the earlier text closes in the last one, so only the Stop, reading
    both joined, sees its last line as a marker: the first line still counts here."""
    entries = mid("```\nx = 1", f"{TWO}\n```\n{THREE}")
    last = f"```\nx = 1\n\n{TWO}\n```\n{THREE}"
    assert turn_task_lines(entries, since=SINCE, last=last) == [(when(5), TWO)]
