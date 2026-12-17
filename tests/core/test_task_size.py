"""A task's size, read from its transcripts (phase 4 cycle 12d)."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from memjoin.core.active_time import Event, Interval
from memjoin.core.task_size import Part, Size, measure

T0 = datetime(2026, 11, 10, 10, tzinfo=UTC)
WHOLE = (T0, T0 + timedelta(minutes=60))
NOTHING = Size(0, 0, 0, 0)
_ids = iter(range(1, 100000))


def moment(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def use(
    name: str = "Read",
    tool_input: Any = None,
    *,
    at: float = 5.0,
    tool_id: Any = "",
    stamp: str | None = None,
    model: str = "claude-example",
    **flags: Any,
) -> dict[str, Any]:
    if tool_id == "":
        tool_id = f"toolu_{next(_ids)}"
    return {
        "type": "assistant",
        "timestamp": stamp or moment(at).isoformat(),
        "message": {
            "model": model,
            "content": [
                {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input or {}}
            ],
        },
        **flags,
    }


def edit(old: str, new: str, path: str = "/w/a.py", **kw: Any) -> dict[str, Any]:
    return use("Edit", {"file_path": path, "old_string": old, "new_string": new}, **kw)


def write(content: str, path: str = "/w/a.py", **kw: Any) -> dict[str, Any]:
    return use("Write", {"file_path": path, "content": content}, **kw)


def of(*entries: Any, windows: tuple[Interval, ...] = (WHOLE,), events: Any = ()) -> Size:
    return measure([Part(list(entries), list(events), windows)])


def test_nothing_measures_nothing() -> None:
    assert of() == NOTHING
    assert measure([]) == NOTHING


# --- which tool uses count ---


def test_the_ends_of_a_window_count_and_outside_does_not() -> None:
    entries = [use(at=at) for at in (-1, 0, 30, 60, 61)]
    assert of(*entries).tool_calls == 3


@pytest.mark.parametrize(
    "stamp",
    [
        "2026-11-10T10:00:00Z",
        "2026-11-10T10:00:00+00:00",
        "2026-11-10T10:00:00.000Z",
        "2026-11-10T11:00:00+01:00",
    ],
)
def test_every_way_of_writing_the_first_instant_counts(stamp: str) -> None:
    assert of(use(stamp=stamp)).tool_calls == 1


def test_just_before_the_first_instant_does_not_count() -> None:
    assert of(use(stamp="2026-11-10T09:59:59.999Z")).tool_calls == 0


def test_a_use_between_two_windows_does_not_count() -> None:
    windows = ((moment(0), moment(10)), (moment(20), moment(30)))
    assert of(use(at=5), use(at=15), use(at=25), windows=windows).tool_calls == 2


def test_overlapping_windows_count_once() -> None:
    windows = ((moment(0), moment(20)), (moment(10), moment(30)))
    events = [Event("prompt", moment(15))]
    size = of(use(at=15), windows=windows, events=events)
    assert (size.tool_calls, size.turns) == (1, 1)


def test_the_same_tool_use_twice_counts_once() -> None:
    line = write("one\ntwo\n", tool_id="toolu_same")
    assert of(line, line) == Size(1, 2, 1, 0)


@pytest.mark.parametrize(
    "flags",
    [
        {"isSidechain": True},
        {"isMeta": True},
        {"isCompactSummary": True},
        {"isApiErrorMessage": True},
        {"model": "<synthetic>"},
    ],
)
def test_lines_that_are_not_this_sessions_work_do_not_count(flags: dict[str, Any]) -> None:
    assert of(write("x\n", **flags)) == NOTHING


def test_a_tool_use_outside_an_assistant_line_does_not_count() -> None:
    quoted = write("x\ny\n")
    quoted["type"] = "user"
    inside_a_result = {
        "type": "user",
        "timestamp": moment(5).isoformat(),
        "message": {"content": [{"type": "tool_result", "content": [quoted["message"]]}]},
    }
    text = {
        "type": "assistant",
        "timestamp": moment(5).isoformat(),
        "message": {"model": "m", "content": [{"type": "text", "text": "Edit file_path"}]},
    }
    assert of(quoted, inside_a_result, text) == NOTHING


@pytest.mark.parametrize(
    "broken",
    [
        "not a mapping",
        7,
        None,
        {"type": "assistant"},
        {"type": "assistant", "timestamp": "nonsense", "message": {"content": []}},
        {"type": "assistant", "timestamp": moment(5).isoformat(), "message": {"content": "x"}},
        {"type": "assistant", "timestamp": moment(5).isoformat(), "message": "x"},
        use(stamp="2026-11-10T10:05:00"),  # no zone
    ],
)
def test_a_broken_line_is_skipped(broken: Any) -> None:
    assert of(broken, use()) == Size(0, 0, 1, 0)


@pytest.mark.parametrize("bad", [{"tool_id": None}, {"tool_id": 7}])
def test_a_tool_use_needs_an_id(bad: dict[str, Any]) -> None:
    assert of(use(**bad)) == NOTHING


def test_a_tool_use_needs_a_name() -> None:
    line = use()
    line["message"]["content"][0]["name"] = 7
    assert of(line) == NOTHING


# --- files ---


@pytest.mark.parametrize("name", ["Read", "Bash", "Grep"])
def test_other_tools_are_only_calls(name: str) -> None:
    assert of(use(name, {"file_path": "/w/a.py", "content": "x\n"})) == Size(0, 0, 1, 0)


def test_files_are_distinct() -> None:
    size = of(edit("a", "b"), write("x\n"), write("y\n", path="/w/b.py"))
    assert size.files == 2


def test_the_same_file_written_differently_is_one_file() -> None:
    size = of(write("x\n", path="C:\\w\\a.py"), write("x\n", path="c:/w/a.py"))
    assert size.files == 1


@pytest.mark.parametrize("path", ["", "   ", 7, True, None])
def test_an_unusable_path_counts_the_call_but_no_file(path: Any) -> None:
    size = of(use("Write", {"file_path": path, "content": "x\n"}))
    assert (size.files, size.tool_calls) == (0, 1)


# --- lines ---


def test_an_edit_counts_what_changed() -> None:
    assert of(edit("a\nb\nc\n", "a\nB\nc\n")).lines == 2


def test_an_edit_that_adds_lines() -> None:
    assert of(edit("a\nb\nc", "a\nb\nnew\nalso new\nc")).lines == 2


def test_an_edit_that_changes_nothing() -> None:
    assert of(edit("a\nb", "a\nb")).lines == 0


def test_line_endings_alone_are_no_change() -> None:
    assert of(edit("a\r\nb\r\n", "a\nb\n")).lines == 0


@pytest.mark.parametrize(("content", "lines"), [("a\nb\nc\n", 3), ("", 0), ("no newline", 1)])
def test_a_write_counts_what_it_wrote(content: str, lines: int) -> None:
    assert of(write(content)).lines == lines


def test_a_multi_edit_sums_its_edits() -> None:
    edits = [
        {"old_string": "a\nb", "new_string": "a\nB"},
        {"old_string": "c", "new_string": "c\nd"},
    ]
    assert of(use("MultiEdit", {"file_path": "/w/a.py", "edits": edits})) == Size(1, 3, 1, 0)


def test_a_notebook_edit() -> None:
    line = use("NotebookEdit", {"notebook_path": "/w/n.ipynb", "new_source": "a\nb\n"})
    assert of(line) == Size(1, 2, 1, 0)


@pytest.mark.parametrize(
    ("name", "tool_input"),
    [
        ("Edit", {"file_path": "/w/a.py", "old_string": None, "new_string": "x"}),
        ("Edit", {"file_path": "/w/a.py", "old_string": "x"}),
        ("Write", {"file_path": "/w/a.py", "content": 7}),
        ("MultiEdit", {"file_path": "/w/a.py", "edits": "x"}),
        ("MultiEdit", {"file_path": "/w/a.py", "edits": ["x", {"old_string": 1}]}),
        ("NotebookEdit", {"notebook_path": "/w/a.py", "new_source": ["a", "b"]}),
    ],
)
def test_bad_input_counts_the_call_and_the_file_but_no_lines(
    name: str, tool_input: dict[str, Any]
) -> None:
    assert of(use(name, tool_input)) == Size(1, 0, 1, 0)


def test_a_tool_input_that_is_no_mapping_is_only_a_call() -> None:
    line = use("Write")
    line["message"]["content"][0]["input"] = "x"
    assert of(line) == Size(0, 0, 1, 0)


# --- a use that failed or was refused (wave 2, A3.11) ---


def result(tool_id: Any, is_error: Any = True, *, at: float = 6.0, **flags: Any) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_id, "content": "x"}
    if is_error is not None:
        block["is_error"] = is_error
    return {
        "type": "user",
        "timestamp": moment(at).isoformat(),
        "message": {"content": [block]},
        **flags,
    }


def tool_id(entry: dict[str, Any]) -> str:
    found: str = entry["message"]["content"][0]["id"]
    return found


ALL_EDITS = [
    edit("a", "b"),
    write("a\nb\n"),
    use("MultiEdit", {"file_path": "/w/a.py", "edits": [{"old_string": "a", "new_string": "b"}]}),
    use("NotebookEdit", {"notebook_path": "/w/n.ipynb", "new_source": "a\n"}),
]


@pytest.mark.parametrize("line", ALL_EDITS, ids=["Edit", "Write", "MultiEdit", "NotebookEdit"])
def test_a_failed_edit_counts_as_a_call_without_file_or_lines(line: dict[str, Any]) -> None:
    assert of(line, result(tool_id(line))) == Size(0, 0, 1, 0)


@pytest.mark.parametrize("is_error", [False, None, "true", 1])
def test_only_a_true_is_error_makes_a_use_fail(is_error: Any) -> None:
    line = edit("a", "b")
    assert of(line, result(tool_id(line), is_error)) == Size(1, 2, 1, 0)


def test_a_file_edited_once_failed_once_ok_counts_the_ok_one() -> None:
    bad, good = edit("a\nb\nc", "x"), edit("a", "b")
    assert of(bad, result(tool_id(bad)), good) == Size(1, 2, 2, 0)


def test_a_failed_use_spends_no_diff_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("memjoin.core.task_size.MAX_TOTAL_PAIRS", 4)
    bad, good = edit("a", "b"), edit("c\nd", "c\ne")  # 1 pair, then 4
    # diffed (2 lines) only if the failed edit spent nothing; else old + new (4 lines)
    assert of(bad, result(tool_id(bad)), good).lines == 2


def test_a_failed_use_still_counts_once() -> None:
    line = edit("a", "b")
    assert of(line, line, result(tool_id(line))) == Size(0, 0, 1, 0)


def test_a_result_in_another_part_does_not_apply() -> None:
    line = edit("a", "b")
    parts = [Part([line], [], (WHOLE,)), Part([result(tool_id(line))], [], (WHOLE,))]
    assert measure(parts) == Size(1, 2, 1, 0)


@pytest.mark.parametrize(
    "flags", [{"isSidechain": True}, {"isMeta": True}], ids=["sidechain", "meta"]
)
def test_a_failed_result_counts_wherever_it_sits(flags: dict[str, Any]) -> None:
    line = edit("a", "b")
    late = result(tool_id(line), at=120.0, **flags)  # outside the window, on a skipped line
    assert of(line, late) == Size(0, 0, 1, 0)


def test_a_result_for_an_unknown_use_changes_nothing() -> None:
    assert of(edit("a", "b"), result("toolu_unknown")) == Size(1, 2, 1, 0)


@pytest.mark.parametrize(
    "content",
    [
        "x",
        None,
        ["x", 7],
        [{"type": "tool_result", "tool_use_id": 7, "is_error": True}],
        [{"type": "tool_result", "tool_use_id": ["a"], "is_error": True}],
    ],
)
def test_a_malformed_result_is_ignored(content: Any) -> None:
    broken = {"type": "user", "timestamp": moment(6).isoformat(), "message": {"content": content}}
    assert of(edit("a", "b"), broken, {"type": "user"}, {"type": "user", "message": 3}) == Size(
        1, 2, 1, 0
    )


# --- the bound: this runs inside the Stop hook ---


def lines_of(count: int) -> str:
    return "\n".join(f"line {n}" for n in range(count))


def test_an_oversized_edit_is_counted_without_a_diff(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kw: Any) -> Any:
        raise AssertionError("no diff past the bound")

    monkeypatch.setattr("memjoin.core.task_size.SequenceMatcher", refuse)
    text = lines_of(1001)
    assert of(edit(text, text)).lines == 2002


def test_an_edit_on_the_bound_is_diffed() -> None:
    text = lines_of(1000)
    assert of(edit(text, text)).lines == 0


def test_the_budget_is_shared_by_all_the_edits() -> None:
    """Three edits of 810,000 pairs: the third doesn't fit in 2,000,000."""
    text = lines_of(900)
    assert of(edit(text, text), edit(text, text), edit(text, text)).lines == 1800


def test_the_budget_is_shared_across_sessions() -> None:
    text = lines_of(900)
    parts = [Part([edit(text, text)], [], (WHOLE,)) for _ in range(3)]
    assert measure(parts).lines == 1800


# --- turns ---


def test_the_prompts_inside_the_windows_are_the_turns() -> None:
    events = [
        Event("prompt", moment(-1)),
        Event("prompt", moment(0)),  # the prompt that started the task
        Event("stop", moment(5)),
        Event("prompt", moment(10)),
        Event("prompt", moment(61)),
    ]
    assert of(events=events).turns == 2


# --- several sessions ---


def test_sessions_add_up_and_a_file_in_both_counts_once() -> None:
    first = Part([write("a\n")], [Event("prompt", moment(1))], (WHOLE,))
    second = Part(
        [write("b\nc\n"), write("d\n", path="/w/b.py")], [Event("prompt", moment(2))], (WHOLE,)
    )
    assert measure([first, second]) == Size(2, 4, 3, 2)
