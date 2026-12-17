"""An interrupted turn's start line (owner, 2026-11-27; the s85 finding): an Esc ends a turn
with no Stop, so its start line is read at the next Stop. Pure part: which turns an Esc ended,
and their start texts."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.start_line import interrupted_start_texts, tail_entries

T0 = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
ESC = "[Request interrupted by user]"
ESC_TOOL = "[Request interrupted by user for tool use]"
LINE_A = 'memjoin: task+ "CSV export" feature 45m'
LINE_B = 'memjoin: task+ "Plot labels" bugfix 20m'
Entry = dict[str, Any]


def t(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def stamp(seconds: float) -> str:
    return t(seconds).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def prompt(seconds: float, content: object = "add a CSV export") -> Entry:
    return {"type": "user", "timestamp": stamp(seconds), "message": {"content": content}}


def said(seconds: float, *blocks: Entry) -> Entry:
    message = {"role": "assistant", "model": "m", "content": list(blocks)}
    return {"type": "assistant", "timestamp": stamp(seconds), "message": message}


def text(value: str) -> Entry:
    return {"type": "text", "text": value}


def tool(name: str = "Bash", tool_id: str = "b") -> Entry:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": {}}


def result(seconds: float, tool_id: str = "b", **extra: Any) -> Entry:
    block = {"type": "tool_result", "tool_use_id": tool_id, **extra}
    return {"type": "user", "timestamp": stamp(seconds), "message": {"content": [block]}}


def esc(seconds: float, value: str = ESC) -> Entry:
    return prompt(seconds, [text(value)])


def esc_turn(start: float, line: str = LINE_A) -> list[Entry]:
    """A turn whose start line came first, then work, then the Esc."""
    return [
        prompt(start),
        said(start + 1, text(f"{line}\nOn it.")),
        said(start + 2, tool()),
        result(start + 3),
        esc(start + 4),
    ]


def found(
    entries: Sequence[object], since: float = 0, until: float = 600
) -> list[tuple[datetime, str]]:
    return interrupted_start_texts(entries, since=t(since), until=t(until))


def test_a_turn_an_esc_ended_gives_its_start_text() -> None:
    entries = [*esc_turn(10), prompt(20, "no, the other file"), said(21, text("ok"))]
    assert found(entries, since=10, until=20) == [(t(11), f"{LINE_A}\nOn it.")]


def test_its_own_text_and_time_not_a_fixed_one() -> None:
    entries = [*esc_turn(100, LINE_B), prompt(130), said(131, text(LINE_A))]
    assert found(entries, since=100, until=130) == [(t(101), f"{LINE_B}\nOn it.")]


def test_the_esc_during_a_tool_use() -> None:
    entries = [
        prompt(10),
        said(11, text(LINE_A)),
        said(12, tool()),
        result(13, is_error=True, content="The user doesn't want to proceed"),
        esc(13, ESC_TOOL),
        prompt(20),
    ]
    assert found(entries, since=10, until=20) == [(t(11), LINE_A)]


def test_the_esc_inside_a_tool_result_line() -> None:
    """Seen once: the interrupt text shares the tool result's line, which opens no turn."""
    esc_in_result = result(13)
    esc_in_result["message"]["content"].append(text(f"{ESC}\n"))
    entries = [prompt(10), said(11, text(LINE_B)), said(12, tool()), esc_in_result, prompt(20)]
    assert found(entries, since=10, until=20) == [(t(11), LINE_B)]


def test_a_turn_with_no_esc_gives_nothing() -> None:
    """Two prompts without a Stop and no interrupt line: a typed prompt mid-turn, a killed
    terminal. Never guessed."""
    entries = [prompt(10), said(11, text(LINE_A)), prompt(20), said(21, text("ok"))]
    assert found(entries, since=10, until=20) == []


def test_two_escs_give_both_in_order() -> None:
    entries = [*esc_turn(10, LINE_A), *esc_turn(20, LINE_B), prompt(30)]
    assert found(entries, since=10, until=30) == [
        (t(11), f"{LINE_A}\nOn it."),
        (t(21), f"{LINE_B}\nOn it."),
    ]


def test_a_text_after_working_tool_use_is_no_start() -> None:
    entries = [prompt(10), said(11, tool()), result(12), said(13, text(LINE_A)), esc(14)]
    assert found([*entries, prompt(20)], since=10, until=20) == []


def test_a_lookup_before_the_text_still_lets_it_start() -> None:
    entries = [prompt(10), said(11, tool("ToolSearch")), result(12), said(13, text(LINE_A))]
    assert found([*entries, esc(14), prompt(20)], since=10, until=20) == [(t(13), LINE_A)]


def test_nothing_before_since() -> None:
    """A turn before the previous Stop (an Esc during a subagent, say) never comes back."""
    entries = [*esc_turn(10), prompt(20)]
    assert found(entries, since=12, until=20) == []


def test_nothing_from_until_on() -> None:
    """The current turn's prompt time: a text in that second or later is not caught up."""
    entries = [*esc_turn(10), prompt(20)]
    assert found(entries, since=10, until=11) == []
    assert found(entries, since=10, until=11.5) == [(t(11), f"{LINE_A}\nOn it.")]


def test_since_in_the_texts_second() -> None:
    entries = [prompt(10.4), said(10.5, text(LINE_A)), esc(14), prompt(20)]
    assert found(entries, since=10, until=20) == [(t(10.5), LINE_A)]


def test_a_window_that_starts_mid_turn_finds_nothing() -> None:
    entries = [said(11, text(LINE_A)), said(12, tool()), result(13), esc(14), prompt(20)]
    assert found(entries, since=10, until=20) == []


def test_a_mid_turn_hand_back_splits_the_turn_and_its_start_is_lost() -> None:
    """Accepted gap: a background agent's report opens a section in the transcript; the Esc
    then ends the section after it, not the one holding the start line."""
    entries = [
        prompt(10),
        said(11, text(LINE_A)),
        said(12, tool()),
        prompt(13, "<task-notification>done</task-notification>"),
        said(14, text("Noted.")),
        esc(15),
        prompt(20),
    ]
    assert [value for _, value in found(entries, since=10, until=20)] == ["Noted."]


def test_only_a_line_that_starts_with_the_interrupt_counts() -> None:
    entries = [
        prompt(10),
        said(11, text(LINE_A)),
        prompt(15, f"see {ESC} in the log"),
        prompt(20),
    ]
    assert found(entries, since=10, until=20) == []


def test_a_turn_with_no_text_gives_nothing() -> None:
    entries = [prompt(10), said(11, tool()), result(12), esc(13), prompt(20)]
    assert found(entries, since=10, until=20) == []


def test_odd_lines_are_skipped() -> None:
    entries: list[object] = [None, 7, "x", {"type": "user"}, *esc_turn(10), prompt(20)]
    assert interrupted_start_texts(entries, since=t(10), until=t(20)) == [
        (t(11), f"{LINE_A}\nOn it.")
    ]


@pytest.mark.parametrize("which", ["since", "until"])
def test_naive_bounds_are_refused(which: str) -> None:
    naive = datetime(2026, 11, 5, 12)
    bounds = {"since": t(0), "until": t(60), which: naive}
    with pytest.raises(ValueError, match="timezone-aware"):
        interrupted_start_texts([], **bounds)


# --- the tail reaches back to the interrupted turn ---


def write(path: Path, entries: list[Entry]) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


def long_esc_turn(start: float, lines: int) -> list[Entry]:
    """A turn that worked a long time (big tool output) before the Esc: its start line lies far
    back from the current turn's opener."""
    out = [prompt(start), said(start + 1, text(f"{LINE_A}\nOn it."))]
    for n in range(lines):
        output = result(start + 3, f"x{n}", content="y" * 900)
        out += [said(start + 2, tool(tool_id=f"x{n}")), output]
    return [*out, esc(start + 4)]


CURRENT = [prompt(20, "go on"), said(21, text("ok"))]


def test_the_tail_reaches_back_to_the_interrupted_turn(tmp_path: Path) -> None:
    path = write(tmp_path / "t.jsonl", [*long_esc_turn(10, 40), *CURRENT])
    short = tail_entries(path, max_bytes=8_000, limit=1_000_000)
    assert found(short, since=10, until=20) == []  # the current turn's opener stops it
    reached = tail_entries(path, max_bytes=8_000, limit=1_000_000, reach=t(10))
    assert found(reached, since=10, until=20) == [(t(11), f"{LINE_A}\nOn it.")]


def test_the_reach_finds_a_start_line_even_when_the_tail_has_no_marker(tmp_path: Path) -> None:
    path = write(tmp_path / "t.jsonl", [*long_esc_turn(10, 40), *CURRENT])
    assert tail_entries(path, max_bytes=8_000, limit=1_000_000) == []  # no marker in the tail
    reached = tail_entries(path, max_bytes=8_000, limit=1_000_000, reach=t(10))
    assert found(reached, since=10, until=20) == [(t(11), f"{LINE_A}\nOn it.")]


def test_the_reach_stops_at_the_limit(tmp_path: Path) -> None:
    path = write(tmp_path / "t.jsonl", [*long_esc_turn(10, 40), *CURRENT])
    reached = tail_entries(path, max_bytes=8_000, limit=16_000, reach=t(10))
    assert found(reached, since=10, until=20) == []  # lost, never guessed


def test_the_reach_needs_no_widening_when_the_tail_holds_it(tmp_path: Path) -> None:
    path = write(tmp_path / "t.jsonl", [*esc_turn(10), prompt(20), said(21, text("ok"))])
    reached = tail_entries(path, reach=t(10))
    assert found(reached, since=10, until=20) == [(t(11), f"{LINE_A}\nOn it.")]
