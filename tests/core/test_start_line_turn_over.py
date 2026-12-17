"""`turn_over_after`: whether a turn whose prompt came at `since` is over though no Stop came
(an Esc, or the end of a reply), read from the transcript's tail (owner, 2026-12-02)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.start_line import INTERRUPT_TAIL, turn_over_after

SINCE = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)


def stamp(seconds: float) -> str:
    return (SINCE + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def prompt(seconds: float = 0) -> dict[str, Any]:
    return {"type": "user", "timestamp": stamp(seconds), "message": {"content": "add a CSV export"}}


def reply(seconds: float, stop_reason: str | None, **flags: Any) -> dict[str, Any]:
    return {
        "type": "assistant",
        "timestamp": stamp(seconds),
        "message": {
            "role": "assistant",
            "model": "m",
            "stop_reason": stop_reason,
            "content": [{"type": "text", "text": "done"}],
        },
        **flags,
    }


def tool_round(seconds: float) -> list[dict[str, Any]]:
    use = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
    return [
        {
            "type": "assistant",
            "timestamp": stamp(seconds),
            "message": {"role": "assistant", "stop_reason": "tool_use", "content": [use]},
        },
        {
            "type": "user",
            "timestamp": stamp(seconds + 1),
            "message": {"content": [{"type": "tool_result", "tool_use_id": "t1"}]},
        },
    ]


def interrupt(seconds: float) -> dict[str, Any]:
    text = [{"type": "text", "text": "[Request interrupted by user]"}]
    return {"type": "user", "timestamp": stamp(seconds), "message": {"content": text}}


def write(path: Path, lines: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return path


def test_a_missing_file_or_a_folder_is_unknown(tmp_path: Path) -> None:
    assert turn_over_after(tmp_path / "none.jsonl", SINCE) is None
    assert turn_over_after(tmp_path, SINCE) is None


def test_a_turn_still_using_tools_is_not_over(tmp_path: Path) -> None:
    lines = [prompt(), reply(1, "tool_use"), *tool_round(2), *tool_round(5)]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is False


@pytest.mark.parametrize("reason", ["end_turn", "stop_sequence"])
def test_the_end_of_a_reply_after_the_prompt_is_over(tmp_path: Path, reason: str) -> None:
    lines = [prompt(), *tool_round(1), reply(5, reason)]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is True


@pytest.mark.parametrize(("seconds", "over"), [(0.9, False), (1, True)])
def test_only_a_later_second_than_the_prompts_counts(
    tmp_path: Path, seconds: float, over: bool
) -> None:
    lines = [prompt(), reply(seconds, "end_turn")]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is over


def test_the_previous_turns_end_does_not_count(tmp_path: Path) -> None:
    lines = [prompt(-60), reply(-50, "end_turn"), prompt(), *tool_round(1)]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is False


def test_an_esc_after_the_prompt_is_over(tmp_path: Path) -> None:
    lines = [prompt(), *tool_round(1), interrupt(5)]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is True


@pytest.mark.parametrize("flag", ["isSidechain", "isMeta", "isCompactSummary"])
def test_a_flagged_reply_end_does_not_count(tmp_path: Path, flag: str) -> None:
    lines = [prompt(), *tool_round(1), reply(5, "end_turn", **{flag: True})]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is False


def test_a_reply_end_pushed_out_of_the_tail_does_not_count(tmp_path: Path) -> None:
    big = tool_round(10)
    big[1]["message"]["content"][0]["content"] = "x" * INTERRUPT_TAIL
    lines = [prompt(), reply(5, "end_turn"), *big]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is False


def test_refusal_and_a_synthetic_end_count(tmp_path: Path) -> None:
    synthetic = reply(5, "stop_sequence")
    synthetic["message"]["model"] = "<synthetic>"
    for end in (reply(5, "refusal"), synthetic):
        assert turn_over_after(write(tmp_path / "t.jsonl", [prompt(), end]), SINCE) is True


@pytest.mark.parametrize("reason", [None, "tool_use", "max_tokens"])
def test_other_stop_reasons_are_not_an_end(tmp_path: Path, reason: str | None) -> None:
    lines = [prompt(), reply(5, reason)]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is False


@pytest.mark.parametrize("stamp_value", [None, "soon", 5])
def test_an_end_without_a_usable_time_does_not_count(tmp_path: Path, stamp_value: object) -> None:
    end = reply(5, "end_turn")
    end["timestamp"] = stamp_value
    assert turn_over_after(write(tmp_path / "t.jsonl", [prompt(), end]), SINCE) is False


def test_the_words_inside_a_tool_result_are_not_an_end(tmp_path: Path) -> None:
    lines = [prompt(), *tool_round(1)]
    lines[-1]["message"]["content"][0]["content"] = '"stop_reason": "end_turn" [Request interrupted'
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is False


def test_a_line_cut_at_the_start_of_the_tail_is_skipped(tmp_path: Path) -> None:
    big = prompt()
    big["message"]["content"] = "x" * INTERRUPT_TAIL  # the tail begins inside this line
    lines = [big, reply(5, "end_turn")]
    assert turn_over_after(write(tmp_path / "t.jsonl", lines), SINCE) is True
