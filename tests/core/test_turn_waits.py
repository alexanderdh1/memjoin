"""Waits inside a turn, read from the transcript copy (slice 5 cycle 7b; owner 2026-11-05):
approval prompts a person answered are pauses; a question dialog counts as the user's turn."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from memjoin.core.active_time import Event, Span, active_intervals, task_seconds
from memjoin.core.sessions import is_hand_back
from memjoin.core.turn_waits import hand_back_times, transcript_waits

DAY = datetime(2026, 11, 5, tzinfo=UTC)


def at(hhmm: str) -> datetime:
    hours, minutes = hhmm.split(":")
    return DAY + timedelta(hours=int(hours), minutes=int(minutes))


def stamp(hhmm: str) -> str:
    return at(hhmm).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def use(tool_id: str, name: str, hhmm: str) -> dict[str, Any]:
    block = {"type": "tool_use", "id": tool_id, "name": name, "input": {}}
    return {"type": "assistant", "timestamp": stamp(hhmm), "message": {"content": [block]}}


def result(tool_id: str, hhmm: str, source: str | None = "config") -> dict[str, Any]:
    entry: dict[str, Any] = {
        "type": "user",
        "timestamp": stamp(hhmm),
        "message": {"content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}]},
    }
    if source is not None:
        entry["permissionDecision"] = {"decision": "accept", "source": source}
    return entry


@pytest.mark.parametrize("source", ["user_temporary", "user_reject", "user_permanent"])
def test_an_approval_a_person_answered_is_a_pause(source: str) -> None:
    lines = [use("a", "Bash", "10:05"), result("a", "10:30", source)]
    assert transcript_waits(lines) == [(at("10:05"), at("10:30"))]


@pytest.mark.parametrize("source", ["config", "hook", None, "something_new"])
def test_an_automatic_or_unknown_decision_is_no_pause(source: str | None) -> None:
    assert transcript_waits([use("a", "Bash", "10:05"), result("a", "10:30", source)]) == []


@pytest.mark.parametrize(
    ("answered", "pause"), [("10:08", None), ("10:15", None), ("10:35", ("10:10", "10:35"))]
)
def test_a_question_dialog_is_the_users_turn(answered: str, pause: tuple[str, str] | None) -> None:
    lines = [use("q", "AskUserQuestion", "10:05"), result("q", answered, None)]
    expected = [] if pause is None else [(at(pause[0]), at(pause[1]))]
    assert transcript_waits(lines) == expected  # up to 10 min in full, else the first 5


def test_broken_lines_are_skipped() -> None:
    lines: list[Any] = [
        result("orphan", "10:30", "user_temporary"),  # no tool use
        {
            "type": "assistant",
            "timestamp": "yesterday",
            "message": {"content": [{"type": "tool_use", "id": "b", "name": "Bash"}]},
        },
        result("b", "10:40", "user_temporary"),  # its tool use had no usable time
        "not a dict",
        {"type": "user", "message": "text"},
        use("c", "Bash", "10:50"),
        result("c", "10:45", "user_temporary"),  # ends before it starts
    ]
    assert transcript_waits(lines) == []


# --- subtracting pauses ---


def ev(kind: str, hhmm: str) -> Event:
    return Event(kind, at(hhmm))


def test_a_pause_inside_claudes_turn_is_subtracted() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:40")]
    pauses = [(at("10:05"), at("10:30"))]
    assert active_intervals(events, pauses) == [
        (at("10:00"), at("10:05")),
        (at("10:30"), at("10:40")),
    ]


def test_the_owners_example() -> None:
    """Claude works 4 min, asks to `git push`, the user approves 25 min later, Claude works
    3 more: 7 min, not 32."""
    events = [ev("prompt", "10:00"), ev("stop", "10:32")]
    waits = transcript_waits([use("p", "Bash", "10:04"), result("p", "10:29", "user_temporary")])
    spans = [Span(1, at("10:00"), at("10:32"))]
    assert task_seconds(spans, {1: events}, pauses={1: waits}) == 7 * 60


def test_without_pauses_nothing_changes() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:40")]
    assert active_intervals(events, []) == active_intervals(events)
    spans = [Span(1, at("10:00"), None)]
    assert task_seconds(spans, {1: events}) == task_seconds(spans, {1: events}, pauses={})


# --- after the case review ---


def entry(kind: str, hhmm: str | int, *blocks: dict[str, Any], **extra: Any) -> dict[str, Any]:
    when = stamp(hhmm) if isinstance(hhmm, str) and "T" not in hhmm else hhmm
    return {"type": kind, "timestamp": when, "message": {"content": list(blocks)}, **extra}


def use_block(tool_id: str, name: str = "Bash") -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": {}}


def result_block(tool_id: str) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}


USER = {"permissionDecision": {"decision": "accept", "source": "user_temporary"}}


@pytest.mark.parametrize("name", ["AskUserQuestion", "ExitPlanMode"])
def test_a_question_tool_wins_over_its_permission_source(name: str) -> None:
    lines = [use("q", name, "10:05"), result("q", "10:08", "user_temporary")]
    assert transcript_waits(lines) == []  # 3 min of thinking counts in full


def test_question_boundaries() -> None:
    edge = DAY + timedelta(hours=10, minutes=15)
    on = [use("q", "AskUserQuestion", "10:05"), entry("user", stamp("10:15"), result_block("q"))]
    assert transcript_waits(on) == []
    above_stamp = (edge + timedelta(seconds=1)).isoformat().replace("+00:00", "Z")
    above = [use("q", "AskUserQuestion", "10:05"), entry("user", above_stamp, result_block("q"))]
    assert transcript_waits(above) == [(at("10:10"), edge + timedelta(seconds=1))]


def test_blocks_count_only_in_their_own_entry_type() -> None:
    lines = [
        entry("user", "10:05", use_block("a")),  # a tool use inside a user line
        entry("user", "10:30", result_block("a"), **USER),
        entry("assistant", "10:31", use_block("b")),
        entry("assistant", "10:50", result_block("b"), **USER),  # a result inside an assistant line
    ]
    assert transcript_waits(lines) == []


def test_parallel_tool_calls_pair_by_id() -> None:
    lines = [
        entry("assistant", "10:05", use_block("a"), use_block("b")),
        entry("user", "10:20", result_block("b"), **USER),
        entry("user", "10:25", result_block("a"), **USER),
    ]
    assert transcript_waits(lines) == [(at("10:05"), at("10:25"))]  # merged


def test_one_decision_for_two_results_is_ambiguous() -> None:
    lines = [
        entry("assistant", "10:05", use_block("a"), use_block("b")),
        entry("user", "10:20", result_block("a"), result_block("b"), **USER),
    ]
    assert transcript_waits(lines) == []


@pytest.mark.parametrize(
    "decision",
    [
        "user_temporary",
        {},
        {"source": 5},
        {"source": None},
        {"source": "User_temporary"},
        {"source": "userland"},
    ],
)
def test_odd_decision_shapes_give_no_pause(decision: object) -> None:
    lines = [
        use("a", "Bash", "10:05"),
        entry("user", "10:30", result_block("a"), permissionDecision=decision),
    ]
    assert transcript_waits(lines) == []


@pytest.mark.parametrize(
    ("when", "pauses"),
    [
        ("2026-11-05T12:30:00+02:00", 1),  # 10:30 UTC
        ("2026-11-05T10:30:00", 0),  # naive
        (1730802600, 0),  # a number
    ],
)
def test_timestamps(when: object, pauses: int) -> None:
    lines = [use("a", "Bash", "10:05"), entry("user", when, result_block("a"), **USER)]  # type: ignore[arg-type]
    assert len(transcript_waits(lines)) == pauses


def test_pauses_come_sorted_and_a_reused_id_pairs_with_its_latest_use() -> None:
    lines = [
        use("a", "Bash", "11:00"),
        result("a", "11:10", "user_temporary"),
        use("b", "Bash", "10:00"),
        result("b", "10:10", "user_temporary"),
        use("c", "Bash", "12:00"),
        use("c", "Bash", "12:20"),
        result("c", "12:30", "user_temporary"),
    ]
    assert transcript_waits(lines) == [
        (at("10:00"), at("10:10")),
        (at("11:00"), at("11:10")),
        (at("12:20"), at("12:30")),
    ]


def test_a_zero_length_wait_is_dropped() -> None:
    assert (
        transcript_waits([use("a", "Bash", "10:05"), result("a", "10:05", "user_temporary")]) == []
    )


def test_a_pause_over_the_users_turn_changes_nothing_there() -> None:
    events = [
        ev("prompt", "10:00"),
        ev("stop", "10:04"),
        ev("prompt", "10:10"),
        ev("stop", "10:12"),
    ]
    assert active_intervals(events, [(at("10:05"), at("10:09"))]) == [
        (at("10:00"), at("10:05")),
        (at("10:09"), at("10:12")),
    ]  # by construction pauses lie inside Claude's turns; the user's-turn gap is cut like any other


def test_unsorted_overlapping_pauses_work() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "11:00")]
    pauses = [(at("10:30"), at("10:40")), (at("10:10"), at("10:35"))]
    assert active_intervals(events, pauses) == [
        (at("10:00"), at("10:10")),
        (at("10:40"), at("11:00")),
    ]


def test_naive_pauses_are_refused() -> None:
    with pytest.raises(ValueError, match="timezone"):
        active_intervals(
            [ev("prompt", "10:00"), ev("stop", "11:00")],
            [(datetime(2026, 11, 5, 10, 10), at("10:20"))],
        )


def test_millisecond_pause_edges_are_used_as_given() -> None:
    events = {1: [ev("prompt", "10:00"), ev("stop", "10:10")]}
    pause = (at("10:02") + timedelta(milliseconds=123), at("10:05") + timedelta(milliseconds=123))
    assert task_seconds([Span(1, at("10:00"), None)], events, pauses={1: [pause]}) == 7 * 60


def test_an_inverted_pause_is_dropped() -> None:
    events = [ev("prompt", "10:00"), ev("stop", "10:10")]
    assert active_intervals(events, [(at("10:08"), at("10:02"))]) == [(at("10:00"), at("10:10"))]


def test_a_result_without_a_string_id_pairs_with_nothing() -> None:
    lines = [
        entry("assistant", "10:05", {"type": "tool_use", "id": "None", "name": "Bash"}),
        entry("user", "10:30", {"type": "tool_result", "content": "ok"}, **USER),
    ]
    assert transcript_waits(lines) == []


# --- hand-backs: Claude's own background work reports back (owner, 2026-12-15) ---

FRAME = "Another Claude session sent a message:\n"
NOTE = "<task-notification>\n<task-id>w1</task-id>"
REPORT = '<agent-message from="a1">\n[Subagent hand-back] done'
PEER = '<cross-session-message from="other">\nhello'


def wrote(content: object, hhmm: str = "10:00", kind: str = "user", **extra: Any) -> dict[str, Any]:
    return {"type": kind, "timestamp": stamp(hhmm), "message": {"content": content}, **extra}


@pytest.mark.parametrize("text", [NOTE, REPORT, FRAME + REPORT, f"\n  {NOTE}"])
def test_a_hand_back_is_found_in_text_and_in_blocks(text: str) -> None:
    blocks = [{"type": "text", "text": text}, {"type": "text", "text": "more"}]
    found = hand_back_times([wrote(text), wrote(blocks, "10:05")])
    assert found == [at("10:00"), at("10:05")]
    assert is_hand_back(text)  # the prompt hook's rule takes every one of these, and peers too


@pytest.mark.parametrize(
    "text", [PEER, FRAME + PEER, f"what does {NOTE} mean?", FRAME + "hi", "go on", ""]
)
def test_other_prompts_are_no_hand_back(text: str) -> None:
    assert hand_back_times([wrote(text), wrote([{"type": "text", "text": text}])]) == []


def test_an_agents_report_is_a_meta_line() -> None:
    assert hand_back_times([wrote(FRAME + REPORT, isMeta=True)]) == [at("10:00")]


def test_only_a_plain_dated_user_line_is_a_hand_back() -> None:
    undated = wrote(NOTE)
    del undated["timestamp"]
    lines = [
        undated,
        wrote(NOTE, timestamp="2026-11-05T10:00:00"),
        wrote(NOTE, isSidechain=True),
        wrote(NOTE, kind="assistant"),
        wrote([{"type": "tool_result", "tool_use_id": "t", "content": NOTE}]),
        wrote([{"type": "text", "text": 7}]),
        {"type": "user", "timestamp": stamp("10:00")},
        "not a line",
    ]
    assert hand_back_times(lines) == []
