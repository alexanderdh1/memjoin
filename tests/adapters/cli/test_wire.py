"""What a PC and the server say to each other (plan 0015)."""

import io
import json
from dataclasses import fields, replace
from datetime import UTC, datetime
from typing import Any

import pytest

from memjoin.adapters.cli.applying import HookItem, Lines
from memjoin.adapters.cli.recording import Seen
from memjoin.adapters.cli.wire import (
    BadMessage,
    decode_item,
    decode_seen,
    encode_item,
    encode_seen,
    number,
    read_message,
    to_line,
)
from memjoin.core.errors import InvalidOperation
from memjoin.core.sessions import StartSource

AT = datetime(2026, 12, 16, 12, tzinfo=UTC)
FULL = Seen(
    event="Stop",
    ext_id="s1",
    cwd="C:\\code",
    transcript_src="C:\\s1.jsonl",
    user_home="C:\\Users\\example",
    source=StartSource.RESUME,
    model="m",
    hand_back=True,
    message="Done.\nmemjoin: task done",
    reason="exit",
    subagent=True,
)


def over(data: dict[str, Any]) -> dict[str, Any]:
    """As it arrives on the other side."""
    found = read_message(io.BytesIO(to_line(data).encode("ascii")))
    assert found is not None
    return found


def test_a_hook_arrives_as_it_was_seen() -> None:
    empty = Seen("SessionEnd", "s2")
    for field in fields(Seen):  # a new field must be thought of here
        assert field.name in ("event", "ext_id") or getattr(FULL, field.name) != getattr(
            empty, field.name
        )
    for seen in (FULL, empty):
        assert decode_seen(over(encode_seen(seen))) == seen


@pytest.mark.parametrize(
    ("message", "sent"),
    [
        ("a <private>secret</private> b", "a <private/> b"),
        ("a <private>secret\nmemjoin: task done", "a <private/>"),
        ("\ud800 \u2028 æ", "? \u2028 æ"),
        ("", ""),
    ],
)
def test_private_words_never_leave_the_pc(message: str, sent: str) -> None:
    assert over(encode_seen(replace(FULL, message=message)))["message"] == sent


def test_another_versions_hook_is_understood() -> None:
    data = {"event": "Stop", "ext_id": "s1", "source": "teleport", "new": {"a": 1}}
    assert decode_seen(data) == Seen("Stop", "s1")


@pytest.mark.parametrize(
    "wrong",
    [
        {"event": None},
        {"ext_id": ""},
        {"ext_id": 3},
        {"cwd": None},
        {"model": 3},
        {"hand_back": 1},
        {"source": ["resume"]},
    ],
)
def test_a_hook_of_the_wrong_shape_is_refused(wrong: dict[str, Any]) -> None:
    with pytest.raises(InvalidOperation):
        decode_seen({"event": "Stop", "ext_id": "s1", **wrong})


def body(**more: Any) -> dict[str, Any]:
    item = encode_item(
        3,
        1,
        AT,
        {"seen": encode_seen(FULL), "offset_min": -330},
        transcript_to=7,
        lines=Lines(5, ("a", "b \u2028")),
        short=None,
    )
    return over({**item, **more})


def test_an_item_arrives_whole() -> None:
    lines = Lines(5, ("a", "b \u2028"))
    assert decode_item(body()) == HookItem(AT, FULL, -330, 7, lines, None)
    bare = body(transcript_to=None, lines=None, short="missing", more="from later")
    assert decode_item(bare) == HookItem(AT, FULL, -330, None, None, "missing")


@pytest.mark.parametrize(
    "wrong",
    [
        {"at": "noon"},
        {"at": None},
        {"seen": []},
        {"offset_min": None},
        {"offset_min": True},
        {"transcript_to": -1},
        {"transcript_to": "7"},
        {"short": "lost"},
        {"lines": {"first": 0}},
        {"lines": {"first": 0, "lines": [1]}},
        {"lines": {"first": True, "lines": []}},
    ],
)
def test_an_item_of_the_wrong_shape_is_refused(wrong: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"offset|lines|fields|instant"):
        decode_item(body(**wrong))


def test_a_message_is_whole_or_none() -> None:
    assert read_message(io.BytesIO(b"")) is None
    assert read_message(io.BytesIO(b'{"a": 1}')) is None  # the line broke off
    assert read_message(io.BytesIO(b'{"a": 1}\r\n')) == {"a": 1}
    for odd in (b"[]\n", b"hello\n", b"\xff\n", b"\n"):
        with pytest.raises(BadMessage):
            read_message(io.BytesIO(odd))
    assert to_line({"a": "æ\n\u2028"}).isascii()
    assert to_line({"a": "æ\n\u2028"}).count("\n") == 1
    assert json.loads(to_line({"a": "æ\n"})) == {"a": "æ\n"}


@pytest.mark.parametrize("value", [None, "3", True, 3.0])
def test_a_number_is_a_number(value: object) -> None:
    assert number({"n": 3}, "n") == 3
    with pytest.raises(BadMessage):
        number({"n": value}, "n")
