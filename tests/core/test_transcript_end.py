"""A transcript as it was at one moment: the readers stop there (plan 0015, slice 2b)."""

import errno
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.db import is_temporary
from memjoin.core.errors import NotYet
from memjoin.core.start_line import INTERRUPT, tail_entries, turn_over_after
from memjoin.core.transcript_end import TranscriptBehind, Upto, end_after, read_tail

NOW = datetime(2026, 12, 15, 12, tzinfo=UTC)


def stamp(minute: int) -> str:
    return (NOW + timedelta(minutes=minute)).isoformat().replace("+00:00", "Z")


def user(text: str, minute: int) -> dict[str, Any]:
    return {"type": "user", "timestamp": stamp(minute), "message": {"content": text}}


def reply(text: str, minute: int, stop: str | None = None) -> dict[str, Any]:
    content = [{"type": "text", "text": text}]
    message = {"role": "assistant", "stop_reason": stop, "content": content}
    return {"type": "assistant", "timestamp": stamp(minute), "message": message}


def write(path: Path, *entries: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8", newline="")
    return path


@pytest.mark.parametrize(
    ("data", "lines", "end"),
    [
        (b"", 0, 0),
        (b"a\nbb\nccc\n", 0, 0),
        (b"a\nbb\nccc\n", 1, 2),
        (b"a\nbb\nccc\n", 3, 9),
        (b"a\nbb", 1, 2),  # the last line is still being written
        (b"a\r\nb\r\n", 1, 3),
        (b"\xef\xbb\xbfa\nb\n", 1, 5),
        ("a\rb\u2028c\nd\n".encode(), 1, 8),  # only \n ends a line
    ],
)
def test_the_end_after_some_lines(tmp_path: Path, data: bytes, lines: int, end: int) -> None:
    path = tmp_path / "t.jsonl"
    path.write_bytes(data)
    assert end_after(path, lines) == end


def test_the_end_is_found_across_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("memjoin.core.transcript_end._CHUNK", 3)
    path = tmp_path / "t.jsonl"
    path.write_bytes(b"a\nbbbbbbb\n\ncc\n")
    assert [end_after(path, n) for n in range(5)] == [0, 2, 10, 11, 14]


def test_missing_lines_are_told_and_may_still_come(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    assert end_after(path, 0) == 0  # no file needed to read nothing
    for have in (0, 2):
        if have:
            path.write_bytes(b"a\nb\nc")
        with pytest.raises(TranscriptBehind) as caught:
            end_after(path, 3)
        assert (caught.value.have, caught.value.want) == (have, 3)
        assert is_temporary(caught.value)
    with pytest.raises(ValueError, match="at least 0"):
        end_after(path, -1)


def test_the_tail_is_counted_from_the_end(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_bytes(b"0123456789")
    assert read_tail(Upto(path, 6), 4) == (b"2345", 6)
    assert read_tail(Upto(path, 6), 99) == (b"012345", 6)
    assert read_tail(Upto(path, 0), 4) == (b"", 0)
    assert read_tail(Upto(path), 4) == (b"6789", 10)


def refuse(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The file is there, and may not be read."""

    def denied(self: Path, *args: object, **kwargs: object) -> None:
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(Path, "open", denied)
    monkeypatch.setattr(Path, "is_file", lambda self: False)  # what Python says then


def test_a_file_that_cant_be_read_is_not_an_empty_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(tmp_path / "t.jsonl", user("hi", 0))
    refuse(path, monkeypatch)
    for read in (
        lambda end: read_tail(Upto(path, end), 9),
        lambda end: turn_over_after(path, NOW, end=end),
        lambda end: tail_entries(path, end=end),
    ):
        assert not read(None)  # this machine's own hook: as before
        with pytest.raises(PermissionError):
            read(5)


def test_a_file_that_vanished_or_shrank_is_told(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    with pytest.raises(NotYet, match="gone"):
        read_tail(Upto(path, 5), 9)
    path.write_bytes(b"abc")
    with pytest.raises(NotYet, match="shorter"):
        read_tail(Upto(path, 5), 9)


def test_an_interrupt_after_the_end_is_not_seen(tmp_path: Path) -> None:
    path = write(tmp_path / "t.jsonl", user("go", 0), user(INTERRUPT + "]", 1), user("x", 2))
    assert turn_over_after(path, NOW, end=end_after(path, 1)) is False
    assert turn_over_after(path, NOW, end=end_after(path, 2)) is True
    assert turn_over_after(path, NOW, end=0) is False


def test_task_lines_after_the_end_are_not_seen(tmp_path: Path) -> None:
    first, second = reply("memjoin: task done", 1), reply("memjoin: task done", 3)
    path = write(tmp_path / "t.jsonl", user("go", 0), first, user("on", 2), second)
    assert tail_entries(path, end=end_after(path, 2)) == [user("go", 0), first]
    assert len(tail_entries(path)) == 4


def test_a_long_turn_is_followed_back_from_the_end(tmp_path: Path) -> None:
    filler = [reply("x" * 200, 2) for _ in range(20)]
    start = reply('memjoin: task+ "A" feature 20m', 1)
    path = write(tmp_path / "t.jsonl", user("go", 0), start, *filler, user("next", 9))
    found = tail_entries(path, max_bytes=500, limit=10**6, end=end_after(path, 22))
    assert start in found
    assert user("next", 9) not in found
