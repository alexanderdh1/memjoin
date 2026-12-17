"""A transcript's way from the PC to the server's copy: the same text as a copy made there."""

import json
import random
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.blanking import BLANK, blank_lines
from memjoin.core.errors import InvalidOperation
from memjoin.core.transcript_end import TranscriptBehind, end_after
from memjoin.core.transcript_lines import Known, Source, append, known, last_written
from memjoin.core.transcripts import copy_transcript, redact_line


def entry(uuid: str | None = None, text: str = "hi", **more: object) -> bytes:
    return json.dumps({**({"uuid": uuid} if uuid else {}), "text": text, **more}).encode()


def source(tmp_path: Path, data: bytes) -> Source:
    path = tmp_path / "live.jsonl"
    path.write_bytes(data)
    return Source(path)


def test_a_size_says_which_lines_were_complete(tmp_path: Path) -> None:
    data = b'{"a": 1}\n{"b": 2}\r\n{"c": 3}\n'
    found = source(tmp_path, data)
    # the end of a line's text counts: its newline may have come a moment later
    sizes = {0: 0, 7: 0, 8: 1, 9: 1, 17: 1, 18: 2, 19: 2, 26: 2, 27: 3, 28: 3, 99: 3}
    assert {size: found.count(size) for size in sizes} == sizes
    assert found.cleaned(1, 9) == ['{"b": 2}', '{"c": 3}']
    assert found.cleaned(1, 2) == ['{"b": 2}']
    assert found.cleaned(3, 9) == []
    assert source(tmp_path, b"no object\n").count(9) == 0
    assert source(tmp_path, b"no object\n").count(10) == 1


@pytest.mark.parametrize(("tail", "lines"), [(b'{"c": 3}', 2), (b'{"c": ', 1), (b"3", 1), (b"", 1)])
def test_a_last_line_without_its_newline(tmp_path: Path, tail: bytes, lines: int) -> None:
    assert source(tmp_path, b'{"a": 1}\n' + tail).count(99) == lines


@pytest.mark.parametrize("name", ["none.jsonl", "."])
def test_what_is_no_file_is_missing(tmp_path: Path, name: str) -> None:
    with pytest.raises(FileNotFoundError):
        Source(tmp_path / name)


ODD = [
    b'{"uuid": "u%d", "text": "plain"}',
    b'{"uuid": "u%d", "text": "a <private>secret</private> b"}',
    b'{"uuid": "u%d", "<private>secret</private>": 1, "<private>secret too</private>": 2}',
    b'{"uuid": "u%d", "text": "<private>secret <private>x</private> secret</private>\\nafter"}',
    b'{"uuid": "u%d", "text": "opened <private>secret to the end"}',
    b'{"type": "api-request-blob", "uuid": "u%d", "body": "secret"}',
    b'{"uuid": "u%d", "text": "lone \\ud800 surrogate", "n": 1e999}',
    b"not json %d <private>secret</private>",
    b'{"uuid": "u%d", "text": "bad \xff\xfe bytes \xe2\x80\xa8 line"}',
    b"  %d",
]


@pytest.mark.parametrize("seed", range(20))
def test_lines_in_any_pieces_give_the_copy(tmp_path: Path, seed: int) -> None:
    rnd = random.Random(seed)
    data, sizes = b"", [0]
    for number in range(rnd.randrange(1, 40)):
        line = rnd.choice(ODD) % number if rnd.random() < 0.95 else b""
        data += line + rnd.choice([b"\n", b"\n", b"\r\n"])
        sizes.append(len(data))
    if rnd.random() < 0.5:
        data += rnd.choice([b'{"uuid": "last"}', b'{"half": '])
        sizes.append(len(data))
    blank = {rnd.randrange(40) for _ in range(rnd.choice([0, 3]))}
    uuids = {f"u{rnd.randrange(40)}" for _ in range(rnd.choice([0, 3]))}
    live, copies, there = tmp_path / "live", tmp_path / "copies", tmp_path / "server" / "s.jsonl"
    live.write_bytes(data)
    copy_transcript(live, copies, "s", blank=blank, blank_uuids=uuids)
    file, size = Source(live), 0
    for size in sorted({*rnd.sample(sizes, min(4, len(sizes))), len(data)}):
        here = known(there)
        assert file.matches(here)
        first = max(0, here.lines - rnd.choice([0, 2]))  # an answer was lost: sent again
        to = file.count(size)
        sent = file.cleaned(first, to)
        assert "secret" not in "".join(sent)
        append(there, first, sent, blank=blank, blank_uuids=uuids)
        assert end_after(there, to) == there.stat().st_size  # where the item stops reading
    assert there.read_bytes() == (copies / "s.jsonl").read_bytes()


@pytest.mark.parametrize("line", ODD)
def test_cleaning_twice_is_cleaning_once(line: bytes) -> None:
    once = redact_line((line % 1).decode("utf-8", errors="replace"))
    assert redact_line(once) == once


def test_the_newest_entry_is_named_past_forgotten_lines(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    assert known(path) == Known(0)
    path.write_bytes(b"\n".join([entry("a"), entry("b"), entry(), entry("c")]) + b"\nhalf")
    assert known(path) == Known(4, 3, "c")
    blank_lines(path, uuids={"c"})
    assert known(path) == Known(4, 1, "b")
    path.write_bytes(entry("a") + b"\n" + entry(text="x" * 1_100_000) + b"\n")
    assert known(path) == Known(2)  # too far back to look


def test_only_the_same_file_goes_on(tmp_path: Path) -> None:
    file = source(tmp_path, b"\n".join([entry("a"), entry("b"), b""]))
    for here in (Known(0), Known(2), Known(2, 1, "b"), Known(2, 0, "a"), Known(1, 0, "a")):
        assert file.matches(here)
    for other in (Known(3), Known(3, 0, "a"), Known(2, 1, "a"), Known(2, 0, "b")):
        assert not file.matches(other)


def test_a_gap_stores_nothing_and_half_a_line_goes(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    append(path, 0, ["a", "b"])
    with path.open("ab") as handle:
        handle.write(b'{"crashed')
    with pytest.raises(TranscriptBehind) as caught:
        append(path, 3, ["d"])
    assert (caught.value.have, caught.value.want) == (2, 3)
    assert append(path, 1, ["b", "c"]) == 3
    assert path.read_bytes() == b"a\nb\nc\n"


@pytest.mark.parametrize(("first", "line"), [(0, 'a\n{"b": 1}'), (-1, "a")])
def test_what_is_no_line_is_refused(tmp_path: Path, first: int, line: str) -> None:
    with pytest.raises(InvalidOperation):
        append(tmp_path / "s.jsonl", first, [line])
    assert not (tmp_path / "s.jsonl").exists()


def test_an_empty_file_is_a_copy_too(tmp_path: Path) -> None:
    assert append(tmp_path / "t" / "s.jsonl", 0, []) == 0
    assert (tmp_path / "t" / "s.jsonl").read_bytes() == b""


def test_when_the_newest_line_was_written(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    assert last_written(path) is None
    old = entry(timestamp="2026-12-15T10:00:00Z")
    new = entry(timestamp="2026-12-15T13:00:00.5+01:00")
    path.write_bytes(b"\n".join([old, new, entry(timestamp="soon"), BLANK.encode(), b"[]", b""]))
    assert last_written(path) == datetime(2026, 12, 15, 12, 0, 0, 500_000, tzinfo=UTC)
    path.write_bytes(BLANK.encode() + b"\n")
    assert last_written(path) is None
