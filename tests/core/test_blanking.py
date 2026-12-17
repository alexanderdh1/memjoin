import json
from pathlib import Path

import pytest

from memjoin.core import blanking
from memjoin.core.blanking import BLANK, blank_lines, blank_text

B = BLANK.encode()


def jl(*entries: object) -> bytes:
    return b"".join(json.dumps(e).encode() + b"\n" for e in entries)


def test_blank_by_line_keeps_the_count_and_other_bytes() -> None:
    data = jl({"uuid": "a", "t": "x"}, {"uuid": "b", "t": "secret"}, {"uuid": "c"})
    out, changed = blank_text(data, lines=[1])
    assert changed == (1,)
    assert out.split(b"\n")[1] == B
    assert out.split(b"\n")[0] == data.split(b"\n")[0]
    assert out.count(b"\n") == data.count(b"\n")


def test_first_and_last_lines() -> None:
    data = jl({"a": 1}, {"b": 2}, {"c": 3})
    out, changed = blank_text(data, lines=[0, 2])
    assert changed == (0, 2)
    assert out == B + b"\n" + json.dumps({"b": 2}).encode() + b"\n" + B + b"\n"


def test_crlf_lines_keep_their_ending() -> None:
    data = b'{"a": 1}\r\n{"b": 2}\r\n'
    out, _ = blank_text(data, lines=[0])
    assert out == B + b'\r\n{"b": 2}\r\n'


def test_only_newline_splits_lines() -> None:
    odd = '{"t": "a\u2028b\x0bc\x85d\x0ce"}'.encode()
    data = odd + b"\n" + b'{"t": "secret"}\n'
    out, changed = blank_text(data, lines=[1])
    assert changed == (1,)
    assert out == odd + b"\n" + B + b"\n"


def test_non_utf8_bytes_elsewhere_stay() -> None:
    data = b'{"t": "\xff"}\n{"t": "secret"}\n'
    out, _ = blank_text(data, lines=[1])
    assert out.startswith(b'{"t": "\xff"}\n')


def test_a_partial_last_line_is_untouched_unless_listed() -> None:
    data = b'{"a": 1}\n{"b": 2'
    assert blank_text(data, lines=[0])[0] == B + b'\n{"b": 2'
    assert blank_text(data, lines=[1])[0] == b'{"a": 1}\n' + B


def test_out_of_range_lines_are_ignored() -> None:
    data = jl({"a": 1})
    assert blank_text(data, lines=[5]) == (data, ())


def test_by_entry_uuid_wherever_it_is() -> None:
    data = jl({"uuid": "a"}, {"uuid": "gone", "t": "secret"}, {"uuid": "c"})
    out, changed = blank_text(data, uuids={"gone"})
    assert changed == (1,)
    assert b"secret" not in out


def test_a_nested_uuid_is_not_the_entry() -> None:
    nested = {"uuid": "keep", "message": {"content": [{"uuid": "gone"}]}, "parentUuid": "gone"}
    data = jl(nested, {"uuid": "gone"})
    assert blank_text(data, uuids={"gone"})[1] == (1,)


def test_a_decoy_before_the_entrys_own_uuid_doesnt_hide_it() -> None:
    line = b'{"message": {"content": [{"uuid": "gone"}]}, "uuid": "gone2", "t": "secret"}\n'
    assert blank_text(line, uuids={"gone2"})[1] == (0,)
    assert blank_text(line, uuids={"gone"})[1] == ()  # only the nested one matches


def test_odd_lines_keep_todays_rule() -> None:
    data = b'not json "uuid": "gone"\n\xff\xfe{"uuid": "gone"}\n{"uuid": "gone"}\n'
    out, changed = blank_text(data, uuids={"gone"})
    assert changed == (2,)  # only a line that parses with that top-level uuid
    assert out.split(b"\n")[:2] == data.split(b"\n")[:2]


def test_space_around_the_colon_is_found() -> None:
    data = b'{"uuid" :  "gone", "t": "secret"}\n'
    assert blank_text(data, uuids={"gone"})[1] == (0,)


def test_only_lines_naming_a_forgotten_uuid_are_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave 2, A1.9: every line was tested against every uuid (lines x uuids under the
    transcripts lock); now one scan per line, and a parse only for a candidate."""
    parsed: list[bytes] = []
    real = blanking._entry_uuid

    def counting(body: bytes) -> str | None:
        parsed.append(body)
        return real(body)

    monkeypatch.setattr(blanking, "_entry_uuid", counting)
    data = jl(*({"uuid": f"u{n}", "t": "x"} for n in range(20_000)))
    gone = {f"g{n}" for n in range(5_000)} | {"u7", "u19999"}
    assert blank_text(data, uuids=gone)[1] == (7, 19999)
    assert len(parsed) == 2
    parsed.clear()
    blank_text(data, uuids={f"g{n}" for n in range(5_000)})
    assert parsed == []


def test_already_blank_lines_are_not_reported() -> None:
    data = B + b"\r\n" + b'{"a": 1}'
    out, changed = blank_text(data, lines=[0])
    assert (out, changed) == (data, ())
    assert blank_text(jl({"a": 1}), lines=[0])[1] == (0,)


def test_idempotent() -> None:
    data = jl({"uuid": "x"}, {"uuid": "y"})
    once, _ = blank_text(data, lines=[0], uuids={"y"})
    assert blank_text(once, lines=[0], uuids={"y"}) == (once, ())


def test_blank_lines_rewrites_the_file(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_bytes(jl({"t": "a"}, {"t": "secret"}))
    assert blank_lines(path, lines=[1]) == (1,)
    assert b"secret" not in path.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.jsonl"]
    before = path.stat().st_mtime_ns
    assert blank_lines(path, lines=[1]) == ()
    assert path.stat().st_mtime_ns == before


def test_a_failing_replace_keeps_the_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "s.jsonl"
    data = jl({"t": "secret"})
    path.write_bytes(data)

    def boom(self: Path, target: Path) -> Path:
        raise OSError("disk")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk"):
        blank_lines(path, lines=[0])
    assert path.read_bytes() == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.jsonl"]


def test_a_locked_file_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "s.jsonl"
    path.write_bytes(jl({"t": "secret"}))
    real = Path.replace
    calls = []

    def flaky(self: Path, target: Path) -> Path:
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", flaky)
    monkeypatch.setattr(blanking, "RETRY_S", 0)
    assert blank_lines(path, lines=[0]) == (0,)
    assert len(calls) == 3


def test_a_file_locked_for_good_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "s.jsonl"
    path.write_bytes(jl({"t": "secret"}))

    def locked(self: Path, target: Path) -> Path:
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(blanking, "RETRY_S", 0)
    with pytest.raises(PermissionError):
        blank_lines(path, lines=[0])
