"""Transcript copies: private text never reaches the data dir; a good copy is never lost."""

import json
import os
import sqlite3
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.errors import RecordNotFound
from memjoin.core.migrate import load_migrations, migrate
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.transcript_reader import read_transcript
from memjoin.core.transcripts import CopyResult, copy_transcript, redact, redact_line, redact_part

SECRET = "my landlord is called Sam"
P = "<private/>"


def msg(text: str, role: str = "user") -> str:
    return json.dumps(
        {"type": role, "message": {"role": role, "content": [{"type": "text", "text": text}]}}
    )


def write(path: Path, lines: list[str], *, end: str = "\n") -> Path:
    path.write_text("\n".join(lines) + end if lines else "", encoding="utf-8", newline="")
    return path


def all_text(directory: Path) -> str:
    return "".join(
        p.read_text(encoding="utf-8", errors="replace") for p in directory.rglob("*") if p.is_file()
    )


# --- redact (one string) ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a <private>x</private> b", f"a {P} b"),
        ("<private>x</private> and <private>y</private>", f"{P} and {P}"),
        ("a <private>line1\nline2</private> b", f"a {P} b"),
        ("a <PRIVATE>x</Private> b", f"a {P} b"),
        ("a <private>x and the rest", f"a {P}"),
        ("no tags here", "no tags here"),
        ("a </private> b", "a </private> b"),
    ],
)
def test_redact(text: str, expected: str) -> None:
    assert redact(text) == expected


def test_an_unclosed_nested_tag_hides_to_the_end_of_its_string() -> None:
    assert redact("a <private><private>x</private> y") == f"a {P}"


def test_redacting_twice_changes_nothing() -> None:
    once = redact(f"a <private>{SECRET}</private> b")
    assert redact(once) == once


# --- lines ---


def redacted(value: object) -> dict[str, object]:
    out = json.loads(redact_line(json.dumps(value)))
    assert isinstance(out, dict)
    return out


@pytest.mark.parametrize(
    "opening", ["a <private>secret", "<private><private>x", "<private>a<private>b</private>c"]
)
def test_an_unclosed_tag_stops_at_the_end_of_its_value(opening: str) -> None:
    out = redacted({"first": opening, "later": "plain", "list": ["also plain", {"k": "too"}]})
    assert out["later"] == "plain"
    assert out["list"] == ["also plain", {"k": "too"}]


def test_an_unclosed_tag_stops_at_the_end_of_a_list_item() -> None:
    assert redacted({"items": ["<private>x", "plain"]})["items"] == [P, "plain"]


def test_a_closing_tag_in_a_later_string_is_plain_text() -> None:
    """The accepted cost (owner, 2026-11-09): text before a later closing tag is saved."""
    out = redacted({"first": "<private>x", "second": "y</private> z"})
    assert out == {"first": P, "second": "y</private> z"}


def test_a_span_across_text_blocks_of_one_message_hides_only_the_first() -> None:
    content = [{"type": "text", "text": "<private>x"}, {"type": "text", "text": "y</private>"}]
    out = redacted({"message": {"content": content}})
    assert out["message"] == {
        "content": [{"type": "text", "text": P}, {"type": "text", "text": "y</private>"}]
    }


def test_keys_after_an_unclosed_value_survive() -> None:
    out = redacted({"message": "see <private>", "type": "user", "origin": {"kind": "human"}})
    assert out == {"message": f"see {P}", "type": "user", "origin": {"kind": "human"}}


def test_an_unclosed_tag_in_a_key_stops_at_the_end_of_that_key() -> None:
    out = redacted({f"<private>{SECRET}": 1, "n": "", "after": "plain"})
    assert out == {P: 1, "n": "", "after": "plain"}


@pytest.mark.parametrize(
    "value",
    [
        {"a": f"<private>{SECRET}</private>", "b": "see <private>"},
        {"b": "see <private>", "a": f"<private>{SECRET}</private>"},
    ],
)
def test_a_closed_span_stays_hidden_beside_an_unclosed_mention(value: dict[str, str]) -> None:
    out = redacted(value)
    assert out == {"a": P, "b": f"see {P}"}


def test_an_unclosed_tag_in_a_line_that_is_not_json_hides_the_rest() -> None:
    assert redact_line(f"not json <private>{SECRET}") == f"not json {P}"


def test_line_redacts_values_and_keys_everywhere() -> None:
    line = json.dumps(
        {
            "type": "user",
            "message": {
                "content": [
                    {"type": "text", "text": f"hi <private>{SECRET}</private> there"},
                    {"type": "tool_use", "input": {"note": f"<private>{SECRET}</private>"}},
                    {"type": "tool_result", "content": f"echo <private>{SECRET}</private>"},
                ]
            },
            f"<private>{SECRET}</private>": 1,
            "n": 3,
            "ok": True,
        }
    )
    out = redact_line(line)
    assert SECRET not in out
    parsed = json.loads(out)
    assert parsed["message"]["content"][0]["text"] == f"hi {P} there"
    assert parsed["message"]["content"][2]["content"] == f"echo {P}"
    assert (parsed["n"], parsed["ok"], parsed["type"]) == (3, True, "user")
    assert P in parsed


def test_escaped_tags_are_found_after_parsing() -> None:
    line = '{"text": "\\u003cprivate\\u003e' + SECRET + '\\u003c/private\\u003e"}'
    assert SECRET not in redact_line(line)


def test_non_json_line_is_redacted_as_text() -> None:
    assert redact_line(f"not json <private>{SECRET}</private>") == f"not json {P}"


# --- copy ---


@pytest.fixture
def src(tmp_path: Path) -> Path:
    return tmp_path / "src.jsonl"


@pytest.fixture
def dest_dir(tmp_path: Path) -> Path:
    return tmp_path / "data" / "transcripts"


def test_copy_redacts_and_leaves_no_raw_text(src: Path, dest_dir: Path) -> None:
    write(src, [msg("hello"), msg(f"<private>{SECRET}</private>"), msg("bye", "assistant")])
    result = copy_transcript(src, dest_dir, "abc-123")
    assert result == CopyResult("copied", 3)
    dest = dest_dir / "abc-123.jsonl"
    lines = dest.read_text(encoding="utf-8").split("\n")
    assert lines[-1] == ""  # ends with a newline
    assert len(lines[:-1]) == 3
    assert SECRET not in all_text(dest_dir)
    assert b"\r\n" not in dest.read_bytes()
    assert [p.name for p in dest_dir.iterdir()] == ["abc-123.jsonl"]


# --- deep nesting (wave 2, A2.6) ---


def deep(depth: int, inside: str = "1") -> str:
    return "[" * depth + inside + "]" * depth


def test_a_deeply_nested_line_is_copied_as_text(src: Path, dest_dir: Path) -> None:
    """One `[` x 100,000 line raised RecursionError, so the session was never copied."""
    line = deep(100_000)
    write(src, [msg("hello"), line, msg("bye", "assistant")])
    assert copy_transcript(src, dest_dir, "a") == CopyResult("copied", 3)
    copied = (dest_dir / "a.jsonl").read_text(encoding="utf-8").split("\n")
    assert copied[:3] == [msg("hello"), line, msg("bye", "assistant")]


def test_a_deep_line_is_still_redacted_as_text(src: Path, dest_dir: Path) -> None:
    line = (
        deep(100_000, json.dumps(f"<private>{SECRET}</private>")) + f" <private>{SECRET}</private>"
    )
    write(src, [line])
    copy_transcript(src, dest_dir, "a")
    assert SECRET not in all_text(dest_dir)


def test_a_deep_partial_last_line_is_dropped(src: Path, dest_dir: Path) -> None:
    write(src, [msg("hello"), deep(100_000)[:-5]], end="")
    assert copy_transcript(src, dest_dir, "a") == CopyResult("copied", 1)


@pytest.mark.parametrize("depth", [900, 950, 990, 2_000])
def test_nesting_near_the_limit_never_crashes(depth: int) -> None:
    line = deep(depth, json.dumps(f"<private>{SECRET}</private>"))
    assert SECRET not in redact_line(line)


def test_moderate_nesting_is_still_json() -> None:
    line = deep(500, json.dumps(f"x <private>{SECRET}</private>"))
    out = redact_line(line)
    assert json.loads(out) is not None
    assert SECRET not in out


def human(text: str, entry_id: str = "") -> str:
    return json.dumps(
        {
            "uuid": entry_id,
            "type": "user",
            "origin": {"kind": "human"},
            "message": {"role": "user", "content": text},
        }
    )


def test_an_open_tag_leaves_later_lines_alone(src: Path, dest_dir: Path) -> None:
    write(src, [msg(f"<private>{SECRET}"), human("the next message")])
    copy_transcript(src, dest_dir, "a")
    lines = (dest_dir / "a.jsonl").read_text(encoding="utf-8").splitlines()
    assert SECRET not in lines[0]
    assert json.loads(lines[1]) == json.loads(human("the next message"))


def test_a_mention_in_a_tool_result_leaves_the_session_readable(src: Path, dest_dir: Path) -> None:
    """The real shape: a file that mentions `<private>` once, read by a tool."""
    tool_result = json.dumps(
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "content": "only `<private>` is redacted"}],
            },
            "uuid": "after-the-mention",
            "isSidechain": False,
        }
    )
    write(src, [human("first"), tool_result, human("second"), msg("reply", "assistant")])
    copy_transcript(src, dest_dir, "a")
    reading = read_transcript(dest_dir / "a.jsonl")
    assert [(line.line, line.role, line.text) for line in reading.lines] == [
        (0, "user", "first"),
        (2, "user", "second"),
        (3, "assistant", "reply"),
    ]
    assert reading.skipped == {"user:not_human": 1}  # the tool result, and no line unrecognised


def test_rebuilding_a_blanked_copy_restores_it_and_keeps_forgotten_lines(
    src: Path, dest_dir: Path
) -> None:
    lines = [human("keep"), human("forgotten by number"), human("forgotten by uuid", "gone")]
    write(src, lines)
    dest_dir.mkdir(parents=True)
    (dest_dir / "a.jsonl").write_text(
        "".join(json.dumps({P: P}) + "\n" for _ in lines), encoding="utf-8"
    )
    assert copy_transcript(src, dest_dir, "a", blank={1}, blank_uuids={"gone"}).lines == 3
    text = (dest_dir / "a.jsonl").read_text(encoding="utf-8")
    assert "keep" in text
    assert "forgotten by number" not in text
    assert "forgotten by uuid" not in text


def test_copy_grows_and_equal_length_replaces(src: Path, dest_dir: Path) -> None:
    write(src, [msg("1"), msg("2"), msg("3")])
    copy_transcript(src, dest_dir, "a")
    write(src, [msg(str(i)) for i in range(5)])
    assert copy_transcript(src, dest_dir, "a") == CopyResult("copied", 5)
    write(src, [msg(str(i * 2)) for i in range(5)])
    assert copy_transcript(src, dest_dir, "a") == CopyResult("copied", 5)
    assert '"8"' in (dest_dir / "a.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("lines", [[], ["x"]])
def test_shorter_source_keeps_the_copy(src: Path, dest_dir: Path, lines: list[str]) -> None:
    write(src, [msg("1"), msg("2"), msg("3")])
    copy_transcript(src, dest_dir, "a")
    before = (dest_dir / "a.jsonl").read_bytes()
    write(src, [msg(x) for x in lines])
    assert copy_transcript(src, dest_dir, "a").status == "shorter"
    assert (dest_dir / "a.jsonl").read_bytes() == before


def test_empty_source_with_no_copy_writes_an_empty_copy(src: Path, dest_dir: Path) -> None:
    write(src, [])
    assert copy_transcript(src, dest_dir, "a") == CopyResult("copied", 0)
    assert (dest_dir / "a.jsonl").read_bytes() == b""


def test_missing_source(src: Path, dest_dir: Path) -> None:
    write(src, [msg("1")])
    copy_transcript(src, dest_dir, "a")
    before = (dest_dir / "a.jsonl").read_bytes()
    src.unlink()
    assert copy_transcript(src, dest_dir, "a") == CopyResult("missing", 0)
    assert (dest_dir / "a.jsonl").read_bytes() == before


def test_unreadable_source_raises(tmp_path: Path, dest_dir: Path) -> None:
    folder = tmp_path / "folder.jsonl"
    folder.mkdir()
    with pytest.raises(OSError):  # noqa: PT011 - the subclass varies by platform
        copy_transcript(folder, dest_dir, "a")


@pytest.mark.parametrize(
    ("last", "kept"),
    [
        ('{"type": "user", "mess', False),  # mid-write
        ("123", False),  # valid JSON, but not an object
        ('"abc"', False),
        (msg("complete"), True),
    ],
)
def test_unterminated_last_line(src: Path, dest_dir: Path, last: str, kept: bool) -> None:
    write(src, [msg("1"), last], end="")
    result = copy_transcript(src, dest_dir, "a")
    assert result.lines == (2 if kept else 1)


def test_terminated_non_json_line_is_kept_redacted(src: Path, dest_dir: Path) -> None:
    write(src, [msg("1"), f"garbage <private>{SECRET}</private>"])
    assert copy_transcript(src, dest_dir, "a").lines == 2
    assert SECRET not in all_text(dest_dir)


@pytest.mark.parametrize("ext_id", ["../x", "a/b", "a\\b", "", "a\n", "a.b", "x" * 129])
def test_bad_ids_refused(src: Path, dest_dir: Path, ext_id: str) -> None:
    write(src, [msg("1")])
    with pytest.raises(ValueError, match="session id"):
        copy_transcript(src, dest_dir, ext_id)
    assert not dest_dir.exists()


def test_failed_replace_keeps_the_old_copy_and_no_temp(
    src: Path, dest_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(src, [msg("1")])
    copy_transcript(src, dest_dir, "a")
    before = (dest_dir / "a.jsonl").read_bytes()
    write(src, [msg("1"), msg(f"<private>{SECRET}</private>")])

    def locked(*args: object) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PermissionError):
        copy_transcript(src, dest_dir, "a")
    assert (dest_dir / "a.jsonl").read_bytes() == before
    assert [p.name for p in dest_dir.iterdir()] == ["a.jsonl"]
    assert SECRET not in all_text(dest_dir)


def test_invalid_utf8_is_replaced(src: Path, dest_dir: Path) -> None:
    src.write_bytes(msg("ok").encode() + b"\n" + b'{"text": "bad \xff byte"}\n')
    assert copy_transcript(src, dest_dir, "a").lines == 2
    text = (dest_dir / "a.jsonl").read_bytes().decode("utf-8")  # strict: valid UTF-8
    assert "\ufffd" in text


# --- mark_copied ---


def test_mark_copied(tmp_path: Path) -> None:
    conn: sqlite3.Connection = connect(tmp_path / "m.db")
    now = datetime(2026, 11, 1, 12, tzinfo=UTC)
    migrate(
        conn,
        load_migrations(files("memjoin.core.migrations")),
        backup_dir=None,
        clock=FixedClock(now),
    )
    s = Sessions(conn, FixedClock(now))
    s.start("a", cwd="/x", transcript_src="/t", source=StartSource.STARTUP)
    s.mark_copied("a")
    assert s.get("a").copied_at == now
    with pytest.raises(RecordNotFound):
        s.mark_copied("nope")


def test_nested_tags_keep_the_outer_span_hidden() -> None:
    assert redact("<private>a<private>b</private>c</private>d") == f"{P}d"


def test_clashing_redacted_keys_keep_every_value() -> None:
    line = json.dumps({"<private>a</private>": 1, "<private>b</private>": 2})
    assert json.loads(redact_line(line)) == {P: 1, f"{P}#2": 2}


def test_lone_surrogates_do_not_break_the_copy(src: Path, dest_dir: Path) -> None:
    src.write_text(msg("ok") + "\n" + '{"text": "bad \\ud800 char"}' + "\n", encoding="utf-8")
    assert copy_transcript(src, dest_dir, "a").lines == 2
    (dest_dir / "a.jsonl").read_bytes().decode("utf-8")  # strict: valid UTF-8


# --- API payload lines are not kept (owner, 2026-11-13, A2.R3: option A) ---


def test_a_copy_keeps_no_api_payload(tmp_path: Path) -> None:
    payload = json.dumps({"type": "api-request-blob", "hash": "h", "message": "zqx secret"})
    src = write(tmp_path / "src.jsonl", [msg("hello"), payload, msg("bye")])
    copy_transcript(src, tmp_path / "copies", "s1")
    copy = (tmp_path / "copies" / "s1.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(copy) == 3
    assert copy[1] == '{"type": "api-request-blob"}'
    assert "zqx" not in "".join(copy)


def test_an_old_copy_is_stripped_once(tmp_path: Path) -> None:
    from memjoin.core.transcripts import strip_blobs

    payload = json.dumps({"type": "api-request-blob", "hash": "h", "message": "zqx secret"})
    old = tmp_path / "old.jsonl"
    old.write_bytes((msg("hello") + "\r\n" + payload + "\r\n").encode())  # CRLF is kept
    assert strip_blobs(old) == 1
    assert (
        old.read_bytes()
        == (msg("hello") + "\r\n" + '{"type": "api-request-blob"}' + "\r\n").encode()
    )
    assert strip_blobs(old) == 0


@pytest.mark.parametrize(
    ("part", "left"),
    [
        ("secret</private> open", "<private/> open"),
        ("deep</PRIVATE> still</private> open", "<private/> open"),
        ("a</private> b <private>c</private> d", "<private/> b <private/> d"),
        ("a <private>b</private> c", "a <private/> c"),
        ("a <private>b", "a <private/>"),
        ("open", "open"),
        ("", ""),
    ],
)
def test_a_part_of_a_text_may_start_inside_a_span(part: str, left: str) -> None:
    """A closing tag with no opener before it hides what comes before it."""
    assert redact_part(part) == left
