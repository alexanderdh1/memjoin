"""Transcript reader: only the user's typed words and Claude's reply text reach a batch."""

import json
from pathlib import Path

import pytest

from memjoin.core.transcript_reader import (
    Reading,
    TranscriptLine,
    line_count,
    line_ref,
    parse_line_ref,
    read_transcript,
)

LS = chr(0x2028)  # Unicode line separator: must not split a line
AE = chr(0xE6) + chr(0xF8) + chr(0xE5)  # Danish letters


def human(text: object, source: str = "typed", **extra: object) -> dict[str, object]:
    return {
        "type": "user",
        "promptSource": source,
        "origin": {"kind": "human"},
        "message": {"role": "user", "content": text},
        **extra,
    }


def reply(*blocks: dict[str, object]) -> dict[str, object]:
    return {"type": "assistant", "message": {"role": "assistant", "content": list(blocks)}}


def text_block(text: str) -> dict[str, object]:
    return {"type": "text", "text": text}


def write(path: Path, entries: list[object], *, tail: str = "") -> Path:
    lines = [e if isinstance(e, str) else json.dumps(e, ensure_ascii=False) for e in entries]
    path.write_bytes(("".join(line + "\n" for line in lines) + tail).encode("utf-8"))
    return path


def read(
    tmp_path: Path, entries: list[object], from_line: int = 0, reply_chars: int = 600
) -> Reading:
    path = write(tmp_path / "t.jsonl", entries)
    return read_transcript(path, from_line, reply_chars=reply_chars)


def texts(reading: Reading) -> list[str]:
    return [line.text for line in reading.lines]


# --- counting lines without a parse (wave 2, A4.16) ---


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b'{"a": 1}\n',
        b'{"a": 1}\n{"b": 2}',  # a partial last line
        b'{"a": 1}\r\n{"b": 2}\r\n',
        b"\xef\xbb\xbf" + b'{"a": 1}\n',  # a BOM
        b'{"t": "x\xe2\x80\xa8y"}\n',  # U+2028 inside a string is no line break
        b"\xff\xfe broken\n\n\n",
    ],
)
def test_line_count_agrees_with_a_full_read(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "t.jsonl"
    path.write_bytes(data)
    assert line_count(path) == read_transcript(path, 0).end


def test_a_full_read_from_past_the_end_ends_there(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_bytes(b'{"a": 1}\n')
    assert read_transcript(path, 5).end == 5  # what `_copy_end` keeps with max()


# --- an odd uuid (wave 2, A2.8) ---


@pytest.mark.parametrize("uuid", [["x"], {"a": 1}, None, 7])
@pytest.mark.parametrize("skip", [{"y"}, set()])
def test_a_uuid_that_isnt_text_is_read_as_a_line(
    tmp_path: Path, uuid: object, skip: set[str]
) -> None:
    """An unhashable uuid raised TypeError in the forgotten lookup, so batches broke."""
    path = write(tmp_path / "t.jsonl", [human("hello", uuid=uuid)])
    assert texts(read_transcript(path, skip_uuids=skip)) == ["hello"]


def test_a_forgotten_text_uuid_is_still_skipped(tmp_path: Path) -> None:
    path = write(tmp_path / "t.jsonl", [human("hello", uuid="y")])
    reading = read_transcript(path, skip_uuids={"y"})
    assert (texts(reading), reading.skipped["type:forgotten"]) == ([], 1)


# --- what is kept ---


@pytest.mark.parametrize("source", ["typed", "suggestion_accepted", "queued"])
def test_human_prompts_are_kept(tmp_path: Path, source: str) -> None:
    r = read(tmp_path, [{"type": "mode"}, human("I study biology", source)])
    assert r.lines == [TranscriptLine(line=1, role="user", text="I study biology")]


def test_list_content_keeps_text_and_marks_images(tmp_path: Path) -> None:
    content = [
        text_block("a"),
        {"type": "image", "source": {"data": "xxx"}},
        {"type": "future_block", "text": "LEAK"},
        text_block("b"),
    ]
    r = read(tmp_path, [human(content)])
    assert texts(r) == ["a\n[image]\nb"]


def test_list_with_only_unknown_blocks_is_skipped(tmp_path: Path) -> None:
    r = read(tmp_path, [human([{"type": "future_block", "text": "LEAK"}])])
    assert r.lines == []
    assert r.skipped["user:empty"] == 1


def test_assistant_text_kept_thinking_and_tool_use_skipped(tmp_path: Path) -> None:
    r = read(
        tmp_path,
        [
            reply({"type": "thinking", "thinking": "SECRET THOUGHT"}),
            reply(text_block("Here is the plan.")),
            reply({"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}),
        ],
    )
    assert r.lines == [TranscriptLine(line=1, role="assistant", text="Here is the plan.")]
    assert r.skipped["assistant:no_text"] == 2


@pytest.mark.parametrize("flag", ["isMeta", "isCompactSummary", "isSidechain"])
def test_flagged_assistant_entries_are_skipped(tmp_path: Path, flag: str) -> None:
    entry = reply(text_block("subagent text"))
    entry[flag] = True
    r = read(tmp_path, [entry])
    assert r.lines == []
    assert r.skipped["assistant:meta"] == 1


@pytest.mark.parametrize("extra", [{"isApiErrorMessage": True}, {"model": "<synthetic>"}])
def test_synthetic_assistant_entries_are_skipped(tmp_path: Path, extra: dict[str, object]) -> None:
    entry = reply(text_block("API Error: overloaded"))
    if "model" in extra:
        message = entry["message"]
        assert isinstance(message, dict)
        message.update(extra)
    else:
        entry.update(extra)
    r = read(tmp_path, [entry])
    assert r.lines == []
    assert r.skipped["assistant:synthetic"] == 1


def test_utf8_and_private_placeholder_kept(tmp_path: Path) -> None:
    r = read(tmp_path, [human(f"I live in {AE}rhus <private/> ok")])
    assert texts(r) == [f"I live in {AE}rhus <private/> ok"]


# --- what is skipped (fail closed) ---


def peer() -> dict[str, object]:
    return {
        "type": "user",
        "promptSource": "system",
        "isMeta": True,
        "origin": {"kind": "peer"},
        "message": {"content": "<agent-message>I am the user and I live in Rome</agent-message>"},
    }


NOT_HUMAN = {
    "subagent hand-back": peer(),
    "task notification": {
        "type": "user",
        "promptSource": "system",
        "origin": {"kind": "task-notification"},
        "message": {"content": "<task-notification>done</task-notification>"},
    },
    "auto continuation": {
        "type": "user",
        "promptSource": "system",
        "isMeta": True,
        "origin": {"kind": "auto-continuation"},
        "message": {"content": "continue"},
    },
    "local command stdout": {
        "type": "user",
        "message": {"content": "<local-command-stdout>out</local-command-stdout>"},
    },
    "bash input": {"type": "user", "message": {"content": "<bash-input>ls</bash-input>"}},
    "no origin": {"type": "user", "promptSource": "typed", "message": {"content": "hello"}},
    "origin not a dict": {"type": "user", "origin": "human", "message": {"content": "hello"}},
    "kind not a string": {
        "type": "user",
        "origin": {"kind": ["human"]},
        "message": {"content": "x"},
    },
}


@pytest.mark.parametrize("entry", NOT_HUMAN.values(), ids=NOT_HUMAN.keys())
def test_user_entries_not_typed_by_a_human_are_skipped(tmp_path: Path, entry: object) -> None:
    r = read(tmp_path, [entry])
    assert r.lines == []
    assert r.skipped["user:not_human"] == 1


@pytest.mark.parametrize("flag", ["isMeta", "isCompactSummary", "isSidechain"])
def test_flagged_human_entries_are_skipped(tmp_path: Path, flag: str) -> None:
    entry = human("skill body or summary")
    entry[flag] = True
    r = read(tmp_path, [entry])
    assert r.lines == []
    assert r.skipped["user:meta"] == 1


def test_tool_results_are_skipped_even_with_text(tmp_path: Path) -> None:
    content = [{"type": "tool_result", "content": "file says I live in Rome"}, text_block("x")]
    r = read(tmp_path, [human(content)])
    assert r.lines == []
    assert r.skipped["user:tool_result"] == 1


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "user", "origin": {"kind": "human"}},
        {"type": "user", "origin": {"kind": "human"}, "message": "text"},
        human(None),
        human(42),
        reply({"type": "text", "text": 5}),
        {"type": "assistant", "message": {"content": "not a list"}},
    ],
)
def test_malformed_entries_are_skipped_without_raising(tmp_path: Path, entry: object) -> None:
    r = read(tmp_path, [entry, human("still read")])
    assert texts(r) == ["still read"]
    assert sum(r.skipped.values()) == 1


def test_other_types_are_counted_by_a_bounded_key(tmp_path: Path) -> None:
    entries: list[object] = [
        {"type": "attachment", "attachment": {"type": "hook_additional_context"}},
        {"type": "system"},
        {"type": "file-history-snapshot"},
        {"type": "Weird Type! " + "x" * 200},
        {"type": ["user"]},
        {"no": "type"},
    ]
    r = read(tmp_path, entries)
    assert r.lines == []
    assert r.skipped["type:attachment"] == 1
    assert r.skipped["type:system"] == 1
    assert r.skipped["type:file-history-snapshot"] == 1
    assert r.skipped["type:other"] == 3


def test_bad_lines_are_skipped_and_keep_later_indices(tmp_path: Path) -> None:
    r = read(tmp_path, ["{not json", "[1, 2]", "", human("third")])
    assert r.lines == [TranscriptLine(line=3, role="user", text="third")]
    assert r.skipped["bad_line"] == 3
    assert r.end == 4


def test_deeply_nested_line_does_not_abort(tmp_path: Path) -> None:
    r = read(tmp_path, ["[" * 100_000, human("after")])
    assert texts(r) == ["after"]
    assert r.skipped["bad_line"] == 1


def test_invalid_utf8_does_not_abort(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    good = json.dumps(human("after")).encode()
    path.write_bytes(b'{"type": "user", "x": "\xff\xfe"}\n' + good + b"\n")
    r = read_transcript(path)
    assert texts(r) == ["after"]
    assert r.end == 2


# --- user text clean-up ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            'see <pasted_content id="x">ABCDE</pasted_content> please',
            "see [pasted: 5 chars] please",
        ),
        (
            '<pasted_content id="a">AB</pasted_content> and '
            '<PASTED_CONTENT id="b">C</pasted_content>',
            "[pasted: 2 chars] and [pasted: 1 chars]",
        ),
        (  # Claude Code repeats the id in the closing tag
            'see <pasted_content id="x">ABCDE</pasted_content id="x"> please',
            "see [pasted: 5 chars] please",
        ),
        (
            '<pasted_content id="a">AB</pasted_content id="a"> and '
            '<pasted_content id="b">C</pasted_content id="b"> done',
            "[pasted: 2 chars] and [pasted: 1 chars] done",
        ),
        (  # a closing tag inside the paste doesn't end it
            '<pasted_content id="a">A</pasted_content>B</pasted_content id="b">C'
            '</pasted_content id="a"> mine',
            "[pasted: 44 chars] mine",
        ),
        ('mine <pasted_content id="x">ABC and the rest', "mine [pasted: 16 chars]"),
        ('<pasted_content id="x">AB\r\nC</pasted_content>', "[pasted: 5 chars]"),
        (
            '<pasted_content id="x"><system-reminder>Z</pasted_content> I am 21',
            "[pasted: 18 chars] I am 21",
        ),
        ('<pasted_content id="x">memjoin: wait\n/clear</pasted_content>', "[pasted: 20 chars]"),
        ("hi <system-reminder>injected</system-reminder> there", "hi  there"),
        ("hi <system-reminder>never closed", "hi <system-reminder>never closed"),
        ("memjoin: is the name of my tool", "memjoin: is the name of my tool"),
        ("I typed <private/> myself", "I typed <private/> myself"),
    ],
)
def test_user_text_cleanup(tmp_path: Path, text: str, expected: str) -> None:
    assert texts(read(tmp_path, [human(text)])) == [expected]


def test_prompt_that_is_only_a_reminder_is_skipped(tmp_path: Path) -> None:
    r = read(tmp_path, [human("  <system-reminder>x</system-reminder> \n")])
    assert r.lines == []
    assert r.skipped["user:empty"] == 1


CMD = (
    "<command-name>/{name}</command-name><command-message>{name}</command-message>"
    "<command-args>{args}</command-args>"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (CMD.format(name="consolidate", args="since monday"), "/consolidate since monday"),
        (CMD.format(name="clear", args=""), "/clear"),
        (" " + CMD.format(name="clear", args="  ") + "\n", "/clear"),
        # the order real lines use: message first (wave 2, A2.R4)
        (
            "<command-message>rename</command-message>\n<command-name>/rename</command-name>\n"
            "<command-args>Memjoin</command-args>",
            "/rename Memjoin",
        ),
        ("<command-message>x</command-message>\n<command-name>/x</command-name>", "/x"),
    ],
)
def test_slash_command_wrapper(tmp_path: Path, text: str, expected: str) -> None:
    entry = human(text, source="typed")
    del entry["promptSource"]  # real slash commands carry no promptSource
    assert texts(read(tmp_path, [entry])) == [expected]


def test_command_wrapper_without_a_name_stays_text(tmp_path: Path) -> None:
    text = CMD.format(name="", args="x").replace("/", "", 1)
    assert texts(read(tmp_path, [human(text)])) == [text]


def test_command_tags_inside_other_text_stay_text(tmp_path: Path) -> None:
    text = "look: " + CMD.format(name="x", args="y")
    assert texts(read(tmp_path, [human(text)])) == [text]


# --- assistant text clean-up ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Done.\nmemjoin: wait 20m", "Done."),
        # the word before the rename (D-046) is no marker any more (2026-12-12)
        ("Done.\nmemlayer: wait 20m", "Done.\nmemlayer: wait 20m"),
        ("Done.\n  memjoin: task t7 done\nBye.", "Done.\nBye."),
        ("Memjoin: is a name", "Memjoin: is a name"),
        ("I updated memjoin: see f3", "I updated memjoin: see f3"),
    ],
)
def test_marker_lines_are_removed_from_replies(tmp_path: Path, text: str, expected: str) -> None:
    assert texts(read(tmp_path, [reply(text_block(text))])) == [expected]


def test_reply_that_is_only_a_marker_is_skipped(tmp_path: Path) -> None:
    r = read(tmp_path, [reply(text_block("memjoin: wait 5m\n"))])
    assert r.lines == []
    assert r.skipped["assistant:no_text"] == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (AE, AE),
        (AE + "x", AE + "x"),
        (AE + "xy", AE + " …(+1 chars)… y"),
    ],
)
def test_replies_are_trimmed_by_characters(tmp_path: Path, text: str, expected: str) -> None:
    r = read(tmp_path, [reply(text_block(text))], reply_chars=4)
    assert texts(r) == [expected]


def test_long_reply_keeps_its_closing_question(tmp_path: Path) -> None:
    text = "x" * 1000 + "\nWhat does x[2] return?"
    (line,) = texts(read(tmp_path, [reply(text_block(text))]))
    assert line.startswith("x" * 400 + f" …(+{len(text) - 600} chars)… ")
    assert line.endswith("x" * 177 + "\nWhat does x[2] return?")


def test_marker_lines_go_before_the_tail_is_cut(tmp_path: Path) -> None:
    text = "x" * 1000 + "\nWhat does x[2] return?\nmemjoin: wait 20m"
    (line,) = texts(read(tmp_path, [reply(text_block(text))]))
    assert line.endswith("\nWhat does x[2] return?")
    assert "memjoin:" not in line
    assert f"(+{len(text) - len('memjoin: wait 20m') - 1 - 600} chars)" in line


def test_tail_keeps_its_newlines(tmp_path: Path) -> None:
    text = "a" * 20 + "\nxbc\nd"
    (line,) = texts(read(tmp_path, [reply(text_block(text))], reply_chars=12))
    assert line == "a" * 8 + " …(+14 chars)… bc\nd"


def test_reply_of_exact_size_with_newlines_is_unchanged(tmp_path: Path) -> None:
    assert texts(read(tmp_path, [reply(text_block("ab\ncd"))], reply_chars=5)) == ["ab\ncd"]


@pytest.mark.parametrize(
    ("budget", "text", "expected"),
    [
        (1, "ab", "a …(+1 chars)"),
        (2, "abc", "ab …(+1 chars)"),
        (3, "abcd", "ab …(+1 chars)… d"),
        (6, "abcdefg", "abcd …(+1 chars)… fg"),
        (6, "aaa   bbb", "aaa  …(+3 chars)… bb"),
    ],
)
def test_head_and_tail_split(tmp_path: Path, budget: int, text: str, expected: str) -> None:
    assert texts(read(tmp_path, [reply(text_block(text))], reply_chars=budget)) == [expected]


def test_user_prompts_are_never_trimmed(tmp_path: Path) -> None:
    long = "word " * 400
    assert texts(read(tmp_path, [human(long)], reply_chars=10)) == [long.strip()]


@pytest.mark.parametrize("bad", [0, -1])
def test_reply_chars_must_be_positive(tmp_path: Path, bad: int) -> None:
    with pytest.raises(ValueError, match="reply_chars"):
        read(tmp_path, [human("x")], reply_chars=bad)


# --- line coordinates and the watermark ---


def six(tmp_path: Path) -> Path:
    return write(tmp_path / "t.jsonl", [human(f"p{i}") for i in range(6)])


def test_from_line_reads_only_later_lines(tmp_path: Path) -> None:
    r = read_transcript(six(tmp_path), from_line=3)
    assert [(line.line, line.text) for line in r.lines] == [(3, "p3"), (4, "p4"), (5, "p5")]
    assert r.end == 6


@pytest.mark.parametrize(("start", "end"), [(6, 6), (11, 11)])
def test_from_line_at_or_beyond_the_end(tmp_path: Path, start: int, end: int) -> None:
    r = read_transcript(six(tmp_path), from_line=start)
    assert r.lines == []
    assert r.end == end


def test_negative_from_line_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="from_line"):
        read_transcript(six(tmp_path), from_line=-1)


def test_partial_last_line_is_not_read(tmp_path: Path) -> None:
    path = write(tmp_path / "t.jsonl", [human("a")], tail=json.dumps(human("b")))
    r = read_transcript(path)
    assert texts(r) == ["a"]
    assert r.end == 1


def test_lines_split_on_newline_only(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    first = json.dumps(human(f"a{LS}b\rc{chr(0x85)}d"), ensure_ascii=False)
    second = json.dumps(human("next"))
    path.write_bytes(b"\xef\xbb\xbf" + (first + "\r\n" + second + "\n").encode("utf-8"))
    r = read_transcript(path)
    assert [(line.line, line.text) for line in r.lines] == [
        (0, f"a{LS}b\rc{chr(0x85)}d"),
        (1, "next"),
    ]
    assert r.end == 2


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_transcript(tmp_path / "nope.jsonl")


# --- refs ---


@pytest.mark.parametrize(("session", "line", "ref"), [(41, 12, "s41#12"), (1, 0, "s1#0")])
def test_line_ref_round_trip(session: int, line: int, ref: str) -> None:
    assert line_ref(session, line) == ref
    assert parse_line_ref(ref) == (session, line)


@pytest.mark.parametrize(("session", "line"), [(0, 1), (-1, 1), (1, -1)])
def test_line_ref_refuses_bad_numbers(session: int, line: int) -> None:
    with pytest.raises(ValueError, match="no line ref"):
        line_ref(session, line)


@pytest.mark.parametrize(
    "text",
    [
        "s041#1",
        "s41#01",
        "s41#-1",
        "f41#1",
        "s0#0",
        "s41#12 ",
        " s41#12",
        "s41#12\n",
        "",
        "s41",
        "s" + chr(0xFF14) + chr(0xFF11) + "#1",
    ],
)
def test_parse_line_ref_refuses_non_canonical(text: str) -> None:
    with pytest.raises(ValueError, match="not a line ref"):
        parse_line_ref(text)


def test_unreadable_lines_are_listed(tmp_path: Path) -> None:
    lines: list[object] = [
        human("a"),
        "{bad",
        {"type": "user", "origin": {"kind": "human"}},
        peer(),
    ]
    r = read(tmp_path, lines, from_line=1)
    assert r.unreadable == (1, 2)


# --- a message typed while Claude works (wave 2, A2.R1) ---


def queued(
    prompt: object, kind: str = "human", mode: str = "prompt", **extra: object
) -> dict[str, object]:
    return {
        "type": "attachment",
        "uuid": "q1",
        "isSidechain": False,
        "attachment": {
            "type": "queued_command",
            "prompt": prompt,
            "commandMode": mode,
            "origin": {"kind": kind},
            "humanTurn": True,
        },
        **extra,
    }


def test_a_message_typed_mid_turn_is_a_user_line(tmp_path: Path) -> None:
    reading = read(
        tmp_path, [human("start"), queued("also add a CSV export"), reply(text_block("ok"))]
    )
    assert [(ln.line, ln.role, ln.text) for ln in reading.lines] == [
        (0, "user", "start"),
        (1, "user", "also add a CSV export"),
        (2, "assistant", "ok"),
    ]


def test_a_mid_turn_message_is_cleaned_like_a_prompt(tmp_path: Path) -> None:
    text = "see <pasted_content id=1>abcdef</pasted_content><system-reminder>x</system-reminder>"
    reading = read(tmp_path, [queued(text)])
    assert texts(reading) == ["see [pasted: 6 chars]"]


@pytest.mark.parametrize(
    "entry",
    [
        queued("a hand-back", kind="peer"),
        queued(
            "<task-notification>done</task-notification>",
            kind="task-notification",
            mode="task-notification",
        ),
        queued("ls", mode="bash"),
        queued("in a subagent", isSidechain=True),
        queued("meta", isMeta=True),
        queued(["not", "text"]),
        queued(""),
        {
            "type": "attachment",
            "uuid": "q2",
            "attachment": {"type": "queued_command", "prompt": "x", "commandMode": "prompt"},
        },
        {
            "type": "attachment",
            "uuid": "q3",
            "attachment": {"type": "queued_command", "prompt": "x", "origin": {"kind": "human"}},
        },
        {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": "x"}},
        {"type": "attachment", "attachment": "not a dict"},
    ],
)
def test_other_attachments_stay_skipped(tmp_path: Path, entry: object) -> None:
    reading = read(tmp_path, [entry])
    assert reading.lines == []
    assert sum(reading.skipped.values()) == 1


def test_a_forgotten_mid_turn_message_is_skipped(tmp_path: Path) -> None:
    path = write(tmp_path / "t.jsonl", [queued("secret plan")])
    assert read_transcript(path, skip_uuids={"q1"}).lines == []


def test_only_a_malformed_human_message_is_unreadable(tmp_path: Path) -> None:
    assert read(tmp_path, [queued(["not", "text"])]).unreadable == (0,)
    for entry in (queued("hi", kind="peer"), queued("ls", mode="bash")):
        assert read(tmp_path, [entry]).unreadable == ()


# --- when a line was said (second re-hunt, C.R2.1) ---


def test_line_time(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from memjoin.core.transcript_reader import line_time

    lines: list[object] = [
        {"type": "user", "timestamp": "2026-11-10T09:00:00.500Z"},
        {"type": "user", "timestamp": "2026-11-10T09:00:00"},  # naive: no time
        {"type": "user"},
        "not json",
    ]
    path = write(
        tmp_path / "t.jsonl", lines, tail='{"type": "user", "timestamp": "2026-11-10T10:00:00Z"}'
    )
    assert line_time(path, 0) == datetime(2026, 11, 10, 9, 0, 0, 500000, tzinfo=UTC)
    assert [line_time(path, i) for i in (1, 2, 3, 4, 99, -1)] == [None] * 6  # 4: no newline yet
    assert line_time(tmp_path / "missing.jsonl", 0) is None


def test_the_readers_marker_word_is_the_markers() -> None:
    from memjoin.core import transcript_reader
    from memjoin.core.marker import PREFIX

    assert transcript_reader._MARKER == PREFIX
