"""Read a transcript copy into the lines a consolidation batch may show (design chunk 9).

A whitelist, failing closed on format drift (docs/research/slice-2.md, "Transcripts"):
- **User lines:** only `user` entries typed by a human (`origin.kind == "human"`), not
  `isMeta`, `isCompactSummary` or `isSidechain`, and holding no `tool_result`. Subagent
  hand-backs, task notifications, command output and `!` bash all fail this test. A message
  the user types while Claude works is a `queued_command` attachment (`origin.kind ==
  "human"`, `commandMode == "prompt"`): a user line too (wave 2, A2.R1).
- **Assistant lines:** only `text` blocks of real replies: entries flagged like the user ones,
  synthetic ones (`model == "<synthetic>"`, API errors) and thinking and tool calls are dropped.
- Everything else is skipped and counted in `Reading.skipped` under a bounded key.

User text, in this order: each `<pasted_content …>…</pasted_content>` becomes
`[pasted: N chars]` (N = the inner length; an unclosed tag runs to the end, because
over-removing is the safe failure); closed `<system-reminder>` spans are removed (an unclosed
one stays, so the user's words are never dropped; a closed one the user typed is removed with
its contents, an accepted over-removal); a message that is only a slash-command
wrapper becomes `/name args`. User text is never trimmed.

Assistant text: lines starting with `memjoin:` (the marker line, chunk 8) are removed,
then a reply longer than `reply_chars` keeps a head and a tail (`head …(+N chars)… tail`,
tail = `reply_chars // 3`, so 400 + 200 by default), because a long reply often ends with the
question the user's next prompt answers. N counts exactly the characters cut; the marker
comes on top of `reply_chars`. A `reply_chars` below 3 leaves no tail: `head …(+N chars)`.

Coordinates: `TranscriptLine.line` is the 0-based physical line index in the copy, counting
blank, bad and skipped lines, the same coordinates as `sessions.read_upto` and
`run_sessions.from_line` / `to_line`. The model sees it in refs such as `s41#12`. Lines are
split on `\\n` only (as the copier writes them), never on other Unicode line breaks. A last
line without a newline is not read and not counted in `end`.
"""

import json
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from memjoin.core.transcripts import PASTED

_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.IGNORECASE | re.DOTALL)
_MARKER = "memjoin:"  # marker.PREFIX
# One tag of a slash-command wrapper; real lines put `command-message` first, older ones
# `command-name` (wave 2, A2.R4), so the tags are matched in any order.
_COMMAND_TAG = re.compile(r"<(command-name|command-message|command-args)>(.*?)</\1>\s*", re.DOTALL)
_TYPE_KEY = re.compile(r"[a-z0-9_-]{1,40}")
_REF = re.compile(r"s([1-9][0-9]*)#(0|[1-9][0-9]*)", re.ASCII)
UNREADABLE = frozenset({"bad_line", "user:malformed", "queued:malformed"})
_META_FLAGS = ("isMeta", "isCompactSummary", "isSidechain")


@dataclass(frozen=True)
class TranscriptLine:
    line: int
    role: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True)
class Reading:
    lines: list[TranscriptLine]
    end: int  # complete lines in the copy (never below `from_line`): the next watermark
    skipped: Counter[str]
    unreadable: tuple[int, ...] = ()  # lines that could hide a prompt (bad, malformed user)


def read_transcript(
    path: Path,
    from_line: int = 0,
    *,
    reply_chars: int = 600,
    skip_uuids: Collection[str] = (),
) -> Reading:
    """The readable lines of a transcript copy from `from_line` on. See the module rules."""
    if from_line < 0:
        raise ValueError(f"from_line must not be negative, got {from_line}")
    if reply_chars < 1:
        raise ValueError(f"reply_chars must be positive, got {reply_chars}")
    raw = path.read_bytes().decode("utf-8", errors="replace").removeprefix("﻿")
    complete = raw.split("\n")[:-1]  # the last part is a partial line or ""
    lines: list[TranscriptLine] = []
    skipped: Counter[str] = Counter()
    unreadable: list[int] = []
    for index in range(from_line, len(complete)):
        result = _read_line(complete[index].removesuffix("\r"), reply_chars, skip_uuids)
        if isinstance(result, tuple):
            role, text = result
            lines.append(TranscriptLine(index, role, text))
        else:
            skipped[result] += 1
            if result in UNREADABLE:
                unreadable.append(index)
    return Reading(lines, max(from_line, len(complete)), skipped, tuple(unreadable))


def line_time(path: Path, line: int) -> datetime | None:
    """The zoned timestamp of physical line `line` of a copy, or None (no such line, no
    timestamp, unreadable): when a cited line was said (second re-hunt, C.R2.1)."""
    try:
        parts = path.read_bytes().split(b"\n")
    except OSError:
        return None
    if not 0 <= line < len(parts) - 1:
        return None
    try:
        entry = json.loads(parts[line])
    except ValueError, RecursionError:
        return None
    return entry_time(entry) if isinstance(entry, dict) else None


def entry_time(entry: dict[str, object]) -> datetime | None:
    """A transcript entry's zoned timestamp, or None when it has none a calendar can hold."""
    raw = entry.get("timestamp")
    if not isinstance(raw, str):
        return None
    try:
        at = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if at.tzinfo is None or at.utcoffset() is None:
        return None
    # a time no local calendar can hold (before 1970 on Windows, near year 1) is no time,
    # as for `import` (A6.R1): `local_day` raised and the whole apply failed (R3.5)
    return at if _EARLIEST <= at <= _LATEST else None


_EARLIEST = datetime(1970, 1, 2, tzinfo=UTC)
_LATEST = datetime(9998, 12, 31, tzinfo=UTC)


def line_count(path: Path) -> int:
    """The copy's complete lines, as `read_transcript(path, 0).end` counts them, without
    parsing: decoding never adds or removes a `\\n` (wave 2, A4.16: apply parsed every copy
    inside its write transaction just to count)."""
    return path.read_bytes().count(b"\n")


def line_ref(session_id: int, line: int) -> str:
    """`s<session>#<line>`: session id >= 1, 0-based line >= 0."""
    if session_id < 1 or line < 0:
        raise ValueError(f"no line ref for session {session_id}, line {line}")
    return f"s{session_id}#{line}"


def parse_line_ref(text: str) -> tuple[int, int]:
    """(session id, line) from a canonical `s<session>#<line>`: ASCII digits, no leading zero."""
    match = _REF.fullmatch(text)
    if match is None:
        raise ValueError(f"not a line ref: {text!r}")
    return int(match[1]), int(match[2])


Read = tuple[Literal["user", "assistant"], str] | str  # a kept line, or a skip reason


def _read_line(line: str, reply_chars: int, skip_uuids: Collection[str] = ()) -> Read:
    try:
        entry = json.loads(line)
    except ValueError, RecursionError:  # deep nesting raises RecursionError
        return "bad_line"
    if not isinstance(entry, dict):
        return "bad_line"
    uuid = entry.get("uuid")  # only text is looked up: a list raised TypeError (wave 2, A2.8)
    if skip_uuids and isinstance(uuid, str) and uuid in skip_uuids:
        return "type:forgotten"
    kind = entry.get("type")
    if kind == "user":
        return _user(entry)
    if kind == "assistant":
        return _assistant(entry, reply_chars)
    if kind == "attachment":
        return _queued(entry)
    if isinstance(kind, str) and _TYPE_KEY.fullmatch(kind):
        return f"type:{kind}"
    return "type:other"


def _user(entry: dict[str, object]) -> Read:
    origin = entry.get("origin")
    if not isinstance(origin, dict) or origin.get("kind") != "human":
        return "user:not_human"
    if any(entry.get(flag) for flag in _META_FLAGS):
        return "user:meta"
    message = entry.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        blocks = [block for block in content if isinstance(block, dict)]
        if any(block.get("type") == "tool_result" for block in blocks):
            return "user:tool_result"
        text = "\n".join(filter(None, map(_user_block, blocks)))
    else:
        return "user:malformed"
    text = _clean_user_text(text)
    return ("user", text) if text else "user:empty"


def _queued(entry: dict[str, object]) -> Read:
    """A message the user typed while Claude worked (wave 2, A2.R1): Claude Code stores it as
    a `queued_command` attachment, never as a `user` entry. Only a human's prompt counts;
    hand-backs (`peer`) and task notifications stay skipped."""
    attachment = entry.get("attachment")
    if not isinstance(attachment, dict) or attachment.get("type") != "queued_command":
        return "type:attachment"
    origin = attachment.get("origin")
    if not isinstance(origin, dict) or origin.get("kind") != "human":
        return "queued:not_human"
    if attachment.get("commandMode") != "prompt" or any(entry.get(f) for f in _META_FLAGS):
        return "queued:other"
    prompt = attachment.get("prompt")
    if not isinstance(prompt, str):
        return "queued:malformed"
    text = _clean_user_text(prompt)
    return ("user", text) if text else "user:empty"


def _user_block(block: dict[str, object]) -> str:
    if block.get("type") == "text":
        text = block.get("text")
        return text if isinstance(text, str) else ""
    if block.get("type") == "image":
        return "[image]"
    return ""  # unknown block types never leak into the text


def _clean_user_text(text: str) -> str:
    text = PASTED.sub(lambda m: f"[pasted: {len(m[2] or m[3] or '')} chars]", text)
    text = _REMINDER.sub("", text).strip()
    command = _command(text)
    return command if command is not None else text


def _command(text: str) -> str | None:
    """`/name args` when `text` is only a slash-command wrapper with a name, else None (an
    empty name keeps the raw text)."""
    tags: dict[str, str] = {}
    pos = 0
    while pos < len(text):
        match = _COMMAND_TAG.match(text, pos)
        if match is None or match[1] in tags:
            return None
        tags[match[1]] = match[2]
        pos = match.end()
    name = tags.get("command-name", "").strip().removeprefix("/").strip()
    if not name or "<" in name:
        return None
    args = tags.get("command-args", "").strip()
    return f"/{name}" + (f" {args}" if args else "")


def _assistant(entry: dict[str, object], reply_chars: int) -> Read:
    if any(entry.get(flag) for flag in _META_FLAGS):
        return "assistant:meta"
    message = entry.get("message")
    if entry.get("isApiErrorMessage") or (
        isinstance(message, dict) and message.get("model") == "<synthetic>"
    ):
        return "assistant:synthetic"
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return "assistant:malformed"
    parts = [
        block["text"]
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
        if isinstance(block.get("text"), str)
    ]
    kept = [ln for ln in "\n".join(parts).split("\n") if not ln.lstrip().startswith(_MARKER)]
    text = "\n".join(kept).strip()
    if not text:
        return "assistant:no_text"
    if len(text) > reply_chars:
        text = _cut_middle(text, reply_chars)
    return ("assistant", text)


def _cut_middle(text: str, keep: int) -> str:
    tail = keep // 3
    head = keep - tail
    marker = f" …(+{len(text) - keep} chars)"
    return text[:head] + marker + (f"… {text[len(text) - tail :]}" if tail else "")
