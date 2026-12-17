"""A task's size from its transcripts (phase 4 cycle 12d; plan "Time predictions"). Pure: parsed
transcript lines and hook events in, counts out. No path or content is kept.

- **A part** is one session of the task: its transcript lines, its events and the task's spans
  there as closed intervals. A tool use counts when it is in an `assistant` line of the session
  itself (`start_line.is_skipped` leaves out subagents, meta, summaries, API errors and
  synthetic lines), has a string id and name, and its time is inside a window. Each id counts
  once, since transcripts can repeat a line.
- **A failed use** (its result in a user line of the same part says `is_error: true`: an
  edit whose text wasn't found, a use the user refused) is a tool call with no file and no
  lines (wave 2, A3.11). A use with no result yet counts in full.
- **tool_calls:** every such use. **files:** the distinct paths of `Edit`, `Write`, `MultiEdit`
  and `NotebookEdit`, with `\\` read as `/` and a drive letter in lower case; relative paths are
  compared as written. A file in two sessions counts once.
- **lines:** for an edit, the lines a diff of the old and new text inserts and deletes. For
  `Write` and `NotebookEdit`, the lines written: the text before is unknown, so rewriting a file
  counts all of it. `replace_all` counts as one edit. An input that doesn't fit counts no lines.
- **turns:** the `prompt` events inside the windows, the one that started the task included.
- **The bound:** this runs inside the Stop hook. A diff of more than `MAX_PAIRS` line pairs, or
  one that would take the whole measurement past `MAX_TOTAL_PAIRS`, counts old + new lines.

Sizes are heavy-tailed with many zeros: a predictor that uses them later should use log1p.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from memjoin.core.active_time import Event, Interval
from memjoin.core.start_line import is_skipped
from memjoin.core.turn_waits import entry_time

MAX_PAIRS = 1_000_000
MAX_TOTAL_PAIRS = 2_000_000
_DRIVE = re.compile(r"[A-Za-z]:", re.ASCII)


@dataclass(frozen=True, slots=True)
class Size:
    files: int
    lines: int
    tool_calls: int
    turns: int


@dataclass(frozen=True, slots=True)
class Part:
    entries: Iterable[object]
    events: Iterable[Event]
    windows: Sequence[Interval]


class _Tally:
    def __init__(self) -> None:
        self.ids: set[str] = set()
        self.files: set[str] = set()
        self.lines = 0
        self.turns = 0
        self.pairs = 0

    def add_use(self, name: str, tool_input: object) -> None:
        details: Mapping[str, Any] = tool_input if isinstance(tool_input, Mapping) else {}
        if name == "NotebookEdit":
            self._file(details.get("notebook_path"))
            self._written(details.get("new_source"))
        elif name in ("Edit", "Write", "MultiEdit"):
            self._file(details.get("file_path"))
            if name == "Write":
                self._written(details.get("content"))
            elif name == "Edit":
                self._edited(details)
            else:
                edits = details.get("edits")
                for item in edits if isinstance(edits, list) else ():
                    if isinstance(item, Mapping):
                        self._edited(item)

    def _file(self, path: object) -> None:
        if isinstance(path, str) and path.strip():
            shown = path.replace("\\", "/")
            if _DRIVE.match(shown):
                shown = shown[0].lower() + shown[1:]
            self.files.add(shown)

    def _written(self, text: object) -> None:
        if isinstance(text, str):
            self.lines += len(text.splitlines())

    def _edited(self, details: Mapping[str, Any]) -> None:
        old, new = details.get("old_string"), details.get("new_string")
        if not isinstance(old, str) or not isinstance(new, str):
            return
        before, after = old.splitlines(), new.splitlines()
        pairs = len(before) * len(after)
        if pairs > MAX_PAIRS or self.pairs + pairs > MAX_TOTAL_PAIRS:
            self.lines += len(before) + len(after)
            return
        self.pairs += pairs
        codes = SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
        self.lines += sum((i2 - i1) + (j2 - j1) for tag, i1, i2, j1, j2 in codes if tag != "equal")


def measure(parts: Iterable[Part]) -> Size:
    tally = _Tally()
    for part in parts:
        windows = list(part.windows)
        tally.turns += sum(
            event.kind == "prompt" and _inside(event, windows) for event in part.events
        )
        entries = list(part.entries)
        failed = _failed_ids(entries)
        for entry in entries:
            if isinstance(entry, Mapping) and entry.get("type") == "assistant":
                _read_line(entry, windows, tally, failed)
    return Size(len(tally.files), tally.lines, len(tally.ids), tally.turns)


def _failed_ids(entries: Iterable[object]) -> frozenset[str]:
    """The tool uses of this part whose result says `is_error: true` (an edit whose text
    wasn't found, a use the user refused): they changed nothing (wave 2, A3.11). Read from
    any user line of the part, wherever it sits."""
    failed = set()
    for entry in entries:
        if not isinstance(entry, Mapping) or entry.get("type") != "user":
            continue
        message = entry.get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        for block in content if isinstance(content, list) else ():
            if (
                isinstance(block, Mapping)
                and block.get("type") == "tool_result"
                and block.get("is_error") is True
                and isinstance(block.get("tool_use_id"), str)
            ):
                failed.add(block["tool_use_id"])
    return frozenset(failed)


def _inside(event: Event, windows: Sequence[Interval]) -> bool:
    return any(start <= event.at <= end for start, end in windows)


def _read_line(
    entry: Mapping[str, Any],
    windows: Sequence[Interval],
    tally: _Tally,
    failed: frozenset[str],
) -> None:
    at = entry_time(entry)
    if at is None or is_skipped(entry) or not any(start <= at <= end for start, end in windows):
        return
    content = entry["message"].get("content")
    for block in content if isinstance(content, list) else ():
        if not isinstance(block, Mapping) or block.get("type") != "tool_use":
            continue
        tool_id, name = block.get("id"), block.get("name")
        if isinstance(tool_id, str) and isinstance(name, str) and tool_id not in tally.ids:
            tally.ids.add(tool_id)  # a failed use is still a call
            if tool_id not in failed:
                tally.add_use(name, block.get("input"))
