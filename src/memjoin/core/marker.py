"""The marker line (design chunk 8, "The marker line"): Claude's last reply line, read by the
Stop hook: `mode` (slice 4), `wait` and `task` (slice 5); anything else, and any segment it
can't read, is returned as ignored, for the log. Pure: no clock, no I/O.

- The line: the last non-blank line of the message (`str.splitlines`, so form feeds and the
  Unicode line separators split too; at worst that hides a marker), starting with `memjoin:`
  (case-sensitive, leading whitespace allowed; the word before the rename, D-046, is read no
  more since 2026-12-12). Segments are split on ` · ` outside straight double quotes (an unclosed
  quote takes the rest of the line into its segment) and stripped; empty ones drop. Each
  segment stands alone: a bad one is ignored and blocks no other.
- Outside a code block: a line starting with three or more backticks or tildes counts as a
  fence, whatever its type, length or indent (Markdown wouldn't count a 4-space indent). An
  odd number of fences before the line means it may be inside a block, so there is no marker.
  A simple parity rule: an unusual mix of fences can hide a real marker, but never makes one
  out of code (fail-safe). Also no marker while a fence is still open as Markdown reads it: a
  fence closes only with the same character, at least as long, and nothing after it but
  spaces (wave 2, A3.13: ```` then ``` was two fences, so the marker inside counted).
- Not indented 4 columns or more (a tab reaches the next multiple of 4): that is an indented
  code block (wave 2, A3.13). Also refused after a paragraph line, where Markdown would read a
  continuation: the safe side. `line_segments` applies the same rule, so the display agrees.
- A mode segment, whitespace runs collapsed, is exactly `mode build|learn`, then optionally
  `everywhere`, then optionally `until YYYY-MM-DD` with a date after `today`: the first day
  back in learn mode, as a fact's `valid_to` (the mode ends at the start of that day).
- Every segment whose first word is `mode` counts: with two or more, none is applied and all
  are ignored, so a malformed second one can't be guessed away. The same holds for `wait`.
- `wait <duration>`: the reply window after this stop (`core.durations`).
- `task+ "<title>" <kind> <duration> [in:<domain>] [todo:<uuid>] [by:claude|user] [like:t<N>]`:
  the title stripped, 1 to 80 printable characters, no `"`; the kind from `TASK_KINDS`; the
  options in any order, each at most once; `in:` one word of at most 60 printable characters,
  lowercased as domain names are; `todo:` a lowercase canonical UUID; `by:` whose pace the task
  measures, exactly `claude` or `user` (absent: the kind's default, `task_kinds.default_pace`);
  `like:` the past task this one most resembles. Anything more (e.g. `[offline]`, not in v1)
  and the segment is ignored. Only a `like:` that is no task id is dropped alone, with the task
  kept: it is an optional hint, and the task carries a measured time. A title's inner spaces
  are kept as written.
- `task t<N> done|dropped|continue|pause`; `task done|dropped` without an id ends the task it
  can only mean, and `task pause` pauses the one task open in the session (`Tasks.apply`;
  `continue` always needs an id). Task segments
  keep their order; up to 10 count, the
  rest are ignored. Two changes to one task are both returned (the Stop hook decides).
- `estimate "<title>" <kind> <duration> [options]` (plan 0014): read exactly as a `task+`,
  into an `Estimate`. It opens no task and stores nothing: `memjoin-display` shows its
  corrected time on screen only. A readable one is neither a task nor ignored, so the Stop
  hook writes and logs nothing for it; an unreadable one is ignored. Up to `MAX_ESTIMATES` per
  line count, apart from the task cap; the rest are ignored.
"""

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from memjoin.core.durations import parse_duration
from memjoin.core.ids import RecordKind, parse_display_id
from memjoin.core.task_kinds import PACES, TASK_KINDS, Pace

PREFIX = "memjoin:"
SEPARATOR = " · "
_FENCE = re.compile(r"(`{3,}|~{3,})")
_MODE = re.compile(
    r"mode (build|learn)( everywhere)?(?: until ([0-9]{4}-[0-9]{2}-[0-9]{2}))?", re.ASCII
)
_TASK_START = re.compile(r'task\+\s+"([^"]*)"(.*)', re.DOTALL)
_ESTIMATE = re.compile(r'estimate\s+"([^"]*)"(.*)', re.DOTALL)
_TASK_CHANGE = re.compile(r"task (?:(\S+) )?(done|dropped|continue|pause)")
ChangeAction = Literal["done", "dropped", "continue", "pause"]
_WAIT = re.compile(r"wait (\S+)")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.ASCII)
_ACTIONS: dict[str, ChangeAction] = {
    "done": "done",
    "dropped": "dropped",
    "continue": "continue",
    "pause": "pause",
}
MAX_TITLE = 80
MAX_DOMAIN = 60  # as the domains table
MAX_TASKS = 10  # task segments per line; more are ignored, which bounds the writes
MAX_ESTIMATES = 10  # estimate segments per line, counted apart; bounds the predictions


@dataclass(frozen=True)
class ModeSwitch:
    mode: Literal["build", "learn"]
    everywhere: bool
    until: date | None  # exclusive: the first day back in learn mode


@dataclass(frozen=True, slots=True)
class TaskStart:
    """`task+ "<title>" <kind> <duration> [in:<domain>] [todo:<uuid>] [by:…] [like:t<N>]`."""

    title: str
    kind: str
    minutes: int  # Claude's raw estimate
    domain: str | None = None  # case-folded; resolved to a domain when the task is stored
    todo: str | None = None  # the uuid of the to-do this task measures
    pace: Pace | None = None  # `by:`; None: the kind's default, resolved when stored
    like: int | None = None  # `like:`, the task it resembles; checked when stored


@dataclass(frozen=True, slots=True)
class TaskChange:
    """`task t<N> done|dropped|continue|pause`, or `task done|dropped|pause` (`task_id` None):
    an end means the one task started this turn, else the only one open in the session; a
    pause means the only one open in the session."""

    task_id: int | None
    action: ChangeAction


@dataclass(frozen=True, slots=True)
class Estimate:
    """`estimate "<title>" <kind> <duration> [options]`: a start's words, opening no task."""

    start: TaskStart


@dataclass(frozen=True)
class Marker:
    mode: ModeSwitch | None
    ignored: tuple[str, ...]  # segments not acted on, in order, for the log
    wait: int | None = None  # minutes: the reply window after this stop
    tasks: tuple[TaskStart | TaskChange, ...] = ()  # in line order


def parse_marker(message: str | None, *, today: date) -> Marker | None:
    """The marker on the message's last line, or None when there is none."""
    last = marker_line(message)
    if last is None:
        return None
    segments = line_segments(last)
    modes = [s for s, _ in segments if s.split()[0] == "mode"]
    waits = [s for s, _ in segments if s.split()[0] == "wait"]
    switch = _mode(modes[0], today) if len(modes) == 1 else None
    wait = _wait(waits[0]) if len(waits) == 1 else None
    ignored: list[str] = []
    tasks: list[TaskStart | TaskChange] = []
    for segment, task in segments:
        word = segment.split()[0]
        if isinstance(task, Estimate):
            continue  # opens no task, and nothing to log
        if task is not None:
            tasks.append(task)
        elif word == "mode":
            if switch is None:
                ignored.append(segment)
        elif word == "wait":
            if wait is None:
                ignored.append(segment)
        else:
            ignored.append(segment)
    return Marker(switch, tuple(ignored), wait, tuple(tasks))


def marker_line(message: str | None) -> str | None:
    """The message's last non-blank line, as written, when it is a marker line: it starts with
    `memjoin:`, isn't indented as code and isn't inside a code block. Else None."""
    lines = [line for line in (message or "").splitlines() if line.strip()]
    if not lines or not lines[-1].strip().startswith(PREFIX) or _indented(lines[-1]):
        return None
    fences = sum(1 for line in lines[:-1] if _FENCE.match(line.lstrip()))
    if fences % 2 or _open_fence(lines[:-1]):
        return None
    return lines[-1]


def line_segments(line: str) -> list[tuple[str, TaskStart | TaskChange | Estimate | None]]:
    """A marker line's segments in order, each with the task or estimate it counts as: None
    when it is neither, can't be read, or comes after `MAX_TASKS` read tasks (`MAX_ESTIMATES`
    read estimates). Empty when the line isn't a marker line, or is indented as code. The one
    reading of task and estimate segments, for the Stop hook and the display."""
    if _indented(line):
        return []
    line = line.strip()
    if not line.startswith(PREFIX):
        return []
    segments = [s.strip() for s in _split(line.removeprefix(PREFIX))]
    found: list[tuple[str, TaskStart | TaskChange | Estimate | None]] = []
    counted = estimates = 0
    for segment in segments:
        if not segment.strip("· "):  # drop segments made only of separators
            continue
        word = segment.split()[0]
        task: TaskStart | TaskChange | Estimate | None = None
        if word in ("task+", "task") and counted < MAX_TASKS:
            task = _task_start(segment) if word == "task+" else _task_change(segment)
            counted += task is not None
        elif word == "estimate" and estimates < MAX_ESTIMATES:
            start = _task_start(segment, _ESTIMATE)
            task = None if start is None else Estimate(start)
            estimates += task is not None
        found.append((segment, task))
    return found


def _indented(line: str) -> bool:
    """Leading whitespace of 4 columns or more, tabs to the next multiple of 4."""
    lead = line[: len(line) - len(line.lstrip())]
    return len(lead.expandtabs(4)) >= 4


def _open_fence(lines: list[str]) -> bool:
    """A fence still open after these lines, as Markdown pairs them: the same character, at
    least as long, with only spaces after it, closes."""
    opened: str | None = None  # the opening fence's run, e.g. "````"
    for line in lines:
        text = line.strip()
        found = _FENCE.match(text)
        if found is None:
            continue
        run = found[1]
        if opened is None:
            opened = run
        elif run[0] == opened[0] and len(run) >= len(opened) and text == run:
            opened = None
    return opened is not None


def _split(body: str) -> list[str]:
    """On ` · ` outside straight double quotes."""
    parts, start, inside, i = [], 0, False, 0
    while i < len(body):
        if body[i] == '"':
            inside = not inside
        elif not inside and body.startswith(SEPARATOR, i):
            parts.append(body[start:i])
            i += len(SEPARATOR)
            start = i
            continue
        i += 1
    parts.append(body[start:])
    return parts


def _wait(segment: str) -> int | None:
    match = _WAIT.fullmatch(" ".join(segment.split()))
    if match is None:
        return None
    try:
        return parse_duration(match[1])
    except ValueError:
        return None


def _task_change(segment: str) -> TaskChange | None:
    match = _TASK_CHANGE.fullmatch(" ".join(segment.split()))
    if match is None:
        return None
    action = _ACTIONS[match[2]]
    if match[1] is None:  # no id: an end or a pause; `Tasks.apply` finds the task
        return None if action == "continue" else TaskChange(None, action)
    try:
        kind, task_id = parse_display_id(match[1])
    except ValueError:
        return None
    if kind is not RecordKind.TASK:
        return None
    return TaskChange(task_id, action)


def _task_start(segment: str, pattern: re.Pattern[str] = _TASK_START) -> TaskStart | None:
    """A `task+` segment, or with `_ESTIMATE` an `estimate` one: the same words after it."""
    match = pattern.fullmatch(segment)
    if match is None or (match[2] and not match[2][0].isspace()):
        return None
    title = match[1].strip()
    if not 1 <= len(title) <= MAX_TITLE or not title.isprintable():
        return None
    words = match[2].split()
    if len(words) < 2 or words[0] not in TASK_KINDS:
        return None
    try:
        minutes = parse_duration(words[1])
    except ValueError:
        return None
    options: dict[str, str] = {}
    for word in words[2:]:
        name, _, value = word.partition(":")
        if name not in ("in", "todo", "by", "like") or name in options:
            return None
        if not value and name != "like":
            return None
        options[name] = value
    by = options.get("by")
    pace = next((p for p in PACES if p == by), None)
    if by is not None and pace is None:
        return None
    todo = options.get("todo")
    if todo is not None and not _UUID.fullmatch(todo):
        return None
    domain = options.get("in")
    if domain is not None:
        domain = domain.lower()  # as domain names are stored (not casefold: ß stays)
        if len(domain) > MAX_DOMAIN or not domain.isprintable() or '"' in domain:
            return None
    return TaskStart(title, words[0], minutes, domain, todo, pace, _like(options.get("like")))


def _like(value: str | None) -> int | None:
    """The task id named, else None: a bad hint costs only the hint (see the module doc)."""
    if value is None:
        return None
    try:
        kind, task_id = parse_display_id(value)
    except ValueError:
        return None
    return task_id if kind is RecordKind.TASK else None


def _mode(segment: str, today: date) -> ModeSwitch | None:
    match = _MODE.fullmatch(" ".join(segment.split()))
    if match is None:
        return None
    until = None
    if match[3] is not None:
        try:
            until = date.fromisoformat(match[3])
        except ValueError:
            return None
        if until <= today:
            return None
    mode: Literal["build", "learn"] = "build" if match[1] == "build" else "learn"
    return ModeSwitch(mode, everywhere=match[2] is not None, until=until)
