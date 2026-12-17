"""The start line (slice 5 cycle 18a; owner, 2026-11-05, proposal A). Pure: parsed transcript
lines in, text out.

A task Claude does inside one turn would otherwise be declared on the reply's last line, after
the work: an estimate in hindsight. So Claude may open its reply with the line instead. The
Stop hook reads the turn's **first text, written before any tool use**, from the transcript; a
`memjoin: task+ …` first line there is a forecast.

- **The turn:** it begins after the latest `user` line that isn't a tool result or a meta,
  sidechain or compaction line. Any such line counts, not only a typed prompt (a notification
  or hand-back starts a turn too), so the text found never reaches back into an earlier turn.
- **The first text:** the turn's first text block in its non-sidechain, non-synthetic
  `assistant` lines, if no working tool use comes before it. Thinking blocks don't count, and
  neither do the read-only lookups in `LOOKUP_TOOLS` (exact names; 2026-11-16, the `tasks`
  plugin's to-do lookup comes first). Any other tool use, or one without a string name, ends
  the look. Lines timestamped before `since` (the turn's prompt time from
  the hooks) are skipped, a second guard against reaching back.
- **The lines:** the text's first non-blank line when it starts with `memjoin:`, and its last
  one when it is a marker line (`task_lines`; the last one since 2026-12-15: Claude often
  closes a text with the line, and 23 tasks were lost). Their task segments
  count, starts and changes alike, at the turn's prompt (2026-12-14, the t304 finding: a
  `task t7 continue` there, as the instructions ask, was ignored); a mode, a wait or an
  unreadable segment is returned by first word for the log. When the start text is
  the reply's single line, only its starts count there: the Stop applies the rest
  as the last line; a longer one's last line is the Stop's alone (`turn_start_lines`).
  `start_line_tasks` keeps the starts only, for the marker report and an Esc'd turn's start.
- **Mid-turn task lines** (plan 0012; owner, 2026-11-17): the same two lines of any later
  text in the turn, at that text's timestamp; their starts and ends both count
  (`turn_task_lines`, `line_items`). Not the start text's, and not the last line of the turn's
  last text when it is the reply's last line (the Stop applies that one).
- **A last text not in the transcript yet** (2026-12-15; t203): the Stop hook can run before
  Claude Code has written the reply's last text to the file, so a task line that opened it was
  lost. The Stop's payload holds that text: it is added as the turn's last one, at the Stop
  (`_unwritten`).
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TypeGuard

from memjoin.core.marker import PREFIX, TaskChange, TaskStart, marker_line, parse_marker
from memjoin.core.transcript_end import Upto, read_tail
from memjoin.core.turn_waits import entry_time

_FLAGS = ("isMeta", "isSidechain", "isCompactSummary")
MID_TURN_LINES = 20  # at most this many mid-turn task lines per Stop, the first ones

# Tool uses that do no work on the task, so a start line after them is still a forecast
# (2026-11-16, seen live in s77: the `tasks` plugin tells Claude to look the to-do up before
# the start line). Exact names only. A name joins only if the tool is read-only and does no
# work on the task: loading a tool's schema, listing to-dos, reading memory.
_MARK = PREFIX.encode()
LOOKUP_TOOLS = frozenset(
    {
        "ToolSearch",
        "mcp__plugin_tasks_tasks__list_tasks",
        "mcp__plugin_memjoin_memjoin__recall",
        "mcp__plugin_memjoin_memjoin__get_learner_context",
    }
)


def turn_start_text(entries: Iterable[object], *, since: datetime) -> str | None:
    """The current turn's first text, written before any working tool use (`LOOKUP_TOOLS`
    aside); None if there is none.
    Nothing counts before the first turn opener: a tail that starts mid-turn finds nothing."""
    texts, first = _turn_texts(entries, since=since)
    return None if first is None else texts[first].text


def turn_start_lines(
    entries: Iterable[object],
    *,
    since: datetime,
    last: str | None = None,
    stopped: datetime | None = None,
) -> list[tuple[str, bool]]:
    """The task lines of the current turn's start text (`turn_start_text`), in order, each with
    whether the Stop applies it too, as the reply's last line. That is so only for a start text
    of one line (its starts are forecasts all the same); a longer one's last line, when it is
    the reply's, was written after the work: the Stop's alone, so it isn't here. `last` and
    `stopped`: see `turn_task_lines`."""
    texts, first = _turn_texts(entries, since=since, last=last, stopped=stopped)
    if first is None:
        return []
    single = len(_lines(texts[first].text)) == 1
    found = _read_lines(texts, first, last)
    return [(line, stops) for line, stops in found if single or not stops]


def interrupted_start_texts(
    entries: Iterable[object], *, since: datetime, until: datetime
) -> list[tuple[datetime, str]]:
    """The start texts of the turns an Esc ended (owner, 2026-11-27; s85): an Esc ends a turn
    with no Stop, so the next Stop reads its start line. A turn is ended by an Esc when a user
    line whose text starts with Claude Code's interrupt line comes after its opener, before the
    next opener that isn't one (the plain interrupt line is itself an opener; one sharing a
    tool result's line is not). Each such turn's start text by the start line's own rule, kept
    when its line is stamped in [since, until): since, the first prompt after the previous Stop;
    until, this turn's prompt. Returns (that line's timestamp, the text), in transcript order.
    Nothing counts before the first opener (a tail cut mid-turn), and a turn a mid-turn
    hand-back split loses its start line (the Esc ends the later part)."""
    if until.tzinfo is None or until.utcoffset() is None:
        raise ValueError("`until` must be timezone-aware")
    if since.tzinfo is None or since.utcoffset() is None:
        raise ValueError("`since` must be timezone-aware")
    found: list[tuple[datetime, str]] = []
    turn: list[Mapping[str, Any]] = []  # the current turn's lines, its opener first
    ended = False  # an interrupt line came in it

    def close() -> None:
        if not (turn and ended):
            return
        texts, first = _turn_texts(turn, since=since)
        if first is not None and texts[first].at < until:
            found.append((texts[first].at, texts[first].text))

    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        esc = is_interrupt(entry)
        if esc and turn:
            ended = True
        if opens_turn(entry) and not esc:
            close()
            turn, ended = [entry], False
        elif turn and not esc:
            turn.append(entry)
    close()
    return found


def turn_task_lines(
    entries: Iterable[object],
    *,
    since: datetime,
    last: str | None = None,
    stopped: datetime | None = None,
) -> list[tuple[datetime, str]]:
    """The current turn's mid-turn task lines (plan 0012), in transcript order: for each text
    block, its timestamp and each of its task lines (`task_lines`).
    Not among them: the start text's (by position: an equal text later has lines of its
    own), and the last line of the turn's last text when it equals the last non-blank line of
    `last`, the reply the Stop's payload holds (the Stop applies that one as the last line).
    `stopped`, the Stop's instant: a reply the transcript doesn't hold yet counts as the turn's
    last text, then. The hook applies the first `MID_TURN_LINES` of them."""
    texts, first = _turn_texts(entries, since=since, last=last, stopped=stopped)
    return [(texts[n].at, line) for n, line in _mid_turn(texts, first, last)]


def read_blocks(
    entries: Iterable[object], *, since: datetime, last: str | None = None
) -> tuple[Mapping[str, Any] | None, list[Mapping[str, Any]]]:
    """The text blocks the Stop hook reads task lines from, as the transcript's own objects
    (so a caller tells equal texts apart by identity): the start line's block, and the
    mid-turn ones it applies, the first `MID_TURN_LINES` (`memjoin markers`, plan 0012)."""
    texts, first = _turn_texts(entries, since=since)
    mids = [texts[n].block for n, _ in _mid_turn(texts, first, last)[:MID_TURN_LINES]]
    return (None if first is None else texts[first].block), mids


def task_lines(text: str | None) -> list[str]:
    """A text's task lines as written, in order: its first non-blank line when it starts with
    `memjoin:`, and its last one, when it is another line, if it is a marker line (not in a
    code block). `line_items` reads each."""
    lines = _lines(text)
    found = lines[:1] if lines and lines[0].strip().startswith(PREFIX) else []
    closing = marker_line(text) if len(lines) > 1 else None
    return found if closing is None else [*found, closing]


def line_items(
    text: str | None, *, today: date
) -> tuple[tuple[TaskStart | TaskChange, ...], tuple[str, ...]]:
    """The task segments on the text's first non-blank line, in order, and the first words of
    what was ignored there (a mode, a wait, then what didn't parse; a readable estimate is
    neither, since it opens no task: plan 0014). The line goes to
    `parse_marker` as written, so an indented one is code there too (wave 2, A3.13)."""
    lines = _lines(text)
    if not lines or not lines[0].strip().startswith(PREFIX):
        return (), ()
    marker = parse_marker(lines[0], today=today)
    if marker is None:
        return (), ()
    ignored = ["mode"] if marker.mode else []
    ignored += ["wait"] if marker.wait is not None else []
    ignored += [(segment.split() or ["?"])[0] for segment in marker.ignored]
    return tuple(marker.tasks), tuple(ignored)


def start_line_tasks(
    text: str | None, *, today: date
) -> tuple[tuple[TaskStart, ...], tuple[str, ...]]:
    """The task starts on the text's first line, and the first words of what was ignored: on
    the start line each changed task too, as `task`, first."""
    items, ignored = line_items(text, today=today)
    starts = tuple(t for t in items if isinstance(t, TaskStart))
    changes = tuple("task" for t in items if not isinstance(t, TaskStart))
    return starts, changes + ignored


@dataclass(frozen=True)
class _Text:
    at: datetime  # its line's timestamp
    text: str
    block: Mapping[str, Any]  # the transcript's own block


def _turn_texts(
    entries: Iterable[object],
    *,
    since: datetime,
    last: str | None = None,
    stopped: datetime | None = None,
) -> tuple[list[_Text], int | None]:
    """The current turn's text blocks, in order, and the index of the start line's block: the
    first text before any working tool use (None if none). With `stopped`, a reply (`last`)
    the entries don't hold yet comes last, at that instant (`_unwritten`)."""
    if since.tzinfo is None or since.utcoffset() is None:
        raise ValueError("`since` must be timezone-aware")
    texts: list[_Text] = []
    first: int | None = None
    said: set[str] = set()  # every text of Claude's in the entries, earlier turns' too
    opened = looking = False  # nothing counts before the first opener (a tail cut mid-turn)
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        kind = entry.get("type")
        if kind == "user" and _opens_turn(entry):
            texts, first, opened, looking = [], None, True, True
            continue
        if kind != "assistant" or is_skipped(entry):
            continue
        said.update(b["text"].strip() for b in _content(entry) if isinstance(b.get("text"), str))
        if not opened:
            continue
        at = entry_time(entry)
        if at is None or at < since:
            continue
        for block in _content(entry):
            if block.get("type") == "tool_use":
                name = block.get("name")
                if not (isinstance(name, str) and name in LOOKUP_TOOLS):
                    looking = False
            elif block.get("type") == "text" and isinstance(block.get("text"), str):
                if looking:
                    first, looking = len(texts), False
                texts.append(_Text(at, block["text"], block))
    if opened and last is not None and stopped is not None and _unwritten(last, texts, said):
        if looking:
            first = len(texts)
        texts.append(_Text(stopped, last, {}))
    return texts, first


def _unwritten(last: str, texts: list[_Text], said: set[str]) -> bool:
    """Whether the Stop's reply is missing from the transcript read: no text there equals it (a
    payload may repeat an earlier turn's), and the turn's last text is no part of it (a reply
    of several blocks, joined in the payload): it doesn't end with that text, nor begin with
    the same line. In doubt it counts as written, so no task line is ever read twice."""
    reply = _lines(last)
    if not reply or last.strip() in said:
        return False
    latest = _lines(texts[-1].text) if texts else []
    if not latest:
        return True
    return latest[0].strip() != reply[0].strip() and not last.strip().endswith(
        texts[-1].text.strip()
    )


def _mid_turn(texts: list[_Text], first: int | None, last: str | None) -> list[tuple[int, str]]:
    """The mid-turn task lines, each with its text's index (see `turn_task_lines`)."""
    return [
        (n, line)
        for n in range(len(texts))
        if n != first
        for line, stops in _read_lines(texts, n, last)
        if not stops
    ]


def _read_lines(texts: list[_Text], n: int, last: str | None) -> list[tuple[str, bool]]:
    """Text `n`'s task lines, each with whether it is the Stop's: the last line of the turn's
    last text, equal to the marker line the Stop reads in the reply (a reply of several blocks
    can hide it in an earlier block's open fence: then it is read here)."""
    lines, reply = _lines(texts[n].text), marker_line(last)
    found = [(line, False) for line in task_lines(texts[n].text)]
    if not (found and reply and n == len(texts) - 1):
        return found
    if found[-1][0] == lines[-1] and lines[-1].strip() == reply.strip():
        found[-1] = (found[-1][0], True)
    return found


def _lines(text: str | None) -> list[str]:
    return [line for line in (text or "").splitlines() if line.strip()]


TAIL_BYTES = 2 * 1024 * 1024  # a turn's lines, read from the end of the live transcript
TAIL_LIMIT = 32 * 1024 * 1024  # how far back a long turn is followed (wave 2, A3.5)


def tail_entries(
    path: Path,
    *,
    max_bytes: int = TAIL_BYTES,
    limit: int = TAIL_LIMIT,
    reach: datetime | None = None,
    last: str | None = None,
    end: int | None = None,
) -> list[object]:
    """The parsed lines of the transcript's last `max_bytes` (a cut first line is dropped;
    unreadable lines are skipped), read further back, four times as far each time up to
    `limit`, while they hold no line that opens a turn: a long turn (big tool output) pushed
    its start line out of the tail and the task was lost (wave 2, A3.5). With `reach` (an
    interrupted turn's prompt, 2026-11-27), also while they hold no line stamped before it,
    so a long turn after an Esc can't push the Esc'd turn out. A missing or unreadable file
    gives none: the start line is then lost, never guessed. Bytes without a `memjoin:` aren't
    parsed, unless the Stop's reply (`last`) opens with one: the file may not have it yet.
    With `end`, the file is its first `end` bytes, and one that can't be read raises."""
    window = max_bytes
    expected = any(line.strip().startswith(PREFIX) for line in _lines(last)[:1])
    while True:
        read = read_tail(Upto(path, end), window)
        if read is None:
            return []
        data, size = read
        further = size > window and window < limit
        if further and not _may_open_a_turn(data):
            window = min(window * 4, limit)  # the turn starts further back: no parse yet
            continue
        marked = expected or _MARK in data  # every task line holds it
        if not marked and (reach is None or not further):
            return []
        # each step parses its whole window again; with `reach` only after an Esc whose turn
        # lies further back, so a rare Stop may parse up to about 40 MB in all
        entries = _parse(data, cut=size > window)
        if not further or (
            any(opens_turn(e) for e in entries) and (reach is None or _reaches(entries, reach))
        ):
            return entries if marked else []
        window = min(window * 4, limit)


def _reaches(entries: list[object], reach: datetime) -> bool:
    """Whether a line stamped before `reach` is among the entries."""
    for entry in entries:
        if isinstance(entry, Mapping):
            at = entry_time(entry)
            if at is not None and at < reach:
                return True
    return False


INTERRUPT = "[Request interrupted by user"  # Claude Code's line for an Esc (no Stop fires)
INTERRUPT_TAIL = 256 * 1024  # an Esc or a reply's end sits near the end while a turn runs


def turn_over_after(path: Path, since: datetime, *, end: int | None = None) -> bool | None:
    """Whether the transcript's tail shows that the turn whose prompt came at `since` is over,
    though no Stop came: an Esc's interrupt line (wave 2, A3.R1; seen live in s69) or the end
    of a reply (an assistant line with stop reason `end_turn`, `stop_sequence` or `refusal`,
    synthetic ones too, as after an API error: a Stop that never came), stamped after it.
    None when the file is missing or unreadable: nothing is known. A line pushed out of the
    last `INTERRUPT_TAIL` bytes says no, which keeps the mid-turn rule. A message typed or
    delivered while Claude works shows neither: Claude Code fires the prompt hook when it is
    queued and writes its line only when it is delivered (2026-12-02, s95 and s136), so the
    turn still runs (owner, 2026-12-02). `end` as for `tail_entries`."""
    read = read_tail(Upto(path, end), INTERRUPT_TAIL)
    if read is None:
        return None
    data, size = read
    if not any(marker in data for marker in _OVER):
        return False
    for entry in _parse(data, cut=size > INTERRUPT_TAIL):
        if not (is_interrupt(entry) or _ends_reply(entry)):
            continue
        at = entry_time(entry)
        # `since` is a stored prompt time, cut to whole seconds: a line within that second may
        # be an earlier turn's, so only a later second counts (missing one there loses nothing)
        if at is not None and at >= since + timedelta(seconds=1):
            return True
    return False


_REPLY_ENDS = ("end_turn", "stop_sequence", "refusal")  # `max_tokens` may be continued
_OVER = (INTERRUPT.encode(), *(f'"{r}"'.encode() for r in _REPLY_ENDS))


def _ends_reply(entry: object) -> TypeGuard[Mapping[str, Any]]:
    """Whether a transcript line is the end of a main-thread reply (not a sidechain's)."""
    if not isinstance(entry, Mapping) or entry.get("type") != "assistant":
        return False
    if any(entry.get(flag) for flag in _FLAGS):
        return False
    message = entry.get("message")
    return isinstance(message, Mapping) and message.get("stop_reason") in _REPLY_ENDS


def is_interrupt(entry: object) -> TypeGuard[Mapping[str, Any]]:
    """Whether a transcript line is a user line holding Claude Code's interrupt text (an Esc):
    its string content, or any of its text blocks, starts with it."""
    if not isinstance(entry, Mapping) or entry.get("type") != "user":
        return False
    message = entry.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    texts: list[object] = [content] if isinstance(content, str) else []
    if isinstance(content, list):
        texts = [b.get("text") for b in content if isinstance(b, Mapping)]
    return any(isinstance(t, str) and t.startswith(INTERRUPT) for t in texts)


def _parse(data: bytes, *, cut: bool) -> list[object]:
    lines = data.split(b"\n")
    if cut:
        lines = lines[1:]  # began mid-line
    entries: list[object] = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except ValueError, RecursionError:
            continue
    return entries


_FLAGGED = (b'"isMeta":true', b'"isSidechain":true', b'"isCompactSummary":true')


def _may_open_a_turn(data: bytes) -> bool:
    """A cheap look, without parsing, for a user line that isn't a tool result, a meta, a
    sidechain or a compact summary: whether the turn may start in `data`. A wrong yes stops
    the read early (a start line lost, as before 2026-11-11); a wrong no reads further back.
    Tool output can't fool it: a `"type":"user"` inside a string is escaped."""
    for line in data.replace(b" ", b"").split(b"\n"):
        if b'"type":"user"' not in line or b'"type":"tool_result"' in line:
            continue
        if not any(flag in line for flag in _FLAGGED):
            return True
    return False


def opens_turn(entry: object) -> bool:
    """Whether a transcript line opens a turn (see the module rules)."""
    return isinstance(entry, Mapping) and entry.get("type") == "user" and _opens_turn(entry)


def _opens_turn(entry: Mapping[str, Any]) -> bool:
    if any(entry.get(flag) for flag in _FLAGS):
        return False
    message = entry.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, str):
        return True
    if not isinstance(content, list):
        return False
    return not any(isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content)


def is_skipped(entry: Mapping[str, Any]) -> bool:
    message = entry.get("message")
    return (
        any(entry.get(flag) for flag in _FLAGS)
        or bool(entry.get("isApiErrorMessage"))
        or not isinstance(message, Mapping)
        or message.get("model") == "<synthetic>"
    )


def _content(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    message = entry.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, Mapping)]
