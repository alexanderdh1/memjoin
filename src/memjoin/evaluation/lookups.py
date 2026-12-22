"""The look-up trial's counter: how often Claude looked records up itself, how long that took
and which questions it skipped, from Claude Code's transcripts (docs/progress.md, "Look-up mode:
the build", points 6.3 to 6.5). Reads only; runs no model; the report holds no prompt text.

What is counted:
- **A turn** is a prompt the user typed and Claude answered, up to the next prompt, slash
  command, or message from elsewhere (another agent, a finished background task). Its model is
  the one of its first real reply, since `/model` can change midway. What counts as typed is
  `core.transcript_reader`'s rule. A message typed while Claude works is no turn: it is
  answered inside another one. It ends that turn's credit and is counted as `mid_turn`.
- **Looked up:** the main session called `recall` or `get_learner_context` in the turn. A
  subagent's call doesn't count.
- **The wait** runs from the prompt to the first look-up's result; the search is the part from
  the call to the result. A prompt that waited in the queue, a call without a result and a row
  without a time are not timed.
- **The way** the records came: `look-up` when the window has the look-up sentence, `push` when
  it has not, `both` from the first prompt that got records in a window with the sentence (the
  setting was switched back there). Only `look-up` turns are judged. Known gap: prompts after a
  switch back and before the first pushed record still look like look-up mode; end the range
  with `--until`.
- **A question** ends with `?` or starts with a question word; everything else is an order.
- A fork repeats its parent's rows with the same `uuid`s: each is read once per folder, in the
  file whose name sorts first. A fork made in the middle of an answer can so cost that one turn
  its look-up.

Whether a skipped question *needed* a record can't be seen here. The report says when the
skips are too few to matter even if all were wrong; else they are read with `--skipped`, on the
user's machine, never into a file.
"""

import json
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, tzinfo
from pathlib import Path
from typing import Any, Literal

from memjoin.core.push import HEADER
from memjoin.core.transcript_reader import entry_time, read_transcript

Way = Literal["look-up", "push", "both"]

# The end of the server's look-up sentence (`adapters.mcp.server.LOOK_UP`; a test keeps them
# alike). The bench's wordings differ only before it, so its transcripts can be read too.
SENTENCE = "use what applies and ignore the rest"
_LOOK_UP = re.compile(r"mcp__(?:plugin_memjoin_)?memjoin__(?:recall|get_learner_context)")
_SERVER = re.compile(r"## (?:plugin:memjoin:)?memjoin\s*$")  # an instructions block's first line
_COMMAND = re.compile(r"/[A-Za-z][\w:.-]*(?=\s|$)")  # `/compact`, not a path
_FLAGS = ("isMeta", "isCompactSummary", "isSidechain")
_QUESTION_WORDS = frozenset(
    [
        *("what", "which", "who", "whom", "whose", "when", "where", "why", "how"),  # English
        *("hvad", "hvilken", "hvilket", "hvilke", "hvem", "hvis"),  # Danish
        *("hvornår", "hvor", "hvorfor", "hvordan"),
    ]
)
_CLOSING = " \t\r\n\"')]*_`\u201d\u2019"  # what may follow a question mark

JUDGED = ("opus", "fable")  # the trial's models (owner, 2026-12-20); others are counted apart
ENOUGH = 20  # timed questions before a model's seconds are judged; the latest ones for the alarm
ALARM_SHARE = 0.8
WRONG_SHARE = 0.1  # at most this share of questions wrongly skipped, to pass
PASS_S, STOP_S, SEARCH_S = 4.0, 5.0, 1.0
DAYS, QUESTIONS = 5, 50
_CUT = 120


@dataclass(frozen=True)
class Turn:
    session: str
    line: int  # 0-based, as in `core.transcript_reader`
    text: str
    at: datetime  # the prompt's time, in the zone the days are counted in
    model: str
    way: Way
    looked: bool
    wait: float | None
    search: float | None
    compacted: bool  # after a compaction in its window

    @property
    def day(self) -> date:
        return self.at.date()

    @property
    def question(self) -> bool:
        return is_question(self.text)


@dataclass(frozen=True)
class Found:
    turns: list[Turn]
    mid_turn: int  # messages typed while Claude worked
    undated: int  # prompts without a readable time: on no day, so not counted


def is_question(text: str) -> bool:
    if text.rstrip(_CLOSING).endswith("?"):
        return True
    first = re.match(r"\W*(\w+)", text)
    return first is not None and first[1].casefold() in _QUESTION_WORDS


def read_folder(
    folder: Path,
    *,
    zone: tzinfo | None = None,
    since: date | None = None,
    until: date | None = None,
    sdk: bool = False,
) -> Found:
    """The turns of every session in a Claude Code `projects` folder whose prompt falls on
    `since` to `until` (both included; days in `zone`, None: this machine's). `sdk`: prompts a
    program sent count too (test runs)."""
    if not folder.is_dir():
        raise ValueError(f"no folder {folder}")
    seen: set[str] = set()
    sessions = [_Session(path, zone, seen, sdk) for path in sorted(folder.glob("*/*.jsonl"))]

    def inside(day: date) -> bool:
        return (since is None or day >= since) and (until is None or day <= until)

    return Found(
        [t for s in sessions for t in s.turns if inside(t.day)],
        mid_turn=sum(inside(day) for s in sessions for day in s.mid_turn),
        undated=sum(s.undated for s in sessions),
    )


@dataclass
class _Open:
    """The turn being read."""

    line: int
    text: str
    at: datetime
    timed: bool
    way: Way
    compacted: bool
    model: str | None = None
    calls: dict[str, datetime | None] = field(default_factory=dict)
    answered: bool = False  # the first look-up's result is in
    wait: float | None = None
    search: float | None = None


class _Session:
    """One transcript, read row by row."""

    def __init__(self, path: Path, zone: tzinfo | None, seen: set[str], sdk: bool) -> None:
        self.turns: list[Turn] = []
        self.mid_turn: list[date] = []
        self.undated = 0
        self._name, self._zone, self._sdk = path.stem, zone, sdk
        self._sentence = self._records = self._compacted = False
        self._open: _Open | None = None
        typed = {
            line.line: line.text for line in read_transcript(path).lines if line.role == "user"
        }
        raw = path.read_bytes().decode("utf-8", errors="replace").removeprefix("\ufeff")
        for index, text in enumerate(raw.split("\n")[:-1]):
            try:
                row = json.loads(text)
            except ValueError, RecursionError:
                continue
            if isinstance(row, dict):
                uuid = row.get("uuid")
                repeated = isinstance(uuid, str) and uuid in seen
                if isinstance(uuid, str):
                    seen.add(uuid)
                self._row(index, row, typed.get(index), repeated)
        self._close()

    def _row(self, index: int, row: dict[str, Any], typed: str | None, repeated: bool) -> None:
        kind = row.get("type")
        if row.get("isCompactSummary") or row.get("subtype") == "compact_boundary":
            self._compacted = True
            self._close()
        elif kind == "attachment":
            self._attachment(row, typed, repeated)
        elif kind == "user":
            self._user(index, row, typed, repeated)
        elif kind == "assistant" and self._open and not any(row.get(f) for f in _FLAGS):
            self._reply(self._open, row)

    def _attachment(self, row: dict[str, Any], typed: str | None, repeated: bool) -> None:
        a = row.get("attachment")
        if not isinstance(a, dict):
            return
        kind = a.get("type")
        if kind == "mcp_instructions_delta":
            for block in _texts(a.get("addedBlocks")):
                if _SERVER.match(block.split("\n", 1)[0]):
                    now = SENTENCE in block
                    if now != self._sentence:  # a compaction repeats the block as it was
                        self._sentence, self._records = now, False
                    # a new window's first prompt comes before this row, its reply after
                    if self._open and self._open.model is None:
                        self._open.way = self._way()
        elif kind == "hook_additional_context" and a.get("hookEvent") == "UserPromptSubmit":
            lines = [line for text in _texts(a.get("content")) for line in text.split("\n")]
            if any(line.startswith(HEADER) for line in lines):
                self._records = True
                if self._open:
                    self._open.way = self._way()
        elif kind == "queued_command":  # a user's message, or an agent's or a task's
            self._close()
            at = entry_time(row)
            if typed is not None and not repeated and at is not None:
                self.mid_turn.append(at.astimezone(self._zone).date())

    def _user(self, index: int, row: dict[str, Any], typed: str | None, repeated: bool) -> None:
        origin = row.get("origin")
        content = row["message"].get("content") if isinstance(row.get("message"), dict) else None
        if typed is None and self._sdk and row.get("promptSource") == "sdk":
            typed = content if isinstance(content, str) else None
        if typed is None:
            if isinstance(origin, dict) and origin.get("kind") != "human":
                self._close()  # another agent or a background task takes over
            elif self._open and isinstance(content, list):
                self._results(self._open, content, entry_time(row))
            return
        self._close()
        if repeated or _COMMAND.match(typed):
            return
        at = entry_time(row)
        if at is None:
            self.undated += 1
            return
        timed = row.get("promptSource") != "queued"
        self._open = _Open(index, typed, at, timed, self._way(), self._compacted)

    def _way(self) -> Way:
        if not self._sentence:
            return "push"
        return "both" if self._records else "look-up"

    def _reply(self, turn: _Open, row: dict[str, Any]) -> None:
        message = row.get("message")
        if not isinstance(message, dict):
            return
        model = message.get("model")
        if not isinstance(model, str) or model == "<synthetic>":
            return
        turn.model = turn.model or model
        for part in _parts(message.get("content")):
            name, call = part.get("name"), part.get("id")
            if part.get("type") != "tool_use" or not isinstance(call, str):
                continue
            if isinstance(name, str) and _LOOK_UP.fullmatch(name):
                turn.calls[call] = entry_time(row)

    def _results(self, turn: _Open, content: list[Any], at: datetime | None) -> None:
        for part in _parts(content):
            call = part.get("tool_use_id")
            if part.get("type") != "tool_result" or not isinstance(call, str):
                continue
            if turn.answered or call not in turn.calls:
                continue
            turn.answered = True
            if turn.timed:
                turn.wait, turn.search = _seconds(turn.at, at), _seconds(turn.calls[call], at)

    def _close(self) -> None:
        turn, self._open = self._open, None
        if turn is None or turn.model is None:  # never answered: a limit, or stopped at once
            return
        self.turns.append(
            Turn(
                session=self._name,
                line=turn.line,
                text=turn.text,
                at=turn.at.astimezone(self._zone),
                model=turn.model,
                way=turn.way,
                looked=bool(turn.calls),
                wait=turn.wait,
                search=turn.search,
                compacted=turn.compacted,
            )
        )


def _texts(value: object) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return [v for v in values if isinstance(v, str)]


def _parts(content: object) -> Iterator[dict[str, Any]]:
    yield from (p for p in content if isinstance(p, dict)) if isinstance(content, list) else ()


def _seconds(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None or end < start:
        return None
    return round((end - start).total_seconds(), 3)


# --- the report ---


def report(found: Found) -> str:
    """Totals as Markdown, with the trial's limits applied. No prompt text."""
    judged = [t for t in found.turns if t.way == "look-up"]
    out = ["# Look-ups", ""]
    if judged:
        out += _table(judged)
        out += _beside(judged)
        out += ["", "## Limits", ""]
        out += _limits([t for t in judged if t.question])
    else:
        out.append("no prompts in look-up mode")
    ways = Counter(t.way for t in found.turns)
    out += ["", f"not judged: {ways['push']} prompts with the push, {ways['both']} with both"]
    out.append(f"typed while Claude worked, not counted: {found.mid_turn}")
    out.append(f"prompts without a time, not counted: {found.undated}")
    return "\n".join(out) + "\n"


def _table(turns: list[Turn]) -> list[str]:
    out = [
        "| Questions by model | Asked | Looked up | Share | Timed | Median wait | Slowest "
        "| Median search |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, asked in _by_model(t for t in turns if t.question):
        waits = [t.wait for t in asked if t.wait is not None]
        searches = [t.search for t in asked if t.search is not None]
        hits = sum(t.looked for t in asked)
        cells = [
            _short(model),
            str(len(asked)),
            str(hits),
            _share(hits, len(asked)),
            str(len(waits)),
            f"{statistics.median(waits):.1f} s" if waits else "-",
            f"{max(waits):.1f} s" if waits else "-",
            f"{statistics.median(searches):.2f} s" if searches else "-",
        ]
        out.append(f"| {' | '.join(cells)} |")
    return out


def _beside(turns: list[Turn]) -> list[str]:
    def counts(chosen: Callable[[Turn], bool], end: str) -> str:
        parts = [
            f"{_short(model)} {sum(t.looked for t in some)} of {len(some)}"
            for model, some in _by_model(t for t in turns if chosen(t))
        ]
        return f"{' · '.join(parts)} {end}" if parts else "none"

    return [
        "",
        f"orders: {counts(lambda t: not t.question, 'looked up')}",
        "after a compaction: "
        f"{counts(lambda t: t.question and t.compacted, 'questions looked up')}",
    ]


def _limits(questions: list[Turn]) -> list[str]:
    ours = [t for t in questions if _is_judged(t.model)]
    days = len({t.day for t in ours})
    out = [
        f"- trial so far: {days} of {DAYS} days with questions, "
        f"{len(ours)} of {QUESTIONS} questions"
    ]
    for model, asked in _by_model(questions):
        name = _short(model)
        if not _is_judged(model):
            out.append(f"- {name}: counted apart, no limit applies")
            continue
        waits = [t.wait for t in asked if t.wait is not None]
        searches = [t.search for t in asked if t.search is not None]
        out.append(f"- {name}: seconds: {_seconds_verdict(waits)}")
        if len(searches) >= ENOUGH and statistics.median(searches) > SEARCH_S:
            out.append(f"- {name}: search: STOP (median over {SEARCH_S:.0f} s)")
        skipped = sum(not t.looked for t in asked)
        few = skipped <= WRONG_SHARE * len(asked)
        rest = "few enough even if all were wrong" if few else "read them (--skipped)"
        out.append(
            f"- {name}: skipped {skipped} of {len(asked)} ({_share(skipped, len(asked))}): {rest}"
        )
        last = sorted(asked, key=lambda t: t.at)[-ENOUGH:]
        hits = sum(t.looked for t in last)
        if len(last) == ENOUGH and hits < ALARM_SHARE * ENOUGH:
            out.append(
                f"- ALARM {name}: {hits} of the last {ENOUGH} questions looked up "
                f"(since {last[0].day}); read the skipped ones (--skipped)"
            )
    return out


def _seconds_verdict(waits: list[float]) -> str:
    if len(waits) < ENOUGH:
        return f"too few ({len(waits)} of {ENOUGH} timed)"
    median = statistics.median(waits)
    if median > STOP_S:
        return f"STOP (median over {STOP_S:.0f} s)"
    if median > PASS_S:
        return "between the pass and the stop limit"
    return f"within the limit (median {PASS_S:.0f} s or less)"


def skipped(found: Found) -> str:
    """The questions in look-up mode without a look-up, one line each, to read on screen."""
    out = []
    for t in sorted(found.turns, key=lambda t: t.at):
        if t.way == "look-up" and t.question and not t.looked:
            text = " ".join(t.text.split())
            text = text if len(text) <= _CUT else text[: _CUT - 1] + "…"
            out.append(f"{t.day} {_short(t.model)} {t.session[:8]}#{t.line}: {text}")
    return "\n".join(out or ["no skipped questions"]) + "\n"


def _by_model(turns: Iterable[Turn]) -> list[tuple[str, list[Turn]]]:
    """Most turns first."""
    groups: dict[str, list[Turn]] = defaultdict(list)
    for turn in turns:
        groups[turn.model].append(turn)
    return sorted(groups.items(), key=lambda g: (-len(g[1]), g[0]))


def _is_judged(model: str) -> bool:
    return any(name in model for name in JUDGED)


def _short(model: str) -> str:
    return model.removeprefix("claude-")


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f} %"
