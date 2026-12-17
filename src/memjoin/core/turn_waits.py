"""Waits inside a turn, read from a transcript copy (slice 5 cycle 7b; owner 2026-11-05;
progress.md "Waits inside a turn"). Pure: parsed JSON lines in, pause intervals out.

- **An approval a person answered is a pause:** a tool use whose result line carries
  `permissionDecision.source` starting with `user_` (`user_temporary`, `user_reject`, …): from
  the tool use's timestamp to the result's. Rules, hooks and the auto-mode classifier answer
  with other sources (`config`, `hook`): no pause. An unknown, odd or missing source is no
  pause, so a format change never hides work; so is one decision on a line with several
  results (ambiguous).
- **A question is the user's turn:** `AskUserQuestion` and `ExitPlanMode` (reading a plan
  before approving it), whatever their permission source: from the tool use to its result,
  all of it up to k·w, else only the first w; the rest is a pause.
- A tool use counts only in an `assistant` line and a result only in a `user` line (tool output
  is untrusted text). A result pairs with the latest earlier use of its id. Lines that don't
  fit (no matching use, an unusable or naive timestamp, a result not after its use) are skipped.
- **A hand-back** (`hand_back_times`; owner, 2026-12-15) is a prompt Claude Code wrote because
  Claude's own background work ended: a `user` line whose first text starts with
  `<task-notification>` (an agent, a workflow, a command) or `<agent-message from=` (an agent's
  report, also inside its "Another Claude session sent a message:" frame). The gap before it
  was a wait for Claude's work, not for the user (`core.active_time`). A message from another
  session of the user's (`<cross-session-message from=`) is not one: it can come any time.
- The pauses come back ascending and merged. Their bounds are used as given (milliseconds), so
  a task's total may differ from whole-minute arithmetic by the truncated fraction.
"""

import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from memjoin.core.active_time import WINDOW, Interval, K, merge

QUESTION_TOOLS = frozenset({"AskUserQuestion", "ExitPlanMode"})


def entry_time(entry: Mapping[str, Any]) -> datetime | None:
    """A transcript line's zoned timestamp, or None."""
    raw = entry.get("timestamp")
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None and parsed.utcoffset() is not None else None


def _blocks(entry: Mapping[str, Any], kind: str) -> list[Mapping[str, Any]]:
    message = entry.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, Mapping) and b.get("type") == kind]


def _by_a_person(entry: Mapping[str, Any]) -> bool:
    decision = entry.get("permissionDecision")
    source = decision.get("source") if isinstance(decision, Mapping) else None
    return isinstance(source, str) and source.startswith("user_")


def transcript_waits(entries: Iterable[object]) -> list[Interval]:
    uses: dict[str, tuple[str, datetime]] = {}  # tool use id -> (tool name, time)
    pauses: list[Interval] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        at = entry_time(entry)
        if at is None:
            continue
        if entry.get("type") == "assistant":
            for block in _blocks(entry, "tool_use"):
                tool_id, name = block.get("id"), block.get("name")
                if isinstance(tool_id, str) and isinstance(name, str):
                    uses[tool_id] = (name, at)
            continue
        if entry.get("type") != "user":
            continue
        results = _blocks(entry, "tool_result")
        for block in results:
            tool_id = block.get("tool_use_id")
            used = uses.get(tool_id) if isinstance(tool_id, str) else None
            if used is None or at <= used[1]:
                continue
            name, start = used
            if name in QUESTION_TOOLS:
                if at - start > K * WINDOW:
                    pauses.append((start + WINDOW, at))
            elif len(results) == 1 and _by_a_person(entry):
                pauses.append((start, at))
    return merge(pauses)


_HAND_BACK = re.compile(
    r"\s*(?:Another Claude session sent a message:\s*)?(?:<task-notification>|<agent-message from=)"
)
HAND_BACK_TAGS = (b"<task-notification>", b"<agent-message from=")  # such a line holds one


def hand_back_times(entries: Iterable[object]) -> list[datetime]:
    """When Claude's own background work reported back (module rules), in transcript order."""
    found: list[datetime] = []
    for entry in entries:
        if not isinstance(entry, Mapping) or entry.get("type") != "user":
            continue
        if entry.get("isSidechain"):  # a meta line counts: an agent's report is always one
            continue
        at = entry_time(entry)
        if at is not None and _HAND_BACK.match(_first_text(entry)):
            found.append(at)
    return found


def _first_text(entry: Mapping[str, Any]) -> str:
    message = entry.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, str):
        return content
    texts = [b.get("text") for b in _blocks(entry, "text")]
    return texts[0] if texts and isinstance(texts[0], str) else ""
