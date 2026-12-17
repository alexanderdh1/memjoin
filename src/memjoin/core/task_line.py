"""The task line as the user sees it (phase 4 cycle 13; Decisions, "Cycle 13: show only the
estimate, in words"). Pure: text in, text out.

Claude's `memjoin: task+ "todo CLI" feature 30m …` reaches the screen as
`Task: todo CLI · about 15 min`, through the display-only `MessageDisplay` hook: Claude and
the transcript keep the original (spike, 2026-11-10). Only that hook may show this text,
since it carries a prediction (tests/adapters/test_no_time_reaches_claude.py).

- **Lines** split as `parse_marker` splits them (`str.splitlines`), each ending kept; only a
  line that starts with `memjoin:` (after whitespace) and holds a readable `task+` changes.
  Its leading whitespace stays; a line indented as code (4 columns) stays as written, as the
  Stop hook ignores it. Each batch is read alone, so a marker line inside a fenced code block
  is rewritten too: display only, accepted. So are a `task+` line in the middle of a reply
  and one in a turn without a prompt event, which the Stop hook never stores (wave 2, A3.12).
- **A start the Stop hook would refuse** (its title trips the write scan) stays as written.
- **Segments** keep their order. Each `task+` the Stop hook would read (`line_segments`, with
  its cap) becomes a `Task:` line; a run of other segments stays a `memjoin: a · b` line.
- **The number:** the predicted centre rounded to a step (`round_minutes`); without a usable
  centre, Claude's raw estimate as written. Options (`in:`, `like:`, `by:`, …) aren't shown.
- **An estimate** (plan 0014), `memjoin: estimate "Lesson 12" reading 60m`, becomes
  `Estimate: Lesson 12 · about 45 min`, read and predicted as a task start, and without a
  usable centre `Estimate: Lesson 12 · no estimate yet`: never the raw number. It stores
  nothing, so the Stop hook's refusal (`accepts`) doesn't apply to it.
- **The correction off** (D-048, `correct` False): both lines show Claude's raw number as
  written, not rounded, marked `, uncorrected` (`Task: A · 30 min, uncorrected`), and no
  prediction is asked for. The user chose to read Claude's own estimate; Claude still never
  sees what the screen shows.
"""

import math
import re
from collections.abc import Callable
from itertools import pairwise

from memjoin.core.durations import MAX_MINUTES
from memjoin.core.marker import PREFIX, SEPARATOR, Estimate, TaskStart, line_segments

NO_ESTIMATE = "no estimate yet"
UNCORRECTED = "uncorrected"
_STEPS: tuple[int, ...] = (1, 2, 5, 10, 15, 20, 30, 45, 60, 90, *range(120, MAX_MINUTES + 1, 30))
_INDENT = re.compile(r"\s*")


def round_minutes(minutes: float) -> int:
    """The nearest step by ratio (log distance), an exact tie going up; clamped to the steps."""
    if not 0 < minutes < math.inf:
        raise ValueError(f"a duration is a positive number of minutes, got {minutes}")
    if minutes <= _STEPS[0]:
        return _STEPS[0]
    for low, high in pairwise(_STEPS):
        if minutes <= high:
            # compare squares: minutes² against low·high is the geometric midpoint, exactly
            return high if minutes * minutes >= low * high else low
    return _STEPS[-1]


def in_words(minutes: int) -> str:
    """`about 15 min`, `about 1 hour`, `about 1.5 hours`, `about 1 hour 15 min`."""
    if minutes < 1:
        raise ValueError(f"a duration is at least 1 minute, got {minutes}")
    hours, rest = divmod(minutes, 60)
    if not hours:
        return f"about {rest} min"
    if rest == 30:
        return f"about {hours}.5 hours"
    unit = "hour" if hours == 1 else "hours"
    return f"about {hours} {unit}" + (f" {rest} min" if rest else "")


def display_text(
    delta: str,
    centre: Callable[[TaskStart], float | None],
    accepts: Callable[[TaskStart], bool] = lambda _: True,
    *,
    tasks: bool = True,
    correct: bool = True,
) -> str | None:
    """The delta with its task and estimate lines rewritten, or None when nothing changes.
    `centre` gives a start's predicted minutes (None: no prediction); its errors propagate. A
    start `accepts` turns down (one the Stop hook would refuse) stays as written, in its place
    among the other segments (wave 2, A3.12); it still counts toward the cap, as at Stop.
    `accepts` doesn't concern an estimate, which stores nothing. With `tasks` off, task starts
    stay as written and only estimates change (the display's fallback when it can't predict).
    With `correct` off, every line shows the raw number marked uncorrected; `centre` isn't
    asked (D-048)."""
    changed = False
    out: list[str] = []
    for piece in delta.splitlines(keepends=True):
        body = piece.splitlines()[0]  # the piece without its one line ending
        ending = piece[len(body) :]
        # tasks off: every start counts as refused, so it stays as written and centre isn't asked
        rewritten = _rewrite(body, centre, accepts if tasks else lambda _: False, correct)
        if rewritten is None:
            out.append(piece)
        else:
            changed = True
            out.append(rewritten.replace("\n", ending or "\n") + ending)
    return "".join(out) if changed else None


def _rewrite(
    line: str,
    centre: Callable[[TaskStart], float | None],
    accepts: Callable[[TaskStart], bool],
    correct: bool,
) -> str | None:
    if not line.lstrip().startswith(PREFIX):
        return None
    segments = [
        (segment, None if isinstance(task, TaskStart) and not accepts(task) else task)
        for segment, task in line_segments(line)
    ]
    if not any(isinstance(task, TaskStart | Estimate) for _, task in segments):
        return None
    indent = _INDENT.match(line)
    lead = indent[0] if indent else ""
    lines: list[str] = []
    others: list[str] = []
    for segment, task in segments:
        if isinstance(task, TaskStart | Estimate):
            if others:
                lines.append(PREFIX + " " + SEPARATOR.join(others))
                others = []
            if not correct:
                start = task if isinstance(task, TaskStart) else task.start
                label = "Task" if isinstance(task, TaskStart) else "Estimate"
                lines.append(f"{label}: {start.title} · {_uncorrected(start.minutes)}")
            elif isinstance(task, TaskStart):
                lines.append(f"Task: {task.title} · {_estimate(task, centre(task))}")
            else:
                lines.append(f"Estimate: {task.start.title} · {_corrected(centre(task.start))}")
        else:
            others.append(segment)
    if others:
        lines.append(PREFIX + " " + SEPARATOR.join(others))
    return "\n".join(lead + text for text in lines)


def _estimate(task: TaskStart, predicted: float | None) -> str:
    if predicted is not None and 0 < predicted < math.inf:
        return in_words(round_minutes(predicted))
    return in_words(task.minutes)


def _corrected(predicted: float | None) -> str:
    """An estimate's words: the corrected time, never the raw one (plan 0014)."""
    if predicted is not None and 0 < predicted < math.inf:
        return in_words(round_minutes(predicted))
    return NO_ESTIMATE


def _uncorrected(minutes: int) -> str:
    """Claude's raw number as written, marked (D-048): `1 hour 15 min, uncorrected`."""
    return f"{in_words(minutes).removeprefix('about ')}, {UNCORRECTED}"
