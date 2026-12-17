"""Active time from hook events (design chunk 5, "v1 as built"). Pure: no clock, no I/O.

One session's events give its active intervals:
- Events are sorted by time (stable, so ties keep their order). Nothing counts before the
  first `prompt`.
- Claude's turn, `prompt → stop`: all of it.
- The user's turn, `stop → prompt`: all of the gap if it is at most k·w (w = the stop's
  declared window, else 5 min; k = 2), otherwise only the first w; the rest is a pause.
- A wait for Claude's own work (owner, 2026-12-15): when the prompt that ends `stop → prompt` is
  a hand-back (Claude's background agent, workflow or command finished; `Event.hand_back`), the
  gap is Claude's, all of it, up to `OWN_WAIT`. A longer one (the computer slept, a server ran
  on) follows the user's rule. Not in a user-paced task: the user reads or exercises then.
- An unclosed turn (`prompt → prompt`, an interrupt with no Stop; `prompt → end`) and the last
  `stop → end` count as the user's turn with the default window.
- A trailing turn with nothing after it counts nothing yet.
- Other kinds (`permission`, `tool`, `agent_*`) don't bound turns. Waits inside a turn come
  as `pauses` (`core.turn_waits`: approvals a person answered, long question dialogs) and
  are subtracted.

A task's time: each session's intervals ∩ the task's spans in that session, unioned across
sessions, so two terminals on one task never count twice.

A user-paced task carries a declared window (owner, 2026-11-18): inside the task's span in a
session, a Stop with no window of its own takes the last one declared in that span, so a
discussion reply without a `wait` line doesn't cut the reading after it. Only Stop-bounded
gaps carry (not an unclosed turn); an `end` or a new span starts afresh; a carried gap is not
flagged declared.

`time-check` (phase 5) asks what if: w (the default only; a declared window keeps its own) and
k are parameters, and `turn_pieces` / `task_parts` name each kind of time (Claude's turns, gaps
in full, the cut w, the uncounted rest, waits) for the breakdown.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

Interval = tuple[datetime, datetime]

WINDOW = timedelta(minutes=5)  # the default reply window, w
MAX_WINDOW = timedelta(hours=24)  # the longest `wait` the marker allows
OWN_WAIT = timedelta(minutes=60)  # the longest wait for Claude's own agents counted in full
K = 2  # a gap up to k·w counts in full
ALONE_AFTER = timedelta(minutes=1)  # an undeclared gap's first minute is with Claude (owner)
_BOUNDS = frozenset({"prompt", "stop", "end"})


@dataclass(frozen=True, slots=True)
class Event:
    kind: str  # start, prompt, stop, end, permission, tool, agent_start, agent_stop
    at: datetime
    window_s: int | None = None  # stop only: the declared reply window
    hand_back: bool = False  # prompt only: Claude's own background work wrote it, not the user


@dataclass(frozen=True, slots=True)
class Span:
    session_id: int
    started_at: datetime
    ended_at: datetime | None  # None: still open


CLAUDE, FULL, CUT, UNCOUNTED = "claude", "full", "cut", "uncounted"
Piece = tuple[str, datetime, datetime, bool]  # kind, interval, from a declared window


def _users_turn(
    start: datetime, end: datetime, window: timedelta, k: int, declared: bool = False
) -> list[Piece]:
    gap = max(end - start, timedelta(0))
    if gap <= k * window:
        return [(FULL, start, end, declared)]
    return [(CUT, start, start + window, declared), (UNCOUNTED, start + window, end, declared)]


def turn_pieces(
    events: Sequence[Event],
    *,
    window: timedelta = WINDOW,
    k: int = K,
    carry: Sequence[Interval] = (),
) -> list[Piece]:
    """Every turn's time by kind, in time order, before waits: Claude's turns (`claude`), the
    user's gaps counted in full (`full`, at most k·w), the first w of a longer gap (`cut`) and
    its rest (`uncounted`); the flag marks a user's turn after a Stop that declared its window.
    `window` replaces only the default w; a declared or carried window keeps its own. Events
    with the same time keep their input order, so callers pass them in the order they were
    written. Times must be timezone-aware; w must be positive and k at least 1.

    `carry` (a user-paced task's spans here, owner 2026-11-18): a Stop with no window of its
    own, inside an interval (a ≤ it < b), takes the last window declared in that interval
    (a ≤ the declaring Stop). It sets the cut only: the gap is not flagged declared. An `end`
    clears it; only a Stop that bounds a turn declares (a repeated one is skipped). With
    `carry`, hand-backs change nothing (a user-paced task)."""
    _check_knobs(window, k)
    if any(_naive(e.at) for e in events):
        raise ValueError("event times must carry a timezone")
    ordered = sorted((e for e in events if e.kind in _BOUNDS), key=lambda e: e.at)
    out: list[Piece] = []
    previous: Event | None = None
    last: Event | None = None  # the last Stop that declared its own window
    for event in ordered:
        if previous is None:
            if event.kind == "prompt":
                previous = event
            continue
        if previous.kind == "stop" and event.kind == "stop":
            continue  # a repeated Stop: the user's turn still runs from the first
        if previous.kind == "prompt" and event.kind == "stop":
            out.append((CLAUDE, previous.at, event.at, False))
            last = event if _own_window(event) else last
        elif previous.kind == "stop" and _own_wait(previous, event) and not carry:
            out.append((CLAUDE, previous.at, event.at, False))
        elif previous.kind == "stop":
            own = _own_window(previous)
            if own is not None:
                out += _users_turn(previous.at, event.at, own, k, declared=True)
            else:
                carried = _carried(last, previous, carry)
                out += _users_turn(previous.at, event.at, carried or window, k)
        else:  # an unclosed turn: prompt → prompt or prompt → end
            out += _users_turn(previous.at, event.at, window, k)
        previous = None if event.kind == "end" else event  # after an end, a prompt starts afresh
        last = None if event.kind == "end" else last
    return [piece for piece in out if piece[2] > piece[1]]


def _own_wait(stop: Event, event: Event) -> bool:
    """Whether the gap was a wait for Claude's own background work (module rules)."""
    return event.kind == "prompt" and event.hand_back and event.at - stop.at <= OWN_WAIT


def _own_window(stop: Event) -> timedelta | None:
    """The window a Stop declared, capped at `MAX_WINDOW`; None for none (or not positive)."""
    if not stop.window_s or stop.window_s <= 0:
        return None
    return min(timedelta(seconds=min(stop.window_s, 86400)), MAX_WINDOW)


def _carried(last: Event | None, stop: Event, carry: Sequence[Interval]) -> timedelta | None:
    """`last`'s window when it and `stop` lie in one carry interval (a ≤ last, stop < b)."""
    if last is None:
        return None
    if any(a <= last.at and stop.at < b for a, b in carry):
        return _own_window(last)
    return None


def active_intervals(
    events: Sequence[Event],
    pauses: Sequence[Interval] = (),
    *,
    window: timedelta = WINDOW,
    k: int = K,
    carry: Sequence[Interval] = (),
) -> list[Interval]:
    """Ascending, disjoint, non-empty intervals (adjacent ones merged): the counted pieces of
    `turn_pieces` minus the pauses."""
    pieces = turn_pieces(events, window=window, k=k, carry=carry)
    return _subtract(merge([(a, b) for kind, a, b, _ in pieces if kind != UNCOUNTED]), pauses)


def _naive(instant: datetime) -> bool:
    return instant.tzinfo is None or instant.utcoffset() is None


def _subtract(intervals: list[Interval], pauses: Sequence[Interval]) -> list[Interval]:
    """`intervals` (ascending, disjoint) minus every pause (waits inside a turn, cycle 7b).
    Pauses may be unsorted or overlap; they must carry a timezone."""
    if any(_naive(a) or _naive(b) for a, b in pauses):
        raise ValueError("pause times must carry a timezone")
    out = intervals
    for p_start, p_end in merge([(a, b) for a, b in pauses if b > a]):
        cut: list[Interval] = []
        for start, end in out:
            if p_end <= start or p_start >= end:
                cut.append((start, end))
                continue
            if start < p_start:
                cut.append((start, p_start))
            if p_end < end:
                cut.append((p_end, end))
        out = cut
    return out


def merge(intervals: list[Interval]) -> list[Interval]:
    """Ascending and disjoint; overlapping or touching intervals joined."""
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def task_seconds(
    spans: Sequence[Span],
    events: Mapping[int, Sequence[Event]],
    *,
    until: datetime | None = None,
    pauses: Mapping[int, Sequence[Interval]] | None = None,
    window: timedelta = WINDOW,
    k: int = K,
    carry: bool = False,
) -> int:
    """Active seconds inside the spans. An open span ends at `until`, else at the session's
    last event. `carry` (a user-paced task): each session's spans are its carry intervals."""
    pieces: list[Interval] = []
    intervals: dict[int, list[Interval]] = {}  # per session, computed once
    clipped = _clipped(spans, events, until)
    for span, session, end in clipped:
        if span.session_id not in intervals:
            waits = (pauses or {}).get(span.session_id, ())
            intervals[span.session_id] = active_intervals(
                session, waits, window=window, k=k, carry=_carry(clipped, span, carry)
            )
        for a, b in intervals[span.session_id]:
            lo, hi = max(a, span.started_at), min(b, end)
            if hi > lo:
                pieces.append((lo, hi))
    return int(sum((b - a).total_seconds() for a, b in merge(pieces)))  # truncated once


@dataclass(frozen=True, slots=True)
class Parts:
    """A task's time by kind, in seconds, inside its spans (the `time-check` breakdown).
    `claude_s`, `user_full_s` and `user_cut_s` are counted after waits; `waits_s` is what the
    waits took from them; `uncounted_s` is the rest of the gaps over k·w. `total_s` is the
    union across sessions, as `task_seconds`: with two terminals on one task the kinds can sum
    to more than it."""

    claude_s: int
    user_full_s: int
    user_cut_s: int
    uncounted_s: int
    waits_s: int
    total_s: int
    declared_s: int = 0  # of the user's counted time, what came after a declared `wait`
    alone_s: int = 0  # of the counted time, the user alone (`_alone_part`; unioned)


def task_parts(
    spans: Sequence[Span],
    events: Mapping[int, Sequence[Event]],
    *,
    pauses: Mapping[int, Sequence[Interval]] | None = None,
    window: timedelta = WINDOW,
    k: int = K,
    carry: bool = False,
) -> Parts:
    """The breakdown of `task_seconds(spans, events, pauses=pauses, window=window, k=k,
    carry=carry)`, for spans that are all closed or end at their session's last event.
    `alone_s` is unioned across sessions like the total, so it never exceeds it."""
    _check_knobs(window, k)
    seconds = dict.fromkeys((CLAUDE, FULL, CUT, UNCOUNTED, "waits", "declared"), 0.0)
    cache: dict[int, list[tuple[Piece, Interval | None]]] = {}
    alone: list[Interval] = []
    clipped = _clipped(spans, events, None)
    for span, session, end in clipped:
        if span.session_id not in cache:
            pieces = turn_pieces(session, window=window, k=k, carry=_carry(clipped, span, carry))
            cache[span.session_id] = [(piece, _alone_part(piece)) for piece in pieces]
        waits = (pauses or {}).get(span.session_id, ())
        for (kind, a, b, declared), own in cache[span.session_id]:
            lo, hi = max(a, span.started_at), min(b, end)
            if hi <= lo:
                continue
            whole = (hi - lo).total_seconds()
            if kind == UNCOUNTED:
                seconds[kind] += whole
                continue
            left = _subtract([(lo, hi)], waits)
            kept = sum((y - x).total_seconds() for x, y in left)
            seconds[kind] += kept
            seconds["waits"] += whole - kept
            if declared:
                seconds["declared"] += kept
            if own is not None:
                alone_lo, alone_hi = max(own[0], lo), min(own[1], hi)
                if alone_hi > alone_lo:
                    alone += _subtract([(alone_lo, alone_hi)], waits)
    total = task_seconds(spans, events, pauses=pauses, window=window, k=k, carry=carry)
    alone_s = int(sum((b - a).total_seconds() for a, b in merge(alone)))
    return Parts(
        int(seconds[CLAUDE]),
        int(seconds[FULL]),
        int(seconds[CUT]),
        int(seconds[UNCOUNTED]),
        int(seconds["waits"]),
        total,
        int(seconds["declared"]),
        min(alone_s, total),
    )


def _alone_part(piece: Piece) -> Interval | None:
    """The part of a piece that is the user alone (owner, 2026-11-18): a user gap after a Stop
    that declared its own window, all of it; any other counted user gap (undeclared, carried,
    an unclosed turn), what follows its first `ALONE_AFTER` from the gap's start (reading the
    answer and typing are with Claude). Claude's turns and uncounted rests: none."""
    kind, a, b, declared = piece
    if kind not in (FULL, CUT):
        return None
    start = a if declared else a + ALONE_AFTER
    return (start, b) if b > start else None


def _carry(
    clipped: Sequence[tuple[Span, Sequence[Event], datetime]], span: Span, carry: bool
) -> list[Interval]:
    """The carry intervals of `span`'s session: its clipped spans there, if `carry`."""
    if not carry:
        return []
    return [(s.started_at, end) for s, _, end in clipped if s.session_id == span.session_id]


def _check_knobs(window: timedelta, k: int) -> None:
    if window <= timedelta(0) or k < 1:
        raise ValueError(f"the window must be positive and k at least 1, got {window}, {k}")


def _clipped(
    spans: Sequence[Span], events: Mapping[int, Sequence[Event]], until: datetime | None
) -> list[tuple[Span, Sequence[Event], datetime]]:
    """Each span with its session's events and its end (an open span: `until`, else the
    session's last event); spans of sessions with no events are left out."""
    times = [s.started_at for s in spans] + [s.ended_at for s in spans if s.ended_at]
    if any(_naive(t) for t in times) or (until is not None and _naive(until)):
        raise ValueError("span times and until must carry a timezone")
    out: list[tuple[Span, Sequence[Event], datetime]] = []
    for span in spans:
        if span.ended_at is not None and span.ended_at < span.started_at:
            raise ValueError(f"a span ends before it starts: {span}")
        session = events.get(span.session_id, ())
        if session:
            out.append((span, session, span.ended_at or until or max(e.at for e in session)))
    return out
