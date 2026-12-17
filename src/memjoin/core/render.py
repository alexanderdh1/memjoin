"""Text helpers shared by the card and the per-prompt push (design chunks 6 and 7).

Stored text is collapsed to one line (`clean`), so a record can't forge a line or a header.
Records are shown with their display id (`f3`, `e2`, `p1`).
"""

import re
from collections.abc import Iterable
from datetime import date

from memjoin.core.folders import Places
from memjoin.core.ids import RecordKind, display_id
from memjoin.core.memory import Episode, EpisodeKind, Fact, Person
from memjoin.core.paths import parse_path, path_within
from memjoin.core.records import State


def project_here(
    episodes: Iterable[tuple[Episode, State]], cwd: str | None, where: Places
) -> Episode | None:
    """The current project whose folder is nearest to `cwd`: that folder or the closest one
    above it. `where` (`Memory.places`) knows the other places of `cwd`, as on another PC; of
    two equally near, the one above `cwd` itself wins."""
    if cwd is None:
        return None
    spots = [(spot, len(parse_path(spot).parts)) for spot in where.of(cwd)]
    best: tuple[int, int, Episode] | None = None
    for e, s in episodes:
        if e.kind is not EpisodeKind.PROJECT or s not in (State.CURRENT, State.CHECK):
            continue
        for folder in e.folders:
            for order, (spot, depth) in enumerate(spots):
                if path_within(spot, folder):
                    above = depth - len(parse_path(folder).parts)
                    if best is None or (above, order) < best[:2]:
                        best = (above, order, e)
    return best[2] if best else None


def task_text(task_id: int, title: str, estimate_min: float | None) -> str:
    """`t7 CSV export (~45 min)`: the raw estimate only, never a calibrated one or the measured
    time (Claude never sees calibration; owner, 2026-11-05)."""
    estimate = f" (~{int(estimate_min)} min)" if estimate_min else ""
    return f"t{task_id} {clean(title)}{estimate}"


def clean(text: str) -> str:
    """One line, so stored text can't start a section of its own."""
    return re.sub(r"\s+", " ", text).strip()


def ref(record: Fact | Episode | Person) -> str:
    kind = (
        RecordKind.FACT
        if isinstance(record, Fact)
        else RecordKind.PERSON
        if isinstance(record, Person)
        else RecordKind.EPISODE
    )
    return display_id(kind, record.id)


# The start of a line memjoin itself writes: `label:` (card rows, `mode:`, `task started:`,
# `memjoin:`), `learn[…]`, `evidence (`, `… +N more`, `check?`, `memjoin`. Broad on
# purpose: a needless pair of quotes costs nothing (wave 2, A5.8).
_SYSTEM_START = re.compile(
    # `#` headings, hyphenated labels (`near-duplicates:`) and `s4 failed · …` rows: the
    # review's own lines (wave 2, A6.R4)
    r"\s*(?:[\w -]{1,24}:|#|[a-z][0-9]+ \S+ ·|learn\[|evidence \(|… \+|check\?|memjoin)",
    re.IGNORECASE,
)


def looks_like_a_system_line(text: str) -> bool:
    return _SYSTEM_START.match(text) is not None


def stored(text: str) -> str:
    """Stored text as a line shows it: cleaned, and quoted when it starts like one of
    memjoin's own lines, so a fact `mode: build …` can't pass for the mode line."""
    shown = clean(text)
    if looks_like_a_system_line(shown):
        return '"' + shown.replace('"', "'") + '"'
    return shown


def fact_text(fact: Fact) -> str:
    return f"{stored(fact.text)} ({ref(fact)})"


def episode_text(episode: Episode) -> str:
    end = episode.period.expected_end
    until = f", →{end.isoformat()[:7]}" if end is not None else ""
    return f"{stored(episode.title)} ({ref(episode)}{until})"


def check_text(ref: str, text: str, record: Fact | Episode) -> str:
    end = record.period.expected_end
    return f"{ref} {clean(text)} (expected end {end.isoformat() if end else '?'})"


def upcoming_text(text: str, ref: str, start: date | None, undated: str = ", upcoming") -> str:
    """Quoted like any stored line (wave 2, A5.R2); marked `undated` without a date (the
    card's `upcoming:` row says it already, so it passes "")."""
    when = f", from {start.isoformat()[:7]}" if start is not None else undated
    return f"{stored(text)} ({ref}{when})"
