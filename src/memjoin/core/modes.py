"""Applying a `mode` marker (design chunk 4 "Modes"; slice 4 cycle 16a).

The mode is a `learning.mode` fact (`build` / `learn`), the user's word declared by Claude:
source `stated`, confidence 0.9, the marker's mode segment as the excerpt. The key slot (per
episode) ends the previous holder (or corrects it, if it was set the same day), so the history
is kept.

- Per project (the default): the deepest current project episode whose folder holds `cwd`
  (`project_here`); none → a new `project` episode for that folder (title = the folder's last
  part). A sensitive project, or one inside a sensitive episode, gets nothing: the resolver
  ignores it, so a mode there could never apply. No folder → nothing. A folder too broad to
  become a project (`broad_folder`: a root, home, a folder directly in home) → `ModeRefused`,
  nothing written (wave 2, A5.13); an existing project there still takes the switch.
- `everywhere`: no episode, so its slot is separate from every project's.
- `until`: the fact ends on that date (`valid_to`, exclusive: the first day back in learn
  mode); it must be after today.
- The same mode already holding the slot with no end, and no `until` now → nothing written.
- Everything (episode, fact, end) is one transaction. The no-op check reads before it, so two
  Stops at once could both write; the key slot then keeps one holder and the history stays
  right (accepted for a single user).
"""

import re
import sqlite3
from dataclasses import dataclass
from datetime import tzinfo
from pathlib import PureWindowsPath

from memjoin.core.clock import Clock, local_date
from memjoin.core.db import transaction
from memjoin.core.errors import RecordNotFound
from memjoin.core.ids import RecordKind
from memjoin.core.marker import ModeSwitch
from memjoin.core.memory import Category, EpisodeKind, Fact, Memory, Provenance, Source
from memjoin.core.paths import parse_path
from memjoin.core.records import State
from memjoin.core.render import project_here

MODE_KEY = "learning.mode"
CONFIDENCE = 0.9
_LIVE = frozenset({State.CURRENT, State.CHECK})


@dataclass(frozen=True)
class ModeApplied:
    fact_id: int
    episode_id: int | None
    created_episode: bool
    changed: bool


# What the next prompt's push says after a `ModeRefused` (compact, a fact, not an order).
MODE_REFUSED_LINE = (
    "mode switch not stored: folder too broad for a project (home, a drive root or a folder "
    "directly in home); `everywhere` works, or a switch once the folder is a known project"
)


@dataclass(frozen=True)
class ModeRefused:
    """Nothing written: the folder is too broad to become a project (wave 2, A5.13)."""

    mode: str


_MSYS = re.compile(r"/([A-Za-z])(?=/|$)")  # Git Bash's `/c/Users/x` for `C:/Users/x`


def _native(path: str) -> str:
    match = _MSYS.match(path)
    return f"{match[1]}:/{path[match.end() :].lstrip('/')}" if match else path


def broad_folder(cwd: str, user_home: str | None) -> bool:
    """Too broad to become a project (wave 2, A5.13; owner, 2026-11-12): a root (`/`, `C:/`),
    the user's home folder, or a folder directly in it (`Documents`, `Desktop`). A drive's
    top folder (`D:/work`) is not. A relative folder can't be placed, so it counts as broad.
    A Git Bash `HOME` (`/c/Users/x`) is read as `C:/Users/x` against a Windows folder; a
    POSIX folder is taken as written (`/w/proj` is no drive). `apply_mode` never asks about
    an empty folder: that writes nothing anyway."""
    path = parse_path(cwd.strip())
    if not path.is_absolute() or path.parent == path:
        return True
    if not user_home or not user_home.strip():
        return False
    windows = isinstance(path, PureWindowsPath)
    home = parse_path(_native(user_home.strip()) if windows else user_home.strip())
    return type(path) is type(home) and home in (path, path.parent)


def apply_mode(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    switch: ModeSwitch,
    *,
    cwd: str,
    session_id: int | None,
    user_home: str | None = None,
) -> ModeApplied | ModeRefused | None:
    """Store the switch; None when nothing may be written (no folder, a sensitive project);
    `ModeRefused` when it would create a project for a folder too broad to be one
    (`broad_folder`, with `user_home` the user's home folder)."""
    memory = Memory(conn, clock, zone)
    if switch.until is not None and switch.until <= memory.today():
        raise ValueError(f"until must be after today, got {switch.until.isoformat()}")
    segment = _segment(switch)
    prov = Provenance(Source.STATED, session_id=session_id, excerpt=segment)
    episode_id: int | None = None
    if not switch.everywhere:
        if not cwd.strip():
            return None
        here = project_here(memory.episodes(states=_LIVE), cwd, memory.places())
        if here is not None:
            if any(e.sensitive for e in memory.episode_context(here.id)):
                return None
            episode_id = here.id
        elif broad_folder(cwd, user_home):
            return ModeRefused(switch.mode)  # it would make a project of a parent folder
    holder = _holder(memory, episode_id) if switch.everywhere or episode_id is not None else None
    same = holder is not None and holder.text == switch.mode and holder.period.valid_to is None
    if holder is not None and same and switch.until is None:
        return ModeApplied(holder.id, episode_id, created_episode=False, changed=False)
    created = False
    today = memory.today()
    with transaction(conn):
        inner = Memory(conn, clock, zone, savepoints=True)
        if not switch.everywhere and episode_id is None:
            title = parse_path(cwd).name or cwd.strip()
            episode_id = inner.add_episode(EpisodeKind.PROJECT, title, provenance=prov, path=cwd).id
            created = True
        # A timed mode (`until`) is an ended fact, which the key slot doesn't end: a later
        # switch must, or it decides again once a shorter one passes (wave 2, A5.5). One from
        # an earlier day is cut short at today; one set today becomes the new value.
        same_day = None
        for timed in _timed(inner, episode_id):
            # older mode facts have no start: the day the row was written stands in (an
            # approximation: a row corrected since carries the correction's day)
            set_on = timed.period.valid_from or local_date(timed.recorded_at, zone)
            if set_on < today:
                inner.correct_fact(
                    timed.id, provenance=prov, reason="a later mode switch", valid_to=today
                )
            else:
                same_day = timed
        if same_day is not None:
            fact = inner.correct_fact(
                same_day.id,
                provenance=prov,
                reason="a new mode the same day",
                text=switch.mode,
                valid_to=switch.until,
            )
        else:
            fact = inner.add_fact(
                switch.mode,
                Category.LEARNING,
                provenance=prov,
                confidence=CONFIDENCE,
                key=MODE_KEY,
                episode_id=episode_id,
                valid_from=today,  # so a past day's mode reads right (wave 2, A5.5)
            ).fact
            if switch.until is not None:
                inner.end(RecordKind.FACT, fact.id, provenance=prov, at=switch.until)
    return ModeApplied(fact.id, episode_id, created_episode=created, changed=True)


def _timed(memory: Memory, episode_id: int | None) -> list[Fact]:
    """The slot's live mode facts that end on a set day (`until`), oldest first."""
    return [
        fact
        for fact, _ in memory.facts(states=_LIVE)
        if _in_slot(memory, fact, episode_id) and fact.period.valid_to is not None
    ]


def _holder(memory: Memory, episode_id: int | None) -> Fact | None:
    """The fact holding the mode slot of this episode (or the global one) today: the newest
    live one, as the resolver reads it (wave 2, A5.5: the oldest was taken)."""
    found = [fact for fact, _ in memory.facts(states=_LIVE) if _in_slot(memory, fact, episode_id)]
    return max(found, key=lambda f: f.id, default=None)


def _in_slot(memory: Memory, fact: Fact, episode_id: int | None) -> bool:
    """A mode fact of this slot: the project's, through its correction chain (a fact keeps the
    episode id it was written with; the project here is the live version), or the global one."""
    if fact.key != MODE_KEY or fact.domain_id is not None:
        return False
    if episode_id is None or fact.episode_id is None:
        return fact.episode_id == episode_id
    try:
        return memory.episode_context(fact.episode_id)[0].id == episode_id
    except RecordNotFound:
        return False


def _segment(switch: ModeSwitch) -> str:
    text = f"mode {switch.mode}"
    if switch.everywhere:
        text += " everywhere"
    if switch.until is not None:
        text += f" until {switch.until.isoformat()}"
    return text
