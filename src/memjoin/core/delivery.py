"""Which sessions look their records up instead of getting them pushed (decisions, 2026-12-20,
item 10; `[memory] delivery` in `config.toml`).

The sentence that asks Claude to call `recall` first is part of the MCP server's
instructions, and Claude Code reads those once, when the server's process starts. A hook that
dropped its records in a window whose server started without the sentence would leave Claude
with nothing. So the mode is fixed when a session starts, and the hook drops its records only
where both hold: the setting says look-up now, and the session started in it. Whatever is
unknown is the push: with the sentence too, that costs tokens and loses nothing.

A window outlives its sessions: `/clear`, `/resume`, `/fork` and `/branch` start a new session
on the same server. No payload names the session before, so one that ends with `/clear` or
`/resume` leaves a hand-over for its folder, and a start in that folder within `HANDOVER_S`
takes it. Without one, a `clear` or a `fork` gets the push; a `resume` counts as a new window
(`claude --resume`), whose server has just read the setting.

Still unsafe, and accepted (decisions, "Look-up mode: the setting and a session's mode"): two
windows in one folder that both `/clear` within `HANDOVER_S` while in different modes; a
`/resume` inside a window from before the switch whose SessionEnd hook didn't run; a server
that failed to start; the setting changed in the moment between the server's start and the
SessionStart hook.

Files only (`paths.lookup_file`, `paths.lookup_next_file`), on this machine: a PC whose
memory is on a server keeps its own. An `OSError` from `start` or `end` is the caller's to
log; a marker that couldn't be written is the push. The sweep that ends a session left open
removes its marker too; if that window was only idle, it gets the push from then on.
"""

import contextlib
from datetime import datetime, timedelta
from pathlib import Path

from memjoin.core.paths import lookup_file, lookup_next_file
from memjoin.core.sessions import StartSource

HANDOVER_S = 30
_HANDED_OVER = frozenset({"clear", "resume"})  # SessionEnd reasons with a session to follow
_LOOKUP, _PUSH = "lookup", "push"


def start(
    home: Path, ext_id: str, *, source: StartSource, cwd: str, lookup: bool, now: datetime
) -> bool:
    """SessionStart: fix the session's mode. True: it looks records up. `lookup`: the setting
    now; `now`: the hook's time, with a zone."""
    if not ext_id.strip():
        return False  # no id of its own: one file would speak for every such session
    marker = lookup_file(home, ext_id)
    if source is StartSource.COMPACT:
        return marker.is_file()  # the same session on the same server
    try:
        decided = lookup
        if source is not StartSource.STARTUP:
            inherited = _take(home, cwd, now)
            if inherited is not None:
                decided = lookup and inherited
            elif source is not StartSource.RESUME:
                decided = False
        if decided:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_bytes(b"")
            return True
    except OSError:  # undecided is the push: a marker from an earlier window must not stand
        _tidy(marker)
        raise
    marker.unlink(missing_ok=True)
    return False


def end(home: Path, ext_id: str, *, reason: str, cwd: str, now: datetime) -> None:
    """SessionEnd: leave the mode for the session that follows in this window, if one does,
    and remove the marker."""
    if not ext_id.strip():
        return
    marker = lookup_file(home, ext_id)
    try:
        if reason in _HANDED_OVER and cwd.strip():
            path = lookup_next_file(home, cwd)
            path.parent.mkdir(parents=True, exist_ok=True)
            mode = _LOOKUP if marker.is_file() else _PUSH
            new = path.with_name(path.name + ".new")  # whole or not there: a start may read now
            new.write_text(f"{now.isoformat()} {mode}", encoding="ascii", newline="")
            new.replace(path)
    finally:
        _tidy(marker)


def forget(home: Path, ext_id: str) -> None:
    """A session that ended without a SessionEnd (the sweep found it): remove its marker."""
    if ext_id.strip():
        _tidy(lookup_file(home, ext_id))


def _tidy(marker: Path) -> None:
    """Remove the marker of a session that is over. One that can't be removed is no error:
    nothing reads it until the session starts again, and that start decides anew."""
    with contextlib.suppress(OSError):
        marker.unlink(missing_ok=True)


def looks_up(home: Path, ext_id: str, *, lookup: bool) -> bool:
    """Whether the per-prompt hook drops its records for this session. `lookup`: the setting
    now, so setting it back to the push gives every session its records at the next prompt."""
    return lookup and bool(ext_id.strip()) and lookup_file(home, ext_id).is_file()


def _take(home: Path, cwd: str, now: datetime) -> bool | None:
    """The mode handed over in this folder, used up: True look-up, False the push, None when
    there is none or it is too old to be this window's. One whose text makes no sense, or is
    from the future, is the push. Two starts at the same moment may both take it."""
    if not cwd.strip():
        return None
    path = lookup_next_file(home, cwd)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    path.unlink(missing_ok=True)
    try:
        stamp, mode = raw.decode("ascii").split()
        age = now - datetime.fromisoformat(stamp)
    except ValueError, TypeError:  # not two words, no time, or a time without a zone
        return False
    if mode not in (_LOOKUP, _PUSH) or age < timedelta(0):
        return False
    if age > timedelta(seconds=HANDOVER_S):
        return None
    return mode == _LOOKUP
