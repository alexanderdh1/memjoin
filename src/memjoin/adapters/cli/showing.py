"""What a hook shows Claude (plan 0015, slice 1): the session card and the per-prompt push.

Reads only: no row and no file is written here, so on a PC it reads a copy of the database
(`adapters/cli/client.py`). The caller logs what was shown (`recording.record_shown`) and then
clears its notices: files that `record` leaves in the same data folder, or on a PC a part of the
server's answers.
Stdlib and `memjoin.core` only.
"""

import sqlite3
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import tzinfo
from pathlib import Path

from memjoin.adapters.cli.common import session_card
from memjoin.adapters.cli.places import Notice
from memjoin.core.clock import Clock
from memjoin.core.config import Config
from memjoin.core.paths import refused_end_file, refused_mode_file, untimed_turn_file
from memjoin.core.push import prompt_push
from memjoin.core.sessions import Session, Sessions


@dataclass(frozen=True)
class Shown:
    """One injection: its text, what the log keeps of it, and the notices it told."""

    source: str  # the log's: `card` or `prompt`
    text: str
    tokens: int
    refs: tuple[str, ...]
    truncated: bool
    notices: tuple[Path, ...] = ()


def show_card(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    config: Config,
    *,
    cwd: str | None,
    hook_errors: int,
    consolidate_command: str | None = None,
    backup_notice: str | None = None,
    missing_commands: Sequence[str] = (),
    notes: Sequence[str] = (),
) -> Shown:
    card = session_card(
        conn,
        clock,
        cwd=cwd,
        config=config,
        zone=zone,
        hook_errors=hook_errors,
        consolidate_command=consolidate_command,
        backup_notice=backup_notice,
        missing_commands=missing_commands,
        notes=notes,
    )
    return Shown("card", card.text, card.tokens, tuple(card.refs), card.truncated)


def show_push(
    prompt: object,
    ext_id: str,
    conn: sqlite3.Connection,
    home: Path,
    clock: Clock,
    zone: tzinfo | None,
    config: Config,
    *,
    records: bool = True,
) -> Shown | None:
    """The per-prompt push, or None when it shows nothing (or `prompt` is no text).
    `records` False: the session looks its records up (`core.delivery`), only notices and
    the concepts the prompt names show."""
    if not isinstance(prompt, str):
        return None
    # The session's own folder, not the event's: Claude's shell `cd` moves that one.
    session = Sessions(conn, clock, zone).get(ext_id)
    end_file = refused_end_file(home, session.id)
    mode_file = refused_mode_file(home, session.id)
    untimed_file = untimed_turn_file(home, session.id)
    notices = tuple(file for file in (end_file, mode_file, untimed_file) if file.is_file())
    push = prompt_push(
        conn,
        clock,
        zone,
        session_id=session.id,
        prompt=prompt,
        cwd=session.cwd or None,
        languages=config.languages,
        end_refused=end_file in notices,
        mode_refused=mode_file in notices,
        untimed=untimed_file in notices,
        records=records,
    )
    if not push.text:
        return None  # never with a notice: those always show
    return Shown("prompt", push.text, push.tokens, push.refs, push.truncated, notices)


def show_push_there(
    prompt: object,
    session: Session | None,
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    config: Config,
    *,
    cwd: str | None,
    seen: Collection[str],
    notices: Collection[str],
    records: bool = True,
) -> Shown | None:
    """The same on a PC, from a copy. `session`: as the copy has it, None for one too new;
    `cwd`: its folder then. `seen` and `notices`: what the PC's outbox knows."""
    if not isinstance(prompt, str):
        return None
    push = prompt_push(
        conn,
        clock,
        zone,
        session_id=None if session is None else session.id,
        prompt=prompt,
        cwd=(session.cwd if session is not None else cwd) or None,
        languages=config.languages,
        end_refused=Notice.REFUSED_END in notices,
        mode_refused=Notice.REFUSED_MODE in notices,
        untimed=Notice.UNTIMED in notices,
        seen=seen,
        records=records,
    )
    if not push.text:
        return None
    return Shown("prompt", push.text, push.tokens, push.refs, push.truncated)
