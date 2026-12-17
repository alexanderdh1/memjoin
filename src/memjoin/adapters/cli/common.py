"""Glue shared by the hook CLI and the owner CLI, so `memjoin profile` shows exactly the
card a SessionStart injects. Stdlib and `memjoin.core` only."""

import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path

from memjoin.core.backup_status import backup_notice, sysbackup_dir
from memjoin.core.card import Card, OpenTask, PastTask, build_card
from memjoin.core.clock import Clock, format_instant
from memjoin.core.config import Config, load_settings
from memjoin.core.memory import Memory
from memjoin.core.migrate import packaged_migrations
from memjoin.core.paths import ERROR_LOG
from memjoin.core.sessions import Sessions
from memjoin.core.tasks import (
    open_task_folders,
    open_tasks,
    past_samples,
    running_task_ids,
    sample_folders,
)

settings = load_settings
migrations = packaged_migrations


@dataclass(frozen=True)
class Outside:
    """What a card says of the machine it is shown on: hook errors, the off-machine backup's
    line, and commands missing from PATH."""

    errors: int = 0
    backup: str | None = None
    missing: Sequence[str] = ()


def error_count(home: Path) -> int:
    try:
        with (home / ERROR_LOG).open("rb") as handle:
            return sum(1 for _ in handle)
    except FileNotFoundError:
        return 0


def log_error(home: Path, now: datetime, event: str, stage: str, exc: BaseException) -> None:
    """One line per error, without the message: messages can carry user text."""
    try:
        path = home / ERROR_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as handle:
            handle.write(f"{format_instant(now)} {event} {stage} {type(exc).__name__}\n")
    except Exception:  # a hook must never fail on its own log
        pass


def backup_line(env: Mapping[str, str], now: datetime) -> str | None:
    """The card's backup line; raises on an unreadable status (the hook logs it)."""
    return backup_notice(sysbackup_dir(env), now)


def quiet_backup_line(env: Mapping[str, str], now: datetime) -> str | None:
    """For `memjoin profile`: a status that can't be read shows nothing."""
    try:
        return backup_line(env, now)
    except Exception:
        return None


def session_card(
    conn: sqlite3.Connection,
    clock: Clock,
    *,
    cwd: str | None,
    config: Config,
    zone: tzinfo | None,
    hook_errors: int,
    consolidate_command: str | None = None,
    backup_notice: str | None = None,
    missing_commands: Sequence[str] = (),
    notes: Sequence[str] = (),
) -> Card:
    """The card for a session in `cwd`, with the queue notices; read-only."""
    folders = open_task_folders(conn)
    running = running_task_ids(conn)
    where_samples = sample_folders(conn)
    return build_card(
        Memory(conn, clock, zone),
        cwd=cwd,
        queue=Sessions(conn, clock, zone).queue(),
        hook_errors=hook_errors,
        budget=config.card_max_tokens,
        consolidation=True,
        consolidate_command=consolidate_command,
        consolidation_paused=not config.exclude_known,
        backup_notice=backup_notice,
        missing_commands=missing_commands,
        notes=notes,
        open_tasks=[
            OpenTask(
                t.id, t.title, t.estimate_min, t.episode_id, folders.get(t.id), t.id in running
            )
            for t in open_tasks(conn)
        ],
        past_tasks=[
            PastTask(t.id, t.kind, t.title, t.episode_id, where_samples.get(t.id), t.pace)
            for t in past_samples(conn)
        ],
    )
