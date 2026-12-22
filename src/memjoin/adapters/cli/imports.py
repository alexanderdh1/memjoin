"""`memjoin import [--since YYYY-MM-DD] [--project DIR]` (design chunk 10): queue the sessions
Claude Code still keeps (`$CLAUDE_CONFIG_DIR/projects`, else `~/.claude/projects`).

Stdlib and `memjoin.core` only. Stdout: one summary line, then the batch estimate when
something was queued. A bad flag or a missing session store is one line on stderr, exit 1.
"""

import math
import re
import sqlite3
from collections.abc import Mapping
from datetime import date, tzinfo
from pathlib import Path
from typing import IO

from memjoin.core.backups import BackupBusyError
from memjoin.core.batch import BATCH_TOKENS
from memjoin.core.clock import Clock, parse_calendar
from memjoin.core.importer import Importer, ImportResult
from memjoin.core.paths import resolve_folder, user_home

_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
_COUNTS = ("known", "active", "excluded", "filtered", "unusable")


def projects_dir(env: Mapping[str, str]) -> Path:
    config = env.get("CLAUDE_CONFIG_DIR")
    return (Path(config).expanduser() if config else Path.home() / ".claude") / "projects"


def summary_line(result: ImportResult) -> str:
    counts = [(name, getattr(result, name)) for name in _COUNTS]
    found = len(result.queued) + sum(n for _, n in counts)
    parts = [f"{len(result.queued)} queued"] + [f"{n} {name}" for name, n in counts if n]
    return f"found {found} transcript{'' if found == 1 else 's'} · " + ", ".join(parts)


def estimate_line(tokens: int) -> str | None:
    """The batch text the queued sessions add, rounded; None when there is none."""
    if tokens <= 0:
        return None
    size = str(tokens) if tokens < 1000 else f"{round(tokens / 1000)}k"
    batches = math.ceil(tokens / BATCH_TOKENS)
    plural = "batch" if batches == 1 else "batches"
    return (
        f"batch text ≈ {size} tokens (~{batches} {plural} of {BATCH_TOKENS // 1000}k); "
        "run /memjoin:consolidate (up to 5 batches each)"
    )


def run_import(
    *,
    conn: sqlite3.Connection,
    clock: Clock,
    transcripts: Path,
    zone: tzinfo | None,
    exclude: tuple[str, ...],
    env: Mapping[str, str],
    cwd: str,
    since: str | None,
    project: str | None,
    out: IO[str],
    err: IO[str],
) -> int:
    since_date = _since(since)
    if since is not None and since_date is None:
        err.write(f"--since must be a date like YYYY-MM-DD, got {since!r}\n")
        return 1
    if project is not None:
        project = resolve_folder(project, cwd=cwd, home=user_home(env))
    projects = projects_dir(env)
    try:
        result = Importer(conn, clock, transcripts, zone).run(
            projects, exclude=exclude, since=since_date, project=project
        )
    except FileNotFoundError, NotADirectoryError:
        err.write(f"no Claude Code sessions at {projects}\n")
        return 1
    except BackupBusyError:  # a forget holds the transcripts (wave 2, A1.10)
        err.write(
            "a forget is running (or unfinished: memjoin forget --finish); "
            "sessions imported so far stay, run the import again after it\n"
        )
        return 1
    out.write(summary_line(result) + "\n")
    estimate = estimate_line(result.tokens)
    if estimate is not None:
        out.write(estimate + "\n")
    return 0


def _since(text: str | None) -> date | None:
    if text is None or not _DATE.fullmatch(text):
        return None
    try:
        return parse_calendar(text)
    except ValueError:
        return None
