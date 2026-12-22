"""`memjoin doctor`: the data dir's health, read-only (design "Owner CLI"; slice 6 cycle 13).

Every check's text holds ids, counts, dates, file names and type names only, never record
text: the integrity checks print a count (their messages can quote index rows), a damaged
pending-forget file is named, not quoted, and hook-error lines hold time, event, stage and
type by construction. Hook times (owner decision 7) are information, never a problem; they're
measured inside the hook process, so Python's start-up isn't included.
"""

import re
import sqlite3
import stat
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta, tzinfo
from pathlib import Path

from memjoin.core.auto import parse_log_line, stopped_since
from memjoin.core.backups import copy_days, copy_file
from memjoin.core.clock import Clock, local_date, parse_instant
from memjoin.core.config import PAUSED, load_config
from memjoin.core.db import MOVED
from memjoin.core.errors import StorageError
from memjoin.core.forget_flow import pending
from memjoin.core.forget_here import old_memory
from memjoin.core.forgotten import back
from memjoin.core.moving import moved_to
from memjoin.core.paths import AUTO_LOG, CONFIG_NAME, DB_NAME, ERROR_LOG, HOOK_TIMES_LOG
from memjoin.core.plugin_version import read as read_plugin_version
from memjoin.core.sessions import Sessions
from memjoin.core.sync_checks import copy_check, devices_check, outbox_check

BACKUP_MAX_AGE_DAYS = 7
TIMES_WINDOW = timedelta(days=7)
FAILED_SHOWN = 10
ERRORS_SHOWN = 3
_MAX_MS = 3_600_000  # an hour: anything longer is a broken line
_EVENT = re.compile(r"[A-Za-z]{1,40}")
# ASCII digits only, at most 9: `isdigit` let `²` and 5,000-digit numbers reach `int`, which
# raised and failed doctor on an info line (wave 2, A6.18)
_MS = re.compile(r"[0-9]{1,9}")
_SQLITE_HEADER = b"SQLite format 3\x00"
_HEADER_SIZE = 100  # a database file is never shorter than SQLite's header
# `_log`'s shape: time, event, stage, exception type; anything else isn't shown
_ERROR_LINE = re.compile(r"\S{1,40} _?[A-Za-z?]{1,40} [\w-]{1,40} \w{1,80}")


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    text: str


def doctor(
    conn: sqlite3.Connection,
    home: Path,
    clock: Clock,
    zone: tzinfo | None,
    *,
    latest: int,
    code_version: str,
    missing_commands: Sequence[str],
    full: bool = False,
    mode_of: Callable[[Path], int] | None = None,
) -> list[Check]:
    """Every check, in a fixed order; a problem has `ok=False`. A check that fails on a
    damaged or odd database becomes a problem naming the error's type; the rest still run.
    `mode_of` gives a path's `st_mode` where POSIX modes mean something (None on Windows)."""
    steps: list[tuple[str, Callable[[], Check]]] = [
        ("schema", lambda: _schema(conn, home, latest)),
        ("config", lambda: _config(home)),
        ("estimates", lambda: _estimates(home)),
        ("delivery", lambda: _delivery(home)),
        ("integrity", lambda: _integrity(conn, full)),
        ("foreign keys", lambda: _foreign_keys(conn)),
        ("search index", lambda: _search(conn)),
        ("queue", lambda: _queue(conn, clock, zone)),
        ("forget", lambda: _forget(conn, home)),
        ("backups", lambda: _backups(conn, home, clock, zone)),
        ("permissions", lambda: _permissions(home, mode_of)),
        ("hook errors", lambda: _hook_errors(home)),
        ("hook times", lambda: _times(home, clock)),
        ("commands", lambda: _commands(missing_commands)),
        ("plugin", lambda: _plugin(home, code_version)),
        ("unattended", lambda: _unattended(home)),
    ]
    if _has_other_pcs(conn):
        others = lambda: Check("other PCs", *devices_check(conn, clock))  # noqa: E731
        steps.insert([name for name, _ in steps].index("permissions"), ("other PCs", others))
    return _run(steps)


def _has_other_pcs(conn: sqlite3.Connection) -> bool:
    """Whether another PC sends to this memory. A schema without `devices`, or a damaged
    file, is the first checks' business."""
    try:
        return bool(conn.execute("SELECT 1 FROM devices WHERE retired_at IS NULL").fetchone())
    except sqlite3.DatabaseError:
        return False


def pc_doctor(
    home: Path,
    clock: Clock,
    *,
    latest: int,
    code_version: str,
    missing_commands: Sequence[str],
    mode_of: Callable[[Path], int] | None = None,
) -> list[Check]:
    """The checks of a PC whose memory is on a server: the database's are made there."""
    return _run(
        [
            ("config", lambda: _config(home)),
            ("estimates", lambda: _estimates(home)),
            ("delivery", lambda: _delivery(home)),
            ("outbox", lambda: Check("outbox", *outbox_check(home, clock))),
            ("copy", lambda: Check("copy", *copy_check(home, clock, latest))),
            ("permissions", lambda: _permissions(home, mode_of)),
            ("hook errors", lambda: _hook_errors(home)),
            ("hook times", lambda: _times(home, clock)),
            ("commands", lambda: _commands(missing_commands)),
            ("plugin", lambda: _plugin(home, code_version)),
            ("old memory", lambda: _old_memory(home)),
        ]
    )


def _old_memory(home: Path) -> Check:
    """Information: how long it stays is the user's choice."""
    if not (found := old_memory(home)):
        return Check("old memory", True, "none here")
    text = f"from before the move: {', '.join(found)}; `memjoin forget` doesn't reach it"
    return Check("old memory", True, text)


def _run(steps: Sequence[tuple[str, Callable[[], Check]]]) -> list[Check]:
    checks = []
    for name, step in steps:
        try:
            checks.append(step())
        except (sqlite3.Error, OSError, ValueError) as exc:
            checks.append(Check(name, False, f"couldn't check ({type(exc).__name__})"))
    return checks


def _permissions(home: Path, mode_of: Callable[[Path], int] | None) -> Check:
    """Only the user may read the memory (wave 2, 0.2; `init` creates the folder 0o700): the
    data folder has no group or other bits. Inside a private folder no one else can reach a
    file, whatever its mode (SQLite makes `-wal` and `-shm` by the umask), so `memory.db` is
    named only when the folder is open too (wave 2, A6.1: a fresh POSIX install failed). Only
    stats, never changes a mode; a missing folder is another check's business."""
    if mode_of is None:
        return Check("permissions", True, "not checked on Windows")
    try:
        folder = mode_of(home)
    except FileNotFoundError:
        return Check("permissions", True, "nothing to check")
    if not folder & 0o077:
        return Check("permissions", True, "only you can read the data")
    too_open = [f"data folder {stat.S_IMODE(folder):o}"]
    try:
        db_mode = mode_of(home / DB_NAME)
    except FileNotFoundError:
        db_mode = 0
    fix = "run `chmod 700` on the data folder"
    if db_mode & 0o077:
        too_open.append(f"memory.db {stat.S_IMODE(db_mode):o}")
        fix += " and `chmod 600` on memory.db"
    return Check("permissions", False, f"others can read: {', '.join(too_open)}; {fix}")


def _commands(missing: Sequence[str]) -> Check:
    """The lookup is the shell's PATH, which can differ from the one Claude Code starts with."""
    if not missing:
        return Check("commands", True, "all on this shell's PATH")
    text = (
        f"not on this shell's PATH: {', '.join(missing)}; close every Claude Code session, then "
        "reinstall with `uv tool install --force`"
    )
    if "memjoin-guard" in missing:
        text += " (the consolidator's Bash limits are off)"
    return Check("commands", False, text)


def _plugin(home: Path, code_version: str) -> Check:
    """Equal or not, no ordering: either side can be the one that is behind."""
    try:
        seen = read_plugin_version(home)
    except ValueError:
        return Check("plugin", False, "the version file is damaged; the next session rewrites it")
    if seen is None:
        return Check("plugin", True, "not seen yet (start a Claude Code session with the plugin)")
    if seen == code_version:
        return Check("plugin", True, seen)
    return Check(
        "plugin",
        False,
        f"plugin {seen}, code {code_version}; close every Claude Code session, then run "
        "`uv tool upgrade memjoin` and `claude plugin update memjoin@memjoin`, and start "
        "Claude Code again",
    )


def hook_times(home: Path, clock: Clock) -> dict[str, tuple[int, int, int]]:
    """Per hook event over the last 7 days (boundary included, future lines left out): (runs,
    median ms, slowest ms). Lines that aren't exactly `<UTC time> <event> <ms>` are skipped."""
    now = clock.now()
    found: dict[str, list[int]] = {}
    for line in _lines(home / HOOK_TIMES_LOG):
        parts = line.split(" ")
        if len(parts) != 3 or not _MS.fullmatch(parts[2]) or not _EVENT.fullmatch(parts[1]):
            continue
        try:
            at = parse_instant(parts[0])
        except ValueError:
            continue
        ms = int(parts[2])
        if not (now - TIMES_WINDOW <= at <= now) or ms > _MAX_MS:
            continue
        found.setdefault(parts[1], []).append(ms)
    return {e: (len(v), statistics.median_low(v), max(v)) for e, v in found.items()}


def error_lines(home: Path) -> list[str]:
    """The hook-error log's non-blank lines."""
    return _lines(home / ERROR_LOG)


# --- the checks ---


def _schema(conn: sqlite3.Connection, home: Path, latest: int) -> Check:
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version >= MOVED:
        where = moved_to(home) or "another machine"
        text = (
            f"this memory has moved to {where}, and nothing is stored here; `memjoin forget` "
            "there doesn't reach this folder: delete it once it isn't needed as a way back"
        )
        return Check("schema", False, text)
    if version == latest:
        return Check("schema", True, f"v{version} (current)")
    if version < latest:
        return Check("schema", False, f"v{version}, v{latest} available: run memjoin migrate")
    return Check("schema", False, f"v{version} is newer than this memjoin (v{latest})")


def _integrity(conn: sqlite3.Connection, full: bool) -> Check:
    pragma = "integrity_check" if full else "quick_check"
    try:
        rows = [r[0] for r in conn.execute(f"PRAGMA {pragma}")]
    except sqlite3.DatabaseError as exc:
        return Check("integrity", False, f"{pragma} failed ({type(exc).__name__})")
    if rows == ["ok"]:
        return Check("integrity", True, f"{pragma}: ok")
    return Check("integrity", False, f"{pragma}: {len(rows)} problem(s); copies are in backups/")


def _foreign_keys(conn: sqlite3.Connection) -> Check:
    counts: dict[str, int] = {}
    for row in conn.execute("PRAGMA foreign_key_check"):
        counts[row[0]] = counts.get(row[0], 0) + 1
    if not counts:
        return Check("foreign keys", True, "no broken references")
    listed = ", ".join(f"{table} ({n})" for table, n in sorted(counts.items()))
    return Check("foreign keys", False, f"broken references in {listed}")


def _search(conn: sqlite3.Connection) -> Check:
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    tables = ("search_words", "search_trigrams")
    missing = [t for t in tables if t not in names]
    if missing:
        return Check("search index", False, f"missing: {', '.join(missing)}")
    for table in tables:
        try:  # rank 1: also against the content table (external content; wave 2, A6.6)
            conn.execute(f"INSERT INTO {table} ({table}, rank) VALUES ('integrity-check', 1)")
        except sqlite3.DatabaseError as exc:
            return Check("search index", False, f"{table}: {type(exc).__name__}")
    return Check("search index", True, "ok")


def _queue(conn: sqlite3.Connection, clock: Clock, zone: tzinfo | None) -> Check:
    status = Sessions(conn, clock, zone).queue()
    text = f"{status.pending} waiting"
    if status.oldest_pending is not None:
        text += f" (oldest {status.oldest_pending.isoformat()})"
    if not status.failed:
        return Check("queue", True, text)
    ids = [
        f"s{r[0]}"
        for r in conn.execute("SELECT id FROM sessions WHERE status = 'failed' ORDER BY id")
    ]
    more = len(ids) - FAILED_SHOWN
    shown = ", ".join(ids[:FAILED_SHOWN]) + (f" +{more} more" if more > 0 else "")
    return Check("queue", False, f"{text}; failed: {shown} (memjoin requeue <id>)")


def _forget(conn: sqlite3.Connection, home: Path) -> Check:
    try:
        state = pending(home)
    except StorageError as exc:
        return Check("forget", False, f"forget-pending.json is damaged ({type(exc).__name__})")
    if state is None:
        if refs := back(conn):
            text = f"forgotten, and here again after a restore: {', '.join(refs)}"
            return Check("forget", False, f"{text}; run memjoin forget for each")
        return Check("forget", True, "no unfinished forget")
    text = (
        f"unfinished forget of {state.ref} (step {state.step.value}): run memjoin forget --finish"
    )
    if (home / ".git").is_dir():  # its history reset needs git (wave 2, A1.2)
        text += " with git on PATH"
    return Check("forget", False, text)


def _backups(conn: sqlite3.Connection, home: Path, clock: Clock, zone: tzinfo | None) -> Check:
    days = copy_days(home / "backups")
    if not days:
        used = conn.execute("SELECT 1 FROM sessions LIMIT 1").fetchone() is not None
        return Check("backups", not used, "no backup yet" if used else "none (nothing to back up)")
    newest = days[-1]
    broken = _not_a_copy(copy_file(home / "backups", newest))
    if broken is not None:
        return Check("backups", False, f"newest {newest.isoformat()} {broken}")
    age = (local_date(clock.now(), zone) - newest).days
    return Check(
        "backups", age <= BACKUP_MAX_AGE_DAYS, f"newest {newest.isoformat()} ({age} days old)"
    )


def _not_a_copy(path: Path) -> str | None:
    """Why the copy can't be a database, or None: the name alone said ok, so a 0-byte copy
    passed (wave 2, A6.22). Its size and first 16 bytes only; an encrypted copy (phase 6)
    will need its own test."""
    try:
        size = path.stat().st_size
        with path.open("rb") as file:
            head = file.read(len(_SQLITE_HEADER))
    except OSError as exc:
        return f"can't be read ({type(exc).__name__})"
    if size < _HEADER_SIZE or head != _SQLITE_HEADER:
        return f"is not a database copy ({size} bytes)"
    return None


def _config(home: Path) -> Check:
    """config.toml's notes, which never quote the file (wave 2, A6.2: it said all ok while an
    unreadable file had emptied the exclude list)."""
    config, problems = load_config(home / CONFIG_NAME)
    if not problems:
        return Check("config", True, "read" if (home / CONFIG_NAME).exists() else "no file")
    paused = [] if config.exclude_known else [PAUSED]
    return Check("config", False, "; ".join([*problems, *paused]))


def _estimates(home: Path) -> Check:
    """Whether the estimate correction is on (D-048). Information only, and no number: Claude
    may read doctor's output. A bad value is the config check's problem; the switch stays on."""
    if load_config(home / CONFIG_NAME)[0].correct:
        return Check("estimates", True, "corrected")
    return Check("estimates", True, "not corrected (config.toml [estimates] correct = false)")


LOOKS_UP = 'Claude looks records up (config.toml [memory] delivery = "push" sends them instead)'
PUSHED = "records pushed with each prompt"


def _delivery(home: Path) -> Check:
    """How records reach Claude (`core.delivery`). Information only. What the setting says:
    a session that started before a switch to look-up keeps the push until it restarts. A
    bad value is the config check's problem; it gives the default."""
    looks_up = load_config(home / CONFIG_NAME)[0].lookup
    return Check("delivery", True, LOOKS_UP if looks_up else PUSHED)


def _unattended(home: Path) -> Check:
    """`consolidate --auto`, from its stop mark and the last line of its log. Fixed words, ids
    and instants only: anything of another shape is reported, not quoted."""
    since = stopped_since(home)
    if since is not None:
        return Check(
            "unattended",
            False,
            f"stopped since {since}: a run logged a session of its own; fix the claude flags, "
            "then memjoin consolidate --auto --resume",
        )
    lines = _lines(home / AUTO_LOG)
    if not lines:
        return Check("unattended", True, "not used yet")
    last = parse_log_line(lines[-1])
    if last is None:
        return Check("unattended", False, "the last line of logs/auto-runs.log is damaged")
    if last.outcome == "ok":
        return Check("unattended", True, f"last run r{last.run_id} ok, {last.at}")
    return Check(
        "unattended",
        False,
        f"last run r{last.run_id}: {last.outcome}, {last.at} "
        "(logs/auto-runs.log; a later good run clears this)",
    )


def _hook_errors(home: Path) -> Check:
    lines = error_lines(home)
    if not lines:
        return Check("hook errors", True, "0")
    shown = "; ".join(
        line if _ERROR_LINE.fullmatch(line) else "(a line of another shape)"
        for line in lines[-ERRORS_SHOWN:]
    )
    return Check("hook errors", False, f"{len(lines)} (newest: {shown}); memjoin doctor --clear")


def _times(home: Path, clock: Clock) -> Check:
    times = hook_times(home, clock)
    if not times:
        return Check("hook times", True, "no timings yet")
    parts = [
        f"{event}: median {med} ms, slowest {top} ms (n={n})"
        for event, (n, med, top) in sorted(times.items())
    ]
    note = " (last 7 days; Python start-up not included)"
    return Check("hook times", True, "; ".join(parts) + note)


def _lines(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError, NotADirectoryError, IsADirectoryError:
        return []
    return [line for line in text.splitlines() if line.strip()]
