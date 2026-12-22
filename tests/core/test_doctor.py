"""`memjoin doctor`'s checks (slice 6 cycle 13)."""

import os
import sqlite3
import stat
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.config import PAUSED
from memjoin.core.db import connect
from memjoin.core.doctor import Check, doctor, hook_times, pc_doctor
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import AUTO_LOG, AUTO_STOPPED
from memjoin.core.plugin_version import record
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 6, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
LATEST = len(packaged_migrations())


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "home"
    (h / "backups").mkdir(parents=True)
    (h / "logs").mkdir()
    return h


def db(home: Path, upto: int | None = None) -> sqlite3.Connection:
    c = connect(home / "memory.db")
    steps = packaged_migrations() if upto is None else packaged_migrations()[:upto]
    migrate(c, steps, backup_dir=None, clock=CLOCK)
    return c


def session(conn: sqlite3.Connection, ext: str = "s1") -> int:
    return (
        Sessions(conn, CLOCK)
        .start(ext, cwd="/w", transcript_src=None, source=StartSource.STARTUP)
        .id
    )


def run(
    conn: sqlite3.Connection,
    home: Path,
    *,
    code: str = "0.1.0",
    missing: tuple[str, ...] = (),
    full: bool = False,
) -> list[Check]:
    return doctor(
        conn,
        home,
        CLOCK,
        UTC,
        latest=LATEST,
        code_version=code,
        missing_commands=missing,
        full=full,
    )


def checks(conn: sqlite3.Connection, home: Path, *, full: bool = False) -> dict[str, Check]:
    return {c.name: c for c in run(conn, home, full=full)}


SQLITE_HEADER = b"SQLite format 3\x00"


def backup(home: Path, day: str, content: bytes | None = None) -> None:
    """A rotating copy; by default one that looks like a database (header and a page)."""
    data = SQLITE_HEADER + bytes(4080) if content is None else content
    (home / "backups" / f"memory-{day}.db").write_bytes(data)


def healthy(home: Path) -> sqlite3.Connection:
    conn = db(home)
    session(conn)
    backup(home, "2026-11-06")
    return conn


def test_a_healthy_data_dir(home: Path) -> None:
    result = checks(healthy(home), home)
    assert [name for name, c in result.items() if not c.ok] == []
    assert list(result) == [
        "schema",
        "config",
        "estimates",
        "delivery",
        "integrity",
        "foreign keys",
        "search index",
        "queue",
        "forget",
        "backups",
        "permissions",
        "hook errors",
        "hook times",
        "commands",
        "plugin",
        "unattended",
    ]
    assert result["schema"].text == f"v{LATEST} (current)"
    assert result["hook times"].text == "no timings yet"


def test_the_config_check(home: Path) -> None:
    """Wave 2, A6.2: doctor said all ok while an unreadable file had emptied the exclude list."""
    conn = healthy(home)
    assert checks(conn, home)["config"] == Check("config", True, "no file")
    (home / "config.toml").write_text('[time]\nzone = "Europe/Berlin"\n', encoding="utf-8")
    assert checks(conn, home)["config"] == Check("config", True, "read")
    (home / "config.toml").write_text(
        '[consolidate]\nexclude = ["C:\\Users\\secretname"]\n', encoding="utf-8"
    )
    bad = checks(conn, home)["config"]
    assert not bad.ok
    assert "can't be read" in bad.text
    assert "consolidation waits" in bad.text
    assert "secretname" not in bad.text
    (home / "config.toml").write_text('[time]\nzone = "Mars/X"\n', encoding="utf-8")
    zone = checks(conn, home)["config"]
    assert not zone.ok
    assert "consolidation waits" not in zone.text
    # a misplaced exclude list (wave 2, A6.13): named once, and consolidation waits
    (home / "config.toml").write_text("[consolidate]\nexcludes = ['/w/x']\n", encoding="utf-8")
    assert checks(conn, home)["config"] == Check(
        "config", False, "unknown setting consolidate.excludes; " + PAUSED
    )


def test_an_old_or_new_schema(home: Path) -> None:
    old = db(home, LATEST - 1)
    result = checks(old, home)
    assert not result["schema"].ok
    assert "memjoin migrate" in result["schema"].text
    old.execute(f"PRAGMA user_version = {LATEST + 1}")
    assert not checks(old, home)["schema"].ok


def test_a_broken_reference(home: Path) -> None:
    conn = healthy(home)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute(
        "INSERT INTO facts (uuid, text, category, confidence, recorded_at, episode_id) "
        "VALUES ('u', 'zqxdoctor', 'other', 0.5, ?, 99)",
        (format_instant(NOW),),
    )
    conn.execute("PRAGMA foreign_keys = ON")
    result = checks(conn, home)
    assert not result["foreign keys"].ok
    assert "facts" in result["foreign keys"].text
    assert all("zqxdoctor" not in c.text for c in result.values())


def test_a_broken_search_index(home: Path) -> None:
    conn = healthy(home)
    Memory(conn, CLOCK, UTC).add_fact(
        "uses uv daily", Category.TOOLING, confidence=0.9, provenance=Provenance(Source.STATED)
    )
    conn.execute("DELETE FROM search_words_data WHERE id > 10")
    assert not checks(conn, home)["search index"].ok


def with_a_fact(home: Path) -> sqlite3.Connection:
    conn = healthy(home)
    Memory(conn, CLOCK, UTC).add_fact(
        "uses uv daily", Category.TOOLING, confidence=0.9, provenance=Provenance(Source.STATED)
    )
    return conn


def test_a_healthy_index_with_records_is_ok(home: Path) -> None:
    assert checks(with_a_fact(home), home)["search index"] == Check("search index", True, "ok")


@pytest.mark.parametrize("table", ["search_words", "search_trigrams"])
def test_an_index_row_without_its_content_is_a_problem(home: Path, table: str) -> None:
    """Wave 2, A6.6: without `rank = 1` FTS5 checks only the index's own structure."""
    conn = with_a_fact(home)
    conn.execute(f"INSERT INTO {table} (rowid, body, keywords) VALUES (99999, 'ghost', '')")
    assert checks(conn, home)["search index"] == Check(
        "search index", False, f"{table}: DatabaseError"
    )


def test_content_the_index_never_got_is_a_problem(home: Path) -> None:
    conn = with_a_fact(home)
    conn.execute("DROP TRIGGER search_docs_ai")  # a write behind the index's back
    conn.execute(
        "INSERT INTO search_docs (kind, ref_id, body, keywords) VALUES ('fact', 99, 'x', '')"
    )
    assert checks(conn, home)["search index"] == Check(
        "search index", False, "search_words: DatabaseError"
    )


def test_the_queue(home: Path) -> None:
    conn = healthy(home)
    assert checks(conn, home)["queue"].text == "0 waiting"
    early = format_instant(NOW - timedelta(days=2))
    for ext in ("a", "b", "c"):
        session(conn, ext)
    conn.execute(
        "UPDATE sessions SET status = 'pending', started_at = ?, ended_at = ? "
        "WHERE ext_id IN ('a', 'b')",
        (early, early),
    )
    failed = conn.execute("SELECT id FROM sessions WHERE ext_id = 'c'").fetchone()[0]
    conn.execute(
        "UPDATE sessions SET status = 'failed', ended_at = ? WHERE id = ?",
        (format_instant(NOW), failed),
    )
    queue = checks(conn, home)["queue"]
    assert not queue.ok
    assert "2 waiting" in queue.text
    assert "2026-11-04" in queue.text
    assert f"s{failed}" in queue.text
    assert "requeue" in queue.text


def test_a_going_session_at_a_checkpoint_waits(home: Path) -> None:
    conn = healthy(home)
    session(conn, "a")
    conn.execute(
        "UPDATE sessions SET status = 'pending', checkpoint_at = ? WHERE ext_id = 'a'",
        (format_instant(NOW - timedelta(days=2)),),
    )
    queue = checks(conn, home)["queue"]
    assert (queue.ok, queue.text) == (True, "1 waiting (oldest 2026-11-04)")


def test_many_failed_sessions_are_capped(home: Path) -> None:
    conn = healthy(home)
    for n in range(13):
        session(conn, f"x{n}")
    conn.execute(
        "UPDATE sessions SET status = 'failed', ended_at = ? WHERE ext_id LIKE 'x%'",
        (format_instant(NOW),),
    )
    assert "+3 more" in checks(conn, home)["queue"].text


def test_an_unfinished_forget(home: Path) -> None:
    from memjoin.core.forget_flow import PENDING_NAME, Pending, Step, _encode

    conn = healthy(home)
    (home / PENDING_NAME).write_bytes(
        _encode(Pending("f13", False, Step.DELETED, "t", (), ("f13",)))
    )
    result = checks(conn, home)["forget"]
    assert not result.ok
    assert "f13" in result.text
    assert "deleted" in result.text
    assert "--finish" in result.text
    assert "git" not in result.text
    (home / ".git").mkdir()  # a repository: the history reset needs git (wave 2, A1.2)
    assert checks(conn, home)["forget"].text.endswith("--finish with git on PATH")
    (home / PENDING_NAME).write_text("{broken")
    broken = checks(conn, home)["forget"]
    assert not broken.ok
    assert PENDING_NAME in broken.text


@pytest.mark.parametrize(
    ("days", "has_session", "ok"),
    [(None, True, False), (None, False, True), (8, True, False), (7, True, True), (0, True, True)],
)
def test_backups(home: Path, days: int | None, has_session: bool, ok: bool) -> None:
    conn = db(home)
    if has_session:
        session(conn)
    (home / "backups" / "memory-v8-20261101T000000Z.db").write_bytes(b"x")  # ignored
    if days is not None:
        backup(home, (NOW - timedelta(days=days)).date().isoformat())
    assert checks(conn, home)["backups"].ok is ok


@pytest.mark.parametrize(
    ("content", "ok"),
    [
        (b"", False),
        (SQLITE_HEADER + bytes(83), False),  # 99 bytes: shorter than SQLite's header
        (SQLITE_HEADER + bytes(84), True),  # 100 bytes
        (SQLITE_HEADER + bytes(4080), True),
        (SQLITE_HEADER[:15] + b"!" + bytes(4080), False),
        (b"x" * 4096, False),
    ],
)
def test_the_newest_copy_must_look_like_a_database(home: Path, content: bytes, ok: bool) -> None:
    """Wave 2, A6.22: the check trusted the file name, so a 0-byte copy was fine."""
    conn = db(home)
    session(conn)
    backup(home, "2026-11-06", content)
    result = checks(conn, home)["backups"]
    assert result.ok is ok
    if not ok:
        assert result.text == f"newest 2026-11-06 is not a database copy ({len(content)} bytes)"


def test_only_the_newest_copy_is_read(home: Path) -> None:
    conn = db(home)
    session(conn)
    backup(home, "2026-11-04")
    backup(home, "2026-11-05", b"")
    assert not checks(conn, home)["backups"].ok
    backup(home, "2026-11-06")
    assert checks(conn, home)["backups"].ok  # the broken older one is left alone


def test_a_copy_that_cant_be_read_is_a_problem(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = db(home)
    session(conn)
    backup(home, "2026-11-06")

    def refuse(*args: object, **kw: object) -> object:
        raise PermissionError("no")

    monkeypatch.setattr(Path, "open", refuse)
    result = checks(conn, home)["backups"]
    assert (result.ok, result.text) == (False, "newest 2026-11-06 can't be read (PermissionError)")


def test_hook_errors(home: Path) -> None:
    conn = healthy(home)
    lines = [f"2026-11-0{i}T10:00:00Z UserPromptSubmit push OSError" for i in range(1, 5)]
    (home / "logs" / "hook-errors.log").write_text("\n".join(lines) + "\n")
    result = checks(conn, home)["hook errors"]
    assert not result.ok
    assert result.text.startswith("4 ")
    assert lines[0] not in result.text
    assert all(line in result.text for line in lines[1:])


def test_hook_times(home: Path) -> None:
    stamp = format_instant(NOW - timedelta(hours=1))
    old = format_instant(NOW - timedelta(days=8))
    log = [
        f"{stamp} UserPromptSubmit 100",
        f"{stamp} UserPromptSubmit 140",
        f"{stamp} UserPromptSubmit 900",
        f"{stamp} UserPromptSubmit 120",
        f"{stamp} SessionStart 300",
        f"{old} SessionStart 9000",
        "garbage line",
        f"{stamp} Stop notanumber",
    ]
    (home / "logs" / "hook-times.log").write_text("\n".join(log) + "\n")
    times = hook_times(home, CLOCK)
    assert times == {"UserPromptSubmit": (4, 120, 900), "SessionStart": (1, 300, 300)}
    result = checks(healthy(home), home)["hook times"]
    assert result.ok
    assert "UserPromptSubmit: median 120 ms, slowest 900 ms (n=4)" in result.text
    assert "start-up" in result.text


@pytest.mark.parametrize(
    "ms",
    ["²", "٣", "5" * 5000, "+5", "-5", "", "1234567890"],
    ids=["superscript", "arabic-indic", "5000 digits", "plus", "minus", "empty", "10 digits"],
)
def test_an_odd_duration_is_skipped(home: Path, ms: str) -> None:
    """Wave 2, A6.18: `isdigit` let `²` and huge numbers through to `int`, which raised."""
    stamp = format_instant(NOW - timedelta(hours=1))
    log = [f"{stamp} Stop 100", f"{stamp} Stop {ms}", f"{stamp} Stop 0", f"{stamp} Stop 007"]
    (home / "logs" / "hook-times.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    assert hook_times(home, CLOCK) == {"Stop": (3, 7, 100)}


def test_nine_digits_parse_and_are_dropped_as_too_long(home: Path) -> None:
    stamp = format_instant(NOW - timedelta(hours=1))
    lines = f"{stamp} Stop 123456789\n{stamp} Stop 5\n"
    (home / "logs" / "hook-times.log").write_text(lines, encoding="utf-8")
    assert hook_times(home, CLOCK) == {"Stop": (1, 5, 5)}  # over _MAX_MS: a broken line


def test_full_uses_the_integrity_check(home: Path) -> None:
    assert "integrity_check" in checks(healthy(home), home, full=True)["integrity"].text
    assert "quick_check" in checks(healthy(home), home)["integrity"].text


def test_backup_age_uses_the_local_date(home: Path) -> None:
    from zoneinfo import ZoneInfo

    conn = db(home)
    session(conn)
    late = FixedClock(datetime(2026, 11, 6, 23, 30, tzinfo=UTC))  # 2026-11-07 in Copenhagen
    backup(home, "2026-10-31")  # 7 days before the local date, 6 before the UTC one
    (home / "backups" / "memory-2026-13-45.db").write_bytes(b"x")  # not a date: ignored
    zone = ZoneInfo("Europe/Copenhagen")
    all_checks = doctor(
        conn, home, late, zone, latest=LATEST, code_version="0.1.0", missing_commands=()
    )
    result = {c.name: c for c in all_checks}["backups"]
    assert result.text == "newest 2026-10-31 (7 days old)"
    assert result.ok


def test_doctor_reads_only(home: Path) -> None:
    conn = healthy(home)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = (home / "memory.db").read_bytes()
    fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    checks(conn, home, full=True)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert (home / "memory.db").read_bytes() == before
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == fk
    assert sorted(p.name for p in (home / "logs").iterdir()) == []


AUTO_OK = "2026-11-06T10:00:00Z r7 ok batch_tokens=9 input=1 model=m seconds=3"
AUTO_DOWN = "2026-11-06T11:00:00Z r8 unavailable batch_tokens=9 model=m seconds=0"


def unattended(home: Path, log: str | None = None) -> Check:
    if log is not None:
        (home / AUTO_LOG).write_text(log, encoding="utf-8", newline="")
    return {c.name: c for c in run(healthy(home), home)}["unattended"]


@pytest.mark.parametrize("log", [None, "", "\n\n"])
def test_unattended_not_used_yet(home: Path, log: str | None) -> None:
    result = unattended(home, log)
    assert (result.ok, result.text) == (True, "not used yet")


@pytest.mark.parametrize("end", ["\n", "\r\n", "\n\n"])
def test_unattended_reads_the_last_call(home: Path, end: str) -> None:
    result = unattended(home, f"{AUTO_DOWN}\n{AUTO_OK}{end}")
    assert (result.ok, result.text) == (True, "last run r7 ok, 2026-11-06T10:00:00Z")


def test_unattended_last_call_failed(home: Path) -> None:
    result = unattended(home, f"{AUTO_OK}\n{AUTO_DOWN}\n")
    assert not result.ok
    assert result.text == (
        "last run r8: unavailable, 2026-11-06T11:00:00Z "
        "(logs/auto-runs.log; a later good run clears this)"
    )


def test_unattended_an_unreadable_stop_is_still_a_stop(home: Path) -> None:
    (home / AUTO_STOPPED).mkdir()
    result = unattended(home)
    assert not result.ok
    assert "stopped since an unknown time" in result.text


def test_unattended_a_stop_comes_first(home: Path) -> None:
    (home / AUTO_STOPPED).write_text("2026-11-06T09:00:00Z", encoding="utf-8")
    result = unattended(home, AUTO_OK + "\n")
    assert not result.ok
    assert "stopped since 2026-11-06T09:00:00Z" in result.text
    assert "memjoin consolidate --auto --resume" in result.text


def test_unattended_never_quotes_a_damaged_stamp(home: Path) -> None:
    (home / AUTO_STOPPED).write_text("zqxsecret", encoding="utf-8")
    result = unattended(home)
    assert not result.ok
    assert "zqxsecret" not in result.text


@pytest.mark.parametrize(
    "line",
    [
        "zqxsecret",
        "2026-11-06T11:00:00Z r8 zqxsecret batch_tokens=9",
        "2026-11-06T11:00:00Z zqxsecret ok batch_tokens=9",
        "zqxsecret r8 ok batch_tokens=9",
    ],
)
def test_unattended_never_quotes_a_damaged_line(home: Path, line: str) -> None:
    result = unattended(home, line + "\n")
    assert not result.ok
    assert "zqxsecret" not in result.text


def test_the_install_checks_come_last(home: Path) -> None:
    assert [c.name for c in run(healthy(home), home)][-4:] == [
        "hook times",
        "commands",
        "plugin",
        "unattended",
    ]


def test_every_command_found_is_fine(home: Path) -> None:
    result = {c.name: c for c in run(healthy(home), home)}["commands"]
    assert result.ok
    assert "this shell's PATH" in result.text


def test_a_missing_command_is_a_problem(home: Path) -> None:
    result = {c.name: c for c in run(healthy(home), home, missing=("memjoin-mcp",))}["commands"]
    assert not result.ok
    assert "memjoin-mcp" in result.text
    assert "this shell's PATH" in result.text
    assert "uv tool install --force" in result.text
    assert "close every Claude Code session" in result.text
    assert "guard" not in result.text


def test_missing_commands_are_named_in_order(home: Path) -> None:
    missing = ("memjoin", "sysbackup")
    result = {c.name: c for c in run(healthy(home), home, missing=missing)}["commands"]
    assert not result.ok
    assert "not on this shell's PATH: memjoin, sysbackup;" in result.text


def test_a_missing_guard_says_the_limits_are_off(home: Path) -> None:
    missing = ("memjoin-hook", "memjoin-guard")
    result = {c.name: c for c in run(healthy(home), home, missing=missing)}["commands"]
    assert not result.ok
    assert "memjoin-hook, memjoin-guard" in result.text
    assert "limits are off" in result.text


def plugin_check(home: Path, code: str = "0.1.0") -> Check:
    return {c.name: c for c in run(healthy(home), home, code=code)}["plugin"]


def test_a_plugin_not_seen_yet_is_fine(home: Path) -> None:
    result = plugin_check(home)
    assert result.ok
    assert "not seen yet" in result.text


def test_a_matching_plugin_is_fine(home: Path) -> None:
    record(home, "0.1.0")
    result = plugin_check(home)
    assert result.ok
    assert "0.1.0" in result.text


@pytest.mark.parametrize(("plugin", "code"), [("0.1.0", "0.2.0"), ("0.2.0", "0.1.0")])
def test_versions_that_differ_either_way_are_a_problem(home: Path, plugin: str, code: str) -> None:
    record(home, plugin)
    result = plugin_check(home, code=code)
    assert not result.ok
    assert f"plugin {plugin}" in result.text
    assert f"code {code}" in result.text
    assert "uv tool upgrade memjoin" in result.text
    assert "claude plugin update memjoin@memjoin" in result.text
    assert "close every Claude Code session" in result.text


def test_a_damaged_version_file_is_a_problem_and_isnt_quoted(home: Path) -> None:
    path = home / "logs" / "plugin-version"
    path.write_text("zqxprivate", encoding="utf-8")
    result = plugin_check(home)
    assert not result.ok
    assert "damaged" in result.text
    assert "zqxprivate" not in result.text


def test_missing_search_tables_are_a_problem(home: Path) -> None:
    conn = healthy(home)
    conn.execute("DROP TABLE search_trigrams")
    result = checks(conn, home)["search index"]
    assert not result.ok
    assert "search_trigrams" in result.text


def test_a_blank_and_absent_error_log(home: Path) -> None:
    conn = healthy(home)
    assert checks(conn, home)["hook errors"].text == "0"
    (home / "logs" / "hook-errors.log").write_text("\n\n")
    assert checks(conn, home)["hook errors"].ok


def test_odd_timing_lines_are_skipped(home: Path) -> None:
    edge = format_instant(NOW - timedelta(days=7))
    future = format_instant(NOW + timedelta(hours=1))
    stamp = format_instant(NOW)
    log = [
        f"{edge} Stop 50",
        f"{future} Stop 70",
        f"{stamp} Stop -5",
        f"{stamp} Stop 99999999",
        f"{stamp} Stop 10 extra",
    ]
    (home / "logs" / "hook-times.log").write_text("\n".join(log) + "\n")
    assert hook_times(home, CLOCK) == {"Stop": (1, 50, 50)}  # only the 7-day edge counts


def test_a_failing_check_doesnt_stop_the_others(home: Path) -> None:
    conn = healthy(home)
    conn.execute("ALTER TABLE sessions RENAME COLUMN status TO state")
    result = checks(conn, home)
    assert list(result)[-1] == "unattended"
    assert not result["queue"].ok
    assert "couldn't check" in result["queue"].text


def test_odd_error_lines_are_not_echoed(home: Path) -> None:
    conn = healthy(home)
    odd = "someone pasted zqxsecret text into this log by hand"
    (home / "logs" / "hook-errors.log").write_text(odd + chr(10))
    result = checks(conn, home)["hook errors"]
    assert "zqxsecret" not in result.text


# --- permissions (wave 2, 0.2) ---


def modes(home: Path, folder: int | None, db_file: int | None) -> Callable[[Path], int]:
    """A stand-in `stat` (`st_mode`): POSIX modes can't be set on every test machine."""
    table = {home: folder, home / "memory.db": db_file}

    def mode_of(path: Path) -> int:
        found = table.get(path)
        if found is None:
            raise FileNotFoundError(path)
        kind = stat.S_IFDIR if path == home else stat.S_IFREG
        return kind | found

    return mode_of


def permissions(
    conn: sqlite3.Connection, home: Path, mode_of: Callable[[Path], int] | None
) -> Check:
    found = doctor(
        conn,
        home,
        CLOCK,
        UTC,
        latest=LATEST,
        code_version="0.1.0",
        missing_commands=(),
        mode_of=mode_of,
    )
    return {c.name: c for c in found}["permissions"]


@pytest.mark.parametrize(
    ("folder", "db_file"), [(0o700, 0o600), (0o600, 0o400), (0o700, None), (0o700, 0o644)]
)
def test_a_private_data_dir_passes(home: Path, folder: int, db_file: int | None) -> None:
    result = permissions(healthy(home), home, modes(home, folder, db_file))
    assert result.ok


@pytest.mark.parametrize(
    ("folder", "db_file", "named"),
    [
        (0o755, 0o600, ["data folder 755"]),
        (0o750, 0o600, ["data folder 750"]),
        (0o705, 0o600, ["data folder 705"]),
        (0o755, 0o644, ["data folder 755", "memory.db 644"]),
        (0o777, 0o666, ["data folder 777", "memory.db 666"]),
    ],
)
def test_a_data_dir_others_can_read_is_a_problem(
    home: Path, folder: int, db_file: int, named: list[str]
) -> None:
    result = permissions(healthy(home), home, modes(home, folder, db_file))
    assert not result.ok
    for part in named:
        assert part in result.text
    assert "`chmod 700` on the data folder" in result.text
    assert ("`chmod 600` on memory.db" in result.text) == any("memory.db" in p for p in named)
    assert str(home) not in result.text
    assert home.name not in result.text.split()


def test_permissions_are_not_checked_without_posix_modes(home: Path) -> None:
    result = permissions(healthy(home), home, None)
    assert (result.ok, result.text) == (True, "not checked on Windows")


def test_a_missing_data_folder_is_not_a_permissions_problem(home: Path) -> None:
    result = permissions(healthy(home), home, modes(home, None, None))
    assert (result.ok, result.text) == (True, "nothing to check")


def test_a_stat_error_is_reported_and_the_rest_still_run(home: Path) -> None:
    def broken(path: Path) -> int:
        raise PermissionError(path)

    found = doctor(
        healthy(home),
        home,
        CLOCK,
        UTC,
        latest=LATEST,
        code_version="0.1.0",
        missing_commands=(),
        mode_of=broken,
    )
    result = {c.name: c for c in found}
    assert result["permissions"].text == "couldn't check (PermissionError)"
    assert "unattended" in result


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_doctor_only_reads_the_modes(home: Path) -> None:
    conn = healthy(home)
    home.chmod(0o755)
    (home / "memory.db").chmod(0o644)
    before = (home.stat().st_mode, (home / "memory.db").stat().st_mode)
    assert not permissions(conn, home, lambda p: p.stat().st_mode).ok
    assert before == (home.stat().st_mode, (home / "memory.db").stat().st_mode)


# --- the estimate correction switch (D-048) ---

NOT_CORRECTED = "not corrected (config.toml [estimates] correct = false)"


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        (None, "corrected"),
        ("[estimates]\ncorrect = true\n", "corrected"),
        ("[estimates]\ncorrect = false\n", NOT_CORRECTED),
        ('[estimates]\ncorrect = "no"\n', "corrected"),  # the config check names the problem
        ("[estimates]\ncorrect = false\nbroken\n", "corrected"),  # unreadable: stays on
    ],
)
def test_the_estimates_check(home: Path, text: str | None, shown: str) -> None:
    if text is not None:
        (home / "config.toml").write_text(text, encoding="utf-8")
    result = checks(healthy(home), home)
    assert result["estimates"] == Check("estimates", True, shown)


# --- how records reach Claude (decisions, 2026-12-20, item 10) ---

PUSHED = "records pushed with each prompt"
LOOKS_UP = 'Claude looks records up (config.toml [memory] delivery = "push" sends them instead)'


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        (None, LOOKS_UP),
        ('[memory]\ndelivery = "push"\n', PUSHED),
        ('[memory]\ndelivery = "lookup"\n', LOOKS_UP),
        ('[memory]\ndelivery = "yes"\n', LOOKS_UP),  # the config check names the problem
        ('[memory]\ndelivery = "lookup"\nbroken\n', PUSHED),  # unreadable: the push stays
    ],
)
def test_the_delivery_check(home: Path, text: str | None, shown: str) -> None:
    if text is not None:
        (home / "config.toml").write_text(text, encoding="utf-8")
    result = checks(healthy(home), home)
    assert result["delivery"] == Check("delivery", True, shown)
    assert result["config"].ok is (text is None or ("yes" not in text and "broken" not in text))


def test_a_pc_without_its_memory_shows_the_delivery_after_the_switch(home: Path) -> None:
    (home / "config.toml").write_text(
        '[server]\nhost = "pi"\n[memory]\ndelivery = "lookup"\n', encoding="utf-8"
    )
    found = pc_doctor(home, CLOCK, latest=LATEST, code_version="0.1.0", missing_commands=())
    names = [c.name for c in found]
    assert names[names.index("estimates") + 1] == "delivery"
    assert {c.name: c for c in found}["delivery"] == Check("delivery", True, LOOKS_UP)


def test_a_pc_without_its_memory_shows_the_switch_after_the_config(home: Path) -> None:
    (home / "config.toml").write_text(
        '[server]\nhost = "pi"\n[estimates]\ncorrect = false\n', encoding="utf-8"
    )
    found = pc_doctor(home, CLOCK, latest=LATEST, code_version="0.1.0", missing_commands=())
    names = [c.name for c in found]
    assert names[names.index("config") + 1] == "estimates"
    assert {c.name: c for c in found}["estimates"] == Check("estimates", True, NOT_CORRECTED)
