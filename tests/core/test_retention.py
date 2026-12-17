import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core import retention
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import new_uuid
from memjoin.core.retention import expire_transcripts
from memjoin.core.revert import Reverter

NOW = datetime(2027, 11, 5, 12, 0, tzinfo=UTC)


@pytest.fixture
def tdir(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


def at(days_ago: float) -> str:
    return format_instant(NOW - timedelta(days=days_ago))


def session(
    conn: sqlite3.Connection,
    tdir: Path,
    ext_id: str,
    status: str,
    *,
    ended: float | None,
    copy: bool = True,
    copied: bool = True,
) -> int:
    started = at((ended or 0) + 1) if ended is not None else at(800)
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, ended_at, status, copied_at)"
        " VALUES (?, ?, 'claude-code', '/w', ?, ?, ?, ?)",
        (
            new_uuid(),
            ext_id,
            started,
            at(ended) if ended is not None else None,
            status,
            started if copied else None,
        ),
    )
    if copy:
        (tdir / f"{ext_id}.jsonl").write_text('{"type": "user"}\n', encoding="utf-8")
    assert cur.lastrowid is not None
    return cur.lastrowid


def run(conn: sqlite3.Connection, session_id: int, finished: float, status: str = "done") -> int:
    cur = conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status)"
        " VALUES (?, ?, ?, 'cc-skill', ?)",
        (new_uuid(), at(finished + 0.01), at(finished), status),
    )
    assert cur.lastrowid is not None
    conn.execute(
        "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, 0, 1)",
        (cur.lastrowid, session_id),
    )
    return cur.lastrowid


def copied_at(conn: sqlite3.Connection, session_id: int) -> object:
    return conn.execute("SELECT copied_at FROM sessions WHERE id = ?", (session_id,)).fetchone()[0]


def expire(conn: sqlite3.Connection, tdir: Path) -> tuple[int, ...]:
    return expire_transcripts(conn, tdir, clock=FixedClock(NOW))


@pytest.mark.parametrize(("days", "gone"), [(366, True), (365, True), (364, False)])
def test_a_done_session_expires_a_year_after_its_run(
    conn: sqlite3.Connection, tdir: Path, days: int, gone: bool
) -> None:
    s = session(conn, tdir, "a", "done", ended=500)
    run(conn, s, finished=days)
    assert expire(conn, tdir) == ((s,) if gone else ())
    assert (tdir / "a.jsonl").exists() is not gone
    assert (copied_at(conn, s) is None) is gone


def test_the_newest_run_counts(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, tdir, "a", "done", ended=500)
    run(conn, s, finished=400)
    run(conn, s, finished=100)
    assert expire(conn, tdir) == ()


def test_a_session_reverted_last_week_keeps_its_copy(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, tdir, "a", "skipped", ended=400)
    run(conn, s, finished=7, status="reverted")
    assert expire(conn, tdir) == ()
    assert (tdir / "a.jsonl").exists()


def test_a_skipped_session_expires_a_year_after_it_ended(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    s = session(conn, tdir, "a", "skipped", ended=366)
    assert expire(conn, tdir) == (s,)


@pytest.mark.parametrize("status", ["idle", "pending", "running", "failed"])
def test_other_statuses_never_expire(conn: sqlite3.Connection, tdir: Path, status: str) -> None:
    ended = None if status == "idle" else 900
    session(conn, tdir, "a", status, ended=ended)
    assert expire(conn, tdir) == ()
    assert (tdir / "a.jsonl").exists()


def test_done_without_a_run_uses_ended_at(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, tdir, "a", "done", ended=366)
    assert expire(conn, tdir) == (s,)


def test_no_end_but_a_run_never_expires(conn: sqlite3.Connection, tdir: Path) -> None:
    """No end means still going (slice 6b): before, the run's finish counted here."""
    s = session(conn, tdir, "a", "done", ended=None)
    run(conn, s, finished=366)
    assert expire(conn, tdir) == ()


def test_no_end_and_no_run_never_expires(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, tdir, "a", "skipped", ended=None)
    assert expire(conn, tdir) == ()


def test_a_missing_copy_clears_copied_at_unreported(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, tdir, "a", "skipped", ended=400, copy=False)
    assert expire(conn, tdir) == ()
    assert copied_at(conn, s) is None


def test_a_file_without_copied_at_still_expires(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, tdir, "a", "skipped", ended=400, copied=False)
    (tdir / ".a.x1y2.tmp").write_bytes(b"half")
    assert expire(conn, tdir) == (s,)
    assert list(tdir.iterdir()) == []


def test_neither_file_nor_copied_at_does_nothing(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, tdir, "a", "skipped", ended=400, copy=False, copied=False)
    assert expire(conn, tdir) == ()


@pytest.mark.parametrize("error", [PermissionError, IsADirectoryError, OSError])
def test_a_copy_that_cannot_be_deleted_is_kept(
    conn: sqlite3.Connection, tdir: Path, monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    s = session(conn, tdir, "a", "skipped", ended=400)

    def unlink(self: Path, missing_ok: bool = False) -> None:
        raise error("in use")

    monkeypatch.setattr(Path, "unlink", unlink)
    assert expire(conn, tdir) == ()
    assert copied_at(conn, s) is not None


def test_a_directory_at_the_copy_path_is_skipped(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, tdir, "a", "skipped", ended=400, copy=False)
    (tdir / "a.jsonl").mkdir()
    assert expire(conn, tdir) == ()
    assert (tdir / "a.jsonl").is_dir()


def test_a_bad_ext_id_is_skipped(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, tdir, "../x", "skipped", ended=400, copy=False)
    b = session(conn, tdir, "b", "skipped", ended=400)
    assert expire(conn, tdir) == (b,)


def test_a_session_resumed_meanwhile_keeps_its_copy(
    conn: sqlite3.Connection, tdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session(conn, tdir, "a", "skipped", ended=400)
    select = retention._select

    def select_then_resume(c: sqlite3.Connection, cutoff: str) -> list[sqlite3.Row]:
        rows = select(c, cutoff)
        c.execute("UPDATE sessions SET status = 'idle', ended_at = NULL WHERE id = ?", (s,))
        return rows

    monkeypatch.setattr(retention, "_select", select_then_resume)
    assert expire(conn, tdir) == ()
    assert (tdir / "a.jsonl").exists()
    assert copied_at(conn, s) is not None


def test_one_run_deletes_at_most_the_cap(
    conn: sqlite3.Connection, tdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retention, "MAX_PER_RUN", 2)
    ids = [session(conn, tdir, f"s{i}", "skipped", ended=400) for i in range(3)]
    assert expire(conn, tdir) == tuple(ids[:2])
    assert expire(conn, tdir) == (ids[2],)


def test_revert_and_requeue_after_expiry(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, tdir, "a", "done", ended=500)
    r = run(conn, s, finished=400)
    conn.execute("UPDATE sessions SET read_upto = 1 WHERE id = ?", (s,))  # the run read line 0
    assert expire(conn, tdir) == (s,)
    reverter = Reverter(conn, FixedClock(NOW), tdir, UTC)
    reverter.revert(r)
    with pytest.raises(InvalidOperation, match="expired"):
        reverter.requeue(s)


def test_expired_sessions_with_nothing_left_cost_no_write(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    for i in range(500):
        session(conn, tdir, f"s{i}", "skipped", ended=400, copy=False, copied=False)
    before = conn.total_changes
    assert expire(conn, tdir) == ()
    assert conn.total_changes == before


def test_a_missing_transcripts_folder_is_fine(conn: sqlite3.Connection, tmp_path: Path) -> None:
    s = session(conn, tmp_path, "a", "skipped", ended=400, copy=False)
    assert expire_transcripts(conn, tmp_path / "none", clock=FixedClock(NOW)) == ()
    assert copied_at(conn, s) is None


# --- a going session's copy never expires (slice 6b cycle 3) ---


@pytest.mark.parametrize("status", ["done", "skipped"])
def test_a_going_session_never_expires(conn: sqlite3.Connection, tdir: Path, status: str) -> None:
    """Read by a checkpoint run long ago and still going: no `ended_at`, so it stays."""
    s = session(conn, tdir, "a", status, ended=None)
    run(conn, s, finished=400)
    assert expire(conn, tdir) == ()
    assert (tdir / "a.jsonl").exists()
    assert retention._expire(conn, s, tdir / "a.jsonl") is False  # the recheck agrees


def test_a_going_queued_session_with_an_old_checkpoint_stays(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    s = session(conn, tdir, "a", "idle", ended=None)
    conn.execute(
        "UPDATE sessions SET status = 'pending', checkpoint_at = ? WHERE id = ?", (at(500), s)
    )
    run(conn, s, finished=400)
    assert expire(conn, tdir) == ()
