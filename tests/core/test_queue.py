"""The consolidation queue: pre-filter, claim with a lease, release, fail, expire."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path, PureWindowsPath

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.paths import parse_path, path_within
from memjoin.core.queue import LEASE, Queue
from memjoin.core.sessions import Sessions, StartSource

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0)


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


@pytest.fixture
def q(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Queue:
    return Queue(conn, clock, transcripts)


def prompt(text: str) -> dict[str, object]:
    return {
        "type": "user",
        "promptSource": "typed",
        "origin": {"kind": "human"},
        "message": {"content": text},
    }


def answer(text: str = "ok") -> dict[str, object]:
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def session(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    ext_id: str,
    lines: list[object] | None = None,
    *,
    cwd: str = CWD,
    status: str = "pending",
    ended: timedelta = timedelta(0),
    **columns: object,
) -> int:
    """A session in `status`; `lines` (if given) become its transcript copy."""
    s = Sessions(conn, clock)
    s.start(ext_id, cwd=cwd, transcript_src=None, source=StartSource.STARTUP)
    values: dict[str, object] = {"status": status, **columns}
    if status != "idle":
        values["ended_at"] = format_instant(T0 + ended)
    if lines is not None:
        text = "".join(
            (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines
        )
        (transcripts / f"{ext_id}.jsonl").write_text(text, encoding="utf-8", newline="")
        values.setdefault("copied_at", format_instant(T0))
    sets = ", ".join(f"{k} = ?" for k in values)
    conn.execute(f"UPDATE sessions SET {sets} WHERE ext_id = ?", [*values.values(), ext_id])
    row = conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
    return int(row[0])


def row(conn: sqlite3.Connection, ext_id: str) -> sqlite3.Row:
    r: sqlite3.Row = conn.execute("SELECT * FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
    return r


# --- path_within (moved from the card) ---


@pytest.mark.parametrize(
    ("path", "root", "inside"),
    [
        ("/x/plot", "/x/plot", True),
        ("/x/plot/src", "/x/plot", True),
        ("/x/plot-app", "/x/plot", False),
        ("/x", "/x/plot", False),
        ("/x/plot/", "/x/plot", True),
        ("/x/./plot/../plot/y", "/x/plot", True),
        ("/anything", "/", True),
        (r"c:\users\a\repo\src", r"C:\Users\A\Repo", True),
        (r"C:\x", "C:\\", True),
        (r"\\server\share\dir", r"\\server\share", True),
        (r"C:\x\plot", "/x/plot", False),
        ("/x/plot", "plot", False),
        # UNC with forward slashes, as the batch header writes it (wave 2, 0.9)
        ("//server/share/dir", r"\\server\share", True),
        (r"\\server\share\dir", "//server/share", True),
        ("//SERVER/Share/x", r"\\server\share", True),
        ("//server/share", r"\\server\share", True),
        ("//server/share/", r"\\server\share", True),
        ("//server/share/a/../b", r"\\server\share\b", True),
        (r"\\server/share/x", r"\\server\share", True),
        ("//server/share", "//server/share/dir", False),
        ("//server/share2/x", r"\\server\share", False),
        ("//other/share/x", r"\\server\share", False),
        ("//server/share/dir", "/server/share", False),
        ("//x/plot", "/x/plot", False),  # two slashes and a share: a UNC host
        ("///x/plot", "/x/plot", True),  # three or more stay POSIX
        ("//server", "//server", True),
        (r"\\server", "//server", False),
    ],
)
def test_path_within(path: str, root: str, inside: bool) -> None:
    assert path_within(path, root) is inside


@pytest.mark.parametrize(
    ("text", "windows"),
    [
        ("//server/share/x", True),
        ("//?/C:/x", True),  # a device path is Windows too
        ("//server", False),  # no share: POSIX as before
        ("//server/", False),
        ("///x", False),
        ("/x", False),
    ],
)
def test_parse_path_reads_two_slashes_and_a_share_as_unc(text: str, windows: bool) -> None:
    assert isinstance(parse_path(text), PureWindowsPath) is windows


# --- pre-filter ---


def test_exclude_list_skips_matching_sessions(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, clock, transcripts, "same", [prompt("hi")], cwd="/x/memjoin")
    session(conn, clock, transcripts, "child", [prompt("hi")], cwd="/x/memjoin/src")
    session(conn, clock, transcripts, "sibling", [prompt("hi")], cwd="/x/memjoin-old")
    session(conn, clock, transcripts, "win", [prompt("hi")], cwd=r"c:\users\a\repo\src")
    session(conn, clock, transcripts, "blank", [prompt("hi")], cwd="")
    skipped = q.prefilter(["/x/memjoin", r"C:\Users\A\Repo", "", "  ", "memjoin"])
    assert sorted(s.ext_id for s in skipped) == ["child", "same", "win"]
    assert row(conn, "same")["status"] == "skipped"
    assert row(conn, "same")["read_upto"] == 0  # nothing was read
    assert row(conn, "sibling")["status"] == "pending"
    assert row(conn, "blank")["status"] == "pending"


def test_excluded_without_a_copy_is_skipped(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, clock, transcripts, "a", cwd="/x/memjoin")
    assert [s.ext_id for s in q.prefilter(["/x/memjoin"])] == ["a"]


@pytest.mark.parametrize(
    "lines",
    [
        [answer(), {"type": "attachment"}],
        [prompt("<private/>"), prompt('<pasted_content id="1">data</pasted_content>')],
        [prompt("  <private/> [image] "), answer()],
        [],
    ],
    ids=["no-prompts", "private-and-paste-only", "placeholders-only", "empty"],
)
def test_no_prompt_text_is_skipped_and_read(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, lines: list[object]
) -> None:
    session(conn, clock, transcripts, "a", lines)
    assert [s.ext_id for s in q.prefilter([])] == ["a"]
    assert row(conn, "a")["status"] == "skipped"
    assert row(conn, "a")["read_upto"] == len(lines)


def test_prompt_only_before_the_watermark_is_skipped(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, clock, transcripts, "a", [prompt("old"), answer(), answer()], read_upto=1)
    q.prefilter([])
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == ("skipped", 3)


def test_no_new_lines_is_skipped_with_the_watermark_unchanged(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, clock, transcripts, "a", [prompt("old"), answer()], read_upto=2)
    q.prefilter([])
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == ("skipped", 2)


def test_a_prompt_keeps_the_session_pending(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, clock, transcripts, "a", [answer(), prompt("I study biology <private/>")])
    assert q.prefilter([]) == []
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == ("pending", 0)


def test_resumed_session_with_a_new_prompt_stays_pending(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, clock, transcripts, "a", [answer()])
    q.prefilter([])
    assert row(conn, "a")["read_upto"] == 1
    session(conn, clock, transcripts, "a", [answer(), prompt("new words")], status="pending")
    assert q.prefilter([]) == []
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == ("pending", 1)


@pytest.mark.parametrize(
    "bad", ["{not json", json.dumps({"type": "user", "origin": {"kind": "human"}})]
)
def test_unreadable_lines_keep_the_session_pending(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, bad: str
) -> None:
    session(conn, clock, transcripts, "a", [answer(), bad])
    assert q.prefilter([]) == []
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == ("pending", 0)


def test_missing_copy_stays_pending(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    live = transcripts.parent / "live.jsonl"  # Claude Code's file: the copy is still to come
    live.write_text(json.dumps(answer()) + "\n", encoding="utf-8")
    session(conn, clock, transcripts, "never-copied", transcript_src=str(live))
    session(conn, clock, transcripts, "file-gone", [answer()])
    (transcripts / "file-gone.jsonl").unlink()
    session(conn, clock, transcripts, "not-marked", [answer()], copied_at=None)
    assert q.prefilter([]) == []
    for ext_id in ("never-copied", "file-gone", "not-marked"):
        assert row(conn, ext_id)["status"] == "pending"


def test_a_session_that_can_never_be_copied_is_skipped(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    """Wave 2, A2.4: no copy, no copy file, no live file: it waited (and was counted) forever."""
    session(conn, clock, transcripts, "nothing")
    assert [s.ext_id for s in q.prefilter([])] == ["nothing"]
    assert (row(conn, "nothing")["status"], row(conn, "nothing")["read_upto"]) == ("skipped", 0)


def test_unreadable_copy_does_not_stop_the_others(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, clock, transcripts, "a", copied_at=format_instant(T0))
    (transcripts / "a.jsonl").mkdir()  # a directory: reading raises OSError
    session(conn, clock, transcripts, "b", [answer()])
    assert [s.ext_id for s in q.prefilter([])] == ["b"]
    assert row(conn, "a")["status"] == "pending"


@pytest.mark.parametrize("status", ["idle", "running", "done", "failed", "skipped"])
def test_prefilter_touches_only_pending(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, status: str
) -> None:
    lease = format_instant(T0) if status == "running" else None
    session(
        conn,
        clock,
        transcripts,
        "a",
        [answer()],
        cwd="/x/memjoin",
        status=status,
        claimed_at=lease,
    )
    assert q.prefilter(["/x/memjoin"]) == []
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == (status, 0)


# --- candidates and claim ---


def test_candidates_are_copied_pending_sessions_oldest_first(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, clock, transcripts, "late", [prompt("x")], ended=timedelta(hours=2))
    session(conn, clock, transcripts, "early", [prompt("x")], ended=timedelta(hours=1))
    session(conn, clock, transcripts, "tie", [prompt("x")], ended=timedelta(hours=1))
    session(conn, clock, transcripts, "uncopied", ended=timedelta(0))
    session(conn, clock, transcripts, "idle", [prompt("x")], status="idle")
    assert [s.ext_id for s in q.candidates()] == ["early", "tie", "late"]


def test_claim_takes_only_copied_pending_sessions(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    a = session(conn, clock, transcripts, "a", [prompt("x")])
    b = session(conn, clock, transcripts, "b", [prompt("x")])
    done = session(conn, clock, transcripts, "done", [prompt("x")], status="done")
    skipped = session(conn, clock, transcripts, "skipped", [prompt("x")], status="skipped")
    uncopied = session(conn, clock, transcripts, "uncopied")
    clock.advance(timedelta(minutes=5))
    claimed = q.claim([a, b, done, skipped, uncopied, 999])
    assert sorted(s.ext_id for s in claimed) == ["a", "b"]
    assert all(s.status == "running" for s in claimed)
    for ext_id in ("a", "b"):
        assert row(conn, ext_id)["claimed_at"] == format_instant(T0 + timedelta(minutes=5))
    assert row(conn, "done")["status"] == "done"
    assert row(conn, "skipped")["status"] == "skipped"
    assert row(conn, "uncopied")["status"] == "pending"


def test_claiming_twice_returns_nothing(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    a = session(conn, clock, transcripts, "a", [prompt("x")])
    assert len(q.claim([a])) == 1
    assert q.claim([a]) == []


# --- release, fail ---


def claimed(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, attempts: int = 0
) -> int:
    sid = session(conn, clock, transcripts, "a", [prompt("x")], attempts=attempts)
    assert len(q.claim([sid])) == 1
    return sid


def test_release_returns_to_pending_without_an_attempt(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    sid = claimed(q, conn, clock, transcripts, attempts=1)
    assert q.release(sid).status == "pending"
    r = row(conn, "a")
    assert (r["status"], r["claimed_at"], r["attempts"]) == ("pending", None, 1)


def test_fail_counts_attempts_until_failed(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    sid = claimed(q, conn, clock, transcripts)
    for attempts in (1, 2):
        q.fail(sid)
        r = row(conn, "a")
        assert (r["status"], r["claimed_at"], r["attempts"]) == ("pending", None, attempts)
        q.claim([sid])
    assert q.fail(sid).status == "failed"
    r = row(conn, "a")
    assert (r["status"], r["claimed_at"], r["attempts"]) == ("failed", None, 3)
    with pytest.raises(InvalidOperation):
        q.fail(sid)
    assert row(conn, "a")["attempts"] == 3


@pytest.mark.parametrize("status", ["pending", "done", "failed", "skipped", "idle"])
@pytest.mark.parametrize("action", ["release", "fail"])
def test_release_and_fail_need_a_running_session(
    q: Queue,
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    status: str,
    action: str,
) -> None:
    sid = session(conn, clock, transcripts, "a", [prompt("x")], status=status)
    with pytest.raises(InvalidOperation):
        getattr(q, action)(sid)
    assert row(conn, "a")["status"] == status


@pytest.mark.parametrize("action", ["release", "fail"])
def test_release_and_fail_unknown_session(q: Queue, action: str) -> None:
    with pytest.raises(RecordNotFound):
        getattr(q, action)(999)


# --- expire ---


@pytest.mark.parametrize(
    ("age", "expired"),
    [
        (LEASE - timedelta(seconds=1), False),
        (LEASE, False),
        (LEASE + timedelta(seconds=1), True),
    ],
)
def test_expire_boundary(
    q: Queue,
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    age: timedelta,
    expired: bool,
) -> None:
    claimed(q, conn, clock, transcripts)
    clock.advance(age)
    assert [s.ext_id for s in q.expire()] == (["a"] if expired else [])
    r = row(conn, "a")
    if expired:
        assert (r["status"], r["claimed_at"], r["attempts"]) == ("pending", None, 1)
    else:
        assert (r["status"], r["attempts"]) == ("running", 0)


def test_third_crash_fails_the_session(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    claimed(q, conn, clock, transcripts, attempts=2)
    clock.advance(LEASE * 2)
    (expired,) = q.expire()
    assert (expired.status, expired.attempts) == ("failed", 3)
    assert row(conn, "a")["claimed_at"] is None


def test_expire_leaves_no_lease_outside_running(
    q: Queue, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    for ext_id, attempts in (("a", 0), ("b", 2)):
        sid = session(conn, clock, transcripts, ext_id, [prompt("x")], attempts=attempts)
        q.claim([sid])
    clock.advance(LEASE * 3)
    fresh = session(conn, clock, transcripts, "fresh", [prompt("x")], ended=LEASE * 3)
    q.claim([fresh])
    assert sorted(s.ext_id for s in q.expire()) == ["a", "b"]
    leftover = conn.execute(
        "SELECT count(*) FROM sessions WHERE claimed_at IS NOT NULL AND status <> 'running'"
    ).fetchone()[0]
    assert leftover == 0
    assert row(conn, "fresh")["status"] == "running"
