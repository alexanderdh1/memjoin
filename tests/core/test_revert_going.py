"""Revert and requeue on a session still going, and the hold (slice 6b cycle 5, owner Q2;
design chunk 9, "A going session").

A checkpoint run on a going session can be reverted by the usual rules (refused while the
session is `running`, or read further by a later run). The session is then held: `skipped`
with its newest run reverted, `read_upto` rewound, still going. No end or sweep queues it;
only `memjoin requeue` does (and counts as a checkpoint). The checkpoint's own hold check is
slice 6b cycle 6.
"""

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from change_lists import summarised
from memjoin.core.apply import Applier
from memjoin.core.batch import BatchBuilder
from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.errors import InvalidOperation
from memjoin.core.memory import Memory
from memjoin.core.queue import LEASE, Queue
from memjoin.core.revert import Reverter
from memjoin.core.sessions import Sessions, StartSource

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
ZONE = local_zone("Europe/Copenhagen")


def at(minutes: int) -> str:
    return format_instant(T0 + timedelta(minutes=minutes))


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0)


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


@pytest.fixture
def sessions(conn: sqlite3.Connection, clock: FixedClock) -> Sessions:
    return Sessions(conn, clock, ZONE)


@pytest.fixture
def reverter(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Reverter:
    return Reverter(conn, clock, transcripts, ZONE)


def prompt(text: str) -> dict[str, object]:
    return {"type": "user", "origin": {"kind": "human"}, "message": {"content": text}}


def answer(text: str = "ok") -> dict[str, object]:
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def append(transcripts: Path, ext_id: str, lines: Sequence[object]) -> None:
    with (transcripts / f"{ext_id}.jsonl").open("a", encoding="utf-8", newline="") as f:
        f.write("".join(json.dumps(line) + "\n" for line in lines))


def going(
    conn: sqlite3.Connection, transcripts: Path, ext_id: str = "a", text: str = "I use R now"
) -> int:
    """A going session, checkpointed 10 min before T0, its copy made then."""
    Sessions(conn, FixedClock(T0 - timedelta(hours=3))).start(
        ext_id, cwd=CWD, transcript_src=f"/t/{ext_id}.jsonl", source=StartSource.STARTUP
    )
    (transcripts / f"{ext_id}.jsonl").write_text("", encoding="utf-8")
    append(transcripts, ext_id, [prompt(text), answer()])
    conn.execute(
        "UPDATE sessions SET status = 'pending', checkpoint_at = ?, copied_at = ? WHERE ext_id = ?",
        (at(-10), at(-10), ext_id),
    )
    return int(conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()[0])


def checkpoint(conn: sqlite3.Connection, ext_id: str = "a") -> None:
    """What cycle 6's checkpoint will do, by hand: queue the session again, copy made."""
    conn.execute(
        "UPDATE sessions SET status = 'pending', checkpoint_at = ?, copied_at = ? WHERE ext_id = ?",
        (at(-5), at(-5), ext_id),
    )


def run(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    *changes: dict[str, Any],
    summary: str | None = None,
) -> int:
    """Batch what is pending and apply `changes` (refs to the session's first part line)."""
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert batch is not None
    items: list[dict[str, Any]] = []
    for part in batch.parts:
        ref = f"s{part.session.id}#{part.from_line}"
        items += [{"ref": ref} | c for c in changes]
        if summary is not None:
            items.append({"op": "summary", "session": f"s{part.session.id}", "text": summary})
    text = json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, items)})
    report = Applier(conn, clock, transcripts, ZONE).apply(batch.run_id, text)
    assert report.rejected == [], report.rejected
    return batch.run_id


def add_fact(text: str) -> dict[str, Any]:
    return {
        "op": "add_fact",
        "text": text,
        "category": "tooling",
        "source": "stated",
        "evidence": "said so",
    }


def row(conn: sqlite3.Connection, ext_id: str = "a") -> sqlite3.Row:
    r: sqlite3.Row = conn.execute("SELECT * FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
    return r


def run_status(conn: sqlite3.Connection, run_id: int) -> str:
    return str(
        conn.execute("SELECT status FROM consolidation_runs WHERE id = ?", (run_id,)).fetchone()[0]
    )


def facts(conn: sqlite3.Connection, clock: FixedClock) -> list[str]:
    return [f.text for f, _ in Memory(conn, clock, ZONE).facts()]


# --- R1, R9: revert a checkpoint run on a going session ---


def test_a_checkpoint_run_on_a_going_session_is_reverted(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    sessions: Sessions,
    reverter: Reverter,
) -> None:
    sid = going(conn, transcripts)
    run_id = run(conn, clock, transcripts, add_fact("Uses R"), summary="plot-app: R")
    assert (row(conn)["status"], row(conn)["read_upto"]) == ("done", 2)
    result = reverter.revert(run_id)
    assert (result.retracted, result.sessions, result.going) == (1, [sid], (sid,))
    assert run_status(conn, run_id) == "reverted"
    assert facts(conn, clock) == []
    r = row(conn)
    assert (r["status"], r["read_upto"], r["summary"]) == ("skipped", 0, None)
    assert (r["ended_at"], r["checkpoint_at"], r["claimed_at"]) == (None, at(-10), None)
    assert sessions.open_id("a") == sid  # the MCP link follows going
    assert sessions.queue().pending == 0  # held: not waiting


# --- R2: every going state but `running` can be reverted ---


@pytest.mark.parametrize("status", ["idle", "done", "pending", "skipped", "failed"])
def test_a_going_session_in_any_state_but_running_can_be_reverted(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    reverter: Reverter,
    status: str,
) -> None:
    going(conn, transcripts)
    run_id = run(conn, clock, transcripts, add_fact("Uses R"))
    conn.execute("UPDATE sessions SET status = ? WHERE ext_id = 'a'", (status,))
    reverter.revert(run_id)
    assert (row(conn)["status"], row(conn)["read_upto"], row(conn)["ended_at"]) == (
        "skipped",
        0,
        None,
    )


# --- R3, R4, atomicity: refusals ---


@pytest.mark.parametrize("lease", ["live", "expired"])
def test_a_going_running_session_refuses(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    reverter: Reverter,
    lease: str,
) -> None:
    """Claimed by a newer checkpoint run: refused, even past the lease, until `next` or
    `fail` frees the claim."""
    going(conn, transcripts)
    run_id = run(conn, clock, transcripts, add_fact("Uses R"))
    append(transcripts, "a", [prompt("and SQL"), answer()])
    checkpoint(conn)
    assert BatchBuilder(conn, clock, transcripts, ZONE).next([]) is not None
    if lease == "expired":
        clock.advance(LEASE + timedelta(minutes=1))
    with pytest.raises(InvalidOperation, match="s1 is running"):
        reverter.revert(run_id)
    assert run_status(conn, run_id) == "done"
    assert (row(conn)["status"], row(conn)["read_upto"]) == ("running", 2)
    assert facts(conn, clock) == ["Uses R"]


def test_a_going_session_read_further_refuses(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, reverter: Reverter
) -> None:
    going(conn, transcripts)
    first = run(conn, clock, transcripts, add_fact("Uses R"))
    append(transcripts, "a", [prompt("and SQL"), answer()])
    checkpoint(conn)
    run(conn, clock, transcripts, add_fact("Uses SQL"))
    with pytest.raises(InvalidOperation, match="s1 was read further"):
        reverter.revert(first)
    assert run_status(conn, first) == "done"
    assert (row(conn)["status"], row(conn)["read_upto"]) == ("done", 4)


def test_a_session_only_skipped_since_can_still_be_reverted(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, reverter: Reverter
) -> None:
    """Wave 2, A4.6: the prefilter moved `read_upto` past lines without prompt text, so the
    revert said "read further by a later run" when no run had, and r1 could never be undone."""
    going(conn, transcripts)
    first = run(conn, clock, transcripts, add_fact("Uses R"))
    append(transcripts, "a", [answer("more"), answer("and more")])
    checkpoint(conn)
    assert [s.ext_id for s in Queue(conn, clock, transcripts).prefilter([])] == ["a"]
    assert row(conn)["read_upto"] == 4
    reverter.revert(first)
    assert run_status(conn, first) == "reverted"
    assert facts(conn, clock) == []
    assert (row(conn)["status"], row(conn)["read_upto"]) == ("skipped", 0)  # held, rewound


def test_one_session_in_use_refuses_the_whole_run(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, reverter: Reverter
) -> None:
    going(conn, transcripts, "a", "I use R now")
    going(conn, transcripts, "b", "I use Julia")
    run_id = run(conn, clock, transcripts, add_fact("Uses R"))
    assert [row(conn, x)["status"] for x in "ab"] == ["done", "done"]
    append(transcripts, "b", [prompt("and SQL"), answer()])
    checkpoint(conn, "b")
    assert BatchBuilder(conn, clock, transcripts, ZONE).next([]) is not None  # claims b
    with pytest.raises(InvalidOperation, match="s2 is running"):
        reverter.revert(run_id)
    assert run_status(conn, run_id) == "done"
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == ("done", 2)
    assert facts(conn, clock) == ["Uses R"]  # b's add was a confirm of a's (dedupe)


def test_the_result_names_only_the_sessions_still_going(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, reverter: Reverter
) -> None:
    a = going(conn, transcripts, "a", "I use R now")
    b = going(conn, transcripts, "b", "I use Julia")
    run_id = run(conn, clock, transcripts, add_fact("Uses R"))
    conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (at(0), a))
    result = reverter.revert(run_id)
    assert (result.sessions, result.going) == ([a, b], (b,))
    assert result.render().endswith(f"· still going: s{b}")


# --- R5, R10: the hold ---


@pytest.fixture
def held(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, reverter: Reverter) -> int:
    """Session `a`, going, its checkpoint run reverted."""
    sid = going(conn, transcripts)
    reverter.revert(run(conn, clock, transcripts, add_fact("Uses R")))
    return sid


def test_activity_leaves_a_held_session_alone(
    conn: sqlite3.Connection, sessions: Sessions, held: int
) -> None:
    sessions.prompt("a", cwd=CWD, transcript_src="/t/a.jsonl")
    sessions.stop("a", cwd=CWD, transcript_src="/t/a.jsonl")
    sessions.start("a", cwd=CWD, transcript_src="/t/a.jsonl", source=StartSource.RESUME)
    r = row(conn)
    assert (r["status"], r["read_upto"], r["ended_at"], r["checkpoint_at"]) == (
        "skipped",
        0,
        None,
        at(-10),
    )
    kinds = [
        e[0]
        for e in conn.execute(
            "SELECT kind FROM time_events WHERE session_id = ? ORDER BY id", (held,)
        )
    ]
    assert kinds[-3:] == ["prompt", "stop", "start"]


def test_an_end_does_not_queue_a_held_session(
    conn: sqlite3.Connection, sessions: Sessions, held: int
) -> None:
    sessions.end("a", reason="logout", cwd=CWD, transcript_src="/t/a.jsonl")
    r = row(conn)
    assert (r["status"], r["ended_at"], r["read_upto"]) == ("skipped", at(0), 0)


def test_the_sweep_ends_a_held_session_and_it_stays_held(
    conn: sqlite3.Connection, sessions: Sessions, clock: FixedClock, held: int
) -> None:
    """Lost while held: ended, still `skipped`, and later activity doesn't reopen it; new work
    waits for `memjoin requeue`, as for an ended held session."""
    clock.advance(timedelta(hours=7))
    swept = sessions.sweep_orphans(except_ext_id="other", last_write=lambda _: None)
    assert [s.ext_id for s in swept] == ["a"]
    assert (row(conn)["status"], row(conn)["end_reason"]) == ("skipped", "lost")
    sessions.prompt("a", cwd=CWD, transcript_src="/t/a.jsonl")
    assert (row(conn)["status"], row(conn)["end_reason"]) == ("skipped", "lost")


# --- R6, R7, R10: requeue releases it ---


@pytest.mark.parametrize("how", ["session", "run"])
def test_a_requeue_releases_a_held_going_session(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    sessions: Sessions,
    reverter: Reverter,
    how: str,
) -> None:
    sid = going(conn, transcripts)
    run_id = run(conn, clock, transcripts, add_fact("Uses R"))
    reverter.revert(run_id)
    append(transcripts, "a", [prompt("and SQL"), answer()])  # new lines, not copied yet
    if how == "session":
        reverter.requeue(sid)
    else:
        reverter.requeue_run(run_id)
    r = row(conn)
    assert (r["status"], r["ended_at"], r["checkpoint_at"], r["attempts"]) == (
        "pending",
        None,
        at(0),
        0,
    )
    assert sessions.uncopied(limit=5) == ["a"]  # the requeue is a checkpoint: copy again


def test_a_requeued_session_on_its_old_copy_stays_pending(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, reverter: Reverter
) -> None:
    """The batch reads the undone lines from the copy it has; without the requeue's fresh copy
    apply leaves it pending (the copy rule of cycle 4), so lines the old copy lacks are read
    once `uncopied()` has copied them."""
    sid = going(conn, transcripts)
    reverter.revert(run(conn, clock, transcripts, add_fact("Uses R")))
    reverter.requeue(sid)
    run(conn, clock, transcripts, add_fact("Uses R"))
    assert (row(conn)["status"], row(conn)["read_upto"]) == ("pending", 2)


def test_a_requeued_session_with_a_fresh_copy_reads_everything(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    sessions: Sessions,
    reverter: Reverter,
) -> None:
    sid = going(conn, transcripts)
    reverter.revert(run(conn, clock, transcripts, add_fact("Uses R")))
    append(transcripts, "a", [prompt("and SQL"), answer()])
    reverter.requeue(sid)
    sessions.mark_copied("a")  # the copy `uncopied()` asked for
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert batch is not None
    assert [(p.session.id, p.from_line, p.to_line) for p in batch.parts] == [(sid, 0, 4)]
    assert "I use R now" in batch.text  # the undone lines come back
    Applier(conn, clock, transcripts, ZONE).apply(
        batch.run_id, json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, [])})
    )
    assert (row(conn)["status"], row(conn)["read_upto"], row(conn)["ended_at"]) == (
        "done",
        4,
        None,
    )


def test_an_end_after_the_requeue_keeps_it_queued(
    conn: sqlite3.Connection, sessions: Sessions, reverter: Reverter, held: int
) -> None:
    reverter.requeue(held)
    sessions.end("a", reason="logout", cwd=CWD, transcript_src="/t/a.jsonl")
    assert (row(conn)["status"], row(conn)["ended_at"]) == ("pending", at(0))


# --- R8: a later part, then the whole chain ---


def test_reverting_the_later_run_then_the_first(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, reverter: Reverter
) -> None:
    going(conn, transcripts)
    first = run(conn, clock, transcripts, add_fact("Uses R"), summary="plot-app: R")
    append(transcripts, "a", [prompt("and SQL"), answer()])
    checkpoint(conn)
    second = run(conn, clock, transcripts, add_fact("Uses SQL"), summary="plot-app: R, SQL")
    reverter.revert(second)
    r = row(conn)
    assert (r["status"], r["read_upto"], r["summary"]) == ("skipped", 2, "plot-app: R, SQL")
    assert facts(conn, clock) == ["Uses R"]
    reverter.revert(first)
    r = row(conn)
    assert (r["status"], r["read_upto"], r["summary"], r["ended_at"]) == (
        "skipped",
        0,
        None,
        None,
    )
    assert facts(conn, clock) == []
