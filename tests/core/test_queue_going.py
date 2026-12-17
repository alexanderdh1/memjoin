"""The queue, the batch and apply on sessions still going (slice 6b cycle 4, design chunk 2).

Going = `ended_at` empty; a going session is queued only with a `checkpoint_at` (cycle 6 makes
checkpoints; here they are set by hand). The queue order and the card's "oldest" use
`coalesce(ended_at, checkpoint_at)`; a run keeps its claim order in `run_sessions.position`.
"""

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from change_lists import summarised
from memjoin.core.apply import Applier
from memjoin.core.batch import Batch, BatchBuilder
from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.queue import LEASE, Queue
from memjoin.core.revert import Reverter
from memjoin.core.sessions import Sessions, StartSource

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
ZONE = local_zone("Europe/Copenhagen")
OCT20 = datetime(2026, 10, 20, tzinfo=UTC)
PAGE, RESERVE = 600, 200  # small pages, as in test_batch


def at(minutes: int) -> str:
    """T0 + `minutes`, as stored."""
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
def builder(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> BatchBuilder:
    return BatchBuilder(conn, clock, transcripts, ZONE)


@pytest.fixture
def applier(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Applier:
    return Applier(conn, clock, transcripts, ZONE)


@pytest.fixture
def sessions(conn: sqlite3.Connection, clock: FixedClock) -> Sessions:
    return Sessions(conn, clock, ZONE)


def prompt(text: str) -> dict[str, object]:
    return {"type": "user", "origin": {"kind": "human"}, "message": {"content": text}}


def answer(text: str = "ok") -> dict[str, object]:
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def turns(n: int, size: int = 150) -> list[object]:
    out: list[object] = []
    for i in range(n):
        out += [prompt(f"p{i} " + "w" * size), answer(f"a{i}")]
    return out


def write_copy(transcripts: Path, ext_id: str, lines: Sequence[object], mode: str = "w") -> None:
    text = "".join(json.dumps(line) + "\n" for line in lines)
    with (transcripts / f"{ext_id}.jsonl").open(mode, encoding="utf-8", newline="") as f:
        f.write(text)


def make(
    conn: sqlite3.Connection,
    transcripts: Path,
    ext_id: str,
    lines: Sequence[object] | None = None,
    *,
    status: str = "pending",
    ended: str | None = None,
    checkpoint: str | None = None,
    copied: str | None = None,
    started: datetime = T0 - timedelta(hours=3),
    **columns: object,
) -> int:
    """A session started at `started`; going unless `ended`. A copy is written when `lines`
    is given, copied at `copied` (default: the later of the end and the checkpoint)."""
    Sessions(conn, FixedClock(started)).start(
        ext_id, cwd=CWD, transcript_src=f"/t/{ext_id}.jsonl", source=StartSource.STARTUP
    )
    values: dict[str, object] = {"status": status, "ended_at": ended, "checkpoint_at": checkpoint}
    if lines is not None:
        write_copy(transcripts, ext_id, lines)
        values["copied_at"] = copied or max(t for t in (ended, checkpoint, at(-180)) if t)
    values |= columns
    sets = ", ".join(f"{k} = ?" for k in values)
    conn.execute(f"UPDATE sessions SET {sets} WHERE ext_id = ?", [*values.values(), ext_id])
    return int(conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()[0])


def row(conn: sqlite3.Connection, ext_id: str) -> sqlite3.Row:
    r: sqlite3.Row = conn.execute("SELECT * FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
    return r


def ext_ids(conn: sqlite3.Connection, session_ids: list[int]) -> list[str]:
    return [
        conn.execute("SELECT ext_id FROM sessions WHERE id = ?", (i,)).fetchone()[0]
        for i in session_ids
    ]


def doc(batch: Batch) -> str:
    return json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, [])})


def paged(builder: BatchBuilder) -> Batch:
    batch = builder.next([], page_chars=PAGE, head_reserve=RESERVE)
    assert batch is not None
    return batch


def shown(builder: BatchBuilder, batch: Batch) -> list[str]:
    return [
        builder.page(batch.run_id, k, page_chars=PAGE, head_reserve=RESERVE)
        for k in range(1, len(batch.pages) + 1)
    ]


def headers(pages: list[str]) -> list[str]:
    """The session ids in the order their headers appear across the pages."""
    return [ln.split(" ")[1] for page in pages for ln in page.splitlines() if ln.startswith("## s")]


# --- Q1, Q2: the queue order ---


def test_candidates_are_oldest_first_going_or_not(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    lines = [prompt("hi"), answer()]
    make(conn, transcripts, "late", lines, ended=at(-30))
    make(conn, transcripts, "early", lines, ended=at(-90))
    make(conn, transcripts, "going", lines, checkpoint=at(-60))
    got = [s.ext_id for s in Queue(conn, clock, transcripts).candidates()]
    assert got == ["early", "going", "late"]


def test_equal_keys_go_by_id(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    lines = [prompt("hi"), answer()]
    make(conn, transcripts, "b", lines, checkpoint=at(-60))
    make(conn, transcripts, "a", lines, ended=at(-60))
    make(conn, transcripts, "c", lines, checkpoint=at(-60))
    got = [s.ext_id for s in Queue(conn, clock, transcripts).candidates()]
    assert got == ["b", "a", "c"]


# --- Q3: the card's "oldest" ---


def test_oldest_pending_uses_a_going_sessions_checkpoint(
    conn: sqlite3.Connection, sessions: Sessions, transcripts: Path
) -> None:
    make(
        conn, transcripts, started=OCT20, ext_id="a", checkpoint="2026-10-30T23:30:00Z"
    )  # Copenhagen: 31 Oct
    status = sessions.queue()
    assert (status.pending, status.oldest_pending) == (1, date(2026, 10, 31))
    make(conn, transcripts, started=OCT20, ext_id="b", ended="2026-10-29T12:00:00Z")
    assert sessions.queue().oldest_pending == date(2026, 10, 29)


def test_oldest_pending_counts_an_expired_going_claim(
    conn: sqlite3.Connection, sessions: Sessions, transcripts: Path
) -> None:
    make(conn, transcripts, started=OCT20, ext_id="a", checkpoint="2026-10-30T23:30:00Z")
    expired = format_instant(T0 - LEASE - timedelta(minutes=1))
    make(
        conn,
        transcripts,
        started=OCT20,
        ext_id="b",
        status="running",
        checkpoint="2026-10-28T12:00:00Z",
    )
    conn.execute("UPDATE sessions SET claimed_at = ? WHERE ext_id = 'b'", (expired,))
    status = sessions.queue()
    assert (status.pending, status.oldest_pending) == (2, date(2026, 10, 28))


def test_oldest_pending_ignores_live_claims_and_unqueued_going_sessions(
    conn: sqlite3.Connection, sessions: Sessions, transcripts: Path
) -> None:
    make(conn, transcripts, started=OCT20, ext_id="a", checkpoint="2026-10-30T23:30:00Z")
    make(
        conn,
        transcripts,
        started=OCT20,
        ext_id="b",
        status="running",
        checkpoint="2026-10-20T12:00:00Z",
    )
    conn.execute("UPDATE sessions SET claimed_at = ? WHERE ext_id = 'b'", (at(-5),))
    for ext_id, state in (("c", "idle"), ("d", "done"), ("e", "skipped")):
        make(
            conn,
            transcripts,
            started=OCT20,
            ext_id=ext_id,
            status=state,
            checkpoint="2026-10-01T12:00:00Z",
        )
    status = sessions.queue()
    assert (status.pending, status.oldest_pending) == (1, date(2026, 10, 31))


# --- Q4, positions: the claim ---


def test_a_going_pending_session_is_claimed_up_to_its_copys_end(
    conn: sqlite3.Connection, builder: BatchBuilder, transcripts: Path
) -> None:
    sid = make(
        conn, transcripts, "a", [prompt("I use R"), answer(), prompt("and SQL")], checkpoint=at(-10)
    )
    batch = builder.next([])
    assert batch is not None
    assert [(p.session.ext_id, p.from_line, p.to_line) for p in batch.parts] == [("a", 0, 3)]
    r = row(conn, "a")
    assert (r["status"], r["claimed_at"], r["ended_at"]) == ("running", at(0), None)
    rs = conn.execute("SELECT position FROM run_sessions WHERE session_id = ?", (sid,)).fetchone()
    assert rs[0] == 0


def test_positions_follow_the_claim_order(
    conn: sqlite3.Connection, builder: BatchBuilder, clock: FixedClock, transcripts: Path
) -> None:
    lines = [prompt("hi"), answer()]
    make(conn, transcripts, "late", lines, ended=at(-30))
    make(conn, transcripts, "early", lines, ended=at(-90))
    make(conn, transcripts, "going", lines, checkpoint=at(-60))
    claim_order = [s.ext_id for s in Queue(conn, clock, transcripts).candidates()]
    batch = builder.next([])
    assert batch is not None
    assert [p.session.ext_id for p in batch.parts] == claim_order
    stored = conn.execute(
        "SELECT session_id FROM run_sessions WHERE run_id = ? ORDER BY position", (batch.run_id,)
    ).fetchall()
    assert ext_ids(conn, [r[0] for r in stored]) == claim_order
    positions = conn.execute(
        "SELECT position FROM run_sessions WHERE run_id = ? ORDER BY position", (batch.run_id,)
    ).fetchall()
    assert [r[0] for r in positions] == [0, 1, 2]


def test_a_reclaimed_session_gets_a_position_in_its_new_run(
    conn: sqlite3.Connection, builder: BatchBuilder, applier: Applier, transcripts: Path
) -> None:
    make(conn, transcripts, "a", turns(4, size=400), checkpoint=at(-10))
    first = builder.next([], budget=300)  # one turn only
    assert first is not None
    applier.apply(first.run_id, doc(first))
    second = builder.next([], budget=300)
    assert second is not None
    assert second.run_id != first.run_id
    rs = conn.execute(
        "SELECT position FROM run_sessions WHERE run_id = ?", (second.run_id,)
    ).fetchone()
    assert rs[0] == 0


# --- Q5, Q6, the copy rule: apply on a going session ---


def test_lines_copied_after_the_claim_wait_for_the_next_run(
    conn: sqlite3.Connection, builder: BatchBuilder, applier: Applier, transcripts: Path
) -> None:
    make(conn, transcripts, "a", [prompt("I use R"), answer()], checkpoint=at(-10))
    batch = builder.next([])
    assert batch is not None
    write_copy(transcripts, "a", [prompt("and SQL"), answer()], mode="a")
    assert builder.page(batch.run_id, 1) == batch.pages[0]  # the run holds lines 0..1 only
    applier.apply(batch.run_id, doc(batch))
    r = row(conn, "a")
    assert (r["status"], r["read_upto"], r["ended_at"], r["checkpoint_at"]) == (
        "pending",
        2,
        None,
        at(-10),
    )
    assert r["claimed_at"] is None


def test_a_going_session_read_to_its_copys_end_is_done(
    conn: sqlite3.Connection, builder: BatchBuilder, applier: Applier, transcripts: Path
) -> None:
    make(conn, transcripts, "a", [prompt("I use R"), answer()], checkpoint=at(-10))
    batch = builder.next([])
    assert batch is not None
    applier.apply(batch.run_id, doc(batch))
    r = row(conn, "a")
    assert (r["status"], r["read_upto"], r["ended_at"]) == ("done", 2, None)


@pytest.mark.parametrize(
    ("ended", "checkpoint", "copied", "status"),
    [
        (None, at(-10), at(-20), "pending"),  # the checkpoint's copy isn't in yet
        (None, at(-10), at(-10), "done"),
        (at(-10), None, at(-20), "pending"),  # the end's copy isn't in yet
        (at(-10), at(-30), at(-20), "pending"),  # the end counts, not an older checkpoint
        (at(-10), None, at(-10), "done"),
        (at(-10), None, at(-5), "done"),
    ],
)
def test_done_needs_a_copy_made_after_the_last_end_or_checkpoint(
    conn: sqlite3.Connection,
    builder: BatchBuilder,
    applier: Applier,
    transcripts: Path,
    ended: str | None,
    checkpoint: str | None,
    copied: str,
    status: str,
) -> None:
    lines = [prompt("I use R"), answer()]
    make(conn, transcripts, "a", lines, ended=ended, checkpoint=checkpoint, copied=copied)
    batch = builder.next([])
    assert batch is not None
    applier.apply(batch.run_id, doc(batch))
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == (status, 2)


def test_an_older_copy_left_pending_is_retried_then_skipped(
    conn: sqlite3.Connection,
    builder: BatchBuilder,
    applier: Applier,
    sessions: Sessions,
    transcripts: Path,
) -> None:
    """Left pending by the copy rule with nothing new: the copy is retried, and the next
    prefilter skips the session (no prompt text left), so it never waits forever."""
    make(conn, transcripts, "a", [prompt("I use R"), answer()], ended=at(-10), copied=at(-20))
    batch = builder.next([])
    assert batch is not None
    applier.apply(batch.run_id, doc(batch))
    assert sessions.uncopied(limit=5) == ["a"]
    assert builder.next([]) is None
    assert row(conn, "a")["status"] == "skipped"


def live_source(tmp_path: Path, conn: sqlite3.Connection, ext_id: str) -> None:
    path = tmp_path / f"live-{ext_id}.jsonl"
    path.write_text(json.dumps(prompt("and I use SQL")) + "\n", encoding="utf-8")
    conn.execute("UPDATE sessions SET transcript_src = ? WHERE ext_id = ?", (str(path), ext_id))


def test_an_ended_session_on_a_stale_copy_waits_while_its_live_file_exists(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, tmp_path: Path
) -> None:
    """Wave 2, A2.2/A4.7: the copy is older than the end, so the end's lines may not be in it
    yet; skipping it then left the tail unread for good."""
    make(conn, transcripts, "a", [prompt("I use R"), answer()], ended=at(-10), copied=at(-20))
    conn.execute("UPDATE sessions SET read_upto = 2 WHERE ext_id = 'a'")
    live_source(tmp_path, conn, "a")
    assert Queue(conn, clock, transcripts).prefilter([]) == []
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == ("pending", 2)


def test_the_wait_for_a_copy_ends_after_a_week(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, tmp_path: Path
) -> None:
    """A copy that keeps failing must not hold the session (and the card count) forever."""
    week = 7 * 24 * 60
    lines = [prompt("I use R"), answer()]
    make(
        conn,
        transcripts,
        "a",
        lines,
        ended=at(-week - 1),
        copied=at(-week - 2),
        read_upto=2,
        started=T0 - timedelta(days=9),
    )
    make(
        conn,
        transcripts,
        "b",
        lines,
        ended=at(-week + 1),
        copied=at(-week),
        read_upto=2,
        started=T0 - timedelta(days=9),
    )
    live_source(tmp_path, conn, "a")
    live_source(tmp_path, conn, "b")
    assert [s.ext_id for s in Queue(conn, clock, transcripts).prefilter([])] == ["a"]
    assert row(conn, "b")["status"] == "pending"


def test_a_copy_made_at_the_end_is_fresh(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, tmp_path: Path
) -> None:
    lines = [prompt("I use R"), answer()]
    make(conn, transcripts, "a", lines, ended=at(-10), copied=at(-10), read_upto=2)
    live_source(tmp_path, conn, "a")
    assert [s.ext_id for s in Queue(conn, clock, transcripts).prefilter([])] == ["a"]


def test_a_never_copied_session_with_no_live_file_is_skipped(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, tmp_path: Path
) -> None:
    """Wave 2, A2.4: nothing can ever be read, but the card counted it and copy retries
    (oldest 20 first) were starved by such sessions."""
    make(conn, transcripts, "a", ended=at(-10))  # no copy; /t/a.jsonl doesn't exist
    make(conn, transcripts, "b", ended=at(-5))
    live_source(tmp_path, conn, "b")  # its copy is still to come
    skipped = Queue(conn, clock, transcripts).prefilter([])
    assert [s.ext_id for s in skipped] == ["a"]
    assert (row(conn, "a")["status"], row(conn, "a")["read_upto"]) == ("skipped", 0)
    assert row(conn, "b")["status"] == "pending"


# --- Q7, Q8: SessionEnd during the run ---


@pytest.mark.parametrize(("grown", "status"), [(True, "pending"), (False, "done")])
def test_a_session_ending_during_its_run(
    conn: sqlite3.Connection,
    builder: BatchBuilder,
    applier: Applier,
    sessions: Sessions,
    clock: FixedClock,
    transcripts: Path,
    grown: bool,
    status: str,
) -> None:
    make(conn, transcripts, "a", [prompt("I use R"), answer()], checkpoint=at(-10))
    batch = builder.next([])
    assert batch is not None
    clock.advance(timedelta(minutes=5))
    sessions.end("a", reason="logout", cwd=CWD, transcript_src="/t/a.jsonl")
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["claimed_at"]) == ("running", at(5), at(0))
    if grown:
        write_copy(transcripts, "a", [prompt("and SQL"), answer()], mode="a")
    sessions.mark_copied("a")  # the end's copy
    report = applier.apply(batch.run_id, doc(batch))
    r = row(conn, "a")
    assert (r["status"], r["read_upto"], r["claimed_at"]) == (status, 2, None)
    assert report.waiting == (1 if grown else 0)
    run = conn.execute(
        "SELECT status FROM consolidation_runs WHERE id = ?", (batch.run_id,)
    ).fetchone()
    assert run[0] == "done"


def test_an_end_whose_copy_comes_after_apply_leaves_the_session_pending(
    conn: sqlite3.Connection,
    builder: BatchBuilder,
    applier: Applier,
    sessions: Sessions,
    clock: FixedClock,
    transcripts: Path,
) -> None:
    make(conn, transcripts, "a", [prompt("I use R"), answer()], checkpoint=at(-10))
    batch = builder.next([])
    assert batch is not None
    clock.advance(timedelta(minutes=5))
    sessions.end("a", reason="logout", cwd=CWD, transcript_src="/t/a.jsonl")
    applier.apply(batch.run_id, doc(batch))  # the detached copy hasn't run yet
    assert row(conn, "a")["status"] == "pending"
    assert sessions.uncopied(limit=5) == ["a"]


def test_pages_keep_their_order_when_a_session_ends_during_the_run(
    conn: sqlite3.Connection,
    builder: BatchBuilder,
    sessions: Sessions,
    clock: FixedClock,
    transcripts: Path,
) -> None:
    """A (going, checkpoint 08:00) sorts before B (ended 08:30); A's end at 09:10 would put it
    after B by the queue key, but the run keeps its claim order."""
    a = make(conn, transcripts, "a", turns(3), checkpoint=at(-60))
    b = make(conn, transcripts, "b", turns(3), ended=at(-30))
    batch = paged(builder)
    assert len(batch.pages) >= 3
    assert [p.session.id for p in batch.parts] == [a, b]
    clock.advance(timedelta(minutes=10))
    sessions.end("a", reason="logout", cwd=CWD, transcript_src="/t/a.jsonl")
    assert shown(builder, batch) == batch.pages
    assert headers(batch.pages) == [f"s{a}", f"s{b}"]


def test_pages_follow_the_stored_position_not_the_sessions_times(
    conn: sqlite3.Connection, builder: BatchBuilder, transcripts: Path
) -> None:
    a = make(conn, transcripts, "a", turns(3), ended=at(-60))
    b = make(conn, transcripts, "b", turns(3), ended=at(-30))
    batch = paged(builder)
    swap = "UPDATE run_sessions SET position = ? WHERE run_id = ? AND session_id = ?"
    for position, session_id in ((2, a), (0, b), (1, a)):  # the index is checked per row
        conn.execute(swap, (position, batch.run_id, session_id))
    assert headers(shown(builder, batch)) == [f"s{b}", f"s{a}"]


def test_an_old_run_without_positions_keeps_the_old_order(
    conn: sqlite3.Connection, builder: BatchBuilder, transcripts: Path
) -> None:
    make(conn, transcripts, "a", turns(3), ended=at(-60))
    make(conn, transcripts, "b", turns(3), ended=at(-30))
    batch = paged(builder)
    conn.execute("UPDATE run_sessions SET position = NULL WHERE run_id = ?", (batch.run_id,))
    assert shown(builder, batch) == batch.pages


# --- Q9: a resume during the run, and the round trip ---


def test_a_resume_during_the_run_keeps_the_claim_and_the_order(
    conn: sqlite3.Connection,
    builder: BatchBuilder,
    applier: Applier,
    sessions: Sessions,
    clock: FixedClock,
    transcripts: Path,
) -> None:
    a = make(conn, transcripts, "a", turns(3), ended=at(-60))
    b = make(conn, transcripts, "b", turns(3), checkpoint=at(-30))
    batch = paged(builder)
    assert [p.session.id for p in batch.parts] == [a, b]
    clock.advance(timedelta(minutes=5))
    sessions.start("a", cwd=CWD, transcript_src="/t/a.jsonl", source=StartSource.RESUME)
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["end_reason"], r["claimed_at"]) == (
        "running",
        None,
        None,
        at(0),
    )
    assert r["checkpoint_at"] == at(-60)  # its end: the queue key doesn't move
    assert shown(builder, batch) == batch.pages
    clock.advance(timedelta(minutes=5))
    sessions.end("a", reason="logout", cwd=CWD, transcript_src="/t/a.jsonl")
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["checkpoint_at"]) == ("running", at(10), at(-60))
    assert shown(builder, batch) == batch.pages
    sessions.mark_copied("a")
    applier.apply(batch.run_id, doc(batch))
    assert (row(conn, "a")["status"], row(conn, "b")["status"]) == ("done", "done")


# --- Q10, Q11: resume of an ended session keeps its queue state ---


def test_a_resumed_pending_session_stays_queued_in_its_place(
    conn: sqlite3.Connection, sessions: Sessions, clock: FixedClock, transcripts: Path
) -> None:
    lines = [prompt("hi"), answer()]
    make(conn, transcripts, "x", lines, ended=at(-40))
    make(conn, transcripts, "a", lines, ended=at(-30), checkpoint=at(-180), read_upto=1, attempts=2)
    conn.execute("UPDATE sessions SET summary = 'plot-app: CSV' WHERE ext_id = 'a'")
    make(conn, transcripts, "y", lines, ended=at(-20))
    queue = Queue(conn, clock, transcripts)
    before = [s.ext_id for s in queue.candidates()]
    sessions.start("a", cwd=CWD, transcript_src="/t/a.jsonl", source=StartSource.RESUME)
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["checkpoint_at"]) == ("pending", None, at(-30))
    assert (r["read_upto"], r["attempts"], r["summary"]) == (1, 2, "plot-app: CSV")
    assert [s.ext_id for s in queue.candidates()] == before == ["x", "a", "y"]


def test_a_checkpoint_newer_than_the_end_is_kept_on_resume(
    conn: sqlite3.Connection, sessions: Sessions, transcripts: Path
) -> None:
    make(conn, transcripts, "a", [prompt("hi")], ended=at(-30), checkpoint=at(-20))
    sessions.start("a", cwd=CWD, transcript_src="/t/a.jsonl", source=StartSource.RESUME)
    assert (row(conn, "a")["status"], row(conn, "a")["checkpoint_at"]) == ("pending", at(-20))


@pytest.mark.parametrize("status", ["done", "skipped", "failed"])
def test_a_resumed_unqueued_session_keeps_its_state(
    conn: sqlite3.Connection, sessions: Sessions, transcripts: Path, status: str
) -> None:
    make(conn, transcripts, "a", [prompt("hi")], status=status, ended=at(-30))
    sessions.start("a", cwd=CWD, transcript_src="/t/a.jsonl", source=StartSource.RESUME)
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["checkpoint_at"]) == (status, None, None)


@pytest.mark.parametrize(
    ("status", "after"), [("done", "pending"), ("skipped", "pending"), ("failed", "failed")]
)
def test_a_resumed_session_ending_again(
    conn: sqlite3.Connection, sessions: Sessions, transcripts: Path, status: str, after: str
) -> None:
    make(conn, transcripts, "a", [prompt("hi")], status=status, ended=at(-30))
    sessions.start("a", cwd=CWD, transcript_src="/t/a.jsonl", source=StartSource.RESUME)
    sessions.end("a", reason="logout", cwd=CWD, transcript_src="/t/a.jsonl")
    assert (row(conn, "a")["status"], row(conn, "a")["ended_at"]) == (after, at(0))


# --- Q12: activity reopens a lost session by the same rule ---


@pytest.mark.parametrize(
    ("status", "checkpoint"),
    [
        ("pending", at(-30)),
        ("running", at(-30)),  # swept as pending, then claimed
        ("done", None),
        ("skipped", None),
        ("failed", None),
    ],
)
def test_activity_reopens_a_lost_session_in_any_queue_state(
    conn: sqlite3.Connection,
    sessions: Sessions,
    transcripts: Path,
    status: str,
    checkpoint: str | None,
) -> None:
    claimed = at(-5) if status == "running" else None
    make(
        conn,
        transcripts,
        "a",
        [prompt("hi")],
        status=status,
        ended=at(-30),
        end_reason="lost",
        claimed_at=claimed,
    )
    sessions.prompt("a", cwd=CWD, transcript_src="/t/a.jsonl")
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["end_reason"]) == (status, None, None)
    assert (r["checkpoint_at"], r["claimed_at"]) == (checkpoint, claimed)


# --- Q13, Q14: leases, fail and release on a going session ---


def test_an_expired_claim_on_a_going_session(
    conn: sqlite3.Connection, builder: BatchBuilder, clock: FixedClock, transcripts: Path
) -> None:
    make(conn, transcripts, "a", [prompt("hi"), answer()], checkpoint=at(-10))
    assert builder.next([]) is not None
    clock.advance(LEASE + timedelta(minutes=1))
    Queue(conn, clock, transcripts).expire()
    r = row(conn, "a")
    assert (r["status"], r["attempts"], r["claimed_at"]) == ("pending", 1, None)
    assert (r["ended_at"], r["checkpoint_at"]) == (None, at(-10))


def test_a_going_session_fails_at_its_last_attempt(
    conn: sqlite3.Connection, builder: BatchBuilder, clock: FixedClock, transcripts: Path
) -> None:
    make(conn, transcripts, "a", [prompt("hi"), answer()], checkpoint=at(-10), attempts=2)
    assert builder.next([]) is not None
    clock.advance(LEASE + timedelta(minutes=1))
    Queue(conn, clock, transcripts).expire()
    r = row(conn, "a")
    assert (r["status"], r["attempts"], r["ended_at"]) == ("failed", 3, None)


@pytest.mark.parametrize("how", ["fail", "release"])
def test_fail_and_release_on_a_going_session(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, how: str
) -> None:
    sid = make(conn, transcripts, "a", [prompt("hi")], checkpoint=at(-10))
    queue = Queue(conn, clock, transcripts)
    assert queue.claim([sid])
    getattr(queue, how)(sid)
    r = row(conn, "a")
    assert (r["status"], r["ended_at"], r["checkpoint_at"]) == ("pending", None, at(-10))


# --- Q15: the prefilter ---


def test_a_going_session_without_prompt_text_is_skipped(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    make(conn, transcripts, "a", [answer("hello"), answer("again")], checkpoint=at(-10))
    Queue(conn, clock, transcripts).prefilter([])
    r = row(conn, "a")
    assert (r["status"], r["read_upto"], r["ended_at"]) == ("skipped", 2, None)


# --- Q18: apply's waiting count ---


def test_waiting_counts_a_going_pending_session(
    conn: sqlite3.Connection, builder: BatchBuilder, applier: Applier, transcripts: Path
) -> None:
    make(conn, transcripts, "a", [prompt("hi"), answer()], ended=at(-30))
    batch = builder.next([], budget=1)  # takes only a's first turn
    assert batch is not None
    make(conn, transcripts, "b", [prompt("hi"), answer()], checkpoint=at(-10))
    assert applier.apply(batch.run_id, doc(batch)).waiting == 1


# --- the reviewer's CHECK paths: requeue of a going session ---


@pytest.mark.parametrize("status", ["skipped", "failed"])
def test_a_requeued_going_session_gets_a_checkpoint(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, status: str
) -> None:
    sid = make(conn, transcripts, "a", [prompt("hi"), answer()], status=status, attempts=3)
    session = Reverter(conn, clock, transcripts).requeue(sid)
    assert (session.status, session.ended_at, session.attempts) == ("pending", None, 0)
    assert row(conn, "a")["checkpoint_at"] == at(0)


def test_a_requeued_ended_session_keeps_no_checkpoint(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    sid = make(conn, transcripts, "a", [prompt("hi"), answer()], status="failed", ended=at(-30))
    Reverter(conn, clock, transcripts).requeue(sid)
    assert (row(conn, "a")["status"], row(conn, "a")["checkpoint_at"]) == ("pending", None)
