"""Revert: a run is undone by compensating events, never by deleting; requeue re-reads it."""

import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from change_lists import summarised
from memjoin.core.apply import Applier
from memjoin.core.batch import BatchBuilder
from memjoin.core.card import build_card
from memjoin.core.clock import FixedClock, format_instant, local_date, local_zone
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.ids import RecordKind
from memjoin.core.marker import TaskStart
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, RecordStatus, Source
from memjoin.core.records import State
from memjoin.core.revert import Origin, Reverted, Reverter, origin
from memjoin.core.sessions import QueueStatus, Sessions, StartSource
from memjoin.core.tasks import Tasks

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
TODAY = date(2026, 11, 1)
CWD = "/home/example/plot-app"
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
FACT, EPISODE, PERSON = RecordKind.FACT, RecordKind.EPISODE, RecordKind.PERSON
ALL = frozenset(State)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0)


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


@pytest.fixture
def mem(conn: sqlite3.Connection, clock: FixedClock) -> Memory:
    return Memory(conn, clock, ZONE)


@pytest.fixture
def reverter(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Reverter:
    return Reverter(conn, clock, transcripts, ZONE)


def prompt(text: str) -> dict[str, object]:
    return {"type": "user", "origin": {"kind": "human"}, "message": {"content": text}}


def answer(text: str = "ok") -> dict[str, object]:
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


class Runs:
    """Sessions with copies, batched and applied as the consolidator would."""

    def __init__(self, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> None:
        self.conn, self.clock, self.transcripts = conn, clock, transcripts

    def session(self, ext_id: str = "a", lines: list[object] | None = None) -> int:
        Sessions(self.conn, self.clock).start(
            ext_id, cwd=CWD, transcript_src=None, source=StartSource.STARTUP
        )
        text = "".join(
            json.dumps(line) + "\n" for line in lines or [prompt("I use R now"), answer()]
        )
        (self.transcripts / f"{ext_id}.jsonl").write_text(text, encoding="utf-8", newline="")
        self.conn.execute(
            "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = ?",
            (format_instant(T0), format_instant(T0), ext_id),
        )
        row = self.conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()
        return int(row[0])

    def run(self, *changes: dict[str, Any], budget: int = 40_000, ref: str = "s1#0") -> int:
        """Batch whatever is pending and apply `changes` (refs default to `ref`)."""
        batch = BatchBuilder(self.conn, self.clock, self.transcripts, ZONE).next([], budget=budget)
        assert batch is not None
        items = [{"ref": ref} | c if c["op"] != "summary" else c for c in changes]
        text = json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, items)})
        report = Applier(self.conn, self.clock, self.transcripts, ZONE).apply(batch.run_id, text)
        assert report.rejected == [], report.rejected
        return batch.run_id


@pytest.fixture
def runs(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Runs:
    return Runs(conn, clock, transcripts)


def add_fact(text: str, **kw: Any) -> dict[str, Any]:
    base = {"op": "add_fact", "text": text, "category": "tooling", "source": "stated"}
    return base | {"evidence": "said so"} | kw


def add_episode(title: str, label: str, **kw: Any) -> dict[str, Any]:
    base = {"op": "add_episode", "kind": "education", "title": title, "label": label}
    return base | {"source": "stated", "evidence": "said so"} | kw


def add_person(name: str, role: str, episode: str) -> dict[str, Any]:
    base = {"op": "add_person", "name": name, "role": role, "episode": episode}
    return base | {"source": "stated", "evidence": "named"}


def summary(text: str, session: str = "s1") -> dict[str, Any]:
    return {"op": "summary", "session": session, "text": text}


def op(name: str, target: str, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"op": name, "target": target, "evidence": "said so"}
    if name != "confirm":
        base["source"] = "stated"
    return base | kw


def fact(mem: Memory, text: str, **kw: Any) -> int:
    kw.setdefault("category", Category.TOOLING)
    return mem.add_fact(text, provenance=STATED, confidence=0.9, **kw).fact.id


def snapshot(mem: Memory) -> tuple[object, object, object]:
    """Every live or past record as reads show it: what "the same current state" means."""
    facts = [
        (f.id, f.text, f.key, f.episode_id, f.period, f.sensitive, f.confidence, s)
        for f, s in mem.facts(states=ALL)
    ]
    episodes = [
        (e.id, e.kind, e.title, e.parent_id, e.period, e.sensitive, s)
        for e, s in mem.episodes(states=ALL)
    ]
    people = [
        (p.id, p.name, p.role, p.episode_id, p.period, s)
        for p, s in mem.people(states=ALL, include_sensitive=True)
    ]
    return facts, episodes, people


def revert_events(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM record_events WHERE reason LIKE 'run r% reverted%' ORDER BY id"
    ).fetchall()


def run_row(conn: sqlite3.Connection, run_id: int) -> sqlite3.Row:
    r: sqlite3.Row = conn.execute(
        "SELECT * FROM consolidation_runs WHERE id = ?", (run_id,)
    ).fetchone()
    return r


def session_row(conn: sqlite3.Connection, session_id: int) -> sqlite3.Row:
    r: sqlite3.Row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return r


# --- the round trip ---


def test_apply_then_revert_gives_the_same_state(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    bsc = mem.add_episode(EpisodeKind.EDUCATION, "BSc Biology", provenance=STATED).id  # e1
    plot = mem.add_episode(EpisodeKind.PROJECT, "plot app", provenance=STATED).id  # e2
    fact(
        mem,
        "2nd sem",
        category=Category.SITUATION,
        key="education.semester",
        episode_id=bsc,
        valid_from=date(2026, 2, 1),
    )  # f1
    fact(mem, "Uses Python")  # f2
    fact(mem, "Uses Excel")  # f3
    fact(mem, "Lives in Hamburg", category=Category.SITUATION)  # f4
    fact(mem, "Uses Git")  # f5
    fact(mem, "Has asthma", category=Category.OTHER, sensitive=True)  # f6
    fact(mem, "Plots in base R", episode_id=plot)  # f7
    mem.add_person("Niels", "lecturer", episode_id=bsc, provenance=STATED)  # p1
    before = snapshot(mem)  # periods include expected_end: the confirm below moves none
    run_id = runs.run(
        add_fact("3rd sem", category="situation", key="education.semester", episode="e1"),
        add_episode("Statistics", "new1"),
        add_fact("Reads the slides first", episode="new1"),
        add_person("Mette", "teaching assistant", "new1"),
        op("end", "f2", reason="switched to R"),
        op("correct", "f3", reason="typo", changes={"text": "Uses LibreOffice"}),
        op("retract", "f4", reason="joke taken literally"),
        op("confirm", "f5"),
        add_fact("uses git"),  # dedupe → confirm
        op("end", "p1"),
        op("correct", "e2", reason="name", changes={"title": "plot-app"}),
        {"op": "summary", "session": "s1", "text": "R setup"},
    )
    assert snapshot(mem) != before
    reverter.revert(run_id)
    assert snapshot(mem) == before
    assert [f.id for f, _ in mem.facts() if f.episode_id == plot] == [7]  # follows e2 again


def test_a_created_record_is_retracted_by_the_user(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    run_id = runs.run(add_fact("Uses R"))
    result = reverter.revert(run_id)
    assert mem.fact(1).record_status is RecordStatus.RETRACTED
    [event] = revert_events(conn)
    assert (event["action"], event["reason"]) == ("retracted", f"run r{run_id} reverted")
    assert (event["source"], event["run_id"], event["session_id"]) == ("stated", None, None)
    assert (result.retracted, result.reopened, result.restored) == (1, 0, 0)


def test_a_key_slot_holder_is_open_again(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    fact(
        mem,
        "2nd sem",
        category=Category.SITUATION,
        key="situation.semester",
        valid_from=date(2026, 2, 1),
    )
    run_id = runs.run(add_fact("3rd sem", category="situation", key="situation.semester"))
    result = reverter.revert(run_id)
    assert [f.text for f, _ in mem.facts()] == ["2nd sem"]
    assert mem.fact(1).period.valid_to is None
    assert [e["action"] for e in revert_events(conn)] == ["retracted", "reopened"]
    assert (result.retracted, result.reopened) == (1, 1)


def test_two_values_for_one_key_in_one_run_are_both_retracted(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    run_id = runs.run(
        add_fact(
            "2nd sem", category="situation", key="situation.semester", valid_from="2026-02-01"
        ),
        add_fact("3rd sem", category="situation", key="situation.semester"),
    )
    result = reverter.revert(run_id)
    assert [mem.fact(i).record_status for i in (1, 2)] == [RecordStatus.RETRACTED] * 2
    assert mem.facts(states=ALL) == []
    assert (result.retracted, result.reopened) == (2, 0)


def test_two_values_for_one_key_the_same_day_keep_the_newest_and_revert_cleanly(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    """Wave 2, A4.3: the second same-day value was rejected, so the newest was lost."""
    runs.session()
    run_id = runs.run(
        add_fact("replies in English", category="preference", key="preference.reply_language"),
        add_fact("replies in Danish", category="preference", key="preference.reply_language"),
    )
    assert [f.text for f, _ in mem.facts()] == ["replies in Danish"]
    reverter.revert(run_id)
    assert mem.facts() == []


def test_a_run_whose_add_corrected_an_earlier_same_day_holder_restores_it(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    holder = mem.add_fact(
        "replies in English",
        Category.PREFERENCE,
        provenance=Provenance(Source.STATED),
        confidence=0.9,
        key="preference.reply_language",
        valid_from=local_date(T0, ZONE),  # set earlier the same day
    ).fact.id
    runs.session()
    run_id = runs.run(
        add_fact("replies in Danish", category="preference", key="preference.reply_language")
    )
    assert mem.fact(holder).record_status is RecordStatus.CORRECTED
    reverter.revert(run_id)
    assert mem.fact(holder).record_status is RecordStatus.CURRENT
    assert [f.text for f, _ in mem.facts()] == ["replies in English"]


def test_a_project_with_tasks_started_in_it_refuses_the_revert(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, runs: Runs, reverter: Reverter
) -> None:
    """Wave 2, A1.3: the project was retracted and its tasks vanished from every card, as the
    card finds a task by its project once it has one."""
    runs.session()
    run_id = runs.run(
        {
            "op": "add_episode",
            "kind": "project",
            "title": "plot-app",
            "path": CWD,
            "source": "stated",
            "evidence": "works on it",
        }
    )
    sid = (
        Sessions(conn, clock)
        .start("later", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
        .id
    )
    Sessions(conn, clock).prompt("later", cwd=CWD, transcript_src=None)
    task = (
        Tasks(conn, clock, ZONE, transcripts)
        .start(TaskStart("CSV export", "feature", 30), session_id=sid)
        .task
    )
    assert task.episode_id is not None
    with pytest.raises(InvalidOperation, match=f"e{task.episode_id} holds records"):
        reverter.revert(run_id)
    assert run_row(conn, run_id)["status"] == "done"


def test_a_run_that_only_confirmed_has_nothing_to_undo(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    fact(mem, "Uses Git")
    before = snapshot(mem)
    run_id = runs.run(op("confirm", "f1"), add_fact("Uses Git"))
    result = reverter.revert(run_id)
    assert snapshot(mem) == before
    assert revert_events(conn) == []
    assert result.render() == (
        f"reverted r{run_id} · 1 summary cleared · s1 on hold until memjoin requeue r{run_id}"
    )


def test_cleared_summaries_are_counted(runs: Runs, reverter: Reverter) -> None:
    runs.session()
    runs.session("b")
    run_id = runs.run(summary("R setup"), summary("plots", "s2"))
    result = reverter.revert(run_id)
    assert result.summaries == 2
    assert result.render() == (
        f"reverted r{run_id} · 2 summaries cleared · s1, s2 on hold until memjoin requeue r{run_id}"
    )


def test_one_summary_and_a_record(runs: Runs, reverter: Reverter) -> None:
    runs.session()
    run_id = runs.run(add_fact("Uses R"), summary("R setup"))
    assert reverter.revert(run_id).render() == (
        f"reverted r{run_id} · 1 retracted, 1 summary cleared · s1 on hold"
        f" until memjoin requeue r{run_id}"
    )


# --- the run and its sessions ---


def test_the_run_is_reverted_and_its_sessions_skipped(
    conn: sqlite3.Connection, clock: FixedClock, runs: Runs, reverter: Reverter
) -> None:
    sid = runs.session()
    run_id = runs.run(add_fact("Uses R"), {"op": "summary", "session": "s1", "text": "R setup"})
    done = run_row(conn, run_id)
    assert reverter.revert(run_id).going == ()  # an ended session
    r = run_row(conn, run_id)
    assert (r["status"], r["finished_at"]) == ("reverted", done["finished_at"])
    stats = json.loads(r["stats"])
    assert stats == json.loads(done["stats"]) | {"reverted_at": format_instant(clock.now())}
    s = session_row(conn, sid)
    assert (s["status"], s["read_upto"], s["claimed_at"], s["summary"]) == (
        "skipped",
        0,
        None,
        None,
    )


def test_a_partial_part_is_rewound_to_its_start(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter
) -> None:
    lines: list[object] = []
    for i in range(3):
        lines += [prompt(f"p{i} " + "w" * 400), answer()]
    sid = runs.session(lines=lines)
    first = runs.run(add_fact("Uses R"), summary("first part"), budget=1)  # lines 0-1
    second = runs.run(  # lines 2-3
        add_fact("Uses Git"), summary("first and second part"), budget=1, ref="s1#2"
    )
    assert session_row(conn, sid)["read_upto"] == 4
    with pytest.raises(InvalidOperation, match="later run"):
        reverter.revert(first)
    assert reverter.revert(second).summaries == 0  # a part after line 0 keeps the summary
    s = session_row(conn, sid)
    # The first run still stands, so the summary stays (stale until the lines are re-read).
    assert (s["status"], s["read_upto"], s["summary"]) == ("skipped", 2, "first and second part")
    assert reverter.revert(first).summaries == 1
    s = session_row(conn, sid)
    assert (s["read_upto"], s["summary"]) == (0, None)


# --- refusing the whole revert ---


def assert_untouched(conn: sqlite3.Connection, run_id: int, sid: int, read_upto: int) -> None:
    assert run_row(conn, run_id)["status"] == "done"
    assert revert_events(conn) == []
    assert session_row(conn, sid)["read_upto"] == read_upto


def test_run_status_checks(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter, clock: FixedClock, transcripts: Path
) -> None:
    runs.session()
    run_id = runs.run(add_fact("Uses R"))
    reverter.revert(run_id)
    with pytest.raises(InvalidOperation, match="reverted"):
        reverter.revert(run_id)
    with pytest.raises(RecordNotFound):
        reverter.revert(999)
    runs.session("b")
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert batch is not None
    with pytest.raises(InvalidOperation, match="running"):
        reverter.revert(batch.run_id)
    conn.execute(
        "UPDATE consolidation_runs SET status = 'failed', finished_at = ? WHERE id = ?",
        (format_instant(T0), batch.run_id),
    )
    with pytest.raises(InvalidOperation, match="failed"):
        reverter.revert(batch.run_id)


def test_a_later_change_to_a_run_record_refuses(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    sid = runs.session()
    run_id = runs.run(add_fact("Uses Excel"))
    mem.correct_fact(1, provenance=STATED, reason="typo", text="Uses LibreOffice")
    with pytest.raises(InvalidOperation, match="f1"):
        reverter.revert(run_id)
    assert_untouched(conn, run_id, sid, 2)


def test_reverting_a_correction_while_a_later_run_retracted_its_result_refuses(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    """The only path to error review 8.1 through revert is closed already: R1 can't be
    reverted once R2 changed what R1 created, so `Memory.restore`'s own check is defence in
    depth."""
    runs.session()
    fact(mem, "Uses Excel")  # f1
    first = runs.run(op("correct", "f1", changes={"text": "Uses LibreOffice"}, reason="typo"))
    runs.session("b")
    second = runs.run(op("retract", "f2", reason="wrong"), ref="s2#0")
    with pytest.raises(InvalidOperation, match="f2"):
        reverter.revert(first)
    reverter.revert(second)
    assert [f.id for f, _ in mem.facts()] == [2]


def test_a_lost_session_reopened_after_its_run_batches_only_the_new_lines(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, runs: Runs
) -> None:
    """Error review 2.1: work after a `lost` end that was already consolidated is not lost."""
    sid = runs.session()
    runs.run(add_fact("Uses R"), summary("uses R"))
    conn.execute("UPDATE sessions SET end_reason = 'lost' WHERE id = ?", (sid,))
    old = session_row(conn, sid)["read_upto"]
    assert (session_row(conn, sid)["status"], old) == ("done", 2)
    copy = transcripts / "a.jsonl"
    more = json.dumps(prompt("I switched to Python")) + "\n" + json.dumps(answer()) + "\n"
    copy.write_bytes(copy.read_bytes() + more.encode("utf-8"))
    sessions = Sessions(conn, clock)
    sessions.prompt("a", cwd=CWD, transcript_src=None)
    assert (session_row(conn, sid)["status"], session_row(conn, sid)["ended_at"]) == ("done", None)
    sessions.end("a", reason="logout", cwd=CWD, transcript_src=None)
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert batch is not None
    assert [(p.session.id, p.from_line, p.to_line) for p in batch.parts] == [(sid, old, 4)]
    assert "I switched to Python" in batch.text
    assert "I use R now" not in batch.text


def test_a_later_confirm_of_a_created_record_refuses(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    run_id = runs.run(add_fact("Uses R"))
    mem.confirm(FACT, 1, provenance=Provenance(Source.CONFIRMED))
    with pytest.raises(InvalidOperation, match="f1"):
        reverter.revert(run_id)


def test_a_later_confirm_where_the_run_only_confirmed_does_not_refuse(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    fact(mem, "Uses Git")
    run_id = runs.run(op("confirm", "f1"))
    mem.confirm(FACT, 1, provenance=Provenance(Source.CONFIRMED))
    reverter.revert(run_id)
    assert run_row(conn, run_id)["status"] == "reverted"


@pytest.mark.parametrize("by_run", [False, True], ids=["in chat", "later run"])
def test_a_later_record_in_a_run_episode_refuses(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter, by_run: bool
) -> None:
    sid = runs.session()
    run_id = runs.run(add_episode("Statistics", "new1"))
    if by_run:
        runs.session("b")
        runs.run(add_fact("Reads slides", episode="e1"), ref="s2#0")
    else:
        fact(mem, "Reads slides", episode_id=1)
    with pytest.raises(InvalidOperation, match="e1"):
        reverter.revert(run_id)
    assert_untouched(conn, run_id, sid, 2)


@pytest.mark.parametrize(
    ("status", "going"),
    # a going session in another state may be reverted (slice 6b cycle 5, test_revert_going)
    [("running", False), ("running", True)],
)
def test_a_session_in_use_refuses(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter, status: str, going: bool
) -> None:
    sid = runs.session()
    run_id = runs.run(add_fact("Uses R"))
    claimed = format_instant(T0) if status == "running" else None
    conn.execute(
        "UPDATE sessions SET status = ?, claimed_at = ?, checkpoint_at = ended_at, "
        "ended_at = CASE WHEN ? THEN NULL ELSE ended_at END WHERE id = ?",
        (status, claimed, going, sid),
    )  # a going queued session has a checkpoint (migration 0010)
    with pytest.raises(InvalidOperation, match="s1"):
        reverter.revert(run_id)
    assert run_row(conn, run_id)["status"] == "done"
    assert session_row(conn, sid)["status"] == status


def test_a_clash_while_restoring_rolls_everything_back(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    sid = runs.session()
    fact(mem, "uses RStudio", key="tooling.editor")  # f1
    run_id = runs.run(add_fact("Uses R"), op("retract", "f1", reason="joke"))
    fact(mem, "uses VS Code", key="tooling.editor")  # f3 takes the free slot
    before = snapshot(mem)
    # the holder is named before any write (wave 2, A1.4; it was the database's refusal)
    with pytest.raises(InvalidOperation, match=r"f3 already holds tooling\.editor"):
        reverter.revert(run_id)
    assert snapshot(mem) == before
    assert mem.fact(2).record_status is RecordStatus.CURRENT  # pass 1 rolled back too
    assert_untouched(conn, run_id, sid, 2)
    assert session_row(conn, sid)["status"] == "done"


# --- requeue ---


def test_requeue_after_revert_re_reads_the_lines(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, runs: Runs, reverter: Reverter
) -> None:
    sid = runs.session()
    reverter.revert(runs.run(add_fact("Uses R")))
    session = reverter.requeue(sid)
    assert (session.status, session.read_upto, session.attempts) == ("pending", 0, 0)
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert batch is not None
    assert [(p.session.id, p.from_line, p.to_line) for p in batch.parts] == [(sid, 0, 2)]


def test_requeue_a_failed_session_resets_attempts(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter
) -> None:
    sid = runs.session()
    conn.execute("UPDATE sessions SET status = 'failed', attempts = 3 WHERE id = ?", (sid,))
    session = reverter.requeue(sid)
    assert (session.status, session.attempts, session.read_upto) == ("pending", 0, 0)


@pytest.mark.parametrize("status", ["idle", "pending", "running", "done"])
def test_requeue_needs_a_skipped_or_failed_session(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter, status: str
) -> None:
    sid = runs.session()
    claimed = format_instant(T0) if status == "running" else None
    conn.execute(
        "UPDATE sessions SET status = ?, claimed_at = ? WHERE id = ?", (status, claimed, sid)
    )
    with pytest.raises(InvalidOperation, match=status):
        reverter.requeue(sid)


def test_requeue_a_run_after_revert(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter
) -> None:
    a, b = runs.session(), runs.session("b")
    run_id = runs.run(summary("x"), summary("y", "s2"))
    reverter.revert(run_id)
    conn.execute("UPDATE sessions SET attempts = 2 WHERE id = ?", (b,))
    sessions = reverter.requeue_run(run_id)
    assert [(s.id, s.status, s.attempts, s.read_upto) for s in sessions] == [
        (a, "pending", 0, 0),
        (b, "pending", 0, 0),
    ]


def test_requeue_a_run_takes_only_its_skipped_or_failed_sessions(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter
) -> None:
    a, b = runs.session(), runs.session("b")
    first = runs.run(summary("x"), summary("y", "s2"))
    reverter.revert(first)
    reverter.requeue(b)
    runs.run(summary("y again", "s2"), ref="s2#0")  # s2 re-read by a later run: done
    assert [s.id for s in reverter.requeue_run(first)] == [a]
    assert session_row(conn, b)["status"] == "done"


def test_requeue_a_run_that_was_not_reverted_but_has_a_failed_session(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter
) -> None:
    sid = runs.session()
    run_id = runs.run(summary("x"))
    conn.execute("UPDATE sessions SET status = 'failed', attempts = 3 WHERE id = ?", (sid,))
    assert [(s.id, s.status) for s in reverter.requeue_run(run_id)] == [(sid, "pending")]


def test_requeue_a_run_with_nothing_to_requeue(runs: Runs, reverter: Reverter) -> None:
    runs.session()
    run_id = runs.run(summary("x"))
    with pytest.raises(InvalidOperation, match=f"r{run_id} has no skipped or failed sessions"):
        reverter.requeue_run(run_id)
    with pytest.raises(RecordNotFound, match="no run r99"):
        reverter.requeue_run(99)


def test_requeue_a_run_is_all_or_nothing(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter, transcripts: Path
) -> None:
    a, b = runs.session(), runs.session("b")
    run_id = runs.run(summary("x"), summary("y", "s2"))
    reverter.revert(run_id)
    (transcripts / "b.jsonl").unlink()
    with pytest.raises(InvalidOperation, match="s2"):
        reverter.requeue_run(run_id)
    assert [session_row(conn, i)["status"] for i in (a, b)] == ["skipped", "skipped"]


def test_requeue_a_missing_session(reverter: Reverter) -> None:
    with pytest.raises(RecordNotFound):
        reverter.requeue(999)


def test_requeue_refuses_an_expired_transcript(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter, transcripts: Path
) -> None:
    sid = runs.session()
    conn.execute("UPDATE sessions SET status = 'skipped' WHERE id = ?", (sid,))
    (transcripts / "a.jsonl").unlink()
    with pytest.raises(InvalidOperation, match=r"s1.*can't re-read"):
        reverter.requeue(sid)
    assert session_row(conn, sid)["status"] == "skipped"


# --- the line ---


def test_render() -> None:
    assert (
        Reverted(7, 3, 1, 1, [4, 5]).render()
        == "reverted r7 · 3 retracted, 1 reopened, 1 restored · s4, s5 on hold"
        " until memjoin requeue r7"
    )
    assert Reverted(7, 1, 0, 0, [4]).render() == (
        "reverted r7 · 1 retracted · s4 on hold until memjoin requeue r7"
    )
    assert Reverted(7, 0, 0, 0, [4], summaries=12).render() == (
        "reverted r7 · 12 summaries cleared · s4 on hold until memjoin requeue r7"
    )


def test_render_caps_the_session_list() -> None:
    line = Reverted(7, 0, 0, 1, list(range(1, 9))).render()
    assert "s1, s2, s3, s4, s5 +3 on hold" in line
    assert "s1, s2, s3, s4, s5 on hold" in Reverted(7, 0, 0, 1, [1, 2, 3, 4, 5]).render()
    assert "s5 +1 on hold" in Reverted(7, 0, 0, 1, [1, 2, 3, 4, 5, 6]).render()


def test_render_the_owners_line() -> None:
    assert Reverted(2, 0, 0, 0, [1], going=(1,)).render() == (
        "reverted r2 · no records changed · s1 on hold until memjoin requeue r2 · still going"
    )


def test_render_names_the_sessions_still_going_when_only_some_are() -> None:
    assert Reverted(7, 1, 0, 0, [4, 5, 6], going=(5, 6)).render() == (
        "reverted r7 · 1 retracted · s4, s5, s6 on hold until memjoin requeue r7"
        " · still going: s5, s6"
    )
    assert Reverted(7, 1, 0, 0, [4, 5], going=(5,)).render().endswith("· still going: s5")
    assert "going" not in Reverted(7, 1, 0, 0, [4, 5]).render()


@pytest.mark.parametrize(
    ("sessions", "going"),
    [([4, 5], (4, 5)), ([4, 5], (5, 4))],
    ids=["same-order", "other-order"],
)
def test_render_needs_no_list_when_every_session_is_going(
    sessions: list[int], going: tuple[int, ...]
) -> None:
    assert (
        Reverted(7, 1, 0, 0, sessions, going=going)
        .render()
        .endswith("s4, s5 on hold until memjoin requeue r7 · still going")
    )


def test_render_lists_a_going_session_the_run_does_not_hold() -> None:
    """Not reachable through `revert`; the list stays honest about which ones."""
    assert Reverted(7, 1, 0, 0, [4], going=(9,)).render().endswith("· still going: s9")
    assert Reverted(7, 1, 0, 0, [], going=(9,)).render() == (
        "reverted r7 · 1 retracted · still going: s9"
    )


def test_render_without_sessions_has_no_hold_clause() -> None:
    assert Reverted(7, 1, 0, 0, []).render() == "reverted r7 · 1 retracted"


def test_render_caps_the_going_list_on_its_own() -> None:
    line = Reverted(7, 0, 0, 1, list(range(1, 9)), going=(1, 7)).render()
    assert line == (
        "reverted r7 · 1 restored · s1, s2, s3, s4, s5 +3 on hold until memjoin requeue r7"
        " · still going: s1, s7"
    )
    many = Reverted(7, 0, 0, 1, list(range(1, 9)), going=tuple(range(1, 8))).render()
    assert many.endswith("· still going: s1, s2, s3, s4, s5 +2")
    everything = Reverted(7, 0, 0, 1, list(range(1, 9)), going=tuple(range(1, 9))).render()
    assert everything == (
        "reverted r7 · 1 restored · s1, s2, s3, s4, s5 +3 on hold until memjoin requeue r7"
        " · still going"
    )


# --- origin: which run made a record, and what else it still holds ---


def ids(conn: sqlite3.Connection, table: str, column: str, value: str) -> int:
    return int(conn.execute(f"SELECT id FROM {table} WHERE {column} = ?", (value,)).fetchone()[0])


def test_origin_lists_what_the_run_still_holds(
    conn: sqlite3.Connection, mem: Memory, runs: Runs
) -> None:
    runs.session()
    run_id = runs.run(
        add_episode("BSc Biology", "new1"),
        add_fact("Uses R"),
        add_fact("Uses Python"),
        add_fact("Uses Excel"),
        add_fact("Uses Git"),
        add_person("Niels", "lecturer", "new1"),
        summary("talked about tools"),
    )
    r = ids(conn, "facts", "text", "Uses R")
    py = ids(conn, "facts", "text", "Uses Python")
    excel = ids(conn, "facts", "text", "Uses Excel")
    git = ids(conn, "facts", "text", "Uses Git")
    e = ids(conn, "episodes", "title", "BSc Biology")
    p = ids(conn, "people", "name", "Niels")
    found = origin(conn, FACT, r)
    assert found == Origin(
        run_id, ((EPISODE, e), (FACT, py), (FACT, excel), (FACT, git), (PERSON, p))
    )
    # Only current records: a retracted one and a corrected one (and its successor) drop out.
    mem.retract(FACT, py, provenance=STATED, reason="wrong")
    mem.correct_fact(excel, provenance=STATED, reason="typo", text="Uses LibreOffice")
    assert origin(conn, FACT, r) == Origin(run_id, ((EPISODE, e), (FACT, git), (PERSON, p)))
    # The asked record is never among the others, whatever its own state.
    mem.retract(FACT, r, provenance=STATED, reason="wrong")
    assert origin(conn, FACT, r) == Origin(run_id, ((EPISODE, e), (FACT, git), (PERSON, p)))
    assert origin(conn, PERSON, p) == Origin(run_id, ((EPISODE, e), (FACT, git)))


def test_origin_render() -> None:
    assert Origin(7, ((FACT, 13), (EPISODE, 3), (PERSON, 2))).render() == (
        "from r7, which also saved f13, e3, p2"
    )
    many = tuple((FACT, i) for i in range(10, 17))
    assert Origin(7, many).render() == "from r7, which also saved f10, f11, f12, f13, f14 +2"
    assert Origin(7, many[:5]).render() == "from r7, which also saved f10, f11, f12, f13, f14"
    assert Origin(7, ()).render() == "from r7"


@pytest.mark.parametrize(
    ("status", "found"),
    [("done", True), ("reverted", False), ("failed", False), ("running", False)],
)
def test_origin_only_for_a_done_run(
    conn: sqlite3.Connection, runs: Runs, status: str, found: bool
) -> None:
    runs.session()
    run_id = runs.run(add_fact("Uses R"))
    finished = None if status == "running" else run_row(conn, run_id)["finished_at"]
    conn.execute(
        "UPDATE consolidation_runs SET status = ?, finished_at = ? WHERE id = ?",
        (status, finished, run_id),
    )
    result = origin(conn, FACT, ids(conn, "facts", "text", "Uses R"))
    assert result == (Origin(run_id, ()) if found else None)


def test_origin_is_the_creating_run(conn: sqlite3.Connection, mem: Memory, runs: Runs) -> None:
    in_chat = fact(mem, "Uses Python")
    runs.session("a")
    first = runs.run(add_fact("Uses R"))
    r = ids(conn, "facts", "text", "Uses R")
    runs.session("b")
    runs.run(op("confirm", f"f{r}"), op("confirm", f"f{in_chat}"), add_fact("Uses Git"), ref="s2#0")
    assert origin(conn, FACT, r) == Origin(first, ())  # a later confirm doesn't make it r2's
    assert origin(conn, FACT, in_chat) is None  # created in chat, only confirmed by a run
    assert origin(conn, FACT, 999) is None  # no such record


# --- confidence raised by a repeat sighting (slice 4 cycle 7) ---


def observed(text: str = "asks for examples") -> dict[str, Any]:
    return add_fact(text, category="learning", source="observed")


def sighting_runs(runs: Runs, n: int) -> list[int]:
    """Run 1 (session s1) creates an observed fact; runs 2..n (s2..sn) see it again."""
    ids = []
    for i in range(1, n + 1):
        runs.session(chr(ord("a") + i - 1))
        ids.append(runs.run(observed(), ref=f"s{i}#0"))
    return ids


def test_a_second_session_makes_an_observed_fact_visible(
    mem: Memory, runs: Runs, clock: FixedClock
) -> None:
    sighting_runs(runs, 2)
    [(f, _)] = mem.facts()
    assert f.confidence == 0.6
    card = build_card(mem, cwd=CWD, queue=QueueStatus(0, 0, None), consolidation=True)
    assert f"f{f.id}" in card.refs


def test_revert_undoes_a_raise(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    _, second = sighting_runs(runs, 2)
    result = reverter.revert(second)
    [(f, _)] = mem.facts()
    assert f.confidence == 0.4
    [event] = revert_events(conn)
    assert (event["action"], event["reason"]) == (
        "restored",
        f"run r{second} reverted · confidence 0.6 -> 0.4",
    )
    assert result.restored == 1


def test_revert_leaves_a_later_raise(mem: Memory, runs: Runs, reverter: Reverter) -> None:
    _, second, third = sighting_runs(runs, 3)
    reverter.revert(second)
    assert mem.facts()[0][0].confidence == 0.8
    # reverting the later raise goes back past the one already reverted
    reverter.revert(third)
    assert mem.facts()[0][0].confidence == 0.4


def test_revert_leaves_a_later_user_confirmation(
    mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    _, second = sighting_runs(runs, 2)
    f = mem.facts()[0][0].id
    mem.confirm(RecordKind.FACT, f, provenance=Provenance(Source.CONFIRMED))
    reverter.revert(second)
    assert mem.fact(f).confidence == 1.0


def test_a_fact_created_and_raised_in_one_run_stays_retracted(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session("a")
    runs.session("b")
    run_id = runs.run(observed(), {"ref": "s2#0"} | observed())
    f = conn.execute("SELECT id, confidence FROM facts").fetchone()
    assert f["confidence"] == 0.6
    reverter.revert(run_id)
    assert mem.fact(f["id"]).record_status is RecordStatus.RETRACTED
    assert [e["action"] for e in revert_events(conn)] == ["retracted"]


def test_the_consolidators_confirm_counts_as_a_sighting(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    sighting_runs(runs, 1)
    runs.session("b")
    second = runs.run(op("confirm", "f1"), ref="s2#0")
    assert mem.fact(1).confidence == 0.6  # not 1.0: rule 12 uses confirm for "seen again"
    last = conn.execute("SELECT source, reason FROM record_events ORDER BY id DESC").fetchone()
    assert tuple(last) == ("confirmed", "confidence 0.4 -> 0.6")
    reverter.revert(second)
    assert mem.fact(1).confidence == 0.4


def test_two_raises_in_one_run_are_both_undone(mem: Memory, runs: Runs, reverter: Reverter) -> None:
    sighting_runs(runs, 1)
    runs.session("b")
    runs.session("c")
    run_id = runs.run(observed(), {"ref": "s3#0"} | observed(), ref="s2#0")
    assert mem.fact(1).confidence == 0.8
    assert reverter.revert(run_id).restored == 2
    assert mem.fact(1).confidence == 0.4


def test_a_confirm_without_a_raise_reason_is_left(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    _, second = sighting_runs(runs, 2)
    conn.execute(
        "UPDATE record_events SET reason = 'confidence went up' WHERE run_id = ? "
        "AND action = 'confirmed'",
        (second,),
    )
    reverter.revert(second)
    assert mem.facts()[0][0].confidence == 0.6
    assert revert_events(conn) == []


# --- requeue without a copy names the real reason (slice 6 fix 17c) ---


def test_requeue_a_session_never_copied(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter
) -> None:
    sid = runs.session()
    conn.execute("UPDATE sessions SET status = 'failed', copied_at = NULL WHERE id = ?", (sid,))
    with pytest.raises(InvalidOperation, match=f"^s{sid}: no transcript copy was made"):
        reverter.requeue(sid)


def test_requeue_a_copy_that_expired(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter, transcripts: Path
) -> None:
    sid = runs.session()
    conn.execute("UPDATE sessions SET status = 'failed' WHERE id = ?", (sid,))
    (transcripts / "a.jsonl").unlink()
    with pytest.raises(InvalidOperation, match=f"^s{sid}: the transcript copy is gone"):
        reverter.requeue(sid)


@pytest.mark.parametrize(
    ("days", "message"),
    [
        (366, "the transcript copy is gone"),  # past retention: expiry cleared copied_at
        (364, "no transcript copy was made"),  # inside retention: it was never copied
    ],
)
def test_requeue_without_copied_at_tells_expired_by_age(
    conn: sqlite3.Connection, runs: Runs, reverter: Reverter, days: int, message: str
) -> None:
    sid = runs.session()
    conn.execute(
        "UPDATE sessions SET status = 'skipped', copied_at = NULL, started_at = ?1, ended_at = ?1 "
        "WHERE id = ?2",
        (format_instant(T0 - timedelta(days=days)), sid),
    )
    with pytest.raises(InvalidOperation, match=f"^s{sid}: {message}"):
        reverter.requeue(sid)


# --- a later run that was reverted itself (wave 2, A1.R2) ---


def test_after_reverting_the_later_run_the_earlier_one_can_be_reverted(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    first = runs.run(add_fact("Uses R"))  # f1
    runs.session("b")
    second = runs.run(op("end", "f1", reason="stopped"), ref="s2#0")
    with pytest.raises(InvalidOperation, match="f1"):
        reverter.revert(first)
    reverter.revert(second)
    reverter.revert(first)
    assert mem.facts() == []


def test_a_chain_of_reverted_corrections_unwinds_newest_first(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    fact(mem, "Uses Excel")  # f1
    runs.session()
    first = runs.run(op("correct", "f1", changes={"text": "Uses LibreOffice"}, reason="typo"))
    runs.session("b")
    second = runs.run(
        op("correct", "f2", changes={"text": "Uses LibreOffice Calc"}, reason="more exact"),
        ref="s2#0",
    )
    reverter.revert(second)
    reverter.revert(first)
    assert [(f.id, f.text) for f, _ in mem.facts()] == [(1, "Uses Excel")]


def test_the_users_own_change_after_the_later_revert_still_refuses(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    first = runs.run(add_fact("Uses R"))  # f1
    runs.session("b")
    second = runs.run(op("end", "f1", reason="stopped"), ref="s2#0")
    reverter.revert(second)
    mem.end(RecordKind.FACT, 1, provenance=STATED, reason="the user ended it")
    with pytest.raises(InvalidOperation, match="f1"):
        reverter.revert(first)


def test_a_users_reason_spelled_like_a_revert_still_refuses(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    first = runs.run(add_fact("Uses R"))  # f1
    runs.session("b")
    second = runs.run(add_fact("Uses Go"), ref="s2#0")  # r2 never touched f1
    reverter.revert(second)
    mem.end(RecordKind.FACT, 1, provenance=STATED, reason=f"run r{second} reverted")
    with pytest.raises(InvalidOperation, match="f1"):
        reverter.revert(first)


def test_a_reverted_later_raise_lets_the_earlier_run_go(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    runs.session()
    first = runs.run(add_fact("Uses R", source="observed"))  # f1, a low confidence
    runs.session("b")
    second = runs.run(op("confirm", "f1"), ref="s2#0")
    reverter.revert(second)
    reverter.revert(first)
    assert mem.facts() == []


# --- a run whose later changes followed its own correction (wave 2, A4.R1) ---


def test_reverting_a_correct_then_end_restores_the_original(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    fact(mem, "Uses Excel")  # f1
    runs.session()
    run = runs.run(
        op("correct", "f1", changes={"text": "Uses LibreOffice"}, reason="typo"),
        op("end", "f1", reason="stopped"),  # lands on f2
    )
    reverter.revert(run)
    assert [(f.id, f.text) for f, _ in mem.facts()] == [(1, "Uses Excel")]


def test_reverting_a_chain_of_corrections_in_one_run_restores_the_original(
    conn: sqlite3.Connection, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    fact(mem, "Uses Excel")  # f1
    runs.session()
    run = runs.run(
        op("correct", "f1", changes={"text": "Uses LibreOffice"}, reason="typo"),
        op("correct", "f1", changes={"text": "Uses LibreOffice Calc"}, reason="exact"),
    )
    reverter.revert(run)
    assert [(f.id, f.text) for f, _ in mem.facts()] == [(1, "Uses Excel")]
