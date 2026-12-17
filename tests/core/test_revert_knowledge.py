"""Revert, knowledge records (slice 4 cycle 8): a run's domains, concepts, evidence and relations
are retracted, its resolves reopened, and caches recomputed; nothing is deleted."""

import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from change_lists import summarised
from memjoin.core.apply import Applier
from memjoin.core.batch import BatchBuilder
from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.revert import Reverter, origin
from memjoin.core.sessions import Sessions, StartSource

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
OBSERVED = Provenance(Source.OBSERVED)
WRONG = "p-value = P(H0 true)"
TABLES = ("domains", "concepts", "concept_evidence", "concept_relations", "facts")


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0)


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


@pytest.fixture
def kn(conn: sqlite3.Connection, clock: FixedClock) -> Knowledge:
    return Knowledge(conn, clock)


@pytest.fixture
def mem(conn: sqlite3.Connection, clock: FixedClock) -> Memory:
    return Memory(conn, clock, ZONE)


@pytest.fixture
def reverter(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Reverter:
    return Reverter(conn, clock, transcripts, ZONE)


class Runs:
    def __init__(self, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> None:
        self.conn, self.clock, self.transcripts = conn, clock, transcripts
        self.sessions = 0

    def run(self, *changes: dict[str, Any]) -> int:
        """A new session with a copy, batched and applied; every change must be accepted."""
        self.sessions += 1
        ext = f"x{self.sessions}"
        Sessions(self.conn, self.clock).start(
            ext, cwd=CWD, transcript_src=None, source=StartSource.STARTUP
        )
        line = {"type": "user", "origin": {"kind": "human"}, "message": {"content": "hi"}}
        (self.transcripts / f"{ext}.jsonl").write_bytes((json.dumps(line) + "\n").encode())
        self.conn.execute(
            "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = ?",
            (format_instant(T0), format_instant(T0), ext),
        )
        batch = BatchBuilder(self.conn, self.clock, self.transcripts, ZONE).next([], budget=40_000)
        assert batch is not None
        sid = batch.parts[0].session.id
        items = [c | {"ref": f"s{sid}#0"} for c in changes]
        doc = json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, items)})
        report = Applier(self.conn, self.clock, self.transcripts, ZONE).apply(batch.run_id, doc)
        assert report.rejected == [], report.rejected
        return batch.run_id


@pytest.fixture
def runs(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Runs:
    return Runs(conn, clock, transcripts)


def evidence(concept: str = "t-test", domain: str = "statistics", **kw: Any) -> dict[str, Any]:
    base = {"op": "add_evidence", "concept": concept, "domain": domain, "kind": "shown"}
    return base | {"level": "can_apply", "note": "ran a t-test unaided"} | kw


def current(conn: sqlite3.Connection) -> dict[str, list[tuple[object, ...]]]:
    """Every current knowledge row and fact, all columns: what "the same current state" means.
    Evidence rows are kept whatever their status, so `resolved_at` and `level_after` count."""
    out = {}
    for table in TABLES:
        where = "" if table == "concept_evidence" else " WHERE record_status = 'current'"
        rows = conn.execute(f"SELECT * FROM {table}{where} ORDER BY id").fetchall()
        out[table] = [tuple(r) for r in rows if table != "concept_evidence" or r["run_id"] is None]
    return out


def seed(kn: Knowledge, mem: Memory) -> tuple[int, int]:
    """statistics with p-value: one piece and two equal open misconceptions; returns ids."""
    stats = kn.find_or_add_domain("statistics", provenance=STATED).id
    p = kn.find_or_add_concept("p-value", stats, provenance=STATED).id
    kn.add_evidence(
        p, "said", "heard_of", note="heard of it", writer="consolidator", provenance=STATED
    )
    for _ in range(2):
        kn.add_evidence(
            p, "misconception", None, note=WRONG, writer="consolidator", provenance=OBSERVED
        )
    mem.add_fact("wants proofs", Category.LEARNING, provenance=STATED, confidence=0.9)
    return stats, p


# --- the round trip ---


def test_apply_then_revert_gives_the_same_current_state(
    conn: sqlite3.Connection, kn: Knowledge, mem: Memory, runs: Runs, reverter: Reverter
) -> None:
    stats, p = seed(kn, mem)
    before = current(conn)
    run_id = runs.run(
        {"op": "add_domain", "name": "r"},
        evidence(),
        evidence("vectors", "r", kind="said", level="understands", note="said they use them"),
        {"op": "relate", "from": "t-test", "kind": "requires", "to": "standard deviation"}
        | {"domain": "statistics", "source": "model"},
        {"op": "resolve_misconception", "concept": "p-value", "domain": "statistics"}
        | {"misconception": WRONG, "evidence": "explained it"},
        evidence("p-value", kind="shown", level="understands", note="read a p-value right"),
        evidence("p-value", kind="shown", level="understands", note="read another one right"),
        {"op": "add_fact", "text": "likes examples first", "category": "learning"}
        | {"key": "learning.order", "domain": "r", "source": "observed", "evidence": "asked"},
    )
    assert current(conn) != before
    result = reverter.revert(run_id)
    assert current(conn) == before
    # evidence 4, relation 1, concepts t-test/vectors/sd 3, domain r 1, fact 1
    assert (result.retracted, result.reopened) == (10, 2)
    for table in ("domains", "concepts"):
        rows = conn.execute(f"SELECT id FROM {table} WHERE record_status = 'current'").fetchall()
        assert [r[0] for r in rows] == ([stats] if table == "domains" else [p])
    for table in ("concept_evidence", "concept_relations"):
        live = conn.execute(
            f"SELECT count(*) FROM {table} WHERE run_id = ? AND record_status = 'current'",
            (run_id,),
        ).fetchone()[0]
        assert live == 0
    mine = conn.execute(
        "SELECT * FROM record_events WHERE reason = ? ORDER BY id", (f"run r{run_id} reverted",)
    ).fetchall()
    assert len(mine) == 12
    assert {(e["source"], e["run_id"], e["session_id"]) for e in mine} == {("stated", None, None)}
    reopened = [e for e in mine if e["action"] == "reopened"]
    assert len(reopened) == 2
    assert all(e["evidence_id"] is not None for e in reopened)
    assert len(kn.concept_view(p).misconceptions) == 2


def test_a_misconception_added_and_resolved_in_one_run(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs, reverter: Reverter
) -> None:
    kn.find_or_add_domain("statistics", provenance=STATED)
    run_id = runs.run(
        evidence("p-value", kind="misconception", level=None, note=WRONG),
        {"op": "resolve_misconception", "concept": "p-value", "domain": "statistics"}
        | {"misconception": WRONG, "evidence": "explained it"},
    )
    result = reverter.revert(run_id)
    assert (result.retracted, result.reopened) == (2, 0)  # the piece and the concept
    [piece] = kn.evidence_of(1)
    assert piece.resolved_at is not None  # retracted as it was; nothing to reopen


# --- refusals ---


def test_a_later_change_to_run_evidence_refuses(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs, reverter: Reverter
) -> None:
    kn.find_or_add_domain("statistics", provenance=STATED)
    run_id = runs.run(evidence())
    kn.retract_evidence(1, "wrong", provenance=STATED)
    with pytest.raises(InvalidOperation, match="evidence 1 changed since"):
        reverter.revert(run_id)
    assert kn.concept(1).record_status == "current"


@pytest.mark.parametrize("retracted", [False, True])
@pytest.mark.parametrize("what", ["evidence", "relation", "merge", "concept", "fact"])
def test_outside_records_on_run_records_refuse(
    conn: sqlite3.Connection,
    kn: Knowledge,
    mem: Memory,
    runs: Runs,
    reverter: Reverter,
    what: str,
    retracted: bool,
) -> None:
    old = kn.find_or_add_domain("statistics", provenance=STATED).id
    other = kn.find_or_add_concept("mean", old, provenance=STATED).id
    run_id = runs.run({"op": "add_domain", "name": "r"}, evidence("vectors", "r"))
    domain, concept = kn.domain_named("r"), 2
    assert domain is not None
    expected = f"c{concept}"
    undo: Callable[[], object]
    if what == "evidence":
        piece = kn.add_evidence(
            concept, "said", "heard_of", note="x", writer="me", provenance=STATED
        )
        undo = lambda: kn.retract_evidence(piece.id, "x", provenance=STATED)  # noqa: E731
    elif what == "relation":
        rel = kn.relate(other, "requires", concept, source="model", provenance=STATED)
        undo = lambda: kn.retract_relation(rel.id, "x", provenance=STATED)  # noqa: E731
    elif what == "merge":
        kn.merge(other, concept, provenance=STATED)
        undo = lambda: conn.execute(  # noqa: E731
            "UPDATE concepts SET record_status = 'retracted', corrected_by = NULL WHERE id = ?",
            (other,),
        )
    elif what == "concept":
        added = kn.find_or_add_concept("lists", domain.id, provenance=STATED).id
        undo = lambda: kn.retract_concept(added, "x", provenance=STATED)  # noqa: E731
        expected = f"domain {domain.id}"
    else:
        fact = mem.add_fact(
            "wants proofs",
            Category.LEARNING,
            provenance=STATED,
            confidence=0.9,
            domain_id=domain.id,
        ).fact.id
        undo = lambda: mem.retract(RecordKind.FACT, fact, provenance=STATED, reason="x")  # noqa: E731
        expected = f"domain {domain.id}"
    if not retracted:
        with pytest.raises(InvalidOperation, match=f"{expected} holds records added since"):
            reverter.revert(run_id)
        assert kn.concept(concept).record_status == "current"
    else:
        undo()
        reverter.revert(run_id)
        assert kn.concept(concept).record_status == "retracted"


def test_an_event_revert_cannot_undo_refuses(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs, reverter: Reverter
) -> None:
    kn.find_or_add_domain("statistics", provenance=STATED)
    existing = kn.find_or_add_concept("mean", 1, provenance=STATED).id
    run_id = runs.run(evidence())
    conn.execute(
        "INSERT INTO record_events (uuid, concept_id, action, source, reason, recorded_at, run_id)"
        " VALUES ('x', ?, 'corrected', 'observed', 'duplicate', ?, ?)",
        (existing, format_instant(T0), run_id),
    )
    with pytest.raises(InvalidOperation, match="can't undo"):
        reverter.revert(run_id)
    assert kn.concept(2).record_status == "current"


# --- what stays ---


def test_evidence_on_an_existing_concept_leaves_the_concept(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs, reverter: Reverter
) -> None:
    stats = kn.find_or_add_domain("statistics", provenance=STATED).id
    t = kn.find_or_add_concept("t-test", stats, provenance=STATED).id
    run_id = runs.run(evidence())
    assert reverter.revert(run_id).retracted == 1
    assert kn.concept(t).record_status == "current"
    assert kn.concept(t).level is None


def test_origin_lists_only_facts_episodes_and_people(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs
) -> None:
    kn.find_or_add_domain("statistics", provenance=STATED)
    run_id = runs.run(
        {"op": "add_fact", "text": "Uses R", "category": "tooling", "source": "stated"}
        | {"evidence": "said so"},
        evidence(),
    )
    found = origin(conn, RecordKind.FACT, 1)
    assert found is not None
    assert (found.run_id, found.others) == (run_id, ())
