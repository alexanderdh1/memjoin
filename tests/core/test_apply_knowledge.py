"""Apply, knowledge ops (slice 4 cycle 8): domains, evidence, resolves and relations from a
consolidator's change list, each change in its own savepoint, written by `consolidator`."""

import json
import sqlite3
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from change_lists import summarised
from memjoin.core.apply import Action, Applier, Changed, Report
from memjoin.core.batch import BatchBuilder
from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import load_migrations, migrate
from memjoin.core.sessions import Sessions, StartSource

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
OBSERVED = Provenance(Source.OBSERVED)
IBAN = "IBAN DK5000400440116243"
WRONG = "p-value = P(H0 true)"


def new_db(path: Path) -> sqlite3.Connection:
    c = connect(path)
    migrate(
        c, load_migrations(files("memjoin.core.migrations")), backup_dir=None, clock=FixedClock(T0)
    )
    return c


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    return new_db(tmp_path / "memory.db")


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


class Runs:
    def __init__(self, conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> None:
        self.conn, self.clock, self.transcripts = conn, clock, transcripts
        self.sessions = 0

    def apply(self, *changes: dict[str, Any]) -> Report:
        """A new session with a copy, batched; apply `changes` with refs into it (`sN#0`)."""
        self.sessions += 1
        ext = f"x{self.sessions}"
        Sessions(self.conn, self.clock).start(
            ext, cwd=CWD, transcript_src=None, source=StartSource.STARTUP
        )
        lines = [
            {"type": "user", "origin": {"kind": "human"}, "message": {"content": "hi"}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}},
        ]
        text = "".join(json.dumps(line) + "\n" for line in lines)
        (self.transcripts / f"{ext}.jsonl").write_bytes(text.encode("utf-8"))
        self.conn.execute(
            "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = ?",
            (format_instant(T0), format_instant(T0), ext),
        )
        batch = BatchBuilder(self.conn, self.clock, self.transcripts, ZONE).next([], budget=40_000)
        assert batch is not None
        sid = batch.parts[0].session.id
        items = [c | {"ref": f"s{sid}#0"} if "ref" not in c else c for c in changes]
        doc = json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, items)})
        return Applier(self.conn, self.clock, self.transcripts, ZONE).apply(batch.run_id, doc)


@pytest.fixture
def runs(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Runs:
    return Runs(conn, clock, transcripts)


def add_domain(name: str = "statistics", **kw: Any) -> dict[str, Any]:
    return {"op": "add_domain", "name": name} | kw


def add_evidence(concept: str = "t-test", **kw: Any) -> dict[str, Any]:
    base = {"op": "add_evidence", "concept": concept, "domain": "statistics", "kind": "shown"}
    return base | {"level": "can_apply", "note": "ran a t-test unaided"} | kw


def misconception(concept: str = "p-value", note: str = WRONG, **kw: Any) -> dict[str, Any]:
    base = {"op": "add_evidence", "concept": concept, "domain": "statistics"}
    return base | {"kind": "misconception", "note": note} | kw


def resolve(text: str = WRONG, concept: str = "p-value", **kw: Any) -> dict[str, Any]:
    base = {"op": "resolve_misconception", "concept": concept, "domain": "statistics"}
    return base | {"misconception": text, "evidence": "explained it correctly"} | kw


def relate(frm: str = "t-test", to: str = "standard deviation", **kw: Any) -> dict[str, Any]:
    base = {"op": "relate", "from": frm, "kind": "requires", "to": to, "domain": "statistics"}
    return base | {"source": "model"} | kw


def learning_fact(text: str = "wants proofs", **kw: Any) -> dict[str, Any]:
    base = {"op": "add_fact", "text": text, "category": "learning", "source": "observed"}
    change = base | {"key": "learning.depth", "evidence": "asked for proofs"} | kw
    return {k: v for k, v in change.items() if v is not None}  # key=None: no key


def count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


def events(conn: sqlite3.Connection, column: str) -> list[sqlite3.Row]:
    return conn.execute(
        f"SELECT * FROM record_events WHERE {column} IS NOT NULL ORDER BY id"
    ).fetchall()


def stats_domain(kn: Knowledge) -> int:
    return kn.find_or_add_domain("statistics", provenance=STATED).id


def rejected_ops(report: Report) -> list[tuple[int, str | None]]:
    return [(r.index, r.op) for r in report.rejected]


# --- add_domain ---


def test_add_domain_then_evidence(conn: sqlite3.Connection, kn: Knowledge, runs: Runs) -> None:
    report = runs.apply(add_domain(keywords="stats"), add_evidence())
    assert report.rejected == []
    domain = kn.domain_named("statistics")
    assert domain is not None
    assert domain.keywords == "stats"
    [event] = events(conn, "domain_id")
    assert (event["action"], event["run_id"], event["session_id"]) == ("created", 1, 1)
    assert (event["source"], event["excerpt"]) == ("observed", None)
    concept = kn.concept(1)
    assert (concept.name, concept.domain_id) == ("t-test", domain.id)
    [piece] = kn.evidence_of(concept.id)
    assert (piece.writer, piece.run_id, piece.session_id) == ("consolidator", 1, 1)
    assert (piece.kind, piece.level, piece.independence) == ("shown", "can_apply", "unaided")
    c = report.counts
    assert (c["domains_added"], c["concepts_added"], c["evidence_added"]) == (1, 1, 1)
    assert (c["resolved"], c["relations_added"]) == (0, 0)
    head = report.render().splitlines()[0]
    assert "+1 domain" in head
    assert "+1 concept" in head
    assert "+1 evidence" in head
    stats = json.loads(conn.execute("SELECT stats FROM consolidation_runs").fetchone()[0])
    for key in ("domains_added", "concepts_added", "evidence_added", "resolved", "relations_added"):
        assert key in stats


def test_an_existing_domain_is_found_not_added(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs
) -> None:
    stats_domain(kn)
    report = runs.apply(add_domain(" Statistics "))
    assert report.rejected == []
    assert count(conn, "domains") == 1
    assert [e["run_id"] for e in events(conn, "domain_id")] == [None]
    assert report.counts["domains_added"] == 0


def test_a_refused_domain_takes_its_dependants_with_it(
    conn: sqlite3.Connection, runs: Runs
) -> None:
    report = runs.apply(add_domain(keywords=IBAN), add_evidence())
    assert rejected_ops(report) == [(0, "add_domain"), (1, "add_evidence")]
    assert "add_domain" in report.rejected[1].reason
    assert count(conn, "domains") == count(conn, "concepts") == 0


# --- add_evidence ---


def test_evidence_finds_a_concept_by_alias(kn: Knowledge, runs: Runs) -> None:
    welch = kn.find_or_add_concept(
        "welch t-test", stats_domain(kn), aliases=["welch test"], provenance=STATED
    ).id
    report = runs.apply(add_evidence("Welch  Test"))
    assert [p.concept_id for p in kn.evidence_of(welch)] == [welch]
    assert report.counts["concepts_added"] == 0


def test_evidence_on_a_merged_name_lands_on_the_head(kn: Knowledge, runs: Runs) -> None:
    r = kn.find_or_add_domain("r", provenance=STATED).id
    old = kn.find_or_add_concept("student t", stats_domain(kn), provenance=STATED).id
    head = kn.find_or_add_concept("t.test", r, provenance=STATED).id
    kn.merge(old, head, provenance=STATED)
    report = runs.apply(add_evidence("student t"))
    [piece] = kn.evidence_of(head)
    assert kn.concept(piece.concept_id).domain_id == r
    assert report.counts["concepts_added"] == 0
    assert report.counts["evidence_added"] == 1


def test_evidence_needs_a_known_domain(conn: sqlite3.Connection, runs: Runs) -> None:
    report = runs.apply(add_evidence(domain="physics"))
    [rejection] = report.rejected
    assert rejection.op == "add_evidence"
    assert "add_domain" in rejection.reason
    assert "physics" not in rejection.reason
    assert count(conn, "concepts") == count(conn, "concept_evidence") == 0


def test_two_pieces_recompute_as_the_engine_does(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs, tmp_path: Path
) -> None:
    stats_domain(kn)
    runs.apply(
        add_evidence(kind="said", level="understands", note="said they get t-tests"),
        add_evidence(note="ran a Welch t-test unaided"),
    )
    other = Knowledge(new_db(tmp_path / "other.db"), FixedClock(T0))
    t = other.find_or_add_concept("t-test", stats_domain(other), provenance=STATED).id
    for kind, level, note in (
        ("said", "understands", "said they get t-tests"),
        ("shown", "can_apply", "ran a Welch t-test unaided"),
    ):
        other.add_evidence(t, kind, level, note=note, writer="consolidator", provenance=STATED)
    got, want = kn.concept(1), other.concept(t)
    assert (got.level, got.confidence, got.last_evidence_at) == (
        want.level,
        want.confidence,
        want.last_evidence_at,
    )
    assert [p.level_after for p in kn.evidence_of(1)] == [
        p.level_after for p in other.evidence_of(t)
    ]
    rows = events(conn, "evidence_id")
    assert [(e["source"], e["excerpt"]) for e in rows] == [
        ("stated", "said they get t-tests"),
        ("observed", "ran a Welch t-test unaided"),
    ]


@pytest.mark.parametrize("over", [{"note": f"uses {IBAN}"}, {"concept": IBAN}])
def test_a_scanned_note_or_name_writes_nothing(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs, over: dict[str, Any]
) -> None:
    stats_domain(kn)
    report = runs.apply(add_evidence(**over))
    assert rejected_ops(report) == [(0, "add_evidence")]
    assert count(conn, "concepts") == count(conn, "concept_evidence") == 0


def test_the_same_piece_twice_in_one_session_is_deduped(kn: Knowledge, runs: Runs) -> None:
    stats_domain(kn)
    report = runs.apply(add_evidence(), add_evidence(note="  Ran a t-test  unaided "))
    assert len(kn.evidence_of(1)) == 1
    assert (report.counts["evidence_added"], report.counts["deduped"]) == (1, 1)
    again = runs.apply(add_evidence())  # another session: real repeated evidence
    assert len(kn.evidence_of(1)) == 2
    assert again.counts["evidence_added"] == 1
    other = runs.apply(add_evidence(), add_evidence(independence="hinted"))
    assert other.counts["evidence_added"] == 2  # a different piece is no duplicate


# --- resolve_misconception ---


def wrong_belief(kn: Knowledge, concept_id: int, note: str = WRONG) -> int:
    return kn.add_evidence(
        concept_id, "misconception", None, note=note, writer="consolidator", provenance=OBSERVED
    ).id


def test_resolve_clears_every_equal_open_misconception(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs
) -> None:
    p = kn.find_or_add_concept("p-value", stats_domain(kn), provenance=STATED).id
    first, second = wrong_belief(kn, p), wrong_belief(kn, p)
    other = wrong_belief(kn, p, "smaller p means bigger effect")
    level = kn.concept(p).level
    report = runs.apply(resolve(" P-VALUE = p(h0 true) "))
    assert report.rejected == []
    view = kn.concept_view(p)
    assert [m.id for m in view.misconceptions] == [other]
    assert kn.concept(p).level == level
    ended = [e for e in events(conn, "evidence_id") if e["action"] == "ended"]
    assert [(e["evidence_id"], e["reason"], e["run_id"]) for e in ended] == [
        (first, "resolved", 1),
        (second, "resolved", 1),
    ]
    assert report.counts["resolved"] == 1
    assert report.changed == [Changed(Action.RESOLVED, f"c{p}", WRONG)]
    assert f'resolved: c{p} "{WRONG}"' in report.render()


def test_resolve_reaches_into_a_merged_concept(kn: Knowledge, runs: Runs) -> None:
    domain = stats_domain(kn)
    old = kn.find_or_add_concept("p-statistic", domain, provenance=STATED).id
    piece = wrong_belief(kn, old)
    head = kn.find_or_add_concept("p-value", domain, provenance=STATED).id
    kn.merge(old, head, provenance=STATED)
    assert runs.apply(resolve()).rejected == []
    assert kn.concept_view(head).misconceptions == ()
    assert kn.evidence_of(old)[0].id == piece


@pytest.mark.parametrize("case", ["no match", "twice", "retracted", "said", "concept", "domain"])
def test_a_resolve_without_an_open_misconception_is_rejected(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs, case: str
) -> None:
    p = kn.find_or_add_concept("p-value", stats_domain(kn), provenance=STATED).id
    changes = [resolve()]
    if case == "no match":
        wrong_belief(kn, p, "something else")
    elif case == "twice":
        wrong_belief(kn, p)
        changes = [resolve(), resolve()]
    elif case == "retracted":
        kn.retract_evidence(wrong_belief(kn, p), "wrong", provenance=STATED)
    elif case == "said":
        kn.add_evidence(p, "said", "heard_of", note=WRONG, writer="consolidator", provenance=STATED)
    elif case == "concept":
        wrong_belief(kn, p)
        changes = [resolve(concept="null hypothesis")]
    else:
        wrong_belief(kn, p)
        changes = [resolve(domain="physics")]
    concepts = count(conn, "concepts")
    report = runs.apply(*changes)
    assert rejected_ops(report) == [(len(changes) - 1, "resolve_misconception")]
    assert count(conn, "concepts") == concepts
    assert report.counts["resolved"] == (1 if case == "twice" else 0)


# --- relate ---


def test_relate_creates_evidence_less_concepts(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs
) -> None:
    stats_domain(kn)
    report = runs.apply(relate(), relate(frm="T-Test"))
    assert report.rejected == []
    t, sd = kn.concept(1), kn.concept(2)
    assert (t.name, sd.name, t.level, sd.level) == ("t-test", "standard deviation", None, None)
    relation = kn.relation(1)
    assert (relation.from_id, relation.to_id, relation.kind) == (t.id, sd.id, "requires")
    assert (relation.source, relation.run_id, relation.session_id) == ("model", 1, 1)
    [event] = events(conn, "relation_id")
    assert event["source"] == "observed"
    assert count(conn, "concept_relations") == 1
    c = report.counts
    assert (c["concepts_added"], c["relations_added"]) == (2, 1)
    stated = runs.apply(relate(to="mean", source="stated"))
    assert [e["source"] for e in events(conn, "relation_id")][-1] == "stated"
    assert stated.counts["relations_added"] == 1


def test_relate_across_domains(kn: Knowledge, runs: Runs) -> None:
    stats_domain(kn)
    r = kn.find_or_add_domain("r", provenance=STATED).id
    assert runs.apply(relate(to="vectors", to_domain="r")).rejected == []
    assert kn.concept(kn.relation(1).to_id).domain_id == r
    report = runs.apply(relate(to="lists", to_domain="python"))
    assert rejected_ops(report) == [(0, "relate")]


@pytest.mark.parametrize("case", ["alias self", "new self", "fourth", "reverse"])
def test_a_refused_relate_leaves_no_concepts(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs, case: str
) -> None:
    domain = stats_domain(kn)
    kn.find_or_add_concept("welch t-test", domain, aliases=["welch test"], provenance=STATED)
    changes = {
        "alias self": [relate("welch t-test", "welch test")],
        "new self": [relate("brand new", "Brand  New")],
        "fourth": [relate(to="a"), relate(to="b"), relate(to="c"), relate(to="fourth new")],
        "reverse": [relate("mean", "variance"), relate("variance", "mean")],
    }[case]
    report = runs.apply(*changes)
    assert rejected_ops(report) == [(len(changes) - 1, "relate")]
    assert "not yet supported" not in report.rejected[0].reason
    names = {r["name"] for r in conn.execute("SELECT name FROM concepts")}
    assert "brand new" not in names
    assert "fourth new" not in names


# --- add_fact with a domain ---


def test_a_learning_fact_takes_a_domain(kn: Knowledge, mem: Memory, runs: Runs) -> None:
    domain = stats_domain(kn)
    report = runs.apply(learning_fact(domain="statistics"))
    assert report.rejected == []
    [(fact, _)] = list(mem.facts())
    assert fact.domain_id == domain


@pytest.mark.parametrize(
    "change",
    [
        learning_fact(domain="physics"),
        learning_fact(category="preference", key=None, domain="statistics"),
    ],
)
def test_a_bad_domain_on_a_fact_is_rejected(
    kn: Knowledge, mem: Memory, runs: Runs, change: dict[str, Any]
) -> None:
    stats_domain(kn)
    report = runs.apply(change)
    assert rejected_ops(report) == [(0, "add_fact")]
    assert "domain" in report.rejected[0].reason
    assert "unknown field" not in report.rejected[0].reason
    assert list(mem.facts()) == []


def test_dedupe_stays_within_one_domain(kn: Knowledge, mem: Memory, runs: Runs) -> None:
    stats = stats_domain(kn)
    physics = kn.find_or_add_domain("physics", provenance=STATED).id
    mem.add_fact(
        "wants proofs",
        Category.LEARNING,
        provenance=OBSERVED,
        confidence=0.4,
        key="learning.depth",
        domain_id=stats,
    )
    mem.add_fact("prefers diagrams", Category.LEARNING, provenance=STATED, confidence=0.9)
    report = runs.apply(
        learning_fact(domain="statistics"),
        learning_fact(domain="physics"),
        learning_fact("prefers diagrams", key=None, domain="statistics"),
    )
    assert (report.counts["deduped"], report.counts["facts_added"]) == (1, 2)
    facts = {(f.text, f.domain_id): f for f, _ in mem.facts()}
    assert ("wants proofs", physics) in facts
    assert ("prefers diagrams", stats) in facts
    assert ("prefers diagrams", None) in facts


# --- names that differ only by a hyphen (2026-12-09, run r70's duplicate) ---


def test_evidence_on_a_dashed_name_goes_to_the_held_concept(
    conn: sqlite3.Connection, kn: Knowledge, runs: Runs
) -> None:
    held = kn.find_or_add_concept("t test", stats_domain(kn), provenance=STATED).id
    concepts = count(conn, "concepts")
    report = runs.apply(add_evidence("T-Test"))
    assert report.rejected == []
    assert report.counts["concepts_added"] == 0
    assert count(conn, "concepts") == concepts
    assert [p.concept_id for p in kn.tree_evidence(held)] == [held]


def test_a_resolve_on_a_dashed_name_finds_the_held_concept(kn: Knowledge, runs: Runs) -> None:
    p = kn.find_or_add_concept("p value", stats_domain(kn), provenance=STATED).id
    wrong_belief(kn, p)
    report = runs.apply(resolve(concept="p-value"))
    assert report.rejected == []
    assert report.counts["resolved"] == 1
    assert kn.concept_view(p).misconceptions == ()
