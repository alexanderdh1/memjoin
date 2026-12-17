"""`fix` on concepts, evidence and relations (slice 4 cycle 14; design chunk 3 "Corrections by
the user"): a level the user states is `said` evidence; a misread piece is retracted or
replaced; a wrong prerequisite is retracted. Nothing is deleted."""

import sqlite3
from datetime import UTC, datetime

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.knowledge import Knowledge
from memjoin.core.knowledge_fix import (
    correct_evidence,
    retract_evidence,
    retract_relation,
    state_level,
)
from memjoin.core.memory import Provenance, Source
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
STATED = Provenance(Source.STATED)
OBSERVED = Provenance(Source.OBSERVED)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(NOW)


@pytest.fixture
def kn(conn: sqlite3.Connection, clock: FixedClock) -> Knowledge:
    return Knowledge(conn, clock)


@pytest.fixture
def stats(kn: Knowledge) -> int:
    return kn.find_or_add_domain("statistics", provenance=STATED).id


@pytest.fixture
def session(conn: sqlite3.Connection) -> int:
    s = Sessions(conn, FixedClock(NOW)).start(
        "a", cwd="/x", transcript_src=None, source=StartSource.STARTUP
    )
    return s.id


def concept(kn: Knowledge, name: str, domain: int, *levels: str) -> int:
    c = kn.find_or_add_concept(name, domain, provenance=STATED).id
    for level in levels:
        piece(kn, c, level)
    return c


def piece(kn: Knowledge, concept_id: int, level: str, kind: str = "shown") -> int:
    return kn.add_evidence(
        concept_id, kind, level, note=f"{kind} {level}", writer="consolidator", provenance=OBSERVED
    ).id


# --- a level the user states (c12 correct) ---


def test_upward_is_said_evidence(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int, session: int
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    result = state_level(conn, clock, t, " Can_Apply ", "uses it weekly now", session_id=session)
    new = kn.tree_evidence(t)[-1]
    assert result.text == f"c{t} t-test: said can_apply (v{new.id}) · level understands → can_apply"
    assert result.refs == (f"c{t}", f"v{new.id}")
    assert (new.kind, new.level, new.writer, new.note) == (
        "said",
        "can_apply",
        "main",  # the main session wrote it (whole-system item 4)
        "uses it weekly now",
    )
    assert new.session_id == session
    assert kn.concept_view(t).basis == "said"
    event = conn.execute(
        "SELECT source, session_id FROM record_events WHERE evidence_id = ?", (new.id,)
    ).fetchone()
    assert tuple(event) == ("stated", session)


def test_downward_applies_at_once(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    t = concept(kn, "t-test", stats, "can_apply", "can_apply")
    result = state_level(conn, clock, t, "heard_of", "forgot it", session_id=None)
    assert kn.concept(t).level == "heard_of"
    assert result.text.endswith("· level can_apply → heard_of")


@pytest.mark.parametrize("level", ["unknown", "can_explain"])
def test_level_boundaries_on_a_fresh_concept(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int, level: str
) -> None:
    c = concept(kn, "pca", stats)
    result = state_level(conn, clock, c, level, "said so", session_id=None)
    assert kn.concept(c).level == level
    assert result.text.endswith(f"· level no level → {level}")


def test_same_level_changes_only_confidence(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    before = kn.concept(t)
    result = state_level(conn, clock, t, "understands", "yes, that's right", session_id=None)
    after = kn.concept(t)
    assert len(kn.tree_evidence(t)) == 2
    assert after.level == "understands"
    assert kn.concept_view(t).basis == "shown"  # the shown piece still sets the basis
    assert after.confidence != before.confidence
    assert result.text.endswith("· level understands unchanged")


@pytest.mark.parametrize(
    ("level", "reason", "message"),
    [
        ("expert", "said so", "level"),
        ("understands", "  ", "reason"),
        ("understands", "x" * 201, "at most 200"),
    ],
)
def test_bad_input_writes_nothing(
    conn: sqlite3.Connection,
    kn: Knowledge,
    clock: FixedClock,
    stats: int,
    level: str,
    reason: str,
    message: str | None,
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    before = conn.total_changes
    with pytest.raises(InvalidOperation, match=message):
        state_level(conn, clock, t, level, reason, session_id=None)
    assert conn.total_changes == before


def test_merged_or_retracted_concepts_are_refused(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    head = concept(kn, "t-test", stats, "understands")
    old = concept(kn, "student test", stats, "understands")
    kn.merge(old, head, provenance=STATED)
    with pytest.raises(InvalidOperation, match=f"merged into c{head}"):
        state_level(conn, clock, old, "can_apply", "said so", session_id=None)
    gone = concept(kn, "anova", stats)
    kn.retract_concept(gone, "never true", provenance=STATED)
    with pytest.raises(InvalidOperation, match="retracted"):
        state_level(conn, clock, gone, "can_apply", "said so", session_id=None)
    with pytest.raises(RecordNotFound):
        state_level(conn, clock, 999, "can_apply", "said so", session_id=None)


# --- a misread piece (v41) ---


def test_retract_a_piece(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    wrong = piece(kn, t, "can_apply")
    result = retract_evidence(conn, clock, wrong, "misread", session_id=None)
    assert result.text == f"retracted v{wrong} · c{t} level can_apply → understands"
    assert result.refs == (f"v{wrong}", f"c{t}")
    with pytest.raises(InvalidOperation, match="retracted"):
        retract_evidence(conn, clock, wrong, "misread", session_id=None)


def test_retract_the_only_piece_leaves_no_level(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    c = concept(kn, "pca", stats)
    only = piece(kn, c, "understands")
    result = retract_evidence(conn, clock, only, "misread", session_id=None)
    assert kn.concept(c).level is None
    assert result.text.endswith("level understands → no level")


def test_retract_a_resolved_misconception(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    m = kn.add_evidence(
        t, "misconception", None, note="wrong belief", writer="consolidator", provenance=OBSERVED
    ).id
    kn.resolve_misconception(m, provenance=STATED)
    retract_evidence(conn, clock, m, "never thought that", session_id=None)
    assert kn.tree_evidence(t)[-1].record_status == "retracted"


def test_retract_a_piece_of_a_merged_concept_names_the_head(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    head = concept(kn, "t-test", stats, "understands")
    old = concept(kn, "student test", stats)
    wrong = piece(kn, old, "can_apply")
    kn.merge(old, head, provenance=STATED)
    result = retract_evidence(conn, clock, wrong, "misread", session_id=None)
    assert f"· c{head} level" in result.text


def test_correct_a_piece(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int, session: int
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    wrong = piece(kn, t, "can_apply")
    result = correct_evidence(
        conn, clock, wrong, "heard_of", "only asked about it", session_id=session
    )
    new = kn.tree_evidence(t)[-1]
    assert result.text == (
        f"corrected v{wrong} → v{new.id} (said heard_of) · c{t} level can_apply → "
        f"{kn.concept(t).level}"
    )
    assert result.refs == (f"v{wrong}", f"v{new.id}", f"c{t}")
    assert (new.kind, new.level, new.writer) == ("said", "heard_of", "main")
    reason = conn.execute(
        "SELECT reason FROM record_events WHERE evidence_id = ? AND action = 'retracted'",
        (wrong,),
    ).fetchone()[0]
    assert reason == f"only asked about it · replaced by v{new.id}"


def test_correcting_an_old_piece_keeps_its_place(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    """Error review 4.1 (owner 2026-11-04): the replacement counts where the old piece stood,
    so later evidence still stands; correcting the newest piece still changes the level."""
    t = concept(kn, "t-test", stats)
    old = piece(kn, t, "can_apply")
    later = piece(kn, t, "can_explain")
    result = correct_evidence(conn, clock, old, "understands", "misread", session_id=None)
    new = kn.tree_evidence(t)[-1]
    assert new.takes_place_of == old
    assert result.text.endswith(f"c{t} level can_explain unchanged")
    assert kn.concept(t).level == "can_explain"
    correct_evidence(conn, clock, later, "understands", "misread too", session_id=None)
    assert kn.concept(t).level == "understands"


def test_correct_on_a_merged_concept_goes_to_the_head(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    head = concept(kn, "t-test", stats, "understands")
    old = concept(kn, "student test", stats)
    wrong = piece(kn, old, "can_apply")
    kn.merge(old, head, provenance=STATED)
    correct_evidence(conn, clock, wrong, "heard_of", "misread", session_id=None)
    assert kn.evidence_of(head)[-1].level == "heard_of"


def test_correct_is_one_transaction(
    conn: sqlite3.Connection,
    kn: Knowledge,
    clock: FixedClock,
    stats: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    wrong = piece(kn, t, "can_apply")

    def boom(*args: object, **kwargs: object) -> None:
        raise InvalidOperation("forced")

    monkeypatch.setattr(Knowledge, "retract_evidence", boom)
    with pytest.raises(InvalidOperation, match="forced"):
        correct_evidence(conn, clock, wrong, "heard_of", "misread", session_id=None)
    monkeypatch.undo()
    assert kn.tree_evidence(t)[-1].id == wrong  # no new piece
    assert kn.tree_evidence(t)[-1].record_status == "current"


@pytest.mark.parametrize("length", [199, 200])
def test_correct_keeps_a_full_length_reason(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int, length: int
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    wrong = piece(kn, t, "can_apply")
    why = "r" * length
    result = correct_evidence(conn, clock, wrong, "heard_of", why, session_id=None)
    new = kn.tree_evidence(t)[-1]
    assert new.note == why
    retracted = conn.execute(
        "SELECT reason FROM record_events WHERE evidence_id = ? AND action = 'retracted'",
        (wrong,),
    ).fetchone()[0]
    assert len(retracted) <= 200
    assert retracted.endswith(f" · replaced by v{new.id}")
    assert result.refs[1] == f"v{new.id}"
    with pytest.raises(InvalidOperation, match="at most 200"):
        correct_evidence(conn, clock, new.id, "heard_of", "r" * 201, session_id=None)


def test_correct_refusals(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    m = kn.add_evidence(
        t, "misconception", None, note="wrong belief", writer="consolidator", provenance=OBSERVED
    ).id
    before = conn.total_changes
    with pytest.raises(InvalidOperation, match="misconception"):
        correct_evidence(conn, clock, m, "heard_of", "misread", session_id=None)
    with pytest.raises(InvalidOperation, match="level"):
        correct_evidence(conn, clock, m - 1, "expert", "misread", session_id=None)
    assert conn.total_changes == before
    with pytest.raises(RecordNotFound):
        correct_evidence(conn, clock, 999, "heard_of", "misread", session_id=None)


# --- a wrong prerequisite (l7) ---


def test_retract_a_relation(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    sd = concept(kn, "std dev", stats, "heard_of")
    t = concept(kn, "t-test", stats, "can_apply")
    rel = kn.relate(t, "requires", sd, source="model", provenance=STATED).id
    assert kn.concept_view(t).gaps
    result = retract_relation(conn, clock, rel, "not needed", session_id=None)
    assert result.text == f"retracted l{rel} (t-test requires std dev)"
    assert result.refs == (f"l{rel}",)
    assert not kn.concept_view(t).gaps
    with pytest.raises(InvalidOperation, match="retracted"):
        retract_relation(conn, clock, rel, "not needed", session_id=None)
    with pytest.raises(RecordNotFound):
        retract_relation(conn, clock, 999, "not needed", session_id=None)


def test_retract_a_relation_whose_end_was_merged(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int
) -> None:
    sd = concept(kn, "std dev", stats)
    old = concept(kn, "standard deviation", stats)
    t = concept(kn, "t-test", stats)
    rel = kn.relate(t, "requires", old, source="model", provenance=STATED).id
    kn.merge(old, sd, provenance=STATED)
    result = retract_relation(conn, clock, rel, "not needed", session_id=None)
    assert result.text == f"retracted l{rel} (t-test requires std dev)"  # read on the heads


def test_a_caller_writes_the_evidence_under_its_name(
    conn: sqlite3.Connection, kn: Knowledge, clock: FixedClock, stats: int, session: int
) -> None:
    t = concept(kn, "t-test", stats, "understands")
    state_level(conn, clock, t, "can_apply", "said so", session_id=session, caller="tasks-app")
    assert kn.tree_evidence(t)[-1].writer == "tasks-app"
    state_level(conn, clock, t, "can_explain", "said so", session_id=session)
    assert kn.tree_evidence(t)[-1].writer == "main"
