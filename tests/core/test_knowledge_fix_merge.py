"""`fix c5 merge c9`: the user says c5 duplicates c9 (2026-12-09, the owner: "add the merge
command"). `Knowledge.merge` does the work; this checks the order of refusals, their words, and
the answer. Example user only."""

import sqlite3
from datetime import UTC, datetime

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation
from memjoin.core.knowledge import Knowledge
from memjoin.core.knowledge_fix import merge_concepts
from memjoin.core.memory import Provenance, Source
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 12, 9, 12, tzinfo=UTC)
STATED = Provenance(Source.STATED)
OBSERVED = Provenance(Source.OBSERVED)
NOT_A_CONCEPT = "text: the concept it duplicates, like c12"


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(NOW)


@pytest.fixture
def kn(conn: sqlite3.Connection, clock: FixedClock) -> Knowledge:
    return Knowledge(conn, clock)


@pytest.fixture
def design(kn: Knowledge) -> int:
    return kn.find_or_add_domain("software design", provenance=STATED).id


@pytest.fixture
def session(conn: sqlite3.Connection) -> int:
    return (
        Sessions(conn, FixedClock(NOW))
        .start("m", cwd="/x", transcript_src=None, source=StartSource.STARTUP)
        .id
    )


def concept(kn: Knowledge, name: str, domain: int, *levels: str) -> int:
    c = kn.find_or_add_concept(name, domain, provenance=STATED).id
    for level in levels:
        piece(kn, c, level)
    return c


def piece(kn: Knowledge, concept_id: int, level: str) -> int:
    return kn.add_evidence(
        concept_id,
        "shown",
        level,
        note=f"shown {level}",
        writer="consolidator",
        provenance=OBSERVED,
    ).id


def counts(conn: sqlite3.Connection) -> tuple[int, int, int]:
    one = conn.execute(
        "SELECT (SELECT count(*) FROM concepts), (SELECT count(*) FROM record_events), "
        "(SELECT count(*) FROM concepts WHERE record_status = 'current')"
    ).fetchone()
    return one[0], one[1], one[2]


def merge(conn: sqlite3.Connection, clock: FixedClock, old: int, into: str) -> str:
    return merge_concepts(conn, clock, old, into, session_id=None).text


# --- the merge ---


def test_merge(
    conn: sqlite3.Connection, clock: FixedClock, kn: Knowledge, design: int, session: int
) -> None:
    old = concept(kn, "open-closed principle", design, "can_apply")
    dropped = piece(kn, old, "can_explain")
    kn.retract_evidence(dropped, "misread", provenance=STATED)
    head = concept(kn, "ocp", design, "heard_of")
    before_old = kn.concept(old)
    last_event = conn.execute("SELECT max(id) FROM record_events").fetchone()[0]
    done = merge_concepts(conn, clock, old, f"c{head}", session_id=session)
    assert done.text == (
        f"merged c{old} open-closed principle into c{head} ocp · level heard_of → can_apply"
    )
    assert done.refs == (f"c{old}", f"c{head}")
    after_old = kn.concept(old)
    assert (after_old.record_status, after_old.corrected_by) == ("corrected", head)
    assert (after_old.level, after_old.confidence) == (before_old.level, before_old.confidence)
    events = conn.execute(
        "SELECT concept_id, action, reason, source, session_id, run_id FROM record_events "
        "WHERE id > ?",
        (last_event,),
    ).fetchall()
    assert [tuple(e) for e in events] == [(old, "corrected", "duplicate", "stated", session, None)]
    assert {p.concept_id for p in kn.tree_evidence(head)} == {old, head}
    assert kn.concept(head).level == "can_apply"  # the retracted can_explain doesn't count


@pytest.mark.parametrize(
    ("old_levels", "head_levels", "change"),
    [
        (("understands",), ("understands",), "level understands unchanged"),
        (("can_apply",), (), "level no level → can_apply"),
        ((), (), "level no level unchanged"),
    ],
)
def test_the_level_change(
    conn: sqlite3.Connection,
    clock: FixedClock,
    kn: Knowledge,
    design: int,
    old_levels: tuple[str, ...],
    head_levels: tuple[str, ...],
    change: str,
) -> None:
    old, head = concept(kn, "lsp", design, *old_levels), concept(kn, "liskov", design, *head_levels)
    assert merge(conn, clock, old, f"c{head}").endswith(f" · {change}")


def test_across_domains(conn: sqlite3.Connection, clock: FixedClock, kn: Knowledge) -> None:
    a = kn.find_or_add_domain("software design", provenance=STATED).id
    b = kn.find_or_add_domain("software architecture", provenance=STATED).id
    old, head = concept(kn, "solid", a, "heard_of"), concept(kn, "solid principles", b, "heard_of")
    text = merge(conn, clock, old, f" c{head} ")
    assert text == f"merged c{old} solid into c{head} solid principles · level heard_of unchanged"
    assert kn.concept(head).domain_id == b


def test_a_caller_is_stored(conn: sqlite3.Connection, clock: FixedClock, kn: Knowledge) -> None:
    d = kn.find_or_add_domain("software design", provenance=STATED).id
    old, head = concept(kn, "dip", d), concept(kn, "dependency inversion", d)
    merge_concepts(conn, clock, old, f"c{head}", session_id=None, caller="tasks")
    caller = conn.execute(
        "SELECT caller FROM record_events WHERE concept_id = ? ORDER BY id DESC", (old,)
    ).fetchone()[0]
    assert caller == "tasks"


# --- refusals, in order; each writes nothing ---


@pytest.mark.parametrize(
    "into",
    ["", "c", "9", "C9", "c09", "c-9", "c9 c10", "c" + "9" * 400, "f9", "v9", "r9", "e9", "t9"],
)
def test_into_must_be_a_concept_id(
    conn: sqlite3.Connection, clock: FixedClock, kn: Knowledge, design: int, into: str
) -> None:
    old = concept(kn, "srp", design)
    before = counts(conn)
    with pytest.raises(InvalidOperation, match=NOT_A_CONCEPT):
        merge(conn, clock, old, into)
    assert counts(conn) == before


def test_refusal_order(
    conn: sqlite3.Connection, clock: FixedClock, kn: Knowledge, design: int
) -> None:
    live, other = concept(kn, "isp", design), concept(kn, "interfaces", design)
    gone = concept(kn, "fat interface", design)
    kn.retract_concept(gone, "never true", provenance=STATED)
    merged, head = concept(kn, "role interface", design), concept(kn, "segregation", design)
    kn.merge(merged, head, provenance=STATED)
    before = counts(conn)
    cases = [
        (live, f"c{live}", "a concept can't be merged into itself"),
        (live, "f1", NOT_A_CONCEPT),  # the text is read first
        (999, f"c{live}", "c999 not found"),
        (merged, f"c{other}", f"c{merged} is merged into c{head} already"),
        (gone, f"c{merged}", f"c{gone} is retracted"),  # the old side first
        (live, "c999", "c999 not found"),
        (live, f"c{merged}", f"c{merged} is merged into c{head}; use that id"),
        (live, f"c{gone}", f"c{gone} is retracted"),
    ]
    for old, into, message in cases:
        with pytest.raises(InvalidOperation) as raised:
            merge(conn, clock, old, into)
        assert str(raised.value) == message
    assert counts(conn) == before
