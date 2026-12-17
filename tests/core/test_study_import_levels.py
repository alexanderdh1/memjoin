"""The study import's dry run, part two: the levels the import would give, and close names for
new concepts (cycle 2b). Example user only. The oracle writes the targets for real, at the same
`now`, and compares; the literal levels pin the rules themselves."""

import json
import sqlite3
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.ids import new_uuid
from memjoin.core.knowledge import Knowledge, happened_at
from memjoin.core.levels import Evidence
from memjoin.core.memory import Provenance, Source
from memjoin.core.study_import import (
    LevelChange,
    Review,
    import_said_at,
    plan_file,
    review,
)

NOW = datetime(2026, 12, 3, 9, tzinfo=UTC)
STATED = Provenance(Source.STATED)


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, FixedClock(NOW))


def row(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "v": 1,
        "kind": "exercise",
        "semester": 2,
        "course": "Statistics",
        "lesson": "L03",
        "domain": "statistics",
        "topic": "t-test",
        "date": "2025-09-15",
        "date_from": "file",
        "what": "solved exercises 1 to 3",
        "help": "alone",
        "basis": "work",
        "source": "sem2: statistics/L03/exercise1.R",
        "outcome": "done",
    }
    base.update(changes)
    return base


def lesson(**changes: Any) -> dict[str, Any]:
    return row(kind="lesson", help=None, outcome=None, what="lecture", **changes)


def run(conn: sqlite3.Connection, *rows: dict[str, Any], now: datetime = NOW) -> Review:
    plan = plan_file("".join(json.dumps(r) + "\n" for r in rows))
    assert plan.rejected == ()
    return review(conn, plan, now=now, calendar=None)


def concept(
    kn: Knowledge, name: str, dom: str = "statistics", aliases: tuple[str, ...] = ()
) -> int:
    d = kn.find_or_add_domain(dom, provenance=STATED).id
    return kn.find_or_add_concept(name, d, aliases=aliases, provenance=STATED).id


def session(conn: sqlite3.Connection, started_at: str) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) "
        "VALUES (?, ?, 'claude-code', '/w', ?)",
        (new_uuid(), new_uuid(), started_at),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def held(
    kn: Knowledge, c: int, level: str, *, kind: str = "shown", sid: int | None = None, **kw: Any
) -> int:
    provenance = Provenance(Source.OBSERVED, session_id=sid)
    note = kw.pop("note", f"held {level}")
    return kn.add_evidence(
        c, kind, level, note=note, writer="consolidator", provenance=provenance, **kw
    ).id


def write_for_real(kn: Knowledge, result: Review) -> None:
    """The oracle: each target written as the import will write it (cycle 4), at the same now."""
    for t in result.targets:
        p = t.piece
        assert t.concept_id is not None
        kn.add_evidence(
            t.concept_id,
            p.kind,
            p.level,
            note=p.note,
            writer="importer",
            independence=p.independence,
            happened_on=p.happened_on,
            provenance=Provenance(p.source, excerpt=p.excerpt),
        )


def changes(result: Review) -> list[tuple[str, str | None, str | None]]:
    return [(c.name, c.before, c.after) for c in result.level_changes]


# --- the said_at text ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("on", "now"),
    [
        ("2025-03-14", NOW),
        ("2025-03", NOW),
        ("2026-12-03", NOW),  # today before 12:00Z: capped at now
        ("2026-12-03", datetime(2026, 12, 3, 9, 30, 15, 987654, tzinfo=UTC)),  # sub-seconds
        ("2026-12-04", NOW),  # tomorrow: capped too
    ],
)
def test_the_said_at_text_is_the_stored_one(
    conn: sqlite3.Connection, on: str, now: datetime
) -> None:
    kn = Knowledge(conn, FixedClock(now))
    c = concept(kn, "t-test")
    kn.add_evidence(
        c, "shown", "can_apply", note="n", writer="importer", happened_on=on, provenance=STATED
    )
    assert kn.simulate(c, ()).last_evidence_at == import_said_at(on, now)  # text, not parsed


def test_happened_at_is_noon_utc_of_the_first_day() -> None:
    assert happened_at("2025-03-14") == datetime(2025, 3, 14, 12, tzinfo=UTC)
    assert happened_at("2025-03") == datetime(2025, 3, 1, 12, tzinfo=UTC)
    assert happened_at("0001-01") == datetime(1, 1, 1, 12, tzinfo=UTC)
    for bad in ("2025-13", "", "2025-02-30"):
        with pytest.raises(ValueError, match="not a"):
            happened_at(bad)


def test_a_stored_dated_piece_counts_from_happened_at(kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    for on in ("2025-03-14", "2025-04"):
        held(kn, c, "understands", happened_on=on, note=on)
    assert sorted(e.when for e in kn.tree_evidence(c)) == [
        happened_at("2025-03-14"),
        happened_at("2025-04"),
    ]


# --- simulate --------------------------------------------------------------------------------


def test_simulate_without_extras_is_the_cached_state(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    a, b, m = concept(kn, "t-test"), concept(kn, "anova"), concept(kn, "students t")
    held(kn, a, "can_apply", sid=session(conn, "2025-09-15T10:00:00Z"))
    gone = held(kn, a, "heard_of", kind="said", note="said once")
    kn.retract_evidence(gone, "wrong", provenance=STATED)
    held(kn, b, "heard_of", note="TAUGHT; Statistics L01", happened_on="2025-09-01")
    held(kn, m, "understands", happened_on="2025-10-01")
    kn.merge(m, a, provenance=STATED)
    for c in (a, b):
        cached = kn.concept(c)
        state = kn.simulate(c, ())
        assert (state.level, state.confidence) == (cached.level, cached.confidence)


def test_simulate_numbers_the_extras_itself(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    first = held(kn, c, "can_apply", happened_on="2025-03-14")
    at = import_said_at("2025-03-14", NOW)
    # a caller's id of the stored piece changes nothing: the extra still sorts after it
    lower = Evidence(first, "shown", "understands", "unaided", at, True)
    assert kn.simulate(c, [lower]).level == "can_apply"  # one contrary shown piece: no drop
    assert kn.simulate(c, [lower, lower]).level == "understands"  # two in a row drop it


def test_simulate_writes_nothing(conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path) -> None:
    c = concept(kn, "t-test")
    conn.commit()
    before = conn.total_changes
    extra = Evidence(1, "shown", "can_apply", "unaided", import_said_at("2025-03", NOW), True)
    kn.simulate(c, [extra])
    assert (conn.total_changes, conn.in_transaction) == (before, False)
    ro = sqlite3.connect(f"file:{(tmp_path / 'memory.db').as_posix()}?mode=ro", uri=True)
    ro.row_factory = sqlite3.Row
    try:
        assert Knowledge(ro, FixedClock(NOW)).simulate(c, [extra]).level == "can_apply"
        result = run(ro, row(), row(topic="anova"))
    finally:
        ro.close()
    assert changes(result) == [("t-test", None, "can_apply")]


# --- level changes on held concepts ----------------------------------------------------------


def test_an_old_import_raises_a_later_session_level(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    """The coordinator's case: the imported piece replays before the session's."""
    c = concept(kn, "t-test")
    held(kn, c, "understands", sid=session(conn, "2026-11-10T10:00:00Z"))
    result = run(conn, row(semester=1, date="2025-03"))
    assert changes(result) == [("t-test", "understands", "can_apply")]
    write_for_real(kn, result)
    assert kn.concept(c).level == "can_apply"


@pytest.mark.parametrize(
    ("dates", "after"), [(("2025-03", "2025-04"), "understands"), (("2025-03",), None)]
)
def test_two_lower_imports_drop_a_level(
    conn: sqlite3.Connection, kn: Knowledge, dates: tuple[str, ...], after: str | None
) -> None:
    c = concept(kn, "t-test")
    held(kn, c, "can_apply", sid=session(conn, "2025-01-01T10:00:00Z"))
    rows = [row(date=d, outcome="partly", what=f"part {d}") for d in dates]
    result = run(conn, *rows)
    assert changes(result) == ([("t-test", "can_apply", after)] if after else [])
    write_for_real(kn, result)
    assert kn.concept(c).level == (after or "can_apply")


def test_a_lesson_on_a_known_concept_changes_nothing(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    c = concept(kn, "t-test")
    held(kn, c, "can_apply", sid=session(conn, "2025-01-01T10:00:00Z"))
    # two lessons: without the taught mark, two lower shown pieces in a row would drop it
    assert run(conn, lesson(), lesson(lesson="L04", date="2025-09-22")).level_changes == ()


def test_a_concept_with_no_evidence_gets_its_first_level(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    c = concept(kn, "t-test")
    result = run(conn, row())
    assert result.level_changes == (LevelChange(c, "statistics", "t-test", None, "can_apply"),)


def test_a_flagged_out_row_is_not_simulated(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    held(kn, c, "can_apply", happened_on="2025-01-10", note="old")
    for on in ("2025-03", "2025-04"):  # two lower pieces, already imported: no drop again
        kn.add_evidence(
            c,
            "shown",
            "understands",
            note="part",
            writer="importer",
            happened_on=on,
            provenance=STATED,
        )
    level = kn.concept(c).level
    rows = [row(date=d, outcome="partly", what="part") for d in ("2025-03", "2025-04")]
    result = run(conn, *rows)
    assert [f.reason for f in result.flags] == ["duplicate", "duplicate"]
    assert result.level_changes == ()
    assert kn.concept(c).level == level


def test_pieces_reaching_one_head_by_alias_count_in_file_order(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    c = concept(kn, "t-test", aliases=("students t",))
    held(kn, c, "can_apply", sid=session(conn, "2024-01-01T10:00:00Z"))
    rows = [
        row(topic="students t", date="2025-03-14", outcome="partly", what="a"),
        row(topic="t-test", date="2025-03-14", outcome="partly", what="b"),  # a tie: same day
    ]
    result = run(conn, *rows)
    assert {t.concept_id for t in result.targets} == {c}
    assert changes(result) == [("t-test", "can_apply", "understands")]
    write_for_real(kn, result)
    assert kn.concept(c).level == "understands"


def test_a_tie_with_a_stored_piece_sorts_the_import_after(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    c = concept(kn, "t-test")
    held(kn, c, "understands", happened_on="2025-03-14", note="same day")
    held(kn, c, "understands", happened_on="2025-03-14", note="same day again")
    result = run(conn, row(date="2025-03-14"))
    after = kn.simulate(c, ()).level
    write_for_real(kn, result)
    assert kn.concept(c).level == next((ch.after for ch in result.level_changes), after)


def test_level_changes_are_sorted(conn: sqlite3.Connection, kn: Knowledge) -> None:
    for name, dom in (("t-test", "statistics"), ("anova", "statistics"), ("z-test", "algebra")):
        concept(kn, name, dom)
    rows = [row(topic="t-test"), row(topic="z-test", domain="algebra"), row(topic="anova")]
    result = run(conn, *rows)
    assert [(c.domain, c.name) for c in result.level_changes] == [
        ("algebra", "z-test"),
        ("statistics", "anova"),
        ("statistics", "t-test"),
    ]


# --- new concepts ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "level"),
    [
        ([lesson()], "heard_of"),
        ([row()], "can_apply"),
        ([row(help="ai")], "understands"),
        ([row(help="group")], "can_apply"),
        ([row(outcome="partly")], "understands"),
        ([lesson(), row(date="2025-09-20")], "can_apply"),
    ],
)
def test_a_new_concept_gets_the_level_of_its_rows(
    conn: sqlite3.Connection, rows: list[dict[str, Any]], level: str
) -> None:
    [new] = run(conn, *rows).new_concepts
    assert (new.domain, new.name, new.level) == ("statistics", "t-test", level)


def test_rows_of_one_new_concept_are_grouped(conn: sqlite3.Connection) -> None:
    result = run(conn, row(), row(topic="anova"), row(topic="T-Test", what="b"))
    assert [(n.name, n.lines) for n in result.new_concepts] == [
        ("t-test", (1, 3)),
        ("anova", (2,)),
    ]


def test_held_and_fully_flagged_concepts_are_not_new(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    concept(kn, "t-test")
    result = run(conn, row(), row(topic="anova", date="2027-01-01"))
    assert result.new_concepts == ()
    assert [c.name for c in result.level_changes] == ["t-test"]


def test_new_concepts_in_held_and_new_domains(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "t-test")
    result = run(conn, row(topic="anova"), row(topic="karnaugh map", domain="digital logic"))
    assert [(n.domain, n.name) for n in result.new_concepts] == [
        ("statistics", "anova"),
        ("digital logic", "karnaugh map"),
    ]


# --- close names -----------------------------------------------------------------------------


def near(result: Review, name: str) -> tuple[str, ...]:
    return next(n.near for n in result.new_concepts if n.name == name)


def test_a_held_close_name_is_shown(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "students t-test")  # written just now: the index follows by trigger
    assert near(run(conn, row(topic="t-test", domain="data")), "t-test") == (
        "statistics: students t-test",
    )


def test_the_same_name_in_another_domain_is_shown(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "t-test", dom="data science")
    assert near(run(conn, row()), "t-test") == ("data science: t-test",)


def test_a_retracted_one_is_not_shown_and_a_merged_one_gives_its_head(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    gone = concept(kn, "t-test", dom="old")
    kn.retract_concept(gone, "wrong", provenance=STATED)
    old, head = concept(kn, "t-test", dom="data"), concept(kn, "student test", dom="data")
    kn.merge(old, head, provenance=STATED)
    concept(kn, "t-test", dom="maths", aliases=("t test",))  # name and alias: one hit
    found = near(run(conn, row()), "t-test")
    assert sorted(found) == ["data: student test", "maths: t-test"]


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


@pytest.mark.parametrize(
    ("a", "b"),
    [("logic gate", "logic gates"), ("and", "nand"), ("variance", "covariance"), ("test", "tests")],
)
def test_close_names_in_the_file_point_at_each_other(
    conn: sqlite3.Connection, a: str, b: str
) -> None:
    assert _ratio(a, b) >= 0.85 or a.removesuffix("s") == b.removesuffix("s")
    result = run(conn, row(topic=a), row(topic=b, domain="other"))
    assert near(result, a) == (f"other: {b}",)
    assert near(result, b) == (f"statistics: {a}",)


@pytest.mark.parametrize(
    ("a", "b"), [("mean", "median"), ("t-test", "z-test"), ("regression", "recursion")]
)
def test_names_further_apart_are_not_close(conn: sqlite3.Connection, a: str, b: str) -> None:
    assert _ratio(a, b) < 0.85
    result = run(conn, row(topic=a, domain="x"), row(topic=b, domain="y"))
    assert near(result, a) == near(result, b) == ()


def test_at_most_three_held_ones_first(conn: sqlite3.Connection, kn: Knowledge) -> None:
    for dom in ("a", "b"):
        concept(kn, "logic gate", dom=dom)
    result = run(conn, row(topic="logic gate"), row(topic="logic gates"), row(topic="logic gatez"))
    found = near(result, "logic gate")
    assert found == ("a: logic gate", "b: logic gate", "statistics: logic gates")


def test_a_plural_needs_three_letters(conn: sqlite3.Connection) -> None:
    result = run(conn, row(topic="s"), row(topic="ss", domain="other"))
    assert near(result, "s") == near(result, "ss") == ()
