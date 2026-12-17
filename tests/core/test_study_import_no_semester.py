"""Study files without a semester (study import cycle 7): any row but an exam may have a null
semester. Such a file gets a project episode only when it holds a `project` row; a file of
study sessions (lessons, exercises) gets evidence alone, and grows between imports. Example
user only."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import new_uuid
from memjoin.core.knowledge import Knowledge
from memjoin.core.levels import TAUGHT_NOTE
from memjoin.core.memory import EpisodeKind, Memory, Provenance, Source
from memjoin.core.revert import Reverter
from memjoin.core.study_import import (
    Calendar,
    Imported,
    Plan,
    plan_file,
    review,
    write_plan,
)

NOW = datetime(2026, 12, 6, 9, tzinfo=UTC)
CLOCK = FixedClock(NOW)
STATED = Provenance(Source.STATED)
NO_SEMESTER = "no semester and no project rows"


def row(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "v": 1,
        "kind": "lesson",
        "semester": None,
        "course": "Thesis study",
        "lesson": "Session 2026-11-05",
        "domain": "ai engineering",
        "topic": "guardrails",
        "date": "2026-11-05",
        "date_from": "owner",
        "what": "read about guarantees outside the model",
        "help": None,
        "basis": "word",
        "source": "laptop study session 2026-11-05",
        "outcome": None,
    }
    base.update(changes)
    return base


def exercise(**changes: Any) -> dict[str, Any]:
    base = {"kind": "exercise", "help": "alone", "outcome": "done", "basis": "work"}
    return row(**{**base, **changes})


def project(**changes: Any) -> dict[str, Any]:
    base = {"kind": "project", "help": "alone", "outcome": "done", "basis": "work"}
    return row(**{**base, **changes})


def text(*rows: dict[str, Any]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def plan(*rows: dict[str, Any]) -> Plan:
    return plan_file(text(*rows))


def write(
    conn: sqlite3.Connection, *rows: dict[str, Any], ongoing: bool = False, **kw: Any
) -> Imported:
    return write_plan(conn, plan(*rows), clock=CLOCK, calendar=None, ongoing=ongoing, **kw)


THESIS = (
    row(),
    row(topic="model proposals", lesson="Session 2026-11-12", date="2026-11-12", what="b"),
    row(topic="audit logs", lesson="Session 2026-11-19", date="2026-11-19", what="c"),
    exercise(topic="policy checks", date="2026-11-20", what="wrote a rule checker"),
)


# --- the plan --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["lesson", "exercise", "handin", "project"])
def test_any_row_but_an_exam_may_have_no_semester(kind: str) -> None:
    r = row() if kind == "lesson" else exercise(kind=kind)
    p = plan(r)
    assert (p.course, p.semester, p.rejected) == ("Thesis study", None, ())
    assert len(p.pieces) == 1
    assert p.has_project is (kind == "project")


def test_a_semester_less_lesson_keeps_the_taught_mark() -> None:
    [piece] = plan(row()).pieces
    assert (piece.kind, piece.level, piece.note) == (
        "shown",
        "heard_of",
        f"{TAUGHT_NOTE}; Thesis study Session 2026-11-05",
    )


def test_an_exam_still_needs_a_semester() -> None:
    exam = row(kind="exam", topic=None, what="passed")
    assert [r.rule for r in plan(exam).rejected] == ["semester"]


def test_a_semester_and_none_are_two_courses() -> None:
    p = plan(row(), row(semester=1, what="b"), project(course="Other", what="c"))
    assert [(r.line, r.rule) for r in p.rejected] == [(2, "other_course"), (3, "other_course")]
    assert p.has_project is False  # a rejected project row never counts


def test_the_default_plan_has_no_project() -> None:
    assert Plan(None, None, (), (), ()).has_project is False


# --- records ---------------------------------------------------------------------------------


def test_a_study_log_gets_evidence_alone(conn: sqlite3.Connection) -> None:
    result = write(conn, *THESIS)
    assert result.review.records.held == NO_SEMESTER
    assert (result.evidence, result.episodes, result.facts) == (4, 0, 0)
    assert result.run_id is not None
    stats = json.loads(
        conn.execute(
            "SELECT stats FROM consolidation_runs WHERE id = ?", (result.run_id,)
        ).fetchone()[0]
    )
    assert (stats["episodes"], stats["facts"], stats["exams_held"], stats["records_refused"]) == (
        0,
        0,
        0,
        0,
    )
    assert conn.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0


def test_no_semester_is_never_outside_one(conn: sqlite3.Connection) -> None:
    checked = review(conn, plan(*THESIS), now=NOW, calendar=Calendar({}))
    assert [f.reason for f in checked.flags] == []


def test_a_project_row_makes_a_project_episode(conn: sqlite3.Connection) -> None:
    """Dated from every row to write: the lesson months before the project row sets the start."""
    result = write(
        conn,
        row(date="2026-06-01", lesson="Session 2026-06-01"),
        project(topic="rule engine", date="2026-09-10", what="built it"),
    )
    found = conn.execute("SELECT kind, title, valid_from, valid_to FROM episodes").fetchall()
    assert [tuple(r) for r in found] == [("project", "Thesis study", "2026-06-01", "2026-09-11")]
    assert result.episodes == 1


def test_a_project_ending_lately_hints_at_ongoing(conn: sqlite3.Connection) -> None:
    near = review(conn, plan(project(date="2026-11-20")), now=NOW, calendar=None)
    assert near.records.note == "ends 2026-11-21; use --ongoing if it continues"
    far = review(conn, plan(project(date="2026-10-01")), now=NOW, calendar=None)
    assert far.records.note is None  # 30 days or more ago
    ongoing = review(conn, plan(project(date="2026-11-20")), now=NOW, calendar=None, ongoing=True)
    assert ongoing.records.note is None


def test_a_grown_file_reuses_its_held_project(conn: sqlite3.Connection) -> None:
    first = (project(date="2026-09-10"),)
    write(conn, *first)
    result = write(conn, *first, row(date="2026-11-30", lesson="Session 2026-11-30"))
    assert result.episodes == 0
    assert result.review.records.course is not None
    assert result.review.records.course.episode_id == 1
    found = conn.execute("SELECT valid_to FROM episodes").fetchall()
    assert [r[0] for r in found] == ["2026-09-11"]  # never extended


@pytest.mark.parametrize("has_project", [False, True])
def test_the_flags(conn: sqlite3.Connection, has_project: bool) -> None:
    rows = (*THESIS, project(topic="x", what="p")) if has_project else THESIS
    program = Memory(conn, CLOCK).add_episode(EpisodeKind.EDUCATION, "SE", provenance=STATED).id
    with pytest.raises(InvalidOperation, match="--program"):
        write(conn, *rows, program=program)
    with pytest.raises(InvalidOperation, match="--program"):
        write(conn, *rows, program=999)  # the file is checked before the id
    if has_project:
        assert write(conn, *rows, ongoing=True).episodes == 1
    else:
        with pytest.raises(InvalidOperation, match="--ongoing is for a project file"):
            write(conn, *rows, ongoing=True)
        assert conn.execute("SELECT count(*) FROM consolidation_runs").fetchone()[0] == 0


# --- a file that grows -----------------------------------------------------------------------


def test_a_grown_file_writes_only_its_new_rows(conn: sqlite3.Connection) -> None:
    write(conn, *THESIS)
    more = (
        row(topic="red teaming", lesson="Session 2026-11-26", date="2026-11-26", what="d"),
        exercise(topic="policy checks", date="2026-11-27", what="extended the checker",
                 aliases=["rule checks"], keywords=["deny list"]),
    )  # fmt: skip
    result = write(conn, *THESIS, *more)
    assert (result.evidence, result.concepts, result.names_added) == (2, 1, 2)
    assert write(conn, *THESIS, *more).run_id is None  # nothing new: no run


@pytest.mark.parametrize("later_first", [True, False])
def test_the_runs_of_a_grown_file_revert_later_first(
    conn: sqlite3.Connection, tmp_path: Path, later_first: bool
) -> None:
    kn = Knowledge(conn, CLOCK)
    first = write(conn, *THESIS)
    second = write(
        conn,
        *THESIS,
        exercise(topic="policy checks", date="2026-11-27", what="again", aliases=["rule checks"]),
    )
    assert first.run_id is not None
    assert second.run_id is not None
    conn.commit()
    reverter = Reverter(conn, CLOCK, tmp_path)
    domain = kn.domain_named("ai engineering")
    assert domain is not None
    checks = kn.find_concept("policy checks", domain.id)
    assert checks is not None
    if later_first:
        reverter.revert(second.run_id)
        assert kn.concept(checks.id).aliases == ()  # only the later run's names went
        reverter.revert(first.run_id)
    else:
        with pytest.raises(InvalidOperation):
            reverter.revert(first.run_id)  # the later run's evidence hangs on its concepts


def test_a_session_near_a_row_still_leaves_it_out(conn: sqlite3.Connection) -> None:
    kn = Knowledge(conn, CLOCK)
    d = kn.find_or_add_domain("ai engineering", provenance=STATED).id
    c = kn.find_or_add_concept("guardrails", d, provenance=STATED).id
    session = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) "
        "VALUES (?, ?, 'claude-code', '/w', '2026-11-06T10:00:00Z')",
        (new_uuid(), new_uuid()),
    ).lastrowid
    kn.add_evidence(
        c, "shown", "understands", note="explained it", writer="consolidator",
        provenance=Provenance(Source.OBSERVED, session_id=session),
    )  # fmt: skip
    checked = review(conn, plan(*THESIS), now=NOW, calendar=None)
    assert [(f.line, f.reason) for f in checked.flags] == [(1, "near_session")]
