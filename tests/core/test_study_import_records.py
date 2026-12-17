"""The study import's records (cycle 5): a finished semester's course as an ended `education`
episode under a "Semester N" episode under the program episode the user names, a project file
as a `project` episode, and the exam as a fact on the course. No migration; nothing new on the
card. Example user only."""

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from memjoin.core.card import build_card
from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.recall import recall_index
from memjoin.core.revert import Reverter
from memjoin.core.review import review as review_page
from memjoin.core.sessions import QueueStatus
from memjoin.core.study_import import (
    COURSE_TITLE,
    EXAM_CONFIDENCE,
    EXAM_FACT,
    SEMESTER_TITLE,
    Calendar,
    Imported,
    Plan,
    Records,
    plan_file,
    review,
    write_plan,
)

NOW = datetime(2026, 12, 3, 9, tzinfo=UTC)
CLOCK = FixedClock(NOW)
STATED = Provenance(Source.STATED)
# semester 1 ends 2025-05-12; semester 3 ends 2026-05-18; semester 4 ends 2026-12-14
CALENDAR = Calendar(
    {
        1: (date(2025, 1, 27), 15),
        3: (date(2026, 2, 2), 15),
        4: (date(2026, 8, 31), 15),
    }
)
NO_QUEUE = QueueStatus(0, 0, None)


def row(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "v": 1,
        "kind": "exercise",
        "semester": 1,
        "course": "IDE",
        "lesson": "L02",
        "domain": "programming",
        "topic": "debugger",
        "date": "2025-02-03",
        "date_from": "file",
        "what": "solved exercise 1",
        "help": "alone",
        "basis": "work",
        "source": "sem1: ide/L02/ex1.cs",
        "outcome": "done",
    }
    base.update(changes)
    return base


def exam(on: str = "2025-06", **changes: Any) -> dict[str, Any]:
    base = {
        "kind": "exam", "topic": None, "help": None, "outcome": None, "what": "passed",
        "basis": "word", "date": on, "source": "his word",
    }  # fmt: skip
    return row(**{**base, **changes})


def project(**changes: Any) -> dict[str, Any]:
    base = {"kind": "project", "semester": None, "lesson": None, "course": "Weather station"}
    return row(**{**base, **changes})


def plan(*rows: dict[str, Any]) -> Plan:
    return plan_file("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, CLOCK)


@pytest.fixture
def program(mem: Memory) -> int:
    return mem.add_episode(EpisodeKind.EDUCATION, "BSc Biology", provenance=STATED).id


def write(
    conn: sqlite3.Connection,
    *rows: dict[str, Any],
    program: int | None = None,
    calendar: Calendar | None = CALENDAR,
    ongoing: bool = False,
    clock: FixedClock = CLOCK,
    zone: Any = None,
) -> Imported:
    return write_plan(
        conn,
        plan(*rows),
        clock=clock,
        calendar=calendar,
        program=program,
        ongoing=ongoing,
        zone=zone,
    )


def episodes(conn: sqlite3.Connection) -> list[tuple[Any, ...]]:
    return [
        tuple(r)
        for r in conn.execute(
            "SELECT id, kind, parent_id, title, valid_from, valid_to, record_status "
            "FROM episodes ORDER BY id"
        )
    ]


def facts(conn: sqlite3.Connection) -> list[tuple[Any, ...]]:
    return [
        tuple(r)
        for r in conn.execute(
            "SELECT text, category, episode_id, valid_from, confidence, record_status "
            "FROM facts ORDER BY id"
        )
    ]


def count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


# --- the policy in one place -----------------------------------------------------------------


def test_the_record_forms() -> None:
    assert SEMESTER_TITLE.format(n=1) == "Semester 1"
    assert COURSE_TITLE.format(course="IDE", n=1) == "IDE (semester 1)"
    assert EXAM_FACT.format(course="IDE") == "passed the IDE exam"
    assert EXAM_CONFIDENCE == 0.9


# --- a semester course -----------------------------------------------------------------------


def test_a_finished_course_with_its_exam(conn: sqlite3.Connection, program: int) -> None:
    result = write(conn, row(), exam("2025-06"), program=program)
    [_, semester, course] = episodes(conn)
    assert semester[1:] == (
        "education",
        program,
        "Semester 1",
        "2025-01-27",
        "2025-05-12",
        "current",
    )
    assert course[1:] == (
        "education", semester[0], "IDE (semester 1)", "2025-01-27", "2025-07-01", "current"
    )  # fmt: skip
    assert facts(conn) == [
        ("passed the IDE exam", "other", course[0], "2025-06-01", 0.9, "current")
    ]
    assert (result.episodes, result.facts, result.evidence) == (2, 1, 1)
    assert result.run_id is not None
    stats = json.loads(
        conn.execute(
            "SELECT stats FROM consolidation_runs WHERE id = ?", (result.run_id,)
        ).fetchone()[0]
    )
    assert (stats["episodes"], stats["facts"], stats["exams_held"], stats["records_refused"]) == (
        2,
        1,
        0,
        0,
    )
    source = conn.execute(
        "SELECT source, excerpt, run_id FROM record_events WHERE fact_id IS NOT NULL"
    ).fetchone()
    assert tuple(source) == ("stated", "his word", result.run_id)


def test_without_an_exam_the_course_ends_with_the_semester(
    conn: sqlite3.Connection, program: int
) -> None:
    write(conn, row(), program=program)
    assert episodes(conn)[2][5] == "2025-05-12"
    assert facts(conn) == []


def test_a_day_dated_exam_ends_the_course_the_next_day(
    conn: sqlite3.Connection, program: int
) -> None:
    write(conn, row(), exam("2025-06-20"), program=program)
    assert episodes(conn)[2][5] == "2025-06-21"
    assert facts(conn)[0][3] == "2025-06-20"


def test_two_exams_make_one_fact_at_the_last(conn: sqlite3.Connection, program: int) -> None:
    write(conn, row(), exam("2025-06"), exam("2025-08", source="re-exam"), program=program)
    assert [f[3] for f in facts(conn)] == ["2025-08-01"]
    assert episodes(conn)[2][5] == "2025-09-01"


def test_a_second_course_reuses_the_semester(conn: sqlite3.Connection, program: int) -> None:
    write(conn, row(), program=program)
    result = write(conn, row(course="OOP", topic="classes"), program=program)
    assert result.episodes == 1
    assert [(e[0], e[2], e[3]) for e in episodes(conn)][1:] == [
        (2, program, "Semester 1"),
        (3, 2, "IDE (semester 1)"),
        (4, 2, "OOP (semester 1)"),
    ]
    semester_events = conn.execute(
        "SELECT action FROM record_events WHERE episode_id = 2 ORDER BY id"
    ).fetchall()
    assert [r[0] for r in semester_events] == ["created", "ended"]  # nothing since


def test_a_held_title_matches_without_case_and_ended(
    conn: sqlite3.Connection, mem: Memory, program: int
) -> None:
    semester = mem.add_episode(
        EpisodeKind.EDUCATION, "semester 1", provenance=STATED, parent_id=program,
        valid_from=date(2025, 1, 27),
    ).id  # fmt: skip
    mem.end(RecordKind.EPISODE, semester, provenance=STATED, at=date(2025, 6, 1))
    result = write(conn, row(), program=program)
    assert result.episodes == 1  # only the course
    assert episodes(conn)[2][2] == semester


def test_a_retracted_or_elsewhere_title_is_not_reused(
    conn: sqlite3.Connection, mem: Memory, program: int
) -> None:
    gone = mem.add_episode(
        EpisodeKind.EDUCATION, "Semester 1", provenance=STATED, parent_id=program
    ).id
    mem.retract(RecordKind.EPISODE, gone, provenance=STATED, reason="wrong")
    elsewhere = mem.add_episode(EpisodeKind.EDUCATION, "IDE (semester 1)", provenance=STATED).id
    p = plan(row())
    checked = review(conn, p, now=NOW, calendar=CALENDAR, program=program)
    assert checked.records.semester is not None
    assert checked.records.semester.episode_id is None
    assert checked.records.course is not None
    assert checked.records.course.elsewhere == (elsewhere,)
    assert write_plan(conn, p, clock=CLOCK, calendar=CALENDAR, program=program).episodes == 2


def test_the_same_file_twice(conn: sqlite3.Connection, program: int) -> None:
    write(conn, row(), exam(), program=program)
    before = episodes(conn), facts(conn), count(conn, "record_events")
    result = write(conn, row(), exam(), program=program)
    assert result.run_id is None
    assert (episodes(conn), facts(conn), count(conn, "record_events")) == before


def test_an_exam_added_later_is_a_run_of_its_own(conn: sqlite3.Connection, program: int) -> None:
    write(conn, row(), program=program)
    result = write(conn, row(), exam("2025-05"), program=program)
    assert (result.evidence, result.episodes, result.facts) == (0, 0, 1)
    assert result.run_id is not None
    # the course was ended before the exam was known: it is left as it is
    assert episodes(conn)[2][5] == "2025-05-12"
    assert facts(conn)[0][3] == "2025-05-01"


def test_a_later_exam_never_redates_the_fact(conn: sqlite3.Connection, program: int) -> None:
    write(conn, row(), exam("2025-06"), program=program)
    result = write(conn, row(), exam("2025-06"), exam("2025-08", source="re"), program=program)
    assert result.run_id is None
    assert [f[3] for f in facts(conn)] == ["2025-06-01"]


# --- when the records are held -----------------------------------------------------------------


def test_a_semester_not_over_records_nothing(conn: sqlite3.Connection, program: int) -> None:
    result = write(
        conn, row(semester=4, date="2026-09-07"), exam("2026-12", semester=4), program=program
    )
    assert result.review.records.held == "course not over"
    assert (result.episodes, result.facts, result.evidence) == (0, 0, 1)
    assert len(episodes(conn)) == 1
    assert result.review.records.exams_held == 1


@pytest.mark.parametrize(("on", "over"), [("2026-12-02", True), ("2026-12-03", False)])
def test_the_course_is_over_once_its_end_has_come(
    conn: sqlite3.Connection, program: int, on: str, over: bool
) -> None:
    """Semester 3 ended in May; the exam decides. The end is exclusive: an exam yesterday ends
    the course today (over), one today ends it tomorrow (not over: it would be on the card)."""
    result = write(conn, row(semester=3, date="2026-02-09"), exam(on, semester=3), program=program)
    assert (result.review.records.held is None) is over
    assert result.episodes == (2 if over else 0)


def test_today_is_the_users_day(conn: sqlite3.Connection, program: int) -> None:
    late = FixedClock(datetime(2026, 12, 2, 23, 30, tzinfo=UTC))  # 2026-12-03 in Copenhagen
    rows = (row(semester=3, date="2026-02-09"), exam("2026-12-02", semester=3))
    utc = review(conn, plan(*rows), now=late.now(), calendar=CALENDAR, program=program, zone=UTC)
    assert utc.records.held == "course not over"
    cph = review(
        conn, plan(*rows), now=late.now(), calendar=CALENDAR, program=program,
        zone=ZoneInfo("Europe/Copenhagen"),
    )  # fmt: skip
    assert cph.records.held is None


def test_an_exam_in_the_future_is_no_fact(conn: sqlite3.Connection, program: int) -> None:
    result = write(conn, row(), exam("2025-06"), exam("2027-01", source="later"), program=program)
    assert [f[3] for f in facts(conn)] == ["2025-06-01"]
    assert result.review.records.exams_held == 1
    only_future = write(
        conn, row(course="OOP", topic="classes"), exam("2027-01", course="OOP"), program=program
    )
    assert only_future.facts == 0
    assert only_future.episodes == 1  # the course ends with its semester


@pytest.mark.parametrize(
    ("calendar", "use_program", "held"),
    [
        (None, True, "no calendar"),
        (CALENDAR, False, "no program (--program eN)"),
        (Calendar({}), True, "semester 1 not in the calendar"),
    ],
)
def test_held_without_what_records_need(
    conn: sqlite3.Connection, program: int, calendar: Calendar | None, use_program: bool, held: str
) -> None:
    result = write(conn, row(), exam(), program=program if use_program else None, calendar=calendar)
    assert result.review.records.held == held
    assert (result.episodes, result.facts, result.evidence) == (0, 0, 1)
    assert result.review.records.exams_held == 1


def test_a_refused_title_holds_every_record(conn: sqlite3.Connection, program: int) -> None:
    secret = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
    result = write(conn, row(course=f"IDE {secret}"), exam(course=f"IDE {secret}"), program=program)
    assert result.review.records.held == "refused by the write scan"
    assert (result.episodes, result.facts, result.evidence) == (0, 0, 1)
    assert len(episodes(conn)) == 1  # no empty Semester left behind
    assert secret not in json.dumps([str(result.review.records)])


def test_the_longest_title_fits_and_semesters_are_bounded(
    conn: sqlite3.Connection, program: int
) -> None:
    long = "c" * 100
    calendar = Calendar({20: (date(2024, 1, 1), 15)})
    result = write(
        conn, row(course=long, semester=20, date="2024-01-08"), program=program, calendar=calendar
    )
    assert result.episodes == 2
    assert plan(row(semester=21)).rejected[0].rule == "semester"


# --- the program -----------------------------------------------------------------------------


@pytest.mark.parametrize("state", ["project", "retracted", "missing", "sensitive"])
def test_a_program_that_cant_hold_semesters(
    conn: sqlite3.Connection, mem: Memory, state: str
) -> None:
    if state == "missing":
        program = 999
    else:
        kind = EpisodeKind.PROJECT if state == "project" else EpisodeKind.EDUCATION
        program = mem.add_episode(
            kind, "BSc Biology", provenance=STATED, sensitive=state == "sensitive"
        ).id
        if state == "retracted":
            mem.retract(RecordKind.EPISODE, program, provenance=STATED, reason="wrong")
    before = count(conn, "record_events")
    with pytest.raises(InvalidOperation):
        write(conn, row(), program=program)
    assert count(conn, "record_events") == before


def test_an_ended_program_may_hold_semesters(conn: sqlite3.Connection, mem: Memory) -> None:
    program = mem.add_episode(
        EpisodeKind.EDUCATION, "Old degree", provenance=STATED, valid_from=date(2020, 1, 1)
    ).id
    mem.end(RecordKind.EPISODE, program, provenance=STATED, at=date(2024, 1, 1))
    assert write(conn, row(), program=program).episodes == 2


def test_flags_for_the_other_kind_of_file_are_refused(
    conn: sqlite3.Connection, program: int
) -> None:
    with pytest.raises(InvalidOperation, match="--program"):
        write(conn, project(), program=program)
    with pytest.raises(InvalidOperation, match="--ongoing"):
        write(conn, row(), program=program, ongoing=True)
    assert count(conn, "consolidation_runs") == 0


# --- a project file --------------------------------------------------------------------------


def test_a_project_is_ended_by_default(conn: sqlite3.Connection, mem: Memory) -> None:
    card = build_card(mem, cwd=None, queue=NO_QUEUE)
    result = write(
        conn,
        project(date="2025-03-10"),
        project(date="2025-04", topic="sensors", what="b"),
        project(date="2025-09-01", topic="mqtt", what="c", source="password: hunter2xyz"),
        calendar=None,
    )
    assert episodes(conn) == [
        (1, "project", None, "Weather station", "2025-03-10", "2025-05-01", "current")
    ]
    assert result.episodes == 1
    assert build_card(mem, cwd=None, queue=NO_QUEUE) == card


def test_an_ongoing_project_counts_on_the_card(conn: sqlite3.Connection, mem: Memory) -> None:
    write(conn, project(), calendar=None, ongoing=True)
    assert episodes(conn)[0][5] is None
    assert "+1 other projects" in build_card(mem, cwd=None, queue=NO_QUEUE).text


def test_a_project_worked_on_today_is_not_over(conn: sqlite3.Connection) -> None:
    result = write(conn, project(date="2026-12-03"), calendar=None)
    assert result.review.records.held == "project not over"
    assert (result.episodes, result.evidence) == (0, 1)
    assert (
        write(conn, project(date="2026-12-03", what="x"), calendar=None, ongoing=True).episodes == 1
    )


def test_a_held_project_is_kept_as_it_is(conn: sqlite3.Connection, mem: Memory) -> None:
    held = mem.add_episode(EpisodeKind.PROJECT, "weather station", provenance=STATED).id
    nested = mem.add_episode(
        EpisodeKind.PROJECT, "Weather station", provenance=STATED, parent_id=held
    ).id
    result = write(conn, project(), calendar=None)
    assert result.episodes == 0
    assert result.review.records.course is not None
    assert result.review.records.course.episode_id == held
    assert result.review.records.course.elsewhere == (nested,)
    assert episodes(conn)[0][5] is None  # never ended by the file


def test_an_exam_in_a_project_file_is_rejected(conn: sqlite3.Connection) -> None:
    """The plan takes a semester-less row only as a project row, so no project gets a fact."""
    result = write(conn, project(), exam(semester=None, course="Weather station"), calendar=None)
    assert [(r.line, r.rule) for r in result.review.plan.rejected] == [(2, "semester")]
    assert facts(conn) == []


# --- what the user sees, and undoing it ------------------------------------------------------


def test_the_card_is_unchanged_and_recall_finds_the_exam(
    conn: sqlite3.Connection, mem: Memory, program: int
) -> None:
    card = build_card(mem, cwd=None, queue=NO_QUEUE)
    write(conn, row(), exam(), program=program)
    assert build_card(mem, cwd=None, queue=NO_QUEUE) == card
    found = recall_index(conn, CLOCK, None, query="IDE exam")
    assert any(ref.startswith("f") for ref in found.refs)


def test_the_dry_run_predicts_the_write(conn: sqlite3.Connection, program: int) -> None:
    p = plan(row(), exam())
    before = count(conn, "record_events")
    checked = review(conn, p, now=NOW, calendar=CALENDAR, program=program)
    assert count(conn, "record_events") == before
    assert isinstance(checked.records, Records)
    result = write_plan(conn, p, clock=CLOCK, calendar=CALENDAR, program=program)
    assert result.review.records == checked.records
    assert checked.records.semester is not None
    assert checked.records.course is not None
    assert checked.records.exam is not None
    assert (checked.records.semester.valid_to, checked.records.course.valid_to) == (
        date(2025, 5, 12),
        date(2025, 7, 1),
    )
    assert checked.records.exam.on == date(2025, 6, 1)


def test_a_run_of_records_alone(conn: sqlite3.Connection, program: int) -> None:
    write(conn, row())  # evidence only: no program yet
    result = write(conn, row(), program=program)
    assert (result.evidence, result.episodes) == (0, 2)
    assert result.run_id is not None


def test_a_revert_retracts_the_records(
    conn: sqlite3.Connection, mem: Memory, program: int, tmp_path: Path
) -> None:
    result = write(conn, row(), exam(), program=program)
    assert result.run_id is not None
    conn.commit()
    Reverter(conn, CLOCK, tmp_path).revert(result.run_id)
    assert [e[6] for e in episodes(conn)] == ["current", "retracted", "retracted"]
    assert [f[5] for f in facts(conn)] == ["retracted"]
    assert mem.episode(program).period.valid_to is None


def test_a_semester_another_run_uses_blocks_its_revert(
    conn: sqlite3.Connection, program: int, tmp_path: Path
) -> None:
    first = write(conn, row(), program=program)
    second = write(conn, row(course="OOP", topic="classes"), program=program)
    assert first.run_id is not None
    assert second.run_id is not None
    conn.commit()
    reverter = Reverter(conn, CLOCK, tmp_path)
    with pytest.raises(InvalidOperation, match="e2"):
        reverter.revert(first.run_id)
    reverter.revert(second.run_id)
    reverter.revert(first.run_id)
    assert [e[6] for e in episodes(conn)] == ["current", "retracted", "retracted", "retracted"]


def test_a_fact_added_to_the_course_since_blocks_the_revert(
    conn: sqlite3.Connection, mem: Memory, program: int, tmp_path: Path
) -> None:
    result = write(conn, row(), program=program)
    mem.add_fact(
        "liked the debugger labs", Category.OTHER, provenance=STATED, confidence=0.9, episode_id=3
    )
    assert result.run_id is not None
    conn.commit()
    with pytest.raises(InvalidOperation):
        Reverter(conn, CLOCK, tmp_path).revert(result.run_id)


def test_an_empty_file_with_a_program(conn: sqlite3.Connection, program: int) -> None:
    result = write(conn, row(kind="lecture"), program=program)
    assert result.review.records.held == "no valid rows"
    assert result.run_id is None


def test_the_review_page_raises_nothing_to_fix(
    conn: sqlite3.Connection, mem: Memory, program: int
) -> None:
    write(conn, row(), exam(), program=program)
    for section in review_page(conn, CLOCK, UTC):
        if not section.title.startswith("runs"):
            assert not any(
                "passed the IDE exam" in line or "semester 1" in line.lower()
                for line in section.lines
            ), section
