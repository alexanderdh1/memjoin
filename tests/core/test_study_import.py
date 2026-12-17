"""The study import's plan: a course file's rows read, checked and mapped (cycle 1 of 6).

Rows are invented for the example user's "Statistics" course; nothing here is real data.
"""

import json
from dataclasses import fields
from typing import Any

import pytest

from memjoin.core.levels import TAUGHT_NOTE
from memjoin.core.memory import Source
from memjoin.core.study_import import (
    REQUIRED_FIELDS,
    RULES,
    Exam,
    Piece,
    Plan,
    Rejected,
    plan_file,
)

DROP = object()  # a field left out of the row


def exercise(**changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "v": 1,
        "kind": "exercise",
        "semester": 2,
        "course": "Statistics",
        "lesson": "L03",
        "domain": "statistics",
        "topic": "t-test",
        "aliases": ["student's t-test"],
        "keywords": ["compare two groups", "hypothesis test"],
        "date": "2025-09-15",
        "date_from": "file",
        "what": "solved exercises 1 to 3: two-sample t-test in R",
        "help": "alone",
        "basis": "work",
        "source": "sem2: statistics/L03/exercise1.R",
        "outcome": "done",
    }
    return _changed(row, changes)


def lesson(**changes: Any) -> dict[str, Any]:
    base = exercise(kind="lesson", help=None, basis="word", what="followed the lesson")
    del base["outcome"]
    return _changed(base, changes)


def exam(**changes: Any) -> dict[str, Any]:
    base = lesson(kind="exam", topic=None, lesson=None, what="passed the exam", aliases=[])
    base["keywords"] = []
    base["source"] = "owner: told in the collection session"
    return _changed(base, changes)


def _changed(row: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    for key, value in changes.items():
        if value is DROP:
            row.pop(key, None)
        else:
            row[key] = value
    return row


def text(*rows: dict[str, Any] | str) -> str:
    return "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows)


def plan(*rows: dict[str, Any] | str) -> Plan:
    return plan_file(text(*rows))


def one_piece(row: dict[str, Any]) -> Piece:
    result = plan(row)
    assert result.rejected == ()
    [piece] = result.pieces
    return piece


def rule_of(row: dict[str, Any] | str) -> str:
    result = plan(row)
    assert result.pieces == ()
    assert result.exams == ()
    [rejected] = result.rejected
    assert rejected.line == 1
    return rejected.rule


# --- mapping ------------------------------------------------------------------------------


def test_a_lesson_gives_the_taught_mark() -> None:
    piece = one_piece(lesson())
    assert piece == Piece(
        line=1,
        domain="statistics",
        concept="t-test",
        aliases=("student's t-test",),
        keywords="compare two groups, hypothesis test",
        kind="shown",
        level="heard_of",
        independence="unaided",
        source=Source.STATED,
        note=f"{TAUGHT_NOTE}; Statistics L03",
        happened_on="2025-09-15",
        excerpt="sem2: statistics/L03/exercise1.R",
    )
    assert "followed" not in piece.note  # `what` is only checked on a lesson


def test_a_lesson_without_a_label_names_only_the_course() -> None:
    assert one_piece(lesson(lesson=None)).note == f"{TAUGHT_NOTE}; Statistics"


def test_a_lesson_on_a_file_is_observed_but_still_only_a_first_mark() -> None:
    piece = one_piece(lesson(basis="work"))
    assert (piece.kind, piece.level, piece.source) == ("shown", "heard_of", Source.OBSERVED)


@pytest.mark.parametrize(
    ("kind", "basis", "outcome", "expected"),
    [
        ("exercise", "work", "done", ("shown", "can_apply", Source.OBSERVED)),
        ("exercise", "work", "partly", ("shown", "understands", Source.OBSERVED)),
        ("handin", "word", "done", ("said", "can_apply", Source.STATED)),
        ("project", "work", "partly", ("shown", "understands", Source.OBSERVED)),
        ("project", "word", "partly", ("said", "understands", Source.STATED)),
    ],
)
def test_work_maps_by_basis_and_outcome(
    kind: str, basis: str, outcome: str, expected: tuple[str, str, Source]
) -> None:
    row = exercise(kind=kind, basis=basis, outcome=outcome, what="wrote the login check")
    piece = one_piece(row)
    assert (piece.kind, piece.level, piece.source) == expected
    assert piece.note == "wrote the login check"


@pytest.mark.parametrize("outcome", ["done", "partly"])
@pytest.mark.parametrize(
    ("help_", "independence"),
    [("alone", "unaided"), ("group", "hinted"), ("unknown", "hinted"), ("ai", "ai_written")],
)
def test_help_gives_the_independence(outcome: str, help_: str, independence: str) -> None:
    piece = one_piece(exercise(help=help_, outcome=outcome))
    assert piece.independence == independence
    assert piece.level == ("can_apply" if outcome == "done" else "understands")


def test_a_personal_project_has_no_semester() -> None:
    result = plan(exercise(kind="project", semester=None, course="Plot App", lesson=None))
    assert (result.course, result.semester) == ("Plot App", None)
    assert len(result.pieces) == 1


def test_a_semester_project_keeps_its_semester() -> None:
    assert plan(exercise(kind="project")).semester == 2


@pytest.mark.parametrize(("basis", "source"), [("word", Source.STATED), ("work", Source.OBSERVED)])
def test_an_exam_is_no_piece(basis: str, source: Source) -> None:
    result = plan(exam(basis=basis, date="2025-06"))
    assert result.pieces == ()
    assert result.exams == (
        Exam(
            line=1,
            happened_on="2025-06",
            note="passed the exam",
            excerpt="owner: told in the collection session",
            source=source,
        ),
    )
    assert (result.course, result.semester) == ("Statistics", 2)


def test_names_are_normalised() -> None:
    row = exercise(
        domain="  Statistics ",
        topic="T-Test",
        aliases=["Student's T-Test", "t-test", "student's  t-test", "ÉCOLE"],
    )
    piece = one_piece(row)
    assert (piece.domain, piece.concept) == ("statistics", "t-test")
    assert piece.aliases == ("student's t-test", "école")


def test_an_alias_equal_to_the_topic_leaves_none() -> None:
    assert one_piece(exercise(aliases=["T-TEST"])).aliases == ()


@pytest.mark.parametrize(
    ("keywords", "expected"),
    [(["a b", "c"], "a b, c"), ([], None), (DROP, None), (None, None)],
)
def test_keywords_are_joined(keywords: object, expected: str | None) -> None:
    assert one_piece(exercise(keywords=keywords)).keywords == expected


def test_absent_or_null_aliases_are_none() -> None:
    assert one_piece(exercise(aliases=DROP)).aliases == ()
    assert one_piece(exercise(aliases=None)).aliases == ()


def test_what_is_stripped_and_course_too() -> None:
    piece = one_piece(exercise(what="  did it  ", course=" Statistics "))
    assert piece.note == "did it"
    assert plan(exercise(course=" Statistics ")).course == "Statistics"


# --- the file -------------------------------------------------------------------------------


def test_lines_blank_lines_crlf_bom_and_no_final_newline() -> None:
    body = (
        "﻿"
        + json.dumps(exercise())
        + "\r\n\r\n   \n"
        + json.dumps(exercise(topic="anova"))
        + "\n"
        + json.dumps(exercise(topic="chi-square"))
    )
    result = plan_file(body)
    assert result.rejected == ()
    assert [(p.line, p.concept) for p in result.pieces] == [
        (1, "t-test"),
        (4, "anova"),
        (5, "chi-square"),
    ]


def test_a_line_separator_inside_a_string_is_not_a_line_break() -> None:
    raw = json.dumps(exercise(what="part one\u2028part two\u0085end"), ensure_ascii=False)
    assert "\u2028" in raw
    assert "\u0085" in raw
    body = text(raw, exercise(topic="anova"))
    result = plan_file(body)
    assert result.rejected == ()
    assert [p.line for p in result.pieces] == [1, 2]


@pytest.mark.parametrize("body", ["", "\n\n", "  \n\t\n"])
def test_an_empty_file_plans_nothing(body: str) -> None:
    assert plan_file(body) == Plan(None, None, (), (), ())


def test_pieces_keep_the_file_order() -> None:
    topics = ["t-test", "anova", "regression"]
    assert [p.concept for p in plan(*(exercise(topic=t) for t in topics)).pieces] == topics


@pytest.mark.parametrize(
    "other",
    [
        exercise(course="Programming"),
        exercise(course="statistics"),
        exercise(semester=3),
    ],
)
def test_another_course_is_rejected(other: dict[str, Any]) -> None:
    result = plan(exercise(), other, exercise(topic="anova"))
    assert result.rejected == (Rejected(2, "other_course"),)
    assert [p.line for p in result.pieces] == [1, 3]
    assert (result.course, result.semester) == ("Statistics", 2)


def test_a_project_without_a_semester_is_another_course_than_one_with() -> None:
    project = exercise(kind="project", semester=None, lesson=None)
    result = plan(project, exercise(kind="project", lesson=None))
    assert result.rejected == (Rejected(2, "other_course"),)
    assert result.semester is None


@pytest.mark.parametrize(
    "first",
    ["not json", exercise(semester=0), exercise(date="2025-13")],
)
def test_only_a_valid_row_sets_the_course(first: dict[str, Any] | str) -> None:
    result = plan(first, exercise(course="Programming", semester=1))
    assert (result.course, result.semester) == ("Programming", 1)
    assert [r.line for r in result.rejected] == [1]


# --- rejected rows --------------------------------------------------------------------------


@pytest.mark.parametrize("field", sorted(REQUIRED_FIELDS))
def test_a_missing_field_is_rejected(field: str) -> None:
    assert rule_of(exercise(**{field: DROP})) == "missing_field"


ALIAS_81 = "a" * 81


@pytest.mark.parametrize(
    ("row", "rule"),
    [
        ("not json", "not_json"),
        ("[1, 2]", "not_json"),
        ('"a string"', "not_json"),
        ('{"v": ' + "9" * 5000 + "}", "not_json"),  # past Python's int digit limit
        ("[" * 100_000, "not_json"),  # nested past the recursion limit
        (exercise(v=2), "version"),
        (exercise(v=True), "version"),
        (exercise(v=1.0), "version"),
        (exercise(v="1"), "version"),
        (exercise(extra="x"), "unknown_field"),
        (exam(outcome="done"), "outcome"),
        (exercise(kind="lecture"), "kind"),
        (exercise(kind=None), "kind"),
        (exercise(kind=["exercise"]), "kind"),
        (exercise(date_from=["file"]), "date_from"),
        (exercise(outcome=["done"]), "outcome"),
        (exercise(help={"alone": 1}), "help"),
        (exercise(basis=["work"]), "basis"),
        (exercise(semester=0), "semester"),
        (exercise(semester=True), "semester"),
        (exercise(semester=1.0), "semester"),
        (exercise(semester="1"), "semester"),
        (exercise(semester=21), "semester"),
        (exam(semester=None), "semester"),  # a semester-less row may be anything but an exam
        (exercise(course=""), "course"),
        (exercise(course="   "), "course"),
        (exercise(course=7), "course"),
        (exercise(course="c" * 101), "course"),
        (exercise(lesson=""), "lesson"),
        (exercise(lesson="L" * 41), "lesson"),
        (exercise(lesson=3), "lesson"),
        (exercise(domain=""), "domain"),
        (exercise(domain=5), "domain"),
        (exercise(domain="d" * 61), "domain"),
        (exercise(domain=None), "domain"),
        (exercise(topic="  "), "topic"),
        (exercise(topic=5), "topic"),
        (exercise(topic="t" * 81), "topic"),
        (lesson(topic=None), "topic"),
        (exercise(topic=None), "topic"),
        (exam(topic="t-test"), "topic"),
        (exercise(aliases="t test"), "aliases"),
        (exercise(aliases=[3]), "aliases"),
        (exercise(aliases=["  "]), "aliases"),
        (exercise(aliases=[ALIAS_81]), "aliases"),
        (exercise(keywords="a, b"), "keywords"),
        (exercise(keywords=[3]), "keywords"),
        (exercise(keywords=[" "]), "keywords"),
        (exercise(keywords=["a, b"]), "keywords"),
        (exercise(keywords=[f"k{i}" for i in range(16)]), "keywords"),
        (exercise(keywords=["k" * 149, "k" * 150]), "keywords"),  # 301 joined
        (exercise(date="2025-02-30"), "date"),
        (exercise(date="2025-13"), "date"),
        (exercise(date="2025-1"), "date"),
        (exercise(date=20250915), "date"),
        (exercise(date=None), "date"),
        (exercise(date_from="memory"), "date_from"),
        (exercise(date_from=None), "date_from"),
        (exercise(what=""), "what"),
        (exercise(what="   "), "what"),
        (exercise(what="w" * 201), "what"),
        (exercise(what=None), "what"),
        (exercise(outcome=DROP), "outcome"),
        (exercise(outcome=None), "outcome"),
        (exercise(outcome="half"), "outcome"),
        (lesson(outcome="done"), "outcome"),
        (exercise(help=None), "help"),
        (exercise(help="friend"), "help"),
        (lesson(help="alone"), "help"),
        (exam(help="alone"), "help"),
        (exercise(basis="memory"), "basis"),
        (exercise(basis=None), "basis"),
        (exercise(source=""), "source"),
        (exercise(source=None), "source"),
        (exercise(source="s" * 201), "source"),
    ],
)
def test_a_bad_row_is_rejected_by_its_rule(row: dict[str, Any] | str, rule: str) -> None:
    assert rule in RULES
    assert rule_of(row) == rule


@pytest.mark.parametrize(
    "row",
    [
        exercise(what="  " + "w" * 200 + " "),
        exercise(lesson="L" * 40),
        exercise(source="s" * 200),
        exercise(course="c" * 100),
        exercise(domain="d" * 60),
        exercise(topic="t" * 80),
        exercise(aliases=["a" * 80]),
        exercise(aliases=[" A" * 40 + "  "]),  # 82 raw, 79 once normalised
        exercise(keywords=[f"k{i}" for i in range(15)]),
        exercise(keywords=["k" * 149, "k" * 149]),  # 300 joined
        lesson(outcome=None),
        lesson(lesson=None),
        lesson(course="C" * 100, lesson="L" * 40),
        exercise(kind="project", semester=1),
        exercise(date="2024-02-29"),
        exercise(date="2025-09"),
    ],
)
def test_a_row_at_its_limits_is_accepted(row: dict[str, Any]) -> None:
    assert plan(row).rejected == ()


def test_the_longest_lesson_note_fits_a_note() -> None:
    piece = one_piece(lesson(course="C" * 100, lesson="L" * 40))
    assert len(piece.note) == len(TAUGHT_NOTE) + 143 <= 200  # the caps keep it in


@pytest.mark.parametrize(
    ("row", "rule"),
    [
        (exercise(extra="x", kind=DROP), "unknown_field"),
        (exercise(kind="lecture", semester=0), "kind"),
        (lesson(what="w" * 201, help="alone"), "what"),
        (exercise(semester=0, course="Programming"), "semester"),
        (exercise(topic="", course="Programming"), "topic"),
    ],
)
def test_a_row_with_two_faults_names_the_first(row: dict[str, Any], rule: str) -> None:
    assert rule_of(row) == rule


def test_a_field_fault_comes_before_another_course() -> None:
    result = plan(exercise(), exercise(course="Programming", date="2025-13"))
    assert result.rejected == (Rejected(2, "date"),)


def test_a_rejection_never_holds_the_rows_text() -> None:
    mark = "zqxmarker"
    rows: list[dict[str, Any] | str] = [
        exercise(what=mark + "w" * 200),
        exercise(source=mark + "s" * 200),
        exercise(course=mark, v=2),
        exercise(topic=mark + "t" * 80),
        exercise(aliases=[mark + "a" * 80]),
        exercise(keywords=[mark + ", x"]),
        mark,
    ]
    result = plan(*rows)
    assert len(result.rejected) == len(rows)
    assert mark not in repr(result)
    assert [f.name for f in fields(Rejected)] == ["line", "rule"]
