"""The study import's review: a plan resolved against the database and flagged, read-only
(cycle 2a of the import). Example user only."""

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.ids import new_uuid
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Provenance, Source
from memjoin.core.study_import import (
    Calendar,
    Flag,
    Plan,
    Review,
    parse_calendar_file,
    plan_file,
    review,
)

NOW = datetime(2026, 12, 3, 9, tzinfo=UTC)
STATED = Provenance(Source.STATED)
CAL = Calendar({1: (date(2025, 1, 27), 15), 2: (date(2025, 9, 1), 15)})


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


def plan(*rows: dict[str, Any]) -> Plan:
    result = plan_file("".join(json.dumps(r) + "\n" for r in rows))
    assert result.rejected == ()
    return result


def run(
    conn: sqlite3.Connection,
    *rows: dict[str, Any],
    now: datetime = NOW,
    calendar: Calendar | None = None,
) -> Review:
    return review(conn, plan(*rows), now=now, calendar=calendar)


def flags(result: Review) -> list[tuple[int, str]]:
    return [(f.line, f.reason) for f in result.flags]


def domain(kn: Knowledge, name: str = "statistics") -> int:
    return kn.find_or_add_domain(name, provenance=STATED).id


def concept(
    kn: Knowledge, name: str, aliases: tuple[str, ...] = (), dom: str = "statistics"
) -> int:
    return kn.find_or_add_concept(name, domain(kn, dom), aliases=aliases, provenance=STATED).id


def session(conn: sqlite3.Connection, started_at: str) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) "
        "VALUES (?, ?, 'claude-code', '/w', ?)",
        (new_uuid(), new_uuid(), started_at),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def imported(kn: Knowledge, concept_id: int, **changes: Any) -> int:
    """A piece as the import writes it (cycle 4 will use the same call)."""
    kw: dict[str, Any] = {
        "note": "solved exercises 1 to 3",
        "writer": "importer",
        "provenance": Provenance(Source.OBSERVED, excerpt="sem2: statistics/L03/exercise1.R"),
        "happened_on": "2025-09-15",
    }
    kw.update(changes)
    kind, level = kw.pop("kind", "shown"), kw.pop("level", "can_apply")
    return kn.add_evidence(concept_id, kind, level, **kw).id


def in_session(kn: Knowledge, concept_id: int, sid: int, writer: str = "consolidator") -> int:
    provenance = Provenance(Source.STATED, session_id=sid)
    note = "explained the t-test"
    return kn.add_evidence(
        concept_id, "said", "understands", note=note, writer=writer, provenance=provenance
    ).id


# --- resolving ------------------------------------------------------------------------------


def test_a_new_domain_makes_everything_new(conn: sqlite3.Connection) -> None:
    result = run(conn, row(), row(topic="anova"))
    assert [(t.piece.concept, t.concept_id, t.domain_id) for t in result.targets] == [
        ("t-test", None, None),
        ("anova", None, None),
    ]
    assert result.new_domains == ("statistics",)
    assert result.flags == ()


def test_a_held_domain_with_a_new_concept(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = domain(kn)
    [target] = run(conn, row()).targets
    assert (target.concept_id, target.domain_id) == (None, d)


def test_a_held_concept_is_found_by_name(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    [target] = run(conn, row()).targets
    assert target.concept_id == c
    assert run(conn, row()).new_domains == ()


def test_a_held_concept_is_found_by_an_alias(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    [target] = run(conn, row(topic="student t-test", aliases=["t-test"])).targets
    assert target.concept_id == c


def test_aliases_are_tried_in_order(conn: sqlite3.Connection, kn: Knowledge) -> None:
    anova, ttest = concept(kn, "anova"), concept(kn, "t-test")
    r = row(topic="mean comparison", aliases=["t-test", "anova"])
    assert run(conn, r).targets[0].concept_id == ttest
    r = row(topic="mean comparison", aliases=["anova", "t-test"])
    assert run(conn, r).targets[0].concept_id == anova


def test_a_merged_name_gives_its_head(conn: sqlite3.Connection, kn: Knowledge) -> None:
    old, head = concept(kn, "students t"), concept(kn, "t-test")
    kn.merge(old, head, provenance=STATED)
    assert run(conn, row(topic="students t")).targets[0].concept_id == head


def test_a_retracted_concept_is_not_found(conn: sqlite3.Connection, kn: Knowledge) -> None:
    gone = concept(kn, "t-test")
    kn.retract_concept(gone, "wrong", provenance=STATED)
    [target] = run(conn, row()).targets
    assert (target.concept_id, target.domain_id) == (None, domain(kn))


def test_never_across_domains(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "t-test", dom="data science")
    [target] = run(conn, row()).targets
    assert target.concept_id is None
    assert run(conn, row()).new_domains == ("statistics",)


def test_held_domains_are_the_current_ones_sorted(conn: sqlite3.Connection, kn: Knowledge) -> None:
    for name in ("web design", "algebra", "old"):
        domain(kn, name)
    kn.retract_domain(domain(kn, "old"), "wrong", provenance=STATED)
    result = run(conn, row())
    assert result.held_domains == ("algebra", "web design")


def test_an_empty_plan_gives_an_empty_review(conn: sqlite3.Connection, kn: Knowledge) -> None:
    domain(kn, "algebra")
    result = review(conn, plan_file("not json\n"), now=NOW, calendar=CAL)
    assert (result.targets, result.flags, result.new_domains) == ((), (), ())
    assert result.held_domains == ("algebra",)


# --- future ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "on", "kept"),
    [
        (NOW, "2026-12-04", True),  # tomorrow in UTC is today somewhere
        (NOW, "2026-12-05", False),
        (NOW, "2026-12", True),
        (NOW, "2027-01", False),
        (datetime(2026, 12, 31, 23, tzinfo=UTC), "2027-01", True),  # its first day is tomorrow
        (datetime(2026, 12, 31, 23, 59, tzinfo=UTC), "2026-12-31", True),
    ],
)
def test_a_date_after_tomorrow_is_future(
    conn: sqlite3.Connection, now: datetime, on: str, kept: bool
) -> None:
    result = run(conn, row(semester=4, date=on), now=now)
    assert len(result.targets) == (1 if kept else 0)
    assert flags(result) == ([] if kept else [(1, "future")])


def test_a_naive_now_is_refused(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="naive"):
        review(conn, plan(row()), now=datetime(2026, 12, 3, 9), calendar=None)


# --- duplicates -----------------------------------------------------------------------------


def test_an_imported_piece_is_not_imported_twice(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    imported(kn, c)
    result = run(conn, row(), row(topic="anova"))
    assert flags(result) == [(1, "duplicate")]
    assert [t.piece.concept for t in result.targets] == ["anova"]


def test_the_note_counts_after_normalising(conn: sqlite3.Connection, kn: Knowledge) -> None:
    imported(kn, concept(kn, "t-test"), note="Solved  exercises 1 TO 3")
    assert flags(run(conn, row())) == [(1, "duplicate")]


@pytest.mark.parametrize(
    "changes",
    [
        {"happened_on": "2025-09-16"},
        {"writer": "consolidator", "happened_on": None},
        {"level": "understands"},
        {"kind": "said", "provenance": STATED},
        {"independence": "hinted"},
        {"note": "solved exercise 4"},
    ],
)
def test_a_different_piece_is_no_duplicate(
    conn: sqlite3.Connection, kn: Knowledge, changes: dict[str, Any]
) -> None:
    imported(kn, concept(kn, "t-test"), **changes)
    assert flags(run(conn, row())) == []


def test_a_retracted_imported_piece_is_no_duplicate(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    piece = imported(kn, concept(kn, "t-test"))
    kn.retract_evidence(piece, "wrong", provenance=STATED)
    assert flags(run(conn, row())) == []


def test_a_piece_on_a_merged_concept_counts(conn: sqlite3.Connection, kn: Knowledge) -> None:
    old, head = concept(kn, "students t"), concept(kn, "t-test")
    imported(kn, old)
    kn.merge(old, head, provenance=STATED)
    assert flags(run(conn, row())) == [(1, "duplicate")]


def test_a_row_twice_in_the_file_is_kept_once(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "t-test")
    result = run(conn, row(), row(), row(topic="anova"), row(topic="anova"))
    assert flags(result) == [(2, "duplicate"), (4, "duplicate")]  # held and new concepts alike
    assert [t.piece.line for t in result.targets] == [1, 3]


def test_two_pieces_on_one_new_concept_are_both_kept(conn: sqlite3.Connection) -> None:
    result = run(conn, row(), row(what="solved exercise 4"))
    assert [t.piece.line for t in result.targets] == [1, 2]


def test_the_same_row_on_two_concepts_is_no_duplicate(conn: sqlite3.Connection) -> None:
    assert run(conn, row(), row(topic="anova")).flags == ()


# --- near a session -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("started_at", "near"),
    [
        ("2025-09-22T23:30:00Z", True),  # day + 7
        ("2025-09-23T00:30:00Z", False),  # day + 8
        ("2025-09-08T00:00:00Z", True),  # day - 7
        ("2025-09-07T23:59:59Z", False),  # day - 8
        ("2025-09-15T10:00:00Z", True),
    ],
)
def test_a_row_near_a_session_piece_is_skipped(
    conn: sqlite3.Connection, kn: Knowledge, started_at: str, near: bool
) -> None:
    in_session(kn, concept(kn, "t-test"), session(conn, started_at))
    result = run(conn, row())
    assert flags(result) == ([(1, "near_session")] if near else [])
    assert len(result.targets) == (0 if near else 1)


@pytest.mark.parametrize(
    ("started_at", "near"),
    [
        ("2025-09-30T12:00:00Z", True),
        ("2025-10-07T23:00:00Z", True),  # the month's last day + 7
        ("2025-10-08T01:00:00Z", False),
        ("2025-08-25T00:00:00Z", True),  # its first day - 7
        ("2025-08-24T23:00:00Z", False),
    ],
)
def test_a_month_row_is_near_through_its_month(
    conn: sqlite3.Connection, kn: Knowledge, started_at: str, near: bool
) -> None:
    in_session(kn, concept(kn, "t-test"), session(conn, started_at))
    assert flags(run(conn, row(date="2025-09"))) == ([(1, "near_session")] if near else [])


def test_only_a_current_non_import_session_piece_counts(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    c = concept(kn, "t-test")
    sid = session(conn, "2025-09-15T10:00:00Z")
    gone = in_session(kn, c, sid)
    kn.retract_evidence(gone, "wrong", provenance=STATED)
    imported(  # an imported piece written in a session is still no session evidence
        kn,
        c,
        note="other work",
        happened_on="2025-09-16",
        provenance=Provenance(Source.OBSERVED, session_id=sid),
    )
    kn.add_evidence(c, "said", "heard_of", note="no session", writer="main", provenance=STATED)
    assert flags(run(conn, row())) == []


def test_a_new_concept_is_never_near_a_session(conn: sqlite3.Connection, kn: Knowledge) -> None:
    in_session(kn, concept(kn, "anova"), session(conn, "2025-09-15T10:00:00Z"))
    assert flags(run(conn, row())) == []


# --- the semester ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("semester", "on", "outside"),
    [
        (1, "2025-01-26", True),
        (1, "2025-01-27", False),  # its first Monday
        (1, "2025-05-11", False),  # the last day of 15 weeks
        (1, "2025-05-12", True),
        (1, "2025-01", False),  # the month overlaps the semester
        (1, "2025-05", False),
        (1, "2025-07", True),
        (2, "2025-09-15", False),
        (3, "2026-02-02", True),  # not in the calendar: can't be checked
    ],
)
def test_a_date_outside_its_semester_is_a_warning(
    conn: sqlite3.Connection, semester: int, on: str, outside: bool
) -> None:
    result = run(conn, row(semester=semester, date=on), calendar=CAL)
    assert flags(result) == ([(1, "outside_semester")] if outside else [])
    assert len(result.targets) == 1  # only a warning


def test_no_calendar_or_no_semester_is_not_checked(conn: sqlite3.Connection) -> None:
    assert run(conn, row(semester=1, date="2020-01-01")).flags == ()
    project = row(kind="project", semester=None, lesson=None, date="2020-01-01")
    assert run(conn, project, calendar=CAL).flags == ()


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"date": "2027-01-01", "semester": 1}, "future"),  # also outside its semester
        ({"semester": 1, "date": "2025-07-01"}, "duplicate"),
    ],
)
def test_one_flag_per_row_by_precedence(
    conn: sqlite3.Connection, kn: Knowledge, changes: dict[str, Any], reason: str
) -> None:
    c = concept(kn, "t-test")
    imported(kn, c, happened_on="2025-07-01")
    in_session(kn, c, session(conn, "2025-07-02T10:00:00Z"))
    result = run(conn, row(**changes), calendar=CAL)
    assert flags(result) == [(1, reason)]


def test_near_a_session_comes_before_outside_the_semester(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    in_session(kn, concept(kn, "t-test"), session(conn, "2025-07-02T10:00:00Z"))
    result = run(conn, row(semester=1, date="2025-07-01"), calendar=CAL)
    assert flags(result) == [(1, "near_session")]


# --- the calendar ---------------------------------------------------------------------------


def test_the_calendar_file_is_read() -> None:
    text = json.dumps(
        {
            "semesters": [
                {"semester": 1, "first_monday": "2025-01-27", "weeks": 15},
                {"semester": 2, "first_monday": "2025-09-01", "weeks": 15},
                {"semester": 3, "first_monday": "2026-01-26", "weeks": 15},
                {"semester": 4, "first_monday": "2026-08-31", "weeks": 15},
            ]
        }
    )
    assert parse_calendar_file(text).semesters == {
        1: (date(2025, 1, 27), 15),
        2: (date(2025, 9, 1), 15),
        3: (date(2026, 1, 26), 15),
        4: (date(2026, 8, 31), 15),
    }
    assert parse_calendar_file('{"semesters": []}').semesters == {}


def _semester(**changes: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"semester": 1, "first_monday": "2025-01-27", "weeks": 15}
    entry.update(changes)
    return entry


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        "{}",
        json.dumps({"semesters": {}}),
        json.dumps({"semesters": [], "extra": 1}),
        json.dumps({"semesters": [_semester(), _semester()]}),
        json.dumps({"semesters": [_semester(semester=0)]}),
        json.dumps({"semesters": [_semester(semester=True)]}),
        json.dumps({"semesters": [_semester(semester="1")]}),
        json.dumps({"semesters": [_semester(weeks=0)]}),
        json.dumps({"semesters": [_semester(weeks=61)]}),
        json.dumps({"semesters": [_semester(weeks=True)]}),
        json.dumps({"semesters": [_semester(first_monday="2025-01-28")]}),  # a Tuesday
        json.dumps({"semesters": [_semester(first_monday="2025-01")]}),
        json.dumps({"semesters": [_semester(first_monday=20250127)]}),
        json.dumps({"semesters": [_semester(extra=1)]}),
        json.dumps({"semesters": [{"semester": 1, "weeks": 15}]}),
        json.dumps({"semesters": ["s1"]}),
    ],
)
def test_a_bad_calendar_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="calendar"):
        parse_calendar_file(text)


def test_weeks_from_one_to_sixty() -> None:
    for weeks in (1, 60):
        text = json.dumps({"semesters": [_semester(weeks=weeks)]})
        assert parse_calendar_file(text).semesters[1][1] == weeks


# --- reading only ---------------------------------------------------------------------------


def test_review_writes_nothing(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "t-test")
    before = conn.total_changes
    run(conn, row(), row(topic="anova"), calendar=CAL)
    assert conn.total_changes == before
    assert not conn.in_transaction


def test_review_works_on_a_read_only_connection(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    c = concept(kn, "t-test")
    in_session(kn, c, session(conn, "2025-09-15T10:00:00Z"))
    conn.commit()
    ro = sqlite3.connect(f"file:{(tmp_path / 'memory.db').as_posix()}?mode=ro", uri=True)
    ro.row_factory = sqlite3.Row
    try:
        result = run(ro, row(), row(topic="anova"), calendar=CAL)
    finally:
        ro.close()
    assert flags(result) == [(1, "near_session")]
    assert [t.piece.concept for t in result.targets] == ["anova"]


def test_flags_are_plain_line_and_reason() -> None:
    assert Flag(3, "future") == Flag(line=3, reason="future")


def test_the_first_year_does_not_overflow(conn: sqlite3.Connection, kn: Knowledge) -> None:
    in_session(kn, concept(kn, "t-test"), session(conn, "2025-09-15T10:00:00Z"))
    assert (
        flags(run(conn, row(date="0001-01-03"), row(topic="t-test", date="0001-01", what="b")))
        == []
    )


def test_each_concept_tree_is_read_once(
    conn: sqlite3.Connection, kn: Knowledge, monkeypatch: pytest.MonkeyPatch
) -> None:
    concept(kn, "t-test")
    calls: list[int] = []
    original = Knowledge.tree_evidence

    def counted(self: Knowledge, concept_id: int) -> list[Any]:
        calls.append(concept_id)
        return original(self, concept_id)

    monkeypatch.setattr(Knowledge, "tree_evidence", counted)
    run(conn, row(), row(what="b"), row(what="c"), row(topic="anova"))
    assert len(calls) == 1


SECRET = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"


@pytest.mark.parametrize(
    "changes",
    [
        {"topic": f"t {SECRET}"},
        {"aliases": [f"t {SECRET}"]},
        {"keywords": [f"k {SECRET}"]},
        {"domain": f"d {SECRET}"},
        {"source": f"sem2: {SECRET}"},
        {"what": f"key {SECRET}"},
    ],
)
def test_a_row_the_write_scan_would_refuse_is_flagged_first(
    conn: sqlite3.Connection, changes: dict[str, Any]
) -> None:
    result = run(conn, row(**changes, date="2027-01-01"), row(topic="anova"))
    assert [(f.line, f.reason, f.rule) for f in result.flags] == [(1, "refused", "secret")]
    assert [t.piece.line for t in result.targets] == [2]
    assert result.new_domains == ("statistics",)
    assert SECRET not in repr((result.targets, result.flags, result.new_domains))


@pytest.mark.parametrize("bad", ["\u202e", "\u200b", "\u001b[31m"])
def test_a_name_with_an_invisible_character_is_rejected(bad: str) -> None:
    text = json.dumps(row(domain=f"stat{bad}istics")) + "\n"
    assert [r.rule for r in plan_file(text).rejected] == ["domain"]


def test_a_name_with_a_control_character_is_rejected() -> None:
    text = json.dumps(row(topic="t\u001b[31mtest")) + "\n"
    assert [r.rule for r in plan_file(text).rejected] == ["topic"]
