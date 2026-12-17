"""The study import's write: one consolidation run per file, writer `importer`, revertible
(cycle 4a). Example user only."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.checks import Field, Finding, Refused, Rule
from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation
from memjoin.core.export import export_files
from memjoin.core.ids import new_uuid
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Provenance, Source
from memjoin.core.revert import Reverter
from memjoin.core.review import review as review_page
from memjoin.core.stats import stats
from memjoin.core.study_import import (
    IMPORT_PROVIDER,
    Calendar,
    Imported,
    Plan,
    import_said_at,
    plan_file,
    review,
    write_plan,
)

NOW = datetime(2026, 12, 3, 9, tzinfo=UTC)
CLOCK = FixedClock(NOW)
STATED = Provenance(Source.STATED)


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, CLOCK)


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


def plan(*rows: dict[str, Any] | str) -> Plan:
    return plan_file("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))


def write(
    conn: sqlite3.Connection, *rows: dict[str, Any] | str, calendar: Calendar | None = None
) -> Imported:
    return write_plan(conn, plan(*rows), clock=CLOCK, calendar=calendar)


def concept(kn: Knowledge, name: str, aliases: tuple[str, ...] = ()) -> int:
    d = kn.find_or_add_domain("statistics", provenance=STATED).id
    return kn.find_or_add_concept(name, d, aliases=aliases, provenance=STATED).id


def session(conn: sqlite3.Connection, started_at: str) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) "
        "VALUES (?, ?, 'claude-code', '/w', ?)",
        (new_uuid(), new_uuid(), started_at),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def held(conn: sqlite3.Connection, kn: Knowledge, c: int, level: str, started_at: str) -> int:
    provenance = Provenance(Source.OBSERVED, session_id=session(conn, started_at))
    return kn.add_evidence(
        c, "shown", level, note=f"held {level}", writer="consolidator", provenance=provenance
    ).id


def run_row(conn: sqlite3.Connection, run_id: int) -> sqlite3.Row:
    found: sqlite3.Row = conn.execute(
        "SELECT * FROM consolidation_runs WHERE id = ?", (run_id,)
    ).fetchone()
    return found


def count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


def domain_id(kn: Knowledge, name: str = "statistics") -> int:
    d = kn.domain_named(name)
    assert d is not None
    return d.id


def names_events(conn: sqlite3.Connection, concept_id: int) -> int:
    """The concept's names-added events (`confirmed`)."""
    return int(
        conn.execute(
            "SELECT count(*) FROM record_events WHERE concept_id = ? AND action = 'confirmed'",
            (concept_id,),
        ).fetchone()[0]
    )


def names_of(conn: sqlite3.Connection, concept_id: int) -> tuple[str, str | None, str]:
    """The concept's raw aliases and keywords and its search body: what a revert restores."""
    found = conn.execute(
        "SELECT c.aliases, c.keywords, s.body FROM concepts c JOIN search_docs s "
        "ON s.kind = 'concept' AND s.ref_id = c.id WHERE c.id = ?",
        (concept_id,),
    ).fetchone()
    return found[0], found[1], found[2]


# --- writing ---------------------------------------------------------------------------------


def test_a_file_becomes_one_run(conn: sqlite3.Connection, kn: Knowledge) -> None:
    result = write(
        conn,
        lesson(date="2025-09-08"),
        row(),
        row(topic="anova", source="sem2: statistics/L04/anova.R", help="ai"),
    )
    assert (result.domains, result.concepts, result.evidence) == (1, 2, 3)
    assert result.run_id is not None
    run = run_row(conn, result.run_id)
    assert (run["provider"], run["status"], run["model"]) == (IMPORT_PROVIDER, "done", None)
    assert (run["started_at"], run["finished_at"]) == ("2026-12-03T09:00:00Z",) * 2
    pieces = conn.execute("SELECT * FROM concept_evidence ORDER BY id").fetchall()
    assert [(e["writer"], e["session_id"], e["run_id"]) for e in pieces] == [
        ("importer", None, result.run_id)
    ] * 3
    assert [e["happened_on"] for e in pieces] == ["2025-09-08", "2025-09-15", "2025-09-15"]
    excerpt = conn.execute(
        "SELECT excerpt, source FROM record_events WHERE evidence_id = ?", (pieces[2]["id"],)
    ).fetchone()
    assert tuple(excerpt) == ("sem2: statistics/L04/anova.R", "observed")
    assert pieces[0]["note"].startswith("taught in lesson")
    levels = {n.name: n.level for n in result.review.new_concepts}
    assert levels == {"t-test": "can_apply", "anova": "understands"}
    d = kn.domain_named("statistics")
    assert d is not None
    for name, level in levels.items():
        found = kn.find_concept(name, d.id)
        assert found is not None
        assert found.level == level


def test_aliases_and_keywords_go_on_a_new_concept(conn: sqlite3.Connection, kn: Knowledge) -> None:
    write(conn, row(topic="student t-test", aliases=["t-test"], keywords=["mean", "p-value"]))
    d = kn.domain_named("statistics")
    assert d is not None
    found = kn.find_concept("t-test", d.id)
    assert found is not None
    assert (found.name, found.aliases, found.keywords) == (
        "student t-test",
        ("t-test",),
        "mean, p-value",
    )


def test_a_held_concept_gets_the_evidence(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    held(conn, kn, c, "understands", "2026-11-10T10:00:00Z")
    result = write(
        conn, row(topic="student t-test", aliases=["t-test"], semester=1, date="2025-03")
    )
    assert (result.domains, result.concepts, result.evidence) == (0, 0, 1)
    assert [(ch.before, ch.after) for ch in result.review.level_changes] == [
        ("understands", "can_apply")
    ]
    assert kn.concept(c).level == "can_apply"


def test_the_written_levels_are_the_predicted_ones(conn: sqlite3.Connection, kn: Knowledge) -> None:
    a, b = concept(kn, "t-test"), concept(kn, "anova")
    held(conn, kn, a, "can_apply", "2025-01-01T10:00:00Z")
    held(conn, kn, b, "heard_of", "2025-01-01T10:00:00Z")
    result = write(
        conn,
        row(date="2025-03", outcome="partly", what="a"),
        row(date="2025-04", outcome="partly", what="b"),
        row(topic="anova"),
        lesson(topic="z-test"),
        row(topic="chi square", help="group"),
    )
    for change in result.review.level_changes:
        assert kn.concept(change.concept_id).level == change.after
    d = kn.domain_named("statistics")
    assert d is not None
    for new in result.review.new_concepts:
        found = kn.find_concept(new.name, d.id)
        assert found is not None
        assert found.level == new.level
    assert {c.name: c.after for c in result.review.level_changes} == {
        "t-test": "understands",
        "anova": "can_apply",
    }


def test_a_model_is_stored_when_given(conn: sqlite3.Connection) -> None:
    result = write_plan(conn, plan(row()), clock=CLOCK, calendar=None, model="sonnet")
    assert result.run_id is not None
    assert run_row(conn, result.run_id)["model"] == "sonnet"
    with pytest.raises(ValueError, match="model"):
        write_plan(conn, plan(row(topic="anova")), clock=CLOCK, calendar=None, model="")


class Ticking:
    """A clock that moves a second on every read."""

    def __init__(self, start: datetime) -> None:
        self.at = start

    def now(self) -> datetime:
        self.at += timedelta(seconds=1)
        return self.at


def test_one_instant_for_the_whole_write(conn: sqlite3.Connection) -> None:
    clock = Ticking(datetime(2026, 12, 3, 11, 59, 58, tzinfo=UTC))
    result = write_plan(
        conn,
        plan(row(date="2026-12-03"), row(topic="anova", date="2026-12-04")),
        clock=clock,
        calendar=None,
    )
    assert result.run_id is not None
    run = run_row(conn, result.run_id)
    assert run["started_at"] == run["finished_at"] == "2026-12-03T11:59:59Z"
    recorded = {r[0] for r in conn.execute("SELECT recorded_at FROM concept_evidence")}
    assert recorded == {"2026-12-03T11:59:59Z"}
    now = datetime(2026, 12, 3, 11, 59, 59, tzinfo=UTC)
    kn = Knowledge(conn, FixedClock(now))
    d = kn.domain_named("statistics")
    assert d is not None
    for name, on in (("t-test", "2026-12-03"), ("anova", "2026-12-04")):
        found = kn.find_concept(name, d.id)
        assert found is not None
        assert kn.simulate(found.id, ()).last_evidence_at == import_said_at(on, now)


def test_each_created_record_names_the_run(conn: sqlite3.Connection) -> None:
    result = write(conn, row())
    events = conn.execute(
        "SELECT domain_id, concept_id, evidence_id, run_id FROM record_events "
        "WHERE action = 'created' ORDER BY id"
    ).fetchall()
    assert [tuple(e) for e in events] == [
        (1, None, None, result.run_id),
        (None, 1, None, result.run_id),
        (None, None, 1, result.run_id),
    ]


# --- what is not written ---------------------------------------------------------------------


def test_the_same_file_twice_writes_nothing_the_second_time(conn: sqlite3.Connection) -> None:
    rows = (lesson(date="2025-09-08"), row(), row(topic="anova"))
    write(conn, *rows)
    before = conn.total_changes
    again = write(conn, *rows)
    assert again.run_id is None
    assert (again.domains, again.concepts, again.evidence) == (0, 0, 0)
    assert [f.reason for f in again.review.flags] == ["duplicate"] * 3
    assert conn.total_changes == before
    assert count(conn, "consolidation_runs") == 1


def test_flagged_rows_are_left_out_and_counted(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "anova")
    held(conn, kn, c, "understands", "2025-09-16T10:00:00Z")
    calendar = Calendar({2: (datetime(2025, 9, 1).date(), 15)})
    result = write(
        conn,
        row(),  # written
        row(topic="anova"),  # near a session: left out
        row(topic="z-test", date="2027-01-01"),  # future: left out
        row(topic="chi square", date="2025-07-01"),  # outside the semester: written
        "not json",
        calendar=calendar,
    )
    assert result.evidence == 2
    assert result.run_id is not None
    run = run_row(conn, result.run_id)
    assert json.loads(run["stats"]) == {
        "domains": 0,
        "concepts": 2,
        "evidence": 2,
        "skipped_future": 1,
        "skipped_near_session": 1,
        "outside_semester": 1,
        "rejected": 1,
        "refused": 0,
        "names_not_added": 0,
        "aliases_added": 0,
        "keywords_added": 0,
        "episodes": 0,
        "facts": 0,
        "records_refused": 0,
        "exams_held": 0,
    }
    assert json.loads(run["rejections"]) == [{"op": "row", "line": 5, "rule": "not_json"}]


def test_exams_are_held_and_rejections_hold_no_text(conn: sqlite3.Connection) -> None:
    exam = row(kind="exam", topic=None, help=None, outcome=None, what="passed the exam")
    bad = row(kind="lecture", what="secret words")
    result = write(conn, row(), exam, bad)
    assert result.run_id is not None
    run = run_row(conn, result.run_id)
    assert json.loads(run["stats"])["exams_held"] == 1
    assert "secret" not in run["rejections"]
    assert json.loads(run["rejections"]) == [{"op": "row", "line": 3, "rule": "kind"}]


@pytest.mark.parametrize("rows", [(), ("not json",), (row(date="2027-01-01"),)])
def test_nothing_to_write_makes_no_run(conn: sqlite3.Connection, rows: tuple[Any, ...]) -> None:
    before = conn.total_changes
    result = write(conn, *rows)
    assert result.run_id is None
    assert conn.total_changes == before
    assert not conn.in_transaction


def test_a_failure_rolls_everything_back(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = Knowledge.add_evidence
    calls: list[int] = []

    def failing(self: Knowledge, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disk gone")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Knowledge, "add_evidence", failing)
    with pytest.raises(RuntimeError, match="disk gone"):
        write(conn, row(), row(topic="anova"))
    for table in ("consolidation_runs", "domains", "concepts", "concept_evidence", "record_events"):
        assert count(conn, table) == 0
    assert not conn.in_transaction


def test_the_write_reviews_again(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    the_plan = plan(row(), row(topic="anova"))
    dry = review(conn, the_plan, now=NOW, calendar=None)
    assert dry.flags == ()
    held(conn, kn, c, "understands", "2025-09-15T10:00:00Z")  # a session since the dry run
    conn.commit()
    result = write_plan(conn, the_plan, clock=CLOCK, calendar=None)
    assert [f.reason for f in result.review.flags] == ["near_session"]
    assert result.evidence == 1
    assert result.run_id is not None
    assert json.loads(run_row(conn, result.run_id)["stats"])["skipped_near_session"] == 1


def test_a_concept_with_every_row_left_out_is_not_made(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    write(conn, row(), row(topic="z-test", domain="probability", date="2027-01-01"))
    assert kn.domain_named("probability") is None


def test_a_second_name_by_alias_lands_on_the_first(conn: sqlite3.Connection, kn: Knowledge) -> None:
    """The review resolves rows in file order against the names the file adds (cycle 4b), so
    it predicts what the write does: one concept, the second row's name added to it."""
    result = write(
        conn,
        row(topic="student t-test", aliases=["t-test"]),
        row(topic="t-test", what="other work"),
    )
    assert [c.name for c in result.review.new_concepts] == ["student t-test"]
    assert result.review.new_concepts[0].lines == (1, 2)
    assert (result.concepts, result.evidence, result.names_not_added) == (1, 2, 0)


def test_an_alias_naming_an_earlier_new_concept_lands_on_it(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    """Before 4b this aborted the whole write (the alias was taken by row 1's concept)."""
    result = write(
        conn,
        row(topic="t-test"),
        row(topic="student t-test", aliases=["t-test", "welch"], what="b"),
    )
    assert [c.name for c in result.review.new_concepts] == ["t-test"]
    assert (result.concepts, result.evidence, result.names_added) == (1, 2, 2)
    found = kn.find_concept("t-test", domain_id(kn))
    assert found is not None
    assert found.aliases == ("student t-test", "welch")


def test_a_found_concept_gains_the_rows_names(conn: sqlite3.Connection, kn: Knowledge) -> None:
    result = write(
        conn,
        row(keywords=["mean"]),
        row(what="b", keywords=["p-value", "Mean"], aliases=["student t"]),
        row(what="c", aliases=["student t"]),  # already added by line 2
    )
    assert (result.concepts, result.evidence, result.names_not_added) == (1, 3, 0)
    assert result.names_added == 2
    found = kn.find_concept("t-test", domain_id(kn))
    assert found is not None
    assert (found.aliases, found.keywords) == (("student t",), "mean, p-value")
    assert names_events(conn, found.id) == 1  # line 3 added nothing


# --- refused rows ----------------------------------------------------------------------------


def test_a_row_the_write_scan_refuses_is_skipped(conn: sqlite3.Connection, kn: Knowledge) -> None:
    secret = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
    result = write(
        conn,
        row(),
        row(topic="anova", what=f"key {secret}"),  # a new concept and domain, refused
        row(topic="z-test", domain="probability", source=f"sem2: {secret}"),
    )
    assert (result.domains, result.concepts, result.evidence, result.refused) == (1, 1, 1, 2)
    assert result.run_id is not None
    run = run_row(conn, result.run_id)
    assert json.loads(run["rejections"]) == [
        {"op": "row", "line": 2, "rule": "secret"},
        {"op": "row", "line": 3, "rule": "secret"},
    ]
    assert secret not in run["stats"] + run["rejections"]
    assert kn.domain_named("probability") is None  # nothing half-made is left
    d = kn.domain_named("statistics")
    assert d is not None
    assert kn.find_concept("anova", d.id) is None


def test_a_note_is_written_on_one_line(conn: sqlite3.Connection) -> None:
    result = write(conn, row(what="part one\n  part two\tend"), row(topic="anova", what="a\u0007b"))
    assert (result.evidence, result.review.plan.rejected[0].rule) == (1, "what")
    note = conn.execute("SELECT note FROM concept_evidence").fetchone()[0]
    assert note == "part one part two end"


def test_a_keyword_differing_only_in_case_is_held(conn: sqlite3.Connection) -> None:
    result = write(conn, row(keywords=["Mean"]), row(what="b", keywords=["mean "]))
    assert result.names_not_added == 0


def test_every_row_refused_makes_no_run(conn: sqlite3.Connection) -> None:
    result = write(conn, row(what="password: hunter2xyz"))
    assert (result.run_id, result.evidence, result.refused) == (None, 0, 1)
    assert result.refusals == ((1, "password"),)
    assert count(conn, "consolidation_runs") == 0


# --- after the write -------------------------------------------------------------------------


def test_the_run_can_be_reverted(conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path) -> None:
    c = concept(kn, "t-test")
    held(conn, kn, c, "understands", "2026-11-10T10:00:00Z")
    conn.commit()
    result = write(conn, row(semester=1, date="2025-03"), row(topic="anova"))
    assert result.run_id is not None
    assert kn.concept(c).level == "can_apply"
    reverted = Reverter(conn, CLOCK, tmp_path).revert(result.run_id)
    assert reverted.sessions == []
    assert kn.concept(c).level == "understands"
    assert run_row(conn, result.run_id)["status"] == "reverted"
    d = kn.domain_named("statistics")
    assert d is not None
    assert kn.find_concept("anova", d.id) is None
    current = conn.execute(
        "SELECT count(*) FROM concept_evidence WHERE record_status = 'current'"
    ).fetchone()[0]
    assert current == 1  # the held piece


def _snapshot(kn: Knowledge, c: int) -> tuple[object, ...]:
    found = kn.concept(c)
    return (found.level, found.confidence, found.last_evidence_at)


def test_a_revert_restores_the_exact_state(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    c = concept(kn, "t-test")
    held(conn, kn, c, "understands", "2026-11-10T10:00:00Z")
    conn.commit()
    before = _snapshot(kn, c)
    result = write(conn, row(semester=1, date="2025-03"))
    assert result.run_id is not None
    reverter = Reverter(conn, CLOCK, tmp_path)
    reverter.revert(result.run_id)
    assert _snapshot(kn, c) == before
    assert kn.domain_named("statistics") is not None  # held before: not the run's
    with pytest.raises(InvalidOperation, match="reverted"):
        reverter.revert(result.run_id)
    again = write(conn, row(semester=1, date="2025-03"))  # retracted pieces are no duplicates
    assert again.evidence == 1


def test_a_later_piece_on_a_held_concept_doesnt_block_the_revert(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    c = concept(kn, "t-test")
    result = write(conn, row())
    held(conn, kn, c, "understands", "2026-11-20T10:00:00Z")
    conn.commit()
    assert result.run_id is not None
    Reverter(conn, CLOCK, tmp_path).revert(result.run_id)
    assert kn.concept(c).level == "understands"


def test_a_later_piece_on_an_imported_concept_blocks_the_revert(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    result = write(conn, row())
    assert result.run_id is not None
    d = kn.domain_named("statistics")
    assert d is not None
    found = kn.find_concept("t-test", d.id)
    assert found is not None
    held(conn, kn, found.id, "understands", "2026-11-20T10:00:00Z")
    conn.commit()
    before = conn.total_changes
    with pytest.raises(InvalidOperation):
        Reverter(conn, CLOCK, tmp_path).revert(result.run_id)
    assert conn.total_changes == before
    assert run_row(conn, result.run_id)["status"] == "done"


def test_the_run_shows_in_review_stats_and_export(conn: sqlite3.Connection) -> None:
    result = write(conn, row())
    assert result.run_id is not None
    runs = next(s for s in review_page(conn, CLOCK, UTC) if s.title.startswith("runs"))
    assert runs.lines == (f"r{result.run_id} 2026-12-03 done · 1 concepts, 1 domains, 1 evidence",)
    assert not any("requeue" in line for s in review_page(conn, CLOCK, UTC) for line in s.lines)
    assert stats(conn, CLOCK, days=30).runs == {"done": 1}
    assert f"r{result.run_id}" in "".join(export_files(conn, CLOCK, UTC).values())


# --- names on concepts that exist (cycle 4b) -------------------------------------------------


def test_the_review_lists_the_names_the_write_adds(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    concept(kn, "anova")
    before = conn.total_changes
    p = plan(row(aliases=["welch", "anova"], keywords=["mean"]))
    checked = review(conn, p, now=NOW, calendar=None)
    assert conn.total_changes == before  # reads only
    [change] = checked.name_changes
    assert (change.concept_id, change.domain, change.name) == (c, "statistics", "t-test")
    assert (change.aliases, change.keywords, change.taken, change.too_long) == (
        ("welch",),
        ("mean",),
        ("anova",),
        (),
    )
    result = write_plan(conn, p, clock=CLOCK, calendar=None)
    assert result.review.name_changes == checked.name_changes
    assert kn.concept(c).aliases == ("welch",)
    assert (result.names_added, result.names_not_added) == (2, 1)
    assert result.run_id is not None
    stats_ = json.loads(run_row(conn, result.run_id)["stats"])
    assert (stats_["aliases_added"], stats_["keywords_added"], stats_["names_not_added"]) == (
        1,
        1,
        1,
    )


def test_two_held_concepts_ask_for_one_alias(conn: sqlite3.Connection, kn: Knowledge) -> None:
    a = concept(kn, "t-test")
    b = concept(kn, "anova")
    result = write(conn, row(aliases=["z"]), row(topic="anova", aliases=["z"], what="b"))
    changes = {c.concept_id: (c.aliases, c.taken) for c in result.review.name_changes}
    assert changes == {a: (("z",), ()), b: ((), ("z",))}
    assert (kn.concept(a).aliases, kn.concept(b).aliases) == (("z",), ())
    assert result.names_not_added == 1


def test_a_name_the_file_adds_is_where_later_rows_land(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    """Line 1 says t-test is also called z, so line 2's z is t-test: the review says so too."""
    c = concept(kn, "t-test")
    result = write(conn, row(aliases=["z"]), row(topic="z", what="b"))
    assert result.review.new_concepts == ()
    assert [t.concept_id for t in result.review.targets] == [c, c]
    assert (result.concepts, result.evidence) == (0, 2)
    assert len(kn.tree_evidence(c)) == 2


def test_a_new_concept_never_takes_a_held_name(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "anova")
    result = write(
        conn,
        row(topic="chi square", aliases=["welch"], what="a"),
        row(topic="f-test", aliases=["welch", "anova", "fisher"], what="b"),
    )
    # f-test lands on chi square by `welch` (resolved first); anova is held: not added
    names = {c.name: c.lines for c in result.review.new_concepts}
    assert names == {"chi square": (1, 2)}
    found = kn.find_concept("chi square", domain_id(kn))
    assert found is not None
    assert found.aliases == ("welch", "f-test", "fisher")
    assert result.names_not_added == 1


def test_a_new_concepts_taken_alias_is_shown_and_left_out(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    concept(kn, "anova")
    concept(kn, "chi square")
    result = write(
        conn,
        row(topic="f-test", aliases=["fisher"]),
        row(topic="welch", aliases=["fisher2"], what="b"),
    )
    assert result.names_not_added == 0
    # an alias of a new concept that names a held one makes the row land there instead,
    # so `taken` on a new concept comes only from an earlier new concept of another name
    result = write(
        conn,
        row(topic="levene", what="c"),
        row(topic="bartlett", what="d"),
        row(topic="brown", aliases=["levene", "bartlett"], what="e"),
    )
    [_, _] = result.review.new_concepts
    found = kn.find_concept("levene", domain_id(kn))
    assert found is not None
    assert found.aliases == ("brown",)
    assert result.names_not_added == 1  # bartlett names another concept


def test_flagged_rows_add_no_names(conn: sqlite3.Connection, kn: Knowledge) -> None:
    c = concept(kn, "t-test")
    held(conn, kn, c, "understands", "2025-09-16T10:00:00Z")
    result = write(
        conn,
        row(aliases=["near"]),  # near_session
        row(what="b", date="2027-01-01", aliases=["future"]),
        row(what="c", source="password: hunter2xyz", aliases=["refused"]),
        row(what="d", date="2025-03-01", aliases=["kept"]),
    )
    assert kn.concept(c).aliases == ("kept",)
    assert result.names_added == 1


def test_a_duplicate_row_with_a_new_alias_merges_nothing(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    """Known limit: a row already imported is a duplicate, names and all; edit a new row in."""
    write(conn, row())
    c = kn.find_concept("t-test", domain_id(kn))
    assert c is not None
    before = names_of(conn, c.id)
    result = write(conn, row(aliases=["welch"]))
    assert result.run_id is None
    assert names_of(conn, c.id) == before


def test_the_same_file_twice_changes_nothing(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "t-test")
    rows = (row(aliases=["welch"], keywords=["mean"]), row(topic="anova", what="b"))
    write(conn, *rows)
    c = kn.find_concept("t-test", domain_id(kn))
    assert c is not None
    assert (c.aliases, c.keywords) == (("welch",), "mean")
    before = names_of(conn, c.id), count(conn, "concepts"), count(conn, "record_events")
    result = write(conn, *rows)
    assert result.run_id is None
    assert (names_of(conn, c.id), count(conn, "concepts"), count(conn, "record_events")) == before


def test_the_biggest_row_writes_and_reverts(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    c = concept(kn, "t-test")
    before = names_of(conn, c)
    aliases = [f"alias {i} " + "x" * 70 for i in range(10)]
    keywords = [f"k{i:02d}" + "y" * 13 for i in range(15)]
    result = write(conn, row(aliases=aliases, keywords=keywords))
    assert result.names_added == 25
    assert result.run_id is not None
    conn.commit()
    Reverter(conn, CLOCK, tmp_path).revert(result.run_id)
    assert names_of(conn, c) == before


def test_more_than_ten_aliases_is_rejected() -> None:
    p = plan(row(aliases=[f"a{i}" for i in range(11)]), row(what="b", aliases=["a"] * 10))
    assert [(r.line, r.rule) for r in p.rejected] == [(1, "aliases")]


# --- reverting names (cycle 4b) --------------------------------------------------------------


def test_a_revert_takes_the_names_back(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    c = concept(kn, "t-test", aliases=("ttest",))
    before = names_of(conn, c)
    result = write(conn, row(aliases=["welch"], keywords=["mean"]))
    assert result.run_id is not None
    conn.commit()
    reverted = Reverter(conn, CLOCK, tmp_path).revert(result.run_id)
    assert names_of(conn, c) == before
    assert kn.concept(c).record_status == "current"
    assert kn.tree_evidence(c)[0].record_status == "retracted"
    assert (reverted.retracted, reverted.restored) == (1, 1)
    last = conn.execute(
        "SELECT action, reason, run_id FROM record_events WHERE concept_id = ? "
        "ORDER BY id DESC LIMIT 1",
        (c,),
    ).fetchone()
    assert tuple(last) == ("restored", f"run r{result.run_id} reverted", None)


@pytest.mark.parametrize("first", ["a", "b"])
def test_two_runs_revert_in_either_order(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path, first: str
) -> None:
    c = concept(kn, "t-test")
    start = names_of(conn, c)
    a = write(conn, row(aliases=["welch"], keywords=["mean"]))
    after_a = names_of(conn, c)
    b = write(conn, row(what="b", aliases=["student"], keywords=["p-value"]))
    assert a.run_id is not None
    assert b.run_id is not None
    assert kn.concept(c).aliases == ("welch", "student")
    conn.commit()
    reverter = Reverter(conn, CLOCK, tmp_path)
    if first == "a":
        reverter.revert(a.run_id)
        assert kn.concept(c).aliases == ("student",)
        assert kn.concept(c).keywords == "p-value"
        reverter.revert(b.run_id)
    else:
        reverter.revert(b.run_id)
        assert names_of(conn, c) == after_a
        reverter.revert(a.run_id)
    assert names_of(conn, c) == start


def test_a_name_two_runs_wanted_goes_with_the_first(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    """Known limit: run B found `welch` held and added nothing, so reverting A removes it."""
    c = concept(kn, "t-test")
    a = write(conn, row(aliases=["welch"]))
    write(conn, row(what="b", aliases=["welch"]))
    assert a.run_id is not None
    assert kn.concept(c).aliases == ("welch",)
    conn.commit()
    Reverter(conn, CLOCK, tmp_path).revert(a.run_id)
    assert kn.concept(c).aliases == ()


def test_names_go_from_a_concept_merged_since(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    c = concept(kn, "t-test")
    head = concept(kn, "student t-test")
    result = write(conn, row(aliases=["welch"]))
    held(conn, kn, head, "understands", "2026-11-20T10:00:00Z")
    kn.merge(c, head, provenance=STATED)
    assert kn.find_concept("welch", domain_id(kn)) == kn.concept(head)
    assert result.run_id is not None
    conn.commit()
    Reverter(conn, CLOCK, tmp_path).revert(result.run_id)
    assert kn.find_concept("welch", domain_id(kn)) is None
    assert kn.concept(c).corrected_by == head  # the merge stands
    assert kn.concept(head).level == "understands"


def test_a_revert_after_a_later_revert_of_the_same_concept(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path
) -> None:
    """A's compensating `restored` event doesn't block reverting C, which touched the concept."""
    c = concept(kn, "t-test")
    a = write(conn, row(aliases=["welch"]))
    later = write(conn, row(what="b", aliases=["student"]))
    assert a.run_id is not None
    assert later.run_id is not None
    conn.commit()
    assert kn.concept(c).aliases == ("welch", "student")
    reverter = Reverter(conn, CLOCK, tmp_path)
    reverter.revert(a.run_id)
    reverter.revert(later.run_id)
    assert kn.concept(c).aliases == ()


@pytest.mark.parametrize(
    "reason",
    ["x", 'added {"aliases": ["a"], "keywords": [], "more": []}', 'added {"aliases": "a"}'],
)
def test_another_concept_confirmation_still_refuses_the_revert(
    conn: sqlite3.Connection, kn: Knowledge, tmp_path: Path, reason: str
) -> None:
    c = concept(kn, "t-test")
    result = write(conn, row(aliases=["welch"]))
    assert result.run_id is not None
    conn.execute(
        "INSERT INTO record_events (uuid, concept_id, action, source, reason, recorded_at, "
        "run_id) VALUES (?, ?, 'confirmed', 'observed', ?, '2026-12-03T09:00:00Z', ?)",
        (new_uuid(), c, reason, result.run_id),
    )
    conn.commit()
    with pytest.raises(InvalidOperation, match="can't undo a confirmed"):
        Reverter(conn, CLOCK, tmp_path).revert(result.run_id)
    assert kn.concept(c).aliases == ("welch",)


def test_the_names_event_shows_in_the_export(conn: sqlite3.Connection, kn: Knowledge) -> None:
    concept(kn, "t-test")
    write(conn, row(aliases=["welch"]))
    text = "".join(export_files(conn, CLOCK, UTC).values())
    assert "aliases welch" in text


def test_rows_on_a_new_concept_whose_first_row_is_refused(
    conn: sqlite3.Connection, kn: Knowledge, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal the review didn't foresee: the later rows planned on that concept go too."""
    real = Knowledge.add_evidence

    def refuse_line_1(self: Knowledge, *args: Any, **kwargs: Any) -> Any:
        if kwargs["note"] == "first":
            raise Refused([Finding(Rule.SECRET, Field.NOTE, "a key")])
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Knowledge, "add_evidence", refuse_line_1)
    result = write(
        conn,
        row(topic="levene", what="first", aliases=["lev"]),
        row(topic="brown", aliases=["lev"], what="second"),
        row(topic="anova", what="third"),
    )
    assert result.refusals == ((1, "secret"), (2, "earlier_row"))
    assert (result.concepts, result.evidence) == (1, 1)
    d = domain_id(kn)
    assert kn.find_concept("levene", d) is None
    assert kn.find_concept("brown", d) is None
