import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from memjoin.core.checks import Refused
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import RecordKind, parse_display_id
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Memory, RecordStatus
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.evaluation.seed import load_seed

NOW = datetime(2026, 11, 5, 12, tzinfo=UTC)
ZONE = ZoneInfo("Europe/Berlin")

TINY: dict[str, Any] = {
    "domains": [{"name": "stats", "domain": "statistics"}],
    "episodes": [
        {"name": "bsc", "kind": "education", "title": "BSc Biology", "valid_from": "2025-09-01"},
        {
            "name": "plot",
            "kind": "project",
            "title": "plot-app",
            "parent": "bsc",
            "path": "/home/example/plot-app",
        },
    ],
    "facts": [
        {"name": "zone", "text": "timezone Europe/Berlin", "category": "identity"},
        {
            "name": "semester",
            "text": "2nd semester",
            "category": "situation",
            "key": "education.semester",
            "episode": "bsc",
            "corrected_to": {"text": "3rd semester", "reason": "new term"},
        },
        {
            "name": "job",
            "text": "works in a cafe",
            "category": "situation",
            "valid_from": "2025-01-01",
            "ended": "2026-06-30",
        },
        {
            "name": "hunch",
            "text": "likes quiet rooms",
            "category": "preference",
            "source": "observed",
        },
    ],
    "people": [{"name": "kim", "person": "Kim", "role": "lecturer", "episode": "bsc"}],
    "concepts": [
        {
            "name": "ttest",
            "concept": "t-test",
            "domain": "stats",
            "evidence": [
                {"kind": "shown", "level": "understands", "note": "explained a t-test"},
                {
                    "kind": "shown",
                    "level": "can_apply",
                    "note": "ran a t-test",
                    "independence": "hinted",
                },
            ],
        }
    ],
}


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    c = connect(tmp_path / "eval.db")
    migrate(c, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    return c


def load(conn: sqlite3.Connection, data: dict[str, Any]) -> dict[str, str]:
    return load_seed(conn, FixedClock(NOW), ZONE, data)


def rid(ref: str) -> int:
    return parse_display_id(ref)[1]


def test_every_name_gets_a_ref(conn: sqlite3.Connection) -> None:
    refs = load(conn, TINY)
    assert set(refs) == {  # domains have no display id, so no ref: shown refs never name them
        "bsc",
        "plot",
        "zone",
        "semester",
        "semester.old",
        "job",
        "hunch",
        "kim",
        "ttest",
        "ttest.v1",
        "ttest.v2",
    }
    assert [parse_display_id(refs[n])[0] for n in ("bsc", "zone", "kim", "ttest", "ttest.v1")] == [
        RecordKind.EPISODE,
        RecordKind.FACT,
        RecordKind.PERSON,
        RecordKind.CONCEPT,
        RecordKind.EVIDENCE,
    ]


def test_records_are_written_through_the_api(conn: sqlite3.Connection) -> None:
    refs = load(conn, TINY)
    memory = Memory(conn, FixedClock(NOW), ZONE)
    new, old = memory.fact(rid(refs["semester"])), memory.fact(rid(refs["semester.old"]))
    assert (new.text, new.record_status) == ("3rd semester", RecordStatus.CURRENT)
    assert (old.text, old.record_status) == ("2nd semester", RecordStatus.CORRECTED)
    assert memory.fact(rid(refs["job"])).period.valid_to == date(2026, 6, 30)
    assert memory.fact(rid(refs["hunch"])).confidence == pytest.approx(0.4)
    assert memory.fact(rid(refs["zone"])).confidence == pytest.approx(0.9)
    assert memory.episode(rid(refs["plot"])).parent_id == rid(refs["bsc"])
    assert memory.person(rid(refs["kim"])).role == "lecturer"
    concept = Knowledge(conn, FixedClock(NOW)).concept(rid(refs["ttest"]))
    assert concept.level == "can_apply"  # recomputed from both pieces (hinted caps at can_apply)
    sessions = conn.execute("SELECT ext_id, cwd FROM sessions").fetchall()
    assert [tuple(r) for r in sessions] == [("eval-seed", "/eval-seed")]
    status = conn.execute("SELECT status FROM sessions").fetchone()[0]
    assert status == "skipped"  # never offered to consolidation


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"facts": [{"name": "a", "text": "x", "category": "identity", "colour": 1}]}, "colour"),
        ({"factz": []}, "factz"),
        (
            {
                "facts": [
                    {"name": "a", "text": "x", "category": "identity"},
                    {"name": "a", "text": "y", "category": "identity"},
                ]
            },
            "'a'",
        ),
        ({"people": [{"name": "p", "person": "Kim", "role": "tutor", "episode": "nope"}]}, "nope"),
        ({"facts": [{"name": "a", "category": "identity"}]}, "text"),
        ({"facts": [{"name": "a", "text": "x", "category": "identity", "source": "web"}]}, "web"),
        ({"facts": [{"name": "a.old", "text": "x", "category": "identity"}]}, "reserved"),
        ({"facts": [{"name": "a.v2", "text": "x", "category": "identity"}]}, "reserved"),
        (
            {
                "episodes": [  # sections run in a fixed order; inside one, earlier items only
                    {"name": "child", "kind": "other", "title": "child", "parent": "later"},
                    {"name": "later", "kind": "other", "title": "later"},
                ]
            },
            "later",
        ),
    ],
)
def test_bad_seeds_name_the_problem(
    conn: sqlite3.Connection, data: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load(conn, data)


@pytest.mark.parametrize(
    "text", ["id 010190-1234", "token ghp_abcdefghijklmnopqrstuvwxyz0123456789"]
)
def test_seeds_pass_the_production_write_scan(conn: sqlite3.Connection, text: str) -> None:
    data = {"facts": [{"name": "secret", "text": text, "category": "identity"}]}
    with pytest.raises(ValueError, match="secret") as caught:
        load(conn, data)
    assert isinstance(caught.value.__cause__, Refused)


# --- tasks (phase 5, owner 2026-11-17: the seed had none) ---

TASKS: list[dict[str, Any]] = [
    {"name": "csv_task", "title": "CSV export", "kind": "feature", "minutes": 45, "status": "done"},
    {
        "name": "facet_task",
        "title": "Facet labels",
        "kind": "feature",
        "minutes": 20,
        "status": "active",
        "pace": "claude",
    },
    {
        "name": "read_task",
        "title": "Mixed models chapter",
        "kind": "reading",
        "minutes": 40,
        "status": "done",
    },
]


def test_seeded_tasks_get_refs_and_their_status(conn: sqlite3.Connection) -> None:
    refs = load(conn, {"tasks": TASKS})
    assert [refs[n] for n in ("csv_task", "facet_task", "read_task")] == ["t1", "t2", "t3"]
    rows = conn.execute("SELECT title, status, pace, active_s FROM tasks ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [
        ("CSV export", "done", "claude", 0),
        ("Facet labels", "active", "claude", 0),
        ("Mixed models chapter", "done", "user", 0),  # reading: the user's pace by default
    ]
    seed = conn.execute("SELECT id FROM sessions WHERE ext_id = 'eval-seed'").fetchone()[0]
    spans = conn.execute("SELECT DISTINCT session_id FROM task_spans").fetchall()
    assert [r[0] for r in spans] == [seed]  # provenance: every span is the seed session's


def test_seeded_tasks_are_found_by_recall_without_times(conn: sqlite3.Connection) -> None:
    from memjoin.core.recall import recall_index

    load(conn, {"tasks": TASKS})

    def ask(query: str) -> Any:
        return recall_index(conn, FixedClock(NOW), ZONE, query=query, scope="tasks")

    assert ask("CSV export").refs[:1] == ("t1",)
    latest = ask("").refs
    assert latest[0] == "t2"  # active first
    assert set(latest) == {"t1", "t2", "t3"}
    text = ask("").text
    assert "45" not in text  # the estimate never shows
    assert " min" not in text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "cooking"}, "kind"),
        ({"pace": "fast"}, "pace"),
        ({"minutes": 0}, "minutes"),
        ({"minutes": 1441}, "minutes"),
        ({"minutes": True}, "minutes"),
        ({"minutes": "45"}, "minutes"),
        ({"status": "paused"}, "status"),
        ({"title": " "}, "title"),
        ({"title": "x" * 81}, "title"),
        ({"title": " CSV export"}, "title"),
        ({"title": "CSV" + chr(9) + "export"}, "title"),
        ({"kind": ["feature"]}, "kind"),
        ({"pace": ["user"]}, "pace"),
    ],
)
def test_a_bad_task_is_refused_before_any_write(
    conn: sqlite3.Connection, change: dict[str, Any], message: str
) -> None:
    data = {
        "facts": [{"name": "a", "text": "x", "category": "identity"}],
        "tasks": [TASKS[0] | change],
    }
    with pytest.raises(ValueError, match=message):
        load(conn, data)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0


def test_two_tasks_with_one_title_are_refused(conn: sqlite3.Connection) -> None:
    twin = TASKS[0] | {"name": "csv_again"}
    with pytest.raises(ValueError, match="title"):
        load(conn, {"tasks": [TASKS[0], twin]})


def test_a_bad_reference_writes_nothing(conn: sqlite3.Connection) -> None:
    data = {
        "facts": [{"name": "a", "text": "x", "category": "identity"}],
        "people": [{"name": "p", "person": "Kim", "role": "tutor", "episode": "nope"}],
    }
    with pytest.raises(ValueError, match="nope"):
        load(conn, data)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"name": "e", "kind": "hobby", "title": "x"}, "'e'"),
        ({"name": "e", "kind": "other", "title": "x", "valid_from": "2026-13-01"}, "'e'"),
        ({"name": "e", "kind": "other", "title": "x", "ended": 20260101}, "'e'"),
    ],
)
def test_bad_values_name_the_item(
    conn: sqlite3.Connection, item: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load(conn, {"episodes": [item]})
