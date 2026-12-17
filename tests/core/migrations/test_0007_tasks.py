"""Migration 0007: tasks, task spans, `record_events.task_id`/`caller`, the task search docs,
`sessions.model` (slice 5 cycle 4, `docs/plans/0005-slice-5-tasks-time.md`)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

NOW = datetime(2026, 11, 5, 12, tzinfo=UTC)
AT = "2026-11-05T12:00:00Z"
LATER = "2026-11-05T12:40:00Z"
TODO = "0190f7e2-9c1a-7c3e-8f00-1a2b3c4d5e6f"


def migrated(path: Path, upto: int) -> sqlite3.Connection:
    conn = connect(path)
    migrate(conn, packaged_migrations()[:upto], backup_dir=None, clock=FixedClock(NOW))
    return conn


def insert(conn: sqlite3.Connection, table: str, values: dict[str, Any]) -> int:
    cols = ", ".join(values)
    cur = conn.execute(
        f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def session(conn: sqlite3.Connection, ext_id: str = "s", **kw: Any) -> int:
    base = {"uuid": new_uuid(), "ext_id": ext_id, "client": "claude-code"}
    return insert(conn, "sessions", base | {"cwd": "/home/example", "started_at": AT} | kw)


def task(conn: sqlite3.Connection, **kw: Any) -> int:
    values = {
        "uuid": new_uuid(),
        "title": "CSV export",
        "kind": "feature",
        "mode": "build",
        "estimate_min": 45.0,
        "started_at": AT,
        "recorded_at": AT,
    } | kw
    return insert(conn, "tasks", values)


def fact(conn: sqlite3.Connection, text: str = "x") -> int:
    base = {"uuid": new_uuid(), "text": text, "category": "other", "confidence": 0.9}
    return insert(conn, "facts", base | {"recorded_at": AT})


def event(conn: sqlite3.Connection, **kw: Any) -> None:
    base = {"uuid": new_uuid(), "action": "created", "source": "stated", "recorded_at": AT}
    insert(conn, "record_events", base | kw)


def names(conn: sqlite3.Connection, kind: str) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = ?", (kind,))
    return {r[0] for r in rows if not r[0].startswith("sqlite_")}


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    return migrated(tmp_path / "memory.db", 7)


# --- tasks ---


def test_a_task_and_its_spans_round_trip(conn: sqlite3.Connection) -> None:
    sid = session(conn)
    t = task(conn, todo_uuid=TODO, declared_s=240)
    insert(conn, "task_spans", {"task_id": t, "session_id": sid, "started_at": AT})
    conn.execute("UPDATE task_spans SET ended_at = ?", (LATER,))
    conn.execute(
        "UPDATE tasks SET status = 'done', ended_at = ?, active_s = 2400 WHERE id = ?", (LATER, t)
    )
    row = conn.execute("SELECT * FROM tasks").fetchone()
    assert (row["status"], row["active_s"], row["declared_s"], row["todo_uuid"]) == (
        "done",
        2400,
        240,
        TODO,
    )
    assert row["record_status"] == "current"
    span = conn.execute("SELECT task_id, session_id, ended_at FROM task_spans").fetchone()
    assert tuple(span) == (t, sid, LATER)


@pytest.mark.parametrize(
    "good",
    [
        {"estimate_min": None},  # later consolidation adds tasks without a raw estimate
        {"estimate_min": 1.0},
        {"estimate_min": 1440.0},
        {"title": "x" * 80},
        {"kind": "k" * 20},
        {"mode": "learn"},
        {"status": "dropped", "ended_at": AT},  # a one-moment task
        {"model": "claude-opus-5-5"},
    ],
)
def test_good_tasks_are_accepted(conn: sqlite3.Connection, good: dict[str, Any]) -> None:
    assert task(conn, **good)


@pytest.mark.parametrize(
    "bad",
    [
        {"title": ""},
        {"title": "x" * 81},
        {"kind": ""},
        {"kind": "k" * 21},
        {"mode": "focus"},
        {"status": "paused"},
        {"status": "done"},  # done needs an end
        {"ended_at": LATER},  # active has no end
        {"status": "done", "ended_at": "2026-11-05T11:00:00Z"},  # before the start
        {"status": "done", "ended_at": "2026-11-05 12:40"},
        {"estimate_min": 0.5},
        {"estimate_min": 1441.0},
        {"active_s": -1},
        {"declared_s": -1},
        {"todo_uuid": "short"},
        {"model": ""},
        {"record_status": "corrected"},  # tasks are never corrected in v1
        {"started_at": "2026-11-05 12:00"},
        {"started_at": "2026-11-05T24:00:00Z"},
        {"recorded_at": "yesterday"},
        {"domain_id": 99},
        {"episode_id": 99},
    ],
)
def test_bad_tasks_are_refused(conn: sqlite3.Connection, bad: dict[str, Any]) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        task(conn, **bad)


def test_task_uuids_are_unique(conn: sqlite3.Connection) -> None:
    task(conn, uuid="same")
    with pytest.raises(sqlite3.IntegrityError):
        task(conn, uuid="same")


# --- spans ---


def test_one_open_span_per_task_and_session(conn: sqlite3.Connection) -> None:
    sid, t = session(conn), task(conn)

    def span(**kw: Any) -> int:
        return insert(conn, "task_spans", {"task_id": t, "session_id": sid, "started_at": AT} | kw)

    span()
    with pytest.raises(sqlite3.IntegrityError):
        span(started_at=LATER)
    span(session_id=session(conn, "s2"))  # another session: fine
    span(ended_at=LATER)  # a closed one: fine
    for bad in ({"ended_at": "2026-11-05T11:00:00Z"}, {"task_id": 99}, {"session_id": 99}):
        with pytest.raises(sqlite3.IntegrityError):
            span(**bad)
    with pytest.raises(sqlite3.IntegrityError):
        insert(conn, "task_spans", {"task_id": t, "session_id": None, "started_at": AT})


# --- record_events ---


@pytest.mark.parametrize("caller", ["main", "a", "x" * 40, "tasks-app_2", "Main", "1abc"])
def test_record_events_take_a_task_and_a_caller(conn: sqlite3.Connection, caller: str) -> None:
    """The database checks the caller's length only; core checks its characters."""
    t = task(conn)
    event(conn, task_id=t, caller=caller)
    assert conn.execute("SELECT caller FROM record_events WHERE task_id = ?", (t,)).fetchone()[0]


@pytest.mark.parametrize("caller", ["", "x" * 41])
def test_a_caller_has_a_length(conn: sqlite3.Connection, caller: str) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        event(conn, task_id=task(conn), caller=caller)


def test_an_event_names_exactly_one_record(conn: sqlite3.Connection) -> None:
    t = task(conn)
    with pytest.raises(sqlite3.IntegrityError):
        event(conn, task_id=t, fact_id=fact(conn))
    with pytest.raises(sqlite3.IntegrityError):
        event(conn)
    with pytest.raises(sqlite3.IntegrityError):
        event(conn, task_id=99)
    event(conn, task_id=t, action="ended", reason="done")  # how a task's end is logged


# --- the rebuilt tables keep everything ---


def seed_v6(conn: sqlite3.Connection) -> None:
    """At least one search doc of every kind, and events on several record kinds."""
    f = fact(conn, "walrus facts")
    e = insert(
        conn,
        "episodes",
        {"uuid": new_uuid(), "kind": "education", "title": "Genetics", "recorded_at": AT},
    )
    insert(
        conn,
        "people",
        {"uuid": new_uuid(), "name": "Kim", "role": "lecturer", "episode_id": e, "recorded_at": AT},
    )
    session(conn, "old", summary="plotted charts")
    d = insert(conn, "domains", {"uuid": new_uuid(), "name": "statistics", "recorded_at": AT})
    insert(
        conn,
        "concepts",
        {"uuid": new_uuid(), "domain_id": d, "name": "t-test", "recorded_at": AT},
    )
    event(conn, fact_id=f)
    event(conn, episode_id=e)
    event(conn, domain_id=d)
    event(conn, fact_id=f, action="retracted", reason="wrong")


def test_old_events_and_search_docs_survive(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "memory.db", 6)
    seed_v6(conn)
    events_before = [tuple(r) for r in conn.execute("SELECT * FROM record_events ORDER BY id")]
    docs_before = [tuple(r) for r in conn.execute("SELECT * FROM search_docs ORDER BY id")]
    assert {d[1] for d in docs_before} == {
        "fact",
        "episode",
        "person",
        "session",
        "domain",
        "concept",
    }
    migrate(conn, packaged_migrations()[:7], backup_dir=None, clock=FixedClock(NOW))
    assert schema_version(conn) == 7
    after = conn.execute("SELECT * FROM record_events ORDER BY id").fetchall()
    assert [tuple(r)[: len(events_before[0])] for r in after] == events_before
    assert all(r["task_id"] is None and r["caller"] is None for r in after)
    assert [tuple(r) for r in conn.execute("SELECT * FROM search_docs ORDER BY id")] == docs_before
    for table in ("search_words", "search_trigrams"):
        conn.execute(f"INSERT INTO {table} ({table}) VALUES ('integrity-check')")
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_v7_adds_exactly_its_indexes_and_triggers(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "memory.db", 6)
    indexes_v6, triggers_v6 = names(conn, "index"), names(conn, "trigger")
    migrate(conn, packaged_migrations()[:7], backup_dir=None, clock=FixedClock(NOW))
    assert names(conn, "index") - indexes_v6 == {
        "record_events_task",
        "tasks_episode",
        "tasks_domain",
        "task_spans_task",
        "task_spans_session",
        "task_spans_open",
    }
    assert indexes_v6 <= names(conn, "index")
    assert names(conn, "trigger") - triggers_v6 == {
        "tasks_search_ai",
        "tasks_search_au",
        "tasks_search_ad",
    }
    assert triggers_v6 <= names(conn, "trigger")
    events = {r[1] for r in conn.execute("PRAGMA index_list(record_events)")}
    assert events == {
        f"record_events_{c}"
        for c in (
            "fact",
            "episode",
            "person",
            "session",
            "run",
            "domain",
            "concept",
            "evidence",
            "relation",
            "task",
        )
    } | {"sqlite_autoindex_record_events_1"}


# --- search ---


def test_tasks_are_searchable(conn: sqlite3.Connection) -> None:
    t = task(conn, title="CSV export for plot-app", kind="feature")

    def found(word: str) -> list[tuple[str, int]]:
        return [
            tuple(r)
            for r in conn.execute(
                "SELECT d.kind, d.ref_id FROM search_words w JOIN search_docs d ON d.id = w.rowid "
                "WHERE search_words MATCH ?",
                (word,),
            )
        ]

    assert found("csv") == [("task", t)]
    assert found("feature") == [("task", t)]  # the kind is a hidden keyword
    conn.execute("UPDATE tasks SET title = 'TSV export', kind = 'bugfix' WHERE id = ?", (t,))
    assert (found("csv"), found("feature"), found("bugfix")) == ([], [], [("task", t)])
    conn.execute("UPDATE tasks SET record_status = 'retracted' WHERE id = ?", (t,))
    assert found("tsv") == [("task", t)]  # a retracted task keeps its doc, as other kinds do
    conn.execute("DELETE FROM tasks WHERE id = ?", (t,))  # as `forget` would
    assert found("tsv") == []
    for table in ("search_words", "search_trigrams"):
        conn.execute(f"INSERT INTO {table} ({table}) VALUES ('integrity-check')")
    with pytest.raises(sqlite3.IntegrityError):
        insert(conn, "search_docs", {"kind": "note", "ref_id": 1, "body": "x"})


# --- sessions.model ---


def test_sessions_get_an_optional_model(conn: sqlite3.Connection) -> None:
    sid = session(conn)
    assert conn.execute("SELECT model FROM sessions WHERE id = ?", (sid,)).fetchone()[0] is None
    conn.execute("UPDATE sessions SET model = ? WHERE id = ?", ("m" * 100, sid))
    for bad in ("", "m" * 101):
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE sessions SET model = ? WHERE id = ?", (bad, sid))
