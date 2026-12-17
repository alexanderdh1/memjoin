"""Migration 0018: a consolidation run may be a study import (provider `study-import`; study
import cycle 3). The table is rebuilt with the same columns, rows and ids."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.errors import MigrationError
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version
from memjoin.core.queue import PROVIDERS, Queue

CLOCK = FixedClock(datetime(2026, 12, 3, 12, tzinfo=UTC))
AT = "2026-12-03T09:00:00Z"
LATER = "2026-12-03T09:05:00Z"


@pytest.fixture
def v17(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:17], backup_dir=None, clock=CLOCK)
    return conn


def to_v18(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:18], backup_dir=None, clock=CLOCK)


def insert(conn: sqlite3.Connection, sql: str, *args: object) -> int:
    cur = conn.execute(sql, args)
    assert cur.lastrowid is not None
    return cur.lastrowid


def run(conn: sqlite3.Connection, **changes: Any) -> int:
    values: dict[str, Any] = {
        "uuid": new_uuid(),
        "started_at": AT,
        "finished_at": None,
        "provider": "cc-skill",
        "model": None,
        "status": "running",
    }
    values.update(changes)
    names = ", ".join(values)
    marks = ", ".join("?" * len(values))
    return insert(
        conn, f"INSERT INTO consolidation_runs ({names}) VALUES ({marks})", *values.values()
    )


def seed(conn: sqlite3.Connection) -> None:
    """Runs of every status, and a reference to them from each table that has one."""
    run(conn)
    done = run(
        conn,
        provider="claude-p",
        model="sonnet",
        status="done",
        finished_at=LATER,
        stats='{"facts": 2, "batch_tokens": 900}',
        rejections='[{"op": "add_fact", "rule": "secret"}]',
    )
    run(conn, status="failed", finished_at=LATER)
    reverted = run(conn, status="reverted", finished_at=LATER)
    session = insert(
        conn,
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) "
        "VALUES (?, ?, 'claude-code', '/w', ?)",
        new_uuid(),
        new_uuid(),
        AT,
    )
    for r in (done, reverted):
        conn.execute(
            "INSERT INTO run_sessions (run_id, session_id, from_line, to_line, position) "
            "VALUES (?, ?, 0, 5, 0)",
            (r, session),
        )
    domain = insert(
        conn,
        "INSERT INTO domains (uuid, name, recorded_at) VALUES (?, 'statistics', ?)",
        new_uuid(),
        AT,
    )
    a, b = (
        insert(
            conn,
            "INSERT INTO concepts (uuid, name, domain_id, recorded_at) VALUES (?, ?, ?, ?)",
            new_uuid(),
            name,
            domain,
            AT,
        )
        for name in ("t-test", "anova")
    )
    insert(
        conn,
        "INSERT INTO concept_evidence (uuid, concept_id, kind, level, writer, note, recorded_at, "
        "run_id) VALUES (?, ?, 'said', 'heard_of', 'consolidator', 'a note', ?, ?)",
        new_uuid(),
        a,
        AT,
        done,
    )
    insert(
        conn,
        "INSERT INTO concept_relations (uuid, from_id, to_id, kind, source, run_id, recorded_at) "
        "VALUES (?, ?, ?, 'requires', 'model', ?, ?)",
        new_uuid(),
        a,
        b,
        reverted,
        AT,
    )
    insert(
        conn,
        "INSERT INTO record_events (uuid, concept_id, action, source, recorded_at, run_id) "
        "VALUES (?, ?, 'created', 'observed', ?, ?)",
        new_uuid(),
        a,
        AT,
        done,
    )
    conn.commit()


def rows(conn: sqlite3.Connection, table: str) -> list[tuple[object, ...]]:
    return [tuple(r) for r in conn.execute(f"SELECT * FROM {table}")]


def ddl(conn: sqlite3.Connection) -> str:
    sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'consolidation_runs'"
    ).fetchone()[0]
    return " ".join(sql.split())


REFERRING = ("run_sessions", "record_events", "concept_evidence", "concept_relations")
PROVIDERS_V17 = "provider IN ('cc-skill', 'claude-p')"
PROVIDERS_V18 = "provider IN ('cc-skill', 'claude-p', 'study-import')"


def test_every_run_and_reference_is_kept(v17: sqlite3.Connection) -> None:
    seed(v17)
    assert v17.execute("PRAGMA foreign_keys").fetchone()[0] == 1  # as connect() gives it
    before = {t: rows(v17, t) for t in ("consolidation_runs", *REFERRING)}
    to_v18(v17)
    assert schema_version(v17) == 18
    assert {t: rows(v17, t) for t in before} == before  # no cascade, no set-null
    assert v17.execute("PRAGMA foreign_key_check").fetchall() == []
    assert v17.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_only_the_provider_list_changes(v17: sqlite3.Connection) -> None:
    old = ddl(v17)
    columns = rows(v17, "pragma_table_info('consolidation_runs')")
    to_v18(v17)
    assert old.count(PROVIDERS_V17) == 1
    assert ddl(v17) == old.replace(PROVIDERS_V17, PROVIDERS_V18)
    assert ddl(v17).endswith("STRICT")
    assert rows(v17, "pragma_table_info('consolidation_runs')") == columns
    with pytest.raises(sqlite3.IntegrityError):
        run(v17, id="one")  # STRICT


def test_nothing_is_left_behind(v17: sqlite3.Connection) -> None:
    seed(v17)
    to_v18(v17)
    assert v17.execute("SELECT name FROM sqlite_temp_master").fetchall() == []
    names = [r[0] for r in v17.execute("SELECT name FROM sqlite_master WHERE name LIKE '%runs%'")]
    assert sorted(names) == ["consolidation_runs", "sqlite_autoindex_consolidation_runs_1"]


def test_a_study_import_run_is_accepted(v17: sqlite3.Connection) -> None:
    to_v18(v17)
    run(v17, provider="study-import")
    with pytest.raises(sqlite3.IntegrityError):
        run(v17, provider="study-import", status="done")  # the old checks hold for it too


@pytest.mark.parametrize("provider", ["other", "", None, "Study-Import", "study-import "])
def test_another_provider_is_refused(v17: sqlite3.Connection, provider: str | None) -> None:
    to_v18(v17)
    with pytest.raises(sqlite3.IntegrityError):
        run(v17, provider=provider)


def test_the_database_takes_the_queue_providers_and_the_import(v17: sqlite3.Connection) -> None:
    """Drift guard: a provider added to the queue but not to the CHECK fails here."""
    to_v18(v17)
    for provider in (*PROVIDERS, "study-import"):
        run(v17, provider=provider)


@pytest.mark.parametrize(
    "changes",
    [
        {"started_at": "2026-12-03 09:00:00"},
        {"started_at": "2026-12-03T24:00:00Z"},
        {"status": "done", "finished_at": "2026-12-03T08:00:00Z"},
        {"finished_at": LATER},  # running with an end
        {"status": "done"},  # done without one
        {"status": "paused", "finished_at": LATER},
        {"stats": "[]"},
        {"stats": "not json"},
        {"rejections": "{}"},
        {"model": ""},
        {"uuid": None},
    ],
)
def test_the_old_checks_still_hold(v17: sqlite3.Connection, changes: dict[str, Any]) -> None:
    to_v18(v17)
    with pytest.raises(sqlite3.IntegrityError):
        run(v17, **changes)


def test_the_uuid_stays_unique_and_ids_go_on(v17: sqlite3.Connection) -> None:
    seed(v17)
    to_v18(v17)
    uuid = v17.execute("SELECT uuid FROM consolidation_runs WHERE id = 1").fetchone()[0]
    with pytest.raises(sqlite3.IntegrityError):
        run(v17, uuid=uuid)
    assert run(v17, provider="study-import") == 5
    indexes = v17.execute("PRAGMA index_list('consolidation_runs')").fetchall()
    assert [(r["unique"], r["origin"]) for r in indexes] == [(1, "u")]  # the rebuilt UNIQUE


def test_a_broken_reference_stops_the_migration(v17: sqlite3.Connection) -> None:
    seed(v17)
    old = ddl(v17)
    v17.execute("PRAGMA foreign_keys = OFF")
    v17.execute(
        "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (99, 1, 7, 8)"
    )
    v17.commit()
    v17.execute("PRAGMA foreign_keys = ON")
    dangling = rows(v17, "run_sessions")
    with pytest.raises(MigrationError):
        to_v18(v17)
    assert schema_version(v17) == 17
    assert ddl(v17) == old
    assert rows(v17, "run_sessions") == dangling
    assert v17.execute("SELECT name FROM sqlite_temp_master").fetchall() == []


def test_the_full_chain_reaches_eighteen(tmp_path: Path) -> None:
    numbers = [m.version for m in packaged_migrations()]
    assert numbers == list(range(1, len(numbers) + 1))
    assert len(numbers) >= 18
    conn = connect(tmp_path / "fresh.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=CLOCK)
    assert schema_version(conn) >= 18


def test_a_session_run_still_cannot_be_a_study_import(
    v17: sqlite3.Connection, tmp_path: Path
) -> None:
    to_v18(v17)
    with pytest.raises(ValueError, match="unknown provider"):
        Queue(v17, CLOCK, tmp_path).start_run([], "study-import", lambda run_id, ids: ("", {}))
