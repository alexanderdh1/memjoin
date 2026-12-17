"""Migration 0017: the day or month a piece of evidence happened (study-history point 2, owner
2026-12-02)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

CLOCK = FixedClock(datetime(2026, 12, 2, 12, tzinfo=UTC))
AT = "2026-12-02T09:00:00Z"


@pytest.fixture
def v16(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations()[:16], backup_dir=None, clock=CLOCK)
    return conn


def to_v17(conn: sqlite3.Connection) -> None:
    migrate(conn, packaged_migrations()[:17], backup_dir=None, clock=CLOCK)


def seed(conn: sqlite3.Connection) -> int:
    def insert(sql: str, *args: object) -> int:
        cur = conn.execute(sql, (new_uuid(), *args))
        assert cur.lastrowid is not None
        return cur.lastrowid

    domain = insert("INSERT INTO domains (uuid, name, recorded_at) VALUES (?, 'statistics', ?)", AT)
    concept = insert(
        "INSERT INTO concepts (uuid, name, domain_id, recorded_at) VALUES (?, 't-test', ?, ?)",
        domain,
        AT,
    )
    for kind, level in (("said", "heard_of"), ("misconception", None)):
        insert(
            "INSERT INTO concept_evidence (uuid, concept_id, kind, level, writer, note, "
            "recorded_at) VALUES (?, ?, ?, ?, 'main', 'a note', ?)",
            concept,
            kind,
            level,
            AT,
        )
    return concept


def test_old_evidence_gets_no_date(v16: sqlite3.Connection) -> None:
    seed(v16)
    before = [tuple(r) for r in v16.execute("SELECT * FROM concept_evidence ORDER BY id")]
    to_v17(v16)
    assert schema_version(v16) == 17
    after = [tuple(r) for r in v16.execute("SELECT * FROM concept_evidence ORDER BY id")]
    assert after == [(*row, None) for row in before]
    assert v16.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("value", [None, "2025-03-14", "2025-03", "2024-02-29"])
def test_a_day_or_a_month_is_accepted(v16: sqlite3.Connection, value: str | None) -> None:
    seed(v16)
    to_v17(v16)
    v16.execute("UPDATE concept_evidence SET happened_on = ? WHERE id = 1", (value,))
    assert v16.execute("SELECT happened_on FROM concept_evidence WHERE id = 1").fetchone()[0] == (
        value
    )


@pytest.mark.parametrize(
    "value",
    [
        "2025-02-30",
        "2023-02-29",
        "2025-13",
        "2025-00",
        "2025-3-14",
        "2025-03-14T00:00:00Z",
        "25-03",
        "",
        " 2025-03",
        "2025/03/14",
        "2025-03-1 ",
        2025,  # STRICT turns it into '2025', which the CHECK refuses
    ],
)
def test_anything_else_is_refused(v16: sqlite3.Connection, value: object) -> None:
    seed(v16)
    to_v17(v16)
    with pytest.raises(sqlite3.IntegrityError):
        v16.execute("UPDATE concept_evidence SET happened_on = ? WHERE id = 1", (value,))


def test_the_full_chain_reaches_seventeen(tmp_path: Path) -> None:
    conn = connect(tmp_path / "fresh.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=CLOCK)
    assert schema_version(conn) >= 17
    columns = [r[1] for r in conn.execute("PRAGMA table_info(concept_evidence)")]
    assert columns[-1] == "happened_on"
