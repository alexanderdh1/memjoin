"""Migration 0005: `concept_evidence.takes_place_of` (a corrected piece keeps its place)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations, schema_version

NOW = datetime(2026, 11, 5, 12, tzinfo=UTC)
AT = "2026-11-05T12:00:00Z"


def migrated(path: Path, upto: int) -> sqlite3.Connection:
    conn = connect(path)
    migrate(conn, packaged_migrations()[:upto], backup_dir=None, clock=FixedClock(NOW))
    return conn


def seed(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO domains (uuid, name, recorded_at) VALUES (?, 'statistics', ?)",
        (new_uuid(), AT),
    )
    conn.execute(
        "INSERT INTO concepts (uuid, domain_id, name, recorded_at) VALUES (?, 1, 't-test', ?)",
        (new_uuid(), AT),
    )


def test_old_pieces_get_no_place_and_keep_their_level(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "memory.db", 4)
    seed(conn)
    for level in ("can_apply", "can_explain"):
        conn.execute(
            "INSERT INTO concept_evidence (uuid, concept_id, kind, level, writer, note, "
            "recorded_at) VALUES (?, 1, 'shown', ?, 'consolidator', 'ran it', ?)",
            (new_uuid(), level, AT),
        )
    conn.execute("UPDATE concepts SET level = 'can_explain', confidence = 0.4")
    concept = 1
    before = conn.execute("SELECT level, confidence FROM concepts").fetchall()
    migrate(conn, packaged_migrations()[:5], backup_dir=None, clock=FixedClock(NOW))
    assert schema_version(conn) == 5
    places = conn.execute("SELECT takes_place_of FROM concept_evidence").fetchall()
    assert [r[0] for r in places] == [None, None]
    assert conn.execute("SELECT level, confidence FROM concepts").fetchall() == before
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    # today's code writes today's schema (0007 adds `record_events.caller`)
    migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    kn = Knowledge(conn, FixedClock(NOW))
    kn.add_evidence(
        concept,
        "shown",
        "can_explain",
        note="again",
        writer="consolidator",
        provenance=Provenance(Source.OBSERVED),
    )
    assert kn.concept(concept).level == "can_explain"  # a recompute over the old rows


def test_a_place_must_name_an_existing_piece(tmp_path: Path) -> None:
    conn = migrated(tmp_path / "memory.db", 5)
    seed(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO concept_evidence (uuid, concept_id, kind, level, writer, note, "
            "recorded_at, takes_place_of) VALUES (?, 1, 'said', 'understands', 'claude', 'x', "
            "?, 999)",
            (new_uuid(), AT),
        )
