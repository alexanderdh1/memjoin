"""The list of what `memjoin forget` took away (plan 0015, slice 7a)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.devices import Devices
from memjoin.core.errors import InvalidOperation
from memjoin.core.forget_flow import again, forget
from memjoin.core.forgotten import Forgotten, back, holders, learn, read
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
STATED = Provenance(Source.STATED)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    (tmp_path / "transcripts").mkdir()
    return tmp_path


@pytest.fixture
def conn(home: Path) -> sqlite3.Connection:
    conn = connect(home / "memory.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=CLOCK)
    return conn


def a_fact(conn: sqlite3.Connection, text: str = "keeps a walrus diary") -> str:
    memory = Memory(conn, CLOCK, UTC)
    made = memory.add_fact(text, category=Category.OTHER, confidence=0.9, provenance=STATED)
    return str(made.fact.uuid)


def test_a_forget_adds_every_record_it_takes(conn: sqlite3.Connection, home: Path) -> None:
    memory = Memory(conn, CLOCK, UTC)
    project = memory.add_episode(EpisodeKind.PROJECT, "Plots", path="/p", provenance=STATED)
    fact = a_fact(conn)
    conn.execute("UPDATE facts SET episode_id = ?", (project.id,))
    kept = a_fact(conn, "prefers CSV export")
    ref = f"e{project.id}"
    forget(conn, home, ref, with_dependents=True, clock=CLOCK, export=lambda: None)
    assert {project.uuid, fact} < set(read(conn).records)  # and their events
    assert kept not in read(conn).records
    assert back(conn) == []


def test_a_session(conn: sqlite3.Connection, home: Path) -> None:
    sessions = Sessions(conn, CLOCK)
    made = sessions.start("s", cwd="/x", transcript_src=None, source=StartSource.STARTUP)
    forget(conn, home, f"s{made.id}", with_dependents=False, clock=CLOCK, export=lambda: None)
    assert len(read(conn).records) == 1
    assert back(conn) == []  # its row stays, empty
    conn.execute("UPDATE sessions SET forgotten_at = NULL")
    assert back(conn) == [f"s{made.id}"]


def test_the_fingerprint_is_of_both_lists() -> None:
    lists = [((), ()), (("a",), ()), ((), ("a",)), (("a", "b"), ()), (("a",), ("b",))]
    assert len({Forgotten(*found).digest() for found in lists}) == len(lists)


def test_who_may_still_hold_it(conn: sqlite3.Connection) -> None:
    devices = Devices(conn, CLOCK)
    for uuid, name in (("o1", "pc"), ("o2", "laptop"), ("o0", "old")):
        devices.add(uuid, name)
    devices.add("o3", "old")  # took the place of o0
    assert holders(conn) == []  # nothing was forgotten
    learn(conn, CLOCK, Forgotten(("u1",), ()))
    digest = read(conn).digest()
    devices.heard("o1", forgot=digest)
    devices.heard("o2")
    assert holders(conn) == [("laptop", "2026-12-16T12:00:00Z"), ("old", None)]
    devices.heard("o1")  # it doesn't say it every time
    assert "pc" not in dict(holders(conn))
    learn(conn, CLOCK, Forgotten(("u2",), ()))
    assert "pc" in dict(holders(conn))


def test_learning_adds_only_what_is_missing(conn: sqlite3.Connection) -> None:
    learn(conn, CLOCK, Forgotten(("u1",), ("e1",)))
    learn(conn, FixedClock(datetime(2027, 1, 1, tzinfo=UTC)), Forgotten(("u1", "u2"), ("e1", "e2")))
    assert read(conn) == Forgotten(("u1", "u2"), ("e1", "e2"))
    assert conn.execute("SELECT at FROM forgotten WHERE uuid = 'u1'").fetchone()[0][:4] == "2026"
    for bad in (Forgotten(("",), ()), Forgotten(("ok",), ("x" * 101,))):
        with pytest.raises(InvalidOperation):
            learn(conn, CLOCK, bad)
    assert read(conn) == Forgotten(("u1", "u2"), ("e1", "e2"))


def test_what_is_back_is_forgotten_again(conn: sqlite3.Connection, home: Path) -> None:
    """Also when one of them can't go: the others do."""
    facts = [a_fact(conn, f"keeps walrus number {n}") for n in range(3)]
    memory = Memory(conn, CLOCK, UTC)
    project = memory.add_episode(EpisodeKind.PROJECT, "Plots", path="/p", provenance=STATED)
    conn.execute("UPDATE facts SET episode_id = ? WHERE id = 3", (project.id,))
    learn(conn, CLOCK, Forgotten(tuple(sorted((*facts[:2], project.uuid))), ()))
    assert back(conn) == ["f1", "f2", f"e{project.id}"]
    exports = []
    again(conn, home, clock=CLOCK, export=lambda: exports.append(1))
    assert back(conn) == [f"e{project.id}"]
    assert [row[0] for row in conn.execute("SELECT uuid FROM facts")] == [facts[2]]
    assert len(exports) == 2
