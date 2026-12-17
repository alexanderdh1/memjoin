"""`forget`'s database scrub (slice 6 cycle 10): the deletes in one transaction, then the
checkpoint, VACUUM and checkpoint that leave no bytes behind."""

import json
import sqlite3
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path

import pytest

from memjoin.core.calibration import samples
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.errors import StorageError
from memjoin.core.forget import delete, removal_set, scrub_file
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import load_migrations, migrate, packaged_migrations
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
CLOCK = FixedClock(NOW)
STATED = Provenance(Source.STATED)
MARK = "zqxmarker17"  # one FTS token, so it sits contiguously in the shadow tables
PERSON = "Qzvoltrane"  # a person's name: letters only
# The trigram index holds only three-letter pieces, so a raw-byte search can't see its
# leftovers; the rebuild and VACUUM clear it with the rest.


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def conn(path: Path) -> sqlite3.Connection:
    c = connect(path)
    migrate(c, load_migrations(files("memjoin.core.migrations")), backup_dir=None, clock=CLOCK)
    return c


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, CLOCK, UTC)


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, CLOCK)


@pytest.fixture
def tdir(tmp_path: Path) -> Path:
    return tmp_path / "transcripts"


def forget(conn: sqlite3.Connection, ref: str, tdir: Path, **kw: bool) -> None:
    delete(conn, removal_set(conn, ref, transcripts=tdir, **kw), clock=CLOCK)


def raw(path: Path) -> bytes:
    data = path.read_bytes()
    wal = path.with_name(path.name + "-wal")
    return data + (wal.read_bytes() if wal.exists() else b"")


def fts_hits(conn: sqlite3.Connection, word: str) -> int:
    return int(
        conn.execute(
            "SELECT count(*) FROM search_words WHERE search_words MATCH ?", (word,)
        ).fetchone()[0]
    )


def fts_ok(conn: sqlite3.Connection) -> None:
    for table in ("search_words", "search_trigrams"):
        conn.execute(f"INSERT INTO {table} ({table}, rank) VALUES ('integrity-check', 1)")


def session(conn: sqlite3.Connection, ext: str) -> int:
    return (
        Sessions(conn, CLOCK)
        .start(ext, cwd="/w", transcript_src="/src", source=StartSource.STARTUP)
        .id
    )


def test_a_fact_chain_leaves_no_bytes(
    conn: sqlite3.Connection, mem: Memory, path: Path, tdir: Path
) -> None:
    s = session(conn, "a")
    old = mem.add_fact(
        f"uses {MARK} tools daily",
        Category.TOOLING,
        confidence=0.9,
        provenance=Provenance(Source.STATED, session_id=s, excerpt=f"I use {MARK} a lot"),
    ).fact.id
    new = mem.correct_fact(old, provenance=STATED, reason=f"typo {MARK}", text=f"uses {MARK} tools")
    conn.execute("UPDATE sessions SET summary = ? WHERE id = ?", (f"talked about {MARK}", s))
    assert MARK.encode() in raw(path)  # the test can see leftovers
    forget(conn, f"f{new.id}", tdir)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM record_events").fetchone()[0] == 0
    assert conn.execute("SELECT summary FROM sessions WHERE id = ?", (s,)).fetchone()[0] is None
    assert fts_hits(conn, MARK) == 0
    fts_ok(conn)
    assert scrub_file(conn) is True
    assert MARK.encode() not in raw(path)


def test_markers_in_every_kind_of_text_are_gone(
    conn: sqlite3.Connection, mem: Memory, kn: Knowledge, path: Path, tdir: Path
) -> None:
    s = session(conn, "b")
    e = mem.add_episode(EpisodeKind.PROJECT, f"{MARK} diary", provenance=STATED, path="/w/d")
    mem.add_person(PERSON, "co-author", episode_id=e.id, provenance=STATED)
    f = mem.add_fact(
        f"writes {MARK} daily",
        Category.SITUATION,
        confidence=0.9,
        provenance=STATED,
        episode_id=e.id,
    ).fact.id
    mem.retract(RecordKind.FACT, f, provenance=STATED, reason=f"no {MARK}")
    task = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, episode_id, status, started_at, "
        "ended_at, recorded_at) "
        "VALUES (?, ?, 'feature', 'build', ?, 'done', ?, ?, ?)",
        (
            new_uuid(),
            f"{MARK} export",
            e.id,
            format_instant(NOW),
            format_instant(NOW),
            format_instant(NOW),
        ),
    ).lastrowid
    conn.execute(
        "INSERT INTO task_spans (task_id, session_id, started_at, ended_at) VALUES (?, ?, ?, ?)",
        (task, s, format_instant(NOW), format_instant(NOW)),
    )
    forget(conn, f"e{e.id}", tdir, with_dependents=True)
    d = kn.find_or_add_domain("statistics", provenance=STATED)
    c = kn.find_or_add_concept(f"{MARK} test", d.id, provenance=STATED, aliases=[f"{MARK} alias"])
    kn.add_evidence(c.id, "said", "heard_of", note=f"note {MARK}", writer="main", provenance=STATED)
    forget(conn, f"c{c.id}", tdir)
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    fts_ok(conn)
    assert scrub_file(conn) is True
    assert MARK.encode() not in raw(path)
    assert PERSON.encode() not in raw(path)


def test_evidence_delete_recomputes_the_head(
    conn: sqlite3.Connection, kn: Knowledge, tdir: Path
) -> None:
    d = kn.find_or_add_domain("statistics", provenance=STATED)
    c = kn.find_or_add_concept("t-test", d.id, provenance=STATED)
    kn.add_evidence(c.id, "said", "heard_of", note="heard of it", writer="main", provenance=STATED)
    strong = kn.add_evidence(
        c.id, "shown", "can_apply", note="ran one", writer="main", provenance=STATED
    )
    assert kn.concept(c.id).level == "can_apply"
    forget(conn, f"v{strong.id}", tdir)
    assert kn.concept(c.id).level == "heard_of"


def test_a_done_task_leaves_calibration(conn: sqlite3.Connection, tdir: Path) -> None:
    ids = []
    for i in range(3):
        cur = conn.execute(
            "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, status, started_at, "
            "ended_at, active_s, recorded_at) "
            "VALUES (?, ?, 'feature', 'build', 45, 'done', ?, ?, 3000, ?)",
            (
                new_uuid(),
                f"Task {i}",
                format_instant(NOW),
                format_instant(NOW),
                format_instant(NOW),
            ),
        )
        ids.append(cur.lastrowid)
    assert len(samples(conn)[0]) == 3
    forget(conn, f"t{ids[0]}", tdir)
    assert len(samples(conn)[0]) == 2


def finished_task(
    conn: sqlite3.Connection, title: str, *, like: int | None = None, episode: int | None = None
) -> int:
    cur = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, status, started_at, ended_at, "
        "active_s, recorded_at, like_task_id, episode_id) "
        "VALUES (?, ?, 'feature', 'build', 45, 'done', ?, ?, 3000, ?, ?, ?)",
        (
            new_uuid(),
            title,
            format_instant(NOW),
            format_instant(NOW),
            format_instant(NOW),
            like,
            episode,
        ),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_forgetting_a_task_takes_its_predictions(conn: sqlite3.Connection, tdir: Path) -> None:
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    gone, kept = finished_task(conn, "Gone"), finished_task(conn, "Kept")
    for task in (gone, kept):
        conn.execute(
            "INSERT INTO task_predictions (task_id, combined_min) VALUES (?, 12.5)", (task,)
        )
    forget(conn, f"t{gone}", tdir)
    rows = conn.execute("SELECT task_id FROM task_predictions").fetchall()
    assert [r[0] for r in rows] == [kept]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_forgetting_a_task_takes_its_size(conn: sqlite3.Connection, tdir: Path) -> None:
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    gone, kept = finished_task(conn, "Gone"), finished_task(conn, "Kept")
    for task in (gone, kept):
        conn.execute(
            "INSERT INTO task_sizes (task_id, files, lines, tool_calls, turns) "
            "VALUES (?, 1, 2, 3, 4)",
            (task,),
        )
    forget(conn, f"t{gone}", tdir)
    assert [r[0] for r in conn.execute("SELECT task_id FROM task_sizes")] == [kept]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_forgetting_a_named_task_clears_the_like(conn: sqlite3.Connection, tdir: Path) -> None:
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    named = finished_task(conn, "Named")
    other = finished_task(conn, "Other", like=named)
    columns = "uuid, title, kind, status, active_s, recorded_at"
    before = conn.execute(f"SELECT {columns} FROM tasks WHERE id = ?", (other,)).fetchone()
    assert removal_set(conn, f"t{named}", transcripts=tdir).tasks == {named}  # not the other
    forget(conn, f"t{named}", tdir)
    assert conn.execute("SELECT count(*) FROM tasks WHERE id = ?", (named,)).fetchone()[0] == 0
    assert (
        conn.execute("SELECT like_task_id FROM tasks WHERE id = ?", (other,)).fetchone()[0] is None
    )
    after = conn.execute(f"SELECT {columns} FROM tasks WHERE id = ?", (other,)).fetchone()
    assert tuple(after) == tuple(before)
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_forgetting_a_named_task_with_the_one_naming_it(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    """Both in one removal set; the order of the deletes doesn't matter to the set-null."""
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    e = mem.add_episode(EpisodeKind.PROJECT, "plot-app", provenance=STATED)
    named = finished_task(conn, "Named", episode=e.id)
    finished_task(conn, "Other", like=named, episode=e.id)
    forget(conn, f"e{e.id}", tdir, with_dependents=True)
    assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 0
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_a_session_tombstone(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, "c")
    conn.execute("UPDATE sessions SET summary = 'plot app work', read_upto = 7 WHERE id = ?", (s,))
    events = conn.execute("SELECT count(*) FROM time_events WHERE session_id = ?", (s,)).fetchone()[
        0
    ]
    forget(conn, f"s{s}", tdir)
    row = conn.execute("SELECT * FROM sessions WHERE id = ?", (s,)).fetchone()
    assert row["forgotten_at"] == format_instant(NOW)
    assert row["status"] == "skipped"
    assert (row["summary"], row["copied_at"], row["claimed_at"], row["transcript_src"]) == (
        None,
    ) * 4
    assert (row["cwd"], row["read_upto"], row["ended_at"]) == ("/w", 7, None)
    assert (
        conn.execute("SELECT count(*) FROM time_events WHERE session_id = ?", (s,)).fetchone()[0]
        == events
    )


def test_injection_refs_lose_exactly_the_removed_ids(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    s = session(conn, "d")
    gone = mem.add_fact(
        "uses Excel for stats", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    refs = [f"f{gone}0", f"f{gone}", "e1", f"f{gone}"]
    untouched = json.dumps(["e1", "p2"])
    for value in (json.dumps(refs), untouched, json.dumps([f"f{gone}"])):
        conn.execute(
            "INSERT INTO injection_log (uuid, session_id, source, at, tokens, chars, refs) "
            "VALUES (?, ?, 'prompt', ?, 1, 1, ?)",
            (new_uuid(), s, format_instant(NOW), value),
        )
    forget(conn, f"f{gone}", tdir)
    got = [r[0] for r in conn.execute("SELECT refs FROM injection_log ORDER BY id")]
    assert json.loads(got[0]) == [f"f{gone}0", "e1"]
    assert got[1] == untouched
    assert json.loads(got[2]) == []


def test_a_preexisting_violation_does_not_block(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    keep = mem.add_fact(
        "uses git every day", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("UPDATE facts SET episode_id = 999 WHERE id = ?", (keep,))
    conn.execute("PRAGMA foreign_keys = ON")
    gone = mem.add_fact(
        "uses Excel for stats", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    forget(conn, f"f{gone}", tdir)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 1


def test_a_violation_the_delete_makes_rolls_back(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    gone = mem.add_fact(
        "uses Excel for stats", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    keep = mem.add_fact(
        "uses git every day", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    rs = removal_set(conn, f"f{gone}", transcripts=tdir)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("UPDATE facts SET corrects = ? WHERE id = ?", (gone, keep))
    conn.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(StorageError, match="facts → facts") as refused:
        delete(conn, rs, clock=CLOCK)
    assert "Excel" not in str(refused.value)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2
    assert not conn.in_transaction


def test_settings_are_restored(conn: sqlite3.Connection, mem: Memory, tdir: Path) -> None:
    gone = mem.add_fact(
        "uses Excel for stats", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    before = conn.execute("PRAGMA secure_delete").fetchone()[0]
    forget(conn, f"f{gone}", tdir)
    assert conn.execute("PRAGMA secure_delete").fetchone()[0] == before
    assert conn.execute("PRAGMA defer_foreign_keys").fetchone()[0] == 0


def test_refused_inside_a_transaction(conn: sqlite3.Connection, mem: Memory, tdir: Path) -> None:
    gone = mem.add_fact(
        "uses Excel for stats", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    rs = removal_set(conn, f"f{gone}", transcripts=tdir)
    conn.execute("BEGIN")
    with pytest.raises(StorageError, match="transaction"):
        delete(conn, rs, clock=CLOCK)
    with pytest.raises(StorageError, match="transaction"):
        scrub_file(conn)
    conn.execute("ROLLBACK")


def test_a_busy_reader_leaves_wal_bytes_until_finish(
    conn: sqlite3.Connection, mem: Memory, path: Path, tdir: Path
) -> None:
    mem.add_fact(f"uses {MARK} tools daily", Category.TOOLING, confidence=0.9, provenance=STATED)
    reader = connect(path)
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM facts").fetchone()
    gone = conn.execute("SELECT id FROM facts").fetchone()[0]
    forget(conn, f"f{gone}", tdir)
    assert scrub_file(conn) is False
    reader.execute("ROLLBACK")
    reader.close()
    assert scrub_file(conn) is True
    assert MARK.encode() not in raw(path)


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    names = [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        if not r[0].startswith(("search_words", "search_trigrams"))
    ]
    return {n: conn.execute(f"SELECT count(*) FROM {n}").fetchone()[0] for n in names}


def test_idempotent(conn: sqlite3.Connection, mem: Memory, tdir: Path) -> None:
    gone = mem.add_fact(
        "uses Excel for stats", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    rs = removal_set(conn, f"f{gone}", transcripts=tdir)
    delete(conn, rs, clock=CLOCK)
    before = counts(conn)
    delete(conn, rs, clock=CLOCK)
    assert counts(conn) == before
    fts_ok(conn)


def test_runs_on_an_old_schema_backup(
    tmp_path: Path, conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    added = mem.add_fact(
        "uses Excel for stats", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact
    rs = removal_set(conn, f"f{added.id}", transcripts=tdir)
    old = sqlite3.connect(tmp_path / "old.db", autocommit=True)
    old.row_factory = sqlite3.Row
    migrate(old, packaged_migrations()[:4], backup_dir=None, clock=CLOCK)
    old.execute(
        "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
        "VALUES (?, 'uses Excel for stats', 'tooling', 0.9, ?)",
        (added.uuid, format_instant(NOW)),
    )
    delete(old, rs, clock=CLOCK, live=False)
    assert old.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    old.close()


def test_a_locked_file_is_a_busy_scrub(
    conn: sqlite3.Connection, mem: Memory, path: Path, tdir: Path
) -> None:
    """Wave 2, A1.13: a lock was a StorageError, which stopped the flow before the export and
    the `--finish` hint; now it is busy, like a checkpoint a reader holds, and runs again."""
    gone = mem.add_fact(
        "uses Excel for stats", Category.TOOLING, confidence=0.9, provenance=STATED
    ).fact.id
    forget(conn, f"f{gone}", tdir)
    other = connect(path, busy_timeout_ms=0)
    conn.execute("PRAGMA busy_timeout = 0")
    other.execute("BEGIN EXCLUSIVE")
    try:
        assert scrub_file(conn) is False
    finally:
        other.execute("ROLLBACK")
        other.close()
    assert scrub_file(conn) is True
    assert b"Excel" not in raw(path)


def test_an_open_session_becomes_a_skipped_tombstone_without_an_end(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    s = session(conn, "idle")
    forget(conn, f"s{s}", tdir)
    row = conn.execute("SELECT status, ended_at FROM sessions WHERE id = ?", (s,)).fetchone()
    assert tuple(row) == ("skipped", None)
    ends = conn.execute(
        "SELECT count(*) FROM time_events WHERE session_id = ? AND kind = 'end'", (s,)
    ).fetchone()[0]
    assert ends == 0


# --- events another record got from the forgotten one's write (wave 2, A1.R1) ---


def excerpts(conn: sqlite3.Connection) -> list[str]:
    return [
        r[0] for r in conn.execute("SELECT excerpt FROM record_events WHERE excerpt IS NOT NULL")
    ]


def test_forgetting_a_keys_new_holder_takes_the_old_holders_ended_event(
    conn: sqlite3.Connection, mem: Memory, path: Path, tdir: Path
) -> None:
    old = mem.add_fact(
        "lives in Berlin",
        Category.SITUATION,
        key="situation.residence",
        confidence=0.9,
        provenance=Provenance(Source.STATED, excerpt="I live in Berlin"),
    ).fact.id
    later = Memory(conn, FixedClock(datetime(2026, 11, 9, 12, tzinfo=UTC)), UTC)
    new = later.add_fact(
        f"lives in Odense {MARK}",
        Category.SITUATION,
        key="situation.residence",
        confidence=0.9,
        provenance=Provenance(Source.STATED, excerpt=f"moved to Odense {MARK} street"),
    )
    assert new.ended is not None
    assert new.ended.id == old
    forget(conn, f"f{new.fact.id}", tdir)
    assert [r[0] for r in conn.execute("SELECT id FROM facts")] == [old]
    assert excerpts(conn) == ["I live in Berlin"]  # its own created event stays
    assert not any(
        "replaced by" in (r[0] or "") for r in conn.execute("SELECT reason FROM record_events")
    )
    assert scrub_file(conn) is True
    assert MARK.encode() not in raw(path)


def test_forgetting_an_undone_correction_takes_its_corrected_event(
    conn: sqlite3.Connection, mem: Memory, path: Path, tdir: Path
) -> None:
    a = mem.add_fact(
        "4th semester",
        Category.SITUATION,
        confidence=0.9,
        provenance=Provenance(Source.STATED, excerpt="I am in 4th semester"),
    ).fact.id
    b = mem.correct_fact(
        a,
        provenance=Provenance(Source.STATED, excerpt=f"now 5th {MARK}"),
        reason=f"user said {MARK}",
        text="5th semester",
    ).id
    mem.retract(RecordKind.FACT, b, provenance=STATED, reason="run r1 reverted")
    mem.restore(RecordKind.FACT, a, provenance=STATED, reason="run r1 reverted")
    forget(conn, f"f{b}", tdir)
    assert [r[0] for r in conn.execute("SELECT id FROM facts")] == [a]
    actions = [
        r[0]
        for r in conn.execute(
            "SELECT action FROM record_events WHERE fact_id = ? ORDER BY id", (a,)
        )
    ]
    assert actions == ["created", "restored"]
    assert scrub_file(conn) is True
    assert MARK.encode() not in raw(path)


def test_a_surviving_records_own_ended_event_stays(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    # an end the user stated about a fact is not the forgotten record's write
    a = mem.add_fact("uses R", Category.TOOLING, confidence=0.9, provenance=STATED).fact.id
    mem.end(RecordKind.FACT, a, provenance=Provenance(Source.STATED, excerpt="I stopped using R"))
    b = mem.add_fact("uses Go", Category.TOOLING, confidence=0.9, provenance=STATED).fact.id
    forget(conn, f"f{b}", tdir)
    actions = [
        r[0]
        for r in conn.execute(
            "SELECT action FROM record_events WHERE fact_id = ? ORDER BY id", (a,)
        )
    ]
    assert actions == ["created", "ended"]
    assert excerpts(conn) == ["I stopped using R"]


def test_forgetting_an_undone_episode_correction_takes_its_corrected_event(
    conn: sqlite3.Connection, mem: Memory, path: Path, tdir: Path
) -> None:
    a = mem.add_episode(EpisodeKind.EDUCATION, "Biology BSc", provenance=STATED).id
    b = mem.correct_episode(
        a,
        provenance=Provenance(Source.STATED, excerpt=f"it is chemistry {MARK}"),
        reason=f"user said {MARK}",
        title="Chemistry BSc",
    ).id
    mem.retract(RecordKind.EPISODE, b, provenance=STATED, reason="run r1 reverted")
    mem.restore(RecordKind.EPISODE, a, provenance=STATED, reason="run r1 reverted")
    forget(conn, f"e{b}", tdir)
    actions = [
        r[0]
        for r in conn.execute(
            "SELECT action FROM record_events WHERE episode_id = ? ORDER BY id", (a,)
        )
    ]
    assert actions == ["created", "restored"]
    assert scrub_file(conn) is True
    assert MARK.encode() not in raw(path)


def test_a_users_own_end_saying_replaced_by_stays(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    a = mem.add_fact("uses R", Category.TOOLING, confidence=0.9, provenance=STATED).fact.id
    b = mem.add_fact("uses Go", Category.TOOLING, confidence=0.9, provenance=STATED).fact.id
    later = Memory(conn, FixedClock(datetime(2026, 11, 9, 12, tzinfo=UTC)), UTC)
    later.end(RecordKind.FACT, a, provenance=STATED, reason=f"replaced by f{b}")
    forget(conn, f"f{b}", tdir)
    actions = [
        r[0]
        for r in conn.execute(
            "SELECT action FROM record_events WHERE fact_id = ? ORDER BY id", (a,)
        )
    ]
    assert actions == ["created", "ended"]


def test_a_second_correction_in_the_same_second_keeps_its_event(
    conn: sqlite3.Connection, mem: Memory, tdir: Path
) -> None:
    a = mem.add_fact("4th semester", Category.SITUATION, confidence=0.9, provenance=STATED).fact.id
    b = mem.correct_fact(a, provenance=STATED, reason="first try", text="5th semester").id
    mem.retract(RecordKind.FACT, b, provenance=STATED, reason="run r1 reverted")
    mem.restore(RecordKind.FACT, a, provenance=STATED, reason="run r1 reverted")
    c = mem.correct_fact(a, provenance=STATED, reason="second try", text="6th semester").id
    forget(conn, f"f{b}", tdir)  # the clock is frozen: both corrections share one second
    reasons = [
        r[0]
        for r in conn.execute(
            "SELECT reason FROM record_events WHERE fact_id = ? AND action = 'corrected'", (a,)
        )
    ]
    assert reasons == ["second try"]
    assert c in [r[0] for r in conn.execute("SELECT id FROM facts")]


def test_a_projects_folders_go_with_it(
    conn: sqlite3.Connection, mem: Memory, tmp_path: Path
) -> None:
    """Every version's, also those that were taken away; another project's stay."""
    e = mem.add_episode(EpisodeKind.PROJECT, MARK, provenance=STATED, path="/a").id
    other = mem.add_episode(EpisodeKind.PROJECT, "Other", provenance=STATED, path="/b").id
    for owner, folder in ((e, "/a2"), (e, "/a3"), (other, "/b2")):
        mem.add_folder(owner, folder, provenance=STATED)
    mem.end_folder(e, "/a3")
    new = mem.correct_episode(e, provenance=STATED, reason="moved", path="/a4").id
    mem.add_folder(new, "/a5", provenance=STATED)
    delete(conn, removal_set(conn, f"e{new}", transcripts=tmp_path), clock=CLOCK)
    assert [r[0] for r in conn.execute("SELECT path FROM project_folders")] == ["/b2"]
