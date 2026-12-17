"""`memjoin forget` as one resumable flow (slice 6 cycle 12a)."""

import json
import sqlite3
import sys
import threading
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.core import forget_flow
from memjoin.core.backups import BackupBusyError, backup_lock
from memjoin.core.blanking import BLANK
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.errors import InvalidOperation, StorageError
from memjoin.core.forget_files import LockLostError
from memjoin.core.forget_flow import PENDING_NAME, Step, abort, finish, forget, pending
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import FORGET_LOG
from memjoin.core.sessions import LEASE, Sessions, StartSource
from memjoin.core.transcripts import TRANSCRIPT_LOCK

NOW = datetime(2026, 11, 6, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
MARK = "zqxflowmarker"
STATED = Provenance(Source.STATED)


class Export:
    def __init__(self, fail: int = 0) -> None:
        self.calls = 0
        self.fail = fail

    def __call__(self) -> None:
        self.calls += 1
        if self.calls <= self.fail:
            raise RuntimeError("export broke")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "home"
    (h / "transcripts").mkdir(parents=True)
    (h / "backups").mkdir()
    return h


@pytest.fixture
def conn(home: Path) -> sqlite3.Connection:
    c = connect(home / "memory.db")
    migrate(c, packaged_migrations(), backup_dir=None, clock=CLOCK)
    return c


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, CLOCK, UTC)


def chain(mem: Memory, conn: sqlite3.Connection, home: Path) -> tuple[int, list[str]]:
    """A corrected fact chain holding the marker, quoted in a session's copy; returns the
    head's id and every version's uuid."""
    s = (
        Sessions(conn, CLOCK)
        .start("ext1", cwd="/w", transcript_src=None, source=StartSource.STARTUP)
        .id
    )
    old = mem.add_fact(
        f"uses {MARK} daily",
        Category.TOOLING,
        confidence=0.9,
        provenance=Provenance(Source.STATED, session_id=s, excerpt=f"I use {MARK}"),
    ).fact
    new = mem.correct_fact(old.id, provenance=STATED, reason="typo", text=f"uses {MARK} a lot")
    line = json.dumps({"type": "user", "uuid": "u1", "message": {"content": f"I use {MARK} daily"}})
    (home / "transcripts" / "ext1.jsonl").write_text(line + "\n")
    return new.id, [old.uuid, new.uuid]


def backup(conn: sqlite3.Connection, home: Path, name: str = "memory-2026-11-05.db") -> Path:
    target = home / "backups" / name
    conn.execute("VACUUM INTO ?", (str(target),))
    plain = sqlite3.connect(target)
    plain.execute("PRAGMA journal_mode = DELETE")
    plain.close()
    return target


def raw(home: Path) -> bytes:
    db = home / "memory.db"
    wal = home / "memory.db-wal"
    return db.read_bytes() + (wal.read_bytes() if wal.exists() else b"")


def go(
    conn: sqlite3.Connection, home: Path, ref: str, export: Export | None = None, **kw: Any
) -> forget_flow.ForgetReport:
    kw.setdefault("with_dependents", False)
    return forget(conn, home, ref, clock=CLOCK, export=export or Export(), wait_s=0, **kw)


def resume(
    conn: sqlite3.Connection, home: Path, export: Export | None = None
) -> forget_flow.ForgetReport:
    return finish(conn, home, clock=CLOCK, export=export or Export(), wait_s=0)


def log_lines(home: Path) -> list[str]:
    path = home / FORGET_LOG
    return path.read_text().splitlines() if path.exists() else []


def run_row(conn: sqlite3.Connection, started: datetime) -> None:
    conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, provider) VALUES (?, ?, 'cc-skill')",
        (f"r-{started.timestamp()}", format_instant(started)),
    )


# --- the whole flow ---


def test_a_forget_reaches_every_copy(conn: sqlite3.Connection, mem: Memory, home: Path) -> None:
    head, uuids = chain(mem, conn, home)
    copy = backup(conn, home)
    export = Export()
    report = go(conn, home, f"f{head}", export)
    assert report.done
    assert report.step is Step.EXPORTED
    assert (home / "transcripts" / "ext1.jsonl").read_text().strip() == BLANK
    assert report.transcripts.lines == 1
    assert report.backups.cleaned == (copy.name,)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    assert MARK.encode() not in raw(home)
    assert MARK.encode() not in copy.read_bytes()
    lines = log_lines(home)
    assert sorted(line.split()[-1] for line in lines) == sorted(uuids)
    assert all(line.split()[1:3] == ["forgotten", "fact"] for line in lines)
    assert MARK not in "".join(lines)
    assert not (home / PENDING_NAME).exists()
    assert export.calls == 1


def test_a_failed_export_leaves_a_pending_file_without_text(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    head, _ = chain(mem, conn, home)
    report = go(conn, home, f"f{head}", Export(fail=1))
    assert (report.done, report.step, report.export_error) == (False, Step.SCRUBBED, "RuntimeError")
    data = (home / PENDING_NAME).read_bytes()
    assert MARK.encode() not in data
    assert set(json.loads(data)) == {
        "version",
        "ref",
        "with_dependents",
        "step",
        "started_at",
        "records",
        "ids",
    }
    state = pending(home)
    assert state is not None
    assert state.step is Step.SCRUBBED


def test_finish_exports_without_deleting_again(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, _ = chain(mem, conn, home)
    go(conn, home, f"f{head}", Export(fail=1))
    monkeypatch.setattr(forget_flow, "delete", lambda *a, **k: pytest.fail("deleted again"))
    export = Export()
    report = resume(conn, home, export)
    assert report.done
    assert export.calls == 1
    assert pending(home) is None


def test_a_crash_before_the_delete_is_finished_later(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, _ = chain(mem, conn, home)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"f{head}")
    state = pending(home)
    assert state is not None
    assert state.step is Step.GATHERED
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2
    with backup_lock(home / "backups"), backup_lock(home / TRANSCRIPT_LOCK):
        pass  # both released
    monkeypatch.undo()
    assert resume(conn, home).done
    assert MARK.encode() not in raw(home)


def test_a_crash_after_the_delete_is_seen_by_its_uuids(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, uuids = chain(mem, conn, home)
    old_copy = backup(conn, home, "memory-2026-11-04.db").read_bytes()
    real = forget_flow._save
    crashed: list[int] = []

    def save(h: Path, state: forget_flow.Pending) -> None:
        if state.step is Step.DELETED and not crashed:
            crashed.append(1)
            raise OSError("power")
        real(h, state)

    monkeypatch.setattr(forget_flow, "_save", save)
    with pytest.raises(OSError, match="power"):
        go(conn, home, f"f{head}")
    assert len(log_lines(home)) == 2  # logged before the crash
    # A copy that still holds the records and their events (here: put back by hand).
    (home / "backups" / "memory-2026-11-04.db").write_bytes(old_copy)
    report = resume(conn, home)
    assert report.done
    assert sorted(line.split()[-1] for line in log_lines(home)) == sorted(uuids)  # once each
    # Without event ids, its events would dangle: the copy is removed, not cleaned.
    assert report.backups.deleted == ("memory-2026-11-04.db",)


def test_a_busy_scrub_still_exports_and_finishes_later(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    head, _ = chain(mem, conn, home)
    reader = connect(home / "memory.db")
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM facts").fetchone()
    export = Export()
    report = go(conn, home, f"f{head}", export)
    assert (report.done, report.step, report.scrub_busy) == (False, Step.DELETED, True)
    assert export.calls == 1  # the readable export never keeps the text
    reader.execute("ROLLBACK")
    reader.close()
    assert resume(conn, home, export).done
    assert export.calls == 2
    assert MARK.encode() not in raw(home)


def test_a_locked_rewrite_is_a_busy_scrub_too(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2, A1.13: a `VACUUM` that met a lock raised, so the export never ran and the
    report gave no `--finish` hint, though the pending file said `deleted`. (A real write
    lock stops the delete before it, so only the rewrite is made to fail here.)"""
    head, _ = chain(mem, conn, home)
    vacuum_fails(monkeypatch, "database is locked")
    export = Export()
    report = go(conn, home, f"f{head}", export)
    assert (report.done, report.step, report.scrub_busy) == (False, Step.DELETED, True)
    assert export.calls == 1
    assert (home / PENDING_NAME).is_file()
    monkeypatch.undo()
    assert resume(conn, home, export).done
    assert export.calls == 2  # once per run, as for a busy checkpoint
    assert MARK.encode() not in raw(home)


class _VacuumFails:
    """A connection whose `VACUUM` raises; everything else goes to the real one."""

    def __init__(self, inner: sqlite3.Connection, message: str) -> None:
        self.inner, self.message, self.in_transaction = inner, message, False

    def execute(self, sql: str, *args: Any) -> Any:
        if sql == "VACUUM":
            raise sqlite3.OperationalError(self.message)
        return self.inner.execute(sql, *args)


def vacuum_fails(monkeypatch: pytest.MonkeyPatch, message: str) -> None:
    from memjoin.core import forget as forget_module

    real = forget_module.scrub_file
    monkeypatch.setattr(
        forget_flow,
        "scrub_file",
        lambda c: real(_VacuumFails(c, message)),  # type: ignore[arg-type]
    )


def test_another_rewrite_error_still_stops_and_names_finish(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, _ = chain(mem, conn, home)
    vacuum_fails(monkeypatch, "disk I/O error")
    with pytest.raises(StorageError, match="--finish") as raised:
        go(conn, home, f"f{head}", Export())
    assert isinstance(raised.value.__cause__, sqlite3.OperationalError)


# --- what was shown is what goes (wave 2, A1.5) ---


def shown(conn: sqlite3.Connection, home: Path, ref: str) -> tuple[str, ...]:
    from memjoin.core.forget import removal_set, removed_refs

    rs = removal_set(conn, ref, transcripts=home / "transcripts", with_dependents=True)
    return tuple(sorted(removed_refs(rs)))


def test_a_record_added_after_the_question_refuses_the_forget(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    e = mem.add_episode(EpisodeKind.PROJECT, "diary", provenance=STATED, path="/w/d").id
    mem.add_fact(
        "writes daily", Category.SITUATION, confidence=0.9, provenance=STATED, episode_id=e
    )
    seen = shown(conn, home, f"e{e}")
    late = mem.add_fact(
        "writes nightly", Category.SITUATION, confidence=0.9, provenance=STATED, episode_id=e
    ).fact.id
    with pytest.raises(InvalidOperation, match="changed since they were shown"):
        go(conn, home, f"e{e}", with_dependents=True, expected=seen)
    assert not (home / PENDING_NAME).exists()
    assert mem.fact(late).text == "writes nightly"  # nothing deleted


def test_a_record_gone_since_the_question_refuses_too(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    e = mem.add_episode(EpisodeKind.PROJECT, "diary", provenance=STATED, path="/w/d").id
    f = mem.add_fact(
        "writes daily", Category.SITUATION, confidence=0.9, provenance=STATED, episode_id=e
    ).fact.id
    seen = shown(conn, home, f"e{e}")
    assert go(conn, home, f"f{f}").done  # another forget took one of them
    with pytest.raises(InvalidOperation, match="changed since they were shown"):
        go(conn, home, f"e{e}", with_dependents=True, expected=seen)
    assert go(conn, home, f"e{e}", with_dependents=True, expected=shown(conn, home, f"e{e}")).done


def test_the_same_records_are_forgotten_as_shown(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    e = mem.add_episode(EpisodeKind.PROJECT, "diary", provenance=STATED, path="/w/d").id
    mem.add_fact(
        "writes daily", Category.SITUATION, confidence=0.9, provenance=STATED, episode_id=e
    )
    seen = shown(conn, home, f"e{e}")
    assert go(conn, home, f"e{e}", with_dependents=True, expected=seen).done


# --- refusals ---


def test_an_unfinished_forget_blocks_a_new_one(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    head, _ = chain(mem, conn, home)
    other = mem.add_fact(
        "likes worked examples", Category.LEARNING, confidence=0.8, provenance=STATED
    ).fact.id
    go(conn, home, f"f{head}", Export(fail=1))
    with pytest.raises(InvalidOperation, match="--finish"):
        go(conn, home, f"f{other}")


def test_the_pending_check_is_repeated_under_the_locks(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, _ = chain(mem, conn, home)
    real = forget_flow._locks

    def sneaky(h: Path, wait_s: float) -> Any:
        (h / PENDING_NAME).write_bytes(
            forget_flow._encode(forget_flow.Pending("f99", False, Step.GATHERED, "x", (), ()))
        )
        return real(h, wait_s)

    monkeypatch.setattr(forget_flow, "_locks", sneaky)
    with pytest.raises(InvalidOperation, match="--finish"):
        go(conn, home, f"f{head}")
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2


@pytest.mark.parametrize(
    ("age", "refused"),
    [
        (LEASE - timedelta(seconds=1), True),
        (LEASE, True),
        (LEASE + timedelta(seconds=1), False),  # a crash: expire will fail it
    ],
)
def test_a_running_consolidation_blocks(
    conn: sqlite3.Connection, mem: Memory, home: Path, age: timedelta, refused: bool
) -> None:
    head, _ = chain(mem, conn, home)
    run_row(conn, NOW - age)
    if refused:
        with pytest.raises(InvalidOperation, match="running"):
            go(conn, home, f"f{head}")
        assert pending(home) is None
    else:
        assert go(conn, home, f"f{head}").done


def test_nothing_to_finish(conn: sqlite3.Connection, mem: Memory, home: Path) -> None:
    with pytest.raises(InvalidOperation, match="no unfinished"):
        resume(conn, home)
    head, _ = chain(mem, conn, home)
    go(conn, home, f"f{head}")
    with pytest.raises(InvalidOperation, match="no unfinished"):
        resume(conn, home)


def test_an_open_transaction_is_refused_before_anything(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    head, _ = chain(mem, conn, home)
    conn.execute("BEGIN")
    with pytest.raises(StorageError, match="transaction"):
        go(conn, home, f"f{head}")
    conn.execute("ROLLBACK")
    assert pending(home) is None
    assert (home / "transcripts" / "ext1.jsonl").read_text().strip() != BLANK


@pytest.mark.parametrize("ref", ["f999", "x1", "e{episode}", "d{domain}"])
def test_a_refused_ref_writes_nothing(
    conn: sqlite3.Connection, mem: Memory, home: Path, ref: str
) -> None:
    episode = mem.add_episode(EpisodeKind.EDUCATION, "Bachelor project", provenance=STATED).id
    mem.add_fact(
        "writes in LaTeX", Category.TOOLING, confidence=0.9, provenance=STATED, episode_id=episode
    )
    conn.execute(
        "INSERT INTO domains (uuid, name, recorded_at) VALUES ('dom', 'stats', ?)",
        (format_instant(NOW),),
    )
    domain = conn.execute("SELECT id FROM domains").fetchone()[0]
    mem.add_fact(
        "prefers examples", Category.LEARNING, confidence=0.8, provenance=STATED, domain_id=domain
    )
    with pytest.raises((InvalidOperation, LookupError)):
        go(conn, home, ref.format(episode=episode, domain=domain))
    assert pending(home) is None
    with backup_lock(home / "backups"), backup_lock(home / TRANSCRIPT_LOCK):
        pass


# --- locks ---


@pytest.mark.parametrize("held", ["transcripts", "backups"])
def test_a_busy_lock_writes_nothing_and_releases_the_other(
    conn: sqlite3.Connection, mem: Memory, home: Path, held: str
) -> None:
    head, _ = chain(mem, conn, home)
    folder = home / TRANSCRIPT_LOCK if held == "transcripts" else home / "backups"
    with backup_lock(folder), pytest.raises(BackupBusyError):
        go(conn, home, f"f{head}")
    assert pending(home) is None
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2
    with backup_lock(home / "backups"), backup_lock(home / TRANSCRIPT_LOCK):
        pass


def test_a_lock_freed_while_waiting_is_taken(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    head, _ = chain(mem, conn, home)
    stack = ExitStack()
    stack.enter_context(backup_lock(home / "backups"))
    timer = threading.Timer(0.3, stack.close)
    timer.start()
    try:
        report = forget(
            conn, home, f"f{head}", with_dependents=False, clock=CLOCK, export=Export(), wait_s=5
        )
    finally:
        timer.join()
    assert report.done


def test_a_lost_lock_mid_way_can_be_finished(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, _ = chain(mem, conn, home)

    def lost(*_: object, **__: object) -> None:
        raise LockLostError("the transcripts lock was taken over")

    monkeypatch.setattr(forget_flow, "blank_transcripts", lost)
    with pytest.raises(LockLostError):
        go(conn, home, f"f{head}")
    monkeypatch.undo()
    assert resume(conn, home).done


# --- sessions, dependents and drift ---


def test_a_session_and_a_crash_at_gathered(
    conn: sqlite3.Connection, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = Sessions(conn, CLOCK)
    sessions.start("ext3", cwd="/w", transcript_src=None, source=StartSource.STARTUP)
    s = sessions.get("ext3")
    (home / "transcripts" / "ext3.jsonl").write_text('{"type":"user","uuid":"x1"}\n')

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"s{s.id}")
    monkeypatch.undo()
    report = resume(conn, home)
    assert report.done
    assert not (home / "transcripts" / "ext3.jsonl").exists()
    row = conn.execute("SELECT forgotten_at FROM sessions WHERE id = ?", (s.id,)).fetchone()
    assert row[0] == format_instant(NOW)
    assert [line.split()[2] for line in log_lines(home)] == ["session"]


def test_a_session_with_what_was_learned_and_a_crash_at_gathered(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`forget s41 --with-dependents` (owner, 2026-11-18): the records learned only from it go
    with it, also when `--finish` resumes; another session's fact stays."""
    sessions = Sessions(conn, CLOCK)
    for ext in ("ext4", "ext5"):
        sessions.start(ext, cwd="/w", transcript_src=None, source=StartSource.STARTUP)
    s, other = sessions.get("ext4"), sessions.get("ext5")
    (home / "transcripts" / "ext4.jsonl").write_text('{"type":"user","uuid":"x4"}\n')
    for text, sid in (("nurse, moving to Berlin", s.id), ("uses git daily", other.id)):
        mem.add_fact(
            text,
            Category.SITUATION,
            confidence=0.9,
            provenance=Provenance(Source.STATED, session_id=sid),
        )

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"s{s.id}", with_dependents=True)
    monkeypatch.undo()
    assert resume(conn, home).done
    assert [r[0] for r in conn.execute("SELECT text FROM facts")] == ["uses git daily"]
    row = conn.execute("SELECT forgotten_at FROM sessions WHERE id = ?", (s.id,)).fetchone()
    assert row[0] == format_instant(NOW)
    assert sorted(line.split()[2] for line in log_lines(home)) == ["fact", "session"]


def test_dependents_are_kept_on_resume(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = mem.add_episode(EpisodeKind.EDUCATION, "Bachelor project", provenance=STATED).id
    mem.add_fact(
        "writes in LaTeX daily",
        Category.TOOLING,
        confidence=0.9,
        provenance=STATED,
        episode_id=episode,
    )

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"e{episode}", with_dependents=True)
    monkeypatch.undo()
    assert resume(conn, home).done
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0


def test_a_set_that_grew_is_refused_and_can_be_aborted(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = mem.add_episode(EpisodeKind.EDUCATION, "Bachelor project", provenance=STATED).id
    mem.add_fact(
        "writes in LaTeX daily",
        Category.TOOLING,
        confidence=0.9,
        provenance=STATED,
        episode_id=episode,
    )

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"e{episode}", with_dependents=True)
    monkeypatch.undo()
    mem.add_fact(
        "meets the supervisor weekly",
        Category.SITUATION,
        confidence=0.9,
        provenance=STATED,
        episode_id=episode,
    )
    with pytest.raises(InvalidOperation, match="--abort"):
        resume(conn, home)
    assert abort(conn, home).ref == f"e{episode}"
    assert pending(home) is None
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2


def test_a_new_dependent_without_the_flag_needs_an_abort(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = mem.add_episode(EpisodeKind.EDUCATION, "Bachelor project", provenance=STATED).id

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"e{episode}")
    monkeypatch.undo()
    mem.add_fact(
        "writes in LaTeX daily",
        Category.TOOLING,
        confidence=0.9,
        provenance=STATED,
        episode_id=episode,
    )
    with pytest.raises(InvalidOperation):
        resume(conn, home)
    abort(conn, home)
    assert pending(home) is None


def test_abort_is_refused_after_the_delete(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    head, _ = chain(mem, conn, home)
    go(conn, home, f"f{head}", Export(fail=1))
    with pytest.raises(InvalidOperation, match="--finish"):
        abort(conn, home)


def test_a_partly_live_set_is_not_taken_as_deleted(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, uuids = chain(mem, conn, home)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"f{head}")
    monkeypatch.undo()
    # One version disappears by other means; the other is live, so the flow runs again.
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DELETE FROM record_events")
    conn.execute("UPDATE facts SET corrected_by = NULL, record_status = 'current', corrects = NULL")
    conn.execute("DELETE FROM facts WHERE uuid = ?", (uuids[0],))
    conn.execute("PRAGMA foreign_keys = ON")
    assert resume(conn, home).done
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0


# --- the pending file ---


@pytest.mark.parametrize(
    "content",
    [
        b"{not json",
        b'{"version": 1}',
        json.dumps(
            {
                "version": 1,
                "ref": "f1",
                "with_dependents": False,
                "step": "flying",
                "started_at": "x",
                "records": [],
                "ids": [],
            }
        ).encode(),
        json.dumps(
            {
                "version": 1,
                "ref": 5,
                "with_dependents": False,
                "step": "gathered",
                "started_at": "x",
                "records": [],
                "ids": [],
            }
        ).encode(),
        json.dumps(
            {
                "version": 1,
                "ref": "f1",
                "with_dependents": False,
                "step": "gathered",
                "started_at": "x",
                "records": [["planet", "u"]],
                "ids": [],
            }
        ).encode(),
    ],
)
def test_a_damaged_pending_file_is_named(
    conn: sqlite3.Connection, home: Path, content: bytes
) -> None:
    (home / PENDING_NAME).write_bytes(content)
    with pytest.raises(StorageError, match=PENDING_NAME):
        pending(home)
    with pytest.raises(StorageError, match=PENDING_NAME):
        resume(conn, home)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_pending_file_is_private(conn: sqlite3.Connection, mem: Memory, home: Path) -> None:
    head, _ = chain(mem, conn, home)
    go(conn, home, f"f{head}", Export(fail=1))
    assert (home / PENDING_NAME).stat().st_mode & 0o777 == 0o600


def test_the_report_names_what_it_cant_reach(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    fact = mem.add_fact("uses R", Category.TOOLING, confidence=0.9, provenance=STATED).fact.id
    report = go(conn, home, f"f{fact}")
    assert report.unscannable == 1


def test_a_copy_that_slips_in_before_the_delete_is_cleaned(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, _ = chain(mem, conn, home)
    from memjoin.core.forget import delete as real

    def delete_and_copy(c: sqlite3.Connection, *a: Any, **k: Any) -> None:
        backup(c, home, "memory-2026-11-06.db")  # made from the rows still there
        real(c, *a, **k)

    monkeypatch.setattr(forget_flow, "delete", delete_and_copy)
    report = go(conn, home, f"f{head}")
    assert "memory-2026-11-06.db" in report.backups.cleaned
    assert MARK.encode() not in (home / "backups" / "memory-2026-11-06.db").read_bytes()


def test_the_report_names_an_open_session(conn: sqlite3.Connection, home: Path) -> None:
    sessions = Sessions(conn, CLOCK)
    s = sessions.start("ext4", cwd="/w", transcript_src=None, source=StartSource.STARTUP).id
    assert go(conn, home, f"s{s}").open_session


def test_abort_checks_again_under_the_locks(
    conn: sqlite3.Connection, mem: Memory, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, _ = chain(mem, conn, home)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"f{head}")
    monkeypatch.undo()
    real = forget_flow._locks

    def finish_meanwhile(h: Path, wait_s: float) -> Any:
        monkeypatch.setattr(forget_flow, "_locks", real)
        resume(conn, h, Export(fail=1))  # another process got there first: now SCRUBBED
        return real(h, wait_s)

    monkeypatch.setattr(forget_flow, "_locks", finish_meanwhile)
    with pytest.raises(InvalidOperation, match="--finish"):
        abort(conn, home, wait_s=0)
    assert pending(home) is not None


def test_a_pending_path_that_cant_be_read_is_named(home: Path) -> None:
    (home / PENDING_NAME).mkdir()
    with pytest.raises(StorageError, match=PENDING_NAME):
        pending(home)


def test_a_leftover_temp_pending_file_is_removed(
    conn: sqlite3.Connection, mem: Memory, home: Path
) -> None:
    left = home / f".{PENDING_NAME}.abc.tmp"
    left.write_text("{}")
    head, _ = chain(mem, conn, home)
    go(conn, home, f"f{head}", Export(fail=1))
    assert not left.exists()


# --- hand times (phase 5 time check): a forgotten task's blocks go too ---


def hand_timed(conn: sqlite3.Connection, home: Path) -> tuple[int, str]:
    """A task with two hand times, beside another task's; returns its id and the other's uuid."""
    from memjoin.core.hand_times import note_hand_time
    from memjoin.core.ids import new_uuid

    ids = []
    for _ in range(2):
        conn.execute(
            "INSERT INTO tasks (uuid, title, kind, mode, declared_s, status, started_at, "
            "ended_at, recorded_at, pace) VALUES (?, 'x', 'feature', 'build', 0, 'done', "
            "'2026-11-06T09:00:00Z', '2026-11-06T09:00:00Z', '2026-11-06T09:00:00Z', 'claude')",
            (new_uuid(),),
        )
        ids.append(conn.execute("SELECT max(id) FROM tasks").fetchone()[0])
    conn.commit()
    for task_id in (ids[0], ids[1], ids[0]):
        note_hand_time(conn, home, f"t{task_id}", "09:00", "10:00", clock=CLOCK, zone=UTC)
    other = conn.execute("SELECT uuid FROM tasks WHERE id = ?", (ids[1],)).fetchone()[0]
    return ids[0], other


def hand_uuids(home: Path) -> list[str]:
    import tomllib

    from memjoin.core.hand_times import HAND_TIMES

    data = tomllib.loads((home / HAND_TIMES).read_text(encoding="utf-8"))
    return [block["task_uuid"] for block in data.get("timed", [])]


def test_a_forgotten_tasks_hand_times_go(conn: sqlite3.Connection, home: Path) -> None:
    task_id, other = hand_timed(conn, home)
    assert go(conn, home, f"t{task_id}").done
    assert hand_uuids(home) == [other]
    assert resume_nothing(home)


def resume_nothing(home: Path) -> bool:
    return pending(home) is None


def test_a_crash_after_the_delete_still_drops_the_hand_times(
    conn: sqlite3.Connection, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id, other = hand_timed(conn, home)

    def boom(*_: object) -> bool:
        raise OSError("power")

    monkeypatch.setattr(forget_flow, "drop_hand_times", boom)
    with pytest.raises(OSError, match="power"):
        go(conn, home, f"t{task_id}")
    state = pending(home)
    assert state is not None
    assert state.step is Step.DELETED
    assert len(hand_uuids(home)) == 3  # not yet
    monkeypatch.undo()
    assert resume(conn, home).done
    assert hand_uuids(home) == [other]
    assert resume_nothing(home)


def test_a_crash_before_the_delete_keeps_the_hand_times_until_finished(
    conn: sqlite3.Connection, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id, other = hand_timed(conn, home)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    with pytest.raises(OSError, match="disk"):
        go(conn, home, f"t{task_id}")
    assert len(hand_uuids(home)) == 3  # nothing deleted yet, so nothing dropped
    monkeypatch.undo()
    assert resume(conn, home).done
    assert hand_uuids(home) == [other]


def test_a_hand_times_file_that_names_the_task_oddly_stops_the_forget(
    conn: sqlite3.Connection, home: Path
) -> None:
    from memjoin.core.hand_times import HAND_TIMES

    task_id, _ = hand_timed(conn, home)
    uuid = conn.execute("SELECT uuid FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]
    path = home / HAND_TIMES
    path.write_text(path.read_text(encoding="utf-8") + f'\n[x]\ntask_uuid = "{uuid}"\n')
    with pytest.raises(StorageError, match="hand-times"):
        go(conn, home, f"t{task_id}")
    state = pending(home)
    assert state is not None  # `--finish` after the owner fixes the file
    path.write_text(path.read_text(encoding="utf-8").replace("[x]\n", "[x]\nold_"))
    assert resume(conn, home).done
