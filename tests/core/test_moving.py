"""One live memory, wherever it is (plan 0015, slice 7b)."""

import shutil
import sqlite3
import threading
import time
from collections import namedtuple
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.adapters.cli.applying import Lines, add_lines
from memjoin.core import moving
from memjoin.core.backups import BackupBusyError, backup_lock
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.config import load_config, with_server
from memjoin.core.db import MOVED, connect, joined, transaction
from memjoin.core.devices import Devices
from memjoin.core.errors import InvalidOperation, MovedError, StorageError
from memjoin.core.forget import delete, removal_set
from memjoin.core.forget_files import _record
from memjoin.core.forget_flow import PENDING_NAME
from memjoin.core.forget_here import old_memory
from memjoin.core.migrate import migrate, packaged_migrations, schema_version
from memjoin.core.moving import active, bring_home, come_back, moved_to, retire
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.transcripts import TRANSCRIPT_LOCK

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
DAY = date(2026, 12, 16)
LATEST = len(packaged_migrations())


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    (home / "transcripts").mkdir(parents=True)
    (home / "transcripts" / "a.jsonl").write_bytes(b'{"a": 1}\n')
    (home / "transcripts" / "notes.txt").write_bytes(b"no transcript")
    return home


@pytest.fixture
def conn(home: Path) -> sqlite3.Connection:
    conn = connect(home / "memory.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=CLOCK)
    return conn


def start(conn: sqlite3.Connection, ext_id: str, ago: timedelta, device: int | None = None) -> None:
    sessions = Sessions(conn, FixedClock(NOW - ago), device=device)
    sessions.start(ext_id, cwd="/x", transcript_src=None, source=StartSource.STARTUP)


def version(path: Path) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])


def test_the_copy_is_live_and_the_old_one_is_not(
    conn: sqlite3.Connection, home: Path, tmp_path: Path
) -> None:
    start(conn, "s", timedelta(days=1))
    copied = retire(conn, home, "srv", tmp_path / "move", CLOCK)
    assert (copied.sessions, copied.transcripts) == (1, 1)
    files = sorted(p.relative_to(tmp_path / "move").as_posix() for p in tmp_path.glob("move/**/*"))
    assert files == ["copy-for.txt", "memory.db", "transcripts", "transcripts/a.jsonl"]
    assert (tmp_path / "move" / "transcripts" / "a.jsonl").read_bytes() == b'{"a": 1}\n'
    assert version(tmp_path / "move" / "memory.db") == LATEST
    header = (tmp_path / "move" / "memory.db").read_bytes()[:20]
    assert header[18:20] == b"\x01\x01"  # no WAL: the file is all there is
    assert schema_version(conn) == MOVED + LATEST
    assert moved_to(home) == "srv"
    for enter in (transaction, joined):
        with pytest.raises(MovedError), enter(conn):
            pytest.fail("a write")
        assert not conn.in_transaction
    for write in (
        lambda: delete(conn, removal_set(conn, "s1", transcripts=home), clock=CLOCK),
        lambda: _record(conn, [], set()),
        lambda: add_lines(conn, home, "o1", "s", Lines(0, ("{}",))),
    ):
        with pytest.raises(MovedError):
            write()
    with pytest.raises(MovedError):
        migrate(conn, packaged_migrations(), backup_dir=None, clock=CLOCK)
    with pytest.raises(MovedError):
        retire(conn, home, "srv", tmp_path / "again", CLOCK)
    assert moved_to(home) == "srv"
    with closing(connect(tmp_path / "move" / "memory.db")) as copy, transaction(copy):
        pass


def test_and_back(conn: sqlite3.Connection, home: Path, tmp_path: Path) -> None:
    assert not come_back(conn, home)
    retire(conn, home, "srv", tmp_path / "move", CLOCK)
    assert come_back(conn, home)
    assert schema_version(conn) == LATEST
    assert moved_to(home) is None
    start(conn, "s", timedelta())
    assert not come_back(conn, home)


def test_nothing_is_lost_while_others_write(
    conn: sqlite3.Connection, home: Path, tmp_path: Path
) -> None:
    """Each answered item is in the copy, and each later one is refused."""
    Devices(conn, CLOCK).add("o1", "pc")
    answered, refused = [], []
    going = threading.Event()

    def write() -> None:
        with closing(connect(home / "memory.db", busy_timeout_ms=10_000)) as mine:
            for seq in range(1, 100_000):
                try:
                    Devices(mine, CLOCK).apply("o1", seq, seq - 1, lambda device: {})
                except MovedError:
                    refused.append(seq)
                    return
                answered.append(seq)
                time.sleep(0.001)  # SQLite gives a waiting one no turn of its own
                if seq == 20:
                    going.set()

    thread = threading.Thread(target=write)
    thread.start()
    assert going.wait(20)
    conn.execute("PRAGMA busy_timeout = 10000")
    retire(conn, home, "srv", tmp_path / "move", CLOCK)
    thread.join(20)
    with closing(sqlite3.connect(tmp_path / "move" / "memory.db")) as copy:
        there = [row[0] for row in copy.execute("SELECT seq FROM applied ORDER BY seq")]
    assert there == answered
    assert refused == [answered[-1] + 1]


def test_what_stops_it(
    conn: sqlite3.Connection, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(text: str, folder: str = "move", to: str = "srv") -> None:
        def names() -> list[Path]:
            return sorted(p for p in tmp_path.rglob("*") if "locks" not in p.parts)

        before = names()
        with pytest.raises(InvalidOperation, match=text):
            retire(conn, home, to, tmp_path / folder, CLOCK)
        assert schema_version(conn) == LATEST
        assert names() == before
        assert moved_to(home) is None
        assert not (tmp_path / "move").exists()

    refused("exists already", folder="home")
    (tmp_path / "half.part").mkdir()
    refused("cut off: delete it", folder="half")
    assert (tmp_path / "half.part").is_dir()
    refused("not a folder", folder="none/move")
    for name in ("", "-x", "a b", "x\ny"):
        refused("name is letters", to=name)
    (home / PENDING_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises((InvalidOperation, StorageError)):
        retire(conn, home, "srv", tmp_path / "move", CLOCK)
    assert schema_version(conn) == LATEST
    (home / PENDING_NAME).unlink()
    usage = namedtuple("usage", "total used free")
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "disk_usage", lambda path: usage(1, 1, 10))
        refused("too little room")
    run = (
        "INSERT INTO consolidation_runs (uuid, status, started_at, provider) "
        "VALUES ('r', 'running', ?, 'claude-p')"
    )
    conn.execute(run, (format_instant(NOW - timedelta(minutes=59)),))
    refused("r1 is running")
    conn.execute("UPDATE consolidation_runs SET started_at = ?", ("2026-12-16T10:59:00Z",))
    with backup_lock(home / TRANSCRIPT_LOCK), pytest.raises(BackupBusyError):
        retire(conn, home, "srv", tmp_path / "move", CLOCK)
    start(conn, "s", timedelta(minutes=30))
    refused("session is open")
    retire(conn, home, "srv", tmp_path / "move", FixedClock(NOW + timedelta(seconds=1)))


def test_which_sessions_count_as_open(conn: sqlite3.Connection) -> None:
    device = Devices(conn, CLOCK).add("o1", "pc").id
    start(conn, "theirs", timedelta(), device)
    assert not active(conn, CLOCK)
    start(conn, "old", timedelta(hours=2))
    assert not active(conn, CLOCK)
    Sessions(conn, FixedClock(NOW)).prompt("old", cwd="/x", transcript_src=None)
    assert active(conn, CLOCK)
    Sessions(conn, CLOCK).end("old", reason="exit", cwd="/x", transcript_src=None)
    assert not active(conn, CLOCK)


@pytest.mark.parametrize("step", ["_copy_database", "_copy_files", "_whole"])
def test_a_copy_that_fails_moves_nothing(
    conn: sqlite3.Connection,
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
) -> None:
    def broken(*args: object) -> None:
        raise OSError("no room")

    monkeypatch.setattr(moving, step, broken)
    with pytest.raises(OSError, match="no room"):
        retire(conn, home, "srv", tmp_path / "move", CLOCK)
    assert schema_version(conn) == LATEST
    assert moved_to(home) is None
    assert [p.name for p in tmp_path.iterdir()] == ["home"]


def test_a_copy_that_fails_and_cannot_be_taken_back_says_so(
    conn: sqlite3.Connection, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(moving, "_copy_files", broken)
    monkeypatch.setattr(moving, "come_back", broken)
    with pytest.raises(InvalidOperation, match="still marked as moved: run `memjoin retire --undo"):
        retire(conn, home, "srv", tmp_path / "move", CLOCK)
    assert not (tmp_path / "move.part").exists()


def test_after_a_kill_the_undo_is_enough(
    conn: sqlite3.Connection, home: Path, tmp_path: Path
) -> None:
    (home / "moved-to.txt").write_text("srv\n", encoding="utf-8")
    moving._mark(conn, CLOCK)
    (tmp_path / "move.part").mkdir()
    assert come_back(conn, home)
    shutil.rmtree(tmp_path / "move.part")
    assert retire(conn, home, "srv", tmp_path / "move", CLOCK).transcripts == 1


# --- home again ---


def test_a_copy_made_by_hand_is_refused(folder: Path, tmp_path: Path) -> None:
    (folder / "copy-for.txt").unlink()
    (tmp_path / "pc").mkdir()
    with pytest.raises(InvalidOperation, match="not a folder that `memjoin retire` made"):
        bring_home(tmp_path / "pc", folder, "o2", 1, DAY)
    assert list((tmp_path / "pc").iterdir()) == []


@pytest.fixture
def folder(conn: sqlite3.Connection, home: Path, tmp_path: Path) -> Path:
    """The server's copy: two outboxes of the desktop, one of the laptop, a session of each."""
    devices = Devices(conn, CLOCK)
    for uuid, name in (("o1", "desktop"), ("o2", "desktop"), ("o3", "laptop")):
        start(conn, uuid, timedelta(days=1), devices.add(uuid, name).id)
    start(conn, "own", timedelta(days=1))
    devices.apply("o2", 1, 0, lambda device: {})
    retire(conn, home, "desktop", tmp_path / "back", CLOCK)
    return tmp_path / "back"


def test_bring_home(folder: Path, tmp_path: Path) -> None:
    pc = tmp_path / "pc"
    (pc / "transcripts").mkdir(parents=True)
    (pc / "transcripts" / "old.jsonl").write_bytes(b"old")
    with closing(connect(pc / "memory.db")) as old:
        old.execute("CREATE TABLE before (x)")
    found = bring_home(pc, folder, "o2", 1, DAY)
    assert (found.sessions, found.transcripts) == (4, 1)
    assert found.aside == (
        "transcripts-before-server-2026-12-16",
        "memory-before-server-2026-12-16.db",
    )
    assert (pc / found.aside[0] / "old.jsonl").read_bytes() == b"old"
    with closing(connect(pc / "memory.db")) as conn:
        assert schema_version(conn) == LATEST
        rows = conn.execute("SELECT ext_id FROM sessions WHERE device_id IS NOT NULL")
        assert [row[0] for row in rows] == ["o3"]
    assert (pc / "transcripts" / "a.jsonl").read_bytes() == b'{"a": 1}\n'
    again = bring_home(pc, folder, "o2", 1, DAY)
    assert again.aside[1] == "memory-before-server-2026-12-16-2.db"
    assert not list(pc.glob("*.new"))


def test_a_folder_that_wont_do(folder: Path, tmp_path: Path) -> None:
    pc = tmp_path / "pc"
    pc.mkdir()
    (pc / "memory.db").write_bytes(b"")
    with pytest.raises(InvalidOperation, match="not a folder that"):
        bring_home(pc, tmp_path, "o2", 1, DAY)
    for outbox, answered in (("o2", 2), ("o9", 0)):
        with pytest.raises(InvalidOperation, match="older than"):
            bring_home(pc, folder, outbox, answered, DAY)
    with closing(sqlite3.connect(folder / "memory.db", autocommit=True)) as conn:
        conn.execute(f"PRAGMA user_version = {MOVED + LATEST}")
    with pytest.raises(MovedError):
        bring_home(pc, folder, "o2", 1, DAY)
    (folder / "memory.db").write_bytes(b"no database at all" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        bring_home(pc, folder, "o2", 1, DAY)
    assert (pc / "memory.db").read_bytes() == b""
    assert not (pc / "transcripts").exists()


def test_a_damaged_copy_changes_nothing(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def damaged(conn: sqlite3.Connection) -> None:
        raise sqlite3.DatabaseError("damaged")

    monkeypatch.setattr(moving, "_whole", damaged)
    pc = tmp_path / "pc"
    pc.mkdir()
    with pytest.raises(sqlite3.DatabaseError):
        bring_home(pc, folder, "o2", 1, DAY)
    assert not (pc / "memory.db").exists()


def test_what_lies_here_from_before(tmp_path: Path) -> None:
    assert old_memory(tmp_path) == []
    for name in ("memory-before-server-2026-12-16.db", "backups", "config.toml"):
        (tmp_path / name).mkdir()
    assert old_memory(tmp_path) == ["backups", "memory-before-server-2026-12-16.db"]


def test_an_old_memory_in_use_stays(folder: Path, tmp_path: Path) -> None:
    pc = tmp_path / "pc"
    pc.mkdir()
    with closing(connect(pc / "memory.db")) as old:
        old.execute("CREATE TABLE before (x)")
        old.execute("BEGIN")
        old.execute("SELECT * FROM before").fetchall()
        with closing(connect(pc / "memory.db")) as other:
            other.execute("INSERT INTO before VALUES (1)")
        with pytest.raises(InvalidOperation, match="in use"):
            bring_home(pc, folder, "o2", 1, DAY)
        old.execute("COMMIT")
    assert bring_home(pc, folder, "o2", 1, DAY).sessions == 4


# --- config.toml ---

TEXT = '# mine\n[time]\nzone = "UTC"  # here\n\n[consolidate]\nexclude = []\n'


@pytest.mark.parametrize(
    "text", ["", TEXT, TEXT.rstrip("\n"), TEXT.replace("\n", "\r\n"), "﻿" + TEXT]
)
def test_a_server_in_and_out_again(text: str, tmp_path: Path) -> None:
    new = with_server(text, "srv-memjoin")
    assert new.startswith(text)
    assert ("\r\n" in new) == ("\r\n" in text)
    (tmp_path / "config.toml").write_bytes(new.encode())
    config, problems = load_config(tmp_path / "config.toml")
    assert (config.server, problems) == ("srv-memjoin", [])
    assert with_server(new, None).split() == text.split()


def test_only_the_server_goes() -> None:
    text = '[ server ] # there\n# a note\nhost = "x"\n[card]\nmax_tokens = 9\nhost = 1\n'
    assert with_server(text, None) == "# a note\n[card]\nmax_tokens = 9\nhost = 1\n"
    assert with_server(TEXT, None) == TEXT


@pytest.mark.parametrize(
    ("text", "host"),
    [
        ("[time", "srv"),
        ("[time", None),
        ('[server]\nhost = "x"\n', "srv"),
        ('server = {host = "x"}\n', None),
        ('server.host = "x"\n', None),
        ('[server]\n"host" = "x"\n[a]\nb = """\n[server]\n"""\n', None),
        ("", "-oProxyCommand=x"),
        ("", 'a"b'),
    ],
)
def test_what_it_wont_change(text: str, host: str | None) -> None:
    with pytest.raises(InvalidOperation):
        with_server(text, host)
