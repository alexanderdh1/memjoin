"""The PCs that send their work here: each item is applied once, in order (plan 0015)."""

import contextlib
import errno
import sqlite3
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core import devices as module
from memjoin.core.clock import FixedClock
from memjoin.core.db import TransactionLost, connect, is_temporary, transaction
from memjoin.core.devices import FAILURES_IN_A_ROW, Answer, Device, Devices, OutOfOrder, QueueStuck
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.migrate import migrate, packaged_migrations

NOW = datetime(2026, 12, 15, 12, tzinfo=UTC)
PC, LAPTOP = "outbox-pc", "outbox-laptop"
FULL = OSError(errno.ENOSPC, "full")
Work = Callable[[Device], Mapping[str, object]]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    conn.execute("CREATE TABLE done (x TEXT) STRICT")
    conn.execute(
        "CREATE TRIGGER lose BEFORE INSERT ON done WHEN new.x = 'lose' "
        "BEGIN SELECT RAISE(ROLLBACK, 'lost'); END"
    )
    Devices(conn, FixedClock(NOW)).add(PC, "pc")
    conn.close()
    return tmp_path / "memory.db"


@pytest.fixture
def conn(path: Path) -> sqlite3.Connection:
    return connect(path, busy_timeout_ms=10)


@pytest.fixture
def devices(conn: sqlite3.Connection) -> Devices:
    return Devices(conn, FixedClock(NOW))


def put(conn: sqlite3.Connection, x: str, error: BaseException | None = None) -> None:
    with transaction(conn):
        conn.execute("INSERT INTO done VALUES (?)", (x,))
        if error is not None:
            raise error


def doing(
    conn: sqlite3.Connection, x: str, error: BaseException | None = None, result: object = None
) -> Work:
    """Work that stores `x`, then raises `error`."""

    def work(_: Device) -> Mapping[str, object]:
        put(conn, x)
        if error is not None:
            raise error
        return result if result is not None else {"id": x}  # type: ignore[return-value]

    return work


def never(_: Device) -> Mapping[str, object]:
    raise AssertionError("applied twice")


def done(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT x FROM done ORDER BY rowid")]


def stored(conn: sqlite3.Connection) -> list[tuple[int, str, str]]:
    return [tuple(r) for r in conn.execute("SELECT seq, status, result FROM applied ORDER BY seq")]


# --- the devices ---


def test_adding_the_same_outbox_again_changes_nothing(devices: Devices) -> None:
    first = devices.add(LAPTOP, "laptop")
    assert (first.uuid, first.name, first.last_seq) == (LAPTOP, "laptop", 0)
    assert devices.add(LAPTOP, "laptop") == first == devices.get(LAPTOP)


def test_a_new_outbox_retires_the_lost_one_and_counts_from_the_start(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    devices.apply(PC, 1, 0, doing(conn, "old"))
    new = devices.add("outbox-2", "pc")
    assert new.last_seq == 0
    assert devices.get(PC).retired_at == NOW
    assert devices.apply("outbox-2", 1, 0, doing(conn, "new")).status == "applied"
    assert done(conn) == ["old", "new"]
    with pytest.raises(InvalidOperation, match="retired"):
        devices.apply(PC, 2, 1, never)
    with pytest.raises(InvalidOperation, match="retired"):  # it comes back: nobody is replaced
        devices.add(PC, "pc")
    assert devices.get("outbox-2").retired_at is None


def test_an_outbox_copied_to_another_pc_is_refused(devices: Devices) -> None:
    """Two PCs counting under one id would each have items skipped as already applied."""
    with pytest.raises(InvalidOperation, match="another device"):
        devices.add(PC, "laptop")
    assert devices.get(PC).name == "pc"


@pytest.mark.parametrize(
    ("uuid", "name"),
    [
        ("", "x"),
        (" ", "x"),
        (" o", "x"),
        ("o\n", "x"),
        ("o" * 65, "x"),
        (7, "x"),
        ("o", ""),
        ("o", "a" * 33),
        ("o", "Laptop"),
        ("o", "x\n"),
        ("o", "å"),
    ],
)
def test_bad_devices_are_refused(devices: Devices, uuid: str, name: str) -> None:
    with pytest.raises(InvalidOperation):
        devices.add(uuid, name)


def test_a_contact_is_noted(conn: sqlite3.Connection, devices: Devices) -> None:
    assert devices.get(PC).heard_at is None
    devices.heard(PC)
    assert devices.get(PC).heard_at == NOW
    Devices(conn, FixedClock(NOW - timedelta(hours=1))).heard(PC)  # the clock went back
    assert devices.get(PC).heard_at == NOW
    with pytest.raises(RecordNotFound):
        devices.heard("nobody")


# --- one item, once ---


def test_items_are_applied_in_order(conn: sqlite3.Connection, devices: Devices) -> None:
    assert devices.apply(PC, 1, 0, doing(conn, "a")) == Answer(1, "applied", {"id": "a"})
    assert devices.apply(PC, 2, 1, doing(conn, "b")) == Answer(2, "applied", {"id": "b"})
    assert done(conn) == ["a", "b"]
    assert devices.get(PC).last_seq == 2


def test_an_item_sent_again_gets_the_same_answer(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    first = devices.apply(PC, 1, 0, doing(conn, "a", result={"errors": [("x", 1)]}))
    assert first.result == {"errors": [["x", 1]]}  # as stored, not as returned
    assert devices.apply(PC, 1, 0, never) == first
    assert done(conn) == ["a"]


def test_each_outbox_counts_for_itself(conn: sqlite3.Connection, devices: Devices) -> None:
    devices.add(LAPTOP, "laptop")
    devices.apply(PC, 1, 0, doing(conn, "a"))
    devices.apply(LAPTOP, 1, 0, doing(conn, "b"))
    assert done(conn) == ["a", "b"]


def test_a_pruned_item_is_gone_not_applied_again(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    for seq in (1, 2):
        devices.apply(PC, seq, seq - 1, doing(conn, str(seq)))
    conn.execute("DELETE FROM applied WHERE seq = 1")
    assert devices.apply(PC, 1, 0, never) == Answer(1, "gone", {})


def test_an_item_never_overtakes_one_the_pc_still_holds(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    devices.apply(PC, 1, 0, doing(conn, "a"))
    with pytest.raises(OutOfOrder) as caught:
        devices.apply(PC, 3, 2, never)
    assert caught.value.last_seq == 1
    assert devices.get(PC).last_seq == 1
    assert devices.apply(PC, 2, 1, doing(conn, "b")).status == "applied"
    assert devices.apply(PC, 3, 2, doing(conn, "c")).status == "applied"


def test_items_the_pc_no_longer_holds_leave_a_gap(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    """The server went back to an older backup; the PC kept only its newest items."""
    devices.apply(PC, 1, 0, doing(conn, "a"))
    assert devices.apply(PC, 5, 0, doing(conn, "e")).status == "applied"
    assert devices.apply(PC, 6, 5, doing(conn, "f")).status == "applied"
    assert devices.get(PC).last_seq == 6


def test_an_unknown_outbox_is_refused(devices: Devices) -> None:
    with pytest.raises(RecordNotFound):
        devices.apply("nobody", 1, 0, never)


@pytest.mark.parametrize(
    ("seq", "prev"), [(0, 0), (-1, 0), (True, 0), (2**63, 0), ("1", 0), (1, 1), (2, -1), (2, None)]
)
def test_bad_numbers_are_refused(devices: Devices, seq: int, prev: int) -> None:
    with pytest.raises(InvalidOperation):
        devices.apply(PC, seq, prev, never)


# --- what fails ---


def test_a_failed_item_is_undone_and_stored_without_its_text(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    answer = devices.apply(PC, 1, 0, doing(conn, "a", ValueError("private words")))
    assert answer == Answer(1, "failed", {"error": "ValueError"})
    assert stored(conn) == [(1, "failed", '{"error": "ValueError"}')]
    assert done(conn) == []
    assert devices.apply(PC, 1, 0, never) == answer
    assert devices.apply(PC, 2, 1, doing(conn, "b")).status == "applied"


@pytest.mark.parametrize("result", [{"x": object()}, {"x": float("nan")}, ["a"], "text"])
def test_an_answer_that_is_no_json_object_fails_the_item(
    conn: sqlite3.Connection, devices: Devices, result: object
) -> None:
    assert devices.apply(PC, 1, 0, doing(conn, "a", result=result)).status == "failed"
    assert done(conn) == []


def test_a_step_that_fails_costs_only_itself(conn: sqlite3.Connection, devices: Devices) -> None:
    def work(_: Device) -> Mapping[str, object]:
        put(conn, "a")
        with contextlib.suppress(ValueError):
            put(conn, "b", ValueError())
        put(conn, "c")
        return {}

    assert devices.apply(PC, 1, 0, work).status == "applied"
    assert done(conn) == ["a", "c"]


def try_again(conn: sqlite3.Connection, devices: Devices) -> None:
    """Nothing was stored, and the same item applies now."""
    assert (done(conn), stored(conn), devices.get(PC).last_seq) == ([], [], 0)
    assert devices.apply(PC, 1, 0, doing(conn, "a")).status == "applied"


@pytest.mark.parametrize("error", [FULL, MemoryError(), KeyboardInterrupt(), SystemExit()])
def test_a_temporary_error_or_a_stop_leaves_the_item_to_be_sent_again(
    conn: sqlite3.Connection, devices: Devices, error: BaseException
) -> None:
    with pytest.raises(type(error)):
        devices.apply(PC, 1, 0, doing(conn, "a", error))
    try_again(conn, devices)


def test_a_temporary_error_that_a_step_swallowed_counts_too(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    def work(_: Device) -> Mapping[str, object]:
        with contextlib.suppress(OSError):
            put(conn, "b", FULL)
        put(conn, "c")
        return {}

    with pytest.raises(OSError, match="full"):
        devices.apply(PC, 1, 0, work)
    try_again(conn, devices)


def test_a_lost_transaction_leaves_no_row_behind(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    """Without a transaction every statement would be kept on its own."""

    def work(_: Device) -> Mapping[str, object]:
        with contextlib.suppress(sqlite3.Error):
            put(conn, "lose")
        return {}

    with pytest.raises(TransactionLost):
        devices.apply(PC, 1, 0, work)
    try_again(conn, devices)


def test_a_row_of_failures_stops_the_queue(conn: sqlite3.Connection, devices: Devices) -> None:
    """A broken server must not use up a PC's items one by one."""
    for seq in range(1, FAILURES_IN_A_ROW + 1):
        assert devices.apply(PC, seq, seq - 1, doing(conn, "x", TypeError())).status == "failed"
    n = FAILURES_IN_A_ROW + 1
    for _ in range(2):
        with pytest.raises(QueueStuck) as caught:
            devices.apply(PC, n, n - 1, doing(conn, "x", TypeError()))
        assert isinstance(caught.value.__cause__, TypeError)
    assert devices.get(PC).last_seq == n - 1
    assert devices.apply(PC, n, n - 1, doing(conn, "a")).status == "applied"  # repaired
    assert devices.apply(PC, n + 1, n, doing(conn, "x", TypeError())).status == "failed"


def test_one_devices_failures_do_not_stop_another(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    devices.add(LAPTOP, "laptop")
    for seq in range(1, FAILURES_IN_A_ROW + 1):
        devices.apply(PC, seq, seq - 1, doing(conn, "x", TypeError()))
    assert devices.apply(LAPTOP, 1, 0, doing(conn, "x", TypeError())).status == "failed"


@pytest.mark.parametrize("error", [None, ValueError()])
def test_the_same_item_sent_twice_at_once_is_applied_once(
    path: Path, error: ValueError | None
) -> None:
    inside, go_on = threading.Event(), threading.Event()
    answers: dict[str, Answer] = {}

    def first() -> None:
        conn = connect(path, busy_timeout_ms=10_000)

        def work(device: Device) -> Mapping[str, object]:
            inside.set()
            assert go_on.wait(10)
            return doing(conn, "a", error)(device)

        answers["first"] = Devices(conn, FixedClock(NOW)).apply(PC, 1, 0, work)
        conn.close()

    def second() -> None:
        conn = connect(path, busy_timeout_ms=10_000)
        # if the first one failed and gave up its lock, this one may run the item itself
        work = never if error is None else doing(conn, "a", error)
        answers["second"] = Devices(conn, FixedClock(NOW)).apply(PC, 1, 0, work)
        conn.close()

    one, two = threading.Thread(target=first), threading.Thread(target=second)
    one.start()
    assert inside.wait(10)
    two.start()
    go_on.set()
    one.join(20)
    two.join(20)
    assert answers["first"] == answers["second"]
    conn = connect(path)
    assert len(stored(conn)) == 1
    assert done(conn) == ([] if error else ["a"])


def test_a_failure_never_replaces_what_another_sender_stored_meanwhile(
    conn: sqlite3.Connection, devices: Devices, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = connect(path, busy_timeout_ms=10)

    def meanwhile(exc: BaseException) -> bool:  # between the undo and the `failed` row
        monkeypatch.setattr(module, "is_temporary", is_temporary)
        Devices(other, FixedClock(NOW)).apply(PC, 1, 0, doing(other, "a"))
        return is_temporary(exc)

    monkeypatch.setattr(module, "is_temporary", meanwhile)
    answer = devices.apply(PC, 1, 0, doing(conn, "a", ValueError()))
    assert answer == Answer(1, "applied", {"id": "a"})
    assert done(conn) == ["a"]


def test_old_answers_go_but_never_the_newest(conn: sqlite3.Connection) -> None:
    """The newest few still tell whether this PC's items keep failing."""
    for seq in range(1, 7):
        error = ValueError("bad") if seq > 3 else None
        Devices(conn, FixedClock(NOW + timedelta(seconds=seq))).apply(
            PC, seq, 0, doing(conn, str(seq), error)
        )
    laptop = Devices(conn, FixedClock(NOW))
    laptop.add(LAPTOP, "laptop")
    laptop.apply(LAPTOP, 1, 0, doing(conn, "l"))

    def left(after: timedelta) -> list[int]:
        Devices(conn, FixedClock(NOW + after)).prune(PC)
        return [r[0] for r in conn.execute("SELECT seq FROM applied WHERE device_id = 1")]

    month = timedelta(days=30)
    assert left(month + timedelta(seconds=1)) == [1, 2, 3, 4, 5, 6]  # the first: 30 days exactly
    assert left(month + timedelta(seconds=2)) == [2, 3, 4, 5, 6]
    assert left(month * 2) == [4, 5, 6]
    assert conn.execute("SELECT count(*) FROM applied WHERE device_id = 2").fetchone()[0] == 1
    later = Devices(conn, FixedClock(NOW + month * 2))
    assert later.apply(PC, 2, 0, doing(conn, "again")).status == "gone"
    with pytest.raises(QueueStuck):
        later.apply(PC, 7, 0, doing(conn, "7", ValueError("bad")))


def test_a_pc_is_known_up_to_its_newest_item(conn: sqlite3.Connection, devices: Devices) -> None:
    """Its newest, not its latest: one wrong clock must not count for ever."""
    for minutes in (60, 5):
        devices.saw(devices.get(PC), NOW + timedelta(minutes=minutes))
    assert devices.get(PC).last_at == NOW + timedelta(minutes=5)


def test_a_given_up_item_is_used_up(conn: sqlite3.Connection, devices: Devices) -> None:
    for seq in range(1, 4):
        devices.apply(PC, seq, 0, doing(conn, "x", ValueError("bad")))
    assert devices.skip(PC, 4, 3) == Answer(4, "failed", {"error": "Skipped"})
    assert devices.get(PC).last_seq == 4
    with pytest.raises(OutOfOrder):
        devices.skip(PC, 7, 6)
    devices.skip(PC, 7, 0)
    with pytest.raises(InvalidOperation):
        devices.skip(PC, 7, 7)


def test_an_item_that_was_stored_after_all_keeps_its_answer(
    conn: sqlite3.Connection, devices: Devices
) -> None:
    first = devices.apply(PC, 1, 0, doing(conn, "a"))
    assert devices.skip(PC, 1, 0) == first
    assert devices.apply(PC, 1, 0, doing(conn, "a")) == first
