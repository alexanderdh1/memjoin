"""The PCs that send their work to this database, and each item applied once (plan 0015).

A device is one outbox: it has a random id of its own and numbers its items 1, 2, 3 … The
item's changes, its row in `applied` and the device's `last_seq` are one transaction, so an
item sent again (the answer was lost) changes nothing and gets the same answer.

- **In order:** the PC says which earlier item it still holds (`prev`). One that hasn't been
  applied here is never overtaken (`OutOfOrder`): a later start of it would be lost, or its
  session's events would be in the wrong order.
- **A temporary error** (`db.is_temporary`) stores nothing and propagates: the PC sends again.
- **Any other error** undoes the item and stores it as `failed`, so it doesn't block the items
  after it. After `FAILURES_IN_A_ROW` of them the next one raises `QueueStuck`: then the server
  is broken, not the items, and a failed item is used up.
"""

import json
import re
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

from memjoin.core.clock import Clock, format_instant, parse_instant
from memjoin.core.db import is_temporary, joined, transaction
from memjoin.core.errors import InvalidOperation, RecordNotFound

FAILURES_IN_A_ROW = 3  # `prune` keeps at least this many rows per device
KEPT = timedelta(days=30)
_MAX_SEQ = 2**63 - 1  # SQLite's largest integer
_NAME = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-")
_MAX_NAME = 32
_UUID = re.compile(r"[A-Za-z0-9-]{1,64}")


class OutOfOrder(Exception):
    """An earlier item of this outbox comes first: the one after `last_seq`."""

    def __init__(self, last_seq: int) -> None:
        super().__init__(f"applied up to {last_seq}")
        self.last_seq = last_seq


class QueueStuck(Exception):
    """The item failed, and so did those right before it (the cause is this one's error).
    Nothing is stored: it stays first in the outbox until the server is repaired."""


@dataclass(frozen=True)
class Device:
    id: int
    uuid: str
    name: str
    last_seq: int
    heard_at: datetime | None
    retired_at: datetime | None
    last_at: datetime | None = None  # the PC's time of its newest item
    swept_at: datetime | None = None
    held: int | None = None  # items it still had when last heard from; None: never heard
    forgot: str | None = None  # what it has cleaned up to (`forgotten.Forgotten.digest`)


@dataclass(frozen=True)
class Answer:
    """`gone`: applied or failed long ago, and its row is pruned."""

    seq: int
    status: Literal["applied", "failed", "gone"]
    result: dict[str, Any]


class Devices:
    def __init__(self, conn: sqlite3.Connection, clock: Clock) -> None:
        self._conn = conn
        self._clock = clock

    def add(self, uuid: str, name: str) -> Device:
        """Know the outbox `uuid` of the PC `name`; again: no change. A new outbox under a
        known name replaces that PC's lost one, so `name` must come from the key the PC
        logged in with, never from what it says. An outbox known under another name is
        refused: it was copied, and two PCs would count under one id."""
        if not isinstance(uuid, str) or not _UUID.fullmatch(uuid):
            raise InvalidOperation("an outbox's id is 1 to 64 letters, digits and -")
        if not 1 <= len(name) <= _MAX_NAME or not _NAME.issuperset(name):
            raise InvalidOperation("a device's name is 1 to 32 of a-z, 0-9 and -")
        now = format_instant(self._clock.now())
        with transaction(self._conn):
            row = self._row(uuid)
            if row is not None:
                device = _live(row)
                if device.name != name:
                    raise InvalidOperation("this outbox belongs to another device")
                return device
            self._conn.execute(
                "UPDATE devices SET retired_at = ? WHERE name = ? AND retired_at IS NULL",
                (now, name),
            )
            self._conn.execute(
                "INSERT INTO devices (uuid, name, added_at) VALUES (?, ?, ?)", (uuid, name, now)
            )
            return self.get(uuid)

    def get(self, uuid: str) -> Device:
        row = self._row(uuid)
        if row is None:
            raise RecordNotFound("no such outbox")
        return _device(row)

    def remove(self, name: str) -> Device:
        """The PC leaves for good: its outbox is refused from now on. Its ssh key can still
        bring a new one, so the key goes first."""
        with transaction(self._conn):
            row = self._conn.execute(
                "SELECT * FROM devices WHERE name = ? AND retired_at IS NULL", (name,)
            ).fetchone()
            if row is None:
                names = ", ".join(device.name for device in self.known()) or "none"
                raise InvalidOperation(f"no PC of that name sends here; those that do: {names}")
            now = format_instant(self._clock.now())
            self._conn.execute("UPDATE devices SET retired_at = ? WHERE id = ?", (now, row["id"]))
            return self.get(row["uuid"])

    def skip(self, uuid: str, seq: int, prev: int) -> Answer:
        """The user gave the item up: it is used up without being done, however many failed
        before it. One that was stored after all keeps its answer."""
        _check(seq, prev)
        with transaction(self._conn):
            device = _live(self._row(uuid))
            known = self._answer(device, seq, prev)
            return known or self._store(device, seq, "failed", _as_json({"error": "Skipped"}))

    def heard(self, uuid: str, *, held: int = 0, forgot: str | None = None) -> None:
        """A contact with the PC, and the items it still has. `forgot`: None, it didn't say."""
        with transaction(self._conn):
            device = self.get(uuid)
            self._conn.execute(
                "UPDATE devices SET heard_at = max(coalesce(heard_at, ''), ?), held = ?, "
                "forgot = coalesce(?, forgot) WHERE id = ?",
                (format_instant(self._clock.now()), held, forgot, device.id),
            )

    def known(self) -> list[Device]:
        """The PCs that send here, by name."""
        rows = self._conn.execute("SELECT * FROM devices WHERE retired_at IS NULL ORDER BY name")
        return [_device(row) for row in rows]

    def saw(self, device: Device, at: datetime) -> None:
        """This PC's work is known up to `at`, its own time. The newest item's, not the latest
        time: a clock that was once wrong must not count for ever."""
        self._conn.execute(
            "UPDATE devices SET last_at = ? WHERE id = ?", (format_instant(at), device.id)
        )

    def swept(self, device: int, at: datetime) -> None:
        """The PC's left-open sessions were looked through, at its own time."""
        self._conn.execute(
            "UPDATE devices SET swept_at = ? WHERE id = ?", (format_instant(at), device)
        )

    def prune(self, uuid: str) -> None:
        """Forget the answers no PC asks for again (it keeps sent items for 7 days)."""
        cutoff = format_instant(self._clock.now() - KEPT)
        with transaction(self._conn):
            self._conn.execute(
                "DELETE FROM applied WHERE device_id = ? AND at < ? AND seq NOT IN "
                "(SELECT seq FROM applied WHERE device_id = ? ORDER BY seq DESC LIMIT ?)",
                (device := self.get(uuid).id, cutoff, device, FAILURES_IN_A_ROW),
            )

    def apply(
        self, uuid: str, seq: int, prev: int, work: Callable[[Device], Mapping[str, object]]
    ) -> Answer:
        """Run `work` for item `seq` unless that was done before, and store its result with
        it. `prev`: the newest earlier item the outbox still holds, 0 for none. `work` writes
        through `transaction()` only (`db.joined`), and its result holds no record's text."""
        _check(seq, prev)
        started = False
        try:
            with joined(self._conn) as outer:
                device = _live(self._row(uuid))
                known = self._answer(device, seq, prev)
                if known is not None:
                    return known
                started = True
                result = _as_json(work(device))
                outer.check()
                return self._store(device, seq, "applied", result)
        except Exception as exc:
            if not started or is_temporary(exc):
                raise
            with transaction(self._conn):
                device = _live(self._row(uuid))
                known = self._answer(device, seq, prev)  # sent twice at once
                if known is not None:
                    return known
                if self._failing(device):
                    raise QueueStuck(f"item {seq} and those before it failed") from exc
                return self._store(device, seq, "failed", _as_json({"error": type(exc).__name__}))

    # --- helpers ---

    def _row(self, uuid: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self._conn.execute(
            "SELECT * FROM devices WHERE uuid = ?", (uuid,)
        ).fetchone()
        return row

    def _answer(self, device: Device, seq: int, prev: int) -> Answer | None:
        """The answer of an item that isn't new, else None."""
        row = self._conn.execute(
            "SELECT status, result FROM applied WHERE device_id = ? AND seq = ?", (device.id, seq)
        ).fetchone()
        if row is not None:
            return Answer(seq, row["status"], json.loads(row["result"]))
        if seq <= device.last_seq:
            return Answer(seq, "gone", {})
        if prev > device.last_seq:
            raise OutOfOrder(device.last_seq)
        return None

    def _store(
        self, device: Device, seq: int, status: Literal["applied", "failed"], result: str
    ) -> Answer:
        self._conn.execute(
            "INSERT INTO applied (device_id, seq, status, at, result) VALUES (?, ?, ?, ?, ?)",
            (device.id, seq, status, format_instant(self._clock.now()), result),
        )
        self._conn.execute("UPDATE devices SET last_seq = ? WHERE id = ?", (seq, device.id))
        return Answer(seq, status, json.loads(result))

    def _failing(self, device: Device) -> bool:
        """Whether the device's latest items all failed."""
        latest = self._conn.execute(
            "SELECT status FROM applied WHERE device_id = ? ORDER BY seq DESC LIMIT ?",
            (device.id, FAILURES_IN_A_ROW),
        ).fetchall()
        return len(latest) == FAILURES_IN_A_ROW and all(r[0] == "failed" for r in latest)


def of_pc(device: int | None, column: str = "s.device_id") -> tuple[str, tuple[int, ...]]:
    """The SQL condition (and its parameters) for the rows of one PC, those its earlier
    outboxes sent included; None: this machine's own."""
    if device is None:
        return f"{column} IS NULL", ()
    same = "SELECT id FROM devices WHERE name = (SELECT name FROM devices WHERE id = ?)"
    return f"{column} IN ({same})", (device,)


def _check(seq: int, prev: int) -> None:
    for number in (seq, prev):
        if not isinstance(number, int) or isinstance(number, bool):
            raise InvalidOperation("an item's number is an integer")
    if not 0 <= prev < seq <= _MAX_SEQ:
        raise InvalidOperation("an item's number is at least 1, and after the one before it")


def _as_json(result: Mapping[str, object]) -> str:
    if not isinstance(result, Mapping):
        raise TypeError("an item's result is a mapping")
    return json.dumps(dict(result), ensure_ascii=False, allow_nan=False)


def _live(row: sqlite3.Row | None) -> Device:
    if row is None:
        raise RecordNotFound("no such outbox")
    device = _device(row)
    if device.retired_at is not None:
        raise InvalidOperation("this outbox is retired: a newer one took its place")
    return device


def _device(row: sqlite3.Row) -> Device:
    def instant(column: str) -> datetime | None:
        return parse_instant(row[column]) if row[column] else None

    return Device(
        id=row["id"],
        uuid=row["uuid"],
        name=row["name"],
        last_seq=row["last_seq"],
        heard_at=instant("heard_at"),
        retired_at=instant("retired_at"),
        last_at=instant("last_at"),
        swept_at=instant("swept_at"),
        held=row["held"],
        forgot=row["forgot"],
    )
