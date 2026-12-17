"""`memjoin doctor` about the PCs and the server (plan 0015): what waits, what failed, and who
was last heard from. Counts, times, names of PCs and error types only, never an item's text.
Each gives (all well, text)."""

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from contextlib import closing
from datetime import timedelta, tzinfo
from pathlib import Path

from memjoin.core.clock import Clock, format_instant, parse_instant
from memjoin.core.copies import OtherSchema, read_copy
from memjoin.core.forgotten import holders
from memjoin.core.outbox import Contact, Outbox, open_outbox
from memjoin.core.paths import OUTBOX_NAME

CLOCK_OFF_S = 30
WAITS_LONG = timedelta(days=1)
WINDOW = timedelta(days=30)
OLD_COPY = timedelta(hours=1)

_WHY = {
    "unreachable": "the server can't be reached",
    "later": "the server was busy or out of space",
    "behind": "the server lacks an earlier part",
    "stuck": "the server fails at every item",
    "refused": "the server refuses",
    "copy": "this PC couldn't make a new copy",
}


def outbox_check(home: Path, clock: Clock) -> tuple[bool, str]:
    """On a PC: an item that waits is no problem for a day (the server may be off)."""
    if not (home / OUTBOX_NAME).is_file():
        return True, "nothing sent yet"
    conn = open_outbox(home, clock)
    try:
        contact = Outbox(conn, clock).contact()
        held, oldest = conn.execute(
            "SELECT count(*), min(at) FROM items WHERE status IS NULL"
        ).fetchone()
        results = conn.execute("SELECT seq, status, result FROM items WHERE status IS NOT NULL")
        failed, short = _failures(results)
        refused = conn.execute(
            "SELECT count(*), min(at) FROM items WHERE kind IN ('remember', 'fix') AND told = 0 "
            "AND json_extract(result, '$.refused') IS NOT NULL"
        ).fetchone()
    finally:
        conn.close()
    ok, parts = True, []
    heard = "never" if contact.heard_at is None else format_instant(contact.heard_at)
    why = contact.stopped or {}
    ok = why.get("why") not in ("stuck", "refused", "copy")
    waits = f"{held} waiting since {oldest}" if held else "nothing waits"
    parts.append(f"{waits}, last contact {heard}")
    if why:
        parts.append(_why(why))
    if held:
        ok = ok and clock.now() - parse_instant(oldest) <= WAITS_LONG
        if why.get("here") and why.get("seq") is not None:
            parts.append(f"if that file is lost for good: memjoin outbox skip {why['seq']}")
        if why.get("why") == "stuck" and why.get("seq") is not None:
            parts.append(
                f"repair the server; only if this item itself is broken: "
                f"memjoin outbox skip {why['seq']}"
            )
    if failed:
        ok = False
        parts.append(f"failed in the last week: {_counted(failed)}")
    if refused[0]:  # Claude said "saved on this PC", or "sent, not confirmed"
        ok = False
        many = "a change" if refused[0] == 1 else f"{refused[0]} changes"
        parts.append(f"the server refused {many} asked of Claude, from {refused[1]}")
    if short:
        parts.append(f"transcripts that can't be sent on: {_counted(short)}")
    off = contact.clock_off_s or 0
    if abs(off) > CLOCK_OFF_S:
        ok = False
        parts.append(f"this PC's clock is {abs(off)} s {'behind' if off > 0 else 'ahead'}")
    return ok, "; ".join(parts)


def card_notes(contact: Contact, clock: Clock, zone: tzinfo | None, *, copy: str) -> list[str]:
    """What the card says on a PC, shortest first to fix. `copy`: `none`, `unreadable` (made
    for another version of memjoin), `damaged` or `good`."""
    notes = []
    if copy == "none":
        notes.append("no copy of the memory on this PC yet: nothing of it is shown")
    elif copy == "unreadable":
        notes.append("the copy here is for another version of memjoin: nothing of it is shown")
    elif copy == "damaged":
        notes.append("the copy of the memory on this PC is damaged: nothing of it is shown")
    if contact.older is not None:
        where = "this PC" if contact.older == "pc" else "the server"
        notes.append(f"the memjoin on {where} is the older one: update it")
    why = (contact.stopped or {}).get("why")
    heard = contact.heard_at
    if copy == "good" and heard is not None and clock.now() - heard > OLD_COPY:
        when = heard.astimezone(zone).strftime("%Y-%m-%d %H:%M")
        missing = "no new copy" if why == "copy" else "no contact with the server"
        notes.append(f"memory as of {when}, {missing} since")
    if why in ("stuck", "refused"):
        notes.append(f"{_WHY[why]}, so nothing new is stored")
    off = contact.clock_off_s or 0
    if abs(off) > CLOCK_OFF_S:
        notes.append(f"this PC's clock is {abs(off)} s {'behind' if off > 0 else 'ahead'}")
    return [f"memjoin: {note} (memjoin doctor)" for note in notes]


def copy_check(home: Path, clock: Clock, schema: int) -> tuple[bool, str]:
    """On a PC: whether the hooks have a copy to read."""
    if not (home / OUTBOX_NAME).is_file():
        return True, "none yet"
    with closing(open_outbox(home, clock)) as conn:
        contact = Outbox(conn, clock).contact()
    older = {"pc": "update memjoin on this PC", "server": "update memjoin on the server"}
    try:
        found = read_copy(home, schema)
        if found is not None:
            with closing(found[0]) as copy:
                if copy.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
                    raise sqlite3.DatabaseError
    except OtherSchema:
        fix = older.get(contact.older or "", "the next contact brings a new one")
        return False, f"made for another version of memjoin; {fix}"
    except sqlite3.DatabaseError:
        return False, "damaged; the next contact brings a new one"
    if found is None:
        return contact.heard_at is None, "none yet"
    if contact.older is not None:
        return False, f"no new one since the versions differ; {older[contact.older]}"
    return True, "readable"


def devices_check(conn: sqlite3.Connection, clock: Clock) -> tuple[bool, str]:
    """On the server: each PC that sends to it."""
    devices = conn.execute(
        "SELECT * FROM devices WHERE retired_at IS NULL ORDER BY name"
    ).fetchall()
    since = format_instant(clock.now() - WINDOW)
    behind = {name for name, _ in holders(conn)}
    ok, parts = True, []
    for device in devices:
        rows = conn.execute(
            "SELECT seq, status, result FROM applied WHERE device_id = ? AND at >= ?",
            (device["id"], since),
        )
        failed, short = _failures(rows)
        text = f"{device['name']}: last heard {device['heard_at'] or 'never'}"
        if device["held"]:
            text += f", still held {device['held']} then"
        if device["name"] in behind:
            text += ", may hold forgotten records until its next contact"
        if failed:
            ok = False
            text += f", failed in 30 days: {_counted(failed)}"
        if short:
            text += f", transcripts that can't be sent on: {_counted(short)}"
        parts.append(text)
    return ok, "; ".join(parts)


def _failures(rows: Iterable[sqlite3.Row]) -> tuple[Counter[str], Counter[str]]:
    """What went wrong, by error type: items and steps that failed; and lost transcripts. An
    item the user gave up is no news."""
    failed, short = Counter[str](), Counter[str]()
    for row in rows:
        result = json.loads(row["result"])
        if row["status"] == "failed" and result.get("error") != "Skipped":
            failed[str(result.get("error"))] += 1
        failed.update(str(kind) for _, kind in result.get("errors", []))
        if "transcript" in result:
            short[str(result["transcript"])] += 1
    return failed, short


def _counted(found: Counter[str]) -> str:
    return ", ".join(f"{kind} ({count})" for kind, count in sorted(found.items()))


def _why(stopped: dict[str, object]) -> str:
    text = _WHY.get(str(stopped.get("why")), "unknown reason")
    if stopped.get("here"):
        text = "a transcript on this PC can't be read"
    error, seq = stopped.get("error"), stopped.get("seq")
    if error is not None:
        text += f" ({error})"
    return text if seq is None else f"{text} at item {seq}"
