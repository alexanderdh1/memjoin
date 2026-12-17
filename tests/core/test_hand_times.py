"""Hand-timed tasks for the phase 5 time check (Decisions, "Coordinator notice: check measured
time against hand-timed tasks", 2026-11-14): `memjoin timed` notes them, `forget` drops them."""

import os
import sqlite3
import tomllib
from datetime import UTC, date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.hand_times import (
    HAND_TIMES,
    HandTime,
    Noted,
    drop_hand_times,
    note_hand_time,
    read_hand_times,
)
from memjoin.core.ids import new_uuid

NOW = datetime(2026, 11, 15, 16, 0, tzinfo=UTC)
CLOCK = FixedClock(NOW)
CPH = ZoneInfo("Europe/Copenhagen")


def task(
    conn: sqlite3.Connection,
    started: str = "2026-11-15T13:00:00Z",
    *,
    status: str = "done",
    record_status: str = "current",
) -> tuple[str, str]:
    """A task row; returns its display id and uuid."""
    uuid = new_uuid()
    ended = None if status == "active" else started
    cur = conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, declared_s, status, "
        "started_at, ended_at, active_s, recorded_at, pace, record_status) "
        "VALUES (?, 'CSV export', 'feature', 'build', 30, 10, ?, ?, ?, 2700, ?, 'claude', ?)",
        (uuid, status, started, ended, started, record_status),
    )
    conn.commit()
    return f"t{cur.lastrowid}", uuid


def note(
    conn: sqlite3.Connection,
    home: Path,
    ref: str,
    start: str = "14:05",
    end: str = "15:10",
    **kw: object,
) -> Noted:
    kw.setdefault("clock", CLOCK)
    kw.setdefault("zone", UTC)
    return note_hand_time(conn, home, ref, start, end, **kw)  # type: ignore[arg-type]


def entries(home: Path) -> list[dict[str, object]]:
    data = tomllib.loads((home / HAND_TIMES).read_text(encoding="utf-8"))
    timed = data["timed"]
    assert isinstance(timed, list)
    return timed


def test_a_hand_time_is_appended_and_reads_back(conn: sqlite3.Connection, tmp_path: Path) -> None:
    ref, uuid = task(conn)
    before = conn.execute("SELECT * FROM tasks").fetchall()
    noted = note(conn, tmp_path, ref, breaks_min=15)
    assert (noted.task, noted.minutes, noted.replaced) == (ref, 50, False)
    assert noted.day == date(2026, 11, 15)
    [entry] = entries(tmp_path)
    assert entry == {
        "task": ref,
        "task_uuid": uuid,
        "day": date(2026, 11, 15),
        "start": time(14, 5),
        "end": time(15, 10),
        "breaks_min": 15,
        "noted_at": NOW,
    }
    assert "CSV export" not in (tmp_path / HAND_TIMES).read_text(encoding="utf-8")  # no title
    assert conn.execute("SELECT * FROM tasks").fetchall() == before


def test_the_first_write_makes_the_file_with_one_header(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    ref, _ = task(conn)
    note(conn, tmp_path, ref)
    note(conn, tmp_path, ref, "16:00", "16:30")
    text = (tmp_path / HAND_TIMES).read_text(encoding="utf-8")
    assert text.startswith("# ")
    assert text.count("# memjoin hand times") == 1
    assert len(entries(tmp_path)) == 2
    assert [p.name for p in (tmp_path / "eval").iterdir()] == ["hand-times.toml"]  # no temp left


def test_an_empty_file_gets_the_header_too(conn: sqlite3.Connection, tmp_path: Path) -> None:
    ref, _ = task(conn)
    (tmp_path / "eval").mkdir()
    (tmp_path / HAND_TIMES).write_text("", encoding="utf-8")
    note(conn, tmp_path, ref)
    assert (tmp_path / HAND_TIMES).read_text(encoding="utf-8").startswith("# memjoin hand times")
    assert len(entries(tmp_path)) == 1


def test_day_and_note_are_kept(conn: sqlite3.Connection, tmp_path: Path) -> None:
    ref, _ = task(conn)
    text = 'read "ch. 3" with a C:\\path, æøå'
    note(conn, tmp_path, ref, day="2026-11-14", note=text)
    [entry] = entries(tmp_path)
    assert (entry["day"], entry["note"]) == (date(2026, 11, 14), text)


def test_the_day_defaults_to_the_tasks_local_start_day(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    ref, _ = task(conn, "2026-11-14T23:30:00Z")  # 00:30 on the 15th in Copenhagen
    assert note(conn, tmp_path, ref, zone=CPH).day == date(2026, 11, 15)


def test_an_end_before_the_start_crosses_midnight(conn: sqlite3.Connection, tmp_path: Path) -> None:
    ref, _ = task(conn)
    assert note(conn, tmp_path, ref, "23:30", "00:40").minutes == 70
    assert entries(tmp_path)[0]["day"] == date(2026, 11, 15)  # the start's day


@pytest.mark.parametrize(
    ("day", "minutes"),
    [("2026-10-25", 180), ("2026-03-29", 60)],  # the clocks go back, then forward
)
def test_a_dst_night_counts_real_minutes(
    conn: sqlite3.Connection, tmp_path: Path, day: str, minutes: int
) -> None:
    ref, _ = task(conn)
    noted = note(conn, tmp_path, ref, "01:30", "03:30", day=day, zone=CPH)
    assert noted.minutes == minutes


@pytest.mark.parametrize(
    ("start", "end", "breaks", "minutes"),
    [
        ("08:00", "00:00", 0, 960),  # exactly 16 h
        ("14:00", "15:00", 59, 1),  # breaks one below the span
        ("14:00", "15:00", 0, 60),
        ("9:05", "9:35", 0, 30),  # one-digit hour
    ],
)
def test_boundaries_that_pass(
    conn: sqlite3.Connection, tmp_path: Path, start: str, end: str, breaks: int, minutes: int
) -> None:
    ref, _ = task(conn)
    assert note(conn, tmp_path, ref, start, end, breaks_min=breaks).minutes == minutes


@pytest.mark.parametrize(
    "kw",
    [
        {"start": "14:00", "end": "14:00"},  # no time at all
        {"start": "08:00", "end": "00:01"},  # 16 h 1 min
        {"breaks_min": 60},  # breaks as long as the span
        {"breaks_min": -1},
        {"start": "25:00"},
        {"start": "9:5"},
        {"start": "1405"},
        {"start": "14:05:30"},
        {"end": "14:60"},
        {"start": "\uff11\uff14:05"},  # full-width digits
        {"day": "2026-11-16"},  # tomorrow
        {"day": "2026-13-40"},
        {"day": "2026-1-5"},
        {"day": "20261114"},
        {"note": "x" * 201},
        {"note": "two\nlines"},
        {"note": "tab\there"},
    ],
)
def test_bad_input_is_refused_and_writes_nothing(
    conn: sqlite3.Connection, tmp_path: Path, kw: dict[str, object]
) -> None:
    ref, _ = task(conn)
    args = {"start": "14:00", "end": "15:00", **kw}
    with pytest.raises(InvalidOperation):
        note(conn, tmp_path, ref, str(args.pop("start")), str(args.pop("end")), **args)
    assert not (tmp_path / "eval").exists()


def test_today_and_a_200_char_note_pass(conn: sqlite3.Connection, tmp_path: Path) -> None:
    ref, _ = task(conn)
    note(conn, tmp_path, ref, day="2026-11-15", note="x" * 200)
    assert len(entries(tmp_path)) == 1


@pytest.mark.parametrize("ref", ["f3", "x", "t", "t0", "s4"])
def test_only_a_task_ref_is_taken(conn: sqlite3.Connection, tmp_path: Path, ref: str) -> None:
    with pytest.raises(InvalidOperation):
        note(conn, tmp_path, ref)


def test_an_unknown_or_retracted_task_is_not_found(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    gone, _ = task(conn, record_status="retracted")
    for ref in ("t999", gone):
        with pytest.raises(RecordNotFound):
            note(conn, tmp_path, ref)
    assert not (tmp_path / "eval").exists()


def test_a_running_task_can_be_noted(conn: sqlite3.Connection, tmp_path: Path) -> None:
    ref, _ = task(conn, status="active")
    assert note(conn, tmp_path, ref).minutes == 65


def test_a_second_note_is_appended_and_said_to_replace(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    ref, _ = task(conn)
    other, _ = task(conn)
    assert not note(conn, tmp_path, other).replaced
    assert not note(conn, tmp_path, ref).replaced
    assert note(conn, tmp_path, ref, "16:00", "16:20").replaced
    assert [e["end"] for e in entries(tmp_path)] == [time(15, 10), time(15, 10), time(16, 20)]


def test_a_hand_edited_file_with_more_in_it_is_kept(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    ref, _ = task(conn)
    (tmp_path / "eval").mkdir()
    old = '# mine\n[about]\nwho = "me"\n\n[[timed]]\ntask = "t1"\n'  # a block missing fields
    (tmp_path / HAND_TIMES).write_text(old, encoding="utf-8")
    note(conn, tmp_path, ref)
    text = (tmp_path / HAND_TIMES).read_text(encoding="utf-8")
    assert text.startswith(old)
    assert len(entries(tmp_path)) == 2


@pytest.mark.parametrize("bad", [b"[[timed]\nbroken", bytes([0xFF, 0x0A])])  # not UTF-8 too
def test_a_file_that_isnt_toml_is_left_alone(
    conn: sqlite3.Connection, tmp_path: Path, bad: bytes
) -> None:
    ref, _ = task(conn)
    (tmp_path / "eval").mkdir()
    (tmp_path / HAND_TIMES).write_bytes(bad)
    with pytest.raises(StorageError, match=r"hand-times\.toml"):
        note(conn, tmp_path, ref)
    assert (tmp_path / HAND_TIMES).read_bytes() == bad


def test_a_note_with_a_lone_surrogate_is_refused(conn: sqlite3.Connection, tmp_path: Path) -> None:
    ref, _ = task(conn)
    with pytest.raises(InvalidOperation):
        note(conn, tmp_path, ref, note="x" + chr(0xD800))
    assert not (tmp_path / "eval").exists()


def test_an_eval_path_that_is_a_file_is_an_os_error(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    ref, _ = task(conn)
    (tmp_path / "eval").write_text("x", encoding="utf-8")
    # Windows reads "not found", then mkdir fails (FileExistsError); Linux fails the read
    # (NotADirectoryError): an OSError either way, which the CLI reports.
    with pytest.raises((FileExistsError, NotADirectoryError)):
        note(conn, tmp_path, ref)
    assert (tmp_path / "eval").read_text(encoding="utf-8") == "x"


def test_a_failed_write_leaves_the_old_file_and_no_temp(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, _ = task(conn)
    note(conn, tmp_path, ref)
    old = (tmp_path / HAND_TIMES).read_bytes()

    def boom(*_: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk"):
        note(conn, tmp_path, ref)
    assert (tmp_path / HAND_TIMES).read_bytes() == old
    assert [p.name for p in (tmp_path / "eval").iterdir()] == ["hand-times.toml"]


# --- forget drops a task's hand times ---


def test_drop_removes_every_block_of_the_tasks_and_nothing_else(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    ref, uuid = task(conn)
    other, other_uuid = task(conn)
    note(conn, tmp_path, ref, note=f"mentions {other_uuid} and [[timed]]")
    note(conn, tmp_path, other, note=f"mentions {uuid}")
    note(conn, tmp_path, ref, "16:00", "16:30")
    path = tmp_path / HAND_TIMES
    assert drop_hand_times(tmp_path, {uuid}) == 2
    [left] = entries(tmp_path)
    assert (left["task"], left["task_uuid"]) == (other, other_uuid)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# memjoin hand times")
    assert f'task_uuid = "{uuid}"' not in text
    assert drop_hand_times(tmp_path, {uuid}) == 0  # again: nothing
    assert [p.name for p in (tmp_path / "eval").iterdir()] == ["hand-times.toml"]


def test_drop_keeps_other_text_byte_for_byte_with_crlf(tmp_path: Path) -> None:
    gone, kept = new_uuid(), new_uuid()
    (tmp_path / "eval").mkdir()
    head = '# mine\r\n[about]\r\nwho = "me"\r\n\r\n'
    kept_block = f'[[timed]]\r\ntask = "t2"\r\ntask_uuid = "{kept}"\r\n\r\n'
    gone_block = f'[[timed]]\r\ntask = "t1"\r\ntask_uuid = "{gone}"  # mine\r\n\r\n'
    (tmp_path / HAND_TIMES).write_bytes((head + gone_block + kept_block).encode())
    assert drop_hand_times(tmp_path, {gone}) == 1
    assert (tmp_path / HAND_TIMES).read_bytes() == (head + kept_block).encode()


def test_drop_without_a_file_or_a_match_does_nothing(tmp_path: Path) -> None:
    assert drop_hand_times(tmp_path, {new_uuid()}) == 0
    (tmp_path / "eval").mkdir()
    (tmp_path / HAND_TIMES).write_bytes(b"# only a comment\n")
    assert drop_hand_times(tmp_path, {new_uuid()}) == 0
    assert (tmp_path / HAND_TIMES).read_bytes() == b"# only a comment\n"


def test_a_uuid_left_after_the_drop_is_refused_loudly(tmp_path: Path) -> None:
    gone = new_uuid()
    (tmp_path / "eval").mkdir()
    odd = f'[x]\ntask_uuid = "{gone}"\n'  # hand-written outside any [[timed]] block
    (tmp_path / HAND_TIMES).write_text(odd, encoding="utf-8")
    with pytest.raises(StorageError, match=r"hand-times\.toml"):
        drop_hand_times(tmp_path, {gone})
    assert (tmp_path / HAND_TIMES).read_text(encoding="utf-8") == odd


@pytest.mark.parametrize(
    "odd",
    [
        '[[timed]]\n"task_uuid" = "{u}"\n',  # a quoted key
        'timed = [{{ task_uuid = "{u}" }}]\n',  # an inline array
        chr(0xFEFF) + '[[timed]]\ntask_uuid = "{u}"\n',  # a BOM before the header
    ],
)
def test_a_hand_edit_the_line_rules_miss_still_stops_the_drop(tmp_path: Path, odd: str) -> None:
    gone = new_uuid()
    (tmp_path / "eval").mkdir()
    text = odd.format(u=gone)
    (tmp_path / HAND_TIMES).write_text(text, encoding="utf-8")
    with pytest.raises(StorageError, match=r"hand-times\.toml"):
        drop_hand_times(tmp_path, {gone})
    assert (tmp_path / HAND_TIMES).read_text(encoding="utf-8") == text


def test_a_file_that_isnt_toml_still_loses_the_tasks_block(tmp_path: Path) -> None:
    gone = new_uuid()
    (tmp_path / "eval").mkdir()
    (tmp_path / HAND_TIMES).write_text(
        f'[[timed]]\ntask_uuid = "{gone}"\n\n[[timed]\nbroken\n', encoding="utf-8"
    )
    assert drop_hand_times(tmp_path, {gone}) == 1
    assert (tmp_path / HAND_TIMES).read_text(encoding="utf-8") == "[[timed]\nbroken\n"


# --- reading them back, for `time-check` (phase 5 plan chunk 4) ---

UUID = "0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"
OTHER = "0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5c"


def block(uuid: str | None = UUID, *, raw_uuid: str | None = None, **fields: str) -> str:
    """A `[[timed]]` block; a field set to "-" is left out, `raw_uuid` is a TOML value as is."""
    values = {"task": '"t5"', "day": "2026-11-15", "start": "14:05:00", "end": "15:10:00"}
    values["breaks_min"] = "15"
    values.update(fields)
    lines = ["[[timed]]"]
    if raw_uuid is not None or uuid is not None:
        lines.append(
            f"task_uuid = {raw_uuid if raw_uuid is not None else chr(34) + str(uuid) + chr(34)}"
        )
    lines += [f"{k} = {v}" for k, v in values.items() if v != "-"]
    return "\n".join(lines) + "\n"


def read(home: Path, *blocks: str, zone: object = UTC) -> object:
    (home / HAND_TIMES).parent.mkdir(parents=True, exist_ok=True)
    (home / HAND_TIMES).write_text("\n".join(blocks), encoding="utf-8")
    return read_hand_times(home, clock=CLOCK, zone=zone)  # type: ignore[arg-type]


def test_a_block_reads_back_as_its_real_minutes(tmp_path: Path) -> None:
    hands = read(tmp_path, block())
    assert hands.times == {UUID: HandTime("t5", UUID, date(2026, 11, 15), 50)}  # type: ignore[attr-defined]
    assert (hands.bad, hands.unnamed) == (frozenset(), 0)  # type: ignore[attr-defined]


def test_the_later_block_of_a_task_wins(tmp_path: Path) -> None:
    hands = read(tmp_path, block(), block(end="15:25:00"), block(OTHER, end="14:35:00"))
    assert {u: h.minutes for u, h in hands.times.items()} == {UUID: 65, OTHER: 15}  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("start", "end", "day", "zone"),
    [
        ("23:30", "00:40", None, UTC),
        ("01:30", "03:30", "2026-10-25", CPH),
        ("9:05", "9:35", None, UTC),
    ],
)
def test_the_reader_counts_minutes_as_timed_does(
    conn: sqlite3.Connection, tmp_path: Path, start: str, end: str, day: str | None, zone: object
) -> None:
    ref, uuid = task(conn)
    kw = {"day": day} if day else {}
    noted = note(conn, tmp_path, ref, start, end, breaks_min=5, zone=zone, **kw)
    hands = read_hand_times(tmp_path, clock=CLOCK, zone=zone)  # type: ignore[arg-type]
    assert hands.times[uuid].minutes == noted.minutes


def test_an_uppercase_uuid_is_the_same_task(tmp_path: Path) -> None:
    hands = read(tmp_path, block(UUID.upper()), block(end="15:25:00"))
    assert list(hands.times) == [UUID]  # type: ignore[attr-defined]
    assert hands.times[UUID].minutes == 65  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "fields",
    [
        {"day": "2026-11-15T10:00:00Z"},  # a datetime is no day
        {"day": '"2026-11-15"'},
        {"start": '"14:05"'},
        {"end": "-"},
        {"breaks_min": "true"},
        {"breaks_min": "1.5"},
        {"breaks_min": "-1"},
        {"breaks_min": "65"},  # the whole span
        {"end": "14:05:00"},  # the end is the start
        {"start": "06:00:00", "end": "22:30:00", "breaks_min": "0"},  # over 16 h
        {"day": "2026-11-16"},  # after today
        {"task": '"5"'},
        {"task": '"t05"'},  # a display id has no leading zero
        {"task": '"T5"'},
        {"task": "5"},
        {"task": "-"},
    ],
)
def test_a_bad_block_makes_its_task_bad(tmp_path: Path, fields: dict[str, str]) -> None:
    hands = read(tmp_path, block(OTHER), block(**fields))
    assert hands.bad == {UUID}  # type: ignore[attr-defined]
    assert list(hands.times) == [OTHER]  # type: ignore[attr-defined]


def test_a_missing_breaks_line_is_no_breaks(tmp_path: Path) -> None:
    assert read(tmp_path, block(breaks_min="-")).times[UUID].minutes == 65  # type: ignore[attr-defined]


def test_the_last_block_decides_good_or_bad(tmp_path: Path) -> None:
    good_then_bad = read(tmp_path, block(), block(breaks_min="-1"))
    bad_then_good = read(tmp_path, block(breaks_min="-1"), block())
    assert (good_then_bad.times, good_then_bad.bad) == ({}, {UUID})  # type: ignore[attr-defined]
    assert (list(bad_then_good.times), bad_then_good.bad) == ([UUID], frozenset())  # type: ignore[attr-defined]


@pytest.mark.parametrize("raw", [None, "42", '"not-a-uuid"', '"' + UUID[:-1] + '"'])
def test_a_block_without_a_task_uuid_is_counted_apart(tmp_path: Path, raw: str | None) -> None:
    hands = read(tmp_path, block(None, raw_uuid=raw), block(OTHER))
    assert (hands.unnamed, list(hands.times), hands.bad) == (1, [OTHER], frozenset())  # type: ignore[attr-defined]


def test_no_file_is_no_hand_times(tmp_path: Path) -> None:
    hands = read_hand_times(tmp_path, clock=CLOCK, zone=UTC)
    assert (hands.times, hands.bad, hands.unnamed) == ({}, frozenset(), 0)


def test_a_file_that_isnt_toml_stops_the_read(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="isn't valid TOML"):
        read(tmp_path, "[[timed]\nday = ")
