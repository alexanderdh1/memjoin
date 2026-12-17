"""Marker reliability (phase 5 eval, part 6; owner, 2026-11-17): counts of how tasks were
opened, start lines the Stop hook didn't read, and the marker log's labels."""

import dataclasses
import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from memjoin.core.ids import new_uuid
from memjoin.core.marker_report import (
    MarkerReport,
    log_counts,
    marker_report,
    read_entries,
    start_line_misses,
)
from memjoin.core.paths import MARKER_LOG

CPH = ZoneInfo("Europe/Copenhagen")
LINE = 'memjoin: task+ "CSV export" feature 45m'
LIST_TASKS = "mcp__plugin_tasks_tasks__list_tasks"


def at(second: int, day: int = 5) -> str:
    return f"2026-11-{day:02d}T12:00:{second:02d}.000Z"


def prompt(second: int, *, day: int = 5, **extra: Any) -> dict[str, Any]:
    return {
        "type": "user",
        "timestamp": at(second, day),
        "message": {"role": "user", "content": "add a CSV export"},
        **extra,
    }


def said(second: int, *blocks: dict[str, Any], day: int = 5, **extra: Any) -> dict[str, Any]:
    return {
        "type": "assistant",
        "timestamp": at(second, day),
        "message": {"role": "assistant", "model": "claude-opus-5-5", "content": list(blocks)},
        **extra,
    }


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def tool(name: str = "Bash") -> dict[str, Any]:
    return {"type": "tool_use", "id": "toolu_1", "name": name, "input": {}}


def result(second: int, day: int = 5) -> dict[str, Any]:
    return {
        "type": "user",
        "timestamp": at(second, day),
        "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1"}]},
    }


# --- the marker log ---


def test_log_labels_come_from_fixed_words() -> None:
    log = "\n".join(
        [
            "2026-11-14T11:24:15Z refused: task:9; unknown like: like:3",
            "2026-11-14T11:25:15Z refused: task+:40",
            "2026-11-14T11:26:15Z refused: mode build (broad folder)",
            "2026-11-14T11:27:15Z ignored: task:5 task+:9",
            "2026-11-14T11:28:15Z ignored at start: task mode",
            "2026-11-14T11:29:15Z skipped: mode build; failed: task+:20",
            "2026-11-14T11:30:15Z unknown domain: in:7; prediction failed: ValueError",
            "2026-11-14T11:31:15Z ignored: secretword:12",
        ]
    )
    assert log_counts(log) == {
        "refused task": 1,
        "refused task+": 1,
        "refused mode": 1,
        "unknown like": 1,
        "ignored task": 1,
        "ignored task+": 1,
        "ignored at start": 1,
        "skipped mode": 1,
        "failed task+": 1,
        "unknown domain": 1,
        "prediction failed": 1,
        "ignored other": 1,
    }


def test_odd_log_lines_are_other() -> None:
    log = "no instant here\n\n2026-11-14T11:24:15Z something odd\n   \n"
    assert log_counts(log) == {"other": 2}


def test_log_since() -> None:
    log = "2026-11-14T11:24:15Z refused: task:9\n2026-11-16T08:27:21Z refused: task:9\n"
    since = datetime(2026, 11, 15, tzinfo=UTC)
    assert log_counts(log, since=since) == {"refused task": 1}
    assert log_counts("no instant\n", since=since) == {}  # undated: can't be placed after


# --- start lines in the transcripts ---


def misses(entries: list[dict[str, Any]], since: datetime | None = None) -> tuple[int, int]:
    found, lost, _ = start_line_misses(iter(entries), since=since)
    return found, lost


def test_a_start_line_first_is_read() -> None:
    assert misses([prompt(1), said(2, text(f"{LINE}\nOn it.")), said(3, tool())]) == (1, 0)


def test_a_start_line_after_a_working_tool_is_read_mid_turn() -> None:
    """Plan 0012: a task line at the start of any text counts (was: not read)."""
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(f"{LINE}\nPoint 1."))]
    assert misses([*entries, said(5, text("more"))]) == (1, 0)


def test_a_start_line_after_a_lookup_is_read() -> None:
    entries = [prompt(1), said(2, tool(LIST_TASKS)), result(3), said(4, text(f"{LINE}\nGo."))]
    assert misses(entries) == (1, 0)


def test_a_one_line_start_as_the_last_text_is_read_in_hindsight() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(LINE))]
    assert misses(entries) == (1, 0)


@pytest.mark.parametrize("same_entry", [True, False])
def test_a_one_line_start_followed_by_more_text_is_read_mid_turn(same_entry: bool) -> None:
    entries = [prompt(1), said(2, tool()), result(3)]
    if same_entry:
        entries.append(said(4, text(LINE), text("Done.")))
    else:
        entries += [said(4, text(LINE)), said(5, text("Done."))]
    assert misses(entries) == (1, 0)


def test_a_last_text_without_a_last_line_marker_is_read_mid_turn() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(f"{LINE}\nAll done."))]
    assert misses(entries) == (1, 0)


def test_a_sidechain_start_line_does_not_count() -> None:
    entries = [prompt(1), said(2, text(LINE), isSidechain=True), said(3, text("ok"))]
    assert misses(entries) == (0, 0)


def test_two_turns_each_count() -> None:
    first = [prompt(1), said(2, text(f"{LINE}\nOn it."))]
    second = [prompt(3), said(4, tool()), result(5), said(6, text(f"{LINE}\nx")), said(7, tool())]
    assert misses([*first, *second]) == (2, 0)


def test_a_tool_result_or_meta_line_opens_no_turn() -> None:
    entries = [prompt(1), said(2, text(f"{LINE}\nOn it.")), said(3, tool()), result(4)]
    entries += [prompt(5, isMeta=True), said(6, text(f"{LINE}\nagain")), said(7, tool())]
    assert misses(entries) == (2, 0)  # one turn: the second start line is a mid-turn line


def test_the_same_start_text_twice_is_read_twice_by_position() -> None:
    entries = [prompt(1), said(2, text(f"{LINE}\nGo.")), said(3, tool()), result(4)]
    assert misses([*entries, said(5, text(f"{LINE}\nGo.")), said(6, tool())]) == (2, 0)


def test_a_start_line_without_a_timestamp_is_not_read() -> None:
    blank = said(2, text(f"{LINE}\nGo."))
    del blank["timestamp"]
    assert misses([prompt(1), blank, said(3, tool())]) == (1, 1)


def test_no_start_and_no_text() -> None:
    assert misses([prompt(1), said(2, tool()), result(3)]) == (0, 0)
    assert misses([prompt(1), said(2, text("memjoin: task done"))]) == (0, 0)
    assert misses([said(2, text(f"{LINE}\nbefore any turn"))]) == (0, 0)


def test_transcript_since_counts_only_later_turns() -> None:
    old = [prompt(1, day=4), said(2, tool(), day=4), result(3, day=4)]
    old += [said(4, text(f"{LINE}\nx"), day=4), said(5, tool(), day=4)]
    new = [prompt(1), said(2, text(f"{LINE}\nOn it."))]
    since = datetime(2026, 11, 5, tzinfo=UTC)
    assert misses([*old, *new], since=since) == (1, 0)
    undated = prompt(6)
    del undated["timestamp"]
    later = [undated, said(7, tool()), result(8), said(9, text(f"{LINE}\nx")), said(10, tool())]
    assert misses([*new, *later], since=since) == (1, 0)  # an undated turn: not counted


def test_a_long_file_streams_to_the_same_counts(tmp_path: Path) -> None:
    filler = {"type": "progress", "data": "x" * 200}
    entries: list[dict[str, Any]] = [prompt(1), said(2, tool()), result(3)]
    entries += [filler] * 3000
    undated = said(4, text(f"{LINE}\nx"))
    del undated["timestamp"]  # never read: the hook needs its instant
    entries += [undated, said(5, tool()), prompt(6)]
    entries += [said(7, text(f"{LINE}\nOn it."))]
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    assert start_line_misses(read_entries(path))[:2] == misses(entries) == (2, 1)


def test_read_entries_skips_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    good = [prompt(1), said(2, text(LINE))]
    path.write_bytes(b"\xff\n{\n" + b"".join(json.dumps(e).encode() + b"\n" for e in good))
    assert list(read_entries(path)) == good


# --- the whole report ---


def add_task(
    conn: sqlite3.Connection, declared_s: int, started: str, record_status: str = "current"
) -> None:
    conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, declared_s, status, "
        "started_at, ended_at, active_s, recorded_at, pace, record_status) "
        "VALUES (?, 'CSV export', 'feature', 'build', 30, ?, 'done', ?, ?, 60, ?, 'claude', ?)",
        (new_uuid(), declared_s, started, started, started, record_status),
    )
    conn.commit()


def test_tasks_split_by_how_they_were_opened(conn: sqlite3.Connection, tmp_path: Path) -> None:
    add_task(conn, 0, "2026-11-10T10:00:00Z")
    add_task(conn, 0, "2026-11-10T11:00:00Z")
    add_task(conn, 40, "2026-11-10T12:00:00Z")
    add_task(conn, 0, "2026-11-10T13:00:00Z", record_status="retracted")
    report = marker_report(conn, tmp_path, zone=CPH)
    assert (report.tasks, report.by_start_line, report.by_last_line) == (3, 2, 1)


def test_task_since_is_the_local_day(conn: sqlite3.Connection, tmp_path: Path) -> None:
    add_task(conn, 0, "2026-11-16T23:30:00Z")  # 00:30 on the 17th in Copenhagen
    add_task(conn, 0, "2026-11-16T22:30:00Z")  # 23:30 on the 16th
    report = marker_report(conn, tmp_path, since=date(2026, 11, 17), zone=CPH)
    assert report.tasks == 1


def test_the_report_end_to_end(conn: sqlite3.Connection, tmp_path: Path) -> None:
    folder = tmp_path / "transcripts"
    folder.mkdir()
    undated = said(4, text(f"{LINE}\nx"))
    del undated["timestamp"]  # never read: the hook needs its instant
    lost = [prompt(1), said(2, tool()), result(3), undated, said(5, tool())]
    (folder / "a.jsonl").write_text(
        "not json\n" + "".join(json.dumps(e) + "\n" for e in lost), encoding="utf-8"
    )
    (folder / "b.jsonl").mkdir()  # not a file
    (tmp_path / MARKER_LOG).parent.mkdir(parents=True)
    (tmp_path / MARKER_LOG).write_text("2026-11-16T08:27:21Z refused: task:9\n", encoding="utf-8")
    report = marker_report(conn, tmp_path, zone=CPH)
    assert report == MarkerReport(0, 0, 0, 1, 1, 1, 1, {"refused task": 1}, 0)
    for field in dataclasses.fields(report):
        value = getattr(report, field.name)
        assert isinstance(value, int) or all(isinstance(v, int) for v in value.values())


def test_a_turn_a_fork_repeats_counts_once(conn: sqlite3.Connection, tmp_path: Path) -> None:
    folder = tmp_path / "transcripts"
    folder.mkdir()
    lost = [prompt(1, uuid="u1"), said(2, tool()), result(3), said(4, text(f"{LINE}\nx"))]
    lost += [said(5, tool())]
    fork = [*lost, prompt(6, uuid="u2"), said(7, text(f"{LINE}\nOn it."))]
    for name, turns in (("parent.jsonl", lost), ("fork.jsonl", fork)):
        (folder / name).write_text("".join(json.dumps(e) + "\n" for e in turns), "utf-8")
    report = marker_report(conn, tmp_path, zone=CPH)
    assert (report.start_lines, report.not_read, report.transcripts) == (2, 0, 2)


def test_a_log_that_is_a_folder_reads_as_empty(conn: sqlite3.Connection, tmp_path: Path) -> None:
    (tmp_path / MARKER_LOG).mkdir(parents=True)
    assert marker_report(conn, tmp_path, zone=CPH).log == {}


def test_no_transcripts_and_no_log(conn: sqlite3.Connection, tmp_path: Path) -> None:
    assert marker_report(conn, tmp_path, zone=CPH) == MarkerReport(0, 0, 0, 0, 0, 0, 0, {}, 0)


# --- read, but no task (owner, 2026-11-17: the hook's own losses, e.g. A3.14) ---


@pytest.mark.parametrize(("titles", "no_task"), [(set(), 1), ({"csv export"}, 0), (None, 0)])
def test_a_read_start_line_without_its_task_is_counted(
    titles: set[str] | None, no_task: int
) -> None:
    entries = [prompt(1), said(2, text(f"{LINE}\nOn it.")), said(3, tool())]
    assert start_line_misses(iter(entries), titles=titles) == (1, 0, no_task)


def test_two_starts_in_one_text_count_once_when_one_task_is_missing() -> None:
    two = f'{LINE} · task+ "Docs" writing 20m'
    entries = [prompt(1), said(2, text(f"{two}\nOn it.")), said(3, tool())]
    assert start_line_misses(iter(entries), titles={"csv export"}) == (1, 0, 1)
    assert start_line_misses(iter(entries), titles={"csv export", "docs"}) == (1, 0, 0)


def test_a_hindsight_start_without_its_task_is_counted() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(LINE))]
    assert start_line_misses(iter(entries), titles=set()) == (1, 0, 1)


def test_an_unread_start_line_is_not_also_counted_as_no_task() -> None:
    undated = said(4, text(f"{LINE}\nx"))
    del undated["timestamp"]
    entries = [prompt(1), said(2, tool()), result(3), undated, said(5, tool())]
    assert start_line_misses(iter(entries), titles=set()) == (1, 1, 0)


def test_the_report_checks_titles_against_the_tasks(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    folder = tmp_path / "transcripts"
    folder.mkdir()
    turn = [prompt(1), said(2, text(f"{LINE}\nOn it.")), said(3, tool())]
    (folder / "a.jsonl").write_text("".join(json.dumps(e) + "\n" for e in turn), "utf-8")
    assert marker_report(conn, tmp_path, zone=CPH).no_task == 1
    add_task(conn, 0, "2026-11-05T12:00:00Z", record_status="retracted")  # titled CSV export
    assert marker_report(conn, tmp_path, zone=CPH).no_task == 0  # a retracted task was read


def test_the_untimed_turn_note_is_counted() -> None:
    from memjoin.core.paths import UNTIMED_NOTE

    assert log_counts(f"2026-11-17T10:00:00Z {UNTIMED_NOTE}\n") == {"untimed turn": 1}


# --- mid-turn task lines (plan 0012, cycle C): read by position, as the hook reads them ---

CYCLE = 'memjoin: task done · task+ "Cycle {n}" feature 30m'


def chain() -> list[dict[str, Any]]:
    return [
        prompt(1),
        said(2, text('memjoin: task+ "Cycle 1" feature 30m\nOn it.')),
        said(3, tool()),
        result(4),
        said(5, text(CYCLE.format(n=2) + "\nGoing on.")),
        said(6, tool()),
        result(7),
        said(8, text(CYCLE.format(n=3))),
        said(9, tool()),
        result(10),
        said(11, text("Done.\nmemjoin: task done")),
    ]


def test_a_chain_of_cycles_is_read_whole() -> None:
    assert start_line_misses(iter(chain())) == (3, 0, 0)


def test_lost_mid_turn_tasks_show_as_read_but_no_task() -> None:
    """Replayed over old transcripts, a lost mid-turn task moves from not read to no task."""
    assert start_line_misses(iter(chain()), titles={"cycle 1"}) == (3, 0, 2)


def test_a_sidechain_mid_turn_line_does_not_count() -> None:
    side = said(5, text(CYCLE.format(n=2)), isSidechain=True)
    entries = [prompt(1), said(2, tool()), result(3), side, said(6, text("ok"))]
    assert misses(entries) == (0, 0)


def mid_lines(*first_lines: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = [prompt(1)]
    for line in first_lines:
        entries += [said(2, tool()), result(2), said(3, text(f"{line}\nok"))]
    return entries


def test_mid_turn_lines_past_the_cap_are_not_read() -> None:
    from memjoin.core.start_line import MID_TURN_LINES

    starts = [f'memjoin: task+ "N{n}" other 5m' for n in range(MID_TURN_LINES + 1)]
    assert misses(mid_lines(*starts)) == (MID_TURN_LINES + 1, 1)
    assert misses(mid_lines(*starts[:-1])) == (MID_TURN_LINES, 0)  # exactly the cap


def test_the_cap_counts_every_task_line_as_the_hook_does() -> None:
    from memjoin.core.start_line import MID_TURN_LINES

    ends = ["memjoin: task done"] * MID_TURN_LINES
    assert misses(mid_lines(*ends, 'memjoin: task+ "Late" other 5m')) == (1, 1)


def test_a_single_line_last_start_counts_once() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text('memjoin: task+ "X" other 5m'))]
    assert misses(entries) == (1, 0)


def test_a_last_text_of_several_lines_opening_a_task_is_read() -> None:
    reply = 'memjoin: task+ "Y" other 5m\nmore\nmemjoin: task done'
    assert misses([prompt(1), said(2, tool()), result(3), said(4, text(reply))]) == (1, 0)


def test_a_mid_turn_line_without_a_timestamp_is_not_read() -> None:
    undated = said(4, text(CYCLE.format(n=2)))
    del undated["timestamp"]
    assert misses([prompt(1), said(2, tool()), result(3), undated, said(5, text("ok"))]) == (1, 1)


def test_an_undated_start_line_and_a_dated_mid_turn_line() -> None:
    undated = said(2, text('memjoin: task+ "Cycle 1" feature 30m\nOn it.'))
    del undated["timestamp"]
    entries = [prompt(1), undated, said(3, tool()), result(4), said(5, text(CYCLE.format(n=2)))]
    assert misses([*entries, said(6, text("ok"))]) == (2, 1)


# --- the last line of a text (2026-12-15) ---


def test_a_task_opened_on_a_mid_turn_texts_last_line_is_counted() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(f"Pushed.\n\n{LINE}"))]
    entries.append(said(5, text("more")))
    assert start_line_misses(iter(entries), titles=set()) == (1, 0, 1)
    assert start_line_misses(iter(entries), titles={"csv export"}) == (1, 0, 0)


def test_a_replys_own_last_line_is_no_start_line() -> None:
    entries = [prompt(1), said(2, tool()), result(3), said(4, text(f"Pushed.\n\n{LINE}"))]
    assert misses(entries) == (0, 0)
