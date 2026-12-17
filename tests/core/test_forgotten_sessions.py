"""A forgotten session is a tombstone, and forgotten lines and entries never come back
(slice 6 cycle 7; design chunk 2 "Forgotten lines stay blank")."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.blanking import BLANK
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.errors import InvalidOperation
from memjoin.core.revert import Reverter
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.transcript_reader import read_transcript
from memjoin.core.transcripts import copy_transcript

NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)


def entry(uuid: str, text: str, kind: str = "user") -> dict[str, object]:
    return {
        "type": kind,
        "uuid": uuid,
        "origin": {"kind": "human"},
        "message": {"role": kind, "content": text},
    }


def write(path: Path, *entries: dict[str, object]) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


def forget(conn: sqlite3.Connection, session_id: int) -> None:
    """What `forget s…` will do to the row (cycle 8 builds it)."""
    conn.execute(
        "UPDATE sessions SET forgotten_at = ?, status = 'skipped', summary = NULL, "
        "copied_at = NULL WHERE id = ?",
        (format_instant(NOW), session_id),
    )


def events(conn: sqlite3.Connection, session_id: int) -> int:
    sql = "SELECT count(*) FROM time_events WHERE session_id = ?"
    return int(conn.execute(sql, (session_id,)).fetchone()[0])


def test_a_forgotten_session_stores_nothing_again(conn: sqlite3.Connection) -> None:
    sessions = Sessions(conn, FixedClock(NOW))
    s = sessions.start("a", cwd="/w", transcript_src=None, source=StartSource.STARTUP)
    sessions.end("a", reason="exit", cwd="/w", transcript_src=None)
    forget(conn, s.id)
    before = events(conn, s.id)
    for source in StartSource:
        again = sessions.start(
            "a", cwd="/w", transcript_src="/new", source=source, model="claude-x"
        )
        assert again.status == "skipped"
        assert again.forgotten_at is not None
    sessions.prompt("a", cwd="/w", transcript_src="/new")
    sessions.stop("a", cwd="/w", transcript_src="/new")
    sessions.end("a", reason="exit", cwd="/w", transcript_src="/new")
    row = conn.execute("SELECT status, model, transcript_src FROM sessions WHERE id = ?", (s.id,))
    assert tuple(row.fetchone()) == ("skipped", None, None)
    assert events(conn, s.id) == before


def test_the_sweep_never_touches_a_forgotten_session(conn: sqlite3.Connection) -> None:
    sessions = Sessions(conn, FixedClock(NOW))
    s = sessions.start("a", cwd="/w", transcript_src=None, source=StartSource.STARTUP)
    conn.execute("UPDATE sessions SET forgotten_at = ? WHERE id = ?", (format_instant(NOW), s.id))
    later = Sessions(conn, FixedClock(NOW + timedelta(days=1)))
    assert later.sweep_orphans(except_ext_id="b", last_write=lambda _: None) == []


def test_requeue_refuses_a_forgotten_session_and_a_run_leaves_it_out(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    sessions = Sessions(conn, FixedClock(NOW))
    ids = []
    for name in ("a", "b"):
        s = sessions.start(name, cwd="/w", transcript_src=None, source=StartSource.STARTUP)
        sessions.end(name, reason="exit", cwd="/w", transcript_src=None)
        (tmp_path / f"{name}.jsonl").write_text("{}\n", encoding="utf-8")
        conn.execute(
            "UPDATE sessions SET status = 'skipped', copied_at = ? WHERE id = ?",
            (format_instant(NOW), s.id),
        )
        ids.append(s.id)
    run = conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status) "
        "VALUES ('r', ?, ?, 'cc-skill', 'reverted')",
        (format_instant(NOW), format_instant(NOW)),
    ).lastrowid
    for sid in ids:
        conn.execute(
            "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, 0, 1)",
            (run, sid),
        )
    forget(conn, ids[0])
    reverter = Reverter(conn, FixedClock(NOW), tmp_path, UTC)
    with pytest.raises(InvalidOperation, match="forgotten"):
        reverter.requeue(ids[0])
    assert run is not None
    assert [s.id for s in reverter.requeue_run(run)] == [ids[1]]


def test_a_copy_blanks_forgotten_lines_and_entries(tmp_path: Path) -> None:
    src = write(
        tmp_path / "src.jsonl",
        entry("e1", "hello"),
        entry("e2", "walrus secret"),
        entry("e3", "bye"),
        entry("e4", "walrus again", "assistant"),
    )
    dest = tmp_path / "copies"
    copy_transcript(src, dest, "s1", blank={1}, blank_uuids={"e4"})
    lines = (dest / "s1.jsonl").read_text(encoding="utf-8").split("\n")
    assert lines[1] == BLANK
    assert lines[3] == BLANK
    assert "walrus" not in (dest / "s1.jsonl").read_text(encoding="utf-8")
    assert len(lines) == 5  # four lines and the final newline


def test_a_child_session_at_other_line_numbers_is_blanked_by_entry(tmp_path: Path) -> None:
    src = write(tmp_path / "child.jsonl", entry("new", "first"), entry("e2", "walrus secret"))
    copy_transcript(src, tmp_path / "copies", "child", blank_uuids={"e2"})
    assert "walrus" not in (tmp_path / "copies" / "child.jsonl").read_text(encoding="utf-8")


def test_the_reader_skips_a_forgotten_entry_that_reached_a_copy(tmp_path: Path) -> None:
    path = write(tmp_path / "c.jsonl", entry("e1", "hello"), entry("e2", "walrus secret"))
    reading = read_transcript(path, skip_uuids={"e2"})
    assert [line.text for line in reading.lines] == ["hello"]
    assert reading.skipped["type:forgotten"] == 1
    assert reading.end == 2


def test_a_blank_line_is_never_a_prompt(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    path.write_text(BLANK + "\n", encoding="utf-8")
    reading = read_transcript(path)
    assert reading.lines == []
    assert reading.skipped["type:forgotten"] == 1
