"""The per-prompt push without its records (look-up mode; decisions, 2026-12-20, item 10):
Claude looks records up itself, and the hook still tells its notices."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.marker import TaskStart
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.modes import MODE_REFUSED_LINE
from memjoin.core.push import EMPTY, HEADER, UNTIMED_LINE, Push
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks
from memjoin.core.tokens import HeuristicTokenCounter
from pushes import push_for_prompt

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
ZONE = local_zone("Europe/Berlin")
NOTHING_OPEN = "task end refused: no task open here"


@pytest.fixture
def session(conn: sqlite3.Connection) -> int:
    """A session, and a record that "walrus" clearly matches."""
    conn.executemany(
        "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
        "VALUES (?, ?, 'other', 0.9, '2026-11-02T12:00:00Z')",
        [(f"f-{i}", f"filler record number {i}") for i in range(8)],
    )
    Memory(conn, FixedClock(NOW), ZONE).add_fact(
        "walrus fan", Category.OTHER, provenance=Provenance(Source.STATED), confidence=0.9
    )
    sessions = Sessions(conn, FixedClock(NOW))
    return sessions.start("a", cwd="/x", transcript_src=None, source=StartSource.STARTUP).id


def for_prompt(conn: sqlite3.Connection, session_id: int, **kw: object) -> Push:
    return push_for_prompt(
        conn,
        FixedClock(NOW),
        ZONE,
        session_id=session_id,
        prompt="walrus",
        cwd=None,
        languages=("en",),
        **kw,
    )


def logged(conn: sqlite3.Connection) -> int:
    count: int = conn.execute(
        "SELECT count(*) FROM injection_log WHERE source = 'prompt'"
    ).fetchone()[0]
    return count


def start_task(conn: sqlite3.Connection, session_id: int, tmp_path: Path) -> None:
    tasks = Tasks(conn, FixedClock(NOW), None, tmp_path / "transcripts")
    tasks.start(TaskStart("CSV export", "feature", 45), session_id=session_id)


def test_no_record_is_shown_and_nothing_is_logged(conn: sqlite3.Connection, session: int) -> None:
    assert for_prompt(conn, session, records=False) == EMPTY
    assert logged(conn) == 0
    assert HEADER in for_prompt(conn, session).text  # the same prompt, pushed


def test_a_record_not_shown_is_not_counted_as_seen(conn: sqlite3.Connection, session: int) -> None:
    """The setting switched back mid-session: the next prompt pushes what look-up mode left."""
    assert for_prompt(conn, session, records=False, untimed=True).refs == ()
    back = for_prompt(conn, session)
    assert HEADER in back.text
    assert len(back.refs) == 1


def test_an_untimed_turn_is_still_told(conn: sqlite3.Connection, session: int) -> None:
    result = for_prompt(conn, session, records=False, untimed=True)
    assert (result.text, result.refs, result.truncated) == (UNTIMED_LINE, (), False)
    assert result.tokens == HeuristicTokenCounter().count(UNTIMED_LINE)
    assert logged(conn) == 1


def test_the_notices_keep_their_order(conn: sqlite3.Connection, session: int) -> None:
    result = for_prompt(
        conn, session, records=False, untimed=True, mode_refused=True, end_refused=True
    )
    assert result.text.splitlines() == [UNTIMED_LINE, MODE_REFUSED_LINE, NOTHING_OPEN]
    assert result.refs == ()


def test_a_started_task_is_still_named(
    conn: sqlite3.Connection, session: int, tmp_path: Path
) -> None:
    start_task(conn, session, tmp_path)
    result = for_prompt(conn, session, records=False)
    assert result.text == "task started: t1 CSV export (~45 min)"
    assert result.refs == ("t1",)
    assert for_prompt(conn, session, records=False) == EMPTY  # told once, as with records


def test_with_records_the_same_prompt_shows_both(
    conn: sqlite3.Connection, session: int, tmp_path: Path
) -> None:
    start_task(conn, session, tmp_path)
    result = for_prompt(conn, session)
    assert result.text.splitlines()[:2] == ["task started: t1 CSV export (~45 min)", HEADER]
    assert result.refs[0] == "t1"
    assert len(result.refs) == 2


def test_a_notice_alone_stays_inside_a_small_budget(conn: sqlite3.Connection, session: int) -> None:
    result = for_prompt(
        conn, session, records=False, untimed=True, mode_refused=True, end_refused=True, budget=50
    )
    assert 0 < result.tokens == HeuristicTokenCounter().count(result.text) <= 50
    assert result.refs == ()
    assert result.text.startswith(UNTIMED_LINE)
