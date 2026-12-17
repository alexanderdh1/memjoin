"""Forks: a session that starts with another session's lines gets it as `parent_id` (A2.3)."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.forks import Forks
from memjoin.core.sessions import Sessions, StartSource

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


@pytest.fixture
def forks(conn: sqlite3.Connection, transcripts: Path) -> Forks:
    return Forks(conn, transcripts)


def entry(uuid: str, text: str | None = None) -> dict[str, object]:
    return {"type": "user", "uuid": uuid, "message": {"content": text or f"line {uuid}"}}


def session(
    conn: sqlite3.Connection,
    transcripts: Path,
    ext_id: str,
    lines: list[object] | None,
    *,
    started: timedelta = timedelta(0),
    cwd: str = CWD,
    status: str = "pending",
) -> int:
    """A session started at T0 + `started`; `lines` (if given) become its copy."""
    Sessions(conn, FixedClock(T0 + started)).start(
        ext_id, cwd=cwd, transcript_src=None, source=StartSource.STARTUP
    )
    if lines is not None:
        text = "".join(
            (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines
        )
        (transcripts / f"{ext_id}.jsonl").write_text(text, encoding="utf-8", newline="")
    conn.execute(
        "UPDATE sessions SET status = ?, ended_at = ?, copied_at = ? WHERE ext_id = ?",
        (status, format_instant(T0 + started), format_instant(T0 + started), ext_id),
    )
    return int(conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()[0])


def parent(conn: sqlite3.Connection, sid: int) -> int | None:
    value: int | None = conn.execute(
        "SELECT parent_id FROM sessions WHERE id = ?", (sid,)
    ).fetchone()[0]
    return value


def uuids(*names: str) -> list[object]:
    return [entry(n) for n in names]


H = timedelta(hours=1)


def test_a_fork_is_linked_to_the_session_it_copied(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    a = session(conn, transcripts, "a", uuids("u1", "u2", "u3", "u4"))
    b = session(conn, transcripts, "b", uuids("u1", "u2", "u3", "u9", "u10"), started=H)
    assert forks.link() == [(b, a)]
    assert (parent(conn, a), parent(conn, b)) == (None, a)


def test_sessions_without_a_shared_uuid_stay_unlinked(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    a = session(conn, transcripts, "a", uuids("u1", "u2"))
    b = session(conn, transcripts, "b", uuids("u8", "u9"), started=H)
    assert forks.link() == []
    assert (parent(conn, a), parent(conn, b)) == (None, None)


def test_the_earlier_session_is_the_parent_even_with_the_same_start(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    # an import gives a fork its first line's time: the same start as its parent
    a = session(conn, transcripts, "a", uuids("u1", "u2", "u3"))
    b = session(conn, transcripts, "b", uuids("u1", "u2", "u7"))
    assert forks.link() == [(b, a)]
    assert parent(conn, a) is None


def test_the_start_time_orders_before_the_id(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    b = session(conn, transcripts, "b", uuids("u1", "u2", "u7"), started=H)
    a = session(conn, transcripts, "a", uuids("u1", "u2", "u3"))
    assert forks.link() == [(b, a)]


@pytest.mark.parametrize("cwd", ["/home/example/other", "/home/example/plot-app/sub"])
def test_another_folder_is_never_a_parent(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks, cwd: str
) -> None:
    session(conn, transcripts, "a", uuids("u1", "u2"), cwd=cwd)
    b = session(conn, transcripts, "b", uuids("u1", "u2", "u9"), started=H)
    assert forks.link() == []
    assert parent(conn, b) is None


def test_a_fork_of_a_fork_links_to_the_fork(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    a = session(conn, transcripts, "a", uuids("u1", "u2", "u3"))
    b = session(conn, transcripts, "b", uuids("u1", "u2", "b1", "b2"), started=H)
    c = session(conn, transcripts, "c", uuids("u1", "u2", "b1", "b2", "c1"), started=2 * H)
    assert sorted(forks.link()) == [(b, a), (c, b)]


def test_a_later_fork_of_the_same_parent_links_to_the_parent(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    a = session(conn, transcripts, "a", uuids("u1", "u2", "u3", "u4"))
    b = session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H)
    c = session(conn, transcripts, "c", uuids("u1", "u2", "u3", "u4", "c1"), started=2 * H)
    assert sorted(forks.link()) == [(b, a), (c, a)]


def test_a_tie_in_overlap_goes_to_the_later_session(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    # C forked from A at B's fork point: B's copy holds the same lines, so B serves as well
    a = session(conn, transcripts, "a", uuids("u1", "u2"))
    b = session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H)
    c = session(conn, transcripts, "c", uuids("u1", "u2", "c1"), started=2 * H)
    assert sorted(forks.link()) == [(b, a), (c, b)]


def test_a_missing_middle_copy_falls_back_to_the_older_ancestor(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    a = session(conn, transcripts, "a", uuids("u1", "u2", "u3"))
    session(conn, transcripts, "b", None, started=H)
    c = session(conn, transcripts, "c", uuids("u1", "u2", "b1", "c1"), started=2 * H)
    assert forks.link() == [(c, a)]


def test_a_uuid_only_inside_message_text_is_no_link(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    session(conn, transcripts, "a", [entry("x1", "the id was u1 and u2")])
    b = session(conn, transcripts, "b", uuids("u1", "u2", "u3"), started=H)
    assert forks.link() == []
    assert parent(conn, b) is None


def test_lines_without_a_uuid_are_passed_over_by_the_probe(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    a = session(conn, transcripts, "a", uuids("u1", "u2"))
    head: list[object] = [{"type": "ai-title"}, {"type": "mode"}, {"type": "forgotten"}, "bad"]
    b = session(conn, transcripts, "b", [*head, *uuids("u1", "u2", "b1")], started=H)
    assert forks.link() == [(b, a)]


def test_forgotten_uuids_are_not_probed(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    # the first three uuids of the fork are forgotten (blanked in a's copy too)
    a = session(conn, transcripts, "a", [{"type": "forgotten"}] * 3 + uuids("u4", "u5"))
    b = session(conn, transcripts, "b", uuids("f1", "f2", "f3", "u4", "u5", "b1"), started=H)
    conn.executemany(
        "INSERT INTO forgotten_entries (entry_uuid) VALUES (?)", [("f1",), ("f2",), ("f3",)]
    )
    assert forks.link() == [(b, a)]


def test_a_copy_with_no_uuid_at_all_is_no_error(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    session(conn, transcripts, "a", uuids("u1"))
    b = session(conn, transcripts, "b", [{"type": "forgotten"}, {"type": "mode"}], started=H)
    assert forks.link() == []
    assert parent(conn, b) is None


def test_a_linked_session_is_left_as_it_is(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    a = session(conn, transcripts, "a", uuids("u1", "u2"))
    other = session(conn, transcripts, "o", uuids("z1"), started=H / 2)
    b = session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H)
    conn.execute("UPDATE sessions SET parent_id = ? WHERE id = ?", (other, b))
    assert forks.link() == []
    assert parent(conn, b) == other
    assert a != other


def test_missing_copies_and_forgotten_candidates_give_no_link(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    gone = session(conn, transcripts, "g", uuids("u1", "u2"))
    conn.execute("UPDATE sessions SET forgotten_at = ? WHERE id = ?", (format_instant(T0), gone))
    session(conn, transcripts, "m", None, started=H / 2)  # a candidate without a copy
    b = session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H)
    c = session(conn, transcripts, "c", None, started=2 * H)  # a child without a copy
    assert forks.link() == []
    assert (parent(conn, b), parent(conn, c)) == (None, None)


@pytest.mark.parametrize("status", ["done", "running", "skipped", "failed", "idle"])
def test_only_pending_sessions_are_linked(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks, status: str
) -> None:
    session(conn, transcripts, "a", uuids("u1", "u2"))
    b = session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H, status=status)
    assert forks.link() == []
    assert parent(conn, b) is None


@pytest.mark.parametrize("status", ["done", "skipped", "failed", "running"])
def test_a_parent_in_any_state_counts(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks, status: str
) -> None:
    a = session(conn, transcripts, "a", uuids("u1", "u2"), status=status)
    b = session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H)
    assert forks.link() == [(b, a)]


def test_inherited_is_the_parents_uuids(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    a = session(conn, transcripts, "a", [*uuids("u1", "u2", "u3"), {"type": "mode"}])
    session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H)
    forks.link()
    sessions = Sessions(conn, FixedClock(T0))
    assert forks.inherited(sessions.get("b")) == {"u1", "u2", "u3"}
    assert forks.inherited(sessions.get("a")) == frozenset()
    assert a == parent(conn, sessions.get("b").id)


def test_inherited_from_a_parent_whose_copy_is_gone_is_empty(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    session(conn, transcripts, "a", uuids("u1", "u2"))
    session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H)
    forks.link()
    (transcripts / "a.jsonl").unlink()
    assert Forks(conn, transcripts).inherited(Sessions(conn, FixedClock(T0)).get("b")) == set()


def test_a_copy_that_comes_later_is_linked_by_the_same_instance(
    conn: sqlite3.Connection, transcripts: Path, forks: Forks
) -> None:
    # `--auto` keeps one builder across rounds while the detached copy job writes copies
    session(conn, transcripts, "a", None)
    b = session(conn, transcripts, "b", uuids("u1", "u2", "b1"), started=H)
    assert forks.link() == []
    (transcripts / "a.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in uuids("u1", "u2")), encoding="utf-8"
    )
    assert forks.link() == [
        (b, int(conn.execute("SELECT id FROM sessions WHERE ext_id = 'a'").fetchone()[0]))
    ]
