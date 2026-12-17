"""A fork's copied parent lines are read once (wave 2, A2.3): batch, pre-filter, apply."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.apply import Applier
from memjoin.core.batch import BatchBuilder
from memjoin.core.changes import InvalidChangeList
from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.forks import Forks
from memjoin.core.queue import Queue, RunPart
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tokens import HeuristicTokenCounter

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
ZONE = local_zone("Europe/Berlin")
COUNTER = HeuristicTokenCounter()
H = timedelta(hours=1)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0 + 3 * H)


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


def prompt(uuid: str, text: str) -> dict[str, object]:
    return {"type": "user", "uuid": uuid, "origin": {"kind": "human"}, "message": {"content": text}}


def answer(uuid: str, text: str) -> dict[str, object]:
    return {
        "type": "assistant",
        "uuid": uuid,
        "message": {"content": [{"type": "text", "text": text}]},
    }


SHARED: list[dict[str, object]] = [
    prompt("u1", "shared prompt one"),
    answer("u2", "shared answer one"),
    prompt("u3", "shared prompt two"),
    answer("u4", "shared answer two"),
]


def session(
    conn: sqlite3.Connection,
    transcripts: Path,
    ext_id: str,
    lines: list[dict[str, object]],
    *,
    started: timedelta = timedelta(0),
    status: str = "pending",
    read_upto: int = 0,
) -> int:
    Sessions(conn, FixedClock(T0 + started)).start(
        ext_id, cwd=CWD, transcript_src=None, source=StartSource.STARTUP
    )
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (transcripts / f"{ext_id}.jsonl").write_text(text, encoding="utf-8", newline="")
    conn.execute(
        "UPDATE sessions SET status = ?, ended_at = ?, copied_at = ?, read_upto = ? "
        "WHERE ext_id = ?",
        (status, format_instant(T0 + started), format_instant(T0 + started), read_upto, ext_id),
    )
    return int(conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()[0])


def fork(conn: sqlite3.Connection, transcripts: Path, own: list[dict[str, object]]) -> int:
    return session(conn, transcripts, "b", [*SHARED, *own], started=H)


OWN = [prompt("b1", "fork prompt"), answer("b2", "fork answer")]


def builder(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> BatchBuilder:
    return BatchBuilder(conn, clock, transcripts, ZONE)


def test_one_batch_reads_the_shared_lines_once(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    a = session(conn, transcripts, "a", SHARED)
    b = fork(conn, transcripts, OWN)
    batch = builder(conn, clock, transcripts).next([])  # links the fork in the same call
    assert batch is not None
    assert conn.execute("SELECT parent_id FROM sessions WHERE id = ?", (b,)).fetchone()[0] == a
    assert [(p.session.id, p.from_line, p.to_line) for p in batch.parts] == [(a, 0, 4), (b, 0, 6)]
    for text in ("shared prompt one", "shared answer one", "shared prompt two"):
        assert batch.text.count(text) == 1
    lines = batch.text.splitlines()
    assert f"s{a}#0 user: shared prompt one" in lines
    assert f"s{b}#4 user: fork prompt" in lines  # physical line numbers stay
    assert f"s{b}#5 claude: fork answer" in lines
    assert not any(line.startswith(f"s{b}#") and "shared" in line for line in lines)


def test_a_parent_read_earlier_leaves_only_the_forks_own_lines(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, transcripts, "a", SHARED, status="done", read_upto=4)
    b = fork(conn, transcripts, OWN)
    batch = builder(conn, clock, transcripts).next([])
    assert batch is not None
    assert [p.session.id for p in batch.parts] == [b]
    assert "shared" not in batch.text
    assert "fork prompt" in batch.text


def test_a_parent_half_read_reads_its_rest_and_the_fork_none_of_it(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    a = session(conn, transcripts, "a", SHARED, read_upto=2)  # lines 0-1 read by an older run
    b = fork(conn, transcripts, OWN)
    batch = builder(conn, clock, transcripts).next([])
    assert batch is not None
    assert [(p.session.id, p.from_line) for p in batch.parts] == [(a, 2), (b, 0)]
    assert "shared prompt one" not in batch.text
    assert batch.text.count("shared prompt two") == 1
    assert f"s{a}#2 user: shared prompt two" in batch.text.splitlines()


def test_a_page_renders_what_was_claimed(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, transcripts, "a", SHARED, status="done", read_upto=4)
    fork(conn, transcripts, OWN)
    batch = builder(conn, clock, transcripts).next([])
    assert batch is not None
    assert builder(conn, clock, transcripts).page(batch.run_id, 1) == batch.pages[0]


def test_a_fork_with_no_prompt_of_its_own_is_prefiltered(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, transcripts, "a", SHARED, status="done", read_upto=4)
    b = fork(conn, transcripts, [answer("b2", "fork answer")])
    assert builder(conn, clock, transcripts).next([]) is None
    status = conn.execute("SELECT status FROM sessions WHERE id = ?", (b,)).fetchone()[0]
    assert status == "skipped"


def test_session_tokens_count_only_the_forks_own_lines(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    session(conn, transcripts, "a", SHARED, status="done", read_upto=4)
    b = fork(conn, transcripts, OWN)
    Forks(conn, transcripts).link()
    own = [
        f"## s{b} · 2026-11-01 · {CWD}",
        f"s{b}#4 user: fork prompt",
        f"s{b}#5 claude: fork answer",
    ]
    expected = COUNTER.count("".join(line + "\n" for line in own))
    got = builder(conn, clock, transcripts).session_tokens(Sessions(conn, clock).get("b"))
    assert got == expected


# --- apply: the summary rule counts only the fork's own prompts ---


def claim(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, *parts: RunPart) -> int:
    started = Queue(conn, clock, transcripts).start_run(
        list(parts), "cc-skill", lambda run_id, claimed: ("text", {"batch_tokens": 1})
    )
    assert started is not None
    return started.run_id


def summaries(run_id: int, *sessions: int) -> str:
    changes = [{"op": "summary", "session": f"s{s}", "text": "worked on plots"} for s in sessions]
    return json.dumps({"run": f"r{run_id}", "changes": changes})


def test_an_inherited_prompt_demands_no_summary_of_the_fork(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    a = session(conn, transcripts, "a", SHARED)
    b = fork(conn, transcripts, [answer("b2", "fork answer")])
    Forks(conn, transcripts).link()
    run_id = claim(conn, clock, transcripts, RunPart(a, 0, 4), RunPart(b, 0, 5))
    Applier(conn, clock, transcripts, ZONE).apply(run_id, summaries(run_id, a))  # no error


def test_an_own_prompt_still_demands_the_forks_summary(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path
) -> None:
    a = session(conn, transcripts, "a", SHARED)
    b = fork(conn, transcripts, OWN)
    Forks(conn, transcripts).link()
    run_id = claim(conn, clock, transcripts, RunPart(a, 0, 4), RunPart(b, 0, 6))
    with pytest.raises(InvalidChangeList, match=f"s{b}"):
        Applier(conn, clock, transcripts, ZONE).apply(run_id, summaries(run_id, a))
