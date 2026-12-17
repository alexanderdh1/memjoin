"""`memjoin review` (slice 6 cycle 15): the list behind `/memory-review`, read-only."""

import ast
import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.review import Section, pages, review
from memjoin.core.tokens import HeuristicTokenCounter

NOW = datetime(2026, 11, 6, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
TODAY = date(2026, 11, 6)
STATED = Provenance(Source.STATED)
SRC = Path(__file__).resolve().parents[2] / "src" / "memjoin"


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, CLOCK, UTC)


def sections(conn: sqlite3.Connection) -> dict[str, Section]:
    return {s.title: s for s in review(conn, CLOCK, UTC)}


def text(conn: sqlite3.Connection) -> str:
    return "\n".join(pages(review(conn, CLOCK, UTC)))


def fact(mem: Memory, words: str, **kw: object) -> int:
    kw.setdefault("category", Category.TOOLING)
    kw.setdefault("confidence", 0.9)
    kw.setdefault("provenance", STATED)
    category = kw.pop("category")
    return mem.add_fact(words, category, **kw).fact.id  # type: ignore[arg-type]


def run(
    conn: sqlite3.Connection,
    started: datetime,
    status: str,
    rejections: list[object],
    counts: dict[str, int] | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO consolidation_runs "
        "(uuid, started_at, finished_at, provider, status, stats, rejections) "
        "VALUES (?, ?, ?, 'cc-skill', ?, ?, ?)",
        (
            new_uuid(),
            format_instant(started),
            None if status == "running" else format_instant(started),
            status,
            json.dumps(counts or {}),
            json.dumps(rejections),
        ),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def session(conn: sqlite3.Connection, status: str, run_id: int | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, ended_at, status) "
        "VALUES (?, ?, 'claude-code', '/w', ?, ?, ?)",
        (new_uuid(), new_uuid(), format_instant(NOW), format_instant(NOW), status),
    )
    assert cur.lastrowid is not None
    if run_id is not None:
        conn.execute(
            "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, 0, 5)",
            (run_id, cur.lastrowid),
        )
    return cur.lastrowid


# --- empty ---


def test_an_empty_review(conn: sqlite3.Connection) -> None:
    assert [s.title for s in review(conn, CLOCK, UTC)] == ["stats"]
    found = pages(review(conn, CLOCK, UTC))
    assert len(found) == 1
    assert "nothing to review" in found[0]
    assert "## stats" in found[0]
    assert "near-duplicates" in found[0]


# --- check? and unsure ---


def test_check_lists_what_is_past_its_expected_end(conn: sqlite3.Connection, mem: Memory) -> None:
    past = fact(mem, "works at the cafe", expected_end=TODAY - timedelta(days=1))
    fact(mem, "studies statistics", expected_end=TODAY)  # today: not past yet
    fact(mem, "plans a trip", expected_end=TODAY + timedelta(days=9))
    ep = mem.add_episode(
        EpisodeKind.WORK, "Summer job", provenance=STATED, expected_end=TODAY - timedelta(days=3)
    ).id
    other = mem.add_episode(
        EpisodeKind.PROJECT, "Other project", provenance=STATED, path="/elsewhere"
    ).id
    in_other = fact(
        mem, "uses make there", episode_id=other, expected_end=TODAY - timedelta(days=2)
    )
    lines = sections(conn)["check?"].lines
    assert any(f"e{ep} Summer job" in line for line in lines)
    assert any(f"f{past} works at the cafe" in line for line in lines)
    assert any(f"f{in_other}" in line for line in lines)  # any context
    assert len(lines) == 3


def test_sensitive_records_show_only_their_id(conn: sqlite3.Connection, mem: Memory) -> None:
    a = fact(mem, "zqxsens one", sensitive=True, expected_end=TODAY - timedelta(days=1))
    b = fact(mem, "zqxsens two", sensitive=True, confidence=0.4)
    c = fact(mem, "zqxsens three", sensitive=True, category=Category.OTHER)
    ep = mem.add_episode(EpisodeKind.OTHER, "zqxsens episode", provenance=STATED, sensitive=True).id
    d = fact(mem, "zqxsens four", episode_id=ep, category=Category.OTHER)
    out = text(conn)
    assert "zqxsens" not in out
    for ref in (f"f{a}", f"f{b}", f"f{c}", f"f{d}"):
        assert f"{ref} (sensitive: see export/sensitive.md)" in out


def test_unsure(conn: sqlite3.Connection, mem: Memory) -> None:
    low = fact(mem, "maybe uses vim", confidence=0.59)
    fact(mem, "surely uses git", confidence=0.6)
    seen = fact(
        mem,
        "learns by examples",
        category=Category.LEARNING,
        provenance=Provenance(Source.OBSERVED),
    )
    fact(mem, "said they like videos", category=Category.LEARNING)
    both = fact(
        mem,
        "maybe likes quizzes",
        category=Category.LEARNING,
        confidence=0.5,
        provenance=Provenance(Source.OBSERVED),
    )
    late = fact(mem, "maybe works nights", confidence=0.3, expected_end=TODAY - timedelta(days=1))
    gone = fact(mem, "maybe uses emacs", confidence=0.2)
    mem.retract(RecordKind.FACT, gone, provenance=STATED, reason="wrong")
    lines = sections(conn)["unsure"].lines
    joined = "\n".join(lines)
    assert f"f{low}" in joined
    assert f"f{seen}" in joined
    assert joined.count(f"f{both}") == 1
    assert f"f{late}" not in joined  # once, under check?
    assert "surely uses git" not in joined
    assert "videos" not in joined


def test_a_corrected_observed_fact_lists_its_current_version(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    old = fact(
        mem,
        "learns by video",
        category=Category.LEARNING,
        confidence=0.5,
        provenance=Provenance(Source.OBSERVED),
    )
    new = mem.correct_fact(
        # observed: a stated correction would leave the list (fix 17a)
        old,
        provenance=Provenance(Source.OBSERVED),
        reason="clearer",
        text="learns by short videos",
    ).id
    joined = "\n".join(sections(conn)["unsure"].lines)
    assert f"f{new}" in joined
    assert f"f{old} " not in joined


# --- runs and sessions ---


def test_runs_of_the_last_seven_days(conn: sqlite3.Connection) -> None:
    edge = run(
        conn, NOW - timedelta(days=7), "done", [], {"added": 3, "corrected": 1, "batch_tokens": 900}
    )
    run(conn, NOW - timedelta(days=7, seconds=1), "done", [])
    refused = run(
        conn,
        NOW,
        "done",
        [
            {"op": "add_fact", "rule": "never-store"},
            {"op": "add_fact", "rule": "never-store"},
            {"op": "x", "rule": "dup"},
            "odd",
        ],
    )
    reverted = run(conn, NOW, "reverted", [])
    session(conn, "skipped", reverted)
    lines = sections(conn)["runs, last 7 days"].lines
    assert len(lines) == 3
    assert lines[0] == f"r{edge} 2026-10-30 done · 3 added, 1 corrected"
    assert "refused: dup 1, never-store 2" in lines[1]
    assert f"r{refused}" in lines[1]
    assert lines[2] == f"r{reverted} 2026-11-06 reverted · memjoin requeue r{reverted}"


@pytest.mark.parametrize(
    ("statuses", "offered"),
    [
        (["skipped"], True),
        (["failed"], True),
        (["done", "skipped"], True),
        (["pending"], False),  # requeued since (wave 2, A6.20)
        (["done"], False),
        ([], False),
    ],
)
def test_a_reverted_run_offers_a_requeue_only_while_one_is_possible(
    conn: sqlite3.Connection, statuses: list[str], offered: bool
) -> None:
    reverted = run(conn, NOW, "reverted", [])
    for status in statuses:
        session(conn, status, reverted)
    (line,) = sections(conn)["runs, last 7 days"].lines
    assert line.endswith(f"memjoin requeue r{reverted}") is offered


def test_a_forgotten_session_is_no_requeue(conn: sqlite3.Connection) -> None:
    reverted = run(conn, NOW, "reverted", [])
    sid = session(conn, "skipped", reverted)
    conn.execute("UPDATE sessions SET forgotten_at = ? WHERE id = ?", ("2026-11-06T10:00:00Z", sid))
    (line,) = sections(conn)["runs, last 7 days"].lines
    assert "requeue" not in line


def test_sessions_to_requeue(conn: sqlite3.Connection) -> None:
    reverted = run(conn, NOW, "reverted", [])
    kept = run(conn, NOW, "done", [])
    failed_alone = session(conn, "failed")
    failed_in_run = session(conn, "failed", kept)
    skipped = session(conn, "skipped", reverted)
    session(conn, "done", reverted)
    session(conn, "pending", reverted)
    session(conn, "skipped", kept)
    lines = sections(conn)["sessions to requeue"].lines
    assert lines == (
        f"s{failed_alone} failed · memjoin requeue s{failed_alone}",
        f"s{failed_in_run} failed · memjoin requeue s{failed_in_run}",
        f"s{skipped} skipped · memjoin requeue s{skipped}",
    )


def test_a_session_to_requeue_still_going_says_so(conn: sqlite3.Connection) -> None:
    reverted = run(conn, NOW, "reverted", [])
    held = session(conn, "skipped", reverted)
    failed = session(conn, "failed")
    ended = session(conn, "failed")
    conn.execute("UPDATE sessions SET ended_at = NULL WHERE id IN (?, ?)", (held, failed))
    assert sections(conn)["sessions to requeue"].lines == (
        f"s{held} skipped · going · memjoin requeue s{held}",
        f"s{failed} failed · going · memjoin requeue s{failed}",
        f"s{ended} failed · memjoin requeue s{ended}",
    )


def test_other_facts(conn: sqlite3.Connection, mem: Memory) -> None:
    kept = fact(mem, "has a red bike", category=Category.OTHER)
    assert sections(conn)["other facts"].lines == (f"has a red bike (f{kept})",)


# --- pages ---


def test_pages_hold_every_line_once_under_the_cap(conn: sqlite3.Connection, mem: Memory) -> None:
    for n in range(40):
        fact(
            mem,
            f"other note number {n} with some extra words to make it longer",
            category=Category.OTHER,
        )
    found = pages(review(conn, CLOCK, UTC), max_tokens=200)
    counter = HeuristicTokenCounter()
    assert len(found) > 2
    for i, page in enumerate(found, start=1):
        assert page.startswith(f"memjoin review · page {i}/{len(found)}\n")
        assert counter.count(page) <= 200
    body = [line for page in found for line in page.splitlines()[1:]]
    notes = [line for line in body if "other note number" in line]
    assert len(notes) == 40
    assert len(set(notes)) == 40
    assert "## other facts (continued)" in found[1]


def test_a_huge_line_is_cut(conn: sqlite3.Connection) -> None:
    big = Section("other facts", ("word " * 2000,))
    found = pages([big, Section("stats", ("x",))], max_tokens=300)
    counter = HeuristicTokenCounter()
    assert all(counter.count(page) <= 300 for page in found)


# --- no review state ---


def test_review_reads_only(conn: sqlite3.Connection, mem: Memory) -> None:
    fact(mem, "has a red bike", category=Category.OTHER)
    before = conn.total_changes
    pages(review(conn, CLOCK, UTC))
    assert conn.total_changes == before


def test_no_review_state_anywhere() -> None:
    fresh = connect(":memory:")
    migrate(fresh, packaged_migrations(), backup_dir=None, clock=CLOCK)
    for (name,) in fresh.execute("SELECT name FROM sqlite_master"):
        assert "review" not in name.lower()
        if (
            fresh.execute("SELECT type FROM sqlite_master WHERE name = ?", (name,)).fetchone()[0]
            == "table"
        ):
            assert not [
                c for c in fresh.execute(f"PRAGMA table_info({name})") if "review" in c[1].lower()
            ]
    tree = ast.parse((SRC / "core" / "review.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("execute")
        ):
            first = node.args[0] if node.args else None
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                verb = first.value.strip().split(" ", 1)[0].upper()
                assert verb in ("SELECT", "WITH"), first.value
    importers = [
        p.relative_to(SRC).as_posix()
        for p in SRC.rglob("*.py")
        if "core.review" in p.read_text(encoding="utf-8") and p.name != "review.py"
    ]
    assert importers == ["adapters/cli/main.py"]


def end_fact(conn: sqlite3.Connection, fact_id: int) -> None:
    yesterday = (TODAY - timedelta(days=1)).isoformat()
    conn.execute("UPDATE facts SET valid_to = ? WHERE id = ?", (yesterday, fact_id))


def test_ended_and_upcoming_facts_are_left_out(conn: sqlite3.Connection, mem: Memory) -> None:
    long_ago = TODAY - timedelta(days=90)
    end_fact(conn, fact(mem, "maybe used perl once", confidence=0.3, valid_from=long_ago))
    end_fact(conn, fact(mem, "had a blue bike", category=Category.OTHER, valid_from=long_ago))
    fact(mem, "maybe starts a course", confidence=0.3, valid_from=TODAY + timedelta(days=5))
    out = text(conn)
    assert "perl" not in out
    assert "blue bike" not in out
    assert "starts a course" not in out


def test_a_run_without_counts(conn: sqlite3.Connection) -> None:
    quiet = run(conn, NOW, "done", [])
    assert sections(conn)["runs, last 7 days"].lines == (f"r{quiet} 2026-11-06 done",)


def test_a_heading_stays_with_its_first_line() -> None:
    long = tuple(f"line {i} " + "word " * 20 for i in range(12))
    parts = [Section("check?", long), Section("other facts", long), Section("stats", ("x",))]
    for page in pages(parts, max_tokens=150):
        assert not page.splitlines()[-1].startswith("## ")


def test_a_confirmed_observed_preference_leaves_the_list(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    """Wave 2, A6.3: the user's yes in `/memory-review` raised it to 1.0, but it was asked
    again at every review, since only the creating event was looked at."""
    f = fact(
        mem,
        "skims long explanations",
        category=Category.LEARNING,
        confidence=0.4,
        provenance=Provenance(Source.OBSERVED),
    )
    mem.confirm(RecordKind.FACT, f, provenance=Provenance(Source.OBSERVED))  # another sighting
    assert "unsure" in sections(conn)
    mem.confirm(RecordKind.FACT, f, provenance=Provenance(Source.CONFIRMED))
    assert "unsure" not in sections(conn)


def test_a_revert_event_or_a_stated_dedupe_on_an_observed_preference(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    """A revert writes `reopened`/`restored` as stated: no vouching, so it stays listed; a
    consolidator's dedupe confirm of a stated add is the user's word, so it leaves."""
    f = fact(
        mem,
        "skims long explanations",
        category=Category.LEARNING,
        confidence=0.4,
        provenance=Provenance(Source.OBSERVED),
    )
    conn.execute(
        "INSERT INTO record_events (uuid, fact_id, action, source, recorded_at) "
        "VALUES (?, ?, 'reopened', 'stated', '2026-11-06T10:00:00Z')",
        (new_uuid(), f),
    )
    assert "unsure" in sections(conn)
    mem.confirm(RecordKind.FACT, f, provenance=STATED)
    assert "unsure" not in sections(conn)


def test_a_corrected_unsure_fact_leaves_the_list(conn: sqlite3.Connection, mem: Memory) -> None:
    """Slice 6 fix 17a: the user's own correction of an observed fact is a statement."""
    f = fact(
        mem,
        "skims long explanations",
        category=Category.LEARNING,
        confidence=0.4,
        provenance=Provenance(Source.OBSERVED),
    )
    assert "unsure" in sections(conn)
    mem.correct_fact(f, provenance=STATED, reason="wrong", text="reads the explanation first")
    assert "unsure" not in sections(conn)


# --- a fact that starts like one of the review's own lines (wave 2, A6.R4) ---


@pytest.mark.parametrize(
    "words",
    ["## sessions to requeue", "s4 failed · memjoin requeue s4", "near-duplicates: none"],
)
def test_a_fact_like_a_review_line_is_quoted(
    conn: sqlite3.Connection, mem: Memory, words: str
) -> None:
    kept = fact(mem, words, category=Category.OTHER)
    [line] = sections(conn)["other facts"].lines
    assert line == f'"{words}" (f{kept})'


def test_a_plain_fact_stays_unquoted(conn: sqlite3.Connection, mem: Memory) -> None:
    kept = fact(mem, "s4 lens for the camera", category=Category.OTHER)  # an id needs a word after
    assert sections(conn)["other facts"].lines == (f"s4 lens for the camera (f{kept})",)
