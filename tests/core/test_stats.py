"""`memjoin stats` (slice 6 cycle 14): counts over a window, the estimate error all-time."""

import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.ids import new_uuid
from memjoin.core.stats import Stats, line, render, stats

NOW = datetime(2026, 11, 6, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
EDGE = NOW - timedelta(days=30)


def at(moment: datetime) -> str:
    return format_instant(moment)


def session(conn: sqlite3.Connection, started: datetime, status: str = "idle") -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, status, ended_at) "
        "VALUES (?, ?, 'claude-code', '/w', ?, ?, ?)",
        (new_uuid(), new_uuid(), at(started), status, None if status == "idle" else at(started)),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def inject(
    conn: sqlite3.Connection, sid: int, when: datetime, tokens: int, source: str = "card"
) -> None:
    conn.execute(
        "INSERT INTO injection_log (uuid, session_id, source, at, tokens, chars) "
        "VALUES (?, ?, ?, ?, ?, 0)",
        (new_uuid(), sid, source, at(when), tokens),
    )


def run(conn: sqlite3.Connection, started: datetime, status: str, batch: Any = None) -> None:
    data = {} if batch is None else {"batch_tokens": batch}
    conn.execute(
        "INSERT INTO consolidation_runs (uuid, started_at, finished_at, provider, status, stats) "
        "VALUES (?, ?, ?, 'cc-skill', ?, ?)",
        (
            new_uuid(),
            at(started),
            None if status == "running" else at(started),
            status,
            json.dumps(data),
        ),
    )


def task(
    conn: sqlite3.Connection,
    *,
    started: datetime = NOW,
    status: str = "done",
    estimate: float | None = 10.0,
    active_s: int = 600,
    declared_s: int = 0,
    record_status: str = "current",
    title: str = "zqxtask title",
    pace: str = "claude",
) -> None:
    conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, declared_s, status, started_at, "
        "ended_at, active_s, record_status, recorded_at, pace) "
        "VALUES (?, ?, 'feature', 'build', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            new_uuid(),
            title,
            estimate,
            declared_s,
            status,
            at(started),
            None if status == "active" else at(started),
            active_s,
            record_status,
            at(started),
            pace,
        ),
    )


# --- empty ---


def test_an_empty_database(conn: sqlite3.Connection) -> None:
    s = stats(conn, CLOCK)
    assert s.injected == (0, 0, 0)
    assert s.estimate == {}
    text = render(s)
    assert "no injections yet" in text
    assert "too few finished tasks" in text
    assert line(s) == "30 days: 0 sessions · no injections"


# --- windows ---


def test_sessions_by_status_with_an_exact_boundary(conn: sqlite3.Connection) -> None:
    session(conn, EDGE, "done")
    session(conn, EDGE - timedelta(seconds=1), "done")
    session(conn, NOW, "pending")
    session(conn, NOW, "idle")
    assert stats(conn, CLOCK).sessions == {"done": 1, "pending": 1, "idle": 1}


def going(conn: sqlite3.Connection, started: datetime, status: str) -> int:
    sid = session(conn, started, status)
    conn.execute("UPDATE sessions SET ended_at = NULL WHERE id = ?", (sid,))
    return sid


def test_sessions_still_going_are_counted_in_the_window(conn: sqlite3.Connection) -> None:
    going(conn, EDGE, "done")
    going(conn, EDGE - timedelta(seconds=1), "done")
    session(conn, NOW, "idle")  # going (the helper leaves an idle one unended)
    session(conn, NOW, "done")  # ended in the window
    s = stats(conn, CLOCK)
    assert (s.going, s.sessions) == (2, {"done": 2, "idle": 1})
    assert "sessions: done 2, idle 1; going 2\n" in render(s)
    assert line(s).startswith("30 days: 3 sessions (2 consolidated), 2 still going · ")


def test_no_session_going_adds_nothing(conn: sqlite3.Connection) -> None:
    session(conn, NOW, "done")
    s = stats(conn, CLOCK)
    assert s.going == 0
    assert "sessions: done 1\n" in render(s)
    assert "going" not in line(s)


def test_only_sessions_going(conn: sqlite3.Connection) -> None:
    session(conn, NOW, "idle")
    assert line(stats(conn, CLOCK)).startswith("30 days: 1 session, 1 still going · ")


def test_injections(conn: sqlite3.Connection) -> None:
    old = session(conn, NOW - timedelta(days=40))  # started before, injected inside
    a = session(conn, NOW)
    b = session(conn, NOW)
    inject(conn, old, NOW, 100, "card")
    inject(conn, a, NOW, 1000, "prompt")
    inject(conn, a, EDGE, 200, "tool:recall")
    inject(conn, b, NOW, 50, "tool:x")
    inject(conn, b, EDGE - timedelta(seconds=1), 9999, "card")  # outside
    s = stats(conn, CLOCK)
    assert s.injected == (3, 1350, 1200)
    assert s.by_source == {"card": 100, "prompt": 1000, "tool": 250}
    assert s.sessions == {"idle": 2}  # the old session started outside the window


def test_what_late_texts_brought_counts_as_tool(conn: sqlite3.Connection) -> None:
    sid = session(conn, NOW)
    inject(conn, sid, NOW, 60, "tool:result")
    inject(conn, sid, NOW, 90, "tool:document")
    inject(conn, sid, NOW, 50, "tool:recall")
    assert stats(conn, CLOCK).by_source == {"tool": 200}


def test_rounding_half_up(conn: sqlite3.Connection) -> None:
    a, b = session(conn, NOW), session(conn, NOW)
    inject(conn, a, NOW, 3)
    inject(conn, b, NOW, 2)
    assert "3 tokens injected per session" in line(stats(conn, CLOCK))  # 5 / 2 = 2.5 → 3


def test_runs_and_batch_tokens(conn: sqlite3.Connection) -> None:
    run(conn, NOW, "done", 12000)
    run(conn, NOW, "failed", 500)
    run(conn, NOW, "done")  # no batch_tokens
    run(conn, NOW, "done", "lots")
    run(conn, NOW, "done", -5)
    run(conn, NOW, "done", 2.5)
    run(conn, NOW, "running", True)
    run(conn, EDGE - timedelta(seconds=1), "done", 7)
    s = stats(conn, CLOCK)
    assert s.runs == {"done": 5, "failed": 1, "running": 1}
    assert s.batch_tokens == 12500


def test_tasks_and_measured_hours(conn: sqlite3.Connection) -> None:
    task(conn, status="done", active_s=3600)
    task(conn, status="done", estimate=None, active_s=30)  # counted in hours, not in estimates
    task(conn, status="dropped")
    task(conn, status="active")
    task(conn, status="done", record_status="retracted", active_s=7200)
    task(conn, started=EDGE - timedelta(days=1), status="done", active_s=1800)  # ended outside too
    s = stats(conn, CLOCK)
    assert s.tasks == {"done": 2, "dropped": 1, "active": 1}
    assert s.measured_h == pytest.approx((3600 + 30) / 3600)


# --- the estimate error ---


def test_the_estimate_error(conn: sqlite3.Connection) -> None:
    for ratio in (0.5, 0.8, 3.0):
        task(conn, estimate=10.0, active_s=int(ratio * 600))
    task(conn, started=NOW - timedelta(days=400), estimate=10.0, active_s=600)  # all-time: counts
    task(conn, estimate=10.0, active_s=59)  # under a minute
    task(conn, estimate=10.0, active_s=600, declared_s=600)  # hindsight guard
    task(conn, estimate=10.0, active_s=600, record_status="retracted")
    task(conn, status="dropped")
    n, ratio, error, mean = stats(conn, CLOCK).estimate["claude"]
    assert n == 4
    assert ratio == pytest.approx(0.9)  # median of 0.5, 0.8, 1.0, 3.0
    assert error == pytest.approx(0.35)  # median of |r-1|: 0.5, 0.2, 0.0, 2.0
    assert mean == pytest.approx(0.675)  # their mean (the brief's mean deviation)


def test_the_estimate_needs_three(conn: sqlite3.Connection) -> None:
    task(conn, active_s=60)
    task(conn, active_s=600)
    assert stats(conn, CLOCK).estimate == {}
    task(conn, active_s=600)
    assert stats(conn, CLOCK).estimate["claude"][0] == 3


def test_the_estimate_error_is_per_pace(conn: sqlite3.Connection) -> None:
    for ratio in (0.5, 0.5, 0.5):
        task(conn, estimate=10.0, active_s=int(ratio * 600))
    for ratio in (2.0, 2.0, 2.0):
        task(conn, estimate=10.0, active_s=int(ratio * 600), pace="user")
    s = stats(conn, CLOCK)
    assert s.estimate["claude"] == pytest.approx((3, 0.5, 0.5, 0.5))
    assert s.estimate["user"] == pytest.approx((3, 2.0, 1.0, 1.0))
    assert render(s).endswith(
        "estimates: at Claude's pace x0.5 actual, typically off 50 %, mean 50 % (n=3)"
        "; at the user's pace x2.0 actual, typically off 100 %, mean 100 % (n=3)\n"
    )
    assert list(s.estimate) == ["claude", "user"]


def test_a_pace_under_three_is_left_out(conn: sqlite3.Connection) -> None:
    for _ in range(3):
        task(conn, active_s=600)
    for _ in range(2):
        task(conn, active_s=600, pace="user")
    s = stats(conn, CLOCK)
    assert list(s.estimate) == ["claude"]
    assert "the user's pace" not in render(s)
    task(conn, active_s=600, pace="user")
    assert list(stats(conn, CLOCK).estimate) == ["claude", "user"]


def test_only_the_users_pace_has_enough(conn: sqlite3.Connection) -> None:
    for _ in range(3):
        task(conn, active_s=1200, pace="user")
    assert render(stats(conn, CLOCK)).endswith(
        "estimates: at the user's pace x2.0 actual, typically off 100 %, mean 100 % (n=3)\n"
    )


# --- the line and privacy ---


def test_the_line(conn: sqlite3.Connection) -> None:
    sid = session(conn, NOW, "done")
    session(conn, NOW, "done")
    inject(conn, sid, NOW, 4100)
    for ratio in (1.0, 1.4, 2.0):
        task(conn, estimate=10.0, active_s=int(ratio * 600))
    assert line(stats(conn, CLOCK)) == (
        "30 days: 2 sessions (2 consolidated) · 4,100 tokens injected per session (max 4,100)"
        " · card median 4,100 tokens (max 4,100), cut 0 of 1"
    )


def test_the_line_goes_to_claude_so_it_holds_no_calibration(conn: sqlite3.Connection) -> None:
    """`/memory-review` shows it; Claude never sees calibration. `render` is the owner's."""
    for ratio in (1.0, 1.4, 2.0):
        task(conn, estimate=10.0, active_s=int(ratio * 600))
    card(conn, session(conn, NOW), NOW, 1200, truncated=True)
    s = stats(conn, CLOCK)
    assert "card median" in line(s)
    assert re.search(r"x\d|%|estimate", line(s)) is None
    assert "estimates: at Claude's pace x1.4" in render(s)


# --- the scoreboard (phase 4 cycle 12c) ---


def scored(
    conn: sqlite3.Connection,
    active_s: int,
    raw: float,
    combined: float,
    *,
    kind: float | None = None,
    scaled: float | None = None,
    pace: str = "claude",
) -> None:
    task(conn, estimate=raw, active_s=active_s, pace=pace)
    conn.execute(
        "INSERT INTO task_predictions (task_id, kind_min, scaled_min, combined_min) "
        "VALUES ((SELECT max(id) FROM tasks), ?, ?, ?)",
        (kind, scaled, combined),
    )


def board_lines(conn: sqlite3.Connection) -> list[str]:
    text = render(stats(conn, CLOCK, scoreboard=True)).splitlines()
    return text[next(i for i, x in enumerate(text) if x.startswith("scoreboard")) :]


def test_the_scoreboard_lines(conn: sqlite3.Connection) -> None:
    scored(conn, 1800, 60.0, 24.0, kind=20.0, scaled=25.0)
    scored(conn, 600, 20.0, 8.0, scaled=12.0)
    assert board_lines(conn) == [
        "scoreboard, Claude's pace · 2 scored tasks",
        "raw: miss x2.00, n=2, noticed 2, worst 30 min, longer 0",
        "kind: miss x1.50, n=1, noticed 0, worst 10 min, longer 1",
        "scaled: miss x1.20, n=2, noticed 0, worst 5 min, longer 1",
        "combined: miss x1.25, n=2, noticed 0, worst 6 min, longer 2",
    ]


def test_no_scored_tasks_yet(conn: sqlite3.Connection) -> None:
    task(conn)
    assert board_lines(conn) == ["scoreboard: no scored tasks yet"]


def test_a_pace_without_scored_tasks_is_left_out(conn: sqlite3.Connection) -> None:
    scored(conn, 600, 10.0, 10.0, pace="user")
    assert board_lines(conn) == [
        "scoreboard, the user's pace · 1 scored task",
        "raw: miss x1.00, n=1, noticed 0, worst 0 min, longer 0",
        "combined: miss x1.00, n=1, noticed 0, worst 0 min, longer 0",
    ]


def test_both_paces_claude_first(conn: sqlite3.Connection) -> None:
    scored(conn, 600, 10.0, 10.0, pace="user")
    scored(conn, 600, 10.0, 10.0)
    headings = [x for x in board_lines(conn) if x.startswith("scoreboard")]
    assert headings == [
        "scoreboard, Claude's pace · 1 scored task",
        "scoreboard, the user's pace · 1 scored task",
    ]


def test_by_shows_once_there_is_one(conn: sqlite3.Connection) -> None:
    for _ in range(3):
        scored(conn, 600, 10.0, 10.0)
    assert not any(x.startswith("by:") for x in board_lines(conn))
    scored(conn, 600, 10.0, 10.0)
    assert "by: under 1 of 1" in board_lines(conn)


def many(conn: sqlite3.Connection, count: int, raw: float, combined: float) -> None:
    for n in range(count):
        wobble = 1 + (n % 5) / 10
        scored(conn, 1200, raw * wobble, combined * wobble)


def test_no_test_line_under_thirty(conn: sqlite3.Connection) -> None:
    many(conn, 29, 100.0, 20.0)
    assert not any(x.startswith("test:") for x in board_lines(conn))


@pytest.mark.parametrize(
    ("raw", "combined", "wording"),
    [
        (100.0, 20.0, "test: combined better than raw, p="),
        (20.0, 100.0, "test: combined worse than raw, p="),
    ],
)
def test_the_test_says_which_way(
    conn: sqlite3.Connection, raw: float, combined: float, wording: str
) -> None:
    many(conn, 30, raw, combined)
    assert any(x.startswith(wording) for x in board_lines(conn))


def test_the_test_can_find_no_difference(conn: sqlite3.Connection) -> None:
    for _ in range(30):
        scored(conn, 1200, 40.0, 40.0)
    assert "test: combined no different from raw, p=1.000" in board_lines(conn)


def test_the_scoreboard_is_only_built_when_asked(conn: sqlite3.Connection) -> None:
    """`memjoin review` pays for no permutation test."""
    many(conn, 3, 100.0, 20.0)
    s = stats(conn, CLOCK)
    assert s.boards is None
    assert "scoreboard" not in render(s)


def test_one_session(conn: sqlite3.Connection) -> None:
    session(conn, NOW, "done")
    assert line(stats(conn, CLOCK)).startswith("30 days: 1 session (1 consolidated)")


def test_no_titles_ever(conn: sqlite3.Connection) -> None:
    for _ in range(3):
        task(conn, title="zqxsecret project task")
    s = stats(conn, CLOCK)
    assert "zqxsecret" not in render(s) + line(s)


def test_stats_reads_only(conn: sqlite3.Connection) -> None:
    session(conn, NOW, "done")
    before = conn.total_changes
    stats(conn, CLOCK, days=7)
    assert conn.total_changes == before


def test_the_window_is_a_parameter(conn: sqlite3.Connection) -> None:
    session(conn, NOW - timedelta(days=5), "done")
    assert stats(conn, CLOCK, days=7).sessions == {"done": 1}
    assert stats(conn, CLOCK, days=1).sessions == {}
    assert isinstance(stats(conn, CLOCK), Stats)


# --- the alone / with-Claude split per topic (owner, 2026-11-18) ---


def domain(
    conn: sqlite3.Connection, name: str, status: str = "current", into: int | None = None
) -> int:
    cur = conn.execute(
        "INSERT INTO domains (uuid, name, record_status, corrected_by, recorded_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (new_uuid(), name, status, into, at(NOW)),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def split_task(
    conn: sqlite3.Connection,
    alone: int | None,
    active: int,
    domain_id: int | None = None,
    *,
    ended: datetime = NOW,
    status: str = "done",
    record_status: str = "current",
    title: str = "zqxtask title",
) -> None:
    conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, estimate_min, status, started_at, ended_at, "
        "active_s, alone_s, record_status, recorded_at, pace, domain_id) "
        "VALUES (?, ?, 'reading', 'learn', 10, ?, ?, ?, ?, ?, ?, ?, 'user', ?)",
        (
            new_uuid(),
            title,
            status,
            at(ended),
            None if status == "active" else at(ended),
            active,
            alone,
            record_status,
            at(ended),
            domain_id,
        ),
    )


def split_line(conn: sqlite3.Connection) -> str:
    [found] = [x for x in render(stats(conn, CLOCK)).splitlines() if x.startswith("alone /")]
    return found


def test_no_split_tasks_yet(conn: sqlite3.Connection) -> None:
    s = stats(conn, CLOCK)
    assert s.split == ()
    assert split_line(conn) == "alone / with Claude: no reading or exercise tasks yet"
    text = render(s)
    assert text.index("tasks: ") < text.index("alone / ") < text.index("estimates: ")


def test_one_topic_is_weighted_by_time(conn: sqlite3.Connection) -> None:
    pp = domain(conn, "parallel programming")
    split_task(conn, 0, 600, pp)
    split_task(conn, 3000, 3000, pp)
    assert split_line(conn) == "alone / with Claude: parallel programming 83 % / 17 % (2 tasks)"


@pytest.mark.parametrize(
    ("alone", "active", "shown"),
    [
        (0, 600, "0 % / 100 %"),
        (600, 600, "100 % / 0 %"),
        (1, 3, "33 % / 67 %"),
        (5, 200, "3 % / 97 %"),  # 2.5 % rounds half up (banker's rounding would give 2)
        (9, 200, "5 % / 95 %"),  # 4.5 % → 5 (half to even would give 4)
    ],
)
def test_percent_rounds_half_up(
    conn: sqlite3.Connection, alone: int, active: int, shown: str
) -> None:
    split_task(conn, alone, active)
    assert split_line(conn) == f"alone / with Claude: no topic {shown} (1 task)"


def test_topics_by_task_count_then_name_no_topic_last(conn: sqlite3.Connection) -> None:
    a, b, c = domain(conn, "algebra"), domain(conn, "biology"), domain(conn, "chemistry")
    for d, n in ((a, 1), (b, 3), (c, 1), (None, 5)):
        for _ in range(n):
            split_task(conn, 300, 600, d)
    assert split_line(conn) == (
        "alone / with Claude: biology 50 % / 50 % (3 tasks) · algebra 50 % / 50 % (1 task) · "
        "chemistry 50 % / 50 % (1 task) · no topic 50 % / 50 % (5 tasks)"
    )


def test_at_most_five_topics_then_a_count(conn: sqlite3.Connection) -> None:
    for name in ("a1", "a2", "a3", "a4", "a5", "a6", "a7"):
        split_task(conn, 300, 600, domain(conn, name))
    assert split_line(conn).endswith("a5 50 % / 50 % (1 task) · +2 more")
    assert "a6" not in split_line(conn)


def test_only_done_current_split_tasks_in_the_window(conn: sqlite3.Connection) -> None:
    split_task(conn, 600, 600, ended=EDGE)  # on the boundary: in
    split_task(conn, 600, 600, ended=EDGE - timedelta(seconds=1))
    split_task(conn, None, 600)  # not a split task
    split_task(conn, 600, 600, status="active")
    split_task(conn, 600, 600, status="dropped")
    split_task(conn, 600, 600, record_status="retracted")
    split_task(conn, 0, 0)  # no time
    split_task(conn, 0, 600)
    assert split_line(conn) == "alone / with Claude: no topic 50 % / 50 % (2 tasks)"


def test_a_corrected_topic_counts_under_its_last_name(conn: sqlite3.Connection) -> None:
    last = domain(conn, "parallel computing")
    middle = domain(conn, "parallel stuff", "corrected", last)
    first = domain(conn, "paralel programming", "corrected", middle)
    gone = domain(conn, "old topic", "retracted")
    split_task(conn, 600, 600, first)
    split_task(conn, 0, 600, last)
    split_task(conn, 600, 600, gone)
    assert split_line(conn) == (
        "alone / with Claude: parallel computing 50 % / 50 % (2 tasks) · "
        "old topic 100 % / 0 % (1 task)"
    )


def test_a_correction_cycle_does_not_hang(conn: sqlite3.Connection) -> None:
    one = domain(conn, "one")
    two = domain(conn, "two", "corrected", one)
    conn.execute(
        "UPDATE domains SET record_status = 'corrected', corrected_by = ? WHERE id = ?", (two, one)
    )
    split_task(conn, 600, 600, one)
    assert split_line(conn).startswith("alone / with Claude: ")


def test_the_review_line_has_no_split_and_no_titles_show(conn: sqlite3.Connection) -> None:
    split_task(conn, 600, 600, domain(conn, "zqxtopic"), title="zqxsecret")
    s = stats(conn, CLOCK)
    assert "zqxtopic" in render(s)
    assert "zqxtopic" not in line(s)
    assert "alone" not in line(s)
    assert "zqxsecret" not in render(s) + line(s)


# --- the mean error next to the median (eval plan chunk 4, owner 2026-11-17) ---


@pytest.mark.parametrize(
    ("actual_s", "shown"),
    [
        ((600, 600, 2400), "x1.0 actual, typically off 0 %, mean 100 %"),  # one overrun
        ((300, 600, 900), "x1.0 actual, typically off 50 %, mean 33 %"),  # the mean below
        ((600, 675, 900), "x1.1 actual, typically off 13 %, mean 21 %"),  # median 12.5 → 13
        ((600, 600, 825), "x1.0 actual, typically off 0 %, mean 13 %"),  # mean 12.5 → 13
    ],
)
def test_the_mean_error_stands_next_to_the_median(
    conn: sqlite3.Connection, actual_s: tuple[int, ...], shown: str
) -> None:
    for seconds in actual_s:
        task(conn, estimate=10.0, active_s=seconds)
    assert f"estimates: at Claude's pace {shown} (n=3)\n" in render(stats(conn, CLOCK))


# --- the card's tokens (eval plan chunk 4, owner 2026-11-17) ---


def card(
    conn: sqlite3.Connection, sid: int, when: datetime, tokens: int, *, truncated: bool = False
) -> None:
    conn.execute(
        "INSERT INTO injection_log (uuid, session_id, source, at, tokens, chars, truncated) "
        "VALUES (?, ?, 'card', ?, ?, 0, ?)",
        (new_uuid(), sid, at(when), tokens, int(truncated)),
    )


def card_line(conn: sqlite3.Connection) -> str:
    [found] = [x for x in render(stats(conn, CLOCK)).splitlines() if x.startswith("card:")]
    return found


def test_no_cards_yet(conn: sqlite3.Connection) -> None:
    sid = session(conn, NOW)
    inject(conn, sid, NOW, 300, "prompt")
    inject(conn, sid, NOW, 50, "tool:recall")
    s = stats(conn, CLOCK)
    assert s.card == (0, 0.0, 0, 0)
    assert card_line(conn) == "card: no cards yet"
    assert "card" not in line(s)
    text = render(s)
    assert text.index("injected: ") < text.index("card: ") < text.index("consolidation runs")


def test_median_max_and_how_often_the_budget_cut_the_card(conn: sqlite3.Connection) -> None:
    sid = session(conn, NOW)
    for tokens, cut in ((100, False), (300, True), (200, False)):
        card(conn, sid, NOW, tokens, truncated=cut)
    s = stats(conn, CLOCK)
    assert s.card == (3, 200, 300, 1)
    assert (
        card_line(conn) == "card: 3 cards, median 200 tokens, max 300; hit the budget 1 time (33 %)"
    )
    assert line(s).endswith(" · card median 200 tokens (max 300), cut 1 of 3")


def test_an_even_count_rounds_the_median_half_up(conn: sqlite3.Connection) -> None:
    sid = session(conn, NOW)
    card(conn, sid, NOW, 1200)
    card(conn, sid, NOW, 1201)
    assert card_line(conn) == (
        "card: 2 cards, median 1,201 tokens, max 1,201; hit the budget 0 times (0 %)"
    )


def test_one_card_every_card_cut(conn: sqlite3.Connection) -> None:
    sid = session(conn, NOW)
    card(conn, sid, NOW, 1500, truncated=True)
    assert (
        card_line(conn)
        == "card: 1 card, median 1,500 tokens, max 1,500; hit the budget 1 time (100 %)"
    )
    for _ in range(2):
        card(conn, sid, NOW, 1500, truncated=True)
    assert card_line(conn).endswith("hit the budget 3 times (100 %)")
    assert line(stats(conn, CLOCK)).endswith("cut 3 of 3")


def test_cards_are_rows_in_the_window(conn: sqlite3.Connection) -> None:
    """A resumed or compacted session gets a card each time; the window is `at`'s."""
    sid = session(conn, NOW)
    card(conn, sid, EDGE, 400)
    card(conn, sid, NOW, 600)
    card(conn, sid, EDGE - timedelta(seconds=1), 9000, truncated=True)
    s = stats(conn, CLOCK)
    assert s.card == (2, 500, 600, 0)
    assert s.by_source["card"] == 400 + 600
