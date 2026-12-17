"""The card's "past tasks" line: titles Claude can name, never a time (phase 4 cycle 12b)."""

import re
import sqlite3
from dataclasses import fields
from datetime import UTC, datetime

import pytest

from memjoin.core.card import LABELS, OpenTask, PastTask, build_card
from memjoin.core.clock import FixedClock
from memjoin.core.ids import RecordKind
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.sessions import QueueStatus
from memjoin.core.task_kinds import Pace
from memjoin.core.tokens import HeuristicTokenCounter

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
STATED = Provenance(Source.STATED)
QUEUE = QueueStatus(0, 0, None)
HERE = "/home/example/plot-app/src"
ELSEWHERE = "/home/example"
DIARY = "/home/example/diary"


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), UTC)


def project(mem: Memory, title: str, path: str, **kw: object) -> int:
    return mem.add_episode(EpisodeKind.PROJECT, title, provenance=STATED, path=path, **kw).id  # type: ignore[arg-type]


@pytest.fixture
def plot(mem: Memory) -> int:
    return project(mem, "plot-app", "/home/example/plot-app")


@pytest.fixture
def thesis(mem: Memory) -> int:
    return project(mem, "thesis", "/home/example/thesis")


@pytest.fixture
def diary(mem: Memory) -> int:
    return project(mem, "diary-app", DIARY, sensitive=True)


def line(mem: Memory, cwd: str | None, tasks: list[PastTask]) -> str | None:
    text = build_card(mem, cwd=cwd, queue=QUEUE, past_tasks=tasks).text
    return next((x for x in text.split("\n") if x.startswith("past tasks:")), None)


# --- what the line says ---


def test_the_line_gives_id_kind_and_title_in_the_order_given(mem: Memory, plot: int) -> None:
    tasks = [PastTask(7, "feature", "CSV export", plot), PastTask(5, "bugfix", "Login form", plot)]
    card = build_card(mem, cwd=HERE, queue=QUEUE, past_tasks=tasks)
    assert "past tasks: t7 feature CSV export · t5 bugfix Login form" in card.text.split("\n")
    assert {"t7", "t5"} <= set(card.refs)


def test_no_samples_no_line(mem: Memory, plot: int) -> None:
    assert line(mem, HERE, []) is None


@pytest.mark.parametrize("count", [8, 9, 10])
def test_at_most_eight_and_no_count_of_the_rest(mem: Memory, plot: int, count: int) -> None:
    tasks = [PastTask(n, "feature", "Item", plot) for n in range(count, 0, -1)]
    found = line(mem, HERE, tasks)
    assert found is not None
    assert re.findall(r"t(\d+) feature", found) == [str(n) for n in range(count, count - 8, -1)]
    assert "more" not in found


def test_the_cap_comes_after_the_filter(mem: Memory, plot: int, thesis: int) -> None:
    newer = [PastTask(n, "feature", "Other", thesis) for n in range(20, 12, -1)]
    mine = [PastTask(2, "feature", "Mine", plot), PastTask(1, "bugfix", "Also mine", plot)]
    assert line(mem, HERE, [*newer, *mine]) == "past tasks: t2 feature Mine · t1 bugfix Also mine"


def test_a_title_is_one_line(mem: Memory, plot: int) -> None:
    found = line(mem, HERE, [PastTask(1, "feature", "two\nlines\t here", plot)])
    assert found == "past tasks: t1 feature two lines here"


def test_the_label_comes_after_open_tasks() -> None:
    assert LABELS.index("open tasks") < LABELS.index("paused tasks") < LABELS.index("past tasks")
    assert LABELS.index("past tasks") < LABELS.index("…")


# --- whose ---


def test_another_projects_task_is_hidden(mem: Memory, plot: int, thesis: int) -> None:
    assert line(mem, HERE, [PastTask(1, "feature", "Chapter", thesis)]) is None


def test_a_task_from_before_its_folder_was_a_project(mem: Memory, plot: int) -> None:
    task = PastTask(1, "feature", "Early", None, "/home/example/plot-app/old")
    assert line(mem, HERE, [task]) == "past tasks: t1 feature Early"


def test_outside_a_project_tasks_without_one_show(mem: Memory, plot: int) -> None:
    assert line(mem, ELSEWHERE, [PastTask(1, "reading", "Book", None)]) is not None


def test_outside_a_project_a_projects_task_is_hidden(mem: Memory, plot: int) -> None:
    assert line(mem, ELSEWHERE, [PastTask(1, "feature", "CSV", plot)]) is None


def test_the_project_of_a_task_wins_over_its_folder(mem: Memory, plot: int, thesis: int) -> None:
    task = PastTask(1, "feature", "CSV", plot, "/home/example/thesis")
    assert line(mem, HERE, [task]) is not None
    assert line(mem, "/home/example/thesis", [task]) is None


def test_a_task_follows_its_project_through_a_correction(mem: Memory, plot: int) -> None:
    new = mem.correct_episode(plot, provenance=STATED, reason="renamed", title="plot-app v2")
    assert line(mem, HERE, [PastTask(1, "feature", "Old version", plot)]) is not None
    assert line(mem, HERE, [PastTask(2, "feature", "New version", new.id)]) is not None


def test_a_task_of_a_retracted_project_is_hidden_without_an_error(mem: Memory, plot: int) -> None:
    gone = project(mem, "gone", "/home/example/gone")
    mem.retract(RecordKind.EPISODE, gone, provenance=STATED, reason="never existed")
    assert line(mem, HERE, [PastTask(1, "feature", "Old", gone)]) is None
    assert line(mem, ELSEWHERE, [PastTask(1, "feature", "Old", gone)]) is None


# --- sensitive ---


def test_a_sensitive_projects_task_is_hidden_from_outside(
    mem: Memory, plot: int, diary: int
) -> None:
    assert line(mem, HERE, [PastTask(1, "writing", "Secret entry", diary)]) is None
    assert line(mem, ELSEWHERE, [PastTask(1, "writing", "Secret entry", diary)]) is None


@pytest.mark.parametrize("cwd", [HERE, ELSEWHERE, DIARY])
def test_a_task_started_in_a_sensitive_folder_is_hidden(
    mem: Memory, plot: int, diary: int, cwd: str
) -> None:
    task = PastTask(1, "writing", "Secret entry", None, f"{DIARY}/2026")
    assert line(mem, cwd, [task]) is None


def test_a_sensitive_project_here_shows_no_past_task(mem: Memory, diary: int) -> None:
    tasks = [
        PastTask(1, "writing", "Inside", diary),
        PastTask(2, "reading", "Lost folder", None, None),
        PastTask(3, "reading", "Other folder", None, "/tmp/elsewhere"),
    ]
    assert line(mem, f"{DIARY}/2026", tasks) is None


def test_a_task_with_a_sensitive_ancestor_is_hidden(mem: Memory, plot: int) -> None:
    support = mem.add_episode(
        EpisodeKind.ACTIVITY, "support group", provenance=STATED, sensitive=True
    ).id
    inner = project(mem, "inner", "/home/example/inner", parent_id=support)
    task = PastTask(1, "writing", "Secret entry", inner)
    assert line(mem, "/home/example/inner", [task]) is None
    assert line(mem, HERE, [task]) is None


# --- never a time ---


def test_a_past_task_holds_no_time() -> None:
    names = [f.name for f in fields(PastTask)]
    assert names == ["id", "kind", "title", "episode_id", "folder", "pace"]


@pytest.mark.parametrize(
    ("kind", "pace", "shown"),
    [
        ("feature", "claude", "t5 feature X"),
        ("feature", "user", "t5 feature X by:user"),
        ("other", "user", "t5 other X by:user"),
        ("exercise", "user", "t5 exercise X"),
        ("reading", "claude", "t5 reading X by:claude"),
        ("feature", None, "t5 feature X"),
        ("chores", "user", "t5 chores X"),  # a kind memjoin doesn't know: no guess
    ],
)
def test_a_pace_other_than_the_kinds_default_is_named(
    mem: Memory, plot: int, kind: str, pace: Pace | None, shown: str
) -> None:
    """Wave 2, A3.10: `like:` keeps only a task of the same pace, so the line says which."""
    assert line(mem, HERE, [PastTask(5, kind, "X", plot, pace=pace)]) == f"past tasks: {shown}"


def test_the_line_holds_no_time(mem: Memory, plot: int) -> None:
    found = line(mem, HERE, [PastTask(13, "feature", "CSV export", plot)])
    assert found is not None
    assert "min" not in found
    assert "~" not in found
    assert re.findall(r"\d+", found) == ["13"]


# --- the budget ---


def padded(mem: Memory) -> None:
    for n in range(6):
        mem.add_fact(
            f"preference number {chr(97 + n)} that takes some room on the card, a lot of it",
            Category.PREFERENCE,
            provenance=STATED,
            confidence=0.9,
        )


def test_the_budget_cuts_past_tasks_before_open_tasks(mem: Memory, plot: int) -> None:
    padded(mem)
    opened = [OpenTask(9, "An open task", 45.0, plot, running=True)]
    past = [PastTask(n, "feature", "A past task with quite a long title", plot) for n in (2, 1)]
    without = build_card(mem, cwd=HERE, queue=QUEUE, open_tasks=opened)
    assert without.tokens >= 100
    marker = HeuristicTokenCounter().count("\n… +2 more (recall)")
    card = build_card(
        mem,
        cwd=HERE,
        queue=QUEUE,
        open_tasks=opened,
        past_tasks=past,
        budget=without.tokens + marker,
    )
    lines = card.text.split("\n")
    assert "open tasks: t9 An open task (~45 min)" in lines
    assert not any(x.startswith("past tasks:") for x in lines)
    assert lines[-1] == "… +2 more (recall)"
    assert card.truncated is True


def test_long_titles_are_cut_by_the_budget_under_one_label(mem: Memory, plot: int) -> None:
    padded(mem)
    tasks = [PastTask(n, "feature", "a" * 80, plot) for n in range(8, 0, -1)]
    card = build_card(mem, cwd=HERE, queue=QUEUE, past_tasks=tasks, budget=200)
    assert card.tokens <= 200
    assert card.truncated is True
    assert sum(x.startswith("past tasks:") for x in card.text.split("\n")) <= 1
    assert "a" * 80 in card.text or "past tasks" not in card.text


# --- open or paused (owner, 2026-11-17): a task with no open span gets no time here ---


def task_rows(mem: Memory, plot: int, *running: bool) -> list[str]:
    """The card's task rows for tasks t{n}…t1 (newest first), `running[i]` for each."""
    count = len(running)
    tasks = [
        OpenTask(count - i, f"T{count - i}", 10.0, plot, running=r) for i, r in enumerate(running)
    ]
    card = build_card(mem, cwd=HERE, queue=QUEUE, open_tasks=tasks)
    text = card.text
    return [x for x in text.split("\n") if x.startswith(("open tasks:", "paused tasks:"))]


def test_a_task_without_an_open_span_is_paused(mem: Memory, plot: int) -> None:
    assert task_rows(mem, plot, False) == ["paused tasks: t1 T1 (~10 min)"]


def test_a_task_with_an_open_span_is_open(mem: Memory, plot: int) -> None:
    assert task_rows(mem, plot, True) == ["open tasks: t1 T1 (~10 min)"]


def test_running_ones_first_then_paused_each_newest_first(mem: Memory, plot: int) -> None:
    """M1: the running task is the oldest, so a plain newest-first list would interleave."""
    assert task_rows(mem, plot, False, False, True) == [
        "open tasks: t1 T1 (~10 min)",
        "paused tasks: t3 T3 (~10 min) · t2 T2 (~10 min)",
    ]


def test_the_cap_keeps_the_newest_three_and_counts_under_paused(mem: Memory, plot: int) -> None:
    assert task_rows(mem, plot, True, False, False, False) == [
        "open tasks: t4 T4 (~10 min)",
        "paused tasks: t3 T3 (~10 min) · t2 T2 (~10 min) · +1 more (recall scope tasks)",
    ]


def test_all_running_counts_under_open(mem: Memory, plot: int) -> None:
    assert task_rows(mem, plot, True, True, True, True) == [
        "open tasks: t4 T4 (~10 min) · t3 T3 (~10 min) · t2 T2 (~10 min)"
        " · +1 more (recall scope tasks)"
    ]


def test_a_cut_paused_task_still_counts_under_paused(mem: Memory, plot: int) -> None:
    assert task_rows(mem, plot, True, True, True, False) == [
        "open tasks: t4 T4 (~10 min) · t3 T3 (~10 min) · t2 T2 (~10 min)",
        "paused tasks: +1 more (recall scope tasks)",
    ]


def test_the_budget_cuts_paused_before_open(mem: Memory, plot: int) -> None:
    padded(mem)
    opened = [OpenTask(1, "Running one", 45.0, plot, running=True)]
    without = build_card(mem, cwd=HERE, queue=QUEUE, open_tasks=opened)
    marker = HeuristicTokenCounter().count("\n… +1 more (recall)")
    paused = OpenTask(2, "A paused task with a rather long title here", 45.0, plot)
    card = build_card(
        mem, cwd=HERE, queue=QUEUE, open_tasks=[paused, *opened], budget=without.tokens + marker
    )
    lines = card.text.split("\n")
    assert "open tasks: t1 Running one (~45 min)" in lines
    assert not any(x.startswith("paused tasks:") for x in lines)
    assert lines[-1] == "… +1 more (recall)"
