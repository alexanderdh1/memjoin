"""The card: data only, never sensitive, never over budget."""

import sqlite3
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import pytest

from memjoin.core.card import (
    LABELS,
    OpenTask,
    build_card,
    missing_commands_line,
    missing_commands_notice,
)
from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind
from memjoin.core.injections import record_injection
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.sessions import QueueStatus, Sessions, StartSource
from memjoin.core.tokens import HeuristicTokenCounter

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
STATED = Provenance(Source.STATED)
NO_QUEUE = QueueStatus(0, 0, None)
QUEUE = QueueStatus(2, 0, date(2026, 10, 28))
HERE = "/home/example/plot-app/src"


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), local_zone("Europe/Berlin"))


def fact(mem: Memory, text: str, category: Category, conf: float = 0.9, **kw: object) -> str:
    added = mem.add_fact(text, category, provenance=STATED, confidence=conf, **kw)  # type: ignore[arg-type]
    return f"f{added.fact.id}"


def episode(mem: Memory, kind: EpisodeKind, title: str, **kw: object) -> int:
    return mem.add_episode(kind, title, provenance=STATED, **kw).id  # type: ignore[arg-type]


@dataclass
class World:
    ids: dict[str, str]
    hidden: list[str]


@pytest.fixture
def world(mem: Memory) -> World:
    """The example user (docs/design.md), plus records that must never show."""
    i: dict[str, str] = {}
    bsc = episode(
        mem,
        EpisodeKind.EDUCATION,
        "BSc Biology, Example Univ.",
        valid_from=date(2025, 9, 1),
        expected_end=date(2028, 6, 30),
    )
    genetics = episode(
        mem, EpisodeKind.EDUCATION, "Genetics", parent_id=bsc, expected_end=date(2026, 10, 30)
    )
    plot = episode(
        mem,
        EpisodeKind.PROJECT,
        "plot-app",
        path="/home/example/plot-app",
        valid_from=date(2026, 10, 1),
    )
    thesis = episode(mem, EpisodeKind.PROJECT, "thesis-tool", path="/home/example/thesis")
    support = episode(mem, EpisodeKind.ACTIVITY, "support group", sensitive=True)
    sub = episode(mem, EpisodeKind.ACTIVITY, "weekly meeting", parent_id=support)
    episode(mem, EpisodeKind.PROJECT, "diary-app", path="/home/example/diary", sensitive=True)
    intern = episode(mem, EpisodeKind.WORK, "internship", valid_from=date(2027, 8, 1))
    i.update(bsc=f"e{bsc}", genetics=f"e{genetics}", plot=f"e{plot}", intern=f"e{intern}")
    i["prefs"] = fact(mem, "bullet lists over prose", Category.PREFERENCE)
    i["learn"] = fact(mem, "big picture first", Category.LEARNING, 0.6)
    i["tz"] = fact(mem, "tz Europe/Berlin", Category.IDENTITY, 1.0, key="identity.timezone")
    old_sem = fact(
        mem,
        "2nd sem",
        Category.SITUATION,
        key="education.semester",
        episode_id=bsc,
        valid_from=date(2026, 2, 1),
    )
    i["sem"] = fact(
        mem,
        "3rd sem",
        Category.SITUATION,
        key="education.semester",
        episode_id=bsc,
        valid_from=date(2026, 9, 1),
    )
    i["kim"] = fact(mem, "course by lecturer Kim", Category.SITUATION, 0.8, episode_id=genetics)
    i["csv"] = fact(mem, "CSV export in progress", Category.SITUATION, 0.8, episode_id=plot)
    i["tools"] = fact(mem, "R, RStudio, git", Category.TOOLING)
    i["goal"] = fact(mem, "lab research career", Category.GOAL, 0.8)
    i["job"] = fact(mem, "part-time job ~10h/wk Mon+Wed", Category.CONSTRAINT)
    hidden = [
        old_sem,
        fact(mem, "example first", Category.LEARNING, 0.59),
        fact(mem, "chess", Category.INTEREST),
        fact(mem, "misc note", Category.OTHER),
        fact(mem, "private detail", Category.PREFERENCE, sensitive=True),
        fact(mem, "meets on Tuesdays", Category.SITUATION, episode_id=sub),
        fact(mem, "Python for the thesis", Category.TOOLING, episode_id=thesis),
        "e" + str(support),
        "diary-app",
        "support group",
    ]
    return World(i, hidden)


def test_golden_card(mem: Memory, world: World) -> None:
    i = world.ids
    card = build_card(mem, cwd=HERE, queue=QUEUE, consolidation=True)
    assert card.text.split("\n") == [
        "memjoin · about the user · 2026-11-01 · ids for corrections",
        f"check?: {i['genetics']} Genetics (expected end 2026-10-30)",
        f"prefs: bullet lists over prose ({i['prefs']})",
        f"learning: big picture first ({i['learn']})",
        f"id: tz Europe/Berlin ({i['tz']})",
        f"now: BSc Biology, Example Univ. ({i['bsc']}, →2028-06) · 3rd sem ({i['sem']})"
        f" · course by lecturer Kim ({i['kim']})",
        f"project here: plot-app ({i['plot']}) · CSV export in progress ({i['csv']})"
        " · +1 other projects (recall)",
        f"tools: R, RStudio, git ({i['tools']})",
        f"goal: lab research career ({i['goal']})",
        f"upcoming: part-time job ~10h/wk Mon+Wed ({i['job']}) · internship ({i['intern']},"
        " from 2027-08)",
        "memjoin: 2 sessions await consolidation (consolidate skill, oldest 2026-10-28)",
    ]
    assert card.tokens == HeuristicTokenCounter().count(card.text)
    assert card.truncated is False
    assert card.refs == tuple(
        i[k]
        for k in (
            "genetics",
            "prefs",
            "learn",
            "tz",
            "bsc",
            "sem",
            "kim",
            "plot",
            "csv",
            "tools",
            "goal",
            "job",
            "intern",
        )
    )


def test_never_shows_hidden_records(mem: Memory, world: World) -> None:
    for cwd in (HERE, "/home/example/diary", None):  # the thesis folder shows its own facts
        card = build_card(mem, cwd=cwd, queue=NO_QUEUE)
        for hidden in world.hidden:
            if hidden.startswith(("f", "e")) and hidden[1:].isdigit():
                assert f"({hidden}" not in card.text
                assert f" {hidden} " not in card.text
                assert hidden not in card.refs
            else:
                assert hidden not in card.text


def test_other_folder(mem: Memory, world: World) -> None:
    card = build_card(mem, cwd="/home/example/elsewhere", queue=NO_QUEUE)
    assert "project here" not in card.text
    assert "CSV export" not in card.text
    assert "+2 other projects (recall)" in card.text  # plot-app and thesis, not the diary


@pytest.mark.parametrize(
    ("cwd", "here"),
    [
        ("/home/example/plot-app", True),
        ("/home/example/plot-app/", True),
        ("/home/example/plot-app/src/deep", True),
        ("/home/example/plot-app2", False),
        ("/home/example", False),
        (None, False),
    ],
)
def test_project_matching(mem: Memory, world: World, cwd: str | None, here: bool) -> None:
    assert ("project here: plot-app" in build_card(mem, cwd=cwd, queue=NO_QUEUE).text) is here


def test_windows_paths_and_nested_projects(mem: Memory) -> None:
    episode(mem, EpisodeKind.PROJECT, "outer", path="C:\\Users\\ex\\code")
    episode(mem, EpisodeKind.PROJECT, "inner", path="C:\\Users\\ex\\code\\inner")
    text = build_card(mem, cwd="c:\\users\\EX\\code\\inner\\src", queue=NO_QUEUE).text
    assert "project here: inner" in text


def test_a_project_saved_with_forward_slashes_is_found_from_a_windows_folder(mem: Memory) -> None:
    """Consolidation stores `C:/…` (the batch shows folders with `/`); Claude Code reports
    the session's folder with backslashes."""
    episode(mem, EpisodeKind.PROJECT, "plot-app", path="C:/Users/ex/plot-app")
    text = build_card(mem, cwd="C:\\Users\\ex\\plot-app\\src", queue=NO_QUEUE).text
    assert "project here: plot-app" in text


def test_sensitive_project_here_shows_nothing(mem: Memory, world: World) -> None:
    text = build_card(mem, cwd="/home/example/diary", queue=NO_QUEUE).text
    assert "project here" not in text
    assert "diary" not in text


def test_sensitivity_follows_corrections(mem: Memory) -> None:
    open_ep = episode(mem, EpisodeKind.ACTIVITY, "choir")
    fact(mem, "sings bass", Category.SITUATION, episode_id=open_ep)
    mem.correct_episode(open_ep, provenance=STATED, reason="private", sensitive=True)
    assert "sings bass" not in build_card(mem, cwd=None, queue=NO_QUEUE).text
    closed = episode(mem, EpisodeKind.ACTIVITY, "chess club", sensitive=True)
    fact(mem, "plays Sundays", Category.SITUATION, episode_id=closed)
    mem.correct_episode(closed, provenance=STATED, reason="fine to show", sensitive=False)
    assert "plays Sundays" in build_card(mem, cwd=None, queue=NO_QUEUE).text


def test_corrected_episode_shows_its_successor(mem: Memory) -> None:
    e = episode(mem, EpisodeKind.EDUCATION, "BSc Bio")
    f = fact(mem, "3rd sem", Category.SITUATION, episode_id=e)
    new = mem.correct_episode(e, provenance=STATED, reason="name", title="BSc Biology").id
    text = build_card(mem, cwd=None, queue=NO_QUEUE).text
    assert f"now: BSc Biology (e{new}) · 3rd sem ({f})" in text
    assert "BSc Bio (" not in text


def test_notices_use_the_same_filters(mem: Memory) -> None:
    due = date(2026, 10, 1)
    shown = fact(mem, "on leave", Category.SITUATION, expected_end=due)
    fact(mem, "secret check", Category.SITUATION, sensitive=True, expected_end=due)
    fact(mem, "unsure check", Category.SITUATION, 0.5, expected_end=due)
    other = episode(mem, EpisodeKind.PROJECT, "other", path="/x/other")
    fact(mem, "other project check", Category.SITUATION, episode_id=other, expected_end=due)
    text = build_card(mem, cwd=None, queue=NO_QUEUE).text
    assert f"check?: {shown} on leave (expected end 2026-10-01)" in text
    for word in ("secret", "unsure", "other project check"):
        assert word not in text
    assert text.count(shown) == 1  # only in the check? line


def test_queue_and_error_notices(mem: Memory) -> None:
    assert build_card(mem, cwd=None, queue=NO_QUEUE).text.split("\n")[1:] == ["nothing stored yet"]
    lines = build_card(
        mem, cwd=None, queue=QueueStatus(0, 1, None), hook_errors=3, consolidation=True
    ).text.split("\n")
    assert lines[-2:] == [
        "memjoin: 1 failed session (memjoin doctor)",
        "memjoin: 3 hook errors (memjoin doctor)",
    ]
    assert not any("await" in line for line in lines)


@pytest.mark.parametrize(
    ("queue", "errors", "expected"),
    [
        (
            QueueStatus(1, 0, date(2026, 10, 28)),
            0,
            ["memjoin: 1 session awaits consolidation (consolidate skill, oldest 2026-10-28)"],
        ),
        (
            QueueStatus(1, 0, None),
            0,
            ["memjoin: 1 session awaits consolidation (consolidate skill)"],
        ),
        (
            QueueStatus(2, 0, None),
            0,
            ["memjoin: 2 sessions await consolidation (consolidate skill)"],
        ),
        (QueueStatus(0, 2, None), 0, ["memjoin: 2 failed sessions (memjoin doctor)"]),
        (QueueStatus(0, 1, None), 0, ["memjoin: 1 failed session (memjoin doctor)"]),
        (QueueStatus(0, 0, None), 1, ["memjoin: 1 hook error (memjoin doctor)"]),
        (QueueStatus(0, 0, None), 2, ["memjoin: 2 hook errors (memjoin doctor)"]),
    ],
)
def test_notices_name_the_skill_and_count_in_words(
    mem: Memory, queue: QueueStatus, errors: int, expected: list[str]
) -> None:
    text = build_card(mem, cwd=None, queue=queue, hook_errors=errors, consolidation=True).text
    assert text.split("\n")[-len(expected) :] == expected
    assert "/consolidate" not in text


@pytest.mark.parametrize("command", ["/other-plugin:consolidate", "/memjoin:consolidate"])
def test_notices_name_the_command_when_given(mem: Memory, command: str) -> None:
    def footer(queue: QueueStatus, **kw: Any) -> list[str]:
        card = build_card(mem, cwd=None, queue=queue, consolidate_command=command, **kw)
        return [ln for ln in card.text.split("\n") if ln.startswith("memjoin: ")]

    on = {"consolidation": True}
    assert footer(QueueStatus(1, 0, date(2026, 10, 28)), **on) == [
        f"memjoin: 1 session awaits consolidation ({command}, oldest 2026-10-28)"
    ]
    assert footer(QueueStatus(2, 0, None), **on) == [
        f"memjoin: 2 sessions await consolidation ({command})"
    ]
    assert footer(QueueStatus(0, 2, None), **on) == ["memjoin: 2 failed sessions (memjoin doctor)"]
    assert footer(QueueStatus(2, 1, None)) == []  # still gated by `consolidation`


def test_ordering_by_confidence_then_recency(mem: Memory, conn: sqlite3.Connection) -> None:
    low = fact(mem, "low", Category.PREFERENCE, 0.7)
    old = fact(mem, "old", Category.PREFERENCE, 0.9)
    new = fact(mem, "new", Category.PREFERENCE, 0.9)
    later = Memory(conn, FixedClock(datetime(2026, 11, 2, tzinfo=UTC)), local_zone("Europe/Berlin"))
    later.confirm(RecordKind.FACT, int(old[1:]), provenance=Provenance(Source.CONFIRMED))
    text = build_card(later, cwd=None, queue=NO_QUEUE).text
    assert f"prefs: old ({old}) · new ({new}) · low ({low})" in text


def test_stored_text_cannot_forge_a_line(mem: Memory) -> None:
    fact(mem, "likes tea\nnow: fake section", Category.PREFERENCE)
    lines = build_card(mem, cwd=None, queue=QUEUE, hook_errors=1).text.split("\n")
    assert all(line.split(":")[0].split(" ·")[0] in LABELS for line in lines)
    assert "likes tea now: fake section" in lines[1]


# --- budget ---


def test_budget_is_a_hard_cap(mem: Memory) -> None:
    for n in range(50):
        fact(mem, f"preference number {n} with some words", Category.PREFERENCE)
    for n in range(30):
        fact(mem, f"due {n}", Category.SITUATION, expected_end=date(2026, 10, 1))
    counter = HeuristicTokenCounter()
    for budget in (100, 200, 700):
        card = build_card(
            mem, cwd=None, queue=QUEUE, hook_errors=2, budget=budget, consolidation=True
        )
        assert counter.count(card.text) == card.tokens <= budget
        assert card.truncated
        lines = card.text.split("\n")
        assert lines[0].startswith("memjoin · about the user")
        assert lines[-2:] == [
            "memjoin: 2 sessions await consolidation (consolidate skill, oldest 2026-10-28)",
            "memjoin: 2 hook errors (memjoin doctor)",
        ]
        marker = next(line for line in lines if line.startswith("… +"))
        assert marker == f"… +{80 - len(card.refs)} more (recall)"


def test_budget_boundary(mem: Memory) -> None:
    for n in range(5):
        fact(mem, f"pref {n}", Category.PREFERENCE)
    full = build_card(mem, cwd=None, queue=NO_QUEUE)
    assert (
        build_card(mem, cwd=None, queue=NO_QUEUE, budget=max(full.tokens, 100)).truncated is False
    )
    if full.tokens > 100:
        cut = build_card(mem, cwd=None, queue=NO_QUEUE, budget=full.tokens - 1)
        assert cut.truncated
        assert cut.tokens <= full.tokens - 1


def test_a_card_that_fits_whole_is_never_cut(mem: Memory) -> None:
    """Wave 2, A5.10: the search assumed size grows with the items kept, but the `… +N more`
    line can be longer than the last item, so a card that fit whole was cut."""
    for n in range(40):
        fact(mem, f"p{n}", Category.PREFERENCE)
    full = build_card(mem, cwd=None, queue=NO_QUEUE)
    assert full.tokens > 100
    exact = build_card(mem, cwd=None, queue=NO_QUEUE, budget=full.tokens)
    assert (exact.truncated, exact.text) == (False, full.text)
    one_less = build_card(mem, cwd=None, queue=NO_QUEUE, budget=full.tokens - 1)
    assert one_less.truncated
    assert one_less.tokens <= full.tokens - 1


def test_notices_alone_over_the_budget_are_cut(
    mem: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2, A5.14: the header and notices alone could pass the minimum budget."""
    fact(mem, "pref", Category.PREFERENCE)
    many = [f"memjoin: notice number {n} with quite a few words in it" for n in range(12)]
    monkeypatch.setattr("memjoin.core.card._notices", lambda *a, **k: list(many))
    card = build_card(mem, cwd=None, queue=NO_QUEUE, budget=100)
    counter = HeuristicTokenCounter()
    assert counter.count(card.text) == card.tokens <= 100
    assert card.truncated
    assert card.refs == ()  # notices hold no ids; no record line survives


def test_notices_alone_over_the_budget_on_an_empty_card_are_cut(
    mem: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    many = [f"memjoin: notice number {n} with quite a few words in it" for n in range(12)]
    monkeypatch.setattr("memjoin.core.card._notices", lambda *a, **k: list(many))
    card = build_card(mem, cwd=None, queue=NO_QUEUE, budget=100)
    assert HeuristicTokenCounter().count(card.text) == card.tokens <= 100


def test_budget_limits(mem: Memory) -> None:
    for n in range(400):
        fact(mem, f"a longer preference text number {n}", Category.PREFERENCE)
    assert build_card(mem, cwd=None, queue=NO_QUEUE, budget=1501).tokens <= 1500
    assert build_card(mem, cwd=None, queue=NO_QUEUE, budget=1500).tokens <= 1500
    build_card(mem, cwd=None, queue=NO_QUEUE, budget=100)
    with pytest.raises(ValueError, match="budget"):
        build_card(mem, cwd=None, queue=NO_QUEUE, budget=99)


def test_deterministic_and_local_date(conn: sqlite3.Connection) -> None:
    late = Memory(
        conn, FixedClock(datetime(2026, 10, 31, 23, 30, tzinfo=UTC)), local_zone("Europe/Berlin")
    )
    fact(late, "tea", Category.PREFERENCE)
    a = build_card(late, cwd=None, queue=NO_QUEUE)
    assert a == build_card(late, cwd=None, queue=NO_QUEUE)
    assert a.text.startswith("memjoin · about the user · 2026-11-01")


# --- memory helpers ---


def test_episode_context_and_last_touched(mem: Memory, conn: sqlite3.Connection) -> None:
    root = episode(mem, EpisodeKind.EDUCATION, "BSc")
    child = episode(mem, EpisodeKind.EDUCATION, "course", parent_id=root)
    new_root = mem.correct_episode(root, provenance=STATED, reason="r", title="BSc Bio").id
    assert [e.id for e in mem.episode_context(child)] == [child, new_root]
    assert [e.id for e in mem.episode_context(root)] == [new_root]
    assert mem.last_touched([]) == {}
    f = int(fact(mem, "x", Category.OTHER)[1:])
    assert mem.last_touched([f]) == {f: NOW}
    conn.execute("DELETE FROM record_events WHERE fact_id = ?", (f,))
    assert mem.last_touched([f]) == {f: NOW}  # falls back to recorded_at


# --- injection log ---


def test_record_injection(conn: sqlite3.Connection) -> None:
    clock = FixedClock(NOW)
    s = Sessions(conn, clock).start("a", cwd="/x", transcript_src=None, source=StartSource.STARTUP)
    record_injection(
        conn,
        clock,
        session_id=s.id,
        source="card",
        text="æøå abc",
        tokens=3,
        refs=["f1", "e2"],
        truncated=True,
    )
    record_injection(
        conn,
        clock,
        session_id=s.id,
        source="tool:recall",
        text="",
        tokens=0,
        refs=[],
        truncated=False,
    )
    rows = conn.execute(
        "SELECT source, at, tokens, chars, refs, truncated FROM injection_log ORDER BY id"
    ).fetchall()
    assert [tuple(r) for r in rows] == [
        ("card", "2026-11-01T12:00:00Z", 3, 7, '["f1", "e2"]', 1),
        ("tool:recall", "2026-11-01T12:00:00Z", 0, 0, "[]", 0),
    ]
    for source in ("", "foo", "tool:"):
        with pytest.raises(InvalidOperation):
            record_injection(
                conn,
                clock,
                session_id=s.id,
                source=source,
                text="",
                tokens=0,
                refs=[],
                truncated=False,
            )
    with pytest.raises(InvalidOperation):
        record_injection(
            conn, clock, session_id=999, source="card", text="", tokens=0, refs=[], truncated=False
        )


def test_a_project_folder_shows_its_own_facts(mem: Memory, world: World) -> None:
    assert (
        "Python for the thesis" in build_card(mem, cwd="/home/example/thesis", queue=NO_QUEUE).text
    )


class CountingCounter(HeuristicTokenCounter):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def count(self, text: str) -> int:
        self.calls += 1
        return super().count(text)


def test_large_memory_stays_cheap(mem: Memory) -> None:
    for n in range(2000):
        fact(mem, f"preference {n}", Category.PREFERENCE)
    counter = CountingCounter()
    card = build_card(mem, cwd=None, queue=NO_QUEUE, counter=counter)
    assert card.tokens <= 1500
    assert counter.calls <= 15  # a binary search, not one render per item


def test_dot_dot_in_the_cwd_is_normalised(mem: Memory, world: World) -> None:
    text = build_card(mem, cwd="/home/example/plot-app/../thesis", queue=NO_QUEUE).text
    assert "project here: thesis-tool" in text


def test_queue_notices_wait_for_consolidation(mem: Memory) -> None:
    text = build_card(
        mem, cwd=None, queue=QueueStatus(4, 1, date(2026, 10, 28)), hook_errors=1
    ).text
    assert "consolidate" not in text
    assert "failed" not in text
    assert "memjoin: 1 hook error (memjoin doctor)" in text


def test_domain_exceptions_stay_off_the_card(conn: sqlite3.Connection, mem: Memory) -> None:
    cur = conn.execute(
        "INSERT INTO domains (uuid, name, recorded_at) VALUES ('d-1', 'statistics', ?)",
        ("2026-11-01T12:00:00Z",),
    )
    common: dict[str, Any] = {"key": "learning.depth", "valid_from": date(2026, 10, 1)}
    glob = fact(mem, "short answers", Category.LEARNING, **common)
    stats = fact(mem, "detailed answers", Category.LEARNING, domain_id=cur.lastrowid, **common)
    card = build_card(mem, cwd=HERE, queue=NO_QUEUE, consolidation=True)
    assert f"short answers ({glob})" in card.text
    assert "detailed answers" not in card.text
    assert stats not in card.refs


# --- the learning line and the mode line (slice 4 cycle 10) ---


def domain(conn: sqlite3.Connection, name: str) -> int:
    cur = conn.execute(
        "INSERT INTO domains (uuid, name, recorded_at) VALUES (?, ?, ?)",
        (f"d-{name}", name, "2026-11-01T12:00:00Z"),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def card_lines(mem: Memory, cwd: str | None = HERE, budget: int = 1500) -> list[str]:
    return build_card(mem, cwd=cwd, queue=NO_QUEUE, budget=budget).text.split("\n")


def learning_line(mem: Memory, cwd: str | None = HERE) -> str | None:
    found = [line for line in card_lines(mem, cwd) if line.startswith("learning: ")]
    assert len(found) <= 1
    return found[0] if found else None


def plot_app(mem: Memory, **kw: object) -> int:
    return episode(mem, EpisodeKind.PROJECT, "plot-app", path="/home/example/plot-app", **kw)


def test_keyed_settings_in_key_order_then_notes(mem: Memory) -> None:
    note = fact(mem, "chess analogies", Category.LEARNING)
    depth = fact(mem, "short", Category.LEARNING, key="learning.depth")
    pace = fact(mem, "slow", Category.LEARNING, key="learning.pace")
    order = fact(mem, "example_first", Category.LEARNING, key="learning.order")
    assert learning_line(mem) == (
        f"learning: order example_first ({order}) · depth short ({depth})"
        f" · pace slow ({pace}) · chess analogies ({note})"
    )


def test_a_value_from_several_domains(conn: sqlite3.Connection, mem: Memory) -> None:
    ids = [
        fact(
            mem, "detailed", Category.LEARNING, 0.4, key="learning.depth", domain_id=domain(conn, d)
        )
        for d in ("statistics", "physics")
    ]
    assert learning_line(mem) == "learning: depth detailed (several domains)"
    card = build_card(mem, cwd=HERE, queue=NO_QUEUE)
    assert not set(ids) & set(card.refs)
    glob = fact(mem, "short", Category.LEARNING, key="learning.depth")
    assert learning_line(mem) == f"learning: depth short ({glob})"  # the global value wins


def test_check_question_default_hidden_a_stored_value_shown(mem: Memory) -> None:
    assert learning_line(mem) is None
    low = fact(mem, "occasional", Category.LEARNING, 0.5, key="learning.check_questions")
    assert learning_line(mem) is None  # hidden, and the default doesn't come back
    assert low not in "\n".join(card_lines(mem))
    stored = fact(mem, "occasional", Category.LEARNING, key="learning.check_questions")
    assert learning_line(mem) == f"learning: check questions occasional ({stored})"


def test_mode_facts_never_in_the_learning_line(mem: Memory) -> None:
    mode = fact(mem, "learn", Category.LEARNING, key="learning.mode")
    lines = card_lines(mem)
    assert not any(line.startswith(("mode: ", "learning: ")) for line in lines)
    assert mode not in "\n".join(lines)


MODE = "mode: build (no teaching unless asked)"


def test_global_build_mode(mem: Memory) -> None:
    prefs = fact(mem, "bullet lists", Category.PREFERENCE)
    learned = fact(mem, "short", Category.LEARNING, key="learning.depth")
    old = fact(
        mem, "diagrams", Category.LEARNING, key="learning.format", expected_end=date(2026, 10, 1)
    )
    mode = fact(mem, "build", Category.LEARNING, key="learning.mode")
    card = build_card(mem, cwd=HERE, queue=NO_QUEUE)
    lines = card.text.split("\n")
    assert lines[1] == f"{MODE} ({mode})"
    assert f"prefs: bullet lists ({prefs})" in lines
    assert f"check?: {old} diagrams (expected end 2026-10-01)" in lines  # still a check
    assert not any(line.startswith("learning: ") for line in lines)
    assert mode in card.refs
    assert learned not in card.refs


def test_project_build_mode(mem: Memory) -> None:
    glob = fact(mem, "learn", Category.LEARNING, key="learning.mode")
    depth = fact(mem, "short", Category.LEARNING, key="learning.depth")
    plot = plot_app(mem)
    mode = fact(mem, "build", Category.LEARNING, key="learning.mode", episode_id=plot)
    inside = card_lines(mem)
    assert inside[1] == f"mode: build in this project (no teaching unless asked) ({mode})"
    assert learning_line(mem) is None
    outside = card_lines(mem, cwd="/home/example/thesis")
    assert not any(line.startswith("mode: ") for line in outside)
    assert learning_line(mem, "/home/example/thesis") == f"learning: depth short ({depth})"
    assert glob not in "\n".join(outside)


def test_a_check_learning_fact_shows_once(mem: Memory) -> None:
    old = fact(
        mem, "diagrams", Category.LEARNING, key="learning.format", expected_end=date(2026, 10, 1)
    )
    text = "\n".join(card_lines(mem))
    assert f"check?: {old} diagrams (expected end 2026-10-01)" in text
    assert text.count("diagrams") == 1


def test_build_mode_until(conn: sqlite3.Connection, mem: Memory) -> None:
    mode = fact(mem, "build", Category.LEARNING, key="learning.mode")
    depth = fact(mem, "short", Category.LEARNING, key="learning.depth")
    mem.end(RecordKind.FACT, int(mode[1:]), provenance=STATED, at=date(2026, 11, 2))
    assert card_lines(mem)[1] == f"mode: build until 2026-11-02 (no teaching unless asked) ({mode})"
    later = Memory(
        conn, FixedClock(datetime(2026, 11, 2, 12, 0, tzinfo=UTC)), local_zone("Europe/Berlin")
    )
    lines = card_lines(later)
    assert not any(line.startswith("mode: ") for line in lines)  # its end day is learn again
    assert f"learning: depth short ({depth})" in lines


def test_the_mode_line_is_never_cut(mem: Memory) -> None:
    mode = fact(mem, "build", Category.LEARNING, key="learning.mode")
    for i in range(40):
        fact(mem, f"tool {i} " + "x" * 30, Category.TOOLING)
    card = build_card(mem, cwd=HERE, queue=NO_QUEUE, budget=100)
    lines = card.text.split("\n")
    assert lines[1] == f"{MODE} ({mode})"
    assert lines[-1].startswith("… +")
    assert card.tokens <= 100


def test_hidden_learning_facts_stay_off(mem: Memory) -> None:
    plot = plot_app(mem)
    glob = fact(mem, "short", Category.LEARNING, key="learning.depth")
    for text, kw in (
        ("low", {"conf": 0.59}),
        ("secret", {"sensitive": True}),
        ("project depth", {"episode_id": plot, "key": "learning.depth"}),
        ("project note", {"episode_id": plot}),
    ):
        fact(mem, text, Category.LEARNING, **kw)
    assert learning_line(mem) == f"learning: depth short ({glob})"


def test_a_sensitive_project_gives_no_mode(mem: Memory) -> None:
    plot = plot_app(mem, sensitive=True)
    fact(mem, "build", Category.LEARNING, key="learning.mode", episode_id=plot)
    for cwd in (HERE, "/home/example/thesis"):
        assert not any(line.startswith("mode: ") for line in card_lines(mem, cwd))
    glob = fact(mem, "build", Category.LEARNING, key="learning.mode")
    assert card_lines(mem)[1] == f"{MODE} ({glob})"  # the global mode still applies


# --- open tasks (slice 5 cycle 15; design chunk 6 row 9) ---
# Default `OpenTask`s have no open span, so they show as paused (owner, 2026-11-17).
# The raw estimate only: Claude never sees calibration (owner Q2).


def test_open_tasks_of_the_project_here(mem: Memory, world: World) -> None:
    from memjoin.core.card import OpenTask

    plot = int(world.ids["plot"][1:])
    tasks = [
        OpenTask(7, "CSV export", 45.0, plot),
        OpenTask(8, "Legend colours", None, plot),
        OpenTask(9, "Thesis outline", 60.0, None),  # no project: not shown in a project folder
    ]
    card = build_card(mem, cwd=HERE, queue=QUEUE, open_tasks=tasks)
    lines = card.text.split("\n")
    assert "paused tasks: t7 CSV export (~45 min) · t8 Legend colours" in lines
    upcoming = next(i for i, line in enumerate(lines) if line.startswith("upcoming:"))
    assert lines.index("paused tasks: t7 CSV export (~45 min) · t8 Legend colours") > upcoming
    assert "t7" in card.refs
    assert "t9" not in card.text


def test_at_most_three_open_tasks_then_a_count(mem: Memory, world: World) -> None:
    from memjoin.core.card import OpenTask

    plot = int(world.ids["plot"][1:])
    tasks = [OpenTask(n, f"Task {n}", 10.0, plot) for n in range(1, 6)]
    line = next(
        x
        for x in build_card(mem, cwd=HERE, queue=QUEUE, open_tasks=tasks).text.split("\n")
        if x.startswith("paused tasks:")
    )
    assert (
        line == "paused tasks: t1 Task 1 (~10 min) · t2 Task 2 (~10 min) · t3 Task 3 (~10 min)"
        " · +2 more (recall scope tasks)"
    )


def test_outside_a_project_tasks_without_one_show(mem: Memory) -> None:
    from memjoin.core.card import OpenTask

    tasks = [OpenTask(1, "Read chapter 3", 60.0, None)]
    assert (
        "paused tasks: t1 Read chapter 3 (~60 min)"
        in build_card(mem, cwd="/home/example", queue=QUEUE, open_tasks=tasks).text
    )


def card_with_task(mem: Memory, cwd: str, task: OpenTask) -> str:
    return build_card(mem, cwd=cwd, queue=QUEUE, open_tasks=[task]).text


@pytest.mark.parametrize(
    ("folder", "cwd", "shown"),
    [
        ("/home/example/plot-app", HERE, True),
        ("/home/example/plot-app/", HERE, True),
        ("/home/example/plot-app/src/deep", "/home/example/plot-app", True),
        ("/home/example", HERE, False),
        ("/home/example/plot-app2", HERE, False),
        ("/home/example/thesis", HERE, False),
        (None, HERE, False),
        ("/tmp/elsewhere", "/home/example", True),
        (None, "/home/example", True),
        ("/home/example/plot-app", "/home/example", False),
    ],
    ids=[
        "project-root",
        "trailing-slash",
        "subfolder",
        "parent",
        "sibling-with-the-same-prefix",
        "another-project",
        "no-folder-in-a-project",
        "no-project-at-all",
        "no-folder-outside",
        "its-project-is-not-here",
    ],
)
def test_a_task_without_a_project_belongs_to_the_folder_it_started_in(
    mem: Memory, world: World, folder: str | None, cwd: str, shown: bool
) -> None:
    text = card_with_task(mem, cwd, OpenTask(1, "CSV export", 45.0, None, folder))
    assert ("paused tasks: t1 CSV export (~45 min)" in text) is shown


def test_a_windows_session_folder_matches_the_projects_forward_slashes(mem: Memory) -> None:
    """The consolidator writes a project's path with `/`; a session's `cwd` has backslashes."""
    episode(mem, EpisodeKind.PROJECT, "plot-app", path="C:/Users/example/plot-app")
    cwd = r"C:\Users\example\plot-app"
    assert "paused tasks: t1" in card_with_task(mem, cwd, OpenTask(1, "CSV", 45.0, None, cwd))


def test_a_nested_project_owns_the_tasks_started_in_it(mem: Memory, world: World) -> None:
    episode(mem, EpisodeKind.PROJECT, "plot-docs", path="/home/example/plot-app/docs")
    task = OpenTask(1, "Write intro", 45.0, None, "/home/example/plot-app/docs/a")
    assert "paused tasks: t1" in card_with_task(mem, "/home/example/plot-app/docs", task)
    assert "paused tasks" not in card_with_task(mem, "/home/example/plot-app", task)


@pytest.mark.parametrize("cwd", ["/home/example/diary", "/home/example"])
def test_a_task_started_in_a_sensitive_project_is_never_on_the_card(
    mem: Memory, world: World, cwd: str
) -> None:
    task = OpenTask(1, "Secret entry", 45.0, None, "/home/example/diary/2026")
    assert "Secret entry" not in card_with_task(mem, cwd, task)


def test_the_project_of_a_task_wins_over_its_folder(mem: Memory, world: World) -> None:
    plot = int(world.ids["plot"][1:])
    thesis_folder = "/home/example/thesis"
    assert "paused tasks: t1" in card_with_task(
        mem, HERE, OpenTask(1, "CSV", 45.0, plot, thesis_folder)
    )
    assert "paused tasks" not in card_with_task(
        mem, thesis_folder, OpenTask(1, "CSV", 45.0, plot, thesis_folder)
    )


def test_tasks_found_by_folder_count_toward_the_cap(mem: Memory, world: World) -> None:
    folder = "/home/example/plot-app"
    tasks = [OpenTask(n, f"T{n}", 10.0, None, folder) for n in range(1, 5)]
    text = build_card(mem, cwd=HERE, queue=QUEUE, open_tasks=tasks).text
    assert "+1 more (recall scope tasks)" in text


def test_no_open_tasks_no_line(mem: Memory, world: World) -> None:
    text = build_card(mem, cwd=HERE, queue=QUEUE).text
    assert "open tasks" not in text
    assert "paused tasks" not in text


def test_a_task_follows_its_project_through_a_correction(mem: Memory, world: World) -> None:
    from memjoin.core.card import OpenTask

    plot = int(world.ids["plot"][1:])
    new = mem.correct_episode(plot, provenance=STATED, reason="renamed", title="plot-app v2")
    text = build_card(
        mem, cwd=HERE, queue=QUEUE, open_tasks=[OpenTask(7, "CSV export", 45.0, plot)]
    ).text
    assert "paused tasks: t7 CSV export" in text
    assert new


# --- missing commands (2026-12-09) ---


def test_missing_commands_come_last_after_the_backup_line(mem: Memory) -> None:
    backup = "memjoin: off-machine backup 3 days old"
    lines = build_card(
        mem,
        cwd=None,
        queue=QueueStatus(0, 0, None),
        hook_errors=1,
        backup_notice=backup,
        missing_commands=("memjoin", "sysbackup"),
    ).text.split("\n")
    assert lines[-3:] == [
        "memjoin: 1 hook error (memjoin doctor)",
        backup,
        missing_commands_line(["memjoin", "sysbackup"]),
    ]
    assert "missing" not in build_card(mem, cwd=None, queue=NO_QUEUE).text


def test_the_missing_commands_texts() -> None:
    line = missing_commands_line(["memjoin", "sysbackup"])
    assert line == (
        "memjoin: commands missing from PATH: memjoin, sysbackup (an update while a session "
        "ran?); the user reinstalls with uv tool install --force after closing every session"
    )
    notice = missing_commands_notice(["memjoin"])
    assert notice.startswith("memjoin: memjoin missing from PATH")
    assert "Close every Claude Code session" in notice
    assert "--force" in notice
    assert line.isascii()
    assert notice.isascii()


def test_a_tight_budget_keeps_the_commands_line(mem: Memory) -> None:
    for n in range(50):
        fact(mem, f"preference number {n} with some words", Category.PREFERENCE)
    gone = ("memjoin", "sysbackup")
    card = build_card(mem, cwd=None, queue=NO_QUEUE, budget=100, missing_commands=gone)
    assert card.truncated
    assert card.tokens <= 100
    assert card.text.split("\n")[-1] == missing_commands_line(gone)
