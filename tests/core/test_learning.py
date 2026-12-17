"""Which learning settings apply: domain over global, project mode over global, defaults."""

import sqlite3
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest

from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.learning import (
    KEYS,
    LearningSettings,
    ModeSetting,
    Setting,
    learning_settings,
)
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source

NOW = datetime(2026, 11, 3, 9, 0, tzinfo=UTC)
TODAY = date(2026, 11, 3)
STATED = Provenance(Source.STATED)
DEFAULT_CHECK = Setting("learning.check_questions", "occasional", None, "default")
LEARN = ModeSetting("learn", None, "default", None)


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), local_zone("Europe/Berlin"))


def domain(conn: sqlite3.Connection, name: str) -> int:
    cur = conn.execute(
        "INSERT INTO domains (uuid, name, recorded_at) VALUES (?, ?, ?)",
        (new_uuid(), name, format_instant(NOW)),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def learn(
    mem: Memory,
    text: str,
    key: str | None = "learning.depth",
    *,
    conf: float = 0.9,
    domain_id: int | None = None,
    **kw: Any,
) -> int:
    return mem.add_fact(
        text,
        Category.LEARNING,
        provenance=STATED,
        confidence=conf,
        key=key,
        domain_id=domain_id,
        **kw,
    ).fact.id


def project(mem: Memory, title: str = "plot-app") -> int:
    return mem.add_episode(EpisodeKind.PROJECT, title, provenance=STATED).id


def values(settings: LearningSettings) -> dict[str, str]:
    return {s.key: s.value for s in settings.settings}


# --- global values and the default ---


def test_nothing_stored(mem: Memory) -> None:
    got = learning_settings(mem)
    assert got == LearningSettings(LEARN, (DEFAULT_CHECK,), {}, (), {})


def test_global_values_in_key_order(mem: Memory) -> None:
    depth = learn(mem, "short")
    order = learn(mem, "example_first", "learning.order")
    pace = learn(mem, "slow", "learning.pace")
    got = learning_settings(mem)
    assert got.settings == (
        Setting("learning.order", "example_first", order, "fact"),
        Setting("learning.depth", "short", depth, "fact"),
        DEFAULT_CHECK,
        Setting("learning.pace", "slow", pace, "fact"),  # other keys after the five, by name
    )
    assert [s.key for s in got.settings][:3] == [KEYS[0], KEYS[2], KEYS[4]]


def test_a_stored_check_questions_value_replaces_the_default(mem: Memory) -> None:
    fid = learn(mem, "on_request", "learning.check_questions")
    assert learning_settings(mem).settings == (
        Setting("learning.check_questions", "on_request", fid, "fact"),
    )


@pytest.mark.parametrize("conf", [0.4, 0.59])
def test_a_hidden_global_value_is_not_used(mem: Memory, conf: float) -> None:
    learn(mem, "short", conf=conf)
    assert learning_settings(mem).settings == (DEFAULT_CHECK,)


def test_visible_from_the_card_threshold(mem: Memory) -> None:
    fid = learn(mem, "short", conf=0.6)
    assert values(learning_settings(mem))["learning.depth"] == "short"
    assert learning_settings(mem).settings[0].fact_id == fid


def test_sensitive_episode_scoped_and_upcoming_facts_are_ignored(mem: Memory) -> None:
    learn(mem, "short", sensitive=True)
    learn(mem, "build", "learning.mode", sensitive=True)
    learn(mem, "detailed", episode_id=project(mem))
    learn(mem, "in this course go slowly", None, episode_id=project(mem, "course"))
    learn(mem, "diagrams", "learning.format", valid_from=TODAY + timedelta(days=30))
    got = learning_settings(mem)
    assert got == LearningSettings(LEARN, (DEFAULT_CHECK,), {}, (), {})


def test_a_fact_past_its_expected_end_still_counts(mem: Memory) -> None:
    learn(mem, "short", valid_from=date(2026, 1, 1), expected_end=date(2026, 10, 1))
    assert values(learning_settings(mem))["learning.depth"] == "short"


def test_on_selects_the_day(mem: Memory) -> None:
    learn(mem, "diagrams", "learning.format", valid_from=date(2026, 12, 1))
    assert "learning.format" not in values(learning_settings(mem))
    assert values(learning_settings(mem, on=date(2026, 12, 1)))["learning.format"] == "diagrams"


# --- domain exceptions ---


def test_a_domain_value_is_an_exception(conn: sqlite3.Connection, mem: Memory) -> None:
    stats, r = domain(conn, "statistics"), domain(conn, "r")
    learn(mem, "short")
    fid = learn(mem, "detailed", domain_id=stats)
    got = learning_settings(mem, domain_ids=[stats, r])
    assert got.exceptions == {stats: (Setting("learning.depth", "detailed", fid, "fact"),)}
    assert values(got)["learning.depth"] == "short"
    # only asked domains are returned
    assert learning_settings(mem).exceptions == {}
    assert learning_settings(mem, domain_ids=[r]).exceptions == {}


def test_a_domain_value_equal_to_the_global_is_no_exception(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    stats = domain(conn, "statistics")
    learn(mem, "short")
    learn(mem, " Short ", domain_id=stats)
    assert learning_settings(mem, domain_ids=[stats]).exceptions == {}


def test_a_domain_value_without_a_global_is_an_exception(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    stats = domain(conn, "statistics")
    fid = learn(mem, "detailed", domain_id=stats)
    got = learning_settings(mem, domain_ids=[stats])
    assert got.exceptions == {stats: (Setting("learning.depth", "detailed", fid, "fact"),)}
    assert "learning.depth" not in values(got)
    # the check-question default stays: no global value is literal
    assert got.settings == (DEFAULT_CHECK,)


def test_a_hidden_domain_value_is_no_exception(conn: sqlite3.Connection, mem: Memory) -> None:
    stats = domain(conn, "statistics")
    learn(mem, "detailed", conf=0.4, domain_id=stats)
    got = learning_settings(mem, domain_ids=[stats])
    assert got.exceptions == {}
    assert got.settings == (DEFAULT_CHECK,)


# --- promotion: an observed value becomes global in a second domain ---


def test_a_value_seen_in_two_domains_becomes_global(conn: sqlite3.Connection, mem: Memory) -> None:
    stats, r = domain(conn, "statistics"), domain(conn, "r")
    learn(mem, "Diagrams", "learning.format", conf=0.4, domain_id=stats)
    learn(mem, "diagrams ", "learning.format", conf=0.4, domain_id=r)
    got = learning_settings(mem, domain_ids=[stats])
    [promoted] = [s for s in got.settings if s.key == "learning.format"]
    assert (promoted.value.strip().casefold(), promoted.fact_id, promoted.origin) == (
        "diagrams",
        None,
        "domains",
    )
    assert got.exceptions == {}


def test_one_domain_is_not_enough(conn: sqlite3.Connection, mem: Memory) -> None:
    stats = domain(conn, "statistics")
    learn(mem, "diagrams", "learning.format", conf=0.4, domain_id=stats)
    learn(mem, "tables", "learning.format", conf=0.4, domain_id=domain(conn, "r"))
    assert "learning.format" not in values(learning_settings(mem, domain_ids=[stats]))


def test_a_hidden_global_doesnt_block_promotion(conn: sqlite3.Connection, mem: Memory) -> None:
    learn(mem, "tables", "learning.format", conf=0.4)
    for name in ("statistics", "r"):
        learn(mem, "diagrams", "learning.format", conf=0.4, domain_id=domain(conn, name))
    assert values(learning_settings(mem))["learning.format"] == "diagrams"


def test_a_stated_global_beats_promotion(conn: sqlite3.Connection, mem: Memory) -> None:
    stats, r = domain(conn, "statistics"), domain(conn, "r")
    glob = learn(mem, "tables", "learning.format")
    learn(mem, "diagrams", "learning.format", conf=0.4, domain_id=stats)
    seen = learn(mem, "diagrams", "learning.format", conf=0.9, domain_id=r)
    got = learning_settings(mem, domain_ids=[stats, r])
    assert Setting("learning.format", "tables", glob, "fact") in got.settings
    # a visible domain value still shows as that domain's exception; a hidden one doesn't
    assert got.exceptions == {r: (Setting("learning.format", "diagrams", seen, "fact"),)}


def test_a_stated_domain_value_seen_in_a_second_domain_becomes_global(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    """Intended (design chunk 4): one observed sighting in another domain is the second domain."""
    stats, physics = domain(conn, "statistics"), domain(conn, "physics")
    learn(mem, "detailed", domain_id=stats)
    learn(mem, "detailed", conf=0.4, domain_id=physics)
    got = learning_settings(mem, domain_ids=[stats])
    assert values(got)["learning.depth"] == "detailed"
    assert got.exceptions == {}


def test_promotion_picks_the_most_domains_then_the_earliest(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    a, b, c, d, e = (domain(conn, n) for n in "abcde")
    learn(mem, "code", "learning.format", conf=0.4, domain_id=a)
    learn(mem, "code", "learning.format", conf=0.4, domain_id=b)
    for x in (c, d, e):
        learn(mem, "diagrams", "learning.format", conf=0.4, domain_id=x)
    assert values(learning_settings(mem))["learning.format"] == "diagrams"
    learn(mem, "code", "learning.format", conf=0.4, domain_id=c, valid_from=TODAY)
    # now code (a, b, c) and diagrams (d, e): code has more domains
    assert values(learning_settings(mem))["learning.format"] == "code"


def test_promotion_tie_goes_to_the_earliest_fact(conn: sqlite3.Connection, mem: Memory) -> None:
    a, b, c, d = (domain(conn, n) for n in "abcd")
    learn(mem, "tables", "learning.format", conf=0.4, domain_id=c)
    learn(mem, "code", "learning.format", conf=0.4, domain_id=a)
    learn(mem, "code", "learning.format", conf=0.4, domain_id=b)
    learn(mem, "tables", "learning.format", conf=0.4, domain_id=d)
    assert values(learning_settings(mem))["learning.format"] == "tables"


def test_a_raised_domain_fact_and_promotion_work_together(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    stats, r, physics = domain(conn, "statistics"), domain(conn, "r"), domain(conn, "physics")
    s1, s2 = (session(conn, x) for x in "ab")
    seen = Provenance(Source.OBSERVED, s1, "seen")
    f = mem.add_fact(
        "detailed",
        Category.LEARNING,
        provenance=seen,
        confidence=0.4,
        key="learning.depth",
        domain_id=stats,
    ).fact.id
    mem.confirm(RecordKind.FACT, f, provenance=Provenance(Source.OBSERVED, s2, "again"))
    learn(mem, "diagrams", "learning.format", conf=0.4, domain_id=r)
    learn(mem, "diagrams", "learning.format", conf=0.4, domain_id=physics)
    got = learning_settings(mem, domain_ids=[stats])
    assert got.exceptions == {stats: (Setting("learning.depth", "detailed", f, "fact"),)}
    assert values(got)["learning.format"] == "diagrams"
    assert "learning.depth" not in values(got)  # one domain, even when visible


def session(conn: sqlite3.Connection, ext: str) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) VALUES (?, ?, ?, ?, ?)",
        (new_uuid(), ext, "claude-code", "/home/example/plot-app", format_instant(NOW)),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


# --- mode ---


def test_mode_most_specific_wins(mem: Memory) -> None:
    p, other = project(mem), project(mem, "thesis-tool")
    here = learn(mem, "build", "learning.mode", episode_id=p)
    glob = learn(mem, "learn", "learning.mode")
    assert learning_settings(mem, project_id=p).mode == ModeSetting("build", here, "project", None)
    assert learning_settings(mem, project_id=other).mode == ModeSetting(
        "learn", glob, "global", None
    )
    assert learning_settings(mem).mode == ModeSetting("learn", glob, "global", None)


def test_mode_until_boundary(mem: Memory) -> None:
    p = project(mem)
    fid = learn(mem, "build", "learning.mode", episode_id=p)
    friday = date(2026, 11, 6)
    mem.end(RecordKind.FACT, fid, provenance=STATED, at=friday)
    on_thursday = learning_settings(mem, project_id=p, on=friday - timedelta(days=1))
    assert on_thursday.mode == ModeSetting("build", fid, "project", friday)
    assert learning_settings(mem, project_id=p, on=friday).mode == LEARN


def test_mode_text_is_normalised_and_unknown_text_ignored(mem: Memory) -> None:
    p = project(mem)
    learn(mem, "pause", "learning.mode", episode_id=p)
    glob = learn(mem, " Build ", "learning.mode")
    assert learning_settings(mem, project_id=p).mode == ModeSetting("build", glob, "global", None)


def test_a_hidden_project_mode_is_skipped(mem: Memory) -> None:
    p = project(mem)
    learn(mem, "build", "learning.mode", conf=0.4, episode_id=p)
    glob = learn(mem, "learn", "learning.mode")
    assert learning_settings(mem, project_id=p).mode == ModeSetting("learn", glob, "global", None)


def test_build_mode_has_no_check_question_default(mem: Memory) -> None:
    learn(mem, "build", "learning.mode")
    assert learning_settings(mem).settings == ()
    fid = learn(mem, "on_request", "learning.check_questions")
    assert learning_settings(mem).settings == (
        Setting("learning.check_questions", "on_request", fid, "fact"),
    )


def test_mode_follows_a_corrected_project(mem: Memory) -> None:
    old = project(mem)
    fid = learn(mem, "build", "learning.mode", episode_id=old)
    new = mem.correct_episode(old, provenance=STATED, reason="renamed", title="plot-tool").id
    for asked in (new, old):
        assert learning_settings(mem, project_id=asked).mode == ModeSetting(
            "build", fid, "project", None
        )


@pytest.mark.parametrize("how", ["ended", "retracted"])
def test_a_gone_project_falls_back(mem: Memory, how: str) -> None:
    p = project(mem)
    learn(mem, "build", "learning.mode", episode_id=p)
    if how == "ended":
        mem.end(RecordKind.EPISODE, p, provenance=STATED, at=TODAY)
    else:
        mem.retract(RecordKind.EPISODE, p, provenance=STATED, reason="wrong")
    assert learning_settings(mem, project_id=p).mode == LEARN


def test_an_unknown_project_falls_back(mem: Memory) -> None:
    glob = learn(mem, "build", "learning.mode")
    assert learning_settings(mem, project_id=999).mode == ModeSetting("build", glob, "global", None)


# --- notes ---


def test_unkeyed_learning_facts_are_notes(conn: sqlite3.Connection, mem: Memory) -> None:
    stats, r = domain(conn, "statistics"), domain(conn, "r")
    chess = learn(mem, "likes chess analogies", None)
    learn(mem, "hidden note", None, conf=0.4)
    r_examples = learn(mem, "use R examples", None, domain_id=stats)
    learn(mem, "hidden domain note", None, conf=0.4, domain_id=stats)
    learn(mem, "in the course go slowly", None, episode_id=project(mem, "course"))
    got = learning_settings(mem, domain_ids=[stats, r])
    assert [f.id for f in got.notes] == [chess]
    assert {d: [f.id for f in fs] for d, fs in got.domain_notes.items()} == {stats: [r_examples]}
    assert learning_settings(mem).domain_notes == {}
