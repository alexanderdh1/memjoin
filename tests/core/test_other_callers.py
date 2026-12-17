"""A write from another caller isn't the user's own word: stored unconfirmed, hidden, and
unable to change what the user said (phase 4 cycle 5)."""

import sqlite3
from datetime import UTC, date, datetime

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.memory import (
    CONFIDENCE,
    Category,
    EpisodeKind,
    Memory,
    Provenance,
    Source,
    remembered_as,
)

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
FACT, EPISODE = RecordKind.FACT, RecordKind.EPISODE
KEY = "preference.response_format"
TASKS = Provenance(Source.OBSERVED, caller="tasks")
STATED = Provenance(Source.STATED)
HIDDEN = CONFIDENCE[Source.OBSERVED]


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW))


def session(conn: sqlite3.Connection, name: str) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) VALUES (?, ?, ?, ?, ?)",
        (new_uuid(), name, "claude-code", "/x", format_instant(NOW)),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def outside_fact(mem: Memory, session_id: int | None = None) -> int:
    who = Provenance(Source.OBSERVED, session_id=session_id, caller="tasks")
    return mem.add_fact("uses R", Category.TOOLING, provenance=who, confidence=HIDDEN).fact.id


def held(mem: Memory, confidence: float = 1.0) -> int:
    return mem.add_fact(
        "tables", Category.PREFERENCE, provenance=STATED, confidence=confidence, key=KEY
    ).fact.id


def event_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT count(*) FROM record_events").fetchone()[0])


def fact_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT count(*) FROM facts").fetchone()[0])


# --- who is the user ---


@pytest.mark.parametrize("caller", [None, "main"])
def test_the_users_own_chat_is_their_word(caller: str | None) -> None:
    provenance, confidence = remembered_as(caller, 7)
    assert provenance == Provenance(Source.STATED, session_id=7, caller=caller)
    assert confidence == 1.0


@pytest.mark.parametrize("caller", ["tasks", "main2", "mains", "xmain"])
def test_any_other_name_is_only_observed(caller: str) -> None:
    provenance, confidence = remembered_as(caller, 7)
    assert provenance == Provenance(Source.OBSERVED, session_id=7, caller=caller)
    assert confidence == 0.4


def test_a_bad_name_is_refused_not_taken_for_the_user() -> None:
    with pytest.raises(InvalidOperation, match="caller"):
        remembered_as("Main", None)


@pytest.mark.parametrize(("caller", "outside"), [(None, False), ("main", False), ("tasks", True)])
def test_outside_means_another_name(caller: str | None, outside: bool) -> None:
    assert Provenance(Source.STATED, caller=caller).outside is outside


# --- a key slot ---


@pytest.mark.parametrize("confidence", [1.0, 0.4])
def test_another_caller_cannot_take_a_held_slot(
    conn: sqlite3.Connection, mem: Memory, confidence: float
) -> None:
    holder = held(mem, confidence)
    events = event_count(conn)
    with pytest.raises(InvalidOperation) as caught:
        mem.add_fact("prose", Category.PREFERENCE, provenance=TASKS, confidence=HIDDEN, key=KEY)
    assert f"f{holder}" in str(caught.value)
    assert KEY in str(caught.value)
    assert "key" in str(caught.value).split(";")[-1]  # says what to do: leave it out
    assert mem.fact(holder).period.valid_to is None
    assert (fact_count(conn), event_count(conn)) == (1, events)


def test_the_slot_rule_looks_at_the_caller_not_the_source(mem: Memory) -> None:
    held(mem)
    stated_outside = Provenance(Source.STATED, caller="tasks")
    with pytest.raises(InvalidOperation, match=KEY):
        mem.add_fact(
            "prose", Category.PREFERENCE, provenance=stated_outside, confidence=1.0, key=KEY
        )


def test_another_caller_can_take_a_free_slot(mem: Memory) -> None:
    added = mem.add_fact("prose", Category.PREFERENCE, provenance=TASKS, confidence=HIDDEN, key=KEY)
    assert added.fact.key == KEY
    assert added.ended is None


def test_a_slot_held_in_another_episode_is_no_obstacle(mem: Memory) -> None:
    one = mem.add_episode(EpisodeKind.EDUCATION, "BSc", provenance=STATED).id
    two = mem.add_episode(EpisodeKind.EDUCATION, "MSc", provenance=STATED).id
    key = "education.semester"
    mem.add_fact("3rd", Category.OTHER, provenance=STATED, confidence=1.0, key=key, episode_id=one)
    added = mem.add_fact(
        "1st", Category.OTHER, provenance=TASKS, confidence=HIDDEN, key=key, episode_id=two
    )
    assert added.ended is None


@pytest.mark.parametrize(
    "who",
    [
        Provenance(Source.STATED),
        Provenance(Source.STATED, caller="main"),
        # not OBSERVED: an observation never takes a key the user stated (wave 2, A4.5;
        # tests/core/test_memory.py::test_an_observed_value_never_takes_a_key_the_user_stated)
    ],
)
def test_the_users_side_still_replaces_a_holder(mem: Memory, who: Provenance) -> None:
    holder = held(mem)
    added = mem.add_fact("prose", Category.PREFERENCE, provenance=who, confidence=0.9, key=KEY)
    assert added.ended is not None
    assert added.ended.id == holder


def test_a_hidden_holder_does_not_block_the_user(mem: Memory) -> None:
    hidden = mem.add_fact(
        "prose", Category.PREFERENCE, provenance=TASKS, confidence=HIDDEN, key=KEY
    ).fact.id
    added = mem.add_fact("tables", Category.PREFERENCE, provenance=STATED, confidence=1.0, key=KEY)
    assert added.ended is not None
    assert added.ended.id == hidden
    assert added.fact.confidence == 1.0


def test_another_caller_cannot_date_a_keyed_fact(conn: sqlite3.Connection, mem: Memory) -> None:
    """A date on the slot would refuse the user's own write until that day."""
    with pytest.raises(InvalidOperation, match="valid_from"):
        mem.add_fact(
            "prose",
            Category.PREFERENCE,
            provenance=TASKS,
            confidence=HIDDEN,
            key=KEY,
            valid_from=date(2027, 1, 1),
        )
    assert fact_count(conn) == 0


def test_another_caller_can_date_a_fact_without_a_key(mem: Memory) -> None:
    added = mem.add_fact(
        "uses R",
        Category.TOOLING,
        provenance=TASKS,
        confidence=HIDDEN,
        valid_from=date(2027, 1, 1),
    )
    assert added.fact.period.valid_from == date(2027, 1, 1)


def test_another_caller_cannot_store_a_sensitive_fact(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    with pytest.raises(InvalidOperation, match="sensitive"):
        mem.add_fact("go club", Category.OTHER, provenance=TASKS, confidence=HIDDEN, sensitive=True)
    assert fact_count(conn) == 0


# --- only the user confirms ---


@pytest.mark.parametrize(
    ("source", "counts_as"),
    [
        (Source.CONFIRMED, None),
        (Source.OBSERVED, None),
        (Source.CONFIRMED, Source.CONFIRMED),
        (Source.CONFIRMED, Source.OBSERVED),
    ],
)
def test_another_caller_cannot_confirm(
    conn: sqlite3.Connection, mem: Memory, source: Source, counts_as: Source | None
) -> None:
    f = outside_fact(mem)
    events = event_count(conn)
    who = Provenance(source, caller="tasks")
    with pytest.raises(InvalidOperation, match="confirm"):
        mem.confirm(FACT, f, provenance=who, counts_as=counts_as)
    assert mem.fact(f).confidence == HIDDEN
    assert event_count(conn) == events


def test_another_caller_cannot_confirm_an_episode(mem: Memory) -> None:
    e = mem.add_episode(EpisodeKind.EDUCATION, "BSc", provenance=STATED).id
    with pytest.raises(InvalidOperation, match="confirm"):
        mem.confirm(EPISODE, e, provenance=Provenance(Source.CONFIRMED, caller="tasks"))


@pytest.mark.parametrize("caller", [None, "main"])
def test_the_user_confirms_a_hidden_fact(mem: Memory, caller: str | None) -> None:
    f = outside_fact(mem)
    mem.confirm(FACT, f, provenance=Provenance(Source.CONFIRMED, caller=caller))
    assert mem.fact(f).confidence == 1.0


# --- a sighting isn't the user confirming ---


def seen(mem: Memory, f: int, session_id: int) -> None:
    """As consolidation does (apply.py): judged as a repeat sighting."""
    who = Provenance(Source.CONFIRMED, session_id=session_id)
    mem.confirm(FACT, f, provenance=who, counts_as=Source.OBSERVED)


def test_a_sighting_does_not_raise_another_callers_fact(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    one, two, three = (session(conn, n) for n in ("a", "b", "c"))
    f = outside_fact(mem, one)
    seen(mem, f, one)
    seen(mem, f, two)
    seen(mem, f, three)
    assert mem.fact(f).confidence == HIDDEN
    actions = conn.execute(
        "SELECT count(*) FROM record_events WHERE fact_id = ? AND action = 'confirmed'", (f,)
    ).fetchone()[0]
    assert actions == 3  # the sightings are kept, they only don't count


def test_a_sighting_without_a_session_does_not_raise_it(mem: Memory) -> None:
    f = outside_fact(mem)
    mem.confirm(FACT, f, provenance=Provenance(Source.CONFIRMED), counts_as=Source.OBSERVED)
    assert mem.fact(f).confidence == HIDDEN


def test_a_sighting_still_raises_the_users_own_observed_fact(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    one, two = session(conn, "a"), session(conn, "b")
    who = Provenance(Source.OBSERVED, session_id=one)
    f = mem.add_fact("uses R", Category.TOOLING, provenance=who, confidence=HIDDEN).fact.id
    seen(mem, f, two)
    assert mem.fact(f).confidence == 0.6


def test_a_sighting_does_not_raise_a_copy_another_caller_corrected(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    f = outside_fact(mem)
    who = Provenance(Source.STATED, caller="tasks")
    new = mem.correct_fact(f, provenance=who, reason="typo", text="uses R daily").id
    seen(mem, new, session(conn, "a"))
    seen(mem, new, session(conn, "b"))
    assert mem.fact(new).confidence == HIDDEN


# --- a correction ---


def test_another_callers_correction_stays_hidden(mem: Memory) -> None:
    f = outside_fact(mem)
    who = Provenance(Source.STATED, caller="tasks")
    assert mem.correct_fact(f, provenance=who, reason="typo", text="x").confidence == HIDDEN


def test_another_callers_correction_of_only_the_keywords_stays_hidden(mem: Memory) -> None:
    f = outside_fact(mem)
    who = Provenance(Source.STATED, caller="tasks")
    assert mem.correct_fact(f, provenance=who, reason="k", keywords="r").confidence == HIDDEN


def test_another_callers_correction_does_not_lower_a_visible_fact(mem: Memory) -> None:
    f = held(mem)
    who = Provenance(Source.STATED, caller="tasks")
    assert mem.correct_fact(f, provenance=who, reason="typo", text="x").confidence == 1.0


@pytest.mark.parametrize("caller", [None, "main"])
def test_the_users_correction_is_a_statement(mem: Memory, caller: str | None) -> None:
    f = outside_fact(mem)
    who = Provenance(Source.STATED, caller=caller)
    assert mem.correct_fact(f, provenance=who, reason="typo", text="x").confidence == 0.9
