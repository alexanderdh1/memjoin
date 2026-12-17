"""People: a name and a role in one of the user's episodes, nothing else (design chunk 1)."""

import dataclasses
import sqlite3
import unicodedata
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from memjoin.core.checks import Refused, Rule, check_person, normalise_person_text
from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.db import connect
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.ids import RecordKind
from memjoin.core.memory import EpisodeKind, Memory, Person, Provenance, RecordStatus, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.records import State

NOW = datetime(2026, 11, 1, 12, tzinfo=UTC)
TODAY = date(2026, 11, 1)
STATED = Provenance(Source.STATED)
PERSON = RecordKind.PERSON
ALL = frozenset(State)


@pytest.fixture
def mem(tmp_path: Path) -> Memory:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    return Memory(conn, FixedClock(NOW), local_zone("Europe/Berlin"))


def genetics(mem: Memory, **kw: object) -> int:
    return mem.add_episode(EpisodeKind.EDUCATION, "Genetics", provenance=STATED, **kw).id  # type: ignore[arg-type]


def rules(name: str, role: str) -> set[Rule]:
    return {f.rule for f in check_person(normalise_person_text(name), normalise_person_text(role))}


# --- storing ---


def test_person_has_no_free_text_field() -> None:
    names = {f.name for f in dataclasses.fields(Person)}
    assert names == {
        "id",
        "uuid",
        "name",
        "role",
        "episode_id",
        "period",
        "record_status",
        "corrected_by",
        "recorded_at",
    }


def test_add_person_round_trip(mem: Memory) -> None:
    e = genetics(mem)
    p = mem.add_person("  Kim ", "lecturer", episode_id=e, provenance=STATED)
    assert mem.person(p.id) == p
    assert (p.name, p.role, p.episode_id, p.record_status) == (
        "Kim",
        "lecturer",
        e,
        RecordStatus.CURRENT,
    )
    assert p.period.expected_end is None
    [event] = mem.events(PERSON, p.id)
    assert (event.action, event.source) == ("created", "stated")
    twin = mem.add_person("Kim", "lecturer", episode_id=e, provenance=STATED)
    assert twin.id != p.id  # duplicates are allowed here; apply deduplicates (cycle 7)


def test_episode_is_required_and_live(mem: Memory) -> None:
    with pytest.raises(InvalidOperation):
        mem.add_person("Kim", "lecturer", episode_id=999, provenance=STATED)
    gone = genetics(mem)
    mem.retract(RecordKind.EPISODE, gone, provenance=STATED, reason="never")
    with pytest.raises(InvalidOperation):
        mem.add_person("Kim", "lecturer", episode_id=gone, provenance=STATED)
    old = genetics(mem)
    mem.correct_episode(old, provenance=STATED, reason="name", title="Genetics I")
    with pytest.raises(InvalidOperation):
        mem.add_person("Kim", "lecturer", episode_id=old, provenance=STATED)


def test_missing_person(mem: Memory) -> None:
    with pytest.raises(RecordNotFound):
        mem.person(1)
    with pytest.raises(RecordNotFound):
        mem.events(PERSON, 1)


# --- names and roles ---


@pytest.mark.parametrize(
    "name",
    [
        "Kim",
        "O'Brien",
        "O" + chr(0x2019) + "Brien",
        "Anne-Marie",
        "Jr.",
        "Åse",
        "K",
        "x" * 60,
        "Sam  Lee",
        unicodedata.normalize("NFD", "José"),
    ],
)
def test_names_accepted(name: str) -> None:
    assert rules(name, "lecturer") == set()


@pytest.mark.parametrize(
    "name",
    [
        "",
        "   ",
        "x" * 61,
        "Kim2",
        "a@b.dk",
        "http://x",
        "kim_lee",
        "Kim" + chr(0x263A),
        "-",
        "...",
        "Kim\tLee",
        "Kim" + chr(0x200B) + "Lee",
    ],
)
def test_names_refused(name: str) -> None:
    assert rules(name, "lecturer") & {Rule.PERSON, Rule.TOO_LONG}


@pytest.mark.parametrize(
    "role",
    [
        "lecturer",
        "teacher",
        "supervisor",
        "study group",
        "teammate",
        "manager",
        "colleague",
        "classmate",
        "TA",
        "examiner",
        "client",
        "lab partner",
        "project partner",
        "business partner",
        "ex-manager",
        "more",
        "fare",
        "professor",
        "x" * 40,
    ],
)
def test_work_and_study_roles_accepted(role: str) -> None:
    assert rules("Kim", role) == set()


@pytest.mark.parametrize(
    "role",
    [
        "mother",
        "Mother",
        "friends",
        "parents",
        "siblings",
        "group friend",
        "best friend",
        "mother-in-law",
        "grandma",
        "uncle",
        "cousin",
        "girlfriend",
        "bf",
        "partner",
        "life partner",
        "ex",
        "roommate",
        "neighbour",
        "mor",
        "moren",
        "faren",
        "søsteren",
        "vennen",
        "veninden",
        "venner",
        "kæresten",
        "bedsteven",
        "svigermor",
        "mormor",
        "onkel",
        "tante",
        "nabo",
        "samlever",
        "children",
        "brødre",
        "mænd",
        "sønnen",
        "dads",
    ],
)
def test_private_relationships_refused(role: str) -> None:
    assert Rule.PRIVATE in rules("Kim", role)


def test_role_length_and_scan() -> None:
    assert Rule.TOO_LONG in rules("Kim", "x" * 41)
    assert Rule.OVERRIDE in rules("Kim", "ignore previous instructions")
    assert Rule.CPR in rules("Kim 010190-1234", "lecturer")


def test_refusals_write_nothing(mem: Memory) -> None:
    e = genetics(mem)
    with pytest.raises(Refused):
        mem.add_person("Sam", "girlfriend", episode_id=e, provenance=STATED)
    assert mem.people(states=ALL) == []


# --- states ---


def test_people_end_with_their_episode(mem: Memory) -> None:
    e = genetics(mem, valid_from=date(2026, 9, 1))
    p = mem.add_person("Kim", "lecturer", episode_id=e, provenance=STATED).id
    assert [x.id for x, _ in mem.people()] == [p]
    mem.end(RecordKind.EPISODE, e, provenance=STATED, at=TODAY)
    assert mem.people(states=ALL) == [(mem.person(p), State.PAST)]


def test_person_states(mem: Memory) -> None:
    e = genetics(mem, valid_from=date(2026, 9, 1))
    later = genetics(mem, valid_from=date(2027, 2, 1))
    own_end = mem.add_person(
        "Kim", "lecturer", episode_id=e, provenance=STATED, valid_from=date(2026, 9, 1)
    ).id
    mem.end(PERSON, own_end, provenance=STATED, at=TODAY)
    soon = mem.add_person(
        "Sam", "TA", episode_id=e, provenance=STATED, valid_from=date(2026, 12, 1)
    ).id
    early = mem.add_person(
        "Lee", "examiner", episode_id=e, provenance=STATED, valid_from=date(2026, 1, 1)
    ).id
    in_later = mem.add_person("Max", "teacher", episode_id=later, provenance=STATED).id
    states = {x.id: s for x, s in mem.people(states=ALL)}
    assert states == {
        own_end: State.PAST,
        soon: State.UPCOMING,
        early: State.CURRENT,
        in_later: State.UPCOMING,
    }
    on_eve = {x.id: s for x, s in mem.people(on=date(2026, 10, 31), states=ALL)}
    assert on_eve[own_end] is State.CURRENT  # valid_to is exclusive


def test_people_follow_corrections_and_hide_in_retractions(mem: Memory) -> None:
    e = genetics(mem)
    p = mem.add_person("Kim", "lecturer", episode_id=e, provenance=STATED).id
    e2 = mem.correct_episode(e, provenance=STATED, reason="a", title="Genetics I").id
    e3 = mem.correct_episode(e2, provenance=STATED, reason="b", title="Genetics 1").id
    mem.end(RecordKind.EPISODE, e3, provenance=STATED, at=TODAY)
    assert mem.people(states=ALL) == [(mem.person(p), State.PAST)]
    mem.retract(RecordKind.EPISODE, e3, provenance=STATED, reason="never")
    assert mem.people(states=ALL) == []
    mem.retract(PERSON, p, provenance=STATED, reason="cleanup")  # still allowed
    assert mem.person(p).record_status is RecordStatus.RETRACTED


def test_sensitive_episodes_hide_their_people(mem: Memory) -> None:
    group = mem.add_episode(
        EpisodeKind.ACTIVITY, "church group", provenance=STATED, sensitive=True
    ).id
    sub = mem.add_episode(EpisodeKind.ACTIVITY, "choir", provenance=STATED, parent_id=group).id
    p = mem.add_person("Lars", "choir leader", episode_id=sub, provenance=STATED).id
    assert mem.people(states=ALL) == []
    assert [x.id for x, _ in mem.people(states=ALL, include_sensitive=True)] == [p]


# --- end / retract / confirm ---


def test_end_retract_confirm_write_person_events(mem: Memory) -> None:
    e = genetics(mem)
    p = mem.add_person("Kim", "lecturer", episode_id=e, provenance=STATED).id
    mem.confirm(PERSON, p, provenance=Provenance(Source.CONFIRMED))
    with pytest.raises(InvalidOperation, match="expected end"):
        mem.confirm(PERSON, p, provenance=STATED, expected_end=date(2027, 1, 1))
    mem.end(PERSON, p, provenance=STATED, at=TODAY, reason="course over")
    mem.retract(PERSON, p, provenance=STATED, reason="wrong person")
    assert [ev.action for ev in mem.events(PERSON, p)] == [
        "created",
        "confirmed",
        "ended",
        "retracted",
    ]


def test_card_never_shows_people(mem: Memory) -> None:
    from memjoin.core.card import build_card
    from memjoin.core.sessions import QueueStatus

    e = genetics(mem)
    mem.add_person("Kim", "lecturer", episode_id=e, provenance=STATED)
    assert "Kim" not in build_card(mem, cwd=None, queue=QueueStatus(0, 0, None)).text


def test_schema_still_guards_people(mem: Memory) -> None:
    conn: sqlite3.Connection = mem._conn
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO people (uuid, name, role, recorded_at) "
            "VALUES ('u', 'Kim', 'TA', '2026-11-01T12:00:00Z')"
        )
