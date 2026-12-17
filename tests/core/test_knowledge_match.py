"""Concept names match by `match_key`: a hyphen or dash and a space are the same, so
`open-closed principle` finds `open closed principle` (real duplicate, 2026-12-09). Stored names
keep their punctuation (design chunk 3). An exact match wins over a key match, and a current
concept over a merged one. Example user only."""

import json
import sqlite3
from datetime import UTC, datetime

import pytest

from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import new_uuid
from memjoin.core.knowledge import Knowledge, match_key
from memjoin.core.memory import Provenance, Source

NOW = datetime(2026, 12, 9, 9, tzinfo=UTC)
STATED = Provenance(Source.STATED)


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, FixedClock(NOW))


def domain(kn: Knowledge, name: str = "software design") -> int:
    return kn.find_or_add_domain(name, provenance=STATED).id


def add(kn: Knowledge, name: str, d: int, aliases: tuple[str, ...] = ()) -> int:
    return kn.find_or_add_concept(name, d, aliases=aliases, provenance=STATED).id


def legacy(conn: sqlite3.Connection, name: str, d: int) -> int:
    """A row stored before names matched by key: two current concepts whose keys collide can
    only exist as legacy data, so the test inserts it with raw SQL."""
    cur = conn.execute(
        "INSERT INTO concepts (uuid, name, aliases, domain_id, recorded_at) VALUES (?, ?, ?, ?, ?)",
        (new_uuid(), name, "[]", d, format_instant(NOW)),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def found(kn: Knowledge, name: str, d: int) -> int:
    concept = kn.find_concept(name, d)
    assert concept is not None
    return concept.id


def count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


def stored(conn: sqlite3.Connection, concept_id: int) -> tuple[str, list[str]]:
    row = conn.execute("SELECT name, aliases FROM concepts WHERE id = ?", (concept_id,)).fetchone()
    return row[0], json.loads(row[1])


# --- match_key ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Open-Closed Principle", "open closed principle"),
        ("open closed principle", "open closed principle"),
        ("open\u2013closed", "open closed"),  # en dash
        ("open\u2011closed", "open closed"),  # non-breaking hyphen
        ("open\u2010closed", "open closed"),
        ("open\u2012closed", "open closed"),
        ("a \u2014 b", "a b"),  # em dash, spaces collapse
        ("a\u2015b", "a b"),  # horizontal bar
        ("a\u2212b", "a b"),  # minus sign
        ("a\ufe63b", "a b"),  # small hyphen-minus
        ("a\uff0db", "a b"),  # fullwidth hyphen-minus
        ("opti\u00admal", "optimal"),  # soft hyphen: invisible, removed
        ("c++", "c++"),
        ("c#", "c#"),
        ("open/closed", "open/closed"),
        ("-", "-"),  # nothing left: the normalised name
        (" - ", "-"),
        ("--", "--"),
        ("- -", "- -"),
        ("c-", "c"),  # documented collision: `c-` and `c` share a key
    ],
)
def test_match_key(raw: str, expected: str) -> None:
    assert match_key(raw) == expected


def test_match_key_replaces_rather_than_strips() -> None:
    assert match_key("t-test") == "t test"
    assert match_key("t-test") != match_key("ttest")


# --- finding by key ---


def test_find_by_key_writes_nothing(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = domain(kn)
    held = add(kn, "open closed principle", d)
    before = (count(conn, "concepts"), count(conn, "record_events"))
    got = kn.find_or_add_concept("Open-Closed Principle", d, provenance=STATED)
    assert got.id == held
    assert (count(conn, "concepts"), count(conn, "record_events")) == before
    assert stored(conn, held) == ("open closed principle", [])
    assert found(kn, "open\u2013closed principle", d) == held
    assert count(conn, "concepts") == before[0]


def test_find_the_other_way_keeps_the_stored_name(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = domain(kn, "statistics")
    held = add(kn, "t-test", d)
    assert kn.find_or_add_concept("t test", d, provenance=STATED).id == held
    assert stored(conn, held) == ("t-test", [])


def test_find_by_alias_key(kn: Knowledge) -> None:
    d = domain(kn)
    held = add(kn, "srp", d, aliases=("single-responsibility principle",))
    assert kn.find_or_add_concept("single responsibility principle", d, provenance=STATED).id == (
        held
    )


def test_never_across_domains(kn: Knowledge) -> None:
    a, b = domain(kn), domain(kn, "web design")
    held = add(kn, "open closed principle", a)
    other = kn.find_or_add_concept("open-closed principle", b, provenance=STATED)
    assert other.id != held
    assert other.domain_id == b


def test_merged_head_by_key(kn: Knowledge) -> None:
    d = domain(kn, "statistics")
    old, head = add(kn, "t-test", d), add(kn, "students t test", d)
    kn.merge(old, head, provenance=STATED)
    assert kn.find_or_add_concept("t test", d, provenance=STATED).id == head


def test_a_retracted_concept_is_not_found_by_key(kn: Knowledge) -> None:
    d = domain(kn, "statistics")
    gone = add(kn, "t-test", d)
    kn.retract_concept(gone, "never true", provenance=STATED)
    assert kn.find_or_add_concept("t test", d, provenance=STATED).id != gone


def test_still_distinct(kn: Knowledge) -> None:
    d = domain(kn, "web")
    ids = {add(kn, name, d) for name in ("e-mail", "email", "http", "https", "t-test", "ttest")}
    assert len(ids) == 6


def test_the_accepted_collision_and_the_soft_hyphen(kn: Knowledge) -> None:
    d = domain(kn, "languages")
    c_dash = add(kn, "c-", d)
    assert found(kn, "c", d) == c_dash  # `c-` and `c` share a key (documented)
    soft = add(kn, "opti\u00admal", d)
    assert found(kn, "optimal", d) == soft


def test_a_merged_match_whose_head_is_gone_gives_way(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    d = domain(kn)
    first, gone = add(kn, "x-y", d), add(kn, "gone", d)
    second, head = legacy(conn, "x y", d), add(kn, "head", d)
    kn.merge(first, gone, provenance=STATED)
    kn.merge(second, head, provenance=STATED)
    kn.retract_concept(gone, "never true", provenance=STATED)
    assert found(kn, "x-y", d) == head


# --- exact before key ---


def test_an_exact_name_wins_over_a_key_match(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = domain(kn)
    dashed = add(kn, "x-y", d)
    spaced = legacy(conn, "x y", d)
    assert found(kn, "x y", d) == spaced
    assert found(kn, "x-y", d) == dashed
    assert found(kn, "x\u2013y", d) == dashed  # lowest id


def test_an_exact_alias_wins_over_a_key_name(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = domain(kn)
    by_key = add(kn, "x-y", d)
    exact = add(kn, "xy pattern", d)
    conn.execute("UPDATE concepts SET aliases = ? WHERE id = ?", (json.dumps(["x y"]), exact))
    assert found(kn, "x y", d) == exact
    assert found(kn, "x-y", d) == by_key


def test_an_exact_merged_name_wins_over_a_merged_key(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    d = domain(kn)
    dashed, head_a = add(kn, "x-y", d), add(kn, "head a", d)
    spaced, head_b = legacy(conn, "x y", d), add(kn, "head b", d)
    kn.merge(dashed, head_a, provenance=STATED)
    kn.merge(spaced, head_b, provenance=STATED)
    assert found(kn, "x y", d) == head_b
    assert found(kn, "x-y", d) == head_a


def test_a_current_key_match_wins_over_a_merged_exact_one(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    d = domain(kn)
    merged, head = add(kn, "x y", d), add(kn, "head", d)
    kn.merge(merged, head, provenance=STATED)
    current = legacy(conn, "x-y", d)  # a find would return the head, so legacy data
    assert found(kn, "x y", d) == current


# --- aliases on a new concept ---


def test_an_alias_taken_by_key_is_refused(kn: Knowledge) -> None:
    d = domain(kn)
    held = add(kn, "open closed principle", d)
    with pytest.raises(InvalidOperation, match=f"c{held}"):
        add(kn, "ocp", d, aliases=("open-closed principle",))


def test_an_alias_equal_to_the_own_name_by_key_is_dropped(
    conn: sqlite3.Connection, kn: Knowledge
) -> None:
    d = domain(kn, "statistics")
    new = add(kn, "t-test", d, aliases=("t test", "welch test", "welch-test"))
    assert stored(conn, new) == ("t-test", ["welch test"])


# --- add_names ---


def test_add_names_skips_a_name_held_by_key(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = domain(kn, "statistics")
    held = add(kn, "t-test", d)
    events = count(conn, "record_events")
    added = kn.add_names(held, aliases=["t test"], provenance=STATED)
    assert (added.aliases, added.taken) == ((), ())
    assert count(conn, "record_events") == events
    assert stored(conn, held) == ("t-test", [])


def test_add_names_lists_a_name_taken_by_key(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = domain(kn)
    add(kn, "open closed principle", d)
    other = add(kn, "ocp", d)
    added = kn.add_names(other, aliases=["open-closed principle"], provenance=STATED)
    assert added.taken == ("open-closed principle",)
    assert stored(conn, other) == ("ocp", [])


def test_add_names_dedupes_within_one_call_by_key(conn: sqlite3.Connection, kn: Knowledge) -> None:
    d = domain(kn, "statistics")
    held = add(kn, "students test", d)
    added = kn.add_names(held, aliases=["t-test", "t test"], provenance=STATED)
    assert added.aliases == ("t-test",)
    assert stored(conn, held) == ("students test", ["t-test"])
