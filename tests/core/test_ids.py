import itertools
import re
import uuid

import pytest

from memjoin.core.ids import (
    RecordKind,
    display_id,
    looks_like_display_id,
    new_uuid,
    parse_display_id,
)

UUID_FORM = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def test_new_uuid_is_v7_canonical_unique_and_ordered() -> None:
    ids = [new_uuid() for _ in range(1000)]
    assert all(UUID_FORM.match(i) for i in ids)
    assert all(uuid.UUID(i).version == 7 for i in ids)
    assert len(set(ids)) == 1000
    assert all(a < b for a, b in itertools.pairwise(ids))


@pytest.mark.parametrize(
    ("kind", "record_id", "text"),
    [
        (RecordKind.FACT, 31, "f31"),
        (RecordKind.EPISODE, 4, "e4"),
        (RecordKind.SESSION, 41, "s41"),
        (RecordKind.TASK, 7, "t7"),
        (RecordKind.CONCEPT, 12, "c12"),
        (RecordKind.RUN, 3, "r3"),
        (RecordKind.PERSON, 1, "p1"),
        (RecordKind.FACT, 9_999_999_999_999, "f9999999999999"),
    ],
)
def test_display_id_round_trip(kind: RecordKind, record_id: int, text: str) -> None:
    assert display_id(kind, record_id) == text
    assert parse_display_id(text) == (kind, record_id)


def test_every_kind_has_its_own_prefix() -> None:
    prefixes = [display_id(kind, 1)[:-1] for kind in RecordKind]
    assert len(set(prefixes)) == len(RecordKind)


@pytest.mark.parametrize("record_id", [0, -1])
def test_display_id_rejects_non_positive(record_id: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        display_id(RecordKind.FACT, record_id)


@pytest.mark.parametrize(
    "text", ["", "x3", "f", "f0", "f-1", "F31", "f3a", "f01", "f 3", "f\uff13"]
)
def test_parse_display_id_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError, match="display id"):
        parse_display_id(text)


# --- the upper bound: SQLite's INTEGER max (error review 8.2) ---

MAX_ID = 2**63 - 1


def test_the_largest_sqlite_id_round_trips() -> None:
    text = display_id(RecordKind.FACT, MAX_ID)
    assert text == "f9223372036854775807"
    assert parse_display_id(text) == (RecordKind.FACT, MAX_ID)


@pytest.mark.parametrize(
    "text", ["f9223372036854775808", "f99999999999999999999", "f" + "9" * 5000]
)
def test_parse_display_id_rejects_ids_above_sqlite_max(text: str) -> None:
    with pytest.raises(ValueError, match="display id"):
        parse_display_id(text)


def test_display_id_rejects_ids_above_sqlite_max() -> None:
    with pytest.raises(ValueError, match="record ids"):
        display_id(RecordKind.FACT, MAX_ID + 1)


@pytest.mark.parametrize(
    ("text", "shaped"),
    [("f1", True), ("f99999999999999999999", True), ("f0", False), ("F1", False), ("", False)],
)
def test_looks_like_display_id_checks_only_the_shape(text: str, shaped: bool) -> None:
    assert looks_like_display_id(text) is shaped
