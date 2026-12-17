"""What the card says on a PC whose memory is on a server."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.outbox import Contact
from memjoin.core.sync_checks import card_notes

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)


def contact(
    ago: timedelta = timedelta(0), off: int = 0, why: str | None = None, older: str | None = None
) -> Contact:
    stopped: dict[str, Any] | None = None if why is None else {"why": why}
    return Contact(NOW - ago, off, stopped, older)


def notes(found: Contact, copy: str = "good") -> list[str]:
    lines = card_notes(found, CLOCK, UTC, copy=copy)
    assert all(x.startswith("memjoin: ") and x.endswith(" (memjoin doctor)") for x in lines)
    return [line.removeprefix("memjoin: ").removesuffix(" (memjoin doctor)") for line in lines]


def test_nothing_is_said_when_all_is_well() -> None:
    assert notes(contact()) == []
    assert notes(contact(timedelta(hours=1), 30)) == []
    assert notes(contact(timedelta(minutes=5), -30, "unreachable")) == []


@pytest.mark.parametrize(
    ("found", "said"),
    [
        (contact(off=31), "this PC's clock is 31 s behind"),
        (contact(off=-31), "this PC's clock is 31 s ahead"),
        (contact(older="pc"), "the memjoin on this PC is the older one: update it"),
        (contact(older="server"), "the memjoin on the server is the older one: update it"),
        (contact(why="refused"), "the server refuses, so nothing new is stored"),
        (contact(why="stuck"), "the server fails at every item, so nothing new is stored"),
        (
            contact(timedelta(minutes=61)),
            "memory as of 2026-12-16 10:59, no contact with the server since",
        ),
        (
            contact(timedelta(minutes=61), why="copy"),
            "memory as of 2026-12-16 10:59, no new copy since",
        ),
    ],
)
def test_each_trouble_is_one_line(found: Contact, said: str) -> None:
    assert notes(found) == [said]


@pytest.mark.parametrize(
    ("copy", "said"),
    [
        ("none", "no copy of the memory on this PC yet: nothing of it is shown"),
        ("unreadable", "the copy here is for another version of memjoin: nothing of it is shown"),
        ("damaged", "the copy of the memory on this PC is damaged: nothing of it is shown"),
    ],
)
def test_without_a_copy_its_age_is_not_said(copy: str, said: str) -> None:
    assert notes(contact(timedelta(days=2)), copy) == [said]
