from datetime import UTC, date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from memjoin.core.clock import (
    FixedClock,
    SystemClock,
    format_instant,
    local_date,
    local_zone,
    parse_calendar,
    parse_end,
    parse_instant,
)

BERLIN = "Europe/Berlin"
PLUS_ONE = timezone(timedelta(hours=1))


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


# --- format_instant / parse_instant ---


def test_format_truncates_fractions() -> None:
    at = datetime(2026, 10, 31, 21, 37, 0, 999_999, tzinfo=UTC)
    assert format_instant(at) == "2026-10-31T21:37:00Z"


def test_format_converts_other_zones_to_utc() -> None:
    assert format_instant(datetime(2026, 10, 31, 22, 37, tzinfo=PLUS_ONE)) == "2026-10-31T21:37:00Z"


def test_format_rejects_naive() -> None:
    with pytest.raises(ValueError, match="naive"):
        format_instant(datetime(2026, 10, 31))


def test_parse_round_trip() -> None:
    parsed = parse_instant("2026-10-31T21:37:00Z")
    assert parsed == datetime(2026, 10, 31, 21, 37, tzinfo=UTC)
    assert parsed.tzinfo == UTC
    assert format_instant(parsed) == "2026-10-31T21:37:00Z"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "2026-10-31",
        "2026-10-31T21:37:00+01:00",
        "2026-10-31T21:37:00",
        "2026-10-31T21:37:00.5Z",
        "2026-10-31 21:37:00Z",
        "2026-10-31T21:37:00z",
        " 2026-10-31T21:37:00Z",
        "2026-10-31T21:37:00Z ",
        "2026-13-01T00:00:00Z",
        "2026-02-30T00:00:00Z",
        "\uff12026-10-31T21:37:00Z",  # full-width digit
    ],
)
def test_parse_rejects_anything_but_the_canonical_form(text: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - the message varies by cause
        parse_instant(text)


# --- local_zone / local_date ---


def test_tzdata_is_available() -> None:
    assert ZoneInfo(BERLIN).key == BERLIN


@pytest.mark.parametrize(
    ("instant", "expected"),
    [
        # winter (CET, +1)
        ("2026-10-31T22:59:59", date(2026, 10, 31)),
        ("2026-10-31T23:00:00", date(2026, 11, 1)),
        # summer (CEST, +2)
        ("2026-07-01T21:59:59", date(2026, 7, 1)),
        ("2026-07-01T22:00:00", date(2026, 7, 2)),
        # clocks go forward on 2026-03-29 at 01:00Z
        ("2026-03-28T23:00:00", date(2026, 3, 29)),
        ("2026-03-29T21:59:59", date(2026, 3, 29)),
        ("2026-03-29T22:00:00", date(2026, 3, 30)),
        # clocks go back on 2026-10-25 at 01:00Z; 02:00-03:00 local happens twice
        ("2026-10-24T22:00:00", date(2026, 10, 25)),
        ("2026-10-25T00:30:00", date(2026, 10, 25)),
        ("2026-10-25T01:30:00", date(2026, 10, 25)),
        ("2026-10-25T22:59:59", date(2026, 10, 25)),
        ("2026-10-25T23:00:00", date(2026, 10, 26)),
    ],
)
def test_local_date_around_midnight_and_dst(instant: str, expected: date) -> None:
    assert local_date(utc(instant), local_zone(BERLIN)) == expected


def test_local_date_same_for_any_representation_of_an_instant() -> None:
    at = utc("2026-10-31T23:30:00")
    zone = local_zone(BERLIN)
    assert local_date(at.astimezone(PLUS_ONE), zone) == local_date(at, zone) == date(2026, 11, 1)


def test_local_date_rejects_naive() -> None:
    with pytest.raises(ValueError, match="naive"):
        local_date(datetime(2026, 10, 31, 12), local_zone(BERLIN))


@pytest.mark.parametrize("instant", ["2026-01-15T23:30:00", "2026-07-15T22:30:00"])
def test_local_date_without_zone_uses_os_rules_at_that_instant(instant: str) -> None:
    # winter and summer: each instant gets the OS offset valid at that instant, not today's
    at = utc(instant)
    assert local_date(at) == at.astimezone().date()


@pytest.mark.parametrize("name", ["Not/AZone", "", "../x"])
def test_local_zone_rejects_unknown_names(name: str) -> None:
    with pytest.raises(ValueError, match="time zone"):
        local_zone(name)


# --- clocks ---


def test_fixed_clock_returns_and_advances() -> None:
    clock = FixedClock(utc("2026-10-31T21:37:00"))
    assert clock.now() == utc("2026-10-31T21:37:00")
    clock.advance(timedelta(minutes=5))
    assert clock.now() == utc("2026-10-31T21:42:00")


def test_fixed_clock_normalises_to_utc() -> None:
    clock = FixedClock(datetime(2026, 10, 31, 22, 37, tzinfo=PLUS_ONE))
    assert clock.now().tzinfo == UTC
    assert clock.now() == utc("2026-10-31T21:37:00")


def test_fixed_clock_rejects_naive_and_going_back() -> None:
    with pytest.raises(ValueError, match="naive"):
        FixedClock(datetime(2026, 10, 31))
    clock = FixedClock(utc("2026-10-31T21:37:00"))
    with pytest.raises(ValueError, match="backwards"):
        clock.advance(timedelta(seconds=-1))


def test_system_clock_is_aware_utc() -> None:
    before = datetime.now(UTC)
    now = SystemClock().now()
    assert now.tzinfo == UTC
    assert before <= now <= datetime.now(UTC)


@pytest.mark.parametrize(
    ("text", "end", "expected"),
    [
        ("2026-09-01", False, date(2026, 9, 1)),
        ("2026-09-01", True, date(2026, 9, 1)),
        ("2026-09", False, date(2026, 9, 1)),
        ("2026-09", True, date(2026, 9, 30)),
        ("2026-12", True, date(2026, 12, 31)),
        ("2028-02", True, date(2028, 2, 29)),
        ("2026-02", True, date(2026, 2, 28)),
    ],
)
def test_parse_calendar(text: str, end: bool, expected: date) -> None:
    assert parse_calendar(text, end=end) == expected


@pytest.mark.parametrize(
    "text",
    [
        "2026-13",
        "2026-00",
        "2026-1",
        "2026-1-01",
        "2026-09-31",
        "20260901",
        "2026-W36-1",
        " 2026-09",
        "2026-09 ",
        "2026-01-01T00:00:00Z",
        "",
        "Sept 2026",
    ],
)
def test_parse_calendar_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="date"):
        parse_calendar(text)


def test_parse_calendar_rejects_full_width_digits() -> None:
    wide = "".join(chr(ord(ch) + 0xFEE0) for ch in "2026-09")
    with pytest.raises(ValueError, match="date"):
        parse_calendar(wide)


@pytest.mark.parametrize("error", [IsADirectoryError, PermissionError, FileNotFoundError])
def test_local_zone_turns_os_errors_into_value_errors(
    monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    # Linux raises IsADirectoryError for ZoneInfo("America"); Windows can raise PermissionError.
    def broken(name: str) -> None:
        raise error(f"/usr/share/zoneinfo/{name}")

    monkeypatch.setattr("memjoin.core.clock.ZoneInfo", broken)
    with pytest.raises(ValueError, match="time zone") as caught:
        local_zone("America")
    assert "zoneinfo" not in str(caught.value)


def test_local_zone_does_not_swallow_other_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> None:
        raise KeyError(name)

    monkeypatch.setattr("memjoin.core.clock.ZoneInfo", broken)
    with pytest.raises(KeyError):
        local_zone("America")


# --- an end date: exclusive, so a month means "through that month" (slice 6 fix 17b) ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-09-15", date(2026, 9, 15)),  # a day: as given (the first day it's no longer true)
        ("2026-09", date(2026, 10, 1)),  # true through 2026-09-30
        ("2026-12", date(2027, 1, 1)),  # across the year
        ("2028-02", date(2028, 3, 1)),  # leap year: through the 29th
        ("2027-06", date(2027, 7, 1)),  # a future month is a planned end, allowed as before
    ],
)
def test_parse_end(text: str, expected: date) -> None:
    assert parse_end(text) == expected


@pytest.mark.parametrize("text", ["2026-13", "2026-09-31", "tomorrow", ""])
def test_parse_end_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="date"):
        parse_end(text)
