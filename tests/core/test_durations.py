"""Durations in the marker line (`task+ … 45m`, `wait 20m`; design chunk 8)."""

import pytest

from memjoin.core.durations import MAX_MINUTES, format_duration, parse_duration


@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("1m", 1),
        ("20m", 20),
        ("59m", 59),
        ("90m", 90),
        ("2h", 120),
        ("1h30m", 90),
        ("1h1m", 61),
        ("1h59m", 119),
        ("23h59m", 1439),
        ("24h", 1440),
        ("1440m", 1440),
    ],
)
def test_parse(text: str, minutes: int) -> None:
    assert parse_duration(text) == minutes


@pytest.mark.parametrize(
    "text",
    [
        "",
        "0m",  # below a minute
        "0h",
        "24h1m",  # above a day
        "1441m",
        "25h",
        "1h 30m",  # one token
        "1.5h",
        "30",  # a unit is required
        "30s",
        "30M",
        "1H",
        "h",
        "m",
        "1h60m",  # minutes after hours stay below 60
        "1h0m",  # not canonical: `1h`
        "05m",  # no leading zeros
        "01h",
        " 5m",
        "5m ",
        "-5m",
        "+5m",
        "5m5m",
        "30m1h",
        chr(0xFF11) + "m",  # a full-width digit
        "99999999999999999999m",
        "1h100m",
        "99h",
        "2h60m",
        "10000m",
        "5m" + chr(10),
        "0h30m",
    ],
)
def test_parse_refuses(text: str) -> None:
    with pytest.raises(ValueError, match="duration"):
        parse_duration(text)


@pytest.mark.parametrize(
    ("minutes", "text"),
    [
        (1, "1m"),
        (45, "45m"),
        (60, "1h"),
        (90, "1h30m"),
        (120, "2h"),
        (1439, "23h59m"),
        (1440, "24h"),
    ],
)
def test_format_round_trips(minutes: int, text: str) -> None:
    assert format_duration(minutes) == text
    assert parse_duration(text) == minutes


@pytest.mark.parametrize("minutes", [0, -1, 1441])
def test_format_refuses_out_of_range(minutes: int) -> None:
    with pytest.raises(ValueError, match="duration"):
        format_duration(minutes)


def test_the_limit_is_a_day() -> None:
    assert MAX_MINUTES == 24 * 60
