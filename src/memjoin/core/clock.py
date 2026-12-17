"""Time: UTC instants for storage, local calendar dates for world time (design: Conventions).

Instants are stored as `YYYY-MM-DDTHH:MM:SSZ` (UTC, whole seconds). Calendar meaning ("until
Friday", `valid_from`) is a local date in the OS time zone, or the configured `time.zone`.
"""

import re
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_INSTANT_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# ASCII digits only: strptime would also accept other Unicode digits and padding spaces.
_INSTANT_SHAPE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", re.ASCII)


class Clock(Protocol):
    def now(self) -> datetime:
        """The current instant, timezone-aware, in UTC."""
        ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class FixedClock:
    """A clock that stands still until moved forward; for tests and replays."""

    def __init__(self, at: datetime) -> None:
        self._at = _to_utc(at)

    def now(self) -> datetime:
        return self._at

    def advance(self, delta: timedelta) -> None:
        if delta < timedelta(0):
            raise ValueError("a clock can't move backwards")
        self._at += delta


def format_instant(instant: datetime) -> str:
    """UTC text form; sub-second parts are truncated, not rounded."""
    return _to_utc(instant).strftime(_INSTANT_FORMAT)


def parse_instant(text: str) -> datetime:
    """Inverse of `format_instant`; accepts only its exact form."""
    if not _INSTANT_SHAPE.fullmatch(text):
        raise ValueError(f"not an instant of the form YYYY-MM-DDTHH:MM:SSZ: {text!r}")
    return datetime.strptime(text, _INSTANT_FORMAT).replace(tzinfo=UTC)


def local_zone(name: str) -> tzinfo:
    """The named IANA zone (config `time.zone`). A name that hits a folder or an unreadable
    file (`America` on Linux, a locked file on Windows) raises `OSError`: unknown too."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ValueError(f"unknown time zone: {name!r}") from exc


def local_date(instant: datetime, zone: tzinfo | None = None) -> date:
    """The calendar date at `instant` in `zone`; None = the OS zone's rules at that instant.

    None is not the same as today's offset: an instant in the other DST season gets its own.
    """
    return _to_utc(instant).astimezone(zone).date()


def _to_utc(instant: datetime) -> datetime:
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("naive datetime: instants must carry a time zone")
    return instant.astimezone(UTC)


_CALENDAR = re.compile(r"([0-9]{4})-([0-9]{2})(?:-([0-9]{2}))?", re.ASCII)


def parse_calendar(text: str, *, end: bool = False) -> date:
    """A local calendar date: `YYYY-MM-DD`, or `YYYY-MM` as the month's first day (or its
    last day with `end=True`, for expected ends). Nothing else is accepted."""
    match = _CALENDAR.fullmatch(text)
    if match is None:
        raise ValueError(f"not a date of the form YYYY-MM-DD or YYYY-MM: {text!r}")
    year, month = int(match[1]), int(match[2])
    try:
        if match[3] is not None:
            return date(year, month, int(match[3]))
        first = date(year, month, 1)
    except ValueError as exc:
        raise ValueError(f"not a calendar date: {text!r}") from exc
    if not end:
        return first
    next_month = date(year + month // 12, month % 12 + 1, 1)
    return next_month - timedelta(days=1)


def parse_end(text: str) -> date:
    """An end date, stored exclusive (the first day it's no longer true): `YYYY-MM-DD` as
    given, `YYYY-MM` as the next month's first day, so the fact holds through that month
    (owner, 2026-11-07; slice 6 fix 17b)."""
    if len(text) == len("YYYY-MM-DD"):
        return parse_calendar(text)
    return parse_calendar(text, end=True) + timedelta(days=1)
