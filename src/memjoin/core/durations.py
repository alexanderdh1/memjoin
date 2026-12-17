"""Durations in the marker line (design chunk 8): `20m`, `2h`, `1h30m`, from 1 min to 24 h.

One canonical form per value is accepted, plus whole minutes of any size (`90m`): hours
without leading zeros, minutes after hours from 1 to 59, ASCII digits, lowercase units, no
spaces or signs. Anything else is refused, never guessed (a marker it can't read is ignored).
"""

import re

MAX_MINUTES = 24 * 60
_DURATION = re.compile(r"(?:([1-9][0-9]?)h)?(?:([1-9][0-9]{0,3})m)?", re.ASCII)


def parse_duration(text: str) -> int:
    """Whole minutes."""
    match = _DURATION.fullmatch(text)
    if match is None or (match[1] is None and match[2] is None):
        raise ValueError(f"not a duration like 20m, 2h or 1h30m: {text!r}")
    hours = int(match[1]) if match[1] else 0
    minutes = int(match[2]) if match[2] else 0
    if hours and minutes >= 60:
        raise ValueError(f"a duration's minutes after hours stay below 60: {text!r}")
    total = hours * 60 + minutes
    if not 1 <= total <= MAX_MINUTES:
        raise ValueError(f"a duration is 1 min to 24 h: {text!r}")
    return total


def format_duration(minutes: int) -> str:
    """The canonical form: `45m`, `2h`, `1h30m`."""
    if not 1 <= minutes <= MAX_MINUTES:
        raise ValueError(f"a duration is 1 to {MAX_MINUTES} minutes, got {minutes}")
    hours, rest = divmod(minutes, 60)
    return (f"{hours}h" if hours else "") + (f"{rest}m" if rest else "")
