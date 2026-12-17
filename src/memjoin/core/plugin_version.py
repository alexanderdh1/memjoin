"""Which plugin version last started a session, so `memjoin doctor` can compare it to the code.

The code and the plugin are updated separately. The `SessionStart` hook passes the plugin's
version as an argument; it is kept in a small file in the data dir. Only the version's digits
are ever stored, and the file is read with a cap, since doctor must not trust its size.
"""

import os
import re
from pathlib import Path

from memjoin.core.paths import PLUGIN_VERSION

_VERSION = re.compile(r"[0-9]{1,6}(?:\.[0-9]{1,6}){2}")
_LONGEST = 20  # three numbers of six digits and two dots


def is_version(text: str) -> bool:
    return _VERSION.fullmatch(text) is not None


def _capped(path: Path) -> bytes:
    with path.open("rb") as handle:
        return handle.read(_LONGEST + 1)


def record(home: Path, version: str) -> None:
    """Keep `version`, replacing the file in one step so a reader never sees half of it."""
    path = home / PLUGIN_VERSION
    path.parent.mkdir(parents=True, exist_ok=True)
    data = version.encode("ascii")
    try:
        if _capped(path) == data:
            return
    except FileNotFoundError:
        pass
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read(home: Path) -> str | None:
    """The recorded version, None if there is none. `ValueError` (never quoting the file) if
    it doesn't hold one; `OSError` if it can't be read."""
    try:
        data = _capped(home / PLUGIN_VERSION)
    except FileNotFoundError:
        return None
    text = data.decode("ascii", errors="replace")
    if not is_version(text):
        raise ValueError("the plugin version file is damaged")
    return text
