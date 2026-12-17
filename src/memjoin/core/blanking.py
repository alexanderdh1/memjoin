"""Blank transcript-copy lines for `forget` (design chunk 10, step 1; chunk 2).

A blanked line's whole content becomes `{"type":"forgotten"}`: valid JSON, so every reader
skips it as an unknown type, and the line count stays (`read_upto` and `s41#12` count lines).
Lines are split on `\\n` only (as the copy writes them), on bytes, so every other line stays
byte-identical, including `\\r\\n` endings, other separators inside JSON strings and bytes that
aren't UTF-8. A line is chosen by its 0-based number or by Claude Code's own entry `uuid` (the
same entry reappears at other numbers after a resume under a new session id, or an import).
"""

import contextlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Collection
from pathlib import Path

BLANK = '{"type":"forgotten"}'
_BLANK = BLANK.encode()
_UUID_VALUE = re.compile(rb'"uuid"\s*:\s*"([^"\\]{1,64})"')
RETRIES = 3
RETRY_S = 0.1


def blank_text(
    data: bytes, *, lines: Collection[int] = (), uuids: Collection[str] = ()
) -> tuple[bytes, tuple[int, ...]]:
    """The data with those lines blanked, and the numbers of the lines that changed. A line
    is parsed only when one scan finds a forgotten uuid in it as a `"uuid": "…"` value (up to
    64 characters, no escapes: Claude Code's are plain 36-character ones), then the entry's
    own top-level uuid decides (wave 2, A1.9: every line was tested against every uuid)."""
    wanted = set(lines)
    encoded = frozenset(u.encode() for u in uuids)
    parts = data.split(b"\n")  # the last part: a partial line, or b"" after a final newline
    changed = []
    for index, part in enumerate(parts):
        if index == len(parts) - 1 and not part:
            break
        crlf = part.endswith(b"\r")
        body = part[:-1] if crlf else part
        if body == _BLANK:
            continue
        if index in wanted or (
            encoded
            and any(m[1] in encoded for m in _UUID_VALUE.finditer(body))
            and _entry_uuid(body) in uuids
        ):  # parse only a line that names one of the uuids
            parts[index] = _BLANK + (b"\r" if crlf else b"")
            changed.append(index)
    return b"\n".join(parts), tuple(changed)


def _entry_uuid(body: bytes) -> str | None:
    try:
        entry = json.loads(body)
    except ValueError, RecursionError:
        return None
    value = entry.get("uuid") if isinstance(entry, dict) else None
    return value if isinstance(value, str) else None


def blank_lines(
    path: Path, *, lines: Collection[int] = (), uuids: Collection[str] = ()
) -> tuple[int, ...]:
    """Blank lines of a file in place, atomically (temp file in the same folder, fsync, rename;
    the original's mode kept). A file another process holds is retried, then the error is
    raised and the original is left as it was."""
    data = path.read_bytes()
    out, changed = blank_text(data, lines=lines, uuids=uuids)
    if not changed:
        return ()
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(out)
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(OSError):
            shutil.copymode(path, tmp)
        for attempt in range(RETRIES):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                if attempt == RETRIES - 1:
                    raise
                time.sleep(RETRY_S)
    finally:
        tmp.unlink(missing_ok=True)
    return changed
