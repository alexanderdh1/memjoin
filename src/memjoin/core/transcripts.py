"""Transcript copies with `<private>` redacted (design chunk 2, "Transcript copies").

Rules:
- Every `<private>…</private>` span in any string, JSON keys included, becomes `<private/>`.
  Nested tags are counted, so the outer span stays hidden. Keys that clash after redaction
  get a `#2`, `#3` suffix instead of overwriting each other.
- An unclosed `<private>` hides the rest of its own string and nothing else (owner,
  2026-11-09): a file that merely mentions the tag must not blank the session after it. The
  accepted cost: a span opened in one message or text block and closed in a later one leaves
  the later text saved, with its `</private>` as plain text.
- Raw text never reaches the data dir, not even in a temporary file: lines are redacted in
  memory, then written to a temp file that replaces the copy atomically.
- A copy is never replaced by a missing source or one with fewer complete lines (Claude
  Code's 30-day cleanup). The same line count replaces it.
- A last line without a newline is kept only if it parses as a JSON object; otherwise the
  writer is mid-line, and the line arrives with the next copy.
- File errors propagate; the hook adapter fails open. `Sessions.mark_copied` is called only
  after a "copied" result.
"""

import json
import os
import re
import tempfile
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from memjoin.core.blanking import blank_text

PRIVATE = "<private/>"
_TAG = re.compile(r"<(/?)private>", re.IGNORECASE)
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
# The closing tag repeats the opening one's id (older Claude Code versions: a bare tag), so a
# closing tag inside the pasted text doesn't end it.
PASTED = re.compile(
    r"<pasted_content\b([^>]*)>(?:(.*?)</pasted_content\1>|(.*?)(?:</pasted_content>|\Z))",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class CopyResult:
    status: Literal["copied", "missing", "shorter"]
    lines: int


def redact(text: str) -> str:
    """One string: closed spans become `<private/>`, an unclosed tag hides the rest of it."""
    out: list[str] = []
    pos = depth = 0  # depth: open <private> tags; nested tags are counted
    for tag in _TAG.finditer(text):
        closing = tag[1] == "/"
        if depth == 0:
            if closing:
                continue  # a stray closing tag stays as text
            out += [text[pos : tag.start()], PRIVATE]
            depth = 1
        else:
            depth += -1 if closing else 1
            if depth == 0:
                pos = tag.end()
    if depth == 0:
        out.append(text[pos:])
    return "".join(out)


def redact_part(text: str) -> str:
    """`redact` for a part cut out of a longer text, which may start inside a span: closing
    tags with no opener before them hide what comes before them. A part that lies wholly
    inside a span holds no tag, so nothing tells."""
    depth = lowest = 0
    for tag in _TAG.finditer(text):
        depth += -1 if tag[1] else 1
        lowest = min(lowest, depth)
    return redact("<private>" * -lowest + text)


# Claude Code's raw API request payloads: nothing in memjoin reads them, and a fork's carry
# its parent's text without a uuid, so a forget couldn't reach them (owner, 2026-11-13, A2.R3).
# Each is kept as this one line, so line numbers stay.
BLOB = "api-request-blob"
BLOB_LINE = json.dumps({"type": BLOB})


def redact_line(line: str) -> str:
    """One transcript line: JSON is redacted string by string, anything else as text. A line
    nested too deep to parse or walk is text too (wave 2, A2.6: one such line made every
    copy of its session fail). An API request payload becomes `BLOB_LINE`."""
    try:
        entry = json.loads(line)
        if isinstance(entry, dict) and entry.get("type") == BLOB:
            return BLOB_LINE
        return json.dumps(_walk(entry), ensure_ascii=False)
    except ValueError, RecursionError:
        return redact(line)


PAYLOADS_STRIPPED = Path("logs") / "payloads-stripped"  # in the data dir: the one-off ran


def strip_old_copies(transcripts: Path) -> int:
    """Strip the payloads from every copy made before they were dropped: the one-off run of
    the daily housekeeping (owner, 2026-11-13, A2.R3). The caller holds the transcripts lock.
    The lines changed in all."""
    if not transcripts.is_dir():
        return 0
    return sum(
        strip_blobs(p)
        for p in sorted(transcripts.glob("*.jsonl"))
        if p.is_file() and not p.is_symlink()
    )


def strip_blobs(path: Path) -> int:
    """Rewrite a copy made before blobs were dropped: each payload line becomes `BLOB_LINE`,
    atomically, the line count kept; the number of lines changed."""
    data = path.read_bytes()
    if BLOB.encode() not in data:
        return 0
    parts = data.split(b"\n")
    changed = 0
    for index, part in enumerate(parts):
        crlf = part.endswith(b"\r")
        body = part[:-1] if crlf else part
        if BLOB.encode() not in body or body == BLOB_LINE.encode():
            continue
        try:
            entry = json.loads(body)
        except ValueError, RecursionError:
            continue
        if isinstance(entry, dict) and entry.get("type") == BLOB:
            parts[index] = BLOB_LINE.encode() + (b"\r" if crlf else b"")
            changed += 1
    if changed:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(b"\n".join(parts))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return changed


def _walk(value: object) -> object:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [_walk(item) for item in value]
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for key, item in value.items():
            name = base = redact(str(key))
            n = 1
            while name in result:  # redacted keys may clash; never drop a value
                n += 1
                name = f"{base}#{n}"
            result[name] = _walk(item)
        return result
    return value


# Held by every copy and by `forget` while it blanks (relative to the data dir).
TRANSCRIPT_LOCK = Path("locks") / "transcripts"


def copy_path(dest_dir: Path, ext_id: str) -> Path:
    """Where a session's copy lives; an id that isn't a safe file name raises ValueError."""
    if not _ID.fullmatch(ext_id):
        raise ValueError(f"not a usable session id for a file name: {ext_id!r}")
    return dest_dir / f"{ext_id}.jsonl"


def copy_transcript(
    src: Path,
    dest_dir: Path,
    ext_id: str,
    *,
    blank: Collection[int] = (),
    blank_uuids: Collection[str] = (),
) -> CopyResult:
    """Copy `src` to `dest_dir/<ext_id>.jsonl`, redacted. See the module rules. Lines
    `forget` blanked (`blank`, by number) and forgotten entries (`blank_uuids`, Claude
    Code's own entry uuid, wherever it appears) are blanked again in every copy."""
    dest = copy_path(dest_dir, ext_id)
    try:
        raw = src.read_bytes()
    except FileNotFoundError:
        return CopyResult("missing", 0)
    lines = _complete_lines(raw.decode("utf-8", errors="replace"))
    if dest.exists() and len(lines) < dest.read_bytes().count(b"\n"):
        return CopyResult("shorter", len(lines))
    redacted = "".join(redact_line(line) + "\n" for line in lines)
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Lone surrogates (they occur in tool output) are replaced, so the copy never fails on them.
    data = redacted.encode("utf-8", errors="replace")
    if blank or blank_uuids:
        data, _ = blank_text(data, lines=blank, uuids=blank_uuids)
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=f".{ext_id}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        tmp.replace(dest)  # atomic
    finally:
        tmp.unlink(missing_ok=True)
    return CopyResult("copied", len(lines))


def _complete_lines(text: str) -> list[str]:
    *complete, tail = text.split("\n")
    lines = [line.removesuffix("\r") for line in complete]
    if tail.strip():
        try:
            if isinstance(json.loads(tail), dict):
                lines.append(tail)
        except ValueError, RecursionError:
            pass
    return lines
