"""Claude Code transcript lines for golden sessions (docs/plans/eval-0.md), exactly the shape
the transcript reader keeps: typed human prompts (`origin.kind = human`) and assistant `text`
blocks with a real model. One JSON object per line, UTF-8, LF, a final newline."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from memjoin.core.clock import format_instant

MODEL = "claude-sonnet-5-5"


def user_line(text: str, at: datetime, cwd: str, session_id: str) -> dict[str, Any]:
    return {
        "type": "user",
        "promptSource": "typed",
        "origin": {"kind": "human"},
        "message": {"role": "user", "content": text},
        "timestamp": format_instant(at),
        "cwd": cwd,
        "sessionId": session_id,
    }


def assistant_line(text: str, at: datetime, cwd: str, session_id: str) -> dict[str, Any]:
    return {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": text}],
        },
        "timestamp": format_instant(at),
        "cwd": cwd,
        "sessionId": session_id,
    }


def write_transcript(path: Path, lines: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
    path.write_bytes(text.encode("utf-8"))
