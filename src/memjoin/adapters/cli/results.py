"""The tool results the `PostToolUse` hook reads, in the main conversation: those of every MCP
tool but memjoin's own, and the files Claude reads when `[memory] documents` is on. It names
no plugin and reads no plugin's format (owner, 2026-12-21): what counts is the text, whichever
tool gave it. Here only the payload's shape is known; what of a text counts is `core.late`'s
rule, what it shows `core.push.named_push`'s."""

import json
import re
from collections.abc import Mapping
from typing import Any

from memjoin.core.late import MAX_TEXT, Late, document, result

READ = "Read"  # Claude Code's own tool for files, the plugin's second `PostToolUse` matcher
# The first one (a test holds each pair equal): an MCP tool that is not of
# memjoin's own server, as the plugin names it or as set up by hand. Only syntax that Claude
# Code's JavaScript pattern and Python's `re` read alike.
MCP_TOOLS = r"^mcp__(?!plugin_memjoin_memjoin__|memjoin__)"
_MCP_TOOL = re.compile(MCP_TOOLS)


def wanted(payload: Mapping[str, Any], documents: str) -> bool:
    """A result this hook reads, told from the payload and the `documents` setting alone, so
    that nothing is opened for any other. Not a subagent's (`agent_id`): the records would
    land in the subagent's context and be held as shown to the user's."""
    tool = payload.get("tool_name")
    if not isinstance(tool, str) or payload.get("agent_id"):
        return False
    return documents != "off" if tool == READ else _MCP_TOOL.search(tool) is not None


def late(payload: Mapping[str, Any], documents: str) -> Late | None:
    """The text of a wanted result; None when there is nothing to read in it."""
    response = payload.get("tool_response")
    if payload.get("tool_name") != READ:
        return result(texts(response))
    path = _mapping(payload.get("tool_input")).get("file_path")
    answer = _mapping(response)
    # A PDF, an image or a notebook has another type and no plain text: its name counts.
    file = _mapping(answer.get("file")) if answer.get("type") == "text" else {}
    first = file.get("startLine") in (None, 0, 1)
    return document(path, file.get("content"), documents, first=first)


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def texts(response: object) -> str | None:
    """Every string in a tool's response, one per line; None when they hold more than
    `MAX_TEXT` characters. A string that is JSON (an object or a list) is read as its values:
    many tools answer with JSON as text, the MCP SDK wraps a plain answer as `{"result": …}`,
    and read raw its line ends are the letters `\\n` and its keys are words. Of a content
    block only what is text counts (`_told`)."""
    found: list[str] = []
    size = 0
    stack: list[tuple[object, bool]] = [(response, False)]  # (item, from inside a JSON string)
    while stack:
        item, inner = stack.pop()
        if isinstance(item, str):
            if not inner:
                size += len(item)
                if size > MAX_TEXT:
                    return None
            parsed = _json(item)
            if parsed is None:
                found.append(item)
            else:
                stack.append((parsed, True))
        elif isinstance(item, dict):
            stack.extend((value, inner) for value in reversed(_told(item)))
        elif isinstance(item, list):
            stack.extend((value, inner) for value in reversed(item))
    return "\n".join(found)


def _told(item: Mapping[str, Any]) -> list[object]:
    """The values that say something: all of a tool's own record, but of a content block not
    what describes or holds the data. A picture's base64 would make a short answer too long,
    and its `type` would name a concept "image" in every result with one. The shapes are the
    MCP specification's (`data`, `uri`) and the Claude API's (`source`); a record that only
    has such a `type` is no block."""
    match item:
        case {"type": "text", "text": _}:
            return [value for key, value in item.items() if key != "type"]
        case {"type": "image" | "audio", "data": str(), "mimeType": _}:
            return []
        case {"type": "image" | "document", "source": {"type": "base64"}}:
            return []
        case {"type": "resource", "resource": {"uri": _} as file}:
            return [file.get("text")]
        case {"type": "resource_link", "uri": _}:
            return [item.get(key) for key in ("name", "title", "description")]
    return list(item.values())


def _json(text: str) -> dict[str, Any] | list[Any] | None:
    """`text` parsed, when it is a JSON object or list, after blanks or a BOM too."""
    text = text.lstrip("\ufeff \t\r\n")
    if not text.startswith(("{", "[")):
        return None
    try:
        value = json.loads(text)
    except ValueError, RecursionError:
        return None
    return value if isinstance(value, dict | list) else None
