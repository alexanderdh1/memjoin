"""Which tool results the `PostToolUse` hook reads, and what it takes from the payload
(`adapters.cli.results`). What a text then shows is `core`'s; `texts` is tested in
`test_hook.py`."""

from typing import Any

import pytest

from memjoin.adapters.cli.results import late, texts, wanted
from memjoin.core.late import MAX_TEXT, document, result

NOTES = "mcp__plugin_acme_notes__list"  # a made-up plugin: memjoin names none
PATH = r"C:\notes\lesson.md"
BODY = "First line\n# Observer\n"


def read(response: object, tool_input: object = None) -> dict[str, Any]:
    args = {"file_path": PATH} if tool_input is None else tool_input
    return {"tool_name": "Read", "tool_input": args, "tool_response": response}


def text(content: object = BODY, **file: object) -> dict[str, Any]:
    """As Claude Code gives a text file to the hook (probe window, 2026-12-21)."""
    return {"type": "text", "file": {"filePath": PATH, "content": content, **file}}


@pytest.mark.parametrize("documents", ["titles", "text"])
def test_a_read_is_wanted_when_documents_are_on(documents: str) -> None:
    assert wanted({"tool_name": "Read"}, documents)
    assert not wanted({"tool_name": "Read"}, "off")


@pytest.mark.parametrize("documents", ["off", "titles", "text"])
def test_an_mcp_result_is_wanted_whatever_the_setting(documents: str) -> None:
    assert wanted({"tool_name": NOTES}, documents)
    assert not wanted({"tool_name": "mcp__memjoin__recall"}, documents)


@pytest.mark.parametrize(
    "tool", ["ReadMcpResourceTool", "NotebookRead", "read", "Reads", "Grep", "", None, 7, ["Read"]]
)
def test_no_other_tool_is_wanted(tool: object) -> None:
    assert not wanted({"tool_name": tool}, "text")
    assert not wanted({}, "text")


@pytest.mark.parametrize("tool", ["Read", NOTES])
def test_a_subagents_call_is_never_wanted(tool: str) -> None:
    assert not wanted({"tool_name": tool, "agent_id": "a1"}, "text")
    assert wanted({"tool_name": tool, "agent_id": ""}, "text")
    assert wanted({"tool_name": tool, "agent_id": None}, "text")


@pytest.mark.parametrize("documents", ["titles", "text"])
def test_a_text_file_is_a_document(documents: str) -> None:
    expected = document(PATH, BODY, documents)
    assert expected is not None
    assert "First line" in expected.titles
    assert late(read(text()), documents) == expected
    assert late(read(text(startLine=1, numLines=2, totalLines=90)), documents) == expected


@pytest.mark.parametrize("start", [None, 0, 1])
def test_the_first_page_however_it_is_told(start: object) -> None:
    assert late(read(text(startLine=start)), "text") == document(PATH, BODY, "text")


def test_a_later_page_is_told_apart() -> None:
    expected = document(PATH, BODY, "text", first=False)
    assert late(read(text(startLine=40)), "text") == expected
    assert expected != document(PATH, BODY, "text")


@pytest.mark.parametrize(
    "response",
    [
        {"type": "pdf", "file": {"filePath": PATH, "content": BODY, "base64": "QQ=="}},
        {"type": "image", "file": {"base64": "QQ=="}},
        {"type": "notebook", "file": {"cells": []}},
        BODY,
        [{"type": "text", "text": BODY}],
        None,
        {"type": "text"},
        {"type": "text", "file": BODY},
        text(7),
    ],
)
def test_without_the_files_text_its_name_counts(response: object) -> None:
    assert late(read(response), "text") == document(PATH, None, "text")


@pytest.mark.parametrize("tool_input", [{}, "x", ["file_path"], {"file_path": 7}])
def test_without_a_path_there_is_no_document(tool_input: object) -> None:
    assert late(read(text(), tool_input), "text") is None
    assert late({"tool_name": "Read", "tool_response": text()}, "text") is None


def test_an_mcp_result_is_its_whole_text() -> None:
    blocks = [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    for documents in ("off", "text"):
        found = late({"tool_name": NOTES, "tool_response": blocks}, documents)
        assert found is not None
        assert found.text.split("\n") == ["one", "two"]
        assert found == result(found.text)
    assert late({"tool_name": NOTES, "tool_response": " \n"}, "off") is None
    assert late({"tool_name": NOTES}, "off") is None


# --- blocks of a result that are no text (the shapes of the MCP specification and the API) ---

SAID = {"type": "text", "text": "Week 3: CQRS hand-in"}
DATA = "iVBORw0KGgo" * 12_000  # a picture in base64, longer than any text that counts


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image", "data": DATA, "mimeType": "image/png"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": DATA}},
        {"type": "document", "source": {"type": "base64", "media_type": "a/pdf", "data": DATA}},
        {"type": "audio", "data": DATA, "mimeType": "audio/wav"},
        {"type": "resource", "resource": {"uri": "file:///a.png", "blob": DATA}},
    ],
)
def test_a_picture_or_sound_is_no_text(block: dict[str, Any]) -> None:
    assert len(DATA) > MAX_TEXT
    assert texts([SAID, block]) == texts([block, SAID]) == SAID["text"]


def test_of_an_embedded_file_its_text_counts() -> None:
    file = {"uri": "file:///notes/observer.md", "mimeType": "text/markdown", "text": "# Facade"}
    assert texts([SAID, {"type": "resource", "resource": file}]) == f"{SAID['text']}\n# Facade"


def test_of_a_link_to_a_file_its_names_count() -> None:
    link = {
        "type": "resource_link",
        "uri": "file:///notes/observer.md",
        "name": "facade.md",
        "title": "Facade",
        "description": "the pattern",
        "mimeType": "text/markdown",
    }
    assert texts([link]) == "facade.md\nFacade\nthe pattern"
    assert texts([{"type": "resource_link", "uri": "file:///a", "name": "a"}]) == "a"


@pytest.mark.parametrize(
    "record",
    [
        {"type": "image", "title": "CQRS diagram", "source": "slides"},
        {"type": "audio", "title": "CQRS lecture"},
        {"type": "resource", "resource": {"title": "CQRS diagram"}},
        {"type": "resource", "title": "CQRS diagram"},
        {"type": "resource_link", "title": "CQRS diagram"},
    ],
)
def test_a_tools_own_record_of_such_a_type_is_read(record: dict[str, Any]) -> None:
    found = texts([record])
    assert found is not None
    assert "CQRS" in found


@pytest.mark.parametrize("before", ["", "\n", "  \r\n\t", "\ufeff", "\n\ufeff "])
def test_json_after_blanks_is_read_by_its_values(before: str) -> None:
    answer = before + '{"status": "open", "title": "Week 3\\nCQRS hand-in"}\n'
    assert texts(answer) == "open\nWeek 3\nCQRS hand-in"
    assert texts([{"type": "text", "text": before + '["a", "b"]'}]) == "a\nb"
