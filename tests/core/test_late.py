"""What of a text that reaches Claude after its look-up counts, and by which limits
(`core.late`; plan 0017, 9.7)."""

import pytest

from memjoin.core.late import (
    HEAD_LINES,
    LINE_WORDS,
    MAX_RESULT,
    MAX_TEXT,
    MOST_DOCUMENT,
    OFTEN,
    Late,
    document,
    result,
)
from memjoin.core.push import MAX_NAMED

NOTES = r"C:\notes\design-cqrs.md"
BODY = "# Observer\n\nbody line\n## Second\n"


def titles(content: object, *, first: bool = True) -> list[str]:
    """The title lines of a document read under the made-up name `n`."""
    late = document("n.md", content, "titles", first=first)
    assert late is not None
    name, *rest = late.titles.split("\n")
    assert name == "n"
    return rest


# --- a tool's result ---


def test_a_result_counts_whole_with_the_listing_rule() -> None:
    assert result("CQRS hand-in\nopen") == Late(
        "tool:result",
        "CQRS hand-in\nopen",
        titles="",
        over=MAX_NAMED,
        most=None,
        notes=True,
        line_words=LINE_WORDS,
        often=None,
    )


def test_of_a_long_result_the_first_lines_count() -> None:
    """A page has its title there; a help text says everything somewhere."""
    line = "a line of the page\n"
    whole = line * (MAX_RESULT // len(line))
    whole += "x" * (MAX_RESULT - len(whole))
    late = result(whole)
    assert late is not None
    assert late.text == whole
    late = result("# CQRS\n\n" + whole)
    assert late is not None
    assert late.text.splitlines() == ["# CQRS"] + ["a line of the page"] * (HEAD_LINES - 1)


def test_one_endless_line_is_cut_at_a_blank() -> None:
    late = result("CQRS " + "word " * MAX_RESULT)
    assert late is not None
    assert len(late.text) <= MAX_RESULT
    assert set(late.text.split()) == {"CQRS", "word"}
    assert result("x" * (MAX_RESULT + 1)) is None


def test_a_long_result_is_redacted_before_it_is_cut() -> None:
    late = result("still about CQRS\n" + "x\n" * MAX_RESULT + "</private>\nThe open part")
    assert late is not None
    assert "CQRS" not in late.text
    late = result("open\n<private>\nCQRS\n" + "x\n" * MAX_RESULT + "</private>")
    assert late is not None
    assert late.text.strip() == "open"


@pytest.mark.parametrize("text", [None, "", "  \n\t "])
def test_an_empty_result_is_nothing(text: str | None) -> None:
    assert result(text) is None


def test_a_result_that_starts_inside_a_private_span() -> None:
    """A page of a notes tool, as a later page of a document is read."""
    late = result("still about CQRS\n</private>\nThe open part")
    assert late is not None
    assert "CQRS" not in late.text
    assert "The open part" in late.text
    assert result("only this</private>") is None


# --- a document: which files, which text ---


def test_a_document_read_whole() -> None:
    assert document(NOTES, BODY, "text") == Late(
        "tool:document",
        "design-cqrs\n" + BODY,
        titles="design-cqrs\n# Observer\n## Second",
        over=None,
        most=MOST_DOCUMENT,
        notes=False,
    )


def test_a_document_read_by_its_titles() -> None:
    late = document(NOTES, BODY, "titles")
    assert late is not None
    assert late.titles == "design-cqrs\n# Observer\n## Second"
    assert late.text == "design-cqrs\n" + BODY  # for the names it says often
    assert (late.often, late.line_words) == (OFTEN, None)
    assert (late.source, late.over, late.most, late.notes) == ("tool:document", None, 5, False)


@pytest.mark.parametrize("mode", ["off", "", "Text", "everything"])
def test_any_other_mode_reads_nothing(mode: str) -> None:
    assert document(NOTES, BODY, mode) is None


@pytest.mark.parametrize(
    "ending",
    [
        "md",
        "markdown",
        "txt",
        "rst",
        "adoc",
        "org",
        "tex",
        "html",
        "htm",
        "pdf",
        "ipynb",
        "MD",
        "Txt",
    ],
)
def test_the_endings_that_are_documents(ending: str) -> None:
    for path in (f"notes.{ending}", f"/home/u/a.b/notes.{ending}", f"C:\\a.py\\notes.{ending}"):
        late = document(path, None, "text")
        assert late is not None, path
        assert late.text == late.titles == "notes"


@pytest.mark.parametrize(
    "path",
    [
        "main.py",
        "data.json",
        "Program.cs",
        "README",
        "notes.md.bak",
        "C:\\a.md\\file",
        "/home/u/a.md/",
        "C:\\notes.md\\",
        "",
        ".md",
        "/home/u/.txt",
        " .md",
        "notes.",
    ],
)
def test_other_files_are_never_read(path: str) -> None:
    assert document(path, BODY, "text") is None


@pytest.mark.parametrize("path", [None, 7, ["notes.md"], {"a": "notes.md"}])
def test_a_path_that_is_no_text(path: object) -> None:
    assert document(path, BODY, "text") is None


@pytest.mark.parametrize("content", [None, 7, ["# Observer"], {"text": "# Observer"}, ""])
def test_without_text_the_name_counts(content: object) -> None:
    late = document("cqrs-notes.md", content, "text")
    assert late is not None
    assert late.text.strip() == late.titles == "cqrs-notes"


@pytest.mark.parametrize("ending", ["html", "htm", "pdf", "ipynb", "HTML"])
def test_markup_counts_by_its_name_only(ending: str) -> None:
    late = document(f"cqrs.{ending}", '<!DOCTYPE html>\n# x\n<p class="a">', "text")
    assert late is not None
    assert late.text == late.titles == "cqrs"
    assert document(f"cqrs.{ending}", "x" * (MAX_TEXT + 1), "text") == late


def test_the_limit_on_the_length() -> None:
    late = document("n.md", "é" * MAX_TEXT, "text")
    assert late is not None
    assert late.text == "n\n" + "é" * MAX_TEXT
    assert document("n.md", "é" * (MAX_TEXT + 1), "text") is None
    assert document("n.md", "é" * (MAX_TEXT + 1), "titles") is None


# --- a document's titles ---


def test_what_is_a_heading() -> None:
    lines = [
        "intro",
        "# A",
        "###### F",
        "   ## C",
        "#\ttab",
        "#tag",
        "####### G",
        "    # code",
        "#",
        "text after a lone mark",
        "a # b",
    ]
    assert titles("\n".join(lines)) == ["intro", "# A", "###### F", "## C", "#\ttab"]


def test_the_first_line_counts_once() -> None:
    assert titles("\n \nIntro to it\nmore\n# A") == ["Intro to it", "# A"]
    assert titles("\n# A\nIntro\n# B") == ["# A", "# B"]


def test_windows_line_ends_and_a_byte_order_mark() -> None:
    assert titles("\ufeff# A\r\n\r\ntext\r\n#\r\nnot a title\r\n## B\r\n") == ["# A", "## B"]


def test_a_later_page_has_no_first_line() -> None:
    assert titles("compare with the observer pattern\n# B", first=False) == ["# B"]
    late = document("n.md", "compare with observer", "text", first=False)
    assert late is not None
    assert (late.text, late.titles) == ("n\ncompare with observer", "n")


@pytest.mark.parametrize(
    ("opening", "closing"), [("```", "```"), ("```sh", "````"), ("~~~", "~~~"), ("   ```", "  ```")]
)
def test_a_comment_in_a_code_fence_is_no_title(opening: str, closing: str) -> None:
    text = f"# A\n{opening}\n# install it\n{closing}\n# B"
    assert titles(text) == ["# A", "# B"]


def test_what_closes_a_fence() -> None:
    assert titles("# A\n````\n```\n# no\n~~~~\n# no\n````\n# B") == ["# A", "# B"]
    assert titles("# A\n```\n# no\n```sh\n# no\n```\n# B") == ["# A", "# B"]
    assert titles("# A\n```code``` in a line\n# B") == ["# A", "# B"]
    assert titles("# A\n```\n# never closed") == ["# A"]


def test_a_fence_is_no_first_line() -> None:
    assert titles("```\ncode\n```\ntext\n# B") == ["# B"]


def test_private_text_goes_before_the_titles_are_cut_out() -> None:
    text = "<private>\n# CQRS\n</private>\n# Observer\nbody"
    for mode in ("titles", "text"):
        late = document("n.md", text, mode)
        assert late is not None
        assert "CQRS" not in late.text + late.titles
        assert "private" not in late.text + late.titles
        assert late.titles == "n\n# Observer"


def test_a_private_span_inside_a_line_breaks_it() -> None:
    late = document("n.md", "unit <private>x</private> testing", "text")
    assert late is not None
    assert late.text == "n\nunit \n testing"


def test_an_unclosed_private_tag_hides_the_rest() -> None:
    assert titles("# A\n<private>\n# B") == ["# A"]


@pytest.mark.parametrize("mode", ["titles", "text"])
def test_a_later_page_that_starts_inside_a_private_span(mode: str) -> None:
    late = document("n.md", "# CQRS notes\n</private>\n# Week 3", mode, first=False)
    assert late is not None
    assert "CQRS" not in late.text + late.titles
    assert late.titles == "n\n# Week 3"


@pytest.mark.parametrize("item", ["1. ", "10) ", "- ", "* ", "> ", "- 1. "])
def test_a_fence_on_a_list_items_own_line(item: str) -> None:
    inner = " " * len(item)
    code = f"{item}```bash\n{inner}# observer\n# facade\n{inner}```\n"
    assert titles(f"# Week 3\n\n{code}\n## CQRS\n") == ["# Week 3", "## CQRS"]


def test_a_fence_mark_deep_in_is_code_itself() -> None:
    shown = "# Week 3\n\n    ```\n\n## CQRS\n"  # an indented code block shows one
    assert titles(shown) == ["# Week 3", "## CQRS"]
    example = "# Week 3\n```markdown\n    ```\n# observer\n```\n## CQRS\n"
    assert titles(example) == ["# Week 3", "## CQRS"]
    after_a_list = "- a\n\nText\n\n    ```\n\n## CQRS\n"
    assert titles(after_a_list) == ["- a", "## CQRS"]


def test_an_indented_fence_closes() -> None:
    body = "# Week 3\n- a\n    - b\n\n      ~~~\n# observer\n      ~~~\n## CQRS\n"
    assert titles(body) == ["# Week 3", "## CQRS"]
