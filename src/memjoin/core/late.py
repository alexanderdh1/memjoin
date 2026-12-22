"""Text that reaches Claude after it looked the prompt's topic up: a tool's result, a document
it read (plan 0017). What of it counts, and by which limits; `push.named_push` then shows what
the user knows of the concepts it names.

A tool's result (the numbers: simulated on real sessions, decisions 2026-12-22):
- A name of one word counts only in a short line (`LINE_WORDS`), as a title has. Help texts and
  standard answers of other tools are full of `stack`, `references` and `threads`.
- One longer than `MAX_RESULT` is a page or a help text: its first `HEAD_LINES` lines count.
- One that names more than `MAX_NAMED` concepts is a listing and shows nothing.

A document (`config.toml`, `[memory] documents`; off unless set) counts by its titles or whole:
- Documents are the endings in `DOCUMENTS`, so code and settings files are never read. Of
  markup and of what gives no plain text (`NAME_ONLY`) only the file's name counts.
- `<private>` spans go first: once a title is cut out of a span, nothing marks it as private.
  A later page can start inside one, and so can a tool's result; a text wholly inside one holds
  no tag and can't be told.
- By its titles, a name that stands in none of them still counts when the text says it `OFTEN`
  times.
- Titles: the file's name without folders and ending, the Markdown headings outside code
  fences, and the first line that isn't blank, on the document's first page only (a later
  page starts anywhere).
- It names many concepts by nature, so there is no listing rule: the best `MOST_DOCUMENT` show,
  those in a title first, as level lines without their evidence notes, which fit the budget.
- Each read page is ranked on its own, so a later page can bring its own.
"""

import itertools
import re
from dataclasses import dataclass

from memjoin.core.push import MAX_NAMED
from memjoin.core.transcripts import PRIVATE, redact, redact_part

MAX_TEXT = 100_000  # characters; a longer text is a dump, not a topic
MAX_RESULT = 3_000  # characters of a tool's result; a longer one is a page or a help text
HEAD_LINES = 5  # of a longer one: where its title stands
LINE_WORDS = 12  # a line this short can be a title
OFTEN = 8  # a document that says a name so many times is about it
MOST_DOCUMENT = 5  # simulated on real sessions: 3 lost topics, 10 only added lines
DOCUMENTS = frozenset(
    ["md", "markdown", "txt", "rst", "adoc", "org", "tex", "html", "htm", "pdf", "ipynb"]
)
NAME_ONLY = frozenset(["html", "htm", "pdf", "ipynb"])
_HEADING = re.compile(r" {0,3}#{1,6}[ \t]+\S")
_MARK = r"(?:[-*+>]|\d{1,9}[.)]) +"  # of a list item or a quote
_ITEM = re.compile(rf" *{_MARK}")
# The opening one may follow such marks on its own line (`1. ```bash`).
_FENCE = re.compile(rf"( *(?:{_MARK})*)(`{{3,}}|~{{3,}})(.*)")
_FENCE_END = re.compile(r"([ >]*)(`{3,}|~{3,}) *")


@dataclass(frozen=True)
class Late:
    """A text and how `named_push` reads it."""

    source: str  # in the injection log
    text: str
    titles: str = ""  # concepts named here come first
    over: int | None = MAX_NAMED  # more named than this: a listing, nothing shows
    most: int | None = None  # the best so many show
    notes: bool = True  # with each concept's newest evidence note
    line_words: int | None = None  # a one-word name counts in a line this short only
    often: int | None = None  # a name in no title counts when the text says it so many times


def result(text: str | None) -> Late | None:
    """Another tool's result; None when it holds no text to show for. It may be a page of a
    longer text, so what comes before a lone `</private>` is hidden here too."""
    shown = redact_part(text or "").replace(PRIVATE, "\n")
    if len(shown) > MAX_RESULT:  # cut after the redaction, at whole lines
        lines = (line for line in shown.splitlines() if line.strip())
        shown = "\n".join(itertools.islice(lines, HEAD_LINES))
        if len(shown) > MAX_RESULT:
            shown = shown[:MAX_RESULT].rpartition(" ")[0]
    if not shown.strip():
        return None
    return Late("tool:result", shown, line_words=LINE_WORDS)


def document(path: object, content: object, mode: str, *, first: bool = True) -> Late | None:
    """A file Claude read, by `mode` ("titles" or "text"); None when it isn't read: another
    mode, no document, too long. `content` that is no text leaves the file's name. `first`:
    the text starts where the document starts."""
    if mode not in ("titles", "text") or not isinstance(path, str):
        return None
    name, _, ending = re.split(r"[\\/]", path)[-1].rpartition(".")
    ending = ending.lower()
    if not name.strip() or ending not in DOCUMENTS:
        return None
    if ending in NAME_ONLY or not isinstance(content, str):
        content = ""
    if len(content) > MAX_TEXT:
        return None
    shown = redact(content.removeprefix("\ufeff")) if first else redact_part(content)
    body = shown.replace(PRIVATE, "\n")
    titles = "\n".join([name, *_titles(body, first)])
    often = OFTEN if mode == "titles" else None
    text = f"{name}\n{body}" if body else name
    return Late(
        "tool:document", text, titles, over=None, most=MOST_DOCUMENT, notes=False, often=often
    )


def _titles(body: str, first: bool) -> list[str]:
    """The headings and, with `first`, the first line that isn't blank, in order. More than
    three columns in, a fence is code itself: outside a list, and past the one it would close."""
    found: list[str] = []
    fence, column = "", 0  # the mark that opened the code block this line is in, and where
    listed = False  # below a list item or a quote
    for raw in body.splitlines():
        if not raw.strip():
            continue
        line = raw.expandtabs(4)
        if fence:
            end = _FENCE_END.fullmatch(line)
            if end and end[2].startswith(fence) and len(end[1]) <= column + 3:
                fence = ""
            continue
        indent = len(line) - len(line.lstrip(" "))
        listed = _ITEM.match(line) is not None or (listed and indent > 0)
        mark = _FENCE.match(line) if indent <= 3 or listed else None
        if mark and not (mark[2][0] == "`" and "`" in mark[3]):  # else code within a line
            fence, column = mark[2], len(mark[1])
        elif first or _HEADING.match(raw):
            found.append(raw.strip())
        first = False
    return found
