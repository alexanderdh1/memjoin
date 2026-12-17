"""Matching a record's text against an expectation without an LLM judge (docs/plans/eval-0.md):
every keyword group must match; a group matches when any of its terms does.

- Case-folded (`casefold`, so `straße` matches `STRASSE`), whitespace runs collapsed.
- A term matches as a whole word or phrase (a letter or digit next to it breaks the match, so
  `ggplot` doesn't match `ggplot2` and `semester` doesn't match `semesters`; punctuation is a
  boundary, so `plot` matches `plot-app`). A term ending in `*` is a prefix (`stat*`), which
  also matches `state`: a known limit the lint's breadth check helps catch.
"""

import re
from collections.abc import Sequence

MIN_TERM = 4  # characters before any `*`
MAX_GROUP_HITS = 3  # a group matching more seed records is too broad to tell records apart


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _pattern(term: str) -> re.Pattern[str]:
    stem = _norm(term)
    prefix = stem.endswith("*")
    stem = stem.removesuffix("*").strip()
    if not stem:
        raise ValueError(f"empty term {term!r}")
    body = re.escape(stem).replace(r"\ ", " ")
    tail = "" if prefix else r"(?!\w)"
    return re.compile(rf"(?<!\w){body}{tail}")


def term_matches(term: str, text: str) -> bool:
    return _pattern(term).search(_norm(text)) is not None


def group_matches(any_of: Sequence[str], text: str) -> bool:
    if not any_of:
        raise ValueError("empty keyword group")
    return any(term_matches(term, text) for term in any_of)


def lint(groups: Sequence[Sequence[str]], seed_texts: Sequence[str]) -> list[str]:
    """Terms too short to mean anything, and groups that match too many seed records."""
    problems = []
    for group in groups:
        for term in group:
            if len(_norm(term).removesuffix("*").strip()) < MIN_TERM:
                problems.append(f"term {term!r} is shorter than {MIN_TERM} characters")
    for group in groups:
        if all(len(_norm(t).removesuffix("*").strip()) >= MIN_TERM for t in group):
            hits = sum(1 for text in seed_texts if group_matches(group, text))
            if hits > MAX_GROUP_HITS:
                problems.append(f"group {list(group)!r} matches {hits} seed records")
    return problems
