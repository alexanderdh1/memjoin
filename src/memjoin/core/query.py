"""The search query built from a prompt (design chunk 7, "Per-prompt injection").

Steps: `<private>` spans removed (an unclosed tag hides the rest), NFC normalisation, words
split on anything but letters and digits (`_` too), lowercased, kept when at least 3 code
points long with at least one letter, stopwords of every configured language dropped,
duplicates dropped, then the first `MAX_TERMS` kept. Pure numbers are dropped: a careful
push ignores them, and dates go through `recall(at=…)`.

Each term is quoted for FTS5, so operators (`AND`, `NEAR`, `col:`, `*`, `^`) in a prompt are
plain words. Terms are joined with `OR`; ranking decides what matters. Stdlib only: the hook
imports this on every prompt.
"""

import functools
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files

from memjoin.core.transcripts import PRIVATE, redact

MAX_TERMS = 32
MIN_LENGTH = 3
LANGUAGES = ("en", "da")
_WORD = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class Query:
    terms: tuple[str, ...]

    def words(self, prefix_from: int = MIN_LENGTH) -> str | None:
        """For `search_words`: each term as a prefix (`"stat" *` finds `statistics`); a short
        one (recall's `r`, `go`) as a whole word, since `"r" *` matches every r-word.
        `prefix_from` (the push: 5): a term of `MIN_LENGTH` characters but shorter than it
        matches as a whole word or its `s` plural (`"data" OR "datas"`), so `data` no longer
        finds `databases` (push noise tuning, 2026-12-02)."""
        _at_least(prefix_from, "prefix_from")
        parts: list[str] = []
        for t in self.terms:
            if len(t) < MIN_LENGTH:
                parts.append(quote(t))
            elif len(t) < prefix_from:
                parts.append(f"{quote(t)} OR {quote(t + 's')}")
            else:
                parts.append(f"{quote(t)} *")
        return " OR ".join(parts) or None

    def trigrams(self, min_length: int = MIN_LENGTH) -> str | None:
        """For `search_trigrams`: each term of `min_length` (at least 3) characters as a
        substring (word forms, compounds); a trigram index can't hold a shorter one. The push
        passes 5, so a short word isn't found inside a longer one (`plan` in `explanations`)."""
        _at_least(min_length, "min_length")
        return " OR ".join(quote(t) for t in self.terms if len(t) >= min_length) or None


def _at_least(value: int, name: str) -> None:
    if value < MIN_LENGTH:
        raise ValueError(f"{name} must be at least {MIN_LENGTH}, got {value}")


def quote(term: str) -> str:
    """An FTS5 string: inside quotes, nothing is an operator."""
    return '"' + term.replace('"', '""') + '"'


@functools.cache
def stopwords(language: str) -> frozenset[str]:
    """The stopword list for a language code (`en`, `da`): one word per line, `#` comments."""
    if language not in LANGUAGES:
        raise ValueError(f"no stopword list for {language!r}")
    text = (files("memjoin.core") / "stopwords" / f"{language}.txt").read_text(encoding="utf-8")
    lines = (line.strip().lower() for line in text.splitlines())
    return frozenset(line for line in lines if line and not line.startswith("#"))


def build_query(text: str, languages: Sequence[str] = ("en",), *, short: bool = False) -> Query:
    """The terms to search for in `text`; no terms means nothing to search. `short` (recall,
    where Claude asks on purpose) keeps 1- and 2-character names too (`R`, `Go`, `C#`; wave 2,
    A5.7); the push doesn't, so "let's go" pushes no Go facts."""
    visible = redact(text).replace(PRIVATE, " ")
    visible = unicodedata.normalize("NFC", visible.lower())
    drop: set[str] = set().union(*(stopwords(lang) for lang in languages))
    shortest = 1 if short else MIN_LENGTH
    kept: dict[str, None] = {}
    for word in _WORD.findall(visible):
        if len(word) >= shortest and any(c.isalpha() for c in word) and word not in drop:
            kept.setdefault(word)
            if len(kept) == MAX_TERMS:
                break
    return Query(tuple(kept))
