"""The search query built from a prompt (design chunk 7, "Per-prompt injection").

Steps: `<private>` spans removed (an unclosed tag hides the rest), NFC normalisation, words
split on anything but letters and digits (`_` too), lowercased, kept when at least 3 code
points long with at least one letter, stopwords of every configured language dropped,
duplicates dropped, then the first `MAX_TERMS` kept. Pure numbers are dropped: a careful
push ignores them, and dates go through `recall(at=…)`.

Word forms (`forms=True`: `recall` and `get_learner_context`, where Claude's own words decide
what is found; bench, 2026-12-20): a term may get other forms from its language's rule, today
the English singulars of a plural. A plural as a prefix finds nothing shorter than itself
(`"websockets" *` misses `websocket`), so each form is searched beside the term, as a whole
word: `classes` finds `class`, not `classification`. Never in the term's place: a broader
prefix scores lower, and a hit could fall under a threshold.
No stemmer: the index holds words as written (docs/research/search.md, "Word forms").

A text read word for word (`ordered_words`, `name_words`; 2026-12-21) is no query: it tells
whether a text names something, so there nothing is dropped and nothing is cut.

Each term is quoted for FTS5, so operators (`AND`, `NEAR`, `col:`, `*`, `^`) in a prompt are
plain words. Terms are joined with `OR`; ranking decides what matters. Stdlib only: the hook
imports this on every prompt.
"""

import functools
import re
import unicodedata
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from importlib.resources import files

from memjoin.core.transcripts import PRIVATE, redact

MAX_TERMS = 32
MIN_LENGTH = 3
LANGUAGES = ("en", "da")
PLURAL_FROM = 4  # the shortest term that gets forms (`apis`)
_WORD = re.compile(r"[^\W_]+")
_NO_PLURAL = ("ss", "us", "https")  # class, status: singulars; https is a name of its own
# A link starts with one: no word of the text, or every link would name the concept HTTP.
_SCHEME = re.compile(r"\b(?:https?|wss?|ftp|file)://")
_ES = ("sses", "xes", "shes")  # classes, boxes, wishes: the plural is `es`
_ES_OR_S = ("zes", "ches")  # quizzes or sizes, patches or caches: both singulars


@dataclass(frozen=True)
class Query:
    terms: tuple[str, ...]  # the words as written
    also: tuple[tuple[str, str], ...] = ()  # (term, another form of it); a term may have two

    def words(self, prefix_from: int = MIN_LENGTH) -> str | None:
        """For `search_words`: each term as a prefix (`"stat" *` finds `statistics`); a short
        one (recall's `r`, `go`) as a whole word, since `"r" *` matches every r-word. The
        forms (`also`) follow the terms, each a whole word.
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
        parts += [quote(form) for form in self._forms()]
        return " OR ".join(parts) or None

    def trigrams(self, min_length: int = MIN_LENGTH) -> str | None:
        """For `search_trigrams`: each term of `min_length` (at least 3) characters as a
        substring (word forms, compounds); a trigram index can't hold a shorter one. The push
        passes 5, so a short word isn't found inside a longer one (`plan` in `explanations`).
        Forms (`also`) are left out: `class` is inside `subclass` and `classification`."""
        _at_least(min_length, "min_length")
        return " OR ".join(quote(t) for t in self.terms if len(t) >= min_length) or None

    def _forms(self) -> list[str]:
        """The forms to search for beside the terms, each once; one that was typed too is
        searched as that term."""
        typed = set(self.terms)
        return list(dict.fromkeys(form for _, form in self.also if form not in typed))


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


def _english_singulars(term: str) -> tuple[str, ...]:
    """The singulars a regular English plural may come from, likeliest first: `ies` → `y` or
    `ie` (queries, cookies), `es` after ss, x, sh (classes, boxes), `es` or `s` after z, ch
    (patches, caches), else a final `s` (websockets). No other endings (-ing, -ed), and
    nothing for a word that ends as a singular does (class, status). A wrong guess (`serie`
    for series) is a word no record holds. Not covered: quizzes, buses, analyses."""
    if not term.endswith("s") or term.endswith(_NO_PLURAL):
        return ()
    if term.endswith("ies") and len(term) > PLURAL_FROM:
        return (term[:-3] + "y", term[:-1])
    if term.endswith(_ES):
        return (term[:-2],)
    if term.endswith(_ES_OR_S):
        return (term[:-2], term[:-1])
    return (term[:-1],)


# A language's rule for a term's other forms. It is used when its language is configured, on
# every term: a term's own language isn't known. A language without a rule gives no forms, so
# another language is one entry here (nothing here blocks other languages later).
_FORMS: dict[str, Callable[[str], tuple[str, ...]]] = {"en": _english_singulars}


def _other_forms(term: str, languages: Sequence[str], drop: Collection[str]) -> tuple[str, ...]:
    """`term`'s forms by the first configured language that gives any, each a word worth
    searching for on its own: long enough, not a stopword, not a pure number."""
    if len(term) < PLURAL_FROM:
        return ()
    for language in languages:
        rule = _FORMS.get(language)
        forms = tuple(
            form
            for form in (rule(term) if rule else ())
            if len(form) >= MIN_LENGTH and form not in drop and any(c.isalpha() for c in form)
        )
        if forms:
            return forms
    return ()


def build_query(
    text: str, languages: Sequence[str] = ("en",), *, short: bool = False, forms: bool = False
) -> Query:
    """The terms to search for in `text`; no terms means nothing to search. `short` (recall,
    where Claude asks on purpose) keeps 1- and 2-character names too (`R`, `Go`, `C#`; wave 2,
    A5.7); the push doesn't, so "let's go" pushes no Go facts. `forms` (recall and the learner
    context) adds a term's other word forms to the search; without it the query is as before."""
    visible = redact(text).replace(PRIVATE, " ")
    visible = unicodedata.normalize("NFC", visible.lower())
    drop = _dropped(tuple(languages))
    shortest = 1 if short else MIN_LENGTH
    kept: dict[str, None] = {}
    for word in _WORD.findall(visible):
        if len(word) >= shortest and any(c.isalpha() for c in word) and word not in drop:
            kept.setdefault(word)
            if len(kept) == MAX_TERMS:
                break
    terms = tuple(kept)
    if not forms:
        return Query(terms)
    also = ((t, form) for t in terms for form in _other_forms(t, languages, drop))
    return Query(terms, tuple(also))


_GAP = "\0"  # where a private span or a link's scheme was: a break, but no line end
BREAK = frozenset({"\n"})  # stands between two phrases in `ordered_words`; no word reads so
_LINE_ENDS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
_FIELD_ENDS = _LINE_ENDS + "\t|\u00b7\u2022"  # of a line, a table's cell, a list's field
# What makes a word a part of a path, a tag, an option or an identifier.
_PART_BEFORE = re.compile(r"(?:[./\\_<=$@]|--)\Z")
_PART_AFTER = re.compile(r"[/\\_>=]|\.\w")
_JOINERS = frozenset("-./_'\u2019\u2010\u2011")  # unit-testing, node.js, read/write, bachelor's


def ordered_words(text: str, languages: Sequence[str] = ("en",)) -> tuple[frozenset[str], ...]:
    """Every word of `text` in order, each as the set of its forms, to tell whether a text
    names something word for word (`push.named_push`). Read as `build_query` reads one
    (private spans out, NFC, lower case, split on anything but letters and digits), but
    nothing is dropped or cut: a stopword or a number between two words keeps them apart, and
    repeats count. A stopword gets no forms.

    `BREAK` stands where one phrase ends and the next begins: where the gap between two words
    is anything but blanks on one line or one joining character (a hyphen, dot, slash,
    underscore or apostrophe: `unit-testing`, `node.js`, `read/write`), and where a private
    span or a link's scheme (`https://`) was; the rest of a link is words. Never first, last
    or twice in a row."""
    drop = _dropped(tuple(languages))
    return tuple(_entry(word, languages, drop) for word in _spoken(text))


def lone_places(text: str, most: int) -> frozenset[int]:
    """The places in `ordered_words(text)` of words that can name something alone: in a line
    of at most `most` words, as a title has, and no part of a path, a tag, an option or an
    identifier (`index.html`, `CI/git`, `<html>`, `--stack`, `my_stack`). A list's fields
    (`td56 CQRS hand-in · due Mon`, `| CQRS | open |`) are lines of their own."""
    visible = _visible(text)
    lone: set[int] = set()
    line: list[int] = []  # the places of the words in the line being read, -1 for a part
    place, end = 0, None
    for match in _WORD.finditer(visible):
        if end is not None:
            gap = visible[end : match.start()]
            if any(c in _FIELD_ENDS for c in gap):
                lone.update(line if len(line) <= most else ())
                line = []
            place += 1 if _joined(gap) else 2  # a break has a place of its own
        end = match.end()
        part = _PART_BEFORE.search(visible, max(0, match.start() - 2), match.start())
        line.append(-1 if part or _PART_AFTER.match(visible, end) else place)
    lone.update(line if len(line) <= most else ())
    return frozenset(lone - {-1})


def short_form(name: str, languages: Sequence[str] = ("en",)) -> str | None:
    """The initials a name of three or more words goes by (`SRP`), in capitals; None for a
    shorter name and for initials that are a stopword (`THE`)."""
    short = "".join(word[0] for word in _WORD.findall(name)).upper()
    return short if _telling(short.lower(), _dropped(tuple(languages))) else None


def capitals(text: str) -> frozenset[str]:
    """The words of `text` written in capitals only, private spans out."""
    return frozenset(word for word in _WORD.findall(redact(text)) if word.isupper())


def name_words(name: str, languages: Sequence[str] = ("en",)) -> tuple[frozenset[str], ...] | None:
    """`name` as `ordered_words` reads it (a break inside it stays), or None for a name that
    tells nothing: no word of it is one a search would keep (`MIN_LENGTH` characters, a
    letter, not a stopword), as the push ignores `Go` and `C#` in a prompt."""
    drop = _dropped(tuple(languages))
    words = tuple(_spoken(name))
    if not any(_telling(word, drop) for word in words):
        return None
    return tuple(_entry(word, languages, drop) for word in words)


@functools.cache
def _dropped(languages: tuple[str, ...]) -> frozenset[str]:
    return frozenset[str]().union(*(stopwords(language) for language in languages))


def _spoken(text: str) -> Iterator[str]:
    """The words of `text` as written, with a line end for each break between phrases."""
    visible = _visible(text)
    end: int | None = None  # where the word before stopped
    for match in _WORD.finditer(visible):
        if end is not None and not _joined(visible[end : match.start()]):
            yield "\n"
        yield match.group()
        end = match.end()


def _visible(text: str) -> str:
    shown = unicodedata.normalize("NFC", redact(text).replace(PRIVATE, _GAP).lower())
    return _SCHEME.sub(_GAP, shown)


def _joined(gap: str) -> bool:
    """Blanks on one line, or one of the characters that join the parts of a name."""
    return gap in _JOINERS or (gap.isspace() and not any(c in _LINE_ENDS for c in gap))


def _entry(word: str, languages: Sequence[str], drop: frozenset[str]) -> frozenset[str]:
    if word == "\n":
        return BREAK
    return frozenset((word, *(() if word in drop else _other_forms(word, languages, drop))))


def _telling(word: str, drop: frozenset[str]) -> bool:
    return len(word) >= MIN_LENGTH and word not in drop and any(c.isalpha() for c in word)
