"""The search query built from a prompt (design chunk 7, "Per-prompt injection")."""

import sqlite3
import unicodedata
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.query import LANGUAGES, Query, build_query, quote, stopwords

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)


def terms(text: str, languages: tuple[str, ...] = ("en",)) -> tuple[str, ...]:
    return build_query(text, languages).terms


# --- private spans ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("stats <private>Kim secret</private> course", ("stats", "course")),
        ("stats <private>secret rest", ("stats",)),
        ("aaa <private>bbb</private> ccc <private>ddd</private> eee", ("aaa", "ccc", "eee")),
        ("stats <PRIVATE>secret</Private> course", ("stats", "course")),
    ],
)
def test_private_spans_are_removed(text: str, expected: tuple[str, ...]) -> None:
    assert terms(text) == expected


def test_an_unclosed_span_does_not_leak_into_the_next_call() -> None:
    assert terms("stats <private>secret") == ("stats",)
    assert terms("course") == ("course",)


# --- short names, for recall only (wave 2, A5.7) ---


def short(text: str, languages: tuple[str, ...] = ("en", "da")) -> Query:
    return build_query(text, languages, short=True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("what is R", ("r",)),
        ("learning Go", ("learning", "go")),
        ("C# and c++", ("c",)),
        ("R stats", ("r", "stats")),
        ("jeg er i gang med go", ("gang", "go")),
        ("to in is og er i at på a it of on", ()),  # short function words are stopwords
    ],
)
def test_recall_keeps_short_names(text: str, expected: tuple[str, ...]) -> None:
    assert short(text).terms == expected


def test_the_push_keeps_dropping_short_terms() -> None:
    assert build_query("let's go learn R", ("en",)).terms == ("learn",)


def test_a_short_term_is_an_exact_word_and_not_a_trigram() -> None:
    query = short("R stats")
    assert query.words() == '"r" OR "stats" *'  # "r" * would match every r-word
    assert query.trigrams() == '"stats"'
    assert short("R").trigrams() is None


# --- tokens ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ab abc", ("abc",)),
        ("æøå ÆØÅ", ("æøå",)),
        ("2025 100 r2d a1b x2", ("r2d", "a1b")),
        (chr(0x2167) * 3, ()),  # Roman numeral VIII: not a digit, not a letter
        (chr(0x662) + chr(0x660) + chr(0x662) + chr(0x665), ()),  # Arabic-Indic digits
        ("Stats stats KIM", ("stats", "kim")),
        ("t-test my_var key.part", ("test", "var", "key", "part")),
        ("I don't think it's done", ("think",)),
    ],
)
def test_tokens(text: str, expected: tuple[str, ...]) -> None:
    assert terms(text) == expected


def test_decomposed_text_gives_the_composed_term() -> None:
    composed = chr(0xC5) + "rhus"  # Å as one code point (ø has no decomposition)
    decomposed = unicodedata.normalize("NFD", composed)
    assert decomposed == "A" + chr(0x30A) + "rhus"
    assert terms(decomposed) == terms(composed) == (chr(0xE5) + "rhus",)


# --- stopwords ---


def test_english_stopwords() -> None:
    assert terms("I need help with the statistics") == ("statistics",)


def test_danish_stopwords_only_when_configured() -> None:
    assert terms("jeg har statistik") == ("jeg", "har", "statistik")
    assert terms("jeg har statistik", ("en", "da")) == ("statistik",)


def test_no_languages_means_no_stopwords() -> None:
    assert terms("the statistics", ()) == ("the", "statistics")


@pytest.mark.parametrize("language", LANGUAGES)
def test_stopword_lists(language: str) -> None:
    words = stopwords(language)
    assert isinstance(words, frozenset)
    assert len(words) > 50
    # short function words too since recall keeps short names (wave 2, A5.7)
    assert all(w == w.strip().lower() and w and not w.startswith("#") for w in words)
    assert stopwords(language) is words  # cached: the hook calls it on every prompt


def test_stopword_files_are_package_resources() -> None:
    assert (files("memjoin.core") / "stopwords" / "en.txt").is_file()


def test_unknown_language() -> None:
    with pytest.raises(ValueError, match="xx"):
        stopwords("xx")


# --- empty, cap ---


@pytest.mark.parametrize("text", ["", "   \n\t", "the and", "<private>secret</private>"])
def test_nothing_to_search(text: str) -> None:
    query = build_query(text)
    assert (query.terms, query.words(), query.trigrams()) == ((), None, None)


def test_cap_counts_terms_after_stopwords_and_duplicates() -> None:
    distinct = [f"word{chr(ord('a') + i // 26)}{chr(ord('a') + i % 26)}" for i in range(40)]
    text = " ".join(f"the {w} {w} and" for w in distinct)
    assert terms(text) == tuple(distinct[:32])


# --- FTS5 query strings ---


def test_quote_doubles_quotes() -> None:
    assert quote('say "hi"') == '"say ""hi"""'


def test_query_strings() -> None:
    query = Query(("stat", "kim"))
    assert query.words() == '"stat" * OR "kim" *'
    assert query.trigrams() == '"stat" OR "kim"'


@pytest.fixture
def db(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    return conn


def fact(conn: sqlite3.Connection, text: str) -> int:
    cur = conn.execute(
        "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
        "VALUES (?, ?, 'other', 0.9, '2026-11-02T12:00:00Z')",
        (new_uuid(), text),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def match(conn: sqlite3.Connection, table: str, query: str | None) -> set[int]:
    assert query is not None
    rows = conn.execute(
        f"SELECT d.ref_id FROM {table} JOIN search_docs d ON d.id = {table}.rowid "
        f"WHERE {table} MATCH ?",
        (query,),
    )
    return {r[0] for r in rows}


@pytest.mark.parametrize(
    "text",
    ['NEAR AND OR NOT col:x "quote" ^abc *', 'xyz" OR "abc', "*", "NEAR(abc def, 2)"],
)
def test_fts_syntax_is_neutralised(db: sqlite3.Connection, text: str) -> None:
    fact(db, "near and not col quote")
    query = build_query(text, ())
    if text == "*":
        assert query.terms == ()  # nothing to search, nothing sent
        return
    match(db, "search_words", query.words())  # parses: no OperationalError
    match(db, "search_trigrams", query.trigrams())


def test_operator_words_are_terms_without_stopwords() -> None:
    assert terms("NEAR AND NOT col:x", ()) == ("near", "and", "not", "col")


def test_prefix_and_trigram_matching(db: sqlite3.Connection) -> None:
    stats = fact(db, "statistics course")
    fact(db, "stationary bike")
    compound = fact(db, "læser sandsynlighedsregning")
    assert match(db, "search_words", build_query("statist").words()) == {stats}
    assert match(db, "search_trigrams", build_query("sandsynlighed").trigrams()) == {compound}


# --- the push's careful query (push noise tuning, 2026-12-02) ---


@pytest.mark.parametrize(
    ("terms_", "expected"),
    [
        (("data",), '"data" OR "datas"'),  # below 5: a whole word or its plural
        (("table",), '"table" *'),  # on 5: a prefix, as before
        (("test", "csv"), '"test" OR "tests" OR "csv" OR "csvs"'),
        (("tests",), '"tests" *'),  # already plural, 5 characters: the prefix path
        (("r",), '"r"'),  # recall's short names: whole, no plural
        (("data", "table", "r"), '"data" OR "datas" OR "table" * OR "r"'),
    ],
)
def test_words_from_a_prefix_length(terms_: tuple[str, ...], expected: str) -> None:
    assert Query(terms_).words(prefix_from=5) == expected


@pytest.mark.parametrize("terms_", [("stat", "r"), ("data", "table", "kim"), ("go",)])
def test_the_default_and_min_length_prefix_give_todays_words(terms_: tuple[str, ...]) -> None:
    today = Query(terms_).words()
    assert Query(terms_).words(prefix_from=3) == today
    assert today == " OR ".join(quote(t) if len(t) < 3 else f"{quote(t)} *" for t in terms_)


def test_trigrams_from_a_min_length() -> None:
    assert Query(("data", "table")).trigrams(min_length=5) == '"table"'
    assert Query(("data", "plan")).trigrams(min_length=5) is None
    assert Query(("data", "table")).trigrams() == '"data" OR "table"'  # default unchanged


@pytest.mark.parametrize("bad", [0, 2])
def test_a_prefix_length_below_the_min_length_is_refused(bad: int) -> None:
    with pytest.raises(ValueError, match="prefix_from"):
        Query(("data",)).words(prefix_from=bad)
    with pytest.raises(ValueError, match="min_length"):
        Query(("data",)).trigrams(min_length=bad)


def test_a_short_term_matches_its_plural_but_no_longer_a_longer_word(
    db: sqlite3.Connection,
) -> None:
    """Known loss, accepted (2026-12-02): `data` no longer finds `database`, and only an
    `s` plural is tried (`box` misses `boxes`)."""
    plain = fact(db, "data normalization")
    plural = fact(db, "the tests pass")
    fact(db, "database course")
    fact(db, "boxes of jobs")
    careful = Query(("data", "test", "box")).words(prefix_from=5)
    assert match(db, "search_words", careful) == {plain, plural}
