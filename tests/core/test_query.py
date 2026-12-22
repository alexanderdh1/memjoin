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
from memjoin.core.query import (
    BREAK,
    LANGUAGES,
    Query,
    build_query,
    lone_places,
    name_words,
    ordered_words,
    quote,
    stopwords,
)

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


# --- a text word for word (`ordered_words`, `name_words`) ---


def said(text: str, languages: tuple[str, ...] = ("en",)) -> list[str]:
    """Each entry as its forms, sorted and joined with `|`; a break as `/`."""
    words = ordered_words(text, languages)
    return ["/" if w == BREAK else "|".join(sorted(w)) for w in words]


def test_every_word_stays_in_order() -> None:
    assert said("Unit testing and unit tests") == ["unit", "testing", "and", "unit", "test|tests"]


def test_numbers_and_short_words_stay() -> None:
    assert said("python 3 in go") == ["python", "3", "in", "go"]


@pytest.mark.parametrize(
    ("word", "forms"),
    [
        ("caches", "cach|cache|caches"),
        ("classes", "class|classes"),
        ("queries", "querie|queries|query"),
        ("status", "status"),
        ("this", "this"),  # a stopword gets no forms
        ("apis", "api|apis"),
        ("https", "https"),  # no plural of http
    ],
)
def test_a_word_is_the_set_of_its_forms(word: str, forms: str) -> None:
    assert said(word) == [forms]


def test_a_links_scheme_is_a_break() -> None:
    assert said("see https://a.example now") == ["see", "/", "a", "example", "now"]


def alone(text: str, most: int = 12) -> list[str]:
    """The words that can name something alone, as written, and that the places fit."""
    words = ordered_words(text)
    return [min(words[place], key=len) for place in sorted(lone_places(text, most))]


@pytest.mark.parametrize(
    "text",
    [
        "index.html",
        "text/html",
        "CI/git",
        "my_stack",
        "C:\\repo\\git",
        "--stack",
        ".git",
        "*.html",
        "<html>",
        "</html>",
        "stack=1",
        "@git",
        "$git",
    ],
)
def test_a_part_of_a_path_or_a_tag_isnt_alone(text: str) -> None:
    assert not {"html", "git", "stack", "ci"} & set(alone(text))
    assert alone(f"{text} cqr")[-1] == "cqr"


@pytest.mark.parametrize(
    "text", ["cqr-opgave", "(cqr)", '"cqr"', "# cqr", "- cqr", "cqr.", "cqr's", "cqr: x", "#cqr"]
)
def test_beside_other_characters_it_is_alone(text: str) -> None:
    assert alone(text)[0] == "cqr"


def test_the_length_of_a_line_is_its_own() -> None:
    assert alone("one two three\nfour five\r\nsix", 2) == ["four", "five", "six"]
    assert alone("one two three\n\nfour", 3) == ["one", "two", "three", "four"]
    assert alone("", 3) == alone("?!", 3) == []
    assert alone("Done.\nCqr hand-in") == ["done", "cqr", "hand", "in"]  # the stop is the line's


@pytest.mark.parametrize("mark", [" · ", " | ", "|", "\t", " • "])
def test_a_field_of_a_list_or_a_table_is_a_line(mark: str) -> None:
    assert alone(mark.join(["one two", "three four five", "six"]), 2) == ["one", "two", "six"]


def test_the_places_are_those_of_the_ordered_words() -> None:
    """Each piece a text may hold, between words, in every pair: a place never moves."""
    pieces = [" ", "\t", "\n", "\r\n", " · ", "|", "-", ".", "/", "\\", "_", "'", ", ", " (", "--"]
    pieces += [
        " https://",
        "<private>b</private>",
        " <private>b c</private> ",
        "\u2028",
        "\x85",
        "…",
    ]
    for one in pieces:
        for two in pieces:
            text = f"{one}alpha{one}beta{two}gamma{one}{two}delta{two}"
            words = ordered_words(text)
            spots = {i for i, w in enumerate(words) if w != BREAK}
            assert lone_places(text, 99) <= spots, (one, two)
            clean = " ".join(["alpha", "beta", "gamma", "delta"])
            assert lone_places(f"{text}\n{clean}", 99) >= {
                len(ordered_words(f"{text}\nx")) - 1 + i for i in range(4)
            }, (one, two)


def test_a_link_or_a_private_span_doesnt_end_a_line() -> None:
    assert alone("stack one https://a.example/stack two three four", 6) == []
    assert alone("stack one <private>x</private> two three", 3) == []
    assert "stack" not in alone("see https://a.example/stack", 9)


def test_forms_come_from_the_configured_languages() -> None:
    assert said("caches", ("da",)) == ["caches"]
    assert said("caches", ("da", "en")) == ["cach|cache|caches"]


@pytest.mark.parametrize(
    "text",
    [
        "unit\ntesting",
        "unit\r\ntesting",
        "unit. testing",
        "unit, testing",
        "unit: testing",
        "unit; testing",
        "unit - testing",
        "unit (testing)",
        'unit "testing"',
        "unit | testing",
        "unit · testing",
        "unit ** testing",
        "unit?  testing",
        "unit,testing",
        "unit|testing",
        "unit(testing",
        "unit:testing",
        "unit;testing",
        'unit"testing',
        "unit=testing",
        "unit\u2014testing",
    ],
)
def test_a_break_stands_between_two_phrases(text: str) -> None:
    assert said(text) == ["unit", "/", "testing"]


JOINED = ["unit testing", "unit  testing", "unit\ttesting", "unit-testing", "unit.testing"]


@pytest.mark.parametrize(
    "text", [*JOINED, "unit/testing", "unit_testing", "unit\u00a0testing", "unit\u2011testing"]
)
def test_blanks_on_one_line_and_one_joining_character_are_no_break(text: str) -> None:
    assert said(text) == ["unit", "testing"]


def test_an_apostrophe_joins() -> None:
    assert said("bachelor's degree") == ["bachelor", "s", "degree"]
    assert said("bachelor\u2019s degree") == ["bachelor", "s", "degree"]


def test_a_break_is_never_first_last_or_doubled() -> None:
    assert said("- a.\n\n(b). ") == ["a", "/", "b"]
    assert ordered_words("a.\n\nb")[1] is BREAK


def test_a_private_span_is_a_break() -> None:
    assert said("unit <private>mocking and</private> testing") == ["unit", "/", "testing"]
    assert said("unit <private>the rest is gone testing") == ["unit"]


def test_words_are_read_in_nfc_and_lower_case() -> None:
    assert ordered_words(unicodedata.normalize("NFD", "Café")) == ordered_words("café")
    assert said("Café") == ["café"]


@pytest.mark.parametrize("text", ["", "   ", "\n\n", "?!. -- ()", "<private>all of it</private>"])
def test_no_words_is_nothing(text: str) -> None:
    assert ordered_words(text) == ()


def test_nothing_is_cut() -> None:
    assert len(ordered_words(" ".join(f"word{i}" for i in range(100)))) == 100


def test_danish_letters_and_stopwords_stay() -> None:
    assert said("køer og heste", ("en", "da")) == ["køer", "og", "heste"]


def test_a_name_reads_as_its_words() -> None:
    assert name_words("Unit testing") == ordered_words("unit testing")
    assert name_words("design patterns: observer") == ordered_words("design patterns: observer")
    assert name_words("design patterns: observer") != ordered_words("design patterns observer")


@pytest.mark.parametrize(
    "name", ["to do", "the who", "3", "2026", "c", "go", "C#", "its", "this", "r2", "", " - "]
)
def test_a_name_with_no_telling_word_is_none(name: str) -> None:
    assert name_words(name) is None


@pytest.mark.parametrize(
    "name", ["python 3", "go routines", "c++ templates", "api", "the observer"]
)
def test_one_telling_word_is_enough(name: str) -> None:
    assert name_words(name) == ordered_words(name)


def test_a_stopword_of_another_configured_language_tells_nothing() -> None:
    assert name_words("ikke") is not None
    assert name_words("ikke", ("en", "da")) is None
