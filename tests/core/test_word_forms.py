"""A plural in a look-up finds the singular record (bench, 2026-12-20, point 10): in look-up
mode Claude's words decide what is found. Query side only; the push's query is unchanged."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.learner import NO_MATCH, learner_context
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.push import EMPTY, prompt_push
from memjoin.core.query import MAX_TERMS, Query, build_query
from memjoin.core.recall import recall_index
from memjoin.core.search import make_search
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)


def forms(text: str, languages: tuple[str, ...] = ("en",)) -> Query:
    return build_query(text, languages, short=True, forms=True)


# --- the query ---


@pytest.mark.parametrize(
    ("word", "also"),
    [
        ("websockets", ("websocket",)),
        ("databases", ("database",)),
        ("classes", ("class",)),  # the whole word: no classification, no subclass
        ("boxes", ("box",)),
        ("wishes", ("wish",)),
        ("tests", ("test",)),  # no testament
        ("apis", ("api",)),
        ("ties", ("tie",)),  # too short for the y rule
        ("news", ("new",)),  # no newton, no newer
        ("bins", ("bin",)),  # no binary, no combine
        # two singulars are possible; the wrong one is a word no record holds
        ("queries", ("query", "querie")),
        ("cookies", ("cooky", "cookie")),
        ("patches", ("patch", "patche")),
        ("caches", ("cach", "cache")),
        ("sizes", ("siz", "size")),
    ],
)
def test_a_plural_is_also_searched_by_its_singular(word: str, also: tuple[str, ...]) -> None:
    query = forms(word)
    assert query.terms == (word,)  # the words as typed
    assert query.also == tuple((word, form) for form in also)
    # the word as typed is searched as before; each form is one more whole word
    assert query.words() == " OR ".join([f'"{word}" *', *(f'"{form}"' for form in also)])
    assert query.trigrams() == f'"{word}"'


@pytest.mark.parametrize(
    "word",
    ["class", "status", "focus", "bus", "gas", "ios", "css", "websocket", "sql", "as2", "1990s"],
)
def test_a_word_that_is_no_plural_or_too_short_stays_as_it_is(word: str) -> None:
    query = forms(word)
    assert query.also == ()
    assert query.words() == Query((word,)).words()
    assert query.trigrams() == Query((word,)).trigrams()


@pytest.mark.parametrize("text", ["websockets queries classes", "R tests", "status of the apis"])
def test_without_the_asking_nothing_changes(text: str) -> None:
    """The push, the consolidation search, the import and the eval keep today's query."""
    plain = build_query(text, ("en",), short=True)
    assert plain.also == ()
    assert plain == Query(plain.terms)
    assert build_query(text, ("en",)) == Query(build_query(text, ("en",)).terms)
    assert forms(text).terms == plain.terms


def test_only_a_configured_language_gives_forms() -> None:
    """The rule is per language; a term's own language isn't known, so with English
    configured it is tried on every word."""
    pair = (("websockets", "websocket"),)
    assert forms("websockets", ("da",)).also == ()  # no Danish rule yet
    assert forms("websockets", ()).also == ()
    assert forms("websockets", ("en", "da")).also == pair
    assert forms("websockets", ("da", "en")).also == pair
    assert forms("hundens", ("en", "da")).also == (("hundens", "hunden"),)  # harmless


def test_a_form_that_is_also_typed_is_searched_as_that_term() -> None:
    query = forms("tests test")
    assert query.terms == ("tests", "test")
    assert query.words() == '"tests" * OR "test" *'
    assert query.trigrams() == '"tests" OR "test"'


def test_a_form_two_terms_share_is_searched_once() -> None:
    query = forms("patches patchs")
    assert query.also == (("patches", "patch"), ("patches", "patche"), ("patchs", "patch"))
    assert query.words() == '"patches" * OR "patchs" * OR "patch" OR "patche"'
    assert query.trigrams() == '"patches" OR "patchs"'


def test_short_names_stay_whole_words() -> None:
    query = forms("R and Go tests")
    assert query.terms == ("r", "go", "tests")
    assert query.words() == '"r" OR "go" OR "tests" * OR "test"'


def test_a_careful_search_treats_forms_the_same() -> None:
    """The push asks for no forms; if a careful search ever does, a form is a whole word
    there too, and the terms are searched its careful way."""
    query = forms("tests websockets queries")
    assert query.words(prefix_from=5) == (
        '"tests" * OR "websockets" * OR "queries" * OR "test" OR "websocket" OR "query" OR "querie"'
    )
    assert query.words(prefix_from=7) == (
        '"tests" OR "testss" OR "websockets" * OR "queries" * '
        'OR "test" OR "websocket" OR "query" OR "querie"'
    )
    assert query.trigrams(min_length=5) == '"tests" OR "websockets" OR "queries"'
    assert query.trigrams(min_length=7) == '"websockets" OR "queries"'


def test_forms_do_not_take_the_place_of_terms() -> None:
    words = " ".join(f"word{n:02d}as" for n in range(40))
    query = forms(words)
    assert len(query.terms) == MAX_TERMS
    assert len(query.also) == MAX_TERMS
    assert (query.words() or "").count(" OR ") == 2 * MAX_TERMS - 1


def test_a_stopword_gives_no_form_and_is_none() -> None:
    assert forms("this is").terms == ()
    assert forms("does").also == ()
    assert forms("hows").also == ()  # "how" is a stopword: not searched for


@pytest.mark.parametrize("text", ['NEAR("tests" classes) col:boxes ^queries *', "caches'; DROP"])
def test_a_query_with_forms_parses(conn: sqlite3.Connection, text: str) -> None:
    query = forms(text)
    assert query.also
    for table, match in (("search_words", query.words()), ("search_trigrams", query.trigrams())):
        conn.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH ?", (match,)).fetchall()


# --- found ---


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    c = connect(tmp_path / "memory.db")
    migrate(c, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    c.executemany(
        "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
        "VALUES (?, ?, 'other', 0.9, '2026-11-02T12:00:00Z')",
        [(f"filler-{i}", f"filler record number {i}") for i in range(8)],
    )
    return c


def fact(conn: sqlite3.Connection, text: str) -> str:
    memory = Memory(conn, FixedClock(NOW), ZONE)
    added = memory.add_fact(text, Category.OTHER, provenance=STATED, confidence=0.9)
    return f"f{added.fact.id}"


def concept(conn: sqlite3.Connection, name: str) -> str:
    kn = Knowledge(conn, FixedClock(NOW))
    domain = kn.find_or_add_domain("web development", provenance=STATED).id
    made = kn.find_or_add_concept(name, domain, provenance=STATED)
    kn.add_evidence(
        made.id,
        "shown",
        "can_apply",
        note="used it",
        writer="consolidator",
        provenance=Provenance(Source.OBSERVED),
    )
    return f"c{made.id}"


def recalled(conn: sqlite3.Connection, query: str) -> tuple[str, ...]:
    return recall_index(conn, FixedClock(NOW), ZONE, query=query).refs


def test_recall_finds_the_singular_record(conn: sqlite3.Connection) -> None:
    websocket = concept(conn, "websocket")
    assert websocket in recalled(conn, "websockets")
    assert websocket in recalled(conn, "websocket")


def test_the_learner_context_finds_the_singular_concept(conn: sqlite3.Connection) -> None:
    concept(conn, "websocket")
    for topic in ("websockets", "websocket"):
        text = learner_context(conn, FixedClock(NOW), ZONE, topic=topic).text
        assert "websocket can_apply" in text
        assert NO_MATCH not in text


def test_the_other_direction_still_works(conn: sqlite3.Connection) -> None:
    plural = fact(conn, "runs websockets behind a proxy")
    assert plural in recalled(conn, "websocket")
    assert plural in recalled(conn, "websockets")


def test_each_kind_of_plural_finds_its_record(conn: sqlite3.Connection) -> None:
    query = fact(conn, "query optimisation with indexes")
    diagram = fact(conn, "class diagram for the parser")
    python = fact(conn, "classes in python")
    box = fact(conn, "box model in css")
    assert query in recalled(conn, "queries")
    assert set(recalled(conn, "classes")) >= {diagram, python}
    assert box in recalled(conn, "boxes")


def test_a_form_finds_its_word_and_not_the_words_that_begin_with_it(
    conn: sqlite3.Connection,
) -> None:
    diagram = fact(conn, "class diagram for the parser")
    images = fact(conn, "classification of images")
    sub = fact(conn, "subclass of the reader")
    assert recalled(conn, "classes") == (diagram,)
    assert set(recalled(conn, "class")) == {diagram, images, sub}  # typed: as before
    binary = fact(conn, "binary search on sorted lists")
    assert binary not in recalled(conn, "bins")


def test_a_lookup_never_finds_less_than_before(
    example_user: tuple[sqlite3.Connection, object],
) -> None:
    """With a threshold (the learner context) and without (recall): a form is one more thing
    to match, and no match takes anything from a score. This is about what matches: in a
    store with more matches than a list holds, a new one can take an old one's place."""
    conn = example_user[0]
    texts = [row[0] for row in conn.execute("SELECT text FROM facts")]
    words = {w for text in texts for w in build_query(text, ("en", "da")).terms}
    asked = sorted(words | {w + "s" for w in words} | {w + "es" for w in words})
    assert len(asked) > 50
    gained = 0
    for search in (make_search(conn, every_match=True), make_search(conn)):
        for word in asked:
            plain = {
                (h.kind, h.ref_id) for h in search.search(build_query(word, ("en",)), limit=100)
            }
            more = {(h.kind, h.ref_id) for h in search.search(forms(word), limit=100)}
            assert more >= plain, word
            gained += len(more - plain)
    assert gained  # and the fixture is one where forms find something


def test_a_hit_near_the_threshold_is_kept(conn: sqlite3.Connection) -> None:
    """A wider prefix in the term's place would lower every score; beside it, none."""
    kn = Knowledge(conn, FixedClock(NOW))
    domain = kn.find_or_add_domain("mathematics", provenance=STATED).id
    for name in ("statistical tests", "statistician", "statistic tables", "statistics"):
        kn.find_or_add_concept(name, domain, provenance=STATED)
    search = make_search(conn)
    plain = {
        h.ref_id: h.scores for h in search.search(build_query("statistics"), kinds={"concept"})
    }
    more = {h.ref_id: h.scores for h in search.search(forms("statistics"), kinds={"concept"})}
    assert plain
    assert set(more) > set(plain)
    for ref, scores in plain.items():
        assert scores is not None
        after = more[ref]
        assert after is not None
        assert all(
            a is not None and a >= b for a, b in zip(after, scores, strict=True) if b is not None
        )


def test_the_push_is_left_as_it_was(conn: sqlite3.Connection) -> None:
    """Its search was tuned on its own numbers (2026-12-02); a follow-up decides for it."""
    fact(conn, "websocket server at home")
    session = Sessions(conn, FixedClock(NOW)).start(
        "a", cwd="/x", transcript_src=None, source=StartSource.STARTUP
    )
    pushed = prompt_push(
        conn,
        FixedClock(NOW),
        ZONE,
        session_id=session.id,
        prompt="how do websockets work?",
        cwd=None,
        languages=("en",),
    )
    assert pushed == EMPTY
