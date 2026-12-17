"""Search over the FTS5 index: thresholds per table, RRF merge (design chunk 7, "Search index").

The example user corpus comes from `tests/fixtures/example_user.json` (`example_user` fixture).
Search returns candidates whatever their state; push and recall filter them.
"""

import math
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.query import Query, build_query
from memjoin.core.search import Fts5Search, Hit, fuse, make_search, min_score

Refs = dict[str, tuple[str, int]]
ExampleUser = tuple[sqlite3.Connection, Refs]


def refs_of(hits: list[Hit]) -> list[tuple[str, int]]:
    return [(h.kind, h.ref_id) for h in hits]


def search(conn: sqlite3.Connection, text: str, **options: object) -> list[tuple[str, int]]:
    return refs_of(Fts5Search(conn).search(build_query(text, ("en", "da")), **options))  # type: ignore[arg-type]


@pytest.fixture
def empty(tmp_path: Path) -> sqlite3.Connection:
    conn = connect(tmp_path / "memory.db")
    migrate(
        conn,
        packaged_migrations(),
        backup_dir=None,
        clock=FixedClock(datetime(2026, 11, 2, tzinfo=UTC)),
    )
    return conn


def fact(conn: sqlite3.Connection, text: str, keywords: str | None = None, **over: object) -> int:
    values: dict[str, object] = {
        "uuid": new_uuid(),
        "text": text,
        "keywords": keywords,
        "category": "other",
        "confidence": 0.9,
        "recorded_at": "2026-11-02T12:00:00Z",
    } | over
    cur = conn.execute(
        f"INSERT INTO facts ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


# --- golden cases on the example user ---


def test_word_match(example_user: ExampleUser) -> None:
    conn, refs = example_user
    assert search(conn, "can you explain statistics?") == [refs["stats_detail"]]


@pytest.mark.parametrize("text", ["stats", "Statistik", "hypothesis testing"])
def test_keyword_match(example_user: ExampleUser, text: str) -> None:
    conn, refs = example_user
    assert search(conn, text) == [refs["stats_detail"]]


def test_person_in_a_prompt(example_user: ExampleUser) -> None:
    conn, refs = example_user
    assert refs["kim"] in search(conn, "Kim wants the assignment by Friday")


def test_danish_prompt(example_user: ExampleUser) -> None:
    conn, refs = example_user
    assert search(conn, "jeg har brug for hjælp til statistik") == [refs["stats_detail"]]


def test_project_prompt_finds_episode_and_session(example_user: ExampleUser) -> None:
    conn, refs = example_user
    assert set(search(conn, "the plot is broken")) == {refs["plot"], refs["s_plot"]}


def test_unrelated_prompt_finds_nothing(example_user: ExampleUser) -> None:
    conn, _ = example_user
    assert search(conn, "fix the CSS of my navbar") == []


def test_a_word_in_most_records_is_not_a_match(example_user: ExampleUser) -> None:
    conn, refs = example_user
    for name, (kind, ref_id) in refs.items():
        if kind == "fact" and name != "chess":
            conn.execute("UPDATE facts SET keywords = 'zzcommon' WHERE id = ?", (ref_id,))
    assert search(conn, "zzcommon") == []
    assert search(conn, "chess") == [refs["chess"]]


def test_body_outranks_keywords(empty: sqlite3.Connection) -> None:
    in_body = fact(empty, "walrus facts", None)
    in_keywords = fact(empty, "marine animals", "walrus")
    for i in range(20):
        fact(empty, f"filler record {i}")
    hits = Fts5Search(empty).search(build_query("walrus"))
    assert refs_of(hits) == [("fact", in_body), ("fact", in_keywords)]
    raw = {
        h.ref_id: h
        for h in Fts5Search(empty, column_weights=(1.0, 1.0)).search(build_query("walrus"))
    }
    assert set(raw) == {in_body, in_keywords}


def test_two_terms_outrank_one(empty: sqlite3.Connection) -> None:
    one = fact(empty, "chess opening")
    two = fact(empty, "chess tournament opening")
    for i in range(6):
        fact(empty, f"filler record {i}")
    assert search(empty, "chess tournament")[0] == ("fact", two)
    assert ("fact", one) in search(empty, "chess tournament")


def test_compound_found_through_trigrams_only(empty: sqlite3.Connection) -> None:
    compound = fact(empty, "læser sandsynlighedsregning")
    for i in range(4):
        fact(empty, f"filler record {i}")
    query = build_query("regning", ("da",))  # mid-word: the prefix query can't reach it
    assert refs_of(Fts5Search(empty).search(query)) == [("fact", compound)]
    assert Fts5Search(empty, min_trigrams=100.0).search(query) == []


def test_thresholds_are_per_table(example_user: ExampleUser) -> None:
    conn, refs = example_user
    query = build_query("chess")
    words_only = Fts5Search(conn, min_trigrams=100.0).search(query)
    trigrams_only = Fts5Search(conn, min_words=100.0).search(query)
    assert refs_of(words_only) == refs_of(trigrams_only) == [refs["chess"]]
    assert Fts5Search(conn, min_words=100.0, min_trigrams=100.0).search(query) == []


def test_threshold_is_inclusive(empty: sqlite3.Connection) -> None:
    # 40 docs: big enough that `min_words` applies unscaled.
    walruses = [fact(empty, "walrus") for _ in range(5)]
    for i in range(35):
        fact(empty, f"filler record {i}")
    query = build_query("walrus")
    score = empty.execute(
        "SELECT -bm25(search_words, 1.0, 0.7) FROM search_words WHERE search_words MATCH ?",
        (query.words(),),
    ).fetchone()[0]
    assert min_score(score, 40) == score
    at = Fts5Search(empty, min_words=score, min_trigrams=100.0).search(query)
    above = Fts5Search(empty, min_words=score + 1e-6, min_trigrams=100.0).search(query)
    assert (refs_of(at), above) == ([("fact", w) for w in walruses], [])


# --- small corpora ---


def test_min_score_scales_with_corpus_size() -> None:
    assert min_score(1.0, 3) == pytest.approx(0.6 * math.log(2.5 / 1.5))
    assert min_score(2.0, 3) == pytest.approx(2.0 * 0.6 * math.log(2.5 / 1.5))
    assert min_score(1.0, 1000) == 1.0
    assert min_score(100.0, 1000) == 100.0  # a high base still switches a table off
    assert min_score(1.0, 1) == min_score(1.0, 0) == 0.0


def test_a_new_users_few_records_are_found(empty: sqlite3.Connection) -> None:
    chess = fact(empty, "plays chess in a club")
    fact(empty, "uses R in RStudio")
    fact(empty, "timezone Europe/Berlin")
    assert search(empty, "chess") == [("fact", chess)]


# --- state, kinds, limit, order ---


def test_state_is_not_filtered_here(example_user: ExampleUser) -> None:
    conn, _ = example_user
    retracted = fact(conn, "plays go online", record_status="retracted")
    sensitive = fact(conn, "go club therapy group", sensitive=1)  # the caller filters these
    assert set(search(conn, "go club online")) >= {("fact", retracted), ("fact", sensitive)}


def test_an_updated_text_is_searched_by_its_new_words(example_user: ExampleUser) -> None:
    conn, refs = example_user
    conn.execute("UPDATE facts SET text = 'plays bridge' WHERE id = ?", (refs["chess"][1],))
    assert refs["chess"] not in search(conn, "chess")
    assert search(conn, "bridge") == [refs["chess"]]


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        ({"person"}, ["kim"]),
        ({"fact"}, []),
        ({"episode"}, ["genetics"]),
        ({"session", "episode"}, ["genetics"]),
    ],
)
def test_kinds_filter(example_user: ExampleUser, kinds: set[str], expected: list[str]) -> None:
    conn, refs = example_user
    got = search(conn, "Kim genetics", kinds=kinds)
    assert set(got) == {refs[name] for name in expected}


def test_a_repeated_kind_counts_once(example_user: ExampleUser) -> None:
    conn, _ = example_user
    assert search(conn, "Kim genetics", kinds=["person", "person"]) == search(
        conn, "Kim genetics", kinds=["person"]
    )


def test_no_kinds_runs_no_sql(example_user: ExampleUser) -> None:
    conn, _ = example_user
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    assert Fts5Search(conn).search(build_query("kim"), kinds=set()) == []
    assert Fts5Search(conn).search(Query(())) == []
    assert statements == []


@pytest.mark.parametrize("kinds", [{"run"}, {"fact') OR 1=1 --"}])
def test_unknown_kind_is_refused(example_user: ExampleUser, kinds: set[str]) -> None:
    conn, _ = example_user
    with pytest.raises(ValueError, match="kind"):
        Fts5Search(conn).search(build_query("kim"), kinds=kinds)  # type: ignore[arg-type]


def test_limit(empty: sqlite3.Connection) -> None:
    ids = [fact(empty, f"walrus note {'x' * i}") for i in range(10)]
    for i in range(60):
        fact(empty, f"filler record {i}")
    hits = Fts5Search(empty).search(build_query("walrus"), limit=3)
    assert len(hits) == 3
    assert {h.ref_id for h in hits} <= set(ids)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_limit_out_of_range(example_user: ExampleUser, limit: int) -> None:
    with pytest.raises(ValueError, match="limit"):
        Fts5Search(example_user[0]).search(build_query("kim"), limit=limit)


def test_order_is_deterministic(empty: sqlite3.Connection) -> None:
    twins = [fact(empty, "walrus twin") for _ in range(3)]
    for i in range(30):
        fact(empty, f"filler record {i}")
    first = refs_of(Fts5Search(empty).search(build_query("walrus")))
    assert first == refs_of(Fts5Search(empty).search(build_query("walrus")))
    assert first == [("fact", i) for i in twins]  # equal scores: oldest doc first


@pytest.mark.parametrize(
    "options",
    [
        {"min_words": -0.1},
        {"min_trigrams": -1.0},
        {"k": -1},
        {"column_weights": (-1.0, 1.0)},
        {"column_weights": (0.0, 0.0)},
    ],
)
def test_bad_options(example_user: ExampleUser, options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must"):
        Fts5Search(example_user[0], **options)  # type: ignore[arg-type]


# --- fuse (reciprocal rank fusion) ---

A, B, C = ("fact", 1), ("fact", 2), ("person", 3)


def test_fuse_sums_reciprocal_ranks() -> None:
    fused = fuse([[A, B], [B, C]])
    assert [ref for ref, _ in fused] == [B, A, C]
    scores = dict(fused)
    assert scores[B] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[A] == pytest.approx(1 / 61)
    assert scores[C] == pytest.approx(1 / 62)


def test_fuse_both_lists_beat_one() -> None:
    assert fuse([[A, C], [C]])[0][0] == C


def test_fuse_ties_keep_first_appearance() -> None:
    assert [ref for ref, _ in fuse([[A], [B]])] == [A, B]


def test_fuse_edge_cases() -> None:
    assert fuse([]) == []
    assert fuse([[], []]) == []
    assert fuse([[A, A, B]]) == fuse([[A, B]])  # a repeat in one list counts once, first place
    assert dict(fuse([[A]], k=0))[A] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="k must"):
        fuse([[A]], k=-1)


# --- raw scores per index, and the push's careful search (push noise tuning, 2026-12-02) ---


def bm25(conn: sqlite3.Connection, table: str, match: str, ref_id: int) -> float:
    row = conn.execute(
        f"SELECT -bm25({table}, 1.0, 0.7) FROM {table} JOIN search_docs d "
        f"ON d.id = {table}.rowid WHERE {table} MATCH ? AND d.ref_id = ? AND d.kind = 'fact'",
        (match, ref_id),
    ).fetchone()
    return float(row[0])


def test_a_hit_carries_its_raw_score_from_each_index(empty: sqlite3.Connection) -> None:
    both = fact(empty, "walrus colony")
    compound = fact(empty, "læser sandsynlighedsregning")
    for i in range(6):
        fact(empty, f"filler record {i}")
    query = build_query("walrus regning", ("en", "da"))
    hits = {h.ref_id: h for h in Fts5Search(empty).search(query)}
    words, trigrams = query.words(), query.trigrams()
    assert words is not None
    assert trigrams is not None
    found, compound_scores = hits[both].scores, hits[compound].scores
    assert found is not None
    assert compound_scores is not None
    assert found[0] == pytest.approx(bm25(empty, "search_words", words, both))
    assert found[1] == pytest.approx(bm25(empty, "search_trigrams", trigrams, both))
    # mid-word: found by the trigram index alone, so it has no words score
    assert compound_scores[0] is None
    assert compound_scores[1] == pytest.approx(bm25(empty, "search_trigrams", trigrams, compound))


def test_a_score_below_its_index_threshold_is_none(empty: sqlite3.Connection) -> None:
    compound = fact(empty, "læser sandsynlighedsregning")
    for i in range(4):
        fact(empty, f"filler record {i}")
    query = build_query("sandsynlighed", ("da",))  # a prefix and a substring of the compound
    hits = Fts5Search(empty, min_words=100.0).search(query)
    assert refs_of(hits) == [("fact", compound)]
    scores = hits[0].scores
    assert scores is not None
    assert scores[0] is None
    assert scores[1] is not None


def test_scores_leave_order_and_rrf_scores_as_they_were(empty: sqlite3.Connection) -> None:
    ids = [fact(empty, text) for text in ("walrus colony", "walrus", "colony")]
    for i in range(8):
        fact(empty, f"filler record {i}")
    query = build_query("walrus colony")
    hits = Fts5Search(empty).search(query)
    rankings = []
    for table, match in (("search_words", query.words()), ("search_trigrams", query.trigrams())):
        assert match is not None
        ranked = sorted(ids, key=lambda i: (-bm25(empty, table, match, i), i))
        rankings.append([("fact", i) for i in ranked])
    assert [((h.kind, h.ref_id), h.score) for h in hits] == fuse(rankings)
    assert hits[0].ref_id == ids[0]  # both words outrank one


def careful(conn: sqlite3.Connection, text: str) -> list[tuple[str, int]]:
    return refs_of(Fts5Search(conn, prefix_from=5).search(build_query(text, ("en", "da"))))


@pytest.fixture
def chatty(empty: sqlite3.Connection) -> dict[str, int]:
    names = {
        "databases": "databases course",
        "data": "data normalization",
        "weekend": "Weekend job at a bakery",
        "plant": "plant scans",
        "explain": "detailed explanations in statistics",
        "tables": "SQL tables",
        "tests": "the tests pass",
        "testing": "hypothesis testing",
    }
    refs = {name: fact(empty, text) for name, text in names.items()}
    for i in range(6):
        fact(empty, f"filler record {i}")
    return refs


@pytest.mark.parametrize(
    ("prompt", "found"),
    [
        ("the data part", {"data"}),  # not `databases`, by prefix or substring
        ("plan my week", set()),  # not `plant`, `explanations` or `Weekend`
        ("run the test again", {"tests"}),  # its plural, not `testing`
        ("format it as a table", {"tables"}),  # 5 characters: still a prefix
    ],
)
def test_the_careful_search(
    empty: sqlite3.Connection, chatty: dict[str, int], prompt: str, found: set[str]
) -> None:
    assert set(careful(empty, prompt)) == {("fact", chatty[name]) for name in found}


def test_the_default_search_still_matches_by_prefix_and_substring(
    empty: sqlite3.Connection, chatty: dict[str, int]
) -> None:
    found = set(search(empty, "the data part plan"))
    for name in ("data", "databases", "plant", "explain"):
        assert ("fact", chatty[name]) in found


def test_make_search_careful_only_on_request(
    empty: sqlite3.Connection, chatty: dict[str, int]
) -> None:
    query = build_query("the data part")
    databases = ("fact", chatty["databases"])
    assert databases not in refs_of(make_search(empty, careful=True).search(query))
    assert databases in refs_of(make_search(empty).search(query))
    assert databases in refs_of(make_search(empty, every_match=True).search(query))


@pytest.mark.parametrize("bad", [0, 2])
def test_a_prefix_length_below_the_min_length_is_refused_by_search(
    empty: sqlite3.Connection, bad: int
) -> None:
    with pytest.raises(ValueError, match="prefix_from"):
        Fts5Search(empty, prefix_from=bad)


def test_a_prefix_length_of_the_min_length_is_todays_search(
    empty: sqlite3.Connection, chatty: dict[str, int]
) -> None:
    query = build_query("the data part plan")
    assert Fts5Search(empty, prefix_from=3).search(query) == Fts5Search(empty).search(query)
