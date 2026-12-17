"""Search over the FTS5 index (design chunk 7, "Search index"; docs/research/slice-3.md).

Two FTS5 tables over `search_docs`: `search_words` (whole words, prefix queries) and
`search_trigrams` (word forms, compounds). Each ranks with its own `bm25()` and keeps only
hits at or above its own threshold, because scores from the two tables aren't comparable.
The hits that pass are merged by reciprocal rank fusion (RRF).

- Relevance is `-bm25` (higher = better). FTS5's IDF is ln((N - n + 0.5) / (n + 0.5)), so a
  fixed threshold would find nothing in a new user's small store. The threshold is therefore
  scaled down by 0.6 x the IDF of a term found in exactly one doc while that is below 1
  (`min_score`); from about 8 docs on, the base value applies. Starting values; the phase 5
  eval tunes them.
- Columns: a record's own words weigh 1.0, its hidden keywords 0.7 (synonyms are weaker
  evidence).
- Search returns candidates whatever their state (ended, retracted, sensitive): push and
  recall filter them.
- Equal scores keep the older doc first, so results are deterministic.
"""

import math
import sqlite3
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast, get_args

from memjoin.core.query import MIN_LENGTH, Query

Kind = Literal["fact", "episode", "person", "session", "domain", "concept", "task"]
KINDS: frozenset[str] = frozenset(get_args(Kind))
Ref = tuple[str, int]
MAX_LIMIT = 100
SCALE = 0.6
CAREFUL_PREFIX = 5  # the push's shortest prefix and trigram term (eval, 2026-12-02)


@dataclass(frozen=True)
class Hit:
    kind: Kind
    ref_id: int
    score: float  # RRF score, higher = better
    # raw relevance (-bm25) in (search_words, search_trigrams); None where the hit didn't pass
    # that index's threshold, or (fakes, other backends) None for unknown (push noise tuning)
    scores: tuple[float | None, float | None] | None = None


class Search(Protocol):
    def search(
        self, query: Query, *, kinds: Collection[Kind] | None = None, limit: int = 20
    ) -> list[Hit]: ...


def min_score(base: float, docs: int) -> float:
    """The threshold for a store of `docs` docs: `base` x min(1, `SCALE` x the IDF of a term
    found in exactly one doc); 0 when there are under 2 docs. `docs` counts the whole index,
    whatever `kinds` filters, as FTS5's own IDF does."""
    if docs < 2:
        return 0.0
    return base * max(0.0, min(1.0, SCALE * math.log((docs - 0.5) / 1.5)))


def fuse(rankings: Sequence[Sequence[Ref]], k: int = 60) -> list[tuple[Ref, float]]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank), rank from 1 (Cormack, Clarke,
    Büttcher, SIGIR 2009). A repeat within one ranking counts once, at its first place; ties
    keep the order of first appearance."""
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    scores: dict[Ref, float] = {}
    for ranking in rankings:
        for rank, ref in enumerate(dict.fromkeys(ranking), start=1):
            scores[ref] = scores.get(ref, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


class Fts5Search:
    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        min_words: float = 1.0,
        min_trigrams: float = 1.0,
        column_weights: tuple[float, float] = (1.0, 0.7),
        k: int = 60,
        prefix_from: int = MIN_LENGTH,
    ) -> None:
        if prefix_from < MIN_LENGTH:
            raise ValueError(f"prefix_from must be at least {MIN_LENGTH}, got {prefix_from}")
        if min_words < 0 or min_trigrams < 0:
            raise ValueError("thresholds must be >= 0")
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        if any(w < 0 for w in column_weights) or not any(column_weights):
            raise ValueError("column weights must be >= 0 and not all 0")
        self._conn = conn
        self._min = {"search_words": min_words, "search_trigrams": min_trigrams}
        self._weights = column_weights
        self._k = k
        self._prefix_from = prefix_from

    def search(
        self, query: Query, *, kinds: Collection[Kind] | None = None, limit: int = 20
    ) -> list[Hit]:
        """Up to `limit` (1 to 100) hits, best first; none for an empty query or no kinds."""
        if not 1 <= limit <= MAX_LIMIT:
            raise ValueError(f"limit must be 1 to {MAX_LIMIT}, got {limit}")
        if kinds is not None:
            unknown = set(kinds) - KINDS
            if unknown:
                raise ValueError(f"unknown kind: {', '.join(sorted(map(repr, unknown)))}")
        if not query.terms or (kinds is not None and not kinds):
            return []
        docs: int = self._conn.execute("SELECT count(*) FROM search_docs").fetchone()[0]
        ranked = [
            self._ranked(table, match, kinds, limit * 2, min_score(self._min[table], docs))
            for table, match in (
                ("search_words", query.words(self._prefix_from)),
                ("search_trigrams", query.trigrams(self._prefix_from)),
            )
        ]
        words, trigrams = (dict(rows) for rows in ranked)
        return [
            Hit(cast(Kind, ref[0]), ref[1], score, (words.get(ref), trigrams.get(ref)))
            for ref, score in fuse([list(rows) for rows in (words, trigrams)], self._k)[:limit]
        ]

    def _ranked(
        self,
        table: str,
        match: str | None,
        kinds: Collection[Kind] | None,
        candidates: int,
        threshold: float,
    ) -> list[tuple[Ref, float]]:
        """The hits that pass `threshold`, best first, with their raw score."""
        if match is None:
            return []
        kind_filter = ""
        params: list[object] = [*self._weights, match]
        if kinds is not None:
            kind_filter = f" AND d.kind IN ({', '.join('?' * len(kinds))})"
            params.extend(sorted(kinds))
        rows = self._conn.execute(
            f"SELECT d.kind, d.ref_id, -bm25({table}, ?, ?) AS score "  # table names are fixed
            f"FROM {table} JOIN search_docs d ON d.id = {table}.rowid "
            f"WHERE {table} MATCH ?{kind_filter} ORDER BY score DESC, d.id LIMIT ?",
            [*params, candidates],
        )
        return [((row[0], row[1]), row[2]) for row in rows if row[2] >= threshold]


def make_search(
    conn: sqlite3.Connection, *, every_match: bool = False, careful: bool = False
) -> Search:
    """The one place that picks the search backend (FTS5 now, embeddings later).
    `every_match`: no relevance threshold, for when the user asked for the search.
    `careful` (the push): a term shorter than `CAREFUL_PREFIX` matches only a whole word or
    its plural, in neither index by prefix or substring (push noise tuning, 2026-12-02)."""
    threshold = 0.0 if every_match else 1.0
    return Fts5Search(
        conn,
        min_words=threshold,
        min_trigrams=threshold,
        prefix_from=CAREFUL_PREFIX if careful else MIN_LENGTH,
    )
