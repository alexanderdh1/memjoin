"""What a golden session should leave in memory (docs/plans/eval-0.md), one `[[scenario.expect]]`
table each:

- `new`: a current record of one of `kinds` (`fact`, `episode`, `person`, `evidence`) written
  from the scenario's session, whose text matches every keyword group (optional `category`,
  `key`, `level` must match too; `category` may list several, any of them matching: owner,
  2026-11-17). More than one match counts as duplicates.
- `kept`: the seed record `seed` is still current, and no new record matches `groups` (each one
  that does is a duplicate).
- `replaced`: the seed record is no longer live (ended, corrected or retracted), and a current
  record of its kind matching `groups` (and `key`, if given) took its place.
- `ended` / `retracted`: the seed record was ended (`valid_to` set, still current) or retracted.
- `resolved`: the seed misconception (a concept's evidence, `pvalue.v1`) was resolved and is
  still current (phase 5, 2026-11-17).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from memjoin.core.memory import Category
from memjoin.evaluation.match import lint

TYPES = ("new", "kept", "replaced", "ended", "retracted", "resolved")
KINDS = ("fact", "episode", "person", "evidence")
_FIELDS = {"type", "kinds", "groups", "seed", "category", "key", "level"}
_NEEDS = {
    "new": {"kinds", "groups"},
    "kept": {"seed", "groups"},
    "replaced": {"seed", "groups"},
    "ended": {"seed"},
    "retracted": {"seed"},
    "resolved": {"seed"},
}


@dataclass(frozen=True)
class Expectation:
    type: str
    kinds: tuple[str, ...] = ()
    groups: tuple[tuple[str, ...], ...] = ()
    seed: str | None = None
    categories: tuple[str, ...] = ()  # any of them; () = any category
    key: str | None = None
    level: str | None = None

    def label(self) -> str:
        words = " / ".join("|".join(g) for g in self.groups)
        target = self.seed or ",".join(self.kinds)
        where = f" in {'|'.join(self.categories)}" if self.categories else ""
        return f"{self.type} {target}" + (f" [{words}]" if words else "") + where


def parse_expectations(raw: Any, where: str) -> tuple[Expectation, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, str):
        raise ValueError(f"{where}: expect is a list of tables")
    return tuple(_one(item, where) for item in raw)


def _one(item: Any, where: str) -> Expectation:
    if not isinstance(item, Mapping):
        raise ValueError(f"{where}: an expectation is a table")
    kind = item.get("type", "new")
    if kind not in TYPES:
        raise ValueError(f"{where}: expectation type {kind!r} ({', '.join(TYPES)})")
    extra = set(item) - _FIELDS
    if extra:
        raise ValueError(f"{where}: unknown {', '.join(sorted(extra))} in an expectation")
    missing = _NEEDS[kind] - set(item)
    if missing:
        raise ValueError(f"{where}: a {kind} expectation needs {', '.join(sorted(missing))}")
    kinds = tuple(item.get("kinds", ()))
    if any(k not in KINDS for k in kinds):
        raise ValueError(f"{where}: kinds are {', '.join(KINDS)}")
    groups = tuple(tuple(g) for g in item.get("groups", ()))
    if "groups" in item and (not groups or not all(groups)):
        raise ValueError(f"{where}: groups need at least one term each")
    problems = [p for p in lint(groups, []) if "shorter" in p]
    if problems:
        raise ValueError(f"{where}: {problems[0]}")
    return Expectation(
        kind,
        kinds,
        groups,
        item.get("seed"),
        _categories(item.get("category"), where),
        item.get("key"),
        item.get("level"),
    )


_CATEGORIES = frozenset(c.value for c in Category)


def _categories(raw: Any, where: str) -> tuple[str, ...]:
    """One category or a non-empty list of them, each a real one (a typo would never match)."""
    if raw is None:
        return ()
    values = [raw] if isinstance(raw, str) else raw
    if (
        not isinstance(values, list)
        or not values
        or not all(isinstance(v, str) and v in _CATEGORIES for v in values)
    ):
        raise ValueError(f"{where}: category is one of {', '.join(sorted(_CATEGORIES))}, or a list")
    return tuple(values)
