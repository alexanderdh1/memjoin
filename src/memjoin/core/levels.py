"""The level engine: a concept's evidence in, its level and confidence out (design chunk 3).

Pure and deterministic. The caller passes every evidence piece of a concept (merged concepts
included); the engine sorts them by (`recorded_at`, `id`) and replays them. A replacement (the
user correcting an old piece) carries `place`, the corrected piece's (`recorded_at`, `id`), and
replays there, after it; later evidence still stands. `recorded_at` must be the fixed
`YYYY-MM-DDTHH:MM:SSZ` form, so string order is time order.

Rules (docs/design.md "Level rules", docs/research/slice-4.md §2, §3):

- Support weight = kind (`shown` 1.0, `said` 0.5) times independence (1.0 / 0.5 / 0.25). Help also
  caps the level a piece can show: `hinted` at `can_apply`, `ai_written` at `understands`.
- A piece above the level raises it; at the level it adds support (S) and clears contrary
  weight (C) and the slip streak.
- A piece below the level is contrary, at full weight whatever the help (`shown` 1.0,
  `said` 0.5). `said` drops the level at once. `shown` drops it on the second contrary piece in
  a row, to the highest level the streak points to.
- A piece whose stated level isn't below the level but whose cap is (hinted `can_explain` at
  `can_explain`) is neutral: helped good work neither supports nor contradicts.
- A misconception points one level below the current one (at least `heard_of`). With no level
  or at `unknown` it raises to `heard_of`; above `heard_of` it is a contrary piece like a slip;
  at `heard_of` it only adds contrary weight and doesn't count toward a drop. As evidence for
  the level it points to it weighs 0.5. Resolving a misconception (`resolved_at`) doesn't
  restore a level; only new support does.
- A taught piece (a lesson the user followed, `TAUGHT_NOTE`) is only a first mark: with no
  level or at `unknown` it sets `heard_of`, whatever level it states, on the `said` basis,
  because nothing was demonstrated; at any other level it is ignored, so it neither supports
  nor contradicts what the user has shown.
- After a drop, S is the support weight of the one piece that set the new level, so a fresh
  drop is never surer than a fresh raise.
- confidence = S / (S + 2·C + 1). basis = `shown` if any observed piece is in S, else `said`.

Retracted pieces are validated and then ignored; their `level_after` is None. When a piece is
retracted, later pieces' `level_after` can change too, so the caller rewrites all of them.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

Level = Literal["unknown", "heard_of", "understands", "can_apply", "can_explain"]
EvidenceKind = Literal["said", "shown", "misconception"]
Independence = Literal["unaided", "hinted", "ai_written"]
Basis = Literal["said", "shown"]

LEVELS: tuple[Level, ...] = ("unknown", "heard_of", "understands", "can_apply", "can_explain")

_RANK = {level: i for i, level in enumerate(LEVELS)}
_KIND_WEIGHT = {"shown": 1.0, "said": 0.5, "misconception": 1.0}
_HELP_WEIGHT: dict[Independence, float] = {"unaided": 1.0, "hinted": 0.5, "ai_written": 0.25}
_CAP: dict[Independence, Level] = {
    "unaided": "can_explain",
    "hinted": "can_apply",
    "ai_written": "understands",
}
_MISCONCEPTION_WEIGHT = 0.5
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
TAUGHT_NOTE = "taught in lesson, not tested"


@dataclass(frozen=True)
class Evidence:
    id: int
    kind: EvidenceKind
    level: Level | None
    independence: Independence
    recorded_at: str
    current: bool
    # A replacement replays where the piece it corrects stood: that piece's (recorded_at, id).
    place: tuple[str, int] | None = None
    taught: bool = False

    def order(self) -> tuple[str, int, int]:
        at, first = self.place or (self.recorded_at, self.id)
        return (at, first, self.id)


@dataclass(frozen=True)
class LevelState:
    level: Level | None
    confidence: float | None
    basis: Basis | None
    last_evidence_at: str | None
    level_after: dict[int, Level | None]


@dataclass(frozen=True)
class _Step:
    """A contrary piece in the current streak: the level it points to and its support weight."""

    points_to: Level
    weight: float
    observed: bool


@dataclass
class _Replay:
    level: Level | None = None
    support: float = 0.0
    contrary: float = 0.0
    observed: bool = False
    streak: list[_Step] = field(default_factory=list)

    def set_level(self, level: Level, weight: float, observed: bool) -> None:
        self.level, self.support, self.contrary = level, weight, 0.0
        self.observed, self.streak = observed, []

    def support_at_level(self, weight: float, observed: bool) -> None:
        self.support += weight
        self.observed = self.observed or observed
        self.contrary, self.streak = 0.0, []

    def apply(self, e: Evidence) -> bool:
        """Replays one current piece; True if it changed the level."""
        before = self.level
        if e.taught:
            if self.level in (None, "unknown"):
                weight = _KIND_WEIGHT["shown"] * _HELP_WEIGHT[e.independence]
                self.set_level("heard_of", weight, observed=False)  # explained, not demonstrated
        elif e.kind == "misconception":
            self._misconception()
        else:
            assert e.level is not None  # for mypy; _validate guarantees it
            self._levelled(e, e.level)
        return self.level != before

    def _levelled(self, e: Evidence, stated: Level) -> None:
        observed = e.kind == "shown"
        weight = _KIND_WEIGHT[e.kind] * _HELP_WEIGHT[e.independence]
        shown_level = min(stated, _CAP[e.independence], key=_RANK.__getitem__)
        if self.level is None or _RANK[shown_level] > _RANK[self.level]:
            self.set_level(shown_level, weight, observed)
        elif shown_level == self.level:
            self.support_at_level(weight, observed)
        elif _RANK[stated] >= _RANK[self.level]:
            pass  # helped good work above its cap: neutral
        elif e.kind == "said":
            self.set_level(stated, weight, observed=False)
        else:
            self._contrary(_Step(stated, weight, observed=True), _KIND_WEIGHT["shown"])

    def _misconception(self) -> None:
        if self.level is None or self.level == "unknown":
            self.set_level("heard_of", _MISCONCEPTION_WEIGHT, observed=True)
        elif self.level == "heard_of":
            self.contrary += _KIND_WEIGHT["misconception"]
        else:
            below = LEVELS[_RANK[self.level] - 1]
            self._contrary(
                _Step(below, _MISCONCEPTION_WEIGHT, observed=True), _KIND_WEIGHT["misconception"]
            )

    def _contrary(self, step: _Step, weight: float) -> None:
        self.contrary += weight
        self.streak.append(step)
        if len(self.streak) >= 2:
            top = max(_RANK[s.points_to] for s in self.streak)
            last_at_top = [s for s in self.streak if _RANK[s.points_to] == top][-1]
            self.set_level(LEVELS[top], last_at_top.weight, last_at_top.observed)

    def confidence(self) -> float:
        return self.support / (self.support + 2 * self.contrary + 1)


def compute_level(evidence: Iterable[Evidence]) -> LevelState:
    pieces = sorted(evidence, key=Evidence.order)
    _validate(pieces)
    replay = _Replay()
    level_after: dict[int, Level | None] = {}
    for e in pieces:
        level_after[e.id] = replay.level if e.current and replay.apply(e) else None
    current = [e for e in pieces if e.current]
    if not current:
        return LevelState(None, None, None, None, level_after)
    assert replay.level is not None  # for mypy; every current piece leaves a level
    basis: Basis = "shown" if replay.observed else "said"
    return LevelState(
        replay.level, replay.confidence(), basis, max(e.recorded_at for e in current), level_after
    )


def _validate(pieces: list[Evidence]) -> None:
    seen: set[int] = set()
    for e in pieces:
        if e.id in seen:
            raise ValueError(f"duplicate evidence id {e.id}")
        seen.add(e.id)
        if e.kind == "misconception" and e.level is not None:
            raise ValueError(f"evidence {e.id}: a misconception points to no level")
        if e.kind != "misconception" and e.level is None:
            raise ValueError(f"evidence {e.id}: {e.kind} evidence needs a level")
        if not _fixed_form(e.recorded_at):
            raise ValueError(
                f"evidence {e.id}: recorded_at {e.recorded_at!r} is not YYYY-MM-DDTHH:MM:SSZ"
            )
        if e.place is not None and not _fixed_form(e.place[0]):
            raise ValueError(f"evidence {e.id}: place {e.place[0]!r} is not YYYY-MM-DDTHH:MM:SSZ")


def _fixed_form(at: str) -> bool:
    try:
        return datetime.strptime(at, _TIME_FORMAT).strftime(_TIME_FORMAT) == at
    except ValueError:
        return False
