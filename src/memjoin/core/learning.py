"""Which learning settings apply (design chunk 4, "Which value applies"). Pure: it reads facts,
never writes.

Learning preferences are `learning` facts. A key holds one global value and one per domain
(cycle 6a); the most specific value wins.

- Read: live facts (current or `check?`) of category `learning`, never sensitive ones.
  Visible = confidence from `MIN_CONFIDENCE` (memory.py), so an observed preference (0.4) stays
  hidden until it is seen in another session or confirmed (`Memory.confirm`). Learning facts
  inside an episode count only for `learning.mode`.
- Global value of a key: a visible fact with no domain (the newest if several). Without one,
  a value seen in at least two domains is promoted (origin `domains`): design chunk 4, "an
  observed preference becomes global only when the same value is seen in a second domain, or
  the user states it". Hidden domain facts count here, and only here: the second domain is the
  confirmation (cycle 7's repeat sightings must not count them a second time). Most domains
  wins, then the earliest fact. Known gap: domains merged later still count twice.
- Exceptions: per asked domain, its visible values that differ from the global one (no global
  value counts as differing). Asked domains with nothing are left out.
- Mode: a visible `learning.mode` fact of the project (episodes followed to their live
  version), else a global one, else `learn`. Only the text `learn` or `build` counts. An ended
  `until` is a past fact, so the next level applies.
- `learning.check_questions` defaults to `occasional` in learn mode when no global value
  exists (owner, 2026-11-03); never in build mode.
- Values compare after NFC, casefold and whitespace collapsing; the stored text is returned.
"""

import unicodedata
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import date
from typing import Literal

from memjoin.core.errors import RecordNotFound
from memjoin.core.memory import LIVE, MIN_CONFIDENCE, Category, Fact, Memory

KEYS = (
    "learning.order",
    "learning.overview",
    "learning.depth",
    "learning.format",
    "learning.check_questions",
)
MODE_KEY = "learning.mode"
CHECK_KEY = "learning.check_questions"
CHECK_DEFAULT = "occasional"
Mode = Literal["learn", "build"]
Origin = Literal["fact", "domains", "default"]
ModeScope = Literal["project", "global", "default"]


@dataclass(frozen=True)
class Setting:
    key: str
    value: str
    fact_id: int | None  # None for a default or a value promoted from several domains
    origin: Origin


@dataclass(frozen=True)
class ModeSetting:
    mode: Mode
    fact_id: int | None
    scope: ModeScope
    until: date | None  # the mode fact's end (exclusive), when one is set


@dataclass(frozen=True)
class LearningSettings:
    mode: ModeSetting
    settings: tuple[Setting, ...]  # global values: the five keys in order, then others by name
    exceptions: dict[int, tuple[Setting, ...]]  # asked domains with values unlike the global
    notes: tuple[Fact, ...]  # visible unkeyed global learning facts, by id
    domain_notes: dict[int, tuple[Fact, ...]]  # asked domains with visible unkeyed facts


def learning_settings(
    memory: Memory,
    *,
    domain_ids: Collection[int] = (),
    project_id: int | None = None,
    on: date | None = None,
) -> LearningSettings:
    facts = [
        f for f, _ in memory.facts(on, LIVE) if f.category is Category.LEARNING and not f.sensitive
    ]
    mode = _mode(memory, [f for f in facts if f.key == MODE_KEY and _visible(f)], project_id)
    plain = [f for f in facts if f.episode_id is None and f.key != MODE_KEY]
    keyed = [f for f in plain if f.key is not None]

    found: dict[str, Setting] = {}
    for key in {f.key for f in keyed if f.key is not None}:
        setting = _global(key, keyed)
        if setting is not None:
            found[key] = setting
    if CHECK_KEY not in found and mode.mode == "learn":
        found[CHECK_KEY] = Setting(CHECK_KEY, CHECK_DEFAULT, None, "default")
    settings = tuple(found[k] for k in sorted(found, key=_key_order))

    exceptions: dict[int, tuple[Setting, ...]] = {}
    domain_notes: dict[int, tuple[Fact, ...]] = {}
    for domain_id in domain_ids:
        own = [f for f in plain if f.domain_id == domain_id and _visible(f)]
        differing = []
        for key in sorted({f.key for f in own if f.key is not None}, key=_key_order):
            fact = _newest(f for f in own if f.key == key)
            glob = found.get(key)
            if glob is None or _norm(glob.value) != _norm(fact.text):
                differing.append(Setting(key, fact.text, fact.id, "fact"))
        if differing:
            exceptions[domain_id] = tuple(differing)
        notes = tuple(f for f in own if f.key is None)
        if notes:
            domain_notes[domain_id] = notes

    notes = tuple(f for f in plain if f.key is None and f.domain_id is None and _visible(f))
    return LearningSettings(mode, settings, exceptions, notes, domain_notes)


def _global(key: str, facts: list[Fact]) -> Setting | None:
    stated = [f for f in facts if f.key == key and f.domain_id is None and _visible(f)]
    if stated:
        fact = _newest(stated)
        return Setting(key, fact.text, fact.id, "fact")
    # Promotion: normalised value -> (domains, earliest fact)
    seen: dict[str, tuple[set[int], Fact]] = {}
    for f in sorted(facts, key=lambda f: f.id):
        if f.key != key or f.domain_id is None:
            continue
        domains, first = seen.setdefault(_norm(f.text), (set(), f))
        domains.add(f.domain_id)
    candidates = [(len(d), -first.id, first) for d, first in seen.values() if len(d) >= 2]
    if not candidates:
        return None
    first = max(candidates, key=lambda c: (c[0], c[1]))[2]
    return Setting(key, first.text, None, "domains")


def _mode(memory: Memory, facts: list[Fact], project_id: int | None) -> ModeSetting:
    parsed = [(f, _norm(f.text)) for f in facts]
    usable = [(f, m) for f, m in parsed if m in ("learn", "build")]
    here = None
    if project_id is not None:
        try:
            here = memory.episode_context(project_id)[0].id
        except RecordNotFound:  # a stale id from a caller: no project, not a crash in a hook
            here = None
    if here is not None:
        mine = [
            (f, m)
            for f, m in usable
            if f.episode_id is not None and memory.episode_context(f.episode_id)[0].id == here
        ]
        if mine:
            return _mode_setting(mine, "project")
    glob = [(f, m) for f, m in usable if f.episode_id is None]
    if glob:
        return _mode_setting(glob, "global")
    return ModeSetting("learn", None, "default", None)


def _mode_setting(found: list[tuple[Fact, str]], scope: ModeScope) -> ModeSetting:
    fact, mode = max(found, key=lambda fm: fm[0].id)
    return ModeSetting(
        "build" if mode == "build" else "learn", fact.id, scope, fact.period.valid_to
    )


def _visible(fact: Fact) -> bool:
    return fact.confidence >= MIN_CONFIDENCE


def _newest(facts: Iterable[Fact]) -> Fact:
    return max(facts, key=lambda f: f.id)


def _key_order(key: str) -> tuple[int, str]:
    return (KEYS.index(key) if key in KEYS else len(KEYS), key)


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())
