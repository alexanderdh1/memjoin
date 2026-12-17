"""The task kinds memjoin publishes (owner, 2026-11-05; design chunk 5 "v1 as built"): a
fixed list checked in core (the database has none, so adding a kind needs no migration; only
a rename needs a data change). Other systems may rely on it: changes are additive."""

from typing import Literal

Pace = Literal["claude", "user"]
PACES: tuple[Pace, ...] = ("claude", "user")

TASK_KINDS: tuple[str, ...] = (
    "feature",
    "bugfix",
    "refactor",
    "exercise",
    "reading",
    "writing",
    "research",
    "admin",
    "other",
)


SPLIT_KINDS: tuple[str, ...] = ("reading", "exercise")  # the alone / with-Claude split


def default_pace(kind: str) -> Pace:
    """Whose pace a task of this kind measures unless its marker says otherwise (owner,
    2026-11-09): reading and exercises go at the user's speed, whoever types."""
    if kind not in TASK_KINDS:
        raise ValueError(f"unknown task kind {kind!r}")
    return "user" if kind in ("reading", "exercise") else "claude"
